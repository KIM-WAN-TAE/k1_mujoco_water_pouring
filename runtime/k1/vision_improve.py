"""Closed-loop DAPG. The actor sees proprioception, RGB, initial observed layout and its own clock."""

import hashlib
import json
import os
import sys
import time

import numpy as np

from vision_guard import Guard, atomic_json
from vision_motion import BASE, LENGTH, SCALES, JointEnv, Kinematics, design, records
from vision_worker_stream import publish
from water_contact import relative

sys.path.append(
    os.environ.get(
        "HX4_TORCH_PATH",
        str(
            __import__("pathlib").Path(__file__).resolve().parents[2] / "environment/site-packages"
        ),
    )
)
import torch
from dapg import generalized_advantage, update_policy
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
PERIOD = 4
OUT = BASE / "adaptive"
OUT.mkdir(parents=True, exist_ok=True)


def log(name, data):
    path = OUT / (name + ".jsonl")
    if path.exists() and path.stat().st_size > 4_000_000:
        path.replace(path.with_suffix(".prev"))
    with path.open("a") as f:
        f.write(json.dumps(data, allow_nan=False) + "\n")


def save(name, data):
    tmp = OUT / (name + ".part")
    torch.save(data, tmp)
    tmp.replace(OUT / (name + ".pt"))


def read(name):
    return torch.load(OUT / (name + ".pt"), map_location="cpu", weights_only=True)


def features(obs, layout, phase, m):
    # No simulated object, contact state, target or demonstration at inference.
    a = np.clip((obs - m["obs_mean"]) / m["obs_std"], -4.0, 4.0)
    p = np.asarray(phase)[..., None]
    t = p * np.asarray([2 * np.pi / 190, 2 * np.pi / 760, 2 * np.pi / LENGTH])
    return np.concatenate(
        [a, design(layout), np.sin(t), np.cos(t), p / LENGTH], axis=-1
    ).astype(np.float32)


class Feedback(nn.Module):
    """One Gaussian MLP. Natural gradient is taken in residual action coordinates."""

    def __init__(self, extra_inputs=0):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(523 + extra_inputs, 128),
            nn.Tanh(),
            nn.Linear(128, 96),
            nn.Tanh(),
            nn.Linear(96, 36),
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)
        self.log_std = nn.Parameter(torch.full((36,), -2.75))

    def forward(self, x):
        return torch.tanh(self.model(x))

    def distribution(self, x):
        return torch.distributions.Normal(self(x), self.log_std.clamp(-4.0, -2.0).exp())


def action_scale(phase):
    # Avoid large corrections at finger contact. Units are metres or radians.
    a = np.asarray(phase)
    return SCALES * np.where(a < 820, 0.36, np.where(a < 1510, 1.8, 0.95))[..., None]


def training_set(m):
    with np.load(BASE / "teacher.npz") as f:
        x, layout, phase, y = (
            f[k] for k in ["observations", "layout", "phase", "labels"]
        )
    ids = np.arange(0, len(x), 2)
    inputs = features(x[ids], layout[ids], phase[ids], m)
    residuals = []
    for block in np.array_split(ids, 60):
        pred = np.einsum(
            "bi,bij->bj", design(layout[block]), m["weights"][phase[block]]
        )
        residuals.append((y[block] - pred) / action_scale(phase[block]))
    return torch.from_numpy(inputs), torch.tensor(
        np.clip(np.concatenate(residuals), -0.85, 0.85), dtype=torch.float32
    )


def random_scene(rng, training, level):
    # Sample a held-out combination of positions, not a copy of a validation reset.
    while True:
        a, b = rng.choice(len(training), 2, replace=False)
        p, q = np.array(training[a]["placement"]), np.array(training[b]["placement"])
        ratio = rng.uniform(0.15, 0.85)
        x = p * (1 - ratio) + q * ratio
        if rng.random() < level:
            x[2:] = q[2:]
        x += (
            rng.uniform(-1, 1, 4)
            * np.array([0.009, 0.006, 0.012, 0.009])
            * (0.3 + level)
        )
        bx, by, cx, cy = x
        if (
            0.215 < bx < 0.318
            and -0.663 < by < -0.603
            and 0.18 < cx < 0.331
            and -0.648 < cy < -0.522
            and np.linalg.norm(x[:2] - x[2:]) > 0.078
            and (cy - by > 0.042 or abs(bx - cx) > 0.084)
        ):
            return {
                "id": f"new_{rng.integers(2**31)}",
                "seed": int(rng.integers(2**31)),
                "placement": x.tolist(),
            }


def episode(
    env,
    actor,
    scene,
    m,
    guard,
    explore=False,
    video=False,
    resume=None,
    branches=None,
    study=None,
):
    guard.check(True)
    nominal_horizon = max(3000, len(m["weights"]) + 100)
    horizon = nominal_horizon
    pace = getattr(study, "pace", None)
    if pace is not None:
        assert m.get("staged") and m.get("chain")
        horizon += pace.extra
    horizon += getattr(study, "recovery_budget", 0)
    from vision_continuation import Snapshot, choose_point
    from vision_curriculum import Clock, Milestones
    from vision_grasp import Grasp, apply_bias

    task = scene.get("task", "full")
    staged = m.get("staged", False)
    chain = m.get("chain", False)
    disturbance = scene.get("disturbance")
    bias = np.asarray(disturbance["offset"]) if disturbance else None
    tactile = m.get("tactile", False)
    if tactile:
        from vision_touch import approach_trim, observe

        trim = approach_trim(env.right)
        force_log = []
    from vision_focus import Alignment

    alignment = Alignment()
    recovery = None
    recovery_only = scene.get("recovery_only", False)
    if recovery_only:
        assert resume is not None and explore and not video
    retry = None
    if resume is not None:
        assert chain and not video and task == "full" and branches is None
        assert explore or (study is not None and (resume.values["ticks"] == 1576 or getattr(study, "stage_snapshot", None) is resume))
        kin, sensor, clock, delta, grasp = resume.restore(env)
    else:
        sensor = env.reset(scene["seed"], scene["placement"], horizon=horizon)
        kin = Kinematics(env)
        rgb = env.camera.capture(env.data.qpos)
        kin.reset(sensor, rgb[:, ::-1] if m.get("right") else rgb, m)
        if task != "full":
            if not (staged and explore) or video:
                raise ValueError("Partial starts are training-only")
            from vision_stage_data import restore

            sensor = restore(env, kin, scene)
        delta = np.zeros(36)
        if staged:
            clock = Clock(env.right, env.ticks)
        grasp = Grasp(env, m["calibration"]) if chain and task == "full" else None
    fine = None
    if hasattr(actor, "fine") and not scene.get("disable_residual", False):
        from vision_residual import Trim

        if resume is None:
            clock.trim = Trim(m["calibration"], env.right)
        fine = clock.trim
        fine.decisions = []
        fine.maximum = np.zeros(2)
    plan = np.einsum("i,tij->tj", design(kin.layout), m["weights"])
    if "closing_path" in m:
        plan = m["closing_path"](kin, plan)
    start = env.ticks
    if staged:
        milestones = Milestones(env, task, scene.get("level", 4))
        alignment.seated = env.seat is not None
    score = 0.0
    peak = 0.0
    previous = 0.0
    xs = []
    us = []
    rs = []
    frames = []
    first_violation = None
    closest = None
    fit_bonus = 0.0
    # Score progress against the reference task. Objects are read by the scorer only.
    for tick in range(start, min(horizon, 388) if recovery_only else horizon):
        if (
            fine is None
            and branches is not None
            and tick == 184
            and not grasp.result()["precise"]
        ):
            recovery = Snapshot(env, kin, clock, delta, grasp, sensor)
        guard.check()
        level = getattr(study, "level", None)
        reference_tick = tick - level.advance() if level is not None else tick
        motion_tick, fraction = pace.at(reference_tick, clock.hold) if pace else (tick, 0.0)
        if (
            resume is None
            and tick % PERIOD == 0
            and hasattr(study, "training_start")
            and (pace is None or motion_tick >= 1576)
            and study.training_start(env)
        ):
            study.capture_stage(Snapshot(env, kin, clock, delta, grasp, sensor))
        if tick == 1576 and resume is None and hasattr(study, "snapshot"):
            assert not explore and not video and branches is None and fine is not None
            study.snapshot = Snapshot(env, kin, clock, delta, grasp, sensor)
        if (
            branches is not None
            and tick % PERIOD == 0
            and (fine is None or tick == 1576)
            and choose_point(env, tick, retry)
        ):
            assert explore and task == "full" and chain and not video
            retry = Snapshot(env, kin, clock, delta, grasp, sensor)
        probe = getattr(study, "probe", None)
        policy_tick = motion_tick - probe.elapsed if probe is not None else motion_tick
        reapproach = getattr(study, "reapproach", None)
        if reapproach is not None:
            policy_tick -= reapproach.delay
        phase = min(
            clock.phase(policy_tick, sensor, kin.prev) if staged else tick, len(plan) - 1
        )
        if reapproach is not None:
            phase = reapproach.phase(tick,phase,clock.seat,study)
        if probe is not None:
            phase = probe.phase(phase, clock, study)
        if tick % PERIOD == 0:
            x = features(sensor, kin.layout, phase, m)
            if m.get("right"):
                x[508] = -1.0
            if tactile:
                touch, force = observe(env, clock)
                force_log.append(force)
                if scene.get("mute_touch", False):
                    assert not explore
                    touch.fill(0)
                x = np.concatenate([x, touch])
            with torch.no_grad():
                value = torch.from_numpy(x)
                u = (
                    actor.distribution(value).sample()
                    if explore and fine is None
                    else actor(value)
                ).numpy()
                if fine is not None:
                    fine.choose(actor, value, tick, phase, clock.seat, len(rs), explore)
            if motion_tick in (340, 716, 788, 1512) and hasattr(study, "record_grasp"):
                study.record_grasp(env, sensor)
            if hasattr(study, "observe_transfer"):
                study.observe_transfer(env, sensor, value, phase, clock.seat)
            if study is not None and motion_tick >= 1576:
                study.record(env, kin, sensor, value, phase, clock.seat)
            xs.append(x)
            us.append(u)
            rs.append(0.0)
            cmd = action_scale(phase) * np.clip(u, -1.25, 1.25)
            if chain and 25 <= phase <= 280:
                # Increase only Cartesian correction authority near the two initial grips.
                ramp = float(np.clip(min((phase - 25) / 45, (280 - phase) / 50), 0, 1))
                for j in (0, 18):
                    cmd[j : j + 6] *= 1 + 22 * ramp
                delta = 0.7 * delta + 0.3 * cmd
            elif staged and 1490 <= phase <= clock.seat + 8:
                # Suppress high-frequency motion at initial contact.
                cmd = cmd.copy()
                cmd[21:24] *= 1.6
                # A paired evaluation resumes a live filtered command.
                carry = tick > start or (study is not None and resume is not None)
                delta = 0.62 * delta + 0.38 * cmd if carry else cmd
            else:
                delta = cmd
        if video and tick % 10 == 0:
            frames.append(env.camera.capture(env.data.qpos, env.caught, env.drops))
        nominal = plan[phase]
        command = nominal + delta
        if fraction and phase + 1 < len(plan):
            interpolation = fraction * (plan[phase + 1] - nominal)
            command += interpolation
            nominal = nominal + interpolation
        if tactile:
            command = apply_bias(command, tick, trim)
        if fine is not None:
            command = fine.apply(command, kin.R[1], phase, clock.seat, study)
        if "final_turn" in m:
            command = m["final_turn"](phase, kin, command)
        target = kin.decode(apply_bias(command, tick, bias))
        # Optional isolated cap-finger specialist. The command prior and the
        # other 34 joint targets remain unchanged, including both wrists.
        if getattr(study, "finger_control", None) is not None:
            target = study.finger_control.command(phase - study.finger_close, env, target)
        if "record_station" in m:
            m["record_station"](tick, phase, sensor, x, u, nominal, command, target)
        if hasattr(study, "before_feedback") and tick % PERIOD == PERIOD - 1:
            study.before_feedback(env, phase, target, kin, clock, delta, grasp)
        sensor, _, done, info = env.step(target)
        if hasattr(study, "after_feedback") and sensor is not None:
            study.after_feedback(env, sensor)
        publish(env, phase - (2760 if env.right else 2438), scene.get("id", "-"),
                getattr(study, "kind", "train" if explore else "eval"), done, info["success"])
        yaw = float(env.data.joint("cap_yaw").qpos[0])
        if not env.release_step:
            peak = max(peak, yaw)
        else:
            peak = max(peak, 2 * np.pi * 0.44)
        aligned = env.seat is not None
        opened = env.release_step is not None
        caught = float(info["caught_ml"])
        spill = float(info["spilled_ml"])
        progress = (
            2 * min(1.0, peak / (2 * np.pi * 0.44))
            + 2 * opened
            + min(caught, 100.0) * 0.025
            - min(20.0, spill) * 0.12
        )
        focus_reward = 0.0
        if staged and aligned:
            focus_reward = alignment.step(env)
        if opened and caught >= 75.0 and tick > 1450 and not aligned:
            gap, rotation = relative(env.data)
            mm = float(1000 * np.linalg.norm(gap))
            rad = float(np.linalg.norm(rotation))
            if staged:
                focus_reward = alignment.step(env, mm, rotation)
            quality = (
                0.9 * np.exp(-mm / 10)
                + 0.8 * np.exp(-mm / 1.5)
                + 0.8 * np.exp(-rad / 0.08 - mm / 5)
            )
            if quality > fit_bonus:
                fit_bonus = float(quality)
                closest = [mm, rad]
        progress += fit_bonus
        if aligned:
            progress += 2.0 + max(0.0, 1.0 - abs(yaw) / 2.765)
        if env.closed is not None:
            progress += 2.0
        motion = info["max_cup_motion_m"]
        if motion > 0.003 and first_violation is None:
            first_violation = (tick + 1) * 0.01
        progress -= min(1.0, motion / 0.003)
        # A failure cannot be reversed once the maximum cup displacement exceeds 3 mm.
        if motion > 0.003:
            progress -= 1.5
        if info["success"]:
            progress += 5.0
        # A partial episode cannot earn any of its pre-existing milestones.
        if start and tick == start:
            previous = progress
        shaping = milestones.reward(env) if staged else 0.0
        if staged:
            shaping += focus_reward
        if grasp is not None:
            shaping += grasp.step(env)
        if chain and task == "full" and done and info["success"]:
            shaping += 8.0

        if explore and "station_bonus" in m:
            shaping += m["station_bonus"](env)
        rs[-1] += progress - previous + shaping - 0.00015 * float(u @ u)
        previous = progress
        score = progress
        deadline_tick = policy_tick if getattr(study, "recovery_budget", 0) else motion_tick
        if (
            done
            or (
                not chain
                and task in ("align", "engage")
                and (
                    phase >= clock.seat + 40 or (aligned and env.ticks >= env.seat + 8)
                )
            )
            or motion > 0.003
            or spill > 8.0
            or (tick >= 905 and not opened)
            or getattr(study, "aborted", False)
            or (deadline_tick >= 1999 and not aligned)
            or (pace is not None and deadline_tick + 1 >= nominal_horizon)
        ):
            break
    info.update(
        id=scene["id"],
        seed=scene["seed"],
        placement=scene["placement"],
        steps=tick + 1 - start,
        peak_turn_rad=peak,
        return_score=score,
        cup_limit_s=first_violation,
        confidence=kin.confidence,
        exploration=explore,
        best_seat_error_mm_rad=closest,
    )
    if staged:
        info.update(
            milestones.result(env, info),
            start_tick=start,
            end_tick=tick + 1,
            hold_ticks=clock.hold,
            policy_decisions=len(xs),
            alignment=alignment.result(),
        )
    if grasp is not None:
        info.update(
            grasp=grasp.result(),
            disturbance=disturbance,
            continuation=resume is not None,
        )
    if tactile:
        force_log = np.stack(force_log)
        info["touch"] = {
            "enabled": not scene.get("mute_touch", False),
            "samples": len(force_log),
            "peak_n": force_log.max(0).tolist(),
            "contact_samples": (force_log > 0.1).sum(0).tolist(),
        }
    if video:
        tmp = OUT / (str(video) + ".part.npy")
        np.save(tmp, np.stack(frames))
        tmp.replace(OUT / (str(video) + ".npy"))
    info = {k: v.item() if isinstance(v, np.generic) else v for k, v in info.items()}
    if retry is not None and not info["success"]:
        # Keep the first attempt intact. Retry from the actual trajectory, never from a demo.
        branch, report = episode(
            env, actor, scene, m, guard, explore=True, resume=retry
        )
        assert report["start_tick"] > 0 and report["continuation"]
        branches.append(branch)
        info["retry"] = report
    if recovery is not None:
        path, report = episode(
            env,
            actor,
            scene | {"recovery_only": True},
            m,
            guard,
            explore=True,
            resume=recovery,
        )
        assert (
            report["start_tick"] == 184
            and report["end_tick"] <= 388
            and report["continuation"]
        )
        branches.append(path)
        info["recovery_retry"] = report
    if fine is not None:
        info["residual"] = fine.stats()
        return fine.path(rs), info
    return (np.asarray(xs), np.asarray(us), np.asarray(rs)), info


def update(actor, paths, teacher, iteration, tasks=None):
    x, u, r = zip(*paths)
    X = torch.from_numpy(np.concatenate(x))
    U = torch.from_numpy(np.concatenate(u))
    rt = [torch.tensor(rr, dtype=torch.float32) for rr in r]
    # Ridge baseline on causal features and phase, fitted only to on-policy returns.
    returns = []
    for seq in rt:
        v = torch.zeros_like(seq)
        for i in reversed(range(len(seq))):
            v[i] = seq[i] + (0.991 * v[i + 1] if i + 1 < len(seq) else 0.0)
        returns.append(v)
    B = torch.cat(
        [torch.ones(len(X), 1), X[:, :38], X[:, 508:523], X[:, 523:]], 1
    ).double()
    if tasks is not None:
        # The stage label conditions the training baseline only.
        groups = tuple(dict.fromkeys(tasks))
        mask = torch.repeat_interleave(
            torch.tensor([groups.index(k) for k in tasks]),
            torch.tensor(list(map(len, rt))),
        )
        B = torch.cat([B, nn.functional.one_hot(mask, len(groups)).double()], 1)
    value = (
        B
        @ torch.linalg.solve(
            B.T @ B + 2.0 * torch.eye(B.size(1)), B.T @ torch.cat(returns).double()
        )
    ).float()
    adv = []
    for j, (seq, base) in enumerate(zip(rt, value.split(list(map(len, rt))))):
        terminals = torch.zeros_like(seq, dtype=torch.bool)
        terminals[-1] = True
        lam = 0.993 if tasks and tasks[j] in ("full", "retry") else 0.97
        adv.append(generalized_advantage(seq, base, terminals, gamma=0.991, lam=lam))
    advantage = torch.cat(adv)
    if tasks is not None:
        # Keep short engagement exercises visible in a batch of long full trials.
        for i in range(len(groups)):
            take = mask == i
            g = advantage[take]
            advantage[take] = (
                (g - g.mean())
                / g.std().clamp_min(0.025)
                * {
                    "full": 1.1,
                    "retry": 1.1,
                    "engage": 1.45,
                    "align": 1.2,
                    "recovery": 1.5,
                    "seal": 0.7,
                }[groups[i]]
                * min(2.0, (len(advantage) / (len(groups) * len(g))) ** 0.5)
            )
    tx, ty = teacher
    if tasks is not None and X.shape[1] == 539:
        from vision_focus import emphasis

        regrip, rotation = emphasis((X[:, 522] * LENGTH).round())
        advantage *= 1.0 + 0.7 * regrip + 1.1 * rotation
        grip_demo, rot_demo = emphasis((tx[:, 522] * LENGTH).round())

        def choose(mask, n):
            eligible = torch.nonzero(mask).flatten()
            return eligible[torch.randint(len(eligible), (n,))]

        idx = torch.cat(
            [
                torch.randint(len(tx), (1024,)),
                choose(grip_demo, 384),
                choose(rot_demo, 640),
            ]
        )
    else:
        idx = torch.randint(len(tx), (min(2048, len(tx)),))
    result = update_policy(
        actor,
        X,
        U,
        advantage,
        tx[idx],
        ty[idx],
        iteration,
        lam0=0.028,
        lam1=0.997,
        kl_limit=0.007,
    )
    with torch.no_grad():
        actor.log_std.clamp_(-4.0, -2.0)
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise FloatingPointError("nonfinite actor")
    return result


def quality(results):
    # Ordered by physical milestones first, continuous alignment error for ties.
    return [
        sum(bool(r["success"]) for r in results),
        sum(r["closed"] is not None for r in results),
        sum(r["seat"] is not None for r in results),
        sum(
            bool(
                r["caught_ml"] >= 75
                and r["spilled_ml"] <= 8
                and r["max_cup_motion_m"] <= 0.003
            )
            for r in results
        ),
        sum(r["release_step"] is not None for r in results),
        float(np.mean([r["return_score"] for r in results])),
    ]


