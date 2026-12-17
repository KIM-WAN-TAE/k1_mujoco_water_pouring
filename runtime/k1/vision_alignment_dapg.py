"""Learn a six-axis alignment residual on replay and live sensor states."""

import copy
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager

import numpy as np

import vision_closing_pipeline as previous
import vision_seat_rotation as study
from vision_alignment_policy import Alignment
from vision_curriculum import matched_stress
from vision_fixed import FixedEnv
from vision_release_study import alignment_observation
from vision_station import ROOT, SEAT, Guard, atomic_json, core, load, par, torch
from vision_wide import datasets, sample
from water_contact import relative

DATA = ROOT / "alignment_dapg"
CONFIRMED_STUDENT = "--confirmed-student" in sys.argv
ROLE_GATED = "--left-specialist" in sys.argv
RESPONSE_FIT = "--response-fit" in sys.argv
PACE = sys.argv[sys.argv.index("--pace") + 1] if "--pace" in sys.argv else None
STUDENT_FIT = (
    CONFIRMED_STUDENT or ROLE_GATED or RESPONSE_FIT or "--student-fit" in sys.argv
)
ENCODER_SERVO = STUDENT_FIT or "--encoder-servo" in sys.argv
ACTIVE_PROBE = "--probe" in sys.argv
PHASE_FIT = ENCODER_SERVO or ACTIVE_PROBE or "--phase-fit" in sys.argv
OUT = DATA
if PHASE_FIT:
    OUT = DATA / (
        "servo_policy"
        if ENCODER_SERVO
        else "probe_policy"
        if ACTIVE_PROBE
        else "phase_policy"
    )

if STUDENT_FIT:
    OUT = DATA / "student_policy"
CALIBRATION = DATA / (
    "student_calibration.npz" if STUDENT_FIT else "phase_calibration.npz"
)
if RESPONSE_FIT:
    OUT = DATA / "response_policy"
    CALIBRATION = DATA / "response_calibration.npz"
if ROLE_GATED:
    OUT = DATA / ("handwise_response" if RESPONSE_FIT else "handwise_policy")
if CONFIRMED_STUDENT:
    OUT = DATA / "verified_online"
if PACE:
    if not RESPONSE_FIT or ROLE_GATED or CONFIRMED_STUDENT or ACTIVE_PROBE:
        raise ValueError("Use --pace with the response model")
    from vision_pacing import pacing

    schedules = {h: pacing(h, PACE).windows for h in SEAT}
    OUT = DATA / ("paced_" + PACE.replace("+", "_"))
SCALE = np.array([0.0015] * 3 + [0.10] * 3, dtype="f")
WIDTH = 2 + 6 + 76 + 72 + 72 + 97


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(WIDTH, 40),
            torch.nn.Tanh(),
            torch.nn.Linear(40, 6),
            torch.nn.Tanh(),
        )
        torch.nn.init.zeros_(self.net[-2].weight)
        torch.nn.init.zeros_(self.net[-2].bias)

    def forward(self, x):
        return self.net(((x - self.center) / self.scale).clamp(-5, 5))

    def distribution(self, x):
        return torch.distributions.Normal(self(x), 0.17)


def measurement(env, observer, sensor, value, t):
    grid = env.trial.robot.tactile.grid(env.data)
    pressure = np.log1p((grid[::-1] if env.right else grid).ravel().clip(0, 80))
    # The existing observer stores the preceding sensor frame, including tactile grid.
    history = observer.history.rows
    change = pressure - history[max(0, len(history) - 3)][82:154]
    with torch.no_grad():
        hidden = study.actor.state(value).numpy()
    estimate = np.concatenate(observer.error)
    x = np.r_[
        float(env.right),
        t / 160,
        estimate / SCALE,
        sensor[:76],
        pressure,
        change,
        hidden,
    ].astype("f")
    assert len(x) == WIDTH
    return x, estimate


def target(env, estimate):
    gap, rotation = relative(env.data)
    truth = np.r_[gap, rotation]
    if env.right:
        truth *= np.array([1, -1, 1, -1, 1, -1])
    return ((truth - estimate) / SCALE).astype("f")


def init():
    global policy, replay_env, precision, offsets
    previous.initialize()
    previous.head.load_state_dict(frozen)
    policy = Policy().eval()
    offsets = np.load(DATA / "probe_offsets.npy") if ACTIVE_PROBE else None
    precision = None
    if PHASE_FIT:
        from vision_precision_fit import Precision

        with np.load(CALIBRATION) as f:
            precision = Precision(dict(f))
    replay_env = FixedEnv(study.shared, camera=False)


class Controller(previous.Closing):
    def __init__(self, h, kind):
        super().__init__(h, "specialist")
        self.kind = "reference" if ROLE_GATED and h == "right" else kind
        if ENCODER_SERVO and self.kind != "reference":
            self.install_servo()
        self.rotation_gain = 1.0
        self.pace = pacing(h, PACE) if PACE and kind != "unpaced" else None
        self.grip_context = []
        self.records = []
        self.labelled = []
        self.prefix = None
        self.probe = None
        if ACTIVE_PROBE and kind != "reference":
            from vision_alignment_probe import Probe

            self.probe = Probe(h, offsets)

    def record_grasp(self, env, sensor):
        if RESPONSE_FIT:
            from vision_precision_fit import grasp_reading

            grid = env.trial.robot.tactile.grid(env.data)
            self.grip_context.append(
                grasp_reading(sensor, grid[::-1] if env.right else grid)
            )

    def install_servo(self):
        from vision_alignment_servo import EncoderServo

        old = self.inner
        self.inner = EncoderServo(self.hand, previous.observers, alignment_observation)
        self.inner.__dict__.update(old.__dict__)
        self.inner.controller = self.inner
        self.term.inner = self.inner
        self.term.controller = self.inner

    def record(self, env, kin, sensor, value, phase, seat):
        if self.prefix is None and self.kind != "train":
            self.prefix = [
                int(env.ticks),
                float(env.caught),
                float(env.spilled),
                *sensor[:38].tolist(),
            ]
        super().record(env, kin, sensor, value, phase, seat)
        t = phase - seat
        if self.pace and self.kind == "reference" and self.gate.tick is not None:
            self.pace.consider(phase, self.inner.error, self.pressure)
        if self.kind == "reference" or self.gate.tick is None or not -164 <= t < 36:
            return
        x, estimate = measurement(env, self.inner, sensor, value, t)
        with torch.no_grad():
            z = torch.from_numpy(x.copy())
            if self.kind == "no_tactile_delta":
                z[156:228] = policy.center[156:228]
            action = (
                policy.distribution(z).sample() if self.kind == "train" else policy(z)
            ).numpy()
        sensor_input = z.numpy()[:228]
        if RESPONSE_FIT:
            from vision_alignment_response import inputs

            sensor_input = inputs(
                z.numpy(),
                kin.prev - sensor[:38],
                np.asarray(self.grip_context),
                sensor[76:],
            )
        prior = precision(sensor_input) if precision is not None else np.zeros(6, "f")
        retry = getattr(self, "reapproach", None)
        if retry is not None and retry.repeated and retry.alternative is not None:
            prior = 0.25 * prior + 0.75 * retry.alternative(z.numpy()[:228])
        if self.kind == "paced_teacher" and env.seat is None:
            residual = target(env, estimate)
            physical = estimate + SCALE * residual
            if (
                np.linalg.norm(physical[:3]) < 0.025
                and np.linalg.norm(physical[3:]) < 0.75
            ):
                self.labelled.append(
                    (x.copy(), (residual - prior).astype("f"), env.ticks)
                )
        if self.kind == "teacher_labels":
            self.labelled.append((x.copy(), target(env, estimate)))
        if self.kind == "sim_pose_diagnostic":
            action = target(env, estimate) - prior
        if self.kind == "train":
            residual = target(env, estimate)
            physical = estimate + SCALE * residual
            # The pre-seat estimator is trained only on in-range, unengaged cases.
            # Keep all sampled actions and their full returns for policy gradients.
            teach = (
                env.seat is None
                and np.linalg.norm(physical[:3]) < 0.025
                and np.linalg.norm(physical[3:]) < 0.75
            )
            self.records.append((x, action, residual - prior, len(env.samples), teach))
        limit = precision.limits[int(env.right)] if precision is not None else 1.0
        corrected = estimate + SCALE * (prior + action).clip(-limit, limit)
        if self.hand == "right" and self.rotation_gain != 1.0:
            corrected[3:] = estimate[3:] + self.rotation_gain * (
                corrected[3:] - estimate[3:]
            )
        if self.probe is not None:
            corrected += self.probe.bias()
        self.inner.error = (corrected[:3], corrected[3:])
        if self.pace:
            self.pace.consider(phase, self.inner.error, self.pressure)
        if ENCODER_SERVO:
            self.inner.observe_frame(sensor, x[84:156], t, corrected)


def run(pool, fn, jobs, guard):
    futures = {pool.submit(fn, j): i for i, j in enumerate(jobs)}
    res = [None] * len(jobs)
    while futures:
        done, _ = wait(futures, timeout=1, return_when=FIRST_COMPLETED)
        if time.monotonic() >= guard.next:
            par.allowed.clear()
            try:
                guard.check(True)
            finally:
                par.allowed.set()
        for f in done:
            res[futures.pop(f)] = f.result()
    return res


def save(path, obj):
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def archives():
    data = []
    for root, checks, tag in [
        (ROOT / "reference", ROOT / "replay", "reference"),
        (previous.OUT / "demonstrations", previous.OUT / "replay", "extra"),
    ] + [
        (d, previous.FOLDER / "train_replay" / d.name, d.name)
        for d in (previous.FOLDER / "train_demos").iterdir()
        if d.is_dir()
    ]:
        for meta in sorted(root.glob("*.json")):
            if not meta.stem.isdigit():
                continue
            item = load(meta)
            if item["scene"]["split"] != "train":
                continue
            check = load(checks / meta.name)
            if not check["passed"] or not check["physical_exact"]:
                continue
            data.append(
                (
                    meta.with_suffix(".npz"),
                    DATA / "labels" / (tag + "_" + meta.stem + ".npz"),
                )
            )
    return data


def audit_history():
    seeds = set()
    placements = set()
    for pattern, field in [
        ("protocol.json", "layouts"),
        ("locked_plan_*.json", "scenes"),
    ]:
        for file in DATA.rglob(pattern):
            plan = load(file)
            seeds.add(plan["seed"])
            placements.update(tuple(s["placement"]) for s in plan[field])
    return seeds, placements


