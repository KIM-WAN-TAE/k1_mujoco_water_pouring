"""Continuous DAPG with one shared policy, a rigid torso and balanced left/right trials."""

import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vision_curriculum as curriculum
import vision_improve as core
import vision_parallel_train as par
from vision_fixed import FixedEnv, fixed_model
from vision_grasp import grasp_summary
from vision_guard import Guard, atomic_json
from vision_improve import (
    Feedback,
    log,
    quality,
    random_scene,
    read,
    save,
    torch,
    update,
)
from vision_residual import Residual, anchors, update_fine
from vision_touch import RUN, WIDTH
from vision_wide_data import BASE, OUT, design
from water_scene import CENTER

par.ROOT = core.OUT = RUN
N = 18
SIDES = ("left", "right")


def models(staged=True, chain=True):
    calibration = json.loads((OUT / "grasp_calibration.json").read_text())
    recovery = json.loads((OUT / "recovery_calibration.json").read_text())
    for hand in SIDES:
        assert recovery[hand]["sources"] == calibration[hand]["sources"] and recovery[
            hand
        ]["ticks"] == [350, 360, 370, 380]
        calibration[hand]["recheck"] = np.asarray(recovery[hand]["ref"])
    old = dict(np.load(BASE / "motion.npz"))
    left = old["weights"].copy()
    extra = np.load(OUT / "left.npz")["weights"]
    # Both left-hand sets share an identical decoder, independent of dataset ID.
    left[: len(extra)] = 0.5 * (left[: len(extra)] + extra)
    return {
        hand: dict(
            old,
            weights=w,
            wide_camera=True,
            right=hand == "right",
            staged=staged,
            chain=chain,
            tactile=True,
            calibration=calibration[hand],
        )
        for hand, w in zip(SIDES, [left, np.load(OUT / "right.npz")["weights"]])
    }


def signature():
    h = hashlib.sha256()
    for path in [
        BASE / "motion.npz",
        OUT / "left.npz",
        OUT / "right.npz",
        OUT / "splits.json",
        OUT / "touch_teacher.npz",
        OUT / "grasp_calibration.json",
    ]:
        h.update(path.read_bytes())
    return h.hexdigest()


def teachers(params):
    parts = []
    for name in ["base", *SIDES]:
        m = params["right" if name == "right" else "left"]
        path = BASE / "teacher.npz" if name == "base" else OUT / (name + "_teacher.npz")
        with np.load(OUT / "touch_teacher.npz") as tactile:
            touch = tactile[name]
            index = tactile["base_indices"] if name == "base" else slice(None)
        with np.load(path) as d:
            obs, layout, phase, y = [
                d[k][index] for k in ["observations", "layout", "phase", "labels"]
            ]
        x = core.features(obs, layout, phase, m)
        if name == "right":
            x[:, 508] = -1
        x = np.concatenate([x, touch], axis=1)
        labels = []
        for idx in np.array_split(np.arange(len(phase)), 64):
            pred = np.einsum(
                "bi,bij->bj", design(layout[idx]), m["weights"][phase[idx]]
            )
            labels.append((y[idx] - pred) / par.base_scale(phase[idx]))
        u = np.clip(np.concatenate(labels), -0.85, 0.85).astype(np.float32)
        # The two left sources together have the same sampling mass as the right source.
        parts.extend(
            [(torch.from_numpy(x), torch.from_numpy(u))] * (2 if name == "right" else 1)
        )
    return tuple(torch.cat(k) for k in zip(*parts))


def initialize():
    global env, actor
    env = FixedEnv(shared_model)
    actor = (Residual() if specialize else Feedback(WIDTH)).eval()


def run(job):
    weights, scene, seed, train, video, scale = job
    torch.manual_seed(seed)
    actor.load_state_dict(weights)
    return execute(env, actor, scene, params, par.Gate(), train, video, scale)


def execute(
    env,
    policy,
    scene,
    constants,
    guard,
    train=False,
    video=False,
    scale=1.0,
    study=None,
):
    hand = scene["hand"]
    env.right = hand == "right"
    core.action_scale = lambda t: par.base_scale(t) * par.gain(t) * scale
    branches = [] if train and scene.get("task") == "full" else None
    path, r = core.episode(
        env,
        policy,
        scene,
        constants[hand],
        guard,
        explore=train,
        video=video,
        branches=branches,
        study=study,
    )
    world = np.array(scene["placement"]).reshape(2, 2)
    if env.right:
        world[:, 1] = 2 * CENTER - world[:, 1]
    r.update(
        hand=hand,
        domain=scene["domain"],
        world_xy=world.ravel().tolist(),
        waist_yaw_rad=0.0,
        fixed_pose_verified=True,
    )
    return ([path] + (branches or []) if train else None), r


def datasets():
    rows = json.loads((OUT / "splits.json").read_text())
    for r in rows:
        r["placement"] = r["placement"][:4]
    train = {
        s: [r for r in rows if r["split"] == "train" and r["hand"] == s] for s in SIDES
    }
    val = [r for r in rows if r["split"] == "val"]
    assert len(val) == 18 and [len(train[s]) for s in SIDES] == [60, 30]
    assert len({tuple(r["placement"]) for r in rows}) == 108
    return train, val


def sample(rng, tr, side, level):
    return random_scene(rng, tr[side], level) | {"hand": side, "domain": "random"}


def remember(bank, jobs, reports):
    # Replay starts only, always collect new actions under the current policy.
    for s, r in zip(jobs, reports):
        if r["task"] != "full" or r["success"]:
            continue
        s = {k: v for k, v in s.items() if k not in ("task", "level", "disturbance")}
        b = bank[s["hand"]]
        if r["disturbance"] is not None:
            hard = b.setdefault("recover", [])
            hard = [
                x
                for x in hard
                if x["scene"]["id"] != s["id"] or x["disturbance"] != r["disturbance"]
            ]
            if not (r["grasp"]["steady_recheck"] and r["grasp"]["retained"]):
                hard.append({"scene": s, "disturbance": r["disturbance"]})
            b["recover"] = hard[-36:]
        kind = "seat" if r["seat"] is not None else "aim"
        if kind == "aim" and r["release_step"] is None:
            continue
        for k in ("seat", "aim"):
            b[k] = [a for a in b[k] if a["id"] != s["id"]]
        b[kind] = (b[kind] + [s])[-48:]


def summary(rows):
    return {k: quality([r for r in rows if r["hand"] == k]) for k in SIDES}


def paired_score(clean, stress):
    # Protect physical outcomes and break ties by the number of stable, precise grips.
    focus = []
    if "results" in clean and "recovered_and_retained" in clean["grasp"]:
        focus = [
            sum(d["grasp"]["recovered_and_retained"] for d in (clean, stress)),
            sum(
                r["alignment"]["best_three_tick_score"]
                for d in (clean, stress)
                for r in d["results"]
            ),
        ]
    return (
        clean["ranking"][:5]
        + stress["ranking"][:5]
        + [
            sum(d["grasp"]["precise_and_retained"] for d in (clean, stress)),
            *focus,
            clean["ranking"][-1] + stress["ranking"][-1],
        ]
    )


def compare_starts(policy, teacher, guard, pool, val, sig):
    report = {}
    for name in ("fresh", "transfer"):
        if name == "transfer":
            old = torch.load(
                OUT / "pre_tactile" / "best.pt", map_location="cpu", weights_only=True
            )
            assert old["controller_version"] == 4 and old["waist_locked"]
            state = old["actor"]
            state["model.0.weight"] = torch.nn.functional.pad(
                state["model.0.weight"], (0, WIDTH)
            )
            policy.load_state_dict(state)
        # Equal sample order, equal BC epochs, same physical controller and hidden errors.
        torch.manual_seed(2051)
        loss = core.clone(policy, teacher, guard)
        save(
            name,
            {
                "actor": policy.state_dict(),
                "origin": name,
                "signature": sig,
                "controller_version": 5,
                "waist_locked": True,
            },
        )
        row = {"bc_loss": loss}
        with torch.no_grad():
            obs = teacher[0][::13]
            muted = obs.clone()
            muted[:, 523:] = 0
            row["mean_abs_action_change"] = float(
                (policy(obs) - policy(muted)).abs().mean()
            )
            assert row["mean_abs_action_change"] > 0
        for mode, jobs in (
            ("validation", val),
            ("stress", curriculum.matched_stress(val)),
        ):
            _, results = par.run_batch(
                pool, guard, policy, jobs, name + "_" + mode, 0, 0, worker=run
            )
            assert all(
                r["touch"]["enabled"]
                and r["fixed_pose_verified"]
                and not r["exploration"]
                and r["start_tick"] == 0
                for r in results
            )
            row[mode] = {"ranking": quality(results), "grasp": grasp_summary(results)}
            atomic_json(
                RUN / (name + "_" + mode + ".json"), dict(**row[mode], results=results)
            )
        row["paired"] = paired_score(row["validation"], row["stress"])
        report[name] = row
        atomic_json(RUN / "initialization.json", report)
        print("evaluated", name, row, flush=True)
    winner = max(("fresh", "transfer"), key=lambda n: report[n]["paired"])
    policy.load_state_dict(read(winner)["actor"])
    report["selected"] = winner
    atomic_json(RUN / "initialization.json", report)
    return winner


def main():
    global shared_model, params, specialize
    specialize = False
    residual_start = None
    RUN.mkdir(exist_ok=True)
    ctx = mp.get_context("fork")
    par.allowed = ctx.Event()
    par.allowed.set()
    guard = Guard("wide")
    guard.check(True)
    train, val = datasets()
    params = models()
    catalog = curriculum.load_catalog(train)
    progress = curriculum.init_progress()
    sig = signature()
    torch.manual_seed(917)
    rng = np.random.default_rng(7117237)
    policy = Feedback(WIDTH)
    bank = {s: {"seat": [], "aim": []} for s in SIDES}
    fresh = not (RUN / "last.pt").exists()
    if fresh:
        origin = "fresh"
        it = steps = stale = 0
        stage = "validation"
    else:
        src = read("last")
        if src["signature"] != sig:
            raise ValueError("Dataset or decoder changed")
        if src["controller_version"] == 6:
            specialize = True
            policy = Residual()
            residual_start = src["residual_start"]
        policy.load_state_dict(src["actor"])
        it, steps, stale, stage, bank = [
            src[k] for k in ["iteration", "steps", "stale", "next_stage", "bank"]
        ]
        rng.bit_generator.state = json.loads(src["numpy_state"])
        torch.set_rng_state(src["torch_state"])
        assert src["controller_version"] in (5, 6)
        if not specialize and (RUN / "residual_start.pt").exists():
            frozen = read("residual_start")
            assert (
                stage == "train"
                and frozen["iteration"] == it
                and frozen["signature"] == sig
                and frozen["waist_locked"]
            )
            policy = Residual()
            missing, unexpected = policy.load_state_dict(frozen["actor"], strict=False)
            assert set(missing) == {"fine.weight", "fine.bias"} and not unexpected
            residual_start = it
            specialize = True
            stale = 0
            print("Frozen base. Starting six-axis residual NPG at", it, flush=True)
        progress = src["curriculum"]
        origin = src["origin"]
        if not src.get("focus"):
            stale = 0
            for hand in SIDES:
                progress[hand]["align"] = curriculum.init_progress()[hand]["align"]
            print("Starting alignment and recovery focus from", it, flush=True)

    def checkpoint():
        return {
            "actor": policy.state_dict(),
            "focus": True,
            "signature": sig,
            "iteration": it,
            "steps": steps,
            "stale": stale,
            "next_stage": stage,
            "bank": bank,
            "numpy_state": json.dumps(rng.bit_generator.state),
            "torch_state": torch.get_rng_state(),
            "waist_locked": True,
            "curriculum": progress,
            "controller_version": 6 if specialize else 5,
            "residual_start": residual_start,
            "origin": origin,
        }

    shared_model = fixed_model()
    print("fixed base and waist", N, "workers", it, stage, flush=True)
    with ProcessPoolExecutor(N, mp_context=ctx, initializer=initialize) as pool:
        # Fork before Adam creates optimizer state or a renderer is initialized.
        pool.submit(time.time).result()
        teacher = teachers(params)
        if specialize:
            teacher = anchors(policy, teacher)
            if it == residual_start and not (RUN / "residual_best.pt").exists():
                ref = json.loads((RUN / "validation_latest.json").read_text())
                assert ref["iteration"] == it
                save(
                    "residual_best",
                    dict(**checkpoint(), paired=ref["paired"], ranking=ref["ranking"]),
                )
        if fresh:
            origin = compare_starts(policy, teacher, guard, pool, val, sig)
            torch.manual_seed(51917)
            save("bc", checkpoint())
        save("last", checkpoint())
        while True:
            if stage in ("validation", "unseen"):
                live = stage == "unseen"
                test_rng = np.random.default_rng(96381000 + it)
                jobs = (
                    [
                        sample(test_rng, train, s, 0.9)
                        for _ in range(N // 2)
                        for s in SIDES
                    ]
                    if live
                    else val
                )
                _, results = par.run_batch(
                    pool, guard, policy, jobs, stage, it, steps, videos=True, worker=run
                )
                assert all(
                    r["task"] == "full"
                    and r["start_tick"] == 0
                    and not r["started_seated"]
                    and not r["exploration"]
                    for r in results
                )
                ranking = quality(results)
                report = {
                    "iteration": it,
                    "ranking": ranking,
                    "controller_version": 6 if specialize else 5,
                    "residual_start": residual_start,
                    "origin": origin,
                    "focus": True,
                    "hands": summary(results),
                    "grasp": grasp_summary(results),
                    "results": results,
                }
                if not live:
                    _, stress = par.run_batch(
                        pool,
                        guard,
                        policy,
                        curriculum.matched_stress(val),
                        "stress",
                        it,
                        steps,
                        videos=True,
                        worker=run,
                    )
                    assert all(
                        a["id"] == b["id"]
                        and a["world_xy"] == b["world_xy"]
                        and b["disturbance"]
                        and not b["exploration"]
                        and not b["continuation"]
                        and b["start_tick"] == 0
                        for a, b in zip(results, stress)
                    )
                    robustness = quality(stress)
                    comparison = {
                        "iteration": it,
                        "ranking": robustness,
                        "hands": summary(stress),
                        "grasp": grasp_summary(stress),
                        "results": stress,
                    }
                    atomic_json(RUN / "stress_latest.json", comparison)
                    log("stress", comparison)
                    report["stress"] = {
                        "ranking": robustness,
                        "grasp": comparison["grasp"],
                    }
                    # First protect nominal physical milestones, then choose by paired robustness.
                    paired = paired_score(report, comparison)
                    old = read("best") if (RUN / "best.pt").exists() else None
                    if old is None:
                        win = True
                    elif old.get("focus"):
                        win = paired > old["paired"]
                    else:
                        # Older versions lack recovery and 30 ms scores. Compare common outcomes.
                        win = paired[:11] >= old["paired"][:11]
                    if specialize:
                        candidate = read("residual_best")
                        report["residual_promoted"] = paired > candidate["paired"]
                        if report["residual_promoted"]:
                            save(
                                "residual_best",
                                dict(**checkpoint(), paired=paired, ranking=ranking),
                            )
                            stale = 0
                    report["paired"] = paired
                    report["promoted"] = win
                    if win:
                        stale = 0
                        save(
                            "best", dict(**checkpoint(), ranking=ranking, paired=paired)
                        )
                        atomic_json(RUN / "best_stress.json", comparison)
                        atomic_json(RUN / "best.json", report)
                    elif not report.get("residual_promoted"):
                        stale += 1
                if live:
                    # Same unseen layouts, independent error vectors. Never used to choose or update weights.
                    errors = curriculum.matched_stress(jobs, seed=20371000 + it)
                    for mode in (
                        ["unseen_stress", "muted"]
                        if it % 12 == 0
                        else ["unseen_stress"]
                    ):
                        test = (
                            errors
                            if mode == "unseen_stress"
                            else [j | {"mute_touch": True} for j in errors]
                        )
                        _, probe = par.run_batch(
                            pool, guard, policy, test, mode, it, steps, worker=run
                        )
                        assert all(
                            a["world_xy"] == b["world_xy"]
                            and b["touch"]["enabled"] == (mode != "muted")
                            and b["start_tick"] == 0
                            and not b["exploration"]
                            and not b["continuation"]
                            and b["disturbance"] == j["disturbance"]
                            for a, b, j in zip(results, probe, errors)
                        )
                        stats = {
                            "iteration": it,
                            "ranking": quality(probe),
                            "grasp": grasp_summary(probe),
                            "results": probe,
                        }
                        atomic_json(RUN / (mode + "_latest.json"), stats)
                        if not it:
                            atomic_json(RUN / (mode + "_initial.json"), stats)
                        log(mode, stats)
                if it == 0:
                    atomic_json(RUN / (stage + "_initial.json"), report)
                atomic_json(RUN / (stage + "_latest.json"), report)
                log(stage, report)
                print(stage, "ranking", ranking, report["hands"], flush=True)
                if live and stale >= 3:
                    policy.load_state_dict(
                        read("residual_best" if specialize else "best")["actor"]
                    )
                    stale = 0
                stage = "train" if live else "unseen"
                save("last", checkpoint())
                continue
            it += 1
            jobs = curriculum.batch(rng, train, bank, progress, catalog, it, sample)
            paths, stats = par.run_batch(
                pool, guard, policy, jobs, "train", it, steps, worker=run
            )
            guard.check(True)
            assert all(
                r["steps"] == r["end_tick"] - r["start_tick"]
                and r["started_seated"] == (r["task"] == "seal")
                and r["fixed_pose_verified"]
                for r in stats
            )
            full = [r for r in stats if r["task"] == "full"]
            retries = [r["retry"] for r in full if "retry" in r]
            regrips = [r["recovery_retry"] for r in full if "recovery_retry" in r]
            assert len(full) == curriculum.COUNT["full"] and len(paths) == 18
            assert all(
                len(seq) == 1 + int("retry" in r) + int("recovery_retry" in r)
                for seq, r in zip(paths, stats)
            )
            flat = [p for seq in paths for p in seq]
            tasks = [
                tag
                for r in stats
                for tag in (
                    [r["task"]]
                    + (["retry"] if "retry" in r else [])
                    + (["recovery"] if "recovery_retry" in r else [])
                )
            ]
            if specialize:
                result = update_fine(
                    policy, flat, teacher, it - residual_start - 1, tasks
                )
                frozen = read("residual_start")["actor"]
                assert all(
                    torch.equal(v, policy.state_dict()[k]) for k, v in frozen.items()
                )
            else:
                result = update(policy, flat, teacher, it - 1, tasks)
            curriculum.advance(progress, stats)
            remember(bank, jobs, stats)
            steps += sum(r["steps"] for r in stats + retries + regrips)
            row = {
                "iteration": it,
                "steps": steps,
                "update": result,
                "rollouts": stats,
                "residual_start": residual_start,
                "focus": True,
                "recovery_practice": {
                    "count": len(regrips),
                    "steps": sum(r["steps"] for r in regrips),
                    "recovered": sum(r["grasp"]["recovered"] for r in regrips),
                },
                "recovery_bank": {s: len(bank[s].get("recover", [])) for s in SIDES},
                "first_attempts": {
                    kind: grasp_summary(
                        [r for r in full if bool(r["disturbance"]) == perturbed]
                    )
                    for kind, perturbed in [("clean", False), ("perturbed", True)]
                },
                "retries": {
                    "count": len(retries),
                    "new_seats": sum(r["new_seat"] for r in retries),
                    "closed": sum(r["closed"] is not None for r in retries),
                    "success": sum(r["success"] for r in retries),
                    "steps": sum(r["steps"] for r in retries),
                },
                "hands": summary([r for r in stats if r["task"] == "full"]),
                "curriculum": curriculum.summarize(stats),
                "levels": {
                    s: {k: p["level"] for k, p in group.items()}
                    for s, group in progress.items()
                },
                "ts": time.time(),
            }
            atomic_json(RUN / "train_latest.json", row)
            log("train", row)
            stage = "validation" if it % 3 == 0 else "train"
            save("last", checkpoint())
            print("step", it, steps, result, flush=True)
            time.sleep(1)


if __name__ == "__main__":
    main()
