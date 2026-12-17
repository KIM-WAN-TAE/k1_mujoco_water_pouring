"""Retrain the two matched RL policies with the right-bottle angular correction."""

import copy
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_angle_student as angle
import vision_half_joint as joint
import vision_half_match as m
from vision_angle_fit import DATA
from vision_half_match import ROOT, D, Guard, atomic_json, hp, link, p, read, torch

PREV = ROOT / "half_joint"
LABELS = ROOT / "half_angle_labels"


def examples(rows):
    bc, (x, old), _ = joint.dataset(rows)
    labels = []
    for r in rows:
        folder = LABELS if r["hand"] == "right" else m.LAB
        with np.load(folder / "labels" / (r["id"] + ".npz")) as z:
            assert str(z["sha256"]) == r["sha256"]
            labels.append(z["y"])
    y = torch.tensor(np.concatenate(labels), dtype=torch.float32)
    assert len(x) == len(y) == 527 and torch.equal(y[:, :3], old[:, :3])
    assert torch.equal(y[x[:, 0] == 0], old[x[:, 0] == 0]) and not torch.equal(y, old)
    return bc, (x, y)


def summary(rows):
    return {
        **m.summary(rows),
        "contact": sum(r["windows"]["contact"] >= 3 for r in rows),
        "angle": sum(r["windows"]["angle_contact"] >= 3 for r in rows),
        "position": sum(r["windows"]["position_contact"] >= 3 for r in rows),
    }


def right_report(before, after):
    a = [s for s in before if s["hand"] == "right"]
    b = [s for s in after if s["hand"] == "right"]
    assert len(a) == len(b) == 24
    for r, s in zip(a, b, strict=True):
        assert all(
            r[k] == s[k] for k in ("placement", "hand", "stress", "entry", "split")
        )
    return {
        "before": summary(a),
        "after": summary(b),
        "gains": sum(
            not r["success"] and s["success"] for r, s in zip(a, b, strict=True)
        ),
        "losses": sum(
            r["success"] and not s["success"] for r, s in zip(a, b, strict=True)
        ),
    }


def main():
    assert D.name == "half_angle"
    torch.set_num_threads(1)
    torch.manual_seed(751407)
    guard = Guard(D.name)
    guard.file = D / "resources.jsonl"
    guard.check(True)
    lab = read(LABELS / "complete.json")
    assert lab["episodes"] == 48 and lab["calibration"] == link.digest(
        DATA / "calibration.npz"
    )
    rows = read(m.BASE / "plan.json")["demos"]
    dev, test = [
        read(ROOT / (s + ".json"))["jobs"] for s in ("development", "independent")
    ]
    assert len(rows) == 96 and len(dev) == 48 and len(test) == 240
    tr = {tuple(r["placement"]) for r in rows}
    dv, te = [{tuple(j["scene"]["placement"]) for j in jobs} for jobs in (dev, test)]
    assert not tr & dv and not tr & te and not dv & te
    for h in ("left", "right"):
        shutil.copyfile(PREV / (h + "_volume.npz"), D / (h + "_volume.npz"))
    spec = {
        "updates": 3,
        "seed": 751407,
        "mode": 0,
        "episodes_per_batch": 36,
        "labels": lab,
        "selection": "most complete, most right, most seated, earliest on 48 development cases",
        "baseline": "joint load first update and 17/240 independent benchmark; no automatic replacement",
        "hashes": {
            f.name: link.digest(f)
            for f in [
                Path(__file__),
                Path(angle.__file__),
                Path("vision_angle_fit.py"),
                Path("vision_angle_collect.py"),
                Path(joint.__file__),
                m.BASE / "plan.json",
                ROOT / "development.json",
                ROOT / "independent.json",
                PREV / "warm.pt",
            ]
        },
    }
    from policy.common.paths import PROJECT
    spec["curated_code"] = {
        str(f.relative_to(PROJECT)): link.digest(f)
        for subdir in ("policy", "runtime/k1", "data/generation", "simulation/core")
        for f in sorted((PROJECT / subdir).glob("**/*.py"))
        if "__pycache__" not in f.parts
    }
    if (D / "protocol.json").exists():
        assert read(D / "protocol.json") == spec
    else:
        atomic_json(D / "protocol.json", spec)
    bc, expert = examples(rows)
    warm, _ = p.warm(rows, actor_factory=joint.Actor, examples=bc)
    assert m.check_weights(warm, PREV / "warm.pt")
    joint.prior.save_model(warm, D / "warm.pt")
    ctx = link.setup()
    models = {k: copy.deepcopy(warm) for k in m.ARMS}
    demos = {"ppo": bc, "dapg": expert}

    def jobs(k, stage, js, train=False, state=None):
        state = copy.deepcopy(models[k].state_dict()) if state is None else state
        return [(k, (k + "_" + stage, j, train, state, 0)) for j in js]

    best = {}
    scores = {}
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), initializer=angle.init, mp_context=ctx
    ) as pool:

        def run(groups):
            m.run(pool, guard, m.interleave(groups), worker=angle.work)

        # Frozen pre-change policies isolate the effect of the new angle estimator.
        right = [
            dict(j, index=i)
            for i, j in enumerate(j for j in dev if j["scene"]["hand"] == "right")
        ]
        probes = [
            jobs(k, "probe", right, state=link.read_pt(PREV / f"{k}_00.pt"))
            for k in m.ARMS
        ]
        run([*probes, jobs("ppo", "train_00", m.train_jobs(rows, 0), True)])
        isolated = {
            k: right_report(
                m.training_rows(PREV / f"{k}_dev_00", 48),
                m.training_rows(D / f"{k}_probe", 24),
            )
            for k in m.ARMS
        }
        atomic_json(D / "angle_only.json", isolated)
        print("frozen probe", isolated, flush=True)
        for n in range(3):
            stage = f"train_{n:02}"
            js = m.train_jobs(rows, n)
            if n:
                run([jobs(k, stage, js, True) for k in m.ARMS])
            stats = {}
            for k in m.ARMS:
                folder = D / f"{k if n else 'ppo'}_{stage}"
                batch = m.training_rows(folder, 36)
                assert all(
                    j["scene"]["hand"] == r["hand"]
                    and j["scene"]["placement"] == r["placement"]
                    and j["pair"] == r["pair"]
                    for j, r in zip(js, batch, strict=True)
                )
                if not n:
                    old = m.training_rows(PREV / "ppo_train_00", 36)
                    assert all(
                        r["full_hash"] == s["full_hash"]
                        for r, s in zip(batch, old, strict=True)
                        if r["hand"] == "left"
                    )
                stats[k] = m.train_alg(k, models[k], demos[k], folder, batch, n)
                stats[k]["sensitivity"] = joint.sensitivity(models[k], folder, batch)
                joint.prior.save_model(models[k], D / f"{k}_{n:02}.pt")
            atomic_json(D / f"update_{n:02}.json", stats)
            print("update", n, stats, flush=True)
            stage = f"dev_{n:02}"
            run([jobs(k, stage, dev) for k in m.ARMS])
            scores[n] = {}
            for k in m.ARMS:
                report = m.training_rows(D / f"{k}_{stage}", 48)
                prev = m.training_rows(PREV / f"{k}_dev_00", 48)
                score = summary(report)
                diff = joint.paired(prev, report)
                scores[n][k] = {
                    "score": score,
                    "right": right_report(prev, report),
                    "delta_pp_vs_joint00": diff["delta_pp"],
                    "ci95": diff["paired_layout_ci95"],
                }
                if k not in best or hp.rank(score) > hp.rank(best[k]["score"]):
                    best[k] = {"n": n, "score": score}
            atomic_json(D / "development_scores.json", scores)
            print("dev", n, scores[n], flush=True)
        atomic_json(D / "selected.json", best)
        for k in m.ARMS:
            models[k].load_state_dict(link.read_pt(D / f"{k}_{best[k]['n']:02}.pt"))
        run([jobs(k, "test", test) for k in m.ARMS])
        out = {}
        for k in m.ARMS:
            report = m.training_rows(D / f"{k}_test", 240)
            score = summary(report)
            out[k] = {
                "score": score,
                "above_17": score["complete"] > 17,
                "right": summary([r for r in report if r["hand"] == "right"]),
                "vs_half_policy": joint.paired(
                    m.training_rows(m.BASE / "test", 240), report
                ),
            }
        atomic_json(D / "comparison.json", out)
        print("independent", out, flush=True)


if __name__ == "__main__":
    main()
