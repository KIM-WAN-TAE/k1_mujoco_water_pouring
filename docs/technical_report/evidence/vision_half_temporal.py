"""Temporal tactile PPO/DAPG evaluated against the fixed matched static experiment."""

import copy
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_half_match as m
from vision_half_match import (
    ROOT,
    D,
    Guard,
    atomic_json,
    credit,
    exp,
    hp,
    link,
    p,
    read,
    stream,
    torch,
)
from vision_touch_window import EXTRA, Window, changes

WIDTH = 196 + EXTRA


class Actor(p.Actor):
    def __init__(self):
        super().__init__()
        # Identical initial static path and minibatch RNG as the 196-input control.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            layer = torch.nn.Linear(WIDTH, 64)
            layer.weight.zero_()
            layer.weight[:, :196].copy_(self.encoder[0].weight)
            layer.bias.copy_(self.encoder[0].bias)
            self.encoder[0] = layer
        self.center = torch.zeros(WIDTH)
        self.scale = torch.ones(WIDTH)


class Student(hp.Student):
    def __init__(self, hand, train, variant):
        super().__init__(hand, train, variant)
        self.touch_window = Window(hand)

    def observe_transfer(self, env, sensor, value, phase, seat):
        super().observe_transfer(env, sensor, value, phase, seat)
        if env.ticks >= 1500:
            self.touch_window.add(env.ticks, env.trial.robot.tactile.grid(env.data))

    def action_features(self, env, t, sensor, g):
        static = super().action_features(env, t, sensor, g)
        assert np.array_equal(g, self.touch_window.frames[-1])
        delta = self.touch_window.value(env.ticks)
        return np.concatenate([static, delta])


class NoChange(Student):
    def action_features(self, *args):
        x = super().action_features(*args)
        x[196:] = 0.0
        return x


def init():
    hp.init()
    p.net = Actor().eval()
    p.Trial = Student


def work(args):
    role, job = args
    stream.SOURCE = "TIME_" + role.upper()
    stream.NEXT = 0
    p.Trial = NoChange if role.endswith("_off") else Student
    row = credit.run(job)
    assert not row["success"] or 75 <= row["caught_ml"] <= 85
    return row


def dataset(rows):
    bc = []
    expert = []
    for r in rows:
        assert (
            r["verified"]
            and r["split"] == "train"
            and r["success"]
            and 75 <= r["caught_ml"] <= 85
        )
        h = r["hand"]
        with (
            np.load(hp.BASE / r["file"]) as d,
            np.load(m.LAB / "labels" / (r["id"] + ".npz")) as z,
        ):
            assert str(z["sha256"]) == r["sha256"]
            ticks = d["observation_tick"]
            assert np.array_equal(ticks, np.arange(len(ticks)) * 4)
            ph = d["phase"][ticks] - p.SEAT[h]
            ix = np.where((ph >= -105) & (ph <= 27))[0]
            a = d["joint_target"]
            s = d["sensor"]
            g = d["tactile_n"]

            def static(indices, h=h, ph=ph, s=s, a=a, ticks=ticks, g=g):
                return np.stack(
                    [p.features(h, ph[i], s[i], a[ticks[i] - 1], g[i]) for i in indices]
                )

            x = np.c_[static(ix), changes(h, g, ix)]
            y = (a[ticks[ix] + 3] - a[ticks[ix] - 1]) / 0.012
            bc.append((x, y.clip(-3, 3)))
            if len(z["t"]):
                j = z["t"] // 4
                assert np.array_equal(ticks[j], z["t"]) and np.all(z["t"] <= r["seat"])
                np.testing.assert_allclose(static(j), z["x"], atol=2e-6, rtol=1e-6)
                expert.append(
                    (
                        np.c_[z["x"], changes(h, g, j)],
                        z["y"],
                        np.full(len(j), r["pair"]),
                    )
                )
    bx, by = map(np.concatenate, zip(*bc, strict=True))
    ex, ey, groups = map(np.concatenate, zip(*expert, strict=True))
    for z in (bx, by, ex, ey):
        assert np.isfinite(z).all()
    return (
        (torch.Tensor(bx), torch.Tensor(by)),
        (torch.Tensor(ex), torch.Tensor(ey)),
        groups,
    )


def diagnostic(expert, groups):
    x, y = [t.numpy().astype(float) for t in expert]
    folds = {
        k: i % 6
        for i, k in enumerate(
            np.random.default_rng(1216).permutation(np.unique(groups))
        )
    }
    out = {}
    for hand in ("left", "right"):
        ids = x[:, 0] == int(hand == "right")
        a, b, g = x[ids], y[ids], groups[ids]
        f = np.array([folds[k] for k in g])
        err = []
        for width in (196, WIDTH):
            pred = np.zeros_like(b)
            for fold in range(6):
                tr = f != fold
                z = a[:, 1:width]
                z = ((z - z[tr].mean(0)) / z[tr].std(0).clip(1e-4)).clip(-4, 4)
                mean = b[tr].mean(0)
                w = np.linalg.solve(
                    z[tr].T @ z[tr] + 0.2 * tr.sum() * np.eye(z.shape[1]),
                    z[tr].T @ (b[tr] - mean),
                )
                pred[~tr] = np.clip(z[~tr] @ w + mean, -1, 1)
            err.append(
                np.array(
                    [np.abs(pred[g == k] - b[g == k]).mean() for k in np.unique(g)]
                )
            )
        diff = err[1] - err[0]
        out[hand] = {
            "labels": len(g),
            "layouts": len(diff),
            "static_mae": err[0].mean(),
            "temporal_mae": err[1].mean(),
            "better": int((diff < 0).sum()),
            "delta_ci95": np.percentile(
                np.random.default_rng(1317).choice(diff, (10000, len(diff))).mean(1),
                [2.5, 97.5],
            ).tolist(),
        }
    return out


def effect(before, after):
    s = m.compare(before, after)
    return {
        "reference": s["ppo"],
        "temporal": s["dapg"],
        "gains": s["dapg_only"],
        "losses": s["ppo_only"],
        "delta_pp": s["delta_pp"],
        "paired_layout_ci95": s["paired_layout_ci95"],
    }


def sensitivity(actor, folder, rows):
    xs = []
    for r in rows:
        if r["n"]:
            with np.load(folder / f"{r['index']:03d}.npz") as z:
                xs.append(z["x"])
    x = torch.Tensor(np.concatenate(xs))
    assert x.shape[1] == WIDTH and torch.isfinite(x).all()
    off = x.clone()
    off[:, 196:] = 0.0
    with torch.no_grad():
        shift = (actor(x)[0] - actor(off)[0]).abs().mean(1)
        assert torch.isfinite(shift).all() and shift.max() > 0
    return {
        "actions": len(x),
        "changed_input": int((x[:, 196:].abs().sum(1) > 0).sum()),
        "changed_output": int((shift > 1e-7).sum()),
        "mean_abs_shift": float(shift.mean()),
        "by_hand": [float(shift[x[:, 0] == v].mean()) for v in (0, 1)],
    }


def save_model(model, path):
    if path.exists():
        assert m.check_weights(model, path)
    else:
        exp.save(path, model.state_dict())


def main():
    assert D.name == "half_temporal"
    torch.set_num_threads(1)
    torch.manual_seed(751407)
    guard = Guard(D.name)
    guard.file = D / "resources.jsonl"
    guard.check(True)
    rows = read(m.BASE / "plan.json")["demos"]
    dev, test = [
        read(ROOT / (name + ".json"))["jobs"] for name in ("development", "independent")
    ]
    assert len(rows) == 96 and len(dev) == 48 and len(test) == 240
    tr = {tuple(r["placement"]) for r in rows}
    dv, te = [{tuple(j["scene"]["placement"]) for j in jobs} for jobs in (dev, test)]
    assert not tr & dv and not tr & te and not dv & te
    static = ROOT / "half_match"
    spec = {
        "inputs": WIDTH,
        "lags_ms": [40, 120],
        "frames_hz": 25,
        "source": link.digest(m.BASE / "plan.json"),
        "development": link.digest(ROOT / "development.json"),
        "test": link.digest(ROOT / "independent.json"),
        "code": {
            f: link.digest(Path(f))
            for f in [
                "vision_half_temporal.py",
                "vision_touch_window.py",
                "vision_mirror_ppo.py",
                "vision_half_match.py",
            ]
        },
        "seed": 751407,
        "updates": 3,
        "mode": 0,
        "episodes": 36,
        "selection": "complete, right, seat, earliest on dev",
        "comparisons": "static retrained control and same weights with raw changes zeroed; no promotion",
    }
    if (D / "protocol.json").exists():
        assert read(D / "protocol.json") == spec
    else:
        atomic_json(D / "protocol.json", spec)
    for h in ("left", "right"):
        shutil.copyfile(m.BASE / (h + "_volume.npz"), D / (h + "_volume.npz"))
    bc, expert, groups = dataset(rows)
    cv = diagnostic(expert, groups)
    atomic_json(D / "diagnostic.json", cv)
    print("offline grouped diagnostic", cv, flush=True)
    warm, _ = p.warm(rows, actor_factory=Actor, examples=bc)
    save_model(warm, D / "warm.pt")
    ctx = link.setup()
    models = {k: copy.deepcopy(warm) for k in m.ARMS}
    examples = {"ppo": bc, "dapg": expert}

    def prepare(k, stage, jobs, train=False, off=False):
        state = copy.deepcopy(models[k].state_dict())
        role = k + ("_off" if off else "")
        return [(role, (role + "_" + stage, j, train, state, 0)) for j in jobs]

    scores = {}
    best = {}
    # Leave enough GPU headroom for the pre-existing evaluation and interactive viewer.
    while True:
        guard.check(True)
        sample = json.loads(guard.file.read_text().splitlines()[-1])
        if (
            sample["gpu_free_mib"] > 7600 + 500 * int(os.environ["WORKERS"])
            and sample["available_gib"] > 21
        ):
            break
        time.sleep(5)
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), initializer=init, mp_context=ctx
    ) as pool:

        def run(groups):
            m.run(pool, guard, m.interleave(groups), worker=work)

        for n in range(3):
            js = m.train_jobs(rows, n)
            stage = f"train_{n:02}"
            run([prepare(k, stage, js, True) for k in (m.ARMS if n else ["ppo"])])
            stats = {}
            for k in m.ARMS:
                folder = D / ((k if n else "ppo") + "_" + stage)
                batch = m.training_rows(folder, 36)
                assert all(
                    j["scene"]["hand"] == r["hand"]
                    and j["scene"]["placement"] == r["placement"]
                    and j["pair"] == r["pair"]
                    for j, r in zip(js, batch, strict=True)
                )
                if not n:
                    ref = m.training_rows(m.BASE / "train_00", 36)
                    assert all(
                        a["full_hash"] == b["full_hash"]
                        for a, b in zip(batch, ref, strict=True)
                    )
                stats[k] = m.train_alg(k, models[k], examples[k], folder, batch, n)
                stats[k]["temporal"] = sensitivity(models[k], folder, batch)
                save_model(models[k], D / f"{k}_{n:02}.pt")
            atomic_json(D / f"update_{n:02}.json", stats)
            print("update", n, stats, flush=True)
            stage = f"dev_{n:02}"
            run([prepare(k, stage, dev) for k in m.ARMS])
            scores[n] = {}
            for k in m.ARMS:
                report = m.training_rows(D / (k + "_" + stage), 48)
                cached = (
                    m.BASE / stage
                    if k == "ppo" and n < 2
                    else static / (k + "_" + stage)
                )
                scores[n][k] = effect(m.training_rows(cached, 48), report)
                score = m.summary(report)
                if k not in best or hp.rank(score) > hp.rank(best[k]["score"]):
                    best[k] = {"n": n, "score": score}
            atomic_json(D / "development_scores.json", scores)
            print("dev", n, scores[n], flush=True)
        atomic_json(D / "selected.json", best)
        for k in m.ARMS:
            models[k].load_state_dict(link.read_pt(D / f"{k}_{best[k]['n']:02d}.pt"))
        run([prepare(k, "dev", dev, off=True) for k in m.ARMS])
        ablation = {
            k: effect(
                m.training_rows(D / (k + "_off_dev"), 48),
                m.training_rows(D / f"{k}_dev_{best[k]['n']:02d}", 48),
            )
            for k in m.ARMS
        }
        atomic_json(D / "ablation.json", ablation)
        run([prepare(k, "test", test) for k in m.ARMS])
        result = {}
        for k in m.ARMS:
            baseline = m.training_rows(static / (k + "_test"), 240)
            temporal = m.training_rows(D / (k + "_test"), 240)
            result[k] = effect(baseline, temporal)
            result[k]["exceeds_previous_best"] = result[k]["temporal"][
                "complete"
            ] > max(17, result[k]["reference"]["complete"])
        atomic_json(D / "comparison.json", result)
        print("independent", result, flush=True)


if __name__ == "__main__":
    main()
