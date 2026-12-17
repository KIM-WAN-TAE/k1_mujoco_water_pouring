"""Collect residual angle labels on training layouts only, with the unchanged joint-load student."""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_half_joint as j
from vision_half_match import (
    ROOT,
    D,
    Guard,
    atomic_json,
    exp,
    link,
    p,
    read,
    stream,
    torch,
)
from vision_origin_audit import truth

OLD = ROOT / "half_joint"


def angle_features(c, env, sensor, t, estimate):
    grid = env.trial.robot.tactile.grid(env.data)
    x = c.action_features(env, t, sensor, grid)
    return np.r_[x, estimate, float(c.reapproach.retries), c.inner.neck_axis].astype(
        "f"
    )


class Collector(j.Student):
    def __init__(self, *args):
        super().__init__(*args)
        self.samples = []

    def correct(self, env, sensor, history):
        super().correct(env, sensor, history)
        t = int(round(history[0] * 100))
        if -95 <= t <= 27 and not self.inner.engaged and env.seat is None:
            estimate = np.concatenate(self.inner.error)
            x = angle_features(self, env, sensor, t, estimate)
            target = np.concatenate(truth(env))
            self.samples.append((x, target, env.ticks))


def init():
    j.init()
    p.net.load_state_dict(link.read_pt(OLD / "warm.pt"))
    assert not torch.count_nonzero(p.net.mean.weight) and not torch.count_nonzero(
        p.net.mean.bias
    )
    stream.SOURCE = None


def collect(r):
    f = D / "train_angles" / (r["id"] + ".npz")
    assert (
        r["split"] == r["scene"]["split"] == "train"
        and r["hand"] == "right"
        and r["verified"]
    )
    if f.exists():
        with np.load(f) as z:
            assert str(z["sha256"]) == r["sha256"]
            return len(z["x"])
    torch.manual_seed(r["policy_seed"])
    c = Collector("right", False, 0)
    raw, _ = exp.previous.execute(r["scene"], c, capture=c.capture)
    a = c.result(r["scene"], raw)
    if c.samples:
        x, y, t = map(np.stack, zip(*c.samples, strict=True))
    else:
        x = np.empty((0, 298), "f")
        y = np.empty((0, 6))
        t = np.empty(0, int)
    assert x.shape == (len(t), 298) and np.isfinite(x).all() and np.isfinite(y).all()
    with f.with_suffix(".tmp").open("wb") as out:
        np.savez(
            out,
            x=x,
            y=y,
            t=t,
            pair=r["pair"],
            sha256=r["sha256"],
            seat=-1 if a["seat"] is None else a["seat"],
        )
    f.with_suffix(".tmp").replace(f)
    print(r["id"], len(t), a["seat"], flush=True)
    return len(t)


def main():
    assert D.name == "half_angle_data"
    torch.set_num_threads(1)
    guard = Guard(D.name)
    guard.file = D / "resources.jsonl"
    guard.check(True)
    rows = [r for r in read(j.m.BASE / "plan.json")["demos"] if r["hand"] == "right"]
    assert len(rows) == len({r["pair"] for r in rows}) == 48
    for h in ("left", "right"):
        shutil.copyfile(OLD / (h + "_volume.npz"), D / (h + "_volume.npz"))
    (D / "train_angles").mkdir(exist_ok=True)
    ctx = link.setup()
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), initializer=init, mp_context=ctx
    ) as pool:
        counts = exp.run(pool, collect, rows, guard)
    atomic_json(
        D / "collected.json",
        {
            "episodes": len(counts),
            "nonempty": sum(n > 0 for n in counts),
            "labels": sum(counts),
            "code": link.digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main()
