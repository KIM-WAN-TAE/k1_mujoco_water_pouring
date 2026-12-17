"""Infer the six-dimensional correction targets on verified training demonstrations only."""

import os, time, shutil, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import vision_halfcup_policy as hp
from vision_halfcup_policy import p, D, ROOT, exp, torch, Guard, atomic_json, link, read
from vision_origin_audit import truth
from vision_fixed import flip
from vision_station import SEAT
from vision_resettle import StudentTrial

BASE = ROOT / "half_policy"
OUT = D / "labels"


class Finished(Exception):
    pass


def init():
    hp.init()
    p.net.load_state_dict(link.read_pt(BASE / "warm.pt"))
    assert (
        torch.count_nonzero(p.net.mean.weight) == 0
        and torch.count_nonzero(p.net.mean.bias) == 0
    )
    e = exp.study.env

    def use_sensors():
        if e.ticks % 4:
            return None
        k = e.ticks // 4
        s = saved[k]
        q = e.data.qpos[e.qidx]
        np.testing.assert_allclose(
            flip(q) if e.right else q, s[:38], atol=2e-5, rtol=1.0e-6
        )
        return s

    e.observe = use_sensors


class Shadow(hp.Student):
    def correct(self, env, sensor, history):
        n = len(self.actions)
        super().correct(env, sensor, history)
        if len(self.actions) > n and env.seat is None:
            x, u, _, _ = self.actions[-1]
            assert not u.any()
            # The zero output warm policy leaves the same pre-action estimate as at deployment.
            err = np.concatenate(truth(env)) - np.concatenate(self.inner.error)
            self.examples.append(
                (x.copy(), np.clip(err / p.UNIT, -1, 1).astype("f"), env.ticks)
            )


def extract(row):
    global saved
    assert (
        row["split"] == "train"
        and row["verified"]
        and row["success"]
        and 75 <= row["caught_ml"] <= 85
    )
    dest = OUT / (row["id"] + ".npz")
    if dest.exists():
        with np.load(dest) as z:
            assert str(z["sha256"]) == row["sha256"]
            return len(z["x"])
    with np.load(hp.BASE / row["file"]) as demo:
        cmds = demo["joint_target"]
        saved = demo["sensor"]
        phases = demo["phase"]
    env = exp.study.env
    ctrl = Shadow(row["hand"], False, 0)
    ctrl.examples = []
    ctrl.pace.cut = row["cut"]

    # Run an independent sensor observer on teacher commands; physical motion is teacher-forced.
    def force(t, phase, sensor, x, u, nominal, command, target):
        if t > row["seat"]:
            assert env.seat == row["seat"]
            raise Finished()
        target[:] = cmds[t]
        StudentTrial.capture(ctrl, t, phase, sensor, x, u, nominal, command, target)

    torch.manual_seed(row["policy_seed"])
    try:
        exp.previous.execute(row["scene"], ctrl, capture=force)
    except Finished:
        pass
    else:
        raise RuntimeError((row["id"], env.ticks, row["seat"]))
    examples = ctrl.examples
    x = np.array([a[0] for a in examples], dtype="f").reshape(-1, 196)
    y = np.array([a[1] for a in examples], dtype="f").reshape(-1, 6)
    t = np.array([a[2] for a in examples], dtype=int)
    assert np.isfinite(x).all() and np.isfinite(y).all() and np.all(t <= row["seat"])
    with dest.with_suffix(".temp").open("wb") as f:
        np.savez(f, x=x, y=y, t=t, phase=phases[t], sha256=row["sha256"])
    dest.with_suffix(".temp").replace(dest)
    print(row["id"], len(x), "verified seat", env.seat, flush=True)
    return len(x)


def main():
    assert D.name == "half_dapg"
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    for s in ("left_volume.npz", "right_volume.npz", "warm.pt", "bc.json"):
        shutil.copyfile(BASE / s, D / s)
    rows = read(BASE / "plan.json")["demos"]
    guard = Guard("half_label")
    guard.file = D / "label_resources.jsonl"
    guard.check(True)
    ctx = link.setup()
    with ProcessPoolExecutor(
        int(os.getenv("WORKERS", "2")), initializer=init, mp_context=ctx
    ) as pool:
        counts = exp.run(pool, extract, rows[: int(os.getenv("COUNT", "96"))], guard)
    atomic_json(
        D / "labels.json",
        dict(
            episodes=len(counts),
            nonempty=sum(n > 0 for n in counts),
            samples=sum(counts),
        ),
    )


if __name__ == "__main__":
    main()
