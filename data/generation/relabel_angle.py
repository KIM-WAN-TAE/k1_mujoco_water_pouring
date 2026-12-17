"""Recompute DAPG residual targets on the original, verified right-hand teacher actions."""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vision_half_dapg_labels as labels
import vision_half_joint as j
from vision_angle_fit import DATA
from vision_angle_student import Corrected, configure
from vision_half_match import ROOT, D, Guard, atomic_json, exp, link, p, read, torch
from vision_origin_audit import truth


class Shadow(Corrected):
    def correct(self, env, sensor, history):
        n = len(self.actions)
        super().correct(env, sensor, history)
        if len(self.actions) > n and env.seat is None:
            x, u, _, _ = self.actions[-1]
            assert not u.any()
            err = np.concatenate(truth(env)) - np.concatenate(self.inner.error)
            self.examples.append(
                (
                    x[:196].copy(),
                    np.clip(err / p.UNIT, -1.0, 1.0).astype("f"),
                    env.ticks,
                )
            )


def init():
    labels.init()
    configure()
    p.net = j.Actor().eval()
    p.net.load_state_dict(link.read_pt(ROOT / "half_joint/warm.pt"))
    labels.Shadow = Shadow


def work(r):
    assert r["hand"] == "right" and r["split"] == "train"
    count = labels.extract(r)
    f = r["id"] + ".npz"
    with np.load(D / "labels" / f) as z, np.load(j.m.LAB / "labels" / f) as old:
        assert np.array_equal(old["t"], z["t"])
        np.testing.assert_array_equal(old["x"], z["x"])
        np.testing.assert_array_equal(old["y"][:, :3], z["y"][:, :3])
        return count, int((abs(z["y"][:, 3:] - old["y"][:, 3:]) > 1e-6).any(1).sum())


def main():
    assert D.name == "half_angle_labels"
    torch.set_num_threads(1)
    guard = Guard(D.name)
    guard.file = D / "resources.jsonl"
    guard.check(True)
    assert (DATA / "fit.json").exists()
    rows = [r for r in read(j.m.BASE / "plan.json")["demos"] if r["hand"] == "right"]
    assert len(rows) == 48
    for h in ("left", "right"):
        shutil.copyfile(j.m.BASE / (h + "_volume.npz"), D / (h + "_volume.npz"))
    (D / "labels").mkdir(exist_ok=True)
    ctx = link.setup()
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), initializer=init, mp_context=ctx
    ) as pool:
        results = exp.run(pool, work, rows, guard)
    atomic_json(
        D / "complete.json",
        {
            "episodes": len(results),
            "labels": sum(n for n, _ in results),
            "angular_targets_updated": sum(k for _, k in results),
            "calibration": link.digest(DATA / "calibration.npz"),
        },
    )


if __name__ == "__main__":
    main()
