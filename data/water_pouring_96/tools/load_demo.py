"""Load measured sensor inputs and commands. Ground-truth scene labels stay outside the policy."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def episodes():
    return json.loads((ROOT / "manifest.json").read_text())["files"]


def load(episode_id, physical=False, check_hash=True):
    row = next(r for r in episodes() if r["id"] == episode_id)
    names = json.loads((ROOT / "joints.json").read_text())
    file = ROOT / row["file"]
    if check_hash:
        h = hashlib.sha256()
        with file.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != row["sha256"]:
            raise ValueError("Trajectory checksum mismatch")
    with np.load(file, allow_pickle=False) as f:
        tick = f["observation_tick"]
        sensor = f["sensor"]
        target = f["joint_target"]
        rgb = f["head_rgb"]
        tactile = f["tactile_n"]
        phase = f["phase"]
    q = sensor[:, :38]
    v = sensor[:, 38:76]
    if row["hand"] == "right":
        if physical:

            def mirror(x):
                return x[..., names["permutation"]] * np.asarray(
                    names["sign"], dtype=x.dtype
                )

            q, v, target = map(mirror, (q, v, target))
            rgb = rgb[:, :, ::-1, :].copy()
        else:
            tactile = tactile[:, ::-1, :, :, ::-1].copy()
    prev = target[np.maximum(tick - 1, 0)].copy()
    prev[0] = q[0]
    return {
        "tick": tick,
        "q": q,
        "v": v,
        "previous_target": prev,
        "tactile_n": tactile,
        "head_rgb": rgb,
        "phase": phase,
        "joint_target": target,
    }


if __name__ == "__main__":
    import sys

    key = sys.argv[1] if len(sys.argv) > 1 else episodes()[0]["id"]
    print(key, {k: a.shape for k, a in load(key).items()})
