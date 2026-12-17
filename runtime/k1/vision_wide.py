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


