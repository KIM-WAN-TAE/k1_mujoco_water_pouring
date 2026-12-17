"""Causal fingertip features shared by 100 Hz demonstrations and the 25 Hz actor."""

import json

import numpy as np

from vision_guard import Guard, atomic_json
from vision_search import ROOT
from vision_wide_data import BASE, OUT, WIDE, flip

RUN = OUT / "tactile"
WIDTH = 16


def encode(force, previous):
    # Compress large normal loads, preserve zero contact. N, not raw image intensity.
    f = np.log1p(np.clip(force, 0, 80))
    p = np.log1p(np.clip(previous, 0, 80))
    return np.concatenate([f / 2, (f - p) / 2], axis=-1).astype(np.float32)


def observe(env, clock):
    # Physical hands -> bottle hand, cap hand. A sensor never reveals the contact partner.
    force = env.trial.robot.tactile.forces(env.data)
    force = (force[::-1] if env.right else force).reshape(8).copy()
    if not np.isfinite(force).all():
        raise FloatingPointError("non-finite HX4 reading")
    x = encode(force, getattr(clock, "last_force", force))
    clock.last_force = force
    return x, force


def approach_trim(right):
    """Fixed IK offset fitted on train scenes, expressed in the canonical hand frame."""
    mm = (
        [[-0.20, -0.95, 0.06], [0, 0.40, 0.14]]
        if right
        else [[-0.20, -0.95, 0.05], [-0.20, 0.43, 0.05]]
    )
    return np.c_[np.array(mm) * 0.001, np.zeros((2, 3))]
