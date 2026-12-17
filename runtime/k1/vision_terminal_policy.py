"""A demonstration-initialized categorical terminal policy trained on physical rollout returns."""

import json
from pathlib import Path

import numpy as np

from vision_guard import atomic_json

MODES = ["nominal", "gentle", "turn", "unload"]


def design(x, cfg):
    a = np.asarray(x, dtype=float)
    q = ((a[..., 1:] - cfg["center"]) / cfg["scale"]).clip(-2, 2)
    side = a[..., 0]
    return np.stack(
        [1 - side, side, *[0.18 * v for v in np.moveaxis(q, -1, 0)]], axis=-1
    )


def select(cfg, features):
    return MODES[int(np.argmax(design(features, cfg) @ cfg["weights"]))]


