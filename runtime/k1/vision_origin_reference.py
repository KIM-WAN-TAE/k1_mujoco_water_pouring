"""Calibrate hand-specific trajectories at the actual paced phases, using train only."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from vision_fixed import FixedEnv
from vision_grasp import frames, offsets
from vision_origin_audit import (
    OUT,
    SEED,
    Guard,
    atomic_json,
    exp,
    link,
    load,
    pool_data,
)
from vision_station import SEAT, par, store_npz

BASE = link.ROOT / "data"
MARKS = np.r_[
    np.arange(64, 241, 4),
    340,
    360,
    380,
    560,
    716,
    788,
    840,
    900,
    1000,
    1100,
    1200,
    1252,
    1300,
    1396,
    1500,
    1560,
    1590,
]


def geometry(env, ids):
    palm, body = ids
    d = env.data
    ori = d.xmat[palm].reshape(2, 3, 3).transpose(0, 2, 1) @ d.xmat[body].reshape(
        2, 3, 3
    )
    return offsets(d, ids), ori


