"""Infer mechanical engagement at the end of a closing attempt from hand response."""

import numpy as np

from vision_alignment_dapg import DATA, archives
from vision_station import SEAT, atomic_json, load, torch


def features(hand, t, sensor, target_error, grid, old):
    pressure = np.log1p(grid.reshape(8, 9).sum(1))
    return np.r_[
        float(hand == "right"),
        t / 64,
        sensor[:76],
        target_error,
        pressure,
        pressure - old,
    ].astype("f")


