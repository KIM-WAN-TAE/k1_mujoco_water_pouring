"""Synchronized 40/120 ms histories of measured joints and finger normal loads."""

from collections import deque

import numpy as np

LAGS = (1, 3)
STATIC = 196
JOINT_END = STATIC + 38 * len(LAGS)
WIDTH = JOINT_END + 8 * len(LAGS)


def measurements(hand, sensors, grids):
    q = np.asarray(sensors, dtype=np.float32)[:, :38]
    g = np.asarray(grids, dtype=np.float64)
    if hand == "right":
        g = g[:, ::-1, :, :, ::-1]
    elif hand != "left":
        raise ValueError(hand)
    assert len(q) == len(g)
    load = np.log1p(g.reshape(len(q), 8, 9).sum(2))
    return q, load


def deltas(q, load, ids):
    ids = np.asarray(ids, dtype=int)
    assert len(q) == len(load) and (ids >= 0).all()
    parts = []
    for series in (q, load):
        for lag in LAGS:
            prior = np.where(ids >= lag, ids - lag, ids)
            parts.append(series[ids] - series[prior])
    return np.concatenate(parts, axis=-1).astype(np.float32)


class History:
    def __init__(self, hand):
        self.hand = hand
        self.frames = deque(maxlen=1 + max(LAGS))
        self.last = None

    def add(self, tick, sensor, grid):
        if self.last is not None and tick != self.last + 4:
            self.frames.clear()
        self.frames.append((sensor[:38].copy(), grid.copy()))
        self.last = tick

    def value(self, tick, sensor, grid):
        assert tick == self.last and len(self.frames) == 1 + max(LAGS)
        assert np.array_equal(sensor[:38], self.frames[-1][0]) and np.array_equal(
            grid, self.frames[-1][1]
        )
        q, load = measurements(self.hand, *zip(*self.frames, strict=True))
        return deltas(q, load, [len(q) - 1])[0]
