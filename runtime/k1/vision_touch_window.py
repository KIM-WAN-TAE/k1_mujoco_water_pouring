"""Causal pressure changes at 25 Hz, identical for saved and live finger grids."""

from collections import deque

import numpy as np

LAGS = (1, 3)
EXTRA = 8 * 5 * len(LAGS)
XY = np.stack(np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]), axis=-1).reshape(9, 2)
MIN_LOAD = 0.05  # N, suppress unstable centroids on almost unloaded fingers


def changes(hand, frames, indices):
    """frames are physical sensor readings, never warped motion phases."""
    grid = np.asarray(frames, dtype=np.float64)
    if hand == "right":
        grid = grid[:, ::-1, :, :, ::-1]
    elif hand != "left":
        raise ValueError(hand)
    grid = grid.reshape(len(grid), 8, 9)
    load = grid.sum(-1)
    contact = load >= MIN_LOAD
    pressure = grid / load.clip(MIN_LOAD)[..., None]
    center = pressure @ XY
    i = np.asarray(indices, dtype=int)
    parts = []
    for lag in LAGS:
        j = np.maximum(i - lag, 0)
        sustained = contact[i] & contact[j]
        delta = np.log1p(load[i]) - np.log1p(load[j])
        move = (center[i] - center[j]) * sustained[..., None]
        redistributed = 0.5 * np.abs(pressure[i] - pressure[j]).sum(-1) * sustained
        edge = contact[i].astype(float) - contact[j]
        part = np.concatenate(
            [delta[..., None], move, redistributed[..., None], edge[..., None]], axis=-1
        )
        # If a full lag is unavailable, report no change for this lag.
        parts.append(np.where((i >= lag)[:, None, None], part, 0.0).reshape(len(i), 40))
    return np.concatenate(parts, axis=-1).astype("f")


class Window:
    def __init__(self, hand):
        self.hand = hand
        self.frames = deque(maxlen=max(LAGS) + 1)
        self.tick = None

    def add(self, tick, g):
        if self.tick is not None and tick != self.tick + 4:
            self.frames.clear()
        self.frames.append(g.copy())
        self.tick = tick

    def value(self, tick):
        assert self.tick == tick and self.frames
        return changes(self.hand, self.frames, [len(self.frames) - 1])[0]
