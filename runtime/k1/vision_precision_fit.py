"""Calibrate signed six-axis alignment from local linear sensor models around approach phases."""

import argparse

import numpy as np

from vision_alignment_dapg import DATA, SCALE, archives, atomic_json, load

GRASP_TICKS = (340, 716, 788, 1512)


def grasp_reading(sensor, grid):
    return np.r_[sensor[:38], np.log1p(grid.reshape(8, 9).sum(1))].astype("f")


PHASES = np.arange(-160, 47, 10, dtype=float)


class Precision:
    def __init__(self, models):
        self.models = models
        self.limits = models.get("limits", np.ones(2))

    @staticmethod
    def features(x):
        # Existing pose, measured joints and velocities, pressure and pressure change.
        return x[..., 2:]

    def __call__(self, x):
        phase = x[1] * 160
        hand = int(x[0])
        i = int(np.clip(np.searchsorted(PHASES, phase) - 1, 0, len(PHASES) - 2))
        blend = np.clip((phase - PHASES[i]) / 10, 0, 1)
        predictions = []
        for j in (i, i + 1):
            mean, scale, weights, bias = [
                self.models[k][hand, j] for k in ("mean", "scale", "weights", "bias")
            ]
            z = ((self.features(x) - mean) / scale).clip(-8, 8)
            predictions.append(z @ weights + bias)
        return np.clip(
            (1 - blend) * predictions[0] + blend * predictions[1],
            -self.limits[hand],
            self.limits[hand],
        )


