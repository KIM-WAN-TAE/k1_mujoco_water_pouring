"""Cross-fit motion-dependent contact errors from training examples only."""

from pathlib import Path
import os, json
import numpy as np
from vision_guard import atomic_json

ROOT = Path(os.environ["O"]) / "fix"
F = ROOT / "mirror_calibration"
F.mkdir(parents=True, exist_ok=True)
SCALE = np.array([1.0, 1.0, 1.0, 40.0, 40.0, 40.0])


def get_input(x, history):
    # tactile force, tracking error, velocity, independent filtered innovations at two rates
    a = np.r_[x[:63], x[135:211], x[-6:]]
    if not history:
        history.extend([a.copy(), a.copy(), a.copy()])
    b, c, old = history
    c = 0.15 * a + 0.85 * c
    b = 0.50 * a + 0.50 * b
    history[:] = [b, c, a]
    return np.r_[a, b, c, a - b, b - c, a - old, x[63:135], x[211:-6]]


def predict(weights, feature):
    v = (feature[weights["cols"]] - weights["center"]) / weights["std"]
    k = weights["kind"]
    return (
        np.clip(v, -3.5, 3.5) @ weights["w"]
        + weights["bias"]
        + k * feature[139:145] * SCALE
    ) * 0.001


