"""Hand-specific tactile gate calibrated on archived training responses only."""

import json
import os
from pathlib import Path

import numpy as np

from vision_contact_calibrate import decision
from vision_origin_audit import REF, atomic_json, link, torch
from vision_station import store_npz


def inputs(x):
    x = np.asarray(x)
    # Velocities, target errors, pad forces and their changes. Never use the simulator seat flag.
    return np.concatenate(
        [x[..., 40:], abs(x[..., 40:116]), abs(x[..., 124:])], axis=-1
    )


def infer(model, response):
    a = ((inputs(response) - model["center"]) / model["scale"]).clip(-4, 4)
    if a.ndim == 1:
        a = a[None]
    z = np.tanh(a @ model["w1"] + model["b1"]) @ model["w2"] + model["b2"]
    return (1 / (1 + np.exp(-z.clip(-30, 30)))).mean(0).reshape(-1)


