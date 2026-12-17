"""Parallel on-policy recovery with matched counterfactual first corrections."""

import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack

import numpy as np

import vision_active_recovery as ar
import vision_contact_train as t
import vision_level_cycle as cycle
import vision_prelevel as level
import vision_vector as vector
from vision_contact_train import (
    Guard,
    atomic_json,
    calibrate,
    exp,
    link,
    load,
    panel,
    policy,
    run,
    torch,
)

ADAPT = "--finger-level" in sys.argv
VECTOR = "--vector" in sys.argv or ADAPT
OUT = link.ROOT / ("vector_v4" if VECTOR else "active_v3")
SEED = 385706


def configure(weights):
    if "level" in weights:
        if not isinstance(ar.actor, vector.VectorPolicy):
            ar.actor = vector.VectorPolicy(ar.WIDTH + 6).eval()
        level.net.load_state_dict(weights["level"])
        if ADAPT:
            level.wrist_reference.load_state_dict(weights["wrist"])
            level.strategy = weights["strategy"]
    elif isinstance(ar.actor, vector.VectorPolicy):
        ar.actor = ar.policy().eval()
    ar.actor.load_state_dict(weights["actor"])
    ar.explorer.load_state_dict(weights["explorer"])
    ar.models = weights["estimate"]


