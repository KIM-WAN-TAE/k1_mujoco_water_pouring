"""Bounded parallel DAPG with validation-based checkpointing and independent probes."""

import hashlib
import json
import multiprocessing as mp
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np

import vision_improve as core
from vision_improve import (
    BASE,
    Feedback,
    Guard,
    JointEnv,
    atomic_json,
    episode,
    log,
    quality,
    random_scene,
    read,
    records,
    save,
    torch,
    training_set,
    update,
)

ROOT = BASE / "parallel"
ROOT.mkdir(parents=True, exist_ok=True)
core.OUT = ROOT
WORKERS = 3
VERSION = 2
# Reduce the amplitude of exploration at the first precision grip. Allow larger
# corrections during the return and re-engagement segment. Blend over 0.5 s.
base_scale = core.action_scale


def gain(t):
    return np.interp(
        t,
        [0, 800, 900, 1400, 1510, 1750, 1800, 2750],
        [0.02, 0.02, 0.055, 0.055, 0.27, 0.48, 0.48, 0.48],
    )


class Gate:
    def check(self, force=False):
        if not allowed.is_set():
            allowed.wait()


