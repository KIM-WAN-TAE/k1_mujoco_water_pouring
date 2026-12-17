"""Continuous fixed-station DAPG, with complete resets for training and validation."""

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vision_active_touch import MeasuredEnv
from vision_curriculum import matched_stress
from vision_grasp import disturbance
from vision_residual import Residual, anchors, update_fine
from vision_station import (
    HANDS,
    ROOT,
    Guard,
    Station,
    atomic_json,
    core,
    fixed_model,
    load,
    models,
    par,
    read,
    signature,
    torch,
)
from vision_station_data import summary
from vision_wide import sample

TRAIN = ROOT / "training"
TRAIN.mkdir(parents=True, exist_ok=True)


def station_models(audit):
    m = models()
    for h in HANDS:
        path = Station(h, audit["selected"][h])
        assert path.source == audit["role_sources"][h]
        m[h]["closing_path"] = path
    return m


