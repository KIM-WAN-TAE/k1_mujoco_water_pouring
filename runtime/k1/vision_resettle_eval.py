"""Paired fresh MuJoCo evaluations, with held-out placements and no optimizer."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_origin_rollouts as roll
import vision_resettle as repair
from vision_origin_audit import OUT, Guard, atomic_json, exp, link, torch, truth
from vision_origin_reference import geometry
from vision_origin_rollouts import compact
from vision_resettle_pose import transforms
from vision_resettle_tracking import Tracking
from vision_station import store_npz

O = Path(os.environ["O"])
D = O / "fix" / os.environ["PANEL"]
D.mkdir(exist_ok=True, parents=True)
F = OUT / "last.pt"


def init():
    global ck
    repair.initialize()
    ck = link.read_pt(F)
    roll.student.load_state_dict(ck["student"])


