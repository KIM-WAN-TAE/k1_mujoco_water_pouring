"""Recollect synchronized command, camera, joint and pressure traces at the new speed."""

import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vision_alignment_dapg as train
import vision_station_replay as replay
from vision_station import (
    ROOT,
    Capture,
    Guard,
    atomic_json,
    load,
    par,
    store_npz,
    torch,
)

BASE = train.OUT / "data"
RECORD = BASE / "recordings"
CHECKS = BASE / "replay"
LABELS = BASE / "labels"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


