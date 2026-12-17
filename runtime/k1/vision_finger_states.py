"""Reproducible post-seat MuJoCo starts for the cap-hand finger specialist."""

import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import mujoco as mj
import numpy as np

from vision_alignment_dapg import run
from vision_continuation import Snapshot
from vision_fixed import FixedEnv
from vision_paced_status import ROOT
from vision_pacing import CLOSE
from vision_station import Guard, atomic_json, fixed_model, load, par, store_npz

OUT = ROOT / "finger_ppo"
CACHE = OUT / "states_v2"
RECS = ROOT / "data/recordings"
FLAG = mj.mjtState.mjSTATE_INTEGRATION


