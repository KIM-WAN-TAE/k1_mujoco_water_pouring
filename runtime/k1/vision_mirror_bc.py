"""Supervise the relative wrist target of a sensor-only MLP from matched successes."""
import os,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from vision_fixed import FixedEnv, flip
from vision_guard import atomic_json
ROOT=Path(os.environ['O'])/'fix'
BASE=ROOT/'mirrored'
RL=ROOT/'mirror_policy'
RL.mkdir(parents=True, exist_ok=True)
def read(p):return json.loads(p.read_text())
