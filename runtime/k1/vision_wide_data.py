"""Read only selected episodes. Represent both hands in the torso's canonical frame."""

import json

import cv2
import numpy as np

from test_ikea_peanut_mix import MIRROR
from vision_guard import Guard, atomic_json
from vision_motion import BASE, JointEnv, Kinematics, design, detect, records

WIDE = BASE.parent.parent / "hx4_wide_v1"
OUT = BASE / "wide"
OUT.mkdir(parents=True, exist_ok=True)
# 5 proximal arm joints for each arm, followed by wrist and fingers on each side.
PERM = np.r_[5:10, 0:5, 24:38, 10:24]
SIGN = np.tile([1, -1, -1, 1, -1], 2).tolist() + [1, -1, *MIRROR] * 2
SIGN = np.array(SIGN, dtype=np.float32)
assert np.all(PERM[PERM] == np.arange(38)) and np.all(SIGN[PERM] * SIGN == 1)


def flip(x):
    return x[..., PERM] * SIGN


