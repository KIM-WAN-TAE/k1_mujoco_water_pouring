"""Scripted IK demonstration policy and Hand DAPG-style trajectory recording."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from environment import DT, HORIZON, ParallelPour, normalize_action
from scene import LEFT_GRIP, NECK, RIGHT_GRIP, RIM, TABLE


def lerp(a, b, tick, start, finish):
    t = np.clip((tick-start)/(finish-start), 0., 1.)
    alpha = t*t*(3.-2.*t)
    return a + alpha*(b-a)










