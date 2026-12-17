"""Level the cap normal relative to the estimated neck axis before final descent."""

import numpy as np
from scipy.spatial.transform import Rotation

from vision_residual import pivot
from vision_station import torch

NO_LEVEL = -3
MAX_HOLD = 64
# Approach readiness only. Physical seating keeps its 0.012 rad criterion.
TOLERANCE = np.radians(1.25)
net = None


WRIST_ONLY = -4
FINGER_ONLY = -5
strategy = {}
# The Cartesian action has six wrist coordinates per hand, followed by 12
# finger angles. JointEnv instead has seven arm coordinates per hand.
FINGER_CMD = np.array([24, 25, 27, 28])
wrist_reference = None


