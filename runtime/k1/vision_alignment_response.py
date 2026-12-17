"""Estimate the cap pose error from motor tracking, grasp history, pressure and head-camera features."""

import numpy as np

from vision_alignment_dapg import DATA, SCALE, archives
from vision_precision_fit import GRASP_TICKS, PHASES, Precision, grasp_reading
from vision_station import atomic_json, load


def inputs(x, motor, history, rgb):
    # Coarse red/blue and brightness in the station area, in the canonical head frame.
    image = rgb.reshape(9, 16, 3)[2:8, 4:12].reshape(3, 2, 4, 2, 3).mean((1, 3))
    visual = np.stack((image[..., 0] - image[..., 2], image.mean(-1)), axis=-1).ravel()
    # Measurements at the first stable grasp, both sides of opening, and after pouring.
    grasp = history.reshape(4, 46)
    grip = np.r_[grasp[1], grasp[2] - grasp[1], grasp[3] - grasp[0]]
    return np.r_[x[:228], motor, grip, visual].astype("f")


