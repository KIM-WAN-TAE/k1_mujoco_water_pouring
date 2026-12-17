"""Base and cap-pose feedback used by the retained station controllers."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, wait
from shutil import copyfile

import numpy as np
from scipy.spatial.transform import Rotation

from vision_active_touch import MeasuredEnv
from vision_curriculum import matched_stress
from vision_residual import restore_actor
from vision_station import (
    ROOT,
    Guard,
    atomic_json,
    core,
    fixed_model,
    load,
    par,
    store_npz,
    torch,
)
from vision_station_train import station_models
from vision_touch_feedback import encode_input
from water_contact import relative

OUT = ROOT / "rotation_study"
LIMIT = np.array([0.010, 0.65])


def clamp_group(v):
    return v / np.maximum(1, np.linalg.norm(v, axis=1) / LIMIT)[:, None]


class Control:
    def __init__(self, mode, hand):
        if mode not in ("base", "pose"):
            raise ValueError(f"Unsupported rotation mode {mode!r}; expected 'base' or 'pose'")
        self.mode = mode
        self.hand = hand
        self.controller = self
        self.extra = np.zeros((2, 3))
        self.rows = []
        self.stop = False

    def record(self, env, kin, sensor, value, phase, seat):
        t = phase - seat
        if self.mode == "base" or not -164 <= t < 58:
            return
        x = encode_input(actor, env, kin, sensor, value, phase, seat)
        self.rows.append((x.copy(), self.extra.copy()))

    def apply(self, t, base):
        if self.mode == "base" or t < -160 or t >= 64:
            return base
        if self.mode == "pose":
            gap, rv = relative(env.data)
            if env.right:
                gap *= np.array([1, -1, 1])
                rv *= np.array([-1, 1, -1])
            if env.seat is not None:
                self.stop = True
            if not self.stop and t < 50:
                if self.mode == "pose" and t >= -95:
                    # Follow a gradual axial approach while correcting lateral offset.
                    if not hasattr(self, "height"):
                        self.height = max(0, gap[2])
                    desired = self.height * np.clip((-t - 25) / 70, 0, 1)
                    self.extra[0] += np.clip(
                        0.085 * (np.array([0.0, 0.0, desired]) - gap), -0.0005, 0.0005
                    )
                inc = np.clip(-0.073 * rv, -0.012, 0.012)
                self.extra[1] = (
                    Rotation.from_rotvec(inc) * Rotation.from_rotvec(self.extra[1])
                ).as_rotvec()
                self.extra = clamp_group(self.extra)
        fade = np.clip((64 - t) / 15, 0, 1)
        return base + self.extra * fade


def final_turn(hand, phase, kin, command, amplitude=0.20):
    from vision_residual import pivot

    close = 2438 if hand == "left" else 2760
    # Extend the terminal tightening stroke before the reference opens the hand.
    ramp = np.clip((phase - (close - 65)) / 63, 0, 1)
    release = np.clip((close + 32 - phase) / 32, 0, 1)
    gain = ramp * ramp * (3 - 2 * ramp) * release * release * (3 - 2 * release)
    if not gain:
        return command
    offset = np.array(params[hand]["calibration"]["ref"][1], float)
    if hand == "right":
        offset[1] *= -1
    sign = -1 if hand == "left" else 1
    return pivot(
        command,
        kin.R[1],
        offset,
        gain * np.array([[0.0, 0.0, -0.0005], [0, 0, amplitude * sign]]),
    )


def init():
    global env, actor
    env = MeasuredEnv(shared)
    actor = restore_actor(checkpoint)
    core.action_scale = lambda t: par.base_scale(t) * par.gain(t)


