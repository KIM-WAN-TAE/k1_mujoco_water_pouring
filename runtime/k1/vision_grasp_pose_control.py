"""Learn object-to-palm transforms on the verified training recordings."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, wait

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import vision_seat_rotation as study
from vision_fixed import FixedEnv, flip
from vision_station import (
    ROOT,
    SEAT,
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

DIR = study.OUT / "grasp_pose"


def geometry(hand, sensor, tactile, t):
    q = sensor[:38]
    physical = flip(q) if hand == "right" else q
    kdata.qpos[env.qidx] = physical
    mj.mj_kinematics(env.model, kdata)
    sides = ("right", "left") if hand == "right" else ("left", "right")
    palms = [kdata.body(s + "_palm_tcp") for s in sides]
    xyz = np.stack([p.xpos for p in palms])
    rot = np.stack([p.xmat.reshape(3, 3) for p in palms])
    grid = tactile.reshape(8, 9)
    f = np.log1p(grid.clip(0, 80))
    z = np.r_[
        np.log1p(grid.sum(1).clip(0, 80)),
        f.ravel(),
        q,
        sensor[38:76],
        np.exp(-0.5 * ((t - np.arange(-160, 65, 25)) / 23) ** 2),
    ]
    return xyz, rot, z


class GraspFeedback:
    def __init__(self, hand):
        self.hand = hand
        self.controller = self
        self.extra = np.zeros((2, 3))
        self.height = None
        self.error = None

    def record(self, env, kin, sensor, value, phase, seat):
        t = phase - seat
        if not -164 <= t < 60:
            return
        grid = env.trial.robot.tactile.grid(env.data)
        xyz, rot, z = geometry(self.hand, sensor, grid[::-1] if env.right else grid, t)
        model = learned[self.hand]
        y = ((z - model["mean"]) / model["std"]).clip(-4, 4) @ model["weight"] + model[
            "bias"
        ]
        centers = xyz + (rot @ y[:6].reshape(2, 3, 1)).squeeze(-1)
        frames = (
            rot @ Rotation.from_rotvec(y[6:].reshape(2, 3)).as_matrix() @ model["prior"]
        )
        gap = centers[1] - centers[0]
        rv = Rotation.from_matrix(frames[1] @ frames[0].T).as_rotvec()
        if env.right:
            gap *= np.array([1, -1, 1])
            rv *= np.array([-1, 1, -1])
        self.error = (gap, rv)

    def apply(self, t, base):
        if self.error is None or not -160 <= t < 64:
            return base
        gap, rv = self.error
        if t < 36:
            if t >= -95:
                if self.height is None:
                    self.height = max(0, gap[2])
                goal = np.array([0.0, 0.0, self.height * np.clip((-t - 25) / 70, 0, 1)])
                self.extra[0] += np.clip(0.065 * (goal - gap), -0.0005, 0.0005)
            self.extra[1] = (
                Rotation.from_rotvec(np.clip(-0.06 * rv, -0.012, 0.012))
                * Rotation.from_rotvec(self.extra[1])
            ).as_rotvec()
            self.extra = study.clamp_group(self.extra)
        return base + self.extra * np.clip((64 - t) / 24, 0, 1)


