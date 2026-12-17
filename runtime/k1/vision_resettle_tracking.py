"""Compensate initial tracking bias from encoders and the controller's own previous commands."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from vision_grasp import apply_bias

MARKS = ((44, 52, 60, 68), (76, 84, 92, 100))
LIMITS = np.array([0.001] * 3 + [0.012] * 3)


class Tracking:
    def __init__(self, weights=None):
        self.weights = weights
        self.commands = []
        self.features = [[], []]
        self.correction = np.zeros((2, 6))
        self.latest = None

    def observe(self, q):
        self.latest = q[:38].copy()

    def command(self, kin, cmd):
        t = len(self.commands)
        for role, marks in enumerate(MARKS):
            if t not in marks:
                continue
            kin.ik.qpos[kin.env.qidx] = self.latest
            mj.mj_kinematics(kin.m, kin.ik)
            i = kin.palms[role]
            point = kin.ik.xpos[i].copy()
            point[:2] -= kin.base
            R = kin.ik.xmat[i].reshape(3, 3) @ kin.R[role].T
            y = np.r_[point, Rotation.from_matrix(R).as_rotvec()]
            last = np.array(self.commands[-6:])[:, role, :]
            self.features[role].append((y - last.mean(0)) / LIMITS)
            if t == marks[-1] and self.weights is not None:
                x = np.concatenate(self.features[role])
                W = self.weights
                estimate = ((x - W["mean"][role]) / W["std"][role]).clip(-4, 4) @ W[
                    "coef"
                ][role] + W["bias"][role]
                self.correction[role] = -estimate.clip(-1, 1) * LIMITS
        self.commands.append(cmd.reshape(2, 18)[:, :6].copy())
        if self.weights is None:
            return cmd
        w = np.clip((t - np.array([68, 100])) / 12, 0, 1)
        return apply_bias(cmd, t, self.correction * (w * w * (3 - 2 * w))[:, None])
