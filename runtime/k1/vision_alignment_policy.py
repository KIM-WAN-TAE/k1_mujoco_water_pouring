"""Fit a grasp pose correction from expert and student rollouts on training layouts."""

import numpy as np
from scipy.spatial.transform import Rotation

import vision_grasp_pose_control as grasp
from vision_station import atomic_json, torch

UNIT = np.array([0.0015] * 3 + [0.035] * 3, dtype="f")


def network(width):
    nn = torch.nn
    return nn.Sequential(
        nn.Linear(width, 80), nn.Tanh(), nn.Linear(80, 48), nn.Tanh(), nn.Linear(48, 6)
    )


def world_error(xyz, rot, offsets, object_rot, hand):
    centers = xyz + (rot @ offsets.reshape(2, 3, 1)).squeeze(-1)
    world = rot @ object_rot
    gap = centers[1] - centers[0]
    rv = Rotation.from_matrix(world[1] @ world[0].T).as_rotvec()
    res = np.r_[gap, rv]
    return res * np.array([1, -1, 1, -1, 1, -1]) if hand == "right" else res


class SensorHistory:
    """Pressure and joint response over the preceding 40 and 120 ms, reset per episode."""

    def __init__(self):
        self.rows = []

    def observe(self, x):
        # Ignore clock and latent image columns for temporal differences.
        sample = x[1:155]
        self.rows.append(sample)
        self.rows = self.rows[-4:]
        return np.r_[
            x, sample - self.rows[max(0, len(self.rows) - 2)], sample - self.rows[0]
        ]


class Alignment(grasp.GraspFeedback):
    def __init__(self, hand, params, features):
        super().__init__(hand)
        self.shadow = grasp.GraspFeedback(hand)
        self.net, self.mean, self.std, self.gain = params[hand]
        self.features = features
        self.history = SensorHistory()

    def record(self, env, kin, sensor, value, phase, seat):
        if not -164 <= phase - seat < 58:
            return
        x, base = self.features(self.shadow, env, kin, sensor, value, phase, seat)
        x = self.history.observe(x)
        norm = ((x - self.mean) / self.std).clip(-5, 5).astype("f")
        with torch.no_grad():
            correction = self.net(torch.from_numpy(norm)).numpy() * UNIT * self.gain
        estimated = base + np.clip(
            correction, [-0.02] * 3 + [-0.45] * 3, [0.02] * 3 + [0.45] * 3
        )
        self.error = (estimated[:3], estimated[3:])
