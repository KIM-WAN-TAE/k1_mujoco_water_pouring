"""Causal pressure feedback for the four fingertips loaded during recapping."""

import numpy as np
from scipy.spatial.transform import Rotation


class CapBalance:
    """Use the previous solve's touch readings and the simulated bottle axis at 100 Hz."""

    def __init__(self, e, origin, axis):
        self.origin = origin.copy()
        self.axis = axis.copy()
        self.lift = e.data.joint("cap_lift").qpos[0]
        self.left_R = e.robot.rot["left"].copy()
        self.trim = np.zeros(3)
        self.reference = e.robot.tactile.forces(e.data).copy()
        self.filtered = self.reference.copy()
        self.change = np.zeros(4)

    def stabilize(self, e, active):
        # Capped integral correction of tilt about the wrist. No direct object forces.
        if active:
            normal = e.data.body("water_bottle").xmat.reshape(3, 3)[:, 2]
            self.trim += np.clip(np.cross(normal, [0, 0, 1]) * 0.014, -0.0007, 0.0007)
            self.trim = np.clip(self.trim, -0.065, 0.065)
        e.robot.rot["left"] = Rotation.from_rotvec(self.trim).as_matrix() @ self.left_R

    def regulate(self, e, pinch):
        # Link contacts outside a fingertip are not treated as pressure on its pad.
        self.filtered += 0.25 * (e.robot.tactile.forces(e.data) - self.filtered)
        error = np.r_[
            self.reference[0, [0, 2]] - self.filtered[0, [0, 2]],
            np.array([2.8, 2.8]) - self.filtered[1, :2],
        ]
        target = np.clip(error * np.array([0.007, 0.007, 0.012, 0.012]), -0.025, 0.025)
        # Avoid squeezing against empty space during voluntary release and return.
        target[2:] *= np.clip((pinch - 0.8) * 5, 0, 1)
        self.change += 0.25 * (target - self.change)
        for side, indices, cmd in [
            ("left", [1, 7], self.change[:2]),
            ("right", [1, 4], self.change[2:]),
        ]:
            e.robot.target[e.robot.hand[side][indices]] += cmd

    def pivot(self, d):
        # Track the measured screw advance while rejecting sideways motion of the neck.
        return self.origin + self.axis * (d.joint("cap_lift").qpos[0] - self.lift)
