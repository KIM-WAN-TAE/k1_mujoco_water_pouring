"""Propagate the measured alignment between camera frames using only robot encoders."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import vision_grasp_pose_control as grasp
from vision_alignment_policy import Alignment, world_error
from vision_seat_rotation import clamp_group


class EncoderServo(Alignment):
    def __init__(self, hand, params, features):
        super().__init__(hand, params, features)
        self.anchor = None
        self.engaged = False
        self.streak = 0
        self.palms = [
            grasp.env.model.body(s + "_palm_tcp").id
            for s in (("right", "left") if hand == "right" else ("left", "right"))
        ]

    def observe_frame(self, sensor, pressure, phase, corrected):
        grid = np.expm1(pressure).reshape(8, 9)
        xyz, rot, z = grasp.geometry(self.hand, sensor, grid, phase)
        model = grasp.learned[self.hand]
        pred = ((z - model["mean"]) / model["std"]).clip(-4, 4) @ model[
            "weight"
        ] + model["bias"]
        self.offset = pred[:6]
        self.frames = (
            Rotation.from_rotvec(pred[6:].reshape(2, 3)).as_matrix() @ model["prior"]
        )
        self.anchor = world_error(xyz, rot, self.offset, self.frames, self.hand)
        self.neck_axis = (rot[0] @ self.frames[0])[:, 2].copy()
        if self.hand == "right":
            self.neck_axis[1] *= -1
        self.observed = corrected.copy()
        self.loaded = np.all(grid.reshape(2, -1).sum(1) > 0.25)

    def apply(self, t, base):
        if self.anchor is None or t < -160:
            return super().apply(t, base)
        if t >= 64:
            return base
        env = grasp.env
        fk = grasp.kdata
        fk.qpos[env.qidx] = env.data.qpos[env.qidx]
        mj.mj_kinematics(env.model, fk)
        geom = world_error(
            fk.xpos[self.palms],
            fk.xmat[self.palms].reshape(2, 3, 3),
            self.offset,
            self.frames,
            self.hand,
        )
        gap, rv = (self.observed + geom - self.anchor).reshape(2, 3)
        in_band = (
            t > -65
            and self.loaded
            and np.linalg.norm(gap) < 0.00009
            and np.linalg.norm(rv) < 0.009
        )
        self.streak = self.streak + 1 if in_band else 0
        self.engaged |= self.streak >= 3
        if not self.engaged and t < 50:
            if t >= -95:
                if self.height is None:
                    self.height = max(0, gap[2])
                desired = self.height * np.clip((-t - 25) / 70, 0, 1)
                self.extra[0] += np.clip(
                    0.085 * (np.array([0, 0, desired]) - gap), -0.0005, 0.0005
                )
            step = -0.073 * rv
            if getattr(self, "level_hold", False):
                # The approach now has an additional tilt feedback loop. Slow
                # the tilt integrator during a pause but leave axial yaw alone.
                n = self.neck_axis
                step += 0.055 * (rv - (rv @ n) * n)
            self.extra[1] = (
                Rotation.from_rotvec(np.clip(step, -0.012, 0.012))
                * Rotation.from_rotvec(self.extra[1])
            ).as_rotvec()
            self.extra = clamp_group(self.extra)
        return base + self.extra * np.clip((64 - t) / 15, 0, 1)
