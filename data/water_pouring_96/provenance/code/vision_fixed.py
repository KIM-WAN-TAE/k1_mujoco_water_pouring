"""Fixed pelvis and rigid torso. Canonicalize handedness without reflecting screw mechanics."""

import numpy as np

from vision_env import WATER, JointEnv, Trial, features
from vision_wide_data import flip
from water_scene import CENTER, build


def fixed_model():
    m = build(physical={}, fixed_waist=True)
    assert (
        m.nu == 39 and m.body("pelvis").jntnum[0] == m.body("torso_link").jntnum[0] == 0
    )
    assert (
        m.body("torso_link").parentid[0] == m.body("pelvis").id
        and m.body("pelvis").parentid[0] == 0
    )
    assert all(m.joint(i).name != "waist_yaw_joint" for i in range(m.njnt))
    return m


class RightTrial(Trial):
    def set_body(self, name, position):
        p = position.copy()
        p[1] = 2 * CENTER - p[1]
        super().set_body(name, p)

    def control(self, command, iterations):
        super().control(command, iterations)
        q = self.robot.control[:-1]
        self.robot.target[q] = flip(self.robot.target[q])


class FixedEnv(JointEnv):
    right = False

    def __init__(self, model=None, camera=True):
        super().__init__(model=fixed_model() if model is None else model, camera=camera)
        self.default_friction = self.model.geom_friction.copy()
        self.body_ids = [self.model.body(b).id for b in ("pelvis", "torso_link")]
        self.anchor = None

    def reset(self, seed, placement, horizon=3300):
        self.model.geom_friction[:] = self.default_friction
        self.trial = e = (RightTrial if self.right else Trial)(
            self.model, seed, placement[:4]
        )
        self.data = e.data
        self.cup_start = e.cup_start.copy()
        if self.right:
            self.cup_start[1] = 2 * CENTER - self.cup_start[1]
        self.horizon = horizon
        self.ticks = self.align = self.stable = 0
        self.release_step = self.seat = self.closed = None
        self.separated = False
        self.drops = []
        self.water, self.caught, self.spilled = WATER, 0.0, 0.0
        self.flow_time = self.tail_time = self.peak_cup_motion = 0.0
        self.done = False
        self.check_fixed()
        return self.observe()

    def check_fixed(self):
        d = self.data
        if self.anchor is None:
            self.anchor = d.xpos[self.body_ids].copy(), d.xmat[self.body_ids].copy()
        if not np.array_equal(
            d.xpos[self.body_ids], self.anchor[0]
        ) or not np.array_equal(d.xmat[self.body_ids], self.anchor[1]):
            raise RuntimeError("Base or torso moved")

    def observe(self):
        if self.ticks % 4:
            return None
        d = self.data
        q = d.qpos[self.qidx]
        v = d.qvel[self.vidx]
        if self.right:
            q, v = flip(q), flip(v)
        if self.camera is None:
            return np.r_[q, v]
        rgb = self.camera.capture(d.qpos, self.caught, self.drops)
        self.latest_rgb = rgb[:, ::-1] if self.right else rgb
        return features(self.latest_rgb, np.r_[q, v])

    def step(self, action):
        result = super().step(flip(action) if self.right else action)
        self.check_fixed()
        return result
