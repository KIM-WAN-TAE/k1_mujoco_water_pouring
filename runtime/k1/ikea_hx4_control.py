"""Joint-space control and palm IK for a fixed K1 HX4 showroom trial."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from hx4_tactile import HX4Tactile
from test_ikea_peanut_mix import ARMS, MIRROR, PINCH


def frame(data, name):
    body = data.body(name)
    return body.xpos.copy(), body.xmat.reshape(3, 3).copy()


class FixedArms:
    def __init__(self, model):
        self.m = model
        self.tactile = HX4Tactile(model)
        self.d = mj.MjData(model)
        self.ik = mj.MjData(model)
        self.target = self.d.qpos.copy()
        self.arm = {}
        self.hand = {}
        self.bounds = {}
        self.pose = {}
        self.max_error = 0.
        self.stage = 'Initialize'
        ids = model.actuator_trnid[:, 0]
        self.control = model.jnt_qposadr[ids]
        self.dofs = model.jnt_dofadr[ids]
        for side, sign in (('left', 1), ('right', -1)):
            arm_ids = np.array([model.joint(f'{side}_{name}_joint').id for name in ARMS])
            self.arm[side] = model.jnt_qposadr[arm_ids]
            self.bounds[side] = model.jnt_range[arm_ids].T
            self.hand[side] = np.array([model.joint(f'finger_{side[0]}_joint{i}').qposadr[0]
                                       for i in range(1, 13)])
            self.target[self.arm[side]] = [-.2, sign*.32, 0, .50, 0, 0, 0]
            self.target[self.hand[side]] = PINCH if side == 'left' else PINCH*MIRROR
            if model.body(f'{side}_hip_pitch_link').jntnum[0] == 0:
                continue
            for joint, value in (('hip_pitch', -.14), ('knee', .28), ('ankle_pitch', -.14)):
                self.target[model.joint(f'{side}_{joint}_joint').qposadr[0]] = value
        mj.mj_forward(model, self.ik)
        self.rot = {
            side: Rotation.from_euler('x', angle, degrees=True).as_matrix()
            @ frame(self.ik, f'{side}_palm_tcp')[1] for side, angle in (('left', -70), ('right', 72))
        }
        self.update_tip_offsets()

    def update_tip_offsets(self):
        model = self.m
        self.ik.qpos[:] = self.target
        mj.mj_kinematics(model, self.ik)
        self.pinch_offset = {}
        for side in self.arm:
            palm, rot = frame(self.ik, f'{side}_palm_tcp')
            self.pinch_offset[side] = rot.T @ (self.tip(self.ik, side)-palm)

    @staticmethod
    def tip(data, side):
        return (data.body(f'finger_end_{side[0]}_link1').xpos
                + data.body(f'finger_end_{side[0]}_link2').xpos)/2

    def solve(self, side, point, rotation):
        indices = self.arm[side]
        seed = self.target[indices]
        palm_target = point-rotation @ self.pinch_offset[side]
        self.ik.qpos[:] = self.target

        def residual(q):
            self.ik.qpos[indices] = q
            mj.mj_kinematics(self.m, self.ik)
            actual, rot = frame(self.ik, f'{side}_palm_tcp')
            delta = Rotation.from_matrix(rotation @ rot.T).as_rotvec()
            return np.r_[actual-palm_target, .15*delta, .001*(q-seed)]

        answer = least_squares(residual, seed, bounds=self.bounds[side], max_nfev=100, gtol=1e-8)
        self.max_error = max(self.max_error, np.linalg.norm(residual(answer.x)[:3]))
        self.target[indices] = answer.x

    def step(self):
        self.d.ctrl[:] = self.target[self.control]
        self.d.qfrc_applied[self.dofs] = self.d.qfrc_bias[self.dofs]
        mj.mj_step(self.m, self.d)
        if self.d.warning.number.any() or not np.isfinite(self.d.qpos).all():
            raise RuntimeError(f'Unstable simulation during {self.stage}')

    def move(self, stage, seconds, poses=None, fingers=None):
        self.stage = stage
        count = max(1, round(seconds/.024))
        steps = max(1, round(seconds/(count*self.m.opt.timestep)))
        previous = {side: self.target[self.hand[side]].copy() for side in (fingers or {})}
        schedules = {}
        for side, (_, rot) in (poses or {}).items():
            schedules[side] = Slerp([0, 1], Rotation.from_matrix([self.pose[side][1], rot]))
        for i in range(count):
            t = (i+1)/count
            alpha = t*t*(3-2*t)
            for side, values in (fingers or {}).items():
                self.target[self.hand[side]] = (1-alpha)*previous[side]+alpha*values
            for side, (pos, _) in (poses or {}).items():
                self.solve(side, (1-alpha)*self.pose[side][0]+alpha*pos,
                           schedules[side](alpha).as_matrix())
            for _ in range(steps):
                self.step()
        self.pose.update(poses or {})
