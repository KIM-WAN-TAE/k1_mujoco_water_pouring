"""Cross-worker physical starts, transported in memory only between local workers."""

import copy
import hashlib
import pickle

import mujoco as mj
import numpy as np

from vision_continuation import Snapshot
from vision_motion import Kinematics

FLAG = mj.mjtState.mjSTATE_INTEGRATION


def state(env):
    x = np.empty(mj.mj_stateSize(env.model, FLAG))
    mj.mj_getState(env.model, env.data, x, FLAG)
    return x


def identity(env, sensor):
    key = hashlib.sha256()
    for x in (
        state(env),
        env.data.qfrc_bias,
        env.model.geom_friction,
        env.data.sensordata,
        env.trial.robot.tactile.grid(env.data),
        sensor,
    ):
        key.update(x.tobytes())
    return key.hexdigest()


class Frame:
    """Re-solve the last control tick so the contact solver and tactile grid are populated."""

    def __init__(self, env, target, kin, clock, delta, grasp):
        self.pre = state(env)
        self.values = copy.deepcopy({k: getattr(env, k) for k in Snapshot.keys})
        self.horizon = env.horizon
        self.bias = env.data.qfrc_bias.copy()
        self.frames = (env.data.xpos.copy(), env.data.xmat.copy())
        self.friction = env.model.geom_friction.copy()
        self.interface = copy.deepcopy(env.trial.interface, {id(env.model): None})
        self.robot_target = env.trial.robot.target.copy()
        self.action = target.copy()
        self.kin = copy.deepcopy(
            {k: getattr(kin, k) for k in ("base", "R", "layout", "prev", "confidence")}
        )
        self.clock = copy.deepcopy(clock)
        self.delta = delta.copy()
        self.grasp = copy.deepcopy(grasp)

    def finish(self, env, sensor, controller):
        self.key = identity(env, sensor)
        self.sensor = sensor.copy()
        c = copy.copy(controller)
        c.pending = None
        c.captures = {}
        c.trace = c.trace[-1:]
        c.link = None
        c.stage_snapshot = None
        c.peaks = np.zeros(4)
        c.samples = []
        c.records = []
        c.decisions = []
        c.overload = 0.0
        c.carry_samples = c.drop_samples = 0
        # One object graph preserves references between the servo, context and policy.
        c.controller = c
        self.controller = c
        return pickle.dumps(self, protocol=5)

    def bind(self, env, scene):
        env.right = scene["hand"] == "right"
        env.reset(scene["seed"], scene["placement"], self.horizon)
        self.controller.stage_snapshot = self
        return self.controller

    def restore(self, env):
        env.__dict__.update(copy.deepcopy(self.values))
        mj.mj_setState(env.model, env.data, self.pre, FLAG)
        env.data.qfrc_bias[:] = self.bias
        env.data.xpos[:], env.data.xmat[:] = self.frames
        env.model.geom_friction[:] = self.friction
        iface = copy.deepcopy(self.interface)
        iface.m = iface.flanks.m = env.model
        env.trial.interface = iface
        robot = env.trial.robot
        robot.target[:] = self.robot_target
        for side in robot.pinch_offset:
            robot.pinch_offset[side] = np.zeros(3)
        kin = Kinematics(env)
        kin.__dict__.update(copy.deepcopy(self.kin))
        _, _, done, _ = env.step(self.action)
        # Keep the originally captured camera observation. The next frame is live again.
        assert (
            not done and env.ticks % 4 == 0 and identity(env, self.sensor) == self.key
        ), "MuJoCo resume mismatch"
        return (
            kin,
            self.sensor.copy(),
            copy.deepcopy(self.clock),
            self.delta.copy(),
            copy.deepcopy(self.grasp),
        )
