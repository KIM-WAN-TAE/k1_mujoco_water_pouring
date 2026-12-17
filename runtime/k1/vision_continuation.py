"""Branch within the current on-policy simulation without injecting expert states."""

import copy

import mujoco as mj
import numpy as np


class Snapshot:
    keys = (
        "ticks",
        "align",
        "stable",
        "release_step",
        "seat",
        "closed",
        "separated",
        "drops",
        "water",
        "caught",
        "spilled",
        "flow_time",
        "tail_time",
        "peak_cup_motion",
        "done",
        "emitting",
    )

    def __init__(self, env, kin, clock, delta, grasp, sensor):
        assert env.ticks % 4 == 0 and sensor is not None and not env.done
        self.values = copy.deepcopy({k: getattr(env, k) for k in self.keys})
        self.data = copy.copy(env.data)
        self.friction = env.model.geom_friction.copy()
        self.interface = copy.deepcopy(env.trial.interface, {id(env.model): env.model})
        self.target = env.trial.robot.target.copy()
        self.prev = kin.prev.copy()
        self.clock = copy.deepcopy(clock)
        self.delta = delta.copy()
        self.grasp = copy.deepcopy(grasp)
        self.sensor = sensor.copy()
        self.kin = kin

    def restore(self, env):
        assert self.kin.env is env and env.model is self.data.model
        env.__dict__.update(copy.deepcopy(self.values))
        env.model.geom_friction[:] = self.friction
        mj.mj_copyData(env.data, env.model, self.data)
        env.trial.interface = copy.deepcopy(self.interface, {id(env.model): env.model})
        env.trial.robot.target[:] = self.target
        self.kin.prev = self.prev.copy()
        env.check_fixed()
        return (
            self.kin,
            self.sensor.copy(),
            copy.deepcopy(self.clock),
            self.delta.copy(),
            copy.deepcopy(self.grasp),
        )


def choose_point(env, tick, snapshot):
    # Preserve the last meaningful decision point reached by this exact rollout.
    if tick in (120, 812, 1480, 1576) and (tick == 120 or env.release_step is not None):
        return True
    return (
        env.seat is not None
        and env.closed is None
        and tick >= env.seat + 4
        and snapshot is not None
        and snapshot.values["seat"] is None
    )


