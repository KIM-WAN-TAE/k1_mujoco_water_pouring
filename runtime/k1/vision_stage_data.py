"""Construct fixed-torso training starts from training trajectories only."""

import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from vision_fixed import FixedEnv
from vision_guard import Guard, atomic_json
from vision_wide_data import OUT, WIDE, flip
from water_interface import Interface
from water_scene import CENTER

FOLDER = OUT / "starts"
WARM = 8
# Identical physical gates at all levels. Increase distance to the subgoal.
OFFSETS = {
    "align": [-142, -165, -185, -218, -240],
    "engage": [-12, -24, -44, -65, -100],
    "seal": [0.88, 0.72, 0.53, 0.28, 0.025],
}
ORIGIN = np.array([0.6, CENTER, 0.797])


def restore(env, kin, scene):
    name = scene["task"]
    if scene.get("split") != "train" or scene["domain"] not in ("left", "right"):
        raise ValueError("Only training demonstrations can supply partial starts")
    idx = list(OFFSETS).index(name) * 5 + scene["level"]
    with np.load(FOLDER / (scene["id"] + ".npz"), allow_pickle=False) as f:
        d = env.data
        d.qpos[:] = f["q"][idx]
        d.qvel[:] = f["v"][idx]
        d.eq_active[:] = f["eq"][idx]
        assert bool(d.eq_active[env.screw]) == (name == "seal")
        env.water, env.caught, env.spilled = map(float, f["water"][idx, :3])
        assert env.caught >= 75 and env.spilled <= 8 and f["water"][idx, 3] == 0
        env.release_step = int(f["release"])
        env.ticks = int(f["phase"][idx]) - WARM
        env.seat = int(f["seat"]) if name == "seal" else None
        commands = f["commands"][idx]
    env.separated = True
    env.trial.interface = Interface(env.model)
    env.model.geom_friction[:] = env.default_friction
    d.time = (env.ticks + 10) * 0.01
    d.qacc_warmstart[:] = 0
    mj.mj_forward(env.model, d)
    for u in commands:
        kin.prev = flip(u) if env.right else u.copy()
        sensor, _, done, _ = env.step(kin.prev)
        if done or env.closed is not None:
            raise ValueError("Invalid partial start")
    if env.seat is not None and name != "seal":
        raise ValueError("Pre-seated start")
    assert sensor is not None and env.ticks % 4 == 0 and env.peak_cup_motion < 0.003
    return sensor


