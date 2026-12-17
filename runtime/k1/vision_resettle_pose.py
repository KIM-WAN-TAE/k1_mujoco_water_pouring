"""Sensor-only relative pose model and calibration on the states visited by the student."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import vision_grasp_pose_control as grasp
from vision_active_recovery import reading
from vision_alignment_policy import world_error
from vision_fixed import flip


class History:
    def __init__(self):
        self.context = {}
        self.last = None

    def add(self, env, sensor, phase, last):
        for mark in (180, 708, 752, 796, 900, 1500):
            if phase >= mark and mark not in self.context:
                g = env.trial.robot.tactile.grid(env.data)
                if env.right:
                    g = g[::-1, :, :, ::-1]
                self.context[mark] = reading(g, last - sensor[:38])

    def features(self, env, sensor, phase, last, inner):
        g = env.trial.robot.tactile.grid(env.data)
        if env.right:
            g = g[::-1, :, :, ::-1]
        pressure = reading(g, last - sensor[:38])
        obs = np.concatenate(inner.error)
        z = np.r_[
            phase / 100,
            pressure,
            np.log1p(g.ravel().clip(0, 80)),
            sensor[:76],
            np.concatenate(list(self.context.values())),
            obs / np.array([0.001] * 3 + [0.04] * 3),
        ]
        assert len(self.context) == 6
        return z


def palms(env, sensor):
    fk = grasp.kdata
    fk.qpos[env.qidx] = flip(sensor[:38]) if env.right else sensor[:38]
    mj.mj_kinematics(env.model, fk)
    hands = ("right", "left") if env.right else ("left", "right")
    ids = [env.model.body(h + "_palm_tcp").id for h in hands]
    return fk.xpos[ids].copy(), fk.xmat[ids].reshape(2, 3, 3).copy()


def transforms(env, sensor):
    xyz, R = palms(env, sensor)
    o = [env.data.body(k) for k in ("thread_carrier", "bottle_cap")]
    p = np.stack([x.xpos for x in o])
    M = np.stack([x.xmat.reshape(3, 3) for x in o])
    return np.column_stack(
        [
            (R.transpose(0, 2, 1) @ (p - xyz)[..., None]).squeeze(-1),
            (R.transpose(0, 2, 1) @ M).reshape(2, 9),
        ]
    )


def predict(model, env, sensor, x):
    z = ((x - model["mean"]) / model["std"]).clip(-4.0, 4.0)
    y = z @ model["coef"] + model["bias"]
    if str(model["kind"]).startswith("direct"):
        return x[-6:] * np.array([0.001] * 3 + [0.04] * 3) + y[12:]
    if str(model["kind"]) == "frozen":
        return x[-6:] * np.array([0.001] * 3 + [0.04] * 3)
    xyz, R = palms(env, sensor)
    return world_error(
        xyz,
        R,
        y[:6],
        Rotation.from_rotvec(y[6:12].reshape(2, 3)).as_matrix() @ model["prior"],
        "right" if env.right else "left",
    )
