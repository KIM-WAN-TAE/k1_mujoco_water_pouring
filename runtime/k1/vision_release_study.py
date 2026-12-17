"""Compare the original extra turn with an early unloading of the cap fingers."""

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

import vision_alignment_policy as alignment
import vision_grasp_pose_control as grasp
import vision_seat_rotation as study
import vision_terminal_policy as terminal
from vision_curriculum import matched_stress
from vision_station import (
    ROOT,
    Capture,
    Guard,
    atomic_json,
    core,
    fixed_model,
    load,
    par,
    torch,
)
from vision_station_train import station_models

OUT = study.OUT / "release_study"


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class Unload:
    def __init__(self, hand):
        self.hand = hand
        self.start = 2425 if hand == "left" else 2761
        self.anchor = None
        self.open = study.params[hand]["closing_path"].world[-1, 24:36]

    def __call__(self, phase, kin, command):
        standard = study.final_turn(self.hand, phase, kin, command)
        dt = phase - self.start
        if dt < 0 or dt >= 115:
            return standard
        if self.anchor is None:
            self.anchor = standard.copy()
        u = self.anchor.copy()
        u[24:36] += smooth(dt / 10) * (self.open - u[24:36])
        u[20] += 0.060 * smooth((dt - 7) / 55)
        blend = smooth((dt - 65) / 50)
        out = standard.copy()
        out[18:36] = (1 - blend) * u[18:36] + blend * standard[18:36]
        out[21:24] = Slerp(
            [0, 1], Rotation.from_rotvec(np.stack([u[21:24], standard[21:24]]))
        )(blend).as_rotvec()
        return out


def alignment_observation(shadow, env, kin, sensor, value, phase, seat):
    shadow.record(env, kin, sensor, value, phase, seat)
    baseline = np.concatenate(shadow.error)
    grid = env.trial.robot.tactile.grid(env.data)
    tactile = np.log1p((grid[::-1] if env.right else grid).ravel().clip(0, 80))
    with torch.no_grad():
        hidden = study.actor.state(value).numpy()
    x = np.r_[phase - seat, baseline, sensor[:76], tactile, hidden]
    return x, baseline


class Context:
    def __init__(self, inner, h, mode):
        self.inner = inner
        self.controller = inner.controller
        self.hand = h
        self.mode = mode
        self.choice = None
        self.x = None
        self.unload = Unload(h)

        self.shadow = (
            grasp.GraspFeedback(h) if mode in ("nominal", "student_data") else None
        )
        self.trace = []

    def record(self, env, kin, sensor, value, phase, seat):
        self.inner.record(env, kin, sensor, value, phase, seat)
        if self.shadow is not None and -164 <= phase - seat < 58:
            from water_contact import relative

            x, baseline = alignment_observation(
                self.shadow, env, kin, sensor, value, phase, seat
            )
            gap, rv = relative(env.data)
            if env.right:
                gap *= np.array([1, -1, 1])
                rv *= np.array([-1, 1, -1])
            self.trace.append((x, np.r_[gap, rv] - baseline))
        if self.x is not None or phase < (2438 if self.hand == "left" else 2760) - 80:
            return
        grid = env.trial.robot.tactile.grid(env.data)
        tips = np.log1p(
            (grid[::-1] if env.right else grid).reshape(8, 9).sum(1)
        ).reshape(2, 4)
        self.x = [
            float(self.hand == "right"),
            *tips.mean(1).tolist(),
            float(np.linalg.norm(sensor[38:76])),
        ]
        self.choice = (
            terminal.select(selector, self.x)
            if self.mode in ["selected", "autonomous", "sensor_mlp"]
            else self.mode
        )

    def command(self, phase, kin, command):
        if self.choice in ("turn", "gentle"):
            return study.final_turn(
                self.hand,
                phase,
                kin,
                command,
                amplitude=0.20 if self.choice == "turn" else 0.08,
            )
        if self.choice == "unload":
            return self.unload(phase, kin, command)
        return command


def initialize():
    study.init()
    import mujoco as mj

    grasp.env = study.env
    grasp.kdata = mj.MjData(study.env.model)


