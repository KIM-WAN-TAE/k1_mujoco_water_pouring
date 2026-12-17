"""Sensor-only metered pours, balanced PPO trials and hard-gated continuation."""

import os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import vision_mirror_ppo as p
import vision_mirror_credit as credit
from vision_halfcup import enable_camera, ShortHold
from vision_mirror_ppo import D, ROOT, read, link, atomic_json, exp, Guard, torch
from vision_mirror_compare import compare

BASE = ROOT / "half_cup"
Initial = p.Trial


def encode(s, g):
    return np.r_[s[:76], np.log1p(g.reshape(8, 9).sum(1))]


class Volume:
    def init_volume(self):
        self.pace.__class__ = ShortHold
        self.pace.cut = 120 if self.hand == "left" else 108

    def capture(self, t, phase, sensor, x, u, nominal, command, target):
        super().capture(t, phase, sensor, x, u, nominal, command, target)
        if t == 1064:
            e = exp.study.env
            feat = encode(sensor, e.trial.robot.tactile.grid(e.data))
            m = volume[self.hand]
            est = ((feat - m["center"]) / m["std"]).clip(-3, 3) @ m["w"] + m["bias"]
            self.pace.cut = int(np.clip(round(est / 4) * 4, 68, 152))

    def result(self, sc, r):
        r = dict(r)
        r["success"] = bool(r["success"] and 75 <= r["caught_ml"] <= 85)
        return super().result(sc, r)


class Student(Volume, credit.Credit):
    def __init__(self, *args):
        super().__init__(*args)
        self.init_volume()

    def correct(self, env, sensor, history):
        # Correct early enough to influence the first approach, preserving a control arm.
        if self.hand == "left" and self.reapproach.retries < 3:
            if self.reapproach.retries < int(self.variant):
                return
            n = len(self.actions)
            Initial.correct(self, env, sensor, history)
            if self.train_mode and len(self.actions) > n:
                self.indices.append(len(env.samples))
        else:
            super().correct(env, sensor, history)


def init():
    global volume
    enable_camera()
    p.init()
    volume = {}
    for h in ["left", "right"]:
        with np.load(D / (h + "_volume.npz")) as z:
            volume[h] = dict(z)


def rank(s):
    return s["complete"], s["right"], s["seat"]


