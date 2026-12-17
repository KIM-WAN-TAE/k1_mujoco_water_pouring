"""Versioned, sensor-only K1 student. Old checkpoints retain their original input convention."""

from __future__ import annotations

import hashlib

import numpy as np

import vision_worker_stream
from vision_origin_audit import exp, torch
from vision_origin_policy import Joint
from vision_origin_rollouts import prepare
from vision_resettle_pose import History, predict


def initialize():
    # Avoid the GPU's order-dependent combination of MSAA and shadow samples.
    # Do this before the EGL renderer is constructed, preserving the head pose and size.
    exp.study.shared.vis.quality.offsamples = 0
    prepare()
    vision_worker_stream.SOURCE = None
    torch.set_num_threads(1)


class StudentTrial(Joint):
    def __init__(self, hand, actor, estimator, mode):
        super().__init__(hand, "student", actor, estimator)
        self.mode = mode
        self.tracking = None
        self.sync_inputs = mode != "baseline"
        self.canonical_pressure = self.sync_inputs
        self.n = 0
        self.signature = hashlib.sha256()
        self.latest = None
        self.readings = []
        self.history = History()
        self.pose_model = None
        self.collector = None
        self.checks = 0

    def capture(self, t, phase, sensor, x, u, nominal, command, target):
        self.latest = target.copy()
        self.signature.update(target.tobytes())
        self.n += 1

    def observe_transfer(self, env, sensor, value, phase, seat):
        self.signature.update(sensor.tobytes())
        if self.tracking is not None and env.ticks <= 100:
            self.tracking.observe(sensor)
        if self.sync_inputs and self.latest is not None:
            self.previous_target = self.latest
            self.checks += 1
        super().observe_transfer(env, sensor, value, phase, seat)
        if self.latest is not None:
            self.history.add(env, sensor, phase, self.latest)

    def record(self, env, kin, sensor, value, phase, seat):
        super().record(env, kin, sensor, value, phase, seat)
        t = phase - seat
        if self.gate.tick is None or self.inner.error is None or not -160 <= t < 28:
            return
        if self.collector is None and self.pose_model is None:
            return
        x = self.history.features(env, sensor, t, self.latest, self.inner)
        if self.collector is not None:
            self.collector(env, sensor, x)
        if self.pose_model is not None:
            estimate = predict(self.pose_model, env, sensor, x)
            base = np.concatenate(self.inner.error)
            limit = np.array([0.0018] * 3 + [0.10] * 3)
            value = base + self.blend * np.clip(estimate - base, -limit, limit)
            self.inner.error = value[:3], value[3:]
            self.inner.observed = value.copy()

    def command(self, phase, kin, cmd):
        out = super().command(phase, kin, cmd)
        if self.tracking is not None and self.n < 250:
            out = self.tracking.command(kin, out)
        params = getattr(self, "pinch", None)
        if params is not None and 670 <= phase < 900 and self.hand == "right":
            # Bounded thumb/index flexion and palm corrections at the last regrasp.
            ramp = np.clip(min((phase - 670) / 36.0, (900 - phase) / 85.0), 0, 1)
            alpha = ramp * ramp * (3 - 2 * ramp)
            out = out.copy()
            out[[25, 28, 18, 19, 20]] += alpha * params
        return out
