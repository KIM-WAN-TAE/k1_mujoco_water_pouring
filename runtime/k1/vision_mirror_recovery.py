"""Train residual on mirrored data. Apply at failed alignment, with a tactile turn gate."""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import vision_mirror_ppo as p
from vision_mirror_ppo import ROOT, read, link, atomic_json, Guard, exp, D, torch, BASE
from vision_resettle_gate import infer
from vision_contact_gate import features
import vision_mirror_bias as bias
from vision_active_recovery import ActiveClock, PROBE


class Retry(ActiveClock):
    max_retries = 5
    budget = max_retries * (PROBE + 116) + 28

    def phase(self, tick, phase, seat, c):
        if (
            not self.passed
            and phase >= seat + 28
            and self.started is None
            and not self.probing
        ):
            threshold = 0.5 if self.adjusted is not None else 0.8
            if self.confidence() >= threshold and self.retries < self.max_retries:
                if c.gate_p < (0.12 if c.hand == "left" else 0.22):
                    self.adjusted = 0.0
        return super().phase(tick, phase, seat, c)


class Recovery(p.Trial):
    def __init__(self, h, train, variant):
        super().__init__(h, train, variant)
        self.reapproach = Retry()
        self.recovery_budget = self.reapproach.budget
        self.gate_p = 1.0
        with np.load(ROOT / "gate_fit" / (h + ".npz")) as z:
            self.refine = dict(z)
        self.temp = []
        if h == "right":
            self.pinch = np.array([-0.035, 0, 0, 0, 0])
            with np.load(ROOT / "mirror_calibration/right.npz") as z:
                self.filter = dict(z)

    def record(self, env, kin, sensor, value, phase, seat):
        super().record(env, kin, sensor, value, phase, seat)
        a = self.reapproach
        if 24 <= phase - seat <= 27 and a.started is None:
            grid = env.trial.robot.tactile.grid(env.data)
            if self.hand == "right":
                grid = grid[::-1]
            x = features(
                self.hand,
                phase - seat,
                sensor,
                kin.prev - sensor[:38],
                grid,
                a.loads[0],
            )
            self.gate_p = float(infer(self.refine, x)[0])

    def correct(self, env, sensor, history):
        t = int(round(history[0] * 100))
        retry = self.reapproach.retries
        if self.hand == "left" and retry < 3:
            return
        if self.hand == "right":
            f = bias.get_input(history, self.temp)
            if -95 <= t <= 27 and not self.inner.engaged:
                z = np.concatenate(self.inner.error)
                pred = bias.predict(self.filter, f)
                bound = np.array([0.0013] * 3 + [0.08] * 3)
                gain = np.clip((t + 95) / 35, 0, 1) * (0.76 if retry < 3 else 0.45)
                z += gain * np.clip(pred - z, -bound, bound)
                self.inner.error = z[:3], z[3:]
                self.inner.observed = z.copy()
        super().correct(env, sensor, history)


