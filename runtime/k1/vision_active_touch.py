"""On-policy tactile probing on the frozen v6 actor. No deployment checkpoint writes."""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np

from vision_residual import restore_actor
from vision_touch_feedback import Feedback, LiveCorrection, limit
from vision_wide import (
    RUN,
    FixedEnv,
    Guard,
    atomic_json,
    core,
    curriculum,
    datasets,
    fixed_model,
    models,
    par,
    read,
    sample,
    signature,
    torch,
)

ROOT = RUN / "active_touch"
ROOT.mkdir(parents=True, exist_ok=True)
STD = 0.27
XY = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), axis=-1).reshape(9, 2)
MODES = ["base", "passive", "active", "no_delta"]


class MeasuredEnv(FixedEnv):
    """Read-only diagnostics at precisely the pre-step instants used by can_seat."""

    def step(self, action):
        if self.ticks >= 1576 and self.separated and self.seat is None:
            from water_contact import relative

            delta, rot = relative(self.data)
            self.samples.append(
                (
                    float(np.linalg.norm(delta) * 1000),
                    float(np.linalg.norm(rot)),
                    self.trial.interface.duration * 0.5,
                )
            )
        return super().step(action)

    def diagnostics(self):
        # Count consecutive eligible ticks, never combine minima at different times.
        samples = np.asarray(self.samples).reshape(-1, 3)
        d, a, c = samples.T

        def longest(mask):
            idx = np.flatnonzero(~np.r_[False, mask, False])
            return int(np.diff(idx).max() - 1)

        clip = c >= 20
        xyz = d < 0.12
        angle = a < 0.012
        info = {
            key: longest(mask)
            for key, mask in [
                ("contact", clip),
                ("position_contact", xyz & clip),
                ("angle_contact", angle & clip),
                ("both_contact", xyz & angle & clip),
            ]
        }
        if len(d) >= 3:
            ratio = np.maximum(d / 0.12, a / 0.012)
            ratio[~clip] = np.inf
            best = float(
                np.lib.stride_tricks.sliding_window_view(ratio, 3).max(1).min()
            )
            if np.isfinite(best):
                info["closest_factor"] = best
        return info


