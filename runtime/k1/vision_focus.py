"""Training rewards and diagnostics. No simulator alignment errors enter the actor."""

from collections import deque

import numpy as np


class Alignment:
    """Reward simultaneous near-contact accuracy over three consecutive 10 ms samples."""

    def __init__(self):
        self.window = deque(maxlen=3)
        self.best = None
        self.start = None
        self.near_rad = None
        self.near_count = 0
        self.gain = 0.0
        self.seated = False

    def sample(self, mm, rot, contact_ms):
        rad = float(np.linalg.norm(rot))
        if mm <= 1.0:
            self.near_rad = rad if self.near_rad is None else min(self.near_rad, rad)
            self.near_count += 1
        # Smooth signal even when well outside the strict assembly tolerances.
        close = 1 / (1 + (mm / 1.0) ** 2)
        rotation = 1 / (1 + (rad / 0.08) ** 2)
        fine = 1 / (1 + (mm / 0.20) ** 2 + (rad / 0.020) ** 2)
        contact = min(1.0, contact_ms / 20.0)
        score = close * (0.5 + 1.6 * rotation) + fine * (1.4 + 0.5 * contact)
        self.window.append((float(score), mm, rad, contact_ms))
        if len(self.window) < 3:
            return 0.0
        worst = min(self.window, key=lambda a: a[0])
        if self.best is None:
            self.start = self.best = worst
            return 0.0
        if worst[0] <= self.best[0]:
            return 0.0
        delta = worst[0] - self.best[0]
        self.best = worst
        self.gain += delta
        return delta

    def step(self, env, mm=None, rot=None):
        if env.seat is not None:
            if self.seated:
                return 0.0
            self.seated = True
            return 4.5
        if mm is None:
            return 0.0
        return self.sample(mm, rot, env.trial.interface.duration * 0.5)

    def result(self):
        return {
            "best_three_tick_score": self.best[0] if self.best else 0.0,
            "worst_in_best_window_mm_rad": list(self.best[1:3]) if self.best else None,
            "min_rotation_within_1mm": self.near_rad,
            "ticks_within_1mm": self.near_count,
            "progress": self.gain,
        }


def emphasis(phase):
    # Return to the second pinch and the approach to the neck in each role.
    return ((phase >= 170) & (phase < 388)), ((phase >= 1580) & (phase < 1830))
