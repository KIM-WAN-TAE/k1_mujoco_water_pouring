"""Estimate likely remaining alignment biases on training layouts and probe them under fingertip load."""

import numpy as np

from vision_alignment_dapg import DATA, SCALE, load
from vision_precision_fit import Precision

DURATION = 96
TOLERANCE = np.array([0.00012] * 3 + [0.012] * 3)


class Probe:
    def __init__(self, hand, offsets):
        self.offsets = offsets[int(hand == "right")]
        self.elapsed = 0
        self.done = False

    def phase(self, phase, clock, controller):
        if self.done or phase != clock.seat - 14:
            return phase
        err = controller.inner.error
        if (
            controller.gate.tick is None
            or err is None
            or np.linalg.norm(err[0]) > 0.003
            or np.min(controller.pressure) < 0.06
        ):
            self.done = True
            return phase
        if self.elapsed >= DURATION:
            self.done = True
            return phase
        self.elapsed += 1
        return phase

    def bias(self):
        # Four small offsets, interpolated to keep Cartesian commands continuous.
        if self.done or not self.elapsed:
            return 0
        idx = min((self.elapsed - 1) // 24, 3)
        step = min(((self.elapsed - 1) % 24) / 8, 1)
        return (1 - step) * self.offsets[idx] + step * self.offsets[idx + 1]


