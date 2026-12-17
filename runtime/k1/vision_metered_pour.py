"""Shorten only the mid-pour dwell of a recorded right-hand teacher and re-run full physics."""

import copy
import os
import numpy as np
from vision_mirror_collect import pool_run, initialize, ROOT, bd, D, atomic_json
from vision_mirror_repair import fix
from vision_pacing import Pace


class ShortHold(Pace):
    def at(self, tick, hold=0):
        # Preserve motion into the pour and out of it. Crossfade the nearly stationary section.
        if 1068 <= tick < 1100:
            x = (tick - 1068) / 32
            tick += round(self.cut * x * x * (3 - 2 * x))
        elif tick >= 1100:
            tick += self.cut
        return super().at(tick, hold)


