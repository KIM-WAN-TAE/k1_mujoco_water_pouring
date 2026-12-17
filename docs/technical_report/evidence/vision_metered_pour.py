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


def run(job):
    assert job["cut"] % 4 == 0
    save = bd.Joint

    class Teacher(save):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.pace.__class__ = ShortHold
            self.pace.cut = job["cut"]

    bd.Joint = Teacher
    try:
        return fix(job)
    finally:
        bd.Joint = save


if __name__ == "__main__":
    template = next(
        j
        for j in bd.read(ROOT / "mirror_repair5/plan.json")["jobs"]
        if j["idx"] == 2502
    )
    jobs = [
        copy.deepcopy(template) | dict(idx=(k + 40) * 100 + 2, cut=cut)
        for k, cut in enumerate([112, 116, 108, 104, 100, 120])
    ]
    assert D.name == "metered_pour"
    atomic_json(D / "plan.json", dict(jobs=jobs))
    pool_run(jobs, run, initialize)
