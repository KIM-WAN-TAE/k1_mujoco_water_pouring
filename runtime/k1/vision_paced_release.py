"""Train-only diagnostic. Compare release timing after identical recorded joint histories."""

from types import SimpleNamespace

import numpy as np

from vision_continuation import Snapshot
from vision_env import TABLE
from vision_fixed import FixedEnv
from vision_paced_data import BASE, CHECKS, RECORD
from vision_pacing import Pace
from vision_station import Guard, atomic_json, load


def finish(e):
    bottle = e.data.body(e.bottle)
    return {
        "yaw_rad": float(e.data.joint("cap_yaw").qpos[0]),
        "upright": bool(
            bottle.xmat[8] > 0.9998 and abs(bottle.xpos[2] - TABLE) < 0.002
        ),
        "hands_free": bool(e.free_hands()),
        "table_mm": float(abs(bottle.xpos[2] - TABLE) * 1000),
        "stable_ticks": int(e.stable),
        "cup_mm": e.peak_cup_motion * 1000,
    }


