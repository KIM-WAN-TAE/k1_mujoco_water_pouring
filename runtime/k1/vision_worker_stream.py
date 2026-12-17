"""Best-effort latest-only telemetry for the local live MuJoCo monitor."""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from policy.common.paths import PROJECT
CHANNEL = PROJECT / 'outputs/live_workers'
HEARTBEAT = CHANNEL / "watch"
NEXT = 0.0
SOURCE = {
    "vision_linked.py": "LINK",
    "vision_finger_mine.py": "PPO",
    "vision_paced_train.py": "TASK",
    "vision_station_train.py": "BASE",
}.get(Path(sys.argv[0]).name)


def publish(env, phase, case, kind, done, success):
    global NEXT
    if not SOURCE:
        return
    now = time.monotonic()
    if now < NEXT and not done:
        return
    NEXT = now + 0.055
    try:
        if time.time() - HEARTBEAT.stat().st_mtime > 4:
            NEXT = now + 0.75
            return
        pid = os.getpid()
        f = CHANNEL / f"{SOURCE}-{pid}.json"
        tmp = f.with_suffix(".new")
        frame = {
            "pid": pid,
            "source": SOURCE,
            "stamp": now,
            "case": str(case),
            "kind": str(kind),
            "hand": "right" if env.right else "left",
            "q": env.data.qpos.tolist(),
            "caught": float(env.caught),
            "drops": [
                (np.asarray(pos).tolist(), float(ml))
                for pos, _, ml in env.drops
                if ml > 0
            ],
            "phase": float(phase),
            "tick": int(env.ticks),
            "seated": env.seat is not None,
            "sealed": env.closed is not None,
            "yaw": float(np.degrees(env.data.joint("cap_yaw").qpos[0])),
            "done": bool(done),
            "success": bool(success),
        }
        tmp.write_text(json.dumps(frame, separators=(",", ":"), allow_nan=False))
        tmp.replace(f)
    except FileNotFoundError:
        NEXT = now + 0.75
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError):
        NEXT = now + 2.0
