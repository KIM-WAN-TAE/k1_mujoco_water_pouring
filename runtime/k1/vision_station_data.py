"""Audit station references. Simulation failures are never imitation targets."""

import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from vision_motion import LENGTH
from vision_station import (
    HANDS,
    LOCK,
    OUT,
    ROOT,
    SEAT,
    START,
    Guard,
    Station,
    atomic_json,
    core,
    datasets,
    load,
    models,
    signature,
    store_npz,
)


def summary(records):
    rows = [rec["result"] for rec in records]
    info = {
        "n": len(rows),
        "poured": sum(
            r["caught_ml"] >= 75
            and r["spilled_ml"] <= 8
            and r["max_cup_motion_m"] <= 0.003
            for r in rows
        ),
        "contact": sum(r["seating_windows"]["contact"] >= 3 for r in rows),
        "seat": sum(r["new_seat"] for r in rows),
        "seal": sum(r["closed"] is not None for r in rows),
        "success": sum(r["success"] for r in rows),
        "alignment": float(
            np.mean([r["alignment"]["best_three_tick_score"] for r in rows])
        ),
    }
    for h in HANDS:
        n = [
            row["result"]["neck_world"]
            for row in records
            if row["scene"]["hand"] == h and "neck_world" in row["result"]
        ]
        if n:
            info[h] = {
                "reached": len(n),
                "span_mm": (np.ptp(n, axis=0) * 1000).tolist(),
                "median_m": np.median(n, axis=0).tolist(),
            }
    return info


