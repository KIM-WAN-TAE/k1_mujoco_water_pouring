"""Bounded full episodes and supervision data, with physical resets for every branch."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vision_grasp import disturbance
from vision_origin_audit import (
    OUT,
    SEED,
    Guard,
    atomic_json,
    exp,
    init,
    link,
    pool_data,
    run,
    torch,
)
from vision_origin_policy import Joint, Student, Teacher
from vision_station import store_npz
from vision_wide import sample

WORKERS = int(os.environ.get("ORIGIN_WORKERS", "10"))


def prepare():
    global cal, teacher, student
    init()
    exp.study.env.camera.clear_water = True
    with np.load(OUT / "grasp_reference.npz") as f:
        cal = dict(f)
    teacher = Teacher().eval()
    student = Student().eval()


def reward(row):
    g = row["grasp"]
    errors = [10 if x is None else float(x) for x in g["initial_error_mm"]]
    consistency = float(np.mean(np.exp(-np.array(errors) / 0.5))) * float(
        all(g["initial_contact"])
    )
    grip = consistency + 0.45 * g["steady_recheck"] + 0.7 * g["retained"]
    approach = float(row["actual_approach_tick"] is not None)
    match = 1 / (1 + row["windows"].get("closest_factor", 1e6))
    return float(
        grip
        + 0.5 * (row["release_step"] is not None)
        + 0.5 * min(row["caught_ml"] / 140, 1)
        + approach
        + 1.5 * match
        + 3 * row["new_seat"]
        + 2 * (row["closed"] is not None)
        + 8 * row["success"]
        - 0.7 * row["false_turn"]
        - float(row["spilled_ml"] > 8 or row["max_cup_motion_m"] > 0.003)
    )


def compact(r, c):
    r["optics"] = "clear_station_v1"
    r["visual_input"] = "full_head_rgb"
    r.pop("trace")
    r.pop("track")
    r["transfer_entry"] = r["entry"]
    r["entry"] = ".".join(r["hashes"][0])
    r["score"] = reward(r)
    if isinstance(c, Joint):
        r["peak"] = c.peak_joint.tolist()
    return r


