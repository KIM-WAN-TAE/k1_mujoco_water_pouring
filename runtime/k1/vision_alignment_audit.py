"""One-shot paired full-task audit for a frozen alignment checkpoint, clustered by layout."""

import argparse
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_alignment_dapg as training
from vision_curriculum import matched_stress
from vision_station import Guard, atomic_json, load, par, torch
from vision_wide import datasets, sample


def paired(rows):
    pairs = {}
    for r, c in zip(rows["reference"], rows["candidate"], strict=True):
        assert (r["placement"], r["stress"], r["hand"], r["start_tick"]) == (
            c["placement"],
            c["stress"],
            c["hand"],
            0,
        ) and r["start_tick"] == 0
        pairs.setdefault(tuple(c["placement"]), []).append(
            int(c["success"]) - int(r["success"])
        )
    effects = np.array([sum(d) for d in pairs.values()])
    # Exact sign randomization of paired layout effects. Both grasp conditions stay together.
    counts = {0: 1}
    for d in effects[effects != 0].tolist():
        following = {}
        for score, n in counts.items():
            for delta in (-d, d):
                following[score + delta] = following.get(score + delta, 0) + n
        counts = following
    flat = [v for values in pairs.values() for v in values]
    return {
        "layouts": len(effects),
        "candidate_only": flat.count(1),
        "reference_only": flat.count(-1),
        "ties": flat.count(0),
        "layout_positive_negative": [
            int((effects > 0).sum()),
            int((effects < 0).sum()),
        ],
        "one_sided_p": sum(v for k, v in counts.items() if k >= effects.sum())
        / sum(counts.values()),
    }


