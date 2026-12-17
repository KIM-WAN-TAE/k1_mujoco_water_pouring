"""Reinitialize the cap alignment policy, compare paired DAPG and clipped PPO updates."""

import argparse
import copy
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vision_alignment_dapg as exp
from vision_alignment_audit import paired
from vision_curriculum import matched_stress
from vision_paced_data import BASE, CHECKS, LABELS, RECORD, digest
from vision_station import Guard, atomic_json, load, par, torch
from vision_wide import datasets, sample


def panel(dest, seed, count, tr, seen):
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "protocol.json"
    if file.exists():
        data = load(file)
        assert data["seed"] == seed
        clean = data["layouts"]
    else:
        rng = np.random.default_rng(seed)
        clean = [
            sample(rng, tr, h, 0.94) for _ in range(count) for h in ("left", "right")
        ]
        assert len(
            {tuple(s["placement"]) for s in clean} - seen - exp.audit_history()[1]
        ) == len(clean)
        atomic_json(file, {"layouts": clean, "seed": seed})
    return clean + matched_stress(clean, seed=seed + 1)


