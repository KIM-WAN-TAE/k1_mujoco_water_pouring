"""Temporal tactile PPO/DAPG evaluated against the fixed matched static experiment."""

import copy
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_half_match as m
from vision_half_match import (
    ROOT,
    D,
    Guard,
    atomic_json,
    credit,
    exp,
    hp,
    link,
    p,
    read,
    stream,
    torch,
)
from vision_touch_window import EXTRA, Window, changes

WIDTH = 196 + EXTRA


def dataset(rows):
    bc = []
    expert = []
    for r in rows:
        assert (
            r["verified"]
            and r["split"] == "train"
            and r["success"]
            and 75 <= r["caught_ml"] <= 85
        )
        h = r["hand"]
        with (
            np.load(hp.BASE / r["file"]) as d,
            np.load(m.LAB / "labels" / (r["id"] + ".npz")) as z,
        ):
            assert str(z["sha256"]) == r["sha256"]
            ticks = d["observation_tick"]
            assert np.array_equal(ticks, np.arange(len(ticks)) * 4)
            ph = d["phase"][ticks] - p.SEAT[h]
            ix = np.where((ph >= -105) & (ph <= 27))[0]
            a = d["joint_target"]
            s = d["sensor"]
            g = d["tactile_n"]

            def static(indices, h=h, ph=ph, s=s, a=a, ticks=ticks, g=g):
                return np.stack(
                    [p.features(h, ph[i], s[i], a[ticks[i] - 1], g[i]) for i in indices]
                )

            x = np.c_[static(ix), changes(h, g, ix)]
            y = (a[ticks[ix] + 3] - a[ticks[ix] - 1]) / 0.012
            bc.append((x, y.clip(-3, 3)))
            if len(z["t"]):
                j = z["t"] // 4
                assert np.array_equal(ticks[j], z["t"]) and np.all(z["t"] <= r["seat"])
                np.testing.assert_allclose(static(j), z["x"], atol=2e-6, rtol=1e-6)
                expert.append(
                    (
                        np.c_[z["x"], changes(h, g, j)],
                        z["y"],
                        np.full(len(j), r["pair"]),
                    )
                )
    bx, by = map(np.concatenate, zip(*bc, strict=True))
    ex, ey, groups = map(np.concatenate, zip(*expert, strict=True))
    for z in (bx, by, ex, ey):
        assert np.isfinite(z).all()
    return (
        (torch.Tensor(bx), torch.Tensor(by)),
        (torch.Tensor(ex), torch.Tensor(ey)),
        groups,
    )


def effect(before, after):
    s = m.compare(before, after)
    return {
        "reference": s["ppo"],
        "temporal": s["dapg"],
        "gains": s["dapg_only"],
        "losses": s["ppo_only"],
        "delta_pp": s["delta_pp"],
        "paired_layout_ci95": s["paired_layout_ci95"],
    }


def save_model(model, path):
    if path.exists():
        assert m.check_weights(model, path)
    else:
        exp.save(path, model.state_dict())


