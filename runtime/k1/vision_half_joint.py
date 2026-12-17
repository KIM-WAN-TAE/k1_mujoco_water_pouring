"""Matched full-reset joint and finger-force history experiment."""

import copy
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import vision_half_match as m
import vision_half_temporal as prior
from vision_half_match import (
    ROOT,
    D,
    Guard,
    atomic_json,
    credit,
    hp,
    link,
    p,
    read,
    stream,
    torch,
)
from vision_joint_load import JOINT_END, STATIC, WIDTH, History, deltas, measurements

BASE = ROOT / "half_match"
TOUCH = ROOT / "half_temporal"


from policy.common.model import Actor


class Student(hp.Student):
    mask = None

    def __init__(self, h, train, variant):
        super().__init__(h, train, variant)
        self.window = History(h)

    def observe_transfer(self, env, sensor, value, phase, seat):
        super().observe_transfer(env, sensor, value, phase, seat)
        if env.ticks >= 1500:
            self.window.add(env.ticks, sensor, env.trial.robot.tactile.grid(env.data))

    def action_features(self, env, t, sensor, g):
        x = np.concatenate(
            [
                super().action_features(env, t, sensor, g),
                self.window.value(env.ticks, sensor, g),
            ]
        )
        if self.mask is not None:
            assert not self.train_mode
            x[self.mask] = 0.0
        return x


class NoLoad(Student):
    mask = slice(JOINT_END, WIDTH)


class NoMotion(Student):
    mask = slice(STATIC, JOINT_END)


def init():
    hp.init()
    p.net = Actor().eval()


def dataset(rows):
    bc, expert, groups = prior.dataset(rows)
    extra = [[], []]
    checked = 0
    for r in rows:
        h = r["hand"]
        with (
            np.load(hp.BASE / r["file"]) as d,
            np.load(m.LAB / "labels" / (r["id"] + ".npz")) as z,
        ):
            ticks = d["observation_tick"]
            s = d["sensor"]
            g = d["tactile_n"]
            q, load = measurements(h, s, g)
            ph = d["phase"][ticks] - p.SEAT[h]
            ix = np.flatnonzero((ph >= -105) & (ph <= 27))
            j = z["t"] // 4
            for arr, ids in zip(extra, (ix, j), strict=True):
                arr.append(deltas(q, load, ids))
            if len(j):
                assert ticks[j].min() >= 1512
                history = History(h)
                found = []
                for i in range(375, j.max() + 1):
                    history.add(ticks[i], s[i], g[i])
                    if i in j:
                        found.append(history.value(ticks[i], s[i], g[i]))
                np.testing.assert_array_equal(found, extra[1][-1])
                checked += len(found)

    def combine(batch, parts):
        x, y = batch
        delta = torch.from_numpy(np.concatenate(parts))
        torch.testing.assert_close(delta[:, 76:], x[:, 196::5], rtol=0, atol=0)
        assert torch.isfinite(delta).all()
        return torch.cat([x[:, :STATIC], delta], dim=1), y

    assert checked == len(expert[0])
    return combine(bc, extra[0]), combine(expert, extra[1]), groups


def sensitivity(actor, folder, batch):
    blocks = []
    for row in batch:
        if row["n"]:
            with np.load(folder / f"{row['index']:03d}.npz") as z:
                blocks.append(z["x"])
    x = torch.from_numpy(np.concatenate(blocks))
    assert x.shape[1] == WIDTH and torch.isfinite(x).all()
    report = {"actions": len(x)}
    with torch.no_grad():
        base = actor(x)[0]
        for key, mask in [("motion", NoMotion.mask), ("load", NoLoad.mask)]:
            off = x.clone()
            off[:, mask] = 0.0
            shift = (base - actor(off)[0]).abs().mean(1)
            assert torch.isfinite(shift).all() and shift.max() > 0
            report[key] = {
                "changed": int((shift > 1e-7).sum()),
                "mean_abs_shift": float(shift.mean()),
            }
    return report


def paired(reference, rows):
    result = prior.effect(reference, rows)
    result["joint_load"] = result.pop("temporal")
    return result


