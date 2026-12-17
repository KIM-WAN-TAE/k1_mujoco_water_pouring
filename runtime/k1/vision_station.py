"""One robot-frame closing trajectory per bottle arm, independent of layout."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np
from scipy.spatial.transform import Rotation

from vision_active_touch import MeasuredEnv
from vision_motion import Kinematics, design
from vision_residual import restore_actor
from vision_wide import (
    RUN,
    Guard,
    atomic_json,
    core,
    datasets,
    fixed_model,
    models,
    par,
    read,
    signature,
    torch,
)
from vision_wide_data import OUT, WIDE, flip

VERSION = os.environ.get("HX4_STATION_VERSION") or (
    "station_v2" if (RUN / "station_v2" / "enabled").exists() else "station_v1"
)
assert VERSION in ["station_v1", "station_v2"]
ROOT = RUN / VERSION
ROOT.mkdir(parents=True, exist_ok=True)
HANDS = ("left", "right")
SEAT = {"left": 1792, "right": 1759}
CANDIDATES = ("demo", "fit", "alternate")
START, LOCK = 1252, 1396


def load(path):
    return json.loads(path.read_text())


def store_npz(path, **data):
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


class Station:
    def __init__(self, hand, mode):
        self.hand = hand
        self.mode = mode
        with np.load(ROOT / f"{hand}_{mode}.npz") as d:
            self.world = d["world"]
            self.R = d["R"]
            self.source = str(d["source"])
        s = np.clip((np.arange(len(self.world)) - START) / (LOCK - START), 0, 1)
        self.ramp = (s**3 * (10 + s * (-15 + 6 * s)))[:, None]

    def __call__(self, kin, plan):
        # Decode adds the initial palm offset and orientation. Remove them here,
        # so changing the initial grasp does not translate or rotate the station.
        fixed = self.world.copy()
        for i, j in enumerate((0, 18)):
            fixed[:, j : j + 2] -= kin.base
            rr = Rotation.from_rotvec(fixed[:, j + 3 : j + 6])
            fixed[:, j + 3 : j + 6] = (
                rr * Rotation.from_matrix(self.R[i] @ kin.R[i].T)
            ).as_rotvec()
        out = plan.copy()
        out[LOCK:] = fixed[LOCK:]
        section = slice(START + 1, LOCK)
        f = self.ramp[section]
        out[section] = plan[section] * (1 - f) + fixed[section] * f
        for j in (0, 18):
            orig = Rotation.from_rotvec(plan[section, j + 3 : j + 6])
            final = Rotation.from_rotvec(fixed[section, j + 3 : j + 6])
            out[section, j + 3 : j + 6] = (
                Rotation.from_rotvec((final * orig.inv()).as_rotvec() * f) * orig
            ).as_rotvec()
            np.testing.assert_allclose(
                out[LOCK:, j : j + 2] + kin.base,
                self.world[LOCK:, j : j + 2],
                atol=1e-8,
            )
        assert np.isfinite(out).all() and np.array_equal(
            plan[: START + 1], out[: START + 1]
        )
        self.complete = out
        self.initial_xy = kin.base.copy()
        self.initial_rotation = kin.R.copy()
        return out


class Capture:
    def __init__(self, env, save):
        self.env = env
        self.save = save
        self.frame = []
        self.moves = []
        self.trace = []

    def __call__(self, tick, phase, sensor, x, u, plan, command, target):
        if self.save:
            if tick % 4 == 0:
                raw = self.env.trial.robot.tactile.grid(self.env.data)
                if self.env.right:
                    raw = raw[::-1]
                self.frame.append((tick, sensor.copy(), x.copy(), u.copy(), raw.copy()))
            self.moves.append((phase, plan.copy(), command.copy(), target.copy()))
        if tick >= LOCK and tick % 4 == 0:
            d = self.env.data
            self.trace.append(
                np.r_[
                    tick,
                    phase,
                    d.body("thread_carrier").xpos,
                    d.body("bottle_cap").xpos,
                ]
            )

    def persist(self, file, path):
        t, s, x, a, g = map(np.stack, zip(*self.frame))
        phase, prior, cmd, joint = map(np.stack, zip(*self.moves))
        assert s.shape[1] == 508 and x.shape[1] == 539 and np.isfinite(x).all()
        assert len(t) == len(range(0, len(joint), 4))
        np.testing.assert_allclose(
            np.log1p(g.sum((-1, -2)).reshape(len(g), 8).clip(0, 80)) / 2,
            x[:, 523:531],
            atol=1e-5,
        )
        store_npz(
            file,
            complete_prior=path.complete,
            initial_xy=path.initial_xy,
            initial_rotation=path.initial_rotation,
            tick=t,
            sensor=s,
            observation=x,
            action=a,
            tactile_grid=g.astype("f"),
            phase=phase,
            prior=prior,
            command=cmd,
            joint_target=joint,
            scoring_only=np.asarray(self.trace),
        )


