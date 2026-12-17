from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""Auxiliary readout on a frozen DAPG policy for signed pre-contact alignment error."""

import json
from pathlib import Path

import numpy as np

from vision_guard import atomic_json

D = (
    RUNTIME_ASSETS
    / "water_runs/vision_baseline/continual/wide/tactile/touch_trial"
)
DECIDE = -96
# The final frame is available 0.96s before nominal seating. Span 0.20 seconds.
N = 6
LIMIT = np.array([0.003, 0.12])


def features(frames, touch):
    h = np.asarray(frames[-N:])
    assert h.shape == (N, 270) and np.all(h[:, 0] <= DECIDE + 3)
    # Actor representation, joint state and forward kinematics are shared by both arms of the study.
    state = h[:, 1:39]
    parts = [h[:, 101:198].mean(0), state.mean(0), state[-1] - state[0], h[-1, 77:101]]
    if touch:
        grid = h[:, 198:].reshape(N, 8, 9)
        f = grid.sum(2)
        xy = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), axis=-1).reshape(9, 2)
        cop = (grid @ xy) / np.maximum(f[:, :, None], 0.1)
        log = np.log1p(f.clip(0, 80))
        parts.extend(
            [
                log.mean(0),
                log.std(0),
                log[-2:].mean(0) - log[:2].mean(0),
                cop.mean(0).ravel(),
                (cop[-1] - cop[0]).ravel(),
            ]
        )
    return np.concatenate(parts)


def infer(model, x):
    z = (x - model["mean"]) / model["scale"]
    return z @ model["w"] + model["bias"]


def limit(v, limits=LIMIT):
    return v / np.maximum(1, np.linalg.norm(v, axis=1) / limits)[:, None]


class Feedback:
    def __init__(self, hand, name):
        self.hand = hand
        self.touch = name.startswith("touch")
        self.name = name
        self.frames = []
        self.pred = None
        self.target = np.zeros((2, 3))
        self.maximum = np.zeros(2)
        self.gain = 1.0
        self.support = 1.0
        if name != "repeat":
            with np.load(
                D / (hand + ("_touch" if self.touch else "_state") + ".npz")
            ) as f:
                self.model = dict(f)

    def observe(self, x):
        if self.name == "repeat":
            return
        self.frames.append(x)
        self.frames = self.frames[-N:]
        if self.pred is None and x[0] >= DECIDE:
            self.pred = infer(self.model, features(self.frames, self.touch))
            assert np.isfinite(self.pred).all()
            profile = self.name.split("_")[1]
            if profile == "balanced":
                self.gain = [0.28, 0.85] if self.hand == "left" else [0.55, 0.45]
            else:
                self.gain = [{"soft": 0.45, "normal": 0.85, "firm": 1.2}[profile]] * 2
            forecast = self.pred[:6].reshape(2, 3).copy()
            forecast[0] *= 0.001
            # Leave a little margin along the approach axis when contact is likely.
            forecast[0, 2] *= 1 - 0.4 * np.clip(self.pred[6], 0, 1)
            reliability = np.clip(1.25 - self.pred[7], 0.0, 1.0)
            self.target = limit(-np.array(self.gain)[:, None] * forecast) * reliability
        if self.touch:
            forces = x[198:].reshape(8, 9).sum(-1)
            # Fade out new motion on lost opposition between the two cap fingertips.
            self.support += 0.35 * (float(np.min(forces[4:6]) > 0.12) - self.support)

    def apply(self, t, base):
        if self.pred is None or t >= 64:
            return base
        frac = float(np.clip(min((t - DECIDE) / 62, (64 - t) / 48), 0, 1))
        extra = self.target * (frac**2 * (3 - 2 * frac)) * self.support
        total = limit(base + extra)
        self.maximum = np.maximum(self.maximum, np.linalg.norm(total, axis=1))
        return total

    def stats(self):
        return {
            "prediction": None if self.pred is None else self.pred.tolist(),
            "max_mm_rad": (self.maximum * [1000, 1]).tolist(),
            "gain": self.gain,
        }


def encode_input(actor, env, kin, sensor, value, phase, seat):
    from vision_improve import torch

    # Only causal fingertip and robot signals enter the decision.
    grid = env.trial.robot.tactile.grid(env.data)
    if env.right:
        grid = grid[::-1]
    force = grid.sum((-1, -2)).reshape(-1)
    assert np.allclose(
        np.log1p(force.clip(0, 80)) / 2, value.numpy()[523:531], atol=1e-5
    )
    kin.start(sensor)
    pos = kin.ik.xpos[kin.palms].copy()
    rot = kin.ik.xmat[kin.palms].copy()
    with torch.no_grad():
        hidden = actor.state(value).numpy()
    x = np.r_[phase - seat, sensor[:76], pos.ravel(), rot.ravel(), hidden, grid.ravel()]
    return x


class LiveCorrection:
    """Online sensor path. No saved trajectories or scorer labels at inference."""

    def __init__(self, actor, hand, name="touch_balanced"):
        self.actor = actor
        self.controller = Feedback(hand, name)

    def record(self, env, kin, sensor, value, phase, seat):
        if phase <= seat + 60:
            self.controller.observe(
                encode_input(self.actor, env, kin, sensor, value, phase, seat)
            )


