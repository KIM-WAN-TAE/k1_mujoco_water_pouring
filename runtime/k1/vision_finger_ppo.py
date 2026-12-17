"""PPO residual for the final loaded thumb/index stroke, trained on physical branches."""

import argparse
import copy
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import vision_finger_states as states
from vision_alignment_dapg import run, save
from vision_paced_release import finish
from vision_station import Guard, atomic_json, fixed_model, load, par, torch
from vision_wide_data import flip
from vision_worker_stream import publish

ROOT = states.OUT
N = 4
STD = 0.42
FINGERS = np.array([26, 27, 29, 30])
LIMIT = np.array([0.016, 0.026, 0.016, 0.026])
SEED = 2197741


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(31, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 24),
            torch.nn.Tanh(),
            torch.nn.Linear(24, N),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return torch.tanh(self.net(x))

    def distribution(self, x):
        return torch.distributions.Normal(self(x), STD)


class FingerControl:
    """Runtime inputs are the phase, joint tracking, tactile pressure and last action."""

    def __init__(self, actor, right, gain=1.0, explore=False):
        self.actor = actor
        self.right = right
        self.gain = gain
        self.explore = explore
        self.applied = np.zeros(N)
        self.desired = np.zeros(N)
        self.last = None
        self.next = -64
        self.steps = []
        self.peak = 0.0
        self.max_force = 0.0

    def command(self, t, env, nominal):
        if not -64 <= t < 22:
            return nominal
        grid = env.trial.robot.tactile.grid(env.data)[0 if self.right else 1, :2]
        force = grid.sum((1, 2))
        self.max_force = max(self.max_force, float(force.max()))
        if t >= self.next and t < 4:
            self.next = t + 12
            q = env.data.qpos[env.qidx]
            vel = env.data.qvel[env.vidx]
            if self.right:
                q, vel = flip(q), flip(vel)
            center = np.c_[
                grid[:, :, 2].sum(1) - grid[:, :, 0].sum(1),
                grid[:, 2, :].sum(1) - grid[:, 0, :].sum(1),
            ] / (0.25 + force[:, None])
            sense = np.r_[np.log1p(force) / 2, center.ravel()]
            delta = sense - self.last if self.last is not None else np.zeros_like(sense)
            self.last = sense
            x = (
                np.r_[
                    float(self.right),
                    t / 64,
                    1.0,
                    sense,
                    delta,
                    (nominal[FINGERS] - q[FINGERS]) * 20,
                    vel[FINGERS] * 0.4,
                    (nominal[FINGERS] - [0.77, -1.1, 0.02, 0.95]) * 5,
                    self.applied / LIMIT,
                ]
                .clip(-4, 4)
                .astype("f")
            )
            with torch.no_grad():
                z = torch.from_numpy(x)
                u = (
                    self.actor.distribution(z).sample()
                    if self.explore
                    else self.actor(z)
                ).numpy()
            self.steps.append((x, u.copy()))
            self.desired = np.clip(u, -1, 1) * LIMIT * self.gain
        # Preserve the existing release. Smooth corrections and taper on excessive pressure.
        ramp = float(np.clip(min((t + 64) / 8, (21 - t) / 18), 0, 1))
        guard = float(np.clip((8 - force.max()) / 2, 0, 1))
        self.applied += np.clip(
            0.35 * (self.desired * guard - self.applied), -0.003, 0.003
        )
        step = self.applied * ramp
        self.peak = max(self.peak, float(np.max(np.abs(step))))
        out = nominal.copy()
        out[FINGERS] = nominal[FINGERS] + step
        return out


def attach(controller, checkpoint):
    from vision_pacing import CLOSE

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy = Actor().eval().requires_grad_(False)
    policy.load_state_dict(saved["model"])
    controller.finger_close = CLOSE[controller.hand]
    if "retry" in saved:
        from vision_finger_retry import RetryControl

        retry = Actor().eval().requires_grad_(False)
        retry.load_state_dict(saved["retry"])
        controller.finger_control = RetryControl(
            policy, retry, controller.hand == "right"
        )
        return
    controller.finger_control = FingerControl(
        policy, controller.hand == "right", saved["gain"]
    )


