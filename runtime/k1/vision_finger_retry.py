"""Tactile final stroke with a frozen finger PPO and a trainable extra stroke."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vision_finger_ppo as p
from vision_finger_ppo import (
    FINGERS,
    ROOT,
    Guard,
    atomic_json,
    fixed_model,
    load,
    par,
    run,
    states,
    torch,
)

OUT = ROOT / "retry_01"
FIRST = ROOT / "stroke_01" / "candidate.pt"
SEED = 406177


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


class RetryControl:
    """Retiming only the pinch, followed by a tactile-conditioned tangential stroke."""

    limit = 0.24

    def __init__(self, base, policy, right, explore=False):
        self.base = p.FingerControl(base, right)
        self.right = right
        self.policy = policy
        self.explore = explore
        self.steps = []
        self.action = np.zeros(4)
        self.peak = self.max_force = 0.0
        self.offset = np.zeros(4)
        self.overload = False

    def command(self, t, env, nominal):
        if not -64 <= t <= 30:
            return nominal
        cmd = self.base.command(t, env, nominal).copy()
        force = env.trial.robot.tactile.grid(env.data)[0 if self.right else 1, :2].sum(
            (1, 2)
        )
        self.max_force = max(self.max_force, float(force.max()))
        if t >= (-28 if self.right else -40) and not self.steps and self.base.steps:
            x = self.base.steps[-1][0]
            with torch.no_grad():
                z = torch.from_numpy(x)
                u = (
                    self.policy.distribution(z).sample()
                    if self.explore
                    else self.policy(z)
                ).numpy()
            self.steps.append((x, u.copy()))
            self.action = np.clip(u, -1.0, 1.0)
        a, b, c, e = self.action
        if self.right:
            delay = 6 + 4 * c
            d = (
                smooth((t + 56) / 16)
                - smooth((t + 51) / 16)
                + smooth(t / 12)
                - smooth((t - delay) / 12)
            )
            ratio = smooth((t + 24) / 26) * (1 - smooth((t - 14) / 16))
            theta = [0.075 + 0.045 * a, -0.045 + 0.05 * b]
        else:
            delay = 5 + 4 * c
            d = smooth((t + 13) / 10) - smooth((t + 13 - delay) / 10)
            ratio = smooth((t + 40) / 29) * (1 - smooth((t - 2) / 16))
            theta = [0.045 * a, 0.085 + 0.068 * b]
        extra = np.empty(4)
        extra[[0, 2]] = ratio * np.array(theta)
        extra[[1, 3]] = d * np.array([0.187, 0.168]) + 0.018 * e * ratio
        # Latch high loaded contact only during the extra stroke.
        if ratio > 0 and force.max() > 8:
            self.overload = True
        if self.overload:
            extra[:] = 0
        self.offset += np.clip(extra - self.offset, -0.026, 0.026)
        cmd[FINGERS] += self.offset
        self.peak = max(self.peak, float(np.abs(cmd[FINGERS] - nominal[FINGERS]).max()))
        return cmd


