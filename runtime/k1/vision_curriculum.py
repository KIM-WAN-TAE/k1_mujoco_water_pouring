"""Train on short subgoals while evaluating only unassisted full rollouts."""

import json

import numpy as np

from vision_grasp import disturbance
from vision_stage_data import FOLDER, OFFSETS
from water_contact import relative

COUNT = {"full": 8, "align": 2, "engage": 6, "seal": 2}
# Thresholds apply to auxiliary guidance only. Real seat / seal gates do not change.
TOLERANCE = [(1.50, 0.15), (0.85, 0.09), (0.45, 0.05), (0.22, 0.025), (0.12, 0.012)]


class Clock:
    """Wait briefly for wrist tracking to settle before the first tightening stroke."""

    arms = np.r_[0:12, 24:26]

    def __init__(self, right, start):
        self.seat = 1759 if right else 1792
        self.hold = 0
        self.still = 0
        self.finished = start >= self.seat
        self.velocity = None

    def phase(self, tick, sensor, prev):
        phase = tick - self.hold
        if not self.finished and phase >= self.seat - 4 and sensor is not None:
            speed = float(np.linalg.norm(sensor[38:76][self.arms]))
            err = float(np.linalg.norm((sensor[:38] - prev)[self.arms]))
            self.velocity = speed
            self.still = self.still + 1 if speed < 0.115 and err < 0.015 else 0
            if self.still >= 2 or self.hold >= 40:
                self.finished = True
            else:
                self.hold += 4
                phase = self.seat - 4
        return max(phase, self.seat - 4) if self.hold and not self.finished else phase


class Milestones:
    """Scoring reads MuJoCo state. No contact state is supplied to the policy."""

    def __init__(self, env, task, level):
        self.task = task
        self.level = level
        self.preseated = env.seat is not None
        self.best = 0.0
        self.minyaw = None
        self.duration = 0
        self.streak = 0
        self.hit = False
        self.previous = self.potential(env) if env.ticks else 0.0
        self.streak = 0
        self.hit = False

    def potential(self, env):
        if env.seat is None:
            gap, rot = relative(env.data)
            mm = float(1000 * np.linalg.norm(gap))
            rad = float(np.linalg.norm(rot))
            distance, angle = TOLERANCE[
                min(4, self.level + 2) if self.task == "align" else self.level
            ]
            interface = env.trial.interface
            contact = min(1.0, interface.duration / 40)
            self.duration = max(self.duration, interface.duration)
            self.streak = self.streak + 1 if mm < distance and rad < angle else 0
            self.hit |= self.streak >= 3
            # Current potential, not cumulative time spent near the target.
            return float(
                0.6 * np.exp(-mm / 9)
                + 0.8 * np.exp(-rad / 0.14)
                + 1.2 * np.exp(-mm / distance - rad / angle)
                + 0.5 * contact * np.exp(-mm / 2)
                + 0.8 * np.exp(-mm / 0.22 - rad / 0.022)
            )
        yaw = abs(float(env.data.joint("cap_yaw").qpos[0]))
        self.minyaw = min(yaw, self.minyaw if self.minyaw is not None else yaw)
        interface = env.trial.interface
        loaded = min(1.0, interface.loads / 10, interface.flanks.loaded / 10)
        return float(
            4.2
            + 2.5 * (1 - min(yaw / 2.765, 1.0))
            + 0.8 * np.exp(-yaw / 0.18)
            + loaded * np.exp(-yaw / 0.12)
            + 1.5 * (env.closed is not None)
            + 0.4 * min(env.stable / 50, 1)
        )

    def reward(self, env):
        if env.ticks < 1450 or env.release_step is None or env.caught < 75:
            return 0.0
        value = self.potential(env)
        diff = value - self.previous
        self.previous = value
        self.best = max(self.best, value)
        return diff

    def result(self, env, info):
        seat = env.seat is not None and not self.preseated
        achieved = {
            "full": info["success"],
            "align": self.hit or seat,
            "engage": seat,
            "seal": env.closed is not None,
        }[self.task]
        return {
            "task": self.task,
            "level": self.level,
            "subgoal": bool(achieved),
            "started_seated": self.preseated,
            "new_seat": seat,
            "min_abs_yaw_rad": self.minyaw,
            "peak_contact_ms": self.duration * 0.5,
            "peak_stage_potential": self.best,
        }


def matched_stress(val, seed=410527):
    rng = np.random.default_rng(seed)
    return [
        s
        | {
            "disturbance": disturbance(
                rng, j % 3, ("bottle", "cap", "both")[(j // 3 + j) % 3]
            )
        }
        for j, s in enumerate(val)
    ]
