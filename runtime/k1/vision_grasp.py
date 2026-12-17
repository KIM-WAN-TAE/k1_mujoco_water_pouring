"""Grasp perturbations and training-only calibration. Object state is scorer-only."""

import json

import mujoco as mj
import numpy as np

from vision_fixed import fixed_model
from vision_guard import Guard, atomic_json
from vision_wide_data import OUT, WIDE


def frames(m, right):
    sides = ("right", "left") if right else ("left", "right")
    return np.array([m.body(s + "_palm_tcp").id for s in sides]), np.array(
        [m.body(s).id for s in ("water_bottle", "bottle_cap")]
    )


def offsets(d, ids):
    palms, objects = ids
    return np.einsum(
        "nji,nj->ni", d.xmat[palms].reshape(2, 3, 3), d.xpos[objects] - d.xpos[palms]
    )


RECOVERY_TICKS = (350, 360, 370, 380)


def disturbance(rng, level, mode):
    """Hidden smooth Cartesian tracking bias for the approach and finger closure."""
    mm, deg = [(0.35, 0.25), (0.9, 0.65), (1.8, 1.3), (3.0, 2.0)][level]
    out = np.zeros((2, 6))
    for i, role in enumerate(["bottle", "cap"]):
        if mode not in (role, "both"):
            continue
        for j, amp in [(0, 0.001 * mm), (3, np.deg2rad(deg))]:
            a = rng.normal(size=3)
            out[i, j : j + 3] = a / np.linalg.norm(a) * amp * rng.uniform(0.65, 1.0)
    return {
        "level": level,
        "role": mode,
        "offset": out.tolist(),
        "mm_bound": mm,
        "deg_bound": deg,
    }


def apply_bias(a, t, offset):
    if offset is None or t < 25 or t >= 250:
        return a
    b = a.copy()
    for j, (first, last) in enumerate(((25, 115), (58, 196))):
        ramp = np.clip(min((t - first) / 38.0, (last + 54 - t) / 54.0), 0.0, 1.0)
        b[18 * j : 18 * j + 6] += offset[j] * ramp * ramp * (3 - 2 * ramp)
    return b


class Grasp:
    def __init__(self, env, cal):
        self.ids = frames(env.model, env.right)
        self.ref = np.array(cal["ref"])
        self.limit = np.array(cal["error_limit_mm"])
        self.nominal = np.array(cal["drift"])
        self.slip_limit = np.array(cal["slip_limit_mm"])
        self.recheck = cal.get("recheck")
        self.residuals = []
        self.reliable = 0
        self.error = [None, None]
        self.touched = [False, False]
        self.start = None
        self.peak = np.zeros(2)
        self.flow = 0
        self.lost = [0, 0]
        self.run = [0, 0]
        self.worst = [0, 0]
        self.held = 0
        self.checked = 0
        self.score = 0.0
        self.labels = np.zeros(env.model.ngeom, dtype=np.uint8)
        for i, obj in enumerate(self.ids[1]):
            self.labels[env.model.geom_bodyid == obj] = i + 1
            mask = (8 if env.right else 4) if i == 0 else (4 if env.right else 8)
            self.labels[(env.model.geom_contype & mask) != 0] = i + 3

    def step(self, env):
        t = env.ticks
        if t > 1450 or t < 95:
            return 0.0
        d = env.data
        pair = self.labels[d.contact.geom]
        pair = pair[:, 0] * 8 + pair[:, 1]
        grip = bool(((pair == 25) | (pair == 11)).any())
        pinch = bool(((pair == 34) | (pair == 20)).any())
        contact = (grip, pinch)
        reward = 0.0
        if t in (118, 180):
            i = int(t == 180)
            err = float(1000 * np.linalg.norm(offsets(d, self.ids)[i] - self.ref[i]))
            self.error[i] = err
            self.touched[i] = contact[i]
            reward += float(0.5 * np.exp(-err / self.limit[i]) if contact[i] else -0.4)
        if self.recheck is not None and t in RECOVERY_TICKS:
            # Same absolute tolerances as the first grip, evaluated during the next grasp cycle.
            target = self.recheck[RECOVERY_TICKS.index(t)]
            error = 1000 * np.linalg.norm(offsets(d, self.ids) - target, axis=1)
            self.residuals.append(error.tolist())
            good = bool(grip and pinch and (error <= self.limit).all())
            self.reliable += int(good)
            reward += 0.32 * float(
                np.exp(-error / self.limit) @ np.asarray(contact, dtype=float)
            )
            reward += 0.20 if good else (-0.18 if not (grip and pinch) else 0.0)
        if 100 <= t <= 220:
            reward += 0.002 if grip else -0.005
        if 154 <= t <= 207:
            reward += 0.004 if pinch else -0.006
        if env.emitting:
            self.flow += 1
            for i, touch in enumerate(contact):
                self.lost[i] += int(not touch)
                self.run[i] = 0 if touch else self.run[i] + 1
                self.worst[i] = max(self.worst[i], self.run[i])
            reward += 0.002 if grip and pinch else -0.02
        if 900 <= t <= 1450 and t % 5 == 0:
            self.checked += 1
            self.held += int(grip and pinch)
            pos = offsets(d, self.ids)
            if self.start is None:
                self.start = pos
            drift = np.linalg.norm(
                (pos - self.start) * 1000 - self.nominal[(t - 900) // 5], axis=1
            )
            self.peak = np.maximum(self.peak, drift)
            reward += (
                0.005 * float(np.exp(-drift / self.slip_limit).mean())
                if grip and pinch
                else -0.015
            )
        self.score += reward
        return reward

    def result(self):
        ok = all(self.touched) and all(
            v is not None and v <= limit for v, limit in zip(self.error, self.limit)
        )
        stable = (
            self.flow >= 150
            and sum(self.lost) == 0
            and self.checked == 111
            and self.held >= 109
        )
        return {
            "initial_error_mm": self.error,
            "recheck_mm": self.residuals,
            "steady_recheck": self.reliable >= 3,
            "recovered": bool(not ok and self.reliable >= 3),
            "initial_contact": self.touched,
            "precise": bool(ok),
            "flow_ticks": self.flow,
            "lost_ticks": self.lost,
            "longest_loss_ticks": self.worst,
            "held_samples": self.held,
            "checked_samples": self.checked,
            "retained": stable,
            "drift_from_demo_mm": self.peak.tolist() if self.checked else None,
            "precise_and_retained": bool(ok and stable),
            "reward": self.score,
        }


def grasp_summary(rows):
    return {
        "count": len(rows),
        **(
            {
                "recovered": sum(r["grasp"]["recovered"] for r in rows),
                "recovered_and_retained": sum(
                    r["grasp"]["recovered"] and r["grasp"]["retained"] for r in rows
                ),
            }
            if rows and "recovered" in rows[0]["grasp"]
            else {}
        ),
        "precise": sum(r["grasp"]["precise"] for r in rows),
        "retained": sum(r["grasp"]["retained"] for r in rows),
        "precise_and_retained": sum(r["grasp"]["precise_and_retained"] for r in rows),
        "poured": sum(
            r["caught_ml"] >= 75
            and r["spilled_ml"] <= 8
            and r["max_cup_motion_m"] <= 0.003
            for r in rows
        ),
        "seated": sum(r["new_seat"] for r in rows),
        "closed": sum(r["closed"] is not None for r in rows),
        "completed": sum(r["success"] for r in rows),
    }
