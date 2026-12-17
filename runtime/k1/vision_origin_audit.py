"""Fresh full-reset audit of grasp, carry, alignment and physical seat confirmation."""

import hashlib
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

import vision_active_recovery as ar
from vision_active_train import (
    Guard,
    atomic_json,
    configure,
    exp,
    link,
    load,
    policy,
    torch,
)
from vision_alignment_servo import EncoderServo
from vision_grasp import frames, offsets
from vision_seat_rotation import clamp_group
from water_contact import relative

OUT = link.ROOT / "origin_v1"
REF = link.ROOT / "vector_v4" / "frozen_v3.pt"
SEED = 457319
TIMES = tuple(range(76, 221, 4))


def truth(env):
    pos, rv = relative(env.data)
    if env.right:
        pos *= [1, -1, 1]
        rv *= [-1, 1, -1]
    return pos, rv


class PoseServo(EncoderServo):
    """Teacher only. Motor corrections see the actual error, never force engagement."""

    def apply(self, t, base):
        if t < -160 or t >= 64:
            return super().apply(t, base)
        env = exp.study.env
        gap, rv = truth(env)
        if env.seat is None and t < 50:
            if t >= -95:
                if self.height is None:
                    self.height = max(0, gap[2])
                goal = self.height * np.clip((-t - 25) / 70, 0, 1)
                self.extra[0] += np.clip(
                    0.085 * (np.array([0.0, 0.0, goal]) - gap), -0.0005, 0.0005
                )
            step = np.clip(-0.073 * rv, -0.012, 0.012)
            self.extra[1] = (
                Rotation.from_rotvec(step) * Rotation.from_rotvec(self.extra[1])
            ).as_rotvec()
            self.extra = clamp_group(self.extra)
        return base + self.extra * np.clip((64 - t) / 15, 0, 1)


class ActualClock(ar.ActiveClock):
    def phase(self, tick, phase, seat, c):
        if (
            not self.passed
            and phase >= seat + 28
            and not self.probing
            and self.started is None
        ):
            self.adjusted = float(exp.study.env.seat is not None)
        return super().phase(tick, phase, seat, c)


class Origin(policy.Controller):
    def __init__(self, h, mode):
        super().__init__(h, policy.models, "eval")
        self.variant = mode
        self.reapproach = (
            ActualClock() if mode in ("gate", "oracle", "teacher") else ar.ActiveClock()
        )
        self.recovery_budget = self.reapproach.budget
        if mode in ("pose", "oracle", "teacher"):
            enhanced = PoseServo.__new__(PoseServo)
            enhanced.__dict__.update(self.inner.__dict__)
            enhanced.controller = enhanced
            self.inner = self.term.controller = self.term.inner = enhanced
        self.ids = frames(exp.study.env.model, h == "right")
        self.track = {}
        self.hashes = {}
        self.approach = []
        self.held = []
        self.force = []
        self.history = []
        self.stage0 = None

    def observe_transfer(self, env, sensor, value, phase, seat):
        super().observe_transfer(env, sensor, value, phase, seat)
        t = env.ticks
        if t in TIMES or t in (340, 716, 788, 900, 1200, 1500, 1576):
            self.track[t] = offsets(env.data, self.ids).tolist()
        if t in (0, 80, 116, 180, 252, 716, 900, 1252, 1576, 1680, 1760, 1860):
            self.hashes[t] = [
                hashlib.blake2b(x.tobytes(), digest_size=10).hexdigest()
                for x in (env.data.qpos, sensor[:76], sensor[76:])
            ]
        if 900 <= t <= 1500 and t % 20 == 0:
            self.held.append(offsets(env.data, self.ids))
        if -160 <= phase - seat < 32 and env.seat is None:
            pos, rv = truth(env)
            self.approach.append(
                [
                    int(phase - seat),
                    *pos * 1000,
                    *rv,
                    env.trial.interface.duration * 0.5,
                ]
            )

    def result(self, sc, r):
        env = exp.study.env
        env.check_fixed()
        assert (
            r["start_tick"] == 0 and not r["started_seated"] and not r["continuation"]
        )
        assert not r["success"] or (r["new_seat"] and r["closed"] is not None)
        a = self.reapproach
        win = env.diagnostics()
        meta = {
            k: r[k]
            for k in (
                "id",
                "success",
                "seat",
                "closed",
                "end_tick",
                "actual_approach_tick",
                "spilled_ml",
                "caught_ml",
                "max_cup_motion_m",
                "grasp",
                "new_seat",
                "release_step",
            )
        }
        meta.update(
            mode=self.variant,
            hand=self.hand,
            placement=sc["placement"],
            stress="disturbance" in sc,
            entry=self.entry,
            hashes=self.hashes,
            windows=win,
            trace=self.approach,
            track=self.track,
            retries=a.retries,
            decisions=a.decisions,
            false_turn=bool(
                a.passed and (r["seat"] is None or a.decisions[-1][0] <= r["seat"])
            ),
        )
        return meta


def init():
    policy.init("ORIGIN")
    ar.actor = ar.policy().eval()
    ar.explorer = ar.Explorer().eval()
    s = link.read_pt(REF)
    configure(s)
    policy.models.load_state_dict(s["model"])
    policy.online = s["online"]


def run(sc, c, seed=SEED):
    torch.manual_seed(seed)
    r, _ = exp.previous.execute(sc, c)
    return c.result(sc, r)


def pool_data():
    tr, bank, held, known = link.pools()
    held.update(exp.audit_history()[1])
    for name in ("linked_v1", "contact_v2", "active_v3", "vector_v4", "origin_v1"):
        for fn in (link.ROOT / name).glob("**/protocol.json"):
            panel = load(fn)
            if isinstance(panel, dict):
                held.update(tuple(s["placement"]) for s in panel.get("layouts", []))
    for h in bank:
        seen = set()
        clean = []
        for sc in bank[h]:
            key = tuple(sc["placement"])
            if key in held or key in seen:
                continue
            seen.add(key)
            assert sc["split"] == "train"
            clean.append(sc)
        bank[h] = clean
    return tr, bank, held, known


