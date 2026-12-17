"""On-policy residual from the bimanual transfer through release, always from a full reset."""

import argparse
import copy
import hashlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import vision_alignment_dapg as exp
from vision_curriculum import matched_stress
from vision_finger_ppo import attach
from vision_paced_data import digest
from vision_paced_status import ROOT
from vision_pacing import CLOSE
from vision_residual import pivot
from vision_station import SEAT, START, Guard, atomic_json, load, par, torch

OUT = ROOT / "linked_v1"
OLD = ROOT / "retrain_both"
SEED = 731308
HANDS = ("left", "right")
STAGES = ("transfer", "align", "turn", "release")
LIMITS = np.array(
    [
        [0.00060, 0.00060, 0.00045, 0.008, 0.008, 0.009, 0.005, 0.005],
        [0.00020, 0.00020, 0.00018, 0.003, 0.003, 0.004, 0.003, 0.003],
        [0.00006, 0.00006, 0.00014, 0.002, 0.002, 0.009, 0.004, 0.004],
        [0.00005, 0.00005, 0.0001, 0.001, 0.001, 0.006, 0.004, 0.004],
    ]
)


def stage(phase, hand):
    if phase < START or phase >= CLOSE[hand] + 64:
        return None
    if phase < SEAT[hand] - 160:
        return 0
    if phase < SEAT[hand] + 32:
        return 1
    return 2 if phase < CLOSE[hand] - 64 else 3


class Linked(torch.nn.Module):
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.net = nn.Sequential(
            nn.Linear(97 + 16 + 76 + 4 + 3 + 8, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 8),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).tanh()

    def distribution(self, x):
        return torch.distributions.Normal(self(x), 0.20)


class Tracked(exp.Controller):
    entry = None

    def observe_transfer(self, env, sensor, value, phase, seat):
        if self.entry is None and phase >= START:
            key = hashlib.sha256(env.data.qpos.tobytes())
            key.update(env.data.qvel.tobytes())
            key.update(sensor.tobytes())
            self.entry = key.hexdigest()


class Transfer(Tracked):
    def __init__(self, hand, model, sample):
        super().__init__(hand, "jointRL" if sample else "joint")
        self.link = model
        self.sample = sample
        self.trace = []
        self.last_stage = None
        self.next_tick = 0
        self.u = np.zeros(8)
        self.filtered = np.zeros(8)
        self.offset = np.asarray(
            exp.study.params[hand]["calibration"]["ref"][1], float
        ).copy()
        if hand == "right":
            self.offset[1] *= -1
        self.peaks = np.zeros(4)
        self.overload = 0.0
        self.drop_samples = 0
        self.carry_samples = 0
        attach(self, OUT / "fingers.pt")

    def observe_transfer(self, env, sensor, value, phase, seat):
        super().observe_transfer(env, sensor, value, phase, seat)
        # No object state, contact IDs, seat flag or yaw is an actor input.
        k = stage(phase, self.hand)
        if k is None:
            return
        tips = env.trial.robot.tactile.grid(env.data)
        forces = (tips[::-1] if env.right else tips).reshape(2, -1).sum(1)
        if k == 0:
            self.carry_samples += 1
            self.drop_samples += int(min(forces) < 0.05)
        self.overload = max(
            self.overload, float((tips[0 if env.right else 1, :2].sum((1, 2))).max())
        )
        if env.ticks < self.next_tick and k == self.last_stage:
            return
        with torch.no_grad():
            hidden = exp.study.actor.state(value).numpy()
            x = (
                np.r_[
                    hidden * 0.5,
                    value[-16:].numpy(),
                    sensor[:38] * 0.5,
                    sensor[38:76] * 0.2,
                    np.eye(4)[k],
                    float(env.right),
                    (phase - seat) / 500,
                    (phase - CLOSE[self.hand]) / 500,
                    self.u,
                ]
                .clip(-4, 4)
                .astype("f")
            )
            if hasattr(self, "choose_specialist"):
                x, action = self.choose_specialist(x, k)
            else:
                z = torch.from_numpy(x)
                action = (
                    self.link.distribution(z).sample() if self.sample else self.link(z)
                ).numpy()
        self.trace.append((x, action.copy(), k, int(phase), int(env.ticks)))
        self.u = action.clip(-1.0, 1.0)
        self.next_tick = env.ticks + (8 if k == 1 else 16)
        self.last_stage = k

    def command(self, phase, kin, cmd):
        out = super().command(phase, kin, cmd)
        k = stage(phase, self.hand)
        if k is None or not self.trace:
            return out
        self.filtered += 0.16 * (self.u * LIMITS[k] - self.filtered)
        ramp = max(
            0.0, min(1.0, (phase - START) / 32, (CLOSE[self.hand] + 64 - phase) / 32)
        )
        a = self.filtered * ramp
        if not np.any(a):
            return out
        self.peaks[k] = max(self.peaks[k], float(np.abs(a).max()))
        out = pivot(out, kin.R[1], self.offset, a[:6].reshape(2, 3)).copy()
        # Canonical cap hand, matching the thumb and index flexion of the finger prior.
        out[[25, 28]] += a[6:]
        return out


def read_pt(file):
    return torch.load(file, map_location="cpu", weights_only=True)


def init():
    global network
    exp.init()
    exp.policy.load_state_dict(read_pt(OUT / "align9.pt")["model"])
    network = Linked().eval()


def setup():
    global incumbent
    assert exp.PACE == "pour+sense" and exp.RESPONSE_FIT
    ck = read_pt(OUT / "align9.pt")
    assert (
        ck["iteration"] == 9
        and ck["fingerprint"] == load(OLD / "bc.json")["fingerprint"]
    )
    proof = load(exp.DATA / "verified_response.json")
    file = exp.DATA / proof["model"]
    assert (
        digest(file) == proof["sha256"]
        and digest(exp.CALIBRATION) == proof["calibration_sha256"]
    )
    incumbent = read_pt(file)["model"]
    exp.frozen = read_pt(exp.DATA / "response_policy/parent.pt")["head"]
    exp.previous.setup(reuse_gate=True)
    ctx = mp.get_context("fork")
    par.allowed = ctx.Event()
    par.allowed.set()
    return ctx


def pools():
    from vision_wide import datasets

    tr, _ = datasets()
    records = [x["scene"] for x in load(ROOT / "data/plan.json")]
    held = {
        tuple(x)
        for x in load(exp.DATA / "response_policy/calibration.json")[
            "withheld_placements"
        ]
    }
    held.update(tuple(s["placement"]) for s in records if s["split"] == "val")
    held.update(
        tuple(s["layout"])
        for s in load(ROOT / "finger_ppo/plan.json")
        if s["split"] != "train"
    )
    bank = {h: [] for h in HANDS}
    for i, s in enumerate(records):
        if s["split"] != "train" or tuple(s["placement"]) in held:
            continue
        check = load(ROOT / "data/replay" / f"{i:03d}.json")
        if check["passed"] and check["physical_exact"] and check["success"]:
            bank[s["hand"]].append(s)
    assert all(bank.values())
    return tr, bank, held, {tuple(s["placement"]) for s in records}


