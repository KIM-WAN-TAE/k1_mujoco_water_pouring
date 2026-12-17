"""Continuous whole-task and contact-stage DAPG with a sensor-triggered residual."""

import copy
import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

import vision_alignment_policy as alignment
import vision_closing_gate as detector
import vision_grasp_pose_control as grasp
import vision_release_study as release
import vision_seat_rotation as study
from vision_curriculum import matched_stress
from vision_grasp import disturbance
from vision_residual import pivot
from vision_station import ROOT, Guard, atomic_json, core, fixed_model, load, par, torch
from vision_station_train import station_models
from water_contact import relative

OUT = ROOT / "closing_pipeline"
OUT.mkdir(parents=True, exist_ok=True)
FOLDER = release.OUT


class Head(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(12, 4)
        torch.nn.init.zeros_(self.layer.weight)
        torch.nn.init.zeros_(self.layer.bias)

    def forward(self, z):
        return self.layer(z).tanh()

    def distribution(self, z):
        return torch.distributions.Normal(self(z), 0.34)


class Branch(Exception):
    pass


class Closing:
    def __init__(self, hand, mode, explore=False, oracle=False):
        self.hand = hand
        self.mode = mode
        self.explore = explore
        self.inner = (
            study.Control("pose", hand)
            if oracle
            else alignment.Alignment(hand, observers, release.alignment_observation)
        )
        self.controller = self
        self.term = release.Context(self.inner, hand, "selected")
        self.gate = detector.Gate(gatemodel)
        self.context = None
        self.action = None
        self.prev = np.zeros(2)
        self.reference = None
        self.pressure = np.zeros(2)
        self.trend = 0.0
        self.truth = None
        self.act_tick = None
        self.split = None
        self.stage_snapshot = None
        self.decisions = []
        self.next_update = 0

    def training_start(self, env):
        if env.ticks < 1576:
            return False
        if self.split == "after":
            return env.seat is not None and env.ticks >= env.seat + 4
        if self.split == "before":
            return env.seat is None and np.linalg.norm(relative(env.data)[0]) <= 0.008
        return False

    def capture_stage(self, snap):
        self.stage_snapshot = snap
        raise Branch()

    def record(self, env, kin, sensor, value, phase, seat):
        self.term.record(env, kin, sensor, value, phase, seat)
        raw = env.trial.robot.tactile.grid(env.data)
        grid = raw[::-1] if env.right else raw
        self.gate.update(env, sensor, grid)
        tips = np.log1p(grid.reshape(8, 9).sum(1))
        self.pressure = tips.reshape(2, 4).mean(1)
        self.trend = float(np.clip((self.pressure - self.prev)[1], -1, 1))
        self.prev = self.pressure.copy()
        close = 2760 if self.hand == "right" else 2438
        if (
            self.gate.tick is not None
            and env.ticks >= self.next_update
            and phase < close + 58
        ):
            self.context = np.r_[
                float(env.right),
                tips / 5,
                self.trend,
                min(1, np.linalg.norm(sensor[38:76]) / 10),
                1.0,
            ].astype("f")
            with torch.no_grad():
                z = torch.from_numpy(self.context)
                raw_action = (
                    head.distribution(z).sample() if self.explore else head(z)
                ).numpy()
            if self.reference is None:
                self.reference = self.pressure.copy()
                self.act_tick = env.ticks
            self.action = (
                raw_action.copy()
                if self.action is None
                else 0.55 * raw_action + 0.45 * self.action
            )
            self.decisions.append((self.context.copy(), raw_action.copy(), env.ticks))
            self.next_update = env.ticks + 12
        # Read-only scoring label. It never feeds the gate, action or command.
        if self.truth is None and np.linalg.norm(relative(env.data)[0]) <= 0.008:
            self.truth = env.ticks

    def apply(self, t, base):
        corr = self.inner.apply(t, base)
        if self.mode != "specialist" or self.action is None or not -120 <= t < 45:
            return corr
        u = self.action.clip(-1, 1)
        f = float(np.clip((self.reference[1] - self.pressure[1]) / 1.5, -1, 1))
        ramp = float(np.clip(min((t + 120) / 12, (45 - t) / 12), 0, 1))
        extra = np.zeros((2, 3))
        extra[0, 2] = -0.00022 * u[0] * f
        extra[1, 0] = 0.010 * u[1] * np.clip(f + self.trend, -1, 1)
        return corr + ramp * extra

    def command(self, phase, kin, cmd):
        nominal = self.term.command(phase, kin, cmd)
        if self.mode != "specialist" or self.action is None:
            return nominal
        seat = 1759 if self.hand == "right" else 1792
        close = 2760 if self.hand == "right" else 2438
        # Relieve axial load during threading and maintain grip under falling pressure.
        if seat + 32 < phase < close - 44:
            ramp = np.clip(
                min((phase - seat - 32) / 20, (close - 44 - phase) / 20), 0, 1
            )
            pressure_delta = np.clip(
                (self.reference[1] - self.pressure[1]) / 1.5 - self.trend, -1, 1
            )
            nominal = nominal.copy()
            nominal[20] -= 0.00025 * self.action[0].clip(-1, 1) * ramp * pressure_delta
        if self.term.choice is None:
            return nominal
        close = 2760 if self.hand == "right" else 2438
        u = self.action.clip(-1, 1)
        g = release.smooth((phase - close + 52) / 48) * release.smooth(
            (close + 22 - phase) / 22
        )
        # Adjust yaw as the cap-hand pressure rises or falls under the closing load.
        force = float(np.clip((self.pressure[1] - self.reference[1]) / 1.5, -1, 1))
        angle = (
            0.04 * u[2] * (1 + 0.5 * force) * g * (1 if self.hand == "right" else -1)
        )
        if angle:
            offset = np.array(study.params[self.hand]["calibration"]["ref"][1])
            if self.hand == "right":
                offset[1] *= -1
            nominal = pivot(
                nominal, kin.R[1], offset, np.array([[0, 0, 0], [0, 0, angle]])
            )
        opening = release.smooth((phase - close + 16) / 18) * release.smooth(
            (close + 58 - phase) / 25
        )
        if opening:
            nominal = nominal.copy()
            weight = np.clip(0.18 * u[3] * (1 + self.trend) * opening, -0.18, 0.25)
            nominal[24:36] += weight * (self.term.unload.open - nominal[24:36])
        return nominal


def initialize():
    global head
    release.initialize()
    head = Head().eval()


def execute(scene, controller, resume=None, capture=None):
    e = study.env
    e.right = scene["hand"] == "right"
    e.samples = []
    constants = study.params[scene["hand"]] | {"final_turn": controller.command}
    if capture is not None:
        constants["record_station"] = capture
    _, r = core.episode(
        e,
        study.actor,
        scene,
        constants,
        par.Gate(),
        study=controller,
        resume=resume,
    )
    e.check_fixed()
    r.update(
        gate_tick=controller.gate.tick,
        actual_approach_tick=controller.truth,
        activation_tick=controller.act_tick,
        closing_control_updates=len(controller.decisions),
    )
    # Only actual, newly achieved outcomes count. A reached start earns no entry reward.
    rew = (
        5.0 * r["success"]
        + 0.45 * (r["closed"] is not None)
        + 0.18 * r["new_seat"]
        - 0.10 * min(r["max_cup_motion_m"] / 0.003, 2)
    )
    if r["min_abs_yaw_rad"] is not None:
        rew += 0.12 * np.exp(-r["min_abs_yaw_rad"] / 0.09)
    return r, float(rew)


def setup(*, reuse_gate=False):
    global observers, gatemodel
    release.group = "blind"
    release.selector = {
        k: np.array(v)
        for k, v in load(FOLDER / "terminal_policy.json")["parameters"].items()
    }
    observers = {}
    grasp.learned = {}
    for h in ("left", "right"):
        with np.load(grasp.DIR / (h + ".npz")) as f:
            grasp.learned[h] = dict(f)
        ck = torch.load(
            FOLDER / (h + "_alignment.pt"), map_location="cpu", weights_only=True
        )
        net = alignment.network(len(ck["mean"]))
        net.load_state_dict(ck["state"])
        observers[h] = (net.eval(), *(ck[k].numpy() for k in ["mean", "std", "gain"]))
    gatemodel = detector.restore(FOLDER) if reuse_gate else detector.fit(FOLDER)
    study.shared = fixed_model()
    study.params = station_models(load(ROOT / "audit.json"))
    study.checkpoint = torch.load(
        study.OUT / "frozen.pt", map_location="cpu", weights_only=True
    )


