"""Sensor-only recovery. Physical error labels supervise the next update, never execution."""

import copy

import numpy as np

from vision_active_touch import XY
from vision_contact_policy import ContactClock
from vision_residual import pivot
from vision_station import SEAT, torch

# All six axes are in the canonical cap-hand frame. A policy action is a
# refinement about the negative estimated error, not an absolute position.
SCALE = np.array([0.0004] * 3 + [0.04] * 3)
DIRECTIONS = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], float)
NO_PROBE = -2
PROBE = 64
WIDTH = 2 + 6 + 3 * (24 + 38) + 5 + 4
models = {}
actor = None
explorer = None
PROBE_WIDTH = 2 + 6 + 62 + 62 + 2 + 1 + 5 + 6


class Explorer(torch.nn.Module):
    """Choose a continuous lateral displacement; zero means hold still."""

    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.net = nn.Sequential(
            nn.Linear(PROBE_WIDTH, 48), nn.Tanh(), nn.Linear(48, 2), nn.Tanh()
        )

    def forward(self, z):
        return self.net(z)

    def distribution(self, z):
        return torch.distributions.Normal(self(z), 0.38)


def reading(grid, tracking):
    g = np.maximum(0, grid.reshape(8, 9))
    f = g.sum(1)
    center = (g @ XY) / np.maximum(0.12, f[:, None])
    return np.r_[np.log1p(f) / 2, center.ravel(), tracking / 0.012].clip(-4, 4)


def policy():
    nn = torch.nn
    net = nn.Sequential(nn.Linear(WIDTH + 6, 48), nn.Tanh(), nn.Linear(48, 5))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def predict(model, x):
    if model is None:
        return x[..., 2:8]
    z = ((x - model["mean"]) / model["std"]).clip(-3, 3)
    pred = z @ model["coef"] + model["bias"]
    return np.where(model["use"], pred, x[..., 2:8])


class ActiveClock(ContactClock):
    max_retries = 3
    budget = max_retries * (PROBE + 116) + 28

    def __init__(self):
        super().__init__()
        self.events = []
        self.forced = -1
        self.peak = np.zeros(2)
        self.offset = np.zeros(6)
        self.goal = np.zeros(6)
        self.used = np.zeros(5)
        self.probing = False
        self.elapsed = 0

    def phase(self, tick, phase, seat, c):
        self.peak.fill(0)
        if self.probing:
            self.elapsed = tick - self.begin
            if not self.loaded:
                self.rejected = c.aborted = True
                return seat + 28
            if self.elapsed < PROBE:
                self.delay = self.previous_delay + self.elapsed
                dt = self.elapsed % 32
                if 4 <= dt <= 28:
                    self.peak = (
                        0.00014 * self.moves[-1] * np.sin(np.pi * (dt - 4) / 24) ** 2
                    )
                return seat + 28
            self.probing = False
            self.previous_delay += PROBE
            self.started = tick
            self.loads.clear()
            self.probs.clear()
            self.adjusted = None
            c.inner.streak = 0
            c.inner.engaged = False
        old = self.retries
        phase = super().phase(tick, phase, seat, c)
        if self.retries > old:
            self.begin = tick
            self.probing = True
            self.elapsed = 0
            self.measurements = []
            self.moves = []
            self.probe_actions = []
        return phase

    def sense(self, c, env, grid, tracking):
        if not self.probing or c.aborted:
            return
        now = reading(grid, tracking)
        self.measurements.append(now)
        e = np.concatenate(c.inner.error) if c.inner.error is not None else np.zeros(6)
        # Anchor the prior at the end of the second pulse. The following
        # sensor read measures unloading. Keep the same prior across workers
        # instead of recomputing the camera embedding separately on each one.
        if PROBE - 8 <= self.elapsed < PROBE - 4:
            self.prior = e.copy()
        if self.elapsed >= PROBE - 4:
            e = self.prior
        state = np.r_[float(c.hand == "right"), self.retries / 3, e / SCALE]
        if self.elapsed % 32 < 4:
            # At the second decision only the first probe's response is available.
            response = (
                np.mean(self.measurements[4:7], 0) - self.measurements[0]
                if self.moves
                else np.zeros_like(now)
            )
            prev = self.moves[-1] if self.moves else np.zeros(2)
            z = (
                np.r_[
                    state,
                    now,
                    3 * response,
                    prev,
                    self.decisions[-1][1],
                    self.used,
                    self.offset / SCALE,
                ]
                .clip(-4, 4)
                .astype("f")
            )
            with torch.no_grad():
                obs = torch.from_numpy(z)
                u = (
                    explorer.distribution(obs).sample()
                    if c.task in ("recover", "full", "align")
                    else explorer(obs)
                ).numpy()
            if self.forced == NO_PROBE:
                assert c.task == "eval"
                u = np.zeros_like(u)
            self.moves.append(u / max(1.0, np.linalg.norm(u)))
            if c.task != "eval":
                self.probe_actions.append((z.tolist(), u.tolist()))
        if self.elapsed < PROBE - 4:
            return
        a = np.asarray(self.measurements).reshape(2, 8, -1)
        responses = a[:, 4:7].mean(1) - a[:, 0]
        x = np.r_[
            state,
            a.mean((0, 1)),
            3 * responses.ravel(),
            self.used,
            np.ravel(self.moves),
        ].clip(-4, 4)
        pred = predict(models.get(c.hand), x).clip(-4, 4)
        z = np.r_[x, pred].astype("f")
        self.goal = -pred * SCALE * [0.55, 0.55, 0.22, 0.3, 0.3, 0.3]
        explore = c.task in ("recover", "full", "align")
        branch = self.forced if self.retries == 1 else -1
        vector = hasattr(actor, "choose_xy")
        if vector:
            history = getattr(self, "vector_history", np.zeros(4))
            xy, inputs, raw = actor.choose_xy(z, history, branch, explore)
            self.goal[:2] = xy
            self.vector_history = np.r_[xy / 0.00042, pred[:2]]
            # Preserve the v3 feature count format for the existing sensor model.
            # This diagnostic bin does not select or quantize the action.
            idx = int(np.linalg.norm(DIRECTIONS * 0.0002 - xy, axis=1).argmin())
        else:
            with torch.no_grad():
                logits = actor(torch.from_numpy(z))
                if branch >= 0:
                    idx = branch
                elif explore:
                    idx = int(torch.distributions.Categorical(logits=logits).sample())
                else:
                    idx = int(logits.argmax())
            self.goal[:2] = self.goal[:2].clip(-0.00022, 0.00022)
            self.goal[:2] += DIRECTIONS[idx] * 0.00020
        self.used[idx] += 1
        self.goal[:3] = self.goal[:3].clip(-0.00042, 0.00042)
        self.goal[3:] = self.goal[3:].clip(-0.009, 0.009)
        event = {
            "attempt": self.retries,
            "action": idx,
            "prediction": pred.tolist(),
            "moves_mm": (0.14 * np.array(self.moves)).tolist(),
            "correction": self.goal.tolist(),
            "response_norm": float(np.linalg.norm(x[70:194])),
        }
        if vector:
            event["xy_mm"] = (xy * 1000).tolist()
            event["tick"] = int(env.ticks) if env is not None else 0
            event["branch"] = branch
            if c.task != "eval":
                event.update(vector_input=inputs, raw_xy=raw)
        # Ground truth is appended AFTER the command has been selected. No
        # target is attached to validation, or to an already engaged cap.
        if c.task != "eval":
            event["sample_start"] = len(env.samples)
            event["z"] = z.tolist()
            event["exploration"] = self.probe_actions
            if env.seat is None:
                from water_contact import relative

                truth = np.concatenate(relative(env.data))
                if c.hand == "right":
                    truth *= [1, -1, 1, -1, 1, -1]
                event["truth"] = (truth / SCALE).tolist()
        self.events.append(event)

    def correct(self, c, phase, kin, out):
        if not self.repeated:
            return out
        if not self.probing:
            self.offset += 0.12 * (self.goal - self.offset)
        fade = np.clip((SEAT[c.hand] + 60 - phase) / 32, 0, 1)
        if not fade:
            return out
        delta = self.offset * fade
        delta[:2] += self.peak
        return pivot(out, kin.R[1], c.offset, delta.reshape(2, 3))


