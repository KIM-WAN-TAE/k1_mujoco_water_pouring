"""Sensor-gated bimanual residual policies. Simulation labels are for scoring only."""

import numpy as np

import vision_linked as link
from vision_contact_calibrate import decision
from vision_contact_gate import features, probability, restore
from vision_contact_state import Frame
from vision_station import SEAT, torch

exp = link.exp
online = {}
ROLES = ("move", "align", "turn", "recover")


def role(k, repeated):
    return ("move", "recover" if repeated else "align", "turn", "turn")[k]


class Expert(link.Linked):
    def __init__(self):
        super().__init__()
        # Prior visual, proprioceptive and tactile embedding plus live servo error,
        # load, probability of engagement, retry indicator and seal response.
        self.net[0] = torch.nn.Linear(self.net[0].in_features + 11, 64)


def experts():
    return torch.nn.ModuleDict({name: Expert() for name in ROLES})


class ContactClock:
    alternative = None
    max_retries = 1

    def __init__(self):
        self.delay = 0
        self.previous_delay = 0
        self.retries = 0
        self.probs = []
        self.seals = []
        self.loads = []
        self.repeated = False
        self.started = None
        self.passed = False
        self.rejected = False
        self.stall = 0
        self.lift = 0.0
        self.loaded = False
        self.decisions = []
        self.last_pressure = 0.0
        self.released = False
        self.adjusted = None

    def observe(self, hand, phase, sensor, error, grid):
        t = phase - SEAT[hand]
        u = phase - link.CLOSE[hand]
        if not (-64 <= t <= 32 or -64 <= u <= 20):
            return
        self.loads.append(np.log1p(grid.reshape(8, 9).sum(1)))
        self.loads = self.loads[-4:]
        self.loaded = bool(np.min(grid.reshape(2, -1).sum(1)) > 0.05)
        self.last_pressure = float(grid[1, :2].sum((1, 2)).max())
        if 8 <= t <= 28:
            x = features(hand, t, sensor, error, grid, self.loads[0])
            self.probs.append(float(probability(engage, x)))
        if -4 <= u <= 14:
            x = features(hand, u, sensor, error, grid, self.loads[0])
            self.seals.append(float(probability(seal, x)))

    def confidence(self):
        return self.passive() if self.adjusted is None else self.adjusted

    def passive(self):
        return float(np.median(self.probs[-3:])) if len(self.probs) >= 3 else 0.0

    def seal_confidence(self):
        return float(np.median(self.seals[-3:])) if len(self.seals) >= 3 else 0.0

    def phase(self, tick, phase, seat, c):
        if self.started is not None:
            dt = tick - self.started
            if dt <= 40:
                f = (1 - np.cos(np.pi * dt / 40)) * 0.5
                back = round(76 * f)
                self.delay = self.previous_delay + dt + back
                self.lift = 0.0015 * np.sin(np.pi * dt / 40) ** 2
                return seat + 28 - back
            self.started = None
            self.lift = 0.0
        if not self.passed and phase >= seat + 28:
            p = self.confidence()
            self.decisions.append((int(tick), p))
            threshold = 0.8 if self.adjusted is None else 0.5
            if self.loaded and p >= threshold:
                self.passed = True
            elif self.retries >= self.max_retries or not self.loaded:
                self.rejected = True
                c.aborted = True
                return seat + 28
            else:
                self.retries += 1
                self.previous_delay = self.delay
                self.started = tick
                self.repeated = True
                self.probs.clear()
                self.adjusted = None
                self.loads.clear()
                c.inner.engaged = False
                c.inner.streak = 0
                c.next_tick = 0
                return seat + 28
        close = link.CLOSE[c.hand]
        if phase >= close + 12 and not self.released:
            if (
                self.seal_confidence() < 0.8
                and self.stall < 20
                and self.last_pressure < 7
            ):
                self.stall += 1
                self.delay += 1
                return close + 11
            self.released = True
        return phase


class Controller(link.Transfer):
    recovery_budget = 144

    def __init__(self, hand, models, task, collect=()):
        super().__init__(hand, models, False)
        self.reapproach = ContactClock()
        self.aborted = False
        self.labels = []
        self.captures = {}
        self.pending = None
        self.assign(models, task, collect)

    def assign(self, models, task, collect):
        self.link = models
        self.task = task
        self.kind = task
        self.collect = collect
        self.samples = []
        self.labels = []

    def record(self, env, kin, sensor, value, phase, seat):
        super().record(env, kin, sensor, value, phase, seat)
        if (
            hasattr(self, "level")
            and -145 <= phase - seat <= 28
            and not self.reapproach.repeated
        ):
            grid = env.trial.robot.tactile.grid(env.data)
            if self.level_enabled:
                self.level.plan(
                    self,
                    phase - seat,
                    grid[::-1] if env.right else grid,
                    kin.prev - sensor[:38],
                )
                self.inner.level_hold = self.level.holding and self.level.remaining > 0
            self.level.score_only(env, phase - seat)
        if -64 <= phase - seat <= 32 or -64 <= phase - link.CLOSE[self.hand] <= 20:
            grid = env.trial.robot.tactile.grid(env.data)
            if env.right:
                grid = grid[::-1]
            self.reapproach.observe(
                self.hand, phase, sensor, kin.prev - sensor[:38], grid
            )
            if hasattr(self.reapproach, "sense"):
                self.reapproach.sense(self, env, grid, kin.prev - sensor[:38])
            # Diagnostics are written after inference and never used as features.
            if 24 <= phase - seat <= 27 and self.reapproach.started is None:
                response = features(
                    self.hand,
                    phase - seat,
                    sensor,
                    kin.prev - sensor[:38],
                    grid,
                    self.reapproach.loads[0],
                )
                if self.hand in online:
                    self.reapproach.adjusted = decision(online[self.hand], response)
                self.labels.append(
                    {
                        "tick": env.ticks,
                        "p": self.reapproach.confidence(),
                        "seated": env.seat is not None,
                        "retry": self.reapproach.repeated,
                        "passive_p": self.reapproach.passive(),
                        "response": response.tolist(),
                        "forces": grid.reshape(8, 9).sum(1).tolist(),
                        "changes": (
                            grid.reshape(8, 9).sum(1)
                            - np.expm1(self.reapproach.loads[0])
                        ).tolist(),
                    }
                )

    def choose_specialist(self, x, k):
        a = self.reapproach
        who = role(k, a.repeated)
        if k >= 2:
            assert a.passed
        err = (
            np.zeros(6)
            if self.inner.error is None
            else np.concatenate(self.inner.error)
        )
        x = (
            np.r_[
                x,
                err / np.array([0.0004] * 3 + [0.04] * 3),
                self.pressure,
                a.confidence(),
                float(a.repeated),
                a.seal_confidence(),
            ]
            .clip(-4, 4)
            .astype("f")
        )
        net = self.link[who]
        z = torch.from_numpy(x)
        explore = self.task == "full" or self.task == who
        u = (net.distribution(z).sample() if explore else net(z)).numpy()
        if explore:
            self.samples.append((who, x, u.copy(), k))
        return x, u

    def command(self, phase, kin, cmd):
        out = super().command(phase, kin, cmd)
        if getattr(self, "level_enabled", False):
            out = self.level.command(self, kin, out)
        if self.reapproach.lift:
            out = out.copy()
            out[20] += self.reapproach.lift
        if hasattr(self.reapproach, "correct"):
            out = self.reapproach.correct(self, phase, kin, out)
        return out

    def before_feedback(self, env, phase, target, kin, clock, delta, grasp):
        if not self.collect:
            return
        t = phase - clock.seat
        a = self.reapproach
        key = None
        if env.ticks == 1295:
            key = "fixed"
        elif -149 <= t <= -146:
            key = "align"
        elif 19 <= t <= 22 and not a.repeated and env.seat is None:
            key = "recover"
        elif (
            "probe_start" in self.collect
            and getattr(a, "probing", False)
            and a.retries == 1
            and 1 <= a.elapsed <= 4
            and env.seat is None
        ):
            # The first exploration command is stored, but its smooth ramp is still zero.
            key = "probe_start"
        elif (
            getattr(a, "probing", False)
            and a.retries == 1
            and 56 <= a.elapsed <= 59
            and env.seat is None
        ):
            # Save immediately before the final sensor read and correction choice.
            key = "decision"
        elif 28 <= t <= 31 and a.passed and env.seat is not None and env.closed is None:
            key = "turn"
        if key in self.collect and key not in self.captures:
            self.pending = (key, Frame(env, target, kin, clock, delta, grasp))

    def after_feedback(self, env, sensor):
        if not self.pending:
            return
        key, frame = self.pending
        self.pending = None
        if env.done or (
            key in ("recover", "decision", "probe_start") and env.seat is not None
        ):
            return
        self.captures[key] = frame.finish(env, sensor, self)


def init(group):
    global engage, seal, models
    import vision_worker_stream as stream

    stream.SOURCE = group
    link.init()
    engage = restore("engage")
    seal = restore("seal")
    models = experts().eval()
