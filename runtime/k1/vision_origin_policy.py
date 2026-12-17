"""Residual teacher PPO from first pinch through closing, with a separate sensor-only student."""

import numpy as np
from scipy.spatial.transform import Rotation

from vision_active_recovery import reading
from vision_origin_audit import Origin, exp, torch, truth
from vision_origin_reference import geometry
from vision_pacing import CLOSE
from vision_residual import pivot

# Action space is Cartesian translation and rotation plus two local finger commands.
BOUNDS = np.array(
    [
        [0.00045] * 3 + [0.003] * 3 + [0.0025] * 2,
        [0.00018] * 3 + [0.002] * 3 + [0.002] * 2,
        [0.00010] * 3 + [0.0018] * 3 + [0.0015] * 2,
        [0.00004, 0.00004, 0.00008, 0.001, 0.001, 0.004, 0.002, 0.002],
    ]
)
# sensor: visual/proprioceptive embedding, tracking/contact summary, previous
# grip measurement, current arm state, phase indicators, previous motor residual.
NX = 97 + 62 + 24 + 76 + 4 + 4 + 8
NZ = 6 + 6 + 6 + 4
ERR_SCALE = np.array([0.0004] * 3 + [0.02] * 3)


class Teacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.model = nn.Sequential(
            nn.Linear(NX + NZ, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 8),
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)
        self.gain = nn.Parameter(torch.tensor([0.34, 0.34, 0.28, 0.15, 0.15, 0.12]))

    def forward(self, x):
        out = self.model(x)
        ref = x[..., NX : NX + 6] * self.gain * x[..., NX - 16 : NX - 15]
        return torch.cat((out[..., :6] + ref, out[..., 6:]), dim=-1).tanh()

    def distribution(self, x):
        return torch.distributions.Normal(self(x), 0.18)


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        nn = torch.nn
        self.net = nn.Sequential(
            nn.Linear(NX, 80), nn.Tanh(), nn.Linear(80, 48), nn.Tanh(), nn.Linear(48, 8)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).tanh()


def stage(phase, seat, h):
    if 68 <= phase < 236:
        return 0
    if 316 <= phase < seat - 160:
        return 1
    if seat - 160 <= phase <= seat + 28:
        return 2
    if seat + 28 < phase < CLOSE[h] + 32:
        return 3
    return None


def local_errors(env, ids, cal, h, phase):
    marks = cal["marks"]
    j = int(np.argmin(abs(marks - phase)))
    pos, rot = geometry(env, ids)
    palm = env.data.xmat[ids[0]].reshape(2, 3, 3)
    offset = pos - cal[h + "_pos"][j]
    delta = (palm @ offset[..., None]).squeeze(-1)
    rv = Rotation.from_matrix(
        palm @ rot @ cal[h + "_rot"][j].transpose(0, 2, 1) @ palm.transpose(0, 2, 1)
    ).as_rotvec()
    if env.right:
        delta *= [1, -1, 1]
        rv *= [-1, 1, -1]
    return np.c_[delta, rv]


def observations(c, env, kin_sensor, value, t, k, seat):
    grid = env.trial.robot.tactile.grid(env.data)
    if env.right:
        grid = grid[::-1]
    # Legacy per-hand regressors retain native pad coordinates. Only the
    # shared actor uses role-normalized columns and memory in the new version.
    if env.right and getattr(c, "canonical_pressure", False):
        grid = grid[..., ::-1]
    sense = reading(grid, c.previous_target - kin_sensor[:38])
    if k == 0:
        c.remembered = sense[:24].copy()
    with torch.no_grad():
        hidden = exp.study.actor.state(value).numpy()
    x = (
        np.r_[
            hidden * 0.5,
            sense,
            c.remembered,
            kin_sensor[:38] * 0.5,
            kin_sensor[38:76] * 0.2,
            np.eye(4)[k],
            float(env.right),
            t / 2000,
            (t - seat) / 500,
            float(t >= 124),
            c.last_action,
        ]
        .clip(-4, 4)
        .astype("f")
    )
    assert x.shape == (NX,)
    return x


class Joint(Origin):
    def __init__(self, h, variant, actor, cal, explore=False):
        self.student = variant == "student"
        super().__init__(h, "sensor" if self.student else "teacher")
        self.variant = variant
        self.actor = actor
        self.cal = cal
        self.sample_joint = explore
        self.next_call = -1
        self.stage_prev = None
        self.remembered = np.zeros(24)
        self.grip_pose = np.zeros(6)
        self.last_action = np.zeros(8)
        self.filtered_joint = np.zeros((2, 8))
        self.goal_joint = np.zeros((2, 8))
        self.ppo = []
        self.imitation = []
        self.servo_examples = []
        self.peak_joint = np.zeros(4)
        self.approach_offsets = []
        self.previous_target = None

    def observe_transfer(self, env, sensor, value, phase, seat):
        super().observe_transfer(env, sensor, value, phase, seat)
        k = stage(phase, seat, self.hand)
        if k is None:
            self.goal_joint.fill(0)
            return
        if k == self.stage_prev and env.ticks < self.next_call:
            return
        self.stage_prev = k
        self.next_call = env.ticks + (8, 40, 8, 32)[k]
        if self.previous_target is None:
            self.previous_target = sensor[:38].copy()
        x = observations(self, env, sensor, value, phase, k, seat)
        who = 0 if k == 0 and phase < 124 else 1
        if self.student:
            with torch.no_grad():
                u = self.actor(torch.from_numpy(x)).numpy()
        else:
            local = local_errors(env, self.ids, self.cal, self.hand, phase)
            if k == 0 and who == 1:
                self.grip_pose = local[1].copy()
            if k == 1 and abs(phase - 1252) < 24:
                self.approach_offsets.append(local.tolist())
            gap, rot = truth(env)
            z = (
                np.r_[
                    local[who] / np.array([0.001] * 3 + [0.035] * 3),
                    self.grip_pose / np.array([0.001] * 3 + [0.035] * 3),
                    gap / 0.002,
                    rot / 0.04,
                    env.trial.interface.duration / 40,
                    float(env.seat is not None),
                    env.data.joint("cap_yaw").qpos[0] / 2.765,
                    env.caught / 150,
                ]
                .clip(-4, 4)
                .astype("f")
            )
            obs = np.r_[x, z]
            assert obs.shape == (NX + NZ,)
            with torch.no_grad():
                y = torch.from_numpy(obs)
                mu = self.actor(y).numpy()
                u = (
                    self.actor.distribution(y).sample().numpy()
                    if self.sample_joint
                    else mu
                )
            self.ppo.append((obs, u.copy(), k))
            self.imitation.append((x, mu.copy(), k))
        self.last_action = u.clip(-1, 1)
        self.goal_joint.fill(0)
        if k != 0 or self.variant != "without_grasp":
            self.goal_joint[who] = BOUNDS[k] * self.last_action
            self.peak_joint[k] = max(
                self.peak_joint[k], float(np.max(np.abs(self.last_action)))
            )

    def command(self, phase, kin, cmd):
        self.previous_target = kin.prev.copy()
        base = super().command(phase, kin, cmd)
        self.filtered_joint += 0.24 * (self.goal_joint - self.filtered_joint)
        if np.max(abs(self.filtered_joint)) < 1e-10:
            return base
        out = base.copy()
        a, b = self.filtered_joint
        out[:6] += a[:6]
        out[[7, 10]] += a[6:]
        out = pivot(out, kin.R[1], self.offset, b[:6].reshape(2, 3))
        out[[25, 28]] += b[6:]
        return out

    def native_memory(self, right):
        if right and getattr(self, "canonical_pressure", False):
            memory = self.remembered.copy()
            memory[8::2] *= -1
            return memory
        return self.remembered

    def record(self, env, kin, sensor, value, phase, seat):
        super().record(env, kin, sensor, value, phase, seat)
        t = phase - seat
        if not -160 <= t < 28 or self.inner.error is None or self.gate.tick is None:
            return
        # Features seen by the deployment estimator are sensors and a frozen
        # sensor-only pose prediction. No true gap, seat flag or pressure ID.
        grid = env.trial.robot.tactile.grid(env.data)
        grid = grid[::-1] if env.right else grid
        obs = np.concatenate(self.inner.error)
        features = (
            np.r_[
                float(env.right),
                t / 160,
                obs / ERR_SCALE,
                sensor[:38] * 0.5,
                sensor[38:76] * 0.2,
                reading(grid, kin.prev - sensor[:38]),
                self.native_memory(env.right),
                np.log1p(grid.ravel().clip(0, 80)),
            ]
            .clip(-5, 5)
            .astype("f")
        )
        if self.student:
            model = self.cal.get(self.hand)
            if model and hasattr(self.inner, "observed"):

                def prediction(m, x):
                    v = ((x - m["mean"]) / m["std"]).clip(-3, 3) @ m["coef"] + m["bias"]
                    return v.clip(-2.5, 2.5) * m["use"]

                delta = prediction(model, features)
                correction = ERR_SCALE * delta
                corrected = obs + correction
                self.inner.observed = corrected.copy()
                self.inner.error = corrected[:3], corrected[3:]
        elif env.seat is None:
            target = (np.concatenate(truth(env)) - obs) / ERR_SCALE
            self.servo_examples.append((features, target.clip(-5, 5).astype("f")))
