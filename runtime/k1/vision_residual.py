"""A six-axis residual readout of the existing frozen tactile DAPG actor."""

import numpy as np
from scipy.spatial.transform import Rotation

from vision_improve import LENGTH, Feedback, nn, torch, update_policy
from vision_touch import WIDTH

START = 1580
HOLD = 12
LIMIT = np.array([0.003, 0.12])  # metres, radians at the estimated cap centre
STD = 0.115


class FineHead(nn.Linear):
    def __init__(self):
        super().__init__(97, 6)
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, z):
        return torch.tanh(super().forward(z))

    def distribution(self, z):
        return torch.distributions.Normal(self(z), STD)


class Residual(Feedback):
    def __init__(self):
        super().__init__(WIDTH)
        self.requires_grad_(False)
        self.fine = FineHead()

    def state(self, x):
        # 96 shared hidden activations and the known pouring-hand sign.
        return torch.cat((self.model[:4](x), x[..., 508:509]), -1)


def restore_actor(checkpoint):
    actor = Residual() if checkpoint["controller_version"] == 6 else Feedback(WIDTH)
    actor.load_state_dict(checkpoint["actor"])
    return actor.eval()


def bounded(action):
    u = np.asarray(action, dtype=float).reshape(2, 3)
    return u * (LIMIT / np.maximum(1.0, np.linalg.norm(u, axis=1)))[:, None]


def pivot(command, initial_rotation, offset, correction):
    # Kinematics.decode expresses cap-palm orientation relative to its initial pose.
    if not np.any(correction):
        return command
    out = command.copy()
    current = Rotation.from_rotvec(command[21:24])
    delta = Rotation.from_rotvec(correction[1])
    lever = current.apply(initial_rotation @ offset)
    out[18:21] += correction[0] + lever - delta.apply(lever)
    out[21:24] = (delta * current).as_rotvec()
    return out


class Trim:
    def __init__(self, cal, right):
        self.offset = np.array(cal["ref"][1], float).copy()
        if right:
            self.offset[1] *= -1
        self.target = np.zeros((2, 3))
        self.filtered = self.target.copy()
        self.maximum = np.zeros(2)
        self.decisions = []
        self.next_tick = START

    def choose(self, actor, x, tick, phase, seat, index, explore):
        if not START <= phase < seat + 12 or tick < self.next_tick:
            return
        z = actor.state(x)
        a = actor.fine.distribution(z).sample() if explore else actor.fine(z)
        self.target = bounded(a.numpy())
        self.decisions.append((index, z.numpy(), a.numpy()))
        self.next_tick = tick + HOLD

    def apply(self, command, R, phase, seat, study=None):
        if phase < START or phase >= seat + 64:
            return command
        # Slew and release over the policy clock, with no object-pose or seat oracle.
        ramp = np.clip(min((phase - START) / 36, (seat + 64 - phase) / 52), 0.0, 1.0)
        self.filtered += 0.085 * (self.target - self.filtered)
        correction = self.filtered * (ramp * ramp * (3.0 - 2.0 * ramp))
        if study is not None and study.controller is not None:
            correction = study.controller.apply(phase - seat, correction)
        self.maximum = np.maximum(self.maximum, np.linalg.norm(correction, axis=1))
        # A precision observer may refine the nominal lever from hand sensors.
        lever = getattr(study, "cap_pivot_offset", self.offset)
        return pivot(command, R, lever, correction)

    def stats(self):
        return {
            "decisions": len(self.decisions),
            "max_mm": float(self.maximum[0] * 1000),
            "max_rad": float(self.maximum[1]),
        }

    def path(self, rewards):
        if not self.decisions:
            return None
        values = np.zeros(len(rewards) + 1)
        for i in range(len(rewards) - 1, -1, -1):
            values[i] = rewards[i] + 0.991 * values[i + 1]
        indices, z, u = zip(*self.decisions)
        return np.stack(z), np.stack(u), values[list(indices)].astype(np.float32)


def anchors(actor, teacher):
    # On original successful demonstration states prefer zero extra motion.
    x = teacher[0]
    phase = (x[:, 522] * LENGTH).round()
    mask = (phase >= START) & (phase < torch.where(x[:, 508] < 0, 1771, 1804))
    with torch.no_grad():
        return actor.state(x[mask]).detach()


def update_fine(actor, paths, expert, it, tasks):
    rows = [
        (path, tag) for path, tag in zip(paths, tasks, strict=True) if path is not None
    ]
    if not rows:
        return {"accepted": False, "kl": 0.0, "decisions": 0}
    x, u, r = zip(*(path for path, _ in rows))
    z = torch.from_numpy(np.concatenate(x))
    actions = torch.from_numpy(np.concatenate(u))
    returns = torch.from_numpy(np.concatenate(r))
    # Cross-fit a regularized baseline by trajectory, keeping its own outcomes out.
    groups = torch.repeat_interleave(
        torch.arange(len(rows)), torch.tensor(list(map(len, r)))
    )
    design = torch.cat((torch.ones(len(z), 1), z), 1).double()
    adv = returns.clone()
    for fold in range(3):
        test = groups % 3 == fold
        train = ~test
        if not test.any() or not train.any():
            continue
        A = design[train]
        w = torch.linalg.solve(
            A.T @ A + 4 * torch.eye(A.shape[1]), A.T @ returns[train].double()
        )
        adv[test] -= (design[test] @ w).float()
    adv = adv.clamp(-5.0, 5.0)
    if len(adv) < 2 or adv.std().item() < 1e-6:
        return {"accepted": False, "kl": 0.0, "decisions": len(adv)}
    sampled = expert[torch.randint(len(expert), (512,))]
    before = actor.fine.weight.detach().clone()
    res = update_policy(
        actor.fine,
        z,
        actions,
        adv,
        sampled,
        torch.zeros(len(sampled), 6),
        it,
        lam0=0.028,
        lam1=0.997,
        kl_limit=0.007,
    )
    if not all(torch.isfinite(p).all() for p in actor.fine.parameters()):
        raise FloatingPointError("Residual policy diverged")
    res.update(
        decisions=len(z),
        trajectories=len(rows),
        weight_change=float((actor.fine.weight.detach() - before).norm()),
    )
    return res
