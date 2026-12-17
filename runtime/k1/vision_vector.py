"""Continuous, tactile-conditioned planar corrective control and per-attempt PPO."""

import copy

import numpy as np

from vision_station import torch

LIMIT = 0.00042  # metres, same per-axis bound as the v3 controller
STD = 0.38
HISTORY = 4


class VectorPolicy(torch.nn.Module):
    """Predict the mean in unconstrained action coordinates. Project only at actuation."""

    def __init__(self, width):
        super().__init__()
        nn = torch.nn
        self.feedback = nn.Linear(2, 2, bias=False)
        self.residual = nn.Sequential(
            nn.Linear(width + HISTORY, 48),
            nn.Tanh(),
            nn.Linear(48, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
        )
        with torch.no_grad():
            # Start from the existing learned pose estimate without the discrete bias.
            self.feedback.weight.copy_(-0.55 * torch.eye(2))
            self.residual[-1].weight.zero_()
            self.residual[-1].bias.zero_()

    def forward(self, z):
        return self.feedback(z[..., -10:-8]) + self.residual(z)

    def distribution(self, z):
        return torch.distributions.Normal(self(z), STD)

    @torch.no_grad()
    def choose_xy(self, z, history, branch, explore):
        x = torch.tensor(np.r_[z, history], dtype=torch.float32)
        mean = self(x)
        if branch >= 0:
            # Same seed on all five workers: baseline and two antithetic
            # pairs. Each of the four random vectors has the policy marginal.
            v = torch.randn_like(mean) * STD
            w = torch.stack((-v[1], v[0]))
            raw = mean + (torch.zeros_like(v), v, -v, w, -w)[branch]
        else:
            raw = self.distribution(x).sample() if explore else mean
        return LIMIT * np.tanh(raw.numpy().astype(float)), x.tolist(), raw.tolist()


