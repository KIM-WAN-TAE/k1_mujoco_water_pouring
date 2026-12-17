"""Fit sensor-only engagement and sealing classifiers on verified paced rollouts."""

import numpy as np

import vision_linked as link
from vision_alignment_engagement import features
from vision_pacing import CLOSE
from vision_station import SEAT, atomic_json, load, torch

OUT = link.ROOT / "contact_v2"


def network(n):
    return torch.nn.Sequential(
        torch.nn.Linear(n, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
    )


def restore(name):
    ck = link.read_pt(OUT / (name + ".pt"))
    net = network(len(ck["center"]))
    net.load_state_dict(ck["weights"])
    return net.eval(), ck["center"], ck["scale"]


@torch.no_grad()
def probability(detector, x):
    net, mean, scale = detector
    return (
        net(((torch.as_tensor(x) - mean) / scale).clamp(-5, 5))
        .sigmoid()
        .squeeze(-1)
        .numpy()
    )


