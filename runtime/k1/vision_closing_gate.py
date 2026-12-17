"""Estimate the onset of the cap's return to the bottle after pouring."""

import numpy as np

from vision_station import ROOT, atomic_json, load, torch


def features(sensor, grid, right):
    f = np.log1p(np.asarray(grid).reshape(-1, 8, 9).clip(0, 80))
    s = np.asarray(sensor).reshape(-1, 508)
    image = s[:, 76:].reshape(-1, 3, 3, 4, 4, 3).mean((2, 4))
    return np.column_stack(
        [
            np.full(len(s), right),
            s[:, :76],
            f.reshape(len(s), -1),
            image.reshape(len(s), -1),
        ]
    ).astype("f")


def fit(folder):
    records = []
    files = list((ROOT / "reference").glob("???.npz")) + list(
        (folder / "train_demos").glob("*/*.npz")
    )
    for file in files:
        row = load(file.with_suffix(".json"))
        sc = row["scene"]
        if sc["split"] != "train":
            continue
        if file.parent.name == "reference":
            assert load(ROOT / "replay" / (file.stem + ".json"))["passed"]
        else:
            assert load(
                folder / "train_replay" / file.parent.name / (file.stem + ".json")
            )["passed"]
        with np.load(file) as f:
            tr = f["scoring_only"]
            times = f["tick"]
            idx = np.flatnonzero((times >= 1576) & (times <= 1940))
            if len(idx) < 3:
                continue
            distance = np.linalg.norm(tr[:, 2:5] - tr[:, 5:8], axis=1)
            close = tr[(tr[:, 0] >= 1576) & (distance <= 0.008), 0]
            onset = float(close[0]) if len(close) else float("inf")
            z = features(
                f["sensor"][idx], f["tactile_grid"][idx], sc["hand"] == "right"
            )
            records.append((sc["id"], z, times[idx] >= onset))
    ids = sorted({r[0] for r in records})
    val = set(ids[::4])
    tr = [r for r in records if r[0] not in val]
    va = [r for r in records if r[0] in val]
    x = np.concatenate([r[1] for r in tr])
    y = torch.from_numpy(np.concatenate([r[2] for r in tr]).astype("f"))
    mean = x.mean(0)
    std = x.std(0).clip(0.015, None)
    z = torch.from_numpy(((x - mean) / std).clip(-5, 5))
    torch.manual_seed(3741)
    net = torch.nn.Sequential(
        torch.nn.Linear(z.shape[1], 40), torch.nn.Tanh(), torch.nn.Linear(40, 1)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for _ in range(24):
        for idx in torch.randperm(len(z)).split(256):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(z[idx])[:, 0], y[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    best = -float("inf")
    for threshold in [0.5, 0.65, 0.75, 0.85, 0.92, 0.96, 0.98, 0.995]:
        good = early = miss = 0
        for _, x, y in va:
            with torch.no_grad():
                p = torch.sigmoid(
                    net(torch.from_numpy(((x - mean) / std).clip(-5, 5)))
                )[:, 0].numpy()
            on = (
                np.flatnonzero(
                    np.convolve(
                        (p >= threshold).astype(int), np.ones(3, dtype=int), "valid"
                    )
                    == 3
                )
                + 2
            )
            truth = np.flatnonzero(y)
            if len(on) and (not len(truth) or on[0] < truth[0] - 2):
                early += 1
            elif len(truth) and len(on):
                good += 1
            elif len(truth):
                miss += 1
        score = good - 3 * early - 0.4 * miss
        if score > best:
            best = score
            chosen = (threshold, good, early, miss)
    torch.save(
        {
            "state": net.state_dict(),
            "mean": torch.from_numpy(mean),
            "std": torch.from_numpy(std),
            "threshold": chosen[0],
        },
        folder / "closing_gate.pt",
    )
    atomic_json(
        folder / "closing_gate.json",
        {
            "threshold": chosen[0],
            "proper": chosen[1],
            "early": chosen[2],
            "miss": chosen[3],
            "train_episodes": len(tr),
            "inner_validation_episodes": len(va),
            "train_layouts": len(ids) - len(val),
            "validation_layouts": len(val),
        },
    )
    return net, mean, std, chosen[0]


def restore(folder):
    state = torch.load(
        folder / "closing_gate.pt", map_location="cpu", weights_only=True
    )
    width = len(state["mean"])
    net = torch.nn.Sequential(
        torch.nn.Linear(width, 40), torch.nn.Tanh(), torch.nn.Linear(40, 1)
    )
    net.load_state_dict(state["state"])
    return net.eval(), state["mean"].numpy(), state["std"].numpy(), state["threshold"]


class Gate:
    def __init__(self, model):
        self.model = model
        self.count = 0
        self.tick = None

    def update(self, env, sensor, grid):
        if self.tick is not None:
            return
        net, mean, std, threshold = self.model
        x = features(sensor, grid, env.right)
        with torch.no_grad():
            p = torch.sigmoid(
                net(torch.from_numpy(((x - mean) / std).clip(-5, 5)))
            ).item()
        self.count = self.count + 1 if p >= threshold else 0
        if self.count >= 3:
            self.tick = env.ticks
