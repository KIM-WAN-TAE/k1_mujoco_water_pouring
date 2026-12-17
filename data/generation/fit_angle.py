"""Estimate angular residuals exclusively from measured histories and the current sensor servo."""

import json
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ["O"]) / "fix/half_angle_data"
ANGLE = slice(291, 294)
LIMIT = 0.055


def fit(x, target, cols, lam, g):
    a = x[:, cols].astype(float)
    mu = a.mean(0)
    scale = a.std(0).clip(0.00015)
    z = ((a - mu) / scale).clip(-3, 3)
    # Balance placements despite variable numbers of retries.
    _, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    weight = 1 / n[inv]
    weight *= len(weight) / weight.sum()
    center = np.average(target, weights=weight, axis=0)
    w = np.linalg.solve(
        (z.T * weight) @ z + lam * np.eye(z.shape[1]),
        (z.T * weight) @ (target - center),
    )
    return dict(mu=mu, scale=scale, cols=cols, weight=w, bias=center)


def predict(model, x):
    z = ((x[..., model["cols"]] - model["mu"]) / model["scale"]).clip(-3, 3)
    value = z @ model["weight"] + model["bias"]
    return value * np.minimum(
        1.0, LIMIT / np.linalg.norm(value, axis=-1, keepdims=True).clip(1e-9)
    )


def score(e, g):
    v = np.linalg.norm(e, axis=1)
    return {
        "median_deg": float(np.rad2deg(np.median(v))),
        "p90_deg": float(np.rad2deg(np.percentile(v, 90))),
        "within_012": float(np.mean(v < 0.012)),
        "mae_deg": np.rad2deg(np.mean(abs(e), axis=0)).tolist(),
        "group_loss": float(
            np.mean([np.log1p(v[g == k] / 0.012).mean() for k in np.unique(g)])
        ),
    }


def main():
    assert json.loads((DATA / "collected.json").read_text())["episodes"] == 48
    blocks = []
    for path in sorted((DATA / "train_angles").glob("*.npz")):
        with np.load(path) as z:
            x = z["x"]
            y = z["y"]
            assert len(x) == len(y)
            ok = (np.linalg.norm(y[:, :3], axis=1) < 0.01) & (
                np.linalg.norm(y[:, 3:], axis=1) < 0.35
            )
            if np.any(ok):
                blocks.append((x[ok], y[ok], np.full(int(ok.sum()), z["pair"].item())))
    x, y, g = map(np.concatenate, zip(*blocks, strict=True))
    assert len(np.unique(g)) >= 10
    err = y[:, 3:] - x[:, ANGLE]
    ids = np.unique(g)
    fold = {
        k: i % 5 for i, k in enumerate(np.random.default_rng(12926).permutation(ids))
    }
    f = np.array([fold[k] for k in g])
    near = (x[:, 1] >= -0.55) & (np.linalg.norm(y[:, :3], axis=1) < 0.003)
    assert len(np.unique(g[near])) >= 8
    baseline = score(err[near], g[near])
    results = []
    cols_list = [
        np.r_[1:40, 78:124, 196:298],
        np.r_[1:124, 196:298],
        np.r_[1:298],
        np.r_[1:2, 116:124, 272:298],
    ]
    target = err.clip(-0.12, 0.12)
    for i, cols in enumerate(cols_list):
        for lam in [40, 300, 1500]:
            out = np.empty_like(err)
            for fold_id in range(5):
                tr = f != fold_id
                model = fit(x[tr], target[tr], cols, lam, g[tr])
                out[~tr] = predict(model, x[~tr])
            ramp = np.clip((x[:, 1] + 0.95) / 0.30, 0, 1)[:, None]
            for gain in [0.35, 0.65, 1.0]:
                e = err - out * ramp * gain
                r = score(e[near], g[near])
                r.update(variant=i, lam=lam, gain=gain)
                results.append(r)
    results.sort(key=lambda r: r["group_loss"])
    best = results[0]
    assert (
        best["group_loss"] < baseline["group_loss"]
        and best["p90_deg"] < baseline["p90_deg"] * 1.05
    )
    final = fit(x, target, cols_list[best["variant"]], best["lam"], g)
    np.savez(DATA / "calibration.npz", **final, gain=best["gain"])
    stats = {
        "labels": len(x),
        "layouts": len(ids),
        "near": int(near.sum()),
        "near_layouts": len(np.unique(g[near])),
        "baseline": baseline,
        "selected": best,
        "candidates": results,
    }
    (DATA / "fit.json").write_text(json.dumps(stats, indent=2))
    print("fit", stats["labels"], stats["near"], baseline, best, flush=True)


if __name__ == "__main__":
    main()
