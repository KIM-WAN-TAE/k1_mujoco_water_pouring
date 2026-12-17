"""Online hand-specific recalibration from training rollouts only. No evaluation labels."""

import hashlib

import numpy as np

from vision_contact_analysis import confusion
from vision_contact_gate import OUT
from vision_guard import atomic_json
from vision_paced_status import read


def vector(x):
    # Drop the phase and handedness. The last 16 elements encode fingertip pressure and changes.
    x = np.asarray(x, dtype=float)
    return np.r_[x[40:116], x[116:], np.abs(x[124:])]


def fit(x, y):
    center = np.median(x, 0)
    width = np.maximum(np.std(x, 0), 0.0005)
    z = ((x - center) / width).clip(-3, 3)
    z = np.c_[z, np.ones(len(z))]
    w = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    coef = np.linalg.solve(
        z.T @ (z * w[:, None]) + 0.15 * np.eye(z.shape[1]), z.T @ (w * (y * 2.0 - 1))
    )
    return {"center": center.tolist(), "width": width.tolist(), "coef": coef.tolist()}


def predict(model, x):
    z = ((x - model["center"]) / model["width"]).clip(-3, 3)
    return z @ model["coef"][:-1] + model["coef"][-1]


def decision(model, response):
    margin = float(predict(model, vector(response)))
    return float(1 / (1 + np.exp(-np.clip(5 * margin, -30, 30))))


def evaluate(rows):
    # Group all perturbations, retries and duplicates of a placement into the same fold.
    groups = np.array(
        [
            hashlib.sha256(np.array(key, dtype="d").tobytes()).hexdigest()
            for key, _ in rows
        ]
    )
    y = np.array([r["seated"] for _, r in rows], bool)
    p = np.array([r.get("passive_p", r["p"]) for _, r in rows])
    detail = {
        "n": len(y),
        "seats": int(y.sum()),
        "positive_layouts": len(set(groups[y])),
        "negative_layouts": len(set(groups[~y])),
        "passive": confusion(p >= 0.8, y),
        "accepted": False,
    }
    if min(detail["positive_layouts"], detail["negative_layouts"]) < 4:
        return detail, None
    x = np.stack([vector(r["response"]) for _, r in rows])
    assert x.shape[1] == 100 and np.isfinite(x).all()
    ids = sorted(set(groups))
    folds = np.array([ids.index(g) % 4 for g in groups])
    for name, slice_ in [
        ("touch", slice(76, None)),
        ("joints", slice(None, 76)),
        ("combined", slice(None)),
    ]:
        z = x[:, slice_]
        pred = np.zeros(len(y))
        for k in range(4):
            mask = folds == k
            if len(set(y[~mask])) < 2:
                return detail, None
            pred[mask] = predict(fit(z[~mask], y[~mask]), z[mask])
        detail[name] = confusion(pred >= 0, y)
    new = detail["combined"]
    old = detail["passive"]
    # A candidate must reject more false entries and preserve actually seated examples.
    detail["accepted"] = bool(
        detail["positive_layouts"] >= 10
        and detail["negative_layouts"] >= 18
        and new["fp"] < old["fp"]
        and new["fn"] <= old["fn"]
        and new["tp"] >= 0.80 * y.sum()
        and new["tn"] >= 0.80 * (~y).sum()
    )
    return detail, fit(x, y) if detail["accepted"] else None


def calibrate(iteration, held, current, root=OUT):
    bins = {"left": [], "right": []}
    seen = set()
    for f in sorted(root.glob("training_observations_??.json")):
        data = read(f)
        if data["iteration"] > iteration:
            continue
        for r in data["samples"]:
            assert r["task"] in ("full", "align", "recover")
            key = tuple(r["placement"])
            assert key not in held
            for a in r["labels"]:
                signature = tuple(a["response"])
                if signature in seen:
                    continue
                seen.add(signature)
                bins[r["hand"]].append((key, a))
    stats = {}
    updated = dict(current)
    for hand, rows in bins.items():
        stats[hand], candidate = evaluate(rows)
        if candidate is not None:
            updated[hand] = candidate
    atomic_json(
        root / "calibration_status.json",
        {"iteration": iteration, "by_hand": stats, "enabled": sorted(updated)},
    )
    return updated


