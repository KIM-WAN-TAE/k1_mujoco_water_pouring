import numpy as np

def quality(samples):
    d, theta, contact = np.asarray(samples, dtype=float).reshape(-1, 3).T
    worst = np.maximum(d / 0.12, theta / 0.012)
    return (0.25 + 0.75 * np.clip(contact / 20.0, 0.0, 1.0)) / (1.0 + worst)

def rewards(samples, starts, events):
    # A given intervention is held for 16 simulator ticks. Never send this score to the actor.
    q = quality(samples)
    i = np.asarray(starts, dtype=int)
    assert len(i) and np.all((i >= 0) & (i <= len(q))) and (np.diff(i) >= 0).all()

    def level(k):
        return float(np.mean(q[max(0, k - 3) : k])) if k else 0.0

    shaped = []
    for s, e in zip(i, np.r_[i[1:], len(q)], strict=True):
        e = min(e, s + 16)
        z = q[s:e]
        best = (
            float(np.lib.stride_tricks.sliding_window_view(z, 3).min(1).max())
            if len(z) >= 3
            else 0.0
        )
        shaped.append(2.5 * (level(e) - level(s)) + 0.18 * best)
    r = np.array(shaped)
    r[-1] += (
        8.0 * events["success"]
        + 2.0 * (events["closed"] is not None)
        + 3.0 * events["new_seat"]
        - 0.4 * events["false_turn"]
    )
    return r

def advantages(r, v, step_ticks=16):
    # Preserve the original discount and GAE timescales as control cadence changes.
    gamma = 0.992 ** (step_ticks / 16)
    trace = 0.94 ** (step_ticks / 16)
    td = r + gamma * np.r_[v[1:], 0.0] - v
    a = np.zeros(len(td))
    nxt = 0.0
    for k in reversed(range(len(td))):
        nxt = a[k] = td[k] + gamma * trace * nxt
    return a, a + v
