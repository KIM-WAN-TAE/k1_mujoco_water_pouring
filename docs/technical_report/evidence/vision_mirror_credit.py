"""Matched PPO reward ablation. Train only on mirrored placements, score after the rollout."""

from pathlib import Path
import os
import numpy as np
import vision_mirror_ppo as p
import vision_mirror_recovery as rec
from vision_mirror_ppo import D, ROOT, link, read, atomic_json, exp, torch, Guard
from concurrent.futures import ProcessPoolExecutor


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


def advantages(r, v):
    td = r + 0.992 * np.r_[v[1:], 0.0] - v
    a = np.zeros(len(td))
    nxt = 0.0
    for k in reversed(range(len(td))):
        nxt = a[k] = td[k] + 0.992 * 0.94 * nxt
    return a, a + v


class Credit(rec.Recovery):
    def __init__(self, h, train, variant):
        super().__init__(h, train, variant)
        self.indices = []

    def correct(self, env, sensor, history):
        n = len(self.actions)
        super().correct(env, sensor, history)
        if self.train_mode and len(self.actions) > n:
            self.indices.append(len(env.samples))

    def result(self, sc, r):
        a = super().result(sc, r)
        if self.train_mode and self.indices:
            assert sc["split"] == "train"
            samples = np.asarray(exp.study.env.samples).reshape(-1, 3)
            dense = rewards(samples, self.indices, a)
            np.savez(labelpath, samples=samples, starts=self.indices, dense=dense)
        return a


def init():
    p.Trial = Credit
    p.init()


def run(job):
    global labelpath
    name, j, train, _, _ = job
    labelpath = D / name / ("%03d_credit.npz" % j["index"])
    return p.run(job)


def train(actor, examples, folder, batch, n):
    blocks = []
    events = []
    for r in batch:
        if not r["n"]:
            continue
        assert r["train"] and r["split"] == "train"
        f = folder / ("%03d.npz" % r["index"])
        with np.load(f) as b, np.load(f.with_name(f.stem + "_credit.npz")) as c:
            v = b["v"]
            g = c["dense"]
            adv, target = advantages(g, v)
            assert len(g) == len(v) == r["n"] and np.isfinite(target).all()
            blocks.append((b["x"], b["u"], b["lp"], adv, target))
            events.append(g)
    x, u, old, adv, target = [
        torch.tensor(np.concatenate(v), dtype=torch.float)
        for v in zip(*blocks, strict=True)
    ]
    adv = (adv - adv.mean()) / adv.std().clamp_min(0.05)
    opt = torch.optim.Adam(actor.parameters(), lr=0.00065)
    bx, by = examples
    for epoch in range(8):
        mu, val, _ = actor(x)
        ratios = (torch.distributions.Normal(mu, p.STD).log_prob(u).sum(-1) - old).exp()
        loss = -torch.min(adv * ratios, adv * ratios.clamp(0.82, 1.18)).mean()
        vf = torch.nn.functional.smooth_l1_loss(val, target)
        ids = torch.randperm(len(bx))[:512]
        demo = (actor(bx[ids])[2] - by[ids]).square().mean()
        obj = loss + 0.25 * vf + 0.25 * (0.95**n) * demo
        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.6)
        opt.step()
        if (ratios - 1 - ratios.log()).mean().item() > 0.025:
            break
    scores = np.concatenate(events)
    return dict(
        steps=len(x),
        episodes=len(events),
        epochs=epoch + 1,
        loss=float(obj.detach()),
        nonzero=int((abs(scores) > 1e-8).sum()),
        mean=float(scores.mean()),
        std=float(scores.std()),
        mean_abs_action=float(actor(x)[0].detach().abs().mean()),
    )


def main():
    torch.set_num_threads(1)
    torch.manual_seed(77783)
    g = Guard("credit")
    g.file = D / "resources.jsonl"
    g.check(True)
    assert D.name == "mirror_credit"
    rows = read(ROOT / "mirror_ppo2/plan.json")["demos"]
    plan = dict(
        demos=rows,
        hashes={
            str(f): link.digest(f)
            for f in [Path(__file__), Path(rec.__file__), Path(p.__file__), p.ev.F]
        },
        gamma=0.992,
        lam=0.94,
    )
    if (D / "plan.json").exists():
        assert plan == read(D / "plan.json")
    atomic_json(D / "plan.json", plan)
    actor, examples = p.warm(rows)
    ref = link.read_pt(ROOT / "mirror_ppo2/warm.pt")
    assert all(torch.equal(v, ref[k]) for k, v in actor.state_dict().items())
    ids = np.random.default_rng(176).permutation(len(rows) // 2)
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), mp_context=link.setup(), initializer=init
    ) as pool:
        for n in range(2):
            stage = "train_%02d" % n
            jobs = []
            for k in ids[14 * n : 14 * n + 14]:
                for r in rows[2 * k : 2 * k + 2]:
                    jobs.append(
                        dict(
                            index=len(jobs),
                            pair=int(k),
                            scene=r["scene"],
                            policy_seed=873900 + 100 * n + len(jobs),
                        )
                    )
            for name, scenes, learning in [
                (stage, jobs, True),
                ("dev_%02d" % n, read(ROOT / "development.json")["jobs"], False),
            ]:
                (D / name).mkdir(exist_ok=True)
                out = exp.run(
                    pool,
                    run,
                    [
                        (name, j, learning, actor.state_dict(), "recover")
                        for j in scenes
                    ],
                    g,
                )
                report = p.summary(out)
                if learning and n == 0:
                    assert all(
                        r["full_hash"]
                        == read(
                            ROOT / "mirror_ppo2" / stage / ("%03d.json" % r["index"])
                        )["full_hash"]
                        for r in out
                    )
                    report["matched_train_traces"] = len(out)
                atomic_json(D / (name + ".json"), report)
                print(name, report, flush=True)
                if learning:
                    stats = train(actor, examples, D / name, out, n)
                    exp.save(D / ("policy_%02d.pt" % n), actor.state_dict())
                    atomic_json(D / ("update_%02d.json" % n), stats)
                    print("update", n, stats, flush=True)


if __name__ == "__main__":
    main()
