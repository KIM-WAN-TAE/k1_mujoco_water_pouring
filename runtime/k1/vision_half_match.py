"""Matched comparison of PPO and demonstration-augmented natural gradient in the same six-axis residual."""

import os, json, time, copy, shutil
from pathlib import Path
from concurrent.futures import (
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED,
)
import numpy as np
import vision_halfcup_policy as hp
from vision_halfcup_policy import (
    D,
    ROOT,
    p,
    credit,
    read,
    link,
    exp,
    torch,
    Guard,
    atomic_json,
)
import vision_worker_stream as stream
from dapg import update_policy
import dapg

BASE = ROOT / "half_policy"
LAB = ROOT / "half_dapg"
ARMS = ("ppo", "dapg")


class Residual(torch.nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.encoder = actor.encoder
        self.mean = actor.mean
        self.register_buffer("center", actor.center)
        self.register_buffer("scale", actor.scale)

    def distribution(self, x):
        z = self.encoder(((x - self.center) / self.scale).clamp(-5, 5))
        return torch.distributions.Normal(self.mean(z).tanh(), p.STD)


def training_rows(folder, count):
    return [read(folder / ("%03d.json" % i)) for i in range(count)]


def trajectory(folder, rows, actor):
    blocks = []
    for r in rows:
        assert r["split"] == "train" and r["train"]
        if not r["n"]:
            continue
        key = "%03d" % r["index"]
        with (
            np.load(folder / (key + ".npz")) as z,
            np.load(folder / (key + "_credit.npz")) as c,
        ):
            assert len(c["dense"]) == len(z["v"]) == r["n"]
            adv, ret = credit.advantages(c["dense"], z["v"], c.get("step_ticks", 16))
            blocks.append((z["x"], z["u"], z["lp"], adv, ret))
    x, u, old, a, y = [
        torch.as_tensor(np.concatenate(arr), dtype=torch.float32)
        for arr in zip(*blocks, strict=True)
    ]
    with torch.no_grad():
        dist = Residual(actor).distribution(x)
        assert torch.isfinite(a).all() and torch.isfinite(y).all()
        error = (dist.log_prob(u).sum(-1) - old).abs().max().item()
        assert error < 1e-4, error
    return x, u, a, y, error


from policy.dapg.train import update as ng


def train_alg(alg, actor, examples, folder, rows, n):
    start = time.time()
    if alg == "ppo":
        *_, err = trajectory(folder, rows, actor)
        metrics = credit.train(actor, examples, folder, rows, n)
        metrics["old_logp_error"] = err
    else:
        metrics = ng(actor, examples, folder, rows, n)
    metrics.update(started=start, ended=time.time())
    return metrics


def train_jobs(rows, n):
    ids = np.random.default_rng(882061 + n).permutation(len(rows) // 2)[:18]
    jobs = []
    for k in ids:
        for r in rows[2 * k : 2 * k + 2]:
            jobs.append(
                dict(
                    index=len(jobs),
                    pair=r["pair"],
                    scene=r["scene"],
                    policy_seed=2090700 + n * 200 + len(jobs),
                )
            )
    return jobs


def summary(rows):
    return dict(
        **p.summary(rows), within_volume=sum(75 <= r["caught_ml"] <= 85 for r in rows)
    )


def compare(a, b):
    assert len(a) == len(b)
    for r, s in zip(a, b, strict=True):
        assert all(
            r[k] == s[k]
            for k in ("index", "placement", "hand", "stress", "entry", "split", "train")
        )
    delta = np.array(
        [int(y["success"]) - int(x["success"]) for x, y in zip(a, b, strict=True)]
    )
    groups = {}
    for r, diff in zip(a, delta, strict=True):
        groups.setdefault(tuple(r["placement"]), []).append(diff)
    z = np.array([np.mean(t) for t in groups.values()])
    assert all(len(t) == 4 for t in groups.values())
    ci = np.percentile(
        np.random.default_rng(12926).choice(z, (30000, len(z))).mean(1) * 100,
        [2.5, 97.5],
    )
    return dict(
        ppo=summary(a),
        dapg=summary(b),
        unique_layouts=len(z),
        dapg_only=int((delta > 0).sum()),
        ppo_only=int((delta < 0).sum()),
        delta_pp=float(delta.mean() * 100),
        paired_layout_ci95=ci.tolist(),
    )


def work(args):
    role, job = args
    stream.SOURCE = "MATCH_" + role.upper()
    stream.NEXT = 0
    p.Trial = hp.Student
    row = credit.run(job)
    assert not row["success"] or 75 <= row["caught_ml"] <= 85
    return row


def run(pool, guard, jobs, worker=work):
    futures = {}
    pending = []
    counts = {}
    for role, job in jobs:
        name, j, train, _, _ = job
        (D / name).mkdir(parents=True, exist_ok=True)
        c = counts.setdefault(name, dict(done=0, total=0, success=0, active=0))
        c["total"] += 1
        file = D / name / ("%03d.json" % j["index"])
        if file.is_file():
            row = read(file)
            assert (
                row["placement"] == j["scene"]["placement"]
                and row["hand"] == j["scene"]["hand"]
                and train == row["train"]
            )
            c["done"] += 1
            c["success"] += int(row["success"])
        else:
            pending.append((role, job))
    last = 0
    cap = int(os.environ["WORKERS"])
    while pending or futures:
        if time.monotonic() >= guard.next:
            exp.par.allowed.clear()
            try:
                guard.check(True)
            finally:
                exp.par.allowed.set()
            z = json.loads(guard.file.read_text().splitlines()[-1])
            if (
                z["cpu_c"] >= 83
                or z["cpu"] > 85
                or z["gpu_free_mib"] < 7200
                or z["available_gib"] < 16
            ):
                cap = max(2, cap - 2)
            elif z["cpu_c"] < 80 and z["cpu"] < 80:
                cap = min(cap + 1, int(os.environ["WORKERS"]))
        while pending and len(futures) < cap:
            arg = pending.pop(0)
            stage = arg[1][0]
            futures[pool.submit(worker, arg)] = stage
            counts[stage]["active"] += 1
        ready, _ = wait(futures, timeout=0.5, return_when=FIRST_COMPLETED)
        for f in ready:
            c = counts[futures.pop(f)]
            row = f.result()
            c["done"] += 1
            c["active"] -= 1
            c["success"] += int(row["success"])
        if time.monotonic() > last or not futures:
            last = time.monotonic() + 1
            atomic_json(
                D / "progress.json",
                dict(at=time.strftime("%FT%T"), limit=cap, groups=counts),
            )
    for name, c in counts.items():
        assert c["total"] == c["done"]
        if "_train_" not in name or c["total"] == 36:
            atomic_json(
                D / (name + ".json"), summary(training_rows(D / name, c["total"]))
            )


def check_weights(actor, file):
    old = link.read_pt(file)
    return all(torch.equal(x, old[k]) for k, x in actor.state_dict().items())


def interleave(groups):
    return [
        group[i]
        for i in range(max(map(len, groups)))
        for group in groups
        if i < len(group)
    ]


