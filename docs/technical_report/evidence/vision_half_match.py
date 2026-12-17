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


def load_demos(rows, partial=False):
    xs = []
    ys = []
    ids = []
    for r in rows:
        file = LAB / "labels" / (r["id"] + ".npz")
        if partial and not file.exists():
            continue
        with np.load(file) as z:
            assert (
                str(z["sha256"]) == r["sha256"]
                and r["verified"]
                and r["split"] == "train"
            )
            assert np.all(z["t"] <= r["seat"]) and len(z["x"]) == len(z["y"])
            if len(z["x"]):
                xs.append(z["x"])
                ys.append(z["y"])
                ids.append(r["id"])
    return (
        torch.from_numpy(np.concatenate(xs)),
        torch.from_numpy(np.concatenate(ys)),
    ), ids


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
            adv, ret = credit.advantages(c["dense"], z["v"])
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


def ng(actor, demos, folder, rows, n):
    x, u, a, v, err = trajectory(folder, rows, actor)
    policy = Residual(actor)
    with torch.no_grad():
        before = policy.distribution(x).mean.clone()
    metrics = update_policy(
        policy, x, u, a, *demos, n, lam0=0.10, lam1=0.95, kl_limit=0.005
    )
    with torch.no_grad():
        after = policy.distribution(x).mean.clone()
        kl = float(((after - before).square().sum(-1) / (2 * p.STD**2)).mean())
        assert kl <= 0.00501 and torch.isfinite(after).all()
        hidden = actor.encoder(((x - actor.center) / actor.scale).clamp(-5, 5)).detach()
    # This baseline fit cannot change the policy after the KL check.
    opt = torch.optim.Adam(actor.critic.parameters(), lr=0.00065)
    for _ in range(8):
        loss = torch.nn.functional.smooth_l1_loss(actor.critic(hidden).squeeze(-1), v)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.critic.parameters(), 0.6)
        opt.step()
    metrics.update(
        steps=len(x),
        expert_steps=len(demos[0]),
        verified_kl=kl,
        old_logp_error=err,
        critic_loss=float(loss.detach()),
        mean_shift=float((after - before).abs().mean()),
    )
    return metrics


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
        (D / name).mkdir(exist_ok=True)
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


def main():
    assert D.name == "half_match"
    torch.set_num_threads(1)
    torch.manual_seed(751407)
    guard = Guard("half_match")
    guard.file = D / "resources.jsonl"
    guard.check(True)
    rows = read(BASE / "plan.json")["demos"]
    dev = read(ROOT / "development.json")["jobs"]
    test = read(ROOT / "independent.json")["jobs"]
    assert len(rows) == 96 and len(dev) == 48 and len(test) == 240
    tr = {tuple(r["placement"]) for r in rows}
    dv = {tuple(j["scene"]["placement"]) for j in dev}
    te = {tuple(j["scene"]["placement"]) for j in test}
    assert not tr & dv and not tr & te and not dv & te
    assert read(LAB / "labels.json")["episodes"] == 96
    expert, ids = load_demos(rows)
    for f in ("left_volume.npz", "right_volume.npz"):
        shutil.copyfile(BASE / f, D / f)
    p.BASE = hp.BASE
    warm, bc = p.warm(rows)
    assert check_weights(warm, BASE / "warm.pt")
    ctx = link.setup()
    models = {k: copy.deepcopy(warm) for k in ARMS}
    examples = dict(ppo=bc, dapg=expert)
    spec = dict(
        algorithms=[
            "PPO with auxiliary joint imitation",
            "DAPG with inferred teacher correction targets and natural gradient",
        ],
        source=link.digest(BASE / "plan.json"),
        warm=link.digest(BASE / "warm.pt"),
        subjects=ids,
        demo_steps=len(expert[0]),
        code=link.digest(Path(__file__)),
        ng=link.digest(Path(dapg.__file__)),
        test=link.digest(ROOT / "independent.json"),
        development=link.digest(ROOT / "development.json"),
        updates=3,
        mode=0,
        episodes=36,
        selection="max complete, right, seat then earliest on 48 development trials",
        independent="240 paired episodes, cluster bootstrap by placement",
        train_00="shared on-policy warm rollout, verified log probabilities",
    )
    if (D / "protocol.json").exists():
        assert read(D / "protocol.json") == spec
    else:
        atomic_json(D / "protocol.json", spec)

    def prepare(alg, stage, js, training=False):
        state = copy.deepcopy(models[alg].state_dict())
        return [(alg, (alg + "_" + stage, j, training, state, 0)) for j in js]

    best = {}
    out = {}
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), initializer=hp.init, mp_context=ctx
    ) as pool:
        for n in range(3):
            stage = "train_%02d" % n
            js = train_jobs(rows, n)
            if n:
                run(
                    pool, guard, interleave([prepare(k, stage, js, True) for k in ARMS])
                )
            updates = {}
            with ThreadPoolExecutor(2) as learners:
                for k in ARMS:
                    folder = D / (k + "_" + stage) if n else BASE / stage
                    r = training_rows(folder, 36)
                    assert all(
                        j["scene"]["hand"] == s["hand"]
                        and j["scene"]["placement"] == s["placement"]
                        and j["pair"] == s["pair"]
                        for s, j in zip(r, js, strict=True)
                    )
                    updates[k] = learners.submit(
                        train_alg, k, models[k], examples[k], folder, r, n
                    )
                stats = {k: v.result() for k, v in updates.items()}
            for k in ARMS:
                f = D / f"{k}_{n:02}.pt"
                if f.exists():
                    assert check_weights(models[k], f)
                else:
                    exp.save(f, models[k].state_dict())
            stats["ppo_matches_reference"] = bool(
                n < 2 and check_weights(models["ppo"], BASE / ("policy_%02d.pt" % n))
            )
            atomic_json(D / f"update_{n:02}.json", stats)
            print("paired update", n, stats, flush=True)
            stage = "dev_%02d" % n
            # Only reuse a complete fixed evaluation when its weights and execution mode match exactly.
            reuse = stats["ppo_matches_reference"]
            groups = [prepare("dapg", stage, dev)]
            if not reuse:
                groups.append(prepare("ppo", stage, dev))
            # Prefetch the first two matched training pairs under the current frozen policies.
            # These rollouts are never counted as development evidence.
            if n < 2:
                short = train_jobs(rows, n + 1)[:4]
                groups.extend(
                    prepare(k, "train_%02d" % (n + 1), short, True) for k in ARMS
                )
            run(pool, guard, interleave(groups))
            reports = {
                k: training_rows(
                    BASE / stage if k == "ppo" and reuse else D / (k + "_" + stage), 48
                )
                for k in ARMS
            }
            out[str(n)] = compare(reports["ppo"], reports["dapg"])
            out[str(n)]["cached_ppo"] = reuse
            for k in ARMS:
                score = summary(reports[k])
                if k not in best or hp.rank(score) > hp.rank(best[k]["score"]):
                    best[k] = dict(n=n, score=score)
            atomic_json(D / "development_scores.json", out)
            print("paired dev", n, out[str(n)], flush=True)
        atomic_json(D / "selected.json", best)
        for k in ARMS:
            models[k].load_state_dict(
                link.read_pt(D / ("%s_%02d.pt" % (k, best[k]["n"])))
            )
        run(pool, guard, interleave([prepare(k, "test", test) for k in ARMS]))
        res = compare(*[training_rows(D / (k + "_test"), 240) for k in ARMS])
        res["selected"] = best
        atomic_json(D / "comparison.json", res)
        print("matched test", res, flush=True)


if __name__ == "__main__":
    main()
