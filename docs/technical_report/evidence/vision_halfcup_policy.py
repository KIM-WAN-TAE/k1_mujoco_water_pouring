"""Sensor-only metered pours, balanced PPO trials and hard-gated continuation."""

import os, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import vision_mirror_ppo as p
import vision_mirror_credit as credit
from vision_halfcup import enable_camera, ShortHold
from vision_mirror_ppo import D, ROOT, read, link, atomic_json, exp, Guard, torch
from vision_mirror_compare import compare

BASE = ROOT / "half_cup"
Initial = p.Trial


def encode(s, g):
    return np.r_[s[:76], np.log1p(g.reshape(8, 9).sum(1))]


def learn_volume(rows):
    for h in ["left", "right"]:
        examples = []
        for r in rows:
            if r["hand"] != h:
                continue
            assert (
                75 <= r["caught_ml"] <= 85 and r["verified"] and r["split"] == "train"
            )
            with np.load(BASE / r["file"]) as z:
                assert z["observation_tick"][266] == 1064
                x = encode(z["sensor"][266], z["tactile_n"][266])
                y = r["cut"] + (r["caught_ml"] - 80) / 0.65
                examples.append((x, y))
        X, y = map(np.stack, zip(*examples, strict=True))
        center = X.mean(0)
        std = X.std(0).clip(0.0002)
        z = ((X - center) / std).clip(-3.0, 3.0)
        w = np.linalg.solve(z.T @ z + 70 * np.eye(z.shape[1]), z.T @ (y - y.mean()))
        np.savez(D / (h + "_volume.npz"), w=w, center=center, std=std, bias=y.mean())


class Volume:
    def init_volume(self):
        self.pace.__class__ = ShortHold
        self.pace.cut = 120 if self.hand == "left" else 108

    def capture(self, t, phase, sensor, x, u, nominal, command, target):
        super().capture(t, phase, sensor, x, u, nominal, command, target)
        if t == 1064:
            e = exp.study.env
            feat = encode(sensor, e.trial.robot.tactile.grid(e.data))
            m = volume[self.hand]
            est = ((feat - m["center"]) / m["std"]).clip(-3, 3) @ m["w"] + m["bias"]
            self.pace.cut = int(np.clip(round(est / 4) * 4, 68, 152))

    def result(self, sc, r):
        r = dict(r)
        r["success"] = bool(r["success"] and 75 <= r["caught_ml"] <= 85)
        return super().result(sc, r)


class Control(Volume, Initial):
    def __init__(self, *args):
        super().__init__(*args)
        self.init_volume()

    def correct(self, env, sensor, history):
        pass


class Student(Volume, credit.Credit):
    def __init__(self, *args):
        super().__init__(*args)
        self.init_volume()

    def correct(self, env, sensor, history):
        # Correct early enough to influence the first approach, preserving a control arm.
        if self.hand == "left" and self.reapproach.retries < 3:
            if self.reapproach.retries < int(self.variant):
                return
            n = len(self.actions)
            Initial.correct(self, env, sensor, history)
            if self.train_mode and len(self.actions) > n:
                self.indices.append(len(env.samples))
        else:
            super().correct(env, sensor, history)


def init():
    global volume
    enable_camera()
    p.init()
    volume = {}
    for h in ["left", "right"]:
        with np.load(D / (h + "_volume.npz")) as z:
            volume[h] = dict(z)


def worker(job):
    import vision_worker_stream as stream
    stream.SOURCE = "TRAIN" if job[2] else "EVAL"
    p.Trial = Control if job[-1] == "control" else Student
    row = credit.run(job)
    assert not row["success"] or 75 <= row["caught_ml"] <= 85
    return row


def rank(s):
    return s["complete"], s["right"], s["seat"]


def main():
    p.BASE = BASE
    smoke = D.name == "half_smoke"
    pilot = D.name == "half_pilot"
    assert smoke or pilot or D.name == "half_policy"
    g = Guard("half_policy")
    g.file = D / "resources.jsonl"
    g.check(True)
    torch.manual_seed(751407)
    torch.set_num_threads(1)
    dev = read(ROOT / "development.json")["jobs"]
    test = read(ROOT / "independent.json")["jobs"]
    path = D / "plan.json"
    if not path.exists():
        rows = read(BASE / "manifest.json")["files"]
        assert len(rows) >= (4 if smoke else 16 if pilot else 60)
        avoid = {tuple(j["scene"]["placement"]) for j in dev + test}
        assert not avoid & {tuple(r["placement"]) for r in rows}
        assert all(
            r["hand"] == ("left", "right")[i % 2]
            and r["pair"] == rows[i // 2 * 2]["pair"]
            for i, r in enumerate(rows)
        )
        atomic_json(
            path,
            dict(
                demos=rows,
                code=link.digest(Path(__file__)),
                base=link.digest(p.ev.F),
                benchmark=link.digest(ROOT / "independent.json"),
                gate="strictly above both 17 and the metered control on matched 240",
            ),
        )
    plan = read(path)
    assert (
        plan["code"] == link.digest(Path(__file__))
        and plan["base"] == link.digest(p.ev.F)
        and plan["benchmark"] == link.digest(ROOT / "independent.json")
    )
    rows = plan["demos"]
    learn_volume(rows)
    actor, examples = p.warm(rows)
    exp.save(D / "warm.pt", actor.state_dict())
    with ProcessPoolExecutor(
        int(os.environ["WORKERS"]), mp_context=link.setup(), initializer=init
    ) as pool:

        def batch(stage, jobs, mode, training=False):
            (D / stage).mkdir(exist_ok=True)
            result = exp.run(
                pool,
                worker,
                [(stage, j, training, actor.state_dict(), mode) for j in jobs],
                g,
            )
            s = p.summary(result)
            s["within_volume"] = sum(75 <= r["caught_ml"] <= 85 for r in result)
            atomic_json(D / (stage + ".json"), s)
            print(stage, s, flush=True)
            return result, s

        def training_jobs(n, count):
            ids = np.random.default_rng(882061 + n).permutation(len(rows) // 2)[:count]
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

        if smoke:
            jobs = training_jobs(0, 2)
            result, s = batch("train_00", jobs, 0, True)
            if any(r["n"] for r in result):
                print(
                    credit.train(actor, examples, D / "train_00", result, 0), flush=True
                )
            batch("check", dev[:2], "control")
            return
        if pilot:
            for n in range(2):
                stage = f"train_{n:02}"
                jobs = training_jobs(n, 12)
                out, score = batch(stage, jobs, 0, True)
                if not any(row["n"] for row in out):
                    continue
                metrics = credit.train(actor, examples, D / stage, out, n)
                atomic_json(D / f"update_{n:02}.json", metrics)
                exp.save(D / f"policy_{n:02}.pt", actor.state_dict())
                print("update", n, metrics, flush=True)
            batch("dev_01", dev, 0)
            return
        _, prior = batch("dev_control", dev, "control")
        control = None
        best = None
        chosen = None
        for n in range(6):
            # Each activation schedule starts from the same sensor encoder.
            mode = (0, 1, 2)[n // 2]
            if n % 2 == 0:
                actor.load_state_dict(link.read_pt(D / "warm.pt"))
            stage = f"train_{n:02}"
            out, _ = batch(stage, training_jobs(n, 18), mode, True)
            if not any(r["n"] for r in out):
                continue
            stats = credit.train(actor, examples, D / stage, out, n)
            atomic_json(D / f"update_{n:02}.json", stats)
            ck = D / f"policy_{n:02}.pt"
            exp.save(ck, actor.state_dict())
            _, score = batch(f"dev_{n:02}", dev, mode)
            if best is None or rank(score) > rank(best):
                best = score
                chosen = (n, mode, ck)
        assert chosen is not None
        n, mode, ck = chosen
        actor.load_state_dict(link.read_pt(ck))
        atomic_json(
            D / "selected.json",
            dict(
                policy=link.digest(ck), n=n, mode=mode, score=best, dev_baseline=prior
            ),
        )
        control, ref = batch("control", test, "control")
        candidate, s = batch("test", test, mode)
        result = compare(candidate)
        assert all(
            x["entry"] == y["entry"]
            and x["placement"] == y["placement"]
            and x["hand"] == y["hand"]
            for x, y in zip(candidate, control, strict=True)
        )
        delta = (
            np.array(
                [
                    int(x["success"]) - int(y["success"])
                    for x, y in zip(candidate, control, strict=True)
                ]
            )
            .reshape(60, 4)
            .mean(1)
        )
        ci = np.percentile(
            np.random.default_rng(1493).choice(delta, (50000, 60)).mean(1) * 100,
            [2.5, 97.5],
        )
        passed = bool(s["complete"] > max(17, ref["complete"]))
        result.update(
            control=ref,
            volume=s["within_volume"],
            delta_to_control_pp=float(delta.mean() * 100),
            ci_to_control=ci.tolist(),
            passed=passed,
        )
        atomic_json(D / "comparison.json", result)
        print(result, flush=True)
        if not passed:
            return
        # Keep the test winner immutable. Only development scores select future checkpoints.
        atomic_json(D / "continuation.json", dict(parent=str(ck), evidence=result))
        base = ck
        k = 0
        while not (D / "STOP").exists():
            stage = f"continue_{k:05}"
            actor.load_state_dict(link.read_pt(base))
            out, _ = batch(stage, training_jobs(10 + k, 18), mode, True)
            if any(r["n"] for r in out):
                update = credit.train(actor, examples, D / stage, out, min(k, 18))
                atomic_json(D / (stage + "_update.json"), update)
                _, s = batch(stage + "_dev", dev, mode)
                if rank(s) > rank(best):
                    best = s
                    base = D / (stage + ".pt")
                    exp.save(base, actor.state_dict())
            atomic_json(
                D / "latest.json",
                dict(k=k, best=best, file=str(base), at=time.strftime("%FT%T")),
            )
            k += 1


if __name__ == "__main__":
    main()
