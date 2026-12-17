"""Collect K1 training demonstrations with independent open-loop replay and role quotas."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

import vision_resettle_eval as ev
from vision_fixed import FixedEnv
from vision_grasp import disturbance
from vision_origin_audit import OUT, Guard, atomic_json, exp, link, pool_data, torch
from vision_origin_policy import Joint
from vision_station import store_npz
from vision_wide import sample

D = ev.D
ROOT = ev.O / "fix"
GOAL = {"left": 30, "right": 30}
KEYS = [
    "success",
    "release_step",
    "seat",
    "closed",
    "caught_ml",
    "spilled_ml",
    "max_cup_motion_m",
]


def read(p):
    return json.loads(p.read_text())


def init():
    global replay_env
    ev.init()
    ev.roll.teacher.load_state_dict(ev.ck["teacher"])
    replay_env = FixedEnv(exp.study.shared, camera=True)
    replay_env.camera.clear_water = True


def verify(sc, x, r):
    e = replay_env
    e.right = sc["hand"] == "right"
    obs = e.reset(sc["seed"], sc["placement"], horizon=r["end_tick"])
    assert len(x["joint_target"]) == r["end_tick"] and len(x["sensor"]) == len(
        x["observation_tick"]
    )
    assert np.array_equal(x["observation_tick"], np.arange(0, r["end_tick"], 4))
    sha = hashlib.sha256()
    for t, action in enumerate(x["joint_target"]):
        assert not e.done
        if t % 4 == 0:
            exp.par.allowed.wait()
            k = t // 4
            assert np.array_equal(obs, x["sensor"][k]), (
                "sensor",
                t,
                abs(obs - x["sensor"][k]).max(),
            )
            assert np.array_equal(e.latest_rgb, x["head_rgb"][k]), ("head", t)
            assert np.array_equal(
                e.trial.robot.tactile.grid(e.data), x["tactile_n"][k]
            ), ("touch", t)
            sha.update(obs.tobytes())
        sha.update(action.tobytes())
        obs, _, done, info = e.step(action)
    e.check_fixed()
    assert (
        done
        and info["success"]
        and info["release_step"]
        and e.separated
        and e.stable >= 50
    )
    assert all(info[k] == r[k] for k in KEYS if k in r)
    assert (
        r["windows"]["both_contact"] >= 3
        and info["caught_ml"] >= 75
        and info["spilled_ml"] <= 8
        and info["max_cup_motion_m"] <= 0.003
    )
    return sha.hexdigest(), info["release_step"]


def worker(j):
    sc = j["scene"]
    h = sc["hand"]
    idx = j["idx"]
    key = f"{h}_{idx:04d}"
    assert sc["split"] == "train"
    rec = D / "attempts" / (key + ".json")
    if rec.exists():
        return read(rec)
    target = D / "data" / (key + ".npz")
    if j.get("legacy"):
        label = read(ROOT / "verified_train" / f"train_{idx:03d}.json")
        f = ROOT / "verified_train" / label["file"]
        assert (
            link.digest(f) == label["sha256"]
            and label["placement"] == sc["placement"]
            and h == label["hand"]
        )
        with np.load(f) as a:
            x = dict(a)
        r = label
        sha, release = verify(sc, x, r)
        assert sha == label["full_hash"]
        shutil.copyfile(f, target)
        provenance = "student"
    else:
        torch.manual_seed(j["policy_seed"])
        c = Joint(h, "teacher", ev.roll.teacher, ev.roll.cal, False)
        frames = []
        qs = []
        tactile = []
        sensors = []
        phases = []
        times = []

        def capture(t, phase, sensor, x, u, nominal, cmd, q):
            if t % 4 == 0:
                e = exp.study.env
                frames.append(e.latest_rgb.copy())
                sensors.append(sensor.copy())
                tactile.append(e.trial.robot.tactile.grid(e.data))
                times.append(t)
            qs.append(q.copy())
            phases.append(phase)

        metrics, _ = exp.previous.execute(sc, c, capture=capture)
        r = c.result(sc, metrics)
        if not r["success"]:
            out = {
                "id": key,
                "scene": sc,
                "success": False,
                "seat": r["seat"],
                "closed": r["closed"],
                "approach": r["actual_approach_tick"],
                "policy_seed": j["policy_seed"],
            }
            atomic_json(rec, out)
            print("failed", key, r["seat"], flush=True)
            return out
        x = {
            "joint_target": np.stack(qs),
            "sensor": np.stack(sensors),
            "head_rgb": np.stack(frames),
            "tactile_n": np.stack(tactile),
            "phase": np.array(phases),
            "observation_tick": np.array(times),
        }
        frames.clear()
        sha, release = verify(sc, x, r)
        store_npz(target, **x)
        provenance = "teacher"
    out = {
        k: r[k]
        for k in (
            "success",
            "seat",
            "closed",
            "end_tick",
            "caught_ml",
            "spilled_ml",
            "max_cup_motion_m",
            "windows",
        )
    }
    out.update(
        id=key,
        scene=sc,
        policy_seed=j["policy_seed"],
        hand=h,
        split="train",
        source=provenance,
        stress="disturbance" in sc,
        placement=sc["placement"],
        file="data/" + target.name,
        sha256=link.digest(target),
        full_hash=sha,
        release_step=release,
        images=len(x["sensor"]),
        commands=len(x["joint_target"]),
        verified=True,
    )
    atomic_json(rec, out)
    print("verified", key, provenance, out["commands"], flush=True)
    return out


