"""Recheck training boundaries and publish only complete, metered, replayed mirror pairs."""

import json, os, hashlib, time, sys, shutil
from pathlib import Path
import numpy as np
from vision_guard import atomic_json

ROOT = Path(os.environ["O"]) / "fix"
SRC = ROOT / "mirrored"
DEST = ROOT / "half_cup"


def read(f):
    return json.loads(f.read_text())


def check(f, z):
    with f.open("rb") as s:
        assert hashlib.file_digest(s, "sha256").hexdigest() == z


def main():
    (DEST / "data").mkdir(parents=True, exist_ok=True)
    for name in ("joints.json", "load_demo.py"):
        shutil.copyfile(SRC / name, DEST / name)
    replay = (
        (SRC / "check_replay.py")
        .read_text()
        .replace(
            "    model = fixed_model()",
            "    from vision_halfcup import enable_camera\n    enable_camera()\n    model = fixed_model()",
        )
        .replace(
            'if not (done and info["success"]',
            'if not (75 <= info["caught_ml"] <= 85 and done and info["success"]',
        )
    )
    (DEST / "check_replay.py").write_text(replay)
    rows = read(SRC / "manifest.json")["files"]
    held = {
        tuple(j["scene"]["placement"])
        for name in ["independent", "development"]
        for j in read(ROOT / (name + ".json"))["jobs"]
    }
    accepted = {}
    verified = set()
    last = -1
    while True:
        stats = dict(attempts=0, physical_pass=0, too_little=0, too_much=0)
        for d in sorted(ROOT.glob("halfcup_[0-9][0-9]")):
            if not (d / "plan.json").is_file():
                continue
            plan = read(d / "plan.json")
            for j in plan["jobs"]:
                key = j["source"]
                f = d / "attempts" / (key + ".json")
                diag = d / "diagnostics" / f.name
                if not (f.exists() and diag.exists()):
                    continue
                stats["attempts"] += 1
                r = read(f)
                if not r["success"]:
                    continue
                stats["physical_pass"] += 1
                if r["caught_ml"] < 75:
                    stats["too_little"] += 1
                    continue
                if r["caught_ml"] > 85:
                    stats["too_much"] += 1
                    continue
                if key in accepted:
                    continue
                old = rows[2 * j["pair"] + int(r["hand"] == "right")]
                assert (
                    old["id"] == key
                    and old["scene"] == r["scene"] == j["scene"]
                    and r["verified"]
                )
                assert (
                    r["split"] == "train"
                    and tuple(r["placement"]) not in held
                    and r["spilled_ml"] <= 8
                    and r["max_cup_motion_m"] <= 0.003
                )
                assert (
                    0 < r["seat"] < r["closed"] < r["end_tick"]
                    and r["windows"]["both_contact"] >= 3
                )
                alignment = read(diag)["alignment"]
                assert (
                    alignment["tick"] == r["seat"]
                    and alignment["gap_mm"] < 0.12
                    and np.deg2rad(alignment["angle_deg"]) < 0.012
                )
                src = d / r["file"]
                out = DEST / r["file"]
                if r["sha256"] not in verified:
                    check(src, r["sha256"])
                    verified.add(r["sha256"])
                if not out.exists():
                    os.link(src, out)
                assert out.samefile(src)
                accepted[key] = r | {
                    "generation": d.name,
                    "pair": j["pair"],
                    "cut": j["cut"],
                    "alignment": alignment,
                    "world_xy_m": old["world_xy_m"],
                    "requested_world_xy_m": old["requested_world_xy_m"],
                }
        pairs = []
        for k in range(len(rows) // 2):
            l, r = [accepted.get(x["id"]) for x in rows[2 * k : 2 * k + 2]]
            if not l or not r:
                continue
            assert (
                l["placement"] == r["placement"]
                and l["hand"] == "left"
                and r["hand"] == "right"
                and l["scene"]["seed"] == r["scene"]["seed"]
            )
            assert l["scene"].get("disturbance") == r["scene"].get("disturbance")
            pairs.extend([l, r])
        n = len(pairs) // 2
        assert len({r["full_hash"] for r in pairs}) == len(pairs)
        vals = [r["caught_ml"] for r in pairs]
        stats.update(
            pairs=n,
            paired_episodes=len(pairs),
            verified_left=sum(r["hand"] == "left" for r in accepted.values()),
            verified_right=sum(r["hand"] == "right" for r in accepted.values()),
            min_max_ml=[min(vals), max(vals)] if vals else [],
            updated=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        if n != last:
            manifest = dict(
                complete=n == 54,
                eligible_for_pilot=n >= 30,
                paired_layouts=n,
                source="MuJoCo teacher, full reset + replay",
                target_ml=80,
                window_ml=[75, 85],
                camera="continuous_mesh_v1",
                files=pairs,
            )
            atomic_json(DEST / "manifest.json", manifest)
            print(stats, flush=True)
            last = n
        atomic_json(DEST / "progress.json", stats)
        if n == 54 or "--once" in sys.argv or (DEST / "END").exists():
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
