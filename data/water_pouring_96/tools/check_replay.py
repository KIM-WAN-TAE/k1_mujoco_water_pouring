"""Re-run archived commands with the local K1 MuJoCo project on PYTHONPATH."""

import argparse
import json

import numpy as np
from load_demo import episodes, load

from vision_fixed import FixedEnv, fixed_model


def check(row, env):
    run = load(row["id"])
    scene = row["scene"]
    env.right = row["hand"] == "right"
    obs = env.reset(scene["seed"], scene["placement"], horizon=row["commands"])
    for t, cmd in enumerate(run["joint_target"]):
        if t % 4 == 0:
            i = t // 4
            for name, a, b in [
                ("tick", t, run["tick"][i]),
                ("head", env.latest_rgb, run["head_rgb"][i]),
                ("q", obs[:38], run["q"][i]),
                ("v", obs[38:76], run["v"][i]),
                (
                    "touch",
                    env.trial.robot.tactile.grid(env.data),
                    run["tactile_n"][i, ::-1, :, :, ::-1]
                    if env.right
                    else run["tactile_n"][i],
                ),
            ]:
                if not np.array_equal(a, b):
                    raise ValueError((row["id"], name, t))
        obs, _, done, info = env.step(cmd)
    if not (75 <= info["caught_ml"] <= 85 and done and info["success"] and env.stable >= 50 and env.separated):
        raise ValueError((row["id"], "end"))
    for key, value in info.items():
        if row[key] != value:
            raise ValueError((row["id"], key, row[key], value))
    print(row["id"], "PASS", json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ids", nargs="+", help="Episode IDs or all")
    args = ap.parse_args()
    by_id = {r["id"]: r for r in episodes()}
    ids = list(by_id) if args.ids == ["all"] else args.ids
    if not set(ids) <= by_id.keys():
        ap.error("Unknown episode ID")
    from vision_halfcup import enable_camera
    enable_camera()
    model = fixed_model()
    model.vis.quality.offsamples = 0
    env = FixedEnv(model, camera=True)
    env.camera.clear_water = True
    try:
        for key in ids:
            check(by_id[key], env)
    finally:
        env.close()


if __name__ == "__main__":
    main()
