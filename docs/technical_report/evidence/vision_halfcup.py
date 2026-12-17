"""Meter a fresh full reset at each mirrored layout. Keep prior campaigns immutable."""

import os
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from vision_metered_surface import mesh
from water_surface import HeadView
from vision_env import HeadCamera, HEAD
from vision_mirror_collect import (
    bd,
    ROOT,
    D,
    collect,
    pool_run,
    atomic_json,
    initialize,
)
from vision_mirror_repair import fix
from vision_mirror_last import correction
from vision_metered_pour import ShortHold


def capture(self, qpos, caught=0.0, drops=(), visibility=False):
    assert not visibility
    d, m = self.view, self.m
    d.qpos[:] = qpos
    mj.mj_fwdPosition(m, d)
    if not hasattr(self, "surface_id"):
        i = self.mesh = m.mesh("surface_buffer").id
        self.surface_id = m.geom("water_surface").id
        self.rotation = Rotation.from_quat(m.mesh_quat[i][[1, 2, 3, 0]]).as_matrix()
        self.center = m.mesh_pos[i]
        self.va = slice(m.mesh_vertadr[i], m.mesh_vertadr[i] + m.mesh_vertnum[i])
        self.na = slice(m.mesh_normaladr[i], m.mesh_normaladr[i] + m.mesh_normalnum[i])
        self.fa = slice(m.mesh_faceadr[i], m.mesh_faceadr[i] + m.mesh_facenum[i])
        self.option = self.opt
    if drops or caught > 0.03:
        lip = d.site("bottle_mouth").xpos
        on = bool(drops and np.linalg.norm(drops[-1][0] - lip) < 0.013)
        surf = mesh(d, caught, drops, 0.0, on)
        if len(surf[1]):
            # The command generator and the verification renderer share the physical model, not GPU buffers.
            marker = (float(caught), bool(drops))
            if drops or getattr(self, "last_mesh", None) != marker:
                HeadView.upload_surface(self, self, surf)
                self.last_mesh = marker
            m.geom_rgba[self.surface_id] = [0.86, 0.9, 0.92, 0.26]
        else:
            m.geom_rgba[self.surface_id, 3] = 0.0
    else:
        m.geom_rgba[self.surface_id, 3] = 0.0
        self.last_mesh = None
    self.pose = np.r_[d.cam(HEAD).xpos, d.cam(HEAD).xmat]
    return HeadView.render_camera(self, self, HEAD)


def enable_camera():
    HeadCamera.capture = capture
    # HeadView expects a renderer object with a reference to its model.
    HeadCamera.model = property(lambda self: self.m)
    HeadCamera.data = property(lambda self: self.view)


def init():
    enable_camera()
    initialize()
    import vision_worker_stream as stream
    stream.SOURCE = "COLLECT"


def run(job):
    old = bd.Joint
    assert job["cut"] % 4 == 0

    class Metered(old):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.pace.__class__ = ShortHold
            self.pace.cut = job["cut"]

    bd.Joint = Metered
    try:
        fn = fix if job["rev"] else correction if job["track"] else collect
        return fn(job)
    finally:
        bd.Joint = old


def jobs_for(n):
    rows = bd.read(ROOT / "mirrored/manifest.json")["files"]
    order = np.random.default_rng(5776).permutation(len(rows) // 2)
    jobs = []
    for pair in order:
        for r in rows[2 * pair : 2 * pair + 2]:
            h = r["hand"]
            src = r["generation"]
            idx = int(r["id"].split("_")[1])
            rev = (
                int(src.replace("mirror_repair", ""))
                if src.startswith("mirror_repair")
                else 0
            )
            cut = (
                round((r["caught_ml"] - 80) / (0.66 if h == "right" else 0.69) / 4) * 4
            )
            track = src == "reverse_retry1"
            tried = set()
            for k in range(n):
                base = ROOT / ("halfcup_%02d" % k)
                path = base / "diagnostics" / (r["id"] + ".json")
                if not path.exists():
                    continue
                a = bd.read(path)
                prev = next(
                    x
                    for x in bd.read(base / "plan.json")["jobs"]
                    if x["source"] == r["id"]
                )
                tried.add(prev["cut"])
                if a["success"] and 75 <= a["caught_ml"] <= 85:
                    break
                if "caught_ml" in a and a["caught_ml"] > 50:
                    cut = prev["cut"] + round((a["caught_ml"] - 80) / 0.65 / 4) * 4
                if not a.get("seat") and k >= 1 and h == "left":
                    track = not track
            else:
                cut = min(152, max(68, cut))
                legal = sorted(
                    set(range(64, 157, 4)) - tried, key=lambda x: abs(x - cut)
                )
                jobs.append(
                    dict(
                        idx=idx,
                        scene=r["scene"],
                        policy_seed=r["policy_seed"],
                        source=r["id"],
                        left=rows[2 * pair]["id"],
                        pair=int(pair),
                        cut=legal[0],
                        rev=rev,
                        track=track,
                    )
                )
    return jobs


def main():
    n = int(os.environ["ROUND"])
    assert D.name == f"halfcup_{n:02d}"
    jobs = jobs_for(n)
    p = D / "plan.json"
    if p.exists():
        jobs = bd.read(p)["jobs"]
    else:
        atomic_json(
            p,
            dict(
                jobs=jobs,
                target_ml=80,
                accepted_ml=[75, 85],
                camera="continuous_mesh_v1",
            ),
        )
    print("jobs", len(jobs), flush=True)
    if jobs:
        pool_run(jobs, run, init)


if __name__ == "__main__":
    main()
