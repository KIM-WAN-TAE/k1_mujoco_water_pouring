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






