"""Colorless visual overlays on a private MuJoCo render scene. No contact geometry."""

import itertools

import mujoco as mj
import numpy as np

from water_scene import CUP
from water_surface import height

N = 32
ANGLES = np.linspace(0, 2 * np.pi, N + 1)
RING = np.stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros_like(ANGLES)), axis=1)
IDENTITY = np.eye(3).ravel()
SURFACE = np.array([0.80, 0.80, 0.80, 0.13], dtype="f")
DROPLET = np.array([0.94, 0.94, 0.94, 0.28], dtype="f")
EDGE = np.array([0.40, 0.40, 0.40, 0.23], dtype="f")
GLINT = np.array([1, 1, 1, 0.48], dtype="f")


def render_water(scene, d, caught, drops, detail=False):
    def add(kind, pos, size, rgba):
        if scene.ngeom >= scene.maxgeom:
            return None
        g = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(g, kind, np.asarray(size), np.asarray(pos), IDENTITY, rgba)
        g.specular = 0.95
        g.shininess = 0.85
        scene.ngeom += 1
        return g

    if caught > 0.05:
        h = height(caught)
        center = d.body("paper_cup").xpos + [0, 0, h]
        radius = CUP.radius_at(h) * 0.985
        add(mj.mjtGeom.mjGEOM_CYLINDER, center, [radius, 0.00027, 0], SURFACE)
        if detail:
            ring = center + radius * RING
            for i, (a, b) in enumerate(itertools.pairwise(ring)):
                color = GLINT if i % 16 in (2, 3, 4) else EDGE
                g = add(mj.mjtGeom.mjGEOM_CAPSULE, a, [0.00032, 0.0001, 0], color)
                if g is None:
                    break
                mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.00032, a, b)
    for pos, ml in drops:
        if ml > 0:
            add(
                mj.mjtGeom.mjGEOM_SPHERE,
                pos,
                [min(0.005, (ml * 1e-6 * 0.2387) ** (1 / 3)), 0, 0],
                DROPLET,
            )
