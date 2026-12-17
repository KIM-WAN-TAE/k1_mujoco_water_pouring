"""Attach the comparison's reconstructed OpenFOAM surfaces to the active K1 pour."""

from functools import lru_cache

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from water_scene import CUP, HEAD, PAPER, REFERENCE


@lru_cache(maxsize=48)
def surface(label, index):
    with np.load(PAPER / "contact" / f"{label}_{index:02d}.npz") as data:
        return data["v"], data["f"]


def frame_id(env):
    if not env.flow_time:
        return "ref", 0
    if env.tail_time:
        return "ref", min(28, 17 + max(1, round(env.tail_time * 25)))
    offset = env.data.site("bottle_mouth").xpos - env.cup_start
    dist = np.linalg.norm(offset[:2])
    tag = "side" if dist > 0.0388 and env.flow_time <= 0.56 else "ref"
    last = len(REFERENCE[tag]["frames"]) - 1 if tag == "side" else 17
    index = max(1, round(env.flow_time * 25))
    if index > last:
        # Continue the resolved steady section without restarting the dry phase.
        index = last - abs((index - last + 4) % 8 - 4)
    return tag, index


def height(ml):
    slope = (CUP.rim_radius - CUP.floor_radius) / (CUP.height - CUP.floor_height)
    r = np.cbrt(CUP.floor_radius**3 + 3 * slope * ml * 1e-6 / np.pi)
    return CUP.floor_height + (r - CUP.floor_radius) / slope


def geometry(env):
    """Cup-local SI vertices. The pool follows the captured volume, the jet follows the lip."""
    tag, index = frame_id(env)
    raw, faces = surface(tag, index)
    if not len(raw):
        return raw, faces
    record = REFERENCE[tag]["frames"][index]
    ref = np.asarray(REFERENCE[tag]["mouth_m"])
    lip = env.data.site("bottle_mouth").xpos - env.cup_start
    v = raw.astype(float)
    z = raw[:, 2].astype(float)
    floor = CUP.floor_height
    depth = height(record["pool_ml"]) - floor
    # Cup counters include parcels which have crossed the rim but have not settled.
    target = height(max(0.0, env.caught - (record["cup_ml"] - record["pool_ml"]))) - floor
    if depth > 1e-6:
        rise = target - depth
        moved = rise * np.clip((z - floor) / depth, 0, 1)
        v[:, :2] *= (CUP.radius_at(z + moved) / CUP.radius_at(z))[:, None]
        v[:, 2] += moved
    if record["jet_sections"] and not env.tail_time:
        # Preserve the measured throat section and do not move the pool with the bottle.
        weight = np.clip((z - floor - depth - 0.006) / (ref[2] - floor - depth - 0.015), 0, 1)
        v += weight[:, None] * (lip - ref - [0, 0, target - depth])
    if env.tail_time > 0.44:
        # Dampen motion beyond the last solver output.
        v[:, 2] = np.minimum(
            v[:, 2], floor + target + (v[:, 2] - floor - target) * np.exp(-12 * (env.tail_time - 0.44))
        )
    return v, faces


class HeadView:
    def __init__(self, env, width=960, height=540):
        m = env.model
        if m.ncam != 1 or m.cam(0).name != HEAD:
            raise ValueError("Expected only the K1 head camera")
        self.renderer = mj.Renderer(m, height, width)
        self.option = mj.MjvOption()
        self.option.geomgroup[1] = 0
        self.option.geomgroup[3:] = 0
        i = m.mesh("surface_buffer").id
        self.mesh = i
        self.surface_id = m.geom("water_surface").id
        self.rotation = Rotation.from_quat(m.mesh_quat[i][[1, 2, 3, 0]]).as_matrix()
        self.center = m.mesh_pos[i]
        self.va = slice(m.mesh_vertadr[i], m.mesh_vertadr[i] + m.mesh_vertnum[i])
        self.na = slice(m.mesh_normaladr[i], m.mesh_normaladr[i] + m.mesh_normalnum[i])
        self.fa = slice(m.mesh_faceadr[i], m.mesh_faceadr[i] + m.mesh_facenum[i])

    def upload_surface(self, env, surface_mesh=None):
        m = env.model
        v, f = geometry(env) if surface_mesh is None else surface_mesh
        if len(f):
            m.geom_rgba[self.surface_id] = (
                [0.69, 0.85, 0.90, 0.54] if surface_mesh is None else [0.77, 0.83, 0.88, 0.31]
            )
            local = (v - self.center) @ self.rotation
            normal = np.zeros_like(local)
            a, b, c = local[f].transpose(1, 0, 2)
            face_normal = np.cross(b - a, c - a)
            for corner in f.T:
                np.add.at(normal, corner, face_normal)
            normal /= np.maximum(1.0e-12, np.linalg.norm(normal, axis=1)[:, None])
            m.mesh_vert[self.va][: len(v)] = local
            m.mesh_normal[self.na][: len(v)] = normal
            for buf in (m.mesh_face, m.mesh_facenormal):
                buf[self.fa][: len(f)] = f
                buf[self.fa][len(f) :] = 0
            self.renderer._gl_context.make_current()
            mj.mjr_uploadMesh(m, self.renderer._mjr_context, self.mesh)
        else:
            m.geom_rgba[self.surface_id, 3] = 0.0

    def rgb(self, env, surface_mesh=None):
        self.upload_surface(env, surface_mesh)
        return self.render_camera(env, HEAD)

    def render_camera(self, env, camera):
        self.renderer.update_scene(env.data, camera=camera, scene_option=self.option)
        for g in self.renderer.scene.geoms[: self.renderer.scene.ngeom]:
            if g.objtype == mj.mjtObj.mjOBJ_GEOM and g.objid == self.surface_id:
                g.specular = 0.98
                g.shininess = 0.62
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()
