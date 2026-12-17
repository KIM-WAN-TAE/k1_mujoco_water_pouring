"""Draw a continuous clear jet on the cup-local rendering mesh, without altering dynamics."""

import numpy as np
from water_scene import CUP
from water_surface import height


def mesh(d, ml, drops, clock, emitting):
    cup = d.body("paper_cup")
    R = cup.xmat.reshape(3, 3)
    pos = cup.xpos
    verts = []
    faces = []

    def join(rings, reverse=False):
        start = sum(len(v) for v in verts)
        L, n, _ = rings.shape
        x, y = np.indices((L - 1, n))
        a = start + x * n + y
        b = start + x * n + (y + 1) % n
        ij = np.concatenate(
            [np.stack([a, b, a + n], -1), np.stack([b, b + n, a + n], -1)]
        ).reshape(-1, 3)
        faces.append(ij[:, ::-1] if reverse else ij)
        verts.append(rings.reshape(-1, 3))

    z = float(height(ml))
    if ml > 0.03:
        phi = np.arange(64) * np.pi / 32
        rad = CUP.radius_at(z) * 0.995
        r = np.linspace(0.00001, 1, 14)[:, None]
        x = r * rad * np.cos(phi)
        y = r * rad * np.sin(phi)
        ripple = 0.00042 * np.cos(r * 10 - clock * 17) * (1 - r) ** 0.5 if drops else 0
        rise = z + np.zeros_like(x) + 0.00045 * r**15 + ripple
        join(np.stack((x, y, rise), -1), True)
    if drops:
        lip = (d.site("bottle_mouth").xpos - pos) @ R
        pts = [(np.asarray(p) - pos) @ R for p, v, a in reversed(drops)]
        rates = [max(0.0, a) for p, v, a in reversed(drops)]
        if emitting:
            pts.insert(0, lip)
            rates.insert(0, rates[0])
        if len(pts) > 1:
            path = np.asarray(pts)
            if path[-1, 2] < CUP.height + 0.018 and ml > 0.03:
                aim = path[-1].copy()
                aim[2] = z - 0.0005
                aim[:2] = (
                    np.clip(np.linalg.norm(aim[:2]), 0, 0.96 * CUP.radius_at(z))
                    * aim[:2]
                    / max(1e-10, np.linalg.norm(aim[:2]))
                )
                path = np.vstack([path, aim])
                rates.append(rates[-1])
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
            u = np.linspace(0, s[-1], 38)
            p = np.stack([np.interp(u, s, v) for v in path.T], axis=1)
            p[1:-1] = 0.25 * (p[2:] + 2 * p[1:-1] + p[:-2])
            v = np.gradient(p, axis=0)
            v /= np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
            normal = np.cross(v, [1, 0, 0])
            normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-8)
            bi = np.cross(v, normal)
            speed = np.sqrt(0.31**2 + 19.62 * np.maximum(0, lip[2] - p[:, 2]))
            flux = np.interp(u, s, rates) * 1e-4
            radius = np.clip(np.sqrt(flux / (np.pi * speed)), 0.00025, 0.008)
            if not emitting:
                radius[:3] *= [0.08, 0.52, 0.86]
            phi = np.arange(20) * np.pi / 10
            cross = (
                normal[:, None, :] * np.cos(phi)[None, :, None]
                + bi[:, None, :] * np.sin(phi)[None, :, None]
            )
            join(p[:, None, :] + cross * radius[:, None, None])
    if not verts:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    return np.vstack(verts), np.vstack(faces)
