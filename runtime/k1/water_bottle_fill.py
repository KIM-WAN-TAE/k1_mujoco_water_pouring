"""Gravity-level free surface for the measured remaining volume. Rendering only."""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from water_scene import PROPS


@lru_cache(None)
def cavity(n=64):
    """Closed mesh of the OpenFOAM cavity in the bottle's own coordinates."""
    profile = np.array(PROPS["cavity_profile_z_halfside_exponent"])
    theta = np.arange(n) * (2 * np.pi / n)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    levels = []
    for z, r, p in profile:
        xy = r * unit / np.linalg.norm(unit, ord=p, axis=1)[:, None]
        levels.append(np.column_stack((xy, np.full(n, z))))
    v = np.vstack(levels)
    a = np.arange(len(v) - n)
    b = a + 1 - n * (a % n == n - 1)
    i = np.arange(1, n - 1)
    base = np.column_stack((np.zeros_like(i), i + 1, i))
    f = np.vstack(
        (
            np.column_stack((a, b, b + n)),
            np.column_stack((a, b + n, a + n)),
            base,
            base[:, ::-1] + len(v) - n,
        )
    )
    return v, f


def add_buffers(directory, assets, bottle):
    """Only the render model receives these zero-mass, non-contact buffers."""
    import xml.etree.ElementTree as ET

    v, f = cavity(128)
    for name, rgba in [
        ("volume", ".51 .72 .81 .16"),
        ("level", ".72 .87 .94 .29"),
        ("meniscus", ".18 .37 .45 .64"),
        ("glint", ".94 .99 1 .80"),
    ]:
        name = "reservoir_" + name
        file = directory / (name + ".obj")
        with file.open("w") as out:
            np.savetxt(out, v, fmt="v %.10g %.10g %.10g")
            np.savetxt(out, f + 1, fmt="f %d %d %d")
        ET.SubElement(assets, "mesh", name=name, file=str(file), inertia="shell")
        ET.SubElement(
            bottle,
            "geom",
            name=name,
            mesh=name,
            type="mesh",
            mass="0",
            contype="0",
            conaffinity="0",
            group="2",
            rgba=rgba,
        )


