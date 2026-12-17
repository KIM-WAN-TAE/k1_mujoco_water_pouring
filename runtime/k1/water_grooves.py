"""Non-convex grip profile from the Montbest cap OBJ, in cap-local coordinates."""

import xml.etree.ElementTree as ET
import numpy as np

COUNT = 80


def profile(path):
    vertices = np.array(
        [line.split()[1:4] for line in path.read_text().splitlines() if line.startswith("v ")], float
    )
    rings = {}
    for z in (0, 0.0004, 0.0014, 0.0022, 0.0099, 0.01085, 0.0115, 0.012, 0.0124):
        xy = vertices[vertices[:, 2] == z, :2]
        r = np.linalg.norm(xy, axis=1)
        xy = xy[r > r.max() - 0.0004]
        phi = np.arctan2(xy[:, 1], xy[:, 0])
        order = np.argsort(np.rint(phi * COUNT / np.pi).astype(int) % (2 * COUNT))
        assert len(xy) == 2 * COUNT
        rings[z] = np.c_[xy[order], np.full(len(order), z)]
    for z in (0.0022, 0.0099):
        r = np.linalg.norm(rings[z][:, :2], axis=1)
        np.testing.assert_allclose(r.reshape(-1, 2), np.tile([0.01549, 0.0152], (COUNT, 1)), atol=1e-8)
    return rings


def add_grip(assets, cap, lid, path, margin):
    rings = profile(path)

    def mesh(name, vertices):
        ET.SubElement(
            assets, "mesh", name=name, vertex=" ".join(f"{x:.10g}" for x in np.vstack(vertices).flat)
        )

    # Each rib has two flanks meeting at the crest and ending at the valley
    # vertices. The rib also tapers into the upper and lower bevels.
    mesh(
        "grip_rib",
        [rings[0.0014][[0]], rings[0.0022][[-1, 0, 1]], rings[0.0099][[-1, 0, 1]], rings[0.01085][[0]]],
    )
    mesh("grip_core", [rings[z] for z in (0, 0.0004, 0.0014)] + [rings[0.0099][1::2]])
    mesh("grip_bevel", [rings[0.0099][1::2]] + [rings[z] for z in (0.01085, 0.0115, 0.012, 0.0124)])
    lid.attrib.update(mesh="grip_core", margin=str(margin), mass="0")

    def add(name, mesh, angle):
        geom = ET.SubElement(cap, "geom", lid.attrib.copy())
        geom.attrib.update(name=name, mesh=mesh, quat=f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}")

    add("lid_bevel", "grip_bevel", 0)
    for k in range(COUNT):
        add(f"lid_rib_{k:02d}", "grip_rib", 2 * np.pi * k / COUNT)
