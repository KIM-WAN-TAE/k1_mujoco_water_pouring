"""Single-start approximation of the photographed female thread, matched to the asset's PET lead."""

import xml.etree.ElementTree as ET
import numpy as np

PITCH = 0.003
BASE = 0.1406
LEAD = PITCH / (2 * np.pi)
END = (0.14615 - 0.146) / LEAD
START = END - 0.44 * 2 * np.pi + 0.04
STEP = 2 * np.pi / 64
# Millimetres, radius and half thickness. The two working flanks have equal slope.
MALE = [(12.64, 0.565), (13.48, 0.145)]
FEMALE = [(13.12, 0.224), (13.87, 0.599)]
CENTER_DISTANCE = 0.000549
N_PET = 58
N_CAP = 46


def section(angle, female, preload_um):
    z = 0.146 + LEAD * angle
    if female:
        z -= BASE + CENTER_DISTANCE - preload_um * 1e-6
    (r, h), (s, k) = FEMALE if female else MALE
    return np.array(
        [
            [a * 0.001 * np.cos(angle), a * 0.001 * np.sin(angle), z + b * 0.001]
            for a, b in [(r, -h), (s, -k), (s, k), (r, h)]
        ]
    )


def add_threads(assets, bottle, cap, mu, preload_um=6, imp=0.30):
    for female, body, count in ((False, bottle, N_PET), (True, cap, N_CAP)):
        start = START if female else END - count * STEP
        prefix = "hdpe_thread" if female else "pet_thread"
        vertices = np.vstack([section(a, female, preload_um) for a in [start, start + STEP]])
        ET.SubElement(assets, "mesh", name=prefix, vertex=" ".join(f"{x:.13g}" for x in vertices.flat))
        for i in range(count):
            angle = i * STEP
            ET.SubElement(
                body,
                "geom",
                name=f"{prefix}_{i:02}",
                type="mesh",
                mesh=prefix,
                quat=f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}",
                pos=f"0 0 {angle * LEAD}",
                contype="32768" if female else "65536",
                conaffinity="65536" if female else "32768",
                group="3",
                mass="0",
                rgba="0 0 0 0",
                condim="3",
                friction=f"{mu} 0 0",
                solref=".002 1",
                solimp=f"{imp} {imp} .0001",
            )


