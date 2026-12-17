from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""HX4-D12 fingertip touch sensors for the K1 MuJoCo models."""

from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


URDF = K1 / "k1_7dof_hx4_sapiens.urdf"
MJCF = URDF.with_name(URDF.stem + "_tactile.xml")
HANDS = ("left", "right")
FINGERS = (1, 2, 3, 4)
# Local pad half-extents in metres, fitted to the curved fingertip STL.
HALF_SIZE = (0.0098, 0.0144, 0.0043)
FULL_SCALE_N = 10.0  # Simulation parameter per cell, not a hardware calibration.


def _name(side, finger):
    return f"hx4_{side}_tip{finger}"


def _vec(values):
    return " ".join(f"{v:.12g}" for v in values)


def add_tactile_sensors(robot):
    """Attach invisible sites to the distal collision bodies, preserving dynamics."""
    sensors = robot.find("sensor")
    if sensors is None:
        sensors = ET.SubElement(robot, "sensor")
    c = np.sqrt(0.75)
    for side, sign in (("left", -1), ("right", 1)):
        for finger in FINGERS:
            name = _name(side, finger)
            body = robot.find(f".//body[@name='finger_{side[0]}_link{3 * finger}']")
            tip = body.find(f"body[@name='finger_end_{side[0]}_link{finger}']")
            origin = np.fromstring(tip.get("pos"), sep=" ")
            # Local +Y points distally along the pad, +Z out of the gripping face.
            # The thumb mesh uses a different longitudinal axis from fingers 2–4.
            if finger == 1:
                across, distal = (sign, 0, 0), (0, sign * c, -0.5)
            else:
                across, distal = (0, 1, 0), (-0.5, 0, c)
            center = origin + 0.004 * np.cross(across, distal)
            ET.SubElement(body, "site", name=name, type="box", pos=_vec(center),
                          xyaxes=_vec((*across, *distal)), size=_vec(HALF_SIZE),
                          rgba="0 0 0 0", group="4")
            ET.SubElement(sensors, "touch", name=name, site=name)


class HX4Tactile:
    """Read [left/right, finger 1..4] in N, with optional spatial binning."""

    def __init__(self, model):
        self.model = model
        self.pads = {}
        self.address = np.empty((2, 4), dtype=int)
        for hand, side in enumerate(HANDS):
            for digit, finger in enumerate(FINGERS):
                sensor = model.sensor(_name(side, finger))
                site = int(sensor.objid[0])
                self.address[hand, digit] = sensor.adr[0]
                self.pads[model.site_bodyid[site]] = (hand, digit, site)

    def forces(self, data):
        """Normal force per pad from the last MuJoCo force calculation."""
        return data.sensordata[self.address]

    def grid(self, data):
        """Bin each contact once, so adjacent cells cannot both count its force."""
        m = self.model
        values = np.zeros((2, 4, 3, 3))
        wrench = np.empty(6)
        for i, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            for k, geom in enumerate(contact.geom):
                if geom < 0:  # A flex element (e.g. the towel) has no rigid geom.
                    continue
                pad = self.pads.get(m.geom_bodyid[geom])
                if pad is None:
                    continue
                hand, digit, site = pad
                pos, mat, size = data.site_xpos[site], data.site_xmat[site], m.site_size[site]
                # Same outward ray as MuJoCo touch, including penetrating contacts.
                ray = contact.frame[:3] if k == 0 else -contact.frame[:3]
                hit = mj.mju_rayGeom(pos, mat, size, contact.pos, ray, mj.mjtGeom.mjGEOM_BOX)
                if hit < 0:
                    continue
                rotation = mat.reshape(3, 3)
                local = (contact.pos - pos) @ rotation
                if np.any(np.abs(local) > size):
                    local += hit * (ray @ rotation)
                col, row = np.clip((local[:2] / size[:2] + 1) * 1.5, 0, 2).astype(int)
                mj.mj_contactForce(m, data, i, wrench)
                values[hand, digit, 2 - row, col] += max(0.0, wrench[0])
        return values


def pressure_u8(grid_n, full_scale_n=FULL_SCALE_N):
    """Map simulated normal loads to 8-bit readings with a configurable scale."""
    if not np.isfinite(full_scale_n) or full_scale_n <= 0:
        raise ValueError("full_scale_n must be finite and positive")
    return np.rint(np.clip(np.asarray(grid_n) / full_scale_n, 0, 1) * 255).astype(np.uint8)


