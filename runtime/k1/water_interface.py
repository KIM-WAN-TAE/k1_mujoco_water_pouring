"""Passive PET neck / HDPE cap contact. Dimensions of the inner lip are provisional."""

import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

# The PET mesh ends 7.6 mm above the nominal lower cap face.
MOUTH_Z = 0.1482
BASE_Z = 0.1406
RADIUS = 0.0126
PAD = 0.0005
COUNT = 6
STATIC = 0.32
KINETIC = 0.19
TRANSITION = 0.0018


def add_interface(world, *, squeeze_um=20, face_um=25, plastic_mu=STATIC):
    bottle = world.find("body[@name='water_bottle']")
    cap = world.find("body[@name='bottle_cap']")

    def geom(body, name, kind, pos, size, bit, mask, imp):
        ET.SubElement(
            body,
            "geom",
            name=name,
            type=kind,
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            mass="0",
            group="3",
            rgba="0 0 0 0",
            contype=str(bit),
            conaffinity=str(mask),
            friction=f"{plastic_mu} 0 0",
            condim="3",
            solref=".002 1",
            solimp=f"{imp} {imp} .00015",
        )

    geom(
        bottle, "pet_finish", "cylinder", [0, 0, MOUTH_Z - 0.0025], [RADIUS, 0.0025], 8192, 16384, 0.93
    )
    for j, a in enumerate(np.arange(COUNT) * 2 * np.pi / COUNT):
        x, y = np.cos(a), np.sin(a)
        r = RADIUS + PAD - squeeze_um * 1e-6
        geom(cap, f"hdpe_lip_{j}", "sphere", [x * r, y * r, 0.00613], [PAD], 16384, 8192, 0.93)
        geom(
            cap,
            f"hdpe_seat_{j}",
            "sphere",
            [x * 0.01175, y * 0.01175, MOUTH_Z - BASE_Z + PAD - face_um * 1e-6],
            [PAD],
            16384,
            8192,
            0.93,
        )


class Interface:
    """Observe contact after each solve. Change only friction for the next solve."""

    def __init__(self, m):
        self.m = m
        self.pet = m.geom("pet_finish").id
        self.gids = np.array(
            [m.geom(f"hdpe_{kind}_{j}").id for kind in ["lip", "seat"] for j in range(COUNT)]
        )
        self.indices = {g: i for i, g in enumerate(self.gids)}
        self.speed = np.zeros(len(self.gids))
        self.mu0 = float(m.geom_friction[self.pet, 0])
        self.flanks = Flanks(m, self.mu0)
        self.mu = self.mu0
        self.forces = np.zeros(2)
        self.work = 0.0
        self.f = np.zeros(6)
        self.normal = np.zeros(2 * COUNT)
        self.active = 0
        self.torque = self.slip = 0.0
        self.loads = 0
        self.duration = 0
        self.bottle = m.body("water_bottle").id

    def sense(self, d):
        m = self.m
        self.normal.fill(0)
        self.torque = self.slip = 0.0
        speed_sum = force = 0.0
        axis = d.xmat[self.bottle].reshape(3, 3)[:, 2]
        center = d.xpos[self.bottle]
        self.speed *= 0.80
        for j in np.flatnonzero((d.contact.geom == self.pet).any(axis=1)):
            c = d.contact[j]
            if c.efc_address < 0:
                continue
            second = c.geom1 == self.pet
            ix = self.indices[c.geom2 if second else c.geom1]
            mj.mj_contactForce(m, d, int(j), self.f)
            fn = self.f[0]
            if fn <= 0:
                continue
            vel = d.efc_vel[c.efc_address + 1 : c.efc_address + 3]
            slip = np.hypot(vel[0], vel[1])
            self.normal[ix] += fn
            self.speed[ix] += 0.2 * slip
            speed_sum += slip * fn
            force += fn
            x, y, z = c.pos - center
            a, b, h = axis
            arm = np.array([b * z - h * y, h * x - a * z, a * y - b * x])
            self.torque += (1 if second else -1) * ((c.frame.reshape(3, 3)[1:] @ arm) @ self.f[1:3])
            self.work -= float(self.f[1:3] @ vel) * m.opt.timestep
        self.forces[:] = [self.normal[:COUNT].sum(), self.normal[COUNT:].sum()]
        self.active = int((self.normal[:COUNT] > 0.002).sum())
        self.slip = speed_sum / force if force else 0.0
        self.duration = self.duration + 1 if self.active >= 3 and self.forces[0] > 0.03 else 0
        self.loads = self.loads + 1 if self.forces[1] > 0.03 else 0
        # Per-sector speed-dependent friction, using the previous solve's
        # contact-plane velocities. Both members share the same static limit.
        mus = self.mu0 * (
            KINETIC / STATIC + (1 - KINETIC / STATIC) * np.exp(-((self.speed / TRANSITION) ** 2))
        )
        m.geom_friction[self.gids, 0] = mus
        self.mu = float(mus[:COUNT].mean())
        self.flanks.sense(d)


class Flanks:
    """Read 3D elliptic-cone forces on the helical flanks, separate from the rim."""

    def __init__(self, m, mu0):
        self.m = m
        self.mu0 = mu0
        self.ids = np.array(
            [i for i in range(m.ngeom) if m.geom(i).name.startswith("hdpe_thread_")], dtype=int
        )
        self.index = np.full(m.ngeom, -1)
        self.index[self.ids] = np.arange(len(self.ids))
        self.speed = np.zeros(len(self.ids))
        self.normal = np.zeros(len(self.ids))
        self.bottle = m.body("water_bottle").id
        self.work = self.load = self.torque = self.axial = self.slip = self.depth = 0.0
        self.loaded = 0

    def sense(self, d):
        c = d.contact
        ids = self.index[c.geom]
        keep = (ids.max(axis=1) >= 0) & (c.efc_address >= 0)
        self.normal.fill(0)
        self.speed *= 0.8
        self.load = self.torque = self.axial = self.slip = self.depth = 0.0
        if keep.any():
            ix = ids[keep].max(axis=1)
            # MuJoCo reports constraint force on geom2. Elliptic condim=3.
            sign = np.where(ids[keep, 1] >= 0, 1.0, -1.0)
            addr = c.efc_address[keep]
            tang = addr[:, None] + [1, 2]
            fn = d.efc_force[addr]
            ft = d.efc_force[tang]
            vel = d.efc_vel[tang]
            speed = np.hypot(vel[:, 0], vel[:, 1])
            self.normal[:] = np.bincount(ix, weights=fn, minlength=len(self.ids))
            speed_load = np.bincount(ix, weights=fn * speed, minlength=len(self.ids))
            self.speed += 0.2 * speed_load / np.maximum(1e-12, self.normal)
            self.load = float(fn.sum())
            self.slip = float(speed_load.sum() / max(self.load, 1e-12))
            self.work -= float((ft * vel).sum()) * self.m.opt.timestep
            self.depth = float(max(0.0, -c.dist[keep].min()))
            basis = c.frame[keep].reshape(-1, 3, 3)
            axis = d.xmat[self.bottle].reshape(3, 3)[:, 2]
            arm = c.pos[keep] - d.xpos[self.bottle]
            friction = np.einsum("ij,ijk->ik", ft, basis[:, 1:])
            self.torque = float(sign @ (np.cross(arm, friction) @ axis))
            self.axial = float(sign @ ((basis[:, 0] * fn[:, None] + friction) @ axis))
        self.loaded = self.loaded + 1 if self.load > 0.02 else 0
        self.m.geom_friction[self.ids, 0] = self.mu0 * (
            KINETIC / STATIC + (1 - KINETIC / STATIC) * np.exp(-((self.speed / TRANSITION) ** 2))
        )
