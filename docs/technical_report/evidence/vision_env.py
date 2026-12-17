"""100 Hz joint-command interface shared by the demo verifier and online rollouts."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np

from water_contact import HEAD, Trial, build, update_cap_release
from water_surface import height
from water_task import CUP, MAX_SPILL, TABLE, TARGET, TURN, WATER, Cycle

W, H = 320, 180
DT = 0.01


class HeadCamera:
    def __init__(self, m, *, width=W, height=H):
        self.m = m
        self.clear_water = False  # Historical policies retain their original RGB distribution.
        self.view = mj.MjData(m)  # Rendering must never advance the control solver.
        self.renderer = mj.Renderer(m, height, width)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[1] = 0
        self.opt.geomgroup[3:] = 0
        f = height / (2 * np.tan(np.deg2rad(m.cam(HEAD).fovy[0]) / 2))
        self.K = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]])

    def capture(self, qpos, caught=0.0, drops=(), visibility=False):
        d, r = self.view, self.renderer
        d.qpos[:] = qpos
        mj.mj_fwdPosition(self.m, d)
        r.update_scene(d, camera=HEAD, scene_option=self.opt)
        scene = r.scene

        # Render the same reduced-order fluid as in the task reward.
        def water(kind, pos, size):
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                g,
                kind,
                np.array(size),
                np.asarray(pos),
                np.eye(3).ravel(),
                np.array([0.55, 0.81, 0.95, 0.58], dtype=np.float32),
            )
            scene.ngeom += 1

        if self.clear_water:
            from vision_clear_water import render_water

            render_water(scene, d, caught, ((p, ml) for p, _, ml in drops))
        elif caught > 0.05:
            h = height(caught)
            water(
                mj.mjtGeom.mjGEOM_CYLINDER,
                d.body("paper_cup").xpos + [0, 0, h],
                [CUP.radius_at(h) * 0.98, 0.0007, 0.0],
            )
        for p, _, ml in (() if self.clear_water else drops):
            if ml > 0:
                water(
                    mj.mjtGeom.mjGEOM_SPHERE,
                    p,
                    [min(0.005, (ml * 1e-6 * 0.2387) ** (1 / 3)), 0.0, 0.0],
                )
        rgb = r.render()
        self.pose = np.r_[d.cam(HEAD).xpos, d.cam(HEAD).xmat]
        if visibility:
            r.enable_segmentation_rendering()
            try:
                seg = r.render()
                self.visible = {}
                for name in ["water_bottle", "paper_cup", "bottle_cap"]:
                    ids = np.where(self.m.geom_bodyid == self.m.body(name).id)[0]
                    self.visible[name] = int(
                        np.sum(
                            np.isin(seg[:, :, 0], ids)
                            & (seg[:, :, 1] == mj.mjtObj.mjOBJ_GEOM)
                        )
                    )
            finally:
                r.disable_segmentation_rendering()
        return rgb

    def close(self):
        self.renderer.close()


def features(rgb, joints):
    """Causal, deterministic 16x9 RGB area pooling for the single policy MLP."""
    small = rgb.reshape(9, H // 9, 16, W // 16, 3).mean(axis=(1, 3), dtype=np.float32)
    return np.concatenate((joints, small.ravel() / 255.0)).astype(np.float32)


class JointEnv:
    fluid = Cycle.fluid
    bottle = "water_bottle"

    def __init__(self, model=None, camera=False):
        self.model = m = build(physical={}) if model is None else model
        self.camera = HeadCamera(m) if camera else None
        self.screw = m.equality("thread_engagement").id
        self.axes = np.array(
            [
                i
                for i in range(m.nu)
                if m.actuator(i).name not in ("waist_yaw_joint", "neck_pitch")
            ]
        )
        assert len(self.axes) == 38 and np.isclose(m.opt.timestep * 20, DT)
        self.jids = m.actuator_trnid[self.axes, 0]
        self.joint_names = [m.joint(i).name for i in self.jids]
        self.qidx, self.vidx = m.jnt_qposadr[self.jids], m.jnt_dofadr[self.jids]
        self.limits = m.jnt_range[self.jids].copy()
        self.friction = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom(i).name.startswith(
                    ("hdpe_lip_", "hdpe_seat_", "hdpe_thread_")
                )
            ]
        )
        self.fingers = np.isin(m.geom_contype & 12, [4, 8])
        self.objects = np.isin(
            m.geom_bodyid, [m.body(n).id for n in ("water_bottle", "bottle_cap")]
        )

    def reset(self, seed, placement, horizon=3750):
        self.model.geom_friction[self.friction, 0] = 0.32
        self.trial = e = Trial(self.model, seed, placement)
        self.data = e.data
        self.cup_start = e.cup_start.copy()
        self.horizon = horizon
        self.ticks = self.align = self.stable = 0
        self.release_step = self.seat = self.closed = None
        self.separated = False
        self.drops = []
        self.water, self.caught, self.spilled = WATER, 0.0, 0.0
        self.flow_time = self.tail_time = 0.0
        self.peak_cup_motion = 0.0
        self.done = False
        return self.observe()

    def observe(self):
        d = self.data
        joints = np.r_[d.qpos[self.qidx], d.qvel[self.vidx]]
        if self.camera:
            rgb = self.camera.capture(d.qpos, self.caught, self.drops)
            return features(rgb, joints)
        return joints

    def free_hands(self):
        pairs = self.data.contact.geom
        return not np.any(
            self.fingers[pairs[:, 0]] & self.objects[pairs[:, 1]]
            | self.fingers[pairs[:, 1]] & self.objects[pairs[:, 0]]
        )

    def step(self, action):
        """Apply absolute joint targets in radians. Seat on measured contact only."""
        if self.done:
            raise RuntimeError("reset required")
        e, d = self.trial, self.data
        action = np.asarray(action)
        if action.shape != (38,) or not np.isfinite(action).all():
            raise ValueError("Expected 38 finite joint commands")
        if self.release_step and self.seat is None:
            self.separated |= bool(
                np.linalg.norm(
                    d.body("bottle_cap").xpos - d.body("thread_carrier").xpos
                )
                > 0.02
            )
            self.align = self.align + 1 if self.separated and e.can_seat() else 0
            if self.align >= 3:
                d.eq_active[self.screw] = True
                self.seat = self.ticks
        e.robot.target[self.qidx] = np.clip(action, *self.limits.T)
        prior_yaw = float(d.joint("cap_yaw").qpos[0])
        old_caught, old_spill = self.caught, self.spilled
        for sub in range(20):
            e.step()
            if not self.release_step and update_cap_release(self.model, d):
                self.release_step = self.ticks * 20 + sub + 1
        self.ticks += 1
        self.fluid(DT)
        yaw = float(d.joint("cap_yaw").qpos[0])
        if (
            self.seat is not None
            and self.closed is None
            and abs(yaw) < 0.016
            and (e.interface.loads >= 10 and e.interface.flanks.loaded >= 10)
        ):
            self.closed = self.ticks
        cup = d.body("paper_cup")
        self.peak_cup_motion = max(
            self.peak_cup_motion, float(np.linalg.norm(cup.xpos - self.cup_start))
        )
        b = d.body(self.bottle)
        upright = b.xmat[8] > 0.9998 and abs(b.xpos[2] - TABLE) < 0.002
        ok = (
            self.closed is not None
            and abs(yaw) < 0.055
            and self.caught >= TARGET
            and self.spilled <= MAX_SPILL
            and self.peak_cup_motion <= 0.003
            and upright
            and self.free_hands()
        )
        self.stable = self.stable + 1 if ok else 0
        success = self.stable >= 50
        self.done = self.ticks >= self.horizon or (
            success and self.ticks >= self.closed + 340
        )
        reward = (
            (yaw - prior_yaw) * (-1 if self.seat is not None else 1) / TURN
            + (self.caught - old_caught - 2 * (self.spilled - old_spill)) / TARGET
            + float(self.seat == self.ticks - 1)
            + float(self.closed == self.ticks)
            + 3.0 * float(success)
        )
        return (
            self.observe(),
            reward,
            self.done,
            {
                "success": success,
                "caught_ml": self.caught,
                "spilled_ml": self.spilled,
                "max_cup_motion_m": self.peak_cup_motion,
                "release_step": self.release_step,
                "seat": self.seat,
                "closed": self.closed,
            },
        )

    def close(self):
        if self.camera:
            self.camera.close()
