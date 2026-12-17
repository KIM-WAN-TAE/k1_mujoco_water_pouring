"""One complete two-hand bottle cycle in MuJoCo. Actions run at 12.5 Hz."""

from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from water_scene import (
    PITCH_DOWN,
    REFERENCE,
    build,
    CAP,
    CENTER,
    CUP,
    MOUTH,
    TABLE,
    TABLE_NAME,
    TURN,
    update_cap_release,
)
from environment import PourEnv, ParallelPour, HORIZON, frame, GRAVITY
from demonstrations import lerp
from test_ikea_peanut_mix import MIRROR, PINCH

_reference = REFERENCE["ref"]
_feed = [r for r in _reference["frames"] if r["time_s"] <= _reference["stop_s"]]
FLOW_TIME = np.array([r["time_s"] for r in _feed[1:]]) - 0.02
FLOW_RATE = -np.diff([r["bottle_ml"] for r in _feed]) / 0.04
STEADY = FLOW_RATE[-6:].mean()
DT = 0.08
WATER = 280.0
TARGET, MAX_SPILL = 75.0, 8.0
ORIGIN = np.array([0.27, CENTER, 0.94])
SCALE = np.array([0.18, 0.32, 0.25])
OPEN = np.array([-0.42, 0.74, -0.43, -0.015, 0.63, 0.39, 0.0, 0.54, 0.51, 0.0, 0.54, 0.51])
LEFT = np.array([0.005, -0.009, 0.088])
RIGHT = np.array([0.0, 0.002, CAP + 0.008])
CAPACITY = (
    np.pi
    * (CUP.height - CUP.floor_height)
    * (CUP.floor_radius**2 + CUP.floor_radius * CUP.rim_radius + CUP.rim_radius**2)
    * 1e6
)


def layout(seed):
    rng = np.random.default_rng(seed)
    bottle = np.array([0.253, CENTER - 0.015, TABLE + 0.001]) + rng.uniform(
        [-0.012, -0.012, 0], [0.012, 0.012, 0]
    )
    cup = np.array([0.253, CENTER - 0.15, TABLE]) + rng.uniform([-0.018, -0.018, 0], [0.018, 0.018, 0])
    return bottle, cup


def command(left, right, tilt, twist, grasp, pinch):
    return np.clip(
        np.r_[(left - ORIGIN) / SCALE, tilt / 2.1, grasp, (right - ORIGIN) / SCALE, twist / 2.1, pinch],
        -1,
        1,
    )


class Cycle(PourEnv):
    def __init__(self, model=None):
        super().__init__(build() if model is None else model)
        self.default_target[self.model.joint("neck_pitch").qposadr[0]] = PITCH_DOWN
        self.substeps = round(DT / self.model.opt.timestep)
        self.robot.rot["left"] = Rotation.from_euler("x", 0.24).as_matrix() @ self.robot.rot["left"]
        self.closed = OPEN + 0.32 * (PINCH - OPEN)
        self.robot.target[self.robot.hand["left"]] = self.closed
        self.robot.update_tip_offsets()
        self.screw = self.model.equality("thread_engagement").id
        self.yaw = self.model.joint("cap_yaw").dofadr[0]
        self.yaw_pos = self.model.joint("cap_yaw").qposadr[0]
        self.hull = self.model.geom("bottle_grip_hull").id
        self.table = self.model.geom(TABLE_NAME).id
        self.fingers = {
            i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith("finger_l_")
        }

    def reset(self, seed):
        self.seed = int(seed)
        self.bottle_start, self.cup_start = layout(seed)
        self.bottle, self.cap = self.names
        self.holds = {}
        self.opened = self.reseated = self.closed_lid = False
        self.turn_ref = None
        self.goal_angle = self.angle = self.peak = 0.0
        self.ticks = self.rest = 0
        self.done = False
        self.drops = []
        self.flow_time = self.tail_time = 0.0
        self.emitting = False
        self.water, self.caught, self.spilled = WATER, 0.0, 0.0
        self.grips = np.zeros(2)
        self.cleared = False
        self.cup_contact = False
        self.cup_ids = {
            i for i, b in enumerate(self.model.geom_bodyid) if b == self.model.body("paper_cup").id
        }
        self.seat_error = None
        self.max_lift = 0.0
        self.flow_steps = self.contact_steps = 0
        self.release_angle = self.release_lift = 0.0
        d = self.data
        mj.mj_resetData(self.model, d)
        self.robot.target[:] = self.default_target
        d.qpos[:] = self.default_target
        self.set_body(self.bottle, self.bottle_start)
        self.set_body(self.cap, self.bottle_start + [0, 0, CAP])
        d.mocap_pos[self.model.body("paper_cup").mocapid[0]] = self.cup_start
        self.control(expert(self), 32)
        d.qpos[self.robot.control] = self.robot.target[self.robot.control]
        mj.mj_forward(self.model, d)
        for _ in range(100):
            self.physics_step()
        mj.mj_forward(self.model, d)
        return self.observe()

    def control(self, action, iterations=7):
        self.robot.ik.qpos[:] = self.robot.target
        for side, cmd, axis in zip(("left", "right"), action.reshape(2, 5), ("x", "z")):
            rot = Rotation.from_euler(axis, cmd[3] * 2.1).as_matrix() @ self.robot.rot[side]
            self.solve(side, ORIGIN + SCALE * cmd[:3], rot, iterations)
            f = (cmd[4] + 1) / 2
            fingers = (
                OPEN + f * (self.closed - OPEN)
                if side == "left"
                else MIRROR * (OPEN + f * (PINCH - OPEN))
            )
            self.robot.target[self.robot.hand[side]] = fingers
        self.grips[:] = action[[4, 9]]

    def touching(self, ids):
        for c in self.data.contact:
            a, b = c.geom
            if c.efc_address >= 0 and ((a == self.hull and b in ids) or (b == self.hull and a in ids)):
                return True
        return False

    def grasp(self):
        d = self.data
        _, rot = frame(d, self.bottle)
        lid, orientation = frame(d, self.cap)
        if self.bottle not in self.holds and self.grips[0] > 0.20 and self.touching(self.fingers):
            self.attach(self.bottle, "left")
        if self.bottle in self.holds and self.grips[0] < -0.35:
            del self.holds[self.bottle]
            d.eq_active[self.weld[self.bottle]] = False
        right = self.robot.tip(d, "right")
        gap = np.linalg.norm(right - (lid + orientation[:, 2] * 0.008))
        self.gap = gap
        if d.eq_active[self.screw]:
            if self.bottle in self.holds and self.grips[1] > 0.1 and gap < 0.025:
                wrist = rot.T @ self.palm("right")[1]
                if self.turn_ref is None:
                    self.turn_ref = wrist, self.angle
                base, angle = self.turn_ref
                delta = wrist @ base.T
                self.goal_angle = np.clip(angle + np.arctan2(delta[1, 0], delta[0, 0]), 0.0, TURN + 0.08)
            else:
                self.turn_ref = None
        elif self.cap in self.holds:
            carrier, axis = frame(d, "thread_carrier")
            offset = axis.T @ (lid - carrier)
            self.cleared |= bool(np.linalg.norm(offset) > 0.045)
            angle_error = Rotation.from_matrix(axis.T @ orientation).magnitude()
            if (
                self.bottle in self.holds
                and np.linalg.norm(offset[:2]) < 0.003
                and abs(offset[2]) < 0.0025
                and orientation[:, 2] @ axis[:, 2] > 0.985
                and rot[2, 2] > 0.99
                and self.cleared
                and self.grips[1] > 0.1
                and angle_error < 0.105
            ):
                self.seat_error = [float(np.linalg.norm(offset)), float(angle_error)]
                d.eq_active[self.screw] = True
                self.reseated = True
            if self.reseated or self.grips[1] < -0.35:
                del self.holds[self.cap]
                d.eq_active[self.weld[self.cap]] = False
        for item, (side, offset, relative) in self.holds.items():
            p, r = self.palm(side)
            self.anchor(item, p + r @ offset, r @ relative)

    def physics_step(self):
        d = self.data
        d.qfrc_applied[self.yaw] = np.clip(
            0.20 * (self.goal_angle - d.qpos[self.yaw_pos]) - 0.005 * d.qvel[self.yaw], -0.065, 0.065
        )
        super().physics_step()
        self.angle = float(d.qpos[self.yaw_pos])
        self.peak = max(self.angle, self.peak)
        if not self.opened and self.turn_ref is not None and update_cap_release(self.model, d):
            self.opened = True
            self.release_angle = self.angle
            self.release_lift = float(d.joint("cap_lift").qpos[0])
            self.goal_angle = self.angle
            self.turn_ref = None
            self.attach(self.cap, "right")
        self.closed_lid = bool(
            self.reseated
            and d.eq_active[self.screw]
            and abs(self.angle) < 0.055
            and abs(d.joint("cap_lift").qpos[0]) < 0.0001
        )

    def fluid(self, dt):
        d = self.data
        direction = d.body(self.bottle).xmat.reshape(3, 3)[:, 2]
        lip = d.site("bottle_mouth").xpos.copy()
        # Total discharge from the reference VOF field. Maintain its late-time
        # mean for a longer hold, with a pitch-dependent opening at the lip.
        factor = np.clip((0.015 - direction[2]) / 0.15, 0.0, 1.25)
        self.emitting = bool(not d.eq_active[self.screw] and self.water > 0 and factor > 0)
        if self.emitting:
            t = self.flow_time
            discharge = np.interp(t + 0.5 * dt, FLOW_TIME, FLOW_RATE, right=STEADY)
            volume = min(self.water, discharge * factor * dt)
            self.water -= volume
            self.flow_time += dt
            self.tail_time = 0.0
            self.drops.append((lip - [0.0, 0.0, 0.005], 0.31 * direction, volume))
        elif self.flow_time > 0:
            self.tail_time += dt
        pending = []
        rim = TABLE + CUP.height
        for p, v, ml in self.drops:
            moved = p + v * dt + 0.5 * GRAVITY * dt**2
            if p[2] >= rim > moved[2]:
                hit = p + (moved - p) * ((p[2] - rim) / (p[2] - moved[2]))
                if np.linalg.norm(hit[:2] - self.cup_start[:2]) < CUP.rim_radius - 0.003:
                    captured = min(ml, CAPACITY - self.caught)
                    self.caught += captured
                    self.spilled += ml - captured
                    continue
            if moved[2] <= TABLE:
                self.spilled += ml
            else:
                pending.append((moved, v + GRAVITY * dt, ml))
        self.drops = pending

    def observe(self):
        b, r = frame(self.data, self.bottle)
        lid, _ = frame(self.data, self.cap)

        def norm(x):
            return (x - ORIGIN) / SCALE

        return np.r_[
            norm(self.bottle_start),
            norm(self.cup_start),
            norm(b),
            r[:, 2],
            norm(lid),
            norm(self.robot.tip(self.data, "left")),
            norm(self.robot.tip(self.data, "right")),
            self.ticks / HORIZON,
            self.angle / TURN,
            self.opened,
            self.reseated,
            self.bottle in self.holds,
            self.cap in self.holds,
            self.water / WATER,
            self.caught / WATER,
            self.spilled / WATER,
            self.closed_lid,
            self.grips,
            self.rest / 6,
        ].astype(np.float32)

    def info(self):
        b, r = frame(self.data, self.bottle)
        error = float(np.linalg.norm(b[:2] - self.bottle_start[:2]))
        return dict(
            seed=self.seed,
            steps=self.ticks,
            success=bool(
                self.ticks == HORIZON
                and self.rest >= 6
                and not self.data.warning.number.any()
                and self.caught >= TARGET
                and self.spilled <= MAX_SPILL
                and not self.drops
                and self.max_lift > 0.045
                and self.opened
                and self.closed_lid
                and not self.cup_contact
                and self.contact_steps >= 0.9 * self.flow_steps
            ),
            bottle_hit_cup=self.cup_contact,
            seat_error_m_rad=self.seat_error,
            opened=self.opened,
            reseated=self.reseated,
            closed=self.closed_lid,
            upright=bool(r[2, 2] > 0.995),
            released=not self.holds,
            stable_steps=self.rest,
            release_angle_rad=self.release_angle,
            release_rise_m=self.release_lift,
            final_angle_rad=self.angle,
            final_rise_m=float(self.data.joint("cap_lift").qpos[0]),
            max_lift_m=self.max_lift,
            return_error_m=error,
            flow_steps=self.flow_steps,
            left_contact_flow_steps=self.contact_steps,
            caught_ml=float(self.caught),
            spilled_ml=float(self.spilled),
            bottle_remaining_ml=float(self.water),
            in_flight_ml=float(sum(p[2] for p in self.drops)),
            bottle_start=self.bottle_start.tolist(),
            cup_start=self.cup_start.tolist(),
            bottle_final=b.tolist(),
        )

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset first")
        a = np.asarray(action, dtype=float)
        if a.shape != (10,) or not np.isfinite(a).all():
            raise ValueError("Expected ten finite actions")
        prev = (
            self.angle,
            self.opened,
            self.caught,
            self.spilled,
            self.reseated,
            self.closed_lid,
            self.water,
        )
        self.control(np.clip(a, -1, 1))
        for i in range(self.substeps):
            if i % 4 == 0:
                self.grasp()
            self.physics_step()
            self.cup_contact |= self.touching(self.cup_ids)
            if i % 10 == 9:
                self.fluid(0.01)
            if self.data.warning.number.any():
                raise RuntimeError(f"MuJoCo warning at {self.ticks=}")
        mj.mj_forward(self.model, self.data)
        self.ticks += 1
        if self.water < prev[6]:
            self.flow_steps += 1
            self.contact_steps += int(self.touching(self.fingers))
        b, r = frame(self.data, self.bottle)
        self.max_lift = max(self.max_lift, float(b[2] - TABLE))
        vel = self.data.joint("water_bottle_free").qvel
        stable = (
            not self.holds
            and self.closed_lid
            and self.touching({self.table})
            and not self.touching(self.fingers)
            and max(self.grips) < -0.5
            and self.gap > 0.045
            and np.linalg.norm(b[:2] - self.bottle_start[:2]) < 0.03
            and r[2, 2] > 0.995
            and np.linalg.norm(vel[:3]) < 0.015
            and np.linalg.norm(vel[3:]) < 0.20
        )
        self.rest = self.rest + 1 if stable else 0
        self.done = self.ticks >= HORIZON
        info = self.info()
        reward = (
            0.35 * (self.angle - prev[0]) * (-1 if self.reseated else 1)
            + 2 * (self.opened - prev[1])
            + 0.05 * (self.caught - prev[2])
            - 0.12 * (self.spilled - prev[3])
            + 2 * (self.reseated - prev[4])
            + 2 * (self.closed_lid - prev[5])
            + 7 * info["success"]
        )
        return self.observe(), float(reward), self.done, info


def twist(t):
    # Four short strokes with finger release and wrist return between strokes.
    t = np.clip(t, 0, 49)
    k = t % 13
    angle = lerp(0.0, 0.81, k, 1, 8) - lerp(0.0, 0.81, k, 9, 12)
    grip = 1.0 - 2 * lerp(0.0, 1.0, k, 8, 9) + 2 * lerp(0.0, 1.0, k, 12, 13)
    if t >= 47:
        return 0.81, 1.0
    return angle, grip


def expert(env):
    t = env.ticks
    start, cup = env.bottle_start, env.cup_start
    base = start + LEFT
    cap = start + RIGHT
    left_home = base + [0.012, -0.062, 0.045]
    right_home = cap + [0.016, 0.068, 0.052]
    left = lerp(left_home, base, t, 1, 10)
    right = lerp(right_home, cap, t, 4, 13)
    grasp = lerp(-1.0, 1.0, t, 7, 12)
    pinch = lerp(-1.0, 1.0, t, 11, 15)
    tilt = turn = 0.0
    if 15 <= t <= 64:
        turn, pinch = twist(t - 15)
    if 64 < t < 149:
        turn = lerp(0.81, 0.47, t, 130, 142)
        high = cap + [0.0, 0.0, 0.073]
        wait = cap + [0.025, 0.145, 0.070]
        if t <= 73:
            right = lerp(cap, high, t, 65, 73)
        elif t <= 86:
            right = lerp(high, wait, t, 73, 86)
        elif t <= 139:
            right = lerp(wait, high, t, 128, 139)
        else:
            right = lerp(high, cap + [0, 0, 0.001], t, 139, 147)
    if 72 < t < 203:
        lift = start + [0, 0, 0.022]
        above = cup + [0.0, -0.030, CUP.height + 0.183]
        aim = cup + [0.008, -0.024, CUP.height + 0.030]
        if t < 82:
            left = lerp(base, lift + LEFT + [0, 0, 0.085], t, 72, 82)
        elif t < 136:
            s = min(t - 82, 136 - t)
            mouth = lerp(lift + [0, 0, MOUTH + 0.085], above, s, 0, 7)
            tilt = lerp(0.0, -1.673, s, 6, 19)
            mouth = lerp(mouth, aim, s, 11, 18)
            left = mouth + Rotation.from_euler("x", tilt).apply(LEFT - [0, 0, MOUTH])
        else:
            left = lift + LEFT + [0, 0, 0.085 * lerp(1.0, 0.0, t, 136, 142)]
    if 128 <= t < 203:
        right = right + [0, 0, 0.022 * lerp(0.0, 1.0, t, 128, 139)]
    if 149 <= t <= 198:
        turn, pinch = twist(198 - t)
        if t <= 159:
            turn = min(turn, 0.47)
    if t > 198:
        pinch = lerp(1.0, -1.0, t, 198, 201)
        right = lerp(cap + [0, 0, 0.022], right_home, t, 201, 210)
        left = lerp(base + [0, 0, 0.022], base, t, 202, 209)
        grasp = lerp(1.0, -1.0, t, 209, 212)
        left = lerp(left, left_home + [0.012, -0.089, 0.063], t, 212, 220)
    left[2] += 0.0065 * (lerp(0.0, 1.0, t, 10, 14) - lerp(0.0, 1.0, t, 72, 82)) + 0.008 * lerp(
        0.0, 1.0, t, 202, 209
    )
    right[2] += 0.0065 * (lerp(0.0, 1.0, t, 10, 14) - lerp(0.0, 1.0, t, 65, 73))
    return command(left, right, tilt, turn, grasp, pinch)
