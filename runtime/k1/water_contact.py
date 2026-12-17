from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""K1 contact-only experiment. Only motor targets change during motion."""

import os
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from water_task import Cycle, PourEnv, layout, expert, OPEN, PINCH, SCALE, ORIGIN, MOUTH, lerp, frame
from water_scene import PITCH_DOWN, CAP, build, update_cap_release, HEAD
from water_interface import Interface
from water_balance import CapBalance
from hx4_tactile import FULL_SCALE_N, pressure_u8
from ikea_hx4_control import FixedArms

OUT = Path(
    os.environ.get("HX4_WATER_OUT", RUNTIME_ASSETS / "water_runs" / "tactile_v6")
).resolve()


class Trial:
    # Reuse arm IK and joint commands only. No grasp or object actuator methods.
    solve = PourEnv.solve
    set_body = PourEnv.set_body
    control = Cycle.control

    def __init__(self, m, seed, placement=None):
        self.model = m
        self.robot = FixedArms(m)
        self.robot.rot["left"] = Rotation.from_euler("x", 0.24).as_matrix() @ self.robot.rot["left"]
        self.closed = OPEN + 0.32 * (PINCH - OPEN)
        self.robot.target[self.robot.hand["left"]] = self.closed
        self.robot.update_tip_offsets()
        self.data = d = self.robot.d
        self.robot.target[m.joint("neck_pitch").qposadr[0]] = PITCH_DOWN
        d.qpos[:] = self.robot.target
        self.palms = {s: m.body(s + "_palm_tcp").id for s in self.robot.arm}
        self.arm_dofs = {
            s: m.jnt_dofadr[np.searchsorted(m.jnt_qposadr, q)] for s, q in self.robot.arm.items()
        }
        self.jac_pos = np.zeros((3, m.nv))
        self.jac_rot = np.zeros_like(self.jac_pos)
        self.last_error = {}
        self.bottle_start, self.cup_start = layout(seed)
        self.bottle = "water_bottle"
        self.cap = "bottle_cap"
        self.cup_start += np.array([0, 0.205, 0])
        if placement is not None:
            self.bottle_start[:2], self.cup_start[:2] = np.asarray(placement).reshape(2,2)
        self.set_body(self.bottle, self.bottle_start)
        self.set_body(self.cap, self.bottle_start + [0, 0, CAP])
        self.set_body("paper_cup", self.cup_start)
        self.ticks = 0
        self.grips = np.zeros(2)
        self.control(expert(self), 32)
        d.qpos[self.robot.control] = self.robot.target[self.robot.control]
        mj.mj_forward(m, d)
        self.interface = Interface(m)
        for _ in range(200):
            self.step()

    def step(self):
        self.robot.step()
        self.interface.sense(self.data)

    def can_seat(self):
        displacement, rotation = relative(self.data)
        return (
            self.interface.duration >= 40
            and np.linalg.norm(displacement) < 0.00012
            and np.linalg.norm(rotation) < 0.012
        )


def relative(d):
    p, R = frame(d, "thread_carrier")
    l, L = frame(d, "bottle_cap")
    return l - p, Rotation.from_matrix(L @ R.T).as_rotvec()


def trial(m, seed=20261215, verbose=False, placement=None, recorder=None):
    pitch, oy, oz = -1.74, -0.019, 0.105
    x, y, z, thumb, index, dx, dy, dz, rx, grip = (12, -3, 9, 0.065, 0.055, -2, 0, 60, 0.34, 2.15)
    e = Trial(m, seed, placement)
    d = e.data
    thread = m.equality("thread_engagement").id
    assert m.nmocap == 0 and m.neq == 2 and m.ncam == 1 and m.cam(0).name == HEAD
    controls = []
    states = []
    events = {}
    seat = 0
    closed = 0
    tactile = []
    balance_log = []
    balance = None
    verify = np.zeros(m.nv, dtype=bool)
    verify[e.robot.dofs] = True
    assert not verify[m.joint("water_bottle_free").dofadr[0] :].any()
    start = d.qpos.copy()
    e.robot.rot["left"] = Rotation.from_euler("x", rx - 0.24).as_matrix() @ e.robot.rot["left"]
    a = expert(e)
    b = a.copy()
    off = np.array([dx, dy, dz]) / 1000
    b[:3] = (e.bottle_start + off - ORIGIN) / SCALE
    b[4] = grip
    base = e.bottle_start + [0.0025, 0.002, CAP - 0.0023]
    fingers = np.array([0.7723, -1.0969, 0.5267, 0.0266, 0.9521, 0.7275])
    low = fingers + [0, -0.12, 0, 0, -0.11, 0]
    high = fingers + [0, thumb, 0, 0, index, 0]
    init = a[5:8] * SCALE + ORIGIN
    home = e.robot.target[e.robot.hand["right"][:6]].copy()
    target = lambda t: base + Rotation.from_euler("z", t).apply(np.array([x, y, z]) * 0.001)
    released = False
    release = 0
    stop = 0
    # One controller tick is 10 ms. The solver advances 20 times per tick.
    for i in range(1, 3750 if placement is not None else 2950):
        # Estimate the cap centre once the left fingertips have settled.
        if i == 123:
            if verbose:
                print(
                    "initial",
                    (d.body("bottle_cap").xpos - base) * 1000,
                    (d.body("paper_cup").xpos - e.cup_start) * 1000,
                )
            base = d.body("bottle_cap").xpos.copy()
        if i > 1020 and not released:
            break
        k = (i - 131) % 190 if i > 130 else 0
        if released:
            k = stop
        ang = lerp(0.07, 0.88, k, 20, 80) - lerp(0, 0.81, k, 115, 168)
        rise = (
            lerp(0, 0.018, k, 99, 117)
            - lerp(0, 0.018, k, 168, 190)
            + lerp(0, 0.064, i, release + 5, release + 67) * released
        )
        dest = target(ang) + [0, 0, rise]
        right = (
            lerp(init, target(ang) + [0, 0, 0.027], i, 40, 95)
            if i < 95
            else lerp(target(ang) + [0, 0, 0.027], dest, i, 95, 130)
        )
        c = lerp(a, b, i, 0, 70)
        c[4] = lerp(-1, grip, i, 55, 95)
        c[5:8] = (right - ORIGIN) / SCALE
        c[2] += 0.08 * (lerp(0, 1, i, 0, 24) - lerp(0, 1, i, 38, 70))
        c[8] = ang / 2.1
        c[9] = lerp(-1, 1, i, 40, 95)
        if released:
            t = i - release
            right += lerp(np.zeros(3), np.array([0.01, 0.10, 0.01]), t, 68, 145) - lerp(
                np.zeros(3), np.array([0.01, 0.10, 0.01]), t, 674, 752
            )
            c[5:8] = (right - ORIGIN) / SCALE
            s = min(t, 727 - t)
            tilt = lerp(0, pitch, s, 148, 259)
            mouth = (
                e.bottle_start + [0, 0, MOUTH] + lerp(np.zeros(3), np.array([0, 0, 0.105]), s, 85, 146)
            )
            mouth = lerp(mouth, e.cup_start + [0.00, -0.028, 0.205], s, 128, 215)
            mouth = lerp(mouth, e.cup_start + [-0.006, oy, oz], s, 200, 267)
            dst = mouth + Rotation.from_euler("x", tilt).apply(off - [0, 0, MOUTH])
            dst[1] -= 0.018 * lerp(0, 1, t, 532, 628)
            dst[2] += 0.022 * lerp(0, 1, t, 580, 646)
            if closed:
                end = i - closed
                dst[2] -= 8.5 * 0.001 * lerp(0, 1, end, 70, 140)
                dst += np.array([0.015, -0.066, 0.060]) * lerp(0, 1, end, 185, 263)
            c[:3] = (dst - ORIGIN) / SCALE
            c[3] = tilt / 2.1
        prev_arm = e.robot.target[e.robot.arm["right"]].copy()
        if seat:
            balance.stabilize(e, not closed or end < 145)
        e.control(c, 4)
        e.robot.target[e.robot.hand["left"][:6]] += lerp(1, 0, i, 55, 84) * np.array(
            [0.23, -0.05, 0.05, 0, -0.15, 0]
        )
        pinch = lerp(0, 1, k, 0, 16) - lerp(0, 1, k, 84, 98)
        e.robot.target[e.robot.hand["left"][6:]] = lerp(
            OPEN[6:], np.array([0.03, 1.13, 0.75, 0.12, 1.17, 0.75]), i, 67, 99
        )
        e.robot.target[e.robot.hand["right"][:6]] = lerp(home, low + (high - low) * pinch, i, 40, 95)

        # Move the motor targets until the real cap body aligns with the thread.
        if released and t >= 752:
            e.robot.target[e.robot.arm["right"]] = prev_arm
            if t == 752:
                start_right = right.copy()
                home_rotation = Rotation.from_euler("z", ang).as_matrix() @ e.robot.rot["right"]
                correction = np.eye(3)
                candidate = start_right.copy()
                alignment = 0
            if not seat:
                displacement, rotvec = relative(d)
                p, R = frame(d, "thread_carrier")
                gap = lerp(0.064, 0.0, t, 780, 892)
                error = R[:, 2] * gap - displacement
                candidate += np.clip(0.055 * error, -0.0015, 0.0015)
                correction = (
                    Rotation.from_rotvec(-np.clip(0.06 * rotvec, -0.007, 0.007)).as_matrix()
                    @ correction
                )
                rotation = correction @ home_rotation
                if t >= 892 and e.can_seat():
                    alignment += 1
                else:
                    alignment = 0
                if alignment >= 3:
                    events["seat_force_N"] = float(e.interface.forces[0])
                    events["contact_before_seat_ms"] = e.interface.duration * 0.5
                    seat = i
                    d.eq_active[thread] = True
                    events["seat"] = i - 1
                    events["seat_errors"] = [
                        float(np.linalg.norm(displacement)),
                        float(np.linalg.norm(rotvec)),
                    ]
                    start_R = rotation.copy()
                    balance = CapBalance(e, p, R[:, 2])
                    pivot = p.copy()
                    offset = candidate - p
                if verbose and t % 20 == 0:
                    print(
                        "align",
                        t,
                        (displacement * 1000).round(3),
                        e.interface.forces.round(2),
                        e.interface.duration,
                        rotvec.round(3),
                        e.last_error["right"],
                        flush=True,
                    )
                if t > 1080:
                    break
            if seat and not closed:
                elapsed = i - seat
                phase = elapsed % 190
                turn = -lerp(0, 0.673, phase, 20, 80) + lerp(0, 0.673, phase, 115, 168)
                lift = lerp(0, 0.018, phase, 99, 117) - lerp(0, 0.018, phase, 168, 190)
                pivot = balance.pivot(d)
                axis = balance.axis
                dr = Rotation.from_rotvec(turn * axis).as_matrix()
                candidate = (
                    pivot + dr @ offset + axis * (lift + 1.6 * 0.001 * lerp(0, 1, elapsed, 0, 45))
                )
                rotation = dr @ start_R
                f = (lerp(0, 1, phase, 0, 16) if elapsed >= 190 else 1) - lerp(0, 1, phase, 84, 98)
                e.robot.target[e.robot.hand["right"][:6]] = low + (high - low) * f
                balance.regulate(e, f)
                if verbose and elapsed % 40 == 0:
                    print(
                        "close",
                        elapsed,
                        round(d.joint("cap_yaw").qpos[0], 3),
                        round(f, 2),
                        (candidate - base).round(3),
                    )
                if (
                    abs(d.joint("cap_yaw").qpos[0]) < 0.016
                    and e.interface.loads >= 10
                    and e.interface.flanks.loaded >= 10
                    and elapsed > 500
                    and phase >= 45
                    and phase <= 83
                ):
                    closed = i
                    events["closed"] = i - 1
                    events["flank_force_N"] = e.interface.flanks.load
                    events["rim_force_N"] = float(e.interface.forces[1])
                    release_point = candidate.copy()
                    release_rot = rotation.copy()
                if elapsed > 1100:
                    break
            if closed:
                end = i - closed
                rotation = release_rot
                candidate = (
                    release_point
                    + np.array([0, 0, 0.071]) * lerp(0, 1, end, 22, 77)
                    + np.array([0.016, 0.092, 0]) * lerp(0, 1, end, 77, 152)
                )
                e.robot.target[e.robot.hand["right"][:6]] = lerp(high, low, end, 0, 20)
                hl = e.robot.hand["left"]
                e.robot.target[hl] = lerp(
                    e.robot.target[hl],
                    OPEN + np.array([0.23, -0.05, 0.05, 0, -0.15, 0, 0, 0, 0, 0, 0, 0]),
                    end,
                    146,
                    180,
                )
                if verbose and end % 40 == 0:
                    print(
                        "end",
                        end,
                        (d.body("water_bottle").xpos - e.bottle_start).round(4),
                        d.body("water_bottle").xmat[-1],
                        d.joint("cap_yaw").qpos[0],
                    )
                if end >= 340:
                    break
            e.robot.ik.qpos[:] = e.robot.target
            e.solve("right", candidate, rotation, 7)
        balance_log.append(
            np.r_[
                balance.change if seat and not closed else np.zeros(4),
                balance.trim if seat else np.zeros(3),
            ]
        )
        for j in range(20):
            e.step()
            if not released and update_cap_release(m, d):
                released = True
                release = i
                stop = k
                events["release_step"] = (i - 1) * 20 + j + 1
                events["release"] = i
        if recorder is not None and not recorder(e,i,events):
            break
        controls.append(d.ctrl.copy())
        states.append(d.qpos.copy())
        tactile.append(e.robot.tactile.grid(d))
        if released and i - release == 315:
            events["pour_pose"] = i
    return dict(
        seed=seed,
        start=start,
        ctrl=np.array(controls),
        balance=np.asarray(balance_log),
        balance_columns=[
            "left_finger_2_rad",
            "left_finger_8_rad",
            "right_finger_2_rad",
            "right_finger_5_rad",
            "left_trim_x_rad",
            "left_trim_y_rad",
            "left_trim_z_rad",
        ],
        qpos=np.array(states),
        events=events,
        tactile_grid_n=np.asarray(tactile),
        finger_pressures=pressure_u8(tactile),
        tactile_full_scale_n=FULL_SCALE_N,
    )


