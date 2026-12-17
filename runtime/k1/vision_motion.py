"""Fit a phase-dependent Cartesian action prior from training joint targets only."""

import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from vision_env import CUP, TABLE, JointEnv, mj
from vision_guard import BASE, Guard
from vision_search import ROOT

cv2.setNumThreads(1)
SIDES = ["left", "right"]
LENGTH = 2780
SCALES = np.array(
    [0.003] * 3 + [0.035] * 3 + [0.04] * 12 + [0.003] * 3 + [0.035] * 3 + [0.04] * 12
)


def records(split):
    return [
        r
        for r in json.loads((ROOT / "selection.json").read_text())
        if r["split"] == split
    ]


def detect(rgb, params, base=None):
    # Translation of a learned rim template in the undistorted head-camera frame.
    crop = rgb[43:117, 131:210].astype(np.float32)
    sat = crop.max(2) - crop.min(2)
    paper = (
        (sat <= 12)
        & (crop[:, :, 0] > 115)
        & (crop[:, :, 0] < 245)
        & (crop[:, :, 0] >= crop[:, :, 2])
    ).astype(np.float32)
    yy, xx = np.mgrid[-10:11, -10:11]
    radial = (xx / 10.0) ** 2 + (yy / 8.7) ** 2
    mask = np.where(radial <= 0.91, 1.0, -0.42).astype(np.float32)
    scores = cv2.matchTemplate(paper, mask, cv2.TM_CCORR) / mask[mask > 0].sum()
    scores += 0.10 * cv2.matchTemplate(crop, params["template"], cv2.TM_CCOEFF_NORMED)
    if params.get("wide_camera", False):
        # Both images are in the pouring hand's canonical frame. Exclude bottle
        # highlights and the wrist using the visible purple lid as a landmark.
        r, g, b = crop.transpose(2, 0, 1)
        _iy, ix = np.where((b - g > 45) & (r - g > 20) & (b > 100))
        if len(ix) > 5:
            xx = np.arange(scores.shape[1]) + 10
            scores[:, xx < np.median(ix) + 6] = -10.0
        if base is not None:
            yy, xx = np.indices(scores.shape)
            rays = params["ray"] @ np.array(
                [xx + 141, yy + 53, np.ones_like(xx)]
            ).reshape(3, -1)
            eye = params["eye"]
            xy = eye[:2, None] + rays[:2] * ((TABLE + CUP.height - eye[2]) / rays[2])
            bottle = base - np.array([0.06979, -0.14053])
            diff = xy - bottle[:, None]
            distance = np.linalg.norm(diff, axis=0)
            possible = (
                (distance > 0.063)
                & (distance < 0.19)
                & (diff[1] > 0.012)
                & (xy[0] > 0.168)
                & (xy[0] < 0.345)
            )
            scores[~possible.reshape(scores.shape)] = -10.0
    y, x = np.unravel_index(scores.argmax(), scores.shape)

    def refine(a, i):
        if i == 0 or i == len(a) - 1:
            return 0.0
        return float(
            0.5 * (a[i - 1] - a[i + 1]) / min(-1e-6, a[i - 1] + a[i + 1] - 2 * a[i])
        )

    pixel = [
        x + 131 + 10 + refine(scores[y], x),
        y + 43 + 10 + refine(scores[:, x], y),
        1.0,
    ]
    v = params["ray"] @ pixel
    p = params["eye"]
    return (p + v * ((TABLE + CUP.height - p[2]) / v[2]))[:2], float(scores[y, x])


class Kinematics:
    def __init__(self, env):
        self.env = env
        self.m = env.model
        self.ik = mj.MjData(self.m)
        self.palms = [self.m.body(s + "_palm_tcp").id for s in SIDES]
        self.hands = [
            np.array(
                [env.joint_names.index(f"finger_{s[0]}_joint{i}") for i in range(1, 13)]
            )
            for s in SIDES
        ]

    def start(self, q):
        self.ik.qpos[self.env.qidx] = q[:38]
        mj.mj_kinematics(self.m, self.ik)
        return self.ik.xpos[self.palms[0], :2].copy(), self.ik.xmat[self.palms].reshape(
            2, 3, 3
        ).copy()

    def labels(self, actions, base, R):
        pos = np.empty((len(actions), 2, 3))
        rot = np.empty((len(actions), 2, 9))
        for i, q in enumerate(actions):
            self.ik.qpos[self.env.qidx] = q
            mj.mj_kinematics(self.m, self.ik)
            pos[i] = self.ik.xpos[self.palms]
            rot[i] = self.ik.xmat[self.palms]
        pos[:, :, :2] -= base
        return np.column_stack(
            [
                v
                for j in range(2)
                for v in (
                    pos[:, j],
                    Rotation.from_matrix(
                        rot[:, j].reshape(-1, 3, 3) @ R[j].T
                    ).as_rotvec(),
                    actions[:, self.hands[j]],
                )
            ]
        )

    def reset(self, obs, rgb, params):
        self.base, self.R = self.start(obs)
        cup, self.confidence = detect(rgb, params, self.base)
        self.layout = np.r_[self.base, cup - self.base]
        e = self.env.trial
        self.prev = obs[:38].astype(float).copy()
        for s in SIDES:
            e.robot.pinch_offset[s] = np.zeros(3)

    def decode(self, a):
        # Only the robot kinematics and the preceding target enter this mapping.
        e = self.env.trial
        e.robot.target[self.env.qidx] = self.prev
        e.robot.ik.qpos[:] = e.robot.target
        for j, s in enumerate(SIDES):
            u = a[j * 18 : (j + 1) * 18]
            point = u[:3].copy()
            point[:2] += self.base
            e.solve(s, point, Rotation.from_rotvec(u[3:6]).as_matrix() @ self.R[j], 4)
            e.robot.target[e.robot.hand[s]] = u[6:]
        self.prev = e.robot.target[self.env.qidx].copy()
        return self.prev


def design(layout):
    x, y, u, v = (
        (np.asarray(layout) - [0.332, -0.783, -0.064, 0.21])
        / [0.04, 0.022, 0.065, 0.05]
    ).T
    return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, u, v], axis=-1)


