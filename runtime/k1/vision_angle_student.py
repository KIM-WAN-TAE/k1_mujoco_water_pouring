"""Apply a sensor-only angular estimate before the existing bounded RL action."""

import numpy as np

import vision_half_joint as joint
from vision_angle_collect import angle_features
from vision_angle_fit import DATA, predict
from vision_half_match import credit, p, stream


def configure():
    global calibration
    with np.load(DATA / "calibration.npz") as z:
        calibration = dict(z)


class Corrected(joint.Student):
    def correct(self, env, sensor, history):
        super().correct(env, sensor, history)
        t = int(round(history[0] * 100))
        if self.hand != "right" or self.inner.engaged or not -95 <= t <= 27:
            return
        # Remove the held policy action from the predictor input. Apply it exactly once.
        base = np.concatenate(self.inner.error)
        input_pose = base - p.UNIT * self.current if t >= -85 else base
        x = angle_features(self, env, sensor, t, input_pose)
        ramp = np.clip((t + 95) / 30.0, 0, 1)
        delta = float(calibration["gain"]) * ramp * predict(calibration, x)
        assert np.isfinite(delta).all() and np.linalg.norm(delta) <= 0.0550001
        base[3:] += delta
        self.inner.error = base[:3], base[3:]
        self.inner.observed = base.copy()


def init():
    joint.init()
    configure()
    p.Trial = Corrected


def work(args):
    role, job = args
    stream.SOURCE = "ANGLE_" + role.upper()
    stream.NEXT = 0
    row = credit.run(job)
    assert not row["success"] or 75 <= row["caught_ml"] <= 85
    return row
