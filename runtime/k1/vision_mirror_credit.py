"""Matched PPO reward ablation. Train only on mirrored placements, score after the rollout."""

from pathlib import Path
import os
import numpy as np
import vision_mirror_ppo as p
import vision_mirror_recovery as rec
from vision_mirror_ppo import D, ROOT, link, read, atomic_json, exp, torch, Guard
from concurrent.futures import ProcessPoolExecutor


from policy.common.rewards import quality


from policy.common.rewards import rewards


from policy.common.rewards import advantages


class Credit(rec.Recovery):
    def __init__(self, h, train, variant):
        super().__init__(h, train, variant)
        self.indices = []

    def correct(self, env, sensor, history):
        n = len(self.actions)
        super().correct(env, sensor, history)
        if self.train_mode and len(self.actions) > n:
            self.indices.append(len(env.samples))

    def result(self, sc, r):
        a = super().result(sc, r)
        if self.train_mode and self.indices:
            assert sc["split"] == "train"
            samples = np.asarray(exp.study.env.samples).reshape(-1, 3)
            if hasattr(self, "credit_record"):
                record = self.credit_record(samples, a)
            else:
                record = {"dense": rewards(samples, self.indices, a)}
            np.savez(labelpath, samples=samples, starts=self.indices, **record)
        return a


def run(job):
    global labelpath
    name, j, train, _, _ = job
    labelpath = D / name / ("%03d_credit.npz" % j["index"])
    return p.run(job)


from policy.ppo.train import update as train


