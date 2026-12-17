from vision_mirror_collect import bd,ROOT,D,exp,collect,pool_run,atomic_json
from vision_resettle_tracking import Tracking
import numpy as np

def correction(job):
    base=bd.Joint
    class Corrected(base):
        def __init__(self,*args):
            super().__init__(*args)
            with np.load(ROOT/'tracking/left.npz') as f:self.tracking=Tracking(dict(f))
        def observe_transfer(self,env,sensor,*args):
            if env.ticks<=100:self.tracking.observe(sensor)
            return super().observe_transfer(env,sensor,*args)
        def command(self,phase,kin,cmd):
            x=super().command(phase,kin,cmd)
            return self.tracking.command(kin,x) if kin.env.ticks<250 else x
    bd.Joint=Corrected
    try:return collect(job)
    finally:bd.Joint=base

