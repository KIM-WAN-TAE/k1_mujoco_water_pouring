"""Matched full-reset teacher experiments with the same canonical layouts on both sides."""
import os, json, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
import vision_balanced_demos as bd
from vision_balanced_demos import D,ROOT,exp,link,atomic_json,Guard
from water_contact import relative

def initialize():
    bd.init()
    env=bd.replay_env
    orig=env.step
    def measure(q):
        if env.align==2 and env.seat is None and env.trial.can_seat():
            pos,rv=relative(env.data)
            env.exact=dict(gap_mm=float(1000*np.linalg.norm(pos)),angle_deg=float(np.rad2deg(np.linalg.norm(rv))),tick=env.ticks,delta_mm=(pos*1000).tolist())
        return orig(q)
    env.step=measure

def collect(job):
    key=f"{job['scene']['hand']}_{job['idx']:04d}"
    path=D/'diagnostics'/(key+'.json')
    if path.exists():
        return bd.read(path)
    base=bd.Joint
    class Measured(base):
        def result(self,sc,r):
            global diag
            a=super().result(sc,r)
            diag={k:a[k] for k in ('release_step','seat','closed','caught_ml','spilled_ml','max_cup_motion_m','grasp','actual_approach_tick','windows','track','trace','end_tick','retries')}
            return a
    bd.Joint=Measured
    try:
        row=bd.worker(job)
    finally:
        bd.Joint=base
    extra=globals().pop('diag',{})
    if row['success'] and extra:
        assert bd.replay_env.exact['tick']==row['seat']
        extra['alignment']=bd.replay_env.exact
    record=dict(id=key,left=job['left'],success=row['success'],**extra)
    atomic_json(path,record)
    return record

def pool_run(jobs,fn=collect,init=initialize):
    for sub in ['data','diagnostics','attempts']:
        (D/sub).mkdir(parents=True, exist_ok=True)
    g=Guard('mirror')
    g.file=D/'resources.jsonl'
    g.check(True)
    ctx=link.setup()
    with ProcessPoolExecutor(int(os.getenv('WORKERS',12)),mp_context=ctx,initializer=init) as pool:
        pending={pool.submit(fn,j) for j in jobs}
        while pending:
            done,pending=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            if time.monotonic()>=g.next:
                exp.par.allowed.clear()
                try:g.check(True)
                finally:exp.par.allowed.set()
            for task in done:
                r=task.result()
                print('done',r['id'],r['success'],len(pending),'pending',flush=True)
