"""Fixed matched evaluation with no optimizer and no use of evaluation labels as inputs."""
import os,time,subprocess
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
import vision_mirror_ppo as p
from vision_mirror_ppo import ROOT,read,link,atomic_json,Guard,exp,D,torch

def compare(out):
    all_rows=[]
    for row in sorted(out,key=lambda r:r['index']):
        j=row['index']
        b=read(ROOT/'blind_candidate'/f'{j:03d}_track_0.json')
        assert b['hashes']['0']==row['entry'] and b['placement']==row['placement'] and b['hand']==row['hand']
        all_rows.append([int(b['success']),int(row['success'])])
    results=p.summary(out)
    x=np.array(all_rows).reshape(60,4,2)
    diff=x[:,:,1]-x[:,:,0]
    groups=diff.mean(1)
    ci=np.percentile(np.random.default_rng(6016).choice(groups,(50000,60),replace=True).mean(1)*100,[2.5,97.5])
    results.update(reference=int(x[:,:,0].sum()),wins=int((diff>0).sum()),losses=int((diff<0).sum()),gain_pp=float(diff.mean()*100),ci95_pp=ci.tolist(),exceeds=bool(diff.sum()>0),supported=bool(ci[0]>0),matched=240)
    assert results['reference']==17
    return results

