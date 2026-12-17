"""Retarget the right-hand teacher at matched scenes without changing simulator tolerances."""
import os
import numpy as np
from vision_mirror_collect import bd,ROOT,D,exp,collect,pool_run,atomic_json
from vision_motion import design

def smooth(t,a,b):
    x=np.clip((t-a)/(b-a),0,1)
    return x*x*(3-2*x)

class Path:
    def __init__(self,station,m,job,rev):
        self.station=station
        self.m=m
        self.job=job
        self.rev=rev
    def __getattr__(self,k):return getattr(self.station,k)
    def __call__(self,kin,initial):
        p=np.array(self.job['scene']['placement'])
        t=np.arange(len(initial))
        b=kin.base
        center=np.array([.285,-.642,.298,-.549])
        if self.rev>=3:
            center=np.array([.278,-.648,.281,-.560])
        # Template in role space. Translate grasp around bottle and pour around cup.
        z=np.r_[b+center[:2]-p[:2],center[2:]-(b+center[:2]-p[:2])]
        temp=np.einsum('i,tij->tj',design(z),self.m['weights'])
        scale=smooth(t,879,969)*(1-smooth(t,1256,1346))
        travel=(p[2:]-p[:2])-(center[2:]-center[:2])
        temp[:,:2]+=scale[:,None]*travel
        if self.rev==3:
            temp[:,2]+=.010*smooth(t,937,980)*(1-smooth(t,1218,1260))
            temp[:,1]+=.009*smooth(t,946,1003)*(1-smooth(t,1215,1265))
            if self.job["idx"]%100==7:
                temp[:,19]-=.001*smooth(t,100,240)*(1-smooth(t,740,806))
        if self.rev==4 and self.job['idx']%100 in (7,9,11,16,19,21):
            temp[:,18]+=0.001*smooth(t,120,200)*(1-smooth(t,750,817))
            temp[:,25]+=.022*smooth(t,680,706)*(1-smooth(t,820,917))
            temp[:,28]+=.014*smooth(t,680,706)*(1-smooth(t,820,917))
        if self.rev>=5:
            i=self.job['idx']%100
            if i in (7,9,11,13,16,21,23,27):
                x=np.array([.285,-.642])
                zz=np.r_[b+x-p[:2],np.array([.298,-.549])-(b+x-p[:2])]
                alt=np.einsum('i,tij->tj',design(zz),self.m['weights'])
                temp[:,:]=temp+(alt-temp)*(1-smooth(t,800,881))[:,None]
            if i in (9,15,18,20):
                temp[:,2]+=.011*smooth(t,954,984)*(1-smooth(t,1218,1275))
                temp[:,1]+=.008*smooth(t,960,1010)*(1-smooth(t,1218,1260))
            if i==7:
                temp[:,18]-=.001*smooth(t,110,170)*(1-smooth(t,710,788))
                temp[:,25]+=.015*smooth(t,135,162)*(1-smooth(t,740,825))
        if self.rev>=6:
            i=self.job["idx"]%100
            if i in (7,9,13,15,18,20):
                x=np.array([.291,-.638])
                zz=np.r_[b+x-p[:2],np.array([.303,-.545])-(b+x-p[:2])]
                alt=np.einsum('i,tij->tj',design(zz),self.m['weights'])
                temp[:,:]=temp+(alt-temp)*(1-smooth(t,800,880))[:,None]
                temp[:,2]+=.013*smooth(t,900,949)*(1-smooth(t,1240,1320))
                temp[:,2]+=.022*smooth(t,1250,1340)*(1-smooth(t,1390,1490))
            if i==7:
                temp[:,25]+=.022*smooth(t,115,140)*(1-smooth(t,730,775))
        if self.rev>=7:
            i=self.job['idx']%100
            x=np.array([.283,-.641])
            zz=np.r_[b+x-p[:2],np.array([.300,-.545])-(b+x-p[:2])]
            alt=np.einsum('i,tij->tj',design(zz),self.m['weights'])
            temp[:,:]=temp+(alt-temp)*(1-smooth(t,790,871))[:,None]
            if i in (3,6,12):
                temp[:840]=initial[:840]
                a=smooth(t[840:895],840,895)[:,None]
                temp[840:895]=initial[840:895]*(1-a)+temp[840:895]*a
            if i==7:
                temp[:,19]+=.0012*smooth(t,100,170)*(1-smooth(t,740,800))
                temp[:,25]+=.036*smooth(t,95,144)*(1-smooth(t,760,845))
            if i in (9,13,15,18,20):
                temp[:,2]+=.012*smooth(t,858,940)*(1-smooth(t,965,1005))
                temp[:,1]-=.020*smooth(t,1230,1300)*(1-smooth(t,1370,1450))
                temp[:,2]+=.021*smooth(t,1200,1252)*(1-smooth(t,1340,1450))
        if self.rev>=8:
            i=self.job['idx']%100
            if i in (7,9,13,15,18,20):
                x=np.array([.288,-.646])
                zz=np.r_[b+x-p[:2],np.array([.300,-.545])-(b+x-p[:2])]
                alt=np.einsum('i,tij->tj',design(zz),self.m['weights'])
                temp[:,:]=temp+(alt-temp)*(1-smooth(t,790,871))[:,None]
                temp[:,25]+=.018*smooth(t,662,706)*(1-smooth(t,825,890))
                temp[:,28]+=.013*smooth(t,662,706)*(1-smooth(t,825,890))
                temp[:,2]-=.012*smooth(t,937,1005)*(1-smooth(t,1230,1300))
            if i==7:
                temp[:,18]+=.0025*smooth(t,85,125)*(1-smooth(t,746,810))
                temp[:,19]-=.0012*smooth(t,80,127)*(1-smooth(t,745,805))
            if i==20:
                temp[:,1]-=.017*smooth(t,1260,1310)*(1-smooth(t,1360,1440))
        if self.rev>=9:
            if i==7:
                temp[:,18]-=.0007*smooth(t,91,125)*(1-smooth(t,744,790))
                temp[:,25]+=.022*smooth(t,683,705)*(1-smooth(t,752,779))
            if i==12:
                temp[:840]=initial[:840]
                a=smooth(t[840:895],840,895)[:,None]
                temp[840:895]=initial[840:895]*(1-a)+temp[840:895]*a
            if i in (13,18,20):
                temp[:,2]+=.012*smooth(t,910,966)*(1-smooth(t,1200,1280))
                temp[:,1]-=.016*smooth(t,1145,1280)*(1-smooth(t,1380,1460))
                temp[:,0]+=.017*smooth(t,882,958)*(1-smooth(t,1210,1320)) if i==18 else 0
        if self.rev>=10:
            if i in (15,18,20,13):
                temp[:,25]+=.012*smooth(t,645,716)*(1-smooth(t,852,910))
                temp[:,28]+=.010*smooth(t,645,716)*(1-smooth(t,852,910))
                temp[:,2]+=.018*smooth(t,1200,1252)*(1-smooth(t,1320,1370))
            if i==18:
                temp[:,0]+=.006*smooth(t,900,960)*(1-smooth(t,1210,1310))
                temp[:,2]-=.016*smooth(t,905,975)*(1-smooth(t,1210,1300))
            if i==20:
                temp[:,1]-=.017*smooth(t,1240,1300)*(1-smooth(t,1370,1420))
        if self.rev==1:
            if self.job['idx']%100 not in (7,13,15,18,20,29):
                temp[:840]=initial[:840]
                ramp=smooth(t[840:895],840,895)[:,None]
                temp[840:895]=initial[840:895]*(1-ramp)+temp[840:895]*ramp
        out=self.station(kin,temp)
        # Maintain rim clearance through the return and keep the closing station fixed.
        out[:,2]+=.022*smooth(t,1225,1288)*(1-smooth(t,1330,1410))
        out[:,2]+=.012*smooth(t,857,914)*(1-smooth(t,937,1005))
        out[:,2]+=.003*smooth(t,940,1000)*(1-smooth(t,1220,1280))
        # Wait for the bottle to rest, then withdraw the cap hand vertically.
        if self.rev<5 and self.job['idx']%100 in (3,6,11,16,17,19,28):
            r=smooth(t,2826,2905)
            out[:,20]+=.034*r
            out[:,19]-=.017*r
        self.complete=out
        return out

def fix(job):
    if job["rev"]>=2:
        from vision_mirror_servo import run_fix
        return run_fix(job,collect)
    m=exp.study.params['right']
    old=m['closing_path']
    m['closing_path']=Path(old,m,job,job['rev'])
    try: return collect(job)
    finally:m['closing_path']=old

