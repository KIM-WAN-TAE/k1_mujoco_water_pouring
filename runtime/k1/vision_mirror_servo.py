"""Teacher-only motion corrections from measured flow and contact, never state edits."""
import numpy as np
from vision_mirror_repair import bd,ROOT,exp,Path,smooth
from water_scene import TABLE

class Pour:
    def __init__(self,job):
        self.job=job
        self.i=job['idx']%100
        self.rev=job['rev']
        self.delta=np.zeros(3)
        self.trace=[]
        self.detail=[]
    def move(self,phase,kin,cmd):
        out=cmd.copy()
        e=kin.env
        d=e.data
        if self.rev>=4 and phase>=840 and not hasattr(e.trial,"saved_solve"):
            from vision_mirror_ik import bounded_ik
            tr=e.trial
            tr.saved_solve=tr.solve
            def solve(side,point,rotation,it):
                if side=="left" and e.ticks<1580:
                    return bounded_ik(tr,side,point,rotation,it)
                return tr.saved_solve(side,point,rotation,it)
            tr.solve=solve
        cap=d.body('bottle_cap')
        cup=d.body('paper_cup')
        zcap=cap.xpos[2]-TABLE
        tip=(d.site('bottle_mouth').xpos-cup.xpos)*[1,-1,1]
        axis=d.body('water_bottle').xmat.reshape(3,3)[:,2]*[1,-1,1]
        if (phase%20==0 and 690<=phase<=1440) or (phase>2770 and phase%10==0):
            self.trace.append([int(phase),*np.round(tip*1000,2),*np.round(axis,4),round(zcap*1e3,2),float(d.joint('cap_yaw').qpos[0]),float(e.caught),float(e.spilled),float(e.peak_cup_motion*1000)])
        if self.rev>=3 and (970<=phase<=1100 and phase%4==0 or (phase>=2800 and phase%10==0)):
            import mujoco as mj
            kin.ik.qpos[e.qidx]=kin.prev
            mj.mj_kinematics(kin.m,kin.ik)
            links=[]
            for pair in d.contact.geom:
                a,b=[e.model.body(e.model.geom_bodyid[i]).name for i in pair]
                if "paper_cup" in (a,b) or ("water_bottle" not in (a,b) and "bottle_cap" not in (a,b)):links.append([a,b])
            self.detail.append([int(phase),np.round(tip*1000,1).tolist(),np.round((out[:3]+np.r_[kin.base,-TABLE])*1000,1).tolist(),np.round((kin.ik.xpos[kin.palms[0]]-[0,0,TABLE])*1000,1).tolist(),np.round(kin.prev[[0,1,2,3,4,10,11]],3).tolist(),np.round((d.body("right_palm_tcp").xpos-cup.xpos)*[1000,-1000,1000],1).tolist(),links[:12]])
        if 976<=phase<=1270:
            if 976<=phase<=1212:
                target=np.array([0.,-.024,.102])
                weight=smooth(phase,976,1012)
                err=target-tip
                self.delta[:2]+=np.clip(.075*err[:2],-.00075,.00075)*weight
                self.delta[2]+=np.clip(.07*err[2],-.0005,.0005)*smooth(phase,1000,1035)
                self.delta=np.clip(self.delta,-.052,.052)
            out[:3]+=self.delta*(1-smooth(phase,1212,1270))
        if 1290<=phase<1420:
            out[2]+=.016*smooth(phase,1290,1312)*(1-smooth(phase,1345,1420))
        if phase>2760 and self.rev<5:
            # Clear the rim with the cap hand, then withdraw above the cup.
            out[20]+=.048*smooth(phase,2760,2810)
        if self.rev==4 and phase>2760:
            out[1]-=.024*smooth(phase,2770,2842)
            out[0]+=.009*smooth(phase,2770,2842)
        if self.rev==6 and phase>=2800:
            if not hasattr(self,"hold"):
                self.hold=cmd[6:18].copy()
            opening=kin.env.trial.robot.target.copy()
            rest=exp.study.params["right"]["closing_path"].world[-1,6:18]
            out[6:18]=self.hold+(rest-self.hold)*smooth(phase,2868,2941)
            out[2]+=.0035*smooth(phase,2820,2880)*(1-smooth(phase,2945,3000))
            out[0]+=.003*smooth(phase,2890,2940)*(1-smooth(phase,2945,3000))
            out[1]-=.002*smooth(phase,2890,2940)*(1-smooth(phase,2945,3000))
        if self.rev==7 and phase>=2820:
            out[2]+=.0013*smooth(phase,2820,2880)*(1-smooth(phase,2960,3010))
            out[1]-=.004*smooth(phase,2900,2945)*(1-smooth(phase,2970,3010))
            out[0]-=.002*smooth(phase,2890,2920)*(1-smooth(phase,2970,3010))
        if self.rev==9 and self.i in (9,15,18,20) and 1840<=phase<=2792:
            from vision_residual import pivot
            amp=(.15 if self.i==9 else .19)
            j=(phase-1759)%190
            alpha=smooth(j,18,75)*(1-smooth(j,93,125)) if phase<2690 else smooth(phase,2690,2756)*(1-smooth(phase,2761,2792))
            offset=np.array(exp.study.params["right"]["calibration"]["ref"][1])*[1,-1,1]
            out=pivot(out,kin.R[1],offset,np.array([[0,0,-.0005],[0,0,amp]])*alpha)
            out[[25,28]]+=alpha*np.array([.013,.012])
        if self.rev>=10 and 2680<=phase<=2795:
            from vision_residual import pivot
            alpha=smooth(phase,2690,2756)*(1-smooth(phase,2762,2792))
            scale=.14 if self.i in (7,9) else .24
            offset=np.array(exp.study.params["right"]["calibration"]["ref"][1])*[1,-1,1]
            out=pivot(out,kin.R[1],offset,np.array([[0,0,-.00075],[0,0,scale]])*alpha)
        if self.rev>=8 and phase>=2820:
            if not hasattr(self,"hold"):self.hold=out[6:18].copy()
            rest=exp.study.params["right"]["closing_path"].world[-1,6:18]
            out[6:18]=self.hold+(rest-self.hold)*smooth(phase,2880,2940)
            out[6:9]=self.hold[:3]+(rest[:3]-self.hold[:3])*smooth(phase,2862,2910)
            out[0]+=.005*smooth(phase,2895,2940)*(1-smooth(phase,2970,3010))
            out[1]-=.004*smooth(phase,2900,2950)*(1-smooth(phase,2970,3010))
        return out

def run_fix(job,collect):
    m=exp.study.params['right']
    old=m['closing_path']
    m['closing_path']=Path(old,m,job,job['rev'])
    p=Pour(job)
    saved=bd.Joint
    class Teacher(saved):
        def command(self,phase,kin,cmd):
            q=p.move(phase,kin,super().command(phase,kin,cmd))
            if (p.rev==8 or (p.rev>=9 and p.i!=12)) and phase<250 and "disturbance" in job["scene"]:
                from vision_grasp import apply_bias
                offset=np.array(job["scene"]["disturbance"]["offset"])
                q=apply_bias(q,kin.env.ticks,-.85*offset)
            return q
    bd.Joint=Teacher
    try:
        r=collect(job)
        bd.atomic_json(bd.D/(r['id']+'_flow.json'),{'values':p.trace,'details':p.detail})
        return r
    finally:
        bd.Joint=saved
        m['closing_path']=old
