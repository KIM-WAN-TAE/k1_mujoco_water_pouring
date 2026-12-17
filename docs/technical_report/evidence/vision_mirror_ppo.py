"""Train and independently evaluate a tactile residual on top of the fixed K1 sensor MLP."""
import json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import vision_resettle_eval as ev
from vision_origin_audit import exp,link,torch,Guard,atomic_json
from vision_resettle import StudentTrial
from vision_resettle_tracking import Tracking
from vision_station import SEAT
from vision_mirror_bc import BASE,ROOT,read
D=ev.D
nn=torch.nn
STD=.28
UNIT=np.array([.00027,.00027,.00015,.013,.013,.023])
def features(hand,t,sensor,prev,g):
    if hand=='right':g=g[::-1,:,:,::-1]
    force=g.reshape(8,9).sum(1)
    return np.r_[float(hand=='right'),t/100,sensor[:76],prev-sensor[:38],np.log1p(force),np.log1p(g.ravel())].astype('f')
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(196,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh())
        self.bc=nn.Linear(32,38)
        self.mean=nn.Linear(32,6)
        self.critic=nn.Linear(32,1)
        nn.init.zeros_(self.mean.weight);nn.init.zeros_(self.mean.bias)
        self.register_buffer('center',torch.zeros(196))
        self.register_buffer('scale',torch.ones(196))
    def forward(self,x):
        z=self.encoder(((x-self.center)/self.scale).clamp(-5,5))
        return self.mean(z).tanh(),self.critic(z).squeeze(-1),self.bc(z)
def demos(rows):
    blocks=[]
    for r in rows:
        assert r['split']=='train' and r['verified']
        with np.load(BASE/r['file']) as d:
            h=r['hand']; ticks=d['observation_tick']; ph=d['phase'][ticks]-SEAT[h]
            ix=np.where((ph>=-105)&(ph<=27))[0]
            a=d['joint_target'];s=d['sensor'];g=d['tactile_n']
            x=np.stack([features(h,ph[i],s[i],a[ticks[i]-1],g[i]) for i in ix])
            y=(a[ticks[ix]+3]-a[ticks[ix]-1])/.012
            blocks.append((x,y.clip(-3,3)))
    return [torch.tensor(np.concatenate(v),dtype=torch.float) for v in zip(*blocks,strict=True)]
def warm(rows, *, actor_factory=Actor, examples=None):
    actor=actor_factory()
    x,y=demos(rows) if examples is None else examples
    actor.center.copy_(x.mean(0));actor.scale.copy_(x.std(0).clamp_min(.00005))
    opt=torch.optim.AdamW(actor.parameters(),lr=.002)
    losses=[]
    for n in range(26):
        for ids in torch.randperm(len(x)).split(192):
            loss=(actor(x[ids])[2]-y[ids]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():losses.append(float((actor(x)[2]-y).square().mean()))
    print('demo fit',len(rows),len(x),losses[0],losses[-1],flush=True)
    atomic_json(D/'bc.json',{'ids':[r['id'] for r in rows],'losses':losses,'examples':len(x)})
    return actor,(x,y)
class Trial(StudentTrial):
    def __init__(self,h,train,variant):
        super().__init__(h,ev.roll.student,ev.ck['estimate'],'track')
        with np.load(ROOT/'tracking'/(h+'.npz')) as f:self.tracking=Tracking(dict(f))
        self.train_mode=train;self.variant=variant;self.actions=[]
        self.current=np.zeros(6);self.next_action=0
        self.collector=self.correct
    def action_features(self,env,t,sensor,g):
        return features(self.hand,t,sensor,self.latest,g)
    def correct(self,env,sensor,history):
        t=int(round(history[0]*100))
        if not -85<=t<=27 or self.inner.engaged:return
        if env.ticks>=self.next_action:
            g=env.trial.robot.tactile.grid(env.data)
            x=self.action_features(env,t,sensor,g)
            with torch.no_grad():
                mu,v,_=net(torch.from_numpy(x))
                dist=torch.distributions.Normal(mu,STD)
                u=dist.sample() if self.train_mode else mu
                logp=dist.log_prob(u).sum()
            self.actions.append((x,u.numpy(),float(logp),float(v)))
            self.current=u.clamp(-1,1).numpy()
            self.next_action=env.ticks+16
        z=np.concatenate(self.inner.error)+UNIT*self.current
        self.inner.error=z[:3],z[3:]
        self.inner.observed=z.copy()
def init():
    global net
    ev.init()
    net=Actor().eval()
def run(job):
    step,j,train,state,variant=job
    sc=j['scene'];h=sc['hand'];idx=j['index']
    assert train==(sc['split']=='train')
    folder=D/step;file=folder/f'{idx:03d}.json'
    if file.exists():return read(file)
    net.load_state_dict(state)
    torch.manual_seed(j['policy_seed'])
    c=Trial(h,train,variant)
    r,_=exp.previous.execute(sc,c,capture=c.capture)
    a=c.result(sc,r)
    w=a['windows']
    reward=8.*a['success']+2.*(a['closed'] is not None)+3.*a['new_seat']+1.2/(1+w.get('closest_factor',1e3))+.3*min(w['position_contact'],3)/3+.3*min(w['angle_contact'],3)/3-.4*a['false_turn']
    row=dict(index=idx,placement=sc['placement'],pair=j['pair'],hand=h,stress='disturbance' in sc,split=sc['split'],train=train,success=a['success'],seat=a['seat'],closed=a['closed'],windows=w,reward=reward,n=len(c.actions),full_hash=c.signature.hexdigest(),entry=a['hashes'][0],approach=a['actual_approach_tick'],caught_ml=a['caught_ml'],spilled_ml=a['spilled_ml'],cup_motion=a['max_cup_motion_m'])
    if train and c.actions:
        x,u,lp,v=map(np.stack,zip(*c.actions,strict=True))
        np.savez(file.with_suffix('.npz'),x=x,u=u,lp=lp,v=v)
    atomic_json(file,row)
    print(step,idx,h,row['n'],row['seat'],row['success'],flush=True)
    return row
def update(actor,examples,folder,batch,n):
    blocks=[]
    for r in batch:
        if not r['n']:continue
        with np.load(folder/('%03d.npz'%r['index'])) as d:
            blocks.append((*[d[k] for k in ['x','u','lp','v']],np.full(r['n'],r['reward'])))
    if not blocks:raise RuntimeError("No alignment reached")
    x,u,old,v,ret=[torch.tensor(np.concatenate(g),dtype=torch.float) for g in zip(*blocks,strict=True)]
    adv=ret-v;adv=(adv-adv.mean())/adv.std().clamp_min(.1)
    opt=torch.optim.Adam(actor.parameters(),lr=.00065)
    bx,by=examples
    for epoch in range(8):
        mu,val,_=actor(x)
        ratios=(torch.distributions.Normal(mu,STD).log_prob(u).sum(-1)-old).exp()
        pol=-torch.min(adv*ratios,adv*ratios.clamp(.82,1.18)).mean()
        vf=nn.functional.smooth_l1_loss(val,ret)
        ids=torch.randperm(len(bx))[:512]
        demo=(actor(bx[ids])[2]-by[ids]).square().mean()
        cost=pol+.25*vf+.25*(.95**n)*demo
        opt.zero_grad();cost.backward()
        nn.utils.clip_grad_norm_(actor.parameters(),.6);opt.step()
        if (ratios-1-ratios.log()).mean().item()>.025:break
    with torch.no_grad():
        m=actor(x)[0]
        assert torch.isfinite(m).all()
        return dict(steps=len(x),epochs=epoch+1,loss=float(cost.detach()),mean_abs_action=float(m.abs().mean()),mean_reward=float(ret.mean()))
def summary(out):
    return dict(n=len(out),approach=sum(r['approach'] is not None for r in out),seat=sum(r['seat'] is not None for r in out),seal=sum(r['closed'] is not None for r in out),complete=sum(r['success'] for r in out),left=sum(r['success'] and r['hand']=='left' for r in out),right=sum(r['success'] and r['hand']=='right' for r in out))
def main():
    torch.set_num_threads(1);torch.manual_seed(92152)
    g=Guard('mirror_ppo');g.file=D/'resources.jsonl';g.check(True)
    plan=D/'plan.json'
    if not plan.exists():
        archive=read(BASE/'manifest.json')
        assert archive['complete'] and archive['paired_layouts']>=30
        rows=archive['files']
        forbidden={tuple(j['scene']['placement']) for s in ('development','independent') for j in read(ROOT/(s+'.json'))['jobs']}
        assert not forbidden&{tuple(r['placement']) for r in rows}
        atomic_json(plan,dict(demos=rows,base=link.digest(ev.F),code=link.digest(Path(__file__))))
    p=read(plan)
    assert p['code']==link.digest(Path(__file__)) and p['base']==link.digest(ev.F)
    rows=p['demos']
    actor,examples=warm(rows)
    exp.save(D/'warm.pt',actor.state_dict())
    ctx=link.setup()
    with ProcessPoolExecutor(int(os.environ['WORKERS']),mp_context=ctx,initializer=init) as pool:
        def batch(step,jobs,train):
            (D/step).mkdir(exist_ok=True)
            out=exp.run(pool,run,[(step,j,train,actor.state_dict(),'track') for j in jobs],g)
            res=summary(out)
            atomic_json(D/(step+'.json'),res)
            print(step,res,flush=True)
            return out
        schedule=np.random.default_rng(718).permutation(len(rows)//2)
        for n in range(3):
            step='train_%02d'%n
            jobs=[]
            for k in range(12):
                pair=int(schedule[(12*n+k)%len(schedule)])
                for r in rows[2*pair:2*pair+2]:
                    jobs.append(dict(index=len(jobs),pair=pair,scene=r['scene'],policy_seed=980000+n*100+len(jobs)))
            out=batch(step,jobs,True)
            stats=update(actor,examples,D/step,out,n)
            exp.save(D/('policy_%02d.pt'%n),actor.state_dict())
            atomic_json(D/('update_%02d.json'%n),stats)
            print('update',n,stats,flush=True)
            batch('dev_%02d'%n,read(ROOT/'development.json')['jobs'],False)
    print('complete',flush=True)
if __name__=='__main__':main()
