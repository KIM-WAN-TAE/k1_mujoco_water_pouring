"""CPU smoke tests of final PPO/DAPG updates using the final 288-input model and real demo labels."""
import copy
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import policy
from policy.common.paths import PROJECT
from policy.common.model import Actor, WIDTH, torch
from policy.ppo.train import update as ppo
from policy.dapg.train import update as dapg
import vision_half_match as m
import vision_half_angle as pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--warm', action='store_true', help='Also verify the full 26-epoch BC warm start against the bundled baseline')
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(5732)
    rows = m.read(m.BASE / 'plan.json')['demos']
    bc, expert = pipeline.examples(rows)
    actor = Actor()
    x = bc[0][:48].clone()
    actor.center.copy_(bc[0].mean(0))
    actor.scale.copy_(bc[0].std(0).clamp_min(.00005))
    with torch.no_grad():
        mu, v, _ = actor(x)
        u = torch.distributions.Normal(mu, m.p.STD).sample()
        lp = torch.distributions.Normal(mu, m.p.STD).log_prob(u).sum(-1)
    results = {}
    batch = [dict(index=0, n=len(x), split='train', train=True)]
    with tempfile.TemporaryDirectory(dir=PROJECT / 'outputs') as tmp:
        folder = Path(tmp)
        np.savez(folder / '000.npz', x=x.numpy(), u=u.numpy(), lp=lp.numpy(), v=v.numpy())
        for cadence in [16, 8]:
            np.savez(folder / '000_credit.npz', dense=np.linspace(-.3,.8,len(x)), step_ticks=cadence)
            for name, fn, demo in [('ppo',ppo,bc),('dapg',dapg,expert)]:
                model = copy.deepcopy(actor)
                torch.manual_seed(129)
                metrics = fn(model, demo, folder, batch, 1)
                assert all(torch.isfinite(p).all() for p in model.parameters())
                assert any(not torch.equal(value,actor.state_dict()[key]) for key,value in model.state_dict().items())
                if name == 'dapg':
                    assert metrics['old_logp_error'] < 1e-4 and metrics['verified_kl'] <= .00501
                results[name + '_ticks_' + str(cadence)] = metrics
    out = {'status':'PASS','model_input':WIDTH,'real_bc_examples':len(bc[0]),'real_dapg_examples':len(expert[0]),'note':'Synthetic on-policy rollout smoke batch; not an RL performance benchmark.','updates':results}
    if args.warm:
        old_dir = m.p.D
        with tempfile.TemporaryDirectory(dir=PROJECT / 'outputs') as tmp:
            m.p.D = Path(tmp)
            try:
                torch.manual_seed(751407)
                warm, _ = m.p.warm(rows, actor_factory=Actor, examples=bc)
                assert m.check_weights(warm, m.ROOT / 'half_joint/warm.pt')
                out['bc_warm_start_matches_baseline'] = True
            finally:
                m.p.D = old_dir
    (PROJECT / 'outputs/update_check.json').write_text(json.dumps(out,indent=2) + '\n')
    print(json.dumps(out,indent=2))


if __name__ == '__main__':
    main()
