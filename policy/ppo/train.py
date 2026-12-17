"""Final clipped PPO update, including demonstration auxiliary loss."""
import numpy as np
from policy.common.rewards import advantages

def update(actor, examples, folder, batch, n):
    import vision_mirror_ppo as p
    from vision_mirror_ppo import torch
    blocks = []
    events = []
    for r in batch:
        if not r["n"]:
            continue
        assert r["train"] and r["split"] == "train"
        f = folder / ("%03d.npz" % r["index"])
        with np.load(f) as b, np.load(f.with_name(f.stem + "_credit.npz")) as c:
            v = b["v"]
            g = c["dense"]
            adv, target = advantages(g, v, c.get("step_ticks", 16))
            assert len(g) == len(v) == r["n"] and np.isfinite(target).all()
            blocks.append((b["x"], b["u"], b["lp"], adv, target))
            events.append(g)
    x, u, old, adv, target = [
        torch.tensor(np.concatenate(v), dtype=torch.float)
        for v in zip(*blocks, strict=True)
    ]
    adv = (adv - adv.mean()) / adv.std().clamp_min(0.05)
    opt = torch.optim.Adam(actor.parameters(), lr=0.00065)
    bx, by = examples
    for epoch in range(8):
        mu, val, _ = actor(x)
        ratios = (torch.distributions.Normal(mu, p.STD).log_prob(u).sum(-1) - old).exp()
        loss = -torch.min(adv * ratios, adv * ratios.clamp(0.82, 1.18)).mean()
        vf = torch.nn.functional.smooth_l1_loss(val, target)
        ids = torch.randperm(len(bx))[:512]
        demo = (actor(bx[ids])[2] - by[ids]).square().mean()
        obj = loss + 0.25 * vf + 0.25 * (0.95**n) * demo
        opt.zero_grad()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.6)
        opt.step()
        if (ratios - 1 - ratios.log()).mean().item() > 0.025:
            break
    scores = np.concatenate(events)
    return dict(
        steps=len(x),
        episodes=len(events),
        epochs=epoch + 1,
        loss=float(obj.detach()),
        nonzero=int((abs(scores) > 1e-8).sum()),
        mean=float(scores.mean()),
        std=float(scores.std()),
        mean_abs_action=float(actor(x)[0].detach().abs().mean()),
    )
