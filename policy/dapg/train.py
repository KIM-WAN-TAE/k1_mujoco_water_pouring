"""Final DAPG update and critic-only value fit after the policy KL check."""
def update(actor, demos, folder, rows, n):
    from vision_half_match import trajectory, Residual, torch, p
    from policy.dapg.natural_gradient import update_policy
    x, u, a, v, err = trajectory(folder, rows, actor)
    policy = Residual(actor)
    with torch.no_grad():
        before = policy.distribution(x).mean.clone()
    metrics = update_policy(
        policy, x, u, a, *demos, n, lam0=0.10, lam1=0.95, kl_limit=0.005
    )
    with torch.no_grad():
        after = policy.distribution(x).mean.clone()
        kl = float(((after - before).square().sum(-1) / (2 * p.STD**2)).mean())
        assert kl <= 0.00501 and torch.isfinite(after).all()
        hidden = actor.encoder(((x - actor.center) / actor.scale).clamp(-5, 5)).detach()
    # This baseline fit cannot change the policy after the KL check.
    opt = torch.optim.Adam(actor.critic.parameters(), lr=0.00065)
    for _ in range(8):
        loss = torch.nn.functional.smooth_l1_loss(actor.critic(hidden).squeeze(-1), v)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.critic.parameters(), 0.6)
        opt.step()
    metrics.update(
        steps=len(x),
        expert_steps=len(demos[0]),
        verified_kl=kl,
        old_logp_error=err,
        critic_loss=float(loss.detach()),
        mean_shift=float((after - before).abs().mean()),
    )
    return metrics
