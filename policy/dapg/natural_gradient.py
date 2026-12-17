"""Torch port of the NPG + demonstration update in mjrl/algos/dapg.py.

Source: aravindr93/mjrl at 3871d93763d3b49c4741e6daeaebbc605fe140dc.
The upstream implementation is distributed under the Apache 2.0 license.
"""
import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters







def conjugate_gradient(product, gradient, iterations=10):
    direction = residual = gradient.detach().clone()
    solution = torch.zeros_like(direction)
    norm_sq = residual.dot(residual)
    for _ in range(iterations):
        if norm_sq < 1e-12:
            break
        curvature = product(direction)
        denom = direction.dot(curvature)
        if denom <= 1e-12:
            break
        scale = norm_sq/denom
        solution += scale*direction
        residual = residual-scale*curvature
        next_norm_sq = residual.dot(residual)
        direction = residual+(next_norm_sq/norm_sq)*direction
        norm_sq = next_norm_sq
    return solution


def generalized_advantage(rewards, values, terminals, gamma=.99, lam=.95):
    result = torch.zeros_like(rewards)
    for t in reversed(range(len(result))):
        continuation = (~terminals[t]).to(values.dtype)
        next_value = values[t+1] if t+1 < len(result) else 0.
        next_advantage = result[t+1] if t+1 < len(result) else 0.
        delta = rewards[t]+gamma*continuation*next_value-values[t]
        result[t] = delta+gamma*lam*continuation*next_advantage
    return result


def update_policy(policy, observations, actions, advantage, demo_obs, demo_actions, iteration,
                  *, lam0=.10, lam1=.95, kl_limit=.005):
    parameters = tuple(policy.parameters())
    with torch.no_grad():
        old = policy.distribution(observations)
        old = torch.distributions.Normal(old.loc.detach(), old.scale.detach())
        old_logp = old.log_prob(actions).sum(-1)
    normed = (advantage-advantage.mean())/advantage.std().clamp_min(1e-5)
    weight = lam0*lam1**iteration
    current = policy.distribution(observations).log_prob(actions).sum(-1)
    expert = policy.distribution(demo_obs).log_prob(demo_actions).sum(-1)
    objective = (current*normed).mean()+weight*expert.mean()
    gradient = parameters_to_vector(torch.autograd.grad(objective, parameters)).detach()

    def mean_kl():
        return torch.distributions.kl_divergence(old, policy.distribution(observations)).sum(-1).mean()

    curvature = torch.autograd.grad(mean_kl(), parameters, create_graph=True)
    flat_curvature = parameters_to_vector(curvature)

    def fisher(vector):
        hvp = torch.autograd.grad(flat_curvature.dot(vector), parameters, retain_graph=True)
        return parameters_to_vector(hvp).detach()+.001*vector

    natural = conjugate_gradient(fisher, gradient)
    curvature_at_step = gradient.dot(natural)
    if not torch.isfinite(curvature_at_step) or curvature_at_step <= 1e-12:
        return dict(accepted=False, kl=0., step_scale=0., demo_weight=weight)
    update = (2.*kl_limit/curvature_at_step).sqrt()*natural
    initial = parameters_to_vector(parameters).detach().clone()
    with torch.no_grad():
        baseline = normed.mean()+weight*expert.mean()
        for backtrack in range(8):
            scale = .5**backtrack
            vector_to_parameters(initial+scale*update, parameters)
            kl = mean_kl().item()
            ratio = (policy.distribution(observations).log_prob(actions).sum(-1)-old_logp).exp()
            likelihood = policy.distribution(demo_obs).log_prob(demo_actions).sum(-1).mean()
            candidate = (ratio*normed).mean()+weight*likelihood
            if np.isfinite(kl) and kl <= kl_limit and candidate >= baseline:
                return dict(accepted=True, kl=kl, step_scale=scale, demo_weight=weight)
        vector_to_parameters(initial, parameters)
    return dict(accepted=False, kl=0., step_scale=0., demo_weight=weight)
