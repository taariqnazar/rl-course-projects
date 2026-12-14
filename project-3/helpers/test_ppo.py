"""Tests for your implementation in ppo.py.

Run all of them with `pytest test_ppo.py`, or one exercise at a time:
    pytest test_ppo.py -k gae       # B1: compute_gae
    pytest test_ppo.py -k loss      # B2: ppo_loss
    pytest test_ppo.py -k update    # B2: ppo_update

Every test uses a tiny example that you can work out by hand with the
equations in the instructions. If a test fails, do the example on paper first.
"""
import math

import pytest
import torch

from helpers import ActorCritic, Config, Logger, collect_rollout, make_env
from ppo import compute_gae, ppo_loss, ppo_update

t = lambda *rows: torch.tensor(rows, dtype=torch.float32)


def gae(rewards, values, dones, last_value, gamma, lam):
    """Call compute_gae and check the type and shape of what it returns."""
    adv, ret = compute_gae(rewards, values, dones, last_value, gamma, lam)
    for name, x in [("advantages", adv), ("returns", ret)]:
        assert isinstance(x, torch.Tensor), f"compute_gae must return torch tensors ({name} is {type(x)})"
        assert x.shape == rewards.shape, (
            f"compute_gae must return tensors of shape (T, N) = {tuple(rewards.shape)}, "
            f"but {name} has shape {tuple(x.shape)}")
    return adv, ret


# ---------------------------------------------------------------------------
# B1: compute_gae. Inputs have shape (T, N); last_value has shape (N,).
# ---------------------------------------------------------------------------

def test_gae_lambda0_is_td_error():
    # One environment, three steps, no episode ends.
    rewards = t([1.0], [2.0], [3.0])
    values = t([0.5], [1.0], [1.5])
    dones = t([0.0], [0.0], [0.0])
    adv, _ = gae(rewards, values, dones, t(2.0), gamma=0.9, lam=0.0)
    assert torch.allclose(adv, t([1.4], [2.35], [3.3])), adv


def test_gae_lambda1_is_mc_minus_value():
    # gamma = lambda = 1 and the episode ends at the last step.
    rewards = t([1.0], [2.0], [3.0])
    values = t([0.5], [1.0], [1.5])
    dones = t([0.0], [0.0], [1.0])
    adv, _ = gae(rewards, values, dones, t(100.0), gamma=1.0, lam=1.0)
    assert torch.allclose(adv, t([5.5], [4.0], [1.5])), adv


def test_gae_done_mid_rollout():
    # The episode ends at t = 1; what happens afterwards belongs to the next episode
    # and must not change the advantages at t = 0 and t = 1.
    rewards = t([1.0], [1.0], [1.0], [1.0])
    values = t([0.2], [0.4], [0.6], [0.8])
    dones = t([0.0], [1.0], [0.0], [0.0])
    adv, _ = gae(rewards, values, dones, t(1.0), gamma=0.9, lam=0.8)
    rewards2, values2 = rewards.clone(), values.clone()
    rewards2[2:] = 50.0
    values2[2:] = -7.0
    adv2, _ = gae(rewards2, values2, dones, t(30.0), gamma=0.9, lam=0.8)
    assert torch.allclose(adv[:2], adv2[:2]), "advantages leak across the end of an episode"
    assert torch.allclose(adv[1], t(1.0 - 0.4)), "the last step of an episode has no future"


def test_gae_done_at_last_step():
    # The episode ends exactly at the last step of the rollout: do not bootstrap from last_value.
    rewards = t([1.0], [1.0], [1.0])
    values = t([0.5], [0.5], [0.5])
    dones = t([0.0], [0.0], [1.0])
    adv, _ = gae(rewards, values, dones, t(0.0), gamma=0.99, lam=0.95)
    adv2, _ = gae(rewards, values, dones, t(1000.0), gamma=0.99, lam=0.95)
    assert torch.allclose(adv, adv2), "last_value must not be used when the last step is done"


def test_gae_bootstraps_from_last_value():
    # No episode ends: the last step must bootstrap from last_value = V(s_T).
    rewards = t([0.0], [0.0])
    values = t([0.0], [0.0])
    dones = t([0.0], [0.0])
    adv, _ = gae(rewards, values, dones, t(1.0), gamma=0.5, lam=1.0)
    assert torch.allclose(adv, t([0.25], [0.5])), adv


def test_gae_multiple_envs():
    # Each column is a separate environment and must be handled independently.
    torch.manual_seed(0)
    T, N = 6, 3
    rewards, values, last_value = torch.randn(T, N), torch.randn(T, N), torch.randn(N)
    dones = torch.zeros(T, N)
    dones[2, 0] = 1.0
    dones[4, 1] = 1.0
    dones[5, 2] = 1.0
    adv, _ = gae(rewards, values, dones, last_value, gamma=0.99, lam=0.9)
    for n in range(N):
        col = slice(n, n + 1)
        adv_n, _ = gae(rewards[:, col], values[:, col], dones[:, col], last_value[col], 0.99, 0.9)
        assert torch.allclose(adv[:, col], adv_n, atol=1e-6), f"environment {n} differs when run alone"


def test_gae_returns_are_adv_plus_values():
    torch.manual_seed(1)
    rewards, values, last_value = torch.randn(5, 2), torch.randn(5, 2), torch.randn(2)
    dones = torch.zeros(5, 2)
    dones[3, 1] = 1.0
    adv, ret = gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95)
    assert torch.allclose(ret, adv + values)


# ---------------------------------------------------------------------------
# B2: ppo_loss. All inputs have shape (B,).
# ---------------------------------------------------------------------------

def loss_of(new_lp, old_lp, adv, new_v=None, ret=None, ent=None, clip_eps=0.2, c1=0.0, c2=0.0):
    zeros = torch.zeros_like(adv)
    loss, info = ppo_loss(new_lp, old_lp, adv,
                          zeros if new_v is None else new_v, zeros if ret is None else ret,
                          zeros if ent is None else ent, clip_eps, c1, c2)
    assert isinstance(loss, torch.Tensor), "ppo_loss must return the loss as a torch tensor (not a float)"
    assert loss.dim() == 0, "ppo_loss must return a scalar loss"
    for key in ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac"]:
        assert key in info, f"info is missing '{key}'"
    return loss, info


def test_loss_ratio_one_is_minus_mean_adv():
    # Before any update, the new policy equals the old one, so every ratio is 1.
    lp = t(-0.3, -1.2, -2.0)
    adv = t(1.0, -2.0, 3.0)
    loss, info = loss_of(lp.clone(), lp, adv)
    assert torch.allclose(loss, t(-2.0 / 3.0)), "the loss is minimised, so it is minus the objective"
    assert abs(info["approx_kl"]) < 1e-6
    assert info["clip_frac"] == 0.0


def test_loss_clipped_positive_adv_zero_grad():
    # A > 0 and the ratio has already grown past 1 + eps: no further push.
    new_lp = t(math.log(1.5)).reshape(1).requires_grad_()
    loss, info = loss_of(new_lp, t(0.0).reshape(1), t(1.0).reshape(1))
    assert loss.requires_grad, "no gradient flows into the loss: did you detach new_log_prob or use .item()?"
    loss.backward()
    assert torch.allclose(new_lp.grad, t(0.0)), "the clipped term should give zero gradient"
    assert torch.allclose(loss, t(-1.2))
    assert info["clip_frac"] == 1.0


def test_loss_clipped_negative_adv_has_grad():
    # A < 0 and the ratio is above 1 + eps: the action got more likely although it is bad.
    # The pessimistic min keeps the unclipped term, so the gradient still pulls it back.
    new_lp = t(math.log(1.5)).reshape(1).requires_grad_()
    loss, _ = loss_of(new_lp, t(0.0).reshape(1), t(-1.0).reshape(1))
    assert loss.requires_grad, "no gradient flows into the loss: did you detach new_log_prob or use .item()?"
    loss.backward()
    assert torch.allclose(loss, t(1.5))
    assert new_lp.grad.abs().item() > 0.1


def test_loss_value_and_entropy_terms():
    # Ratio 1 and A = 0, so only the value and entropy terms are left.
    lp = t(-1.0, -1.0)
    loss, info = loss_of(lp.clone(), lp, t(0.0, 0.0), new_v=t(1.0, 2.0), ret=t(0.0, 0.0),
                         ent=t(0.5, 1.5), c1=0.5, c2=0.1)
    assert abs(info["value_loss"] - 1.25) < 1e-6, "value loss is 0.5 * mean squared error"
    assert abs(info["entropy"] - 1.0) < 1e-6
    assert torch.allclose(loss, t(0.5 * 1.25 - 0.1 * 1.0))


# ---------------------------------------------------------------------------
# B2: ppo_update, on a real CartPole rollout.
# ---------------------------------------------------------------------------

def test_update_runs_and_changes_params():
    torch.manual_seed(0)
    cfg = Config("CartPole-v1", total_steps=256, n_envs=2, n_steps=64, gamma=0.99, lam=0.95,
                 lr=1e-3, n_epochs=2, n_minibatches=4, clip_eps=0.2, c1=0.5, c2=0.01)
    env = make_env(cfg, seed=0)
    agent = ActorCritic(env.single_observation_space, env.single_action_space, cfg.hidden)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr)
    obs, _ = env.reset(seed=0)
    rollout, _, _ = collect_rollout(env, agent, torch.as_tensor(obs, dtype=torch.float32),
                                    cfg, Logger(None), 0)
    adv, ret = compute_gae(rollout.rewards, rollout.values, rollout.dones, rollout.last_value,
                           cfg.gamma, cfg.lam)
    before = [p.detach().clone() for p in agent.parameters()]
    info = ppo_update(agent, optimizer, rollout.flatten(adv, ret), cfg)
    for key in ["policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "explained_variance"]:
        assert key in info, f"ppo_update must return '{key}'"
        assert math.isfinite(info[key]), f"{key} is not finite: {info[key]}"
    changed = [not torch.equal(b, p) for b, p in zip(before, agent.parameters())]
    assert any(changed), "no parameter changed: is optimizer.step() called?"
    assert all(changed), "some parameters got no gradient: is the full loss (policy + value + entropy) used?"


# ---------------------------------------------------------------------------
# Course staff only: checks that the untouched skeleton gives a clear message.
# ---------------------------------------------------------------------------

@pytest.mark.skeleton
def test_skeleton_raises_clear_error():
    z = torch.zeros(2, 1)
    with pytest.raises(NotImplementedError, match="^B1"):
        compute_gae(z, z, z, torch.zeros(1), 0.99, 0.95)
    z = torch.zeros(2)
    with pytest.raises(NotImplementedError, match="^B2"):
        ppo_loss(z, z, z, z, z, z, 0.2, 0.5, 0.0)
    with pytest.raises(NotImplementedError, match="^B2"):
        ppo_update(None, None, {}, None)
