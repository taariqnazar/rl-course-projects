"""Tests for the provided helpers. You do not need to change or run these."""
import json
import os

import gymnasium as gym
import numpy as np
import pytest
import torch

from helpers import (
    CONFIGS,
    ActorCritic,
    Config,
    Logger,
    collect_rollout,
    load_runs,
    make_env,
    run_seeds,
)


def small_config(env_id="CartPole-v1", **kw):
    base = dict(env_id=env_id, total_steps=1000, n_envs=2, n_steps=16, gamma=0.99, lam=0.95,
                lr=3e-4, n_epochs=1, n_minibatches=2, clip_eps=0.2, c1=0.5, c2=0.0)
    base.update(kw)
    return Config(**base)


def test_actor_critic_discrete_shapes():
    env = gym.make("CartPole-v1")
    agent = ActorCritic(env.observation_space, env.action_space, hidden=32)
    obs = torch.randn(5, 4)
    action, log_prob, entropy, value = agent.get_action_and_value(obs)
    assert action.shape == (5,)
    assert log_prob.shape == entropy.shape == value.shape == (5,)
    given = torch.tensor([0, 1, 1, 0, 1])
    action2, _, _, _ = agent.get_action_and_value(obs, given)
    assert torch.equal(action2, given)
    assert agent.get_value(obs).shape == (5,)


def test_actor_critic_continuous_shapes():
    for env_id in ["Pendulum-v1", "LunarLanderContinuous-v3"]:
        env = gym.make(env_id)
        obs_dim = env.observation_space.shape[0]
        act_dim = env.action_space.shape[0]
        agent = ActorCritic(env.observation_space, env.action_space, hidden=32)
        obs = torch.randn(5, obs_dim)
        action, log_prob, entropy, value = agent.get_action_and_value(obs)
        assert action.shape == (5, act_dim)
        assert log_prob.shape == entropy.shape == value.shape == (5,)


def test_collect_rollout_shapes():
    cfg = small_config()
    env = make_env(cfg, seed=0)
    agent = ActorCritic(env.single_observation_space, env.single_action_space, cfg.hidden)
    obs, _ = env.reset(seed=0)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    rollout, next_obs, step = collect_rollout(env, agent, obs, cfg, Logger(None), 0)
    T, N = cfg.n_steps, cfg.n_envs
    assert rollout.obs.shape == (T, N, 4)
    assert rollout.actions.shape == (T, N)
    for name in ["log_probs", "rewards", "dones", "values"]:
        assert getattr(rollout, name).shape == (T, N), name
    assert rollout.last_value.shape == (N,)
    assert set(rollout.dones.unique().tolist()) <= {0.0, 1.0}
    assert next_obs.shape == (N, 4)
    assert step == T * N
    batch = rollout.flatten(torch.zeros(T, N), torch.zeros(T, N))
    assert batch["obs"].shape == (T * N, 4)
    assert batch["advantages"].shape == (T * N,)


class ConstantValueAgent(ActorCritic):
    """Acts like the real agent, but V(s) = 10 everywhere."""

    def get_value(self, obs):
        return torch.full((obs.shape[0],), 10.0)

    def get_action_and_value(self, obs, action=None):
        action, log_prob, entropy, _ = super().get_action_and_value(obs, action)
        return action, log_prob, entropy, self.get_value(obs)


def test_truncation_bootstraps_reward():
    # CartPole cannot fail within 5 steps, so every episode is truncated by the time limit.
    cfg = small_config(n_envs=1, n_steps=12)
    env = gym.vector.SyncVectorEnv(
        [lambda: gym.wrappers.TimeLimit(gym.make("CartPole-v1").unwrapped, 5)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    agent = ConstantValueAgent(env.single_observation_space, env.single_action_space, 16)
    obs, _ = env.reset(seed=0)
    rollout, _, _ = collect_rollout(env, agent, torch.as_tensor(obs, dtype=torch.float32),
                                    cfg, Logger(None), 0)
    d = rollout.dones[:, 0]
    r = rollout.rewards[:, 0]
    assert d.tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    assert torch.allclose(r[d == 1], torch.tensor(1 + 0.99 * 10.0))
    assert torch.allclose(r[d == 0], torch.tensor(1.0))


def test_collect_rollout_logs_episode_returns():
    # A random CartPole policy fails after about 20 steps, so 2 x 64 steps contain finished episodes.
    cfg = small_config(n_steps=64)
    env = make_env(cfg, seed=0)
    agent = ActorCritic(env.single_observation_space, env.single_action_space, cfg.hidden)
    obs, _ = env.reset(seed=0)
    logger = Logger(None)
    rollout, _, _ = collect_rollout(env, agent, torch.as_tensor(obs, dtype=torch.float32),
                                    cfg, logger, 0)
    assert len(logger.episodes) == int(rollout.dones.sum())
    assert all(ret >= 1 for _, ret in logger.episodes)


def test_logger_roundtrip(tmp_path):
    path = str(tmp_path / "log.json")
    log = Logger(path)
    for step, ret in [(100, -200.0), (200, -100.0), (300, 0.0)]:
        log.log_episode(step, ret)
    log.log_update(300, {"approx_kl": 0.01})
    log.save()
    with open(path) as f:
        assert len(json.load(f)["episodes"]) == 3
    runs = load_runs([path], np.array([100, 200, 300]))
    assert runs.shape == (1, 3)
    assert np.isfinite(runs).all()


def dummy_train(cfg, seed, log_path):
    log = Logger(log_path)
    log.log_episode(1, float(seed))
    log.save()
    return log


def test_run_seeds_spawn(tmp_path):
    paths = run_seeds(dummy_train, small_config(), [0, 1], str(tmp_path), n_procs=2)
    assert len(paths) == 2
    assert all(os.path.exists(p) for p in paths)


def test_configs_complete():
    expected = {"CartPole-v1", "LunarLander-v3", "MountainCar-v0", "LunarLanderContinuous-v3", "Pendulum-v1"}
    assert set(CONFIGS) == expected
    for env_id, cfg in CONFIGS.items():
        assert isinstance(cfg, Config), env_id
        assert cfg.env_id == env_id
        assert cfg.batch_size % cfg.n_minibatches == 0, env_id


def test_logger_accepts_tensor_values(tmp_path):
    # Students may return 0-dim tensors instead of floats from ppo_update; the log must still save.
    log = Logger(str(tmp_path / "log.json"))
    log.log_update(100, {"approx_kl": torch.tensor(0.01), "clip_frac": 0.1})
    log.save()
    with open(tmp_path / "log.json") as f:
        assert json.load(f)["updates"][0]["approx_kl"] == pytest.approx(0.01)
