"""Provided helpers for Project 3: PPO with GAE.

Everything except the algorithm lives here: environments, the actor-critic
networks, rollout collection, logging, plotting and running several seeds.
You only edit the TODOs in ppo.py; you should not need to change this file.

Shapes: T = cfg.n_steps (steps per rollout), N = cfg.n_envs (parallel
environments), B = T * N (batch size).
"""
from __future__ import annotations

import json
import multiprocessing
import os
from collections import deque
from dataclasses import asdict, dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """Hyperparameters, named as in the instructions."""
    env_id: str
    total_steps: int      # environment steps in total (over all N environments)
    n_envs: int           # N: parallel environments
    n_steps: int          # T: steps per environment per rollout
    gamma: float          # discount
    lam: float            # GAE lambda
    lr: float             # Adam learning rate
    n_epochs: int         # K: passes over each rollout
    n_minibatches: int    # minibatches per epoch
    clip_eps: float       # PPO clip range epsilon
    c1: float             # value-loss coefficient
    c2: float             # entropy-bonus coefficient
    max_grad_norm: float = 0.5
    hidden: int = 64
    normalize_obs: bool = False
    normalize_reward: bool = False

    @property
    def batch_size(self) -> int:
        return self.n_envs * self.n_steps

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.n_minibatches


_DISCRETE = dict(n_envs=8, n_steps=128, gamma=0.99, lam=0.95, lr=2.5e-4, n_epochs=4,
                 n_minibatches=4, clip_eps=0.2, c1=0.5, c2=0.01)
_CONTINUOUS = dict(n_envs=1, n_steps=2048, gamma=0.99, lam=0.95, lr=3e-4, n_epochs=10,
                   n_minibatches=32, clip_eps=0.2, c1=0.5, c2=0.0,
                   normalize_obs=True, normalize_reward=True)

# Tested settings for every environment used in the project.
CONFIGS: dict[str, Config] = {
    "CartPole-v1": Config("CartPole-v1", total_steps=100_000, **_DISCRETE),
    "LunarLander-v3": Config("LunarLander-v3", total_steps=1_000_000, **_DISCRETE),
    "MountainCar-v0": Config("MountainCar-v0", total_steps=500_000, **_DISCRETE),
    "LunarLanderContinuous-v3": Config("LunarLanderContinuous-v3", total_steps=1_000_000, **_CONTINUOUS),
    "Pendulum-v1": Config("Pendulum-v1", total_steps=300_000, **_CONTINUOUS),
}


# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------

def make_env(cfg: Config, seed: int) -> gym.vector.SyncVectorEnv:
    """N copies of cfg.env_id, stepped together.

    Finished episodes are reset automatically. Episode returns are recorded
    before any reward normalisation, so they are the true returns.
    """
    def thunk():
        env = gym.make(cfg.env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        if cfg.normalize_obs:
            env = gym.wrappers.NormalizeObservation(env)
            env = gym.wrappers.TransformObservation(env, lambda o: np.clip(o, -10, 10),
                                                    env.observation_space)
        if cfg.normalize_reward:
            env = gym.wrappers.NormalizeReward(env, gamma=cfg.gamma)
            env = gym.wrappers.TransformReward(env, lambda r: float(np.clip(r, -10, 10)))
        return env

    env = gym.vector.SyncVectorEnv([thunk for _ in range(cfg.n_envs)],
                                   autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    env.action_space.seed(seed)
    return env


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

def _layer(n_in: int, n_out: int, std: float = np.sqrt(2)) -> nn.Linear:
    layer = nn.Linear(n_in, n_out)
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(n_in: int, n_out: int, hidden: int, out_std: float) -> nn.Sequential:
    return nn.Sequential(_layer(n_in, hidden), nn.Tanh(),
                         _layer(hidden, hidden), nn.Tanh(),
                         _layer(hidden, n_out, out_std))


class ActorCritic(nn.Module):
    """Policy pi_theta(a|s) and value function V_phi(s) as two separate MLPs.

    Discrete action spaces use a categorical policy, continuous (Box) ones a
    diagonal Gaussian with a learned, state-independent standard deviation.
    For a vector action, log_prob and entropy are summed over its dimensions,
    so they always have shape (B,).
    """

    def __init__(self, obs_space: gym.Space, act_space: gym.Space, hidden: int = 64):
        super().__init__()
        obs_dim = int(np.prod(obs_space.shape))
        self.continuous = isinstance(act_space, gym.spaces.Box)
        n_out = act_space.shape[0] if self.continuous else act_space.n
        self.critic = _mlp(obs_dim, 1, hidden, out_std=1.0)
        self.actor = _mlp(obs_dim, n_out, hidden, out_std=0.01)
        if self.continuous:
            self.log_std = nn.Parameter(torch.zeros(n_out))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """V(s) for a batch of observations: (B, obs_dim) -> (B,)."""
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        """Returns (action, log pi(action|s), entropy of pi(.|s), V(s)), each with batch size B.

        If action is None, a new action is sampled; otherwise the given action is scored.
        """
        out = self.actor(obs)
        if self.continuous:
            dist = Normal(out, self.log_std.exp().expand_as(out))
        else:
            dist = Categorical(logits=out)
        if action is None:
            action = dist.sample()
        log_prob, entropy = dist.log_prob(action), dist.entropy()
        if self.continuous:
            log_prob, entropy = log_prob.sum(-1), entropy.sum(-1)
        return action, log_prob, entropy, self.get_value(obs)


# ---------------------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------------------

@dataclass
class Rollout:
    """T steps from each of N environments. All fields are torch tensors.

    dones[t] = 1 if the episode ended at step t, so that obs[t + 1] belongs to a
    new episode. last_value = V(s_T) is the value of the observation after the
    final step, used to bootstrap.
    """
    obs: torch.Tensor          # (T, N, *obs_shape)
    actions: torch.Tensor      # (T, N) or (T, N, act_dim)
    log_probs: torch.Tensor    # (T, N): log pi_old(a_t | s_t)
    rewards: torch.Tensor      # (T, N)
    dones: torch.Tensor        # (T, N), 0.0 or 1.0
    values: torch.Tensor       # (T, N): V(s_t)
    last_value: torch.Tensor   # (N,):   V(s_T)

    def flatten(self, advantages: torch.Tensor, returns: torch.Tensor) -> dict[str, torch.Tensor]:
        """Merge the T and N dimensions into one batch dimension B = T * N."""
        T, N = self.rewards.shape
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        return {"obs": flat(self.obs), "actions": flat(self.actions),
                "log_probs": flat(self.log_probs), "values": flat(self.values),
                "advantages": flat(advantages), "returns": flat(returns)}


def collect_rollout(env, agent: ActorCritic, obs: torch.Tensor, cfg: Config,
                    logger: "Logger", global_step: int):
    """Run the current policy for cfg.n_steps steps in each environment.

    Returns (rollout, next_obs, global_step).

    Time limits: when an episode is cut off by a time limit (truncated) rather
    than ending for real (terminated), the future rewards it would have got
    are not zero. We therefore add gamma * V(s_final) to the last reward of a
    truncated episode and then treat it as done, like a terminated one.
    """
    T, N = cfg.n_steps, cfg.n_envs
    buf = {k: [] for k in ["obs", "actions", "log_probs", "rewards", "dones", "values"]}
    with torch.no_grad():
        for _ in range(T):
            action, log_prob, _, value = agent.get_action_and_value(obs)
            env_action = action.numpy()
            if agent.continuous:
                env_action = np.clip(env_action, env.single_action_space.low,
                                     env.single_action_space.high)
            next_obs, reward, terminated, truncated, info = env.step(env_action)
            global_step += N
            reward = torch.as_tensor(reward, dtype=torch.float32)

            # Bootstrap truncated episodes from the value of their final observation.
            cut = truncated & ~terminated
            if cut.any():
                final_obs = np.stack([info["final_obs"][i] for i in np.flatnonzero(cut)])
                final_obs = torch.as_tensor(final_obs, dtype=torch.float32)
                reward[torch.as_tensor(cut)] += cfg.gamma * agent.get_value(final_obs)

            if "final_info" in info and "episode" in info["final_info"]:
                ep = info["final_info"]
                for i in np.flatnonzero(ep["_episode"]):
                    logger.log_episode(global_step, float(ep["episode"]["r"][i]))

            for k, v in [("obs", obs), ("actions", action), ("log_probs", log_prob),
                         ("rewards", reward), ("values", value),
                         ("dones", torch.as_tensor(terminated | truncated, dtype=torch.float32))]:
                buf[k].append(v)
            obs = torch.as_tensor(next_obs, dtype=torch.float32)
        last_value = agent.get_value(obs)

    rollout = Rollout(**{k: torch.stack(v) for k, v in buf.items()}, last_value=last_value)
    return rollout, obs, global_step


def explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """1 - Var(returns - values) / Var(returns). 1 is perfect, 0 is no better than a constant."""
    var = returns.var()
    return float("nan") if var == 0 else float(1 - (returns - values).var() / var)


# ---------------------------------------------------------------------------
# Logging and plotting
# ---------------------------------------------------------------------------

class Logger:
    """Records episode returns and per-update diagnostics; saves them as JSON."""

    def __init__(self, path: str | None, config: Config | None = None):
        self.path = path
        self.config = asdict(config) if config is not None else None
        self.episodes: list[tuple[int, float]] = []
        self.updates: list[dict] = []
        self._recent = deque(maxlen=20)

    def log_episode(self, step: int, ret: float) -> None:
        self.episodes.append((step, ret))
        self._recent.append(ret)

    def log_update(self, step: int, info: dict[str, float]) -> None:
        self.updates.append({"step": step, **info})

    def status_line(self, step: int, elapsed_s: float) -> str:
        """One line per update: average return of the last 20 episodes and the diagnostics."""
        ret = np.mean(self._recent) if self._recent else float("nan")
        u = self.updates[-1] if self.updates else {}
        g = lambda k: u.get(k, float("nan"))
        return (f"step {step:8d} | return {ret:8.1f} | KL {g('approx_kl'):.3f} | "
                f"clip {g('clip_frac'):.2f} | ent {g('entropy'):.2f} | "
                f"EV {g('explained_variance'):5.2f} | {elapsed_s / 60:.1f} min")

    def save(self) -> None:
        if self.path is None:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({"config": self.config, "episodes": self.episodes,
                       "updates": self.updates}, f)


def load_runs(paths: list[str], x: np.ndarray, window: int = 20) -> np.ndarray:
    """Episode returns of several runs on a common grid of steps x.

    Each run is smoothed with a moving average over `window` episodes and then
    interpolated onto x. Returns an array of shape (len(paths), len(x)), ready
    for plot_mean_std.
    """
    runs = []
    for p in paths:
        with open(p) as f:
            ep = np.array(json.load(f)["episodes"], dtype=float)
        steps, rets = ep[:, 0], ep[:, 1]
        smooth = np.array([rets[max(0, i - window + 1): i + 1].mean() for i in range(len(rets))])
        runs.append(np.interp(x, steps, smooth))
    return np.array(runs)


def plot_mean_std(ax, x, runs, label, color=None):
    """Plot the mean over seeds as a line with a shaded +-1 std band. runs: (n_seeds, len(x))."""
    runs = np.asarray(runs)
    mean, std = runs.mean(axis=0), runs.std(axis=0)
    (line,) = ax.plot(x, mean, label=label, color=color)
    ax.fill_between(x, mean - std, mean + std, color=line.get_color(), alpha=0.2, linewidth=0)
    return line


def plot_diagnostics(path: str):
    """Approx-KL, clip fraction, entropy and explained variance against steps for one run."""
    import matplotlib.pyplot as plt
    with open(path) as f:
        updates = json.load(f)["updates"]
    steps = [u["step"] for u in updates]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), sharex=True)
    for ax, (key, title) in zip(axes.flat, [("approx_kl", "Approx. KL"), ("clip_frac", "Clip fraction"),
                                            ("entropy", "Entropy"), ("explained_variance", "Explained variance")]):
        ax.plot(steps, [u[key] for u in updates])
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Environment steps")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Several seeds in parallel
# ---------------------------------------------------------------------------

def _run_one(args):
    train_fn, cfg, seed, path = args
    torch.set_num_threads(1)
    train_fn(cfg, seed, path)
    return path


def run_seeds(train_fn, cfg: Config, seeds: list[int], log_dir: str,
              n_procs: int | None = None) -> list[str]:
    """Run train_fn(cfg, seed, log_path) for each seed in parallel processes.

    Logs are written to log_dir/seed<seed>.json; the paths are returned.
    """
    n_procs = n_procs or max(1, min(len(seeds), (os.cpu_count() or 2) // 2))
    jobs = [(train_fn, cfg, s, os.path.join(log_dir, f"seed{s}.json")) for s in seeds]
    with multiprocessing.get_context("spawn").Pool(n_procs) as pool:
        return pool.map(_run_one, jobs)
