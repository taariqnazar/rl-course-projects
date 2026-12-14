"""Project 3: Proximal Policy Optimization with Generalized Advantage Estimation.

This is the file you work in. Implement the three functions marked TODO:

    compute_gae   (B1)  advantages and returns from one rollout   (Algorithm 1, line 4)
    ppo_loss      (B2)  the PPO loss for one minibatch          (line 9)
    ppo_update    (B2)  K epochs of minibatch updates           (lines 5-12)

Everything else (environments, networks, rollouts, logging) is provided in
helpers.py. Check your work with `pytest test_ppo.py`, then train with e.g.

    python ppo.py --env CartPole-v1        # smoke test, under a minute
    python ppo.py --env LunarLander-v3

Notation follows the instructions: T steps per rollout, N parallel
environments, B = T * N; pi_old is the policy that collected the rollout,
and rho_t = pi_theta(a_t|s_t) / pi_old(a_t|s_t) is the probability ratio.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import os
import time

import numpy as np
import torch

from helpers import (CONFIGS, ActorCritic, Config, Logger, collect_rollout,
                     explained_variance, make_env, run_seeds)


# ---------------------------------------------------------------------------
# B1: Generalized Advantage Estimation
# ---------------------------------------------------------------------------

def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                last_value: torch.Tensor, gamma: float, lam: float):
    """Advantages A_t and value targets (returns) for one rollout, by GAE (Algorithm 1, line 4).

    Args:
        rewards:    (T, N) rewards r_t.
        values:     (T, N) value estimates V(s_t).
        dones:      (T, N) 1.0 if the episode ended at step t, else 0.0. Then s_{t+1}
                    is the first state of a new episode, and the episode that ended
                    has no future rewards.
        last_value: (N,)   V(s_T), the value of the state after the last step.
        gamma, lam: discount and GAE parameter.

    Returns:
        advantages: (T, N) with
            delta_t = r_t + gamma * (1 - d_t) * V(s_{t+1}) - V(s_t),
            A_t     = delta_t + gamma * lam * (1 - d_t) * A_{t+1},
            computed backwards from t = T - 1, where V(s_T) = last_value and A_T = 0.
        returns:    (T, N) value targets A_t + V(s_t).
    """
    # TODO (B1)
    raise NotImplementedError("B1: implement compute_gae (Algorithm 1, line 4)")


# ---------------------------------------------------------------------------
# B2: the PPO loss
# ---------------------------------------------------------------------------

def ppo_loss(new_log_prob: torch.Tensor, old_log_prob: torch.Tensor, advantages: torch.Tensor,
             new_value: torch.Tensor, returns: torch.Tensor, entropy: torch.Tensor,
             clip_eps: float, c1: float, c2: float):
    """The PPO loss for one minibatch (Algorithm 1, line 9). All tensor inputs have shape (B,).

    With the probability ratio rho_t = pi_theta(a_t|s_t) / pi_old(a_t|s_t) = exp(new_log_prob - old_log_prob),

        L_CLIP = mean( min( rho_t A_t, clip(rho_t, 1 - eps, 1 + eps) A_t ) )
        L_VF   = 0.5 * mean( (V(s_t) - G_t)^2 )         (G_t = returns)
        H      = mean( entropy )

    PPO maximises L = L_CLIP - c1 * L_VF + c2 * H, so the loss to *minimise* is -L.

    Returns:
        loss: scalar tensor (gradients flow through new_log_prob, new_value and entropy).
        info: dict of floats for logging, with keys
              "policy_loss" (-L_CLIP), "value_loss" (L_VF), "entropy" (H),
              "approx_kl" (mean of (rho - 1) - log rho, an estimate of KL(pi_old || pi_theta)),
              "clip_frac" (fraction of samples with |rho - 1| > eps).
    """
    # TODO (B2)
    raise NotImplementedError("B2: implement ppo_loss (Algorithm 1, line 9)")


# ---------------------------------------------------------------------------
# B2: the PPO update
# ---------------------------------------------------------------------------

def ppo_update(agent: ActorCritic, optimizer: torch.optim.Optimizer,
               batch: dict[str, torch.Tensor], cfg: Config) -> dict[str, float]:
    """Improve the policy and value function on one rollout (Algorithm 1, lines 5-12).

    batch holds B = T * N samples (see Rollout.flatten in helpers.py) with keys
    "obs", "actions", "log_probs" (log pi_old), "advantages", "returns", "values".

    For cfg.n_epochs epochs: shuffle the B samples and split them into
    cfg.n_minibatches minibatches of size cfg.minibatch_size. For each minibatch:
      1. evaluate the current policy on the stored actions:
         agent.get_action_and_value(obs, actions) -> (_, new_log_prob, entropy, new_value),
      2. normalise the minibatch advantages to mean 0 and standard deviation 1
         (add 1e-8 to the standard deviation),
      3. compute ppo_loss and take one optimizer step, clipping the gradient norm
         to cfg.max_grad_norm (torch.nn.utils.clip_grad_norm_).

    Returns:
        The info dict of ppo_loss averaged over the minibatches of the last epoch,
        plus "explained_variance" (helpers.explained_variance of batch["values"]
        and batch["returns"]).
    """
    # TODO (B2)
    raise NotImplementedError("B2: implement ppo_update (Algorithm 1, lines 5-12)")


# ---------------------------------------------------------------------------
# Training loop (provided)
# ---------------------------------------------------------------------------

def train(cfg: Config, seed: int, log_path: str | None = None, print_every: int = 1) -> Logger:
    """Train PPO on cfg.env_id. Writes the log to log_path (JSON) if given.

    Prints a status line every print_every updates (0: never).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = make_env(cfg, seed)
    agent = ActorCritic(env.single_observation_space, env.single_action_space, cfg.hidden)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)
    logger = Logger(log_path, cfg)

    obs, _ = env.reset(seed=seed)
    obs = torch.as_tensor(obs, dtype=torch.float32)
    step, n_updates, start = 0, 0, time.time()
    while step < cfg.total_steps:
        rollout, obs, step = collect_rollout(env, agent, obs, cfg, logger, step)
        advantages, returns = compute_gae(rollout.rewards, rollout.values, rollout.dones,
                                          rollout.last_value, cfg.gamma, cfg.lam)
        info = ppo_update(agent, optimizer, rollout.flatten(advantages, returns), cfg)
        logger.log_update(step, info)
        n_updates += 1
        if print_every and n_updates % print_every == 0:
            print(f"seed {seed} | " + logger.status_line(step, time.time() - start), flush=True)
    env.close()
    logger.save()
    return logger


def main():
    p = argparse.ArgumentParser(description="Train PPO with GAE.")
    p.add_argument("--env", default="CartPole-v1", choices=sorted(CONFIGS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0],
                   help="one seed runs here with live output; several run in parallel")
    p.add_argument("--total-steps", type=int, help="override the config's step budget")
    p.add_argument("--lam", type=float, help="override GAE lambda")
    p.add_argument("--tag", default="default", help="name of this experiment in runs/")
    args = p.parse_args()

    cfg = CONFIGS[args.env]
    if args.total_steps is not None:
        cfg = dataclasses.replace(cfg, total_steps=args.total_steps)
    if args.lam is not None:
        cfg = dataclasses.replace(cfg, lam=args.lam)
    log_dir = os.path.join("runs", args.env, args.tag)

    if len(args.seeds) == 1:
        train(cfg, args.seeds[0], os.path.join(log_dir, f"seed{args.seeds[0]}.json"))
    else:
        print(f"Running seeds {args.seeds} in parallel; logs go to {log_dir}/")
        paths = run_seeds(functools.partial(train, print_every=10), cfg, args.seeds, log_dir)
        print("Done:", *paths, sep="\n  ")


if __name__ == "__main__":
    main()
