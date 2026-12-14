# Project 3 helpers

Code for Project 3 (PPO with GAE). You only edit the three functions marked `TODO` in `ppo.py`. Everything else is provided:

| File | What it is |
|---|---|
| `ppo.py` | **Your file.** `compute_gae` (B1), `ppo_loss` and `ppo_update` (B2), plus the provided training loop and command line. |
| `helpers.py` | Environments, the actor-critic networks, rollout collection, logging, plotting, configurations, running several seeds. |
| `test_ppo.py` | Tests for your three functions on small examples you can check by hand. |
| `test_helpers.py` | Tests for the helpers. You do not need these. |

## Install

You need Python 3.10–3.12. Create a virtual environment in this folder and install the requirements:

```sh
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

(With [uv](https://docs.astral.sh/uv/): `uv venv --python 3.12 && uv pip install -r requirements.txt`.)

Check that it works:

```sh
python -c "import gymnasium as gym; print(gym.make('LunarLander-v3').reset(seed=0)[0].shape)"
```

This should print `(8,)`. If installing `box2d` fails, it is trying to build from source: make sure you use Python 3.10–3.12 (prebuilt packages exist for these), or install [SWIG](https://www.swig.org/) (`brew install swig`, `sudo apt install swig`, or `conda install swig`) and try again. A GPU is not needed. Everything runs on a laptop CPU.

## Work through the project

**1. Test each function as you write it.**

```sh
pytest test_ppo.py -k gae       # B1: compute_gae
pytest test_ppo.py -k loss      # B2: ppo_loss
pytest test_ppo.py -k update    # B2: ppo_update
pytest test_ppo.py              # everything
```

Each test is a small example. If one fails, read it and work the example out on paper with the equations from Part A.

**2. Smoke test on CartPole.** This takes about a minute:

```sh
python ppo.py --env CartPole-v1 --seeds 0 1 2
```

The return should approach 500. If it does not, see the checklist below before going on to Lunar Lander.

**3. Early check on Lunar Lander.** Run one seed and watch the status line it prints after each update:

```sh
python ppo.py --env LunarLander-v3
```

```
seed 0 | step   163840 | return    -62.7 | KL 0.011 | clip 0.13 | ent 0.91 | EV  0.27 | 0.6 min
```

`return` is the average return of the last 20 episodes. `KL`, `clip`, `ent` and `EV` are the diagnostics explained below. Press Ctrl-C to stop.

By **200 000 steps** (a minute or two), a correct implementation shows all of these. With the reference solution, every one of 5 seeds did:

- `return` has risen from about −150 to above 0 (−50 at the very least),
- `KL` is small and positive, about 0.001–0.01,
- `clip` is about 0.01–0.15,
- `ent` has fallen from 1.39 to about 0.7–1.1,
- `EV` is above 0.5 most of the time.

If not, stop and look at the checklist at the end of this page before you start long runs.

**4. Full runs.** Several seeds run in parallel, one per process:

```sh
python ppo.py --env LunarLander-v3 --seeds 0 1 2 3 4
python ppo.py --env LunarLander-v3 --seeds 0 1 2 --lam 0 --tag lam0      # B4
```

Each run writes its log to `runs/<env>/<tag>/seed<n>.json` (the tag is `default` unless you give `--tag`). Run `python ppo.py --help` for all options. The settings for each environment are in `CONFIGS` in `helpers.py`.

## Timing

Measured with the reference solution on an Apple M4 Pro (plugged in), with all seeds in parallel. A typical laptop is slower and has fewer cores, so allow roughly five times as long. On battery power, many laptops are much slower again.

| Exercise | Command | M4 Pro | Typical laptop |
|---|---|---|---|
| B2 | `--env CartPole-v1 --seeds 0 1 2` | 12 s | 1 min |
| B3 | `--env LunarLander-v3 --seeds 0 1 2 3 4` | 1.2 min | 5–10 min |
| B4 | `--env LunarLander-v3 --seeds 0 1 2 --lam 0` (and `--lam 1`) | 1 min each | 5 min each |
| C1 | `--env LunarLanderContinuous-v3 --seeds 0 1 2` | 1.5 min | 5–10 min |
| C1 | `--env Pendulum-v1 --seeds 0 1 2` | 40 s | 3 min |
| C2 | `--env MountainCar-v0 --seeds 0 1 2` | 30 s | 3 min |

In total, well under an hour on a laptop.

## Plotting

```python
import glob
import numpy as np
import matplotlib.pyplot as plt
from helpers import load_runs, plot_mean_std, plot_diagnostics

x = np.linspace(0, 1_000_000, 200)                                     # steps
runs = load_runs(sorted(glob.glob("runs/LunarLander-v3/default/seed*.json")), x)   # (n_seeds, len(x))
fig, ax = plt.subplots()
plot_mean_std(ax, x, runs, label="PPO")
ax.axhline(200, linestyle="--", color="grey")
ax.set_xlabel("Environment steps"); ax.set_ylabel("Return"); ax.legend()

plot_diagnostics("runs/LunarLander-v3/default/seed0.json")              # KL, clip fraction, entropy, EV
```

`load_runs` smooths each run with a moving average over 20 episodes and puts all runs on the same grid of steps.

## The diagnostics, and what a healthy run looks like

| Diagnostic | What it measures | Healthy |
|---|---|---|
| `KL` (approx. KL) | How far one update moved the policy from the one that collected the data. | Small and positive, about 0.001–0.01 on Lunar Lander. Above about 0.05: the policy is changing too fast. Exactly 0 all the time: the policy is not changing. |
| `clip` (clip fraction) | The fraction of samples whose ratio left $[1-\epsilon, 1+\epsilon]$. | About 0–0.2. Near 1: something is wrong with the ratio. |
| `ent` (entropy) | How random the policy is. | Starts at its maximum (ln 2 ≈ 0.69 for CartPole, ln 4 ≈ 1.39 for Lunar Lander) and decreases slowly. |
| `EV` (explained variance) | How well $V$ predicts the value targets: 1 is perfect, 0 is no better than a constant. | On Lunar Lander: rises above 0 and towards 0.5–0.9. Judge EV on Lunar Lander only: on CartPole it can be very negative even when the task is solved, because the returns barely vary. |

## When it does not learn: common bugs and their symptoms

| Symptom | Likely cause |
|---|---|
| Return gets *worse* over time, entropy collapses quickly | Sign error: the loss must be *minus* the objective $L^{CLIP}$. |
| `KL` and `clip` huge from the first update | Ratio computed as `new_log_prob / old_log_prob`. The ratio of probabilities is `exp(new_log_prob - old_log_prob)`. |
| Tests pass, but learning is slow or erratic | `optimizer.zero_grad()` missing, so gradients from earlier minibatches pile up. |
| `EV` stays negative on Lunar Lander | Value targets wrong: `returns` must be `advantages + values`, computed *before* normalising the advantages. |
| GAE tests about episode ends fail | The done mask is missing in one of the two places in the recursion, or it uses the wrong time index: $d_t$ belongs to step $t$. |
| Training is unstable, returns jump around a lot | Advantages not normalised per minibatch, or the gradient is not clipped. |
| `RuntimeError: Trying to backward through the graph a second time` | A tensor from the rollout still carries gradients. Everything in `batch` is already detached, so recompute `new_log_prob`, `entropy` and `new_value` for every minibatch. |
