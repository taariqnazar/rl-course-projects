"""Make the reference figures for the Project 3 instructions.

Usage (course staff): run the reference solution with the provided configuration,
    python ppo.py --env LunarLander-v3 --seeds 0 1 2 3 4
then
    python make_reference_figures.py <path to runs/LunarLander-v3/default> <path to helpers/>
"""
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

log_dir, helpers_dir = sys.argv[1], sys.argv[2]
sys.path.insert(0, helpers_dir)
from helpers import load_runs, plot_mean_std  # noqa: E402

out = os.path.dirname(os.path.abspath(__file__))
paths = sorted(glob.glob(os.path.join(log_dir, "seed*.json")))
assert len(paths) == 5, paths

x = np.linspace(0, 1_000_000, 200)
runs = load_runs(paths, x)
fig, ax = plt.subplots(figsize=(6, 3.6))
plot_mean_std(ax, x, runs, label="PPO (5 seeds)", color="#1f77b4")
ax.axhline(200, linestyle="--", color="grey", linewidth=1, label="solved (200)")
ax.set_xlabel("Environment steps")
ax.set_ylabel("Return (moving average, 20 episodes)")
ax.set_ylim(-300, 320)
ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(out, "reference-lunarlander.svg"))
print("final mean %.0f, std %.0f; mean first >= 200 at step %s" % (
    runs[:, -1].mean(), runs[:, -1].std(), x[np.argmax(runs.mean(0) >= 200)]))
