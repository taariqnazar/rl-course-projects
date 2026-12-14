// Project 3: Proximal Policy Optimization with Generalized Advantage Estimation

#set document(title: "Project 3: Proximal Policy Optimization", author: "Taariq Nazar")
#set page(paper: "a4", margin: 2.5cm, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: none)
#show link: set text(fill: blue)
#show table: set par(justify: false)

#let pts(n) = text(weight: "bold", fill: rgb("#555"))[(#n p)]
#let lead(body) = par(text(style: "italic", fill: rgb("#555"), body))
#let rule(body) = block(
  width: 100%, breakable: false, inset: 8pt, radius: 3pt, stroke: 1pt + rgb("#2c3e50"),
)[#body]
#let hA = $hat(A)$
#let clip = math.op("clip")

#align(center)[
  #set par(justify: false)
  #text(size: 18pt, weight: "bold")[Project 3: Proximal Policy Optimization]
  #v(0.3em)
  Taariq Nazar \
  #link("mailto:taariq.nazar@math.su.se")[taariq.nazar\@math.su.se]
]

= Instructions

Hand in a single typed PDF with your answers, plots and tables, and your code as an appendix. Keep answers short. A plot plus two sentences beats a page of text. See the #link("https://github.com/taariqnazar/rl-course-projects#writing-your-report")[repository README] for how to write the report.

The goal of this project is that you can take an algorithm written in standard notation, understand why it works, and turn it into code. That skill carries over to other RL algorithms and to your own problems. Part A builds up the theory of PPO with generalised advantage estimation (GAE), Part B implements it on Lunar Lander, and Part C runs your implementation on other problems.

This project uses *Python with PyTorch and Gymnasium*. The helper code at #link("https://github.com/taariqnazar/rl-course-projects/tree/main/project-3/helpers")[`github.com/taariqnazar/rl-course-projects`] (folder `project-3/helpers`) provides everything except the algorithm: environments, networks, rollout collection, logging and plotting (`helpers.py`). You write three functions in `ppo.py`, and `test_ppo.py` checks them on small examples. The helpers README explains installation.

The project is worth 100 points and you need at least 50 to pass. The _Grading Criteria_ document on the course page explains how this project counts towards your final grade.

A late submission loses 15 points. A failed submission that is resubmitted loses 7 points, plus the 15 points for being late.

*Seeds and compute.* Training a neural network policy takes minutes, not seconds, so this project uses fewer seeds than the earlier ones: *5 seeds* for the main Lunar Lander curve (B3) and *3 seeds* elsewhere. All training together takes well under an hour on a laptop CPU (plug it in: on battery it can be several times slower). Several seeds run in parallel (`python ppo.py --seeds 0 1 2`). *Always check that a single short run is learning before you start a long one* (B3).

*References.* Sutton & Barto, Ch. 13 (policy gradients). J. Schulman et al., #link("https://arxiv.org/abs/1506.02438")[_High-Dimensional Continuous Control Using Generalized Advantage Estimation_], ICLR 2016 (GAE). J. Schulman et al., #link("https://arxiv.org/abs/1707.06347")[_Proximal Policy Optimization Algorithms_], 2017 (PPO). Learning to read papers like these two is part of the point; the notation below follows them.

= Setting and notation

An agent with a stochastic policy $pi_theta (a | s)$ (a neural network with parameters $theta$) interacts with an environment. At time $t$ it sees state $s_t$, takes action $a_t tilde pi_theta (dot | s_t)$ and receives reward $r_t$. Note the index: the papers write $r_t$ for the reward that follows $a_t$, which Sutton & Barto call $R_(t+1)$. A second network $V_phi (s)$ estimates the state value $V^pi (s) = EE_pi [sum_(l >= 0) gamma^l r_(t+l) | s_t = s]$, and

$ Q^pi (s, a) = EE_pi [r_t + gamma V^pi (s_(t+1)) | s_t = s, a_t = a], quad A^pi (s, a) = Q^pi (s, a) - V^pi (s). $

The *advantage* $A^pi (s, a)$ says how much better action $a$ is than the policy's average action in $s$. The *TD error* of $V$ is $delta_t = r_t + gamma V(s_(t+1)) - V(s_t)$, with $V(s_(t+1)) = 0$ when the episode ends at step $t$. Estimates computed from data carry a hat: $hat(A)_t$ is an estimate of $A^pi (s_t, a_t)$. $hat(EE)_t [dots]$ is an average over the time steps in a batch of data.

= Part A: Theory (30 p)

#lead[Policy-gradient methods push up the probability of actions that turned out better than expected. Part A works out how to measure "better than expected" (A1, A2) and how far to push (A3).]

== A1. Baselines #pts(6)

The policy-gradient theorem (§13.2–13.3) gives

$ nabla_theta J(theta) = EE_pi [sum_t gamma^t nabla_theta log pi_theta (a_t | s_t) G_t], quad G_t = sum_(l >= 0) gamma^l r_(t+l). $

In practice the factor $gamma^t$ is dropped, as in the PPO paper; we do the same.

+ Show that for any function $b(s)$ that does not depend on the action,
  $ EE_(a tilde pi_theta (dot | s)) [nabla_theta log pi_theta (a | s) b(s)] = 0. $
+ Hence $G_t$ can be replaced by $G_t - b(s_t)$ without changing the expected gradient. With $b = V^pi$, the expectation of $G_t - V^pi (s_t)$ given $s_t, a_t$ is $A^pi (s_t, a_t)$. Explain in a few sentences why this reduces the variance of the gradient estimate, and what the sign of $A^pi (s_t, a_t)$ does to the update.

== A2. From TD errors to GAE #pts(14)

#lead[An advantage estimate trades bias (from trusting $V$) against variance (from trusting sampled rewards). GAE has one knob for this trade.]

Let $V$ be an estimate of $V^pi$ and consider an infinitely long episode.

+ Show that if $V = V^pi$, then $EE[delta_t | s_t, a_t] = A^pi (s_t, a_t)$. What goes wrong if $V != V^pi$?
+ The $k$-step estimate is $hat(A)_t^((k)) = r_t + gamma r_(t+1) + dots + gamma^(k-1) r_(t+k-1) + gamma^k V(s_(t+k)) - V(s_t)$. Show that $hat(A)_t^((k)) = sum_(l=0)^(k-1) gamma^l delta_(t+l)$.
+ GAE is the exponentially weighted average $hat(A)_t^"GAE" = (1 - lambda)(hat(A)_t^((1)) + lambda hat(A)_t^((2)) + lambda^2 hat(A)_t^((3)) + dots)$ with $lambda in [0, 1]$. Show that
  $ hat(A)_t^"GAE" = sum_(l >= 0) (gamma lambda)^l delta_(t+l). $
+ What are $hat(A)_t^"GAE"$ for $lambda = 0$ and $lambda = 1$? Which has more bias and which more variance, and why?
+ Show that $hat(A)_t = delta_t + gamma lambda hat(A)_(t+1)$. In practice the data is a rollout of $T$ steps in which episodes may end. Explain how the recursion must change at a step $t$ where the episode ends, and how to start it at $t = T - 1$ when the episode continues past the rollout. You will implement exactly this in B1.
+ Show that $hat(A)_t + V(s_t)$ is the $lambda$-return $G_t^lambda$ of §12.1 (Project 2, B2). Why is it a sensible target for training $V_phi$?

_Remark on time limits._ Many environments cut episodes off after a fixed number of steps (Lunar Lander after 1000). Such a cut-off is not a real end: the agent would have kept collecting rewards. The helpers therefore add $gamma V(s_"final")$ to the last reward of a cut-off episode, after which it can be treated like any other episode end. You do not need to handle this yourself.

== A3. The PPO objective #pts(10)

#lead[PPO reuses each batch of data for several gradient steps, but stops the policy from moving too far from the policy that collected it.]

Let $pi_(theta_"old")$ be the policy that collected the data and $r_t (theta) = pi_theta (a_t | s_t) slash pi_(theta_"old") (a_t | s_t)$ the probability ratio (the papers' notation; not to be confused with the reward $r_t$).

+ Show that the gradient of $L^"CPI" (theta) = hat(EE)_t [r_t (theta) hat(A)_t]$ at $theta = theta_"old"$ equals the policy-gradient estimate $hat(EE)_t [nabla_theta log pi_theta (a_t | s_t) hat(A)_t]$. Why is the ratio needed once $theta != theta_"old"$, and why is it unsafe to take many gradient steps on $L^"CPI"$?
+ PPO maximises
  $ L^"CLIP" (theta) = hat(EE)_t [min(r_t (theta) hat(A)_t, clip(r_t (theta), 1 - epsilon, 1 + epsilon) hat(A)_t)]. $
  Sketch one term of the sum as a function of $r_t$, once for $hat(A)_t > 0$ and once for $hat(A)_t < 0$ ($epsilon = 0.2$). Mark where its gradient with respect to $theta$ is zero. Explain why this removes the incentive to move $r_t$ outside $[1 - epsilon, 1 + epsilon]$, but still corrects a step that went too far in the wrong direction.
+ The full objective is $L(theta, phi) = L^"CLIP" - c_1 L^"VF" + c_2 H$, with $L^"VF" = hat(EE)_t [1/2 (V_phi (s_t) - hat(G)_t)^2]$, value targets $hat(G)_t = hat(A)_t + V_(phi_"old") (s_t)$, and $H = hat(EE)_t [cal(H)(pi_theta (dot | s_t))]$ the mean entropy of the policy. What is the role of each term? Why are the advantages normalised per minibatch (mean $0$, standard deviation $1$) before they enter $L^"CLIP"$?

#rule[
  *Algorithm: PPO with GAE.* For $N$ parallel environments, rollouts of $T$ steps, $K$ epochs and $M$ minibatches:

  Initialise $theta, phi$. Repeat until the step budget is used:
  + Run $pi_theta$ for $T$ steps in each environment. Store $s_t, a_t, r_t$, episode ends $d_t$, $log pi_(theta_"old") (a_t | s_t)$ and $V_(phi_"old") (s_t)$, plus $V(s_T)$. #h(1fr) _(provided)_
  + Compute $hat(A)_t$ by GAE and $hat(G)_t = hat(A)_t + V_(phi_"old") (s_t)$. #h(1fr) _(B1: `compute_gae`)_
  + For $K$ epochs: shuffle the $N T$ samples into $M$ minibatches; for each minibatch, normalise $hat(A)_t$, evaluate $-L(theta, phi)$ and take one gradient step on it (with gradient clipping). #h(1fr) _(B2: `ppo_loss`, `ppo_update`)_
]

= Part B: Implementation (50 p)

#lead[Each function you write corresponds to one line of the algorithm above. Run the tests after every function; each test is a small example that you can also work out by hand.]

== B1. GAE #pts(10)

+ Implement `compute_gae` in `ppo.py` using the recursion from A2. All tests selected by `pytest test_ppo.py -k gae` must pass.
+ In your report, put each line of your function next to the equation from A2 it implements. Why does the loop run backwards in time?

== B2. The PPO loss and update #pts(15)

+ Implement `ppo_loss` and `ppo_update`. All tests in `test_ppo.py` must now pass.
+ Smoke test: train on `CartPole-v1` with 3 seeds (`python ppo.py --env CartPole-v1 --seeds 0 1 2`, about a minute). Plot the learning curve (helpers: `load_runs`, `plot_mean_std`). The return should approach the maximum of 500. If it does not, use the checklist in the helpers README before moving on.

== B3. Lunar Lander #pts(15)

#lead[The lander gets reward for moving towards the pad and landing softly, and loses reward for crashing and for firing its engines. An episode with return 200 or more counts as solved.]

+ *Early check.* Run a single seed of `LunarLander-v3` and watch the status line for the first 200k steps (a minute or two). Compare with the early-check targets in the helpers README. Only continue when your run meets them.
+ Train with 5 seeds (`python ppo.py --env LunarLander-v3 --seeds 0 1 2 3 4`, about 5–10 minutes). Plot the learning curve with the line at 200. Compare with @fig-reference.
+ For one seed, plot the diagnostics (helper: `plot_diagnostics`) and explain what each of approximate KL divergence, clip fraction, entropy and explained variance tells you about training.

== B4. The effect of $lambda$ #pts(10)

+ The provided configuration uses $lambda = 0.98$. Train on `LunarLander-v3` with $lambda = 0$ and $lambda = 1$, 3 seeds each (`--seeds 0 1 2 --lam 0 --tag lam0`, and similarly for $lambda = 1$). Plot both learning curves together with seeds 0–2 of B3 in one figure.
+ Describe how the three curves differ, both early and late in training, and explain the differences with your answer to A2.

= Part C: Using your PPO on other problems (20 p)

#lead[Your `ppo.py` works for any Gymnasium environment: change `--env` and nothing else.]

== C1. Continuous actions #pts(10)

Choose `LunarLanderContinuous-v3` or `Pendulum-v1` and train with 3 seeds using the configuration in `helpers.CONFIGS`.

+ Plot the learning curve.
+ The policy for continuous actions is a Gaussian $pi_theta (a | s) = cal(N)(mu_theta (s), "diag"(sigma^2))$ (see `ActorCritic` in the helpers). Write down $log pi_theta (a | s)$ for a $d$-dimensional action. Why did `compute_gae`, `ppo_loss` and `ppo_update` not need any change?

== C2. When PPO fails #pts(10)

+ Train on `MountainCar-v0` with 3 seeds using the configuration in `helpers.CONFIGS`. Plot the learning curve.
+ Your agent fails, or succeeds only on a rare seed. In Project 2, semi-gradient Sarsa with tile coding solved the same task. Explain the difference. Consider what the agent sees until it first reaches the goal, and what made Sarsa explore. Suggest one change that could make PPO succeed (you do not need to implement it).

#figure(
  image("figures/reference-lunarlander.svg", width: 70%),
  caption: [Reference learning curve on `LunarLander-v3` with the provided configuration: mean over 5 seeds with a ±1 standard deviation band. The dashed line is the "solved" threshold of 200.],
) <fig-reference>
