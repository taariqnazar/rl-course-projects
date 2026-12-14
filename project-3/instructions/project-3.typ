// Project 3: Proximal Policy Optimization

#set document(title: "Project 3: Proximal Policy Optimization", author: "Taariq Nazar")
#set page(paper: "a4", margin: 2.5cm, numbering: "1")
#set text(size: 11pt)
#set par(justify: true)
#set heading(numbering: none)
#show link: set text(fill: blue)
#show table: set par(justify: false)

#let pts(n) = text(weight: "bold", fill: rgb("#555"))[(#n p)]
#let rule(body) = block(
  width: 100%, breakable: false, inset: 8pt, radius: 3pt, stroke: 1pt + rgb("#2c3e50"),
)[#body]
#let clip = math.op("clip")
#let old = "old"
#let ind(n, body) = pad(left: n * 1.2em, body)
#let note(body) = text(fill: rgb("#555"), size: 9.5pt)[▷ #body]

#align(center)[
  #set par(justify: false)
  #text(size: 18pt, weight: "bold")[Project 3: Proximal Policy Optimization]
  #v(0.3em)
  Taariq Nazar \
  #link("mailto:taariq.nazar@math.su.se")[taariq.nazar\@math.su.se]
]

= What this project is about

The goal is to learn to turn an RL algorithm written in standard notation into working code, using proximal policy optimization (PPO) as the example. Algorithm 1 below is the description you implement, and each part of the project builds one piece of it.

- *Part A* builds the theory behind the algorithm. A1 shows why the policy gradient can use an advantage instead of the return. A2 shows how to estimate the advantage from rewards and a learned value function. A3 explains the clipped PPO objective that uses these estimates.
- *Part B* turns Algorithm 1 into code, one line at a time. B1 computes the advantage estimates, B2 the loss and the update, and B3 trains the agent on Lunar Lander and checks that it learns.
- *Part C* runs the same code on other environments, to see where it works without change and where it fails.

Everything around the algorithm, such as the environments, the networks and the logging, is provided, so your time goes into the algorithm itself. When you are done, you should be able to read the description of a similar algorithm and implement it yourself.

= Instructions

Hand in a single typed PDF with your answers, plots and tables, and your code as an appendix. Keep answers short. A plot plus two sentences beats a page of text. See the #link("https://github.com/taariqnazar/rl-course-projects#writing-your-report")[repository README] for how to write the report.


Use *Python with PyTorch and Gymnasium*. The helper code at #link("https://github.com/taariqnazar/rl-course-projects/tree/main/project-3/helpers")[`github.com/taariqnazar/rl-course-projects`] (folder `project-3/helpers`) provides everything except the algorithm: environments, networks, rollout collection, logging and plotting. You write three functions in `ppo.py`. The tests in `test_ppo.py` check them. The helpers README explains installation and how to run the code.

The project is worth 100 points and you need at least 50 to pass. The _Grading Criteria_ document on the course page explains how this project counts towards your final grade.

A late submission loses 15 points. A failed submission that is resubmitted loses 7 points, plus the 15 points for being late.

*One run per experiment is enough* in this project, so you can ignore the repository README's rule of 10 seeds. Each run takes a few minutes on a laptop CPU.

= Notation

The policy $pi_theta (a | s)$ is a neural network with parameters $theta$. A second network $V_phi.alt (s)$ with parameters $phi.alt$ is *an estimate of the value function* $V^pi (s)$ of the current policy, learned from data. It is not the true value function, and every quantity computed from it is an estimate too. At time $t$ the agent is in state $s_t$, takes action $a_t tilde pi_theta (dot | s_t)$ and receives reward $r_t$ (Sutton & Barto write $R_(t+1)$). We write $d_t = 1$ if the episode ends at step $t$ and $d_t = 0$ otherwise. The discount is $gamma$.

The *advantage* of action $a$ in state $s$ is $A^pi (s, a) = Q^pi (s, a) - V^pi (s)$: how much better $a$ is than the policy's average action in $s$. An estimate of $A^pi (s_t, a_t)$ computed from data is written $hat(A)_t$, and $hat(EE)_t [dots]$ is the average over the time steps in a batch of data.

*Advantage estimate.* PPO uses generalised advantage estimation (GAE) with parameter $lambda in [0, 1]$:

$ delta_t = r_t + gamma (1 - d_t) V_phi.alt (s_(t+1)) - V_phi.alt (s_t), quad quad hat(A)_t = delta_t + gamma lambda (1 - d_t) hat(A)_(t+1), $

computed backwards from the last step of the data. Episodes that are cut off by a time limit are handled by the helpers. Treat every episode end with $d_t = 1$ the same way.

*Objective.* Let $pi_(theta_old)$ be the policy that collected the data, and let $rho_t (theta) = pi_theta (a_t | s_t) slash pi_(theta_old) (a_t | s_t)$ be the probability ratio. PPO maximises

$ L(theta, phi.alt) = L^"CLIP" (theta) - c_1 L^"VF" (phi.alt) + c_2 H(theta), $

where

$ L^"CLIP" (theta) &= hat(EE)_t [min(rho_t (theta) hat(A)_t, thin clip(rho_t (theta), 1 - epsilon, 1 + epsilon) hat(A)_t)], \
  L^"VF" (phi.alt) &= hat(EE)_t [1/2 (V_phi.alt (s_t) - hat(G)_t)^2], quad hat(G)_t = hat(A)_t + V_(phi.alt_old) (s_t), \
  H(theta) &= hat(EE)_t [cal(H)(pi_theta (dot | s_t))] quad "(mean entropy of the policy)". $

The ratio is written $rho_t$ to keep it apart from the reward $r_t$.

#rule[
  #set par(justify: false)
  *Algorithm 1:* PPO (clipped objective, actor-critic)

  *Input:* initial parameters $theta, phi.alt$; number of environments $N$; rollout length $T$; epochs $K$; number of minibatches $M$; $gamma, lambda, epsilon, c_1, c_2$.

  #grid(
    columns: (1.6em, 1fr, 4.2em), row-gutter: 0.6em, column-gutter: 0.6em,
    [1:], [*for* iteration $= 1, 2, dots$ *do*], [],
    [2:], ind(1)[$theta_old <- theta$, #h(0.3em) $phi.alt_old <- phi.alt$], [],
    [3:], ind(1)[Run $pi_(theta_old)$ for $T$ steps in each of $N$ environments; store $s_t, a_t, r_t, d_t, log pi_(theta_old) (a_t | s_t), V_(phi.alt_old) (s_t)$], [#note[provided]],
    [4:], ind(1)[Compute $hat(A)_t$ by GAE for $t = T - 1, dots, 0$, and $hat(G)_t = hat(A)_t + V_(phi.alt_old) (s_t)$], [#note[B1]],
    [5:], ind(1)[*for* epoch $= 1, dots, K$ *do*], [#note[B2]],
    [6:], ind(2)[Shuffle the $N T$ samples and split them into $M$ minibatches], [],
    [7:], ind(2)[*for* each minibatch *do*], [],
    [8:], ind(3)[Normalise $hat(A)_t$ over the minibatch to mean 0 and standard deviation 1], [],
    [9:], ind(3)[Compute $L(theta, phi.alt)$ on the minibatch], [#note[B2]],
    [10:], ind(3)[Gradient step on $theta, phi.alt$ that increases $L$, with clipped gradient norm], [],
    [11:], ind(2)[*end for*], [],
    [12:], ind(1)[*end for*], [],
    [13:], [*end for*], [],
  )
]

= Part A: Theory (25 p)

== A1. Baselines #pts(8)

The policy-gradient theorem (Sutton & Barto, §13.2–13.3) gives, without the factor $gamma^t$,

$ nabla_theta J(theta) = EE_pi [sum_t nabla_theta log pi_theta (a_t | s_t) G_t], quad G_t = sum_(l >= 0) gamma^l r_(t+l). $

+ Show that for any function $b(s)$ that does not depend on the action,
  $ EE_(a tilde pi_theta (dot | s)) [nabla_theta log pi_theta (a | s) b(s)] = 0. $
+ So $G_t$ can be replaced by $G_t - V^pi (s_t)$, whose expectation given $s_t, a_t$ is $A^pi (s_t, a_t)$. Why does this reduce the variance of the gradient estimate? How does the sign of the advantage affect the update?

== A2. Estimating the advantage #pts(7)

You have one trajectory $s_0, a_0, r_0, s_1, dots$ and an estimate $V$ of $V^pi$.

+ Give an estimate $hat(A)_t$ of $A^pi (s_t, a_t)$ that uses only $r_t$ and $V$.
+ Give an estimate that uses all rewards from $t$ onwards and does not use $V(s_(t+1)), V(s_(t+2)), dots$.
+ Which of the two is biased when $V != V^pi$, and which has the higher variance? Explain.

== A3. The PPO objective #pts(10)

+ Show that at $theta = theta_old$ the gradient of $hat(EE)_t [rho_t (theta) hat(A)_t]$ equals $hat(EE)_t [nabla_theta log pi_theta (a_t | s_t) hat(A)_t]$. Why is the ratio needed when $theta != theta_old$?
+ Sketch one term $min(rho hat(A), clip(rho, 1 - epsilon, 1 + epsilon) hat(A))$ of $L^"CLIP"$ as a function of $rho$, once for $hat(A) > 0$ and once for $hat(A) < 0$ ($epsilon = 0.2$). Mark where its gradient is zero. Explain how this limits the size of a policy update.
+ What is the role of each of the three terms in $L(theta, phi.alt)$? Why are the advantages normalised per minibatch?

= Part B: Implementation (55 p)

Implement the three functions in `ppo.py`. The tests in `test_ppo.py` check each of them.

== B1. Advantage estimation #pts(10)

+ Implement `compute_gae` (line 4 of Algorithm 1). All tests in `pytest test_ppo.py -k gae` must pass.
+ In your report, show your function and explain how it handles a step where the episode ends ($d_t = 1$) and the last step of the rollout ($t = T - 1$).

== B2. The PPO loss and update #pts(20)

+ Implement `ppo_loss` (line 9) and `ppo_update` (lines 5–12). All tests in `test_ppo.py` must pass.
+ Train on CartPole (`python ppo.py --env CartPole-v1`, under a minute) and plot the learning curve. The return should reach the maximum of 500. If it does not, use the checklist in the helpers README before you continue.

== B3. Lunar Lander #pts(25)

An episode of `LunarLander-v3` with return 200 or more counts as solved.

+ Start training (`python ppo.py --env LunarLander-v3`). After 200k steps, compare the status line with the early-check targets in the helpers README. Stop and fix your code if it does not meet them.
+ Let the run finish (1M steps) and plot the learning curve with a line at 200. Compare it with @fig-reference.
+ Plot the diagnostics of your run (helper: `plot_diagnostics`). Explain what the approximate KL divergence, the clip fraction, the entropy and the explained variance tell you about the training.

= Part C: Other environments (20 p)

Run your unchanged `ppo.py` on other environments by changing `--env`. The settings for each environment are in `helpers.CONFIGS`.

== C1. Continuous actions #pts(10)

+ Train on `LunarLanderContinuous-v3` or `Pendulum-v1` and plot the learning curve.
+ For continuous actions the policy is a Gaussian, $pi_theta (a | s) = cal(N)(mu_theta (s), "diag"(sigma^2))$. Write down $log pi_theta (a | s)$ for a $d$-dimensional action. Why did `compute_gae`, `ppo_loss` and `ppo_update` not need any change?

== C2. When PPO fails #pts(10)

+ Train on `MountainCar-v0` and plot the learning curve.
+ PPO is not expected to solve this task. Semi-gradient Sarsa with tile coding solved it in Project 2. Explain the difference. Consider what the agent observes before it first reaches the goal, and what made Sarsa explore. Suggest one change that could make PPO succeed; you do not need to implement it.

#figure(
  image("figures/reference-lunarlander.svg", width: 70%),
  caption: [Learning curves on `LunarLander-v3` with the provided settings: mean over 5 runs with a ±1 standard deviation band. A single correct run should stay within or near the band. The dashed line is the threshold of 200.],
) <fig-reference>
