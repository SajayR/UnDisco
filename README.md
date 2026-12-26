# Disco103, Decompiled

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/hero-dark.png">
  <img src="figures/hero-light.png" width="100%" alt="Left: all 754,778 weights of DeepMind's Disco103 drawn as one pixel each, next to a barely visible speck of 19 pixels, our formula at the same scale. Right: 1,773 thin lines showing how the network responds to an action's score, all following the same bent curve, with our formula drawn on top in blue.">
</picture>

<sub>Right: sweeping one action's score across 1,773 logged states and plotting the network's response, centered at the bar (`score − bar`). Curves are vertically aligned (constant logit shifts don't affect softmax).</sub>

DeepMind's Disco103 ([Oh et al., *Nature* 2025](https://doi.org/10.1038/s41586-025-09761-x)) is a 754,778-weight meta-learned RL algorithm that outperforms hand-designed rules, though the weights themselves don't tell you what update rule it actually learned.

Here we distill its policy target into four lines of math with 19 fitted constants. Writing the rule out explicitly also makes it clear why Disco103 stalls early in training, and adding a single standard policy-gradient term fixes the stall so the formula can train agents from scratch without the meta-network. Plugging the same rule and action memory into PPO reaches 1.44× tuned PPO on MinAtar ConvNets.

**[Interactive browser demo](https://sajayr.github.io/UnDisco/)** (or open [`demo/index.html`](demo/index.html) locally) · **[PyTorch](disco_rule.py)** · **[JAX](disco_rule_jax.py)** · **[How we decompiled it](#how-we-decompiled-it)** · **[Full benchmarks](RESULTS.md)**

## The moving bar

At every state, Disco103 updates the policy in three steps:

1. **Score each action** from the critic `Q`, a learned per-action memory `g`, and the current policies.
2. **Set a moving bar** that rises when the state looks good and drops when it doesn't.
3. **Apply an asymmetric hinge** that pushes actions below the bar down sharply while nudging actions above it gently.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/bar-dark.gif">
  <img src="figures/bar-light.gif" width="100%" alt="Animated comparison of the same four actions as critic state value rises from the bottom 20% to the top 20% of logged states. As state value rises, the vertical bar glides right across the curve, pushing three of the four actions down the steep penalty slope and sharpening the target policy from 58% to 90% on the top action.">
</picture>

In weak states the agent keeps its policy spread out, and as states improve it commits more sharply to the best actions. The full policy target is:

```text
score(a) = k + a(pi + pi_tgt) + m mu + d(g + g_tgt) + b(adv - mean adv) + q slog(Q)
good(s)  = v slog(V) + zeta E_pi[g + g_tgt]
bar(s)   = K sigmoid(g0 + good_bar + e 2^(-steps_left) + c1 (max adv - min adv) + c2 g2(a_taken))
logit(a) = 0.8 score(a) - G hinge(bar(s) - score(a))
```

<sub>`pi`, `pi_tgt`, and `mu` are the current, slow-moving, and acting policies. `Q` and `V` come from the critic. `adv = (Q - V) / sd`, where `sd` is the running std of the sampled advantages. `g` is the learned memory, a leaky average of how well each action has done, and `g2 = g + g_tgt`. `score` has a soft floor at 0. `good_bar[t] = 3/4 good[t] + 1/4 cont[t] good_bar[t+1]` looks ahead along the trajectory. `slog(x) = sign(x) log(1 + |x|)`. The slope is 3.2 below the bar and 0.8 above. The agent trains toward `softmax(logit)`.</sub>

Fraction of the network's update missed by the formula on held-out seeds during learned stages (`0%` = exact copy, `100%` = no update):

| Space Invaders | CartPole | Asterix | Seaquest | Grid, 9 actions | Grid, 18 actions | Catch | Breakout |
|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| 9% | 11% | 12% | 14% | 15% | 20% | 35% | 43% |

Direct sweeps on the unmodified network confirm the bend is real, just slightly softer at the corner: median slope **3.1** below the bar vs. **1.4** above (compared with **3.2** and **0.8** in the formula).

## What it listens to

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/listens-dark.png">
  <img src="figures/listens-light.png" width="100%" alt="7,543 training states as dots, in three rows. Sweeping the sampled return moves the network's target policy by a median of 1%. Sweeping the critic moves it 27%, and sweeping the learned memory moves it 45%.">
</picture>

Standard policy gradients update directly from the return just collected, whereas Disco103 barely responds to it. Sweeping the sampled return from −4σ to +4σ moves the target policy by a median of **1%**. Instead, updates are driven by two slower signals, the critic `Q` (**27%**) and the learned action memory `g` (**45%**), so sampled returns only reach the policy once `Q` and `g` absorb them.

## Early-training stall

Ignoring direct returns causes a cold-start stall early in training. While the critic is still flat, every action scores roughly the same and the target collapses toward uniform, leaving the policy stuck until the critic separates actions.

Adding one clipped importance-weighted policy-gradient term restores a direct return signal:

```python
pg_loss = -(torch.exp(logp_a - logmu_a).clamp(max=1.0) * adv_retrace).detach() * logp_a
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/stall-dark.png">
  <img src="figures/stall-light.png" width="100%" alt="Learning curves on three small tasks. On a 9-action grid world, DeepMind's network stays at random for all 139,000 steps, while the same network with one added line solves it in every run. On Catch and CartPole the added line makes learning faster.">
</picture>

On the 9-action grid world, return jumps from random (**0.23**) to solved (**0.99**), and Catch and CartPole need 2 to 3× fewer updates. The stall is a slowdown rather than a permanent deadlock, and at 10× the learning rate Disco103 eventually breaks out of it on its own.

## Live benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/ladder-dark.png">
  <img src="figures/ladder-light.png" width="100%" alt="Scores as a share of tuned PPO on five MinAtar games. DeepMind's network: 0.32. With the added line: 0.69. Our formula with the added line and no network: 0.86. PPO with our formula and its memory: 1.44.">
</picture>

**Inside PPO:** Adding our formula and memory scores **1.44×** tuned PPO `[1.26, 1.62]` on MinAtar ConvNets (**1.19×** `[1.04, 1.43]` on MLPs). The gains are uneven, coming mostly from Seaquest (2.7×) and Asterix (1.4×) on ConvNets while the other three games sit within 3% of PPO.

**Standalone (no meta-network):** With the PG line added to both, the 19-constant formula beats Disco103 at **1.44×** `[1.30, 1.60]` on ConvNets (**1.12×** `[1.04, 1.21]` on MLPs), while trailing tuned PPO at **0.86×** `[0.79, 0.93]`.

**Where PPO transfer stops:** On pixel Atari, PPO-Bend is roughly level with tuned PPO (**1.07×** `[0.94, 1.24]`), and on MuJoCo it hurts (**0.78×** `[0.65, 0.94]`). MLP ablations show that the memory `g` drove the PPO gain, since removing it drops performance to **0.72×** while replacing the hinge with a straight line matches the bend (**1.20×**).

<sub>Brackets are 95% bootstrap intervals over seeds. The figure shows MinAtar with sticky actions, with every method tuned per game on separate seeds.</sub>

## How we decompiled it

We did not search blindly over formulas. Inspecting DeepMind's released weights directly shows that the policy-target head computes:

```text
logit(a) = b0 + sum_k w_k * relu(c_k(t) + U_k * e(a)),   e(a) in R^2,  c(t) in R^16
```

Every action enters only through a 2D vector `e(a)`, while a backward LSTM over the unroll outputs a 16D state context `c(t)`. Simplifying one piece at a time while holding the rest of the unmodified network exact isolated the circuit (mean held-out KL ratio across Breakout, CartPole, Catch, and Space Invaders):

| Intervention on the real network | Mean KL ratio |
|---|:-:|
| Project `e(a)` from 2D to 1D (`0.76 e0 + 0.65 e1`) | **0.00** |
| Replace `e(a)` with a linear action score | **0.08** |
| Replace `c(t)` with a single constant vector | **0.54** |
| Replace `c(t)` with one optimal horizontal shift per state | **0.12** |

1. **One score per action.** Collapsing `e(a)` to a single scalar loses zero accuracy (`0.00` KL ratio), and a linear combination of the current policies, critic `Q`, advantage, and action memory `g` recovers it to `0.08`.
2. **One moving shift per state.** Freezing `c(t)` breaks the policy update (`0.54`), whereas a single horizontal shift per state recovers most of it (`0.12`). Causally clamping inputs to the backward LSTM showed that state value (`V` and `E_pi[g]`) and backward look-ahead along the unroll drive that shift, while immediate rewards and Retrace advantages barely affect it.
3. **Verify on sweeps, then fit 19 constants.** Sweeping one action's score directly through the real network confirmed the piecewise hinge in 93.8% of 1,813 states. Fitting the 14 policy constants and 5 leaky-average constants for `g` (`R^2` 0.83 to 0.91 across tasks) on that circuit produced the final rule, which transfers zero-shot from 2–4 action tasks to 5–18 actions (`0.15` to `0.31` KL ratio).

## Limitations

- **Small scale.** All runs use small networks and 1M steps. Disco103 was trained for much larger agents and hundreds of millions of frames, and results may differ at that scale.
- **The four lines alone are not a full replacement.** Without the PG line, the formula trails Disco103 on small-network Space Invaders (41 vs. 71).
- **19 fitted constants, plus 5 set by hand.** Alongside the 19 fitted constants, five shape parameters (such as the 0.8 upper slope) were set by hand.
- **The bar tracks critic `V` in most tasks, not all.** Across all states, the rank correlation between the bar and critic `V` is 0.77. In Asterix it is near zero, and the memory `g` moves the bar instead.

## Usage

Copy one file: [`disco_rule.py`](disco_rule.py) for PyTorch or [`disco_rule_jax.py`](disco_rule_jax.py) for JAX. Both expose the same functions.

```python
import torch
from disco_rule import policy_target

E, T, A = 4, 29, 6                                  # trajectories, steps, actions
pi = pi_tgt = mu = torch.full((E, T, A), 1 / A)     # current, slow-moving, and acting policies
q, g = torch.randn(E, T, A), torch.zeros(E, T, A)   # Retrace critic and memory
v = (pi * q).sum(-1)
adv = (q - v[..., None]) / 1.0                      # divide by running std of sampled advantages
a, cont = torch.randint(0, A, (E, T)), torch.ones(E, T)

logits = policy_target(pi, pi_tgt, mu, g, g, q, v, adv, a=a, cont=cont)
# train your policy toward softmax(logits) by cross-entropy, then add policy_gradient()
```

The same files include the memory (`g_target`, `g_value`, `g_loss`) and the policy-gradient term (`policy_gradient`). To try it inside PPO:

```bash
python ppo_bend.py CartPole-v1          # add --plain for ordinary PPO
```

## Results & verification

- **[`RESULTS.md`](RESULTS.md)**: per-game scores, ablations, and confidence intervals across MinAtar, Atari, and MuJoCo
- **Tests**: verify PyTorch/JAX parity, PPO-Bend, and the interactive browser demo locally:

```bash
python tests/test_disco_rule_jax.py    # PyTorch <-> JAX parity (values & gradients)
python tests/test_ppo_bend.py          # PPO-Bend unit tests + CartPole check
node demo/check.mjs                    # demo JS math vs. Python/JAX reference
```

## Credits

Disco103 is the work of Oh et al., *Discovering state-of-the-art reinforcement learning algorithms*, Nature 2025. Related work: Lu et al., *Discovered Policy Optimisation* (NeurIPS 2022), and Goldie et al., *How Should We Meta-Learn Reinforcement Learning Algorithms?* (2025).

DeepMind releases the [`disco_rl`](https://github.com/google-deepmind/disco_rl) software under Apache 2.0 and its other materials under CC BY 4.0. [`demo/index.html`](demo/index.html) contains the network's policy-target weights, with attribution. Code in this repository is released under the [Apache 2.0 License](LICENSE). This is not an official Google product.
