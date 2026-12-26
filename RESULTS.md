[← Back to README](README.md) · [Interactive demo](https://sajayr.github.io/UnDisco/)

# Benchmark Results

Per-game numbers, ablations, and 95% bootstrap confidence intervals backing [README.md](README.md). Unless noted otherwise, returns are training returns averaged over the final 10% of training, ± one standard error across held-out seeds. `*` marks rows whose 95% bootstrap interval for the difference to tuned PPO excludes zero; bold marks the highest mean in each column.

## 1. Offline fit and direct network sweeps

Held-out KL ratio `KL(network target ‖ formula target) / KL(network target ‖ current policy)` on learned stages (`0.00` = exact copy, `1.00` = no update):

| Fit | Space Inv. (4) | CartPole (2) | Asterix (5) | Seaquest (6) | Nav 9 (9) | Nav 18 (18) | Catch (3) | Breakout (4) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Joint fit (all 8 envs) | 0.09 | 0.11 | 0.12 | 0.14 | 0.15 | 0.20 | 0.35 | 0.43 |
| Fitted on 2–4 actions only (zero-shot) | — | — | 0.15 | 0.19 | 0.27 | 0.31 | — | — |

Direct counterfactual sweeps on the unmodified Disco103 meta-network across logged states:

- **Input sensitivity** (`7,543` states; `4,575` undecided): sweeping each signal across its full range shifts target policy probability by a median of **1.0%** for sampled return (`2.5%` on undecided states, `58%` upward), **27%** for critic `Q`, and **45%** for learned memory `g` (both `100%` consistent).
- **Asymmetric hinge** (`1,813` states): steeper below the bar in **93.8%** of states; median slope **3.06** below the bar vs. **1.42** above (formula: **3.18** vs. **0.80**).
- **Bar vs. state value**: rank correlation between the bar and critic `V` is **0.77** across all states (near zero in Asterix, where `g` drives the bar instead).

## 2. Early-training stall fix (one-line PG)

Small-scale tasks (256-unit MLP torso, 64-unit model). On the 9-action grid world (`nav9`, 139k steps, 4 seeds, replay ratio 32), final return rises from **0.23 ± 0.00** (Disco103) to **0.99 ± 0.00** (Disco103 + PG) and **0.98 ± 0.00** (formula + PG, no meta-network).

Median updates to solve across replay ratios (8 seeds; fixed learning rate `1e-2` on Catch, `1e-3` on CartPole):

| Rule | Catch (RR 1 / 4 / 8) | CartPole (RR 1 / 4 / 8) |
|---|---|---|
| Disco103 | 483 / 466 / 459 | 1,377 / 1,628 / 1,600 |
| Disco103 + PG | 172 / 164 / 174 | 670 / 753 / 754 |
| Formula + PG (no network) | 119 / 147 / 154 | 580 / 474 / 742 |
| Muesli | 108 / 153 / 171 | 624 / 726 / 757 |

## 3. Sticky MinAtar (ConvNet, 1M steps, 8 seeds)

Small ConvNet torso (16 filters of 3×3 + 512-unit dense layer), MinAtar with sticky actions (0.1), 1M environment steps, 8 held-out seeds. PPO and PPO-Bend tuned per game on separate dev seeds; replay-based rules tuned at constant LR (replay ratio 8).

| Method | Breakout | Space Invaders | Asterix | Freeway | Seaquest | Share of PPO |
|---|---|---|---|---|---|---|
| PPO, tuned | 19.7 ± 0.8 | 101 ± 2 | 8.6 ± 0.5 | 60.0 ± 0.3 | 5.9 ± 0.2 | 1.00 |
| **PPO-Bend** | 19.8 ± 1.2 | 102 ± 3 | 12.4 ± 0.4* | **62.1 ± 0.2*** | **16.1 ± 2.8*** | **1.44 [1.26, 1.62]** |
| PPO-Bend, one-sided (post-hoc) | 20.8 ± 1.2 | **107 ± 3** | 15.2 ± 0.8* | 61.9 ± 0.5* | 7.5 ± 1.9 | 1.23 [1.13, 1.38] |
| PPO steered to PPO-Bend's entropy | **21.2 ± 0.6** | 105 ± 3 | 8.9 ± 0.4 | 59.8 ± 0.5 | 6.9 ± 1.1 | 1.06 [0.99, 1.14] |
| Formula + PG (no network) | 10.6 ± 0.9* | 75 ± 3* | **15.5 ± 0.6*** | 43.1 ± 6.8* | 3.1 ± 0.1* | 0.86 [0.79, 0.93] |
| Disco103 + PG | 8.3 ± 0.6* | 55 ± 3* | 15.3 ± 1.5* | 25.2 ± 1.6* | 1.6 ± 0.1* | 0.69 [0.61, 0.77] |
| Disco103 | 6.2 ± 0.4* | 36 ± 2* | 1.4 ± 0.3* | 33.1 ± 2.7* | 1.2 ± 0.1* | 0.32 [0.30, 0.34] |

- Direct ratio of PPO-Bend vs. entropy-matched PPO: **1.34 [1.16, 1.58]**.
- Direct ratio of Formula + PG vs. Disco103 + PG: **1.44 [1.30, 1.60]** (**1.24 [1.06, 1.48]** if both run with untuned linear LR annealing).
- Gains are concentrated on Seaquest (5/8 seeds reach 18–25; 3/8 stay at 7) and Asterix; the straight-line control was not rerun on ConvNets.

## 4. Sticky MinAtar (MLP and ablations, 1M steps, 8 seeds)

Two-layer 512-unit MLP, sticky actions (0.1), 1M environment steps, 8 held-out seeds. Every main arm tuned per game over LR, entropy bonus, constant vs. linear-annealed LR, and clipped vs. unclipped value loss. Fixed-bar, memory-free, and one-sided ablations ran at PPO-Bend's tuned settings.

| Method | Breakout | Space Invaders | Asterix | Freeway | Seaquest | Share of PPO |
|---|---|---|---|---|---|---|
| PPO, tuned | **20.2 ± 0.7** | 63.7 ± 3.6 | 2.12 ± 0.10 | 39.0 ± 5.6 | 4.6 ± 0.7 | 1.00 |
| **PPO-Bend** | 18.4 ± 0.5* | 79.1 ± 3.7* | 2.43 ± 0.07* | 45.9 ± 1.0 | 6.7 ± 1.9 | **1.19 [1.04, 1.43]** |
| PPO-Bend, one-sided (post-hoc) | 18.8 ± 0.8 | 82.5 ± 4.8* | 2.37 ± 0.10* | 37.4 ± 5.4 | **9.4 ± 1.6*** | 1.27 [1.11, 1.51] |
| PPO-Bend, straight line (no bend) | 14.7 ± 0.4* | 75.5 ± 2.8* | 1.97 ± 0.13 | **46.0 ± 0.5*** | 9.1 ± 1.5* | 1.20 [1.05, 1.43] |
| PPO-Bend, bar fixed | 6.9 ± 0.5* | **82.7 ± 4.4*** | **2.89 ± 0.62** | 25.0 ± 4.3* | 4.4 ± 1.1 | 0.92 [0.78, 1.11] |
| PPO-Bend, without memory `g` | 17.7 ± 0.4* | 46.4 ± 2.1* | 1.74 ± 0.03* | 37.8 ± 0.4 | 0.9 ± 0.0* | 0.72 [0.67, 0.81] |
| Extra Q/`g` heads trained, rule off | 18.2 ± 0.6* | 77.0 ± 3.4* | 2.20 ± 0.09 | 42.2 ± 0.9 | 3.9 ± 0.6 | 1.02 [0.93, 1.15] |
| PPO steered to PPO-Bend's entropy | 19.3 ± 0.7 | 67.2 ± 4.4 | 2.06 ± 0.05 | 26.3 ± 7.8 | 4.1 ± 0.6 | 0.91 [0.81, 1.05] |
| 3-line advantage bend, moving bar | 19.1 ± 0.4 | 65.2 ± 3.6 | 2.13 ± 0.05 | 36.6 ± 0.5 | 3.1 ± 0.8 | 0.92 [0.84, 1.04] |
| 3-line advantage bend, reversed bar | 18.9 ± 0.5 | 60.6 ± 1.5 | 2.17 ± 0.04 | 32.4 ± 7.1 | 3.6 ± 0.4 | 0.90 [0.81, 1.03] |
| 3-line advantage bend, fixed bar | 17.5 ± 0.7* | 61.0 ± 2.5 | 2.12 ± 0.06 | 22.5 ± 8.5 | 2.5 ± 0.5* | 0.79 [0.69, 0.91] |

- Direct PPO-Bend vs. straight-line ratio: **1.05 [0.97, 1.17]**; moving bar vs. fixed bar: **1.56 [1.36, 1.92]**.
- **Standalone PyTorch check** ([ppo_bend.py](ppo_bend.py), 8 seeds each): Breakout `17.3 ± 0.7` vs. PPO `18.6 ± 0.7` (`-1.3 [-3.1, 0.4]`); Space Invaders `67.3 ± 5.1` vs. PPO `62.8 ± 2.8` (`+4.5 [-5.9, 15.6]`).
- **Standalone replay-based MLPs** (512/128, sticky MinAtar, 1M steps, 6 seeds): per-game tuned Formula + PG (`15.6, 53.9, 1.49, 17.8, 0.83`) scores **1.12 [1.04, 1.21]** of Disco103 + PG (`11.2, 60.5, 0.92, 27.7, 0.77`); plain Disco103 scores `10.8, 59.6, 0.62, 19.7, 0.71`.

## 5. Pixel Atari (4M frames, Nature ConvNet)

84×84×4 grayscale frames, sticky actions (0.25), 1M agent steps (4M frames). One LR and entropy bonus per PPO method tuned jointly across all three games on 2 dev seeds with linear LR annealing. Finals: 4 fresh seeds for PPO variants, 3 untuned annealed-LR seeds for replay-based rules.

| Method | Breakout | Space Invaders | Seaquest | Share of PPO |
|---|---|---|---|---|
| PPO, tuned | 20.4 ± 1.8 | **393 ± 18** | 904 ± 128 | 1.00 |
| **PPO-Bend** | 25.5 ± 1.4* | 370 ± 14 | 915 ± 154 | **1.07 [0.94, 1.24]** |
| PPO-Bend, one-sided (post-hoc) | 26.6 ± 4.0 | 388 ± 29 | **1501 ± 51*** | 1.32 [1.14, 1.53] |
| PPO steered to PPO-Bend's entropy | 22.5 ± 4.6 | 350 ± 29 | 841 ± 28 | 0.98 [0.82, 1.15] |
| Formula + PG (no network) | **36.1 ± 7.2*** | 227 ± 35* | 406 ± 35* | 0.93 [0.74, 1.17] |
| Disco103 + PG | 24.4 ± 4.2 | 381 ± 38 | 410 ± 46* | 0.87 [0.73, 1.02] |
| Disco103 | 5.4 ± 1.5* | 271 ± 0* | 433 ± 29* | 0.48 [0.42, 0.54] |

At PPO's default published Atari settings (`lr = 2.5e-4`, `ent = 0.01`, no retuning), PPO-Bend drops to **0.85 [0.76, 1.01]** (Breakout `20.4`, Space Invaders `267` vs. `343`, Seaquest `488` vs. `771`).

## 6. Continuous control (MuJoCo v5, 1M steps, 8 seeds)

Gymnasium MuJoCo v5, 1M steps, 8 held-out seeds, one LR per method tuned across all four tasks on separate dev seeds. Sampled-action PPO-Bend evaluates the executed action plus 15 policy samples per step.

| Method | HalfCheetah | Hopper | Walker2d | Ant | Share of PPO |
|---|---|---|---|---|---|
| **PPO, tuned** | 2052 ± 265 | **2617 ± 97** | 3202 ± 330 | **564 ± 72** | **1.00** |
| 3-line advantage bend, fixed bar | 2504 ± 373 | 2248 ± 141* | 3020 ± 274 | 441 ± 59 | 0.95 [0.83, 1.12] |
| PPO steered to PPO-Bend's entropy | 2329 ± 357 | 2450 ± 55 | **3365 ± 278** | 296 ± 38* | 0.91 [0.80, 1.06] |
| PPO-Bend (16 sampled actions) | 2261 ± 341 | 1775 ± 357* | 2856 ± 346 | 243 ± 54* | 0.78 [0.65, 0.94] |
| PPO-Bend (16 sampled, fixed bar) | **2600 ± 462** | 1394 ± 343* | 2186 ± 204* | 94 ± 41* | 0.66 [0.53, 0.83] |
| 3-line advantage bend, reversed bar | 2042 ± 294 | 2337 ± 153 | 1915 ± 443* | 44 ± 9* | 0.64 [0.54, 0.77] |
| 3-line advantage bend, moving bar | 1907 ± 206 | 2538 ± 240 | 1305 ± 153* | 57 ± 11* | 0.60 [0.52, 0.70] |

## 7. Notes on methodology

- **Frozen constants:** All 19 fitted constants in [disco_rule.py](disco_rule.py), [disco_rule_jax.py](disco_rule_jax.py), and [ppo_bend.py](ppo_bend.py) come unchanged from the offline imitation fit to Disco103 (never tuned for downstream PPO return). Only PPO-Bend's auxiliary cross-entropy weight (`0.3`) was chosen on MinAtar dev seeds.
- **Bootstrap intervals:** `Share of PPO` is the unweighted mean across games of `method_mean / ppo_mean`, with 95% intervals from 20,000 independent seed resamples per arm and game (uncorrected for multiple comparisons).
- **Parity checks:** Every optimized JAX/PyTorch trainer was verified against its unoptimized reference on single-step weight parity (`≤ 7.2e-6` in float32, or `≤ 6.1e-14` in float64 where float32 near-zero Adam gradients amplified rounding), and the PyTorch replay learner matched DeepMind's official JAX learner within `1.3 SE` across 8 Catch/CartPole comparisons.
- **Verification:** Run `python tests/test_disco_rule_jax.py`, `python tests/test_ppo_bend.py`, and `node demo/check.mjs` to check PyTorch/JAX numerical parity, PPO-Bend behavior, and the interactive demo against precomputed Python/JAX reference outputs.
