# Weight-space RL on MuJoCo

A language model reads episodes and writes new weights for a small policy network, with no gradients.
This folder compares that with PPO and behaviour cloning.

**Status: paused, to save API cost.** The free baselines have run. The language-model runs have **not**
been run with a real model, so there are no weight-space results. See [Conclusion](#conclusion).

## Files

| File | What it does | Calls the API? |
|---|---|---|
| `weight_space_colab.ipynb` | Colab notebook: baselines, weight editing, videos, saved results | Only the weight-editing cell |
| `wsrl.py` | The code the notebook contains | Only the `llm` methods |
| `bc_sb3.py` | Behaviour cloning from the HW1 experts, then PPO | No |
| `bc_small.py` | 32-unit Hopper clone that PPO and weight space can both start from | No |
| `experts.py` | Experts for DAgger, tested on full episodes | No |

## Baselines from Colab (one seed, 20 test episodes)

| Task | Random search, 32 episodes: score / distance (m) | PPO, 32 episodes | PPO, 1M steps |
|---|---|---|---|
| Hopper | 919 / 0.2 | 79 / 0.2 | 888 / 4.9 |
| HalfCheetah | 32 / 3 | 477 / 43 | 1336 / 84 |
| Walker2d | -2 / -0.5 | 33 / -1.0 | 2406 / 13 |
| Ant | 382 / 1.0 | 984 / 0.2 | 2646 / 93 |

Judge by distance as well as score: staying upright earns points without moving.

## Issues to settle before comparing PPO with weight space

1. The weight-space policy uses `tanh` on its output; PPO clips. `bc_small.py` uses clipping.
2. The 32-unit clone falls in all 20 test episodes.
3. It is fragile: random noise of 0.1 on every weight stops it walking.
4. Some clone weights reach 25, but model edits are limited to 20.
5. The model sees a summary and a few sampled steps; PPO learns from every step.
6. The model is told the task and joint names; PPO is not.

Repeat each comparison at least 5 times.

## Experts for DAgger

Each was tested on 20 episodes (`python experts.py test`, results in `experts/manifest.json`).

| Task | Source | Full-length episodes | Distance (m) |
|---|---|---|---|
| Hopper-v5 | HW1 expert file | 20 / 20 | 21.8 |
| HalfCheetah-v5 | HW1 expert file | 20 / 20 | 221.0 |
| Ant-v4 | HW1 expert file | 20 / 20 | 205.2 |
| InvertedPendulum-v5 | PPO | 20 / 20 | - |
| Walker2d-v5 | PPO from the behaviour clone | **18 / 20** | 32.5 |

Walker2d missed the target of 20 / 20, although the chosen checkpoint passed 50 / 50 validation episodes.

## Conclusion

It is unclear whether weight-space editing can make it into production, and nothing here tests it with a
real model. The narrower use that looks plausible is **repairing an existing small controller** when each
real trial is expensive: test every edit in simulation first and keep the old weights to roll back to.
[One study of robot policies](https://arxiv.org/abs/2612.14417) points that way, though it is not proof
that it works in production. To be worth using, it should beat random search and a tuned PPO or DAgger fix
on the same trials, over many repeats.
