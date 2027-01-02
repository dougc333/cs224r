# Videos

Each video is **one** test episode. Scores and distances below are averages over 20 episodes, one seed.
None of these is a language-model weight-space run; none of those has been run.

## Colab baselines (this folder)

PPO and random search here start from random weights.

| Task | Random search, 32 episodes | PPO, 32 episodes | PPO, 1M steps |
|---|---|---|---|
| Hopper | [video](Hopper-v5_random_seed0.mp4): score 919, 0.2 m | [video](Hopper-v5_ppo32_seed0.mp4): 79, 0.2 m | [video](Hopper-v5_ppo_long_seed0.mp4): 888, 4.9 m |
| HalfCheetah | [video](HalfCheetah-v5_random_seed0.mp4): 32, 3 m | [video](HalfCheetah-v5_ppo32_seed0.mp4): 477, 43 m | [video](HalfCheetah-v5_ppo_long_seed0.mp4): 1336, 84 m |
| Walker2d | [video](Walker2d-v5_random_seed0.mp4): -2, -0.5 m | [video](Walker2d-v5_ppo32_seed0.mp4): 33, -1.0 m | [video](Walker2d-v5_ppo_long_seed0.mp4): 2406, 13 m |
| Ant | [video](Ant-v5_random_seed0.mp4): 382, 1.0 m | [video](Ant-v5_ppo32_seed0.mp4): 984, 0.2 m | [video](Ant-v5_ppo_long_seed0.mp4): 2646, 93 m |

## Behaviour cloning, then PPO (run on a Mac)

These are in [`../bc_runs/video_weightspace/`](../bc_runs/video_weightspace/). Ant uses `Ant-v4`.

| Task | Cloning only: full episodes, distance | Cloning, then 1M PPO steps |
|---|---|---|
| Hopper | [video](../bc_runs/video_weightspace/Hopper_bc.mp4): 25%, 13 m | [video](../bc_runs/video_weightspace/Hopper_ppo.mp4): 95%, 21 m |
| HalfCheetah | [video](../bc_runs/video_weightspace/HalfCheetah_bc.mp4): 100%, 223 m | [video](../bc_runs/video_weightspace/HalfCheetah_ppo.mp4): 100%, 244 m |
| Walker2d | [video](../bc_runs/video_weightspace/Walker2d_bc.mp4): 90%, 31 m | [video](../bc_runs/video_weightspace/Walker2d_ppo.mp4): 80%, 28 m |
| Ant | [video](../bc_runs/video_weightspace/Ant_bc.mp4): 100%, 203 m | [video](../bc_runs/video_weightspace/Ant_ppo.mp4): 85%, 205 m |
