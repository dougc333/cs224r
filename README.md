# 2025 CS224r 
This was the start of where LLMs could generate single shot long horizon python code error free. A year earlier you had to write your own code and the focus was on implementing PPO and the various RL algorithms to understand the tradeoffs. FF to 2026 and the content of the projects has progressed past 2025 levels. 

Made some modficications
1) added a section on Imitation Learning/Behavior cloning
2) Use SB3 to train IL/BC using A100. End of 2026 A100s are not available from Colab; defaults to L4.
3) Mujoco stick figure robot control
4) Mujoco/MPC control, this was amazing. A hand derived Linear algebra linear control solution to a nonlinear control problem. Landmark project.
5) Atari Games: a review of RL for controlling Atari games.



This was at point where LLMs could write code in a single shot and it worked. These assignments are done on colab GPUs when a A100 was available when you requested it. In 2026 when you request a colab A100 on Pro+ you are downgraded to a L4. A100 and G4 and H100 are in such high demand. 

The assignemnt can be done on a colab A100. You dont need AWS resources.

Click a GIF to open the original video. Longer clips are sped up, as noted under each one.

- [Homework 1: Imitation Learning](#homework-1-imitation-learning)
- [Homework 2: Online Reinforcement Learning](#homework-2-online-reinforcement-learning)
- [Homework 3: Offline Reinforcement Learning](#homework-3-offline-reinforcement-learning)
  - [IQL mazes](#iql-mazes)
- [Homework 4: Goal-Conditioned and Meta RL](#homework-4-goal-conditioned-and-meta-rl)

## Homework 1: Imitation Learning

Uses mujoco stick figures and behavior cloning as a start point for RL algorithms to get the stick figures to walk. Start with mujoco ant. Use colab to see how RL trajectories converge and enable the stick figure to walk foward. Ant is stable at t=0. Other stick figures like humanoid are not stable at t=0. There are repos of these working in huggingface but no way to tell which model is more stable than others. 

use stable baselines; SB3

### Expert, behavior cloning and DAgger

<table>
<tr><td align="center"><a href="hw1/videos_expert/expert-episode-0.mp4"><img src="gifs/hw1/expert.gif" width="180" alt="Expert"></a><br><sub>Expert (6x speed)</sub></td><td align="center"><a href="hw1/videos_bc/bc-episode-0.mp4"><img src="gifs/hw1/bc.gif" width="180" alt="Behavior cloning"></a><br><sub>Behavior cloning (6x speed)</sub></td><td align="center"><a href="hw1/videos_dagger/dagger-episode-0.mp4"><img src="gifs/hw1/dagger.gif" width="180" alt="DAgger"></a><br><sub>DAgger (6x speed)</sub></td></tr>
<tr><td align="center"><a href="hw1/videos/replay0.mp4"><img src="gifs/hw1/replay0.gif" width="180" alt="Expert data, replay 0"></a><br><sub>Expert data, replay 0 (4x speed)</sub></td><td align="center"><a href="hw1/videos/replay1.mp4"><img src="gifs/hw1/replay1.gif" width="180" alt="Expert data, replay 1"></a><br><sub>Expert data, replay 1 (4x speed)</sub></td></tr>
</table>

### Ant trained with PPO

<table>
<tr><td align="center"><a href="other_hw1_videos/4m_8_cores_ant.mp4"><img src="hw1_videos/4m_8_cores_ant.gif" width="180" alt="4M steps, 8 cores"></a><br><sub>4M steps, 8 cores</sub></td><td align="center"><a href="other_hw1_videos/40k_8_cores_ant.mp4"><img src="gifs/hw1/ant_40k.gif" width="180" alt="40k steps, 8 cores"></a><br><sub>40k steps, 8 cores</sub></td><td align="center"><a href="other_hw1_videos/8_cores_ant.mp4"><img src="gifs/hw1/ant_8_cores.gif" width="180" alt="8 cores"></a><br><sub>8 cores (4x speed)</sub></td><td align="center"><a href="other_hw1_videos/300iterations_ent_coef_01_ant.mp4"><img src="gifs/hw1/ant_300_iterations.gif" width="180" alt="300 iterations, entropy 0.01"></a><br><sub>300 iterations, entropy 0.01 (4x speed)</sub></td></tr>
<tr><td align="center"><a href="hw1/videos/150iterations_ant.mp4"><img src="gifs/hw1/ant_150_iterations.gif" width="180" alt="150 iterations"></a><br><sub>150 iterations (4x speed)</sub></td><td align="center"><a href="other_hw1_videos/ant_flipover.mp4"><img src="gifs/hw1/ant_flipover.gif" width="180" alt="Flips over"></a><br><sub>Flips over (4x speed)</sub></td><td align="center"><a href="other_hw1_videos/ant_deadleg.mp4"><img src="gifs/hw1/ant_deadleg.gif" width="180" alt="Dead leg"></a><br><sub>Dead leg (4x speed)</sub></td><td align="center"><a href="hw1/videos/ant_deadleg.mp4"><img src="gifs/hw1/ant_deadleg_short.gif" width="180" alt="Dead leg, short run"></a><br><sub>Dead leg, short run</sub></td></tr>
</table>

### Hopper

<table>
<tr><td align="center"><a href="other_hw1_videos/hopper.mp4"><img src="gifs/hw1/hopper.gif" width="180" alt="hopper"></a><br><sub>hopper</sub></td><td align="center"><a href="other_hw1_videos/hopper%20%281%29.mp4"><img src="gifs/hw1/hopper_1.gif" width="180" alt="hopper (1)"></a><br><sub>hopper (1)</sub></td><td align="center"><a href="hw1/videos/retest_t524288.mp4"><img src="gifs/hw1/hopper_retest.gif" width="180" alt="Retest at 524,288 steps"></a><br><sub>Retest at 524,288 steps</sub></td><td align="center"><a href="hw1/videos/final.mp4"><img src="gifs/hw1/hopper_final_0.gif" width="180" alt="final"></a><br><sub>final</sub></td></tr>
<tr><td align="center"><a href="hw1/videos/final%20%281%29.mp4"><img src="gifs/hw1/hopper_final_1.gif" width="180" alt="final (1)"></a><br><sub>final (1)</sub></td><td align="center"><a href="hw1/videos/final%20%282%29.mp4"><img src="gifs/hw1/hopper_final_2.gif" width="180" alt="final (2)"></a><br><sub>final (2)</sub></td><td align="center"><a href="hw1/videos/final%20%283%29.mp4"><img src="gifs/hw1/hopper_final_3.gif" width="180" alt="final (3)"></a><br><sub>final (3)</sub></td><td align="center"><a href="hw1/videos/final%20%284%29.mp4"><img src="gifs/hw1/hopper_final_4.gif" width="180" alt="final (4)"></a><br><sub>final (4)</sub></td></tr>
<tr><td align="center"><a href="hw1/videos/final%20%285%29.mp4"><img src="gifs/hw1/hopper_final_5.gif" width="180" alt="final (5)"></a><br><sub>final (5)</sub></td></tr>
</table>

<details>
<summary>Ant hyperparameter search (9 trials)</summary>

<table>
<tr><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial01_lr3e-04_w64-episode-0%20%281%29.mp4"><img src="gifs/hw1/trial01.gif" width="180" alt="Trial 1: lr 3e-04, width 64"></a><br><sub>Trial 1: lr 3e-04, width 64</sub></td><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial02_lr3e-05_w64-episode-0.mp4"><img src="gifs/hw1/trial02.gif" width="180" alt="Trial 2: lr 3e-05, width 64"></a><br><sub>Trial 2: lr 3e-05, width 64 (6x speed)</sub></td><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial03_lr3e-05_w32-episode-0.mp4"><img src="gifs/hw1/trial03.gif" width="180" alt="Trial 3: lr 3e-05, width 32"></a><br><sub>Trial 3: lr 3e-05, width 32 (6x speed)</sub></td><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial04_lr3e-04_w32-episode-0.mp4"><img src="gifs/hw1/trial04.gif" width="180" alt="Trial 4: lr 3e-04, width 32"></a><br><sub>Trial 4: lr 3e-04, width 32</sub></td></tr>
<tr><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial05_lr3e-05_w32-episode-0.mp4"><img src="gifs/hw1/trial05.gif" width="180" alt="Trial 5: lr 3e-05, width 32"></a><br><sub>Trial 5: lr 3e-05, width 32 (6x speed)</sub></td><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial06_lr3e-04_w64-episode-0.mp4"><img src="gifs/hw1/trial06.gif" width="180" alt="Trial 6: lr 3e-04, width 64"></a><br><sub>Trial 6: lr 3e-04, width 64 (6x speed)</sub></td><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial07_lr3e-05_w32-episode-0.mp4"><img src="gifs/hw1/trial07.gif" width="180" alt="Trial 7: lr 3e-05, width 32"></a><br><sub>Trial 7: lr 3e-05, width 32 (6x speed)</sub></td><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial08_lr3e-05_w64-episode-0.mp4"><img src="gifs/hw1/trial08.gif" width="180" alt="Trial 8: lr 3e-05, width 64"></a><br><sub>Trial 8: lr 3e-05, width 64 (2x speed)</sub></td></tr>
<tr><td align="center"><a href="hw1/videos_param_optimization_pomdp/trial09_lr3e-05_w32-episode-0.mp4"><img src="gifs/hw1/trial09.gif" width="180" alt="Trial 9: lr 3e-05, width 32"></a><br><sub>Trial 9: lr 3e-05, width 32 (6x speed)</sub></td></tr>
</table>

</details>

<details>
<summary>Looking inside the Ant network (7 videos)</summary>

<table>
<tr><td align="center"><a href="hw1/videos_heatmap/ant_ppo_mlp16_heatmaps.mp4"><img src="gifs/hw1/heatmap_mlp16.gif" width="240" alt="Heatmaps, MLP 16"></a><br><sub>Heatmaps, MLP 16</sub></td><td align="center"><a href="hw1/videos_heatmap/ant_ppo_mlp32_heatmaps.mp4"><img src="gifs/hw1/heatmap_mlp32.gif" width="240" alt="Heatmaps, MLP 32"></a><br><sub>Heatmaps, MLP 32</sub></td><td align="center"><a href="hw1/videos_heatmap/ant_ppo_mlp64_heatmaps.mp4"><img src="gifs/hw1/heatmap_mlp64.gif" width="240" alt="Heatmaps, MLP 64"></a><br><sub>Heatmaps, MLP 64</sub></td></tr>
<tr><td align="center"><a href="hw1/videos_heatmap/ant_metrics_overlay.mp4"><img src="gifs/hw1/metrics_overlay.gif" width="240" alt="Neuron metrics"></a><br><sub>Neuron metrics</sub></td><td align="center"><a href="hw1_videos/ant_layout_diagnostic.mp4"><img src="gifs/hw1/diagnostic_layout.gif" width="240" alt="Layout diagnostic"></a><br><sub>Layout diagnostic (3x speed)</sub></td><td align="center"><a href="hw1_videos/ant_side_by_side.mp4"><img src="gifs/hw1/diagnostic_side_by_side.gif" width="240" alt="Side by side diagnostic"></a><br><sub>Side by side diagnostic (3x speed)</sub></td></tr>
<tr><td align="center"><a href="hw1_videos/ant_mini_diagnostic.mp4"><img src="gifs/hw1/diagnostic_mini.gif" width="240" alt="Mini diagnostic"></a><br><sub>Mini diagnostic (2x speed)</sub></td><td align="center"><a href="hw1_videos/ant_training_diagnostic%20%281%29.mp4"><img src="gifs/hw1/diagnostic_training.gif" width="240" alt="Training diagnostic"></a><br><sub>Training diagnostic (3x speed)</sub></td></tr>
</table>

</details>

<details>
<summary>CartPole topology and trajectory probabilities</summary>

<table>
<tr><td align="center"><a href="hw1/videos/cartpole_topo_signature.mp4"><img src="gifs/hw1/cartpole_topology.gif" width="300" alt="CartPole topology signature"></a><br><sub>CartPole topology signature</sub></td><td align="center"><a href="hw1/videos/trajectory_probabilities.mp4"><img src="gifs/hw1/trajectory_probabilities.gif" width="300" alt="Trajectory probabilities"></a><br><sub>Trajectory probabilities</sub></td></tr>
</table>

</details>

## Homework 2: Online Reinforcement Learning

### Problem 1: Mujoco-MPC reward functions

This is a variant of mujoco where the behavior cloning start point isnt from observations but a linear solution of the control problem. Stunning work and won awards. Has to be recompiled and a switch changed to work on macbook. Can get Quadruped to walk in circles after changing parameters. Levine in old videos does a derviation of LQR. Use MujocoMPC and set the constants to get the quadruped to walk in left circles or red circles. Unless you do the LQR derivation this assignment not relevant.

<table>
<tr><td align="center"><a href="hw2/mujoco_mpc/videos/part1.avi"><img src="hw2/mujoco_mpc/videos/part1.gif" width="380" alt="Part 1: quadruped, target behavior"></a><br><sub>Part 1: quadruped, target behavior</sub></td><td align="center"><a href="hw2/mujoco_mpc/videos/part2a.avi"><img src="hw2/mujoco_mpc/videos/part2a.gif" width="380" alt="Part 2a: hand, w = 20, 3, 10, 0.1"></a><br><sub>Part 2a: hand, w = 20, 3, 10, 0.1</sub></td></tr>
<tr><td align="center"><a href="hw2/mujoco_mpc/videos/part2b.avi"><img src="hw2/mujoco_mpc/videos/part2b.gif" width="380" alt="Part 2b: hand, w = 20, 3, 10, 1"></a><br><sub>Part 2b: hand, w = 20, 3, 10, 1</sub></td><td align="center"><a href="hw2/mujoco_mpc/videos/part2c.avi"><img src="hw2/mujoco_mpc/videos/part2c.gif" width="380" alt="Part 2c: hand, w = 0, 0, 0, 1"></a><br><sub>Part 2c: hand, w = 0, 0, 0, 1</sub></td></tr>
</table>

<details>
<summary>My quadruped reward experiments (8 videos)</summary>

Weights are w0 (height), w1 (position), w2 (speed) and w3 (direction), as written in the file names.

<table>
<tr><td align="center"><a href="hw2/mujoco_mpc/videos/output1.mp4"><img src="gifs/hw2/quad_output1.gif" width="240" alt="output1"></a><br><sub>output1</sub></td><td align="center"><a href="hw2/mujoco_mpc/videos/output_w0_20_w1_3_w2_0.5_w3_0.mp4"><img src="gifs/hw2/quad_20_3_05_0.gif" width="240" alt="w 20, 3, 0.5, 0"></a><br><sub>w 20, 3, 0.5, 0</sub></td><td align="center"><a href="hw2/mujoco_mpc/videos/output_w0_80_w1_25_w2_001_w3_3.mp4"><img src="gifs/hw2/quad_80_25_001_3.gif" width="240" alt="w 80, 25, 001, 3"></a><br><sub>w 80, 25, 001, 3</sub></td></tr>
<tr><td align="center"><a href="hw2/mujoco_mpc/videos/output_w1_24_w1_4_w2_3_w3_0.mp4"><img src="gifs/hw2/quad_24_4_3_0.gif" width="240" alt="w 24, 4, 3, 0"></a><br><sub>w 24, 4, 3, 0</sub></td><td align="center"><a href="hw2/output_w0_3.000000_w1_0.000000_w2_0.500000_w3_0.500000.mp4"><img src="gifs/hw2/quad_3_0_05_05.gif" width="240" alt="w 3, 0, 0.5, 0.5"></a><br><sub>w 3, 0, 0.5, 0.5</sub></td><td align="center"><a href="hw2_videos/output_w0_1_w1_1_w2_0.1_w3_0.5%20%281%29.mp4"><img src="gifs/hw2/quad_1_1_01_05.gif" width="240" alt="w 1, 1, 0.1, 0.5"></a><br><sub>w 1, 1, 0.1, 0.5</sub></td></tr>
<tr><td align="center"><a href="hw2/output%20%283%29.mp4"><img src="gifs/hw2/quad_output3.gif" width="240" alt="output (3)"></a><br><sub>output (3)</sub></td><td align="center"><a href="hw2_docs/2026-04-22_14-33-57.mp4"><img src="gifs/hw2/quad_recording.gif" width="240" alt="Screen recording, Apr 22"></a><br><sub>Screen recording, Apr 22</sub></td></tr>
</table>

</details>

### Problem 2: Sawyer robot, hammering a nail

Actor-critic with a sparse reward: 1.0 only when the nail is hammered in. Use SB3.

<table>
<tr><td align="center"><a href="hw2_videos/sawyer_clear.mp4"><img src="hw2_videos/sawyer_clear.gif" width="240" alt="Step 90,000"></a><br><sub>Step 90,000 (3x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/0.mp4"><img src="gifs/hw2/sawyer_000000.gif" width="240" alt="Step 0"></a><br><sub>Step 0 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/100000.mp4"><img src="gifs/hw2/sawyer_100000.gif" width="240" alt="Step 100,000"></a><br><sub>Step 100,000 (5x speed)</sub></td></tr>
</table>

<details>
<summary>All other checkpoints</summary>

<table>
<tr><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/10000.mp4"><img src="gifs/hw2/sawyer_010000.gif" width="180" alt="Step 10,000"></a><br><sub>Step 10,000 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/20000.mp4"><img src="gifs/hw2/sawyer_020000.gif" width="180" alt="Step 20,000"></a><br><sub>Step 20,000 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/30000.mp4"><img src="gifs/hw2/sawyer_030000.gif" width="180" alt="Step 30,000"></a><br><sub>Step 30,000 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/40000.mp4"><img src="gifs/hw2/sawyer_040000.gif" width="180" alt="Step 40,000"></a><br><sub>Step 40,000 (5x speed)</sub></td></tr>
<tr><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/50000.mp4"><img src="gifs/hw2/sawyer_050000.gif" width="180" alt="Step 50,000"></a><br><sub>Step 50,000 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/60000.mp4"><img src="gifs/hw2/sawyer_060000.gif" width="180" alt="Step 60,000"></a><br><sub>Step 60,000 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/70000.mp4"><img src="gifs/hw2/sawyer_070000.gif" width="180" alt="Step 70,000"></a><br><sub>Step 70,000 (5x speed)</sub></td><td align="center"><a href="hw2/ac/Logdir/run_040421_/eval_video/80000.mp4"><img src="gifs/hw2/sawyer_080000.gif" width="180" alt="Step 80,000"></a><br><sub>Step 80,000 (5x speed)</sub></td></tr>
<tr><td align="center"><a href="hw2_videos/sawyer.mp4"><img src="gifs/hw2/sawyer_lowres.gif" width="180" alt="Low resolution"></a><br><sub>Low resolution</sub></td></tr>
</table>

</details>

### Atari and CartPole: DQN and PPO

<table>
<tr><td align="center"><a href="hw2_videos/long_eval_session-episode-0.mp4"><img src="hw2_videos/long_eval_session-episode-0.gif" width="180" alt="Breakout, DQN"></a><br><sub>Breakout, DQN</sub></td><td align="center"><a href="hw2_videos/pong_ppo-step-0-to-step-5000.mp4"><img src="gifs/hw2/pong_ppo.gif" width="180" alt="Pong, PPO"></a><br><sub>Pong, PPO (21x speed)</sub></td><td align="center"><a href="hw3_videos/pong_step_500000.mp4"><img src="gifs/hw2/pong_500k.gif" width="180" alt="Pong, DQN, 500k steps"></a><br><sub>Pong, DQN, 500k steps (4x speed)</sub></td><td align="center"><a href="hw2_videos/pong_standard_eval.mp4"><img src="gifs/hw2/pong_standard.gif" width="180" alt="Pong, standard"></a><br><sub>Pong, standard (4x speed)</sub></td></tr>
<tr><td align="center"><a href="hw2_videos/pong_inverted_eval.mp4"><img src="gifs/hw2/pong_inverted.gif" width="180" alt="Pong, inverted"></a><br><sub>Pong, inverted (3x speed)</sub></td><td align="center"><a href="hw2_videos/space_invaders_double_dqn_eval.mp4"><img src="gifs/hw2/space_invaders_ddqn.gif" width="180" alt="Space Invaders, Double DQN"></a><br><sub>Space Invaders, Double DQN (6x speed)</sub></td><td align="center"><img src="gifs/hw2/space_invaders_sb3.gif" width="180" alt="Space Invaders, SB3 Zoo DQN"><br><sub>Space Invaders, SB3 Zoo DQN (4x speed)</sub></td><td align="center"><img src="gifs/hw2/breakout_short.gif" width="180" alt="Breakout, under 1 s"><br><sub>Breakout, under 1 s</sub></td></tr>
<tr><td align="center"><a href="hw2_videos/trained_agent-episode-0.mp4"><img src="gifs/hw2/cartpole_trained.gif" width="180" alt="CartPole, trained agent"></a><br><sub>CartPole, trained agent</sub></td></tr>
</table>

## Homework 3: Offline Reinforcement Learning

### Implicit Q-Learning and Conservative Q-Learning

Uses a replay buffer and have a mujoco ant walk through the maze in Point Mass environment.

#### IQL mazes

Pointmass mazes, solved with the IQL agent in [`hw3_code_iql`](hw3_code_iql). The blue dot is the agent and the green circle is the goal. Each GIF shows the policy before training, after 5,000 steps and after 50,000 steps.

**Easy maze**

<img src="gifs/hw3/pointmass_easy.gif" width="700" alt="Pointmass Easy maze, IQL agent before, during and after training">

**Medium maze**

<img src="gifs/hw3/pointmass_medium.gif" width="700" alt="Pointmass Medium maze, IQL agent before, during and after training">

| Reached the goal, out of 200 runs | Untrained | 5,000 steps | 10,000 steps | 50,000 steps |
| --- | --- | --- | --- | --- |
| Easy | 1% | 22.5% | 98.5% | 100% |
| Medium | 8% | 1% | 25% | 100% |

One training run per maze, with the homework settings: RND exploration, expectile 0.8, `awac_lambda` 1. To make them again:

```
cd hw3_code_iql
pip install -r requirements.txt
python pointmass_gif.py --env PointmassMedium-v0 --out pointmass_medium.gif
```

### Memory tasks: PPO with an LSTM

<table>
<tr><td align="center"><a href="hw3_videos/banner_tmaze_cnn_lstm_greedy.mp4"><img src="gifs/hw3/tmaze_banner_lstm.gif" width="180" alt="T-maze with banner, CNN + LSTM"></a><br><sub>T-maze with banner, CNN + LSTM</sub></td><td align="center"><a href="hw3_videos/banner_tmaze_cnn_only_greedy.mp4"><img src="gifs/hw3/tmaze_banner_cnn.gif" width="180" alt="T-maze with banner, CNN only"></a><br><sub>T-maze with banner, CNN only</sub></td><td align="center"><a href="hw3_videos/image_tmaze_cnn_lstm_greedy.mp4"><img src="gifs/hw3/tmaze_image_lstm.gif" width="180" alt="T-maze, CNN + LSTM"></a><br><sub>T-maze, CNN + LSTM</sub></td></tr>
<tr><td align="center"><a href="hw3_videos/image_dms_cnn_lstm_greedy.mp4"><img src="gifs/hw3/match_to_sample.gif" width="180" alt="Delayed match to sample"></a><br><sub>Delayed match to sample (2x speed)</sub></td><td align="center"><a href="hw3_videos/minigrid_memory_cnn_lstm_best.mp4"><img src="gifs/hw3/minigrid_memory.gif" width="180" alt="MiniGrid Memory, CNN + LSTM"></a><br><sub>MiniGrid Memory, CNN + LSTM</sub></td><td align="center"><a href="hw3_videos/doorkey_policy.mp4"><img src="gifs/hw3/minigrid_doorkey.gif" width="180" alt="MiniGrid DoorKey, PPO"></a><br><sub>MiniGrid DoorKey, PPO</sub></td></tr>
</table>

### RLlib

<table>
<tr><td align="center"><a href="hw3_rllib/trained_traffic_agent-episode-0.mp4"><img src="gifs/hw3/traffic.gif" width="180" alt="Traffic intersection"></a><br><sub>Traffic intersection</sub></td><td align="center"><a href="hw3_rllib/rl-video-episode-0.mp4"><img src="gifs/hw3/cartpole_rllib.gif" width="180" alt="CartPole"></a><br><sub>CartPole</sub></td><td align="center"><a href="hw1_videos/cartpole_eval-episode-0.mp4"><img src="gifs/hw3/cartpole_eval.gif" width="180" alt="CartPole, evaluation"></a><br><sub>CartPole, evaluation</sub></td></tr>
</table>

### MuJoCo Playground robots

<table>
<tr><td align="center"><a href="hw3_videos/unitree.mp4"><img src="gifs/hw3/unitree.gif" width="300" alt="Unitree humanoid"></a><br><sub>Unitree humanoid</sub></td><td align="center"><a href="hw3_videos/anymal_b.mp4"><img src="gifs/hw3/anymal_b.gif" width="300" alt="ANYmal B"></a><br><sub>ANYmal B</sub></td></tr>
</table>

## Weight-space RL on MuJoCo

A language model editing policy weights, compared with PPO and behaviour cloning. Free baselines have run; the language-model runs have not. Details and a Colab notebook are in [`weight_space/`](weight_space/).

## Homework 4: Goal-Conditioned and Meta RL

Modify an existing DQN, Deep Q network to be goal conditioned. Run DQN on 2 envs. Implement Hindsight Experience replay on top of DQN, and implement DREAM vs RL² for meta-RL on the bus gridworld.

### Part 1: Goal-Conditioned DQN + Hindsight Experience Replay (BitFlip) & Part 2: Meta-RL (DREAM vs RL²)

<table>
<tr>
  <td align="center"><a href="hw4/videos/bit_flip_her_comparison.mp4"><img src="gifs/hw4/bit_flip_her_comparison.gif" width="320" alt="BitFlip 15-bit: No Hindsight vs HER (Final)"></a><br><sub>BitFlip 15-bit: No Hindsight vs HER (Final)</sub></td>
  <td align="center"><a href="hw4/videos/dream_exploration_exploitation.mp4"><img src="gifs/hw4/dream_exploration_exploitation.gif" width="320" alt="DREAM Exploration and Exploitation (iter 6000)"></a><br><sub>DREAM: Exploration (left) &amp; Exploitation (right)</sub></td>
  <td align="center"><a href="hw4/videos/rl2_gridworld.mp4"><img src="gifs/hw4/rl2_gridworld.gif" width="190" alt="RL^2 Gridworld (iter 8000)"></a><br><sub>RL²: Exploration → Exploitation</sub></td>
</tr>
</table>

<img src="hw4/videos/hw4_plots.png" width="760" alt="CS224R HW4 Learning Curves: BitFlip HER (6, 15, 25 bits) and DREAM vs RL^2">

- **Part 1 (BitFlip):** `no_hindsight` solves 6 bits (`100%`) but fails completely on 15 and 25 bits (`0%`); HER (`final`, `random`, `future`) achieves `100%` success on 6, 15, and 25 bits.
- **Part 2 (Bus Gridworld `map`):** Both `DREAM` and `RL²` climb from `-3.0` to `-0.30` / `-0.14` meta-test return in ~65k–70k steps. Video files live in [`hw4/videos/`](hw4/videos/).
