
# 2025 RL cs224r Notes

This was at point where LLMs could write code in a single shot and it worked. These assignments are done on colab GPUs when a A100 was available when you requested it. In 2026 when you request a colab A100 on Pro+ you are downgraded to a L4. A100 and G4 and H100 are in such high demand. 

The assignemnt can be done on a colab A100. You dont need AWS resources. 

## Imitation Learning 
Uses mujoco stick figures and behavior cloning as a start point for RL algorithms to get the stick figures to walk. Start with mujoco ant. Use colab to see how RL trajectories converge and enable the stick figure to walk foward. Ant is stable at t=0. Other stick figures like humanoid are not stable at t=0. There are repos of these working in huggingface but no way to tell which model is more stable than others. 

use stable baselines; SB3
[![Mujoco ant after 4M training steps](hw1_videos/4m_8_cores_ant.gif)](other_hw1_videos/4m_8_cores_ant.mp4)


## Mujoco-MPC. 
This is a variant of mujoco where the behavior cloning start point isnt from observations but a linear solution of the control problem. Stunning work and won awards. Has to be recompiled and a switch changed to work on macbook. Can get Quadruped to walk in circles after changing parameters. Levine in old videos does a derviation of LQR. Use MujocoMPC and set the constants to get the quadruped to walk in left circles or red circles. Unless you do the LQR derivation this assignment not relevant.

![MuJoCo MPC part 1](hw2/mujoco_mpc/videos/part1.gif)
![MuJoCo MPC part 2a](hw2/mujoco_mpc/videos/part2a.gif)
![MuJoCo MPC part 2b](hw2/mujoco_mpc/videos/part2b.gif)
![MuJoCo MPC part 2c](hw2/mujoco_mpc/videos/part2c.gif)

Sawyer robot hand. Picks up a red cube. Use SB3. 
![Sawyer robot arm, 3x speed](hw2_videos/sawyer_clear.gif)

DQN:
![Atari Breakout evaluation](hw2_videos/long_eval_session-episode-0.gif)
## Implicit Q Learing and Conservative Q-learing. Implement algo or use reference impls. 
Uses a replay buffer and have a mujoco ant walk through the maze in Point Mass environment. 


## Goal conditioned RL and HER, Meta Reinforcement Learning
Modify an existing DQN, Deep Q network to be goal conditioned. Run DQN on 2 envs. Implement Hindsight Experience replay on top of DQN. 





 





## Setup

Create a new conda environment `cs224r` by running `./setup_env.sh`

Then run the following commands when you're under the `hw3/` folder.

```
conda activate cs224r
pip install -r requirements.txt
pip install -e .
```


