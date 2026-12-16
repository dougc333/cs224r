# Goal 
This was the start of where LLMs could generate single shot long horizon python code error free. A year earlier you had to write your own code and the focus was on implementing PPO and the various RL algorithms to understand the tradeoffs. FF to 2026 and the focus has shifted to RSI. Who knows what the future holds but the rate of change from 2024-2026 has been unprecedented. 

Made some modficications
1) added a section on Imitation Learning/Behavior cloning
2) Use SB3 to train IL/BC using A100. End of 2026 A100s are not available from Colab; defaults to L4.
3) Mujoco stick figure robot control
4) Mujoco/MPC control, this was amazing. A hand derived Linear algebra linear control solution to a nonlinear control problem. Landmark project.
5) Atari Games: a review of RL for controlling Atari games.
   




## Setup

Create a new conda environment `cs224r` by running `./setup_env.sh`

Then run the following commands when you're under the `hw3/` folder.

```
conda activate cs224r
pip install -r requirements.txt
pip install -e .
```

## TODOs

The TODOs and descriptions for code that needs to be implemented has been provided in the homework PDF.
