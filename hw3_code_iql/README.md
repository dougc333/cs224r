# IQL on the pointmass mazes (Homework 3)

Everything needed to train the IQL agent on a pointmass maze and film it. The files are copies from `../hw3`, so this folder runs by itself.

```
cd hw3_code_iql
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python pointmass_gif.py --env PointmassEasy-v0 --out pointmass_easy.gif
python pointmass_gif.py --env PointmassMedium-v0 --out pointmass_medium.gif
```

Each maze trains for 50,000 steps on the CPU, about 35 minutes with both running on a 2-core machine. Add `--steps 10000` for a quick try.

| File | What it does |
| --- | --- |
| `pointmass_gif.py` | Trains the agent, prints how often it reaches the goal, and makes the GIF |
| `envs/pointmass/pointmass.py` | The mazes: Easy, Medium, Hard and VeryHard |
| `critics/iql_critic.py` | Value and Q networks with the expectile loss |
| `agents/iql_agent.py` | Advantage estimate, actor update and exploration |
| `policies/MLP_policy.py` | The actor (AWAC update) |
| `exploration/rnd_model.py` | RND exploration bonus |
| `infrastructure/rl_trainer_awac.py` | Training loop |
| `scripts/run_iql.py` | The original homework command line |

To run the homework command from this folder:

```
PYTHONPATH=. python scripts/run_iql.py --env_name PointmassEasy-v0 --exp_name iql_zeta_0.8_rnd \
  --use_rnd --num_exploration_steps=20000 --unsupervised_exploration --awac_lambda=1 --iql_expectile=0.8 --no_gpu
```

Its logs go to a `data` folder next to this one.
