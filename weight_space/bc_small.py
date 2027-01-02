"""A 32-unit Hopper clone that PPO and weight space can both start from. No API calls.

    python bc_small.py clone    # clone the HW1 expert, save bc_runs/Hopper_small.json, test it
    python bc_small.py check    # same weights in both forms give the same actions; PPO for 32 episodes

The policy is action = clip(W2 @ tanh(W1 @ obs + b1) + b2, -1, 1), on raw inputs.
That is how PPO computes it. The notebook's weight-space policy uses tanh on the output instead.
"""
import json
import sys

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from bc_sb3 import EXPERT_EPISODES, OUT, load_expert, make_env, test

FILE = OUT / "Hopper_small.json"
HIDDEN = 32


def act(w, obs):
    return np.clip(w["W2"] @ np.tanh(w["W1"] @ obs + w["b1"]) + w["b2"], -1, 1).astype(np.float32)


def load():
    return {k: np.array(v) for k, v in json.loads(FILE.read_text())["weights"].items()}


def score(w, episodes=20):
    return test(make_env("Hopper"), lambda o: act(w, o), episodes)


def clone():
    torch.manual_seed(0)
    expert, env = load_expert("Hopper"), make_env("Hopper")
    observations, actions = [], []
    for i in range(EXPERT_EPISODES):
        obs, _ = env.reset(seed=i)
        done = False
        while not done:
            action = expert(obs)
            observations.append(obs)
            actions.append(action)
            obs, _, fell, timeout, _ = env.step(action)
            done = fell or timeout
    x, y = np.array(observations), np.array(actions, np.float32)
    mean, std = x.mean(0), x.std(0) + 1e-2
    inputs, targets = torch.tensor((x - mean) / std, dtype=torch.float32), torch.tensor(y)

    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.Tanh(), torch.nn.Linear(HIDDEN, y.shape[1]))
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, 200)
    for epoch in range(200):
        for batch in torch.randperm(len(inputs)).split(256):
            loss = ((net(inputs[batch]) - targets[batch]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()

    W1, b1 = net[0].weight.detach().numpy().astype(float), net[0].bias.detach().numpy().astype(float)
    # Fold the input rescaling into the first layer, so the network reads raw inputs.
    w = {"W1": W1 / std, "b1": b1 - W1 @ (mean / std),
         "W2": net[2].weight.detach().numpy().astype(float), "b2": net[2].bias.detach().numpy().astype(float)}
    with torch.no_grad():
        before = np.clip(net(inputs).numpy(), -1, 1)
    after = np.array([act(w, o) for o in x])
    result = {"expert_pairs": len(x), "cloning_error": float(loss), "folding_difference": float(np.abs(before - after).max()),
              "largest_weight": {k: float(np.abs(v).max()) for k, v in w.items()}, "test": score(w)}
    OUT.mkdir(exist_ok=True)
    FILE.write_text(json.dumps({"weights": {k: v.tolist() for k, v in w.items()}, **result}))
    print(json.dumps(result))


def ppo_from(w):
    env = Monitor(make_env("Hopper"))
    model = PPO("MlpPolicy", env, seed=0, device="cpu", verbose=0, n_steps=512, learning_rate=5e-5, clip_range=0.1,
                policy_kwargs={"net_arch": [HIDDEN], "activation_fn": torch.nn.Tanh, "log_std_init": -2.0})
    with torch.no_grad():
        for layer, W, b in ((model.policy.mlp_extractor.policy_net[0], "W1", "b1"), (model.policy.action_net, "W2", "b2")):
            layer.weight.copy_(torch.tensor(w[W]))
            layer.bias.copy_(torch.tensor(w[b]))
    return model, env


def check():
    torch.set_num_threads(1)
    w = load()
    model, env = ppo_from(w)
    probe = make_env("Hopper")
    obs, _ = probe.reset(seed=1)
    worst = 0.0
    for _ in range(200):
        mine = act(w, obs)
        theirs = np.clip(model.predict(obs, deterministic=True)[0], -1, 1)
        worst = max(worst, float(np.abs(mine - theirs).max()))
        obs, _, fell, timeout, _ = probe.step(mine)
        if fell or timeout:
            obs, _ = probe.reset()
    print("largest action difference between the two forms:", worst)
    print("start, 20 test episodes:", score(w))

    class After32(BaseCallback):
        def _on_step(self):
            return len(env.get_episode_rewards()) < 32

    model.learn(total_timesteps=1_000_000, callback=After32())
    low, high = -1, 1
    after = test(make_env("Hopper"), lambda o: np.clip(model.predict(o, deterministic=True)[0], low, high))
    print(f"PPO after 32 episodes ({model.num_timesteps} steps):", after)

    for size in (0.01, 0.1, 0.3):  # how fragile is the clone to random changes of every weight?
        full = []
        for trial in range(5):
            rng = np.random.default_rng(trial)
            full.append(score({k: v + rng.normal(0, size, v.shape) for k, v in w.items()})["distance"])
        print(f"noise {size} on every weight, distance in 5 tries:", full)


if __name__ == "__main__":
    {"clone": clone, "check": check}[sys.argv[1]]()
