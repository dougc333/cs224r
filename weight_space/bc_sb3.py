"""Behaviour cloning from the CS224R HW1 experts, then PPO fine-tuning with Stable-Baselines3.

    python bc_sb3.py bc  Hopper       # collect expert data, clone it, test stability, save
    python bc_sb3.py ppo Hopper       # continue from the clone with PPO, test again
    python bc_sb3.py video Hopper     # mp4 of both, in bc_runs/video_weightspace

Reads the HW1 expert policy files and changes nothing there.
"""
import json
import pickle
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

HERE = Path(__file__).resolve().parent
EXPERTS = HERE.parent / "hw1" / "cs224r" / "policies" / "experts"
OUT = HERE / "bc_runs"
EXPERT_EPISODES, TEST_EPISODES = 30, 20


class OnlyNumpy(pickle.Unpickler):
    """Loads arrays and plain containers only, so a pickle cannot run other code."""

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" or (module, name) in (("collections", "OrderedDict"), ("_codecs", "encode")):  # both only build data
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unexpected {module}.{name}")


def load_expert(name):
    with open(EXPERTS / f"{name}.pkl", "rb") as f:
        data = OnlyNumpy(f).load()
    p, kind = data["GaussianPolicy"], data["nonlin_type"]
    norm = p["obsnorm"]["Standardizer"]
    mean = norm["mean_1_D"][0]
    std = np.sqrt(np.maximum(0, norm["meansq_1_D"][0] - mean**2))
    hidden = p["hidden"]["FeedforwardNet"]
    layers = [hidden[k]["AffineLayer"] for k in sorted(hidden)]
    out = p["out"]["AffineLayer"]

    def act(obs):
        x = (obs - mean) / (std + 1e-6)
        for layer in layers:
            x = x @ layer["W"] + layer["b"][0]
            x = np.tanh(x) if kind == "tanh" else np.where(x > 0, x, 0.01 * x)
        return np.clip(x @ out["W"] + out["b"][0], -1, 1).astype(np.float32)

    return act


def make_env(name):
    # The Ant expert reads 111 numbers, which only Ant-v4 with contact forces provides.
    if name == "Ant":
        return gym.make("Ant-v4", use_contact_forces=True)
    return gym.make(f"{name}-v5")


def normalised(env, mean, std):
    return gym.wrappers.TransformObservation(
        env, lambda o: np.clip((o - mean) / std, -10, 10), env.observation_space)


def test(env, policy, episodes=TEST_EPISODES):
    returns, distances, lengths = [], [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=100000 + i)
        x0, total, steps, done = env.unwrapped.data.qpos[0], 0.0, 0, False
        while not done:
            obs, reward, fell, timeout, _ = env.step(policy(obs))
            total, steps, done = total + reward, steps + 1, fell or timeout
        returns.append(total)
        distances.append(env.unwrapped.data.qpos[0] - x0)
        lengths.append(steps)
    return {"return": round(float(np.mean(returns)), 1), "distance": round(float(np.mean(distances)), 1),
            "steps": round(float(np.mean(lengths))), "full_length": float(np.mean(np.array(lengths) == 1000))}


def policy_of(model):
    return lambda o: np.clip(model.predict(o, deterministic=True)[0], -1, 1)


def new_model(env, **kw):
    return PPO("MlpPolicy", env, seed=0, device="cpu", verbose=0, learning_rate=5e-5, clip_range=0.1,
               policy_kwargs={"net_arch": [64, 64], "activation_fn": torch.nn.Tanh, "log_std_init": -2.0}, **kw)


def clone(name):
    torch.manual_seed(0)
    expert, env = load_expert(name), make_env(name)
    observations, actions, returns = [], [], []
    for i in range(EXPERT_EPISODES):
        obs, _ = env.reset(seed=i)
        done, total = False, 0.0
        while not done:
            action = expert(obs)
            observations.append(obs)
            actions.append(action)
            obs, reward, fell, timeout, _ = env.step(action)
            total, done = total + reward, fell or timeout
        returns.append(total)
    x, y = np.array(observations, np.float32), np.array(actions, np.float32)
    mean, std = x.mean(0), x.std(0) + 1e-2
    inputs = torch.tensor(np.clip((x - mean) / std, -10, 10), dtype=torch.float32)
    targets = torch.tensor(y)

    model = new_model(normalised(make_env(name), mean, std))
    optimiser = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    for epoch in range(60):
        for batch in torch.randperm(len(inputs)).split(256):
            predicted = model.policy.get_distribution(inputs[batch]).distribution.mean
            loss = ((predicted - targets[batch]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    OUT.mkdir(exist_ok=True)
    model.save(OUT / f"{name}_bc.zip")
    np.savez(OUT / f"{name}_norm.npz", mean=mean, std=std)
    report = {"env": make_env(name).spec.id, "expert": test(make_env(name), expert),
              "expert_pairs": len(x), "cloning_error": round(float(loss), 4),
              "bc": test(normalised(make_env(name), mean, std), policy_of(model))}
    (OUT / f"{name}_bc.json").write_text(json.dumps(report))
    print(name, json.dumps(report))


def finetune(name, steps):
    torch.set_num_threads(1)
    norm = np.load(OUT / f"{name}_norm.npz")
    env = normalised(make_env(name), norm["mean"], norm["std"])
    model = PPO.load(OUT / f"{name}_bc.zip", env=env, device="cpu")

    class WarmUp(BaseCallback):
        """Hold the cloned actor still at first, while the value network learns how good it is."""

        def _actor(self, train):
            policy = self.model.policy
            for p in [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters(), policy.log_std]:
                p.requires_grad_(train)

        def _on_training_start(self):
            self._actor(False)

        def _on_rollout_start(self):
            if self.num_timesteps >= 100_000:
                self._actor(True)

        def _on_step(self):
            return True

    model.learn(total_timesteps=steps, callback=WarmUp())
    model.save(OUT / f"{name}_ppo.zip")
    result = test(env, policy_of(model))
    (OUT / f"{name}_ppo.json").write_text(json.dumps({"steps": int(model.num_timesteps), "ppo": result}))
    print(name, "after PPO", result)


def video(name):
    """One test episode each of the clone and the fine-tuned policy, with a camera that follows."""
    import wsrl

    norm = np.load(OUT / f"{name}_norm.npz")

    def env_for(env_id, **kw):
        if name == "Ant":  # Ant-v4 sets its own camera settings and refuses a second set
            kw.pop("default_camera_config", None)
            env = gym.make("Ant-v4", use_contact_forces=True, **kw)
        else:
            env = gym.make(env_id, **kw)
        return normalised(env, norm["mean"], norm["std"])

    wsrl.make_env = env_for
    env_id = "Ant-v5" if name == "Ant" else f"{name}-v5"  # Ant still runs on v4, see env_for
    for kind in ("bc", "ppo"):
        path = OUT / f"{name}_{kind}.zip"
        if path.exists():
            wsrl.record(env_id, policy_of(PPO.load(path, device="cpu")), OUT / "video_weightspace" / f"{name}_{kind}.mp4")


if __name__ == "__main__":
    if sys.argv[1] == "bc":
        clone(sys.argv[2])
    elif sys.argv[1] == "video":
        video(sys.argv[2])
    else:
        finetune(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000)
