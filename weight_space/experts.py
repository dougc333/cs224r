"""Experts that stay up for the whole episode, for use with DAgger. No API calls.

    python experts.py train Walker2d 0       # PPO from the behaviour clone, keeping the most reliable checkpoint
    python experts.py train InvertedPendulum 0
    python experts.py test                   # test every expert on 20 episodes and write experts/manifest.json

    from experts import expert
    act = expert("Walker2d"); action = act(observation)

Checkpoints are chosen on validation episodes (seeds from 200000). The 20 test episodes (seeds from
100000) play no part in choosing, so the test score is not flattered.
"""
import json
import shutil
import sys

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from bc_sb3 import HERE, OUT, load_expert, make_env, normalised, policy_of

EXPERTS = HERE / "experts"
FROM_HW1 = ("Hopper", "HalfCheetah", "Ant")  # the homework's own expert file already passes


def episodes(env, policy, seed_base, count):
    lengths, returns, distances = [], [], []
    for i in range(count):
        obs, _ = env.reset(seed=seed_base + i)
        x0, steps, total, done = env.unwrapped.data.qpos[0], 0, 0.0, False
        while not done:
            obs, reward, fell, timeout, _ = env.step(policy(obs))
            steps, total, done = steps + 1, total + reward, fell or timeout
        lengths.append(steps)
        returns.append(total)
        distances.append(env.unwrapped.data.qpos[0] - x0)
    limit = env.spec.max_episode_steps
    return {"full_episodes": int(np.sum(np.array(lengths) == limit)), "of": count,
            "return": round(float(np.mean(returns)), 1), "distance": round(float(np.mean(distances)), 1)}


def env_of(name):
    return gym.make("InvertedPendulum-v5") if name == "InvertedPendulum" else make_env(name)


def expert(name):
    """A function from observation to action."""
    if name in FROM_HW1:
        return load_expert(name)
    model = PPO.load(EXPERTS / f"{name}.zip", device="cpu")
    limit = float(env_of(name).action_space.high[0])
    stats = EXPERTS / f"{name}_norm.npz"
    if stats.exists():
        norm = np.load(stats)
        return lambda o: np.clip(model.predict(np.clip((o - norm["mean"]) / norm["std"], -10, 10),
                                               deterministic=True)[0], -limit, limit)
    return lambda o: np.clip(model.predict(o, deterministic=True)[0], -limit, limit)


def train(name, seed, max_steps=3_000_000, every=50_000):
    torch.set_num_threads(1)
    EXPERTS.mkdir(exist_ok=True)
    stats = OUT / f"{name}_norm.npz"
    if name == "InvertedPendulum":
        env = env_of(name)
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0)
        scored = env_of(name)
    else:  # continue from the behaviour clone
        norm = np.load(stats)
        env = normalised(env_of(name), norm["mean"], norm["std"])
        model = PPO.load(OUT / f"{name}_bc.zip", env=env, device="cpu", seed=seed)
        scored = normalised(env_of(name), norm["mean"], norm["std"])
    limit = float(env.action_space.high[0])

    class Keep(BaseCallback):
        best, saved_at = (-1, -1e9), 0

        def actor(self, trainable):
            p = self.model.policy
            for q in [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(), p.log_std]:
                q.requires_grad_(trainable)

        def _on_training_start(self):
            if name != "InvertedPendulum":
                self.actor(False)  # let the value network learn first

        def _on_rollout_start(self):
            if self.num_timesteps >= 100_000:
                self.actor(True)
            if self.num_timesteps - self.saved_at >= every or self.num_timesteps == 0:
                self.saved_at = self.num_timesteps
                act = lambda o: np.clip(self.model.predict(o, deterministic=True)[0], -limit, limit)
                result = episodes(scored, act, 200000, 50)
                key = (result["full_episodes"], result["return"])
                if key > self.best:
                    self.best = key
                    self.model.save(EXPERTS / f"{name}_seed{seed}.zip")
                    (EXPERTS / f"{name}_seed{seed}.json").write_text(
                        json.dumps({"steps": int(self.num_timesteps), "validation": result}))
                print(name, seed, self.num_timesteps, result, flush=True)

        def _on_step(self):
            return not (self.best[0] == 50 and self.num_timesteps >= 200_000)

    model.learn(total_timesteps=max_steps, callback=Keep())


def test_all():
    EXPERTS.mkdir(exist_ok=True)
    manifest = {}
    for name in (*FROM_HW1, "Walker2d", "InvertedPendulum"):
        if name not in FROM_HW1:  # take the seed that did best on validation
            runs = sorted(EXPERTS.glob(f"{name}_seed*.json"))
            if not runs:
                continue
            record = lambda p: json.loads(p.read_text())["validation"]
            best = max(runs, key=lambda p: (record(p)["full_episodes"], record(p)["return"]))
            shutil.copy(best.with_suffix(".zip"), EXPERTS / f"{name}.zip")
            if (OUT / f"{name}_norm.npz").exists():
                shutil.copy(OUT / f"{name}_norm.npz", EXPERTS / f"{name}_norm.npz")
        env = env_of(name)
        manifest[name] = {"env": env.spec.id, "source": "HW1 expert file" if name in FROM_HW1 else "PPO",
                          "test": episodes(env, expert(name), 100000, 20)}
        print(name, manifest[name])
    (EXPERTS / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]))
    else:
        test_all()
