"""Train IQL on a pointmass maze and film the learned policy.

    python pointmass_gif.py --env PointmassEasy-v0 --out pointmass_easy.gif

Uses the Homework 3 settings: RND exploration for 20,000 steps, awac_lambda 1, expectile 0.8.
"""
import argparse, copy, os, pickle, tempfile

import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from infrastructure import pytorch_util as ptu
from infrastructure.dqn_utils import ConstantSchedule, get_env_kwargs, PiecewiseSchedule
from infrastructure.rl_trainer_awac import RL_Trainer
from agents.iql_agent import IQLAgent

EP_LEN = {'PointmassEasy-v0': 50, 'PointmassMedium-v0': 150, 'PointmassHard-v0': 100, 'PointmassVeryHard-v0': 200}


def make_trainer(env_name, steps, seed, expectile):
    p = dict(env_name=env_name, exp_name='gif', eval_batch_size=1000, batch_size=256, use_rnd=True,
             num_exploration_steps=20000, unsupervised_exploration=True, offline_exploitation=False,
             cql_alpha=0.0, iql_expectile=expectile, exploit_rew_shift=0.0, exploit_rew_scale=1.0,
             rnd_output_size=5, rnd_n_layers=2, rnd_size=400, seed=seed, no_gpu=True, which_gpu=0,
             scalar_log_freq=-1, save_params=False, awac_lambda=1, n_layers=4, size=512, learning_rate=1e-4,
             n_actions=10, use_boltzmann=False, double_q=True, num_agent_train_steps_per_iter=1,
             num_critic_updates_per_agent_update=1, video_log_freq=-1, num_timesteps=steps, learning_starts=2000,
             eps=0.2, ep_len=EP_LEN[env_name], explore_weight_schedule=ConstantSchedule(1.0),
             exploit_weight_schedule=ConstantSchedule(0.0), logdir=tempfile.mkdtemp())
    agent = {**get_env_kwargs(env_name), **p}
    agent['num_timesteps'] = steps
    p.update(agent_class=IQLAgent, agent_params=agent, train_batch_size=256, env_wrappers=agent['env_wrappers'])
    return RL_Trainer(p)


def rollout(env, policy, seed):
    env = env.unwrapped
    np.random.seed(seed); torch.manual_seed(seed)
    ob, done, path = env.reset(), False, [env.state.copy()]
    while not done:
        ob, _, done, _ = env.step(policy.get_action(ob))
        path.append(env.state.copy())
    return np.array(path), bool(np.linalg.norm(env.state - env.fixed_goal) < env.epsilon)


def success(env, policy, n=100):
    return float(np.mean([rollout(env, policy, 1000 + i)[1] for i in range(n)]))


def draw(env, path, t, title, won, size=300, bar=26):
    """One frame: grey walls, green goal area, blue agent with its trail."""
    height, width = env._walls.shape
    cell = size / height
    im = Image.new('RGB', (size, size + bar), 'white')
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(14)

    def xy(s):
        return s[0] * cell, bar + size - s[1] * cell

    for i, j in zip(*np.where(env._walls)):
        d.rectangle([i * cell, bar + size - (j + 1) * cell, (i + 1) * cell, bar + size - j * cell], fill=(120, 124, 134))
    d.rectangle([0, bar, size - 1, bar + size - 1], outline=(60, 60, 60))
    (gx, gy), r = xy(env.fixed_goal), env.epsilon * cell
    d.ellipse([gx - r, gy - r, gx + r, gy + r], outline=(40, 150, 70), width=3)
    trail = [xy(s) for s in path[:t + 1]]
    if len(trail) > 1:
        d.line(trail, fill=(120, 160, 235), width=3)
    x, y = trail[-1]
    d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(25, 70, 190))
    d.rectangle([0, 0, size, bar - 1], fill='white')
    d.text((4, 4), title, fill='black', font=font)
    over = t >= len(path) - 1
    status = ('goal reached' if won else 'out of time') if over else f'step {t}'
    color = ((30, 130, 60) if won else (180, 40, 40)) if over else (90, 90, 90)
    d.text((size - 4 - d.textlength(status, font=font), 4), status, fill=color, font=font)
    return im


def film(env, policy, snapshots, steps, out, seed=7):
    """The same maze and random seed at several points in training, side by side."""
    env, runs = env.unwrapped, []
    for n in steps:
        policy.load_state_dict(snapshots[n])
        runs.append((f'{n:,} training steps' if n else 'Untrained', *rollout(env, policy, seed)))
    frames = []
    for t in list(range(max(len(p) for _, p, _ in runs))):
        panels = [draw(env, p, min(t, len(p) - 1), title, won) for title, p, won in runs]
        im = Image.new('RGB', (sum(p.width for p in panels) + 10 * (len(panels) - 1), panels[0].height), 'white')
        for k, p in enumerate(panels):
            im.paste(p, (k * (p.width + 10), 0))
        frames.append(im.quantize(32, dither=0))
    ms = max(40, min(120, 8000 // len(frames)))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=[ms] * (len(frames) - 1) + [2500], loop=0)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--env', default='PointmassEasy-v0', choices=EP_LEN)
    a.add_argument('--steps', type=int, default=50000)
    a.add_argument('--seed', type=int, default=2)
    a.add_argument('--expectile', type=float, default=0.8)
    a.add_argument('--out', default='pointmass.gif')
    a.add_argument('--save', help='also save the policy snapshots to this pickle file')
    a = a.parse_args()
    trainer = make_trainer(a.env, a.steps, a.seed, a.expectile)
    snaps = {}

    def snapshot(itr):
        if itr % 5000 == 0 or itr == a.steps:
            snaps[itr] = copy.deepcopy(trainer.agent.eval_policy.state_dict())
            print(a.env, itr, 'success', success(trainer.eval_env, trainer.agent.eval_policy, 50), flush=True)
    trainer.dump_density_graphs = snapshot  # called every 1,000 steps
    trainer.run_training_loop(a.steps, trainer.agent.actor, trainer.agent.eval_policy)
    snapshot(a.steps)
    if a.save:
        with open(a.save, 'wb') as f:
            pickle.dump(snaps, f)
    film(trainer.eval_env, trainer.agent.eval_policy, snaps, sorted({0, min(5000, a.steps), a.steps}), a.out)
