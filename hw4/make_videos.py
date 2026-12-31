"""Generate MP4 videos and TensorBoard summary plots for CS224R HW4.

Produces:
  1. videos/bit_flip_her_comparison.mp4 — Side-by-side animated rollout of
     Goal-Conditioned DQN (No Hindsight vs HER-Final vs HER-Future) on 15-bit BitFlip.
  2. videos/dream_exploration_exploitation.mp4 — Side-by-side DREAM exploration
     and exploitation meta-test episodes from the latest DREAM checkpoint.
  3. videos/rl2_gridworld.mp4 — RL^2 exploration+exploitation meta-test episodes
     from the latest RL^2 checkpoint.
  4. videos/hw4_plots.png — Real TensorBoard learning curves for Part 1 (BitFlip
     6/15/25 bits) and Part 2 (DREAM vs RL^2).
"""

import glob
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from tensorboard.backend.event_processing import event_accumulator
import torch

HW4_DIR = os.path.dirname(os.path.abspath(__file__))
GCRL_DIR = os.path.join(HW4_DIR, "goal_conditioned_rl")
META_DIR = os.path.join(HW4_DIR, "meta_rl")
VIDEOS_DIR = os.path.join(HW4_DIR, "videos")
FFMPEG = "/opt/homebrew/bin/ffmpeg"

os.makedirs(VIDEOS_DIR, exist_ok=True)


def load_tb_scalars(log_dir, tag):
    """Load (steps, values) for a scalar tag from a TensorBoard directory."""
    ea = event_accumulator.EventAccumulator(log_dir)
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return [], []
    events = ea.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def make_bitflip_comparison_mp4():
    """Train quick 15-bit models (No Hindsight vs HER-Final) and render side-by-side MP4."""
    sys.path.insert(0, GCRL_DIR)
    import bit_flip_env
    import q_network
    import replay_buffer as experience_buffer
    import run_episode
    import trainer
    import utils
    from utils import HERType

    num_bits = 15
    env_reward_fn = lambda x, y: 0.0 if np.array_equal(x, y) else -1.0

    def train_quick(her_type, epochs=220, seed=42):
        torch.manual_seed(seed)
        np.random.seed(seed)
        env = bit_flip_env.BitFlipEnv(num_bits)
        buf = experience_buffer.Buffer(1e6, 128)
        model = q_network.QNetwork(2 * num_bits, num_bits)
        target = q_network.QNetwork(2 * num_bits, num_bits)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        utils.update_target(model, target)
        gamma = 0.98
        for _ in range(epochs):
            for _ in range(16):
                exp, _, _ = run_episode.run_episode(env, model, num_bits)
                trainer.update_replay_buffer(buf, exp, her_type=her_type, env_reward_function=env_reward_fn)
            for _ in range(40):
                s, a, r, ns = buf.sample()
                s = torch.from_numpy(s.astype(np.float32))
                a = torch.from_numpy(a)
                r = torch.from_numpy(r.astype(np.float32))
                ns = torch.from_numpy(ns.astype(np.float32))
                opt.zero_grad()
                tq = target(ns).detach()
                qt = torch.clip(r + gamma * torch.max(tq, axis=-1).values, -1.0 / (1 - gamma), 0)
                pred = model(s)
                oh = torch.nn.functional.one_hot(torch.reshape(a, [-1]), num_bits)
                qv = torch.sum(pred * oh, axis=1)
                loss = torch.nn.MSELoss()(qv, qt)
                loss.backward()
                opt.step()
            utils.update_target(model, target)
        return model

    print("Training 15-bit models for BitFlip rollout MP4...")
    model_no_her = train_quick(HERType.NO_HINDSIGHT, epochs=220)
    model_her = train_quick(HERType.FINAL, epochs=220)

    def rollout_from(init_s, goal, model):
        states = [init_s.copy()]
        actions = []
        rewards = []
        s = init_s.copy()
        for _ in range(num_bits):
            sg = np.concatenate([s, goal]).astype(np.float32)
            with torch.no_grad():
                act = int(torch.argmax(model(torch.from_numpy(sg).unsqueeze(0)), dim=-1).item())
            s = s.copy()
            s[act] = 1.0 - s[act]
            r = 0.0 if np.array_equal(s, goal) else -1.0
            states.append(s.copy())
            actions.append(act)
            rewards.append(r)
            if r == 0.0:
                break
        return states, actions, rewards

    rng = np.random.RandomState(7)
    episodes = []
    for ep_i in range(4):
        init_s = rng.randint(0, 2, num_bits).astype(np.float32)
        goal = rng.randint(0, 2, num_bits).astype(np.float32)
        r_no = rollout_from(init_s, goal, model_no_her)
        r_her = rollout_from(init_s, goal, model_her)
        episodes.append((ep_i + 1, goal, r_no, r_her))

    frames_dir = os.path.join(VIDEOS_DIR, "_tmp_bitflip_frames")
    os.makedirs(frames_dir, exist_ok=True)
    for f in glob.glob(os.path.join(frames_dir, "*.png")):
        os.remove(f)

    frame_idx = 0
    for ep_num, goal, (s_no, a_no, r_no), (s_her, a_her, r_her) in episodes:
        max_t = max(len(s_no), len(s_her))
        for t in range(max_t):
            fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), dpi=120)
            fig.patch.set_facecolor("#0f172a")
            fig.suptitle(
                f"CS224R HW4 Part 1 — 15-Bit Flipping Environment (Episode {ep_num}/4, Step {t})",
                color="#f8fafc", fontsize=13, fontweight="bold", y=0.97,
            )

            configs = [
                (axes[0], "DQN (No Hindsight)", s_no, a_no, r_no, "#f87171"),
                (axes[1], "DQN + HER (Final)", s_her, a_her, r_her, "#34d399"),
            ]
            for ax, title, states, actions, rewards, accent in configs:
                ax.set_facecolor("#1e293b")
                idx = min(t, len(states) - 1)
                cur = states[idx]
                hamming = int(np.sum(cur != goal))
                done = hamming == 0
                flipped = actions[idx - 1] if idx > 0 and idx - 1 < len(actions) else None
                ret = sum(rewards[:idx])

                # Draw 2 rows: Goal (top) and Current State (bottom)
                for b in range(num_bits):
                    match = cur[b] == goal[b]
                    # Goal cell
                    ax.add_patch(plt.Rectangle((b, 1.15), 0.85, 0.7, facecolor="#334155", edgecolor="#64748b", lw=1.2))
                    ax.text(b + 0.425, 1.5, str(int(goal[b])), ha="center", va="center", color="#e2e8f0", fontsize=11, fontweight="bold")
                    # State cell
                    fc = "#10b981" if match else "#ef4444"
                    ec = "#facc15" if flipped == b else "#94a3b8"
                    lw = 2.8 if flipped == b else 1.2
                    ax.add_patch(plt.Rectangle((b, 0.15), 0.85, 0.7, facecolor=fc, edgecolor=ec, lw=lw))
                    ax.text(b + 0.425, 0.5, str(int(cur[b])), ha="center", va="center", color="#0f172a", fontsize=11, fontweight="bold")

                ax.text(-0.2, 1.5, "Goal", ha="right", va="center", color="#94a3b8", fontsize=9.5, fontweight="bold")
                ax.text(-0.2, 0.5, "State", ha="right", va="center", color="#f8fafc", fontsize=9.5, fontweight="bold")
                status = "SOLVED!" if done else f"Hamming dist: {hamming}"
                ax.set_title(
                    f"{title}   |   Return: {ret:.0f}   |   {status}" + (f"   |   Flipped bit {flipped}" if flipped is not None else ""),
                    color=accent, fontsize=11, fontweight="bold", loc="left", pad=6,
                )
                ax.set_xlim(-1.3, num_bits + 0.3)
                ax.set_ylim(0, 2.05)
                ax.axis("off")

            plt.tight_layout(rect=[0, 0, 1, 0.93])
            out_png = os.path.join(frames_dir, f"frame_{frame_idx:04d}.png")
            fig.savefig(out_png, facecolor=fig.get_facecolor())
            plt.close(fig)
            frame_idx += 1
        # Pause 2 extra frames at end of each episode
        last_png = os.path.join(frames_dir, f"frame_{frame_idx - 1:04d}.png")
        for _ in range(2):
            dup = os.path.join(frames_dir, f"frame_{frame_idx:04d}.png")
            Image.open(last_png).save(dup)
            frame_idx += 1

    out_mp4 = os.path.join(VIDEOS_DIR, "bit_flip_her_comparison.mp4")
    subprocess.run(
        [
            FFMPEG, "-y", "-framerate", "3",
            "-i", os.path.join(frames_dir, "frame_%04d.png"),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
            out_mp4,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"Saved {out_mp4}")


def gif_frames(path):
    im = Image.open(path)
    frames = []
    try:
        while True:
            frames.append(im.convert("RGB"))
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return frames


def make_meta_rl_mp4s():
    """Convert latest DREAM and RL^2 visualize GIFs into clean MP4 videos."""
    # 1. DREAM side-by-side (Exploration | Exploitation) across first 5 test episodes
    dream_vis = os.path.join(META_DIR, "experiments", "dream", "visualize")
    if os.path.isdir(dream_vis):
        steps = sorted([int(d) for d in os.listdir(dream_vis) if d.isdigit()])
        if steps:
            latest = str(steps[-1])
            latest_dir = os.path.join(dream_vis, latest)
            frames_dir = os.path.join(VIDEOS_DIR, "_tmp_dream_frames")
            os.makedirs(frames_dir, exist_ok=True)
            for f in glob.glob(os.path.join(frames_dir, "*.png")):
                os.remove(f)

            idx = 0
            for ep in range(5):
                exp_gif = os.path.join(latest_dir, f"{ep}-exploration.gif")
                exc_gif = os.path.join(latest_dir, f"{ep}-exploitation.gif")
                if not (os.path.exists(exp_gif) and os.path.exists(exc_gif)):
                    continue
                f_exp = gif_frames(exp_gif)
                f_exc = gif_frames(exc_gif)
                n = max(len(f_exp), len(f_exc))
                for t in range(n):
                    a = f_exp[min(t, len(f_exp) - 1)]
                    b = f_exc[min(t, len(f_exc) - 1)]
                    w = a.width + b.width + 24
                    h = max(a.height, b.height) + 44
                    canvas = Image.new("RGB", (w, h), (15, 23, 42))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((12, 12), f"DREAM (iter {latest}) — Test Ep {ep+1}/5  |  LEFT: Exploration", fill=(56, 189, 248))
                    draw.text((a.width + 24, 12), "RIGHT: Exploitation", fill=(52, 211, 153))
                    canvas.paste(a, (8, 36))
                    canvas.paste(b, (a.width + 16, 36))
                    canvas.save(os.path.join(frames_dir, f"frame_{idx:04d}.png"))
                    idx += 1

            if idx > 0:
                out_mp4 = os.path.join(VIDEOS_DIR, "dream_exploration_exploitation.mp4")
                subprocess.run(
                    [
                        FFMPEG, "-y", "-framerate", "2",
                        "-i", os.path.join(frames_dir, "frame_%04d.png"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        out_mp4,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                print(f"Saved {out_mp4} (from iter {latest})")

    # 2. RL^2 episodes across first 5 test episodes
    rl2_vis = os.path.join(META_DIR, "experiments", "rl2", "visualize")
    if os.path.isdir(rl2_vis):
        steps = sorted([int(d) for d in os.listdir(rl2_vis) if d.isdigit()])
        if steps:
            latest = str(steps[-1])
            latest_dir = os.path.join(rl2_vis, latest)
            frames_dir = os.path.join(VIDEOS_DIR, "_tmp_rl2_frames")
            os.makedirs(frames_dir, exist_ok=True)
            for f in glob.glob(os.path.join(frames_dir, "*.png")):
                os.remove(f)

            idx = 0
            for ep in range(5):
                g = os.path.join(latest_dir, f"{ep}.gif")
                if not os.path.exists(g):
                    continue
                for fr in gif_frames(g):
                    canvas = Image.new("RGB", (fr.width + 16, fr.height + 44), (15, 23, 42))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((12, 12), f"RL^2 (iter {latest}) — Test Ep {ep+1}/5 (Exploration -> Exploitation)", fill=(251, 191, 36))
                    canvas.paste(fr, (8, 36))
                    canvas.save(os.path.join(frames_dir, f"frame_{idx:04d}.png"))
                    idx += 1

            if idx > 0:
                out_mp4 = os.path.join(VIDEOS_DIR, "rl2_gridworld.mp4")
                subprocess.run(
                    [
                        FFMPEG, "-y", "-framerate", "2",
                        "-i", os.path.join(frames_dir, "frame_%04d.png"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        out_mp4,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                print(f"Saved {out_mp4} (from iter {latest})")


def make_tensorboard_plots():
    """Plot real TensorBoard curves for Part 1 (BitFlip) and Part 2 (DREAM vs RL^2)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    fig.suptitle("CS224R Homework 4 — Real Experiment Learning Curves", fontsize=14, fontweight="bold")

    # (0,0) BitFlip 6 & 25 bits
    ax = axes[0, 0]
    for nb, ls in [(6, "--"), (25, "-")]:
        for her, col in [("no_hindsight", "#ef4444"), ("final", "#10b981")]:
            p = os.path.join(GCRL_DIR, "logs", "gcrl", "bit_flip", f"num_bits:{nb}", f"HER_type:{her}", "seed:42")
            if os.path.isdir(p):
                xs, ys = load_tb_scalars(p, "eval_metrics/success_rate")
                if xs:
                    ax.plot(xs, ys, ls=ls, color=col, lw=2, label=f"{nb}b {her}")
    ax.set_title("Part 1: BitFlip Success Rate (6 vs 25 bits)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Success Rate")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # (0,1) BitFlip 15 bits — all 4 HER types
    ax = axes[0, 1]
    for her, col in [("no_hindsight", "#ef4444"), ("final", "#10b981"), ("random", "#f59e0b"), ("future", "#3b82f6")]:
        p = os.path.join(GCRL_DIR, "logs", "gcrl", "bit_flip", "num_bits:15", f"HER_type:{her}", "seed:42")
        if os.path.isdir(p):
            xs, ys = load_tb_scalars(p, "eval_metrics/success_rate")
            if xs:
                ax.plot(xs, ys, color=col, lw=2, label=her)
    ax.set_title("Part 1: BitFlip 15-bit — HER Variant Comparison")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Success Rate")
    ax.set_ylim(-0.05, 1.08)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # (1,0) BitFlip 15 bits — total reward
    ax = axes[1, 0]
    for her, col in [("no_hindsight", "#ef4444"), ("final", "#10b981"), ("random", "#f59e0b"), ("future", "#3b82f6")]:
        p = os.path.join(GCRL_DIR, "logs", "gcrl", "bit_flip", "num_bits:15", f"HER_type:{her}", "seed:42")
        if os.path.isdir(p):
            xs, ys = load_tb_scalars(p, "eval_metrics/total_reward")
            if xs:
                ax.plot(xs, ys, color=col, lw=2, label=her)
    ax.set_title("Part 1: BitFlip 15-bit — Eval Total Reward")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cumulative Reward (16 eps)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    # (1,1) Part 2: DREAM vs RL^2 test returns vs steps
    ax = axes[1, 1]
    for name, col in [("dream", "#10b981"), ("rl2", "#f59e0b")]:
        p = os.path.join(META_DIR, "experiments", name, "tensorboard", "step")
        if os.path.isdir(p):
            xs, ys = load_tb_scalars(p, "reward/test")
            if xs:
                ax.plot(xs, ys, marker="o", color=col, lw=2.2, label=f"{name.upper()} (test)")
    ax.axhline(0.1, color="#38bdf8", ls=":", lw=1.5, label="Optimal w/ bus (+0.1)")
    ax.axhline(-1.1, color="#94a3b8", ls="--", lw=1.3, label="Direct walk (-1.1)")
    ax.set_title("Part 2: Meta-RL Test Returns (DREAM vs RL²)")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Meta-Test Exploitation Return")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(VIDEOS_DIR, "hw4_plots.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    make_bitflip_comparison_mp4()
    make_meta_rl_mp4s()
    make_tensorboard_plots()
