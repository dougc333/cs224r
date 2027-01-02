"""Weight-space RL on MuJoCo: a language model reads episodes and edits a small network's weights.

Levels go from easiest to hardest. No gradients are used by the "llm" methods.
Methods: llm, llm_scores_only (control), random (control), ppo32, ppo_long (baselines).
"""
import hashlib
import json
import os
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

MODEL = "claude-opus-5-6"
PRICE_IN, PRICE_OUT = 4.00 / 1e6, 20.00 / 1e6  # dollars per token
MAX_TOKENS = 32000
HIDDEN = 32
ROUNDS, EPISODES_PER_ROUND, EVAL_EPISODES = 4, 8, 20

# level -> environments. The order is a judgement: fewest inputs and motors first.
LEVELS = {
    1: ["InvertedPendulum-v5"],
    2: ["InvertedDoublePendulum-v5"],
    3: ["Reacher-v5", "Swimmer-v5"],
    4: ["Hopper-v5", "Walker2d-v5"],
    5: ["HalfCheetah-v5", "Pusher-v5"],
    6: ["Ant-v5"],
}
GOALS = {
    "InvertedPendulum-v5": "Keep the pole on the cart upright. +1 per step. Ends if the pole angle passes 0.2 rad. 1000 steps max.",
    "InvertedDoublePendulum-v5": "Keep the two-link pole upright. About +10 per step, minus penalties for tip distance and joint speed. Ends if the tip drops to height 1. 1000 steps max.",
    "Reacher-v5": "Move the fingertip of a two-joint arm to the target. Reward = -distance - control cost. 50 steps.",
    "Swimmer-v5": "Swim forward (+x). Reward = forward speed - small control cost. 1000 steps, never ends early.",
    "Hopper-v5": "Hop forward (+x) without falling. +1 per step alive + forward speed - small control cost. 1000 steps max.",
    "Walker2d-v5": "Walk forward (+x) without falling. +1 per step alive + forward speed - small control cost. 1000 steps max.",
    "HalfCheetah-v5": "Run forward (+x). Reward = forward speed - 0.1 * control cost. 1000 steps, never ends early.",
    "Pusher-v5": "Use the arm to push the object to the goal. Reward = -distance(object, goal) - 0.5 * distance(fingertip, object) - 0.1 * control cost. 100 steps.",
    "Ant-v5": "Walk forward (+x) on four legs. +1 per step upright + forward speed - 0.5 * control cost - contact cost. Ends if torso height leaves 0.2 to 1.0. Standing still already scores about 1000, so forward distance is what matters.",
}
# Inputs that are world x/y position and are left out of the observation.
SKIPPED_QPOS = {"InvertedPendulum-v5": 0, "Swimmer-v5": 2, "Hopper-v5": 1, "Walker2d-v5": 1, "HalfCheetah-v5": 1, "Ant-v5": 2}
MOVES_FORWARD = {"Swimmer-v5", "Hopper-v5", "Walker2d-v5", "HalfCheetah-v5", "Ant-v5"}


def save_json(path, data):
    """Write to a temporary file first, so a disconnect never leaves a half-written result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def make_env(env_id, **kw):
    if env_id == "Ant-v5":
        kw["include_cfrc_ext_in_observation"] = False
    return gym.make(env_id, **kw)


# ---------------------------------------------------------------- videos
def video_path(out_dir, env_id, method, seed):
    return Path(out_dir) / "video_weightspace" / f"{env_id}_{method}_seed{seed}.mp4"


def record(env_id, policy, path):
    """Save one test episode as an mp4. A rendering problem never stops the training."""
    try:
        import imageio.v2 as imageio
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if env_id in MOVES_FORWARD:  # the camera follows the robot, or it walks out of the picture
            extra["default_camera_config"] = {"distance": 5.0, "elevation": -15.0, "azimuth": 90.0}
        env = make_env(env_id, render_mode="rgb_array", width=480, height=368, **extra)
        skip = max(1, round(0.04 / env.unwrapped.dt))  # about 25 frames a second, real speed
        obs, _ = env.reset(seed=100000)

        def frame():
            image = env.render()
            if env_id in MOVES_FORWARD:  # aim the camera at the robot's main body, then draw again
                env.unwrapped.mujoco_renderer.viewer.cam.lookat[:] = env.unwrapped.data.xpos[1]
                image = env.render()
            return image

        frames, done, step = [frame()], False, 0
        while not done:
            obs, _, fell, timeout, _ = env.step(policy(obs))
            done, step = fell or timeout, step + 1
            if step % skip == 0 or done:
                frames.append(frame())
        env.close()
        imageio.mimsave(path, frames, fps=1 / (env.unwrapped.dt * skip))
    except Exception as problem:
        print(f"  no video for {path.stem}: {type(problem).__name__}: {problem}")


def record_weights(env_id, weights, path):
    env = make_env(env_id)
    w, scale = from_json(weights), env.action_space.high
    record(env_id, lambda o: act(w, o, scale).astype(np.float32), path)


def show_videos(out_dir, env_id, methods, seed):
    """Play the videos inside the notebook, with the test score above each one."""
    try:
        from IPython import get_ipython
        from IPython.display import Video, display
    except ImportError:
        return
    if get_ipython() is None:
        return
    for method in methods:
        path = video_path(out_dir, env_id, method, seed)
        if not path.exists():
            continue
        result = json.loads((Path(out_dir) / f"{env_id}_{method}_seed{seed}.json").read_text())["curve"][-1]
        moved = f", moved {result['distance']:.2f}" if env_id in MOVES_FORWARD else ""
        print(f"{env_id} | {method} | average test return {result['return']:.1f}{moved}")
        display(Video(str(path), embed=True, width=480))


# ---------------------------------------------------------------- names
def _name(model, kind, i):
    return mujoco.mj_id2name(model, kind, i) or f"{i}"


def _state_names(model):
    qpos, qvel = [], []
    for j in range(model.njnt):
        name = _name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            qpos += [f"torso_{k}" for k in ("x", "y", "z_height", "quat_w", "quat_x", "quat_y", "quat_z")]
            qvel += [f"torso_speed_{k}" for k in "xyz"] + [f"torso_turn_{k}" for k in "xyz"]
        else:
            qpos.append(f"{name}_pos")
            qvel.append(f"{name}_speed")
    return qpos, qvel


def obs_names(env_id, env):
    model = env.unwrapped.model
    if env_id == "InvertedDoublePendulum-v5":
        return ["cart_x", "sin_angle1", "sin_angle2", "cos_angle1", "cos_angle2",
                "cart_speed", "angle1_speed", "angle2_speed", "cart_constraint_force"]
    if env_id == "Reacher-v5":
        return ["cos_joint0", "cos_joint1", "sin_joint0", "sin_joint1", "target_x", "target_y",
                "joint0_speed", "joint1_speed", "fingertip_minus_target_x", "fingertip_minus_target_y"]
    qpos, qvel = _state_names(model)
    if env_id == "Pusher-v5":
        return qpos[:7] + qvel[:7] + [f"{p}_{k}" for p in ("fingertip", "object", "goal") for k in "xyz"]
    return qpos[SKIPPED_QPOS[env_id]:] + qvel


def motor_names(env_id, env):
    model, data = env.unwrapped.model, env.unwrapped.data
    names = []
    for i in range(model.nu):
        joint = model.actuator_trnid[i, 0]
        label = _name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        if env_id == "Ant-v5":
            # The names in the model file mislead, so say where each leg really is.
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            body = model.jnt_bodyid[joint]
            geom = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body][-1]
            x, y = data.geom_xpos[geom][:2]
            label += f" ({'front' if x > 0 else 'back'} {'left' if y > 0 else 'right'} leg)"
        if model.jnt_limited[joint]:
            lo, hi = model.jnt_range[joint]
            if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_HINGE:
                lo, hi = np.degrees([lo, hi])
            label += f" [limits {lo:.0f} to {hi:.0f}]"
        names.append(label)
    return names


# ---------------------------------------------------------------- policy
def init_weights(n_in, n_out, seed):
    rng = np.random.default_rng(seed)
    return {"W1": rng.normal(0, 0.1, (HIDDEN, n_in)), "b1": np.zeros(HIDDEN),
            "W2": rng.normal(0, 0.1, (n_out, HIDDEN)), "b2": np.zeros(n_out)}


def act(w, obs, scale):
    return np.tanh(w["W2"] @ np.tanh(w["W1"] @ obs + w["b1"]) + w["b2"]) * scale


def to_json(w):
    return {k: v.tolist() for k, v in w.items()}


def from_json(d):
    return {k: np.array(v, dtype=float) for k, v in d.items()}


# ---------------------------------------------------------------- episodes
def episode(env, policy, seed, trace=False):
    obs, _ = env.reset(seed=int(seed))
    x0 = float(env.unwrapped.data.qpos[0])
    total, steps, terms, rows = 0.0, 0, {}, []
    while True:
        action = policy(obs)
        if trace:
            rows.append((steps, obs.copy(), np.array(action).copy()))
        obs, reward, fell, timeout, info = env.step(action)
        total += float(reward)
        steps += 1
        for k, v in info.items():
            if k.startswith("reward_"):
                terms[k] = terms.get(k, 0.0) + float(v)
        if fell or timeout:
            break
    out = {"return": total, "steps": steps, "ended_early": bool(fell), "reward_terms": terms,
           "distance": float(env.unwrapped.data.qpos[0]) - x0}
    return out, rows


def evaluate(env, policy):
    """Fresh episodes that no method ever trains on."""
    eps = [episode(env, policy, 100000 + i)[0] for i in range(EVAL_EPISODES)]
    return {k: float(np.mean([e[k] for e in eps])) for k in ("return", "steps", "distance", "ended_early")}


def rollout_round(env, env_id, w, seed, round_no):
    scale = env.action_space.high
    policy = lambda o: act(w, o, scale).astype(np.float32)
    eps, trace = [], []
    for k in range(EPISODES_PER_ROUND):
        result, rows = episode(env, policy, seed * 1000 + round_no * EPISODES_PER_ROUND + k, trace=(k == 0))
        if env_id not in MOVES_FORWARD:
            result.pop("distance")
        eps.append(result)
        if k == 0:
            picks = np.unique(np.linspace(0, len(rows) - 1, min(30, len(rows))).astype(int))
            # the first few steps in a row show how things start to go wrong
            picks = np.unique(np.concatenate([picks, np.arange(min(10, len(rows)))]))
            trace = [rows[i] for i in picks]
    return eps, trace


# ---------------------------------------------------------------- the model as editor
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["diagnosis", "start_from", "edits"],
    "properties": {
        "diagnosis": {"type": "string"},
        "start_from": {"type": "string", "enum": ["current", "best"]},
        "edits": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["layer", "row", "col", "value"],
            "properties": {"layer": {"type": "string", "enum": ["W1", "b1", "W2", "b2"]},
                           "row": {"type": "integer"}, "col": {"type": "integer"}, "value": {"type": "number"}}}},
    },
}
SYSTEM = """You improve a small control policy by setting its weights by hand. No gradient training happens.
The policy is: action = scale * tanh(W2 @ tanh(W1 @ obs + b1) + b2).
W1 is [hidden unit][input], b1 is [hidden unit], W2 is [motor][hidden unit], b2 is [motor]. There is no memory or clock.
Each round you see the weights and what happened in 8 episodes. Explain what is going wrong, then return new values for any weights.
For b1 and b2 set col to 0. Values must be between -20 and 20. You may change as many weights as you need.
start_from="best" applies your edits to the best weights so far instead of the current ones."""


def build_prompt(env_id, env, w, eps, trace, history, scores_only):
    names, motors = obs_names(env_id, env), motor_names(env_id, env)
    fmt = lambda a: "[" + ", ".join(f"{x:.3g}" for x in a) + "]"
    text = [f"Task: {env_id}. {GOALS[env_id]}", f"One step lasts {env.unwrapped.dt:.3f} s.",
            "Inputs (index name): " + "; ".join(f"{i} {n}" for i, n in enumerate(names)),
            "Motors (index name): " + "; ".join(f"{i} {n}" for i, n in enumerate(motors)),
            f"Action scale: {fmt(env.action_space.high)}", f"Hidden units: {HIDDEN}", "", "Current weights:"]
    for key in ("W1", "b1", "W2", "b2"):
        if w[key].ndim == 1:
            text.append(f"{key} = {fmt(w[key])}")
        else:
            text += [f"{key}[{r}] = {fmt(row)}" for r, row in enumerate(w[key])]
    if history:
        text += ["", "Earlier rounds:"] + [
            f"round {h['round']}: mean return {h['mean_return']:.1f}" + ("" if scores_only else f"; your diagnosis: {h['diagnosis']}")
            for h in history]
    text += ["", "This round:"]
    if scores_only:
        text.append("Episode returns: " + fmt([e["return"] for e in eps]))
    else:
        text += [f"episode {i}: " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) if k != "reward_terms"
                                                else {a: round(b, 1) for a, b in v.items()} for k, v in e.items()})
                 for i, e in enumerate(eps)]
        text.append("Sampled steps of episode 0 (step | inputs | actions):")
        text += [f"{t} | {fmt(o)} | {fmt(a)}" for t, o, a in trace]
    return "\n".join(text)


class BudgetReached(Exception):
    pass


class ClaudeEditor:
    def __init__(self, out_dir, budget, client=None):
        import anthropic
        self.client = client or anthropic.Anthropic()
        self.file, self.budget = Path(out_dir) / "spend.json", budget

    def spent(self):
        return json.loads(self.file.read_text())["dollars"] if self.file.exists() else 0.0

    def key(self, prompt):
        return hashlib.sha256((MODEL + SYSTEM + prompt).encode()).hexdigest()[:24]

    def reply_file(self, key):
        return self.file.parent / "replies" / f"{key}.json"

    @staticmethod
    def request(prompt):
        return dict(model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM, thinking={"type": "adaptive"},
                    output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
                    messages=[{"role": "user", "content": prompt}])

    @staticmethod
    def read(reply, price_factor=1.0):
        """Turn an API reply into (edits or None, cost and token record)."""
        u = reply.usage
        cost = (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) * price_factor
        meta = {"model": reply.model, "stop_reason": reply.stop_reason,
                "input_tokens": u.input_tokens, "output_tokens": u.output_tokens, "dollars": cost}
        if reply.stop_reason != "end_turn":
            return None, meta
        return json.loads("".join(b.text for b in reply.content if b.type == "text")), meta

    # ---- batches: half price, answered later
    @property
    def batch_file(self):
        return self.file.parent / "pending_batch.json"

    def submit(self, prompts):
        """Send {key: prompt} as one batch, as many as the spending cap allows."""
        chosen, reserved = {}, 0.0
        for key, prompt in prompts.items():
            worst = 0.5 * (len(prompt) / 3 * PRICE_IN + MAX_TOKENS * PRICE_OUT)
            if self.spent() + reserved + worst > self.budget:
                break
            chosen[key], reserved = prompt, reserved + worst
        if not chosen:
            raise BudgetReached(f"spent ${self.spent():.2f}; another call could pass the ${self.budget} cap")
        batch = self.client.messages.batches.create(
            requests=[{"custom_id": k, "params": self.request(p)} for k, p in chosen.items()])
        save_json(self.batch_file, {"id": batch.id})
        print(f"Sent batch {batch.id} with {len(chosen)} requests")

    def collect(self, poll_seconds=30):
        """Wait for the batch that is out, if any, and keep its replies. Safe to run again after a disconnect."""
        if not self.batch_file.exists():
            return None
        batch_id = json.loads(self.batch_file.read_text())["id"]
        while True:
            batch = self.client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                break
            print(f"  waiting for batch {batch_id}: {batch.request_counts.processing} still processing")
            time.sleep(poll_seconds)
        good, problems = 0, []
        for item in self.client.messages.batches.results(batch_id):
            saved = self.reply_file(item.custom_id)
            if item.result.type != "succeeded":
                problems.append(str(getattr(item.result, "error", item.result.type)))
                continue
            good += 1
            if saved.exists():
                continue
            message = item.result.message
            try:
                answer, meta = self.read(message, 0.5)
            except json.JSONDecodeError:
                answer, meta = None, {"model": message.model, "stop_reason": "bad_json", "dollars":
                                      0.5 * (message.usage.input_tokens * PRICE_IN + message.usage.output_tokens * PRICE_OUT)}
            save_json(saved, [answer, meta])
            save_json(self.file, {"dollars": self.spent() + meta["dollars"]})
        self.batch_file.unlink()
        return good, problems

    def __call__(self, prompt):
        saved = self.reply_file(self.key(prompt))
        if saved.exists():
            return tuple(json.loads(saved.read_text()))
        worst = len(prompt) / 3 * PRICE_IN + MAX_TOKENS * PRICE_OUT
        if self.spent() + worst > self.budget:
            raise BudgetReached(f"spent ${self.spent():.2f}; the next call could pass the ${self.budget} cap")
        with self.client.beta.messages.stream(
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **self.request(prompt),
        ) as stream:
            reply = stream.get_final_message()
        answer, meta = self.read(reply)
        save_json(self.file, {"dollars": self.spent() + meta["dollars"]})
        if answer is not None:
            save_json(saved, [answer, meta])
        return answer, meta


def apply_edits(w, edits):
    new = {k: v.copy() for k, v in w.items()}
    applied = rejected = 0
    for e in edits:
        a = new[e["layer"]]
        index = (e["row"],) if a.ndim == 1 else (e["row"], e["col"])
        ok = all(0 <= i < n for i, n in zip(index, a.shape)) and np.isfinite(e["value"]) and abs(e["value"]) <= 20
        if ok:
            a[index] = e["value"]
            applied += 1
        else:
            rejected += 1
    return new, applied, rejected


# ---------------------------------------------------------------- methods
class EditingRun:
    """One llm, llm_scores_only or random run. Saved after every step, so it resumes where it stopped."""

    def __init__(self, env_id, method, seed, out_dir):
        self.env_id, self.method, self.seed, self.out_dir = env_id, method, seed, out_dir
        self.path = Path(out_dir) / f"{env_id}_{method}_seed{seed}.json"
        self.env = make_env(env_id)
        self.scale = self.env.action_space.high
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            w = init_weights(self.env.observation_space.shape[0], self.env.action_space.shape[0], seed)
            self.state = {"env": env_id, "method": method, "seed": seed, "rounds": [], "weights": to_json(w),
                          "best": {"return": None, "weights": to_json(w)}, "curve": [{"episodes": 0, **self.score(w)}]}
        self.new_rounds = not self.done

    @property
    def done(self):
        return len(self.state["rounds"]) >= ROUNDS

    def score(self, w):
        return evaluate(self.env, lambda o: act(w, o, self.scale).astype(np.float32))

    def prepare(self):
        """Run this round's episodes. Returns the prompt for the model, or None for random."""
        pending = self.state.get("pending")
        if pending is None:
            r = len(self.state["rounds"])
            w = from_json(self.state["weights"])
            eps, trace = rollout_round(self.env, self.env_id, w, self.seed, r)
            mean = float(np.mean([e["return"] for e in eps]))
            if self.state["best"]["return"] is None or mean > self.state["best"]["return"]:
                self.state["best"] = {"return": mean, "weights": self.state["weights"]}
            pending = {"round": r, "mean_return": mean, "episodes": eps}
            if self.method != "random":
                history = [{"round": h["round"], "mean_return": h["mean_return"], "diagnosis": h.get("diagnosis", "")}
                           for h in self.state["rounds"]]
                pending["prompt"] = build_prompt(self.env_id, self.env, w, eps, trace, history,
                                                 self.method == "llm_scores_only")
            self.state["pending"] = pending
            save_json(self.path, self.state)
        return pending.get("prompt")

    def finish(self, answer=None, meta=None):
        """Apply the model's edits (or random ones), test them and save."""
        record = self.state.pop("pending")
        w = from_json(self.state["weights"])
        r = record["round"]
        if self.method == "random":
            base = from_json(self.state["best"]["weights"])
            rng = np.random.default_rng([self.seed, r])
            new = {k: v + rng.normal(0, 0.3, v.shape) for k, v in base.items()}
        else:
            record.update(reply=answer, call=meta)
            if answer is None:  # refusal, cut off or bad format: keep the weights
                new = w
                record["diagnosis"] = "no usable reply"
            else:
                base = from_json(self.state["best"]["weights"]) if answer["start_from"] == "best" else w
                new, record["applied"], record["rejected"] = apply_edits(base, answer["edits"])
                record["diagnosis"] = answer["diagnosis"]
        self.state["weights"] = to_json(new)
        self.state["rounds"].append(record)
        # random search keeps the best weights it has tried; the model's methods are scored on their latest edit
        tested = from_json(self.state["best"]["weights"]) if self.method == "random" else new
        self.state["curve"].append({"episodes": (r + 1) * EPISODES_PER_ROUND, **self.score(tested)})
        save_json(self.path, self.state)
        print(f"  {self.env_id} {self.method} seed {self.seed}: after {(r + 1) * EPISODES_PER_ROUND} episodes "
              f"test return {self.state['curve'][-1]['return']:.1f}")

    def close(self):
        self.env.close()
        movie = video_path(self.out_dir, self.env_id, self.method, self.seed)
        if self.done and (self.new_rounds or not movie.exists()):
            record_weights(self.env_id, self.state["best"]["weights"] if self.method == "random"
                           else self.state["weights"], movie)


def run_editing(env_id, method, seed, out_dir, editor=None):
    """One run, one model call at a time."""
    run = EditingRun(env_id, method, seed, out_dir)
    while not run.done:
        prompt = run.prepare()
        run.finish(*(editor(prompt) if prompt is not None else ()))
    run.close()
    return run.state


def run_ppo(env_id, method, seed, out_dir, long_steps=1_000_000, checkpoint_every=50_000):
    """ppo32 stops after 32 episodes. ppo_long runs for long_steps steps.

    The trained model is saved. A long run that was interrupted, or that you ask to make longer,
    carries on from its last checkpoint.
    """
    name = f"{env_id}_{method}_seed{seed}"
    path = Path(out_dir) / f"{name}.json"
    model_file = Path(out_dir) / "checkpoints" / f"{name}.zip"
    progress_file = model_file.with_suffix(".json")
    movie = video_path(out_dir, env_id, method, seed)
    few = method == "ppo32"
    done = json.loads(path.read_text()) if path.exists() else None
    finished = done is not None and (few or done["steps"] >= long_steps)
    if finished and (movie.exists() or not model_file.exists()):
        return done

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    env = Monitor(make_env(env_id))
    before = {"episodes": 0, "seconds": 0.0}
    if model_file.exists() and not few:
        model = PPO.load(model_file, env=env, device="cpu")
        if progress_file.exists():
            before = json.loads(progress_file.read_text())
    else:
        # 32 episodes can be only a few hundred steps, so ppo32 updates more often than the default.
        extra = {"n_steps": 64, "batch_size": 32} if few else {}
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0,
                    policy_kwargs={"net_arch": [HIDDEN], "activation_fn": torch.nn.Tanh}, **extra)
    start = time.time()

    def save():
        model_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = model_file.with_name("tmp_" + model_file.name)
        model.save(tmp)
        os.replace(tmp, model_file)
        save_json(progress_file, {"episodes": before["episodes"] + len(env.get_episode_rewards()),
                                  "seconds": before["seconds"] + time.time() - start})

    class Keeper(BaseCallback):
        count = 0
        saved_at = model.num_timesteps

        def _on_rollout_start(self):  # the previous update is finished here
            if not few and self.num_timesteps - self.saved_at >= checkpoint_every:
                save()
                self.saved_at = self.num_timesteps

        def _on_step(self):
            self.count += int(np.sum(self.locals["dones"]))
            return not few or self.count < ROUNDS * EPISODES_PER_ROUND

    if not finished:
        left = 10_000_000 if few else long_steps - model.num_timesteps
        if left > 0:
            model.learn(total_timesteps=left, callback=Keeper(), reset_num_timesteps=model.num_timesteps == 0)
        save()

    test_env = make_env(env_id)
    low, high = test_env.action_space.low, test_env.action_space.high
    policy = lambda o: np.clip(model.predict(o, deterministic=True)[0], low, high)
    if not finished:
        result = evaluate(test_env, policy)
        progress = json.loads(progress_file.read_text())
        episodes = ROUNDS * EPISODES_PER_ROUND if few else progress["episodes"]
        done = {"env": env_id, "method": method, "seed": seed, "steps": int(model.num_timesteps),
                "seconds": progress["seconds"], "curve": [{"episodes": episodes, **result}]}
        save_json(path, done)
        print(f"  {env_id} {method} seed {seed}: test return {result['return']:.1f} after {model.num_timesteps} steps")
    record(env_id, policy, movie)
    return done


def run(level, methods, seeds, out_dir, budget=20.0, ppo_steps=1_000_000, editor=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if editor is None and any(m.startswith("llm") for m in methods):
        editor = ClaudeEditor(out_dir, budget)
    for env_id in LEVELS[level]:
        stopped = None
        try:
            for seed in seeds:
                for method in methods:
                    if method.startswith("ppo"):
                        run_ppo(env_id, method, seed, out_dir, ppo_steps)
                    else:
                        run_editing(env_id, method, seed, out_dir, editor)
        except BudgetReached as stop:
            stopped = stop
        show_videos(out_dir, env_id, methods, seeds[0])
        if stopped:
            print("STOPPED:", stopped)
            return
    if isinstance(editor, ClaudeEditor):
        print(f"Total spent on the model so far: ${editor.spent():.2f}")


def run_batched(levels, methods, seeds, out_dir, budget=20.0, client=None, poll_seconds=30):
    """The llm runs, but each round of every run goes to Anthropic as one half-price batch.

    levels can be one number or a list. If Colab disconnects, just run it again.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [levels] if isinstance(levels, int) else list(levels)
    envs = [e for level in levels for e in LEVELS[level]]
    editor = ClaudeEditor(out_dir, budget, client)
    runs = [EditingRun(e, m, seed, out_dir) for e in envs for seed in seeds for m in methods]
    failures = 0
    while True:
        outcome = editor.collect(poll_seconds)
        if outcome is not None:
            good, problems = outcome
            failures = 0 if good else failures + 1
            if problems:
                print(f"  {len(problems)} requests failed and will be sent again. First: {problems[0][:300]}")
            if failures >= 3:
                raise RuntimeError("three batches in a row failed completely: " + problems[0][:500])
        waiting = {}
        for run in runs:
            while not run.done:
                prompt = run.prepare()
                if prompt is None:
                    run.finish()
                    continue
                key = editor.key(prompt)
                if editor.reply_file(key).exists():
                    run.finish(*json.loads(editor.reply_file(key).read_text()))
                    continue
                waiting[key] = prompt
                break
        if not waiting:
            break
        try:
            editor.submit(waiting)
        except BudgetReached as stop:
            print("STOPPED:", stop)
            break
    for run in runs:
        run.close()
    for env_id in envs:
        show_videos(out_dir, env_id, methods, seeds[0])
    print(f"Total spent on the model so far: ${editor.spent():.2f}")


# ---------------------------------------------------------------- checks and results
def selftest(level):
    """No model, no cost: names line up with the simulator, and each motor moves its own joint."""
    for env_id in LEVELS[level]:
        env = make_env(env_id)
        model = env.unwrapped.model
        n_obs, n_act = env.observation_space.shape[0], env.action_space.shape[0]
        assert len(obs_names(env_id, env)) == n_obs, (env_id, len(obs_names(env_id, env)), n_obs)
        assert len(motor_names(env_id, env)) == n_act
        for i in range(n_act):
            joint = model.actuator_trnid[i, 0]
            moved = []
            for push in (-0.5, 0.5):
                env.reset(seed=0)
                action = np.zeros(n_act, np.float32)
                action[i] = push * env.action_space.high[i]
                env.step(action)
                moved.append(env.unwrapped.data.qvel[model.jnt_dofadr[joint]])
            assert moved[1] > moved[0], (env_id, "motor", i, moved)
        print(f"OK {env_id}: {n_obs} inputs, {n_act} motors, "
              f"{sum(v.size for v in init_weights(n_obs, n_act, 0).values())} weights")
        env.close()


def results(out_dir):
    rows = {}
    for path in sorted(Path(out_dir).glob("*_seed*.json")):
        s = json.loads(path.read_text())
        rows.setdefault((s["env"], s["method"]), []).append(s["curve"])
    order = [e for level in LEVELS.values() for e in level]
    print(f"{'environment':27}{'method':17}{'episodes':>9}{'seeds':>6}{'test return':>13}{'spread':>8}{'distance':>10}")
    for env_id, method in sorted(rows, key=lambda k: (order.index(k[0]) if k[0] in order else len(order), k[0], k[1])):
        last = [c[-1] for c in rows[(env_id, method)]]
        r = [c["return"] for c in last]
        d = f"{np.mean([c['distance'] for c in last]):.2f}" if env_id in MOVES_FORWARD else "-"
        print(f"{env_id:27}{method:17}{last[0]['episodes']:>9}{len(r):>6}{np.mean(r):>13.1f}{np.std(r):>8.1f}{d:>10}")
    return rows


def plot(out_dir):
    import matplotlib.pyplot as plt
    rows = results(out_dir)
    envs = [e for level in LEVELS.values() for e in level if any(k[0] == e for k in rows)]
    if not envs:
        return
    fig, axes = plt.subplots(1, len(envs), figsize=(5 * len(envs), 3.5), squeeze=False)
    for ax, env_id in zip(axes[0], envs):
        for (e, method), curves in rows.items():
            if e != env_id:
                continue
            if method.startswith("ppo"):
                ax.axhline(np.mean([c[-1]["return"] for c in curves]), ls="--" if method == "ppo32" else ":",
                           color="gray", label=method)
            else:
                n = min(len(c) for c in curves)
                ax.plot([p["episodes"] for p in curves[0][:n]],
                        np.mean([[p["return"] for p in c[:n]] for c in curves], axis=0), marker="o", label=method)
        ax.set_title(env_id)
        ax.set_xlabel("training episodes")
        ax.set_ylabel("test return")
        ax.legend()
    plt.tight_layout()
    plt.savefig(Path(out_dir) / "curves.png", dpi=120)
    plt.show()
