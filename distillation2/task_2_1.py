#!/usr/bin/env python3
"""
distillation2 / task_2_1.py
===========================
The compounding-error diagnosis, and the teacher-takeover fix.

Chapter 1 ended with the behavior-cloning failure mode (task 7):
    "if there is an error early in the sequence then the student never
     recovers. how to force the student back to the correct path once it
     diverges?"

That is the classic distribution-mismatch problem of Behavior Cloning (BC):
a student trained on *teacher* contexts is evaluated on its *own* contexts.
One early mistake puts it on a state it never trained on, and every further
step is predicted from an even further-off state -> the error compounds.

This script makes the failure concrete with the real models, then shows the
fix in miniature (the DAgger move):

    Step 1  Expert trajectory -- greedy rollout of the TEACHER (Qwen3-1.7B)
            from "The cat sat on the".
    Step 2  Student rollout -- greedy rollout of the STUDENT (Qwen3-0.6B)
            from the same prefix. Find the FIRST step where the student's
            top-1 leaves the teacher's path (the divergence point D).
    Step 3  Compounding -- along the STUDENT's own trajectory, evaluate the
            teacher on the same (student) context: per-step KL(teacher||student)
            grows after D. The student predicts from off-expert contexts.
    Step 4  Pull-back -- now feed the STUDENT the teacher's tokens (teacher
            takeover: the DAgger labeling step). Per-step KL collapses back to
            the small baseline: the student never "recovers" on its own; it
            has to be shown the expert context. Task 2.2 turns exactly these
            (student-context, teacher-label) pairs into a real training set.

Outputs:
    results/task_2_1_results.json   -- every number printed, machine-readable
    results/task_2_1.png            -- KL growth + trajectory figure

Usage:  cd distillation2 && python3 task_2_1.py
"""

import json
import os
import sys
from pathlib import Path

import torch

# --- paths ------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

STUDENT_DIR = MODELS / "Qwen3-0.6B"
TEACHER_DIR = MODELS / "Qwen3-1.7B"
PREFIX = "The cat sat on the"
N_STEPS = 8          # tokens to roll out after the prefix
TEMP = 1.0           # greedy rollout temperature (1.0 = raw softmax)

# --- device / dtype ---------------------------------------------------------
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "mps" else torch.float32
print(f"[env] device={DEVICE} dtype={DTYPE}")


# --- model loading ----------------------------------------------------------
def load_model(path: Path, name: str):
    from transformers import AutoModelForCausalLM

    print(f"[load] {name}: {path}")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(path), torch_dtype=DTYPE, low_cpu_mem_usage=True
        )
    except Exception as e:  # dtype fallback
        print(f"[load] dtype fallback for {name}: {e}")
        model = AutoModelForCausalLM.from_pretrained(
            str(path), torch_dtype=torch.float32, low_cpu_mem_usage=True
        )
    model.to(DEVICE)
    model.eval()
    return model


def load_tokenizer(path: Path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


# --- core math --------------------------------------------------------------
@torch.no_grad()
def step_probs(model, input_ids, temperature: float = 1.0):
    """Full-vocab softmax over the last token, given a context."""
    out = model(input_ids=input_ids.unsqueeze(0).to(DEVICE))
    logits = out.logits[0, -1].float() / temperature
    return torch.softmax(logits, dim=-1)


def kl_ts(probs_t: torch.Tensor, probs_s: torch.Tensor) -> float:
    """KL(teacher || student) = sum_t p_t (log p_t - log p_s)."""
    return float((probs_t * (probs_t.log() - probs_s.log())).sum().item())


def rollout(model, tok, prefix_ids, steps, temperature=1.0, seed=None):
    """Autoregressive rollout. Returns list of (context_ids, probs) and
    the per-step chosen top-1 (greedy) ids."""
    if seed is not None:
        torch.manual_seed(seed)
    ids = list(prefix_ids)
    ctxs, probs_list, top1_ids = [], [], []
    for _ in range(steps):
        probs = step_probs(model, torch.tensor(ids), temperature)
        top1 = int(probs.argmax().item())
        ctxs.append(list(ids))
        probs_list.append(probs)
        top1_ids.append(top1)
        ids = ids + [top1]
    return ctxs, probs_list, top1_ids


# --- pretty printing --------------------------------------------------------
def tok_str(tok, i: int) -> str:
    return tok.decode([i]).replace("\n", "\\n")


def print_trajectory(title, tok, ctxs, top1_ids, probs, mark_div=None):
    print(f"\n--- {title} ---")
    print(f"{'step':>4} | {'context (decoded)':<46} | top-1 token | p(top-1)")
    print("-" * 90)
    for i, (c, t, p) in enumerate(zip(ctxs, top1_ids, probs)):
        mark = "  <-- DIVERGES" if mark_div is not None and i == mark_div else ""
        p_top1 = float(p[t].item())
        print(
            f"{i:>4} | {tok.decode(c):<46} | {tok_str(tok, t):>11} | {p_top1:.4f}{mark}"
        )


# --- figure -----------------------------------------------------------------
def make_figure(results, tok):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    d = results
    D = d["divergence_step"]
    steps = list(range(len(d["free_kl"])))
    teacher_toks = d["teacher_tokens"]
    student_toks = d["student_tokens"]
    prefix_tokens = d["prefix_tokens"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    fig.suptitle(
        "distillation2 · task 2.1 — compounding error, and the teacher-takeover fix\n"
        "prefix: \"The cat sat on the\"   |   teacher: Qwen3-1.7B   student: Qwen3-0.6B",
        fontsize=12, fontweight="bold",
    )

    # left panel: KL curves
    ax1.plot(steps, d["free_kl"], "o-", color="#d1495b", lw=2.2,
             label="student free rollout  KL(teacher‖student)")
    ax1.plot(steps, d["oracle_kl"], "s-", color="#2a9d8f", lw=2.2,
             label="student pulled back on teacher path")
    if D is not None:
        ax1.axvline(D, color="#444", ls="--", lw=1.4)
        ax1.annotate(
            f"divergence at step {D}\nstudent picked "
            f"{d['student_tokens'][D]!r} ≠ teacher {d['teacher_tokens'][D]!r}",
            xy=(D, d["free_kl"][D]), xytext=(D + 0.6, d["free_kl"][D] * 0.45),
            fontsize=9.5, arrowprops=dict(arrowstyle="->", color="#444"),
        )
    ax1.set_xlabel("rollout step after prefix")
    ax1.set_ylabel("KL(teacher || student) on that step's context")
    ax1.set_title("per-step divergence: off-expert context grows the error", fontsize=11)
    ax1.legend(fontsize=9.5, loc="upper left")
    ax1.grid(alpha=0.3)
    ax1.set_xticks(steps)

    # right panel: token-path ribbons (teacher top, student bottom)
    ax2.set_xlim(-0.6, len(steps) - 0.4)
    ax2.set_ylim(-0.7, 1.9)
    ax2.axis("off")
    ax2.set_title("where the paths split (tokens at each step)", fontsize=11)
    colors = {"match": "#d8f3dc", "mismatch": "#ffd6d6"}

    def ribbon(y, label, toks, path_color):
        ax2.text(-0.45, y, label, ha="right", va="center", fontsize=10, fontweight="bold")
        for i, t in enumerate(toks):
            match = t == (d["teacher_tokens"][i] if False else d["teacher_tokens"][i])
            c = colors["match"] if match else colors["mismatch"]
            box = FancyBboxPatch(
                (i - 0.42, y - 0.33), 0.84, 0.66,
                boxstyle="round,pad=0.01", fc=c, ec="#666", lw=1.0,
            )
            ax2.add_patch(box)
            ax2.text(i, y, t, ha="center", va="center", fontsize=9, family="monospace")

    ribbon(1.0, "teacher", teacher_toks, None)
    ribbon(0.0, "student", student_toks, None)
    if D is not None:
        ax2.axvline(D, color="#d1495b", ls="--", lw=1.2, ymin=0.0, ymax=0.85)
        ax2.text(D, 1.62, "split", ha="center", fontsize=9, color="#d1495b")
    ax2.text(
        len(steps) / 2, -0.55,
        "green = agrees with teacher at that step · red = off the expert path",
        ha="center", fontsize=9, color="#555",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = RESULTS / "task_2_1.png"
    fig.savefig(out, dpi=150)
    print(f"\n[fig] saved {out}")


# --- main -------------------------------------------------------------------
def main():
    tok = load_tokenizer(STUDENT_DIR)
    student = load_model(STUDENT_DIR, "student (Qwen3-0.6B)")
    teacher = load_model(TEACHER_DIR, "teacher (Qwen3-1.7B)")

    prefix_ids = tok.encode(PREFIX)
    print(f"\n[prefix] {PREFIX!r} -> {prefix_ids} -> {tok.decode(prefix_ids)!r}")

    # --- step 1+2: the two rollouts -----------------------------------------
    t_ctxs, t_probs, t_top1 = rollout(teacher, tok, prefix_ids, N_STEPS, TEMP)
    s_ctxs, s_probs, s_top1 = rollout(student, tok, prefix_ids, N_STEPS, TEMP)

    # divergence: first step where the student's greedy choice differs from
    # the teacher's greedy choice on the same (still-common) context
    D = None
    for i in range(N_STEPS):
        if t_top1[i] != s_top1[i]:
            D = i
            break

    # --- per-step KL on each model's own trajectory --------------------------
    # free:   KL(teacher || student) evaluated on the STUDENT's context
    # oracle: KL(teacher || student) evaluated on the TEACHER's context
    free_kl, oracle_kl = [], []
    teacher_on_student_ctx = []  # teacher probs on student contexts
    for i in range(N_STEPS):
        p_t_on_s = step_probs(teacher, torch.tensor(s_ctxs[i]), TEMP)  # teacher on student ctx
        teacher_on_student_ctx.append(p_t_on_s)
        free_kl.append(kl_ts(p_t_on_s, s_probs[i]))
        oracle_kl.append(kl_ts(t_probs[i], step_probs(student, torch.tensor(t_ctxs[i]), TEMP)))

    # --- report --------------------------------------------------------------
    teacher_toks = [tok_str(tok, t) for t in t_top1]
    student_toks = [tok_str(tok, s) for s in s_top1]
    print_trajectory("TEACHER greedy rollout (expert path)", tok, t_ctxs, t_top1, t_probs)
    print_trajectory("STUDENT greedy rollout (own path)", tok, s_ctxs, s_top1, s_probs, D)

    print("\n--- per-step KL(teacher || student) ---")
    print(f"{'step':>4} | {'student ctx':<6} | {'teacher ctx':<6} | agree? | comment")
    print("-" * 78)
    for i in range(N_STEPS):
        agree = t_top1[i] == s_top1[i]
        comment = ""
        if i == D:
            comment = "<-- FIRST DIVERGENCE"
        elif D is not None and i > D:
            comment = "compounding off-expert states"
        print(
            f"{i:>4} | {free_kl[i]:>9.3f} | {oracle_kl[i]:>9.3f} | {str(agree):>5} | {comment}"
        )

    if D is None:
        print("\n[note] greedy student never left the teacher path in "
              f"{N_STEPS} steps — rerun with sampling (--sample) to force divergence.")
    else:
        # --- step 4: pull-back demo -----------------------------------------
        print(f"\n--- teacher takeover from step {D} ---")
        pulled = []
        for i in range(D, N_STEPS):
            p_s = step_probs(student, torch.tensor(t_ctxs[i]), TEMP)
            pulled.append(kl_ts(t_probs[i], p_s))
        print("student fed the TEACHER's contexts from the divergence point:")
        print(f"{'step':>4} | {'KL(T||S) free':>13} | {'KL(T||S) after pull-back':>24}")
        print("-" * 50)
        for j, k in enumerate(pulled):
            i = D + j
            print(f"{i:>4} | {free_kl[i]:>13.3f} | {k:>24.3f}")

        # confidence trap: student's confidence in its (wrong) choice at D
        p_wrong = float(s_probs[D][s_top1[D]].item())
        print(f"\n[confidence trap] at the divergence step the student was "
              f"{p_wrong:.1%} confident in its (wrong) pick — a BC student does "
              "not know it is lost.")

    # --- save ----------------------------------------------------------------
    results = {
        "prefix": PREFIX,
        "prefix_ids": prefix_ids,
        "prefix_tokens": [tok_str(tok, i) for i in prefix_ids],
        "n_steps": N_STEPS,
        "temperature": TEMP,
        "device": DEVICE,
        "teacher_model": "Qwen3-1.7B",
        "student_model": "Qwen3-0.6B",
        "teacher_tokens": teacher_toks,
        "student_tokens": student_toks,
        "teacher_top1_ids": t_top1,
        "student_top1_ids": s_top1,
        "free_kl": [round(x, 4) for x in free_kl],
        "oracle_kl": [round(x, 4) for x in oracle_kl],
        "divergence_step": D,
        "p_student_top1": [round(float(p[t].item()), 4) for p, t in zip(s_probs, s_top1)],
    }
    out = RESULTS / "task_2_1_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[out] saved {out}")

    make_figure(results, tok)


if __name__ == "__main__":
    main()
