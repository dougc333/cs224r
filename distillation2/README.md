# distillation2 — Chapter 2 of the KD tutorial

Picks up where chapter 1 (directories `1/` … `7/`) left off.

**Chapter 1 recap (the chain of ideas):**
1. Student prob distribution from a model (Qwen3-0.6B, "the cat sat on the").
2. Teacher prob distribution (a stronger model) + `KL(teacher || student)` + top-10.
3. Temperature: higher `T` → softer distribution → approaches uniform.
4. Asymmetry of KL: `KL(teacher, student) ≠ KL(student, teacher)` on the diagram tokens.
5. Sampling (full distribution) vs top-k truncation — long tail transfer.
6. Sequence-level KD: teacher generates `n-1` tokens + last token, student trains on those sequences.
7. **The behavior-cloning failure**: an early student error never recovers; the student is never on the expert path.

**Chapter 2 question (task 2.1):**
> "if there is an error early in the sequence then the student never recovers.
> how to force the student back to the correct path once it diverges?"

That is the distribution-mismatch problem Behavior Cloning suffers from, and the
answer is the DAgger intervention (Ross, Gordon & Bagnell 2011): when the
student rolls out and leaves the expert path, the *teacher takes over* and
labels the student's own contexts. The student learns from its own induced
distribution, so it learns to recover.

## Tasks

- **2.1 — diagnose the compounding error, then pull the student back.**
  Teacher (Qwen3-1.7B) and student (Qwen3-0.6B) roll out from
  "The cat sat on the". Find the first divergence point, show the
  per-step `KL(teacher || student)` growing along the student's own
  trajectory (compounding), and show that when the student is put back on the
  expert path (teacher takeover) the error drops back to baseline.
  → `task_2_1.py`

- **2.2 — DAgger data collection.** Roll out the student, label its own
  contexts with the teacher, aggregate the dataset, (LoRA-)train the student,
  and re-measure divergence after training.

## Model / data layout

- `models/Qwen3-0.6B`  — student (cached copy + tokenizer)
- `models/Qwen3-1.7B`  — teacher (downloaded, gitignored)
- `results/`           — JSON + PNG artifacts per task (gitignored)

## Run

```bash
cd distillation2
MPLCONFIGDIR=./.mplcache python3 task_2_1.py
```

Requires `torch`, `transformers`, `huggingface_hub`, `matplotlib`.
