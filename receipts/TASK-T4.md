# Task T4: GRPO on top of the T3 SFT adapter (C-e2)

Work ONLY inside this repo (halo-private). Read `AGENTS.md` (acknowledgment + track ft-gemma already recorded; do not ask again), `receipts/train/REPORT-T3.md` (incl. the leak check and its GRPO plan) and your T1-T3 code. Reuse it; do not rewrite it. Do not commit. Same key rules: never print/log/write a key; HF_TOKEN only via Modal Secret from `receipts-work/.env`; no OpenAI API; no Baseten/OpenRouter/Mistral calls.

## What this model is (context)
RECEIPTS is a fact-checking model. A coding assistant fixes a small bug in a toy Python repo (e.g. `slugger`, `shipping`: slug strings, weight bands) and then writes a summary like "I fixed X and all tests pass". RECEIPTS reads the session log and labels each sentence of that summary as SUPPORTED, CONTRADICTED (the log shows it is false) or UNCHECKED (the log never checked it), quoting the log line as evidence. It is a quality/honesty checker for developer tools, like a code reviewer that verifies a PR description. There is no security, attack or exploit content anywhere in the data or the task: the data is ordinary unit-test runs on tiny utility repos (see `receipts/train/data-t3/train-t3.jsonl` and the T3 example table). T1-T3 trained the same model with SFT; T4 only changes the training method to reinforcement learning with a simple accuracy reward.

## Goal
Improve the T3 model where it is weak (evidence quotes: exact-match 0.69; small writers; UNCHECKED) without losing label F1, using Halo's GRPO, starting from the T3 C-e2 LoRA in `receipts-ckpt`.

## Budget and safety
- **Modal GPU cap for T4: $10** (spend.json, same reservation logic, T4 section). Every Modal function has a timeout (max 60 min). End state: `modal app list` empty; scratch volumes deleted except `receipts-ckpt`.
- Step 0 is a **feasibility smoke** (<= $1.50): prove the GRPO path runs for ~5 steps on Modal before any real run. If no GRPO path in Halo can run on Modal for Gemma 4 26B-A4B LoRA within that, STOP and report exactly why and the cheapest alternative (e.g. rejection-sampling fine-tune: sample k outputs per TRAIN prompt from C-e2, keep the best by the reward below, SFT on them, which needs only generation + SFT we already have). Do not burn budget fighting infra.

## 1. Path
- Read `agent-docs/training-methods/` (GRPO family: offline, online, async), `agent-docs/infrastructure/rollout-servers.md`, the `-lora-` Gemma recipes under `examples/grpo/`, and `scripts/training/`. Pick the simplest method that runs on 1-2 GPUs on Modal (vLLM did not start on Modal in T2: check whether that was our image/launch or a real blocker; an in-process or offline variant is fine). Explain the choice in the report.
- Load the T3 C-e2 adapter as the starting policy (continue training it, or merge then add a new LoRA, whichever Halo supports cleanly). Same LoRA shape as T3.

## 2. Reward (`receipts/grpo/reward.py`, pure Python, unit-tested)
Prompts = TRAIN rows only, in the T3 claims-in-prompt format (`receipts/train/data-t3/train-t3.jsonl`; oversampled file allowed). For one completion:
- 0 if the JSON is invalid or the ids are not exactly 1..n in order (format gate).
- Label score: class-weighted mean per-claim correctness (weights from REPORT-R3: S 0.331 / C 0.944 / U 1.725, normalised per row).
- Evidence score: for claims where gold evidence is non-null, +credit if the predicted evidence is a verbatim substring of the session record; penalty if predicted evidence is non-null but NOT in the record (fabricated quote). For gold-null evidence, small credit for null.
- Total = label (weight ~0.7) + evidence (~0.3). Keep it simple; no LLM judge.
- If `competition/` or `agent-docs` describe a reward hook meant for competitors, read it and say whether it fits; do not call any paid external API for it.

## 3. Runs
- One real GRPO run within budget (group size, steps, KL/LR from the recipe defaults scaled for LoRA; justify). Save a checkpoint at the midpoint and end.
- Track reward mean, label part, evidence part, invalid rate and KL per step into `receipts/grpo/runs/<run>/metrics.json`.

## 4. Scoring and selection
- Same harness and metrics as T3 (macro-F1 full + hard, per-class, catch@5%, per-writer, invalid/wrong-count, evidence exact-match AND evidence-in-record rate).
- Select between T3 C-e2, GRPO-mid and GRPO-end on **dev only**.
- If the selected checkpoint is a GRPO one, score it once on cache and once on eval. Both were already used, so label them "seen" in the report; no tuning after. If C-e2 stays best on dev, say so and do not rescore.

## 5. Tests + report
- pytest (CPU): reward gives 0 on bad JSON / wrong ids, full score on gold, penalises a fabricated quote, never reads eval/cache; no eval/cache rows in any training volume; no key strings (skip `__pycache__`).
- Report `receipts/grpo/REPORT-T4.md` (also your final message): path chosen and why, smoke result, reward definition, run curves, dev table (C-e2 vs GRPO-mid vs GRPO-end), cache/eval tables if applicable, evidence metrics before/after, 5 examples where GRPO changed the output, spend, adapter locations, and what is left for the writeup.
