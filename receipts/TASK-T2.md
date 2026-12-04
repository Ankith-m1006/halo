# Task T2: first real RECEIPTS LoRA runs + scoring on dev (and one eval pass)

Work ONLY inside this repo (halo-private). Read `AGENTS.md` (acknowledgment and track ft-gemma are already recorded; do not ask again), `receipts/train/REPORT-T1.md` and your T1 code in `receipts/train/`. Do not commit. Same key rules as T1: never print/log/write a key; HF_TOKEN only via Modal Secret from `receipts-work/.env`; no OpenAI API.

## Budget
- **Modal GPU spend cap for T2: $15** (track in `receipts/train/spend.json`, same reservation logic). Every Modal function has a timeout (max 60 min). At the end: `modal app list` shows nothing running; delete scratch volumes except `receipts-ckpt` (keep `hf-cache` this time if you will reuse it within the task, then delete it at the end).
- No GRPO, no hyperparameter sweeps.

## 1. Two real SFT runs (1x B200, the T1 layout)
- Run A: `gemma4-receipts-lora-real-balanced.yaml` (train-balanced, 2 epochs).
- Run B: same settings on full `train.jsonl` (2 epochs, ~2,000 steps; save each epoch).
- Keep dev eval loss per epoch. Record loss curves to `receipts/train/runs/<run>/metrics.json`.

## 2. Scoring harness (the important part)
- The real metric is the one our baselines used. Reuse, do not re-implement, the parsing + scoring in `C:/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/receipts/score.py` and the base-Gemma baseline code under `receipts-work/receipts/baselines/` (prompt, output parsing, how predictions are matched to gold claims). Copy what you need into `receipts/eval/` with a note of the source file; keep the same output format as `receipts-work/out/r3/gemma-preds.jsonl` so numbers are directly comparable to REPORT-R3 (macro-F1 full, hard subset, per-class F1, catch@5%FPR, per-writer).
- Generation: greedy (temperature 0), the same system/user prompt the model was trained on (the prompt in our chat rows), max new tokens enough for the longest gold answer in train + margin. Use vLLM with the LoRA adapter on Modal if it works on the Halo vLLM image (`public.ecr.aws/whitecircle/halo` vLLM tag pinned in the Makefile) or plain HF generate with PEFT if vLLM is a fight. Report invalid/unparseable output rate.
- Model selection on **dev only**: score Run A and Run B (final epoch, and epoch 1 if cheap) on the 99 dev rows. Pick the best by dev macro-F1.
- Then score **only the selected checkpoint once** on `receipts-work/out/r3/eval.jsonl` (this is the first time eval is read; do not tune anything after seeing it). Also score base Gemma (no adapter) on dev through the same harness as a sanity check that the harness reproduces REPORT-R3's base-Gemma level roughly.
- Never put eval or cache rows into any training data.

## 3. Tests + report
- Extend pytest (CPU): harness parses gold and a hand-made prediction correctly and gives the known F1; eval rows never enter training volumes; no key strings (skip `__pycache__`).
- Final report `receipts/train/REPORT-T2.md` (also your final message): runs, loss curves, dev table (A vs B vs base), eval table for the selected model next to REPORT-R3 baselines (rules 0.32, base Gemma 0.46, TF-IDF 0.66, GLM-5.4 0.78; full + hard + per class), invalid-output rate, 5 example predictions (2 CONTRADICTED, 2 UNCHECKED, 1 SUPPORTED; claim, gold, predicted, evidence text), spend, adapter locations, and what to change next (data, epochs, or move to GRPO).
