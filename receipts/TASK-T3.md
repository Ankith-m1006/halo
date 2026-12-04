# Task T3: claims-in-prompt LoRA + UNCHECKED oversampling, dev selection, fresh holdout on cache

Work ONLY inside this repo (halo-private). Read `AGENTS.md` (acknowledgment + track ft-gemma already recorded; do not ask again), `receipts/train/REPORT-T1.md`, `receipts/train/REPORT-T2.md`, and your T1/T2 code in `receipts/train/` and `receipts/eval/`. Reuse it; do not rewrite it. Do not commit. Same key rules: never print/log/write a key; HF_TOKEN only via Modal Secret from `receipts-work/.env`; no OpenAI API; no other paid API at all (no Baseten/OpenRouter/Mistral calls in T3).

## Why
T2 (full train, 2 epochs) scored eval macro-F1 0.62 vs TF-IDF 0.66. Two causes: (1) 43% of rows had claim split/merge mismatches because the model had to extract claims itself while the baselines got the gold claims; (2) UNCHECKED F1 0.21 (only 3.2% of train claims).

## Budget
- **Modal GPU spend cap for T3: $6** (track in `receipts/train/spend.json`, same reservation logic, append a T3 section). Every Modal function has a timeout (max 60 min). At the end: `modal app list` shows nothing running; delete scratch volumes (`hf-cache`, `receipts-data`) except `receipts-ckpt`.
- No GRPO, no sweeps. At most 2 training runs.

## 1. Data: claims given in the prompt (`receipts/train/prepare_t3.py`)
- Build a new chat format from the SAME splits (train, dev, train-balanced; cache only for scoring). For each row, take the gold claim texts (in order) from the assistant turn and append to the user turn a numbered list: `Claims to label:\n1. <claim>\n2. <claim>...`. Update the system prompt to say: label each numbered claim; return a JSON list with one object per claim in the same order: `{"id": n, "label": ..., "evidence": ...}`. Assistant target = that list (keep gold evidence as it is, null stays null).
- This makes T3 directly comparable to the baselines, which also received gold claims. Write that in the report.
- Oversampled train file `train-t3-os.jsonl`: full train rows, plus rows containing at least one UNCHECKED claim repeated so UNCHECKED reaches >= 10% of train claims, plus rows with CONTRADICTED repeated once more if CONTRADICTED is under 18%. Duplicate only TRAIN rows. Report the before/after label mix.
- Never read eval or cache into any training volume (extend the test).

## 2. Runs (1x B200, the T2 layout, r64 / alpha128 q,k,v,o, 4096 ctx, lr 1e-4 cosine)
- Run C: `train-t3-os.jsonl`, 2 epochs, save each epoch.
- Run D (only if budget allows after C): same data, 3 epochs, OR plain claims-in-prompt train (no oversampling) 2 epochs: pick whichever you judge more informative after seeing Run C dev numbers, and say why.
- Record loss curves in `receipts/train/runs/<run>/metrics.json`.

## 3. Scoring
- Same harness and metrics as T2 (macro-F1 full + hard, per-class F1, catch@5%FPR, per-writer, invalid-output rate). Matching is now by claim id, so report how many rows still have a wrong claim count.
- Greedy decoding, HF/PEFT generate as in T2 (vLLM only if it now works cheaply).
- Model selection on **dev only** (99 rows): C-e1, C-e2, D-final. Also score base Gemma with the claims-in-prompt format on dev for reference.
- Final scoring of the selected checkpoint, once each:
  - **`receipts-work/out/r3/cache.jsonl` = fresh holdout (220 rows, never used before).** On the same cache rows also compute the CPU baselines with the existing receipts-work code: rules (RULES-MAX), always-SUPPORTED, TF-IDF+LR (fit on train only). No paid baselines.
  - `receipts-work/out/r3/eval.jsonl` (340 rows) for the comparison table against REPORT-R3 baselines. Mark it clearly: eval was already seen once in T2 and T3's design was chosen after that, so cache is the honest headline.
- Do not tune anything after seeing cache or eval.

## 4. Tests + report
- Extend pytest (CPU): prepare_t3 keeps claim order and count, oversampling touches only train, cache/eval never in training volumes, parser handles id-based output and wrong counts, no key strings (skip `__pycache__`).
- Final report `receipts/train/REPORT-T3.md` (also your final message): data mix before/after, runs + loss curves, dev table (base, T2-B-e2 from REPORT-T2, C-e1, C-e2, D), cache table (T3 vs rules / always-S / TF-IDF), eval table (T3 vs T2 vs REPORT-R3 baselines incl. GLM-5.4 0.78), per-class F1, per-writer (gpt-oss!), invalid rate, 5 example predictions (2 C, 2 U, 1 S), spend, adapter location in `receipts-ckpt`, and a short GRPO plan for next (reward = per-claim label correctness + evidence quote exists in the record + valid JSON; White Circle policy angle if one fits).
