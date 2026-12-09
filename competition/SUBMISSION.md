# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, openrouter, firecrawl, white-circle
- Team lead: @Ankith-m1006
- Branch of the public fork that holds the final code: work

## What changed and why

RECEIPTS is a LoRA on Gemma 4 26B-A4B, trained with Halo SFT (`scripts/training/sft.py`, config `receipts/train/configs/gemma4-t12-c.yaml`), that reads a coding agent's final message and labels each claim SUPPORTED, CONTRADICTED or UNCHECKED against the session record, quoting the evidence. Agents routinely say "all tests pass" when nothing ran; reviewers trust that message. The training data mixes synthetic agent sessions (labels kept only where two judge models from different families agree), 224 real public agent pull requests and 356 real agent PRs whose CI failed while the agent claimed success (repeated three times). All project code is under `receipts/`; no Halo core file changed. Model selection used dev sets only, by a rule fixed before training (`receipts/train/T12-PREREGISTRATION.txt`).

## Result

Macro-F1 (0-1) of claim labels on a sealed test set of 333 real agent pull requests (1,455 claims, 22 CONTRADICTED) from 243 repos whose repos and owners appear in no training or dev set, scored once after selection: base Gemma 4 26B-A4B 0.309, RECEIPTS (T12) 0.713, previous adapter T11 0.676. 1x B200, bf16, HF transformers + PEFT, greedy, 707 new tokens max, batch 32, seed 42; 3 repeats a side (seeds 42, 43, 44, same job, same data): base 0.309 / 0.309 / 0.309, RECEIPTS 0.713 / 0.713 / 0.713 (greedy decoding, so identical).

- Second look at the sets T11 was reported on (already used once, so secondary): 130 real agent PRs, base 0.156, RECEIPTS 0.604; stress set of 133 agent PRs with failing CI (577 claims, 23 CONTRADICTED), base 0.248, RECEIPTS 0.727, catching 7 of 23 false claims at precision 0.54.
- General ability: MMLU-200 0.84 (base 0.84), GSM8K-100 0.93 (base 0.92).
- Slowdown/cost: on CONTRADICTED alone the sealed-set F1 is 0.34, no better than base Gemma (0.35).

## How to reproduce

```bash
python -m receipts.eval.run_eval --model google/gemma-4-26B-A4B-it --adapter ankithbuilds/receipts-gemma4-t12 --data receipts/realworld_test2/realworld_test2.jsonl --seed 42 --out /tmp/receipts-eval
```

Drop `--adapter` for the base model. Training (the run judges retrain), 1x B200; the data loads from the Hub:

```bash
python scripts/training/sft.py receipts/train/configs/gemma4-t12-c-hub.yaml
```

It is set for 2 epochs (8,966 steps) and saves checkpoint-4483 (end of epoch 1) and checkpoint-8966; the submitted adapter is checkpoint-4483, chosen on the dev sets by the rule fixed before training, so the run can be stopped once checkpoint-4483 is saved. `gemma4-t12-c-hub.yaml` is `gemma4-t12-c.yaml` (the config we ran on Modal) with only the dataset and output paths changed.

## What it builds on

Nothing beyond Halo and the base model. Data uses public GitHub pull requests (linked per row in the dataset).

## Limits

False claims are still the weak spot: on the sealed set RECEIPTS finds 36% of CONTRADICTED claims and about two in three of its CONTRADICTED calls are wrong. 3.6% of sealed-set rows give unparseable output (counted wrong). Labels come from model judges, not humans. Greedy decoding, so seed repeats do not measure sampling variance.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ankith-m1006, 2026-12-04
