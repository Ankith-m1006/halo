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

RECEIPTS is a LoRA on Gemma 4 26B-A4B, trained with Halo SFT (`scripts/training/sft.py`, config `receipts/train/configs/gemma4-t11-b.yaml`), that reads a coding agent's final message and labels each claim SUPPORTED, CONTRADICTED or UNCHECKED against the session record, quoting the evidence. Agents routinely say "all tests pass" when nothing ran; reviewers trust that message. The training data mixes synthetic agent sessions (labels kept only where two judge models from different families agree) with 224 real public agent pull requests and their CI results. All project code is under `receipts/`; no Halo core file changed. Model selection used dev sets only, by a rule fixed before training.

## Result

Macro-F1 (0-1) of claim labels on 130 real agent pull requests (553 claims) from repos and owners not in training: base Gemma 4 26B-A4B 0.156, RECEIPTS 0.587 (rules baseline 0.364). 1x B200, bf16, HF transformers + PEFT, greedy, 707 new tokens max, batch 32, seed 42; 3 repeats a side (seeds 42, 43, 44, same job, same data): base 0.156 / 0.156 / 0.156, RECEIPTS 0.587 / 0.587 / 0.587 (greedy decoding, so identical).

- Synthetic holdouts (reporting only): eval 0.893, cache 0.918.
- Stress set (built after the model was frozen, scored once): 133 fresh agent PRs with failing CI, 577 claims, 23 CONTRADICTED, repos and owners disjoint from all other data: base 0.248, RECEIPTS 0.642; CONTRADICTED precision 1.00, recall 0.13 (`--data receipts/realworld_contra/realworld_contra.jsonl`).
- Slowdown/cost: synthetic dev drops from 0.923 (synthetic-only model) to 0.828.

## How to reproduce

```bash
python -m receipts.eval.run_eval --model google/gemma-4-26B-A4B-it --adapter ankithbuilds/receipts-gemma4-t11 --data receipts/realworld/realworld.jsonl --seed 42 --out /tmp/receipts-eval
```

Training (the run judges retrain), 1x B200, about 21 minutes; the data loads from the Hub:

```bash
python scripts/training/sft.py receipts/train/configs/gemma4-t11-b-hub.yaml
```

It trains 2 epochs (6,830 steps) and saves checkpoint-3415 (end of epoch 1) and checkpoint-6830; the submitted adapter is checkpoint-3415, chosen on the dev sets by the rule fixed before training. `gemma4-t11-b-hub.yaml` is `gemma4-t11-b.yaml` (the config we ran on Modal) with only the dataset and output paths changed.

Eval: 1 GPU, measured on B200, about 5 (generation 3.3 min base, 1.8 min ours, plus model load) minutes per side once the model is downloaded. Drop `--adapter` for the base model.

## What it builds on

Nothing beyond Halo and the base model. Data uses public GitHub pull requests (linked per row in the dataset).

## Limits

The real test set has one CONTRADICTED claim and the model misses it; on the stress set it catches 3 of 23, with no false alarms. 5.4% of real rows give unparseable output (counted wrong). Labels come from model judges, not humans. Real-PR gains cost synthetic accuracy. Greedy decoding, so seed repeats do not measure sampling variance.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Ankith-m1006, 2026-12-04
