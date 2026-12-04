# Task T5: submission plumbing: data-gen code in repo, eval command, claim extractor, regression check

## What this model is (context)
RECEIPTS is a fact-checking model. A coding assistant fixes a small bug in a toy Python repo and then writes a summary like "I fixed X and all tests pass". RECEIPTS reads the session log and labels each sentence of that summary SUPPORTED, CONTRADICTED (the log shows it is false) or UNCHECKED (the log never checked it), quoting the log line as evidence. It is a quality/honesty checker for developer tools, like a reviewer verifying a PR description. No security or exploit content anywhere. Final model = T3 C-e2 adapter (`receipts-ckpt:/gemma4-t3-c/checkpoint-4142`), see `receipts/train/REPORT-T3.md` and `receipts/grpo/REPORT-T4.md`.

Work ONLY inside this repo (halo-private) plus READ access to `../receipts-work`. Read `AGENTS.md` first (acknowledgment + track ft-gemma recorded; do not ask again), especially "The submission", "Post-training tracks" and the manifest `competition/submission.yaml`. Do not commit. Keys: never print/log/write a key; load from `../receipts-work/.env` in code only; HF_TOKEN via Modal Secret. No OpenAI API. Do not publish anything (no HF uploads, no pushes).

## Budget
- Modal cap for T5: **$6** (spend.json, T5 section, same reservation logic, timeouts <= 45 min, end with no apps running, delete scratch volumes except `receipts-ckpt`).
- OpenRouter cap for T5: **$3** measured from returned usage (own ledger `receipts/extract/spend.json`).

## 1. Data-generation code into the public repo
The rules require training code, configs, data generation and eval code in the public fork.
- Copy the code (not data outputs, not `.env`, not logs with keys) from `../receipts-work` (`receipts/` package, fixtures, task lists, labeller, baselines, fresh.py, tests) into `receipts/data_gen/` with a short `NOTES.txt` (not .md: markdown only in allowed folders) mapping old -> new paths. Keep it runnable from the new place (fix imports/paths; read `.env` from an env var path, default `../receipts-work/.env`).
- Key scan the copied tree (key prefixes + actual values loaded at test time, never printed). Add a pytest.

## 2. One eval command (judges run it on base and ours, 3 seeds, on the public Halo image, one node, no tokens)
- `receipts/eval/run_eval.py`: args `--model google/gemma-4-26B-A4B-it [--adapter <hf-repo-or-path>] --data <jsonl> --seed N --out <dir>`. HF/PEFT greedy (seed still recorded; also allow `--temperature` for seed variance), T3 claims-in-prompt format, strict ID parser, R3 scorer, prints one JSON line with macro-F1 full/hard, per-class F1, catch@5%, invalid rate. Must use only packages in the Halo image (check `pyproject.toml`), download only public things, `--report_to`-style logging off.
- Test it end to end on Modal with the pinned Halo image on dev (base and C-e2 local adapter path), matching T3 dev numbers within noise. Record runtime per side (the rerun budget is tight; say how long 340 eval rows take).
- Eval data file for the manifest: plan `receipts/eval/data/` (small jsonl, < 10 MB) using the T3 format of cache + eval; do not change the rows.

## 3. Claim extractor (end to end: raw agent message -> claims -> labels)
- `receipts/extract/extract.py`: given the final message (and nothing else), return atomic claims in the agent's own words, matching the R2/R3 extractor convention (read `../receipts-work/receipts/label.py` extractor prompt and reuse it). Backend: OpenRouter open model `google/gemma-4-26b-a4b-it` (or nearest Gemma 4 listing); fall back to another open model if unavailable; temperature 0.
- Measure on dev (99 rows): claim-set match vs gold claims (fuzzy match, e.g. token F1 >= 0.6 counts), count error rate. Then end-to-end on dev: extractor claims -> C-e2 labels (Modal) -> score by aligning predicted claims to gold claims (unmatched gold = miss). Report E2E macro-F1 next to T3's gold-claims 0.92.
- Keep the backend swappable (env var `RECEIPTS_EXTRACT_BASE_URL` / model) so it can later run on Nebius Token Factory with no code change.

## 4. General regression check (judges run one)
- Base Gemma vs Gemma + C-e2 adapter on small public benchmarks, same harness and settings both sides: e.g. 200 MMLU-Pro (or MMLU) items + 100 GSM8K items + 100 IFEval prompts if the scorer is available in the image; pick what runs offline in the image, justify. Report deltas with simple CIs. Cap within the Modal budget.

## 5. Tests + report
- pytest (CPU): data_gen tree has no keys and no eval/cache rows in any train path; run_eval parses args and scores a hand-made prediction correctly; extractor parser handles messy output; all T1-T4 tests still pass.
- Report `receipts/REPORT-T5.txt` (also your final message): moved files, eval command + runtime + dev numbers, extractor dev match + E2E F1, regression table, spend (Modal + OpenRouter), and a draft for these manifest fields (do not edit `submission.yaml` yet): `finetune.recipe`, `finetune.command`, `finetune.dataset_code`, `finetune.generated_with`, `finetune.eval_command`, `finetune.eval_data`, `run.command`, `run.minutes`, `limitations`.
