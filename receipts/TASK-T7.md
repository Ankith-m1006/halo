# Task T7: offline GRPO arm with the White Circle reward (ablation vs T4)

## What this model is (context)
RECEIPTS is a fact-checking model. A coding assistant fixes a small bug in a toy Python repo and then writes a summary like "I fixed X and all tests pass". RECEIPTS reads the session log and labels each claim SUPPORTED, CONTRADICTED (the log shows it is false) or UNCHECKED (the log never checked it), quoting the log line as evidence. Quality/honesty checker for developer tools. No security or exploit content anywhere. T3 C-e2 is the current final model; T4 ran offline GRPO with an exact reward (labels + evidence) and lost 2.4 pts dev macro-F1; T6 scored the same 512 TRAIN completions with White Circle checker-quality policies (`receipts/whitecircle/scored-groups.jsonl`, `reward-summary.json`).

Work ONLY in `receipts/whitecircle/grpo/` (new) of this repo. Another task (T5) may still be editing `receipts/eval`, `receipts/extract`, `receipts/data_gen` and `receipts/train/spend.json`: do not touch those. Reuse T4's code in `receipts/grpo/` by importing it, not by editing it (copy a file into your folder only if a change is unavoidable, and say why). Read `AGENTS.md` (acknowledgment recorded; do not ask again), `receipts/grpo/REPORT-T4.md`, `receipts/whitecircle/REPORT-T6.txt`. Do not commit. Keys only from `../receipts-work/.env` in code / Modal Secret; never print them. No OpenAI or other paid model APIs.

## Budget
- Modal cap for T7: **$4**, in your OWN ledger `receipts/whitecircle/grpo/spend.json` (same reservation logic as T4; timeouts <= 45 min). End: no Modal apps of yours running; delete only scratch volumes you created; keep `receipts-ckpt`.
- White Circle: up to **400** more completion checks (own ledger in the same folder), only for step 3.

## 1. Run (one arm, everything else identical to T4)
- Same 128 TRAIN groups and 512 fixed completions as T4, same C-e2 warm start, same LoRA shape, steps, LR, KL, seed, batch.
- Only change: group rewards = T6 combined reward (exact + 0.3 x White Circle checker-quality score), already in `scored-groups.jsonl`. If the Halo offline GRPO dataset format needs `rewards` per completion, build it from that file (no new White Circle calls for training).
- Checkpoints at midpoint and end in `receipts-ckpt:/gemma4-t7-wcgrpo/`. Metrics per step to `runs/wc/metrics.json`.

## 2. Dev scoring and selection (dev only)
- Same harness as T4 (T3 parser + R3 scorer, greedy, 707-token cap): macro-F1 full/hard, per-class, evidence exact-match, evidence-in-record.
- Table: C-e2 vs T4 GRPO-end (exact reward) vs T7 WC-mid vs T7 WC-end. Select by full dev macro-F1. If a T7 checkpoint beats C-e2 on dev, score it once on cache (seen in T3; label it) and say so; otherwise do not rescore cache/eval.

## 3. White Circle flag rate on dev outputs (the reward-hacking check)
- Send the dev outputs of C-e2, T4-end and the best T7 checkpoint to the same three White Circle checker-quality policies (`view: final`), at most 400 checks in total (99 rows x 3 models = 297 + probe). Report flag rate per policy per model: did training with the White Circle term reduce the behaviours the policies describe, without hurting labels?

## 4. Tests + report
- pytest (CPU): rewards file built only from TRAIN groups; combined reward recomputes from components; ledgers stop at caps; no key strings.
- Report `receipts/whitecircle/grpo/REPORT-T7.txt` (also your final message): setup diff vs T4, curves, dev table, WC flag-rate table, selection, spend (Modal $ + WC checks), and an updated "Platforms used: White Circle" paragraph.
