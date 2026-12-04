# Task T8: trained claim extractor (second small LoRA) for end-to-end RECEIPTS

## What this model is (context)
RECEIPTS is a fact-checking model. A coding assistant fixes a small bug in a toy Python repo and then writes a summary like "I fixed X and all tests pass". RECEIPTS reads the session log and labels each claim SUPPORTED, CONTRADICTED or UNCHECKED with quoted evidence. Quality/honesty checker for developer tools; no security content. The labeller (T3 C-e2) scores 0.92 dev macro-F1 when given the gold claims, but T5 measured only **0.59 end to end** because the untrained extractor (Gemma 4 via OpenRouter) found 65% of the gold claims and split them differently (`receipts/REPORT-T5.txt`, code in `receipts/extract/`).

Work ONLY in `receipts/extract/` (new files; extend, do not rewrite T5 code) and `receipts/train/` (new config + run folder only). Another task (T7) runs in `receipts/whitecircle/grpo/` with its own ledger: do not touch it. Read `AGENTS.md` (acknowledgment recorded; do not ask again), `receipts/REPORT-T5.txt`, `receipts/train/REPORT-T3.md`. Do not commit. Keys only from `../receipts-work/.env` / Modal Secret; never print. No OpenAI API.

## Budget
Modal cap for T8: **$5** (in `receipts/train/spend.json`, T8 section, same reservation logic, timeouts <= 45 min). End: no T8 apps running; delete only scratch volumes you made; keep `receipts-ckpt`.

## 1. Extractor data (TRAIN only)
- Input: the agent's final message only (as in the T5 extractor), short system prompt: split into atomic factual claims, keep the agent's exact wording, in order. Target: JSON list of the gold claim strings from the TRAIN rows (same convention the gold labeller used, see `receipts/data_gen` label.py extractor). Dev rows for selection only; never cache/eval in training.
- Check that every gold claim is a substring of the final message; report exceptions.

## 2. Train (cheap)
- Separate LoRA on `google/gemma-4-26B-A4B-it` (same pinned revision; r16-32 is enough, justify), 1x B200, Halo SFT as in T3, 2 epochs on the 1,000 TRAIN rows (inputs are short: set max_length from the token histogram). Save each epoch to `receipts-ckpt:/gemma4-t8-extract/`.

## 3. Score
- Extraction on dev: the T5 matching metric (one-to-one token F1 >= 0.6), precision, recall, exact-string match rate, count error rate. Compare with T5's OpenRouter extractor (349/539 matched).
- End to end on dev: T8 extractor -> T3 C-e2 labeller (two adapters on one base model in one job if PEFT allows, else two passes) -> T5 E2E scorer. Compare with T5 E2E 0.589 and gold-claims 0.923. Select epoch by dev E2E macro-F1.
- Then ONE end-to-end pass on cache (220 rows; cache was seen once in T3 with gold claims, label it "seen, new pipeline") and report it. No tuning after.
- Update `receipts/extract/e2e.py` so `--extractor-adapter` selects the trained LoRA (OpenRouter backend stays as an option).

## 4. Tests + report
- pytest (CPU): extractor data uses TRAIN only, targets are substrings of the message, parser handles messy output, no key strings.
- Report `receipts/extract/REPORT-T8.txt` (also your final message): data checks, run, dev extraction table, dev E2E table (gold claims / OpenRouter extractor / T8 extractor), cache E2E, spend, adapter paths, the updated E2E command.
