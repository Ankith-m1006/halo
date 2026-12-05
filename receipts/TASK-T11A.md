# Task T11A: a second, disjoint set of public AI-agent pull requests for TRAINING (Firecrawl + Baseten judges)

## What this model is (context)
RECEIPTS is a fact-checking model for coding agents: given the record of what an agent did and the agent's own summary, it labels each claim in the summary SUPPORTED, CONTRADICTED (the record shows it is false) or UNCHECKED (the record never checked it), with a quoted line as evidence. T9 built `receipts/realworld/realworld.jsonl`: 130 public PRs opened by AI coding agents, used as a frozen real-world TEST set. On it the model over-decides: it was trained on synthetic sessions whose records are complete, so it calls CONTRADICTED/SUPPORTED where a real PR record (file list, CI checks, some patch excerpts) leaves the claim UNCHECKED. T11A collects more real PRs, labelled exactly like T9, to use as TRAINING and DEV data. The 130 test PRs must stay untouched. Read-only research on public pages; nothing is posted anywhere.

## Rules
- Work ONLY in `receipts/realworld/` (code) and `receipts/realworld_train/` (new, outputs). Do not touch other folders or `receipts/train/spend.json`. Do not commit.
- Read `AGENTS.md` (acknowledgment recorded; do not ask again), `receipts/realworld/REPORT-T9.txt` and the T9 code (`collect.py`, `adjudicate.py`, `label_prs.py`, `report.py`).
- The T9 outputs are frozen: `receipts/realworld/realworld.jsonl`, `raw/`, `judgments/`, `candidates.json`, `spend.json`, `baseten_spend.json`, `label_counts.json`, `baseline-results/` and `REPORT-T9.txt` must be byte-identical when you finish (`report.py` checks the realworld.jsonl sha256 against `baseline-results/provenance.json`). Parameterize the T9 code (output dir, candidates file, ledgers, date windows, exclusion list) with defaults that keep T9 behaviour, instead of copying it.
- Keys from `../receipts-work/.env` in code only (FIRECRAWL_API_KEY, BASETEN_API_KEY); never print them. No OpenAI API. No GPU.

## Budget (separate ledgers in receipts/realworld_train/)
- Firecrawl: at most 700 credits.
- Baseten: at most $2, the SAME two judge models as T9 (zai-org/GLM-5.3-Flash, deepseek-ai/DeepSeek-V4.1-Flash), same prompts, same agreement filter.
- GitHub: read-only `gh api`, at most 3,500 calls in this task.

## 1. Collect (target 350-500 collected PRs)
- Same discovery as T9 (author qualifiers app/copilot-swe-agent and devin-ai-integration[bot]; add other agent authors only if you confirm their real login from public search). GitHub search returns at most 100 per query, so split by created date (e.g. one window per month, 2026-01-01..2026-12-04) and by state (merged / closed-unmerged / open).
- Disjoint from the test set: exclude every repo AND every repo owner that appears in `receipts/realworld/raw/*.json` or `realworld.jsonl`. Cap 3 PRs per repo.
- Same filters and same raw record format as T9. Raw files go to `receipts/realworld_train/raw/`.

## 2. Labels and rows
- Exactly the T9 pipeline: claims in the agent's own words, deterministic gold first, two judges for the rest, keep agreed labels only, same evidence/scope audit.
- Split by repo into train (about 85%) and dev (about 15%). Write `receipts/realworld_train/train-real.jsonl` and `dev-real.jsonl`, rows in exactly the realworld.jsonl format (field `split` = "train" / "dev"), so `receipts/eval/run_eval.py` scores them unchanged.

## 3. Tests + report
- pytest (CPU) in `receipts/realworld/test_realworld_train.py`: no repo or owner shared with the test set; no repo in both train and dev; no secrets/emails in saved files; every claim a substring of its PR description; rows parse in the T3 format; ledgers under caps; T9 realworld.jsonl sha256 unchanged. Run it together with the existing T9 tests.
- Report `receipts/realworld_train/REPORT-T11A.txt` (also your final message): queries, counts per agent/language/state, rows and claims per split, label mix, rules-vs-judge split, agreement, Firecrawl credits, Baseten $, gh calls.
