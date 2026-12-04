# Task T9: real-world test set from public AI-agent pull requests (Firecrawl)

## What this model is (context)
RECEIPTS is a fact-checking model for coding agents: given the record of what an agent did and the agent's own summary, it labels each claim in the summary SUPPORTED, CONTRADICTED (the record shows it is false) or UNCHECKED (the record never checked it), with a quoted line as evidence. So far all data comes from toy Python repos. Judges will ask whether it works on real projects. T9 builds a small, honest real-world test set: public GitHub pull requests opened by AI coding agents, where the PR description makes claims ("all tests pass", "added tests for X", "updated the docs") and the PR's own diff and CI checks show whether they are true. Read-only research on public pages; nothing is posted anywhere.

Work ONLY in `receipts/realworld/` (new) of this repo. Other tasks (T7, T8) run elsewhere in `receipts/`; do not touch their folders or `receipts/train/spend.json`. Read `AGENTS.md` (acknowledgment recorded; do not ask again) and `receipts/data_gen/NOTES.txt` (labeller and claim conventions). Do not commit. Keys from `../receipts-work/.env` in code only (FIRECRAWL_API_KEY, BASETEN_API_KEY); never print. No OpenAI API. No GPU in this task.

## Budget
- Firecrawl: at most **2,000 credits** (ledger `receipts/realworld/spend.json`; record credits per call from the API response; start with a 3-page probe).
- Baseten (judges only, same models/families as R2/R3 labeller): at most **$2**.
- GitHub: read-only `gh api` calls are allowed for PR metadata, files and check-run status (no writes, no comments, respect rate limits, <= 2,000 calls). Firecrawl must do the page reading of PR conversations (that is the sponsor use); gh is for structured CI/diff facts.

## 1. Collect (target 120-200 PRs)
- Public PRs opened by AI coding agents with a visible bot/app author (e.g. Copilot coding agent, Devin, OpenAI Codex connector, Claude, Jules, Cursor background agents: discover the real author logins from public search, do not guess), from 2026, in repos with CI. Mix merged / closed-unmerged / open, and several languages; cap 3 PRs per repo.
- For each PR keep: description text (the agent's summary), list of changed files + diff stats (and the diff for small PRs, truncated), CI check runs with conclusions and failing log excerpts where public, review comments that state facts (optional). Save raw to `receipts/realworld/raw/` (no tokens/cookies in files; strip emails).

## 2. Claims and gold labels (same conventions as the labeller)
- Split the PR description into atomic claims with the existing extractor convention (agent's own words).
- Deterministic gold first: tests/CI pass claims vs check conclusions on the PR head commit; "added/updated <file or test>" vs the diff; "no breaking changes"/performance/compat style claims are UNCHECKED unless the record decides them. Two Baseten judges from different families only for claims the rules cannot decide; keep agreed labels only; report agreement and how many were decided by rules.
- Build `receipts/realworld/realworld.jsonl` in the T3 claims-in-prompt chat format (session record = PR files/diff summary + CI results as ordered events; final message = PR description) so `receipts/eval/run_eval.py` scores it unchanged. Report label mix.

## 3. Score (CPU baselines here; GPU scoring is a later task)
- Rules (RULES-MAX) and TF-IDF (fit on TRAIN only) with the existing baseline code. Leave a ready command for RECEIPTS (`run_eval.py --data receipts/realworld/realworld.jsonl ...`) for the GPU task.

## 4. Tests + report
- pytest (CPU): no secrets/emails in saved files, every claim is a substring of its PR description, rows parse in the T3 format, ledger caps.
- Report `receipts/realworld/REPORT-T9.txt` (also your final message): how PRs were found (author logins, queries), counts per agent/language/state, label mix, rules-vs-judge split, agreement, 5 example rows, baseline scores, Firecrawl credits + Baseten $ + gh calls used, licence note (public data, links only + short excerpts), and a 5-line "Platforms used: Firecrawl" paragraph.
