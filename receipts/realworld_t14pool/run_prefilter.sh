#!/bin/bash
# T14 pool, failing-head prefilter: prefilter.py unchanged, creation window 2026-12-06..11.
# Pass a = test2's phrases and agents (default phrases; copilot/claude/cursor/jules split "by month" = one window),
# with up to 10 search pages per query instead of 1 because the window is six days. Usage: run_prefilter.sh <pass> [extra args]
cd /c/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/halo-private
PY=/c/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/.venv/Scripts/python.exe
R=receipts; P=$R/realworld_t14pool; pass=$1; shift
$PY -m receipts.realworld_contra.prefilter --output-dir $P --start 2026-12-06 --end 2026-12-11 \
  --agents claude codex copilot cursor devin jules --monthly-agents copilot claude cursor jules \
  --exclude-from $R/realworld $R/realworld_train $R/realworld_contra $R/realworld_contra_train $R/realworld_test2 \
  --gh-cap 6000 --search-cap 1500 --candidates-out candidates_contra_$pass.json "$@" && \
  mv $P/prefilter_hits.json $P/prefilter_hits_$pass.json && mv $P/prefilter_counts.json $P/prefilter_counts_$pass.json
