#!/bin/bash
# T14 pool, second general pass: per-day searches for claude, cursor and devin reached the 100-result page,
# so the same search runs again over 4-hour windows (discover_agents.py --hours 4). Days 6-10 Dec (11 Dec not yet begun).
cd /c/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/halo-private
PY=/c/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/.venv/Scripts/python.exe
R=receipts
for d in 06 07 08 09 10; do
  $PY -m receipts.realworld.discover_agents --output $R/realworld_t14pool/discover4h_2026-12-$d.json \
    --ledger $R/realworld_t14pool/discover_spend.json --start 2026-12-$d --end 2026-12-$d --window-months 1 --hours 4 \
    --agents claude cursor devin \
    --exclude-from $R/realworld $R/realworld_train $R/realworld_contra $R/realworld_contra_train $R/realworld_test2 \
    --gh-cap 700
done
