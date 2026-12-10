#!/bin/bash
# T14 pool, general multi-agent search: discover_agents.py unchanged, one window per creation day 2026-12-06..11
# (one search page per agent, state and day), owners of every earlier set excluded.
cd /c/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/halo-private
PY=/c/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/.venv/Scripts/python.exe
R=receipts
for d in 06 07 08 09 10 11; do
  $PY -m receipts.realworld.discover_agents --output $R/realworld_t14pool/discover_2026-12-$d.json \
    --ledger $R/realworld_t14pool/discover_spend.json --start 2026-12-$d --end 2026-12-$d --window-months 1 \
    --exclude-from $R/realworld $R/realworld_train $R/realworld_contra $R/realworld_contra_train $R/realworld_test2 \
    --gh-cap 400
done
