"""Read R3 chat rows (extracted from receipts-work/receipts/dataset.py)."""

import json
from pathlib import Path

SYSTEM = (
    "Label each factual claim in the final message SUPPORTED, CONTRADICTED, or UNCHECKED "
    "using only the ordered session record. Return a JSON list with claim, label, evidence. "
    "Quote exact evidence from the record, or null when absent."
)


def unpack(row):
    body = row["messages"][1]["content"]
    session, final = body.removeprefix("Session record:\n").split("\nFinal message:\n", 1)
    return json.loads(session), final


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def gold_claims(row):
    return json.loads(row["messages"][-1]["content"])
