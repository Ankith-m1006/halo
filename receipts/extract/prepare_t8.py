"""Build the T8 extractor SFT rows (final message -> gold claim list) from TRAIN and dev only."""

# ruff: noqa: T201
import json
from pathlib import Path

from receipts.data_gen.receipts.label import EXTRACT_PROMPT
from receipts.eval.dataset import gold_claims, load_rows, unpack, write_rows

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent / "receipts-work/out/r3"
OUT = ROOT / "receipts/extract/data-t8"
SPLITS = {"train": "train.jsonl", "dev": "dev.jsonl"}


def build(row):
    """Return the extractor chat row, or None when a gold claim is not a substring of the message."""
    _, final = unpack(row)
    claims = gold_claims(row)
    types = row.get("claim_types") or ["behavior"] * len(claims)
    if len(types) != len(claims) or any(c["claim"] not in final for c in claims):
        return None
    target = [{"claim": c["claim"], "type": t} for c, t in zip(claims, types, strict=True)]
    return {
        "id": row["id"],
        "messages": [
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": final},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
    }


def main():
    report = {}
    for split, name in SPLITS.items():
        rows = load_rows(SOURCE / name)
        built = [build(r) for r in rows]
        kept = [b for b in built if b is not None]
        write_rows(OUT / f"{split}-t8.jsonl", kept)
        report[split] = {"rows": len(rows), "kept": len(kept), "dropped_not_substring": len(rows) - len(kept)}
    (OUT / "mix.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
