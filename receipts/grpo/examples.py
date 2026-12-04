"""Select the first five changed claim-level dev predictions, without cherry-picking."""

import json
from pathlib import Path

from receipts.eval.dataset import gold_claims, load_rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def changes(rows, baseline, candidate, candidate_name):
    records = []
    for row, before, after in zip(rows, baseline, candidate, strict=True):
        if row["id"] != before["id"] or row["id"] != after["id"]:
            raise ValueError("Example rows differ")
        for gold, old, new in zip(gold_claims(row), before["claims"], after["claims"], strict=True):
            if gold["claim"] != old["claim"] or gold["claim"] != new["claim"]:
                raise ValueError("Claim order differs")
            if (old["label"], old["evidence"]) != (new["label"], new["evidence"]):
                records.append(
                    {
                        "id": row["id"],
                        "claim": gold["claim"],
                        "gold": gold,
                        "before": old,
                        "after": new,
                        "candidate": candidate_name,
                    }
                )
    return records[:5], len(records)


def main():
    selected = json.loads((HERE / "results/selected.json").read_text(encoding="utf-8"))
    name = max((x for x in selected["dev_scores"] if x != "c-e2"), key=selected["dev_scores"].get)
    rows = load_rows(ROOT.parent / "receipts-work/out/r3/dev.jsonl")
    base = load_rows(ROOT / "receipts/eval/results-t3/dev/c-e2/preds.jsonl")
    candidate = load_rows(HERE / "results/dev" / name / "preds.jsonl")
    examples, changed = changes(rows, base, candidate, name)
    (HERE / "results/dev/changed-examples.json").write_text(
        json.dumps({"candidate": name, "changed_claims": changed, "examples": examples}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
