"""Evaluate the frozen R3 CPU baselines on the T9 public-PR holdout."""

import hashlib
import json
from pathlib import Path

import sklearn

from receipts.data_gen.receipts.r2_build import eval_baselines
from receipts.eval.dataset import gold_claims, load_rows

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[2] / "receipts-work" / "out" / "r3" / "train.jsonl"
DATA = HERE / "realworld.jsonl"
OUTPUT = HERE / "baseline-results"


def validate_split(rows, split):
    """Reject mixed splits, duplicate IDs or misaligned scoring metadata."""
    if not rows or {row.get("split") for row in rows} != {split}:
        raise ValueError(f"Expected the nonempty {split} split only")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate row IDs")
    for row in rows:
        claims = gold_claims(row)
        if not claims or len(row["claim_types"]) != len(claims):
            raise ValueError("Missing or misaligned claim metadata")
        if len({claim["claim"] for claim in claims}) != len(claims):
            raise ValueError("Duplicate claim strings in one row")


def main():
    train = load_rows(TRAIN)
    evaluation = load_rows(DATA)
    validate_split(train, "train")
    validate_split(evaluation, "eval")
    if {r["id"] for r in train} & {r["id"] for r in evaluation}:
        raise ValueError("Overlapping training and evaluation IDs")
    if {r["repo"] for r in train} & {r["repo"] for r in evaluation}:
        raise ValueError("Overlapping training and evaluation repositories")
    OUTPUT.mkdir(exist_ok=True)
    metrics = eval_baselines({"train": train, "eval": evaluation}, {}, 1, online=False, out=OUTPUT)
    if not {"rules", "tfidf"} <= metrics.keys():
        raise ValueError("The requested baselines did not both produce metrics")
    provenance = {
        "training_file": "../receipts-work/out/r3/train.jsonl",
        "training_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        "training_rows": len(train),
        "training_claims": sum(len(gold_claims(row)) for row in train),
        "evaluation_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "evaluation_rows": len(evaluation),
        "sklearn_version": sklearn.__version__,
        "baseline_implementation": "receipts/data_gen/receipts/r2_build.py:eval_baselines",
        "gold_evaluation_labels_used_for_fit": False,
    }
    (OUTPUT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: result["full"] for name, result in metrics.items()}, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
