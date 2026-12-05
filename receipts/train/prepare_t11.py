"""T11: mix the T3 oversampled synthetic rows with real agent-PR rows (T11A train split) for two repeat arms."""

import argparse
import json
import random

from receipts.train.prepare import CREDENTIAL_PATTERN, HERE
from receipts.train.prepare_t3 import convert, mix

ROOT = HERE.parents[1]
T3 = HERE / "data-t3"
REAL = ROOT / "receipts/realworld_train"
TEST = ROOT / "receipts/realworld/realworld.jsonl"
ARMS = {"a": 3, "b": 6}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def owner(row):
    return row["repo"].split("/")[0].lower()


def build(output):
    test_owners = {owner(r) for r in read(TEST)}
    real = {name: read(REAL / f"{name}-real.jsonl") for name in ("train", "dev")}
    for name, rows in real.items():
        if any(owner(r) in test_owners for r in rows):
            raise ValueError(f"{name}-real shares an owner with the frozen test set")
    synthetic = read(T3 / "train-t3-os.jsonl")
    # Real train PRs over the 4,096-token max_length (Gemma tokenizer, modal_t11 prepare); truncation would cut the labels.
    long_ids = set(json.loads((HERE / "data-t11/too-long.json").read_text(encoding="utf-8")))
    real_train = [convert(r) for r in real["train"] if r["id"] not in long_ids]
    datasets = {"dev-t3.jsonl": read(T3 / "dev-t3.jsonl"), "dev-real-t11.jsonl": [convert(r) for r in real["dev"]],
                "real-train-t11.jsonl": real_train}
    for arm, repeats in ARMS.items():
        rows = synthetic + real_train * repeats
        random.Random(20261205).shuffle(rows)
        datasets[f"train-t11-{arm}.jsonl"] = rows
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in datasets.items():
        encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        if CREDENTIAL_PATTERN.search(encoded.encode("utf-8")):
            raise ValueError("Credential-like content detected; no value disclosed")
        (output / name).write_text(encoded, encoding="utf-8")
    report = {name: mix(rows) for name, rows in datasets.items()}
    (output / "mix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=HERE / "data-t11")
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))  # noqa: T201
