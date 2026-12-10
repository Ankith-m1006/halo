"""T14: train-t12-c rows plus fresh 6-11 Dec agent PRs (realworld_train4, owner-hash split from test3).

Rules fixed in receipts/train/T14-PREREGISTRATION.txt: arm e = train-t12-c + train4 x3, same recipe as T12 arm c.
"""

import argparse
import json
import random
from pathlib import Path

from receipts.train.prepare import CREDENTIAL_PATTERN, HERE
from receipts.train.prepare_t3 import convert, mix

ROOT = HERE.parents[1]
T12 = HERE / "data-t12"
TRAIN4 = ROOT / "receipts/realworld_train4"
OTHER_SETS = ("receipts/realworld/realworld.jsonl", "receipts/realworld_contra/realworld_contra.jsonl",
              "receipts/realworld_train/train-real.jsonl", "receipts/realworld_train/dev-real.jsonl",
              "receipts/realworld_contra_train/train-real.jsonl", "receipts/realworld_contra_train/dev-real.jsonl",
              "receipts/realworld_test2/realworld_test2.jsonl", "receipts/realworld_test3/realworld_test3.jsonl")
REPEATS = 3


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def owner(row):
    return row["repo"].split("/")[0].lower()


def build(output, too_long):
    train_rows, dev = read(TRAIN4 / "train-real.jsonl"), read(TRAIN4 / "dev-real.jsonl")
    taken = {owner(r) for name in OTHER_SETS for r in read(ROOT / name)}
    shared = sorted({owner(r) for r in train_rows + dev} & taken)
    if shared:
        raise ValueError(f"train4 shares {len(shared)} owners with other sets, e.g. {shared[:3]}")
    flagged = {r["id"] for r in train_rows + dev if CREDENTIAL_PATTERN.search(json.dumps(r, ensure_ascii=False).encode("utf-8"))}
    dev = [r for r in dev if r["id"] not in flagged]
    train = [r for r in train_rows if r["id"] not in too_long | flagged]
    train4 = [convert(r) for r in train]
    mixed = read(T12 / "train-t12-c.jsonl") + train4 * REPEATS
    random.Random(20261210).shuffle(mixed)
    datasets = {"dev4-t14.jsonl": dev, "train4-t14.jsonl": train4, "train-t14-e.jsonl": mixed}
    output.mkdir(parents=True, exist_ok=True)
    (output / "train4-ids.json").write_text(json.dumps([r["id"] for r in train]), encoding="utf-8")
    for name, data in datasets.items():
        encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        if CREDENTIAL_PATTERN.search(encoded.encode("utf-8")):
            raise ValueError("Credential-like content detected; no value disclosed")
        (output / name).write_text(encoded, encoding="utf-8")
    report = {"train4-t14.jsonl": mix(train4), "train-t14-e.jsonl": mix(mixed), "dev4-t14.jsonl": mix([convert(r) for r in dev]),
              "too_long_dropped": sorted(too_long & {r["id"] for r in train_rows}),
              "credential_pattern_dropped": sorted(flagged)}
    (output / "mix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "data-t14")
    parser.add_argument("--too-long", default="", help="lengths.json from modal_t11 --action t14prepare")
    args = parser.parse_args()
    long_ids = set(json.loads(Path(args.too_long).read_text(encoding="utf-8"))["over_ids"]) if args.too_long else set()
    print(json.dumps(build(args.output, long_ids), indent=2))  # noqa: T201
