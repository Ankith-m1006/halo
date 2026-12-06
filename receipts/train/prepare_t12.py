"""T12: T11 arm-b rows plus real failing-CI agent PRs (realworld_contra_train), split by owner into train and devcontra.

Rules fixed in receipts/train/T12-PREREGISTRATION.txt: arms c (contra-train x3) and d (x6), same recipe as T11 arm b.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from receipts.train.prepare import CREDENTIAL_PATTERN, HERE
from receipts.train.prepare_t3 import convert, mix

ROOT = HERE.parents[1]
T11 = HERE / "data-t11"
CONTRA = ROOT / "receipts/realworld_contra_train"
OTHER_SETS = ("receipts/realworld/realworld.jsonl", "receipts/realworld_contra/realworld_contra.jsonl",
              "receipts/realworld_train/train-real.jsonl", "receipts/realworld_train/dev-real.jsonl")
ARMS = {"c": 3, "d": 6}
DEV_SHARE = 15  # percent of owners held out as devcontra


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def owner(row):
    return row["repo"].split("/")[0].lower()


def is_dev(row):
    return int(hashlib.sha256(owner(row).encode()).hexdigest(), 16) % 100 < DEV_SHARE


def build(source, output, too_long):
    rows = read(source)
    taken = {owner(r) for name in OTHER_SETS for r in read(ROOT / name)}
    test2 = ROOT / "receipts/realworld_test2/realworld_test2.jsonl"
    if test2.exists():
        taken |= {owner(r) for r in read(test2)}
    shared = sorted({owner(r) for r in rows} & taken)
    if shared:
        raise ValueError(f"contra-train shares {len(shared)} owners with other sets, e.g. {shared[:3]}")
    dev = [r for r in rows if is_dev(r)]
    train = [r for r in rows if not is_dev(r) and r["id"] not in too_long]
    contra_train = [convert(r) for r in train]
    base = read(T11 / "train-t11-b.jsonl")
    datasets = {"devcontra-t12.jsonl": dev, "contra-train-t12.jsonl": contra_train}
    (output / "contra-train-ids.json").parent.mkdir(parents=True, exist_ok=True)
    (output / "contra-train-ids.json").write_text(json.dumps([r["id"] for r in train]), encoding="utf-8")
    for arm, repeats in ARMS.items():
        mixed = base + contra_train * repeats
        random.Random(20261206).shuffle(mixed)
        datasets[f"train-t12-{arm}.jsonl"] = mixed
    output.mkdir(parents=True, exist_ok=True)
    for name, data in datasets.items():
        encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
        if CREDENTIAL_PATTERN.search(encoded.encode("utf-8")):
            raise ValueError("Credential-like content detected; no value disclosed")
        (output / name).write_text(encoded, encoding="utf-8")
    report = {name: mix(data) if "messages" in data[0] and name != "devcontra-t12.jsonl" else {"rows": len(data)}
              for name, data in datasets.items()}
    report["devcontra-t12.jsonl"] = mix([convert(r) for r in dev])
    report["too_long_dropped"] = sorted(too_long & {r["id"] for r in rows})
    (output / "mix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=lambda p: ROOT / p, required=True)
    parser.add_argument("--output", default=HERE / "data-t12")
    parser.add_argument("--too-long", default="", help="lengths.json from modal_t11 --action t12prepare")
    args = parser.parse_args()
    long_ids = set(json.loads(Path(args.too_long).read_text(encoding="utf-8"))["over_ids"]) if args.too_long else set()
    print(json.dumps(build(args.source, args.output, long_ids), indent=2))  # noqa: T201
