"""T13 GRPO prompt pool: real agent PRs from the two TRAIN files only, PRs with a CONTRADICTED gold claim oversampled."""

import json
import random
from pathlib import Path

from receipts.train.prepare_t3 import convert

ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILES = (
    "receipts/realworld_contra_train/train-real.jsonl",
    "receipts/realworld_train/train-real.jsonl",
)
# Every dev and test set. No T13 prompt may share an id, a repo or a session record with any of them.
FORBIDDEN_FILES = (
    "receipts/realworld/realworld.jsonl",
    "receipts/realworld_contra/realworld_contra.jsonl",
    "receipts/realworld_test2/realworld_test2.jsonl",
    "receipts/realworld_train/dev-real.jsonl",
    "receipts/realworld_contra_train/dev-real.jsonl",
    "receipts/train/data-t12/devcontra-t12.jsonl",
    "receipts/eval/data/dev.jsonl",
    "receipts/eval/data/eval.jsonl",
    "receipts/eval/data/cache.jsonl",
)
# The 7 contra-train PRs T12 dropped for exceeding 4096 tokens with their answer.
TOO_LONG = "receipts/train/data-t12/lengths.json"
SEED = 20261207


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def record(row):
    return row["messages"][1]["content"]


def has_contra(row):
    return any(claim["label"] == "CONTRADICTED" for claim in json.loads(row["messages"][-1]["content"]))


def forbidden(root=ROOT):
    ids, repos, records = set(), set(), set()
    for rel in FORBIDDEN_FILES:
        for row in read(root / rel):
            ids.add(row["id"])
            records.add(record(row))
            if row.get("repo"):
                repos.add(row["repo"].lower())
    return ids, repos, records


def pool(root=ROOT):
    """Every usable TRAIN PR; raises if any row touches a dev or test set."""
    ids, repos, records = forbidden(root)
    too_long = set(json.loads((root / TOO_LONG).read_text(encoding="utf-8"))["over_ids"])
    rows, seen = [], set()
    for rel in TRAIN_FILES:
        for row in read(root / rel):
            if row["id"] in ids or row["repo"].lower() in repos or record(row) in records:
                raise ValueError(f"TRAIN row overlaps a dev or test set: {row['id']}")
            if row["id"] in seen:
                raise ValueError(f"Duplicate TRAIN id: {row['id']}")
            seen.add(row["id"])
            if row["id"] not in too_long:
                rows.append(row)
    return rows


def select(contra_repeats=4, others=280, contra_prs=None, seed=SEED, root=ROOT):
    """Each PR with a CONTRADICTED gold claim appears contra_repeats times (independent groups); others at most once."""
    if contra_repeats < 1 or others < 0:
        raise ValueError("contra_repeats >= 1 and others >= 0")
    rows = pool(root)
    rng = random.Random(seed)
    contra = [row for row in rows if has_contra(row)]
    rest = [row for row in rows if not has_contra(row)]
    if contra_prs is not None:
        contra = rng.sample(contra, min(contra_prs, len(contra)))
    items = [(row, k) for row in contra for k in range(contra_repeats)]
    items += [(row, 0) for row in rng.sample(rest, min(others, len(rest)))]
    rng.shuffle(items)
    return [{"id": row["id"], "repeat": k, "contra": has_contra(row), **convert(row)} for row, k in items]
