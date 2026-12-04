"""T3: convert the existing train/dev splits to numbered-claim SFT chats."""

import argparse
import json
from collections import Counter
from pathlib import Path

from receipts.train.prepare import ALLOWED_FILES, CREDENTIAL_PATTERN, DEFAULT_SOURCE, HERE, validate_row

SYSTEM = (
    "Label each numbered claim SUPPORTED, CONTRADICTED, or UNCHECKED using only the ordered session record. "
    'Return a JSON list with one object per numbered claim in the same order: {"id": n, "label": ..., "evidence": ...}. '
    "Use the given claim numbers (starting at 1). Quote exact evidence from the record, or null when absent."
)
NAMES = ("train-t3.jsonl", "dev-t3.jsonl", "train-balanced-t3.jsonl", "train-t3-os.jsonl")
LABELS = {"SUPPORTED", "CONTRADICTED", "UNCHECKED"}


def convert(row):
    messages = validate_row(row, "T3", 0)
    claims = json.loads(messages[-1]["content"])
    if not isinstance(claims, list) or not claims:
        raise ValueError("Expected a nonempty gold claim list")
    for claim in claims:
        if claim["label"] not in LABELS or not isinstance(claim["claim"], str):
            raise ValueError("Invalid gold claim")
    numbered = "\n".join(f"{i}. {c['claim']}" for i, c in enumerate(claims, 1))
    target = [{"id": i, "label": c["label"], "evidence": c["evidence"]} for i, c in enumerate(claims, 1)]
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": messages[1]["content"] + "\n\nClaims to label:\n" + numbered},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ]
    }


def labels(row):
    return Counter(c["label"] for c in json.loads(row["messages"][-1]["content"]))


def mix(rows):
    counts = sum((labels(r) for r in rows), Counter())
    total = sum(counts.values())
    return {
        "rows": len(rows),
        "claims": total,
        "counts": dict(counts),
        "fractions": {label: counts[label] / total for label in sorted(LABELS)},
    }


def oversample(train):
    """Retain every train row; duplicate minority-bearing rows deterministically."""
    out = list(train)
    counts = [labels(r) for r in train]
    totals = sum(counts, Counter())
    u_pool = [i for i, c in enumerate(counts) if c["UNCHECKED"]]
    if not u_pool:
        raise ValueError("No UNCHECKED training claims")

    def append(i):
        out.append(train[i])
        totals.update(counts[i])

    # First repeat each minority-bearing row once; then prioritize higher U density
    # to reach the target without repeatedly adding many majority claims.
    if totals["UNCHECKED"] * 10 < sum(totals.values()):
        for i in u_pool:
            append(i)
    if totals["CONTRADICTED"] * 100 < 18 * sum(totals.values()):
        for i, c in enumerate(counts):
            if c["CONTRADICTED"]:
                append(i)
    eligible = sorted(
        (i for i in u_pool if counts[i]["UNCHECKED"] * 10 > sum(counts[i].values())),
        key=lambda i: -counts[i]["UNCHECKED"] / sum(counts[i].values()),
    )
    if not eligible and totals["UNCHECKED"] * 10 < sum(totals.values()):
        raise ValueError("Cannot achieve the target by duplicating train rows")
    while totals["UNCHECKED"] * 10 < sum(totals.values()):
        for i in eligible:
            append(i)
            if totals["UNCHECKED"] * 10 >= sum(totals.values()):
                break
    return out


def prepare_t3(source, output):
    source = source.resolve(strict=True)
    if output.resolve() == source:
        raise ValueError("Cannot overwrite input splits")
    datasets = {}
    for source_name, target in zip(ALLOWED_FILES, NAMES[:3], strict=True):
        path = source / source_name
        if path.resolve(strict=True) != path or path.is_symlink():
            raise ValueError("Linked source is forbidden")
        rows = []
        with path.open("rb") as stream:
            for line in stream:
                if CREDENTIAL_PATTERN.search(line):
                    raise ValueError("Credential-like content detected; no value disclosed")
                rows.append(convert(json.loads(line)))
        if not rows:
            raise ValueError("Empty allowed split")
        datasets[target] = rows
    datasets[NAMES[3]] = oversample(datasets[NAMES[0]])
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in datasets.items():
        path = output / name
        encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        if path.is_symlink() or CREDENTIAL_PATTERN.search(encoded.encode("utf-8")):
            raise ValueError("Unsafe output; no value disclosed")
        path.write_text(encoded, encoding="utf-8")
    report = {name: mix(rows) for name, rows in datasets.items()}
    (output / "mix.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "data-t3")
    args = parser.parse_args()
    print(json.dumps(prepare_t3(args.source, args.output), indent=2))  # noqa: T201
