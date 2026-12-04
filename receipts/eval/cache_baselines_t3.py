"""CPU-only fresh-cache baselines, importing the original R3 baseline implementation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent / "receipts-work"
OUTPUT = ROOT / "receipts/eval/results-t3/cache/cpu-baselines"


def main():
    if not (OUTPUT.parents[1] / "holdouts-attempted.json").is_file():
        raise ValueError("Dev-selected holdout lock is required")
    sys.path.insert(0, str(BASE))
    from receipts.dataset import load_rows  # noqa: PLC0415
    from receipts.r2_build import eval_baselines  # noqa: PLC0415

    source = BASE / "out/r3"
    train = load_rows(source / "train.jsonl")
    cache = load_rows(source / "cache.jsonl")
    if len(train) != 1000 or len(cache) != 220:
        raise ValueError("Unexpected split size")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    eval_baselines({"train": train, "eval": cache}, {}, 1, online=False, out=OUTPUT)


if __name__ == "__main__":
    main()
