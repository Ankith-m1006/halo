"""Re-score saved TRAIN groups without generating any new completion."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from receipts.eval.dataset import load_rows, write_rows
from receipts.grpo.reward import score_row

SOURCE = Path(__file__).resolve().parents[1] / "train/data-t3/train-t3-os.jsonl"


def rescore(source, destination):
    index = {json.dumps(row["messages"][:-1], sort_keys=True): row for row in load_rows(SOURCE)}
    groups = load_rows(source)
    for group in groups:
        row = index[json.dumps(group["prompt"], sort_keys=True)]
        parts = [asdict(score_row(completion[0]["content"], row)) for completion in group["completions"]]
        group["parts"] = parts
        group["rewards"] = [p["total"] for p in parts]
    all_parts = [part for group in groups for part in group["parts"]]
    summary = {
        "groups": len(groups),
        "variable_groups": sum(len(set(g["rewards"])) > 1 for g in groups),
        "mean_reward": sum(p["total"] for p in all_parts) / len(all_parts),
        "invalid_rate": sum(p["invalid"] for p in all_parts) / len(all_parts),
    }
    write_rows(destination, groups)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    print(json.dumps(rescore(a.source, a.destination)))  # noqa: T201
