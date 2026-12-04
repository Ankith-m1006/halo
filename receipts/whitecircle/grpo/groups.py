"""Validate and transform the frozen T6 TRAIN rewards for the T4 driver."""

import json
import math
from pathlib import Path

from receipts.whitecircle.reward_data import WC_WEIGHT, load_reward_groups

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "scored-groups.jsonl"
OUTPUT = HERE / "runs/wc/groups.jsonl"


def build_groups(scored, original, policy_ids):
    if len(scored) != len(original) or len(original) != 128 or len(policy_ids) != 3:
        raise ValueError("Expected all 128 TRAIN groups and three policies")
    result = []
    for i, (row, base) in enumerate(zip(scored, original, strict=True)):
        if (
            row["group_index"] != i
            or row["completion_indices"] != list(range(4))
            or any(row[k] != base[k] for k in ("prompt", "completions", "parts"))
            or row["exact_rewards"] != base["rewards"]
        ):
            raise ValueError("Scored group differs from original TRAIN group")
        if not all(len(row[k]) == 4 for k in ("rewards", "whitecircle", "parts")):
            raise ValueError("Incomplete TRAIN group")
        parts = []
        for part, wc, reward in zip(row["parts"], row["whitecircle"], row["rewards"], strict=True):
            flags = wc["flags"]
            if set(flags) != set(policy_ids) or any(type(flag) is not bool for flag in flags.values()):
                raise ValueError("Incomplete White Circle verdict")
            score = 1 - sum(flags.values()) / 3
            combined = part["total"] + WC_WEIGHT * score
            if (
                wc["weight"] != WC_WEIGHT
                or not math.isclose(wc["score"], score)
                or not math.isclose(reward, combined, abs_tol=1e-12)
            ):
                raise ValueError("Combined reward does not recompute")
            # The T4 driver requires parts.total to equal the training reward.
            parts.append({**part, "exact_total": part["total"], "whitecircle": score, "total": reward})
        result.append({**row, "parts": parts})
    return result


def build():
    scored = [json.loads(line) for line in SOURCE.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = json.loads((HERE.parent / "policy-ids.json").read_text(encoding="utf-8"))["groups"]["checker_quality"]
    groups = build_groups(scored, load_reward_groups(), ids)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in groups), encoding="utf-8")
    return groups


if __name__ == "__main__":
    build()
