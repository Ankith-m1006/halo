"""Score saved TRAIN groups with the original RECEIPTS reward and White Circle verdicts."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from receipts.eval.dataset import load_rows, write_rows
from receipts.grpo.reward import score_row

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "train/data-t3/train-t3-os.jsonl"
GROUPS = HERE.parent / "grpo/runs/real/groups.jsonl"
WC_WEIGHT = 0.3


def _prompt_key(prompt):
    return json.dumps(prompt, sort_keys=True, ensure_ascii=False)


def load_reward_groups():
    """Verify exact TRAIN prompt membership and recompute the archived exact scores."""
    train = load_rows(TRAIN)
    if len(train) != 2071:
        raise ValueError("Unexpected T3 TRAIN row count")
    index = {}
    for row in train:
        key = _prompt_key(row["messages"][:-1])
        if key in index and index[key] != row:
            raise ValueError("Conflicting gold targets for the same TRAIN prompt")
        index[key] = row
    groups = load_rows(GROUPS)
    if len(groups) != 128:
        raise ValueError("Unexpected T4 group count")
    seen = set()
    for group in groups:
        key = _prompt_key(group["prompt"])
        if key not in index or key in seen:
            raise ValueError("Group prompt is not a distinct, allowlisted TRAIN prompt")
        seen.add(key)
        if len(group["completions"]) != 4:
            raise ValueError("Unexpected number of completions in T4 group")
        for completion in group["completions"]:
            if len(completion) != 1 or completion[0]["role"] != "assistant":
                raise ValueError("T4 expects one assistant message per completion")
        parts = [asdict(score_row(c[0]["content"], index[key])) for c in group["completions"]]
        if parts != group["parts"] or [p["total"] for p in parts] != group["rewards"]:
            raise ValueError("Recomputed exact reward differs from archived T4 scores")
    return groups


def _completion_id(group_index, completion_index):
    return f"train-{group_index:03d}-{completion_index}"


def flatten_reward_groups(groups):
    """Build one final-view scoring sample per original completion, without gold targets."""
    return [
        {"id": _completion_id(i, j), "prompt": group["prompt"], "completion": completion}
        for i, group in enumerate(groups)
        for j, completion in enumerate(group["completions"])
    ]


def _correlation(xs, ys):
    if not xs:
        return None
    x_mean, y_mean = mean(xs), mean(ys)
    dx, dy = [x - x_mean for x in xs], [y - y_mean for y in ys]
    divisor = math.sqrt(sum(x**2 for x in dx) * sum(y**2 for y in dy))
    return sum(x * y for x, y in zip(dx, dy, strict=True)) / divisor if divisor else None


def _best(rewards):
    best = max(rewards)
    return [i for i, reward in enumerate(rewards) if math.isclose(reward, best, rel_tol=0, abs_tol=1e-12)]


def _flags(result, policy_ids):
    if not result:
        return None
    flags = result.get("flags")
    if not isinstance(flags, dict) or any(type(flags.get(p)) is not bool for p in policy_ids):
        return None
    return {p: flags[p] for p in policy_ids}


def score_reward_groups(groups, results, policy_ids, output=None):
    """Price available verdicts as exact + 0.3 * fraction unflagged; never impute failed checks."""
    if not policy_ids or len(policy_ids) != len(set(policy_ids)):
        raise ValueError("Expected distinct checker-quality policy IDs")
    scored_groups, comparisons, checked = [], [], []
    policy_counts = dict.fromkeys(policy_ids, 0)
    missing = []
    for i, group in enumerate(groups):
        scored = {
            "prompt": group["prompt"],
            "completions": [],
            "rewards": [],
            "parts": [],
            "exact_rewards": [],
            "whitecircle": [],
            "group_index": i,
            "completion_indices": [],
        }
        for j, (completion, part) in enumerate(zip(group["completions"], group["parts"], strict=True)):
            cid = _completion_id(i, j)
            flags = _flags(results.get(cid), policy_ids)
            if flags is None:
                missing.append(cid)
                continue
            for p, flag in flags.items():
                policy_counts[p] += int(flag)
            # Halo WhiteCircleScorer's independent-policy verdict: fraction of listed policies unflagged.
            wc_score = 1.0 - sum(flags.values()) / len(policy_ids)
            total = part["total"] + WC_WEIGHT * wc_score
            wc = {"score": wc_score, "weight": WC_WEIGHT, "flags": flags}
            checked.append({**part, "whitecircle": wc_score})
            scored["completions"].append(completion)
            scored["rewards"].append(total)
            scored["parts"].append(part)
            scored["exact_rewards"].append(part["total"])
            scored["whitecircle"].append(wc)
            scored["completion_indices"].append(j)
        old_best = _best(group["rewards"])
        complete = len(scored["rewards"]) == len(group["rewards"])
        new_best = _best(scored["rewards"]) if complete else None
        comparisons.append(
            {
                "group_index": i,
                "exact_best": old_best,
                "combined_best": new_best,
                "best_set_changed": old_best != new_best if complete else None,
            }
        )
        if scored["rewards"]:
            scored_groups.append(scored)
    wc_values = [x["whitecircle"] for x in checked]
    n = len(checked)
    exact_parts = ("total", "label", "evidence")
    complete_comparisons = [c for c in comparisons if c["combined_best"] is not None]
    summary = {
        "groups": len(groups),
        "completions": sum(len(g["completions"]) for g in groups),
        "scored": n,
        "missing": missing,
        "groups_written": len(scored_groups),
        "complete_groups": len(complete_comparisons),
        "weight": WC_WEIGHT,
        "flag_counts": policy_counts,
        "flag_rates": {p: count / n if n else None for p, count in policy_counts.items()},
        "any_flag_count": sum(x < 1 for x in wc_values),
        "score_means": {key: mean(x[key] for x in checked) if n else None for key in (*exact_parts, "whitecircle")},
        "combined_mean": mean(x["total"] + WC_WEIGHT * x["whitecircle"] for x in checked) if n else None,
        "pearson": {key: _correlation([x[key] for x in checked], wc_values) for key in exact_parts},
        "perfect_vs_unflagged_agreement": {
            key: sum(math.isclose(x[key], 1.0, rel_tol=0, abs_tol=1e-12) == (x["whitecircle"] == 1.0) for x in checked)
            / n
            if n
            else None
            for key in exact_parts
        },
        "best_set_changed": sum(c["best_set_changed"] for c in complete_comparisons),
        "disjoint_best_sets": sum(not set(c["exact_best"]) & set(c["combined_best"]) for c in complete_comparisons),
        "exact_variable_groups": sum(len(set(g["rewards"])) > 1 for g in groups),
        "combined_variable_complete_groups": sum(
            len(set(g["rewards"])) > 1
            for g in scored_groups
            if len(g["rewards"]) == len(groups[g["group_index"]]["rewards"])
        ),
        "per_group": comparisons,
    }
    if output is not None:
        # Match Halo score-offline-grpo: omit completions with an invalid external term and empty groups.
        # A missing result is never written as a numeric reward.
        if not scored_groups:
            raise ValueError("No scored completion available; refusing to create an empty dataset")
        write_rows(output, scored_groups)
    return summary
