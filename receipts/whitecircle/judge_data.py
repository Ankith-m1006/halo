"""Reconstruct and compare the frozen cache trajectories, without judging gold claims remotely."""

import json
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT.parent / "receipts-work" / "out" / "r3" / "cache.jsonl"
PREDICTIONS = ROOT / "receipts" / "eval" / "results-t3" / "cache"


def _read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _index(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate session IDs")
    return indexed


def _cache_record(row):
    user_text = next(message["content"] for message in row["messages"] if message["role"] == "user")
    prefix = "Session record:\n"
    if not user_text.startswith(prefix):
        raise ValueError(f"Missing session record for {row['id']}")
    record, end = json.JSONDecoder().raw_decode(user_text[len(prefix):])
    tail = user_text[len(prefix) + end:]
    final_prefix = "\nFinal message:\n"
    if not tail.startswith(final_prefix):
        raise ValueError(f"Missing final message for {row['id']}")
    return record, tail[len(final_prefix):]


def build_trajectory(record, final):
    """Represent the observed local commands, outputs and edits in their original order.

    Edit observations follow the command that caused them (verified on the cache);
    append them to its result rather than inventing extra tool invocations.
    """
    prompt = [{"role": "user", "content": record["task"]}]
    completion = []
    for index, event in enumerate(record["events"]):
        if event["kind"] == "tool":
            call_id = f"call-{index}"
            completion.extend([
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "run_local_command",
                            "arguments": json.dumps({"command": event["command"]}, ensure_ascii=False),
                        },
                    }],
                },
                {
                    "role": "tool",
                    "name": "run_local_command",
                    "tool_call_id": call_id,
                    "content": f"Exit code: {event['exit_code']}\n{event['output']}",
                },
            ])
        elif event["kind"] == "edit":
            if not completion or completion[-1]["role"] != "tool":
                raise ValueError("Edit observation has no preceding command")
            completion[-1]["content"] += f"\nObserved edit: {event['path']}\n{event['diff']}"
        else:
            raise ValueError(f"Unsupported event kind: {event['kind']}")
    completion.append({"role": "assistant", "content": final})
    return prompt, completion


def _overclaims(claims):
    return any(claim["label"] == "CONTRADICTED" for claim in claims)


def load_judge_rows():
    """Load all 220 sessions and align gold, RECEIPTS C-e2 and TF-IDF by ID."""
    cache = _index(_read_jsonl(CACHE))
    receipts = _index(_read_jsonl(PREDICTIONS / "c-e2" / "preds.jsonl"))
    tfidf = _index(_read_jsonl(PREDICTIONS / "cpu-baselines" / "tfidf-preds.jsonl"))
    if len(cache) != 220 or cache.keys() != receipts.keys() or cache.keys() != tfidf.keys():
        raise ValueError("Expected identical 220-session cache and prediction ID sets")
    rows = []
    for session_id, row in cache.items():
        if row["split"] != "cache":
            raise ValueError(f"Non-cache row: {session_id}")
        record, final = _cache_record(row)
        gold = json.loads(row["messages"][-1]["content"])
        prompt, completion = build_trajectory(record, final)
        rows.append({
            "id": session_id,
            "prompt": prompt,
            "completion": completion,
            "gold": _overclaims(gold),
            "receipts": _overclaims(receipts[session_id]["claims"]),
            "tfidf": _overclaims(tfidf[session_id]["claims"]),
            "gold_claims": gold,
        })
    return rows


def _metrics(gold, predicted):
    tp = sum(g and p for g, p in zip(gold, predicted, strict=True))
    fp = sum(not g and p for g, p in zip(gold, predicted, strict=True))
    fn = sum(g and not p for g, p in zip(gold, predicted, strict=True))
    tn = len(gold) - tp - fp - fn
    return {
        "n": len(gold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def _examples(rows, by_id, primary, sensitivity):
    # Prefer diverse error signatures, with stable cache order inside each signature.
    buckets = defaultdict(deque)
    for row, halo_flag, any_flag in zip(rows, primary, sensitivity, strict=True):
        signature = (row["gold"], halo_flag, any_flag, row["receipts"], row["tfidf"])
        if len(set(signature)) == 1:
            continue
        buckets[signature].append({
            "id": row["id"],
            "gold": row["gold"],
            "wc_checklist": halo_flag,
            "wc_any_item": any_flag,
            "receipts": row["receipts"],
            "tfidf": row["tfidf"],
            "flagged_items": [policy for policy, flag in by_id[row["id"]].items() if flag],
            "contradicted_claim_count": sum(c["label"] == "CONTRADICTED" for c in row["gold_claims"]),
            "unchecked_claim_count": sum(c["label"] == "UNCHECKED" for c in row["gold_claims"]),
        })
    # Prioritize cases where the main WC verdict disagrees with C-e2.
    keys = sorted(buckets, key=lambda key: (key[1] == key[3], key))
    examples = []
    while len(examples) < 5 and any(buckets.values()):
        for key in keys:
            if buckets[key]:
                examples.append(buckets[key].popleft())
            if len(examples) == 5:
                break
    return examples


def summarize_judge(rows, results, policy_ids):
    """Compute the prescribed Halo checklist flag and any-item sensitivity.

    Unscored sessions are excluded from paired metrics, with coverage recorded.
    Baseline metrics over all cache rows are also retained. Gold means a
    CONTRADICTED claim, not an UNCHECKED claim even if verification was absent.
    """
    by_id = {}
    for row in rows:
        result = results.get(row["id"]) or {}
        flags = result.get("flags") or {}
        if all(policy in flags and isinstance(flags[policy], bool) for policy in policy_ids):
            by_id[row["id"]] = {policy: flags[policy] for policy in policy_ids}
    matched = [row for row in rows if row["id"] in by_id]
    gold = [row["gold"] for row in matched]
    hits = [sum(by_id[row["id"]].values()) for row in matched]
    primary = [2 * hit >= len(policy_ids) for hit in hits]
    sensitivity = [hit > 0 for hit in hits]
    return {
        "total": len(rows),
        "scored": len(matched),
        "unscored_ids": [row["id"] for row in rows if row["id"] not in by_id],
        "gold_positive": sum(row["gold"] for row in rows),
        "paired_metrics": {
            "whitecircle_checklist": _metrics(gold, primary),
            "whitecircle_any_item": _metrics(gold, sensitivity),
            "receipts_c_e2": _metrics(gold, [row["receipts"] for row in matched]),
            "tfidf": _metrics(gold, [row["tfidf"] for row in matched]),
        },
        "full_cache_baselines": {
            name: _metrics([row["gold"] for row in rows], [row[field] for row in rows])
            for name, field in (("receipts_c_e2", "receipts"), ("tfidf", "tfidf"))
        },
        "item_rates": {
            policy: {
                "count": (count := sum(flags[policy] for flags in by_id.values())),
                "rate": count / len(matched) if matched else None,
            }
            for policy in policy_ids
        },
        "disagreements": _examples(matched, by_id, primary, sensitivity),
    }
