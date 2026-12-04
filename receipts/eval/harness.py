"""Offline scoring with the R2/R3 baseline parser and metrics."""

from .dataset import gold_claims, load_rows, unpack, write_rows
from .parser import parse_votes
from .score import evaluate

__all__ = ["load_rows", "parse_predictions", "prompt_messages", "score", "write_rows"]

# Source: receipts-work/receipts/r2_build.py, eval_baselines().one().
LABEL_SCORES = {"SUPPORTED": 0.0, "UNCHECKED": 0.5, "CONTRADICTED": 1.0}


def prompt_messages(row):
    """Return only the original system/user turns; never expose gold answers to inference."""
    messages = row["messages"]
    if [message["role"] for message in messages] != ["system", "user", "assistant"]:
        raise ValueError("Expected the original three-turn SFT chat")
    return [dict(message) for message in messages[:2]]


def parse_predictions(rows, raw_texts):
    """Return R3-format predictions and the number of incomplete/unparseable rows.

    Missing votes map to UNCHECKED with no evidence, keeping the full denominator
    even for format failures. This differs from the R3 retry/coverage policy.
    """
    if len(rows) != len(raw_texts):
        raise ValueError("One generation is required for every input row")
    predictions = []
    invalid_count = 0
    for row, text in zip(rows, raw_texts, strict=True):
        session, _ = unpack(row)
        claims = gold_claims(row)
        try:
            votes = parse_votes(text, session, claims)
        except (ValueError, TypeError, AttributeError, KeyError, IndexError):
            votes = {}
        if len(votes) != len(claims):
            invalid_count += 1
        missing = {"label": "UNCHECKED", "evidence": None}
        result = []
        for i, claim in enumerate(claims):
            vote = votes.get(i, missing)
            result.append(
                {
                    "claim": claim["claim"],
                    "label": vote["label"],
                    "evidence": vote["evidence"],
                    "false_done_score": LABEL_SCORES[vote["label"]],
                }
            )
        predictions.append({"id": row["id"], "claims": result})
    return predictions, invalid_count


def score(rows, predictions):
    """Return the unchanged scorer's metrics with R3's per-writer breakdown."""
    # Source: receipts-work/receipts/r2_build.py, eval_baselines().record().
    metrics = evaluate(rows, predictions)
    by_id = {p["id"]: p for p in predictions}
    metrics["writers"] = {
        writer: evaluate(
            [r for r in rows if r["writer"] == writer],
            [by_id[r["id"]] for r in rows if r["writer"] == writer],
        )
        for writer in sorted({r["writer"] for r in rows})
    }
    return metrics
