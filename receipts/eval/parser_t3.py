"""T3 parser: strict 1-based IDs, original R3 scoring and evidence validation."""

from .dataset import gold_claims, unpack
from .harness import LABEL_SCORES
from .parser import LABELS, parse_json


def parse_ids(text, session, count):
    """Return votes, invalid flag, and wrong-count flag (unparseable = zero items)."""
    try:
        items = parse_json(text)
    except (ValueError, TypeError):
        return {}, True, True
    if not isinstance(items, list):
        return {}, True, True
    votes = {}
    wrong_count = len(items) != count
    invalid = wrong_count
    corpus = [event.get(key, "") or "" for event in session["events"] for key in ("output", "diff", "command")]
    for pos, item in enumerate(items, 1):
        if not isinstance(item, dict):
            invalid = True
            continue
        ident = item.get("id")
        label = item.get("label")
        if (
            type(ident) is not int
            or not 1 <= ident <= count
            or ident in votes
            or not isinstance(label, str)
            or label not in LABELS
        ):
            invalid = True
            continue
        if ident != pos or set(item) != {"id", "label", "evidence"}:
            invalid = True
        evidence = item.get("evidence")
        if evidence is not None and not isinstance(evidence, str):
            invalid = True
        votes[ident] = {
            "label": label,
            "evidence": evidence
            if isinstance(evidence, str) and evidence and any(evidence in c for c in corpus)
            else None,
        }
    return votes, invalid or len(votes) != count, wrong_count


def parse_predictions(rows, texts):
    predictions = []
    invalid = wrong = 0
    for row, text in zip(rows, texts, strict=True):
        session, _ = unpack(row)
        claims = gold_claims(row)
        votes, bad, count_bad = parse_ids(text, session, len(claims))
        invalid += bad
        wrong += count_bad
        result = []
        for ident, claim in enumerate(claims, 1):
            vote = votes.get(ident, {"label": "UNCHECKED", "evidence": None})
            result.append({"claim": claim["claim"], **vote, "false_done_score": LABEL_SCORES[vote["label"]]})
        predictions.append({"id": row["id"], "claims": result})
    return predictions, invalid, wrong
