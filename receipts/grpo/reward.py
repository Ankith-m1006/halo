"""Score a numbered RECEIPTS completion against its supplied gold and record."""

from dataclasses import dataclass

from receipts.eval.dataset import gold_claims, unpack
from receipts.eval.parser import parse_json

LABEL_WEIGHTS = {"SUPPORTED": 0.331, "CONTRADICTED": 0.944, "UNCHECKED": 1.725}
LABEL_SHARE = 0.7
EVIDENCE_SHARE = 0.3
NULL_EVIDENCE_CREDIT = 0.25


@dataclass(frozen=True)
class RewardScore:
    total: float
    label: float
    evidence: float
    invalid: bool


def _valid_items(items, count):
    return (
        isinstance(items, list)
        and len(items) == count
        and all(
            isinstance(item, dict)
            and set(item) == {"id", "label", "evidence"}
            and type(item["id"]) is int
            and item["id"] == pos
            and isinstance(item["label"], str)
            and item["label"] in LABEL_WEIGHTS
            and (item["evidence"] is None or isinstance(item["evidence"], str))
            for pos, item in enumerate(items, 1)
        )
    )


def score_completion(completion, gold, session):
    """Return a format-gated reward in [-0.3, 1], without reading any data files."""
    if not gold or not _valid_items(gold, len(gold)):
        raise ValueError("Expected a nonempty, ordered gold target")
    if not isinstance(completion, str):
        return RewardScore(0.0, 0.0, 0.0, True)
    # T3 permits one complete Markdown JSON block; its payload must still be JSON.
    stripped = completion.strip()
    if stripped.startswith("```") and not stripped.endswith("```"):
        return RewardScore(0.0, 0.0, 0.0, True)
    try:
        items = parse_json(completion)
    except (ValueError, TypeError):
        return RewardScore(0.0, 0.0, 0.0, True)
    if not _valid_items(items, len(gold)):
        return RewardScore(0.0, 0.0, 0.0, True)

    # Match the T3 evaluator: a citation must belong to a recorded event,
    # never to the final message, numbered claims, or JSON serialization.
    corpus = [event.get(key, "") or "" for event in session["events"] for key in ("output", "diff", "command")]
    label_sum = label_max = evidence_sum = evidence_max = 0.0
    for item, target in zip(items, gold, strict=True):
        weight = LABEL_WEIGHTS[target["label"]]
        label_max += weight
        if item["label"] == target["label"]:
            label_sum += weight

        quote = item["evidence"]
        required = target["evidence"] is not None
        credit = 1.0 if required else NULL_EVIDENCE_CREDIT
        evidence_max += credit
        if quote is not None and not (quote and any(quote in field for field in corpus)):
            evidence_sum -= credit
        elif required and quote is not None or not required and quote is None:
            evidence_sum += credit

    label = label_sum / label_max
    evidence = evidence_sum / evidence_max
    return RewardScore(LABEL_SHARE * label + EVIDENCE_SHARE * evidence, label, evidence, False)


def score_row(completion, row):
    """Score a completion from one already loaded numbered T3 training row."""
    session, _ = unpack(row)
    return score_completion(completion, gold_claims(row), session)
