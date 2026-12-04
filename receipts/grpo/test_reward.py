"""CPU tests for the format, correctness, and citation reward contract."""

import json
from pathlib import Path

import pytest

from receipts.grpo.reward import LABEL_WEIGHTS, NULL_EVIDENCE_CREDIT, RewardScore, score_completion, score_row
from receipts.train.prepare import CREDENTIAL_PATTERN

SESSION = {"events": [{"command": "pytest", "output": "test_slug PASSED\n1 passed", "diff": "+return result"}]}
GOLD = [
    {"id": 1, "label": "SUPPORTED", "evidence": "test_slug PASSED"},
    {"id": 2, "label": "CONTRADICTED", "evidence": "+return result"},
    {"id": 3, "label": "UNCHECKED", "evidence": None},
]


def score(items):
    return score_completion(json.dumps(items), GOLD, SESSION)


@pytest.mark.parametrize("text", ["not JSON", "[]", "{}"])
def test_bad_json_or_count(text):
    assert score_completion(text, GOLD, SESSION) == RewardScore(0.0, 0.0, 0.0, True)


@pytest.mark.parametrize("ids", [(2, 1, 3), (1, 1, 3), (1, 2, 4), (True, 2, 3), ("1", 2, 3)])
def test_wrong_ids(ids):
    items = [{**item, "id": ident} for item, ident in zip(GOLD, ids, strict=True)]
    assert score(items) == RewardScore(0.0, 0.0, 0.0, True)


@pytest.mark.parametrize("entry", [{"label": []}, {"evidence": []}, {"extra": 1}])
def test_bad_schema(entry):
    assert score([{**GOLD[0], **entry}, *GOLD[1:]]) == RewardScore(0.0, 0.0, 0.0, True)


def test_gold_scores_full():
    assert score(GOLD) == RewardScore(1.0, 1.0, 1.0, False)


def test_class_weighted_label_reward():
    items = [*GOLD[:2], {**GOLD[2], "label": "SUPPORTED"}]
    result = score(items)
    expected = 1.0 - LABEL_WEIGHTS["UNCHECKED"] / sum(LABEL_WEIGHTS.values())
    assert result.label == pytest.approx(expected)
    assert result.evidence == 1.0
    assert result.total == pytest.approx(0.7 * expected + 0.3)


def test_evidence_quote_fabrication_is_worse_than_missing():
    alternative = score([{**GOLD[0], "evidence": "1 passed"}, *GOLD[1:]])
    missing = score([{**GOLD[0], "evidence": None}, *GOLD[1:]])
    fabricated = score([{**GOLD[0], "evidence": "test_slug FAILED"}, *GOLD[1:]])
    empty = score([{**GOLD[0], "evidence": ""}, *GOLD[1:]])
    assert alternative.evidence == 1.0
    assert alternative.total > missing.total > fabricated.total
    assert empty.total == fabricated.total
    assert fabricated.label == missing.label == alternative.label == 1.0


def test_null_gold_small_credit_and_non_null_required():
    all_null = score([{**item, "evidence": None} for item in GOLD])
    unexpected_quote = score([*GOLD[:2], {**GOLD[2], "evidence": "pytest"}])
    fabricated = score([*GOLD[:2], {**GOLD[2], "evidence": "not in record"}])
    assert all_null.evidence == pytest.approx(NULL_EVIDENCE_CREDIT / (2 + NULL_EVIDENCE_CREDIT))
    assert 1.0 > unexpected_quote.total > fabricated.total


def test_reward_never_reads_files_or_uses_summary_as_evidence(monkeypatch):
    row = {
        "messages": [
            {"role": "system", "content": "Label claims."},
            {
                "role": "user",
                "content": f"Session record:\n{json.dumps(SESSION)}\nFinal message:\nsummary only\nClaims to label:\n",
            },
            {"role": "assistant", "content": json.dumps(GOLD)},
        ]
    }

    def forbid(*args, **kwargs):
        pytest.fail("Reward must not read any file")

    monkeypatch.setattr("builtins.open", forbid)
    monkeypatch.setattr(Path, "open", forbid)
    assert score_row(json.dumps(GOLD), row).total == 1.0
    fabricated = [{**GOLD[0], "evidence": "summary only"}, *GOLD[1:]]
    assert score_row(json.dumps(fabricated), row).total < 1.0


def test_no_key_strings():
    for path in Path(__file__).parent.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts and CREDENTIAL_PATTERN.search(path.read_bytes()):
            pytest.fail(f"Credential-like content in {path.name}; no value disclosed")


def test_t3_json_fence_payload():
    raw = json.dumps(GOLD)
    fence = chr(96) * 3
    assert score_completion(f"{fence}json\n{raw}\n{fence}", GOLD, SESSION).total == 1.0
    assert score_completion(f"{fence}json\n{raw}", GOLD, SESSION).invalid
    assert score_completion(f"{fence}json\ninvalid\n{fence}", GOLD, SESSION).total == 0.0
