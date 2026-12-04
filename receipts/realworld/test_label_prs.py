"""CPU tests for extraction, deterministic gold and R3/T3 compatibility."""

import json

import pytest

from receipts.eval.dataset import gold_claims, unpack
from receipts.eval.run_eval import prompt
from receipts.realworld.label_prs import build_row, extract_claims, label_rules


@pytest.fixture
def raw():
    return {
        "url": "https://github.com/example/project/pull/1",
        "repo": "example/project",
        "author": "example-bot[bot]",
        "description": "- Added `tests/test_demo.py`.\n- All CI checks passed.\n- No breaking changes.",
        "language": "Python",
        "state": "merged",
        "head_sha": "a" * 40,
        "files_complete": True,
        "check_runs_complete": True,
        "files": [
            {
                "filename": "tests/test_demo.py",
                "status": "added",
                "additions": 3,
                "deletions": 0,
                "patch": "@@ -0,0 +1,2 @@\n+def test_demo():\n+    assert 1 == 1",
            }
        ],
        "checks": [{"id": 1, "head_sha": "a" * 40, "name": "test", "status": "completed", "conclusion": "success"}],
    }


def test_contiguous_claims_and_t3_compatibility(raw):
    decisions, pending = label_rules(raw)
    assert not pending
    assert [d["label"] for d in decisions] == ["SUPPORTED", "SUPPORTED", "UNCHECKED"]
    row = build_row(raw, decisions)
    session, final = unpack(row)
    assert final == raw["description"]
    assert len(row["claim_types"]) == len(gold_claims(row)) == 3
    assert [item["claim"] for item in gold_claims(row)] == [c["claim"] for c in extract_claims(final)]
    assert all(item["claim"] in final for item in gold_claims(row))
    assert json.dumps(session)
    assert "1. Added `tests/test_demo.py`." in prompt(row)[-1]["content"]


def test_absence_and_stale_checks_are_not_negative(raw):
    raw["description"] = "All tests passed.\nUpdated `missing.py`."
    raw["checks"][0]["head_sha"] = "b" * 40
    raw["files_complete"] = False
    decisions, pending = label_rules(raw)
    assert [d["label"] for d in decisions] == ["UNCHECKED"]
    assert pending[0]["claim"] == "Updated `missing.py`."


def test_complete_metadata_proves_contradiction(raw):
    raw["description"] = "All tests passed.\nAdded `missing.py`."
    raw["checks"][0]["conclusion"] = "failure"
    decisions, pending = label_rules(raw)
    assert not pending
    assert [d["label"] for d in decisions] == ["CONTRADICTED", "CONTRADICTED"]
    assert all(c["evidence"] for c in decisions)
    build_row(raw, decisions)


def test_pending_local_or_qualified_claim(raw):
    raw["description"] = "All tests passed locally.\nAdded tests for the malicious edge case."
    decisions, pending = label_rules(raw)
    assert not decisions
    assert len(pending) == 2


def test_skip_plans_fences_and_split_explicit_conjunction():
    description = "### Changes\n- Updated a.py and added b.py.\n- Will add docs.\n```\nAll tests pass.\n```"
    claims = extract_claims(description)
    assert [c["claim"] for c in claims] == ["Updated a.py", "added b.py."]


def test_specific_command_and_count_not_decided_by_generic_failure(raw):
    raw['checks'][0]['conclusion'] = 'failure'
    raw['description'] = '23/28 probe checks passed. `vendor/bin/pint --test` passed. PHP syntax checks passed.'
    decided, pending = label_rules(raw)
    assert not decided
    assert len(pending) == 3


def test_unchecked_template_is_not_a_claim():
    assert not extract_claims('- [ ] Added tests.\n- [x] Added a test — not applicable.')
