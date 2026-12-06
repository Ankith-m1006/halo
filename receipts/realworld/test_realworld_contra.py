"""CPU integrity tests for the contradiction stress set and its separation from T9 and T11A."""

import json

from receipts.eval.dataset import gold_claims, load_rows, unpack
from receipts.eval.parser_t3 import parse_ids
from receipts.realworld.collect import EMAIL, SECRET, key
from receipts.realworld.report import read_json, validate_label_counts, validate_spend
from receipts.realworld_contra.report_contra import BASETEN_CAP, FIRECRAWL_CAP, GH_CAP, ROOT as CONTRA, check_disjoint

TEST_ROWS = CONTRA.parent / "realworld" / "realworld.jsonl"


def test_disjoint_from_test_and_train():
    counts = check_disjoint()
    assert counts["contra repos"] > 0
    assert all(v == 0 for k, v in counts.items() if k.startswith("shared"))


def test_rows_match_test_format_and_evidence():
    raws = {r["url"]: r for r in (read_json(p) for p in (CONTRA / "raw").glob("*.json"))}
    judgments = {j["url"]: j for j in (read_json(p) for p in (CONTRA / "judgments").glob("*.json"))}
    reference_keys = set(load_rows(TEST_ROWS)[0])
    rows = load_rows(CONTRA / "realworld_contra.jsonl")
    assert rows and len({r["id"] for r in rows}) == len(rows)
    total = 0
    for row in rows:
        assert set(row) == reference_keys and row["split"] == "eval"
        raw = raws[row["id"]]
        session, description = unpack(row)
        assert description == raw["description"]
        claims = gold_claims(row)
        total += len(claims)
        assert claims and len(claims) == len(row["claim_types"])
        assert all(c["claim"] in description for c in claims)
        assert all((c["evidence"] is None) == (c["label"] == "UNCHECKED") for c in claims)
        expected = [{"id": i, "label": c["label"], "evidence": c["evidence"]} for i, c in enumerate(claims, 1)]
        _, invalid, wrong = parse_ids(json.dumps(expected), session, len(claims))
        assert not invalid and not wrong
        assert judgments[row["id"]]["audited"] is True
    validate_label_counts(read_json(CONTRA / "label_counts.json"), total)


def test_no_emails_or_credentials_saved():
    secrets = [key(n) for n in ("FIRECRAWL_API_KEY", "BASETEN_API_KEY")]
    for path in CONTRA.rglob("*"):
        if not path.is_file() or path.suffix not in (".json", ".jsonl", ".txt"):
            continue
        text = path.read_text(encoding="utf-8-sig")
        if any(s and s in text for s in secrets):
            raise AssertionError(f"Credential in {path.name}")
        # Decoded strings: an escaped "\n" before "@decorator.name" is not an address once decoded.
        if path.suffix == ".json":
            values = list(_strings(json.loads(text)))
        elif path.suffix == ".jsonl":
            values = [s for line in text.splitlines() if line.strip() for s in _strings(json.loads(line))]
        else:
            values = [text]
        if any(EMAIL.search(v) or SECRET.search(v) for v in values):
            raise AssertionError(f"Email or credential in {path.name}")


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def test_resource_caps():
    spend = read_json(CONTRA / "spend.json")
    baseten = read_json(CONTRA / "baseten_spend.json")
    validate_spend(spend, baseten, FIRECRAWL_CAP, GH_CAP)
    assert baseten["baseten_usd"] <= BASETEN_CAP
