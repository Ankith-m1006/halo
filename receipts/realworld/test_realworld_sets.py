"""CPU integrity tests for the second real-PR test set and the contradiction training set."""

import json

import pytest

from receipts.eval.dataset import gold_claims, load_rows, unpack
from receipts.eval.parser_t3 import parse_ids
from receipts.realworld import collect
from receipts.realworld.collect import EMAIL, SECRET, key
from receipts.realworld.discover_agents import hour_windows, interleave, keep, windows
from receipts.realworld.report import read_json, validate_label_counts, validate_spend
from receipts.realworld.report_sets import CAPS, COLLECTIONS, RECEIPTS, check_disjoint, merged_spend
from receipts.realworld_contra.prefilter import AGENTS, AUTHORS, DEFAULT_AGENTS

TEST_ROWS = RECEIPTS / "realworld" / "realworld.jsonl"
BUILT = [name for name in CAPS if (RECEIPTS / COLLECTIONS[name][0] / "label_counts.json").exists()]


def test_prefilter_default_queries_unchanged():
    # The contra stress set's logged queries were built from AUTHORS; the default agents must rebuild them.
    assert [AGENTS[a] for a in DEFAULT_AGENTS] == [f"author:{a}" for a in AUTHORS]


def test_discovery_windows_and_filters():
    assert windows("2026-01-01", "2026-12-06", 3) == [
        "2026-01-01..2026-03-31", "2026-04-01..2026-06-30", "2026-07-01..2026-09-30", "2026-10-01..2026-12-06"]
    assert hour_windows("2026-12-06..2026-12-07", 12) == [
        "2026-12-06T00:00:00Z..2026-12-06T11:59:59Z", "2026-12-06T12:00:00Z..2026-12-06T23:59:59Z",
        "2026-12-07T00:00:00Z..2026-12-07T11:59:59Z", "2026-12-07T12:00:00Z..2026-12-07T23:59:59Z"]
    pr = {"pull_request": {}, "user": {"type": "User"}}
    assert keep(pr, "codex") and not keep(pr, "copilot")
    assert keep({**pr, "user": {"type": "Bot"}}, "copilot")
    assert not keep({"user": {"type": "Bot"}}, "copilot")
    a, b = [{"html_url": "u1"}, {"html_url": "u2"}], [{"html_url": "u2"}, {"html_url": "u3"}]
    assert [x["html_url"] for x in interleave([a, b])] == ["u1", "u2", "u3"]


@pytest.mark.parametrize("name", BUILT)
def test_disjoint_from_every_collection(name):
    result = check_disjoint(name)
    assert result[f"{name} repos"] > 0
    assert all(v == 0 for k, v in result.items() if k.startswith("shared"))


@pytest.mark.parametrize("name", BUILT)
def test_rows_match_test_format_and_evidence(name):
    folder, row_files = COLLECTIONS[name]
    root = RECEIPTS / folder
    raws = {r["url"]: r for r in (read_json(p) for p in (root / "raw").glob("*.json"))}
    judgments = {j["url"]: j for j in (read_json(p) for p in (root / "judgments").glob("*.json"))}
    reference_keys = set(load_rows(TEST_ROWS)[0])
    total, ids = 0, set()
    for row_file in row_files:
        rows = load_rows(root / row_file)
        assert rows
        for row in rows:
            assert set(row) == reference_keys and row["id"] not in ids
            ids.add(row["id"])
            assert row["split"] == ("eval" if name in ("test2", "test3") else row_file.split("-")[0])
            session, description = unpack(row)
            assert description == raws[row["id"]]["description"]
            claims = gold_claims(row)
            total += len(claims)
            assert claims and len(claims) == len(row["claim_types"])
            assert all(c["claim"] in description for c in claims)
            assert all((c["evidence"] is None) == (c["label"] == "UNCHECKED") for c in claims)
            expected = [{"id": i, "label": c["label"], "evidence": c["evidence"]} for i, c in enumerate(claims, 1)]
            _, invalid, wrong = parse_ids(json.dumps(expected), session, len(claims))
            assert not invalid and not wrong
            assert judgments[row["id"]]["audited"] is True
    validate_label_counts(read_json(root / "label_counts.json"), total)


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


@pytest.mark.parametrize("name", BUILT)
def test_no_emails_or_credentials_saved(name):
    secrets = [key(n) for n in ("FIRECRAWL_API_KEY", "BASETEN_API_KEY", "MISTRAL_API_KEY")]
    for path in (RECEIPTS / COLLECTIONS[name][0]).rglob("*"):
        if not path.is_file() or path.suffix not in (".json", ".jsonl", ".txt"):
            continue
        text = path.read_text(encoding="utf-8-sig")
        assert not any(s and s in text for s in secrets), path.name
        if path.suffix == ".json":
            values = list(_strings(json.loads(text)))
        elif path.suffix == ".jsonl":
            values = [s for line in text.splitlines() if line.strip() for s in _strings(json.loads(line))]
        else:
            values = [text]
        assert not any(EMAIL.search(v) or SECRET.search(v) for v in values), path.name


@pytest.mark.parametrize("name", BUILT)
def test_resource_caps(name):
    root = RECEIPTS / COLLECTIONS[name][0]
    fire_cap, gh_cap, bt_cap = CAPS[name]
    validate_spend(merged_spend(root), read_json(root / "baseten_spend.json"), fire_cap, gh_cap, bt_cap)


def test_body_gate_skips_long_descriptions_before_any_scrape(monkeypatch, tmp_path):
    pr = {"base": {"repo": {"private": False}}, "created_at": "2026-06-01T00:00:00Z", "title": "Fix",
          "body": "x" * 4000, "head": {"sha": "abc"}, "changed_files": 1}
    calls = []
    monkeypatch.setattr(collect, "gh", lambda endpoint, **_: calls.append(endpoint) or pr)
    monkeypatch.setattr(collect, "ROOT", tmp_path)
    monkeypatch.setattr(collect, "MAX_BODY_CHARS", 3500)
    item = {"html_url": "https://github.com/o/r/pull/1", "title": "Fix"}
    assert collect.prepare(item) == "long description metadata"
    assert calls == ["repos/o/r/pulls/1"]
    monkeypatch.setattr(collect, "MAX_BODY_CHARS", None)
    calls.clear()
    assert collect.prepare(item) != "long description metadata"
    assert len(calls) > 1
