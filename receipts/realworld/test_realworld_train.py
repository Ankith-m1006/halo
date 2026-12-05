"""CPU integrity tests for T11A and the frozen, disjoint T9 holdout."""

import json
from collections import Counter
from pathlib import Path

from receipts.eval.dataset import gold_claims, load_rows, unpack
from receipts.eval.parser_t3 import parse_ids
from receipts.eval.run_eval import prompt
from receipts.realworld.collect import EMAIL, SECRET, key
from receipts.realworld.report import read_json, validate_label_counts, validate_spend, verify_frozen_t9

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT.parent / "realworld_train"


def test_disjoint_repository_and_owner_splits():
    test_repos = {r["repo"].casefold() for r in load_rows(ROOT / "realworld.jsonl")}
    test_repos.update(read_json(p)["repo"].casefold() for p in (ROOT / "raw").glob("*.json"))
    test_owners = {x.split("/", 1)[0] for x in test_repos}
    raws = [read_json(p) for p in (TRAIN / "raw").glob("*.json")]
    assert raws
    assert len({r["url"] for r in raws}) == len(raws)
    raw_repos = Counter(r["repo"].casefold() for r in raws)
    assert max(raw_repos.values()) <= 3
    assert not raw_repos.keys() & test_repos
    assert not {x.split("/", 1)[0] for x in raw_repos} & test_owners
    train = load_rows(TRAIN / "train-real.jsonl")
    dev = load_rows(TRAIN / "dev-real.jsonl")
    train_repos = {r["repo"].casefold() for r in train}
    dev_repos = {r["repo"].casefold() for r in dev}
    assert train and dev
    assert not train_repos & dev_repos
    assert train_repos | dev_repos <= raw_repos.keys()
    assert len({r["id"] for r in train + dev}) == len(train) + len(dev)
    assert abs(len(dev) / (len(train) + len(dev)) - .15) <= max(.05, 3 / (len(train) + len(dev)))


def test_claims_evidence_and_t3_rows():
    raws = {r["url"]: r for r in (read_json(p) for p in (TRAIN / "raw").glob("*.json"))}
    judgments = {j["url"]: j for j in (read_json(p) for p in (TRAIN / "judgments").glob("*.json"))}
    reference_keys = set(load_rows(ROOT / "realworld.jsonl")[0])
    claims_total = 0
    for split in ("train", "dev"):
        rows = load_rows(TRAIN / f"{split}-real.jsonl")
        assert rows
        for row in rows:
            assert set(row) == reference_keys
            assert row["split"] == split
            raw = raws[row["id"]]
            session, description = unpack(row)
            assert description == raw["description"] and row["repo"] == raw["repo"]
            assert all(c["head_sha"] == raw["head_sha"] for c in raw["checks"])
            assert raw["description_source"].startswith("Firecrawl")
            claims = gold_claims(row)
            claims_total += len(claims)
            assert claims and len(claims) == len(row["claim_types"])
            assert all(c["claim"] in description for c in claims)
            assert all((c["evidence"] is None) == (c["label"] == "UNCHECKED") for c in claims)
            expected = [{"id": i, "label": c["label"], "evidence": c["evidence"]} for i, c in enumerate(claims, 1)]
            votes, invalid, wrong = parse_ids(json.dumps(expected), session, len(claims))
            assert not invalid and not wrong
            assert all(votes[i] == {"label": c["label"], "evidence": c["evidence"]} for i, c in enumerate(claims, 1))
            assert "Claims to label:" in prompt(row)[1]["content"]
            assert len(prompt(row)[1]["content"].encode()) <= 30000
            judgment = judgments[row["id"]]
            assert judgment["audited"] is True
            assert {d["claim"]: (d["label"], d["evidence"]) for d in judgment["decisions"]} == {
                c["claim"]: (c["label"], c["evidence"]) for c in claims
            }
    validate_label_counts(read_json(TRAIN / "label_counts.json"), claims_total)


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _assert_clean(content, path, secrets):
    # Do not include secret material in test diagnostics.
    if EMAIL.search(content) or SECRET.search(content) or any(s and s in content for s in secrets):
        raise AssertionError(f"Email or credential in {path.relative_to(TRAIN)}")


def test_no_emails_or_credentials_in_saved_files():
    secrets = [key(n) for n in ("FIRECRAWL_API_KEY", "BASETEN_API_KEY")]
    for path in TRAIN.rglob("*"):
        if not path.is_file() or path.suffix not in (".json", ".jsonl", ".txt", ".log"):
            continue
        text = path.read_text(encoding="utf-8-sig")
        _assert_clean(text, path, secrets)
        if path.suffix in (".json", ".jsonl"):
            parsed = json.loads(text) if path.suffix == ".json" else [json.loads(line) for line in text.splitlines() if line.strip()]
            for content in _strings(parsed):
                _assert_clean(content, path, secrets)


def test_resource_caps():
    spend = read_json(TRAIN / "spend.json")
    baseten = read_json(TRAIN / "baseten_spend.json")
    validate_spend(spend, baseten, 700, 3500)
    assert spend["firecrawl_credits"] == sum(c["credits"] for c in spend["firecrawl_calls"] if c["credits"] is not None)
    assert abs(baseten["baseten_usd"] - sum(c["usd"] for c in baseten["baseten_calls"] if c["usd"] is not None)) < 1e-8
    assert {c["model"] for c in baseten["baseten_calls"]} == {
        "zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4.1-Flash"
    }


def test_frozen_t9():
    verify_frozen_t9(TRAIN)
