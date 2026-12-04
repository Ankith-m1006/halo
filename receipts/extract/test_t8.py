"""CPU checks for the T8 extractor data."""

import json
import re
from pathlib import Path

from receipts.extract.prepare_t8 import build

HERE = Path(__file__).resolve().parent
DATA = HERE / "data-t8"
KEY = re.compile(rb"(?:hf_|wc-|sk-|fc-)[A-Za-z0-9_-]{20,}")


def rows(name):
    return [json.loads(x) for x in (DATA / name).read_text(encoding="utf-8").splitlines() if x.strip()]


def test_targets_are_substrings_in_order():
    for row in rows("train-t8.jsonl") + rows("dev-t8.jsonl"):
        final = row["messages"][1]["content"]
        claims = [c["claim"] for c in json.loads(row["messages"][2]["content"])]
        assert all(c in final for c in claims)


def test_only_train_and_dev_ids():
    train = {r["id"] for r in rows("train-t8.jsonl")}
    dev = {r["id"] for r in rows("dev-t8.jsonl")}
    assert train and dev and not train & dev
    assert not any("cache" in i or "eval" in i for i in train | dev)


def test_build_drops_non_substring_claims():
    row = {
        "id": "x",
        "claim_types": ["suite"],
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": 'Session record:\n{"events": []}\nFinal message:\nAll tests pass.'},
            {"role": "assistant", "content": json.dumps([{"claim": "Everything passes", "label": "SUPPORTED"}])},
        ],
    }
    assert build(row) is None


def test_no_key_strings():
    for path in HERE.rglob("*"):
        if path.is_file() and "__pycache__" not in path.parts:
            assert not KEY.search(path.read_bytes())
