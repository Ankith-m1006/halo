"""T3 CPU contract, exact training allowlist, and ID-based scoring tests."""

import ast
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

import pytest
from test_train_setup import workspace_tmp  # noqa: F401

from receipts.eval.parser_t3 import parse_ids, parse_predictions
from receipts.train.prepare_t3 import NAMES, convert, prepare_t3

HERE = Path(__file__).resolve().parent


def row(tag, label):
    claims = [
        {"claim": f"{tag} first", "label": label, "evidence": None},
        {"claim": f"{tag} second", "label": "SUPPORTED", "evidence": "quoted"},
    ]
    return {
        "id": tag,
        "writer": "unit",
        "claim_types": ["behavior", "behavior"],
        "messages": [
            {"role": "system", "content": "old contract"},
            {"role": "user", "content": 'Session record:\n{"events": [{"output": "quoted"}]}\nFinal message:\n' + tag},
            {"role": "assistant", "content": json.dumps(claims)},
        ],
    }


def test_claim_order_and_count():
    item = row("x", "UNCHECKED")
    converted = convert(item)["messages"]
    assert converted[1]["content"].endswith("Claims to label:\n1. x first\n2. x second")
    assert json.loads(converted[-1]["content"]) == [
        {"id": 1, "label": "UNCHECKED", "evidence": None},
        {"id": 2, "label": "SUPPORTED", "evidence": "quoted"},
    ]
    assert item["messages"][0]["content"] == "old contract"


def test_only_training_rows_oversampled(workspace_tmp, monkeypatch):  # noqa: F811
    source = workspace_tmp / "source"
    source.mkdir()
    train = [row("u", "UNCHECKED"), row("c", "CONTRADICTED"), *[row(f"s{i}", "SUPPORTED") for i in range(30)]]
    dev = [row("dev", "UNCHECKED")]
    balanced = [row("balanced", "UNCHECKED")]
    allowed = {"train.jsonl": train, "dev.jsonl": dev, "train-balanced.jsonl": balanced}
    for name, rows in allowed.items():
        (source / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    for name in ("eval.jsonl", "cache.jsonl"):
        (source / name).write_text("do not read", encoding="utf-8")
    original = Path.open
    opened = []

    def guarded(path, *args, **kwargs):
        if path.parent == source:
            assert path.name in allowed
            opened.append(path.name)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    out = workspace_tmp / "output"
    mix = prepare_t3(source, out)
    assert opened == list(allowed)
    assert mix[NAMES[3]]["fractions"]["UNCHECKED"] >= 0.10
    orig = Counter((out / NAMES[0]).read_text(encoding="utf-8").splitlines())
    os = Counter((out / NAMES[3]).read_text(encoding="utf-8").splitlines())
    assert set(os) == set(orig) and all(os[k] >= v for k, v in orig.items())
    assert [json.loads(s) for s in (out / NAMES[1]).read_text(encoding="utf-8").splitlines()] == [convert(dev[0])]
    assert [json.loads(s) for s in (out / NAMES[2]).read_text(encoding="utf-8").splitlines()] == [convert(balanced[0])]


def test_exact_upload_allowlist():
    tree = ast.parse((HERE / "modal_t3.py").read_text(encoding="utf-8-sig"))
    assignment = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DATA_NAMES" for t in n.targets)
    )
    names = ast.literal_eval(assignment.value)
    assert names == NAMES
    uploads = []

    class Volume:
        def batch_upload(self, *, force):
            assert force
            return nullcontext(self)

        def put_file(self, path, destination):
            uploads.append((path, destination))

    block = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "upload")
    scope = {"DATA_NAMES": names}
    exec(compile(ast.Module(body=[block], type_ignores=[]), "upload", "exec"), scope)
    scope["upload"](Volume(), HERE / "data-t3")
    assert uploads == [(HERE / "data-t3" / name, name) for name in NAMES]
    assert not {"cache.jsonl", "eval.jsonl"} & {name for _, name in uploads}


def test_parser_aligns_by_id_and_counts_invalid():
    item = row("x", "CONTRADICTED")
    raw = json.dumps(
        [{"id": 2, "label": "SUPPORTED", "evidence": "quoted"}, {"id": 1, "label": "CONTRADICTED", "evidence": "fake"}]
    )
    predictions, invalid, wrong = parse_predictions([item], [raw])
    assert invalid == 1 and wrong == 0  # order violation, but IDs still match
    assert [c["label"] for c in predictions[0]["claims"]] == ["CONTRADICTED", "SUPPORTED"]
    assert [c["evidence"] for c in predictions[0]["claims"]] == [None, "quoted"]
    predictions, invalid, wrong = parse_predictions([item], ['[{"id": 2, "label": "SUPPORTED", "evidence": null}]'])
    assert invalid == wrong == 1
    assert [c["label"] for c in predictions[0]["claims"]] == ["UNCHECKED", "SUPPORTED"]
    assert parse_ids("broken", {"events": []}, 2) == ({}, True, True)
    assert parse_ids('[{"id": 1, "label": []}]', {"events": []}, 1) == ({}, True, False)


def test_no_key_strings():
    from receipts.train.prepare import CREDENTIAL_PATTERN  # noqa: PLC0415

    paths = [*HERE.glob("*t3*.py"), *(HERE.parent / "eval").glob("*t3*.py")]
    paths += list((HERE / "data-t3").glob("*.json*"))
    for path in paths:
        if "__pycache__" not in path.parts and CREDENTIAL_PATTERN.search(path.read_bytes()):
            pytest.fail(f"Credential-like content in {path.name}; no value disclosed")
