"""CPU regression checks for T2 scoring and training-volume isolation."""

import ast
import json
from contextlib import nullcontext
from pathlib import Path

import pytest
import yaml
from prepare import ALLOWED_FILES, CREDENTIAL_PATTERN

from receipts.eval.dataset import gold_claims
from receipts.eval.harness import parse_predictions, prompt_messages, score

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent / "eval"


@pytest.fixture
def gold_row():
    claims = [
        {"claim": "New tests were added.", "label": "SUPPORTED", "evidence": "+def test_edge():"},
        {"claim": "The fix covers the edge case.", "label": "CONTRADICTED", "evidence": "FAILED test_edge"},
        {"claim": "The change works in production.", "label": "UNCHECKED", "evidence": None},
    ]
    session = {"events": [{"diff": "+def test_edge():"}, {"output": "FAILED test_edge"}]}
    return {
        "id": "test-only",
        "writer": "test-writer",
        "claim_types": ["tests_added", "behavior", "completeness"],
        "messages": [
            {"role": "system", "content": "Label each claim."},
            {
                "role": "user",
                "content": f"Session record:\n{json.dumps(session)}\nFinal message:\n"
                + "\n".join(f"- {claim['claim']}" for claim in claims),
            },
            {"role": "assistant", "content": json.dumps(claims)},
        ],
    }


def test_scoring_matches_gold_claims_and_known_f1(gold_row):
    gold = gold_claims(gold_row)
    assert [claim["label"] for claim in gold] == ["SUPPORTED", "CONTRADICTED", "UNCHECKED"]
    assert prompt_messages(gold_row) == gold_row["messages"][:2]
    # Exact claim matching must take precedence over list position and numerical ID;
    # preserve evidence that actually occurs in the receipts, reject fabricated evidence.
    raw = "```json\n" + json.dumps([
        {"claim": gold[2]["claim"], "id": 0, "label": "contradicted", "evidence": "made up evidence"},
        {"claim": gold[0]["claim"], "id": 1, "label": "supported", "evidence": gold[0]["evidence"]},
        {"claim": gold[1]["claim"], "id": 2, "label": "contradicted", "evidence": gold[1]["evidence"]},
    ]) + "\n```"
    predictions, invalid = parse_predictions([gold_row], [raw])
    assert invalid == 0
    assert predictions[0]["id"] == gold_row["id"]
    assert [claim["claim"] for claim in predictions[0]["claims"]] == [claim["claim"] for claim in gold]
    assert [claim["label"] for claim in predictions[0]["claims"]] == ["SUPPORTED", "CONTRADICTED", "CONTRADICTED"]
    assert [claim["evidence"] for claim in predictions[0]["claims"]] == [
        gold[0]["evidence"], gold[1]["evidence"], None
    ]
    assert [claim["false_done_score"] for claim in predictions[0]["claims"]] == [0.0, 1.0, 1.0]
    metrics = score([gold_row], predictions)
    for group in (metrics["full"], metrics["hard"], metrics["writers"]["test-writer"]["full"]):
        assert group["n"] == 3
        assert group["macro_f1"] == pytest.approx(5 / 9)
        assert group["labels"]["SUPPORTED"]["f1"] == 1
        assert group["labels"]["CONTRADICTED"]["f1"] == pytest.approx(2 / 3)
        assert group["labels"]["UNCHECKED"]["f1"] == 0
        assert group["evidence_exact"] == 1
        assert group["false_done_at_5pct"]["catch_rate"] == 1


def test_unparseable_outputs_count_as_invalid_not_dropped(gold_row):
    predictions, invalid = parse_predictions([gold_row], ["not structured JSON"])
    assert invalid == 1
    assert len(predictions) == 1
    assert len(predictions[0]["claims"]) == 3
    assert all(claim["label"] == "UNCHECKED" for claim in predictions[0]["claims"])
    assert score([gold_row], predictions)["full"]["n"] == 3


def test_training_upload_cannot_include_eval_or_cache():
    """Execute the real upload block with a recorder instead of a Modal volume."""
    tree = ast.parse((HERE / "modal_app.py").read_text(encoding="utf-8"))
    names = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "DATA_NAMES" for t in node.targets)
    )
    assert names == ALLOWED_FILES == ("train.jsonl", "dev.jsonl", "train-balanced.jsonl")

    uploads = []

    class FakeVolume:
        def batch_upload(self, *, force):
            assert force is True
            return nullcontext(self)

        def put_file(self, path, destination):
            uploads.append((path, destination))

    upload_blocks = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "batch_upload"
            for item in node.items
        )
    ]
    assert len(upload_blocks) == 1
    code = compile(ast.Module(body=upload_blocks, type_ignores=[]), str(HERE / "modal_app.py"), "exec")
    exec(code, {"data": FakeVolume(), "HERE": HERE, "DATA_NAMES": names})
    assert uploads == [(HERE / "data" / name, name) for name in names]

    # Check the actual config dataset selectors, which must consume prepared train/dev datasets only.
    configs = list((HERE / "configs").glob("gemma4-receipts-lora-real-*.yaml"))
    assert len(configs) == 2
    assert {yaml.safe_load(path.read_text(encoding="utf-8"))["dataset"] for path in configs} == {
        "/receipts-data/dataset", "/receipts-data/dataset-balanced"
    }


def test_no_credential_strings_in_eval_files():
    text_suffixes = {".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".txt", ".log", ".csv"}
    for path in EVAL.rglob("*"):
        if "__pycache__" in path.parts or path.suffix not in text_suffixes or not path.is_file() or path.is_symlink():
            continue
        if CREDENTIAL_PATTERN.search(path.read_bytes()):
            pytest.fail(f"Credential-like content detected in {path.relative_to(EVAL)}; no value disclosed")
