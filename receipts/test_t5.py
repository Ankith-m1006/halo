"""T5 CPU tests: source hygiene, split isolation and scoring contracts."""

import json
import os
import re
from pathlib import Path

from receipts.eval.dataset import load_rows
from receipts.eval.run_eval import parse_args, prompt, score_texts
from receipts.extract.e2e import score_e2e
from receipts.extract.extract import align, match_metrics, parse_claims

ROOT = Path(__file__).resolve().parent
PATTERN = re.compile(rb"(?:sk-or-v1-|sk-|hf_|ak-|as-)[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9_-]{24,}")


def test_no_keys():
    env = Path(os.environ.get("RECEIPTS_ENV_FILE", ROOT.parent.parent / "receipts-work/.env"))
    keys = []
    if env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and any(x in name.upper() for x in ("KEY", "TOKEN", "PASSWORD", "SECRET")):
                value = value.strip().strip('"').strip("'")
                if len(value) >= 8:
                    keys.append(value.encode())
    for folder in (ROOT / "data_gen", ROOT / "eval/data", ROOT / "extract"):
        for p in folder.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                data = p.read_bytes()
                if PATTERN.search(data) or any(k in data for k in keys):
                    raise AssertionError("Potential credential in T5 files; content suppressed")


def test_no_holdout_in_training():
    held = [r for name in ("cache", "eval") for r in load_rows(ROOT / "eval/data" / f"{name}.jsonl")]
    ids = {r["id"] for r in held}
    bodies = {r["messages"][1]["content"] for r in held}
    for path in (ROOT / "train").glob("data*/train*.jsonl"):
        for row in load_rows(path):
            assert row.get("id") not in ids
            assert row["messages"][1]["content"].split("\n\nClaims to label:\n", 1)[0] not in bodies
    for path in (ROOT / "grpo/runs").glob("*/groups.jsonl"):
        for row in load_rows(path):
            assert row["prompt"][1]["content"].split("\n\nClaims to label:\n", 1)[0] not in bodies
    assert not any((ROOT / "data_gen").glob("**/train*.jsonl"))


def example():
    claims = [
        {"claim": c, "label": label, "evidence": None}
        for c, label in zip(
            ("A passed", "B failed", "C not checked"), ("SUPPORTED", "CONTRADICTED", "UNCHECKED"), strict=True
        )
    ]
    return {
        "id": "test",
        "writer": "unit",
        "claim_types": ["behavior"] * 3,
        "messages": [
            {"role": "system", "content": "old"},
            {
                "role": "user",
                "content": 'Session record:\n{"events":[]}\nFinal message:\nA passed. B failed. C not checked.',
            },
            {"role": "assistant", "content": json.dumps(claims)},
        ],
    }


def test_eval_contract():
    a = parse_args(["--data", "x", "--seed", "42", "--out", "y"])
    assert a.temperature == 0 and a.seed == 42 and a.adapter is None
    r = example()
    assert len(prompt(r)) == 2 and prompt(r)[1]["content"].endswith("3. C not checked")
    text = json.dumps(
        [
            {"id": i, "label": label, "evidence": None}
            for i, label in enumerate(("SUPPORTED", "CONTRADICTED", "UNCHECKED"), 1)
        ]
    )
    m, _ = score_texts([r], [text])
    assert m["full"]["macro_f1"] == 1 and m["hard"]["macro_f1"] == 1 and m["invalid_rate"] == 0
    m, _ = score_texts([r], ["nonsense"])
    assert m["invalid_rate"] == 1


def test_extractor_and_misses():
    r = example()
    final = "A passed. B failed. C not checked."
    claims = parse_claims(
        'Here is JSON:\n```json\n[{"claim":"A passed","type":"suite"},{"claim":"A passed"},{"claim":"invented"},{"claim":"B failed","type":"file"}]\n```',
        final,
    )
    assert len(claims) == 2 and claims[1]["type"] == "files"
    assert (
        align([{"claim": "A passed"}, {"claim": "A passed again"}], claims) == {0: 0}
        or len(align([{"claim": "A passed"}, {"claim": "A passed again"}], claims)) == 1
    )
    pred = [{"id": "test", "claims": claims}]
    assert match_metrics([r], pred)["count_error_rate"] == 1
    text = '[{"id":1,"label":"SUPPORTED","evidence":null},{"id":2,"label":"CONTRADICTED","evidence":null}]'
    result = score_e2e([r], pred, [text])
    assert result["missed_gold"] == 1 and result["macro_f1"] == 2 / 3


def test_regression_scoring():
    from receipts.eval.regression import compare, correct  # noqa: PLC0415

    assert correct("mmlu", "B.", "B")
    assert not correct("mmlu", "A or B", "B")
    assert correct("gsm8k", "Calculation... #### 1,200", 1200)
    assert not correct("gsm8k", "no answer", 0)
    result = compare({"x": {"correct": [1, 0, 0, 1]}}, {"x": {"correct": [1, 1, 0, 1]}})["x"]
    assert result["delta"] == 0.25 and result["paired_normal_95_ci"][0] < 0.25 < result["paired_normal_95_ci"][1]
