"""T13 data isolation and reward contracts: only TRAIN PRs reach GRPO, and the combined reward recomputes."""

import ast
import json
import math
from pathlib import Path

import pytest
import yaml

from receipts.grpo.reward import score_row
from receipts.t13 import prompts, wcscore

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Listed here independently of prompts.FORBIDDEN_FILES: every dev and test file of the project.
HELD_OUT = (
    "receipts/realworld/realworld.jsonl",
    "receipts/realworld_contra/realworld_contra.jsonl",
    "receipts/realworld_test2/realworld_test2.jsonl",
    "receipts/realworld_train/dev-real.jsonl",
    "receipts/realworld_contra_train/dev-real.jsonl",
    "receipts/train/data-t12/devcontra-t12.jsonl",
    "receipts/eval/data/dev.jsonl",
    "receipts/eval/data/eval.jsonl",
    "receipts/eval/data/cache.jsonl",
)
TRAIN = ("receipts/realworld_contra_train/train-real.jsonl", "receipts/realworld_train/train-real.jsonl")
POLICIES = ["p1", "p2", "p3"]


def held_out():
    rows = [row for rel in HELD_OUT for row in prompts.read(ROOT / rel)]
    return (
        {r["id"] for r in rows},
        {r["repo"].lower() for r in rows if r.get("repo")},
        {r["messages"][1]["content"] for r in rows},
    )


def train_index():
    index = {}
    for rel in TRAIN:
        for row in prompts.read(ROOT / rel):
            index[row["id"]] = row
    return index


def test_every_held_out_file_is_forbidden():
    assert set(HELD_OUT) <= set(prompts.FORBIDDEN_FILES)
    assert set(prompts.TRAIN_FILES) == set(TRAIN)


def test_default_selection_is_train_only_and_oversamples_contradictions():
    ids, repos, records = held_out()
    index = train_index()
    rows = prompts.select()
    counts = {}
    for row in rows:
        source = index[row["id"]]
        assert row["id"] not in ids and source["repo"].lower() not in repos
        assert source["messages"][1]["content"] not in records
        assert row["messages"][1]["content"].startswith(source["messages"][1]["content"])
        assert row["contra"] == prompts.has_contra(source)
        counts[row["id"]] = counts.get(row["id"], 0) + 1
    contra = {i for i, r in index.items() if prompts.has_contra(r)}
    too_long = set(json.loads((ROOT / prompts.TOO_LONG).read_text(encoding="utf-8"))["over_ids"])
    assert all(counts.get(i) == 4 for i in contra - too_long)
    assert all(n == 1 for i, n in counts.items() if i not in contra)
    assert not set(counts) & too_long
    assert len(rows) == 4 * len(contra - too_long) + 280


def test_selection_refuses_a_leaked_held_out_row(tmp_path):
    for rel in (*HELD_OUT, *TRAIN, prompts.TOO_LONG):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((ROOT / rel).read_bytes())
    leaked = (ROOT / HELD_OUT[3]).read_text(encoding="utf-8").splitlines()[0]
    with (tmp_path / TRAIN[1]).open("a", encoding="utf-8") as f:
        f.write(leaked + "\n")
    with pytest.raises(ValueError, match="overlaps"):
        prompts.select(root=tmp_path)


def test_dev_splits_match_t12_selection():
    tree = ast.parse((ROOT / "receipts/train/modal_t11.py").read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SPLITS")
    t11 = ast.literal_eval(node.value)
    source = ast.parse((HERE / "run_t13.py").read_text(encoding="utf-8"))
    ours = ast.literal_eval(
        next(n for n in source.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "SPLITS").value
    )
    assert ours == {s: t11[s] for s in ("dev", "devreal", "devcontra")}


def test_config_is_t4_recipe_without_eval():
    ours = yaml.safe_load((HERE / "t13.yaml").read_text(encoding="utf-8"))
    t4 = yaml.safe_load((ROOT / "receipts/grpo/real.yaml").read_text(encoding="utf-8-sig"))
    runtime = {"initial_adapter", "dataset", "output_dir"}
    assert {k: v for k, v in ours.items() if k not in runtime} == {k: v for k, v in t4.items() if k not in runtime}
    assert ours["eval_strategy"] == "no" and ours["report_to"] == "none"


def group(texts, rewards, invalid=None, contra=False):
    invalid = invalid or [False] * len(texts)
    return {
        "prompt": [{"role": "user", "content": "x"}],
        "contra": contra,
        "completions": [[{"role": "assistant", "content": t}] for t in texts],
        "rewards": rewards,
        "parts": [
            {"total": r, "label": r, "evidence": r, "invalid": i} for r, i in zip(rewards, invalid, strict=True)
        ],
    }


def verdict(g, text, flags):
    return {wcscore.check_key(g["prompt"], text): {"flags": dict(zip(POLICIES, flags, strict=True))}}


def test_combine_adds_whitecircle_and_handles_invalid_and_missing():
    g = group(["a", "b", "c"], [0.9, 0.9, 0.0], invalid=[False, False, True])
    verdicts = {**verdict(g, "a", [False, False, False]), **verdict(g, "b", [True, False, False])}
    out = wcscore.combine([g], verdicts, POLICIES)[0]
    assert out["wc_applied"]
    assert [p["whitecircle"] for p in out["parts"]] == [1.0, pytest.approx(2 / 3), 0.0]
    assert out["rewards"] == pytest.approx([1.2, 1.1, 0.0])
    assert [p["exact_total"] for p in out["parts"]] == [0.9, 0.9, 0.0]
    missing = wcscore.combine([g], dict(list(verdicts.items())[:1]), POLICIES)[0]
    assert not missing["wc_applied"] and missing["rewards"] == [0.9, 0.9, 0.0]


def test_pending_checks_skip_invalid_duplicates_and_degenerate_groups():
    contra = group(["a", "a", "b", "z"], [1, 1, 0.5, 0], invalid=[False, False, False, True], contra=True)
    tied = group(["same"] * 4, [1, 1, 1, 1])
    other = group(["c", "d"], [1, 0])
    rows = wcscore.pending_checks([other, tied, contra], {})
    assert [r["completion"][0]["content"] for r in rows] == ["a", "b", "c", "d"]


def test_generated_groups_are_train_only_and_recompute():
    index = {}
    for row in prompts.pool():
        index[json.dumps(prompts.convert(row)["messages"][:-1], sort_keys=True)] = prompts.convert(row)
    for path in (HERE / "runs").glob("*/groups.jsonl"):
        for g in prompts.read(path):
            row = index[json.dumps(g["prompt"], sort_keys=True)]
            for completion, part, reward in zip(g["completions"], g["parts"], g["rewards"], strict=True):
                assert math.isclose(score_row(completion[0]["content"], row).total, part["exact_total"])
                wc = part["whitecircle"] if g["wc_applied"] else 0.0
                assert math.isclose(reward, part["exact_total"] + 0.3 * wc)
