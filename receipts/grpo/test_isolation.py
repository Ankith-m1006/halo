"""T4 data isolation and configuration contracts."""

import ast
from contextlib import nullcontext
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def test_only_train_upload():
    tree = ast.parse((HERE / "prepare.py").read_text(encoding="utf-8-sig"))
    block = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "upload")
    name_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TRAIN_NAME" for t in n.targets)
    )
    name = ast.literal_eval(name_node.value)
    assert name == "train-t3-os.jsonl"
    path = HERE.parent / "train" / "data-t3" / name
    uploads = []

    class Volume:
        def batch_upload(self, *, force):
            assert force
            return nullcontext(self)

        def put_file(self, source, destination):
            uploads.append((source, destination))

    namespace = {"TRAIN_PATH": path, "TRAIN_NAME": name}
    exec(compile(ast.Module(body=[block], type_ignores=[]), "upload", "exec"), namespace)
    namespace["upload"](Volume())
    assert uploads == [(path, name)]


def test_configs_only_train_groups():
    for run, steps, checkpoint in (("smoke", 5, 5), ("real", 120, 60)):
        config = yaml.safe_load((HERE / f"{run}.yaml").read_text(encoding="utf-8-sig"))
        assert config["dataset"] == f"/receipts-data/{run}-groups.jsonl"
        assert config["eval_strategy"] == "no"
        assert config["generate_eval_examples"] is False
        assert config["report_to"] == "none"
        assert config["initial_adapter"] == "/receipts-ckpt/gemma4-t3-c/checkpoint-4142"
        assert config["max_steps"] == steps
        assert config["save_steps"] == checkpoint
        assert config["lora_r"] == 64 and config["lora_alpha"] == 128


def test_sampling_source_is_fixed_train_only():
    tree = ast.parse((HERE / "sample.py").read_text(encoding="utf-8-sig"))
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TRAIN_FILE" for t in n.targets)
    )
    assert ast.literal_eval(node.value.args[0]) == "/receipts-data/train-t3-os.jsonl"


def test_generated_groups_are_train_only():
    import json  # noqa: PLC0415

    from receipts.grpo.reward import score_row  # noqa: PLC0415

    generated = list((HERE / "runs").glob("*/groups.jsonl"))
    if not generated:
        return
    train = HERE.parent / "train" / "data-t3" / "train-t3-os.jsonl"
    index = {}
    for line in train.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = json.dumps(row["messages"][:-1], sort_keys=True)
        index.setdefault(key, []).append(row)
    for path in generated:
        for line in path.read_text(encoding="utf-8").splitlines():
            group = json.loads(line)
            key = json.dumps(group["prompt"], sort_keys=True)
            assert key in index
            assert any(
                all(
                    abs(score_row(completion[0]["content"], row).total - reward) < 1e-9
                    for completion, reward in zip(group["completions"], group["rewards"], strict=True)
                )
                for row in index[key]
            )
