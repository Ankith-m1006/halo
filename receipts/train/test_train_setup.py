"""CPU checks for the RECEIPTS data boundary and credential hygiene."""

import io
import json
import shutil
import uuid
from pathlib import Path

import pytest
import yaml
from prepare import ALLOWED_FILES, CREDENTIAL_PATTERN, histogram, prepare

HERE = Path(__file__).resolve().parent
CHAT = [
    {"role": "system", "content": "Classify the claim."},
    {"role": "user", "content": "A claim and evidence."},
    {"role": "assistant", "content": "UNCHECKED"},
]


@pytest.fixture
def workspace_tmp():
    # Avoid pytest's default ACL-restricted temporary directory on Windows.
    root = HERE / f".test-{uuid.uuid4().hex}"
    root.mkdir()
    try:
        yield root
    finally:
        if root.resolve().parent == HERE:
            shutil.rmtree(root)


def _source(root: Path) -> Path:
    root.mkdir()
    for name in ALLOWED_FILES:
        (root / name).write_text(json.dumps({"id": "test", "messages": CHAT}) + "\n", encoding="utf-8")
    return root


def test_prepare_never_opens_forbidden_files(workspace_tmp, monkeypatch):
    source = _source(workspace_tmp / "source")
    output = workspace_tmp / "output"
    for name in ("eval.jsonl", "cache.jsonl", "other.jsonl"):
        (source / name).write_text("forbidden", encoding="utf-8")

    opened = []
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path.parent == source:
            opened.append(path.name)
            if path.name not in ALLOWED_FILES:
                pytest.fail("prepare opened a source outside its exact allowlist")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    assert prepare(source, output) == dict.fromkeys(ALLOWED_FILES, 1)
    assert opened == list(ALLOWED_FILES)
    assert {path.name for path in output.iterdir()} == set(ALLOWED_FILES)
    for name in ALLOWED_FILES:
        rows = [json.loads(line) for line in (output / name).read_text(encoding="utf-8").splitlines()]
        assert rows == [{"messages": CHAT}]


def test_reject_multiple_assistant_turns(workspace_tmp):
    source = _source(workspace_tmp / "source")
    row = {"messages": [*CHAT, CHAT[-1]]}
    (source / ALLOWED_FILES[0]).write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid text chat"):
        prepare(source, workspace_tmp / "output")


def test_credential_like_content_rejected(workspace_tmp, monkeypatch):
    source = _source(workspace_tmp / "source")
    row = {"messages": CHAT[:-1] + [{"role": "assistant", "content": "hf_" + "X" * 30}]}
    original_open = Path.open

    def injected_open(path, *args, **kwargs):
        if path == source / ALLOWED_FILES[0]:
            return io.BytesIO(json.dumps(row).encode("utf-8"))
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", injected_open)
    with pytest.raises(ValueError, match="Credential-like content"):
        prepare(source, workspace_tmp / "output")


def test_length_threshold():
    report = histogram([512, 1024, 4096, 4097, 8193])
    assert report["over_4096"] == 2
    assert report["over_8192"] == 1
    assert sum(report["buckets"].values()) == 5
    assert report["buckets"]["<=4096"] == 1


def test_smoke_configs_mask_system_and_user_tokens():
    for name, marker in (
        ("qwen3-receipts-lora-smoke.yaml", "<|im_start|>assistant\n"),
        ("gemma4-receipts-lora-smoke.yaml", "<|turn>model\n"),
    ):
        config = yaml.safe_load((HERE / "configs" / name).read_text(encoding="utf-8"))
        assert config["conversation_field"] == "messages"
        assert config["train_on_completions_only"] is True
        assert config["train_on_last_assistant_only"] is True
        assert config["assistant_message_template"] == marker


def test_no_credential_strings_in_training_files_or_logs():
    for path in HERE.rglob("*"):
        if "__pycache__" in path.parts or not path.is_file() or path.is_symlink():
            continue
        if CREDENTIAL_PATTERN.search(path.read_bytes()):
            pytest.fail(f"Credential-like content detected in {path.relative_to(HERE)}; no value disclosed")
