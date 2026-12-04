"""Run CPU project and Halo GRPO/convention checks in the pinned image."""

# ruff: noqa: T201
import json
import os
import subprocess
from pathlib import Path

import modal

from receipts.train import modal_app as t2

HERE = Path(__file__).resolve().parent
app = modal.App("receipts-t4-cpu")
image = t2.hopper
if modal.is_local():
    for rel in (
        "receipts/train/modal_app.py",
        "receipts/train/prepare.py",
        "receipts/eval/dataset.py",
        "receipts/eval/parser.py",
        "pyproject.toml",
        "CLAUDE.md",
        "AGENTS.md",
        "README.md",
        "Makefile",
        "Dockerfile.vllm",
        "Dockerfile.sglang",
        ".pre-commit-config.yaml",
        "uv.lock",
    ):
        image = image.add_local_file(t2.ROOT / rel, f"/receipts-repo/{rel}")
    for p in HERE.glob("*.py"):
        image = image.add_local_file(p, f"/receipts-repo/receipts/grpo/{p.name}")
    for p in HERE.glob("*.yaml"):
        image = image.add_local_file(p, f"/receipts-repo/receipts/grpo/{p.name}")
    for rel in ("tests", "agent-docs", "human-docs", "examples", "skills", "scripts", ".github", "docker"):
        image = image.add_local_dir(t2.ROOT / rel, f"/receipts-repo/{rel}", ignore=["**/__pycache__/**", "**/.env"])


@app.function(image=image, timeout=1500, cpu=8, memory=32768, retries=0)
def checks():
    os.chdir("/receipts-repo")
    commands = {
        "ruff": ["ruff", "check", "receipts/grpo"],
        "project": ["pytest", "-q", "receipts/grpo/test_reward.py", "receipts/grpo/test_isolation.py"],
        "grpo": ["pytest", "-q", "-m", "cpu", "tests/cpu/grpo", "-k", "offline_grpo"],
    }
    result = {}
    for name, command in commands.items():
        try:
            proc = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=330, check=False
            )
            result[name] = {
                "returncode": proc.returncode,
                "tail": t2.redact("\n".join(proc.stdout.splitlines()[-50:])),
            }
        except subprocess.TimeoutExpired:
            result[name] = {"returncode": None, "timeout": True}
    return result


@app.local_entrypoint()
def main():
    result = checks.remote()
    (HERE / "cpu-checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({name: item["returncode"] for name, item in result.items()}))
