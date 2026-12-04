"""CPU-only checks in the pinned Halo image; never mount experiment datasets."""
# ruff: noqa: T201

import json
import os
import subprocess

import modal

from receipts.train import modal_app as t2

app = modal.App("receipts-t3-cpu-checks")
image = t2.hopper
FILES = (
    "receipts/train/prepare.py",
    "receipts/train/prepare_t3.py",
    "receipts/train/modal_app.py",
    "receipts/train/modal_t3.py",
    "receipts/train/test_train_setup.py",
    "receipts/train/test_t2.py",
    "receipts/train/test_t3.py",
    "receipts/eval/modal_eval.py",
    "receipts/eval/modal_eval_t3.py",
    "receipts/eval/cache_baselines_t3.py",
    "receipts/eval/parser_t3.py",
    "receipts/eval/parser.py",
    "receipts/eval/claims.py",
    "receipts/eval/dataset.py",
    "receipts/eval/harness.py",
    "receipts/eval/score.py",
    "receipts/eval/__init__.py",
    "pyproject.toml",
    "CLAUDE.md",
    "README.md",
    "Makefile",
    ".pre-commit-config.yaml",
    "uv.lock",
    "AGENTS.md",
)
if modal.is_local():
    for name in FILES:
        path = t2.ROOT / name
        if path.is_file():
            image = image.add_local_file(path, f"/receipts-repo/{name}")
    for name in ("tests", "agent-docs", "human-docs", "examples", "skills", "scripts", ".github"):
        image = image.add_local_dir(t2.ROOT / name, f"/receipts-repo/{name}", ignore=["**/__pycache__/**", "**/.env"])


@app.function(image=image, cpu=8, memory=32768, timeout=1800, retries=0)
def checks():
    os.chdir("/receipts-repo")
    commands = {
        "ruff": ["ruff", "check", "receipts/train", "receipts/eval"],
        "project": [
            "pytest",
            "-q",
            "receipts/train/test_t3.py",
            "receipts/train/test_t2.py",
            "receipts/train/test_train_setup.py",
        ],
        "conventions": ["pytest", "-q", "-m", "cpu", "tests/cpu/conventions"],
    }
    results = {}
    for name, command in commands.items():
        proc = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1000, check=False
        )
        results[name] = {"returncode": proc.returncode, "tail": t2.redact("\n".join(proc.stdout.splitlines()[-70:]))}
    return results


@app.local_entrypoint()
def main():
    result = checks.remote()
    path = t2.HERE / "data-t3" / "cpu-checks.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v["returncode"] for k, v in result.items()}))
