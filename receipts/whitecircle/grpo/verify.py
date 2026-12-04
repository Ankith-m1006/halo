"""Pinned-image checks, reusing the T4 CPU verification image."""

import json
import os
import subprocess
from pathlib import Path

import modal

from receipts.grpo import verify as t4

HERE = Path(__file__).resolve().parent
app = modal.App("receipts-t7-cpu", include_source=False)
image = t4.image
if modal.is_local():
    for rel in (
        "receipts/whitecircle/reward_data.py",
        "receipts/whitecircle/run_t6.py",
        "receipts/whitecircle/scored-groups.jsonl",
        "receipts/whitecircle/policy-ids.json",
        "receipts/grpo/runs/real/groups.jsonl",
        "receipts/train/data-t3/train-t3-os.jsonl",
    ):
        image = image.add_local_file(t4.t2.ROOT / rel, f"/receipts-repo/{rel}")
    for path in HERE.glob("*.py"):
        image = image.add_local_file(path, f"/receipts-repo/receipts/whitecircle/grpo/{path.name}")


@app.function(image=image, timeout=480, cpu=8, memory=32768, retries=0)
def checks():
    os.chdir("/receipts-repo")
    commands = {
        "ruff": ["ruff", "check", "receipts/whitecircle/grpo"],
        "project": ["pytest", "-q", "receipts/whitecircle/grpo/test_t7.py"],
        "conventions": ["pytest", "-q", "-m", "cpu", "tests/cpu/conventions"],
    }
    results = {}
    for name, command in commands.items():
        try:
            proc = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300, check=False
            )
            results[name] = {
                "returncode": proc.returncode,
                "tail": t4.t2.redact("\n".join(proc.stdout.splitlines()[-50:])),
            }
        except subprocess.TimeoutExpired:
            results[name] = {"returncode": None, "timeout": True}
    return results


@app.local_entrypoint()
def main():
    result = checks.remote()
    (HERE / "cpu-checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
