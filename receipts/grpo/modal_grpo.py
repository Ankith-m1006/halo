"""Bounded single-B200 T4 smoke and offline GRPO experiment."""

# ruff: noqa: T201
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

from receipts.train import modal_app as t2

HERE = Path(__file__).resolve().parent
CAP = 10.0
SMOKE_CAP = 1.5
PRICE = 6.25
RUNS = {
    "smoke": (16, 5, "gemma4-t4-smoke"),
    "smoke-retry": (24, 5, "gemma4-t4-smoke"),
    "smoke-train": (24, 5, "gemma4-t4-smoke"),
    "real": (128, 120, "gemma4-t4-grpo"),
}
app = modal.App("receipts-t4-grpo")
image = t2.blackwell
if modal.is_local():
    for rel in (
        "receipts/train/modal_app.py",
        "receipts/eval/dataset.py",
        "receipts/eval/parser.py",
        "receipts/grpo/__init__.py",
        "receipts/grpo/reward.py",
        "receipts/grpo/sample.py",
        "receipts/grpo/offline_driver.py",
        "receipts/grpo/smoke.yaml",
        "receipts/grpo/real.yaml",
        "scripts/training/grpo/offline.py",
    ):
        image = image.add_local_file(t2.ROOT / rel, f"/receipts-repo/{rel}")


def reserve(run, timeout, **fields):
    if not 1 <= timeout <= 3600:
        raise ValueError("Timeout must be 1..3600 s")
    ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    ledger["cap_t4_usd"] = CAP
    ledger["cap_t4_smoke_usd"] = SMOKE_CAP
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in ledger["calls"] if c.get("task") == "T4")
    reserved = timeout * PRICE / 3600
    if spent + reserved > CAP or (run.startswith("smoke") and spent + reserved > SMOKE_CAP):
        raise ValueError("T4 reservation exceeds cap")
    call = {
        "task": "T4",
        "run": run,
        "gpu_type": "B200",
        "gpus": 1,
        "timeout_seconds": timeout,
        "reserved_usd": reserved,
        "status": "running",
        "started_at_unix": time.time(),
        **fields,
    }
    ledger["calls"].append(call)
    t2.save_spend(ledger)
    return ledger, call


def finish(ledger, call, start):
    wall = time.monotonic() - start
    call["elapsed_wall_seconds"] = wall
    call["estimated_usd"] = PRICE * wall / 3600
    if call["status"] == "running":
        call["status"] = "failed_or_interrupted"
    t2.save_spend(ledger)


def run_stage(command, log_path):
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        for line in process.stdout:
            safe = t2.redact(line)
            log.write(safe)
            print(safe, end="", flush=True)
        rc = process.wait()
    return {
        "returncode": rc,
        "seconds": time.monotonic() - start,
        "tail": log_path.read_text(encoding="utf-8")[-8000:],
    }


@app.function(image=image, gpu="B200", volumes=t2.VOLUMES, timeout=2400, cpu=8, memory=98304, retries=0)
def train_remote(run):
    n, steps, dirname = RUNS[run]
    os.chdir("/receipts-repo")
    os.environ["HF_HUB_OFFLINE"] = "1"
    output = Path("/receipts-ckpt") / dirname
    logdir = Path("/tmp/t4")
    logdir.mkdir(exist_ok=True)
    files = sorted(p.name for p in Path("/receipts-data").iterdir())
    allowed = {"train-t3-os.jsonl", "smoke-groups.jsonl"}
    if not set(files) <= allowed or "train-t3-os.jsonl" not in files:
        raise ValueError("Unexpected training volume files")
    for directory in ("/hf-cache", "/receipts-data", "/receipts-ckpt"):
        print(f"{directory}: {shutil.disk_usage(directory).free / 2**30:.1f} GiB free")
    print(next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")))
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], text=True
        )
    )
    config_run = "smoke" if run.startswith("smoke") else run
    group_file = Path("/receipts-data") / f"{config_run}-groups.jsonl"
    start = time.monotonic()
    if run == "smoke-train":
        sample = {"returncode": 0, "seconds": 0, "reused": "CPU-rescored TRAIN groups"}
    else:
        sample = run_stage(
            ["python", "-m", "receipts.grpo.sample", "--groups", str(n), "--output", str(group_file)]
            + (["--diverse"] if run != "smoke" else []),
            logdir / "sample.log",
        )
    result = {"sample": sample, "training": None, "global_step": None, "log_history": [], "adapter_directories": []}
    if sample["returncode"] == 0:
        t2.data.commit()
        result["training"] = run_stage(
            ["python", "-m", "receipts.grpo.offline_driver", f"receipts/grpo/{config_run}.yaml"], logdir / "train.log"
        )
        paths = sorted(output.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
        state = json.loads(paths[-1].read_text()) if paths else {}
        result["global_step"] = state.get("global_step")
        result["log_history"] = state.get("log_history", [])
        result["adapter_directories"] = [
            str(p.parent)
            for p in output.glob("checkpoint-*/adapter_config.json")
            if (p.parent / "adapter_model.safetensors").is_file()
        ]
        result["group_count"] = n
        result["variable_groups"] = sum(
            len(set(r["rewards"])) > 1 for r in map(json.loads, group_file.read_text().splitlines())
        )
    result["wall_seconds"] = time.monotonic() - start
    result["ok"] = (
        result["training"] is not None and result["training"]["returncode"] == 0 and result["global_step"] == steps
    )
    t2.checkpoints.commit()
    return result


@app.local_entrypoint()
def main(run: str = "smoke", timeout: int = 720):
    if run not in RUNS:
        raise ValueError("Unknown T4 run")
    prior = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))["calls"]
    if any(c.get("task") == "T4" and c.get("run") == run for c in prior):
        raise ValueError("Each T4 run may be attempted only once")
    if run == "real":
        smoke_path = HERE / "runs/smoke-train/metrics.json"
        if not smoke_path.exists():
            smoke_path = HERE / "runs/smoke-retry/metrics.json"
        if not smoke_path.exists():
            smoke_path = HERE / "runs/smoke/metrics.json"
        smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
        if not smoke["ok"]:
            raise ValueError("No real training until smoke succeeds")
    if run == "smoke-train":
        source = HERE / "runs/smoke-retry/groups.jsonl"
        if t2.TOKEN_PATTERN.search(source.read_text(encoding="utf-8")):
            raise ValueError("Credential-like content detected; no value disclosed")
        with t2.data.batch_upload(force=True) as batch:
            batch.put_file(source, "smoke-groups.jsonl")
    ledger, call = reserve(run, timeout, action="train", max_steps=RUNS[run][1])
    start = time.monotonic()
    try:
        result = train_remote.with_options(timeout=timeout).remote(run)
        call["remote_wall_seconds"] = result["wall_seconds"]
        directory = HERE / "runs" / run
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        call["status"] = "completed" if result["ok"] else "failed"
        print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "sample", "training")}))
        if not result["ok"]:
            raise SystemExit(1)
    finally:
        finish(ledger, call, start)
