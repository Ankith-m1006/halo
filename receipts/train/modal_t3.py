"""T3-only Modal orchestration; uses the existing Halo SFT runner."""
# ruff: noqa: T201

import json
import os
import time
from pathlib import Path

import modal

from receipts.train import modal_app as t2

HERE = t2.HERE
DATA_NAMES = ("train-t3.jsonl", "dev-t3.jsonl", "train-balanced-t3.jsonl", "train-t3-os.jsonl")
DATASETS = {
    "train-t3.jsonl": "dataset-t3",
    "train-t3-os.jsonl": "dataset-t3-os",
    "train-balanced-t3.jsonl": "dataset-t3-balanced",
}
CAP = 6.0
PRICE = 6.25
app = modal.App("receipts-t3-train")


def image_with_runner(image):
    if modal.is_local():
        return image.add_local_file(HERE / "modal_app.py", "/receipts-repo/receipts/train/modal_app.py")
    return image


@app.function(image=image_with_runner(t2.hopper), volumes=t2.VOLUMES, timeout=3600, cpu=8, memory=32768, retries=0)
def prepare_remote():
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    for source, target in DATASETS.items():
        if (Path("/receipts-data") / target / "dataset_dict.json").is_file():
            continue
        result = load_dataset(
            "json", data_files={"train": f"/receipts-data/{source}", "test": "/receipts-data/dev-t3.jsonl"}
        )
        result.save_to_disk(f"/receipts-data/{target}")
    t2.data.commit()
    try:
        path = snapshot_download(t2.MODELS["gemma"], ignore_patterns=["*/*"])
        snapshot_download(t2.MODELS["gemma"], ignore_patterns=["*/*"], local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(t2.MODELS["gemma"], local_files_only=True)
        lengths = {}
        for name in DATA_NAMES:
            rows = [json.loads(line) for line in Path(f"/receipts-data/{name}").read_text().splitlines()]
            lens = []
            for row in rows:
                ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
                if hasattr(ids, "keys"):
                    ids = ids["input_ids"]
                lens.append(len(ids))
            lengths[name] = {"rows": len(lens), "max": max(lens), "over_4096": sum(n > 4096 for n in lens)}
        t2.cache.commit()
        return {"ok": True, "revision": Path(path).name, "lengths": lengths}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__}


@app.function(
    image=image_with_runner(t2.blackwell), gpu="B200", volumes=t2.VOLUMES, timeout=1800, cpu=8, memory=98304, retries=0
)
def train_remote(config, steps):
    return t2.sft(config, 1, "B200", steps)


def upload(volume, directory):
    with volume.batch_upload(force=True) as batch:
        for name in DATA_NAMES:
            batch.put_file(directory / name, name)


def reserve(run, timeout, **fields):
    if not 1 <= timeout <= 3600:
        raise ValueError("Timeout must be 1..3600 s")
    ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    ledger["cap_t3_usd"] = CAP
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in ledger["calls"] if c.get("task") == "T3")
    reserved = timeout * PRICE / 3600
    if spent + reserved > CAP:
        raise ValueError(f"T3 reservation exceeds cap: {spent:.4f} + {reserved:.4f}")
    call = {
        "task": "T3",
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


@app.local_entrypoint()
def main(action: str = "prepare", timeout: int = 1800, run: str = "c"):
    if action == "prepare":
        upload(t2.data, HERE / "data-t3")
        result = prepare_remote.with_options(secrets=t2.secret_for_model("gemma")).remote()
        (HERE / "data-t3" / "preflight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        if not result["ok"] or any(s["over_4096"] for s in result["lengths"].values()):
            raise ValueError("T3 preparation failed or overlength rows found")
        return
    if (t2.ROOT / "receipts/eval/results-t3/holdouts-attempted.json").exists():
        raise ValueError("No training after T3 holdouts opened")
    if action != "train" or run not in ("c", "d"):
        raise ValueError("Unknown T3 action or run")
    import yaml  # noqa: PLC0415

    config = f"receipts/train/configs/gemma4-t3-{run}.yaml"
    steps = yaml.safe_load((t2.ROOT / config).read_text(encoding="utf-8"))["max_steps"]
    prior = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))["calls"]
    if any(c.get("task") == "T3" and c.get("action") == "train" and c.get("run") == run for c in prior):
        raise ValueError("Each T3 training run may be attempted only once")
    ledger, call = reserve(run, timeout, max_steps=steps, action="train")
    start = time.monotonic()
    try:
        result = train_remote.with_options(timeout=timeout).remote(config, steps)
        call["remote_wall_seconds"] = result["wall_seconds"]
        directory = HERE / "runs" / f"t3-{run}"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        call["status"] = "completed" if result["returncode"] == 0 and result["global_step"] == steps else "failed"
        print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "efficiency_logs")}))
        if call["status"] != "completed":
            raise SystemExit(1)
    finally:
        finish(ledger, call, start)
