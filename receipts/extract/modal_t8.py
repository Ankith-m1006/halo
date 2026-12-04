"""T8 Modal orchestration: prepare data, train the extractor LoRA, and score extraction + end to end."""

# ruff: noqa: T201, PLC0415
import json
import time
from pathlib import Path

import modal

from receipts.eval import modal_t5 as t5
from receipts.train import modal_app as t2

ROOT = t2.ROOT
HERE = ROOT / "receipts/extract"
DATA = HERE / "data-t8"
LABELLER = "/receipts-ckpt/gemma4-t3-c/checkpoint-4142"
EXTRACTOR = "/receipts-ckpt/gemma4-t8-extract/checkpoint-{step}"
CONFIG = "receipts/train/configs/gemma4-t8-extract.yaml"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CAP = 5.0
EXTRACT_BUDGET = 700
IGNORE = ["**/*.log", "**/*.md", "**/__pycache__/**", "**/raw/**", "**/results*/**", "**/runs/**", "**/data-t*/**",
          "**/data/**", "**/fixtures/**", "**/out/**", "**/*.jsonl", "**/.env",
          "realworld/**", "whitecircle/**", "grpo/**", "data_gen/**", "**/test_*.py"]
app = modal.App("receipts-t8-extract", include_source=False)


def with_source(image):
    return image.add_local_python_source("receipts", ignore=IGNORE) if modal.is_local() else image


HOPPER = with_source(t2.hopper)
BLACKWELL = with_source(t2.blackwell)
EVAL_IMAGE = with_source(t5.image)


@app.function(image=HOPPER, volumes=t2.VOLUMES, timeout=1800, cpu=8, memory=32768, retries=0)
def prepare_remote():
    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    try:
        result = load_dataset(
            "json", data_files={"train": "/receipts-data/train-t8.jsonl", "test": "/receipts-data/dev-t8.jsonl"}
        )
        result.save_to_disk("/receipts-data/dataset-t8")
        t2.data.commit()
        snapshot_download(t2.MODELS["gemma"], revision=REVISION, ignore_patterns=["*/*"])
        snapshot_download(t2.MODELS["gemma"], ignore_patterns=["*/*"])
        snapshot_download(t2.MODELS["gemma"], revision=REVISION, ignore_patterns=["*/*"], local_files_only=True)
        t2.cache.commit()
        return {"ok": True, "train": len(result["train"]), "dev": len(result["test"]), "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "wall_seconds": time.monotonic() - start}


@app.function(image=BLACKWELL, gpu="B200", volumes=t2.VOLUMES, timeout=2700, cpu=8, memory=98304, retries=0)
def train_remote(config, steps):
    return t2.sft(config, 1, "B200", steps)


@app.function(image=EVAL_IMAGE, gpu="B200", cpu=8, memory=98304, timeout=2400, volumes=t2.VOLUMES, retries=0)
def generate_remote(adapter, batches, seed):
    """Generate with the base model plus one adapter for each (name, messages, budget) batch."""
    from peft import PeftModel

    from receipts.eval.run_eval import MODEL, generate, load_model

    start = time.monotonic()
    try:
        tokenizer, model = load_model(MODEL, local_files_only=True)
        model = PeftModel.from_pretrained(model, adapter, token=False).eval()
        out = {}
        for name, messages, budget in batches:
            texts, info = generate(tokenizer, model, messages, seed, budget=budget)
            out[name] = {"texts": texts, "generation": info}
        out["wall_seconds"] = time.monotonic() - start
        return out
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


def reserve(action, timeout, price=6.25):
    if not 1 <= timeout <= 2700:
        raise ValueError("T8 timeout outside 1..2700 s")
    ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    ledger["cap_t8_usd"] = CAP
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in ledger["calls"] if c.get("task") == "T8")
    reserved = timeout * price / 3600
    if spent + reserved > CAP:
        raise ValueError(f"T8 reservation exceeds cap: {spent:.3f} + {reserved:.3f}")
    call = {"task": "T8", "run": action, "price_usd_per_hour": price, "timeout_seconds": timeout,
            "reserved_usd": reserved, "status": "running", "started_at_unix": time.time()}
    ledger["calls"].append(call)
    t2.save_spend(ledger)
    return ledger, call


def finish(ledger, call, start, price=6.25):
    call["elapsed_wall_seconds"] = time.monotonic() - start
    call["estimated_usd"] = price * call["elapsed_wall_seconds"] / 3600
    if call["status"] == "running":
        call["status"] = "failed_or_interrupted"
    t2.save_spend(ledger)


def extraction_messages(rows):
    from receipts.data_gen.receipts.label import EXTRACT_PROMPT
    from receipts.eval.dataset import unpack

    return [[{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": unpack(r)[1]}] for r in rows]


def parse_all(rows, texts):
    from receipts.eval.dataset import unpack
    from receipts.extract.extract import parse_claims

    predictions = []
    for row, text in zip(rows, texts, strict=True):
        try:
            claims, invalid = parse_claims(text, unpack(row)[1]), False
        except ValueError:
            claims, invalid = [], True
        predictions.append({"id": row["id"], "claims": claims, "invalid": invalid})
    return predictions


def run_generation(adapter, batches, seed, action, timeout):
    ledger, call = reserve(action, timeout)
    start = time.monotonic()
    try:
        result = generate_remote.with_options(timeout=timeout).remote(adapter, batches, seed)
        call["remote_wall_seconds"] = result["wall_seconds"]
        if "error" in result:
            call["status"] = "failed"
            raise SystemExit(f"T8 remote error: {result['error']}")
        call["status"] = "completed"
        return result
    finally:
        finish(ledger, call, start)


@app.local_entrypoint()
def main(action: str = "prepare", timeout: int = 1800, step: int = 2000, split: str = "dev", seed: int = 42):
    from receipts.eval.dataset import load_rows, write_rows
    from receipts.eval.run_eval import prompt
    from receipts.extract.e2e import score_e2e
    from receipts.extract.extract import match_metrics

    if action == "prepare":
        with t2.data.batch_upload(force=True) as batch:
            for name in ("train-t8.jsonl", "dev-t8.jsonl"):
                batch.put_file(DATA / name, name)
        ledger, call = reserve(action, timeout, price=1.0)
        start = time.monotonic()
        try:
            result = prepare_remote.with_options(timeout=timeout, secrets=t2.secret_for_model("gemma")).remote()
            call["status"] = "completed" if result["ok"] else "failed"
            print(json.dumps(result))
        finally:
            finish(ledger, call, start, price=1.0)
        return
    if action == "train":
        ledger, call = reserve(action, timeout)
        start = time.monotonic()
        try:
            result = train_remote.with_options(timeout=timeout).remote(CONFIG, 2000)
            out = HERE / "runs/t8"
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            call["status"] = "completed" if result["returncode"] == 0 and result["global_step"] == 2000 else "failed"
            print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "efficiency_logs")}))
        finally:
            finish(ledger, call, start)
        return
    if action != "score" or split not in ("dev", "cache"):
        raise ValueError("Unknown T8 action")
    rows = load_rows(ROOT / f"receipts/eval/data/{split}.jsonl")
    out = HERE / f"results-t8/{split}/step-{step}"
    out.mkdir(parents=True, exist_ok=True)
    extracted = run_generation(
        EXTRACTOR.format(step=step), [("extract", extraction_messages(rows), EXTRACT_BUDGET)], seed, f"extract-{split}-{step}", timeout
    )
    predictions = parse_all(rows, extracted["extract"]["texts"])
    write_rows(out / "claims.jsonl", predictions)
    match = match_metrics(rows, predictions)
    match["invalid"] = sum(p["invalid"] for p in predictions)
    print("extraction", json.dumps(match))
    labelled = run_generation(
        LABELLER, [("label", [prompt(r, {p["id"]: p["claims"] for p in predictions}[r["id"]]) for r in rows], 707)],
        seed, f"label-{split}-{step}", timeout,
    )
    texts = labelled["label"]["texts"]
    e2e = score_e2e(rows, predictions, texts)
    write_rows(out / "label-texts.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows, texts, strict=True)])
    (out / "metrics.json").write_text(json.dumps({"extraction": match, "e2e": e2e}, indent=2), encoding="utf-8")
    print("e2e", json.dumps(e2e))
