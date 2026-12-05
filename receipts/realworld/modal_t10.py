"""T10: score base Gemma, RECEIPTS (gold claims) and end-to-end RECEIPTS on the 130 real agent PRs."""

# ruff: noqa: T201, PLC0415
import json
import time

import modal

from receipts.eval import modal_t5 as t5
from receipts.train import modal_app as t2

ROOT = t2.ROOT
HERE = ROOT / "receipts/realworld"
DATA = HERE / "realworld.jsonl"
LABELLER = "/receipts-ckpt/gemma4-t3-c/checkpoint-4142"
EXTRACTOR = "/receipts-ckpt/gemma4-t8-extract/checkpoint-2000"
CAP = 4.0
PRICE = 6.25
IGNORE = ["**/*.log", "**/*.md", "**/__pycache__/**", "**/raw/**", "**/results*/**", "**/runs/**", "**/data-t*/**",
          "**/data/**", "**/fixtures/**", "**/out/**", "**/*.jsonl", "**/.env", "**/judgments/**",
          "**/baseline-results/**", "whitecircle/**", "grpo/**", "data_gen/**", "**/test_*.py"]
app = modal.App("receipts-t10-realworld", include_source=False)
IMAGE = t5.image.add_local_python_source("receipts", ignore=IGNORE) if modal.is_local() else t5.image


@app.function(image=IMAGE, gpu="B200", cpu=8, memory=98304, timeout=2400, volumes=t2.VOLUMES, retries=0)
def generate_remote(adapter, batches, seed):
    """Generate with the base model (adapter None) or base plus one adapter for each (name, messages, budget)."""
    from peft import PeftModel

    from receipts.eval.run_eval import MODEL, generate, load_model

    start = time.monotonic()
    try:
        tokenizer, model = load_model(MODEL, local_files_only=True)
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, token=False).eval()
        out = {}
        for name, messages, budget in batches:
            texts, info = generate(tokenizer, model, messages, seed, budget=budget)
            out[name] = {"texts": texts, "generation": info}
        out["wall_seconds"] = time.monotonic() - start
        return out
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


def run(adapter, batches, seed, action, timeout):
    ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    ledger["cap_t10_usd"] = CAP
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in ledger["calls"] if c.get("task") == "T10")
    reserved = timeout * PRICE / 3600
    if spent + reserved > CAP:
        raise ValueError(f"T10 reservation exceeds cap: {spent:.3f} + {reserved:.3f}")
    call = {"task": "T10", "run": action, "price_usd_per_hour": PRICE, "timeout_seconds": timeout,
            "reserved_usd": reserved, "status": "running", "started_at_unix": time.time()}
    ledger["calls"].append(call)
    t2.save_spend(ledger)
    start = time.monotonic()
    try:
        result = generate_remote.with_options(timeout=timeout).remote(adapter, batches, seed)
        call["remote_wall_seconds"] = result["wall_seconds"]
        if "error" in result:
            call["status"] = "failed"
            raise SystemExit(f"T10 remote error: {result['error']}")
        call["status"] = "completed"
        return result
    finally:
        call["elapsed_wall_seconds"] = time.monotonic() - start
        call["estimated_usd"] = PRICE * call["elapsed_wall_seconds"] / 3600
        if call["status"] == "running":
            call["status"] = "failed_or_interrupted"
        t2.save_spend(ledger)


@app.local_entrypoint()
def main(arm: str = "receipts", timeout: int = 1500, seed: int = 42):
    from receipts.eval.dataset import load_rows, write_rows
    from receipts.eval.run_eval import prompt, score_texts
    from receipts.extract.e2e import score_e2e
    from receipts.extract.extract import match_metrics
    from receipts.extract.modal_t8 import EXTRACT_BUDGET, extraction_messages, parse_all

    rows = load_rows(DATA)
    out = HERE / f"results-t10/{arm}"
    out.mkdir(parents=True, exist_ok=True)
    if arm in ("base", "receipts"):
        adapter = LABELLER if arm == "receipts" else None
        result = run(adapter, [("label", [prompt(r) for r in rows], 707)], seed, arm, timeout)
        texts = result["label"]["texts"]
        metrics, predictions = score_texts(rows, texts)
        metrics.update(seed=seed, adapter=adapter, generation=result["label"]["generation"])
        write_rows(out / "predictions.jsonl", predictions)
    elif arm == "e2e":
        extracted = run(EXTRACTOR, [("extract", extraction_messages(rows), EXTRACT_BUDGET)], seed, "e2e-extract", timeout)
        predictions = parse_all(rows, extracted["extract"]["texts"])
        write_rows(out / "claims.jsonl", predictions)
        match = match_metrics(rows, predictions)
        match["invalid"] = sum(p["invalid"] for p in predictions)
        by_id = {p["id"]: p["claims"] for p in predictions}
        labelled = run(LABELLER, [("label", [prompt(r, by_id[r["id"]]) for r in rows], 707)], seed, "e2e-label", timeout)
        texts = labelled["label"]["texts"]
        metrics = {"extraction": match, "e2e": score_e2e(rows, predictions, texts)}
    else:
        raise ValueError("arm must be base, receipts or e2e")
    write_rows(out / "texts.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows, texts, strict=True)])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(arm, json.dumps(metrics)[:1500])
