"""Budgeted T5 Modal dev and regression evaluation; never mounts training data."""

# ruff: noqa: T201, PLC0415
import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/receipts-repo")
HERE = ROOT / "receipts/eval"
SPEND = ROOT / "receipts/train/spend.json"
ADAPTER = "/receipts-ckpt/gemma4-t3-c/checkpoint-4142"
app = modal.App("receipts-t5-eval")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/receipts-repo",
            "HF_HOME": "/hf-cache",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1",
            "HF_HUB_DOWNLOAD_TIMEOUT": "120",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "WANDB_MODE": "disabled",
        }
    )
)
if modal.is_local():
    for p in [*HERE.glob("*.py"), ROOT / "receipts/train/prepare.py", ROOT / "receipts/train/prepare_t3.py"]:
        image = image.add_local_file(p, "/receipts-repo/" + p.relative_to(ROOT).as_posix())
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("receipts-ckpt", create_if_missing=False)


@app.function(
    image=image,
    gpu="B200",
    cpu=8,
    memory=98304,
    timeout=2400,
    volumes={"/hf-cache": cache, "/receipts-ckpt": ckpt},
    retries=0,
)
def run_remote(messages, extracted, regression, seed, adapter=ADAPTER):
    from receipts.eval.regression import compare, make_suite, score_suite
    from receipts.eval.run_eval import MODEL, generate, load_model

    start = time.monotonic()
    try:
        from peft import PeftModel

        t, m = load_model(MODEL, local_files_only=True)
        loaded = time.monotonic() - start
        results = {"model_load_seconds": loaded}
        suite = None
        if regression:
            try:
                suite = make_suite()
            except Exception as exc:
                results["regression_error"] = type(exc).__name__
        if messages:
            results["base"] = dict(zip(("texts", "generation"), generate(t, m, messages, seed), strict=True))
        if suite is not None:
            try:
                base = score_suite(t, m, suite, seed)
            except Exception as exc:
                results["regression_error"] = type(exc).__name__
                suite = None
        adapter_start = time.monotonic()
        m = PeftModel.from_pretrained(m, adapter, token=False).eval()
        results["adapter_load_seconds"] = time.monotonic() - adapter_start
        if messages:
            results["adapter"] = dict(zip(("texts", "generation"), generate(t, m, messages, seed), strict=True))
        if extracted:
            results["extracted"] = dict(zip(("texts", "generation"), generate(t, m, extracted, seed), strict=True))
        if suite is not None:
            try:
                adapted = score_suite(t, m, suite, seed)
                results["regression"] = {"base": base, "adapter": adapted, "comparison": compare(base, adapted)}
            except Exception as exc:
                results["regression_error"] = type(exc).__name__
        results["wall_seconds"] = time.monotonic() - start
        return results
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:400]}", "wall_seconds": time.monotonic() - start}


@app.function(image=image, cpu=8, memory=32768, timeout=1200, volumes={"/hf-cache": cache}, retries=0)
def prefetch_remote():
    from huggingface_hub import snapshot_download

    from receipts.eval.run_eval import MODEL

    start = time.monotonic()
    try:
        path = snapshot_download(
            MODEL, revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52", ignore_patterns=["*/*"], token=True
        )
        snapshot_download(
            MODEL, revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52", ignore_patterns=["*/*"], local_files_only=True
        )
        cache.commit()
        return {"ok": True, "revision": Path(path).name, "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "wall_seconds": time.monotonic() - start}


def reserve(action, timeout):
    if not 1 <= timeout <= 2700:
        raise ValueError("T5 timeout outside 1..2700 seconds")
    ledger = json.loads(SPEND.read_text(encoding="utf-8"))
    ledger["cap_t5_usd"] = 6.0
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in ledger["calls"] if c.get("task") == "T5")
    price = 1.0 if action == "prefetch" else 6.25
    reserved = timeout * price / 3600
    if spent + reserved > 6.0:
        raise ValueError("T5 reservation exceeds cap")
    call = {
        "task": "T5",
        "run": action,
        "gpu_type": "CPU" if action == "prefetch" else "B200",
        "price_usd_per_hour": price,
        "timeout_seconds": timeout,
        "reserved_usd": reserved,
        "status": "running",
    }
    ledger["calls"].append(call)
    SPEND.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    return ledger, call


@app.local_entrypoint()
def main(action: str = "dev", timeout: int = 2000, seed: int = 42, adapter: str = ADAPTER, tag: str = ""):
    from receipts.eval.dataset import load_rows, write_rows
    from receipts.eval.run_eval import prompt, score_texts

    if action == "prefetch":
        from dotenv import dotenv_values

        token = dotenv_values(ROOT.parent / "receipts-work/.env").get("HF_TOKEN")
        if not token:
            raise ValueError("HF token unavailable")
        ledger, call = reserve(action, timeout)
        start = time.monotonic()
        try:
            result = prefetch_remote.with_options(
                timeout=timeout, secrets=[modal.Secret.from_dict({"HF_TOKEN": token})]
            ).remote()
            call["status"] = "completed" if result["ok"] else "failed"
            call["remote_wall_seconds"] = result["wall_seconds"]
            print(json.dumps(result))
        finally:
            call["elapsed_wall_seconds"] = time.monotonic() - start
            call["estimated_usd"] = call["elapsed_wall_seconds"] / 3600
            if call["status"] == "running":
                call["status"] = "failed_or_interrupted"
            SPEND.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        return
    rows = load_rows(HERE / "data/dev.jsonl")
    messages = [prompt(r) for r in rows] if action in ("dev", "all") else []
    extracted = []
    if action in ("e2e", "both", "all"):
        predictions = load_rows(ROOT / "receipts/extract/dev-claims.jsonl")
        by_id = {r["id"]: r["claims"] for r in predictions}
        extracted = [prompt(r, by_id[r["id"]]) for r in rows]
    if action not in ("dev", "e2e", "regression", "both", "all"):
        raise ValueError("Unknown action")
    ledger, call = reserve(action, timeout)
    start = time.monotonic()
    try:
        result = run_remote.with_options(timeout=timeout).remote(
            messages, extracted, action in ("regression", "both", "all"), seed, adapter
        )
        call["remote_wall_seconds"] = result["wall_seconds"]
        if "error" in result:
            call["status"] = "failed"
            print("T5 remote error:", result["error"])
            return
        directory = HERE / "results-t5" / (action + (f"-{tag}" if tag else ""))
        directory.mkdir(parents=True, exist_ok=True)
        if action in ("dev", "all"):
            for name in ("base", "adapter"):
                metrics, pred = score_texts(rows, result[name]["texts"])
                metrics["generation"] = result[name]["generation"]
                metrics["seed"] = seed
                write_rows(directory / (name + "-predictions.jsonl"), pred)
                (directory / (name + "-metrics.json")).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                result[name].pop("texts")
                print(name, metrics["full"]["macro_f1"])
        if action in ("e2e", "both", "all"):
            from receipts.extract.e2e import score_e2e

            result["metrics"] = score_e2e(rows, predictions, result["extracted"].pop("texts"))
            print(json.dumps(result["metrics"]))
        if action in ("regression", "both", "all"):
            if "regression" in result:
                print(json.dumps(result["regression"]["comparison"]))
            else:
                print("Regression failed:", result["regression_error"])
        (directory / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        call["status"] = "partial" if "regression_error" in result else "completed"
    finally:
        call["elapsed_wall_seconds"] = time.monotonic() - start
        call["estimated_usd"] = call["elapsed_wall_seconds"] * 6.25 / 3600
        if call["status"] == "running":
            call["status"] = "failed_or_interrupted"
        SPEND.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
