"""T3 greedy HF/PEFT evaluation, dev-only model selection and locked holdouts."""
# ruff: noqa: T201

import json
import os
import time

import modal

os.environ["RECEIPTS_EVAL_BACKEND"] = "hf"
from receipts.eval import modal_eval as t2_eval  # noqa: E402

ROOT = t2_eval.ROOT
RESULTS = t2_eval.HERE / "results-t3"
SOURCE = t2_eval.SOURCE
SELECTION = RESULTS / "selected.json"
HOLDOUT_LOCK = RESULTS / "holdouts-attempted.json"
BATCH = 32
ADAPTERS = {
    "base": None,
    "c-e1": "/receipts-ckpt/gemma4-t3-c/checkpoint-2071",
    "c-e2": "/receipts-ckpt/gemma4-t3-c/checkpoint-4142",
}
app = modal.App("receipts-t3-eval")
image = t2_eval.image.env({"PYTHONPATH": "/receipts-repo"})
if modal.is_local():
    image = image.add_local_file(t2_eval.HERE / "modal_eval.py", "/receipts-repo/receipts/eval/modal_eval.py")


@app.function(image=image, gpu="B200", volumes=t2_eval.VOLUMES, timeout=1800, cpu=8, memory=98304, retries=0)
def generate_remote(messages, answers, adapters, fixed_budget):
    from transformers import AutoTokenizer  # noqa: PLC0415

    start = time.monotonic()
    try:
        t2_eval.ADAPTERS = adapters
        t2_eval.HF_BATCH = BATCH
        names = list(adapters)
        t2_eval.verify_adapters(names)
        tokenizer = AutoTokenizer.from_pretrained(t2_eval.MODEL, local_files_only=True)
        prompts, longest, budget = t2_eval.render_prompts(tokenizer, messages, answers, fixed_budget)
        outputs = t2_eval.run_hf(tokenizer, prompts, names, budget)
        for item in outputs.values():
            item["texts"] = [t2_eval.TOKEN_PATTERN.sub("[REDACTED]", value) for value in item["texts"]]
        return {
            "ok": True,
            "max_train_gold_tokens": longest,
            "max_new_tokens": budget,
            "results": outputs,
            "wall_seconds": time.monotonic() - start,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "wall_seconds": time.monotonic() - start}


def prompt(row):
    from receipts.train.prepare_t3 import convert  # noqa: PLC0415

    return convert(row)["messages"][:2]


def train_answers():
    return [r["messages"][-1]["content"] for r in t2_eval.read_rows(ROOT / "receipts/train/data-t3/train-t3.jsonl")]


def save_metrics(split, rows, name, path, texts, generated, result):
    from receipts.eval.harness import score, write_rows  # noqa: PLC0415
    from receipts.eval.parser_t3 import parse_predictions  # noqa: PLC0415

    predictions, invalid, wrong = parse_predictions(rows, texts)
    metrics = score(rows, predictions)
    metrics.update(
        {
            "rows": len(rows),
            "invalid_count": invalid,
            "invalid_rate": invalid / len(rows),
            "wrong_count_rows": wrong,
            "wrong_count_rate": wrong / len(rows),
            "backend": "hf",
            "hf_batch": BATCH,
            "checkpoint": path,
            "max_train_gold_tokens": result["max_train_gold_tokens"],
            "max_new_tokens": result["max_new_tokens"],
            "generation": generated,
        }
    )
    if split == "eval":
        matched_ids = {r["id"] for r in t2_eval.read_rows(SOURCE / "matched-sample.jsonl")}
        pairs = [(r, p) for r, p in zip(rows, predictions, strict=True) if r["id"] in matched_ids]
        if len(pairs) != 210 or len(matched_ids) != 210:
            raise ValueError("R3 matched sample differs")
        matched_rows, matched_preds = zip(*pairs, strict=True)
        metrics["matched_r3"] = score(matched_rows, matched_preds)
    directory = RESULTS / split / name
    t2_eval.dump_json(directory / "raw.json", [{"id": r["id"], "text": t} for r, t in zip(rows, texts, strict=True)])
    write_rows(directory / "preds.jsonl", predictions)
    t2_eval.dump_json(directory / "metrics.json", metrics)
    if split == "cache":
        t2_eval.save_examples(rows, predictions, directory / "examples.json")
    print(f"{split} {name}: macro-F1={metrics['full']['macro_f1']:.6f}, invalid={invalid}, wrong count={wrong}")
    return metrics


def select_dev(budget):
    scores = {}
    for path in (RESULTS / "dev").glob("*/metrics.json"):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        scores[path.parent.name] = {"score": metrics["full"]["macro_f1"], "adapter": metrics["checkpoint"]}
    winner = max((n for n in scores if n != "base"), key=lambda n: (scores[n]["score"], n))
    t2_eval.dump_json(
        SELECTION,
        {
            "checkpoint": winner,
            "adapter": scores[winner]["adapter"],
            "dev_macro_f1": scores[winner]["score"],
            "dev_scores": scores,
            "max_new_tokens": budget,
            "backend": "hf",
            "hf_batch": BATCH,
        },
    )


@app.local_entrypoint()
def main(split: str = "dev", timeout: int = 1200, d_adapter: str = ""):
    from receipts.train import modal_t3 as train  # noqa: PLC0415

    lock = json.loads(HOLDOUT_LOCK.read_text(encoding="utf-8")) if HOLDOUT_LOCK.exists() else None
    selection = None
    if split == "dev":
        if lock:
            raise ValueError("T3 holdout has been opened; no further model selection allowed")
        adapters = {"d-final": d_adapter} if d_adapter else dict(ADAPTERS)
        if d_adapter and not SELECTION.exists():
            raise ValueError("Score C first")
        if SELECTION.exists():
            selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    elif split in ("cache", "eval"):
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if lock and (lock["selection"] != selection or split in lock["attempted"]):
            raise ValueError("Holdout already attempted or selection changed")
        if split == "eval" and (not lock or "cache" not in lock["attempted"]):
            raise ValueError("Score the fresh cache before the already-seen eval")
        adapters = {selection["checkpoint"]: selection["adapter"]}
    else:
        raise ValueError("Only dev, cache or eval allowed")
    ledger, call = train.reserve(f"score-{split}", timeout, action="score", checkpoints=list(adapters), backend="hf")
    start = time.monotonic()
    try:
        # Lock the checkpoint and each holdout before opening it, in separate GPU
        # calls so that an eval timeout cannot erase the fresh-cache result.
        if split in ("cache", "eval"):
            if lock is None:
                lock = {"selection": selection, "attempted": {}}
            lock["attempted"][split] = time.time()
            t2_eval.dump_json(HOLDOUT_LOCK, lock)
        splits = [split]
        groups = {s: t2_eval.read_rows(SOURCE / f"{s}.jsonl") for s in splits}
        expected = {"dev": 99, "cache": 220, "eval": 340}
        if any(len(rows) != expected[s] for s, rows in groups.items()):
            raise ValueError("Unexpected split size")
        rows = [r for s in splits for r in groups[s]]
        result = generate_remote.with_options(timeout=timeout).remote(
            [prompt(r) for r in rows], train_answers(), adapters, selection["max_new_tokens"] if selection else None
        )
        call["remote_wall_seconds"] = result["wall_seconds"]
        if not result["ok"]:
            call["status"] = "failed"
            call["error"] = result["error"]
            print(f"Generation failed: {result['error']}")
            raise SystemExit(1)
        for name, generated in result["results"].items():
            texts = generated.pop("texts")
            if len(texts) != len(rows):
                raise ValueError("Incomplete generation")
            offset = 0
            for s in splits:
                n = len(groups[s])
                save_metrics(s, groups[s], name, adapters[name], texts[offset : offset + n], generated, result)
                offset += n
        if split == "dev":
            select_dev(result["max_new_tokens"])
            print(f"Selected {json.loads(SELECTION.read_text(encoding='utf-8'))['checkpoint']} on dev")
        call["status"] = "completed"
    finally:
        train.finish(ledger, call, start)
