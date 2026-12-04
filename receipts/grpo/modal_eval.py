"""Reuse T3 greedy inference and scorer, with dev-only T4 selection."""

# ruff: noqa: T201
import json
import time
from pathlib import Path

import modal

from receipts.eval import modal_eval_t3 as t3
from receipts.eval.claims import HARD
from receipts.eval.dataset import unpack
from receipts.eval.parser import parse_json
from receipts.grpo import modal_grpo as train

t2 = t3.t2_eval
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SELECTION = RESULTS / "selected.json"
LOCK = RESULTS / "seen-holdouts-attempted.json"
ADAPTERS = {
    "c-e2": "/receipts-ckpt/gemma4-t3-c/checkpoint-4142",
    "grpo-mid": "/receipts-ckpt/gemma4-t4-grpo/checkpoint-60",
    "grpo-end": "/receipts-ckpt/gemma4-t4-grpo/checkpoint-120",
}
app = modal.App("receipts-t4-eval")
image = t3.image
if modal.is_local():
    for rel in (
        "receipts/eval/modal_eval_t3.py",
        "receipts/eval/dataset.py",
        "receipts/eval/parser.py",
        "receipts/eval/claims.py",
        "receipts/grpo/modal_grpo.py",
        "receipts/train/modal_app.py",
    ):
        image = image.add_local_file(t2.ROOT / rel, f"/receipts-repo/{rel}")
    image = image.add_local_dir(t2.ROOT / "halo", "/receipts-repo/halo", ignore=["**/__pycache__/**"])


def evidence_in_record(rows, texts):
    """Fraction of emitted non-null evidence fields that are real event substrings."""
    count = real = hard_count = hard_real = 0
    for row, text in zip(rows, texts, strict=True):
        session, _ = unpack(row)
        corpus = [event.get(key, "") or "" for event in session["events"] for key in ("output", "diff", "command")]
        try:
            items = parse_json(text)
        except (ValueError, TypeError):
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict) or item.get("evidence") is None:
                continue
            count += 1
            quote = item["evidence"]
            is_real = int(isinstance(quote, str) and bool(quote) and any(quote in field for field in corpus))
            real += is_real
            ident = item.get("id")
            if type(ident) is int and 1 <= ident <= len(row["claim_types"]) and row["claim_types"][ident - 1] in HARD:
                hard_count += 1
                hard_real += is_real
    return {
        "in_record": real,
        "quoted": count,
        "rate": real / count if count else None,
        "hard": {"in_record": hard_real, "quoted": hard_count, "rate": hard_real / hard_count if hard_count else None},
    }


@app.function(image=image, gpu="B200", volumes=t2.VOLUMES, timeout=900, cpu=8, memory=98304, retries=0)
def generate(messages, answers, adapters):
    from transformers import AutoTokenizer  # noqa: PLC0415

    start = time.monotonic()
    t2.MODEL = "/hf-cache/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    t2.ADAPTERS = adapters
    t2.HF_BATCH = t3.BATCH
    t2.verify_adapters(list(adapters))
    tokenizer = AutoTokenizer.from_pretrained(t2.MODEL, local_files_only=True)
    prompts, longest, budget = t2.render_prompts(tokenizer, messages, answers, 707)
    outputs = t2.run_hf(tokenizer, prompts, list(adapters), budget)
    for generated in outputs.values():
        generated["texts"] = [t2.TOKEN_PATTERN.sub("[REDACTED]", item) for item in generated["texts"]]
    return {
        "results": outputs,
        "max_train_gold_tokens": longest,
        "max_new_tokens": budget,
        "wall_seconds": time.monotonic() - start,
    }


def archived(split, rows):
    directory = t3.RESULTS / split / "c-e2"
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    raw = json.loads((directory / "raw.json").read_text(encoding="utf-8"))
    if [r["id"] for r in raw] != [r["id"] for r in rows]:
        raise ValueError("Archived baseline rows differ")
    metrics["evidence_in_record"] = evidence_in_record(rows, [r["text"] for r in raw])
    t2.dump_json(RESULTS / split / "c-e2" / "metrics.json", metrics)
    return metrics


@app.local_entrypoint()
def main(split: str = "dev", timeout: int = 900):
    if split == "dev":
        if LOCK.exists() or SELECTION.exists():
            raise ValueError("Dev selection already locked")
        adapters = {name: path for name, path in ADAPTERS.items() if name != "c-e2"}
    elif split in ("cache", "eval"):
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if selection["checkpoint"] == "c-e2":
            raise ValueError("C-e2 won dev; do not rescore")
        lock = (
            json.loads(LOCK.read_text(encoding="utf-8"))
            if LOCK.exists()
            else {"attempted": [], "selection": selection}
        )
        if (
            split in lock["attempted"]
            or lock["selection"] != selection
            or (split == "eval" and "cache" not in lock["attempted"])
        ):
            raise ValueError("Seen holdout already attempted, selection changed, or cache not yet scored")
        adapters = {selection["checkpoint"]: selection["adapter"]}
    else:
        raise ValueError("Unknown split")
    ledger, call = train.reserve(f"score-{split}", timeout, action="score", checkpoints=list(adapters))
    start = time.monotonic()
    try:
        if split != "dev":
            lock["attempted"].append(split)
            t2.dump_json(LOCK, lock)
        rows = t2.read_rows(t3.SOURCE / f"{split}.jsonl")
        if len(rows) != {"dev": 99, "cache": 220, "eval": 340}[split]:
            raise ValueError("Unexpected split size")
        baseline = archived(split, rows)
        result = generate.with_options(timeout=timeout).remote(
            [t3.prompt(row) for row in rows], t3.train_answers(), adapters
        )
        call["remote_wall_seconds"] = result["wall_seconds"]
        t3.RESULTS = RESULTS
        scores = {"c-e2": baseline["full"]["macro_f1"]}
        for name, generated in result["results"].items():
            texts = generated.pop("texts")
            metrics = t3.save_metrics(split, rows, name, adapters[name], texts, generated, result)
            metrics["evidence_in_record"] = evidence_in_record(rows, texts)
            t2.dump_json(RESULTS / split / name / "metrics.json", metrics)
            scores[name] = metrics["full"]["macro_f1"]
        if split == "dev":
            winner = max(scores, key=lambda name: (scores[name], name == "c-e2"))
            t2.dump_json(SELECTION, {"checkpoint": winner, "adapter": ADAPTERS[winner], "dev_scores": scores})
            print(f"Dev-selected {winner}")
        call["status"] = "completed"
    finally:
        train.finish(ledger, call, start)
