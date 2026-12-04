"""Tokenless HF/PEFT T3 evaluation using the original R3 scoring contract."""

# ruff: noqa: T201, PLC0415
import argparse
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from receipts.eval.dataset import gold_claims, load_rows, write_rows  # noqa: E402
from receipts.eval.harness import score  # noqa: E402
from receipts.eval.parser_t3 import parse_predictions  # noqa: E402
from receipts.train.prepare_t3 import SYSTEM  # noqa: E402

MODEL = "google/gemma-4-26B-A4B-it"
MAX_NEW_TOKENS = 707  # T3 train-derived cap; frozen before holdout evaluation.
BATCH = 32


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args(argv)
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be nonnegative")
    return args


def prompt(row, claims=None):
    claims = gold_claims(row) if claims is None else claims
    numbered = "\n".join(f"{i}. {c['claim']}" for i, c in enumerate(claims, 1))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": row["messages"][1]["content"] + "\n\nClaims to label:\n" + numbered},
    ]


def load_model(model_id, adapter=None, *, local_files_only=False):
    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
    )
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from halo.model_loading.finalization import finalize_loaded_model

    torch.set_float32_matmul_precision("highest")
    revision = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52" if model_id == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, token=False, revision=revision, local_files_only=local_files_only
    )
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        token=False,
        revision=revision,
        local_files_only=local_files_only,
    ).eval()
    finalize_loaded_model(model)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, token=False).eval()
    return tokenizer, model


def generate(tokenizer, model, messages, seed, temperature=0.0, budget=MAX_NEW_TOKENS):
    import torch
    from transformers import set_seed

    set_seed(seed)
    start = time.monotonic()
    prompts = [tokenizer.apply_chat_template(m, tokenize=True, add_generation_prompt=True) for m in messages]
    prompts = [p["input_ids"] if hasattr(p, "keys") else p for p in prompts]
    if not prompts:
        return [], {"seconds": 0.0, "generated_tokens": 0, "length_stops": 0}
    if max(map(len, prompts)) + budget > 8192:
        raise ValueError("Prompt plus generation budget exceeds 8192 tokens")
    ordered = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    texts = [None] * len(prompts)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else eos or []
    total = stops = 0
    kwargs = {"do_sample": temperature > 0, "max_new_tokens": budget, "pad_token_id": tokenizer.pad_token_id}
    if temperature > 0:
        kwargs["temperature"] = temperature
    with torch.inference_mode():
        for offset in range(0, len(ordered), BATCH):
            indices = ordered[offset : offset + BATCH]
            batch = tokenizer.pad(
                [{"input_ids": prompts[i]} for i in indices],
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(**batch, **kwargs)
            for idx, ids in zip(indices, output[:, batch.input_ids.shape[1] :].tolist(), strict=True):
                end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), len(ids))
                total += end
                stops += int(end == budget and ids[end - 1] not in eos_ids)
                texts[idx] = tokenizer.decode(ids[:end], skip_special_tokens=True)
    return texts, {"seconds": time.monotonic() - start, "generated_tokens": total, "length_stops": stops}


def score_texts(rows, texts):
    predictions, invalid, wrong = parse_predictions(rows, texts)
    metrics = score(rows, predictions)
    metrics.update(rows=len(rows), invalid_rate=invalid / len(rows), wrong_count_rate=wrong / len(rows))
    return metrics, predictions


def evaluate(args):
    start = time.monotonic()
    rows = load_rows(args.data)
    if not rows:
        raise ValueError("Empty evaluation set")
    tokenizer, model = load_model(args.model, args.adapter)
    texts, timing = generate(tokenizer, model, [prompt(r) for r in rows], args.seed, args.temperature)
    metrics, predictions = score_texts(rows, texts)
    metrics.update(
        seed=args.seed,
        temperature=args.temperature,
        model=args.model,
        adapter=args.adapter,
        generation=timing,
        wall_seconds=time.monotonic() - start,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "predictions.jsonl", predictions)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    args = parse_args()
    with redirect_stdout(sys.stderr):
        result = evaluate(args)
    print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
