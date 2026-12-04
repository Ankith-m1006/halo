"""Generate greedy RECEIPTS predictions on one B200 and select on dev only."""
# ruff: noqa: T201

import json
import os
import re
import shutil
import subprocess
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if modal.is_local() else Path("/receipts-repo")
SOURCE = ROOT.parent / "receipts-work" / "out" / "r3"
RESULTS = HERE / "results"
SELECTION = RESULTS / "selected.json"
EVAL_LOCK = RESULTS / "eval-attempted.json"
SPEND_PATH = ROOT / "receipts/train/spend.json"
TRAIN_DATA = ROOT / "receipts/train/data/train.jsonl"
MODEL = "google/gemma-4-26B-A4B-it"
ADAPTERS = {
    "base": None,
    "a-epoch1": "/receipts-ckpt/gemma4-real-balanced/checkpoint-436",
    "a-epoch2": "/receipts-ckpt/gemma4-real-balanced/checkpoint-872",
    "b-epoch1": "/receipts-ckpt/gemma4-real-full/checkpoint-1000",
    "b-epoch2": "/receipts-ckpt/gemma4-real-full/checkpoint-2000",
}
GPU_PRICE = 6.25
CAP = 15.0
BACKEND = os.environ.get("RECEIPTS_EVAL_BACKEND", "vllm")
TOKEN_PATTERN = re.compile(r"(?:hf_|ak-|as-)[A-Za-z0-9_-]{20,}")
MARGIN = 128
MAX_MODEL_LEN = 8192
HF_BATCH = 8

if BACKEND not in ("vllm", "hf"):
    raise ValueError("RECEIPTS_EVAL_BACKEND must be vllm or hf")

# The pinned release tag is defined by Dockerfile.vllm ARG VLLM_VERSION and Makefile.
# Use one image per invocation so failure to import vLLM doesn't block HF fallback.
image_tag = "vllm-0.32.0" if BACKEND == "vllm" else "blackwell-1.3.0"
image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{image_tag}")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/hf-cache",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "RECEIPTS_EVAL_BACKEND": BACKEND,
        }
    )
)
app = modal.App("receipts-t2-eval")
cache = modal.Volume.from_name("hf-cache", create_if_missing=False)
checkpoints = modal.Volume.from_name("receipts-ckpt", create_if_missing=False)
# No train data volume is mounted. The RPC carries only prompt turns and a
# train-only list for calculating max generation length, never held-out labels.
VOLUMES = {"/hf-cache": cache, "/receipts-ckpt": checkpoints}


def dump_json(path, data):
    encoded = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if TOKEN_PATTERN.search(encoded):
        raise ValueError("Credential-like content detected; no value disclosed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(encoded, encoding="utf-8")


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if TOKEN_PATTERN.search(line):
                raise ValueError("Credential-like content detected; no value disclosed")
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("Empty split")
    return rows


def read_split(split, source_dir, selected=None):
    """Dev may be read freely; holdout requires a locked dev-selected adapter."""
    if split == "eval":
        if not selected or selected.get("checkpoint") not in ADAPTERS or selected["checkpoint"] == "base":
            raise ValueError("Holdout requires a trained checkpoint selected on dev")
    elif split != "dev":
        raise ValueError("Only dev and eval are allowed")
    return read_rows(source_dir / f"{split}.jsonl")


def train_answers():
    return [row["messages"][-1]["content"] for row in read_rows(TRAIN_DATA)]


def render_prompts(tokenizer, messages, answers, fixed_budget):
    """Use the Hub template and derive a token cap from training answers only."""
    longest = max(len(tokenizer.encode(answer, add_special_tokens=False)) for answer in answers)
    budget = longest + MARGIN
    if fixed_budget is not None and fixed_budget != budget:
        raise ValueError("Train-only generation budget differs from dev")
    prompts = [tokenizer.apply_chat_template(turns, tokenize=True, add_generation_prompt=True) for turns in messages]
    prompts = [p["input_ids"] if hasattr(p, "keys") else p for p in prompts]
    if max(map(len, prompts)) + budget > MAX_MODEL_LEN:
        raise ValueError("Prompt plus fixed budget exceeds model context")
    return prompts, longest, budget


def verify_adapters(names):
    for name in names:
        path = ADAPTERS[name]
        if path is not None and not all(
            (Path(path) / file).is_file()
            for file in (
                "adapter_config.json",
                "adapter_model.safetensors",
            )
        ):
            raise ValueError("Requested adapter is absent or incomplete")


def run_vllm(prompts, names, budget):
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    model = LLM(
        model=MODEL,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=64,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.85,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 0, "audio": 0},
        moe_backend="triton",
    )
    params = SamplingParams(temperature=0.0, max_tokens=budget)
    inputs = [{"prompt_token_ids": ids} for ids in prompts]
    results = {}
    for index, name in enumerate(names, 1):
        start = time.monotonic()
        request = LoRARequest(name, index, ADAPTERS[name]) if ADAPTERS[name] else None
        outputs = model.generate(inputs, params, lora_request=request, use_tqdm=False)
        results[name] = {
            "texts": [item.outputs[0].text for item in outputs],
            "generated_tokens": sum(len(item.outputs[0].token_ids) for item in outputs),
            "length_stops": sum(item.outputs[0].finish_reason == "length" for item in outputs),
            "seconds": time.monotonic() - start,
        }
        print(f"{name}: {len(outputs)} predictions")
    return results


def run_hf(tokenizer, prompts, names, budget):
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    finalize_loaded_model(model)
    adapters = [name for name in names if ADAPTERS[name]]
    if adapters:
        first = adapters[0]
        model = PeftModel.from_pretrained(model, ADAPTERS[first], adapter_name=first).eval()
        for name in adapters[1:]:
            model.load_adapter(ADAPTERS[name], adapter_name=name, is_trainable=False)
    tokenizer.padding_side = "left"
    results = {}
    for name in names:
        start = time.monotonic()
        texts = [None] * len(prompts)
        generated_tokens = 0
        length_stops = 0
        ordered = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        if ADAPTERS[name]:
            model.set_adapter(name)
        context = model.disable_adapter() if adapters and name == "base" else nullcontext()
        eos = model.generation_config.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else eos or []
        with torch.inference_mode(), context:
            for start_index in range(0, len(ordered), HF_BATCH):
                indices = ordered[start_index : start_index + HF_BATCH]
                batch = tokenizer.pad(
                    [{"input_ids": prompts[i]} for i in indices],
                    padding=True,
                    return_attention_mask=True,
                    return_tensors="pt",
                ).to("cuda")
                output = model.generate(
                    **batch,
                    do_sample=False,
                    max_new_tokens=budget,
                    pad_token_id=tokenizer.pad_token_id,
                )
                for idx, ids in zip(indices, output[:, batch.input_ids.shape[1] :].tolist(), strict=True):
                    # The generated batch includes right-padding after finished sequences.
                    end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), len(ids))
                    generated_tokens += end
                    length_stops += int(end == budget and ids[end - 1] not in eos_ids)
                    texts[idx] = tokenizer.decode(ids[:end], skip_special_tokens=True)
        results[name] = {
            "texts": texts,
            "generated_tokens": generated_tokens,
            "length_stops": length_stops,
            "seconds": time.monotonic() - start,
        }
        print(f"{name}: {len(texts)} predictions")
    return results


@app.function(image=image, gpu="B200", volumes=VOLUMES, timeout=3600, cpu=8, memory=98304, retries=0)
def generate_remote(messages: list, answers: list, names: list, fixed_budget: int | None):
    """Generate predictions; no gold evaluation answers reach the GPU."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    start = time.monotonic()
    try:
        verify_adapters(names)
        print(f"HF free disk: {shutil.disk_usage('/hf-cache').free / 2**30:.1f} GiB")
        print(
            next(line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))
        )
        print(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], text=True
            )
        )
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        prompts, longest, budget = render_prompts(tokenizer, messages, answers, fixed_budget)
        outputs = run_vllm(prompts, names, budget) if BACKEND == "vllm" else run_hf(tokenizer, prompts, names, budget)
        # Defense in depth: never return credential-like generated text to storage.
        for item in outputs.values():
            item["texts"] = [TOKEN_PATTERN.sub("[REDACTED]", value) for value in item["texts"]]
        return {
            "ok": True,
            "backend": BACKEND,
            "max_train_gold_tokens": longest,
            "max_new_tokens": budget,
            "results": outputs,
            "wall_seconds": time.monotonic() - start,
        }
    except Exception as exc:
        # Third-party exceptions can contain source content and credentials.
        traceback_text = TOKEN_PATTERN.sub("[REDACTED]", traceback.format_exc())
        print(traceback_text)
        return {"ok": False, "error": type(exc).__name__, "wall_seconds": time.monotonic() - start}


def reserve(split, names, timeout):
    ledger = json.loads(SPEND_PATH.read_text(encoding="utf-8"))
    ledger["cap_t2_usd"] = CAP
    spent = sum(
        call.get("estimated_usd", call["reserved_usd"]) for call in ledger["calls"] if call.get("task") == "T2"
    )
    reserved = timeout * GPU_PRICE / 3600
    if spent + reserved > CAP:
        raise ValueError("GPU timeout reservation would exceed T2 cap")
    call = {
        "task": "T2",
        "model": "gemma",
        "action": "score",
        "split": split,
        "checkpoints": names,
        "gpu_type": "B200",
        "gpus": 1,
        "backend": BACKEND,
        "timeout_seconds": timeout,
        "started_at_unix": time.time(),
        "reserved_usd": reserved,
        "status": "running",
    }
    ledger["calls"].append(call)
    dump_json(SPEND_PATH, ledger)
    return ledger, call


def save_examples(rows, predictions, path):
    counts = {"CONTRADICTED": 2, "UNCHECKED": 2, "SUPPORTED": 1}
    examples = []
    for row, pred in zip(rows, predictions, strict=True):
        gold = json.loads(row["messages"][-1]["content"])
        lookup = {c["claim"]: c for c in pred["claims"]}
        for g in gold:
            label = g["label"]
            if counts[label] <= 0:
                continue
            p = lookup[g["claim"]]
            examples.append(
                {
                    "id": row["id"],
                    "claim": g["claim"],
                    "gold": label,
                    "predicted": p["label"],
                    "gold_evidence_text": g.get("evidence"),
                    "predicted_evidence_text": p.get("evidence"),
                }
            )
            counts[label] -= 1
        if not any(counts.values()):
            break
    dump_json(path, examples)


@app.local_entrypoint()
def main(split: str = "dev", timeout: int = 1800, include_first: bool = False):
    """Run dev selection or the one-shot selected-checkpoint holdout."""
    from receipts.eval.harness import parse_predictions, prompt_messages, score, write_rows  # noqa: PLC0415

    if not 1 <= timeout <= 3600:
        raise ValueError("Timeout must be in 1..3600 seconds")
    if EVAL_LOCK.exists():
        raise ValueError("Holdout has already been opened; no further scoring is allowed")
    selection = None
    if split == "dev":
        names = ["base", "a-epoch2", "b-epoch2"]
        if include_first:
            names.extend(("a-epoch1", "b-epoch1"))
    elif split == "eval":
        if not SELECTION.is_file():
            raise ValueError("Dev selection required before opening holdout")
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if selection["backend"] != BACKEND:
            raise ValueError("Holdout must use the dev-selected backend")
        names = [selection["checkpoint"]]
    else:
        raise ValueError("Choose dev or eval")
    # Reserve before opening holdout. This prevents the read if the budget is exhausted.
    ledger, call = reserve(split, names, timeout)
    start = time.monotonic()
    try:
        if split == "eval":
            dump_json(EVAL_LOCK, {"checkpoint": names[0], "started_at_unix": time.time(), "backend": BACKEND})
        rows = read_split(split, SOURCE, selection)
        if split == "dev" and len(rows) != 99:
            raise ValueError("Expected the frozen 99-row development split")
        if split == "eval" and (len(rows) != 340 or sum(len(row["claim_types"]) for row in rows) != 1664):
            raise ValueError("Expected the frozen 340-row, 1,664-claim holdout split")
        messages = [prompt_messages(row) for row in rows]
        result = generate_remote.with_options(timeout=timeout).remote(
            messages, train_answers(), names, selection["max_new_tokens"] if selection else None
        )
        call["remote_wall_seconds"] = result["wall_seconds"]
        if not result["ok"]:
            call["status"] = "failed"
            call["error"] = result["error"]
            raise SystemExit(1)
        if set(result["results"]) != set(names):
            raise ValueError("Inference did not return every requested checkpoint")
        scores = {}
        for name, generated in result["results"].items():
            texts = generated.pop("texts")
            if len(texts) != len(rows):
                raise ValueError("Incomplete prediction count")
            predictions, invalid_count = parse_predictions(rows, texts)
            metrics = score(rows, predictions)
            if split == "eval":
                # R3's Gemma and frontier baselines used this exact fixed sample,
                # not the full 340-row split. Score existing predictions only.
                ids = {r["id"] for r in read_rows(SOURCE / "matched-sample.jsonl")}
                matched = [(r, p) for r, p in zip(rows, predictions, strict=True) if r["id"] in ids]
                if len(ids) != 210 or len(matched) != 210:
                    raise ValueError("Expected the exact 210-row R3 matched sample")
                matched_rows, matched_predictions = zip(*matched, strict=True)
                metrics["matched_r3"] = score(matched_rows, matched_predictions)
            metrics.update(
                {
                    "rows": len(rows),
                    "invalid_count": invalid_count,
                    "invalid_rate": invalid_count / len(rows),
                    "backend": BACKEND,
                    "checkpoint": ADAPTERS[name],
                    "max_train_gold_tokens": result["max_train_gold_tokens"],
                    "max_new_tokens": result["max_new_tokens"],
                    "generation": generated,
                }
            )
            directory = RESULTS / split / name
            directory.mkdir(parents=True, exist_ok=True)
            dump_json(
                directory / "raw.json",
                [{"id": row["id"], "text": text} for row, text in zip(rows, texts, strict=True)],
            )
            write_rows(directory / "preds.jsonl", predictions)
            dump_json(directory / "metrics.json", metrics)
            if split == "eval":
                save_examples(rows, predictions, directory / "examples.json")
            scores[name] = metrics["full"]["macro_f1"]
            print(f"{split} {name}: macro-F1={scores[name]:.6f} invalid={invalid_count}/{len(rows)}")
        if split == "dev":
            winner = max((name for name in names if name != "base"), key=lambda name: scores[name])
            dump_json(
                SELECTION,
                {
                    "checkpoint": winner,
                    "adapter": ADAPTERS[winner],
                    "backend": BACKEND,
                    "dev_macro_f1": scores[winner],
                    "dev_scores": scores,
                    "max_new_tokens": result["max_new_tokens"],
                },
            )
            print(f"Selected on dev: {winner}")
        call["status"] = "completed"
    finally:
        wall = time.monotonic() - start
        call["elapsed_wall_seconds"] = wall
        call["estimated_usd"] = GPU_PRICE * wall / 3600
        if call["status"] == "running":
            call["status"] = "failed_or_interrupted"
        dump_json(SPEND_PATH, ledger)
