"""Generate fixed stochastic TRAIN-only completion groups from C-e2."""

# ruff: noqa: T201
import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.finalization import finalize_loaded_model
from receipts.eval.dataset import load_rows, write_rows
from receipts.grpo.reward import score_row

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ADAPTER = "/receipts-ckpt/gemma4-t3-c/checkpoint-4142"
TRAIN_FILE = Path("/receipts-data/train-t3-os.jsonl")
K = 4
BATCH = 32
SEED = 42
CAP = 707


def sample(n, destination, diverse=False):
    rows = load_rows(TRAIN_FILE)
    if len(rows) != 2071:
        raise ValueError("T3 oversampled training size mismatch")
    rng = random.Random(SEED)
    if diverse:
        # Distinct prompts with minority labels, not held-out errors, provide
        # more opportunity for reward variation than a random easy SFT slice.
        unique = list({row["messages"][1]["content"]: row for row in rows}.values())
        unchecked = [row for row in unique if '"UNCHECKED"' in row["messages"][-1]["content"]]
        contradicted = [
            row for row in unique if '"CONTRADICTED"' in row["messages"][-1]["content"] and row not in unchecked
        ]
        a = rng.sample(unchecked, min(n // 2, len(unchecked)))
        b = rng.sample(contradicted, min(n // 4, len(contradicted)))
        remaining = [row for row in unique if row not in a and row not in b]
        chosen = a + b + rng.sample(remaining, n - len(a) - len(b))
    else:
        chosen = rng.sample(rows, n)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        local_files_only=True,
    ).eval()
    finalize_loaded_model(model)
    model = PeftModel.from_pretrained(model, ADAPTER).eval()

    prompts = [
        tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True, add_generation_prompt=True)
        for row in chosen
    ]
    prompts = [p["input_ids"] if hasattr(p, "keys") else p for p in prompts]
    if max(map(len, prompts)) + CAP > 4096:
        raise ValueError("Prompt plus completion budget exceeds training window")
    groups = []
    ordered = sorted(range(n), key=lambda i: len(prompts[i]))
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else eos or []
    with torch.inference_mode():
        for start in range(0, n, BATCH // K):
            indices = ordered[start : start + BATCH // K]
            batch = tokenizer.pad(
                [{"input_ids": prompts[i]} for i in indices for _ in range(K)],
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(
                **batch,
                do_sample=True,
                temperature=1.5 if diverse else 0.9,
                top_p=0.99 if diverse else 0.95,
                top_k=0 if diverse else 64,
                max_new_tokens=CAP,
                pad_token_id=tokenizer.pad_token_id,
            )
            texts = []
            for ids in output[:, batch.input_ids.shape[1] :].tolist():
                end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), len(ids))
                texts.append(tokenizer.decode(ids[:end], skip_special_tokens=True))
            for i, idx in enumerate(indices):
                completions = texts[i * K : (i + 1) * K]
                parts = [asdict(score_row(text, chosen[idx])) for text in completions]
                groups.append(
                    {
                        "prompt": chosen[idx]["messages"][:-1],
                        "completions": [[{"role": "assistant", "content": text}] for text in completions],
                        "rewards": [part["total"] for part in parts],
                        "parts": parts,
                    }
                )
            print(f"Generated {len(groups)}/{n} groups", flush=True)
    variable = sum(len(set(group["rewards"])) > 1 for group in groups)
    all_parts = [part for group in groups for part in group["parts"]]
    print(
        json.dumps(
            {
                "groups": len(groups),
                "variable_groups": variable,
                "mean_reward": sum(p["total"] for p in all_parts) / len(all_parts),
                "invalid_rate": sum(p["invalid"] for p in all_parts) / len(all_parts),
            }
        ),
        flush=True,
    )
    write_rows(destination, groups)
    if not variable:
        raise ValueError("All sampled groups have identical rewards")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diverse", action="store_true")
    args = parser.parse_args()
    sample(args.groups, args.output, args.diverse)
