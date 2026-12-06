"""T13 rollouts: K sampled completions per TRAIN prompt from the initial adapter, scored with the T4 exact reward."""

# ruff: noqa: T201
import json
from dataclasses import asdict

import torch

from receipts.eval.run_eval import MAX_NEW_TOKENS, MODEL, load_model
from receipts.grpo.reward import score_row

# Prompt window of the GRPO config (4096 - 707); longer prompts cannot be trained on and are skipped.
MAX_PROMPT = 3389


def sample(rows, adapter, out_path, commit, *, k, temperature, top_p, top_k, batch, seed):
    """Append one scored group per prompt index to out_path (resumable); return run statistics."""
    done = set()
    if out_path.exists():
        done = {json.loads(line)["index"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}
    tokenizer, model = load_model(MODEL, adapter, local_files_only=True)
    prompts = [
        tokenizer.apply_chat_template(row["messages"][:-1], tokenize=True, add_generation_prompt=True) for row in rows
    ]
    prompts = [p["input_ids"] if hasattr(p, "keys") else p for p in prompts]
    too_long = [rows[i]["id"] for i, p in enumerate(prompts) if len(p) > MAX_PROMPT]
    todo = [
        i
        for i in sorted(range(len(rows)), key=lambda i: len(prompts[i]))
        if i not in done and len(prompts[i]) <= MAX_PROMPT
    ]
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else eos or []
    per = max(1, batch // k)
    torch.manual_seed(seed + len(done))
    with torch.inference_mode():
        for start in range(0, len(todo), per):
            indices = todo[start : start + per]
            inputs = tokenizer.pad(
                [{"input_ids": prompts[i]} for i in indices for _ in range(k)],
                padding=True,
                return_attention_mask=True,
                return_tensors="pt",
            ).to("cuda")
            output = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
            )
            texts = []
            for ids in output[:, inputs.input_ids.shape[1] :].tolist():
                end = next((j + 1 for j, token in enumerate(ids) if token in eos_ids), len(ids))
                texts.append(tokenizer.decode(ids[:end], skip_special_tokens=True))
            with out_path.open("a", encoding="utf-8") as f:
                for n, i in enumerate(indices):
                    completions = texts[n * k : (n + 1) * k]
                    parts = [asdict(score_row(text, rows[i])) for text in completions]
                    f.write(
                        json.dumps(
                            {
                                "index": i,
                                "id": rows[i]["id"],
                                "repeat": rows[i]["repeat"],
                                "contra": rows[i]["contra"],
                                "prompt": rows[i]["messages"][:-1],
                                "completions": [[{"role": "assistant", "content": text}] for text in completions],
                                "rewards": [part["total"] for part in parts],
                                "parts": parts,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            commit()
            print(f"sampled {len(done) + start + len(indices)}/{len(rows) - len(too_long)}", flush=True)
    return {"prompts": len(rows), "too_long": too_long, "resumed_from": len(done), "sampled_now": len(todo)}
