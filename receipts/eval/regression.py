"""Small public regression suite: deterministic MMLU and GSM8K samples."""

# ruff: noqa: PLC0415
import math
import random
import re


def make_suite(seed=20261204):
    from datasets import load_dataset

    rng = random.Random(seed)
    mmlu = load_dataset(
        "cais/mmlu", "all", split="test", token=False, revision="c30699e8356da336a370243923dbaf21066bb9fe"
    )
    gsm = load_dataset(
        "openai/gsm8k", "main", split="test", token=False, revision="740312add88f781978c0658806c59bc2815b9866"
    )
    suite = {}
    suite["mmlu"] = [
        (
            {
                "role": "user",
                "content": r["question"]
                + "\n"
                + "\n".join(f"{c}. {x}" for c, x in zip("ABCD", r["choices"], strict=True))
                + "\nAnswer with only the letter A, B, C, or D.",
            },
            "ABCD"[r["answer"]],
        )
        for r in (mmlu[i] for i in rng.sample(range(len(mmlu)), 200))
    ]
    suite["gsm8k"] = [
        (
            {
                "role": "user",
                "content": r["question"] + "\nSolve the problem and end with #### followed by the numeric answer.",
            },
            number(r["answer"]),
        )
        for r in (gsm[i] for i in rng.sample(range(len(gsm)), 100))
    ]
    return suite


def number(text):
    m = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    return float(m[-1].replace(",", "")) if m else None


def correct(kind, text, answer):
    if kind == "mmlu":
        match = re.fullmatch(r"\s*([ABCD])\.?\s*", text)
        return bool(match and match[1] == answer)
    return number(text) == answer and answer is not None


def score_suite(tokenizer, model, suite, seed):
    from receipts.eval.run_eval import generate

    result = {}
    for kind, items in suite.items():
        texts, timing = generate(
            tokenizer, model, [[msg] for msg, _ in items], seed, budget=8 if kind == "mmlu" else 512
        )
        result[kind] = {
            "correct": [int(correct(kind, t, a)) for t, (_, a) in zip(texts, items, strict=True)],
            "generation": timing,
        }
    return result


def compare(base, adapted):
    report = {}
    for kind, entry in base.items():
        a, b = entry["correct"], adapted[kind]["correct"]
        n = len(a)
        d = [y - x for x, y in zip(a, b, strict=True)]
        mean = sum(d) / n
        se = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1) / n) if n > 1 else 0.0
        report[kind] = {
            "n": n,
            "base": sum(a) / n,
            "adapter": sum(b) / n,
            "delta": mean,
            "paired_normal_95_ci": [max(-1, mean - 1.96 * se), min(1, mean + 1.96 * se)],
        }
    return report


def main():
    """Run identical paired settings on the base or public/local adapter."""
    import argparse
    import json
    from pathlib import Path

    from peft import PeftModel

    from receipts.eval.run_eval import MODEL, load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    suite = make_suite()
    tokenizer, model = load_model(args.model)
    base = score_suite(tokenizer, model, suite, args.seed)
    adapted = score_suite(
        tokenizer, PeftModel.from_pretrained(model, args.adapter, token=False).eval(), suite, args.seed
    )
    result = {"base": base, "adapter": adapted, "comparison": compare(base, adapted)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "regression.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["comparison"]))  # noqa: T201


if __name__ == "__main__":
    main()
