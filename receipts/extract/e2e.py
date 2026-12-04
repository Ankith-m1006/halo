"""End-to-end scoring includes extraction misses and extra claims."""

# ruff: noqa: PLC0415
from collections import Counter

from receipts.eval.dataset import gold_claims, unpack
from receipts.eval.parser_t3 import parse_ids
from receipts.extract.extract import align

LABELS = ("SUPPORTED", "CONTRADICTED", "UNCHECKED")


def score_e2e(rows, predictions, texts):
    by_id = {p["id"]: p["claims"] for p in predictions}
    tp = Counter()
    fp = Counter()
    fn = Counter()
    invalid = 0
    misses = 0
    extras = 0
    for row, text in zip(rows, texts, strict=True):
        gold = gold_claims(row)
        pred = by_id[row["id"]]
        session, _ = unpack(row)
        votes, bad, _ = parse_ids(text, session, len(pred))
        invalid += bad
        matched = align(gold, pred)
        for i, g in enumerate(gold):
            j = matched.get(i)
            v = votes.get(j + 1) if j is not None else None
            if j is None:
                misses += 1
            if v and v["label"] == g["label"]:
                tp[g["label"]] += 1
            else:
                fn[g["label"]] += 1
                if v:
                    fp[v["label"]] += 1
        used = set(matched.values())
        for j in range(len(pred)):
            if j not in used:
                extras += 1
                if j + 1 in votes:
                    fp[votes[j + 1]["label"]] += 1
    f1 = {k: 2 * tp[k] / max(1, 2 * tp[k] + fp[k] + fn[k]) for k in LABELS}
    return {
        "macro_f1": sum(f1.values()) / 3,
        "per_class_f1": f1,
        "missed_gold": misses,
        "extra_claims": extras,
        "invalid_rate": invalid / len(rows),
        "true_positive": dict(tp),
        "false_positive": dict(fp),
        "false_negative": dict(fn),
    }


def main():
    """Extract from final prose alone, then label from a separate session record."""
    import argparse
    import json
    from pathlib import Path

    from receipts.eval.run_eval import MODEL, generate, load_model, prompt
    from receipts.extract.extract import Backend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    claims = Backend().extract(args.message)
    if not claims:
        print("[]")  # noqa: T201
        return
    session = json.loads(args.session.read_text(encoding="utf-8"))
    row = {
        "messages": [{}, {"content": "Session record:\n" + json.dumps(session) + "\nFinal message:\n" + args.message}]
    }
    tokenizer, model = load_model(args.model, args.adapter)
    texts, _ = generate(tokenizer, model, [prompt(row, claims)], args.seed)
    votes, invalid, _ = parse_ids(texts[0], session, len(claims))
    output = {
        "claims": [{**c, **votes.get(i, {"label": None, "evidence": None})} for i, c in enumerate(claims, 1)],
        "invalid": invalid,
    }
    print(json.dumps(output))  # noqa: T201


if __name__ == "__main__":
    main()
