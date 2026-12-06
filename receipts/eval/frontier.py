"""Frontier comparison: the same prompt, parser and scorer as run_eval, sent to large API models via OpenRouter.

Zero-shot, temperature 0, reasoning off where the API allows it, one call per PR.
Spend is read from OpenRouter's own usage field and capped; texts are cached so a rerun never pays twice.
"""

# ruff: noqa: T201
import argparse
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import dotenv_values

from receipts.eval.dataset import load_rows
from receipts.eval.run_eval import prompt, score_texts

ROOT = Path(__file__).resolve().parents[2]
KEYS = ROOT.parent / "receipts-work/.env"
OUT = ROOT / "receipts/eval/results-frontier"
LEDGER = OUT / "spend.json"
CAP_USD = 14.5
MAX_TOKENS = 2000
SETS = {"real": "receipts/realworld/realworld.jsonl", "contra": "receipts/realworld_contra/realworld_contra.jsonl"}


def spent():
    return json.loads(LEDGER.read_text())["usd"] if LEDGER.exists() else 0.0


def add_spend(usd):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps({"usd": spent() + usd, "cap": CAP_USD}, indent=1))


def call(key, model, messages):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": MAX_TOKENS,
            "usage": {"include": True}, "reasoning": {"enabled": False}}
    for attempt in range(5):
        req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            if "choices" not in d:
                raise ValueError(str(d.get("error"))[:200])
            u = d.get("usage") or {}
            return d["choices"][0]["message"].get("content") or "", u
        except (urllib.error.URLError, ValueError, TimeoutError) as exc:
            err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 400 and "reasoning" in body:
                body.pop("reasoning")  # model does not accept the switch; ask without it
                continue
            time.sleep(4 * (attempt + 1))
    return "", {"error": f"{type(err).__name__}: {str(err)[:200]}"}


def run(model, split, workers):
    rows = load_rows(ROOT / SETS[split])
    folder = OUT / split / model.replace("/", "__")
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "texts.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["text"]:
                done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]
    if spent() >= CAP_USD:
        raise SystemExit(f"cap reached: ${spent():.2f}")
    key = dotenv_values(KEYS)["OPENROUTER_API_KEY"]
    start = time.monotonic()

    def one(row):
        text, usage = call(key, model, prompt(row))
        return {"id": row["id"], "text": text, "usage": usage}

    with ThreadPoolExecutor(workers) as pool, cache.open("a", encoding="utf-8") as f:
        for rec in pool.map(one, todo):
            add_spend(float(rec["usage"].get("cost") or 0))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[rec["id"]] = rec
    texts = [done.get(r["id"], {}).get("text", "") for r in rows]
    metrics, _ = score_texts(rows, texts)
    usages = [done[r["id"]]["usage"] for r in rows if r["id"] in done]
    metrics.update(model=model, split=split, temperature=0, max_tokens=MAX_TOKENS,
                   usd=sum(float(u.get("cost") or 0) for u in usages),
                   prompt_tokens=sum(int(u.get("prompt_tokens") or 0) for u in usages),
                   completion_tokens=sum(int(u.get("completion_tokens") or 0) for u in usages),
                   empty=sum(1 for t in texts if not t), wall_seconds_this_run=time.monotonic() - start)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True, help="comma-separated OpenRouter ids")
    p.add_argument("--splits", default="real,contra")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    for model in a.models.split(","):
        for split in a.splits.split(","):
            m = run(model, split, a.workers)
            print(json.dumps({k: m.get(k) for k in ("model", "split", "usd", "invalid_rate", "empty")} |
                             {"macro_f1": m["full"]["macro_f1"]}))
    print("total spend", round(spent(), 3))


if __name__ == "__main__":
    main()
