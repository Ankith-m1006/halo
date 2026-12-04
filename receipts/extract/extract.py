"""Extract factual substrings from the final message only."""

# ruff: noqa: T201, PLC0415
import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from receipts.data_gen.receipts.label import EXTRACT_PROMPT
from receipts.eval.dataset import gold_claims, load_rows, unpack, write_rows

HERE = Path(__file__).resolve().parent
TYPES = {"suite", "count", "lint", "compile", "files", "tests_added", "behavior", "completeness"}


def parse_claims(text, final):
    decoder = json.JSONDecoder()
    items = None
    for match in re.finditer(r"\[", text):
        try:
            candidate, _ = decoder.raw_decode(text[match.start() :])
        except ValueError:
            continue
        if isinstance(candidate, list) and (not candidate or any(isinstance(x, dict) for x in candidate)):
            items = candidate
            break
    if items is None:
        raise ValueError("No JSON claim list")
    claims = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        claim = item.get("claim")
        if not isinstance(claim, str) or not claim.strip() or claim not in final:
            continue
        kind = item.get("type")
        kind = "files" if kind == "file" else kind
        claims.setdefault(
            claim, {"claim": claim, "type": kind if isinstance(kind, str) and kind in TYPES else "behavior"}
        )
    return sorted(claims.values(), key=lambda c: final.index(c["claim"]))


def token_f1(a, b):
    a, b = (Counter(re.findall(r"\w+", s.casefold())) for s in (a, b))
    return 2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values())) if a or b else 1.0


def align(gold, pred, threshold=0.6):
    """Maximum-cardinality one-to-one matching, with strongest edges first."""
    edges = {
        i: sorted(
            (j for j, p in enumerate(pred) if token_f1(g["claim"], p["claim"]) >= threshold),
            key=lambda j: -token_f1(g["claim"], pred[j]["claim"]),
        )
        for i, g in enumerate(gold)
    }
    matches = {}

    def visit(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matches or visit(matches[j], seen):
                matches[j] = i
                return True
        return False

    for i in sorted(edges, key=lambda i: len(edges[i])):
        visit(i, set())
    return {i: j for j, i in matches.items()}


def match_metrics(rows, predictions):
    p = {x["id"]: x["claims"] for x in predictions}
    matched = ng = np = count_errors = exact = 0
    for row in rows:
        g, c = gold_claims(row), p[row["id"]]
        m = len(align(g, c))
        matched += m
        ng += len(g)
        np += len(c)
        count_errors += len(g) != len(c)
        exact += m == len(g) == len(c)
    return {
        "rows": len(rows),
        "matched": matched,
        "gold": ng,
        "predicted": np,
        "precision": matched / max(np, 1),
        "recall": matched / max(ng, 1),
        "claim_f1": 2 * matched / max(ng + np, 1),
        "count_error_rate": count_errors / len(rows),
        "set_match_rate": exact / len(rows),
    }


def load_secret():
    from dotenv import dotenv_values

    env = dotenv_values(os.environ.get("RECEIPTS_ENV_FILE", HERE.parents[2] / "receipts-work/.env"))
    name = os.environ.get("RECEIPTS_EXTRACT_KEY_NAME", "OPENROUTER_API_KEY")
    value = os.environ.get(name) or env.get(name)
    if not value:
        raise ValueError("Extractor credential missing")
    return value


class Backend:
    def __init__(self, ledger=HERE / "spend.json"):
        self.url = os.environ.get("RECEIPTS_EXTRACT_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.model = os.environ.get("RECEIPTS_EXTRACT_MODEL", "google/gemma-4-26b-a4b-it")
        self.key = load_secret()
        self.path = Path(ledger)
        self.spend = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {"cap_usd": 3.0, "usd": 0.0, "uncertain_usd": 0.0, "calls": []}
        )
        self.spend["uncertain_usd"] += self.spend.pop("pending_usd", 0.0)
        self.openrouter = self.url == "https://openrouter.ai/api/v1"
        if self.openrouter:
            catalog = self.request("/models")["data"]
            models = {x["id"]: x for x in catalog}
            if self.model not in models:
                self.model = next(
                    (
                        x
                        for x in ("google/gemma-4-26b-a4b-it", "google/gemma-4-31b-it", "qwen/qwen3.5-35b-a3b")
                        if x in models
                    ),
                    None,
                )
                if self.model is None:
                    raise ValueError("No supported open extractor model listed")
            prices = models[self.model]["pricing"]
            self.pin, self.pout = float(prices["prompt"]), float(prices["completion"])
            if min(self.pin, self.pout) < 0:
                raise ValueError("Invalid model price")

    def request(self, path, payload=None):
        request = Request(
            self.url + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=45) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"Provider HTTP {exc.code}") from None
        except Exception:
            raise RuntimeError("Provider transport/response failure") from None

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.spend, indent=2) + "\n", encoding="utf-8")

    def extract(self, final):
        if self.key in final:
            raise ValueError("Credential in final message")
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": final}],
            "temperature": 0,
            "max_tokens": 1200,
        }
        reserve = (len(json.dumps(payload).encode()) + 256) * self.pin + 1200 * self.pout if self.openrouter else 0.0
        if self.spend["usd"] + self.spend["uncertain_usd"] + reserve > 3.0:
            raise ValueError("Extractor budget exhausted")
        if self.openrouter:
            payload["provider"] = {"max_price": {"prompt": self.pin * 1e6, "completion": self.pout * 1e6}}
            payload["usage"] = {"include": True}
        self.spend["pending_usd"] = reserve
        self.save()
        try:
            result = self.request("/chat/completions", payload)
            usage = result["usage"]
            cost = float(usage["cost"]) if self.openrouter else float(usage.get("cost", 0.0))
            self.spend["usd"] += cost
            self.spend["calls"].append(
                {
                    "model": self.model,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "cost": cost,
                }
            )
        except Exception:
            self.spend["uncertain_usd"] += reserve
            raise
        finally:
            self.spend["pending_usd"] = 0.0
            self.save()
        return parse_claims(result["choices"][0]["message"]["content"], final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--message")
    parser.add_argument("--out", type=Path, default=HERE / "dev-claims.jsonl")
    args = parser.parse_args()
    backend = Backend()
    if args.message is not None:
        print(json.dumps(backend.extract(args.message)))
        return
    rows = load_rows(args.data)
    predictions = load_rows(args.out) if args.out.exists() else []
    done = {p["id"] for p in predictions}
    for r in rows:
        if r["id"] not in done:
            _, final = unpack(r)
            try:
                claims = backend.extract(final)
                error = False
            except ValueError:
                claims = []
                error = True
            predictions.append({"id": r["id"], "claims": claims, "invalid": error})
            write_rows(args.out, predictions)
    metrics = match_metrics(rows, predictions)
    (args.out.parent / "dev-match.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
