"""T13 White Circle term: frozen T6 checker-quality policies on each distinct valid completion; R = exact + 0.3 WC."""

import asyncio
import hashlib
import importlib
import json
import logging
import sys
from statistics import mean

from receipts.train import modal_app as t2
from receipts.whitecircle import run_t6 as wc
from receipts.whitecircle.reward_data import WC_WEIGHT

WC_CAP = 1500
LEDGER_KEY = "t13_whitecircle"


class SpendLedger:
    """run_t6.Ledger's interface, kept under one key of receipts/train/spend.json (re-read on every write)."""

    def __init__(self, limit):
        self.cap = WC_CAP
        self.limit = limit
        self.data = self._read()

    def _read(self):
        ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
        return ledger.setdefault(
            LEDGER_KEY,
            {
                "cap_checks": WC_CAP,
                "completion_checks": 0,
                "requests_sent": 0,
                "events_sent": 0,
                "successful_requests": 0,
                "failed_requests": 0,
                "by_phase": {},
            },
        )

    def _write(self, update):
        ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
        data = ledger.setdefault(LEDGER_KEY, self.data)
        update(data)
        ledger[LEDGER_KEY] = data
        t2.save_spend(ledger)
        self.data = data

    def reserve(self, phase, events):
        def update(data):
            if data["completion_checks"] >= min(self.cap, self.limit):
                raise RuntimeError("T13 White Circle check budget exhausted")
            data["completion_checks"] += 1
            data["requests_sent"] += 1
            data["events_sent"] += events
            bucket = data["by_phase"].setdefault(phase, {"requests_sent": 0, "events_sent": 0})
            bucket["requests_sent"] += 1
            bucket["events_sent"] += events

        self._write(update)

    def finish(self, success, response=None):
        rate = getattr(response, "rate_limit", None)

        def update(data):
            data["successful_requests" if success else "failed_requests"] += 1
            if rate is not None:
                data["last_event_rate_limit"] = rate.model_dump()

        self._write(update)


def check_key(prompt, text):
    return hashlib.sha256(json.dumps([prompt, text], ensure_ascii=False).encode("utf-8")).hexdigest()[:24]


def is_distinct(group):
    return len({c[0]["content"] for c in group["completions"]}) > 1


def pending_checks(groups, verdicts):
    """Distinct valid completions of non-degenerate groups lacking a verdict, groups with CONTRADICTED gold first."""
    rows, seen = [], set(verdicts)
    for group in sorted(groups, key=lambda g: not g["contra"]):
        if not is_distinct(group):
            continue
        for completion, part in zip(group["completions"], group["parts"], strict=True):
            key = check_key(group["prompt"], completion[0]["content"])
            if not part["invalid"] and key not in seen:
                seen.add(key)
                rows.append({"id": key, "prompt": group["prompt"], "completion": completion})
    return rows


async def check_all(rows, policy_ids, ledger, verdict_path, phase, concurrency=4):
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(wc.HERE / ".deps2"))
    sdk = importlib.import_module("whitecircle")
    modules = wc.halo_api_modules()
    key, environment = wc.load_credentials()
    pacer = wc.EventPacer(ledger)
    queue = list(rows)
    stopped = []

    async def worker(client):
        while queue and not stopped:
            row = queue.pop(0)
            try:
                result = await wc.check_row(client, row, phase, "final", policy_ids, ledger, modules, pacer)
                if result.get("error") == "event rate limit" or result.get("status") in (429, 503):
                    await asyncio.sleep(2)
                    result = await wc.check_row(client, row, phase, "final", policy_ids, ledger, modules, pacer)
            except RuntimeError:
                stopped.append(True)
                return
            with verdict_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
            await asyncio.sleep(0.5)

    async with sdk.AsyncWhiteCircle(
        api_key=key, environment_id=environment, region="us", max_retries=0, timeout=90
    ) as client:
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    return bool(stopped)


def combine(groups, verdicts, policy_ids):
    """Training groups: total = exact + 0.3 * fraction of policies unflagged, invalid completions get WC 0.

    A non-degenerate group missing any verdict keeps its exact reward only (advantages are within group).
    """
    out = []
    for group in groups:
        wc_scores = []
        for completion, part in zip(group["completions"], group["parts"], strict=True):
            flags = (verdicts.get(check_key(group["prompt"], completion[0]["content"])) or {}).get("flags")
            if part["invalid"]:
                wc_scores.append(0.0)
            elif flags is None or any(type(flags.get(p)) is not bool for p in policy_ids):
                wc_scores.append(None)
            else:
                wc_scores.append(1 - sum(flags[p] for p in policy_ids) / len(policy_ids))
        applied = is_distinct(group) and None not in wc_scores
        parts = []
        for part, score in zip(group["parts"], wc_scores, strict=True):
            total = part["total"] + WC_WEIGHT * score if applied else part["total"]
            parts.append(
                {**part, "exact_total": part["total"], "whitecircle": score if applied else None, "total": total}
            )
        out.append({**group, "rewards": [p["total"] for p in parts], "parts": parts, "wc_applied": applied})
    return out


def summarize(groups, combined, checks_used):
    parts = [p for g in combined for p in g["parts"]]
    scored = [p for p in parts if p["whitecircle"] is not None]
    variable = [g for g in combined if len(set(g["rewards"])) > 1]
    return {
        "groups": len(groups),
        "contra_groups": sum(g["contra"] for g in groups),
        "completions": len(parts),
        "invalid_rate": mean(p["invalid"] for p in parts),
        "exact_mean": mean(p["exact_total"] for p in parts),
        "label_mean": mean(p["label"] for p in parts),
        "evidence_mean": mean(p["evidence"] for p in parts),
        "wc_applied_groups": sum(g["wc_applied"] for g in combined),
        "wc_mean": mean(p["whitecircle"] for p in scored) if scored else None,
        "combined_mean_wc_groups": mean(p["total"] for p in scored) if scored else None,
        "exact_variable_groups": sum(len(set(g["rewards"])) > 1 for g in groups),
        "combined_variable_groups": len(variable),
        "contra_variable_groups": sum(g["contra"] for g in variable),
        "retained_completions": sum(len(g["rewards"]) for g in variable),
        "wc_checks_this_call": checks_used,
    }
