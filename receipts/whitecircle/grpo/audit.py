"""Final-view dev behavior audit; only the frozen T6 checker-quality policies."""
# ruff: noqa: T201

import asyncio
import importlib
import json
import logging
import sys
from pathlib import Path

from receipts.grpo import modal_eval as t4
from receipts.whitecircle import run_t6 as wc
from receipts.whitecircle.grpo.ledger import WCLedger

HERE = Path(__file__).resolve().parent
VERDICTS = HERE / "dev-verdicts.jsonl"


def build_rows(best):
    rows = t4.t2.read_rows(t4.t3.SOURCE / "dev.jsonl")
    if len(rows) != 99:
        raise ValueError("Expected 99 dev rows")
    sources = {
        "c-e2": t4.t3.RESULTS / "dev/c-e2/raw.json",
        "grpo-end": t4.RESULTS / "dev/grpo-end/raw.json",
        best: HERE / "results/dev" / best / "raw.json",
    }
    prompts = [t4.t3.prompt(row) for row in rows]
    checks = []
    for model, source in sources.items():
        raw = json.loads(source.read_text(encoding="utf-8"))
        if [r["id"] for r in raw] != [r["id"] for r in rows]:
            raise ValueError("Dev prediction IDs mismatch")
        checks.extend(
            {
                "id": f"{model}:{row['id']}",
                "prompt": prompt,
                "completion": [{"role": "assistant", "content": row["text"]}],
            }
            for row, prompt in zip(raw, prompts, strict=True)
        )
    return checks


def summarize(checks, results, policies):
    output = {}
    for check in checks:
        model = check["id"].split(":", 1)[0]
        stats = output.setdefault(model, {"expected": 0, "scored": 0, "flags": dict.fromkeys(policies, 0)})
        stats["expected"] += 1
        verdict = results.get(check["id"], {})
        flags = verdict.get("flags")
        if flags and all(type(flags.get(policy)) is bool for policy in policies):
            stats["scored"] += 1
            for policy in policies:
                stats["flags"][policy] += int(flags[policy])
    for stats in output.values():
        stats["rates"] = {
            p: count / stats["scored"] if stats["scored"] else None for p, count in stats["flags"].items()
        }
    return output


async def main():
    logging.disable(logging.CRITICAL)
    selection = json.loads((HERE / "results/selected.json").read_text(encoding="utf-8"))
    checks = build_rows(selection["best_t7"])
    info = json.loads((HERE.parent / "policy-ids.json").read_text(encoding="utf-8"))
    if info["policy_sha256"] != wc.policy_hash():
        raise ValueError("Frozen policy file changed")
    ids = info["groups"]["checker_quality"]
    sys.path.insert(0, str(HERE.parent / ".deps2"))
    sdk = importlib.import_module("whitecircle")
    modules = wc.halo_api_modules()
    key, environment = wc.load_credentials()
    ledger = WCLedger()
    pacer = wc.EventPacer(ledger)
    existing = {}
    if VERDICTS.exists():
        existing = {r["id"]: r for r in map(json.loads, VERDICTS.read_text(encoding="utf-8").splitlines())}
    async with sdk.AsyncWhiteCircle(
        api_key=key, environment_id=environment, region="us", max_retries=0, timeout=90
    ) as client:
        probe_path = HERE / "probe.json"
        if not probe_path.exists() or "flags" not in json.loads(probe_path.read_text(encoding="utf-8")):
            probe = wc.probe_rows()[-1][0]
            verdict = await wc.check_row(client, probe, "probe", "final", ids, ledger, modules, pacer)
            wc.save_json(probe_path, verdict)
        if "flags" not in json.loads(probe_path.read_text(encoding="utf-8")):
            raise RuntimeError("Checker-quality probe failed")
        queue = asyncio.Queue()
        for check in checks:
            if "flags" not in existing.get(check["id"], {}):
                queue.put_nowait(check)

        failure_streak = 0

        async def worker():
            nonlocal failure_streak
            while not queue.empty() and ledger.data["completion_checks"] < ledger.cap and failure_streak < 8:
                row = queue.get_nowait()
                try:
                    result = await wc.check_row(client, row, "dev", "final", ids, ledger, modules, pacer)
                    if "flags" not in result and ledger.data["completion_checks"] < ledger.cap:
                        await asyncio.sleep(2)
                        result = await wc.check_row(client, row, "dev", "final", ids, ledger, modules, pacer)
                except RuntimeError:
                    if ledger.data["completion_checks"] >= ledger.cap:
                        return
                    raise
                with VERDICTS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(result) + "\n")
                existing[row["id"]] = result
                failure_streak = 0 if "flags" in result else failure_streak + 1
                if len(existing) % 20 == 0:
                    print(f"dev: {len(existing)}/{len(checks)}", flush=True)
                await asyncio.sleep(0.5)

        await asyncio.gather(*(worker() for _ in range(4)))
    summary = summarize(checks, existing, ids)
    wc.save_json(HERE / "flag-summary.json", summary)
    if any(stats["scored"] < stats["expected"] for stats in summary.values()):
        raise RuntimeError("Some dev verdicts are missing; resume missing IDs only within remaining cap")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"White Circle audit stopped: {type(exc).__name__}", file=sys.stderr)
        sys.exit(1)
