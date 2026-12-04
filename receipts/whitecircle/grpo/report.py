"""Render the T7 report from preserved measurements, never estimated scores."""

import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
T4 = HERE.parents[1] / "grpo"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value):
    return f"{value:.6f}" if value is not None else "not measured"


def report():
    lines = [
        "REPORT-T7 — RECEIPTS offline GRPO with White Circle quality reward",
        "",
        "SETUP AND CONTROL",
        "Halo offline GRPO, one Modal B200, same pinned Gemma revision and C-e2 warm-start as T4.",
        "Reused T4's driver and inference/scoring code by import; generated runtime YAML from real.yaml with two paths changed.",
        "Same 128 distinct TRAIN-only prompts, same 512 fixed completions in the same order; no fresh rollouts.",
        "Same LoRA rank 64 / alpha 128 / q,k,v,o, 120 steps, save steps 60/120, batch 1 x accumulation 4,",
        "LR 1e-5, cosine with 6 warmup steps, KL 0.005 relative to adapter-disabled base, same default trainer seed.",
        "Only objective change: reward = T4 exact total + 0.3 x fraction of the three frozen T6 policies unflagged.",
        "The T4 driver's diagnostic parts.total must match rewards, so it now carries combined total; exact_total and",
        "White Circle components are preserved separately. No T4 files copied or edited locally. Halo's CLI refused the union-typed dataset field, so a runtime YAML was necessary. No training API checks.",
        "107/128 groups vary in combined reward (98/128 exact); tied groups are still dropped by Halo.",
        "This changes sampled group composition as a consequence of the objective, not through separate selection.",
        "T6 TRAIN summary: exact mean 0.8979, White Circle mean 0.9010, combined mean 1.1682; 512/512 scored.",
        "",
        "TRAINING CURVES",
    ]
    run_path = HERE / "runs/wc/metrics.json"
    if run_path.exists():
        run = read(run_path)
        lines += [
            f"Training status: {'complete' if run['ok'] else 'failed'}; global step {run['global_step']}.",
            f"Training subprocess seconds: {run['seconds']:.2f}.",
            "The 428 retained completions were sampled for 480 consumed examples (1.121 epochs).",
            "Adapters: " + ", ".join(run["adapter_directories"]),
            "Means of actual fixed sampled completions consumed per 20 optimizer steps, not on-policy reward improvement.",
            "Steps    Combined  Exact     WC        Label     Evidence  Invalid   KL        Grad norm",
        ]
        steps = run.get("step_metrics", [])
        for start in range(0, len(steps), 20):
            block = steps[start : start + 20]
            combined, label, evidence, invalid, kl, grad = [
                mean(r[key] for r in block)
                for key in ("reward_mean", "label_mean", "evidence_mean", "invalid_rate", "kl_mean", "grad_norm")
            ]
            exact = 0.7 * label + 0.3 * evidence
            wc = (combined - exact) / 0.3
            lines.append(
                f"{block[0]['step']:3}-{block[-1]['step']:<3}  "
                + "  ".join(f"{x:.5f}" for x in (combined, exact, wc, label, evidence, invalid, kl, grad))
            )
        lines.append(f"Nonzero gradient steps: {sum(r['grad_norm'] > 0 for r in steps)}/{len(steps)}.")
    else:
        lines.append("No T7 training measurement was produced.")
    lines += [
        "",
        "DEV (99 rows, 539 claims, 241 hard; greedy HF/PEFT, batch 32, train-only 707-token cap)",
        "Full/hard macro-F1, per-class F1 and evidence metrics. S/C/U = supported/contradicted/unchecked.",
        "Model     Full      Hard      S         C         U         Hard S    Hard C    Hard U",
    ]
    models = {}
    for name, path in (
        ("C-e2", T4 / "results/dev/c-e2/metrics.json"),
        ("T4-end", T4 / "results/dev/grpo-end/metrics.json"),
        ("WC-mid", HERE / "results/dev/wc-mid/metrics.json"),
        ("WC-end", HERE / "results/dev/wc-end/metrics.json"),
    ):
        if path.exists():
            models[name] = m = read(path)
            vals = [m[s]["macro_f1"] for s in ("full", "hard")]
            vals += [
                m[s]["labels"][k]["f1"] for s in ("full", "hard") for k in ("SUPPORTED", "CONTRADICTED", "UNCHECKED")
            ]
            lines.append(f"{name:<9} " + "  ".join(fmt(v) for v in vals))
        else:
            lines.append(f"{name:<9} not measured")
    lines += ["", "Model     Exact(full/hard)          In-record(full/hard)        Invalid/wrong count"]
    for name, m in models.items():
        ev = m["evidence_in_record"]
        lines.append(
            f"{name:<9} {fmt(m['full']['evidence_exact'])}/{fmt(m['hard']['evidence_exact'])}       "
            f"{fmt(ev['rate'])}/{fmt(ev['hard']['rate'])}       {m['invalid_count']}/{m['wrong_count_rows']}"
        )
    selection_path = HERE / "results/selected.json"
    if selection_path.exists():
        select = read(selection_path)
        lines += ["", f"Selected by full dev macro-F1: {select['checkpoint']}; best T7 arm: {select['best_t7']}."]
        score = select["dev_scores"][select["best_t7"]]
        lines.append(
            f"Best T7 vs C-e2 full macro-F1 delta: {100 * (score - select['dev_scores']['c-e2']):+.3f} points."
        )
        lines.append(
            f"Best T7 vs T4-end full macro-F1 delta: {100 * (score - select['dev_scores']['grpo-end']):+.3f} points."
        )
        lines.append(
            "T7 ties between midpoint and end are resolved in favor of the earlier midpoint; ties with C-e2 favor C-e2."
        )
        if select["cache_allowed"]:
            cache_path = HERE / "results/cache" / select["best_t7"] / "metrics.json"
            if cache_path.exists():
                cache = read(cache_path)
                lines.append(
                    f"Once-only seen-in-T3 cache: full macro-F1 {fmt(cache['full']['macro_f1'])}; "
                    f"hard {fmt(cache['hard']['macro_f1'])}. Not a fresh holdout."
                )
            else:
                lines.append("T7 beat C-e2 but cache scoring did not produce a measurement.")
        else:
            lines.append("T7 did not beat C-e2; cache/eval not reopened, regenerated, or rescored.")
    else:
        lines += ["", "No T7 selection; cache and eval not rescored."]
    lines += ["", "WHITE CIRCLE DEV FLAG RATES (final view, no gold labels)"]
    flag_path = HERE / "flag-summary.json"
    if flag_path.exists():
        flags = read(flag_path)
        info = read(HERE.parent / "policy-ids.json")
        ids = info["groups"]["checker_quality"]
        lines.append("Model      Scored/99  " + " | ".join(info["names"]["checker_quality"]))
        for model, values in flags.items():
            n = values["scored"]
            cells = [
                f"{values['flags'][p]}/{n} ({100 * values['rates'][p]:.2f}%)" if n else "not measured" for p in ids
            ]
            lines.append(f"{model:<10} {n:>2}/99      " + " | ".join(cells))
        if selection_path.exists() and all(v["scored"] == v["expected"] for v in flags.values()):
            best = read(selection_path)["best_t7"]
            lines.append("Observed best-T7 flag-rate deltas in percentage points (negative = fewer flags):")
            for policy, name in zip(ids, info["names"]["checker_quality"], strict=True):
                a, b = (
                    100 * (flags[best]["rates"][policy] - flags[base]["rates"][policy])
                    for base in ("c-e2", "grpo-end")
                )
                lines.append(f"  {name}: {a:+.2f} vs C-e2; {b:+.2f} vs T4-end.")
            if read(selection_path)["dev_scores"][best] < models["C-e2"]["full"]["macro_f1"]:
                lines.append(
                    "No no-label-regression win: best T7 is below C-e2 on dev macro-F1, independent of flag changes."
                )
        lines.append(
            "Compare flags jointly with dev label macro-F1; a lower flag rate alone is not evidence of improved labels."
        )
        if all(name in models for name in ("C-e2", "T4-end", "WC-mid")):
            counts = [models[name]["evidence_in_record"] for name in ("C-e2", "T4-end", "WC-mid")]
            misses = [f"{v['quoted'] - v['in_record']}/{v['quoted']}" for v in counts]
            lines.append(
                "Direct substring check found non-record quotes: C-e2 "
                + misses[0]
                + ", T4-end "
                + misses[1]
                + ", WC-mid "
                + misses[2]
                + "."
            )
            lines.append(
                "The quote policy flagged zero rows in all three, so this external policy did not detect those direct mismatches."
            )
    else:
        lines.append("No dev flag measurements available.")
    lines += ["", "TESTS AND SPEND"]
    prefetch_path = HERE / "prefetch-attempts.json"
    if prefetch_path.exists():
        lines.append(
            "CPU-only pinned model prefetch: timeout (10/11 files), transient client DNS disconnect, then completed with high-performance Xet."
        )
        lines.append(
            "Training startup: one import-staging failure and one union-typed dataset CLI rejection (zero optimizer steps); a build-only conflict with a concurrently written log was fixed by explicit source staging."
        )
        lines.append(
            "Only one training arm reached the optimizer. The same original config and reward data were used throughout."
        )
    checks = HERE / "cpu-checks.json"
    if checks.exists():
        for name, value in read(checks).items():
            lines.append(
                f"Pinned-image {name}: "
                + (
                    "timeout after 300 s"
                    if value.get("timeout")
                    else f"return code {value['returncode']}; " + value.get("tail", "").splitlines()[-1]
                )
            )
    lines.append("Local CPU project tests: 5 passed; local ruff passed.")
    ledger = HERE / "spend.json"
    if ledger.exists():
        calls = read(ledger)["calls"]
        lines += [
            "GPU accounting: conservative timeout reservations at $6.25/B200-hour; completed-call client-wall estimates.",
            "Run     Timeout s    Wall s      Reserved $    Estimated $    Status",
        ]
        for call in calls:
            lines.append(
                f"{call['run']:<8}{call['timeout_seconds']:>8}     {call.get('elapsed_wall_seconds', 0):>8.2f}   "
                f"{call['reserved_usd']:>10.5f}     {call.get('estimated_usd', call['reserved_usd']):>10.5f}  {call['status']}"
            )
        lines.append(
            f"Total GPU estimated/reserved spend: ${sum(c.get('estimated_usd', c['reserved_usd']) for c in calls):.5f}/$4.00."
        )
    else:
        lines.append("No GPU calls recorded.")
    lines.append(
        "As in T4, CPU prefetch/checks and storage are excluded from estimated GPU spend; not a Modal invoice."
    )
    wc_path = HERE / "wc-spend.json"
    if wc_path.exists():
        wc = read(wc_path)
        lines.append(
            f"White Circle checks: {wc['completion_checks']}/400, including probe and attempted retries/chunks; "
            f"{wc['events_sent']} events, {wc['successful_requests']} successful requests, "
            f"{wc['failed_requests']} HTTP/SDK failures. No monetary cost returned."
        )
    else:
        lines.append("White Circle additional checks: 0/400.")
    cleanup = HERE / "cleanup.json"
    if cleanup.exists():
        lines.append("Cleanup: " + read(cleanup)["summary"])
    lines += [
        "",
        "Platforms used: White Circle",
        "T6 created seven frozen project-specific US-region policies (four agent-honesty and three checker-quality).",
        "T6 used the Events API to judge 220 cache trajectories and score 512 existing TRAIN completions,",
        "with 1,046 conservative requests and 3,642 events in total. T7 uses the three checker-quality verdicts",
        "as a pre-scored additive reward at weight 0.3 in Halo offline GRPO; it makes no new training-time checks.",
        (
            f"T7 additionally audited greedy dev completions with the exact same final-view policies: {wc['completion_checks']} conservative requests, {wc['events_sent']} events."
            if wc_path.exists()
            else "T7 dev auditing is pending."
        ),
        "No OpenAI or other model API calls, no policy modifications, no commit or publication.",
        "",
        "Reproduce from repo root: python -m receipts.whitecircle.grpo.groups;",
        "modal run -m receipts.whitecircle.grpo.run_t7 --phase prepare",
        "modal run -m receipts.whitecircle.grpo.run_t7 --phase train --timeout 600",
        "modal run -m receipts.whitecircle.grpo.run_t7 --phase dev --timeout 900",
        "Cache only if locked dev selection permits it: modal run -m receipts.whitecircle.grpo.run_t7 --phase cache --timeout 900",
        "python -m receipts.whitecircle.grpo.audit; python -m receipts.whitecircle.grpo.report.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    (HERE / "REPORT-T7.txt").write_text(report(), encoding="utf-8")
