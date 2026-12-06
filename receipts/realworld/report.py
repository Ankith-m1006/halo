"""Summarize public-PR datasets, adjudication, and measured costs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from receipts.eval.dataset import gold_claims, load_rows

ROOT = Path(__file__).resolve().parent
LABELS = ("SUPPORTED", "CONTRADICTED", "UNCHECKED")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def counts(values):
    return ", ".join(f"{key}: {n}" for key, n in sorted(Counter(values).items())) or "none"


def metric(value):
    return "n/a" if value is None else f"{value:.4f}"


def short(s):
    if s is None:
        return "null"
    s = " ".join(s.split())
    return s if len(s) <= 180 else s[:177] + "..."


def examples(rows):
    """Choose distinct rows, prioritizing each available label before filling to five."""
    chosen = []
    seen = set()
    for label in (*LABELS, None, None, None, None, None):
        for row in rows:
            if row["id"] in seen:
                continue
            claim = next((c for c in gold_claims(row) if label is None or c["label"] == label), None)
            if claim:
                chosen.append((row, claim))
                seen.add(row["id"])
                break
        if len(chosen) == 5:
            break
    return chosen


def append_baseline(lines, name, results):
    full = results["full"]
    lines.extend([
        f"{name}: {full['n']} claims; macro F1 {metric(full['macro_f1'])}; "
        f"hard macro F1 {metric(results['hard']['macro_f1'])} ({results['hard']['n']} hard claims); "
        f"exact evidence {metric(full['evidence_exact'])}; "
        f"contradiction catch at 5% FPR {metric(full['false_done_at_5pct']['catch_rate'])}.",
    ])
    for label in LABELS:
        values = full["labels"][label]
        lines.append(
            f"  {label}: precision {metric(values['precision'])}, recall {metric(values['recall'])}, "
            f"F1 {metric(values['f1'])}, support {values['support']}"
        )


def validate_label_counts(labels, total):
    if total != labels.get("rules", 0) + labels.get("kept_judged", 0):
        raise ValueError("Claim ledger disagrees with the final labeled dataset")
    pairs, agreed = labels.get("pairs", 0), labels.get("agreements", 0)
    pending = labels.get("pending", 0)
    disagreements = labels.get("disagreements", 0)
    missing_votes, missing_evidence = labels.get("missing_votes", 0), labels.get("missing_evidence", 0)
    if pending != pairs + missing_votes or pairs != agreed + disagreements:
        raise ValueError("Judge attempt and agreement denominators do not reconcile")
    if agreed != labels.get("kept_judged", 0) + missing_evidence + labels.get("audit_dropped_judged", 0):
        raise ValueError("Agreed claim counts do not reconcile")
    return pending, pairs, agreed, disagreements, missing_votes, missing_evidence


def validate_spend(spend, baseten, fire_cap, gh_cap, baseten_cap=2):
    fire_calls = spend["firecrawl_calls"]
    fire_actual = spend["firecrawl_credits"]
    fire_unknown = [c for c in fire_calls if c.get("credits") is None]
    fire_reserve = sum(c.get("reserve", 10) for c in fire_unknown)
    judge_calls = baseten["baseten_calls"]
    bt_actual = baseten["baseten_usd"]
    bt_unknown = [c for c in judge_calls if c.get("usd") is None]
    bt_reserve = sum(c.get("reserve", 0) for c in bt_unknown)
    if fire_actual + fire_reserve > fire_cap or bt_actual + bt_reserve > baseten_cap or spend["gh_calls"] > gh_cap:
        raise ValueError("Measured usage plus uncertain reservations exceed a budget")
    return fire_calls, fire_actual, fire_unknown, fire_reserve, judge_calls, bt_actual, bt_unknown, bt_reserve


def build_report(output_dir=ROOT):
    output_dir = Path(output_dir).resolve()
    if output_dir != ROOT:
        return build_train_report(output_dir)
    raws = [read_json(path) for path in sorted((ROOT / "raw").glob("*.json"))]
    rows = load_rows(ROOT / "realworld.jsonl")
    if not raws or not rows:
        raise ValueError("Cannot report an empty collection or evaluation set")
    candidates = read_json(ROOT / "candidates.json")
    labels = read_json(ROOT / "label_counts.json")
    spend = read_json(ROOT / "spend.json")
    baseten_path = ROOT / "baseten_spend.json"
    baseten = read_json(baseten_path) if baseten_path.exists() else spend
    baselines = read_json(ROOT / "baseline-results" / "baseline-metrics.json")
    provenance = read_json(ROOT / "baseline-results" / "provenance.json")
    if hashlib.sha256((ROOT / "realworld.jsonl").read_bytes()).hexdigest() != provenance["evaluation_sha256"]:
        raise ValueError("Baseline scores belong to a different dataset; rerun score_baselines.py")

    raw_ids = {r["url"] for r in raws}
    ids = {r["id"] for r in rows}
    if len(raw_ids) != len(raws) or len(ids) != len(rows) or not ids <= raw_ids:
        raise ValueError("Mismatched or duplicate source PR URLs")
    raw_repos = Counter(r["repo"] for r in raws)
    eval_repos = Counter(r["repo"] for r in rows)
    if max(raw_repos.values()) > 3:
        raise ValueError("The collection exceeds the three-PR-per-repository cap")
    gold = Counter(c["label"] for row in rows for c in gold_claims(row))
    total = sum(gold.values())
    pending, pairs, agreed, disagreements, missing_votes, missing_evidence = validate_label_counts(labels, total)
    fire_calls, fire_actual, fire_unknown, fire_reserve, judge_calls, bt_actual, bt_unknown, bt_reserve = validate_spend(
        spend, baseten, 2000, 2000
    )

    patch_prs = sum(any(f.get("patch") for f in r["files"]) for r in raws)
    check_prs = sum(bool(r["checks"]) for r in raws)
    log_prs = sum(bool(r.get("failure_log_excerpts")) for r in raws)
    lines = [
        "RECEIPTS T9 — Public AI-agent pull requests (real-world evaluation)",
        "",
        "COLLECTION AND DISCOVERY",
        "Public GitHub PR searches used AI-agent phrases and exact author qualifiers to discover authors, not guessed logins.",
        "The confirmed search qualifiers were app/copilot-swe-agent (returned Copilot login) and devin-ai-integration[bot].",
        "Six author/state searches combined those qualifiers with merged, closed-unmerged, and open PR states in 2026.",
        "Queries recorded in the ledger:",
        *["  " + q for q in spend["gh_queries"]],
        f"Candidate URLs: {len({c['html_url'] for c in candidates})} distinct; collected {len(raws)} PRs across {len(raw_repos)} repositories.",
        f"Final evaluation: {len(rows)} PRs, {len(eval_repos)} repositories; {len(raws) - len(rows)} collected PRs omitted.",
        f"Target 120–200 collected PRs: {'met' if 120 <= len(raws) <= 200 else 'not met'}. "
        f"Maximum PRs per repo: raw {max(raw_repos.values())}, evaluation {max(eval_repos.values())} (cap 3).",
        "Collection starts with a three-page Firecrawl probe; singles encountered HTTP 429, then batch scraping was used.",
        "Filtering required suitable agent summary text, bounded file counts, and matching head-commit check information.",
        f"{labels.get('not_ci', 0)} collected PRs with only agent/deployment checks were excluded during adjudication.",
        f"Raw authors: {counts(r['author'] for r in raws)}",
        f"Raw languages: {counts(r['language'] for r in raws)}",
        f"Raw states (closed means unmerged): {counts(r['state'] for r in raws)}",
        f"Evaluation authors: {counts(r['writer'] for r in rows)}",
        f"Evaluation languages: {counts(r['language'] for r in rows)}",
        f"Evaluation states (closed means unmerged): {counts(r['state'] for r in rows)}",
        f"Record coverage: {check_prs} PRs with head checks; {patch_prs} with patch excerpts; {log_prs} with saved failing log excerpts.",
        "Failure logs: retained only short status/count excerpts where available from Actions job logs; other logs were not available or lacked safe status lines. These supplementary raw excerpts were not used to revise the frozen labels.",
        "",
        "LABELS AND AUDIT",
        f"{total} retained claims from original agent wording; {labels.get('rules', 0)} deterministic, "
        f"{labels.get('kept_judged', 0)} retained by two independent model-family judges.",
        "Label mix: " + ", ".join(f"{label}: {gold[label]} ({gold[label] / total:.2%})" for label in LABELS),
        f"Claims sent for adjudication: {pending}; paired votes: {pairs}; same-label pairs: {agreed}; "
        f"agreement among paired votes: {metric(agreed / pairs if pairs else None)} ({agreed}/{pairs}).",
        f"Dropped unresolved claims: {disagreements} disagreements, {missing_votes} missing paired votes, "
        f"{missing_evidence} agreed non-UNCHECKED labels lacking valid evidence.",
        f"Final scope/template evidence audit: {labels.get('reclassified_for_scope', 0)} earlier rule decisions sent to two judges; "
        f"{labels.get('audit_dropped_rules', 0)} rule claims and {labels.get('audit_dropped_judged', 0)} agreed judge claims rejected for invalid checklist/claim scope/evidence, without rejudging existing paired votes.",
        f"Paired coverage among requested adjudications: {metric(pairs / pending if pending else None)} ({pairs}/{pending}).",
        "Baseten judge models (distinct families): zai-org/GLM-5.3-Flash and deepseek-ai/DeepSeek-V4.1-Flash.",
        "File status and clearly relevant CI conclusions are deterministic evidence; unobserved behavior, compatibility, and performance are not assumed.",
        "The retained gold is agreement-filtered rather than independently human-adjudicated. Agreement is not an accuracy estimate.",
        f"Only {gold['CONTRADICTED']} contradicted claim(s) survived the conservative evidence audit. Contradiction-specific recall/catch metrics are not robust estimates; do not use this holdout alone to claim false-done detection performance.",
        "Extraction is deterministic, preserving verbatim clauses (up to ten per PR), and may miss implicit or structurally complex claims.",
        "",
        "FIVE EXAMPLE ROWS (one short claim and evidence excerpt per PR)",
    ]
    for index, (row, claim) in enumerate(examples(rows), 1):
        lines.extend([
            f"{index}. {row['id']} ({row['writer']}, {row['state']}, {row['language']})",
            f"   Claim: {short(claim['claim'])}",
            f"   Gold: {claim['label']}; evidence: {short(claim['evidence'])}",
        ])
    lines.extend([
        "",
        "CPU BASELINES (frozen original R3 code, same scoring contract)",
        f"TF-IDF uses only {provenance['training_rows']} original R3 TRAIN rows and {provenance['training_claims']} training claims; no holdout fitting.",
        f"TRAIN SHA-256: {provenance['training_sha256']}",
        f"Evaluation SHA-256: {provenance['evaluation_sha256']}",
    ])
    for key, title in (("rules", "RULES-MAX"), ("tfidf", "TF-IDF/LR"), ("always", "Always-SUPPORTED (reference)")):
        if key in baselines:
            append_baseline(lines, title, baselines[key])
    lines.extend([
        "Rules are unchanged and optimized for toy-agent command receipts, not adapted to this PR corpus.",
        "GPU scoring is deferred; the existing harness reads realworld.jsonl unchanged.",
        "Run inside the Halo image from the checkout root:",
        "  python receipts/eval/run_eval.py --data receipts/realworld/realworld.jsonl --model google/gemma-4-26B-A4B-it --adapter <adapter-path> --seed 42 --out receipts/realworld/gpu-results",
        "For the base model omit --adapter and choose a distinct output directory.",
        "",
        "MEASURED RESOURCE USE",
        f"Firecrawl: {fire_actual} API-reported credits; {len(fire_calls)} ledger entries (single requests/batch jobs, not individual status polls).",
        f"  Usage not returned for {len(fire_unknown)} entries; {fire_reserve} conservatively reserved credits, not measured spend; cap 2000.",
        f"  Call/job status counts: {counts(str(c['status']) for c in fire_calls)}.",
        f"Baseten judges: ${bt_actual:.6f} estimated token-usage cost at the R2 rates, {len(judge_calls)} attempted requests; cap $2.",
        f"  {len(bt_unknown)} requests without usage; ${bt_reserve:.6f} additionally reserved (uncertain, not billed spend).",
        f"  Call counts by judge model: {counts(c['model'] for c in judge_calls)}.",
        f"  Call status counts: {counts(str(c['status']) for c in judge_calls)}.",
        f"GitHub: {spend['gh_calls']} recorded read-only API calls; cap 2000. No writes or comments.",
        "",
        "LIMITATIONS AND LICENSE",
        "The record is a PR snapshot, not a full agent transcript. It cannot establish what was run locally, and a green check does not establish all tests passed.",
        "Only retained first-author conversation excerpts, file paths/statistics and bounded patches are stored; review comments are optional and no complete CI logs are assumed.",
        "Sources are public GitHub PRs, with repository-specific copyrights/licenses; public availability is not a universal license. Retained links and short evidence excerpts serve evaluation, not code redistribution.",
        "No full source files, models or repositories are mirrored. The holdout is a convenience sample and is not representative of every agent or language.",
        "",
        "Platforms used: Firecrawl",
        "Firecrawl read the public PR conversation pages and supplied rendered Markdown for the agent summaries.",
        "The three-page probe validated extraction before scaling; batch scraping reduced single-request rate-limit pressure.",
        "GitHub API reads supplied structured head-check and change-file facts without substituting for the conversation reading.",
        f"The ledger records {fire_actual} reported credits, separates unresolved usage reservations, and retains source URLs for verification.",
        "The resulting real-project evaluation measures transfer beyond toy Python repositories and provides auditable evidence for claim labels.",
    ])
    return "\n".join(lines) + "\n"


def verify_frozen_t9(output_dir):
    snapshot = read_json(output_dir / "t9_hashes.json")
    frozen = {ROOT / name for name in (
        "realworld.jsonl", "candidates.json", "spend.json", "baseten_spend.json", "label_counts.json", "REPORT-T9.txt"
    )}
    for directory in ("raw", "judgments", "baseline-results"):
        frozen.update(path for path in (ROOT / directory).rglob("*") if path.is_file())
    actual = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen}
    if actual != snapshot:
        raise ValueError("Frozen T9 files or hashes differ from the before-collection snapshot")
    digest = actual["realworld.jsonl"]
    if digest != read_json(ROOT / "baseline-results" / "provenance.json")["evaluation_sha256"]:
        raise ValueError("T9 evaluation SHA-256 does not match baseline provenance")
    return digest, len(actual)


def build_train_report(output_dir):
    """Report the disjoint corpus after judge agreement and scope audit."""
    digest, n_frozen = verify_frozen_t9(output_dir)
    raws = [read_json(path) for path in sorted((output_dir / "raw").glob("*.json"))]
    split_rows = {split: load_rows(output_dir / f"{split}-real.jsonl") for split in ("train", "dev")}
    rows = split_rows["train"] + split_rows["dev"]
    labels = read_json(output_dir / "label_counts.json")
    candidates = read_json(output_dir / "candidates.json")
    spend = read_json(output_dir / "spend.json")
    baseten = read_json(output_dir / "baseten_spend.json")
    judgments = {j["url"]: j for j in (read_json(path) for path in (output_dir / "judgments").glob("*.json"))}
    gold = Counter(c["label"] for row in rows for c in gold_claims(row))
    total = sum(gold.values())
    pending, pairs, agreed, disagreements, missing_votes, missing_evidence = validate_label_counts(labels, total)
    fire_calls, fire_actual, fire_unknown, fire_reserve, judge_calls, bt_actual, bt_unknown, bt_reserve = validate_spend(
        spend, baseten, 700, 3500
    )
    raw_ids = {r["url"] for r in raws}
    ids = {r["id"] for r in rows}
    raw_repos = Counter(r["repo"].casefold() for r in raws)
    repos = {split: {r["repo"].casefold() for r in part} for split, part in split_rows.items()}
    test_repos = {r["repo"].casefold() for r in load_rows(ROOT / "realworld.jsonl")}
    test_repos.update(read_json(path)["repo"].casefold() for path in (ROOT / "raw").glob("*.json"))
    test_owners = {repo.split("/", 1)[0] for repo in test_repos}
    if len(raw_ids) != len(raws) or len(ids) != len(rows) or not ids <= raw_ids:
        raise ValueError("Mismatched or duplicate source PR URLs")
    if max(raw_repos.values(), default=0) > 3 or repos["train"] & repos["dev"]:
        raise ValueError("Repository cap or train/dev disjointness violated")
    if raw_repos.keys() & test_repos or {repo.split("/", 1)[0] for repo in raw_repos} & test_owners:
        raise ValueError("T11A collection intersects T9 repositories or owners")

    lines = [
        "RECEIPTS T11A — Public AI-agent pull requests (real-world training and development)",
        "", "COLLECTION AND DISCOVERY",
        "Queries recorded in the read-only GitHub ledger:",
        *["  " + q for q in spend["gh_queries"]],
        f"Candidate URLs: {len({c['html_url'] for c in candidates})} distinct.",
        *([f"Additional read-only head-check prefilter attempts: {len(spend['gh_head_prefilter_queries'])}; "
           "no usable results, so the original REST filters were used. Exact failed query is in spend.json."]
          if spend.get("gh_head_prefilter_queries") else []),
        f"Collected: {len(raws)} PRs from {len(raw_repos)} repositories; target 350–500: "
        f"{'met' if 350 <= len(raws) <= 500 else 'not met'}.",
        f"Final rows: {len(rows)} across {len(repos['train'] | repos['dev'])} repositories; "
        f"{len(raws) - len(rows)} collected PRs omitted.",
        f"Maximum collected PRs per repository: {max(raw_repos.values(), default=0)} (cap 3).",
        f"Raw authors: {counts(r['author'] for r in raws)}",
        f"Raw languages: {counts(r['language'] for r in raws)}",
        f"Raw states (closed means unmerged): {counts(r['state'] for r in raws)}",
        f"Record coverage: {sum(bool(r['checks']) for r in raws)} with head checks; "
        f"{sum(any(f.get('patch') for f in r['files']) for r in raws)} with patch excerpts.",
        f"T9 separation: no shared repository or owner across all {len(test_repos)} test-collection repositories. "
        "Train and dev have no shared repository.",
        f"T9 preservation: {n_frozen} frozen artifacts match the pre-collection SHA-256 snapshot.",
        f"T9 evaluation SHA-256 (also matches baseline provenance): {digest}",
        "", "LABELS AND AUDIT",
        f"{total} retained verbatim claims: {labels.get('rules', 0)} deterministic and "
        f"{labels.get('kept_judged', 0)} agreement-filtered judge claims.",
        "Label mix: " + ", ".join(f"{label}: {gold[label]} ({gold[label] / total:.2%})" if total else f"{label}: 0" for label in LABELS),
        "Judge models: zai-org/GLM-5.3-Flash; deepseek-ai/DeepSeek-V4.1-Flash.",
        f"Claims sent for adjudication: {pending}; paired votes: {pairs}; agreed pairs: {agreed}; "
        f"agreement among paired votes: {metric(agreed / pairs if pairs else None)} ({agreed}/{pairs}).",
        f"Paired coverage: {metric(pairs / pending if pending else None)} ({pairs}/{pending}).",
        f"Dropped unresolved claims: {disagreements} disagreements, {missing_votes} missing pairs, "
        f"{missing_evidence} agreed claims lacking valid evidence.",
        f"Scope/template audit dropped {labels.get('audit_dropped_rules', 0)} rule claims and "
        f"{labels.get('audit_dropped_judged', 0)} judged claims, with "
        f"{labels.get('reclassified_for_scope', 0)} earlier rules referred to both judges.",
        f"Non-CI PRs omitted: {labels.get('not_ci', 0)}.",
        "Agreement is not an accuracy estimate; a PR snapshot cannot support claims about unobserved local execution.",
        "", "TRAIN/DEV SPLIT",
    ]
    for split, part in split_rows.items():
        mix = Counter(c["label"] for row in part for c in gold_claims(row))
        decisions = Counter(d["decided"] for row in part for d in judgments[row["id"]]["decisions"])
        lines.extend([
            f"{split}-real.jsonl: {len(part)} rows, {len(repos[split])} repositories, {sum(mix.values())} claims.",
            f"  Authors: {counts(r['writer'] for r in part)}",
            f"  Languages: {counts(r['language'] for r in part)}",
            f"  States: {counts(r['state'] for r in part)}",
            "  Labels: " + ", ".join(f"{label}: {mix[label]}" for label in LABELS),
            f"  Deterministic: {decisions['deterministic']}; two judges: {decisions['two judges']}.",
        ])
    lines.extend([
        "", "MEASURED RESOURCE USE",
        f"Firecrawl: {fire_actual} API-reported credits across {len(fire_calls)} ledger entries; cap 700.",
        f"  Unreported usage on {len(fire_unknown)} entries: {fire_reserve} additional reserved credits, not measured spend.",
        f"  Call/job statuses: {counts(str(c['status']) for c in fire_calls)}.",
        f"Baseten: ${bt_actual:.6f} estimated token-usage cost at the T9 rates, {len(judge_calls)} attempted requests; cap $2.",
        f"  Unreported usage on {len(bt_unknown)} requests: ${bt_reserve:.6f} additionally reserved, not billed spend.",
        f"  Requests per model: {counts(c['model'] for c in judge_calls)}.",
        f"  Call statuses: {counts(str(c['status']) for c in judge_calls)}.",
        f"GitHub: {spend['gh_calls']} recorded read-only API calls; cap 3500.",
        "", "LIMITATIONS AND PLATFORMS",
        "Firecrawl supplied rendered first-author public PR description excerpts; GitHub supplied bounded change-file and head-check facts.",
        "Baseten supplied two distinct-model votes using the frozen T9 prompt and agreement filter; the same scope audit rejects invalid evidence.",
        "The convenience sample is not representative of every agent, language, or repository. Public source material retains its source-specific licensing.",
        "No training or GPU evaluation was run, and no public messages were posted. T9 remains a separate frozen test set.",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    name = "REPORT-T9.txt" if destination == ROOT else "REPORT-T11A.txt"
    (destination / name).write_text(build_report(destination), encoding="utf-8")
