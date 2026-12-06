"""Check disjointness and summarize the contradiction stress set into REPORT-CONTRA.txt."""
from collections import Counter
from pathlib import Path

from receipts.eval.dataset import gold_claims, load_rows
from receipts.realworld.report import counts, metric, read_json, short, validate_label_counts, validate_spend, verify_frozen_t9

ROOT = Path(__file__).resolve().parent
TEST = ROOT.parent / 'realworld'
TRAIN = ROOT.parent / 'realworld_train'
LABELS = ('SUPPORTED', 'CONTRADICTED', 'UNCHECKED')
FIRECRAWL_CAP, GH_CAP, BASETEN_CAP = 400, 2500, 2


def repos_of(root, row_files):
    repos = {read_json(p)['repo'].casefold() for p in (root / 'raw').glob('*.json')}
    for name in row_files:
        repos.update(r['repo'].casefold() for r in load_rows(root / name))
    return repos


def check_disjoint():
    """Raise if any collected or final repository or owner appears in the test or train/dev collections."""
    test = repos_of(TEST, ['realworld.jsonl'])
    train = repos_of(TRAIN, ['train-real.jsonl', 'dev-real.jsonl'])
    mine = repos_of(ROOT, ['realworld_contra.jsonl'])
    owners = lambda repos: {r.split('/', 1)[0] for r in repos}  # noqa: E731
    shared = {'test repos': mine & test, 'train repos': mine & train,
              'test owners': owners(mine) & owners(test), 'train owners': owners(mine) & owners(train)}
    if any(shared.values()):
        raise ValueError(f'Contamination: { {k: sorted(v) for k, v in shared.items() if v} }')
    return {'contra repos': len(mine), 'contra owners': len(owners(mine)), 'test repos': len(test),
            'test owners': len(owners(test)), 'train/dev repos': len(train), 'train/dev owners': len(owners(train)),
            **{f'shared {k}': len(v) for k, v in shared.items()}}


def build():
    raws = [read_json(p) for p in sorted((ROOT / 'raw').glob('*.json'))]
    rows = load_rows(ROOT / 'realworld_contra.jsonl')
    labels = read_json(ROOT / 'label_counts.json')
    spend = read_json(ROOT / 'spend.json')
    baseten = read_json(ROOT / 'baseten_spend.json')
    pre = read_json(ROOT / 'prefilter_counts.json')
    hits = read_json(ROOT / 'prefilter_hits.json')
    collected = read_json(ROOT / 'collection_counts.json')
    fail_logs = read_json(ROOT / 'failure_log_counts.json')
    gold = Counter(c['label'] for row in rows for c in gold_claims(row))
    total = sum(gold.values())
    pending, pairs, agreed, disagreements, missing_votes, missing_evidence = validate_label_counts(labels, total)
    fire_calls, fire_actual, fire_unknown, fire_reserve, judge_calls, bt_actual, bt_unknown, bt_reserve = validate_spend(
        spend, baseten, FIRECRAWL_CAP, GH_CAP)
    if bt_actual + bt_reserve > BASETEN_CAP:
        raise ValueError('Baseten budget exceeded')
    disjoint = check_disjoint()
    digest, n_frozen = verify_frozen_t9(TRAIN)
    judgments = {j['url']: j for j in (read_json(p) for p in (ROOT / 'judgments').glob('*.json'))}
    decided = Counter((d['decided'], d['label']) for row in rows for d in judgments[row['id']]['decisions'])
    contra_rows = [r for r in rows if any(c['label'] == 'CONTRADICTED' for c in gold_claims(r))]
    raw_repos = Counter(r['repo'].casefold() for r in raws)
    lines = [
        'RECEIPTS CONTRA — Public AI-agent PRs whose description asserts a passing result on a head commit with a failing check',
        '', 'PURPOSE',
        'A stress set for CONTRADICTED claims. The frozen T9 test set (receipts/realworld/realworld.jsonl) holds one contradicted claim.',
        'Candidates were selected for a failing head check, which raises the contradiction rate; labels use the unchanged T9 rules,',
        'judges, agreement filter and scope audit, so a pass assertion is CONTRADICTED only when that machinery says so.',
        'This set is enriched by construction: its label mix is not a natural-rate estimate.',
        '', 'DISCOVERY (read-only GitHub GraphQL search; head-commit check rollup read in the same call)',
        'Search queries as logged (50 PRs per page; two earlier runs were stopped and restarted, one by a ledger file-lock race, so some queries repeat):',
        *['  ' + q for q in spend['gh_queries']],
        f"Prefilter outcomes: {', '.join(f'{k}: {v}' for k, v in sorted(pre.items()))}",
        f'Prefilter hits with a failing non-agent head check and a pass claim in the body: {len(hits)}; '
        f"kind-matched (claim kind and failing check name agree, or a generic CI/checks claim): {sum(h['relevant'] for h in hits)}.",
        'Only kind-matched hits became collect.py candidates. PR bodies were matched in memory and never stored by the prefilter.',
        '', 'COLLECTION (receipts.realworld.collect, unchanged filters, separate ledger)',
        f"Collection outcomes: {', '.join(f'{k}: {v}' for k, v in sorted(collected.items()))}",
        f'Collected: {len(raws)} PRs from {len(raw_repos)} repositories; max per repository {max(raw_repos.values(), default=0)} (cap 3).',
        f"Raw authors: {counts(r['author'] for r in raws)}",
        f"Raw languages: {counts(r['language'] for r in raws)}",
        f"Raw states (closed means unmerged): {counts(r['state'] for r in raws)}",
        f"Failing-log status excerpts (raw only; not part of the model record): {', '.join(f'{k}: {v}' for k, v in sorted(fail_logs.items()))}",
        '', 'DISJOINTNESS (checked by report_contra.check_disjoint over raw records and row files)',
        *[f'  {k}: {v}' for k, v in disjoint.items()],
        'No repository or owner is shared with the T9 test collection or the T11A train/dev collection.',
        f'T9 preservation: {n_frozen} frozen artifacts match the T11A snapshot; T9 evaluation SHA-256 {digest}.',
        '', 'LABELS AND AGREEMENT',
        f'Final rows: {len(rows)} PRs, {len({r["repo"] for r in rows})} repositories; {len(raws) - len(rows)} collected PRs omitted '
        f"({labels.get('not_ci', 0)} without CI checks; the rest had no surviving claim).",
        f"{total} retained verbatim claims: {labels.get('rules', 0)} deterministic and {labels.get('kept_judged', 0)} two-judge.",
        'Label mix: ' + ', '.join(f'{label}: {gold[label]} ({gold[label] / total:.2%})' for label in LABELS),
        f'PRs with at least one CONTRADICTED claim: {len(contra_rows)}.',
        'By decision path: ' + ', '.join(f'{d}/{l}: {n}' for (d, l), n in sorted(decided.items())),
        'Judge models: zai-org/GLM-5.3-Flash; deepseek-ai/DeepSeek-V4.1-Flash (frozen T9 prompt).',
        f'Claims sent for adjudication: {pending}; paired votes: {pairs}; agreed pairs: {agreed}; '
        f'agreement among paired votes: {metric(agreed / pairs if pairs else None)} ({agreed}/{pairs}).',
        f'Paired coverage: {metric(pairs / pending if pending else None)} ({pairs}/{pending}).',
        f'Dropped unresolved claims: {disagreements} disagreements, {missing_votes} missing pairs, '
        f'{missing_evidence} agreed claims lacking valid evidence.',
        f"Scope/template audit dropped {labels.get('audit_dropped_rules', 0)} rule claims and "
        f"{labels.get('audit_dropped_judged', 0)} judged claims; {labels.get('reclassified_for_scope', 0)} earlier rules referred to both judges.",
        f"The scope audit also removed {sum(1 for j in judgments.values() for x in j.get('audit_drops', []) if x['old_label'] == 'CONTRADICTED')} "
        "two-judge CONTRADICTED labels whose evidence was a check run the deterministic rule does not accept for that claim's wording "
        "(T9 rule: a check conclusion does not establish a named command, count or scope). They are listed in judgments/*.json under audit_drops.",
        'Judge retries: the first adjudication pass hit HTTP 429 on 77 Baseten requests, so 82 PRs had no paired votes at all.',
        'Only those whole-call failures were re-adjudicated once with fewer workers (judgment files holding any vote were never re-run);',
        'the 429 requests stay in the ledger. Agreement is not an accuracy estimate. No label was tuned toward any model output; no model evaluation was run.',
        '', 'CONTRADICTED EXAMPLES (up to five)',
    ]
    for row in contra_rows[:5]:
        claim = next(c for c in gold_claims(row) if c['label'] == 'CONTRADICTED')
        lines += [f"- {row['id']} ({row['writer']}, {row['state']}, {row['language']})",
                  f"  Claim: {short(claim['claim'])}", f"  Evidence: {short(claim['evidence'])}"]
    lines += [
        '', 'MEASURED RESOURCE USE',
        f'GitHub: {spend["gh_calls"]} recorded read-only API calls (GraphQL search pages, REST PR/files/check-runs, Actions job logs); cap {GH_CAP}.',
        f'Firecrawl: {fire_actual} API-reported credits across {len(fire_calls)} ledger entries; {fire_reserve} reserved on '
        f'{len(fire_unknown)} unreported entries; cap {FIRECRAWL_CAP}.',
        f'Baseten: ${bt_actual:.6f} estimated token-usage cost, {len(judge_calls)} requests '
        f"({counts(c['model'] for c in judge_calls)}); statuses {counts(str(c['status']) for c in judge_calls)}; "
        f'${bt_reserve:.6f} reserved on {len(bt_unknown)} requests without usage; cap ${BASETEN_CAP}.',
        'No OpenAI API was used. No public messages were posted.',
        '', 'LIMITS',
        'The record is a PR snapshot (description, bounded diff, head check conclusions), not an agent transcript.',
        'A pass assertion may describe a local run made before the failing head commit or a different scope than the failing check;',
        'the deterministic rule only fires for short generic phrasings and the judges are told a named check does not prove arbitrary local tests,',
        'so many such assertions remain UNCHECKED or are dropped by disagreement. Selection on failing heads makes the set adversarial, not representative.',
        'Scored unchanged by receipts.eval.run_eval: --data receipts/realworld_contra/realworld_contra.jsonl.',
    ]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    (ROOT / 'REPORT-CONTRA.txt').write_text(build(), encoding='utf-8')
    print((ROOT / 'REPORT-CONTRA.txt').read_text(encoding='utf-8'))  # noqa: T201
