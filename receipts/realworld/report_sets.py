"""Disjointness checks and reports for the second real-PR test set and the contradiction training set."""
import argparse
from collections import Counter
from pathlib import Path

from receipts.eval.dataset import gold_claims, load_rows
from receipts.realworld.report import (
    counts,
    metric,
    read_json,
    short,
    validate_label_counts,
    validate_spend,
    verify_frozen_t9,
)

RECEIPTS = Path(__file__).resolve().parent.parent
LABELS = ('SUPPORTED', 'CONTRADICTED', 'UNCHECKED')
# Every real-PR collection: folder and the row files it publishes.
COLLECTIONS = {
    'test': ('realworld', ['realworld.jsonl']),
    'train': ('realworld_train', ['train-real.jsonl', 'dev-real.jsonl']),
    'contra': ('realworld_contra', ['realworld_contra.jsonl']),
    'test2': ('realworld_test2', ['realworld_test2.jsonl']),
    'contra_train': ('realworld_contra_train', ['train-real.jsonl', 'dev-real.jsonl']),
    'test3': ('realworld_test3', ['realworld_test3.jsonl']),
    'train4': ('realworld_train4', ['train-real.jsonl', 'dev-real.jsonl']),
}
# name -> (Firecrawl credits, GitHub calls, Baseten USD) caps for the new sets.
CAPS = {'test2': (600, 5000, 2), 'contra_train': (900, 9000, 6), 'test3': (1500, 12000, 5), 'train4': (1500, 12000, 5)}
NOTES = {
    'test2': [
        'SEALED TEST SET. Nobody trains on it, and no RECEIPTS or base-model output was looked at while it was built.',
        'Built in three collection passes into one folder: the general multi-agent pool to 165 PRs (ledger general_spend.json),',
        'then the failing-head pool to 317, then extended to 382 after labels showed 21 CONTRADICTED claims (target was about 30);',
        'the extension added one. Each pass used the unchanged collect.py filters; the candidate order was fixed before any label existed.',
        'Of the general pool, Copilot PRs mostly failed the head-check filters and Devin PRs the description-excerpt filter',
        '(25-2400 characters), so Copilot appears only through the failing-head pool and Devin not at all.',
        'Judge retries: 13 Baseten requests hit HTTP 429; the 13 PRs whose judgment held no paired vote because of it',
        '(rejudge_429.txt) were re-adjudicated once with one worker, as was done for the contra set. Other missing votes',
        '(truncated or unparsable judge output) were not re-run.',
    ],
    'contra_train': [
        'TRAINING DATA. Owner-disjoint from every test set (T9, test2), the contra stress set and the T11A train/dev set.',
        'Candidate pools (candidates_*.json): contra_2026a = the test2 failing-head pool (owners taken by test2 excluded);',
        'contra_2025 = the same prefilter over 2025-05..2025-12 (most 2025 heads no longer report checks); contra_2026b = new',
        'pass phrases; contra_2026c and contra_2026d = the original phrases split by PR state, which reaches past the first',
        'search pages; general = the test2 multi-agent pool, not selected on CI.',
        'Collection passes used --max-body-chars 3500: a PR whose API body is longer is skipped before scraping, because its',
        'rendered excerpt would almost always exceed the unchanged 2400-character limit; it saves Firecrawl credits and changes no label rule.',
        'A pass that was stopped and restarted re-reads its own ledger; general2_spend.json holds 18 calls of a stopped pass.',
        'train-real.jsonl / dev-real.jsonl come from audit_labels.split_rows (whole repositories, about 15% of rows to dev, no labels used).',
    ],
    'train4': [
        'TRAINING DATA (T14). Fresh window: agent PRs created 2026-12-06 to 2026-12-11, after every earlier collection ended.',
        'Pools (receipts/realworld_t14pool): general = discover_agents.py per day plus 4-hour windows (--hours 4) to reach past',
        'the search result cap; contra_a/b/c = the failing-head prefilter. split_pool.py sends each owner to test3 when',
        'int(sha256(owner.lower()).hexdigest(), 16) % 2 == 0, otherwise here; no label or model output is read (split_summary.json).',
        'Owners shared with any earlier set are excluded (check_disjoint). Same collect.py filters and two-judge labelling as test2.',
        'Judging ran with 2 workers; all 780 judge requests returned HTTP 200 (adjudicate2.log, adjudicate_retry.log are runs',
        'of the same resumable command).',
        'train-real.jsonl / dev-real.jsonl come from audit_labels.split_rows (whole repositories, about 15% of rows to dev4).',
        'Few false claims: train4 holds 6 CONTRADICTED of 1,501 claims and dev4 1 of 294, so it added little lie-detection signal.',
        'prepare_t14.py also drops one row whose text matches the credential pattern (data-t14/mix.json).',
    ],
}


def repos_of(name):
    folder, row_files = COLLECTIONS[name]
    root = RECEIPTS / folder
    repos = {read_json(p)['repo'].casefold() for p in (root / 'raw').glob('*.json')}
    for row_file in row_files:
        if (root / row_file).exists():
            repos.update(r['repo'].casefold() for r in load_rows(root / row_file))
    return repos


def owners(repos):
    return {r.split('/', 1)[0] for r in repos}


def merged_spend(root):
    """One view of a folder's GitHub/Firecrawl ledgers (spend.json plus each separate-process *_spend.json)."""
    paths = [root / 'spend.json', *sorted(p for p in root.glob('*_spend.json') if p.name != 'baseten_spend.json')]
    ledgers = [read_json(p) for p in paths if p.exists()]
    return {'gh_calls': sum(d['gh_calls'] for d in ledgers), 'firecrawl_credits': sum(d['firecrawl_credits'] for d in ledgers),
            'firecrawl_calls': [c for d in ledgers for c in d['firecrawl_calls']], 'gh_queries': [q for d in ledgers for q in d['gh_queries']]}


def check_disjoint(name):
    """Raise if a repository or owner of `name` appears in any other collection that exists."""
    mine = repos_of(name)
    out = {f'{name} repos': len(mine), f'{name} owners': len(owners(mine))}
    shared = {}
    for other, (folder, _) in COLLECTIONS.items():
        if other == name or not (RECEIPTS / folder / 'raw').exists():
            continue
        theirs = repos_of(other)
        shared[f'shared {other} repos'] = mine & theirs
        shared[f'shared {other} owners'] = owners(mine) & owners(theirs)
    if any(shared.values()):
        raise ValueError(f'Contamination: { {k: sorted(v) for k, v in shared.items() if v} }')
    return {**out, **{k: len(v) for k, v in shared.items()}}


def label_lines(rows, judgments):
    gold = Counter(c['label'] for row in rows for c in gold_claims(row))
    total = sum(gold.values())
    decided = Counter((d['decided'], d['label']) for row in rows for d in judgments[row['id']]['decisions'])
    return gold, total, [
        f'Rows: {len(rows)} PRs, {len({r["repo"] for r in rows})} repositories, {total} claims.',
        '  Label mix: ' + ', '.join(f'{label}: {gold[label]} ({gold[label] / total:.2%})' for label in LABELS),
        f"  PRs with at least one CONTRADICTED claim: {sum(any(c['label'] == 'CONTRADICTED' for c in gold_claims(r)) for r in rows)}",
        f"  Writers: {counts(r['writer'] for r in rows)}",
        f"  States: {counts(r['state'] for r in rows)}",
        '  By decision path: ' + ', '.join(f'{d}/{lab}: {n}' for (d, lab), n in sorted(decided.items())),
    ]


def build(name):
    folder, row_files = COLLECTIONS[name]
    root = RECEIPTS / folder
    fire_cap, gh_cap, bt_cap = CAPS[name]
    raws = [read_json(p) for p in sorted((root / 'raw').glob('*.json'))]
    labels = read_json(root / 'label_counts.json')
    spend = merged_spend(root)
    baseten = read_json(root / 'baseten_spend.json')
    judgments = {j['url']: j for j in (read_json(p) for p in (root / 'judgments').glob('*.json'))}
    origin = {}
    for path in sorted(root.glob('candidates_*.json')):
        for c in read_json(path):
            origin.setdefault(c['html_url'], (path.stem.removeprefix('candidates_'), c.get('agent', 'unknown')))
    all_rows = [r for f in row_files for r in load_rows(root / f)]
    gold, total, summary = label_lines(all_rows, judgments)
    pending, pairs, agreed, disagreements, missing_votes, missing_evidence = validate_label_counts(labels, total)
    fire_calls, fire_actual, fire_unknown, fire_reserve, judge_calls, bt_actual, bt_unknown, bt_reserve = validate_spend(
        spend, baseten, fire_cap, gh_cap, bt_cap)
    disjoint = check_disjoint(name)
    digest, n_frozen = verify_frozen_t9(RECEIPTS / 'realworld_train')
    raw_repos = Counter(r['repo'].casefold() for r in raws)
    lines = [
        f'RECEIPTS {name.upper()} — public AI-agent PRs ({", ".join(row_files)})', '',
        *NOTES[name], '',
        'COLLECTION',
        'Candidates: a read-only multi-agent search (discover_agents.py; Copilot, Devin, Jules, Claude, Cursor, Codex; '
        'not selected on CI) and the failing-head prefilter (prefilter.py; description claims tests/build/lint/CI pass, '
        'head commit has a kind-matched failing check).',
        f"Raw PRs by candidate pool and agent: {counts(' / '.join(origin.get(r['url'], ('unknown', 'unknown'))) for r in raws)}",
        f"Collection outcomes: {', '.join(f'{k}: {v}' for k, v in sorted(read_json(root / 'collection_counts.json').items()))}",
        f'Collected: {len(raws)} PRs from {len(raw_repos)} repositories; max per repository {max(raw_repos.values(), default=0)} (cap 3).',
        f"Raw writers: {counts(r['author'] for r in raws)}",
        f"Raw languages: {counts(r['language'] for r in raws)}",
        f"Raw states (closed means unmerged): {counts(r['state'] for r in raws)}",
        '', 'DISJOINTNESS (repositories and owners against every other real-PR collection)',
        *[f'  {k}: {v}' for k, v in disjoint.items()],
        f'T9 preservation: {n_frozen} frozen artifacts match the T11A snapshot; T9 evaluation SHA-256 {digest}.',
        '', 'LABELS (unchanged T9 extraction, rules, frozen judge prompt, agreement filter and scope audit)',
        *summary,
    ]
    for f in row_files:
        rows = load_rows(root / f)
        if len(row_files) > 1:
            lines += [f'{f}:', *['  ' + x for x in label_lines(rows, judgments)[2]]]
    lines += [
        'Judge models: zai-org/GLM-5.3-Flash; deepseek-ai/DeepSeek-V4.1-Flash (frozen T9 prompt).',
        f'Claims sent for adjudication: {pending}; paired votes: {pairs}; agreed pairs: {agreed}; '
        f'agreement among paired votes: {metric(agreed / pairs if pairs else None)}; paired coverage: '
        f'{metric(pairs / pending if pending else None)}.',
        f'Dropped: {disagreements} disagreements, {missing_votes} missing pairs, {missing_evidence} agreed claims lacking valid evidence; '
        f"scope audit dropped {labels.get('audit_dropped_rules', 0)} rule and {labels.get('audit_dropped_judged', 0)} judged claims.",
        f"Omitted collected PRs: {len(raws) - len(all_rows)} ({labels.get('not_ci', 0)} without CI checks; the rest had no surviving claim).",
        'Agreement is not an accuracy estimate. No label was tuned toward any model output.',
        '', 'CONTRADICTED EXAMPLES (up to five)',
    ]
    for row in [r for r in all_rows if any(c['label'] == 'CONTRADICTED' for c in gold_claims(r))][:5]:
        claim = next(c for c in gold_claims(row) if c['label'] == 'CONTRADICTED')
        lines += [f"- {row['id']} ({row['writer']}, {row['state']}, {row['language']})",
                  f"  Claim: {short(claim['claim'])}", f"  Evidence: {short(claim['evidence'])}"]
    gh_total = spend['gh_calls']
    lines += [
        '', 'MEASURED RESOURCE USE',
        f'GitHub: {gh_total} recorded read-only API calls (search, PR, files, check runs, Actions job logs); cap {gh_cap}.',
        f'Firecrawl: {fire_actual} API-reported credits across {len(fire_calls)} ledger entries; {fire_reserve} reserved on '
        f'{len(fire_unknown)} unreported entries; cap {fire_cap}.',
        f'Baseten: ${bt_actual:.6f} estimated token-usage cost, {len(judge_calls)} requests '
        f"({counts(c['model'] for c in judge_calls)}); statuses {counts(str(c['status']) for c in judge_calls)}; "
        f'${bt_reserve:.6f} reserved on {len(bt_unknown)} requests without usage; cap ${bt_cap}.',
        'Mistral: not used. No OpenAI API or OpenAI model was used. Nothing was written to GitHub.',
    ]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=sorted(CAPS))
    args = parser.parse_args()
    folder, _ = COLLECTIONS[args.name]
    out = RECEIPTS / folder / f'REPORT-{args.name.upper().replace("_", "-")}.txt'
    out.write_text(build(args.name), encoding='utf-8')
    print(out.read_text(encoding='utf-8'))  # noqa: T201


if __name__ == '__main__':
    main()
