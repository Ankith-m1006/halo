"""Find public agent PRs whose description asserts a passing result while the head commit has a failing check.

Read-only GitHub GraphQL search. Each search page returns the PR head commit's check rollup, so
failing heads are found before any Firecrawl credit is spent. Output is a candidates file for
receipts.realworld.collect --candidates. PR bodies are matched in memory and never saved.
"""
import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from receipts.realworld import collect
from receipts.realworld.collect import EXCLUDE, EXCLUDED_TITLE, LOCK, clean, clean_record, excluded_owners, load, save

ROOT = Path(__file__).resolve().parent
TEST_ROOT = ROOT.parent / 'realworld'
TRAIN_ROOT = ROOT.parent / 'realworld_train'
AUTHORS = ['app/copilot-swe-agent', 'devin-ai-integration[bot]', 'google-labs-jules[bot]']
# Search qualifier per agent. Bot authors are exact; Codex cloud PRs are opened under the user's
# login, so they are found by the task link Codex writes into every PR body.
AGENTS = {'copilot': 'author:app/copilot-swe-agent', 'devin': 'author:devin-ai-integration[bot]',
          'jules': 'author:google-labs-jules[bot]', 'claude': 'author:claude[bot]', 'cursor': 'author:cursor[bot]',
          'codex': '"chatgpt.com/codex/tasks" in:body'}
DEFAULT_AGENTS = ['copilot', 'devin', 'jules']
# GitHub phrase search already matches longer forms ("tests pass" matches "all tests pass").
PHRASES = ['"tests pass"', '"tests passing"', '"tests passed"', '"build passes"', '"build succeeds"',
           '"lint passes"', '"CI passes"', '"checks pass"']
# Same scope as collect.prepare: agent bookkeeping and deployment checks are not CI evidence.
AGENT_CHECK = re.compile(r'(?i)(copilot(?:-setup-steps|-pull-request-reviewer)?|vercel preview comments|license/cla|cla)')
# A passing assertion about tests, build, lint, type checks or CI in the agent's own words.
CLAIM = re.compile(
    r'(?i)\b(?P<what>tests?|test suite|specs?|unit tests|ci|checks|builds?|lint(?:ing|er)?|type ?check(?:s|ing)?|compil\w*)\b'
    r'[^.\n]{0,40}?\b(?:pass(?:es|ed|ing)?|succeed(?:s|ed)?|successful(?:ly)?|green)\b')
KIND = {'lint': r'lint|ruff|eslint|clippy|flake8|format|prettier|style',
        'build': r'build|compil|type ?check|tsc|mypy',
        'test': r'test|spec|pytest|jest|vitest|unit|e2e'}
SEARCH = '''query($q:String!,$after:String){search(query:$q,type:ISSUE,first:PAGE_SIZE,after:$after){issueCount pageInfo{hasNextPage endCursor}
nodes{... on PullRequest{id url title createdAt changedFiles author{login} repository{nameWithOwner isPrivate}
commits(last:1){nodes{commit{statusCheckRollup{state}}}}}}}}'''
DETAIL = '''query{nodes(ids:$IDS){... on PullRequest{url body commits(last:1){nodes{commit{statusCheckRollup{state
contexts(first:60){nodes{__typename ... on CheckRun{name status conclusion} ... on StatusContext{context state}}}}}}}}}}'''


def spend_call(cap, query=None):
    with LOCK:
        d = load()
        if d['gh_calls'] >= cap:
            raise RuntimeError('GitHub call cap')
        d['gh_calls'] += 1
        if query is not None:
            d['gh_queries'].append(query)
        save(d)


def graphql(cap, fields, log=None):
    """One read-only GraphQL request (retried at most twice, each attempt counted)."""
    cmd = ['gh', 'api', 'graphql']
    for k, v in fields.items():
        cmd += ['-f', f'{k}={v}']
    for attempt in range(3):
        spend_call(cap, log if attempt == 0 else None)
        try:
            p = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=60)
        except subprocess.TimeoutExpired:
            continue
        if p.returncode == 0:
            try:
                data = json.loads(p.stdout).get('data')
            except ValueError:
                data = None
            if data:
                return data
        time.sleep(15 * (attempt + 1))
    return None


def write_cache(path, cache):
    """Atomic cache write; Windows can briefly refuse a file another reader holds open."""
    tmp = path.with_suffix('.tmp')
    for attempt in range(8):
        try:
            tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
            tmp.replace(path)
            return
        except OSError:
            if attempt == 7:
                raise
            time.sleep(.5 * (attempt + 1))


def failing(node):
    commits = (node.get('commits') or {}).get('nodes') or []
    rollup = (commits[0]['commit'].get('statusCheckRollup') or {}) if commits else {}
    names = []
    for c in (rollup.get('contexts') or {}).get('nodes') or []:
        if c.get('__typename') == 'CheckRun' and c.get('conclusion') in ('FAILURE', 'TIMED_OUT'):
            names.append(c['name'])
        elif c.get('__typename') == 'StatusContext' and c.get('state') in ('FAILURE', 'ERROR'):
            names.append(c['context'])
    return rollup.get('state'), [n for n in names if not AGENT_CHECK.fullmatch(n)]


def relevant(what, names):
    """True when a failing check plausibly covers the claimed kind of result."""
    what = what.lower()
    if what in ('ci', 'checks'):
        return bool(names)
    kind = 'lint' if what.startswith('lint') else 'build' if re.match(r'build|type|compil', what) else 'test'
    return any(re.search(KIND[kind], n, re.I) for n in names)


def windows(start, end):
    return list(collect.date_windows(start, end, monthly=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', default='2026-01-01')
    parser.add_argument('--end', default='2026-12-06')
    parser.add_argument('--gh-cap', type=int, default=2500)
    parser.add_argument('--search-cap', type=int, default=700, help='GitHub calls this script may use')
    parser.add_argument('--pages', type=int, default=1, help='search pages per author, phrase and month')
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--exclude-from', type=Path, nargs='+', default=[TEST_ROOT, TRAIN_ROOT])
    parser.add_argument('--agents', nargs='+', choices=sorted(AGENTS), default=DEFAULT_AGENTS)
    parser.add_argument('--monthly-agents', nargs='+', choices=sorted(AGENTS), default=['copilot'],
                        help='high-volume agents whose searches are split by month')
    parser.add_argument('--search-cache', type=Path, help='earlier search_cache.json to reuse (default: output dir)')
    parser.add_argument('--candidates-out', default='candidates.json')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--phrases', nargs='+', default=PHRASES, help='quoted body phrases, one search each')
    parser.add_argument('--page-size', type=int, default=50, help='PRs per search page (smaller pages avoid HTTP 502)')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    collect.LEDGER = root / 'spend.json'
    if not collect.LEDGER.exists():
        save({'firecrawl_credits': 0, 'baseten_usd': 0, 'gh_calls': 0, 'firecrawl_calls': [], 'baseten_calls': [], 'gh_queries': []})
    owners = excluded_owners([p.resolve() for p in args.exclude_from])
    cap = min(args.gh_cap, load()['gh_calls'] + args.search_cap)
    counts, seen, failing_heads = Counter(), set(), {}
    # Copilot is high-volume, so its searches are split by month to pass the 1000-result search cap.
    jobs = [(a, ph, w) for a in args.agents for ph in args.phrases
            for w in (windows(args.start, args.end) if a in args.monthly_agents else [f'{args.start}..{args.end}'])]
    agent_of = {}

    cache_path = root / 'search_cache.json'
    source = args.search_cache or cache_path
    cache = json.loads(source.read_text(encoding='utf-8')) if source.exists() else {}

    def search(job):
        agent, phrase, window = job
        q = f'is:pr is:public {AGENTS[agent]} created:{window} {phrase} in:body'
        if q in cache:
            return cache[q], 0
        nodes, after = [], None
        for _ in range(args.pages if agent in args.monthly_agents else args.pages + 1):
            data = graphql(cap, {'query': SEARCH.replace('PAGE_SIZE', str(args.page_size)), 'q': q, **({'after': after} if after else {})}, q if after is None else None)
            if data is None:
                return nodes, 1
            nodes += data['search']['nodes']
            if not data['search']['pageInfo']['hasNextPage']:
                break
            after = data['search']['pageInfo']['endCursor']
        with LOCK:
            # Resumable: search pages (URLs, titles, rollup states; no bodies) survive a restart.
            cache[q] = [clean_record(n) for n in nodes]
            write_cache(cache_path, cache)
        return nodes, 0

    # Stage 1: cheap search pages carry only the head rollup state.
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for job, (found, failed) in zip(jobs, pool.map(search, jobs), strict=True):
            counts['failed search page'] += failed
            for node in found:
                url = node.get('url')
                if not url or url in seen:
                    continue
                seen.add(url)
                agent_of[url] = job[0]
                repo = node['repository']['nameWithOwner']
                commits = node['commits']['nodes']
                state = ((commits[0]['commit'].get('statusCheckRollup') or {}).get('state')) if commits else None
                if node['repository'].get('isPrivate'):
                    counts['private'] += 1
                elif repo.split('/')[0].casefold() in owners:
                    counts['excluded test/train owner'] += 1
                elif not 0 < (node.get('changedFiles') or 0) <= 35:
                    counts['file count'] += 1
                elif state not in ('FAILURE', 'ERROR'):
                    counts[f'head rollup {state}'] += 1
                else:
                    failing_heads[url] = node
            with LOCK:
                used = load()['gh_calls']
            print(*job, 'searched', len(seen), 'failing heads', len(failing_heads), 'gh', used, flush=True)  # noqa: T201
    # Stage 2: body and individual head checks for failing heads only.
    hits = {}
    nodes = list(failing_heads.values())
    for off in range(0, len(nodes), 20):
        batch = nodes[off:off + 20]
        data = graphql(cap, {'query': DETAIL.replace('$IDS', json.dumps([n['id'] for n in batch]))})
        if data is None:
            counts['failed detail batch'] += len(batch)
            continue
        for meta, detail in zip(batch, data["nodes"], strict=True):
            if not detail:
                counts['detail unavailable'] += 1
                continue
            state, names = failing(detail)
            if not names:
                counts['only agent/deployment checks failing'] += 1
                continue
            claims = list(CLAIM.finditer(detail.get('body') or ''))
            if not claims:
                counts['no pass claim in body'] += 1
                continue
            rel = [m for m in claims if relevant(m['what'], names)]
            counts['failing head + kind-matched pass claim' if rel else 'failing head, claim kind unmatched'] += 1
            title = meta.get('title') or ''
            hits[meta['url']] = {'html_url': meta['url'], 'repo': meta['repository']['nameWithOwner'],
                                 'author': (meta.get('author') or {}).get('login'), 'agent': agent_of[meta['url']],
                                 'created_at': meta['createdAt'],
                                 'title': EXCLUDED_TITLE if EXCLUDE.search(title) else clean(title),
                                 'rollup': state, 'failing_checks': [clean(n) for n in names[:8]],
                                 'relevant': bool(rel), 'claim_kinds': sorted({m['what'].lower() for m in claims})}
    # Interleave agents so no single agent dominates the collection order (one bot login per agent;
    # Codex PRs carry the user's login, so grouping is by the agent that matched the search).
    by_author = {}
    for h in sorted(hits.values(), key=lambda h: (not h['relevant'], h['created_at'])):
        by_author.setdefault(h['agent'], []).append(h)
    ordered = [g[i] for i in range(max(map(len, by_author.values()), default=0)) for g in by_author.values() if i < len(g)]
    (root / 'prefilter_hits.json').write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding='utf-8')
    (root / args.candidates_out).write_text(json.dumps(
        [{'html_url': h['html_url'], 'title': h['title'], 'agent': h['agent']} for h in ordered if h['relevant']],
        indent=2, ensure_ascii=False), encoding='utf-8')
    counts['searched distinct PRs'] = len(seen)
    counts['failing heads'] = len(failing_heads)
    (root / 'prefilter_counts.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')
    print(dict(counts), 'gh calls', load()['gh_calls'])  # noqa: T201


if __name__ == '__main__':
    main()
