"""Discover public AI-agent PRs of several agents for receipts.realworld.collect --candidates.

Read-only GitHub REST issue search, one page per agent, PR state and date window, logged in the
collection's spend ledger. Unlike collect.discover it covers Jules, Claude, Cursor and Codex as well as
Copilot and Devin; selection does not look at CI results, so the mix is not enriched for failing checks.
"""
import argparse
import json
import time
from datetime import date, timedelta
from pathlib import Path

from receipts.realworld import collect
from receipts.realworld.collect import EXCLUDE, EXCLUDED_TITLE, clean, excluded_owners, load, save
from receipts.realworld_contra.prefilter import AGENTS

STATES = ('is:merged', 'is:closed is:unmerged', 'is:open')


def windows(start, end, months):
    """Consecutive windows of `months` calendar months (the last one ends at `end`)."""
    monthly = list(collect.date_windows(start, end, monthly=True))
    out = []
    for i in range(0, len(monthly), months):
        group = monthly[i:i + months]
        out.append(group[0].split('..')[0] + '..' + group[-1].split('..')[1])
    return out


def hour_windows(window, hours):
    """Split a date window into `hours`-long UTC created: ranges (24 must be a multiple of `hours`)."""
    first, last = (date.fromisoformat(d) for d in window.split('..'))
    out = []
    while first <= last:
        for h in range(0, 24, hours):
            out.append(f'{first}T{h:02d}:00:00Z..{first}T{h + hours - 1:02d}:59:59Z')
        first += timedelta(days=1)
    return out


def keep(item, agent):
    """Bot agents must be the PR author; Codex PRs carry the user's login and are matched by body link."""
    if 'pull_request' not in item:
        return False
    return agent == 'codex' or item['user']['type'] == 'Bot'


def interleave(lists):
    out, seen = [], set()
    for i in range(max(map(len, lists), default=0)):
        for group in lists:
            if i < len(group) and group[i]['html_url'] not in seen:
                seen.add(group[i]['html_url'])
                out.append(group[i])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='candidates JSON to write')
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--agents', nargs='+', choices=sorted(AGENTS), default=sorted(AGENTS))
    parser.add_argument('--start', default='2026-01-01')
    parser.add_argument('--end', default='2026-12-06')
    parser.add_argument('--window-months', type=int, default=3)
    parser.add_argument('--exclude-from', type=Path, nargs='+', default=[])
    parser.add_argument('--gh-cap', type=int, default=4000)
    parser.add_argument('--hours', type=int, choices=(1, 2, 3, 4, 6, 8, 12),
                        help='split each day into windows of this many hours (one search page each)')
    parser.add_argument('--pause', type=float, default=2.1, help='seconds between search calls (REST search: 30/min)')
    args = parser.parse_args()
    collect.LEDGER = args.ledger.resolve()
    collect.GH_CAP = args.gh_cap
    if not collect.LEDGER.exists():
        save({'firecrawl_credits': 0, 'baseten_usd': 0, 'gh_calls': 0, 'firecrawl_calls': [], 'baseten_calls': [], 'gh_queries': []})
    if args.output.exists():
        print('exists', args.output)  # noqa: T201
        return
    owners = excluded_owners([p.resolve() for p in args.exclude_from]) if args.exclude_from else frozenset()
    lists = []
    spans = windows(args.start, args.end, args.window_months)
    if args.hours:
        spans = [w for span in spans for w in hour_windows(span, args.hours)]
    for window in spans:
        for agent in args.agents:
            for state in STATES:
                q = f'is:pr is:public created:{window} {AGENTS[agent]} {state}'
                r = collect.gh('search/issues', q=q, per_page=100, sort='created', order='desc')
                if r is None:
                    time.sleep(65)
                    r = collect.gh('search/issues', q=q, per_page=100, sort='created', order='desc')
                time.sleep(args.pause)
                if not r:
                    continue
                lists.append([{'html_url': i['html_url'], 'agent': agent,
                               'title': EXCLUDED_TITLE if EXCLUDE.search(i['title']) else clean(i['title'])}
                              for i in r['items'] if keep(i, agent)
                              and i['html_url'].removeprefix('https://github.com/').split('/')[0].casefold() not in owners])
                print(window, agent, state, len(lists[-1]), 'gh', load()['gh_calls'], flush=True)  # noqa: T201
    items = interleave(lists)
    args.output.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding='utf-8')
    print('candidates', len(items))  # noqa: T201


if __name__ == '__main__':
    main()
