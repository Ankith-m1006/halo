"""Run the unchanged collect.py over one set's candidate pools in rate-limit-sized slices.

collect.py remembers only scraped URLs, so a restart would re-process (and re-count) candidates it had rejected
before scraping. This driver therefore applies collect.py's own eligibility (owner exclusion is already done by
the pool; at most 3 candidates per repository, counted from saved raw files at the start of each pool) once,
cuts the eligible list into slices, and runs collect.py once per slice with a GitHub cap that covers the slice
(3 calls per candidate) only when the core rate limit has that much left. Finished slices are recorded in
<set>/collect_slices.json, so a killed run resumes at the next slice; a slice cut short is re-run as a whole.
"""
import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

POOL = Path(__file__).resolve().parent
RECEIPTS = POOL.parent
HALO = RECEIPTS.parent
EARLIER = ['realworld', 'realworld_train', 'realworld_contra', 'realworld_contra_train', 'realworld_test2']


def core_remaining():
    p = subprocess.run(['gh', 'api', 'rate_limit', '--jq', '.resources.core.remaining,.resources.core.reset'],
                       capture_output=True, encoding='utf-8', timeout=60)
    remaining, reset = p.stdout.split()
    return int(remaining), int(reset)


def raw_counts(root):
    return Counter(json.loads(p.read_text(encoding='utf-8'))['repo'].casefold() for p in (root / 'raw').glob('*.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('set', choices=['test3', 'train4'])
    parser.add_argument('--pools', nargs='+', required=True, help='pool names in collection order (candidates_<name>.json)')
    parser.add_argument('--slice', type=int, default=500)
    parser.add_argument('--firecrawl-cap', type=int, default=1500)
    args = parser.parse_args()
    root = RECEIPTS / f'realworld_{args.set}'
    (root / 'raw').mkdir(parents=True, exist_ok=True)
    (root / 'slices').mkdir(exist_ok=True)
    state_path = root / 'collect_slices.json'
    done = json.loads(state_path.read_text(encoding='utf-8')) if state_path.exists() else []
    ledger = root / 'spend.json'
    for pool in args.pools:
        items = json.loads((root / f'candidates_{pool}.json').read_text(encoding='utf-8'))
        plan = root / 'slices' / f'{pool}_plan.json'
        if plan.exists():
            eligible = json.loads(plan.read_text(encoding='utf-8'))
        else:
            repos, eligible = raw_counts(root), []
            for item in items:
                repo = item['html_url'].removeprefix('https://github.com/').split('/pull/')[0].casefold()
                if repos[repo] < 3:
                    repos[repo] += 1
                    eligible.append(item)
            plan.write_text(json.dumps(eligible, indent=2, ensure_ascii=False), encoding='utf-8')
        print(pool, 'candidates', len(items), 'eligible', len(eligible), flush=True)  # noqa: T201
        for n, off in enumerate(range(0, len(eligible), args.slice)):
            name = f'{pool}_{n:03d}'
            if name in done:
                continue
            chunk = eligible[off:off + args.slice]
            path = root / 'slices' / f'{name}.json'
            path.write_text(json.dumps(chunk, indent=2, ensure_ascii=False), encoding='utf-8')
            need = 3 * len(chunk) + 200
            while True:
                remaining, reset = core_remaining()
                if remaining >= need:
                    break
                wait = max(60, reset - time.time() + 30)
                print(name, 'core remaining', remaining, 'need', need, 'waiting', int(wait), 's', flush=True)  # noqa: T201
                time.sleep(wait)
            used = json.loads(ledger.read_text(encoding='utf-8-sig'))['gh_calls'] if ledger.exists() else 0
            cmd = [sys.executable, '-m', 'receipts.realworld.collect', '--output-dir', str(root), '--candidates', str(path),
                   '--ledger', str(ledger), '--start', '2026-12-06', '--end', '2026-12-11',
                   '--exclude-from', *[str(RECEIPTS / e) for e in EARLIER],
                   '--gh-cap', str(used + 3 * len(chunk) + 10), '--firecrawl-cap', str(args.firecrawl_cap),
                   '--target', '100000']
            print(name, 'running', len(chunk), 'candidates', flush=True)  # noqa: T201
            r = subprocess.run(cmd, cwd=HALO)
            if r.returncode:
                raise SystemExit(f'collect.py failed on {name} (exit {r.returncode}); rerun to resume')
            done.append(name)
            state_path.write_text(json.dumps(done, indent=2), encoding='utf-8')
    print('done', args.set, 'raw', len(list((root / 'raw').glob('*.json'))), flush=True)  # noqa: T201


if __name__ == '__main__':
    main()
