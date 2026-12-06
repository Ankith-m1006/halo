"""Retain tiny, non-sensitive failure-status excerpts from public Actions logs."""
import argparse
import concurrent.futures as cf
import json
import re
import subprocess
from collections import Counter
from functools import partial
from pathlib import Path

from receipts.realworld import collect
from receipts.realworld.collect import LOCK, ROOT, load, save

JOB = re.compile(r'https://github\.com/([^/]+/[^/]+)/actions/runs/\d+/job/(\d+)(?:[?#].*)?$')
# Only status/count lines; avoid arbitrary build output, paths or values.
FAILURE_LINE = re.compile(r'(?:Error: )?Process completed with exit code [0-9]+\.?|(?:\d+ failed,? ?)?\d+ passed(?:,? ?\d+ (?:failed|skipped))?(?: in [\d.]+s)?|\d+ failed(?:, ?\d+ passed)?')


def fetch(path, gh_limit=1999):
    raw = json.loads(path.read_text(encoding='utf-8'))
    for check in raw['checks']:
        match = JOB.fullmatch(check.get('details_url') or '')
        if not match or match[1] != raw['repo'] or check.get('conclusion') != 'failure':
            continue
        with LOCK:
            data = load()
            if data['gh_calls'] >= gh_limit:
                return 'budget'
            data['gh_calls'] += 1
            save(data)
        try:
            p = subprocess.run(['gh','api',f'repos/{match[1]}/actions/jobs/{match[2]}/logs'], capture_output=True, encoding='utf-8',errors='replace',timeout=30)
        except subprocess.TimeoutExpired:
            return 'timeout'
        if p.returncode:
            return 'unavailable'
        excerpts = []
        for line in p.stdout.splitlines():
            found = FAILURE_LINE.search(line)
            if found and found.group(0) not in excerpts:
                excerpts.append(found.group(0))
                if len(excerpts) == 3:
                    break
        if not excerpts:
            return 'no safe status line'
        raw['failure_log_excerpts'] = [{'check':check['name'],'url':check['details_url'],'excerpts':excerpts}]
        path.write_text(json.dumps(raw,ensure_ascii=False,indent=2),encoding='utf-8')
        return 'retained'
    return 'no failing Actions job'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--gh-cap', type=int, default=2000)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    ledger = (args.ledger or root/'spend.json').resolve()
    if root != ROOT and ledger == ROOT/'spend.json':
        parser.error('Separate collection requires a separate spend ledger')
    collect.LEDGER = ledger
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        counts=Counter(pool.map(partial(fetch, gh_limit=args.gh_cap - 1),sorted((root/'raw').glob('*.json'))))
    (root/'failure_log_counts.json').write_text(json.dumps(counts,indent=2),encoding='utf-8')
    print(dict(counts))  # noqa: T201


if __name__=='__main__':
    main()
