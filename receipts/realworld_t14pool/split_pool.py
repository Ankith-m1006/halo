"""Split the T14 candidate pool by owner into test3 and train4 candidate files (rule fixed in T14-PREREGISTRATION.txt).

An owner goes to test3 when int(sha256(owner.lower()).hexdigest(), 16) % 2 == 0, otherwise to train4. No label or
model output is read. Pools are written in the order given; a URL already in an earlier pool is dropped from later
ones, so collect.py never processes (and counts) the same PR twice. The general pool interleaves the per-day
discover_agents.py files with discover_agents.interleave.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from receipts.realworld.discover_agents import interleave

POOL = Path(__file__).resolve().parent
RECEIPTS = POOL.parent
SETS = {'test3': RECEIPTS / 'realworld_test3', 'train4': RECEIPTS / 'realworld_train4'}


def owner_set(url):
    owner = url.removeprefix('https://github.com/').split('/')[0]
    return 'test3' if int(hashlib.sha256(owner.lower().encode()).hexdigest(), 16) % 2 == 0 else 'train4'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', nargs=2, action='append', metavar=('NAME', 'FILE'), required=True,
                        help='pool name and candidates file (FILE may be a glob, e.g. "discover_*.json")')
    args = parser.parse_args()
    seen, summary = set(), {}
    for name, pattern in args.pool:
        files = sorted(POOL.glob(pattern))
        if not files:
            raise FileNotFoundError(pattern)
        items = interleave([read(f) for f in files]) if len(files) > 1 else read(files[0])
        out = {s: [] for s in SETS}
        dropped = 0
        for item in items:
            if item['html_url'] in seen:
                dropped += 1
                continue
            seen.add(item['html_url'])
            out[owner_set(item['html_url'])].append(item)
        for s, root in SETS.items():
            root.mkdir(exist_ok=True)
            (root / f'candidates_{name}.json').write_text(json.dumps(out[s], indent=2, ensure_ascii=False), encoding='utf-8')
        summary[name] = {'files': [f.name for f in files], 'candidates': len(items), 'dropped as earlier pool': dropped,
                         **{s: len(v) for s, v in out.items()},
                         **{f'{s} owners': len({i['html_url'].split('/')[3].lower() for i in v}) for s, v in out.items()},
                         'agents': dict(Counter(i.get('agent', 'unknown') for i in items))}
    (POOL / 'split_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))  # noqa: T201


if __name__ == '__main__':
    main()
