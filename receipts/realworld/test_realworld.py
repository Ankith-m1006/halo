"""CPU integrity checks for the T9 holdout and its budget ledger."""
import json
from collections import Counter
from pathlib import Path

from receipts.eval.dataset import gold_claims, load_rows, unpack
from receipts.eval.parser_t3 import parse_ids
from receipts.eval.run_eval import prompt
from receipts.realworld.collect import EMAIL, SECRET, key

ROOT = Path(__file__).resolve().parent


def test_data_integrity():
    rows = load_rows(ROOT/'realworld.jsonl')
    assert rows
    ids = set()
    for row in rows:
        assert row['id'] not in ids
        ids.add(row['id'])
        assert row['split'] == 'eval'
        session, desc = unpack(row)
        claims = gold_claims(row)
        assert claims and len(claims) == len(row['claim_types'])
        assert all(c['claim'] in desc for c in claims)
        output = json.dumps([{'id': i, 'label': c['label'], 'evidence': c['evidence']} for i,c in enumerate(claims,1)])
        votes, invalid, wrong = parse_ids(output, session, len(claims))
        assert not invalid and not wrong
        assert all(votes[i]['evidence'] == c['evidence'] for i,c in enumerate(claims,1))
        assert 'Claims to label:' in prompt(row)[1]['content']
        assert len(prompt(row)[1]['content'].encode()) <= 30000  # coarse guard; GPU evaluator checks actual tokens
    assert max(Counter(r['repo'] for r in rows).values()) <= 3


def test_raw_correspondence():
    raw = [json.loads(p.read_text(encoding='utf-8')) for p in (ROOT/'raw').glob('*.json')]
    by_url = {r['url']:r for r in raw}
    assert len(by_url) == len(raw)
    assert max(Counter(r['repo'] for r in raw).values()) <= 3
    for row in load_rows(ROOT/'realworld.jsonl'):
        r = by_url[row['id']]
        _, desc = unpack(row)
        assert desc == r['description']
        assert r['created_at'].startswith('2026')
        assert all(c['head_sha'] == r['head_sha'] for c in r['checks'])
        assert r['description_source'].startswith('Firecrawl')


def test_no_emails_or_credentials():
    # Test only retained data/artifacts, not the source regex literals.
    secrets = [key(n) for n in ('FIRECRAWL_API_KEY','BASETEN_API_KEY')]
    for path in ROOT.rglob('*'):
        if path.suffix not in ('.json','.jsonl','.txt') or not path.is_file():
            continue
        content = path.read_text(encoding='utf-8')
        assert not EMAIL.search(content), f'email in {path.name}'
        assert not SECRET.search(content), f'credential pattern in {path.name}'
        assert not any(s and s in content for s in secrets), f'actual secret in {path.name}'


def test_budgets():
    data = json.loads((ROOT/'spend.json').read_text(encoding='utf-8'))
    assert data['firecrawl_credits'] == sum(c['credits'] for c in data['firecrawl_calls'] if isinstance(c['credits'],(int,float)))
    assert data['firecrawl_credits'] + sum(c.get('reserve',10) for c in data['firecrawl_calls'] if c['credits'] is None) <= 2000
    assert abs(data['baseten_usd'] - sum(c['usd'] for c in data['baseten_calls'] if c['usd'] is not None)) < 1e-8
    assert data['baseten_usd'] + sum(c['reserve'] for c in data['baseten_calls'] if c['usd'] is None) <= 2
    assert data['gh_calls'] <= 2000
