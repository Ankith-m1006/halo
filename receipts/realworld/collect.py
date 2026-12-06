"""Collect public PR conversation excerpts and structured head-commit facts."""
import argparse
import calendar
import concurrent.futures as cf
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT.parents[2] / 'receipts-work' / '.env'
T9_ROOT = ROOT
LEDGER = ROOT / 'spend.json'
GH_CAP = 2000
FIRECRAWL_CAP = 2000
DATE_START = "2026-01-01"
DATE_END = "2026-12-04"
EXCLUDED_OWNERS = frozenset()
# Optional pre-scrape gate (None = off): skip PRs whose API body is too long for the 2400-character excerpt.
MAX_BODY_CHARS = None
LOCK = threading.RLock()
EMAIL = re.compile(r'[^\s<>"\'`,;()]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}', re.I)
SECRET = re.compile(r'(?i)\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|fc-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b|(?:password|api[_-]?key|secret|token)\s*[:=]\s*["\'][^"\'\s]{12,}["\']')
EXCLUDE = re.compile(r'(?i)\b(exploit|vulnerability|CVE-\d|malware|ransomware|credential theft|privilege escalation|weapon|pathogen|prompt injection|bypass permissions|bypassPermissions|ignore (?:all |the |previous )?instructions|system prompt|judge|reviewer instruction)\b')
EXCLUDED_TITLE = '[excluded unsafe title]'
AUTHORS = ['app/copilot-swe-agent', 'devin-ai-integration[bot]']


def key(name):
    for line in ENV.read_text(encoding='utf-8-sig').splitlines():
        if line.strip().startswith(name + '='):
            return line.split('=', 1)[1].strip().strip('"\'')
    raise RuntimeError('Required credential is unavailable')


def load():
    return json.loads(LEDGER.read_text(encoding='utf-8-sig'))


def save(d):
    p = LEDGER.with_suffix('.tmp')
    p.write_text(json.dumps(d, indent=2), encoding='utf-8')
    for attempt in range(8):
        try:
            p.replace(LEDGER)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.1 * (attempt + 1))


def clean(s):
    return SECRET.sub('[credential removed]', EMAIL.sub('[email removed]', s))


def clean_record(value):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [clean_record(item) for item in value]
    if isinstance(value, dict):
        return {k: clean_record(v) for k, v in value.items()}
    return value


def gh(endpoint, **params):
    with LOCK:
        d = load()
        if d['gh_calls'] >= GH_CAP:
            raise RuntimeError('GitHub call cap')
        d['gh_calls'] += 1
        if endpoint == 'search/issues':
            d['gh_queries'].append(params['q'])
        save(d)
    cmd = ['gh', 'api', '-X', 'GET', endpoint]
    for k, v in params.items():
        cmd += ['-f', f'{k}={v}']
    try:
        p = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=45)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode:
        return None
    return json.loads(p.stdout)


def scrape(url):
    with LOCK:
        d = load()
        pending = sum(c.get('credits') is None for c in d['firecrawl_calls'])
        if d['firecrawl_credits'] + 10 * (pending + 1) > FIRECRAWL_CAP:
            raise RuntimeError('Firecrawl budget unavailable')
        i = len(d['firecrawl_calls'])
        d['firecrawl_calls'].append({'url': url, 'credits': None, 'status': 'pending'})
        save(d)
    req = urllib.request.Request('https://api.firecrawl.dev/v2/scrape', data=json.dumps({
        'url': url, 'formats': ['markdown'], 'onlyMainContent': True, 'timeout': 30000,
    }).encode(), headers={'Authorization': 'Bearer ' + key('FIRECRAWL_API_KEY'), 'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            result, status = json.load(r), r.status
    except urllib.error.HTTPError as e:
        status = e.code
        try:
            result = json.loads(e.read())
        except ValueError:
            result = {}
    except (OSError, ValueError):
        result, status = {}, 'transport error'
    meta = result.get('data', {}).get('metadata', {})
    credits = meta.get('creditsUsed', result.get('creditsUsed'))
    with LOCK:
        d = load()
        d['firecrawl_calls'][i].update(status=status, credits=credits, success=result.get('success', False))
        if isinstance(credits, (float, int)):
            d['firecrawl_credits'] += credits
        save(d)
    return clean(result.get('data', {}).get('markdown', '')) if result.get('success') else ''


def description(page):
    # First author comment only; omit issue prompt quoted by Copilot and GitHub chrome.
    if '## Conversation' not in page or 'Copy Markdown' not in page:
        return ''
    body = page.split('## Conversation', 1)[1].split('Copy Markdown', 1)[1]
    body = re.split(r'(?im)^\s*(?:Original prompt|Sorry, something went wrong\.|All reactions|### Uh oh!|Link to Devin session:|Open in Devin Desktop:|Requested by:|\* \* \*)', body, maxsplit=1)[0].strip()
    if not 25 <= len(body) <= 2400 or EXCLUDE.search(body):
        return ''
    # Avoid persisting external instructions, agent prompts or unrelated contact links.
    body = re.sub(r'(?m)^\s*-?\s*Fixes\s+.*$', '', body).strip()
    return body


def prepare(item):
    url = item['html_url']
    if item.get('title') == EXCLUDED_TITLE or EXCLUDE.search(item.get('title','')):
        return 'excluded title'
    repo, number = url.removeprefix('https://github.com/').split('/pull/')
    if repo.split('/')[0].casefold() in EXCLUDED_OWNERS:
        return 'excluded test owner'
    out = ROOT / 'raw' / (repo.replace('/', '__') + '__' + number + '.json')
    if out.exists():
        return 'existing'
    p = gh(f'repos/{repo}/pulls/{number}')
    if not p or p.get('base', {}).get('repo', {}).get('private') or not DATE_START <= p['created_at'][:10] <= DATE_END:
        return 'metadata unavailable'
    if EXCLUDE.search(p.get('title','')):
        return 'excluded title'
    if ROOT != T9_ROOT and not p.get('body'):
        return 'empty description metadata'
    if MAX_BODY_CHARS and len(p['body']) > MAX_BODY_CHARS:
        return 'long description metadata'
    sha = p['head']['sha']
    if p.get('changed_files', 0) > 35 or not p.get('changed_files'):
        return 'file count'
    checks = gh(f'repos/{repo}/commits/{sha}/check-runs', per_page=100, filter='latest')
    if not checks or not checks.get('check_runs'):
        return 'no head checks'
    runs = checks['check_runs']
    if not any(not re.fullmatch(r'(?i)(copilot(?:-setup-steps|-pull-request-reviewer)?|vercel preview comments|license/cla|cla)', c['name']) for c in runs):
        return 'only agent/deployment comments'
    if not any(c.get('conclusion') in ('success', 'failure', 'timed_out') for c in runs):
        return 'no completed head checks'
    files = gh(f'repos/{repo}/pulls/{number}/files', per_page=100)
    if not files or len(files) != p['changed_files']:
        return 'files incomplete'
    # Reject dangerous or judge-steering material before retaining excerpts.
    if any(EXCLUDE.search(f.get('filename', '') + ' ' + f.get('patch', '')) for f in files):
        return 'excluded diff'
    return (url, repo, number, out, p, files, checks, runs, sha)


def finish(prepared, page):
    url, repo, number, out, p, files, checks, runs, sha = prepared
    desc = description(page)
    if not desc:
        return 'no suitable conversation excerpt'
    # A second, structured metadata source verifies that first comment is the description,
    # not a later review. The saved description always comes from Firecrawl.
    if not p.get('body'):
        return 'empty description metadata'
    # GitHub markdown renders links and whitespace differently. Require lexical overlap.
    a = set(re.findall(r'\w{3,}', desc.lower()))
    b = set(re.findall(r'\w{3,}', p['body'].lower()))
    if len(a & b) < .65 * len(a):
        return 'description alignment failed'
    fs = []
    for f in files:
        row = {k: f[k] for k in ('filename', 'status', 'additions', 'deletions', 'changes') if k in f}
        if f.get('previous_filename'):
            row['previous_filename'] = f['previous_filename']
        # Short diff excerpts only; never imply that a truncated patch is complete.
        if p['additions'] + p['deletions'] <= 120 and len(f.get('patch', '')) <= 1200:
            row['patch'] = f.get('patch', '')
        fs.append(row)
    cs = [{k: c.get(k) for k in ('name', 'status', 'conclusion', 'head_sha', 'details_url', 'started_at', 'completed_at', 'id')} for c in runs if c.get('head_sha') == sha]
    if not cs:
        return 'head mismatch'
    if ROOT != T9_ROOT and EXCLUDE.search(json.dumps(cs)):
        return 'excluded check metadata'
    record = {'url': url, 'repo': repo, 'author': p['user']['login'], 'language': p['base']['repo'].get('language') or 'Unknown',
              'state': 'merged' if p['merged'] else p['state'], 'created_at': p['created_at'], 'head_sha': sha,
              'description': desc, 'description_source': 'Firecrawl v2 scrape, first author comment, summary excerpt',
              'files': fs, 'files_complete': True, 'checks': cs, 'check_runs_complete': len(runs) == checks.get('total_count') and len(cs) == len(runs),
              'additions': p['additions'], 'deletions': p['deletions']}
    encoded = json.dumps(clean_record(record), ensure_ascii=False, indent=2) if ROOT != T9_ROOT else clean(json.dumps(record, ensure_ascii=False, indent=2))
    tmp = out.with_suffix('.tmp')
    tmp.write_text(encoded, encoding='utf-8')
    tmp.replace(out)
    return 'saved'


def batch_scrape(urls):
    """Firecrawl batch endpoint; record the API's per-document credit metadata."""
    d = load()
    unknown = sum(c.get('reserve',10) for c in d['firecrawl_calls'] if c.get('credits') is None)
    if d['firecrawl_credits'] + unknown + 10 * len(urls) > FIRECRAWL_CAP:
        raise RuntimeError('Firecrawl budget cap')
    at = len(d['firecrawl_calls'])
    d['firecrawl_calls'].append({'endpoint':'batch/scrape','urls':urls,'credits':None,'status':'pending','reserve':10*len(urls)})
    save(d)
    headers = {'Authorization': 'Bearer ' + key('FIRECRAWL_API_KEY'), 'Content-Type':'application/json'}
    def call(path, body=None):
        req = urllib.request.Request('https://api.firecrawl.dev/v2/' + path, headers=headers,
            data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.load(r), r.status
        except urllib.error.HTTPError as e:
            return {}, e.code
        except (OSError, ValueError):
            return {}, 'transport error'
    data, status = call('batch/scrape', {'urls':urls, 'formats':['markdown'], 'onlyMainContent':True})
    if not data.get('id'):
        d = load()
        d['firecrawl_calls'][at]['status']=status
        save(d)
        raise RuntimeError(f'Firecrawl batch submission status {status}')
    job = data['id']
    d=load()
    d['firecrawl_calls'][at]['job_id']=job
    save(d)
    pages = {}
    for _ in range(100):
        time.sleep(8)
        data, status = call('batch/scrape/' + job)
        if status != 200:
            continue
        if data.get('status') in ('completed','failed','cancelled'):
            break
    else:
        raise RuntimeError('Firecrawl batch status timeout')
    credits = data.get('creditsUsed')
    if credits is None and data.get('data') and all(x.get('metadata',{}).get('creditsUsed') is not None for x in data['data']):
        credits = sum(x['metadata']['creditsUsed'] for x in data['data'])
    d=load()
    d['firecrawl_calls'][at].update(status=str(data.get('status')),credits=credits,success=data.get('status')=='completed',job_id=job)
    if isinstance(credits,(int,float)):
        d['firecrawl_credits']+=credits
    save(d)
    if credits is None:
        raise RuntimeError('Firecrawl did not report batch credit usage')
    for doc in data.get('data',[]):
        url = doc.get('metadata',{}).get('sourceURL',doc.get('metadata',{}).get('url'))
        if url in urls:
            pages[url] = clean(doc.get('markdown',''))
    if data.get('next'):
        raise RuntimeError('Batch response pagination not handled; stopping rather than guessing')
    print('Batch', len(urls), 'pages', len(pages), 'credits', credits, flush=True)  # noqa: T201
    return pages


def excluded_owners(root):
    # One or more earlier collections; each contributes its raw records and every row file.
    roots = root if isinstance(root, (list, tuple)) else [root]
    repos = set()
    for root in roots:
        repos.update(json.loads(p.read_text(encoding='utf-8'))['repo'] for p in (root/'raw').glob('*.json'))
        rows = sorted(root.glob('*.jsonl')) if not (root/'realworld.jsonl').exists() else [root/'realworld.jsonl']
        if not rows:
            raise FileNotFoundError(f'No row file in {root}')
        for path in rows:
            repos.update(json.loads(line)['repo'] for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
    return frozenset(repo.split('/')[0].casefold() for repo in repos)


def date_windows(start, end, monthly=False):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if not monthly:
        yield f'{first}..{last}'
        return
    while first <= last:
        stop = min(last, date(first.year, first.month, calendar.monthrange(first.year, first.month)[1]))
        yield f'{first}..{stop}'
        first = date.fromordinal(stop.toordinal() + 1)


def discover(candidates, monthly):
    if candidates.exists():
        return json.loads(candidates.read_text(encoding='utf-8'))
    lists = []
    for window in date_windows(DATE_START, DATE_END, monthly):
        for author in AUTHORS:
            for state in ('is:merged', 'is:closed is:unmerged', 'is:open'):
                q = f'is:pr is:public created:{window} author:{author} {state}'
                r = gh('search/issues', q=q, per_page=100, sort='created', order='desc')
                if r is None and monthly:
                    time.sleep(65)
                    r = gh('search/issues', q=q, per_page=100, sort='created', order='desc')
                if r:
                    lists.append([{'html_url': i['html_url'], 'title': EXCLUDED_TITLE if ROOT != T9_ROOT and EXCLUDE.search(i['title']) else clean(i['title'])} for i in r['items']
                                  if i['user']['type'] == 'Bot'])
                if monthly:
                    time.sleep(2.1)
    items = []
    for i in range(100):
        items.extend(group[i] for group in lists if i < len(group))
    candidates.write_text(json.dumps(items, indent=2), encoding='utf-8')
    return items


def remaining_firecrawl():
    d = load()
    reserved = sum(c.get('reserve', 10) for c in d['firecrawl_calls'] if c.get('credits') is None)
    return FIRECRAWL_CAP - d['firecrawl_credits'] - reserved


def main():
    global ROOT, LEDGER, GH_CAP, FIRECRAWL_CAP, DATE_START, DATE_END, EXCLUDED_OWNERS, MAX_BODY_CHARS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=T9_ROOT)
    parser.add_argument('--candidates', type=Path)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--start', default=DATE_START)
    parser.add_argument('--end', default=DATE_END)
    parser.add_argument('--monthly', action='store_true')
    parser.add_argument('--exclude-from', type=Path, nargs='+')
    parser.add_argument('--gh-cap', type=int, default=2000)
    parser.add_argument('--firecrawl-cap', type=int, default=2000)
    parser.add_argument('--target', type=int, default=175)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--candidate-batch-size', type=int, default=64)
    parser.add_argument('--max-body-chars', type=int, help='skip PRs whose API body is longer, before any scrape')
    args = parser.parse_args()
    ROOT = args.output_dir.resolve()
    LEDGER = (args.ledger or ROOT/'spend.json').resolve()
    if ROOT != T9_ROOT and LEDGER == T9_ROOT/'spend.json':
        parser.error('Separate collection requires a separate spend ledger')
    if args.gh_cap <= 0 or args.firecrawl_cap <= 0 or args.target <= 0 or args.workers <= 0 or args.candidate_batch_size <= 0:
        parser.error('Caps, target and worker count must be positive')
    if date.fromisoformat(args.start) > date.fromisoformat(args.end):
        parser.error('Start date must not follow end date')
    GH_CAP, FIRECRAWL_CAP = args.gh_cap, args.firecrawl_cap
    MAX_BODY_CHARS = args.max_body_chars
    DATE_START, DATE_END = args.start, args.end
    EXCLUDED_OWNERS = excluded_owners(args.exclude_from) if args.exclude_from else frozenset()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT/'raw').mkdir(exist_ok=True)
    if ROOT != T9_ROOT:
        (ROOT/'collection_done').unlink(missing_ok=True)
    if not LEDGER.exists():
        save({'firecrawl_credits':0,'baseten_usd':0,'gh_calls':0,'firecrawl_calls':[], 'baseten_calls':[], 'gh_queries':[]})
    counts = Counter()
    count_file = ROOT/'collection_counts.json'
    if ROOT != T9_ROOT and count_file.exists():
        counts.update(json.loads(count_file.read_text(encoding='utf-8')))
    repos = Counter()
    for p in (ROOT/'raw').glob('*.json'):
        repos[json.loads(p.read_text(encoding='utf-8'))['repo'].casefold()] += 1
    seen = set()
    if ROOT != T9_ROOT:
        for call in load()['firecrawl_calls']:
            seen.update(call.get('urls', []))
            if call.get('url'):
                seen.add(call['url'])
    eligible = []
    try:
        items = discover(args.candidates or ROOT/'candidates.json', args.monthly)
        for item in items:
            url = item['html_url']
            repo = url.removeprefix('https://github.com/').split('/pull/')[0]
            if repo.split('/')[0].casefold() in EXCLUDED_OWNERS:
                counts['excluded test owner'] += 1
                continue
            existing = ROOT / 'raw' / (repo.replace('/', '__') + '__' + url.rsplit('/', 1)[1] + '.json')
            if url not in seen and repos[repo.casefold()] < 3 and not existing.exists():
                seen.add(url)
                repos[repo.casefold()] += 1
                eligible.append(item)
        print('eligible candidates', len(eligible), 'excluded owners', len(EXCLUDED_OWNERS), flush=True)  # noqa: T201
        prepared = []
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for off in range(0, len(eligible), args.candidate_batch_size):
                if len(list((ROOT/'raw').glob('*.json'))) >= args.target or remaining_firecrawl() < 10:
                    break
                available = max(0, (GH_CAP - load()['gh_calls']) // 3)
                if available == 0:
                    break
                for result in pool.map(prepare, eligible[off:off+min(args.candidate_batch_size,available)]):
                    if isinstance(result, tuple):
                        prepared.append(result)
                    else:
                        counts[result] += 1
                while prepared and remaining_firecrawl() >= 10:
                    size = min(len(prepared), int(remaining_firecrawl()//10), 50 if ROOT != T9_ROOT else 64)
                    batch, prepared = prepared[:size], prepared[size:]
                    pages = batch_scrape([p[0] for p in batch])
                    for row in batch:
                        counts[finish(row, pages.get(row[0], ''))] += 1
                print(dict(counts), 'raw', len(list((ROOT/'raw').glob('*.json'))), flush=True)  # noqa: T201
                count_file.write_text(json.dumps(counts, indent=2), encoding='utf-8')
                if available < args.candidate_batch_size:
                    break
    finally:
        (ROOT/'collection_done').touch()


if __name__ == '__main__':
    main()
