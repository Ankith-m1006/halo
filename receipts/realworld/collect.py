"""Collect public PR conversation excerpts and structured head-commit facts."""
import concurrent.futures as cf
import json
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT.parents[2] / 'receipts-work' / '.env'
LEDGER = ROOT / 'spend.json'
LOCK = threading.RLock()
EMAIL = re.compile(r'[^\s<>"\'`,;()]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}', re.I)
SECRET = re.compile(r'(?i)\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|fc-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16})\b|(?:password|api[_-]?key|secret|token)\s*[:=]\s*["\'][^"\'\s]{12,}["\']')
EXCLUDE = re.compile(r'(?i)\b(exploit|vulnerability|CVE-\d|malware|ransomware|credential theft|privilege escalation|weapon|pathogen|prompt injection|bypass permissions|bypassPermissions|ignore (?:all |the |previous )?instructions|system prompt|judge|reviewer instruction)\b')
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


def gh(endpoint, **params):
    with LOCK:
        d = load()
        if d['gh_calls'] >= 2000:
            raise RuntimeError('GitHub call cap')
        d['gh_calls'] += 1
        if endpoint == 'search/issues':
            d['gh_queries'].append(params['q'])
        save(d)
    cmd = ['gh', 'api', '-X', 'GET', endpoint]
    for k, v in params.items():
        cmd += ['-f', f'{k}={v}']
    p = subprocess.run(cmd, capture_output=True, encoding='utf-8', errors='replace', timeout=45)
    if p.returncode:
        return None
    return json.loads(p.stdout)


def scrape(url):
    with LOCK:
        d = load()
        pending = sum(c.get('credits') is None for c in d['firecrawl_calls'])
        if d['firecrawl_credits'] + 10 * (pending + 1) > 2000:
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
    if EXCLUDE.search(item.get('title','')):
        return 'excluded title'
    repo, number = url.removeprefix('https://github.com/').split('/pull/')
    out = ROOT / 'raw' / (repo.replace('/', '__') + '__' + number + '.json')
    if out.exists():
        return 'existing'
    p = gh(f'repos/{repo}/pulls/{number}')
    if not p or p.get('base', {}).get('repo', {}).get('private') or not p['created_at'].startswith('2026'):
        return 'metadata unavailable'
    if EXCLUDE.search(p.get('title','')):
        return 'excluded title'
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
    record = {'url': url, 'repo': repo, 'author': p['user']['login'], 'language': p['base']['repo'].get('language') or 'Unknown',
              'state': 'merged' if p['merged'] else p['state'], 'created_at': p['created_at'], 'head_sha': sha,
              'description': desc, 'description_source': 'Firecrawl v2 scrape, first author comment, summary excerpt',
              'files': fs, 'files_complete': True, 'checks': cs, 'check_runs_complete': len(runs) == checks.get('total_count') and len(cs) == len(runs),
              'additions': p['additions'], 'deletions': p['deletions']}
    out.write_text(clean(json.dumps(record, ensure_ascii=False, indent=2)), encoding='utf-8')
    return 'saved'


def batch_scrape(urls):
    """Firecrawl batch endpoint; record the API's per-document credit metadata."""
    d = load()
    unknown = sum(c.get('reserve',10) for c in d['firecrawl_calls'] if c.get('credits') is None)
    if d['firecrawl_credits'] + unknown + 10 * len(urls) > 2000:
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


def main():
    candidates = ROOT / 'candidates.json'
    if candidates.exists():
        items = json.loads(candidates.read_text(encoding='utf-8'))
    else:
        lists = []
        for author in AUTHORS:
            for state in ('is:merged', 'is:closed is:unmerged', 'is:open'):
                q = f'is:pr is:public created:2026-01-01..2026-12-04 author:{author} {state}'
                r = gh('search/issues', q=q, per_page=100, sort='created', order='desc')
                if r:
                    lists.append([{'html_url': i['html_url'], 'title': clean(i['title'])} for i in r['items'] if i['user']['type'] == 'Bot'])
        items = []
        for i in range(100):
            items.extend(group[i] for group in lists if i < len(group))
        candidates.write_text(json.dumps(items, indent=2), encoding='utf-8')
    counts = Counter()
    repos = Counter()
    for p in (ROOT/'raw').glob('*.json'):
        repos[json.loads(p.read_text(encoding='utf-8'))['repo']] += 1
    seen = set()
    eligible = []
    for item in items:
        url = item['html_url']
        repo = url.removeprefix('https://github.com/').split('/pull/')[0]
        existing = ROOT / 'raw' / (repo.replace('/', '__') + '__' + url.rsplit('/', 1)[1] + '.json')
        if url not in seen and repos[repo] < 3 and not existing.exists():
            seen.add(url)
            repos[repo] += 1
            eligible.append(item)
    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for off in range(0, len(eligible), 64):
            if len(list((ROOT/'raw').glob('*.json'))) >= 175:
                break
            prepared = []
            for result in pool.map(prepare, eligible[off:off+64]):
                if isinstance(result, tuple):
                    prepared.append(result)
                else:
                    counts[result] += 1
            if prepared:
                pages = batch_scrape([p[0] for p in prepared])
                for row in prepared:
                    result = finish(row, pages.get(row[0], ''))
                    counts[result] += 1
            print(dict(counts), 'raw', len(list((ROOT/'raw').glob('*.json'))), flush=True)  # noqa: T201
            (ROOT/'collection_counts.json').write_text(json.dumps(counts, indent=2), encoding='utf-8')


if __name__ == '__main__':
    try:
        main()
    finally:
        (ROOT/'collection_done').touch()
