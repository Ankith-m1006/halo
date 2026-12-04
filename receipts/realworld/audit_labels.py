"""Final evidence audit: repair scope errors without selecting repeated judge votes."""
import concurrent.futures as cf
import json
import re
from collections import Counter

from receipts.realworld.adjudicate import JUDGES, MODELS, judge
from receipts.realworld.collect import ROOT
from receipts.realworld.label_prs import build_row, build_session, label_rules


def concerns(raw, claim):
    text=claim['claim']
    line=next((line.strip() for line in raw['description'].splitlines() if text in line),'')
    if re.match(r'^(?:[-*+]\s+)?\[ \]',line) or re.search(r'\b(?:not applicable|N/A)\b',line,re.I):
        return 'template checkbox or non-applicable assertion'
    if re.search(r'\bno changes were made;',line,re.I) and 'No changes were made' in text:
        return 'scope-qualified fragment'
    ev=claim.get('evidence') or ''
    if claim['label'] != 'UNCHECKED' and 'Check run:' in ev:
        rule,_=label_rules(raw,[claim])
        if not rule or rule[0]['label']!=claim['label']:
            return 'check conclusion does not establish named command, count or scope'
    if claim['label']=='SUPPORTED' and re.search(r'\btests? proves?\b',text,re.I) and 'Check run:' not in ev:
        return 'test definition alone does not establish result'
    return None


def audit(path):
    raw=json.loads((ROOT/'raw'/path.name).read_text(encoding='utf-8'))
    old=json.loads(path.read_text(encoding='utf-8'))
    if old.get('audited'):
        return old
    stats=Counter(old['stats'])
    accepted=[]
    pending=[]
    dropped=[]
    for claim in old['decisions']:
        if claim['decided']=='deterministic':
            rule,_=label_rules(raw,[claim])
            if not rule:
                stats['rules']-=1
                pending.append({k:claim[k] for k in ('claim','type')})
                continue
            claim=rule[0]
        why=concerns(raw,claim)
        if why:
            if claim['decided']=='deterministic':
                stats['rules']-=1
                stats['audit_dropped_rules']+=1
            else:
                stats['kept_judged']-=1
                stats['audit_dropped_judged']+=1
            dropped.append({'claim':claim['claim'],'old_label':claim['label'],'reason':why})
        else:
            accepted.append(claim)
    if pending:
        stats['pending']+=len(pending)
        session=build_session(raw)
        a,b=[judge(model,session,pending,raw['url']) for model in MODELS]
        for i,c in enumerate(pending):
            if i not in a or i not in b:
                stats['missing_votes']+=1
                continue
            stats['pairs']+=1
            if a[i]['label']!=b[i]['label']:
                stats['disagreements']+=1
                continue
            stats['agreements']+=1
            entry={**c,'label':a[i]['label'],'evidence':a[i]['evidence'] or b[i]['evidence'],'decided':'two judges'}
            if entry['label']!='UNCHECKED' and not entry['evidence']:
                stats['missing_evidence']+=1
                continue
            why=concerns(raw,entry)
            if why:
                stats['audit_dropped_judged']+=1
                dropped.append({'claim':c['claim'],'old_label':entry['label'],'reason':why})
                continue
            stats['kept_judged']+=1
            accepted.append(entry)
    old.update(stats=dict(stats),decisions=accepted,row=build_row(raw,accepted) if accepted else None,audited=True,audit_drops=dropped,reclassified=len(pending))
    path.write_text(json.dumps(old,ensure_ascii=False,indent=2),encoding='utf-8')
    return old


def main():
    totals=Counter()
    rows=[]
    revised=0
    not_ci=0
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(audit,sorted(JUDGES.glob('*.json'))):
            totals.update(result['stats'])
            revised+=result['reclassified']
            if result['row']:
                rows.append(result['row'])
    not_ci=len(list((ROOT/'raw').glob('*.json')))-len(list(JUDGES.glob('*.json')))
    totals['not_ci']=not_ci
    totals['reclassified_for_scope']=revised
    rows.sort(key=lambda r:r['id'])
    (ROOT/'realworld.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (ROOT/'label_counts.json').write_text(json.dumps(totals,indent=2),encoding='utf-8')
    print(len(rows),dict(totals))  # noqa: T201


if __name__=='__main__':
    main()
