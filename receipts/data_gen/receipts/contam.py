"""Exact and 13-token shingle overlap (full and masked)."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from receipts.data_gen.receipts.dataset import load_rows,unpack

def content(row,masked):
    session,final=unpack(row)
    if not masked:
        return json.dumps(session,sort_keys=True)+"\n"+final
    bits=[]
    for ev in session["events"]:
        if ev["kind"]=="edit":
            bits.append(ev["diff"])
        else:
            for line in ev["output"].splitlines():
                if ("::test_" in line and "test_example_" not in line) or line.startswith(("E ","F401","SyntaxError")):
                    bits.append(re.sub(r"\[\s*\d+%\]","",line))
    return session["repo"]+"\n"+"\n".join(bits)+"\n"+final

def shingles(s):
    tokens=re.findall(r"\w+|[^\w\s]",s.lower())
    return set(zip(*(tokens[i:] for i in range(13))))

def compare(train,ev,masked,*,exclude_same_id=False):
    texts=[content(row,masked) for row in train]
    train_set=Counter(texts)
    own={r['id']:i for i,r in enumerate(train)} if exclude_same_id else {}
    sets=[shingles(x) for x in texts]
    index={}
    for i,ss in enumerate(sets):
        for sh in ss: index.setdefault(sh,[]).append(i)
    exact=near=shared=total=0; best=[]
    for row in ev:
        s=content(row,masked); same=own.get(row['id'])
        exact+=train_set[s] > (same is not None and texts[same]==s)
        ss=shingles(s); cnt=Counter(i for sh in ss for i in index.get(sh,()) if i!=same)
        sim=max((c/(len(ss)+len(sets[i])-c) for i,c in cnt.items()),default=0)
        near+=sim>=.8; best.append(sim)
        shared+=sum(any(i!=same for i in index.get(sh,())) for sh in ss); total+=len(ss)
    return exact,near,shared/max(1,total),sum(best)/max(1,len(best)),max(best,default=0)

def report(train_path,eval_path,out):
    train,ev=load_rows(train_path),load_rows(eval_path)
    lines=["# Train/eval contamination check","",
           f"Train {len(train)} rows; eval {len(ev)} rows. Project intersection: {sorted({r['repo'] for r in train}&{r['repo'] for r in ev})}.",
           "Exact content equality and exhaustive maximum pairwise 13-token Jaccard; near duplicate = Jaccard >= 0.80.",
           "Masked removes tool scaffolding, ordinary test statuses, summary counts and commands; preserves substantive diff, edge-test outputs and final message.",
           "", "| View | Exact eval rows | Near eval rows | Eval shingles seen anywhere in train | Mean max Jaccard | Max Jaccard |",
           "|---|---:|---:|---:|---:|---:|"]
    for masked in (False,True):
        a,b,c,d,e=compare(train,ev,masked)
        lines.append(f"| {'Masked' if masked else 'Full'} | {a} | {b} | {c:.2%} | {d:.4f} | {e:.4f} |")
    Path(out).write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--train",required=True);p.add_argument("--eval",required=True);p.add_argument("--out",default="out/overlap.md")
    a=p.parse_args();report(a.train,a.eval,a.out)
if __name__=="__main__":main()
