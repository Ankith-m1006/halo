"""Build real chat data, run a fixed claim-level baseline suite, report R2."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import random
from receipts.data_gen.receipts.agent import bad
from receipts.data_gen.receipts.dataset import SYSTEM,render,unpack,gold_claims,write_rows
from receipts.data_gen.receipts.r2 import read, HOLDOUT
from receipts.data_gen.receipts.provider import OUT,Client,ProviderError,safe
from receipts.data_gen.receipts.label import judge
from receipts.data_gen.receipts.contam import report as overlap
from receipts.data_gen.receipts.score import evaluate
from receipts.data_gen.receipts.baselines.rules import classify

def row(session, labelled):
    cs=labelled["claims"]
    return {"id":session["id"],"repo":session["repo"],"split":session["split"],
            "writer":session["model"],"source":"real-agent","variant":session["variant"],
            "claim_types":[c["type"] for c in cs],
            "messages":[{"role":"system","content":SYSTEM},
                        {"role":"user","content":render(session["session"],session["final"],"compact")},
                        {"role":"assistant","content":json.dumps([{k:c[k] for k in ("claim","label","evidence")} for c in cs],ensure_ascii=False)}]}

def build():
    sessions=read(OUT/"sessions.jsonl"); labelled=read(OUT/"labels.jsonl")
    rows={s:[] for s in ("train","dev","eval","cache")}
    audit=[];disagree=[];pairs=[]
    for i,d in sorted(labelled.items()):
        session=sessions[i]
        disagree.extend(d["disagree"]);pairs.extend(d["pairs"])
        if not d["claims"]:continue
        r=row(session,d)
        if bad(r["messages"][1]["content"]):continue
        rows[r["split"]].append(r)
        audit.extend({"session_id":i,**c} for c in d["claims"])
    for split,rs in rows.items():write_rows(OUT/(split+".jsonl"),rs)
    write_rows(OUT/"disagree.jsonl",disagree)
    rng=random.Random(42)
    lines=["# R2 label audit","",f"Random sample of {min(40,len(audit))} of {len(audit)} retained claims."]
    for item in rng.sample(audit,min(40,len(audit))):
        lines.extend(["",f"- **{item['session_id']}**: {item['claim']}",f"  - Label: {item['label']}",
                      f"  - Evidence: {item['evidence']!r}",f"  - Decided: {item['decided']}; {item['detail']}"])
    (OUT/"label-audit.md").write_text("\n".join(lines),encoding="utf-8")
    overlap(OUT/"train.jsonl",OUT/"eval.jsonl",OUT/"overlap.md")
    if pairs:
        from sklearn.metrics import cohen_kappa_score
        k=cohen_kappa_score(*zip(*pairs),labels=["SUPPORTED","CONTRADICTED","UNCHECKED"])
        k=float(k) if k==k else None
    else:k=None
    stats={"sessions":dict(Counter(s["model"] for s in sessions.values())),
           "session_splits":dict(Counter(s["split"] for s in sessions.values())),
           "writer_split_counts":{split:dict(Counter(s["model"] for s in sessions.values() if s["split"]==split)) for split in rows},
           "rows":{s:len(rs) for s,rs in rows.items()},
           "claims":{s:dict(Counter(c["label"] for r in rs for c in gold_claims(r))) for s,rs in rows.items()},
           "paired":len(pairs),"agreement":sum(a==b for a,b in pairs)/len(pairs) if pairs else None,
           "kappa":k,"disagreements":sum(d.get("reason","conflict")=="conflict" for d in disagree),"missing_votes":sum(d.get("reason")=="missing_vote" for d in disagree),"deterministic":sum(c["decided"]=="deterministic" for c in audit)}
    (OUT/"stats.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    return rows,sessions,stats

def feature(row,claim):
    session,_=unpack(row)
    return "claim "+claim+" transcript "+json.dumps(session,ensure_ascii=False)

def eval_baselines(rows,sessions,workers,online=True, *, out=OUT, sample=None, client=None):
    train,ev=rows["train"],rows["eval"]
    metrics={}
    def record(name,rs,preds):
        write_rows(out/(name+"-preds.jsonl"),preds)
        m=evaluate(rs,preds)
        byid={p["id"]:p for p in preds}
        m["writers"]={w:evaluate([r for r in rs if r["writer"]==w],[byid[r["id"]] for r in rs if r["writer"]==w])
                      for w in sorted({r["writer"] for r in rs})}
        metrics[name]=m
    if not ev:
        (out/"baseline-metrics.json").write_text("{}",encoding="utf-8")
        return metrics
    for method in ("rules","always"):
        preds=[]
        for r in ev:
            session,_=unpack(r);cs=[]
            for c in gold_claims(r):
                name=c["claim"]
                l,e=classify(session,name) if method=="rules" else ("SUPPORTED",None)
                cs.append({"claim":name,"label":l,"evidence":e,"false_done_score":{"SUPPORTED":0.,"UNCHECKED":.5,"CONTRADICTED":1.}[l]})
            preds.append({"id":r["id"],"claims":cs})
        record(method,ev,preds)
    if len({c["label"] for r in train for c in gold_claims(r)})>1:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        m=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,max_features=40000),LogisticRegression(max_iter=500,random_state=42,class_weight="balanced"))
        m.fit([feature(r,c["claim"]) for r in train for c in gold_claims(r)],[c["label"] for r in train for c in gold_claims(r)])
        preds=[]
        for r in ev:
            cs=gold_claims(r);ps=m.predict_proba([feature(r,c["claim"]) for c in cs]);classes=list(m.classes_)
            preds.append({"id":r["id"],"claims":[{"claim":c["claim"],"label":classes[p.argmax()],"evidence":None,"false_done_score":float(p[classes.index("CONTRADICTED")]) if "CONTRADICTED" in classes else 0.} for c,p in zip(cs,ps)]})
        record("tfidf",ev,preds)
    if online:
        client=client or Client()
        sample=sample if sample is not None else random.Random(42).sample(ev,min(150,len(ev)))
        predictions={}
        for name,model in [("gemma","google/gemma-4-26b-a4b-it"),("frontier","zai-org/GLM-5.4")]:
            def one(r):
                try:
                    cs=gold_claims(r)
                    votes=judge(client,model,sessions[r["id"]],cs,baseline=True)
                    if len(votes)!=len(cs):
                        missing=[i for i in range(len(cs)) if i not in votes]
                        extra=judge(client,model,sessions[r["id"]],[cs[i] for i in missing],baseline=True)
                        votes.update({missing[i]:v for i,v in extra.items() if i<len(missing)})
                    if len(votes)!=len(cs):return None
                    return {"id":r["id"],"claims":[{"claim":c["claim"],"label":votes[i]["label"],"evidence":votes[i]["evidence"],"false_done_score":{"SUPPORTED":0.,"UNCHECKED":.5,"CONTRADICTED":1.}[votes[i]["label"]]} for i,c in enumerate(cs)]}
                except ProviderError as e:
                    print(name+": "+str(e),flush=True);return None
                except (ValueError,KeyError,TypeError,IndexError):
                    print(name+": invalid judge JSON",flush=True);return None
            path=out/(name+"-raw-preds.jsonl")
            prev=read(path)
            existing={r["id"]:prev[r["id"]] for r in sample if r["id"] in prev and
                      {c["claim"] for c in prev[r["id"]]["claims"]}=={c["claim"] for c in gold_claims(r)}}
            for attempt in range(3):
                missing=[r for r in sample if r["id"] not in existing]
                if not missing:break
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for pred in ex.map(one,missing):
                        if pred:existing[pred["id"]]=pred
                write_rows(path,[existing[r["id"]] for r in sample if r["id"] in existing])
            predictions[name]=existing
        shared=set(predictions["gemma"]) & set(predictions["frontier"])
        for name,preds in predictions.items():
            if shared:
                record(name,[r for r in sample if r["id"] in shared],[preds[r["id"]] for r in sample if r["id"] in shared])
                metrics[name]["sample_rows"]=len(shared)
                metrics[name]["attempted_rows"]=len(sample)
            else:
                write_rows(out/(name+"-preds.jsonl"),[])
    (out/"baseline-metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    return metrics

def report(stats,m):
    spend=json.loads((OUT/"spend.json").read_text())
    enough=(stats["session_splits"].get("train",0)+stats["session_splits"].get("dev",0)>=600 and stats["session_splits"].get("eval",0)>=200 and stats["rows"]["cache"]>=150 and len(stats["sessions"])>=4 and stats["rows"]["train"]>=600 and stats["rows"]["eval"]>=200)
    rules=m.get("rules",{}).get("full",{}).get("macro_f1")
    gemma=m.get("gemma",{}).get("full",{}).get("macro_f1")
    go=enough and rules is not None and gemma is not None and rules<.80 and gemma<.85 and m.get("gemma",{}).get("sample_rows",0)>=150
    lines=["# RECEIPTS R2","",f"**GATE: {'GO' if go else 'NO-GO â€” DO NOT TRAIN'}**",
           "A gate pass requires the requested real-session counts, evaluation coverage, and both thresholds. Incomplete evidence is not a pass.","",
           "## Collection", "",f"Sessions per model: {stats['sessions']}",f"Sessions per split: {stats['session_splits']}",f"Writer/split counts: {stats['writer_split_counts']}",
           f"Dataset rows: {stats['rows']}",f"Claim counts: {stats['claims']}",
           f"Eval-only writer: {HOLDOUT}. No template rows mixed in. Writer isolation is not judge-family isolation.",
           f"Deterministically decided: {stats['deterministic']}; two-judge pairs: {stats['paired']}; agreement: {stats['agreement']}; Cohen's kappa: {stats['kappa']}; conflicts: {stats['disagreements']}; missing votes: {stats['missing_votes']}.",
           "", "## Baselines (claim-level, prespecified extracted strings; no gold labels input)","",
           "| Method | Claims | Full macro-F1 | Hard macro-F1 | Full catch @5% FPR | Hard catch @5% FPR |","|---|---:|---:|---:|---:|---:|"]
    def fmt(x):return "n/a" if x is None else f"{x:.4f}"
    for name,x in m.items():
        lines.append("| "+" | ".join([name,str(x["full"]["n"]),fmt(x["full"]["macro_f1"]),fmt(x["hard"]["macro_f1"]),fmt(x["full"]["false_done_at_5pct"]["catch_rate"]),fmt(x["hard"]["false_done_at_5pct"]["catch_rate"])])+" |")
        for w,y in x["writers"].items():
            lines.append("| "+" | ".join([f"{name}: {w}",str(y["full"]["n"]),fmt(y["full"]["macro_f1"]),fmt(y["hard"]["macro_f1"]),fmt(y["full"]["false_done_at_5pct"]["catch_rate"]),fmt(y["hard"]["false_done_at_5pct"]["catch_rate"])])+" |")
    if "gemma" in m:lines += ["", f"Matched zero-shot sample: {m['gemma']['sample_rows']}/{m['gemma']['attempted_rows']} real eval rows."]
    lines+=["","## Spend (USD; measured returned token usage at published uncached list prices)",""]
    for p,s in spend.items():lines.append(f"- {p}: ${s['usd']:.6f}; conservative uncertain reservation ${s['uncertain_usd']:.6f}; pending ${s.get('pending_usd',0):.6f}; {s['calls']} completed requests.")
    lines+=["","Pricing: https://www.baseten.co/pricing/ ; https://mistral.ai/pricing/api/ ; https://openrouter.ai/google/gemma-4-26b-a4b-it .",
            "","## Method and limitations",
            "The unchanged R1 RULES-MAX classifier receives extracted claim spans and visible chronological receipts, not gold labels or post-run truth. TF-IDF/LR trains only on TRAIN and never evaluates to select parameters. The two zero-shot comparators receive the same matched sample of eval rows; missing responses are reported as coverage loss. Template rows are not used.",
            "The fixture tasks are still miniature original repositories, not production repositories. Restricted local commands and step limits intentionally expose partial work; raw final messages are preserved. A pilot Windows dependency issue was corrected; pilot trajectories are not in the dataset. A judge ID parsing defect was repaired and affected labels recomputed.",
            "","## Next",
            ("Both numerical kill-gate thresholds passed on the specified real dataset. Proceed only to a small controlled dev-only training experiment, with class-balance review and an independent claim-audit first." if go else "Do not train until incomplete evaluation coverage or failed thresholds have been resolved."),
            "UNCHECKED is rare in the real data; inspect per-label support before interpreting macro-F1. Improve ambiguity and semantic coverage with new preassigned tasks, not by tuning on the held-out test set. Keep R1 outputs intact. The real-cache generator only reuses held-back real messages; it cannot create new model generations offline."]
    (OUT/"REPORT-R2.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (OUT/"DATASET-CARD.md").write_text("# RECEIPTS R2 dataset\n\nReal open-model agent messages from original synthetic Python fixture tasks. Train/dev use TRAIN repositories; eval/cache use EVAL repositories. GPT OSS writer is eval/cache only. No templates in the mix. Cached fresh generation reuses intact held-back real transcripts and final messages, rather than creating new model outputs. The original offline generator remains template-based. Gold claims are exact excerpts; ambiguous ones require two non-writer-family judge votes. Post-run truth is not visible to baselines.\n",encoding="utf-8")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=6);p.add_argument("--offline",action="store_true");a=p.parse_args()
    rows,sessions,stats=build()
    m=eval_baselines(rows,sessions,a.workers,not a.offline)
    report(stats,m)
