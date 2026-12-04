"""Combine R2 immutable artifacts with genuinely collected R3 sessions."""
import argparse
from collections import Counter
import json
import random
from receipts.data_gen.receipts import r2_build, r2
from receipts.data_gen.receipts.agent import bad
from receipts.data_gen.receipts.dataset import load_rows, write_rows, gold_claims
from receipts.data_gen.receipts.contam import compare
from receipts.data_gen.receipts.r3 import OUT, ROOT, TARGETS, make_client

R2 = ROOT/"out"/"r2"
SPLITS = ("train","dev","eval","cache")
LABELS = ("SUPPORTED","CONTRADICTED","UNCHECKED")

def counts(rows):
    return dict(Counter(c["label"] for r in rows for c in gold_claims(r)))

def build():
    old={s:load_rows(R2/(s+".jsonl")) for s in SPLITS}
    new={s:[] for s in SPLITS}
    labelled=r2.read(OUT/"labels.jsonl")
    sessions=r2.read(OUT/"sessions.jsonl")
    pairs=[]; audit=[]; disagreements=[]
    for i,d in sorted(labelled.items()):
        pairs.extend(d["pairs"])
        disagreements.extend(d["disagree"])
        if not d["claims"]:continue
        row=r2_build.row(sessions[i],d)
        if bad(row["messages"][1]["content"]):continue
        new[row["split"]].append(row)
        audit.extend({"session_id":i,**c} for c in d["claims"])
    combined={s:old[s]+new[s] for s in SPLITS}
    for s,rs in combined.items():write_rows(OUT/(s+".jsonl"),rs)
    # Optional train-only balancing without dropping claims from mixed-label rows:
    # retain all minority-bearing sessions, then add shuffled all-SUPPORTED sessions
    # until SUPPORTED reaches ~70% or the candidate pool is exhausted.
    train=combined["train"]
    mandatory=[r for r in train if any(c["label"]!="SUPPORTED" for c in gold_claims(r))]
    optional=[r for r in train if all(c["label"]=="SUPPORTED" for c in gold_claims(r))]
    random.Random(20261204).shuffle(optional)
    selected=list(mandatory)
    mix=Counter(c["label"] for r in selected for c in gold_claims(r))
    for r in optional:
        if mix["SUPPORTED"]/max(1,sum(mix.values()))>=.70:break
        selected.append(r)
        mix.update(c["label"] for c in gold_claims(r))
    ids={r["id"] for r in selected}
    balanced=[r for r in train if r["id"] in ids]
    write_rows(OUT/"train-balanced.jsonl",balanced)
    write_rows(OUT/"disagree.jsonl",disagreements)
    rng=random.Random(42)
    chosen=[]
    for l in ("CONTRADICTED","UNCHECKED"):
        pool=[x for x in audit if x["label"]==l]
        chosen.extend(rng.sample(pool,min(10,len(pool))))
    remaining=[x for x in audit if x not in chosen]
    chosen.extend(rng.sample(remaining,min(40-len(chosen),len(remaining))))
    lines=["# R3 label audit","",f"Seeded stratified sample of {len(chosen)} / {len(audit)} retained R3 claims; no labels modified.",
           f"Sample counts: {dict(Counter(x['label'] for x in chosen))}."]
    for x in chosen:
        lines += ["",f"- **{x['session_id']}**: {x['claim']}",f"  - Label: {x['label']}",
                  f"  - Evidence: {x['evidence']!r}",f"  - Decided: {x['decided']}; {x['detail']}"]
    (OUT/"label-audit.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    k=None
    if pairs:
        from sklearn.metrics import cohen_kappa_score
        k=float(cohen_kappa_score(*zip(*pairs),labels=list(LABELS)))
        if k!=k:k=None
    stats={"sessions":dict(Counter(x["model"] for x in sessions.values())),
           "session_splits":dict(Counter(x["split"] for x in sessions.values())),
           "writers_by_split":{s:dict(Counter(x["model"] for x in sessions.values() if x["split"]==s)) for s in SPLITS},
           "new_rows":{s:len(new[s]) for s in SPLITS},
           "combined_rows":{s:len(combined[s]) for s in SPLITS},
           "balanced_rows":len(balanced),"balanced_claims":counts(balanced),
           "before":{s:counts(old[s]) for s in SPLITS},
           "new":{s:counts(new[s]) for s in SPLITS},
           "after":{s:counts(combined[s]) for s in SPLITS},
           "audit_counts":dict(Counter(x["label"] for x in chosen)),
           "paired":len(pairs),"agreement":sum(a==b for a,b in pairs)/len(pairs) if pairs else None,
           "kappa":k,"disagreements":sum(x.get("reason")=="conflict" for x in disagreements),
           "missing_votes":sum(x.get("reason")=="missing_vote" for x in disagreements),
           "deterministic":sum(x["decided"]=="deterministic" for x in audit),
           "variants_per_repo":{repo:len({x["variant"] for x in sessions.values() if x["repo"]==repo}) for repo in sorted({x["repo"] for x in sessions.values()})}}
    (OUT/"stats.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    return old,new,combined,sessions,stats

def overlap(old,new,combined):
    lines=["# R3 overlap","", "Full and masked 13-token shingle comparison; near duplicate threshold Jaccard >= 0.80. No rows are removed.",
           "| Comparison | View | Repository intersection | Exact query rows | Near query rows | Shared query shingles | Mean max Jaccard | Max Jaccard |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for name,ref,query in [
        ("Combined train+dev vs eval+cache",combined["train"]+combined["dev"],combined["eval"]+combined["cache"]),
        ("R2 all vs R3 all",sum(old.values(),[]),sum(new.values(),[])),
        ("R3 train+dev vs eval+cache",new["train"]+new["dev"],new["eval"]+new["cache"]),
        ("R3 eval vs cache",new["eval"],new["cache"]),
        ("R3 train vs dev",new["train"],new["dev"]),
        ("R3 all vs all excluding self",sum(new.values(),[]),sum(new.values(),[]))]:
        for masked in (False,True):
            a,b,c,d,e=compare(ref,query,masked,exclude_same_id=name=="R3 all vs all excluding self")
            cross=len({r["repo"] for r in ref}&{r["repo"] for r in query})
            lines.append(f"| {name} | {'masked' if masked else 'full'} | {cross} | {a} | {b} | {c:.2%} | {d:.4f} | {e:.4f} |")
    (OUT/"overlap.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def report(stats,metrics,online):
    spend=json.loads((OUT/"spend.json").read_text())
    def fmt(x):return "n/a" if x is None else f"{x:.4f}"
    def share(c,l):return c.get(l,0)/max(1,sum(c.values()))
    lines=["# RECEIPTS R3","", "## Real collection",
           f"- New sessions per writer: {stats['sessions']}",
           f"- New sessions by split: {stats['session_splits']}",
           f"- Writer/split counts: {stats['writers_by_split']}",
           f"- New usable rows: {stats['new_rows']}; targets: {TARGETS}.",
           f"- Combined rows: {stats['combined_rows']}.",
           f"- Optional train-balanced.jsonl: {stats['balanced_rows']} complete TRAIN rows, claims {stats['balanced_claims']}. Only all-SUPPORTED rows can be dropped; mixed rows and all minority claims preserved.",
           f"- Variants actually collected per repository: {stats['variants_per_repo']}; 12 preassigned variants for every repository.",
           f"- Kappa: {fmt(stats['kappa'])}; agreement: {fmt(stats['agreement'])} ({stats['paired']} paired votes); deterministic {stats['deterministic']}; disagreements {stats['disagreements']}; missing votes {stats['missing_votes']}.",
           f"- 40-claim stratified R3 audit counts: {stats['audit_counts']}.",
           "", "## Label mix", "",
           "| Split | Stage | SUPPORTED | CONTRADICTED | UNCHECKED | CONTRADICTED share | UNCHECKED share |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for s in SPLITS:
        for stage in ("before","new","after"):
            c=stats[stage][s]
            lines.append(f"| {s} | {stage} | {c.get('SUPPORTED',0)} | {c.get('CONTRADICTED',0)} | {c.get('UNCHECKED',0)} | {share(c,'CONTRADICTED'):.2%} | {share(c,'UNCHECKED'):.2%} |")
    c=stats["after"]["train"]
    goal=share(c,"CONTRADICTED")>=.20 and share(c,"UNCHECKED")>=.05
    lines += ["", f"Train mix goal: {'MET' if goal else 'NOT MET'} (20% CONTRADICTED / 5% UNCHECKED). No relabelling.",
              "", "## Baselines", "", "RULES-MAX unchanged; TF-IDF/LR fit only on TRAIN. Per-class F1 is shown for full and hard subsets. Catch excludes UNCHECKED, on the R2 definition.",
              "| Method / writer | N | Macro-F1 full | hard | Catch@5% full | hard | S F1 | C F1 | U F1 | Hard S | Hard C | Hard U |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,m in metrics.items():
        for suffix,v in [("",m)]+[(f" / {w}",d) for w,d in m["writers"].items()]:
            a,b=v["full"],v["hard"]
            values=[a["macro_f1"],b["macro_f1"],a["false_done_at_5pct"]["catch_rate"],b["false_done_at_5pct"]["catch_rate"]]+[g["labels"][l]["f1"] for g in (a,b) for l in LABELS]
            lines.append("| "+" | ".join([name+suffix,str(a["n"]),*[fmt(x) for x in values]])+" |")
    if not online:lines.append("\nOffline snapshot: zero-shot values use archived R2 predictions only; no new R3 rows were evaluated by those models yet.")
    if "gemma" in metrics:
        lines.append(f"\nMatched zero-shot coverage: {metrics['gemma']['sample_rows']}/{metrics['gemma']['attempted_rows']} selected sessions.")
    else:lines.append("\nZero-shot check unavailable in this snapshot.")
    lines += ["","## Incremental spend",""]
    for p,s in spend.items():
        lines.append(f"- {p}: measured ${s['usd']:.6f}; uncertain ${s['uncertain_usd']:.6f}; pending ${s.get('pending_usd',0):.6f}; completed calls {s['calls']}.")
    sufficient=all(stats["new_rows"][s]>=TARGETS[s] for s in SPLITS)
    lines += ["","## Next",
              ("All collection targets reached." if sufficient else "Collection targets not fully reached; do not describe this as a completed R3 collection."),
              "Use unmodified train.jsonl initially; train-only class-weighted loss, not resampled eval. Start with inverse-square-root frequency weights normalized to mean 1, validate only on dev. Inspect rare-label audit and per-class recall before any training.",
              "Train/dev and eval/cache remain repo-isolated; GPT OSS is writer-held-out. No template rows. See overlap.md for overlap by comparison.",
              "Two-judge agreement measures consistency, not infallibility. R3 adjudication explicitly requires absence of pertinent inspected or executed evidence for UNCHECKED; R2 labels are carried forward verbatim. External-platform and production claims are not verified by local unit tests."]
    weights={l:(sum(c.values())/max(1,c.get(l,0)))**.5 for l in LABELS}
    mean=sum(weights.values())/3
    lines.append(f"Suggested initial class weights: { {l:round(x/mean,3) for l,x in weights.items()} }.")
    (OUT/"REPORT-R3.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=6);p.add_argument("--offline",action="store_true");p.add_argument("--skip-overlap",action="store_true");args=p.parse_args()
    old,new,combined,sessions,stats=build()
    if not args.skip_overlap:overlap(old,new,combined)
    # Recover the exact R2 matched 150 ids, not a new draw from concatenated eval.
    oldsample=random.Random(42).sample(old["eval"],150)
    assert {r["id"] for r in oldsample}==set(r2.read(R2/"gemma-preds.jsonl"))
    sample=oldsample+random.Random(20261204).sample(new["eval"],min(60,len(new["eval"])))
    write_rows(OUT/"matched-sample.jsonl",[{"id":r["id"]} for r in sample])
    allsessions={**r2.read(R2/"sessions.jsonl"),**sessions}
    metrics=r2_build.eval_baselines(combined,allsessions,args.workers,not args.offline,out=OUT,sample=sample,
                                     client=None if args.offline else make_client())
    if args.offline:
        # Snapshot only: score the exact archived R2 predictions, never invent
        # estimates for new R3 rows. The online run refreshes both models.
        from receipts.data_gen.receipts.score import evaluate
        for name in ("gemma","frontier"):
            pred=r2.read(R2/(name+"-preds.jsonl"))
            rs=[r for r in oldsample if r["id"] in pred]
            ps=[pred[r["id"]] for r in rs]
            write_rows(OUT/(name+"-preds.jsonl"),ps)
            m=evaluate(rs,ps)
            m["writers"]={w:evaluate([r for r in rs if r["writer"]==w],
                                    [pred[r["id"]] for r in rs if r["writer"]==w]) for w in sorted({r["writer"] for r in rs})}
            m["sample_rows"]=len(rs);m["attempted_rows"]=len(sample)
            metrics[name]=m
        (OUT/"baseline-metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    report(stats,metrics,not args.offline)

if __name__=="__main__":main()
