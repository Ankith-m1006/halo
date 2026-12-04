"""End-to-end bounded R2 continuation, preserving all completed checkpoints."""
from collections import Counter
from receipts.data_gen.receipts.r2 import collect,read
from receipts.data_gen.receipts.r2_build import build,eval_baselines,report
from receipts.data_gen.receipts.provider import OUT

TARGETS={"train":600,"dev":75,"eval":220,"cache":160}

def usable():
    s=read(OUT/"sessions.jsonl")
    return Counter(s[k]["split"] for k,v in read(OUT/"labels.jsonl").items() if v["claims"])

def main():
    for attempt in range(2):
        before=usable()
        if all(before[k]>=v for k,v in TARGETS.items()) or (OUT/"STOP").exists():
            break
        collect(18,0)
        after=usable()
        if (OUT/"STOP").exists() or sum(after.values())<=sum(before.values()):
            break
    rows,sessions,stats=build()
    metrics=eval_baselines(rows,sessions,6,True)
    report(stats,metrics)

if __name__=="__main__":main()
