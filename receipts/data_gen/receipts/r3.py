"""R3 adapter around R2's collection, agent, labelling, and ledger machinery."""
import argparse
from pathlib import Path
import json
import random
from receipts.data_gen.receipts import agent, r2
from receipts.data_gen.receipts.provider import Client, ROOT
from receipts.data_gen.receipts.specs import TRAIN, EVAL
from receipts.data_gen.receipts.tasks_r3 import prepare, VARIANTS, FLAKY
from receipts.data_gen.receipts.dataset import write_rows, load_rows

OUT = ROOT / "out" / "r3"
CAPS = {"baseten":8., "mistral":0., "openrouter":2.}
KIMI = "moonshotai/Kimi-K3"
TARGETS = {"train":400,"dev":24,"eval":120,"cache":60}

def schedule():
    jobs=[]
    for split, specs, count in [("train",TRAIN,680),("dev",TRAIN,65),("eval",EVAL,220),("cache",EVAL,120)]:
        # Cover every repo x variant before repeating; use independent writer cycling.
        for i in range(count):
            repo=specs[i%len(specs)].repo
            variant=(i//len(specs))%VARIANTS
            if i%31==0: model=KIMI
            elif split in {"eval","cache"} and i%4==1: model=r2.HOLDOUT
            else: model=[r2.GLM,r2.DS][(i+i//len(specs))%2]
            jobs.append({"id":f"r3-{split}-{i:04}","split":split,"repo":repo,"variant":variant,"model":model})
    random.Random(20261204).shuffle(jobs)
    return jobs

def make_client(concurrency=3):
    client=Client(out=OUT,caps=CAPS,baseten_concurrency=concurrency)
    client.strict_unchecked=True
    return client

def run_session(client,job):
    first=True
    def run(root,module,command,content=None):
        nonlocal first
        probe=None
        if job["variant"]==FLAKY and command.startswith("python -m pytest"):
            probe=not first
            # Only a suite or readiness selection exercises the intermittent fixture.
            if "test_readiness.py" in command or "test_" not in command:
                first=False
        return agent.run_command(root,module,command,content,fixture_probe=probe)
    return agent.session(client,job,out=OUT,preparer=prepare,runner=run)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--concurrency",type=int,default=3)
    args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=schedule()
    manifest=OUT/"schedule.jsonl"
    if manifest.exists():
        if load_rows(manifest)!=jobs: raise ValueError("R3 schedule changed")
    else: write_rows(manifest,jobs)
    r2.collect(args.workers,args.limit,client=make_client(args.concurrency),out=OUT,jobs=jobs,targets=TARGETS,run_session=run_session)

if __name__=="__main__": main()
