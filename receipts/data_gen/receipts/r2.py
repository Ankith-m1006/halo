"""Resumable R2 collector; immutable preassigned writer/repository/split schedule."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import random
from receipts.data_gen.receipts.agent import session
from receipts.data_gen.receipts.label import label
from receipts.data_gen.receipts.provider import Client, OUT, ProviderError, safe
from receipts.data_gen.receipts.specs import TRAIN,EVAL

DS="deepseek-ai/DeepSeek-V4.1-Flash"
GLM="zai-org/GLM-5.3-Flash"
MISTRAL="mistral-medium-latest"
HOLDOUT="openai/gpt-oss-120b"

def schedule():
    rng=random.Random(20261203)
    jobs=[]
    for split, specs, count, models in [
        ("train",TRAIN,1000,[GLM,GLM,DS,GLM,DS,MISTRAL]),
        ("dev",TRAIN,140,[GLM,DS,MISTRAL]),
        ("eval",EVAL,400,[HOLDOUT,GLM,DS,MISTRAL]),
        ("cache",EVAL,300,[HOLDOUT,GLM,DS,MISTRAL])]:
        for i in range(count):
            model=models[(i//len(specs)+i)%len(models)]
            if i%5==1:
                model={GLM:"zai-glm-5-3-flash",DS:"deepseek-v4-1-flash-1017"}.get(model,model)
            jobs.append({"id":f"r2-{split}-{i:04}","split":split,"repo":specs[i%len(specs)].repo,
                         "variant":(i//len(specs))%12,"model":model})
    rng.shuffle(jobs)
    return jobs

def read(path):
    if not path.exists(): return {}
    return {r["id"]:r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}

def append(path, value, client):
    raw=json.dumps(value,ensure_ascii=False)
    if not safe(raw,client.keys): raise ValueError("credential detected")
    with path.open("a",encoding="utf-8") as f: f.write(raw+"\n")

def collect(workers, limit, *, client=None, out=OUT, jobs=None, targets=None, run_session=session):
    client=client or Client()
    sf, lf=out/"sessions.jsonl",out/"labels.jsonl"
    sessions, labels=read(sf),read(lf)
    jobs=[j for j in (schedule() if jobs is None else jobs) if j["id"] not in labels]
    # Existing real sessions are always labelled before spending on new ones.
    jobs.sort(key=lambda j: j["id"] not in sessions)
    mistral_available=getattr(client,"caps",{}).get("mistral",10)>0 and client.spend["mistral"]["usd"]+client.spend["mistral"]["uncertain_usd"]<9.5
    if not mistral_available:
        replacements={"zai-glm-5-3-flash":GLM,"deepseek-v4-1-flash-1017":DS,MISTRAL:GLM}
        jobs=[j if j["id"] in sessions else {**j,"model":replacements.get(j["model"],j["model"])} for j in jobs]
    if limit: jobs=jobs[:limit]
    def work(job):
        try:
            result=sessions.get(job["id"]) or run_session(client, job)
            if not result:return job,None,None,"no final"
            try:
                labelled=label(client,result)
                return job,result,labelled,"ok"
            except ProviderError as e:
                return job,result,None,"label: "+str(e)
            except (ValueError,TypeError,KeyError,IndexError):
                return job,result,None,"label JSON failure"
        except ProviderError as e:
            return job,None,None,str(e)
        except Exception:
            return job,None,None,"local session failure"
    stats=Counter()
    targets=targets or {"train":600,"dev":75,"eval":220,"cache":160}
    counts=Counter(sessions[i]["split"] for i,d in labels.items() if d["claims"])
    inflight=Counter()
    iterator=iter(jobs)
    deferred=[]
    exhausted=False
    i=0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending={}
        def fill():
            nonlocal exhausted
            while len(pending)<workers and not exhausted:
                if "baseten" in client.open_circuits:
                    exhausted=True
                    break
                job=next(iterator,None)
                if job is None:
                    exhausted=True
                    break
                split=job["split"]
                if counts[split]>=targets[split]:
                    continue
                if (out/"STOP").exists():
                    exhausted=True
                    break
                if counts[split]+inflight[split]>=targets[split]:
                    deferred.append(job)
                    continue
                pending[ex.submit(work,job)]=job
                inflight[split]+=1
            if exhausted and not (out/"STOP").exists() and "baseten" not in client.open_circuits:
                for job in deferred[:]:
                    split=job["split"]
                    if len(pending)>=workers:break
                    if counts[split]+inflight[split]<targets[split]:
                        pending[ex.submit(work,job)]=job
                        inflight[split]+=1
                        deferred.remove(job)
        fill()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:
                queued=pending.pop(f)
                inflight[queued["split"]]-=1
                job,result,labelled,status=f.result()
                i+=1;stats[status]+=1
                if result and job["id"] not in sessions:
                    append(sf,result,client);sessions[job["id"]]=result
                if labelled:
                    append(lf,labelled,client);labels[job["id"]]=labelled
                    counts[job["split"]]+=bool(labelled["claims"])
                if i%10==0:
                    print(f"attempted {i}; sessions={len(sessions)} labels={len(labels)} usable={dict(counts)} statuses={dict(stats)}",flush=True)
            fill()
    print(f"Finished: attempted {i}; sessions={len(sessions)} labels={len(labels)} usable={dict(counts)} statuses={dict(stats)}",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=16)
    p.add_argument("--limit",type=int,default=0)
    a=p.parse_args()
    collect(a.workers,a.limit)
if __name__=="__main__":main()
