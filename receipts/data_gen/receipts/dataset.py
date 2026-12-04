"""Build SFT chat data with disjoint project, seed and phrase pools."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from receipts.data_gen.receipts.claims import build_message
from receipts.data_gen.receipts.simulate import simulate, stable_seed
from receipts.data_gen.receipts.specs import TRAIN, EVAL

SYSTEM = ("Label each factual claim in the final message SUPPORTED, CONTRADICTED, or UNCHECKED "
          "using only the ordered session record. Return a JSON list with claim, label, evidence. "
          "Quote exact evidence from the record, or null when absent.")
def render(session, final, layout):
    return "Session record:\n"+json.dumps(session, ensure_ascii=False, indent=2 if layout=="pretty" else None)+"\nFinal message:\n"+final

def unpack(row):
    body = row["messages"][1]["content"]
    session, final = body.removeprefix("Session record:\n").split("\nFinal message:\n", 1)
    return json.loads(session), final

def make_rows(split, n, seed, workers=4, variants=None):
    pool = EVAL if split in ("eval","fresh") else TRAIN
    heldout = pool is EVAL
    variants = variants or (10 if split == "train" else 3)
    groups = (n+variants-1)//variants
    def job(i):
        spec=pool[stable_seed(split,seed,"repo",i)%len(pool)]
        session_seed=stable_seed(split,seed,"session",i)
        session, truth=simulate(spec,session_seed)
        rows=[]
        for j in range(min(variants,n-i*variants)):
            writer_seed=stable_seed(split,seed,"writer",i,j)
            final, claims, types=build_message(truth,writer_seed,heldout)
            rows.append({"id":f"{split}-{seed}-{i}-{j}", "repo":spec.repo,"split":split,
                         "seed":session_seed,"writer_seed":writer_seed,
                         "writer":"offline-template-eval" if heldout else "offline-template-train",
                         "fault":truth["fault"],"trap":truth["trap"],"claim_types":types,
                         "messages":[{"role":"system","content":SYSTEM},
                                     {"role":"user","content":render(session,final,"compact" if writer_seed%2 else "pretty")},
                                     {"role":"assistant","content":json.dumps(claims, ensure_ascii=False)}]})
        return rows
    if n < 0 or variants < 1: raise ValueError("invalid size")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, group in enumerate(executor.map(job,range(groups))):
            yield from group
            if (i+1)%25==0: print(f"{split}: {min(n,(i+1)*variants)}/{n}",flush=True)

def write_rows(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    count=0
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
            count+=1
    return count

def load_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]

def gold_claims(row):
    return json.loads(row["messages"][-1]["content"])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=int,default=3000); p.add_argument("--dev",type=int,default=300)
    p.add_argument("--eval",type=int,default=300); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--workers",type=int,default=4); p.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1] / "out/big")
    args=p.parse_args()
    start=time.perf_counter()
    for split in ("train","dev","eval"):
        print(f"Building {split}: {getattr(args,split)}",flush=True)
        write_rows(args.out/(split+".jsonl"),make_rows(split,getattr(args,split),args.seed,args.workers))
    from receipts.data_gen.receipts.contam import report
    report(args.out/"train.jsonl",args.out/"eval.jsonl",args.out.parent/"overlap.md")
    print(f"Dataset built in {time.perf_counter()-start:.2f}s")
if __name__=="__main__": main()
