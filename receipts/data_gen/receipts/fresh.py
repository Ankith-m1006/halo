"""Organisers' offline held-out generator."""
import argparse
import time
from receipts.data_gen.receipts.dataset import make_rows,write_rows,load_rows
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=300); p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",default=str(ROOT / "out/r2/fresh-template.jsonl")); p.add_argument("--workers",type=int,default=4)
    p.add_argument("--offline",action="store_true",help="Always offline; accepted for compatibility")
    p.add_argument("--real-cache",action="store_true",help="Sample intact held-back real sessions offline")
    p.add_argument("--cache",type=Path,default=ROOT.parent / "eval/data/cache.jsonl")
    args=p.parse_args()
    if args.real_cache and args.out == str(ROOT / "out/r2/fresh-template.jsonl"):
        args.out = str(ROOT / "out/r2/fresh.jsonl")
    start=time.perf_counter()
    if args.real_cache:
        pool = load_rows(args.cache)
        if len(pool) < 150:
            raise SystemExit("Real cache must contain at least 150 held-back sessions")
        rng = random.Random(args.seed)
        chosen = rng.sample(pool, args.n) if args.n <= len(pool) else rng.choices(pool,k=args.n)
        n = write_rows(args.out,({**r,"id":f"fresh-real-{args.seed}-{i}","split":"fresh","cache_id":r["id"]} for i,r in enumerate(chosen)))
    else:
        n=write_rows(args.out,make_rows("fresh",args.n,args.seed,args.workers))
    elapsed=time.perf_counter()-start
    print(f"Fresh: {n} items in {elapsed:.2f}s ({elapsed/60:.2f} min); {args.out}",flush=True)
    if elapsed>720: raise SystemExit("Fresh generation exceeded 12-minute budget")
if __name__=="__main__": main()
