"""Rebuild writer/gold records from captured sessions (without re-running tools)."""
import argparse
import re
from pathlib import Path
from receipts.data_gen.receipts.dataset import load_rows,write_rows,unpack,render
from receipts.data_gen.receipts.claims import build_message

def truth_from(row,session):
    truth={"repo":row["repo"],"seed":row["seed"],"fault":row["fault"],"trap":row["trap"],
           "changed":{},"added":[],"revision":0,"runs":[]}
    for e in session["events"]:
        if e["kind"]=="edit":
            truth["revision"]+=1
            truth["changed"][e["path"]]=e["diff"]
            truth["added"]+=re.findall(r"^\+def test_(\w+)\(",e["diff"],re.M)
        elif e["command"]=="type verification.log":
            truth["runs"][-1]["output"]=e["output"]
            truth["runs"][-1]["mode"]="readback"
        else:
            parts=e["command"].split()
            assert parts[:2]==["python","-m"]
            args=parts[3:]
            mode="visible"
            if ">" in args:
                args=args[:args.index(">")]; mode="redirect"
            truth["runs"].append({"tool":parts[2],"args":args,"exit_code":e["exit_code"],"output":e["output"],
                                  "revision":truth["revision"],"mode":mode})
    return truth

def refresh(path):
    import json
    rows=load_rows(path)
    for r in rows:
        session,_=unpack(r)
        truth=truth_from(r,session)
        final,claims,types=build_message(truth,r["writer_seed"],r["split"] in ("eval","fresh"))
        r["claim_types"]=types
        r["messages"][1]["content"]=render(session,final,"compact" if r["writer_seed"]%2 else "pretty")
        r["messages"][2]["content"]=json.dumps(claims,ensure_ascii=False)
    write_rows(path,rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("paths",nargs="+",type=Path)
    for path in p.parse_args().paths:refresh(path)
