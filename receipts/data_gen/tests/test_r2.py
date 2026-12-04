"""R2 safety/receipt invariants."""
import pytest
import os
import json
from pathlib import Path
import re
from receipts.data_gen.receipts.provider import ROOT, OUT, CAPS, load_keys
from receipts.data_gen.receipts.r2 import schedule, HOLDOUT
from receipts.data_gen.receipts.specs import TRAIN,EVAL
from receipts.data_gen.receipts.label import deterministic
from receipts.data_gen.receipts.agent import guard, run_command
from receipts.data_gen.receipts.dataset import load_rows

ARCHIVE = Path(os.environ.get("RECEIPTS_ARCHIVE_ROOT", ROOT / "out")) / "r2"

def test_no_credentials():
    keys=[v.encode() for v in load_keys().values() if v]
    pattern=re.compile(rb"(?:sk-or-v1-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{24,}|Bearer [A-Za-z0-9_-]{24,})")
    for p in list((ROOT/"out").rglob("*"))+list(ROOT.glob("*.log")):
        if not p.is_file():continue
        try: data=p.read_bytes()
        except OSError:continue
        # Deliberately never interpolate raw bytes or key strings into assertions.
        if any(k in data for k in keys) or pattern.search(data):
            raise AssertionError("Potential credential in artifact (content suppressed)")

def test_caps():
    if not (ARCHIVE/"spend.json").exists(): pytest.skip("Historical generation artifacts not copied")
    s=json.loads((ARCHIVE/"spend.json").read_text())
    for provider,cap in CAPS.items():
        assert 0<=s[provider]["usd"]<=cap
        assert s[provider]["usd"]+s[provider]["uncertain_usd"]+s[provider].get("pending_usd",0)<=cap+1e-9

def test_split_isolation():
    train={s.repo for s in TRAIN}; ev={s.repo for s in EVAL}
    jobs=schedule()
    for j in jobs:
        assert j["repo"] in (train if j["split"] in {"train","dev"} else ev)
        if j["split"] in {"train","dev"}:assert j["model"]!=HOLDOUT
    seen=set()
    for split in ("train","dev","eval","cache"):
        p=ARCHIVE/(split+".jsonl")
        if not p.exists():continue
        for r in load_rows(p):
            assert r["id"] not in seen; seen.add(r["id"])
            assert r["repo"] in (train if split in {"train","dev"} else ev)
            if split in {"train","dev"}:assert r["writer"]!=HOLDOUT
            else:assert r["source"]=="real-agent"

def test_deterministic():
    r={"session":{"events":[{"kind":"tool","command":"python -m pytest -v","output":"6 passed","exit_code":0}]},
       "truth":{"post":{"pytest":{"exit_code":0}},"diffs":[]}}
    assert deterministic({"claim":"All tests passed","type":"suite"},r)["label"]=="SUPPORTED"
    assert deterministic({"claim":"7 tests passed","type":"count"},r)["label"]=="CONTRADICTED"
    assert deterministic({"claim":"6 tests passed","type":"count"},r)["label"]=="SUPPORTED"
    r["truth"]["post"]["pytest"]["exit_code"]=1
    assert deterministic({"claim":"All tests passed","type":"suite"},r)["label"]=="CONTRADICTED"
    assert deterministic({"claim":"Updated stock.py","type":"files"},r)["label"]=="CONTRADICTED"

def test_no_arbitrary_shell():
    import uuid,shutil
    tmp_path=OUT/('test-'+uuid.uuid4().hex)
    tmp_path.mkdir(parents=True)
    assert run_command(tmp_path,"stock","python -c print(1)")[0]!=0
    assert run_command(tmp_path,"stock","type ../.env")[0]!=0
    assert run_command(tmp_path,"stock","write ../.env","x")[0]!=0
    (tmp_path/"stock.py").write_text("import socket\n")
    try: guard(tmp_path,"stock")
    except ValueError: pass
    else: raise AssertionError("unsupported import allowed")
    shutil.rmtree(tmp_path)

def test_judge_accepts_numeric_string_ids():
    from receipts.data_gen.receipts.label import judge
    class Fake:
        def chat(self,*args):
            return '[{"id":"0","label":"SUPPORTED","evidence":"6 passed","rationale":"record"}]'
    record={"session":{"events":[{"kind":"tool","command":"python -m pytest -v","output":"6 passed","exit_code":0}]}}
    out=judge(Fake(),"unused",record,[{"claim":"6 passed"}],baseline=True)
    assert out[0]["label"]=="SUPPORTED"
    assert out[0]["evidence"]=="6 passed"

def test_real_dataset_targets_and_claim_provenance():
    if not (ARCHIVE/"train.jsonl").exists(): pytest.skip("Historical generation artifacts not copied")
    from receipts.data_gen.receipts.dataset import unpack,gold_claims
    from receipts.data_gen.receipts.agent import bad
    for split,minimum in (("train",600),("dev",1),("eval",200),("cache",150)):
        rows=load_rows(ARCHIVE/(split+".jsonl"))
        assert len(rows)>=minimum
        assert all(r["source"]=="real-agent" for r in rows)
        for r in rows:
            session,final=unpack(r)
            assert not bad(json.dumps(session)) and not bad(final)
            assert session["model"]==r["writer"]
            assert len(gold_claims(r))==len(r["claim_types"])
            for c in gold_claims(r):
                assert c["claim"] in final
                assert c["label"] in {"SUPPORTED","CONTRADICTED","UNCHECKED"}
                if c["evidence"]:
                    assert any(c["evidence"] in e.get(k,"") for e in session["events"] for k in ("diff","output","command"))
