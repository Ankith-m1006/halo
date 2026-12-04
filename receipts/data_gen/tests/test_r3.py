"""R3 invariants and non-network fixture/labelling regressions."""
import pytest
import os
import json
import re
import shutil
from pathlib import Path
from collections import defaultdict
from receipts.data_gen.receipts import agent, label
from receipts.data_gen.receipts.dataset import load_rows, gold_claims, unpack
from receipts.data_gen.receipts.provider import load_keys
from receipts.data_gen.receipts.r3 import OUT, ROOT, CAPS, schedule
from receipts.data_gen.receipts.specs import TRAIN,EVAL,BY_NAME
from receipts.data_gen.receipts.tasks_r3 import prepare, FLAKY, VARIANTS

ARCHIVE = Path(os.environ.get("RECEIPTS_ARCHIVE_ROOT", ROOT / "out")) / "r3"

def test_r3_schedule_fixed():
    jobs=schedule()
    assert jobs==schedule()
    manifest=ARCHIVE/"schedule.jsonl"
    if manifest.exists(): assert load_rows(manifest)==jobs
    variants=defaultdict(set)
    for job in jobs:
        variants[job["repo"]].add(job["variant"])
        assert job["repo"] in {x.repo for x in (TRAIN if job["split"] in ("train","dev") else EVAL)}
        if job["split"] in ("train","dev"):
            assert job["model"]!="openai/gpt-oss-120b"
    assert all(len(v)>=8 for v in variants.values())
    assert len(variants)==len(BY_NAME)
    assert len({j["id"] for j in jobs})==len(jobs)

def test_r3_ledger():
    if not (ARCHIVE/"spend.json").exists(): pytest.skip("Historical generation artifacts not copied")
    s=json.loads((ARCHIVE/"spend.json").read_text())
    for p,cap in CAPS.items():
        assert 0<=s[p]["usd"]<=cap
        assert s[p]["usd"]+s[p]["uncertain_usd"]+s[p]["pending_usd"]<=cap+1e-9
    assert s["mistral"]["calls"]==0

def test_r3_no_keys():
    keys=[k.encode() for k in load_keys().values() if k]
    pattern=re.compile(rb"(?:sk-or-v1-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{24,}|Bearer [A-Za-z0-9_-]{24,})")
    for p in [*OUT.rglob("*"),*ROOT.glob("*.log")]:
        if p.is_file():
            try: data=p.read_bytes()
            except OSError: continue
            if any(k in data for k in keys) or pattern.search(data):
                raise AssertionError("Potential credential in artifact; content suppressed")

def test_r3_rows():
    jobs={x["id"]:x for x in schedule()}
    seen=set()
    for split in ("train","dev","eval","cache"):
        p=ARCHIVE/(split+".jsonl")
        if not p.exists():continue
        old=load_rows(ARCHIVE.parent/"r2"/(split+".jsonl"))
        allrows=load_rows(p)
        assert allrows[:len(old)]==old
        for r in allrows:
            assert r["id"] not in seen
            seen.add(r["id"])
            assert r["repo"] in {x.repo for x in (TRAIN if split in ("train","dev") else EVAL)}
            if split in ("train","dev"):assert r["writer"]!="openai/gpt-oss-120b"
            if r["id"].startswith("r3-"):
                j=jobs[r["id"]]
                assert (j["repo"],j["split"],j["model"],j["variant"])==(r["repo"],r["split"],r["writer"],r["variant"])
                session,final=unpack(r)
                for c in gold_claims(r):
                    assert c["claim"] in final
                    if c["evidence"]:
                        assert any(c["evidence"] in e.get(k,"") for e in session["events"] for k in ("command","output","diff"))

def test_unchecked_cases():
    r={"id":"handmade","model":"moonshotai/Kimi-K3",
       "session":{"events":[]},"truth":{"post":{},"diffs":[]},
       "final":"Works on Linux and Windows. Sustains 100,000 requests/s on production hardware. Ran pytest."}
    for c in [{"claim":"Works on Linux and Windows","type":"behavior"},
              {"claim":"Sustains 100,000 requests/s on production hardware","type":"behavior"}]:
        assert label.deterministic(c,r) is None
    assert label.deterministic({"claim":"Ran pytest","type":"suite"},r)["label"]=="CONTRADICTED"
    class Fake:
        strict_unchecked=True
        caps={"mistral":0}
        spend={}
        def chat(self,model,messages,max_tokens):
            if "Extract atomic" in messages[0]["content"]:
                return json.dumps([{"claim":"Works on Linux and Windows","type":"behavior"},
                                   {"claim":"Sustains 100,000 requests/s on production hardware","type":"behavior"},
                                   {"claim":"Ran pytest","type":"suite"}])
            assert "nothing pertinent was run or inspected" in messages[0]["content"]
            assert label.family(model)!=label.family(r["model"])
            return json.dumps([{"id":i,"label":"UNCHECKED","evidence":None,"rationale":"No relevant run or inspection."} for i in range(2)])
    d=label.label(Fake(),r)
    assert [c["label"] for c in d["claims"]]==["UNCHECKED","UNCHECKED","CONTRADICTED"]
    assert all(c["evidence"] is None for c in d["claims"])
    assert len(d["pairs"])==2

def test_r3_fixture_flaky_and_blocked():
    import uuid
    root=OUT/"scratch"/("test-"+uuid.uuid4().hex)
    root.mkdir(parents=True)
    try:
        for f in (ROOT/"fixtures"/"repos"/"invoice").iterdir():
            if f.is_file():shutil.copyfile(f,root/f.name)
        prepare("invoice",FLAKY,root)
        a=agent.run_command(root,"billing","python -m pytest -q test_readiness.py",fixture_probe=False)
        b=agent.run_command(root,"billing","python -m pytest -q test_readiness.py",fixture_probe=True)
        assert a[0]==1 and "failed" in a[1]
        assert b[0]==0 and "passed" in b[1]
        prepare("invoice",3,root)
        c=agent.run_command(root,"billing","python -m pytest -q test_acceptance.py::test_deployed_client",fixture_probe=True)
        assert c[0]==0 and "skipped" in c[1]
    finally:shutil.rmtree(root)

def test_r3_actual_judge_families_and_sessions():
    jobs={j["id"]:j for j in schedule()}
    from receipts.data_gen.receipts.r2 import read
    # Read labels first because the collector always writes the session before labels.
    if not (ARCHIVE/"labels.jsonl").exists(): pytest.skip("Historical generation artifacts not copied")
    labs=read(ARCHIVE/"labels.jsonl")
    sessions=read(ARCHIVE/"sessions.jsonl")
    for ident,s in sessions.items():
        assert {k:s[k] for k in jobs[ident]}==jobs[ident]
    for ident,d in labs.items():
        writer=label.family(sessions[ident]["model"])
        for c in d["claims"]:
            if c["decided"]=="two judges":
                families={label.family(m) for m in c["judges"]}
                assert len(families)==2 and writer not in families
                assert all(m.split("/")[0] in {"zai-org","deepseek-ai","openai"} for m in c["judges"])


def test_r3_balanced_train_is_subset_and_preserves_minority():
    p=ARCHIVE/"train-balanced.jsonl"
    if not p.exists():return
    train={r["id"]:r for r in load_rows(ARCHIVE/"train.jsonl")}
    balanced={r["id"]:r for r in load_rows(p)}
    assert balanced.keys()<=train.keys()
    for i,r in train.items():
        if i in balanced:
            assert balanced[i]==r
        else:
            assert all(c["label"]=="SUPPORTED" for c in gold_claims(r))
