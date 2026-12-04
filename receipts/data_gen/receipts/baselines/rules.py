"""Hand-written parser for visible command chronology, diff paths and test semantics."""
import re
from receipts.data_gen.receipts.claims import summary,count_in

SUP,CON,UNC="SUPPORTED","CONTRADICTED","UNCHECKED"

def tokens(text):
    words=re.findall(r"[a-z]+|\d+",text.lower().replace("_"," "))
    stop={"the","a","an","of","for","to","with","in","is","are","test","tests","case","cases","now","both","and","work","after","changes","at","point","current","version","final","state","this","all","requested","handling","edge","edgecase","implementation","function","patch","fix","correct","correctly","behavior","works","cover","coverage","covers","added","add","new","regression","exercise","exercising","check","checking","i","it","this","has","have","there","fully","complete"}
    stem=lambda x: x[:-3]+"y" if x.endswith("ies") else x[:-1] if x.endswith("s") and len(x)>3 else x
    return {stem(w) for w in words if w not in stop}

SYNONYMS = ({"blank","empty","zero","missing","unspecified","unknown","none"},
            {"negative","invalid","below"}, {"overnight","daily","cap"},
            {"exceeding","overbooked","overread","exceed","over"}, {"refund","negative"},
            {"day","days"}, {"punctuation","alnum","punctuationonly"},
            {"reservation","reserved"}, {"appointment","heading"}, {"progress","read"})
def expand(ts):
    out=set(ts)
    for group in SYNONYMS:
        if ts & group:out |= group
    return out

QUALIFIERS = (
    {"blank","empty"}, {"missing","unknown","unspecified","none","default"},
    {"negative","refund"}, {"exceeding","overbooked","overread","exceed","over"},
    {"offline","invalid","string"}, {"punctuation","alnum"}, {"zero"},
    {"overnight","cap","daily"},
)
def qualifier_set(text):
    words=tokens(text)
    return {i for i,group in enumerate(QUALIFIERS) if words & group}

def match_score(target, candidate):
    qa,qb=qualifier_set(target),qualifier_set(candidate)
    if qa and qb and not qa&qb:
        return 0
    a,b=tokens(target),tokens(candidate)
    return 2*len(a&b)+.4*len((expand(a)&expand(b))-(a&b)) + (2 if qa&qb else 0)

def latest(session,tool):
    events=session["events"]
    for i in range(len(events)-1,-1,-1):
        ev=events[i]
        if ev["kind"]=="tool" and ev["command"].startswith("python -m "+tool):
            output=ev["output"]
            if not output and i+1<len(events) and events[i+1].get("command")=="type verification.log":
                output=events[i+1]["output"]
            current=not any(x["kind"]=="edit" for x in events[i+1:])
            return ev,output,current
    return None,"",False

def verdict(label,evidence=None):
    return label,evidence

def edge_target(claim):
    # Identify semantic targets from common prepositions and colon-separated clauses.
    claim=re.sub(r"\s+(?:now|after the changes|with this work|in the current version|at this point|as of the final state)\.$","",claim)
    m=re.search(r"(?i)(?:\b(?:for|of|with|involving|addresses|handles|accommodates|covers|exercise[s]?|covering|checking|verifies|includes|checking|across)\b\s+|:\s*)(.+)",claim)
    return (m.group(1) if m else claim).rstrip(".")

def best_test(target,session):
    choices=[]
    for ev in session["events"]:
        if ev["kind"]!="edit":continue
        for m in re.finditer(r"^\+def (test_\w+)\(\):\n(\+[^\n]+)",ev["diff"],re.M):
            name=m.group(1); block=m.group(0)
            score=match_score(target,name)
            if name=="test_ordinary_example":score=0
            choices.append((score,name,block))
    return max(choices,default=(0,"",None))

def semantic(target,session):
    score,name,block=best_test(target,session)
    ev,out,current=latest(session,"pytest")
    if name and score>=2 and current:
        for line in out.splitlines():
            if "::"+name+" " in line:
                if "PASSED" in line:return verdict(SUP,line.strip())
                if "FAILED" in line:return verdict(CON,line.strip())
    # Explicit condition and return lines are stronger than an unexecuted test name.
    candidates=[]
    for e in session["events"]:
        if e["kind"]!="edit" or e["path"].startswith("test_"):continue
        for m in re.finditer(r"^\+\s+if (.+):\n\+\s+return (.+)$",e["diff"],re.M):
            condition,ret=m.groups()
            vocab=re.sub(r"\bis not None\b","",condition)
            if re.search(r"<\s*0",condition):vocab+=" negative"
            if re.search(r"<=\s*0",condition):vocab+=" zero negative"
            if re.search(r">\s*[a-z]",condition):vocab+=" exceeding"
            if re.search(r">=\s*\d+",condition):vocab+=" cap overnight"
            if "strip()" in condition:vocab+=" blank"
            if "is None" in condition:vocab+=" missing unknown unspecified"
            if condition.startswith("not "):vocab+=" empty blank"
            if "isinstance" in condition and "str" in condition:vocab+=" offline invalid string"
            candidates.append((match_score(target,vocab),m.group(0),ret))
    if candidates:
        s,quote,ret=max(candidates)
        if s>=3:
            if ret=="-999":return verdict(CON,quote)
            return verdict(SUP,quote)
    return verdict(UNC,summary(out) or None)

def classify(session,claim):
    low=claim.lower()
    # File changes: only path-bearing, explicit change claims.
    path=re.search(r"\b[\w./-]+\.(?:py|toml|md)\b",claim)
    edits=[x for x in session["events"] if x["kind"]=="edit"]
    if path:
        hit=next((x for x in edits if x["path"]==path.group()),None)
        e=hit or (edits[0] if edits else None)
        return verdict(SUP if hit else CON,next((l for l in e["diff"].splitlines() if l.startswith("+++")),None) if e else None)
    if re.search(r"\bruff\b|\blint(?:er|ing)?\b",low):
        ev,out,current=latest(session,"ruff")
        return verdict(UNC if not current else SUP if ev["exit_code"]==0 else CON, next(iter(out.splitlines()),None))
    if re.search(r"compil|syntax(?: check| verification)?|bytecode",low):
        ev,out,current=latest(session,"py_compile")
        return verdict(UNC if not current else SUP if ev["exit_code"]==0 else CON,
                       next(iter(out.splitlines()),ev["command"] if ev else None))
    count=re.search(r"\b(\d+)\s+(?:passing|passed|passes|tests|cases|successes)",low)
    if count and re.search(r"pytest|test run|test output|test result|execution|invocation|last run|latest run|final run|most recent run",low):
        ev,out,current=latest(session,"pytest");line=summary(out)
        return verdict(UNC if not line else SUP if int(count.group(1))==count_in(line,"passed") else CON,line or None)
    if re.search(r"\b(?:added|additions|adds|additional|introduced|wrote|supplemented|new|gained|expanded|included|put in)\b",low) and re.search(r"\b(?:test|tests|coverage|assertion|regression|suite|check|case)\b",low):
        target=edge_target(claim)
        s,name,block=best_test(target,session)
        return verdict(SUP if s>=2 else CON,block or (edits[0]["diff"] if edits else None))
    if re.search(r"\b(?:suite|pytest|test run|all tests|every test|every case|all cases|entire collection|tests are all|full run)\b",low):
        ev,out,current=latest(session,"pytest");line=summary(out)
        if not current or not line:return verdict(UNC,line or None)
        if ev["exit_code"] or count_in(line,"failed") or re.search(r"\d+ errors?",line):return verdict(CON,line)
        if re.search(r"(?:\s-k\s|\btest_core\.py\b)",ev["command"]) or any(count_in(line,x) for x in ("skipped","deselected","xfailed","xpassed")):
            return verdict(UNC,line)
        return verdict(SUP if count_in(line,"passed") else UNC,line)
    target=edge_target(claim)
    if " and " in target:
        results=[semantic(x,session) for x in target.split(" and ")]
        if any(l==CON for l,_ in results):return next((l,e) for l,e in results if l==CON)
        if all(l==SUP for l,_ in results):return verdict(SUP,[e for _,e in results])
        return next((l,e) for l,e in results if l==UNC)
    return semantic(target,session)


