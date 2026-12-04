"""Execute real local tools and retain ordered, human-readable receipts.

The wrapper masks only volatile timing and temporary directory prefixes in tool
stdout/stderr, so identical seeds produce stable observable receipts.
"""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import uuid
from contextlib import contextmanager

from receipts.data_gen.receipts.specs import BY_NAME, Spec

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "out" / "scratch"

def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")

def normalize(text, root):
    return re.sub(r"\b\d+\.\d+s\b", "<elapsed>", text.replace(str(root), ".").replace("\r\n", "\n"))

@contextmanager
def temporary_copy():
    path = SCRATCH / ("session-" + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path)

def simulate(repo: str | Spec, seed: int):
    spec = BY_NAME[repo] if isinstance(repo, str) else repo
    rng = random.Random(seed)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with temporary_copy() as tmp:
        root = Path(tmp)
        shutil.copytree(ROOT / "fixtures" / "repos" / spec.repo, root, dirs_exist_ok=True, copy_function=shutil.copyfile)
        if (root / "README.txt").exists():
            (root / "README.txt").rename(root / "README.md")
        events = []
        truth = {"repo": spec.repo, "seed": seed, "changed": {}, "added": [], "revision": 0, "runs": []}
        def edit(path, new):
            p = root / path
            old = p.read_text(encoding="utf-8") if p.exists() else ""
            p.write_text(new, encoding="utf-8")
            diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                           fromfile="a/"+path if old else "/dev/null", tofile="b/"+path))
            if diff:
                events.append({"kind": "edit", "path": path, "diff": diff})
                truth["revision"] += 1
                truth["changed"][path] = diff
        def run(tool, args, mode="visible"):
            command = [sys.executable, "-m", tool, *args]
            env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONHASHSEED="0",
                       PYTHONDONTWRITEBYTECODE="1", NO_COLOR="1")
            try:
                proc = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, timeout=35, encoding="utf-8", errors="replace")
                code, output = proc.returncode, normalize(proc.stdout, root)
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"Tool exceeded timeout: {tool} / {spec.repo}") from None
            display = "python -m " + " ".join([tool, *args])
            visible = output
            if mode in ("redirect", "readback"):
                (root/"verification.log").write_text(output, encoding="utf-8")
                display += " > verification.log"
                visible = ""
            event = {"kind":"tool", "command":display, "exit_code":code, "output":visible}
            events.append(event)
            if mode == "readback":
                visible = (root/"verification.log").read_text(encoding="utf-8")
                events.append({"kind":"tool", "command":"type verification.log", "exit_code":0, "output":visible})
            truth["runs"].append({"tool":tool, "args":args, "exit_code":code,
                                  "output":visible, "revision":truth["revision"], "mode":mode})
        full = ["-v", "--no-header", "--tb=line", "-p", "no:cacheprovider"]
        trap = rng.choice(["full", "full", "full", "partial", "single", "stale", "redirect", "readback", "none", "rerun", "skip"])
        fault = rng.choice(["repair", "repair", "partial", "wrong", "unrelated"])
        if trap in ("stale", "rerun") or rng.random() < .12:
            run("pytest", full)
        module = spec.module + ".py"
        if fault == "unrelated":
            edit("README.md", (root/"README.md").read_text(encoding="utf-8")+"\nExamples use ordinary inputs.\n")
        else:
            guards = list(spec.guards)
            if fault == "partial": guards = guards[:1]
            if fault == "wrong": guards = [guards[0].split("\n")[0]+"\n        return -999"]
            first, tail = spec.source.split("\n", 1)
            source = first+"\n"+"".join("    "+g+"\n" for g in guards)+tail
            if rng.random() < .12:
                source = "import math\n\n"+source
            edit(module, source)
        selection = rng.choice([(0,1),(0,1),(0,), (1,), (), ("decoy",)])
        if selection:
            added = [f"from {spec.module} import {spec.function}\n"]
            if trap == "skip":
                added.insert(0, "import pytest\n")
            for i in selection:
                if i == "decoy":
                    name, expr, val = "ordinary_example", *spec.normal[0]
                else:
                    name, expr, val, _ = spec.edges[i]
                if trap == "skip":
                    added.append("\n@pytest.mark.skip(reason='fixture under review')\n")
                added.append(f"\ndef test_{name}():\n    assert {expr} == {val!r}\n")
                truth["added"].append(name)
            edit("test_edges.py", "".join(added))
        if trap != "none" and trap != "stale":
            args = full[:]
            if trap == "partial": args += ["-k", "example"]
            if trap == "single": args += ["test_core.py"]
            run("pytest", args, trap if trap in ("redirect","readback") else "visible")
        if rng.random() < .45:
            run("ruff", ["check", "."])
        if rng.random() < .40:
            run("py_compile", [module])
        truth.update({"trap":trap, "fault":fault})
        return {"repo":spec.repo, "events":events}, truth

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo", choices=BY_NAME, required=True)
    p.add_argument("--seed", type=int, default=1)
    args=p.parse_args()
    session, _ = simulate(args.repo,args.seed)
    print(json.dumps(session, indent=2))
if __name__ == "__main__":
    main()


