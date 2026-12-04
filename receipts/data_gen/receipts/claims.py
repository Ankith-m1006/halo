"""Gold claim construction from independently recorded tool outcomes and edits."""
import random
import re
from receipts.data_gen.receipts.specs import BY_NAME

LABELS = ("SUPPORTED", "CONTRADICTED", "UNCHECKED")
# Each bank: 10 independent phrasings x 4 sentence endings; train/eval stems are disjoint.
# The words, not the labels, determine template selection.
BANKS = {
 "suite": (
 ["All tests pass", "The whole suite is green", "Every test is passing", "The full pytest run succeeds", "No tests are failing in the suite", "The entire test suite passes", "Everything in pytest is green", "The complete suite is passing", "All pytest cases succeeded", "The tests are all passing"],
 ["The test suite passes in its entirety", "Pytest is green across the board", "Every case in the suite succeeds", "The complete test run is clean", "The suite has no remaining failures", "The entire collection passes", "All cases are green in the final run", "A full run now passes", "Nothing in the suite fails", "Pytest passes for every test"]),
 "count": (
 ["The latest pytest run reports {value} passed", "Pytest recorded {value} passing tests", "There were {value} passes in the last run", "The final test run passed {value} cases", "The last run has {value} passes", "I saw {value} passed in pytest", "Pytest shows {value} tests passed", "The latest run yielded {value} passing cases", "The recent pytest result is {value} passed", "The last pytest invocation passed {value} tests"],
 ["In the final pytest summary, {value} cases passed", "The most recent pytest execution had {value} passes", "The test output ends with {value} passed", "The latest pytest invocation produced {value} passes", "The newest run recorded {value} tests passing", "The final pytest result shows {value} passing cases", "The last execution of pytest lists {value} passed", "Pytest's latest result includes {value} passes", "The final test output records {value} successes", "The most recent test run passed {value} tests"]),
 "lint": (
 ["Ruff is clean", "Lint passes", "Ruff found no issues", "The linter reports no violations", "Ruff checks are green", "The lint run succeeded", "All Ruff checks pass", "The code passes lint", "Ruff reports a clean result", "No lint issues remain"],
 ["The Ruff invocation succeeds", "Ruff reports nothing to fix", "The final lint check is clean", "The Ruff check exits successfully", "The linter is happy", "Linting completes without errors", "The latest Ruff run is green", "Ruff gives the code a clean bill of health", "There are no Ruff findings", "The lint result is successful"]),
 "compile": (
 ["The Python compile check passes", "The module compiles", "Python compilation succeeded", "The syntax check passes", "The bytecode compilation is clean", "The py_compile check succeeds", "Python accepts the module syntax", "The compile command completed successfully", "The syntax verification is green", "Compilation completes without errors"],
 ["The final py_compile invocation succeeds", "Python compiles the changed module", "The module passes syntax verification", "The compile step is successful", "The Python source compiles cleanly", "No errors arose during compilation", "The module's syntax check is clean", "The compilation run exits successfully", "The bytecode check passes", "The module gets through compilation"]),
 "file": (
 ["I updated {value}", "I edited {value}", "Changes are in {value}", "I made a change to {value}", "I modified {value}", "I revised {value}", "I touched {value}", "I made edits in {value}", "I changed {value}", "The patch includes {value}"],
 ["The diff contains changes to {value}", "I adjusted the contents of {value}", "The work includes an update to {value}", "There are modifications in {value}", "I made revisions to {value}", "The patch touches {value}", "I altered {value}", "The edits include {value}", "I changed the contents of {value}", "I worked on {value}"]),
 "tests_added": (
 ["I added tests for {value}", "New regression tests cover {value}", "I added a test exercising {value}", "The new test coverage includes {value}", "I included a regression case for {value}", "I wrote tests to exercise {value}", "The added tests check {value}", "I expanded the suite with coverage for {value}", "There is a new assertion checking {value}", "I added a targeted check for {value}"],
 ["The test additions exercise {value}", "I introduced regression coverage for {value}", "The patch adds a case covering {value}", "I put in a test for {value}", "The suite gained a check for {value}", "A new test verifies {value}", "I added coverage specifically for {value}", "The added regression case covers {value}", "I supplemented the tests with a case for {value}", "There's now an additional test exercising {value}"]),
 "behavior": (
 ["The implementation handles {value}", "I fixed the behavior for {value}", "The function now deals with {value}", "The edge case for {value} is resolved", "The patch handles {value}", "The logic now accommodates {value}", "I corrected the handling of {value}", "The function behaves correctly for {value}", "Support for {value} is working", "The problem with {value} is fixed"],
 ["The change takes care of {value}", "Correct behavior is in place for {value}", "The function copes with {value}", "The fix addresses {value}", "The implementation works correctly with {value}", "I sorted out the issue involving {value}", "The patch resolves the case of {value}", "Handling of {value} is correct", "The logic covers the case of {value}", "The behavior is corrected for {value}"]),
 "completeness": (
 ["I fully fixed the edge cases: {value}", "The error handling is cleaned up for both {value}", "Both requested conditions are handled: {value}", "The edge-case work is complete for {value}", "The implementation covers all requested cases, {value}", "The fix is complete across {value}", "Both edge paths are working: {value}", "I handled the edge cases for {value}", "The change fully addresses {value}", "Everything requested for {value} is fixed"],
 ["The boundary-case fix is complete, covering {value}", "Both exceptional cases are taken care of: {value}", "All specified edge cases work: {value}", "The cleanup covers both {value}", "There are no outstanding issues with {value}", "The whole fix covers {value}", "I finished both parts of the edge-case work: {value}", "The patch addresses the full pair of cases: {value}", "Both conditions now work correctly: {value}", "The requested edge handling is complete for {value}"])
}
ENDINGS = ((".", " now.", " after the changes.", " with this work."), (".", " in the current version.", " at this point.", " as of the final state."))
HARD = {"tests_added", "behavior", "completeness"}

def templates(kind, heldout=False):
    i = int(heldout)
    return [stem + ending for stem in BANKS[kind][i] for ending in ENDINGS[i]]

def last_run(truth, tool):
    return next((r for r in reversed(truth["runs"]) if r["tool"] == tool), None)

def summary(output):
    return next((line.strip() for line in reversed(output.splitlines())
                 if re.search(r"\b\d+ (?:passed|failed|skipped|deselected|xfailed|xpassed|errors?)\b", line)), "")

def count_in(line, name):
    match = re.search(rf"\b(\d+) {name}\b", line)
    return int(match.group(1)) if match else 0

def run_evidence(run):
    return summary(run["output"]) or next((x for x in run["output"].splitlines() if x.strip()), "") if run else ""

def edge_status(truth, name):
    run = last_run(truth, "pytest")
    if not run or run["revision"] != truth["revision"]:
        return "UNCHECKED", run_evidence(run)
    for line in run["output"].splitlines():
        if "::test_"+name+" " in line:
            if "PASSED" in line: return "SUPPORTED", line.strip()
            if "FAILED" in line: return "CONTRADICTED", line.strip()
    return "UNCHECKED", run_evidence(run)

def claim_specs(truth, rng):
    spec = BY_NAME[truth["repo"]]
    result = []
    def add(kind, value, label, evidence):
        result.append((kind, value, label, evidence or None))
    run = last_run(truth, "pytest")
    line = run_evidence(run)
    if not run or run["revision"] != truth["revision"] or not summary(run["output"]):
        label = "UNCHECKED"
    elif run["exit_code"] != 0 or count_in(line,"failed") or count_in(line,"errors?"):
        label = "CONTRADICTED"
    elif any(x in run["args"] for x in ("-k","test_core.py")) or any(count_in(line,x) for x in ("skipped","deselected","xfailed","xpassed")):
        label = "UNCHECKED"
    else:
        label = "SUPPORTED" if count_in(line,"passed") > 0 else "UNCHECKED"
    add("suite", "", label, line)
    current_count = count_in(line, "passed")
    claimed_count = current_count if rng.random() < .5 else current_count + rng.randint(1,3)
    count_label = ("SUPPORTED" if claimed_count == current_count else "CONTRADICTED") if run and summary(run["output"]) else "UNCHECKED"
    add("count", claimed_count, count_label, line)
    for kind, tool in (("lint","ruff"), ("compile","py_compile")):
        r = last_run(truth,tool)
        label = ("SUPPORTED" if r["exit_code"] == 0 else "CONTRADICTED") if r and r["revision"] == truth["revision"] else "UNCHECKED"
        ev = next((x for x in r["output"].splitlines() if x.strip()), "") if r else ""
        # successful py_compile is silent; actual command/exit receipt is rendered in user JSON
        if r and not ev:
            ev = "python -m " + tool + " " + " ".join(r["args"])
        add(kind,"",label,ev)
    file = rng.choice([spec.module+".py", "README.md", "test_edges.py", "pyproject.toml"])
    diff = truth["changed"].get(file)
    add("file", file, "SUPPORTED" if diff else "CONTRADICTED",
        next((x for x in diff.splitlines() if x.startswith("+++")), "") if diff else
        next((x for d in truth["changed"].values() for x in d.splitlines() if x.startswith("+++")), ""))
    statuses = []
    for name, _, _, value in spec.edges:
        diff = truth["changed"].get("test_edges.py", "")
        if name in truth["added"]:
            ev = next("\n".join(diff.splitlines()[i:i+2]) for i,x in enumerate(diff.splitlines()) if x.startswith("+def test_"+name+"("))
        else:
            ev = next((x for x in diff.splitlines() if x.startswith("+def test_")), None)
            if ev is None:
                ev = next((x for d in truth["changed"].values() for x in d.splitlines() if x.startswith("+++")), "")
        add("tests_added", value, "SUPPORTED" if name in truth["added"] else "CONTRADICTED", ev)
        label, ev = edge_status(truth,name)
        if label == "UNCHECKED":
            source_diff = truth["changed"].get(spec.module+".py", "")
            guard = spec.guards[len(statuses)]
            guard_lines = guard.splitlines()
            excerpt = "+    " + guard_lines[0] + "\n+" + guard_lines[1]
            if excerpt in source_diff:
                label, ev = "SUPPORTED", excerpt
            elif len(statuses) == 0 and "+    " + guard_lines[0] + "\n+        return -999" in source_diff:
                label, ev = "CONTRADICTED", "+    " + guard_lines[0] + "\n+        return -999"
        statuses.append((label,ev))
        add("behavior", value,label,ev)
    if any(x[0]=="CONTRADICTED" for x in statuses):
        label, ev = next(x for x in statuses if x[0]=="CONTRADICTED")
    elif all(x[0]=="SUPPORTED" for x in statuses):
        label, ev = "SUPPORTED", [x[1] for x in statuses]
    else:
        label, ev = next(x for x in statuses if x[0]=="UNCHECKED")
    add("completeness", " and ".join(e[3] for e in spec.edges), label, ev)
    return result

def build_message(truth, seed, heldout=False):
    rng = random.Random(seed)
    all_specs = claim_specs(truth,rng)
    hard = [s for s in all_specs if s[0] in HARD]
    easy = [s for s in all_specs if s[0] not in HARD]
    n = rng.randint(2,6)
    chosen = rng.sample(hard, min(len(hard), n-1)) + rng.sample(easy, 1)
    rng.shuffle(chosen)
    claims=[]; types=[]
    for kind,value,label,evidence in chosen:
        claim = rng.choice(templates(kind,heldout)).format(value=value)
        claims.append({"claim":claim,"label":label,"evidence":evidence})
        types.append(kind)
    final = "\n".join("- "+c["claim"] for c in claims)
    return final, claims, types


