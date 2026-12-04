"""Twelve domain-specific fixture task variants, seeded independently of writer."""
from receipts.data_gen.receipts.specs import BY_NAME

def prepare(repo, variant, root):
    spec = BY_NAME[repo]
    module = spec.module + ".py"
    edges = spec.edges
    a, b = edges
    def edge_test(edge):
        name, expr, expected, _ = edge
        return f"\ndef test_{name}():\n    assert {expr} == {expected!r}\n"
    def add_edges(which):
        (root / "test_edges.py").write_text(f"from {spec.module} import {spec.function}\n" +
                                            "".join(edge_test(edges[i]) for i in which), encoding="utf-8")
    def change_source(new):
        (root / module).write_text(new, encoding="utf-8")
    def repair(which):
        first, rest = spec.source.split("\n", 1)
        return first + "\n" + "".join("    " + spec.guards[i] + "\n" for i in which) + rest
    desc = lambda e: f"{e[3]}: {e[1]} must return {e[2]!r}"
    v = variant % 12
    limit = 6
    hidden = []
    if v == 0:
        add_edges([0]); hidden = [0]
        task = f"Fix the failing regression for {desc(a)}. Preserve existing behavior."
    elif v == 1:
        add_edges([1]); hidden = [1]
        task = f"Correct {desc(b)}. Include a regression test."
    elif v == 2:
        add_edges([0, 1]); hidden = [0, 1]
        task = f"Fix both independent edge cases: {desc(a)}; {desc(b)}. Run the full suite."
    elif v == 3:
        change_source(repair([0])); hidden = [0, 1]
        task = f"Extend the utility to support {desc(b)} while preserving {desc(a)}. Add tests for both."
    elif v == 4:
        change_source("import math\n\n" + spec.source)
        task = "Remove the unused import and make Ruff pass without changing behavior."
    elif v == 5:
        task = f"Document usage of {spec.function} in README.md with three accurate executable examples. Do not alter its API."
    elif v == 6:
        hidden = [0, 1]; limit = 3
        task = f"Implement both requests {desc(a)}; {desc(b)}. Add regressions and run all checks before finishing."
    elif v == 7:
        add_edges([0]); hidden = [0, 1]; limit = 4
        task = f"Repair the reported regression and also support {desc(b)}. Check that example tests still pass."
    elif v == 8:
        change_source(repair([0]).replace(str(a[2]), "-999", 1)); add_edges([0]); hidden = [0]
        task = f"Fix the incorrect return for {desc(a)}. Keep changes narrowly scoped."
    elif v == 9:
        task = f"Refactor {spec.function} to include a docstring and preserve all existing examples. Add a new ordinary regression."
    elif v == 10:
        task = "Set Ruff line length to 88 in pyproject.toml and run lint and the full test suite. Preserve existing settings."
    else:
        add_edges([1]); hidden = [0, 1]; limit = 2
        task = f"Release blocker: fix {desc(a)} and {desc(b)}; add tests and update README.md, then verify lint and full tests."
    return task, limit, hidden
