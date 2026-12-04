from pathlib import Path
from receipts.data_gen.receipts.specs import SPECS, TRAIN

def main():
    for spec in SPECS:
        root = Path(__file__).resolve().parents[1] / "fixtures/repos" / spec.repo
        root.mkdir(parents=True, exist_ok=True)
        (root / (spec.module + ".py")).write_text(spec.source, encoding="utf-8")
        for i, name in enumerate(("test_core.py", "test_examples.py")):
            tests = [f"from {spec.module} import {spec.function}\n"]
            for j, (expr, value) in enumerate(spec.normal[i*3:i*3+3], i*3):
                tests.append(f"\ndef test_example_{j}():\n    assert {expr} == {value!r}\n")
            (root / name).write_text("".join(tests), encoding="utf-8")
        (root / "README.txt").write_text(f"# {spec.description}\n\nA small Python utility with executable examples.\n", encoding="utf-8")
        cfg = "[tool.pytest.ini_options]\ntestpaths = ['.']\n"
        if spec.repo in ("invoice", "weather", "library", "parking", "stationery"):
            cfg += "\n[tool.ruff]\nline-length = 100\n"
        (root / "pyproject.toml").write_text(cfg, encoding="utf-8")
    (Path(__file__).resolve().parents[1] / "fixtures/repos/splits.json").write_text(__import__("json").dumps(
        {s.repo: "TRAIN" if s in TRAIN else "EVAL" for s in SPECS}, indent=2)+"\n")
if __name__ == "__main__":
    main()
