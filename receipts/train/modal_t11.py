"""T11 Modal orchestration: synthetic + real agent-PR SFT arms, dev selection, one scoring run on the frozen real-PR test set."""

# ruff: noqa: T201, PLC0415
import json
import time
from pathlib import Path

import modal

from receipts.eval import modal_t5 as t5
from receipts.train import modal_app as t2

ROOT = t2.ROOT
HERE = ROOT / "receipts/train"
DATA = HERE / "data-t11"
OUT = ROOT / "receipts/eval/results-t11"
NAMES = ("train-t11-a.jsonl", "train-t11-b.jsonl", "dev-t3.jsonl", "dev-real-t11.jsonl", "real-train-t11.jsonl")
ARMS = {"a": 2743, "b": 3415}
SPLITS = {
    "dev": "receipts/eval/data/dev.jsonl",
    "devreal": "receipts/realworld_train/dev-real.jsonl",
    "real": "receipts/realworld/realworld.jsonl",
    "contra": "receipts/realworld_contra/realworld_contra.jsonl",
    "eval": "receipts/eval/data/eval.jsonl",
    "cache": "receipts/eval/data/cache.jsonl",
    "devcontra": "receipts/train/data-t12/devcontra-t12.jsonl",
    "test2": "receipts/realworld_test2/realworld_test2.jsonl",
    "dev4": "receipts/train/data-t14/dev4-t14.jsonl",
    "test3": "receipts/realworld_test3/realworld_test3.jsonl",
}
DATA12 = HERE / "data-t12"
OUT12 = ROOT / "receipts/eval/results-t12"
ARMS12 = ("c", "d")
CAP12 = 35.0
DATA14 = HERE / "data-t14"
OUT14 = ROOT / "receipts/eval/results-t14"
CAP14 = 40.0
DEV14 = ("dev", "devreal", "devcontra", "dev4", "contra")
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CAP = 20.0
PRICE = 6.25
IGNORE = ["**/*.log", "**/*.md", "**/spend.json", "**/__pycache__/**", "**/raw/**", "**/results*/**", "**/runs/**", "**/data-t*/**",
          "**/data/**", "**/fixtures/**", "**/out/**", "**/*.jsonl", "**/.env", "**/judgments/**",
          "**/baseline-results/**", "realworld/**", "realworld_train/**", "realworld_contra/**", "whitecircle/**", "grpo/**", "data_gen/**",
          "**/test_*.py"]
app = modal.App("receipts-t11", include_source=False)


def with_source(image):
    return image.add_local_python_source("receipts", ignore=IGNORE) if modal.is_local() else image


@app.function(image=with_source(t2.hopper), volumes=t2.VOLUMES, timeout=1800, cpu=8, memory=32768, retries=0)
def prepare_remote():
    from datasets import load_dataset
    from transformers import AutoTokenizer

    start = time.monotonic()
    try:
        for arm in ARMS:
            result = load_dataset(
                "json",
                data_files={"train": f"/receipts-data/train-t11-{arm}.jsonl", "test": "/receipts-data/dev-t3.jsonl"},
            )
            result.save_to_disk(f"/receipts-data/dataset-t11-{arm}")
        t2.data.commit()
        tokenizer = AutoTokenizer.from_pretrained(t2.MODELS["gemma"], revision=REVISION, local_files_only=True)
        lengths = {}
        for name in NAMES:
            rows = [json.loads(x) for x in Path(f"/receipts-data/{name}").read_text(encoding="utf-8").splitlines()]
            lens = []
            for row in rows:
                ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
                lens.append(len(ids["input_ids"] if hasattr(ids, "keys") else ids))
            over = [i for i, n in enumerate(lens) if n > 4096]
            lengths[name] = {"rows": len(lens), "max": max(lens), "over_4096": len(over), "over_indices": over[:20]}
        return {"ok": True, "lengths": lengths, "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


@app.function(image=with_source(t2.blackwell), gpu="B200", volumes=t2.VOLUMES, timeout=3600, cpu=8, memory=98304,
              retries=0)
def train_remote(config, steps):
    return t2.sft(config, 1, "B200", steps)


@app.function(image=with_source(t2.blackwell), gpu="B200", volumes=t2.VOLUMES, timeout=1500, cpu=8, memory=98304,
              retries=0)
def hubcheck_remote(config):
    """Rerun check: the public recipe as written (Hub dataset), 3 steps, nothing saved."""
    import os
    import subprocess

    start = time.monotonic()
    os.chdir("/receipts-repo")
    command = ["python", "scripts/training/sft.py", config, "--max_steps=3",
               "--save_strategy=no", "--eval_strategy=no", "--eval_on_start=false", "--output_dir=/tmp/hubcheck"]
    p = subprocess.run(command, capture_output=True, text=True, errors="replace", check=False)
    lines = (p.stdout + p.stderr).splitlines()
    keep = [x for x in lines if any(k in x for k in ("Loading dataset", "num_rows", "train_loss", "'loss'", "Error",
                                                      "error", "Traceback", "train_runtime"))]
    return {"returncode": p.returncode, "lines": keep[-40:], "tail": lines[-15:], "wall_seconds": time.monotonic() - start}


@app.function(image=with_source(t5.image), gpu="B200", cpu=8, memory=98304, timeout=2400, volumes=t2.VOLUMES,
              retries=0)
def generate_remote(adapter, batches, seed):
    """Generate with the base model plus one adapter for each (name, messages) batch."""
    from peft import PeftModel

    from receipts.eval.run_eval import MODEL, generate, load_model

    start = time.monotonic()
    try:
        tokenizer, model = load_model(MODEL, local_files_only=True)
        model = PeftModel.from_pretrained(model, adapter, token=False).eval()
        out = {}
        for name, messages in batches:
            texts, info = generate(tokenizer, model, messages, seed)
            out[name] = {"texts": texts, "generation": info}
        out["wall_seconds"] = time.monotonic() - start
        return out
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


@app.function(image=with_source(t5.image), gpu="B200", cpu=8, memory=98304, timeout=3000, volumes=t2.VOLUMES,
              retries=0)
def repeats_remote(adapter, messages, seeds):
    """Submission repeats in ONE job: base Gemma 4, then base + adapter, each at every seed, same data."""
    from peft import PeftModel

    from receipts.eval.run_eval import MODEL, generate, load_model

    start = time.monotonic()
    try:
        tokenizer, model = load_model(MODEL, local_files_only=True)
        out = {"base": {}, "ours": {}}
        for seed in seeds:
            t = time.monotonic()
            texts, info = generate(tokenizer, model, messages, seed)
            out["base"][seed] = {"texts": texts, "generation": info, "seconds": time.monotonic() - t}
        model = PeftModel.from_pretrained(model, adapter, token=False).eval()
        for seed in seeds:
            t = time.monotonic()
            texts, info = generate(tokenizer, model, messages, seed)
            out["ours"][seed] = {"texts": texts, "generation": info, "seconds": time.monotonic() - t}
        out["wall_seconds"] = time.monotonic() - start
        return out
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


@app.function(image=with_source(t2.hopper), volumes=t2.VOLUMES, timeout=1800, cpu=8, memory=32768, retries=0)
def prepare12_remote(build):
    """Token lengths of the T12 contra-train rows; with build=True also save the arm datasets."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    start = time.monotonic()
    try:
        if build:
            for arm in ARMS12:
                result = load_dataset("json", data_files={"train": f"/receipts-data/train-t12-{arm}.jsonl",
                                                          "test": "/receipts-data/dev-t3.jsonl"})
                result.save_to_disk(f"/receipts-data/dataset-t12-{arm}")
            t2.data.commit()
        tokenizer = AutoTokenizer.from_pretrained(t2.MODELS["gemma"], revision=REVISION, local_files_only=True)
        rows = [json.loads(x) for x in Path("/receipts-data/contra-train-t12.jsonl").read_text(encoding="utf-8").splitlines()]
        over = []
        for i, row in enumerate(rows):
            ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
            if len(ids["input_ids"] if hasattr(ids, "keys") else ids) > 4096:
                over.append(i)
        return {"ok": True, "rows": len(rows), "over_indices": over, "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


def t12(action, arm, step, timeout, seed):
    """T12 actions; rules fixed in receipts/train/T12-PREREGISTRATION.txt."""
    if action == "t12prepare":
        names = ["contra-train-t12.jsonl"] + ([f"train-t12-{a}.jsonl" for a in ARMS12] if step else [])
        with t2.data.batch_upload(force=True) as batch:
            for name in names:
                batch.put_file(DATA12 / name, name)
        ledger, call = reserve(action, timeout, price=1.0, task="T12", cap=CAP12)
        start = time.monotonic()
        try:
            result = prepare12_remote.with_options(timeout=timeout).remote(bool(step))
            call["status"] = "completed" if result["ok"] else "failed"
        finally:
            finish(ledger, call, start, price=1.0)
        ids = json.loads((DATA12 / "contra-train-ids.json").read_text(encoding="utf-8"))
        result["over_ids"] = [ids[i] for i in result.get("over_indices", [])]
        (DATA12 / ("preflight.json" if step else "lengths.json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "over_indices"}))
        return
    if arm not in ARMS12:
        raise ValueError("T12 arm must be c or d")
    rows = sum(1 for _ in (DATA12 / f"train-t12-{arm}.jsonl").open(encoding="utf-8"))
    if action == "t12train":
        if (OUT12 / "selected.json").exists():
            raise ValueError("No training after T12 selection")
        ledger, call = reserve(f"train-{arm}", timeout, task="T12", cap=CAP12)
        start = time.monotonic()
        try:
            result = train_remote.with_options(timeout=timeout).remote(f"receipts/train/configs/gemma4-t12-{arm}.yaml", 2 * rows)
            call["remote_wall_seconds"] = result.get("wall_seconds")
            call["status"] = "completed" if result["returncode"] == 0 and result["global_step"] == 2 * rows else "failed"
            directory = HERE / "runs" / f"t12-{arm}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "efficiency_logs")}))
        finally:
            finish(ledger, call, start)
        return
    if action == "t12dev":
        if step not in (rows, 2 * rows):
            raise ValueError(f"step must be an epoch boundary: {rows} or {2 * rows}")
        score(arm, step, ["dev", "devreal", "devcontra"], seed, timeout,
              adapter=f"/receipts-ckpt/gemma4-t12-{arm}/checkpoint-{step}", task="T12", out_dir=OUT12)
        return
    raise ValueError("Unknown T12 action")


@app.function(image=with_source(t2.hopper), volumes=t2.VOLUMES, timeout=1800, cpu=8, memory=32768, retries=0)
def prepare14_remote(build):
    """Token lengths of the T14 train4 rows; with build=True also save the arm-e dataset."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    start = time.monotonic()
    try:
        if build:
            result = load_dataset("json", data_files={"train": "/receipts-data/train-t14-e.jsonl",
                                                      "test": "/receipts-data/dev-t3.jsonl"})
            result.save_to_disk("/receipts-data/dataset-t14-e")
            t2.data.commit()
        tokenizer = AutoTokenizer.from_pretrained(t2.MODELS["gemma"], revision=REVISION, local_files_only=True)
        rows = [json.loads(x) for x in Path("/receipts-data/train4-t14.jsonl").read_text(encoding="utf-8").splitlines()]
        over = []
        for i, row in enumerate(rows):
            ids = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False)
            if len(ids["input_ids"] if hasattr(ids, "keys") else ids) > 4096:
                over.append(i)
        return {"ok": True, "rows": len(rows), "over_indices": over, "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


@app.function(image=with_source(t2.blackwell), gpu="B200", volumes=t2.VOLUMES, timeout=3 * 3600, cpu=8, memory=98304,
              retries=0)
def train14_remote(config, steps):
    """Two-epoch T14 run; T12's 3600 s limit was shorter than two epochs."""
    return t2.sft(config, 1, "B200", steps)


def t14(action, step, timeout, seed):
    """T14 actions; rules fixed in receipts/train/T14-PREREGISTRATION.txt."""
    if action == "t14prepare":
        names = ["train4-t14.jsonl"] + (["train-t14-e.jsonl"] if step else [])
        with t2.data.batch_upload(force=True) as batch:
            for name in names:
                batch.put_file(DATA14 / name, name)
        ledger, call = reserve(action, timeout, price=1.0, task="T14", cap=CAP14)
        start = time.monotonic()
        try:
            result = prepare14_remote.with_options(timeout=timeout).remote(bool(step))
            call["status"] = "completed" if result["ok"] else "failed"
        finally:
            finish(ledger, call, start, price=1.0)
        ids = json.loads((DATA14 / "train4-ids.json").read_text(encoding="utf-8"))
        result["over_ids"] = [ids[i] for i in result.get("over_indices", [])]
        (DATA14 / ("preflight.json" if step else "lengths.json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "over_indices"}))
        return
    rows = sum(1 for _ in (DATA14 / "train-t14-e.jsonl").open(encoding="utf-8"))
    if action == "t14train":
        if (OUT14 / "selected.json").exists():
            raise ValueError("No training after T14 selection")
        ledger, call = reserve("train-e", timeout, task="T14", cap=CAP14)
        start = time.monotonic()
        try:
            result = train14_remote.with_options(timeout=timeout).remote("receipts/train/configs/gemma4-t14-e.yaml", 2 * rows)
            call["remote_wall_seconds"] = result.get("wall_seconds")
            call["status"] = "completed" if result["returncode"] == 0 and result["global_step"] == 2 * rows else "failed"
            directory = HERE / "runs" / "t14-e"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "efficiency_logs")}))
        finally:
            finish(ledger, call, start)
        return
    if action == "t14dev":
        if step not in (rows, 2 * rows):
            raise ValueError(f"step must be an epoch boundary: {rows} or {2 * rows}")
        score("e", step, list(DEV14), seed, timeout, adapter=f"/receipts-ckpt/gemma4-t14-e/checkpoint-{step}",
              task="T14", out_dir=OUT14)
        return
    if action == "t14incumbent":
        # T12 c-4483 on the new dev4 split (selection input); its other four dev scores already exist.
        score("c", 4483, ["dev4"], seed, timeout, adapter="/receipts-ckpt/gemma4-t12-c/checkpoint-4483",
              task="T14", out_dir=OUT14)
        return
    if action == "t14select":
        select14()
        return
    if action == "t14test3":
        test3(seed, timeout)
        return
    if action == "t14repeats":
        selected = json.loads((OUT14 / "selected.json").read_text(encoding="utf-8"))
        repeats(selected["adapter"], "test3", OUT14 / "repeats", "repeats-t14-test3", timeout, task="T14", cap=CAP14)
        return
    raise ValueError("Unknown T14 action")


def dev_scores(path):
    return json.loads(path.read_text(encoding="utf-8"))["full"]["macro_f1"]


def select14():
    """The T14 selection rule: highest mean macro-F1 over DEV14; ties go to the incumbent."""
    incumbent = {"dev": OUT12 / "dev/c-4483", "devreal": OUT12 / "devreal/c-4483", "devcontra": OUT12 / "devcontra/c-4483",
                 "dev4": OUT14 / "dev4/c-4483", "contra": OUT12 / "second-look/contra/c-4483"}
    candidates = {"t12-c-4483": ("/receipts-ckpt/gemma4-t12-c/checkpoint-4483", incumbent)}
    for path in sorted((OUT14 / "dev").glob("e-*")):
        step = path.name.split("-")[1]
        candidates[f"t14-e-{step}"] = (f"/receipts-ckpt/gemma4-t14-e/checkpoint-{step}",
                                       {s: OUT14 / s / f"e-{step}" for s in DEV14})
    table = {}
    for name, (_, dirs) in candidates.items():
        scores = {s: dev_scores(dirs[s] / "metrics.json") for s in DEV14}
        table[name] = scores | {"mean": sum(scores.values()) / len(DEV14)}
    best = max(table, key=lambda n: (table[n]["mean"], n == "t12-c-4483"))
    out = {"rule": "max mean macro-F1 over dev, devreal, devcontra, dev4, contra (T14-PREREGISTRATION.txt); ties to incumbent",
           "selected": best, "adapter": candidates[best][0], "candidates": table}
    (OUT14 / "selected.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


def test3(seed, timeout):
    """Sealed test3, scored ONCE (T14-PREREGISTRATION.txt): base + selected in one job, then T12 if it was not selected."""
    from receipts.eval.dataset import load_rows, write_rows
    from receipts.eval.run_eval import prompt, score_texts

    selected = json.loads((OUT14 / "selected.json").read_text(encoding="utf-8"))
    if (OUT14 / "test3").exists():
        raise ValueError("test3 has already been scored once")
    rows = load_rows(ROOT / SPLITS["test3"])
    messages = [prompt(r) for r in rows]
    chosen, t12 = selected["adapter"], "/receipts-ckpt/gemma4-t12-c/checkpoint-4483"
    ledger, call = reserve("test3-base+selected", timeout, task="T14", cap=CAP14)
    start = time.monotonic()
    try:
        both = repeats_remote.with_options(timeout=timeout).remote(chosen, messages, [seed])
        call["status"] = "failed" if "error" in both else "completed"
    finally:
        finish(ledger, call, start)
    if "error" in both:
        raise SystemExit(f"remote error: {both['error']}")
    pick = lambda side: both[side][seed] if seed in both[side] else both[side][str(seed)]  # noqa: E731
    sides = {"base": (pick("base"), None), "selected": (pick("ours"), chosen)}
    if chosen != t12:
        ledger, call = reserve("test3-t12", timeout, task="T14", cap=CAP14)
        start = time.monotonic()
        try:
            old = generate_remote.with_options(timeout=timeout).remote(t12, [("test3", messages)], seed)
            call["status"] = "failed" if "error" in old else "completed"
        finally:
            finish(ledger, call, start)
        if "error" in old:
            raise SystemExit(f"remote error: {old['error']}")
        sides["t12"] = (old["test3"], t12)
    for side, (got, adapter) in sides.items():
        metrics, predictions = score_texts(rows, got["texts"])
        metrics.update(seed=seed, adapter=adapter, generation=got["generation"])
        directory = OUT14 / "test3" / side
        directory.mkdir(parents=True, exist_ok=True)
        write_rows(directory / "predictions.jsonl", predictions)
        write_rows(directory / "texts.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows, got["texts"], strict=True)])
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        full = metrics["full"]
        print(side, "macro", round(full["macro_f1"], 4), {k: round(v["f1"], 3) for k, v in full["labels"].items()},
              "invalid", metrics["invalid_rate"])


def repeats(adapter, split, out_dir, name, timeout, task="T11", cap=CAP):
    """Base vs adapter at seeds 42/43/44 in one job on the same data; writes per-run metrics and summary.json."""
    from receipts.eval.dataset import load_rows, write_rows
    from receipts.eval.run_eval import prompt, score_texts

    seeds = [42, 43, 44]
    rows = load_rows(ROOT / SPLITS[split])
    ledger, call = reserve(name, timeout, task=task, cap=cap)
    start = time.monotonic()
    try:
        result = repeats_remote.with_options(timeout=timeout).remote(adapter, [prompt(r) for r in rows], seeds)
        call["remote_wall_seconds"] = result["wall_seconds"]
        call["status"] = "failed" if "error" in result else "completed"
    finally:
        finish(ledger, call, start)
    if "error" in result:
        raise SystemExit(f"remote error: {result['error']}")
    summary = {"adapter": adapter, "data": SPLITS[split], "seeds": seeds, "base": {}, "ours": {}}
    for side in ("base", "ours"):
        for seed in seeds:
            got = result[side][seed] if seed in result[side] else result[side][str(seed)]
            metrics, predictions = score_texts(rows, got["texts"])
            metrics.update(seed=seed, adapter=None if side == "base" else adapter, generation=got["generation"],
                           seconds=got["seconds"])
            directory = out_dir / f"{side}-s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            write_rows(directory / "predictions.jsonl", predictions)
            (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            summary[side][seed] = {"macro_f1": metrics["full"]["macro_f1"], "invalid_rate": metrics["invalid_rate"],
                                   "seconds": got["seconds"]}
            print(side, seed, round(metrics["full"]["macro_f1"], 4), "invalid", metrics["invalid_rate"],
                  "sec", round(got["seconds"]))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def hubcheck(config, name, timeout):
    ledger, call = reserve(name, timeout)
    start = time.monotonic()
    try:
        result = hubcheck_remote.with_options(timeout=timeout, secrets=t2.secret_for_model("gemma")).remote(config)
        call["status"] = "completed" if result["returncode"] == 0 else "failed"
    finally:
        finish(ledger, call, start)
    print(json.dumps(result, indent=1))


def reserve(action, timeout, price=PRICE, task="T11", cap=CAP):
    limit = 3 * 3600 if task == "T14" else 3600
    if not 1 <= timeout <= limit:
        raise ValueError(f"{task} timeout outside 1..{limit} s")
    ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    ledger[f"cap_{task.lower()}_usd"] = cap
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in ledger["calls"] if c.get("task") == task)
    reserved = timeout * price / 3600
    if spent + reserved > cap:
        raise ValueError(f"{task} reservation exceeds cap: {spent:.3f} + {reserved:.3f}")
    call = {"task": task, "run": action, "price_usd_per_hour": price, "timeout_seconds": timeout,
            "reserved_usd": reserved, "status": "running", "started_at_unix": time.time()}
    ledger["calls"].append(call)
    t2.save_spend(ledger)
    return ledger, call


def finish(ledger, call, start, price=PRICE):
    call["elapsed_wall_seconds"] = time.monotonic() - start
    call["estimated_usd"] = price * call["elapsed_wall_seconds"] / 3600
    if call["status"] == "running":
        call["status"] = "failed_or_interrupted"
    # Re-read so a parallel T11 run's entries survive; replace this call by its start time.
    current = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    current["calls"] = [c for c in current["calls"] if c.get("started_at_unix") != call["started_at_unix"]] + [call]
    t2.save_spend(current)


def score(arm, step, splits, seed, timeout, adapter=None, task="T11", out_dir=OUT):
    from receipts.eval.dataset import load_rows, write_rows
    from receipts.eval.run_eval import prompt, score_texts

    rows = {s: load_rows(ROOT / SPLITS[s]) for s in splits}
    adapter = adapter or f"/receipts-ckpt/gemma4-t11-{arm}/checkpoint-{step}"
    ledger, call = reserve(f"score-{arm}-{step}-{'+'.join(splits)}", timeout, task=task, cap={"T12": CAP12, "T14": CAP14}.get(task, CAP))
    start = time.monotonic()
    try:
        result = generate_remote.with_options(timeout=timeout).remote(
            adapter, [(s, [prompt(r) for r in rows[s]]) for s in splits], seed
        )
        call["remote_wall_seconds"] = result["wall_seconds"]
        call["status"] = "failed" if "error" in result else "completed"
    finally:
        finish(ledger, call, start)
    if "error" in result:
        raise SystemExit(f"T11 remote error: {result['error']}")
    out = {}
    for s in splits:
        texts = result[s]["texts"]
        metrics, predictions = score_texts(rows[s], texts)
        metrics.update(seed=seed, adapter=adapter, generation=result[s]["generation"])
        directory = out_dir / s / f"{arm}-{step}"
        directory.mkdir(parents=True, exist_ok=True)
        write_rows(directory / "predictions.jsonl", predictions)
        write_rows(directory / "texts.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows[s], texts, strict=True)])
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        out[s] = metrics
        full = metrics["full"]
        print(s, arm, step, "macro", round(full["macro_f1"], 4),
              {k: round(v["f1"], 3) for k, v in full["labels"].items()}, "invalid", metrics["invalid_rate"])
    return out


@app.local_entrypoint()
def main(action: str = "prepare", arm: str = "a", step: int = 0, timeout: int = 1800, seed: int = 42):
    if action == "prepare":
        with t2.data.batch_upload(force=True) as batch:
            for name in NAMES:
                batch.put_file(DATA / name, name)
        ledger, call = reserve(action, timeout, price=1.0)
        start = time.monotonic()
        try:
            result = prepare_remote.with_options(timeout=timeout).remote()
            call["status"] = "completed" if result["ok"] else "failed"
        finally:
            finish(ledger, call, start, price=1.0)
        (DATA / "preflight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
        if not result["ok"] or any(v["over_4096"] for v in result["lengths"].values()):
            raise SystemExit("T11 preparation failed or overlength rows found")
        return
    if action == "t3ref":
        # Reference only, not a selection candidate: the shipped T3 adapter on the real dev split.
        score("t3", 4142, ["devreal"], seed, timeout, adapter="/receipts-ckpt/gemma4-t3-c/checkpoint-4142")
        return
    if action.startswith("t12"):
        t12(action, arm, step, timeout, seed)
        return
    if action.startswith("t14"):
        t14(action, step, timeout, seed)
        return
    if action == "t11devcontra":
        # T12 candidate "T11 b-3415" on the new devcontra split (selection input, not a test set).
        score("b", 3415, ["devcontra"], seed, timeout, adapter="/receipts-ckpt/gemma4-t11-b/checkpoint-3415",
              task="T12", out_dir=OUT12)
        return
    if action == "test2":
        # Sealed realworld_test2, scored ONCE after selection (T12-PREREGISTRATION.txt): base + selected, then T11.
        from receipts.eval.dataset import load_rows, write_rows
        from receipts.eval.run_eval import prompt, score_texts

        selected = json.loads((OUT12 / "selected.json").read_text(encoding="utf-8"))
        if (OUT12 / "test2").exists():
            raise ValueError("test2 has already been scored once")
        rows = load_rows(ROOT / SPLITS["test2"])
        messages = [prompt(r) for r in rows]
        chosen, t11 = selected["adapter"], "/receipts-ckpt/gemma4-t11-b/checkpoint-3415"
        ledger, call = reserve("test2-base+selected", timeout, task="T12", cap=CAP12)
        start = time.monotonic()
        try:
            both = repeats_remote.with_options(timeout=timeout).remote(chosen, messages, [seed])
            call["status"] = "failed" if "error" in both else "completed"
        finally:
            finish(ledger, call, start)
        if "error" in both:
            raise SystemExit(f"remote error: {both['error']}")
        ledger, call = reserve("test2-t11", timeout, task="T12", cap=CAP12)
        start = time.monotonic()
        try:
            old = generate_remote.with_options(timeout=timeout).remote(t11, [("test2", messages)], seed)
            call["status"] = "failed" if "error" in old else "completed"
        finally:
            finish(ledger, call, start)
        if "error" in old:
            raise SystemExit(f"remote error: {old['error']}")
        pick = lambda side: both[side][seed] if seed in both[side] else both[side][str(seed)]  # noqa: E731
        sides = {"base": (pick("base"), None), "selected": (pick("ours"), chosen), "t11": (old["test2"], t11)}
        for side, (got, adapter) in sides.items():
            metrics, predictions = score_texts(rows, got["texts"])
            metrics.update(seed=seed, adapter=adapter, generation=got["generation"])
            directory = OUT12 / "test2" / side
            directory.mkdir(parents=True, exist_ok=True)
            write_rows(directory / "predictions.jsonl", predictions)
            write_rows(directory / "texts.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows, got["texts"], strict=True)])
            (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            full = metrics["full"]
            print(side, "macro", round(full["macro_f1"], 4), {k: round(v["f1"], 3) for k, v in full["labels"].items()},
                  "invalid", metrics["invalid_rate"])
        return
    if action == "repeats12":
        # Submission repeats for T12 on the sealed test2 set (after its one-time scoring), seeds 42/43/44.
        selected = json.loads((OUT12 / "selected.json").read_text(encoding="utf-8"))
        repeats(selected["adapter"], "test2", OUT12 / "repeats", "repeats-t12-test2", timeout, task="T12", cap=CAP12)
        return
    if action == "hubcheck12":
        hubcheck("receipts/train/configs/gemma4-t12-c-hub.yaml", "hubcheck12", timeout)
        return
    if action == "secondlook":
        # Second look (labelled as such): the selected T12 model on the test and stress sets T11 was reported on.
        selected = json.loads((OUT12 / "selected.json").read_text(encoding="utf-8"))
        score("c", 4483, ["real", "contra"], seed, timeout, adapter=selected["adapter"], task="T12",
              out_dir=OUT12 / "second-look")
        return
    if action == "t13dev":
        # T13 GRPO candidates (from T12 c-4483), selected by the same rule on the same dev splits.
        if step not in (108, 216):
            raise ValueError("T13 step must be 108 or 216")
        score("t13", step, ["dev", "devreal", "devcontra"], seed, timeout,
              adapter=f"/receipts-ckpt/gemma4-t13-full/checkpoint-{step}", task="T12", out_dir=OUT12)
        return
    if arm not in ARMS:
        raise ValueError("arm must be a or b")
    if action == "train":
        if (OUT / "selected.json").exists():
            raise ValueError("No training after T11 selection")
        steps = 2 * ARMS[arm]
        ledger, call = reserve(f"train-{arm}", timeout)
        start = time.monotonic()
        try:
            result = train_remote.with_options(timeout=timeout).remote(f"receipts/train/configs/gemma4-t11-{arm}.yaml", steps)
            call["remote_wall_seconds"] = result.get("wall_seconds")
            call["status"] = "completed" if result["returncode"] == 0 and result["global_step"] == steps else "failed"
            directory = HERE / "runs" / f"t11-{arm}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "efficiency_logs")}))
        finally:
            finish(ledger, call, start)
        return
    if action == "repeats":
        # Submission repeats (reporting only, after selection): base vs the selected checkpoint on the frozen
        # real-PR set, seeds 42/43/44, both sides in the same job with the same data.
        selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
        if (selected["arm"], selected["step"]) != (arm, step):
            raise ValueError("Repeats only for the selected checkpoint")
        repeats(f"/receipts-ckpt/gemma4-t11-{arm}/checkpoint-{step}", "real", OUT / "repeats",
                f"repeats-{arm}-{step}-real", timeout)
        return
    if action == "contra":
        # Extra stress set (reporting only, after selection): fresh real agent PRs whose CI failed while the PR
        # claims checks pass. Base and the selected checkpoint in one job, seed 42, scored once.
        from receipts.eval.dataset import load_rows, write_rows
        from receipts.eval.run_eval import prompt, score_texts

        selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
        if (selected["arm"], selected["step"]) != (arm, step):
            raise ValueError("Only the selected checkpoint")
        if (OUT / "contra").exists():
            raise ValueError("The contradiction stress set has already been scored once")
        rows = load_rows(ROOT / SPLITS["contra"])
        adapter = f"/receipts-ckpt/gemma4-t11-{arm}/checkpoint-{step}"
        ledger, call = reserve(f"contra-{arm}-{step}", timeout)
        start = time.monotonic()
        try:
            result = repeats_remote.with_options(timeout=timeout).remote(adapter, [prompt(r) for r in rows], [seed])
            call["remote_wall_seconds"] = result["wall_seconds"]
            call["status"] = "failed" if "error" in result else "completed"
        finally:
            finish(ledger, call, start)
        if "error" in result:
            raise SystemExit(f"T11 remote error: {result['error']}")
        for side in ("base", "ours"):
            got = result[side][seed] if seed in result[side] else result[side][str(seed)]
            metrics, predictions = score_texts(rows, got["texts"])
            metrics.update(seed=seed, adapter=None if side == "base" else adapter, generation=got["generation"])
            directory = OUT / "contra" / side
            directory.mkdir(parents=True, exist_ok=True)
            write_rows(directory / "predictions.jsonl", predictions)
            write_rows(directory / "texts.jsonl", [{"id": r["id"], "text": t} for r, t in zip(rows, got["texts"], strict=True)])
            (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            full = metrics["full"]
            print(side, "macro", round(full["macro_f1"], 4), {k: round(v["f1"], 3) for k, v in full["labels"].items()},
                  "invalid", metrics["invalid_rate"])
        return
    if action == "hubcheck":
        hubcheck("receipts/train/configs/gemma4-t11-b-hub.yaml", "hubcheck", timeout)
        return
    if action == "dev":
        if step not in (ARMS[arm], 2 * ARMS[arm]):
            raise ValueError("step must be an epoch boundary")
        score(arm, step, ["dev", "devreal"], seed, timeout)
        return
    if action == "real":
        selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
        if (selected["arm"], selected["step"]) != (arm, step):
            raise ValueError("Only the dev-selected checkpoint is scored on the frozen real-PR test set")
        if (OUT / "real").exists():
            raise ValueError("The frozen real-PR test set has already been scored once")
        score(arm, step, ["real"], seed, timeout)
        return
    if action == "synth":
        # Reporting only, after the model choice: the selected checkpoint once on the synthetic holdouts.
        selected = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
        if (selected["arm"], selected["step"]) != (arm, step) or (OUT / "eval").exists():
            raise ValueError("Only the selected checkpoint, and only once")
        score(arm, step, ["eval", "cache"], seed, timeout)
        return
    raise ValueError("Unknown T11 action")
