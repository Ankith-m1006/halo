"""T13 launcher: Halo offline GRPO on real agent PRs with an exact + White Circle reward, from a chosen adapter.

Actions (each writes under receipts/t13/runs/<run>/): select, sample, wcscore, train, dev.
Modal spend goes to task "T13" in receipts/train/spend.json (cap $20; runs named smoke* $3);
White Circle checks to its "t13_whitecircle" key (cap 1500; smoke* runs 60).
"""

# ruff: noqa: T201, PLC0415
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

from receipts.eval import modal_t5 as t5
from receipts.train import modal_app as t2

ROOT = t2.ROOT
HERE = ROOT / "receipts/t13"
RUNS = HERE / "runs"
OUT = ROOT / "receipts/eval/results-t13"
# The T12 selection splits (receipts/train/modal_t11.py SPLITS), scored the same way.
SPLITS = {
    "dev": "receipts/eval/data/dev.jsonl",
    "devreal": "receipts/realworld_train/dev-real.jsonl",
    "devcontra": "receipts/train/data-t12/devcontra-t12.jsonl",
}
PRICE = 6.25
CAP = 20.0
SMOKE_CAP = 3.0
SMOKE_WC = 60
BATCH_COMPLETIONS = 4  # per_device_train_batch_size 1 x gradient_accumulation_steps 4 in t13.yaml
IGNORE = ["**/spend.json", "**/runs/**", "**/*.jsonl", "**/__pycache__/**", "**/*.log", "**/.env"]
COMMON = ("receipts/train/modal_app.py", "receipts/grpo/__init__.py", "receipts/grpo/reward.py")
TRAIN_ONLY = (
    "receipts/grpo/offline_driver.py",
    "scripts/training/grpo/offline.py",
    "receipts/train/prepare.py",
    "receipts/train/prepare_t3.py",
    *(f"receipts/eval/{p.name}" for p in (ROOT / "receipts/eval").glob("*.py") if modal.is_local()),
)
app = modal.App("receipts-t13", include_source=False)
data = modal.Volume.from_name("receipts-t13-data", create_if_missing=True)
VOLUMES = {"/hf-cache": t2.cache, "/receipts-ckpt": t2.checkpoints, "/receipts-data": data}


def stage(image, files):
    if not modal.is_local():
        return image
    for rel in files:
        image = image.add_local_file(ROOT / rel, f"/receipts-repo/{rel}")
    return image.add_local_dir(HERE, "/receipts-repo/receipts/t13", ignore=IGNORE)


gen_image = stage(t5.image, COMMON)
train_image = stage(t2.blackwell, COMMON + TRAIN_ONLY)


def run_dir(run):
    if not run or not run.replace("-", "").isalnum():
        raise ValueError("run must be alphanumeric with dashes")
    return RUNS / run


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def reserve(run, action, timeout):
    if not 1 <= timeout <= 3600:
        raise ValueError("T13 timeout outside 1..3600 s")
    ledger = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    ledger["cap_t13_usd"] = CAP
    ledger["cap_t13_smoke_usd"] = SMOKE_CAP
    calls = [c for c in ledger["calls"] if c.get("task") == "T13"]
    spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in calls)
    smoke = sum(c.get("estimated_usd", c["reserved_usd"]) for c in calls if c["run"].startswith("smoke"))
    reserved = timeout * PRICE / 3600
    if spent + reserved > CAP or (run.startswith("smoke") and smoke + reserved > SMOKE_CAP):
        raise ValueError(f"T13 reservation exceeds cap: {spent:.3f} (smoke {smoke:.3f}) + {reserved:.3f}")
    call = {
        "task": "T13",
        "run": f"{run}-{action}",
        "price_usd_per_hour": PRICE,
        "timeout_seconds": timeout,
        "reserved_usd": reserved,
        "status": "running",
        "started_at_unix": time.time(),
    }
    ledger["calls"].append(call)
    t2.save_spend(ledger)
    return call


def finish(call, start):
    call["elapsed_wall_seconds"] = time.monotonic() - start
    call["estimated_usd"] = PRICE * call["elapsed_wall_seconds"] / 3600
    if call["status"] == "running":
        call["status"] = "failed_or_interrupted"
    # Re-read so parallel runs' entries survive; replace this call by its start time.
    current = json.loads(t2.SPEND_PATH.read_text(encoding="utf-8"))
    current["calls"] = [c for c in current["calls"] if c.get("started_at_unix") != call["started_at_unix"]] + [call]
    t2.save_spend(current)


def run_stage(command, log_path):
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
        )
        for line in process.stdout:
            safe = t2.redact(line)
            log.write(safe)
            print(safe, end="", flush=True)
        rc = process.wait()
    return {
        "returncode": rc,
        "seconds": time.monotonic() - start,
        "tail": log_path.read_text(encoding="utf-8")[-6000:],
    }


@app.function(image=gen_image, gpu="B200", volumes=VOLUMES, timeout=3600, cpu=8, memory=98304, retries=0)
def sample_remote(run, adapter, k, temperature, top_p, top_k, batch, seed):
    from receipts.t13.sample import sample

    start = time.monotonic()
    os.environ["HF_HUB_OFFLINE"] = "1"
    rows = read_rows(f"/receipts-data/{run}-prompts.jsonl")
    out = Path(f"/receipts-data/{run}-sampled.jsonl")
    try:
        stats = sample(
            rows,
            adapter,
            out,
            data.commit,
            k=k,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            batch=batch,
            seed=seed,
        )
        return {"ok": True, **stats, "groups": read_rows(out), "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {str(exc)[:300]}",
            "wall_seconds": time.monotonic() - start,
        }


@app.function(image=train_image, gpu="B200", volumes=VOLUMES, timeout=3600, cpu=8, memory=98304, retries=0)
def train_remote(run, adapter, steps, save_steps, warmup):
    import yaml

    start = time.monotonic()
    os.chdir("/receipts-repo")
    os.environ["HF_HUB_OFFLINE"] = "1"
    output = Path(f"/receipts-ckpt/gemma4-t13-{run}")
    if output.exists():
        raise ValueError("T13 output already exists; refuse overwrite")
    if not (Path(adapter) / "adapter_model.safetensors").is_file():
        raise ValueError(f"No adapter at {adapter}")
    for directory in ("/hf-cache", "/receipts-data", "/receipts-ckpt"):
        print(f"{directory}: {shutil.disk_usage(directory).free / 2**30:.1f} GiB free")
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], text=True
        )
    )
    # Halo refuses CLI overrides of the union-typed dataset field, so the run config is written out.
    config = yaml.safe_load(Path("receipts/t13/t13.yaml").read_text(encoding="utf-8"))
    config.update(
        initial_adapter=adapter,
        dataset=f"/receipts-data/{run}-groups.jsonl",
        output_dir=str(output),
        max_steps=steps,
        save_steps=save_steps,
        warmup_steps=warmup,
    )
    config_path = Path("/tmp/t13.yaml")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    result = run_stage(["python", "-m", "receipts.grpo.offline_driver", str(config_path)], Path("/tmp/t13-train.log"))
    paths = sorted(output.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
    state = json.loads(paths[-1].read_text()) if paths else {}
    result.update(
        global_step=state.get("global_step"),
        log_history=state.get("log_history", []),
        adapter_directories=[str(p.parent) for p in paths if (p.parent / "adapter_model.safetensors").is_file()],
        config=config,
        wall_seconds=time.monotonic() - start,
    )
    result["ok"] = result["returncode"] == 0 and result["global_step"] == steps
    t2.checkpoints.commit()
    return result


@app.function(image=gen_image, gpu="B200", volumes=VOLUMES, timeout=2400, cpu=8, memory=98304, retries=0)
def dev_remote(adapter, batches, seed):
    from peft import PeftModel

    from receipts.eval.run_eval import MODEL, generate, load_model

    start = time.monotonic()
    try:
        tokenizer, model = load_model(MODEL, local_files_only=True)
        model = PeftModel.from_pretrained(model, adapter, token=False).eval()
        out = {
            name: dict(zip(("texts", "generation"), generate(tokenizer, model, messages, seed), strict=True))
            for name, messages in batches
        }
        return {**out, "wall_seconds": time.monotonic() - start}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:300]}", "wall_seconds": time.monotonic() - start}


def remote_call(run, action, timeout, fn, *args):
    call = reserve(run, action, timeout)
    start = time.monotonic()
    try:
        result = fn.with_options(timeout=timeout).remote(*args)
        call["remote_wall_seconds"] = result.get("wall_seconds")
        call["status"] = "completed" if result.get("ok", "error" not in result) else "failed"
    finally:
        finish(call, start)
    return result


def check_init(directory, init_adapter):
    """The initial adapter is fixed by sample and must be the one train starts from."""
    path = directory / "run.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not init_adapter.startswith("/receipts-ckpt/"):
        raise ValueError("init_adapter must be a path on the receipts-ckpt volume")
    if meta.get("init_adapter", init_adapter) != init_adapter:
        raise ValueError(f"Run was sampled from {meta['init_adapter']}; use a new run name for another adapter")
    path.write_text(json.dumps({**meta, "init_adapter": init_adapter}, indent=2), encoding="utf-8")


def action_select(directory, contra_repeats, others, contra_prs):
    from receipts.t13.prompts import select

    rows = select(contra_repeats=contra_repeats, others=others, contra_prs=contra_prs or None)
    encoded = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if t2.TOKEN_PATTERN.search(encoded):
        raise ValueError("Credential-like content detected; no value disclosed")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "prompts.jsonl").write_text(encoded, encoding="utf-8")
    info = {
        "prompts": len(rows),
        "distinct_prs": len({r["id"] for r in rows}),
        "contra_groups": sum(r["contra"] for r in rows),
        "contra_repeats": contra_repeats,
    }
    (directory / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info))


def action_sample(run, directory, init_adapter, timeout, k, temperature, top_p, top_k, batch, seed):
    check_init(directory, init_adapter)
    with data.batch_upload(force=True) as upload:
        upload.put_file(directory / "prompts.jsonl", f"{run}-prompts.jsonl")
    result = remote_call(
        run, "sample", timeout, sample_remote, run, init_adapter, k, temperature, top_p, top_k, batch, seed
    )
    if not result["ok"]:
        raise SystemExit(f"T13 sample failed: {result['error']} (rerun resumes from the volume)")
    groups = result.pop("groups")
    write_rows(directory / "sampled.jsonl", groups)
    info = {
        **result,
        "groups_total": len(groups),
        "k": k,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "init_adapter": init_adapter,
    }
    (directory / "sample.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps({key: v for key, v in info.items() if key != "too_long"}), "too_long", len(info["too_long"]))


def action_wcscore(run, directory, wc_max):
    import asyncio

    from receipts.t13 import wcscore
    from receipts.whitecircle import run_t6

    info = json.loads((run_t6.HERE / "policy-ids.json").read_text(encoding="utf-8"))
    if info["policy_sha256"] != run_t6.policy_hash():
        raise ValueError("Frozen White Circle policy file changed")
    ids = info["groups"]["checker_quality"]
    groups = read_rows(directory / "sampled.jsonl")
    verdict_path = directory / "wc-verdicts.jsonl"
    verdicts = {r["id"]: r for r in read_rows(verdict_path)} if verdict_path.exists() else {}
    verdicts = {key: r for key, r in verdicts.items() if "flags" in r}
    pending = wcscore.pending_checks(groups, verdicts)
    ledger = wcscore.SpendLedger(limit=wcscore.WC_CAP)
    before = ledger.data["completion_checks"]
    if run.startswith("smoke"):
        wc_max = min(wc_max, SMOKE_WC)
    ledger.limit = before + wc_max
    exhausted = False
    if pending and wc_max > 0:
        exhausted = asyncio.run(wcscore.check_all(pending, ids, ledger, verdict_path, f"t13-{run}"))
    verdicts = {r["id"]: r for r in read_rows(verdict_path)} if verdict_path.exists() else {}
    combined = wcscore.combine(groups, verdicts, ids)
    write_rows(directory / "groups.jsonl", combined)
    summary = wcscore.summarize(groups, combined, ledger.data["completion_checks"] - before)
    summary.update(
        pending_before=len(pending),
        budget_exhausted=exhausted,
        failed_checks=sum("flags" not in r for r in verdicts.values()),
        t13_wc_checks_total=ledger.data["completion_checks"],
    )
    (directory / "wc-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def action_train(run, directory, init_adapter, timeout, steps):
    check_init(directory, init_adapter)
    groups = read_rows(directory / "groups.jsonl")
    retained = sum(len(g["rewards"]) for g in groups if len(set(g["rewards"])) > 1)
    if not retained:
        raise ValueError("No group has reward variation")
    steps = steps or math.ceil(retained / BATCH_COMPLETIONS)  # default: one epoch over retained completions
    steps += steps % 2
    save_steps = steps if steps < 20 else steps // 2
    warmup = max(1, round(0.05 * steps))
    encoded = (directory / "groups.jsonl").read_text(encoding="utf-8")
    if t2.TOKEN_PATTERN.search(encoded):
        raise ValueError("Credential-like content detected; no value disclosed")
    with data.batch_upload(force=True) as upload:
        upload.put_file(directory / "groups.jsonl", f"{run}-groups.jsonl")
    print(json.dumps({"retained_completions": retained, "steps": steps, "save_steps": save_steps, "warmup": warmup}))
    result = remote_call(run, "train", timeout, train_remote, run, init_adapter, steps, save_steps, warmup)
    (directory / "train-metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "tail", "config")}, indent=1))
    if not result["ok"]:
        raise SystemExit("T13 training failed; see train-metrics.json tail")


def action_dev(run, directory, adapter, name, timeout, seed):
    from receipts.eval.dataset import load_rows
    from receipts.eval.dataset import write_rows as write_eval_rows
    from receipts.eval.run_eval import prompt, score_texts

    if not adapter:
        trained = json.loads((directory / "train-metrics.json").read_text(encoding="utf-8"))
        adapter = trained["adapter_directories"][-1] if trained["ok"] else None
    if not adapter:
        raise ValueError("Pass --adapter or train first")
    name = name or f"{run}-{adapter.rstrip('/').split('-')[-1]}"
    rows = {s: load_rows(ROOT / path) for s, path in SPLITS.items()}
    result = remote_call(
        run, f"dev-{name}", timeout, dev_remote, adapter, [(s, [prompt(r) for r in rows[s]]) for s in SPLITS], seed
    )
    if "error" in result:
        raise SystemExit(f"T13 dev error: {result['error']}")
    summary = {"adapter": adapter, "seed": seed}
    for s in SPLITS:
        metrics, predictions = score_texts(rows[s], result[s]["texts"])
        metrics.update(seed=seed, adapter=adapter, generation=result[s]["generation"])
        target = OUT / s / name
        target.mkdir(parents=True, exist_ok=True)
        write_eval_rows(target / "predictions.jsonl", predictions)
        write_eval_rows(
            target / "texts.jsonl",
            [{"id": r["id"], "text": t} for r, t in zip(rows[s], result[s]["texts"], strict=True)],
        )
        (target / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        full = metrics["full"]
        summary[s] = {
            "macro_f1": full["macro_f1"],
            "f1": {k: v["f1"] for k, v in full["labels"].items()},
            "invalid_rate": metrics["invalid_rate"],
        }
    summary["mean_macro_f1"] = sum(summary[s]["macro_f1"] for s in SPLITS) / len(SPLITS)
    (directory / f"dev-{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


@app.local_entrypoint()
def main(
    action: str,
    run: str,
    init_adapter: str = "",
    timeout: int = 1800,
    contra_repeats: int = 4,
    others: int = 280,
    contra_prs: int = 0,
    k: int = 4,
    temperature: float = 1.5,
    top_p: float = 0.99,
    top_k: int = 0,
    batch: int = 32,
    seed: int = 42,
    wc_max: int = 1500,
    steps: int = 0,
    adapter: str = "",
    name: str = "",
):
    directory = run_dir(run)
    if action == "select":
        action_select(directory, contra_repeats, others, contra_prs)
    elif action == "sample":
        action_sample(run, directory, init_adapter, timeout, k, temperature, top_p, top_k, batch, seed)
    elif action == "wcscore":
        action_wcscore(run, directory, wc_max)
    elif action == "train":
        action_train(run, directory, init_adapter, timeout, steps)
    elif action == "dev":
        action_dev(run, directory, adapter, name, timeout, seed)
    else:
        raise ValueError("action must be select, sample, wcscore, train or dev")
