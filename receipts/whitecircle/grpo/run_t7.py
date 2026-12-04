"""One controlled T7 offline arm using T4's train driver and greedy evaluator."""
# ruff: noqa: T201

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal
import yaml

from receipts.grpo import curves
from receipts.grpo import modal_eval as t4eval
from receipts.grpo import modal_grpo as t4train
from receipts.grpo.prepare import REVISION
from receipts.whitecircle.grpo.groups import OUTPUT, build
from receipts.whitecircle.grpo.ledger import ModalLedger

t2 = t4train.t2
t3 = t4eval.t3
eval2 = t4eval.t2
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SELECTION = RESULTS / "selected.json"
MODEL_PATH = "/receipts-ckpt/gemma4-t7-wcgrpo"
ADAPTERS = {"wc-mid": f"{MODEL_PATH}/checkpoint-60", "wc-end": f"{MODEL_PATH}/checkpoint-120"}
app = modal.App("receipts-t7-wcgrpo", include_source=False)
cache = modal.Volume.from_name("receipts-t7-hf-cache", create_if_missing=True)
data = modal.Volume.from_name("receipts-t7-data", create_if_missing=True)
ckpt = modal.Volume.from_name("receipts-ckpt", create_if_missing=False)
train_mounts = {"/hf-cache": cache, "/receipts-data": data, "/receipts-ckpt": ckpt}
eval_mounts = {"/hf-cache": cache, "/receipts-ckpt": ckpt}


def stage_imports(image):
    """Stage the import graph explicitly because T4's regular grpo package shadows Modal automounts."""
    if modal.is_local():
        for rel in (
            "receipts/grpo/curves.py",
            "receipts/grpo/prepare.py",
            "receipts/grpo/modal_eval.py",
            "receipts/grpo/modal_grpo.py",
            "receipts/grpo/reward.py",
            "receipts/grpo/__init__.py",
            "receipts/eval/modal_eval_t3.py",
            "receipts/eval/modal_eval.py",
            "receipts/eval/claims.py",
            "receipts/eval/dataset.py",
            "receipts/eval/parser.py",
            "receipts/train/modal_app.py",
            "receipts/whitecircle/run_t6.py",
            "receipts/whitecircle/reward_data.py",
            "receipts/whitecircle/grpo/run_t7.py",
            "receipts/whitecircle/grpo/groups.py",
            "receipts/whitecircle/grpo/ledger.py",
        ):
            image = image.add_local_file(t2.ROOT / rel, f"/receipts-repo/{rel}")
    return image


prefetch_image = stage_imports(t2.hopper)
train_image = stage_imports(t4train.image)
eval_image = stage_imports(t4eval.image)


@app.function(image=prefetch_image, volumes={"/hf-cache": cache}, timeout=1800, cpu=8, memory=32768, retries=0)
def prefetch():
    os.environ["HF_HUB_DISABLE_XET"] = "0"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    try:
        if shutil.disk_usage("/hf-cache").free < 60 * 2**30:
            raise RuntimeError("Insufficient cache volume space")
        snapshot_download(t2.MODELS["gemma"], revision=REVISION, ignore_patterns=["*/*"])
        snapshot_download(t2.MODELS["gemma"], revision=REVISION, ignore_patterns=["*/*"], local_files_only=True)
        cache.commit()
        return {"ok": True, "revision": REVISION}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__}


@app.function(image=train_image, volumes=train_mounts, gpu="B200", timeout=600, cpu=8, memory=98304, retries=0)
def train_remote():
    os.chdir("/receipts-repo")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if sorted(p.name for p in Path("/receipts-data").iterdir()) != ["wc-groups.jsonl"]:
        raise ValueError("Training mount must contain only validated TRAIN groups")
    if Path(MODEL_PATH).exists():
        raise ValueError("T7 output already exists; refuse overwrite")
    for directory in ("/hf-cache", "/receipts-data", "/receipts-ckpt"):
        free = shutil.disk_usage(directory).free / 2**30
        print(f"{directory}: {free:.1f} GiB free")
        if free < 5:
            raise RuntimeError(f"Insufficient free volume space: {directory}")
    available = next(
        line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")
    )
    print(available)
    if int(available.split()[1]) < 60 * 2**20:
        raise RuntimeError("Insufficient host RAM for the known T4 layout")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    print(gpu)
    name, total, free = gpu.split(",")
    if "B200" not in name or int(free) < 0.95 * int(total):
        raise RuntimeError("Expected one idle B200")
    # Halo refuses CLI overrides of the str | list[str] dataset field. Derive
    # a temporary config with exactly the two run-specific path changes.
    config = yaml.safe_load(Path("receipts/grpo/real.yaml").read_text())
    config.update(dataset="/receipts-data/wc-groups.jsonl", output_dir=MODEL_PATH)
    config_path = Path("/tmp/t7-wc.yaml")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    result = t4train.run_stage(
        ["python", "-m", "receipts.grpo.offline_driver", str(config_path)],
        Path("/tmp/t7-train.log"),
    )
    paths = sorted(
        Path(MODEL_PATH).glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[-1])
    )
    state = json.loads(paths[-1].read_text()) if paths else {}
    result.update(
        global_step=state.get("global_step"),
        log_history=state.get("log_history", []),
        adapter_directories=[p for p in ADAPTERS.values() if (Path(p) / "adapter_model.safetensors").is_file()],
    )
    result["ok"] = (
        result["returncode"] == 0 and result["global_step"] == 120 and len(result["adapter_directories"]) == 2
    )
    ckpt.commit()
    return result


@app.function(image=eval_image, volumes=eval_mounts, gpu="B200", timeout=900, cpu=8, memory=98304, retries=0)
def generate(messages, answers, adapters):
    return t4eval.generate.local(messages, answers, adapters)


def score_split(split, adapters, timeout):
    rows = eval2.read_rows(t3.SOURCE / f"{split}.jsonl")
    if len(rows) != {"dev": 99, "cache": 220}[split]:
        raise ValueError("Unexpected split size")
    result = generate.with_options(timeout=timeout).remote(
        [t3.prompt(row) for row in rows], t3.train_answers(), adapters
    )
    t3.RESULTS = RESULTS
    scores = {}
    for name, generated in result["results"].items():
        texts = generated.pop("texts")
        metrics = t3.save_metrics(split, rows, name, adapters[name], texts, generated, result)
        metrics["evidence_in_record"] = t4eval.evidence_in_record(rows, texts)
        eval2.dump_json(RESULTS / split / name / "metrics.json", metrics)
        scores[name] = metrics["full"]["macro_f1"]
    if split == "dev":
        baseline = {
            name: json.loads((t4eval.RESULTS / "dev" / name / "metrics.json").read_text(encoding="utf-8"))["full"][
                "macro_f1"
            ]
            for name in ("c-e2", "grpo-end")
        }
        best = max(scores, key=lambda name: (scores[name], name == "wc-mid"))
        all_scores = {**baseline, **scores}
        winner = max(all_scores, key=lambda name: (all_scores[name], name == "c-e2"))
        eval2.dump_json(
            SELECTION,
            {
                "checkpoint": winner,
                "best_t7": best,
                "dev_scores": all_scores,
                "cache_allowed": scores[best] > baseline["c-e2"],
            },
        )


@app.local_entrypoint()
def main(phase: str = "prepare", timeout: int = 600):
    if phase == "prepare":
        build()
        if t2.TOKEN_PATTERN.search(OUTPUT.read_text(encoding="utf-8")):
            raise ValueError("Credential-like content detected")
        with data.batch_upload(force=True) as batch:
            batch.put_file(OUTPUT, "wc-groups.jsonl")
        result = prefetch.with_options(secrets=t2.secret_for_model("gemma")).remote()
        eval2.dump_json(HERE / "preflight.json", result)
        if not result["ok"]:
            raise ValueError("Prefetch failed")
        return
    ledger = ModalLedger()
    if phase not in ("train", "dev", "cache"):
        raise ValueError("Unknown phase")
    if any(c["run"] == phase and c["status"] != "failed_before_training" for c in ledger.data["calls"]):
        raise ValueError("Phase already attempted")
    if phase == "cache":
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if not selection["cache_allowed"]:
            raise ValueError("T7 did not beat C-e2; no cache scoring")
        adapters = {selection["best_t7"]: ADAPTERS[selection["best_t7"]]}
    elif phase == "dev":
        adapters = ADAPTERS
        if not json.loads((HERE / "runs/wc/metrics.json").read_text())["ok"]:
            raise ValueError("Training must succeed before dev")
    call = ledger.reserve(phase, timeout)
    start = time.monotonic()
    status = "failed_or_interrupted"
    try:
        if phase == "train":
            result = train_remote.with_options(timeout=timeout).remote()
            metrics = HERE / "runs/wc/metrics.json"
            eval2.dump_json(metrics, result)
            curves.enrich(metrics)
            measured = json.loads(metrics.read_text(encoding="utf-8"))
            for step in measured["step_metrics"]:
                exact = 0.7 * step["label_mean"] + 0.3 * step["evidence_mean"]
                step["exact_reward_mean"] = exact
                step["whitecircle_mean"] = (step["reward_mean"] - exact) / 0.3
            eval2.dump_json(metrics, measured)
            if not result["ok"]:
                raise ValueError("Training failed")
        else:
            score_split(phase, adapters, timeout)
        status = "completed"
    finally:
        ledger.finish(call, time.monotonic() - start, status)
