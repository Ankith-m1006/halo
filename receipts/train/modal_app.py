"""Modal launch and spend accounting for RECEIPTS SFT runs."""
# ruff: noqa: T201

import ast
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import modal
from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if modal.is_local() else Path("/receipts-repo")
SOURCE_ENV = ROOT.parent / "receipts-work" / ".env"
PRICES = {"H100": 3.95, "B200": 6.25}
BUDGET = 15.0
TOKEN_PATTERN = re.compile(r"(?:hf_|ak-|as-)[A-Za-z0-9_-]{20,}")
DATA_NAMES = ("train.jsonl", "dev.jsonl", "train-balanced.jsonl")
MODELS = {"qwen": "Qwen/Qwen3-4B-Instruct-2507", "gemma": "google/gemma-4-26B-A4B-it"}
SPEND_PATH = HERE / "spend.json"

app = modal.App("receipts-t2-train")
cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
data = modal.Volume.from_name("receipts-data", create_if_missing=True)
checkpoints = modal.Volume.from_name("receipts-ckpt", create_if_missing=True)
VOLUMES = {"/hf-cache": cache, "/receipts-data": data, "/receipts-ckpt": checkpoints}
ENV = {
    "HF_HOME": "/hf-cache",
    "HF_DATASETS_CACHE": "/hf-cache/datasets",
    "HALO_DATA_ROOT": "/hf-cache",
    "PYTHONPATH": "/receipts-repo",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def build_image(architecture):
    image = modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{architecture}-1.3.0").entrypoint([]).env(ENV)
    if not modal.is_local():
        return image
    for folder in ("halo", "jinja-templates", "receipts/train/configs"):
        image = image.add_local_dir(
            ROOT / folder, f"/receipts-repo/{folder}", ignore=["**/__pycache__/**", "**/.env", "**/*.log"]
        )
    return image.add_local_file(ROOT / "scripts/training/sft.py", "/receipts-repo/scripts/training/sft.py")


hopper = build_image("hopper")
blackwell = build_image("blackwell")


def redact(value):
    return TOKEN_PATTERN.sub("[REDACTED]", value)


def efficiency_logs(path):
    """Read structured Halo console metrics that are not included in trainer_state.json."""
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line.startswith("{") or "step_time_seconds" not in line:
            continue
        try:
            record = ast.literal_eval(line)
        except (SyntaxError, ValueError):
            continue
        if isinstance(record, dict) and "step_time_seconds" in record:
            records.append(record)
    return records


@app.function(image=hopper, volumes=VOLUMES, timeout=2700, cpu=4, memory=16384, retries=0)
def prepare_remote(model_key: str, build_data: bool):
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    if build_data:
        for source, target in (("train.jsonl", "dataset"), ("train-balanced.jsonl", "dataset-balanced")):
            result = load_dataset(
                "json", data_files={"train": f"/receipts-data/{source}", "test": "/receipts-data/dev.jsonl"}
            )
            destination = Path("/receipts-data") / target
            if destination.exists():
                shutil.rmtree(destination)
            result.save_to_disk(str(destination))
            print(f"{target}: train={len(result['train'])}, test={len(result['test'])}")
        data.commit()
    if model_key:
        try:
            snapshot_download(MODELS[model_key], ignore_patterns=["*/*"])
            snapshot_download(MODELS[model_key], ignore_patterns=["*/*"], local_files_only=True)
            cache.commit()
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            return {"ok": False, "error": type(exc).__name__, "status": status}
    return {"ok": True}


def sft(config_path, gpus, gpu_type, max_steps):
    """Run Halo's own trainer and return measured metrics without exposing credentials."""
    import yaml  # noqa: PLC0415

    start = time.monotonic()
    os.chdir("/receipts-repo")
    config = yaml.safe_load(Path(config_path).read_text())
    if config.get("report_to") != "none":
        raise ValueError("Only report_to: none is allowed")
    output = Path(config["output_dir"])
    output.parent.mkdir(parents=True, exist_ok=True)
    stdout_path = output.parent / f"{output.name}-modal_stdout.log"
    for root in ("/hf-cache", "/receipts-data", "/receipts-ckpt"):
        print(f"{root}: {shutil.disk_usage(root).free / 2**30:.1f} GiB free")
    available_ram = next(
        line for line in Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:")
    )
    print(available_ram)
    print(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], text=True
        )
    )
    peak = [0] * gpus
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                values = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
                )
                for index, value in enumerate(values.splitlines()):
                    if index < gpus:
                        peak[index] = max(peak[index], int(value.strip()))
            except (subprocess.SubprocessError, ValueError):
                pass
            stop.wait(0.5)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    launcher = ["python"] if gpus == 1 else ["torchrun", f"--nproc_per_node={gpus}"]
    command = launcher + [
        "scripts/training/sft.py",
        config_path,
        f"--max_steps={max_steps}",
        f"--save_steps={min(int(config.get('save_steps', max_steps)), max_steps)}",
        "--report_to=none",
    ]
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    try:
        with stdout_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env
            )
            for line in process.stdout:
                safe = redact(line)
                log.write(safe)
                print(safe, end="", flush=True)
            rc = process.wait()
    finally:
        stop.set()
        monitor_thread.join(timeout=2)
    output.mkdir(parents=True, exist_ok=True)
    stdout_path.replace(output / "modal_stdout.log")
    state_paths = sorted(
        output.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[-1])
    )
    state = json.loads(state_paths[-1].read_text()) if state_paths else {}
    adapters = [
        str(p) for p in output.rglob("adapter_config.json") if (p.parent / "adapter_model.safetensors").exists()
    ]
    metrics = {
        "returncode": rc,
        "gpus": gpus,
        "gpu_type": gpu_type,
        "wall_seconds": time.monotonic() - start,
        "peak_gpu_mib": peak,
        "global_step": state.get("global_step"),
        "log_history": state.get("log_history", []),
        "efficiency_logs": efficiency_logs(output / "modal_stdout.log"),
        "adapter_directories": [str(Path(p).parent) for p in adapters],
    }
    (output / "modal_metrics.json").write_text(json.dumps(metrics, indent=2))
    checkpoints.commit()
    cache.commit()
    return metrics


@app.function(image=hopper, gpu="H100", volumes=VOLUMES, timeout=900, cpu=8, memory=65536, retries=0)
def train_hopper(config_path: str, gpus: int, gpu_type: str, max_steps: int):
    return sft(config_path, gpus, gpu_type, max_steps)


@app.function(image=blackwell, gpu="B200", volumes=VOLUMES, timeout=2700, cpu=8, memory=98304, retries=0)
def train_blackwell(config_path: str, gpus: int, gpu_type: str, max_steps: int):
    return sft(config_path, gpus, gpu_type, max_steps)


def load_spend():
    ledger = json.loads(SPEND_PATH.read_text()) if SPEND_PATH.exists() else {"calls": []}
    ledger["cap_t2_usd"] = BUDGET
    return ledger


def save_spend(ledger):
    SPEND_PATH.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")


def secret_for_model(model_key):
    if model_key != "gemma":
        return []
    token = dotenv_values(SOURCE_ENV).get("HF_TOKEN") if SOURCE_ENV.exists() else None
    if not token:
        raise ValueError("HF_TOKEN missing: add it to receipts-work/.env and accept the Gemma license on Hugging Face")
    return [modal.Secret.from_dict({"HF_TOKEN": token})]


@app.local_entrypoint()
def main(
    action: str = "prepare",
    model: str = "qwen",
    config_path: str = "",
    gpus: int = 1,
    gpu_type: str = "H100",
    max_steps: int = 10,
    timeout: int = 900,
):
    if action == "prepare":
        if model not in MODELS:
            raise ValueError("Unknown model selector")
        with data.batch_upload(force=True) as batch:
            for name in DATA_NAMES:
                batch.put_file(HERE / "data" / name, name)
        result = prepare_remote.with_options(secrets=secret_for_model(model), volumes=VOLUMES).remote(model, True)
        print(json.dumps(result))
        if not result["ok"]:
            raise SystemExit(1)
        return
    if (
        action != "train"
        or gpu_type not in PRICES
        or gpus not in (1, 2)
        or not (1 <= timeout <= 2700)
        or max_steps < 1
    ):
        raise ValueError("Invalid job options")
    if gpu_type == "B200" and gpus != 1:
        raise ValueError("Only single B200 is supported for this task")
    if model not in MODELS:
        raise ValueError("Unknown model selector")
    config_path = (
        config_path or f"receipts/train/configs/{'qwen3' if model == 'qwen' else 'gemma4'}-receipts-lora-smoke.yaml"
    )
    candidate = (ROOT / config_path).resolve()
    if candidate.parent != (HERE / "configs").resolve() or not candidate.is_file():
        raise ValueError("Config must be a file under receipts/train/configs")
    ledger = load_spend()
    reserved = timeout * gpus * PRICES[gpu_type] / 3600
    spent = sum(
        call.get("estimated_usd", call["reserved_usd"]) for call in ledger["calls"] if call.get("task") == "T2"
    )
    if spent + reserved > BUDGET:
        raise ValueError("GPU timeout reservation would exceed total spend cap")
    call = {
        "task": "T2",
        "run": candidate.stem,
        "model": model,
        "gpu_type": gpu_type,
        "gpus": gpus,
        "max_steps": max_steps,
        "timeout_seconds": timeout,
        "started_at_unix": time.time(),
        "reserved_usd": reserved,
        "status": "running",
    }
    ledger["calls"].append(call)
    save_spend(ledger)
    start = time.monotonic()
    try:
        function = train_hopper if gpu_type == "H100" else train_blackwell
        result = function.with_options(gpu=f"{gpu_type}:{gpus}", timeout=timeout, volumes=VOLUMES).remote(
            config_path, gpus, gpu_type, max_steps
        )
        call["remote_wall_seconds"] = result["wall_seconds"]
        call["status"] = (
            "completed"
            if result["returncode"] == 0
            and result["global_step"] == max_steps
            and any(Path(path).name == f"checkpoint-{max_steps}" for path in result["adapter_directories"])
            else "failed"
        )
        run = HERE / "runs" / candidate.stem
        run.mkdir(parents=True, exist_ok=True)
        (run / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("log_history", "efficiency_logs")}))
        if call["status"] != "completed":
            raise SystemExit(1)
    finally:
        wall = time.monotonic() - start
        call["elapsed_wall_seconds"] = wall
        call["estimated_usd"] = gpus * PRICES[gpu_type] * wall / 3600
        if call["status"] == "running":
            call["status"] = "failed_or_interrupted"
        save_spend(ledger)
