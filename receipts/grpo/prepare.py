"""Prepare only the pinned base snapshot and allowlisted T3 training file."""

# ruff: noqa: T201
import json
import os
from pathlib import Path

import modal

from receipts.train import modal_app as t2

app = modal.App("receipts-t4-prepare")
TRAIN_NAME = "train-t3-os.jsonl"
TRAIN_PATH = t2.HERE / "data-t3" / TRAIN_NAME
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def upload(volume):
    with volume.batch_upload(force=True) as batch:
        batch.put_file(TRAIN_PATH, TRAIN_NAME)


image = t2.hopper
if modal.is_local():
    image = image.add_local_file(t2.HERE / "modal_app.py", "/receipts-repo/receipts/train/modal_app.py")


@app.function(image=image, volumes=t2.VOLUMES, timeout=900, cpu=8, memory=32768, retries=0)
def prefetch():
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"
    try:
        path = snapshot_download(t2.MODELS["gemma"], revision=REVISION, ignore_patterns=["*/*"])
        snapshot_download(t2.MODELS["gemma"], revision=REVISION, ignore_patterns=["*/*"], local_files_only=True)
        t2.cache.commit()
        files = sorted(p.name for p in Path("/receipts-data").iterdir())
        return {"ok": files == [TRAIN_NAME], "revision": Path(path).name, "training_volume_files": files}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__}


@app.local_entrypoint()
def main():
    if t2.TOKEN_PATTERN.search(TRAIN_PATH.read_text(encoding="utf-8")):
        raise ValueError("Credential-like content detected; no value disclosed")
    upload(t2.data)
    result = prefetch.with_options(secrets=t2.secret_for_model("gemma")).remote()
    (Path(__file__).resolve().parent / "preflight.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))
    if not result["ok"]:
        raise SystemExit(1)
