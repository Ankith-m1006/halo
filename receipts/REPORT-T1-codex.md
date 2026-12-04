# T1 — Both smoke tests passed

**RECEIPTS successfully trained for 20 optimizer steps on Gemma 4 26B-A4B using Halo and a single Modal B200.** The LoRA checkpoint is saved and verified.

The full report is saved at [receipts/train/REPORT-T1.md](receipts/train/REPORT-T1.md).

## Measured results

| Metric | Qwen 3 4B smoke | Gemma 4 26B-A4B smoke |
|---|---:|---:|
| GPU layout | 1× H100 | 1× B200 |
| Completed steps | 10/10 | 20/20 |
| Peak GPU memory, sampled | 11.72 GiB | 56.12 GiB |
| Steady-state steps/s | 2.38 | 3.13 |
| Steady-state tokens/s | 3,278 | 4,657 |
| Trainer runtime, including warmup | 9.44 s | 43.08 s |
| Remote wall time | 49.86 s | 120.76 s |
| Successful call estimated cost | $0.0654 | $0.2355 |
| Estimated cost per completed step | $0.00654 | $0.01178 |

Gemma trained using BF16, gradient checkpointing, attention-only LoRA (`r=64`, `alpha=128`), learning rate `1e-4`, and 4,096-token maximum context.

**Final checkpoint:** `receipts-ckpt:/gemma4-smoke/checkpoint-20`

## Data validation

| Dataset | Rows | Maximum Gemma token length | Rows exceeding 4K |
|---|---:|---:|---:|
| Train | 1,000 | 3,108 | 0 |
| Dev | 99 | 2,760 | 0 |
| Balanced train | 436 | 2,850 | 0 |

The assistant-only completion mask is enabled and verified. Neither `eval.jsonl` nor `cache.jsonl` was read or uploaded. No context-length increase is needed.

## Spend

| GPU calls | Estimated cost |
|---|---:|
| Qwen, including two failed attempts | $0.1838 |
| Gemma | $0.2355 |
| **Total** | **$0.4193 / $12.00** |

The two Qwen retries fixed an output-directory validation issue and incomplete offline cache metadata without modifying Halo.

All GPU calls are recorded in [spend.json](receipts/train/spend.json). These are conservative GPU estimates, not the final Modal invoice.

## Full-training projection

Based on the measured Gemma steady-state step time, on the proven single-B200 layout:

| Dataset | Two-epoch steps | Estimated training wall time | Estimated GPU cost |
|---|---:|---:|---:|
| Original train | 2,000 | 12m 34s | $1.31 |
| Balanced train | 872 | 6m 33s | $0.68 |

These estimates include the measured startup overhead but exclude additional development-set evaluation and checkpointing overhead.

**Recommendation:** start with the balanced dataset. Halo SFT does not expose configurable per-token or per-sample class weights, so the existing balanced dataset is the simplest solution without modifying the trainer.

The proposed config is [gemma4-receipts-lora-real-balanced.yaml](receipts/train/configs/gemma4-receipts-lora-real-balanced.yaml).

### Launch the first real run

From the repository root, when you decide to proceed:

```powershell
$py = 'C:/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/.venv/Scripts/python.exe'
$env:MODAL_IMAGE_BUILDER_VERSION = '2025.06'

& $py receipts/train/prepare.py --skip-histogram

& $py -m modal run receipts/train/modal_app.py --action prepare --model gemma

& $py -m modal run receipts/train/modal_app.py --action train --model gemma --config-path receipts/train/configs/gemma4-receipts-lora-real-balanced.yaml --gpu-type B200 --gpus 1 --max-steps 872 --timeout 2700
```

**This full run was not launched during T1.**

## Verification and cleanup

- **T1 CPU tests:** 6/6 passed locally and inside the pinned Halo image.
- **Ruff:** passed.
- **Halo conventions suite:** 121 passed before stopping at three unrelated documentation-link tests reporting missing temporary paths in Modal. No Halo code was modified.
- **Hugging Face access:** successful; no action required.
- **Credential scan:** no matches in accessible training files or logs.
- **Modal apps:** all stopped, zero running tasks.
- **Modal volumes:** scratch volumes deleted; only `receipts-ckpt` retained.
- **Git:** nothing committed or pushed.

**T1 is complete.** The Gemma checkpoint is ready for the next evaluation or training stage.