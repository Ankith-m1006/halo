# REPORT-T1 — RECEIPTS Halo SFT smoke tests

**Status: both GPU smokes passed.** No full training run was launched, no Halo library code was modified, and nothing was committed or published.

## Setup and runs

- Track `ft-gemma`, model `google/gemma-4-26B-A4B-it` (Halo-supported). Private checkout, public fork, base ancestry, and previously recorded acknowledgment were verified. Read-only GitHub checks substituted for the sandbox-blocked `git fetch`; newer upstream changes do not require a merge for T1.
- Modal workspace `ankithm113`, pinned Halo images `hopper-1.3.0` and `blackwell-1.3.0`. Mounted checkout `halo/`, SFT entry point, templates and our configs rather than relying on the image's installed library code alone. CPU-prefetched model snapshots before allocating GPUs.
- Qwen smoke: `Qwen/Qwen3-4B-Instruct-2507`, H100 80GB, 10 optimizer steps, PEFT adapter saved. Gemma smoke: B200, 20 optimizer steps, PEFT attention-only adapter saved. Both: BF16, batch size 1, gradient accumulation 1, 4096 max context, no packing, gradient checkpointing, `report_to: none`.
- Gemma adapters: r=64, alpha=128, q/k/v/o projections, SDPA, reentrant checkpointing, EP=1 (all experts local; no multi-GPU EP). LR 1e-4, 2 warmup steps, cosine; the LR is a practical LoRA starting point (also used in Halo's Qwen SFT LoRA recipe), not a claim of optimal quality.
- Successful Apps: [Qwen](https://modal.com/apps/ankithm113/main/ap-F3vblPZXQ8Q90WRmMakqqH), [Gemma](https://modal.com/apps/ankithm113/main/ap-IUINv8Cq9noWh1txopWLaB).

## Data and masking

Only allowlisted `train.jsonl`, `dev.jsonl`, and `train-balanced.jsonl` were read from R3 and uploaded. The separate `eval.jsonl` and `cache.jsonl` were never read or uploaded. Prepared rows retain only chat `messages`; all are system/user/assistant text triples. Modal DatasetDicts used the development rows as the `test` split; evaluation was disabled for both smokes.

Native Gemma token lengths (inclusive buckets):

| Split | Rows | <=512 | 513–1024 | 1025–2048 | 2049–4096 | Max | >4096 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original train | 1000 | 6 | 149 | 658 | 187 | 3108 | 0 |
| Dev | 99 | 0 | 10 | 70 | 19 | 2760 | 0 |
| Balanced train | 436 | 6 | 122 | 241 | 67 | 2850 | 0 |

All 1,535 rows have exactly one matching tokenized Gemma model-turn header and terminator. `conversation_field: messages`, `train_on_completions_only: true` and `train_on_last_assistant_only: true` select Halo's final-assistant completion mask; system/user tokens are ignored by the loss. Runtime Gemma counters confirm 4,079 unmasked output tokens out of 29,182 attended tokens over the smoke. No 8192 context increase is warranted, and Halo's overlength row filtering is not expected to remove any Gemma rows.

## Measured GPU results

| Metric | Qwen 4B smoke | Gemma 26B-A4B smoke |
|---|---:|---:|
| GPU layout | 1× H100 80GB | 1× B200 180GB |
| Completed optimizer steps | 10 | 20 |
| Sampled device peak (nvidia-smi, 0.5s) | 12,002 MiB / 11.72 GiB | 57,467 MiB / 56.12 GiB |
| Halo training peak allocated | 10.76 GiB | 54.33 GiB |
| Steady mean optimizer step time (Halo, warmup excluded) | 0.42 s | 0.32 s |
| Steady steps/s (reciprocal) | 2.38 | 3.13 |
| Steady attended tokens/s, one GPU | 3,278 | 4,657 |
| Trainer runtime, incl. warmup/save | 9.44 s | 43.08 s |
| Trainer end-to-end steps/s | 1.059 | 0.464 |
| Remote wall incl. loading/setup/save | 49.86 s | 120.76 s |
| Client-observed GPU call wall | 59.56 s | 135.67 s |
| Successful call estimated spend | $0.06535 | $0.23554 |
| Successful call estimated cost/completed step | $0.00654 | $0.01178 |
| Steady marginal estimated GPU cost/step | $0.00046 | $0.00056 |
| Final train loss (not quality evaluation) | 0.4336 | 0.4413 |

Both adapters were verified at the exact requested final step. Gemma's `adapter_config.json` names the original Hub base, PEFT LORA, rank 64, alpha 128, and q/k/v/o targets. No quality or regression improvement is claimed from smoke loss.

| Artifact | Location |
|---|---|
| Qwen adapter | `receipts-ckpt:/qwen3-smoke/checkpoint-10` |
| Gemma adapter | `receipts-ckpt:/gemma4-smoke/checkpoint-20` |
| Local metrics | `qwen-metrics.json`, `gemma-metrics.json`, `gemma-adapter-config.json` |
| Logs | `qwen-smoke.log`, `gemma-smoke.log` (sanitized console logs) |
| Histogram | `data/token-lengths.json` |
| Spend ledger | `spend.json` (reservation before each call; observed wall and estimate after) |

## Spend and problems fixed

| GPU call | Outcome | Conservative estimate |
|---|---|---:|
| Qwen H100 attempt 1 | Wrapper created a nonempty output directory before Halo validates it; moved stdout log outside until training exits. | $0.05255 |
| Qwen H100 attempt 2 | Offline Hub cache lacked top-level metadata; prefetched exact Halo snapshot patterns and verified offline resolution on CPU. | $0.06585 |
| Qwen H100 attempt 3 | 10 steps + save | $0.06535 |
| Gemma B200 attempt 1 | 20 steps + save | $0.23554 |
| **Total GPU estimate** | Includes failed calls; conservative client wall × supplied GPU price | **$0.41929 / $12 cap** |

The initial CPU container startup failed because Modal mounts the Python module at a different path; fixed by resolving the local repo only on the client and using the remote mounted root inside Modal. Native tokenizer metadata access initially hit Windows sandbox temp-directory permission failures; direct minimal native tokenizer asset download succeeded and verified all lengths. Gemma weights downloaded successfully using the configured HF credential as a Modal Secret. No license/token intervention is needed. No credential was written to the code or printed. GPU estimates are not a Modal invoice; CPU image import, CPU prefetch, and storage charges are not included in the GPU formula.

## Class weighting and two-epoch projection

Halo SFT exposes no configurable per-token or per-sample loss-weight field. The completion cross-entropy is normalized over unmasked tokens. Do not patch the trainer for this task. R3's recommended class weights S=0.331/C=0.944/U=1.725 motivate balancing; use the already prepared balanced dataset initially, or later controlled minority-row oversampling if retaining all original rows is important. Because rows can contain several claims, row sampling is not exactly equivalent to claim/token weighting. Compare dev macro-F1 and per-class performance before deciding on the full dataset.

Projection at the **measured** single-B200 0.32 s/step steady speed, one row/step, 4k maximum context (actual rows shorter), $6.25/GPU-hour. The estimated load/warmup/save overhead is 120.76−20×0.32=114.36 s, based on the smoke's remote function wall. Evaluation, volume re-download/preparation (CPU), extra saving and billing startup may add time/cost; these are extrapolations, not measurements of a full epoch.

| Two epochs | Optimizer steps | Steady training | Est. wall incl. fixed smoke overhead | Est. GPU cost incl. overhead |
|---|---:|---:|---:|---:|
| Original train (1000) | 2,000 | 10m 40s | 12m 34s | $1.31 |
| Balanced train (436) | 872 | 4m 39s | 6m 33s | $0.68 |

Recommendation: run balanced first on the proven 1× B200, r64/alpha128 attention LoRA, max length 4096, BF16, gradient checkpointing, 1e-4 cosine LR, 44 warmup steps, batch 1 and accumulation 1, checkpoint and evaluate the 99-row dev split each epoch. The proposed real-run config was **not launched**. The single B200 fits with ample headroom; no 2× H100 or 8-GPU trial was necessary. A cheaper 1× H100 is not established by this Gemma smoke, so do not assume its throughput or fit.

## How to launch the first real run (when authorized)

From the repo root in PowerShell, recreate the deleted scratch data/cache volumes, then launch the proposed config. This is a future full run, not part of T1.

```powershell
$py = 'C:/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/.venv/Scripts/python.exe'
$env:MODAL_IMAGE_BUILDER_VERSION = '2025.06'
& $py receipts/train/prepare.py --skip-histogram
& $py -m modal run receipts/train/modal_app.py --action prepare --model gemma
& $py -m modal run receipts/train/modal_app.py --action train --model gemma --config-path receipts/train/configs/gemma4-receipts-lora-real-balanced.yaml --gpu-type B200 --gpus 1 --max-steps 872 --timeout 2700
```

## Tests and cleanup

- CPU T1 tests: 6/6 passed locally, including strict source allowlist, preserved messages, bad-row rejection, credential-like content rejection, length histogram, and completion-mask configuration. Accessible training files and logs were scanned without exposing matching strings. Ruff passed on the T1 Python files.
- Pinned Halo Hopper image CPU verification: Ruff passed; T1 tests 6/6 passed. The unchanged Halo conventions suite reached 121 passes and 3 failures (stopped at three failures): `test_docs_link_check.py` subprocesses reported `MISSING PATH` for pytest temporary directories in the Modal environment. The remainder was not run. No library/doc-gate change was made for these unrelated failures.
- Both model cache `hf-cache` and data scratch `receipts-data` deleted; only `receipts-ckpt` remains. All training apps stopped (0 tasks).
- Windows sandbox prevented cleanup of earlier inaccessible private temporary directories (`.t1-pytest-tmp/`, `receipts/train/tokenizer-sup6co46/`, `receipts/train/.tokenizer-7a29b80ac06743dbb615cc7189603a2c/`). These were failed scratch outputs, excluded from every upload; remove them manually from a normal terminal if desired. No additional HF action is required.
