# Task T1: run Halo SFT on Modal, then a 20-step Gemma 4 26B-A4B LoRA smoke test

Work ONLY inside this repo (halo-private). New code goes in `receipts/train/`. Do not edit Halo library code under `halo/` unless a bug blocks you (then explain in the report). Do not commit.

## Context
- RECEIPTS = a Gemma 4 26B-A4B LoRA that labels each claim in a coding agent's final message SUPPORTED / CONTRADICTED / UNCHECKED with evidence. Data is ready (chat format) in `C:/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/out/r3/`: `train.jsonl` (1,000 rows), `dev.jsonl` (99), `train-balanced.jsonl`. NEVER read or upload `eval.jsonl` or `cache.jsonl` into any training job.
- Read `AGENTS.md` to the end first (competition rules for agents) and `CLAUDE.md`. Then read: `README.md`, `agent-docs/models/gemma4.md`, `agent-docs/optimization/peft.md`, `agent-docs/data/dataset-formats.md`, `agent-docs/infrastructure/docker.md`, `examples/sft/gemma4/gemma4-26b-a4b-ultrachat-ep.yaml`, the `-lora-` Gemma recipes under `examples/grpo/`, and `scripts/training/sft.py`.
- GPU = Modal only. The Modal client is authenticated (`~/.modal.toml`, workspace ankithm113). A usable Python with `modal` 1.7 is `C:/Users/ankit/hacktober-2026/hackathons/halo-whitecircle/receipts-work/.venv/Scripts/python.exe` (`-m modal ...`).

## Hard rules
- Keys: never print, log, echo or write any key/token. HF_TOKEN (once Ankith adds it) lives in `receipts-work/.env`; pass it to Modal with `modal.Secret.from_dotenv(<that path>)` or `modal.Secret.from_dict` built in Python from the file, never on a command line. No OpenAI API.
- **GPU spend cap for this whole task: $12** of Modal usage (H100 ~$3.95/h/GPU, B200 ~$6.25/h/GPU). Track estimated spend (GPU count x price x wall time) in `receipts/train/spend.json` before and after every GPU call. Every Modal function MUST have a `timeout` (max 45 min) and you must check `modal app list` at the end and stop anything still running. Delete any Modal Volume you create for scratch except the one holding the final LoRA/checkpoints (name it `receipts-ckpt`); storage costs money.
- No full training run. Only the steps below.
- Do not set `report_to: wandb` (no W&B account). Use `none` or tensorboard; write metrics to a JSON/CSV we can read.

## Steps
1. **Modal image**: use Halo's published image as the base, `modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-<VERSION>")` for H100/H200 or `:blackwell-<VERSION>` for B200 (pin the immutable `-$(VERSION)` tag from the Makefile; the images have no venv, python/torchrun on PATH). Do not build Halo's Dockerfile from scratch unless the pull fails. Mount/copy the repo code into the image. Write `receipts/train/modal_app.py` with a function `sft(config_path, gpus, gpu_type, max_steps)` and a local entrypoint. Model weights cached in a Modal Volume `hf-cache` so they download once.
2. **Data**: `receipts/train/prepare.py` copies train/dev (and balanced) into the format sft.py expects (check `dataset-formats.md`; our rows are already `messages` chat format, verify the assistant turn is the only trained part). Upload to a Modal Volume `receipts-data`. Print row counts and a token-length histogram with the Gemma tokenizer (CPU is fine; if the tokenizer is gated and HF_TOKEN is missing, skip and say so).
3. **Pipeline smoke on a small ungated model first** (cheap): `examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml` launched with `python` (single GPU) but pointed at our train data, 1 GPU, 10 steps, on our train data. Proves image + data + volume + checkpoint save work. Expected cost < $1.
4. **Gemma 4 26B-A4B LoRA smoke** (only if HF_TOKEN is present in receipts-work/.env and the model downloads; if gated/403, stop here and report exactly what Ankith must accept on HuggingFace):
   - Config `receipts/train/configs/gemma4-receipts-lora-smoke.yaml`: model `google/gemma-4-26B-A4B-it`, attention LoRA as in the `-lora-` recipes, max_length 4096 (check our token lengths; raise to 8192 only if >5% of rows are cut), gradient checkpointing on, 20 steps, lr 1e-4-ish for LoRA (justify), save LoRA at the end to `receipts-ckpt`.
   - Choose the cheapest GPU layout that fits (try 1x B200 or 2x H100 before 8x; EP only if needed). Record peak memory per GPU, steps/s, tokens/s, and wall time.
   - Class weights: our labels are imbalanced (recommended weights S 0.331 / C 0.944 / U 1.725 from REPORT-R3). Report whether Halo SFT supports per-token or per-sample loss weights; if not, propose the simplest option (e.g. upsample C/U rows or use train-balanced.jsonl) without implementing a trainer change.
5. **Projection**: from measured steps/s, estimate time and $ for (a) 2 epochs on train.jsonl, (b) on train-balanced.jsonl, at 4k context, on the chosen layout. Recommend the config for the first real run.

## Tests + report
- `receipts/train/test_train_setup.py` (pytest, CPU only): prepare.py never touches eval/cache, output rows keep `messages` structure, no key strings in any file under receipts/train/ or logs (scan for `hf_`, `ak-`, `as-` prefixes followed by long tokens, without printing matches).
- Final report `receipts/train/REPORT-T1.md` (also your final message): what ran, GPU layout, memory, speed, spend per step (est.), checkpoint location, problems + fixes, projection table, exact command to launch the first real run, and anything Ankith must do by hand.
