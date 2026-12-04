# T5 completed — RECEIPTS submission plumbing

Full report: [receipts/REPORT-T5.txt](receipts/REPORT-T5.txt).

**C-e2 remains the selected adapter.** No retraining, model selection changes, commits, pushes, Hugging Face uploads, or manifest edits were made.

## 1. Evaluation results

The pinned Halo image reproduced the T3 dev scores **exactly**, using one B200, greedy HF/PEFT inference, and seed 42.

| Metric | Base Gemma | C-e2 |
|---|---:|---:|
| Full macro-F1 | 0.4283 | **0.9225** |
| Hard macro-F1 | 0.4528 | **0.9765** |
| SUPPORTED F1 | 0.9347 | 0.9948 |
| CONTRADICTED F1 | 0.0909 | 0.9157 |
| UNCHECKED F1 | 0.2593 | 0.8571 |
| Catch@5% FPR | 23.98% | 90.95% |
| Invalid rows | 3/99 | 0/99 |
| Dev generation time | 193 s | 122 s |

The previous T3 measurement of C-e2 on all 340 eval rows took **4.83 minutes for generation**, or 5.41 minutes including job overhead. The corresponding base-model runtime on 340 rows remains unmeasured.

## 2. Claim extraction

All 99 dev rows were processed using Gemma 4 through OpenRouter.

| Metric | Result |
|---|---:|
| Claim matching precision | 78.43% |
| Claim matching recall | 64.75% |
| Claim matching F1 | 70.93% |
| Claim count error rate | 70.71% |
| End-to-end labeling macro-F1 | **0.5894** |
| Gold-claim labeling macro-F1 | 0.9225 |

Extraction is the principal end-to-end bottleneck. The distinction between the gold-claim classifier's performance and the raw-message pipeline's performance is preserved in the report.

## 3. General regression

| Benchmark | Items | Base | C-e2 | Delta | Paired 95% CI |
|---|---:|---:|---:|---:|---:|
| MMLU | 200 | 84.0% | 84.5% | +0.5 pp | −3.04 to +4.04 pp |
| GSM8K | 100 | 92.0% | 92.0% | 0.0 pp | −2.79 to +2.79 pp |

No statistically significant regression was detected on these samples. IFEval was omitted because the pinned image does not declare a dedicated scorer.

## 4. Deliverables and verification

- [Data-generation package and path mapping](receipts/data_gen/NOTES.txt): 89 original source, fixture, configuration and test files relocated.
- [Judge evaluation CLI](receipts/eval/run_eval.py)
- [Claim extractor](receipts/extract/extract.py)
- [End-to-end pipeline](receipts/extract/e2e.py)
- [Regression harness](receipts/eval/regression.py)
- Byte-identical dev, cache and eval JSONL files under `receipts/eval/data/`.
- **66 CPU tests passed**, including T1–T4, T5, and the relocated generator tests with read-only access to historical artifacts.
- Credential and training/holdout isolation checks passed.

## 5. Spend and cleanup

| Service | Spend | Cap |
|---|---:|---:|
| Modal — conservative estimate | $2.4103 | $6.00 |
| OpenRouter — returned usage cost | $0.005608 | $3.00 |

All T5 Modal apps are stopped, no containers remain active, and `receipts-ckpt` is the only remaining volume. The C-e2 adapter files were verified present.

## 6. Manifest draft

The requested draft fields, including `finetune.generated_with` and `limitations`, are recorded in [REPORT-T5.txt](receipts/REPORT-T5.txt).

The proposed evaluation command is:

```bash
python -m receipts.eval.run_eval \
  --model google/gemma-4-26B-A4B-it \
  --data receipts/eval/data/cache.jsonl \
  --seed 42 \
  --out /tmp/receipts-eval
```

For the fine-tuned model, add `--adapter <public-adapter-Hub-ID>`.

I left the draft `run.minutes` as `null`: the complete cold-cache public-checkout runtime has not been verified, and three paired seed repetitions remain necessary before claiming a final three-seed submission result.

**T5's implementation and requested dev measurements are complete. Publication remains under your control.**