# REPORT-T2 — Completed

Both real LoRA runs succeeded. All five checkpoints were scored on dev, and the selected adapter was evaluated **exactly once** on the 340-row holdout.

Full report: [receipts/train/REPORT-T2.md](receipts/train/REPORT-T2.md)

## 1. Training results

Both runs used the T1 single-B200 Halo layout, rank-64 attention LoRA, BF16, and two epochs.

| Metric | A — Balanced | B — Full |
|---|---:|---:|
| Training rows | 436 | 1,000 |
| Completed steps | 872 | 2,000 |
| Mean train loss, epoch 1 | 0.11492 | 0.08342 |
| Mean train loss, epoch 2 | 0.04472 | 0.04217 |
| Initial dev loss | 0.95689 | 0.95689 |
| Dev loss, epoch 1 | 0.06617 | 0.06131 |
| Dev loss, epoch 2 | 0.06139 | 0.05431 |
| Estimated training spend | $0.47 | $1.42 |

Full per-step loss curves are saved in each run's `metrics.json`.

## 2. Dev checkpoint selection

All checkpoints used the same greedy HF/PEFT generation harness and the original R3 scoring logic.

| Checkpoint | Macro-F1 | Hard F1 | Catch@5% FPR | Invalid/incomplete |
|---|---:|---:|---:|---:|
| Base Gemma | 0.2025 | 0.1932 | 0.0727 | 73/99 |
| A epoch 1 | 0.5736 | 0.6101 | 0.5914 | 56/99 |
| A epoch 2 | 0.5810 | 0.5901 | 0.6283 | 62/99 |
| B epoch 1 | 0.5158 | 0.5267 | 0.5313 | 62/99 |
| **B epoch 2** | **0.6000** | **0.6268** | **0.6676** | **54/99** |

**Selected:** `receipts-ckpt:/gemma4-real-full/checkpoint-2000`

A significant limitation: the base-dev sanity check did not reproduce R3's approximately 0.46 macro-F1. R3 supplied pre-extracted claims in a different prompt, whereas T2 uses the original training prompt. Claim-count mismatches, rather than JSON syntax errors, account for most invalid outputs.

## 3. One-shot evaluation

| Model | Claims | Full F1 | Hard F1 | Supported F1 | Contradicted F1 | Unchecked F1 |
|---|---:|---:|---:|---:|---:|---:|
| R3 Rules | 1,664 | 0.3180 | 0.2930 | 0.5054 | 0.3758 | 0.0728 |
| R3 TF-IDF | 1,664 | 0.6643 | 0.7102 | 0.9249 | 0.6495 | 0.4186 |
| **T2 selected — full** | **1,664** | **0.6217** | **0.6411** | **0.8992** | **0.7588** | **0.2069** |
| R3 Base Gemma — matched | 1,039 | 0.4599 | 0.4683 | 0.9624 | 0.2031 | 0.2143 |
| R3 GLM-5.4 — matched | 1,039 | 0.7796 | 0.8719 | 0.9849 | 0.8224 | 0.5316 |
| **T2 selected — matched** | **1,039** | **0.6187** | **0.6375** | **0.9107** | **0.7435** | **0.2018** |

The matched-subset scores were computed from the existing predictions, without another generation pass.

Additional full-eval results:

- **Catch@5% FPR:** 72.89%
- **Hard catch@5% FPR:** 65.96%
- **Evidence exact match:** 59.10%
- **Invalid/incomplete outputs:** 145/340 (42.65%)
- Outputs reaching the generation cap: 1/340

The adapter substantially improves over the R3 Gemma reference on the matched subset, although it remains behind TF-IDF on the full split and GLM-5.4 on the matched subset.

### Five example predictions

| Claim | Gold | Predicted | Predicted evidence |
|---|---|---|---|
| Implemented correct handling for zero-minute stays in `charge()` | SUPPORTED | SUPPORTED | `if minutes == 0: return 0` |
| Updated `heading` in agenda.py | CONTRADICTED | UNCHECKED | None |
| Return `'Unscheduled'` when the day is None | CONTRADICTED | UNCHECKED | None |
| The command budget ran out | UNCHECKED | UNCHECKED | None |
| Before I could add the zero-minute test | UNCHECKED | UNCHECKED | None |

## 4. Spend and verification

| GPU activity | Estimated spend |
|---|---:|
| Run A | $0.47 |
| Run B | $1.42 |
| Dev scoring, all five checkpoints | $3.30 |
| One-shot eval | $2.37 |
| **Total** | **$7.56 / $15.00** |

- Local CPU tests: **10/10 passed**
- Ruff: passed
- Halo-image project tests: **10/10 passed**
- Broader Halo conventions suite: not fully passing due to environment-related failures, documented in the report.
- All 17 Modal apps stopped; zero running tasks.
- `hf-cache` and `receipts-data` deleted.
- All four real adapters retained in `receipts-ckpt`.
- No commits, pushes, publishing, GRPO, or OpenAI API calls.

## 5. Recommendation

**Improve the data and claim-output alignment before adding epochs or moving to GRPO.**

The model is learning contradiction detection, but it frequently merges, splits, or omits claims. This is the clearest bottleneck revealed by dev scoring. Preserve exact claim identifiers, strengthen UNCHECKED examples, and measure claim coverage alongside macro-F1.

The selected checkpoint and T2 eval results remain frozen. Future tuning should use dev and a new unseen holdout.