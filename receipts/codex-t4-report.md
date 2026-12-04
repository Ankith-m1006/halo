# T4 complete — C-e2 remains the selected model

Halo GRPO runs successfully on Modal, within budget. It improved evidence exact-match on dev, but **did not meet the requirement of preserving label F1**.

The full report is saved at [receipts/grpo/REPORT-T4.md](receipts/grpo/REPORT-T4.md).

## Dev results

| Metric | T3 C-e2 | GRPO-mid | GRPO-end |
|---|---:|---:|---:|
| Full macro-F1 | **0.9225** | 0.8988 | 0.8988 |
| Hard macro-F1 | **0.9765** | 0.9494 | 0.9494 |
| UNCHECKED F1 | **0.8571** | 0.8000 | 0.8000 |
| Evidence exact-match | 0.7115 | 0.7253 | **0.7308** |
| Hard evidence exact-match | 0.6402 | 0.6524 | **0.6646** |
| Evidence-in-record rate | **99.44%** | 99.16% | 99.17% |
| Invalid / wrong-count rows | 0 / 0 | 0 / 0 | 0 / 0 |

GRPO-end gained **1.92 percentage points in evidence exact-match**, but lost 2.37 points in macro-F1. No improvement on the small writers was established.

**C-e2 won dev selection. Neither cache nor eval was rescored.**

## Execution

- **Feasibility:** Passed five actual Halo offline GRPO optimizer steps.
- **Real run:** Completed 120 steps on one B200, with 512 TRAIN-only sampled completions and 98 non-tied groups.
- **Reward:** Deterministic, class-weighted label correctness and evidence grounding. No external judge.
- **Artifacts:** Both checkpoints, per-step reward/KL curves, scored training groups, full dev metrics, and five changed-output examples are preserved.

The five examples include recovered missing evidence, changes to quoted spans, and correction of an unnecessary quote to null.

## Spend

| Stage | Estimated GPU spend |
|---|---:|
| Feasibility smoke, including retries | $0.80664 |
| Real GRPO run | $1.55084 |
| Dev scoring | $0.60490 |
| **Total** | **$2.96237 / $10.00** |

## Verification and cleanup

- **37 local project tests passed**, including all 22 T4 tests.
- All 22 T4 tests also passed in the pinned Halo CPU image.
- Ruff passed. The broader unchanged Halo offline-GRPO suite was not clean: 240 passed, 51 failed; this limitation is documented.
- Training groups were verified against TRAIN only.
- Zero active Modal containers. Scratch volumes deleted; only `receipts-ckpt` remains.
- No credentials exposed, external judge calls, commits, or pushes.

### Retained adapters

| Adapter | Location in `receipts-ckpt` |
|---|---|
| **C-e2 (selected)** | `/gemma4-t3-c/checkpoint-4142` |
| GRPO-mid | `/gemma4-t4-grpo/checkpoint-60` |
| GRPO-end | `/gemma4-t4-grpo/checkpoint-120` |

**Writeup recommendation:** Retain C-e2 and present T4 as an honest negative ablation: offline GRPO was technically successful and improved evidence exact-match, but the label regression prevented promotion.