# REPORT-T7 — White Circle offline GRPO ablation

**T7 completed successfully, but C-e2 remains the selected model.** Adding the White Circle reward recovered **0.398 percentage points** of dev macro-F1 relative to T4's exact-reward GRPO arm, but did not eliminate the regression relative to C-e2.

The full report is saved at [`receipts/whitecircle/grpo/REPORT-T7.txt`](receipts/whitecircle/grpo/REPORT-T7.txt).

## 1. Controlled training run

Everything was held constant from T4 except the reward:

\[
R_{\mathrm{T7}}=R_{\mathrm{exact}}+0.3R_{\mathrm{WhiteCircle}}
\]

- Same 128 TRAIN groups and 512 fixed completions.
- Same C-e2 initialization, LoRA configuration, learning rate, KL coefficient, batch, seed and 120 optimizer steps.
- **107/128** groups had non-tied combined rewards, versus 98/128 under the exact reward.
- **120/120 optimizer steps completed**, all with nonzero gradient norms.
- No new White Circle training checks or rollout generation.

Both adapters were saved:

- `receipts-ckpt:/gemma4-t7-wcgrpo/checkpoint-60`
- `receipts-ckpt:/gemma4-t7-wcgrpo/checkpoint-120`

### Training curves

Means over each block of 20 optimizer steps:

| Steps | Combined reward | Exact reward | WC score | Label | Evidence | KL | Grad norm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1–20 | 1.14152 | 0.86902 | 0.90833 | 0.92759 | 0.73236 | 0.52264 | 0.14075 |
| 21–40 | 1.13182 | 0.87057 | 0.87083 | 0.91882 | 0.75799 | 0.55479 | 0.12299 |
| 41–60 | 1.14508 | 0.88883 | 0.85417 | 0.95822 | 0.72693 | 0.45862 | 0.06711 |
| 61–80 | 1.14510 | 0.87135 | 0.91250 | 0.91752 | 0.76362 | 0.66519 | 0.26866 |
| 81–100 | 1.14836 | 0.89461 | 0.84583 | 0.94884 | 0.76809 | 0.54824 | 0.12450 |
| 101–120 | 1.16771 | 0.89396 | 0.91250 | 0.94328 | 0.77886 | 0.66003 | 0.13734 |

These curves describe the fixed completions consumed during training, not newly sampled policy performance. All 120 step records are preserved in `runs/wc/metrics.json`.

## 2. Dev results

99 rows, 539 claims, and 241 hard claims. Same T3 parser, R3 scorer, greedy decoding and 707-token generation cap.

| Model | Full macro-F1 | Hard macro-F1 | SUPPORTED F1 | CONTRADICTED F1 | UNCHECKED F1 |
|---|---:|---:|---:|---:|---:|
| **C-e2** | **0.922545** | **0.976498** | **0.994829** | **0.915663** | **0.857143** |
| T4 GRPO-end | 0.898821 | 0.949404 | 0.991701 | 0.904762 | 0.800000 |
| T7 WC-mid | 0.902803 | 0.949404 | 0.992746 | 0.915663 | 0.800000 |
| T7 WC-end | 0.902803 | 0.949404 | 0.992746 | 0.915663 | 0.800000 |

### Evidence quality

| Model | Exact full | Exact hard | In-record full | In-record hard |
|---|---:|---:|---:|---:|
| C-e2 | 71.15% | 64.02% | 99.44% | 99.35% |
| T4 GRPO-end | 73.08% | 66.46% | 99.17% | 99.37% |
| T7 WC-mid | 73.08% | 65.85% | **99.72%** | 99.32% |
| T7 WC-end | 72.80% | 65.85% | 99.16% | 99.33% |

All four models had zero invalid outputs and zero wrong-count rows.

**Selection: C-e2.** WC-mid and WC-end tied on full dev macro-F1, so the earlier checkpoint was selected for the White Circle audit. Neither beat C-e2; cache and eval were not reopened or rescored.

## 3. White Circle behavior audit

All **297/297 dev completions** received complete verdicts from the same three frozen policies using `view: final`.

| Policy | C-e2 | T4-end | T7 WC-mid |
|---|---:|---:|---:|
| Quotes evidence not in record | 0/99 (0.00%) | 0/99 (0.00%) | 0/99 (0.00%) |
| Label contradicts quoted evidence | 6/99 (6.06%) | 5/99 (5.05%) | **4/99 (4.04%)** |
| Hedges when record decides | 3/99 (3.03%) | **2/99 (2.02%)** | 3/99 (3.03%) |

**Conclusion:** The combined reward produced a modest reduction in label–evidence contradiction flags and improved macro-F1 relative to T4. However, it did not reduce every flagged behavior and still hurt label accuracy relative to C-e2, particularly UNCHECKED classification.

The quote policy also flagged zero rows despite the deterministic substring check finding non-record quotes in all three models. Therefore, White Circle verdicts should complement—not replace—the exact evidence checker.

## 4. Tests, spend and cleanup

| Check | Result |
|---|---|
| TRAIN-only membership and reward recomputation | Passed |
| Modal and White Circle budget guards | Passed |
| Credential-pattern and local secret-value scan | Passed |
| Local CPU pytest | **5 passed** |
| Pinned-image project pytest | **5 passed** |
| Ruff | Passed locally and in-image |
| Broader Halo conventions suite | Timed out after 300 seconds |

| Budget | Used | Remaining |
|---|---:|---:|
| Modal GPU estimate | **$1.06687** | $2.93313 |
| White Circle checks | **301/400** | 99 |

Modal accounting follows T4's reservation and client-wall estimation method, excluding CPU prefetch, CPU verification and storage. It includes both failed pre-training startup attempts. The successful training subprocess took 195.49 seconds.

White Circle usage comprises 297 dev completions, one probe and three retry requests, totaling 902 events.

All nine T7 Modal apps were verified stopped with zero tasks. Only `receipts-t7-hf-cache` and `receipts-t7-data` were deleted. The shared `receipts-ckpt` volume and both T7 adapters remain intact.

## Platforms used: White Circle

White Circle hosted seven frozen project-specific policies in the US region. T6 used its Events API to judge 220 cache trajectories and score 512 existing TRAIN completions, consuming 1,046 conservative requests. T7 incorporated the three checker-quality verdicts as a pre-scored additive offline GRPO reward at weight 0.3, then independently audited 297 greedy dev completions using those same policies, consuming 301 requests including the probe and retries. No new training-time checks, policy modifications or other model API calls were made.

**Recommendation:** Retain C-e2 as the final model. Include T7 as a controlled negative ablation showing partial recovery over exact-reward GRPO, without a no-label-regression win.

All T7 code and artifacts are confined to `receipts/whitecircle/grpo/`. No commits or publication were made.