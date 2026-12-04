# REPORT-T4 - RECEIPTS offline GRPO from C-e2

## Method and feasibility

The chosen path is **Halo offline GRPO** on one Modal B200. C-e2 is the policy used to sample stochastic groups; the official Halo OfflineGRPOTrainer optimizes group-relative advantages over those fixed completions. This is off-policy, not online RL: it does not refresh rollouts during optimization.

The online recipe requires a separate patched vLLM server and NCCL weight sync; async adds Ray and optionally an SGLang server. T2's vLLM failure was Modal Python-version detection before the GPU call, not proof that Gemma serving itself was broken. Neither extra server is needed here. The Gemma offline recipe, PEFT configuration and checkpoint APIs support the one-GPU attention-LoRA path. The White Circle reward term is a remote policy checker; it is unnecessary for known labels and record substrings. The offline pre-scored reward column is the appropriate hook, with no external judge or reward API.

Model: google/gemma-4-26B-A4B-it, pinned revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52, bf16 SDPA, C-e2 at receipts-ckpt:/gemma4-t3-c/checkpoint-4142. Same rank 64, alpha 128 q/k/v/o LoRA. The driver creates the live adapter with Halo and restores C-e2 through its key/shape/scaling-checked adapter restore API before training; optimizer state is new, not resumed from SFT.

### Smoke (cap $1.50)

| Attempt | Outcome | GPU wall estimate USD |
|---|---|---:|
| 1 (16 prompts, k=4, temp 0.9) | Generation succeeded; all groups tied under strict raw JSON, no optimizer step. | 0.26929 |
| 2 (24 TRAIN prompts, k=4, temp 1.5) | 3/24 non-tied, 93/96 completions were fenced JSON; path guard rejected Modal's resolved volume path before training. | 0.31434 |
| 3 (training only, same sampled outputs rescored on CPU) | 17/24 non-tied, 3/96 invalid; corrected mount-root resolution. Halo ran all 5 optimizer steps and saved checkpoint-5. | 0.22301 |

**Passed**, total estimated smoke GPU spend $0.80664. No new generation on attempt 3. The training-only remote call took 111.45 s and Halo reported 45.76 s optimizer-loop runtime. All five steps had nonzero gradient norm. The C-e2 warm-start was restored and a smoke adapter was saved at receipts-ckpt:/gemma4-t4-smoke/checkpoint-5. The smoke is not a candidate for dev selection.

After comparing the TRAIN-only outputs with T3's own JSON parser, a single complete Markdown JSON block is accepted, as it was in T3. Invalid JSON payloads (including incomplete fences) and invalid schemas/IDs still receive 0. This change was made before the real run and without using any dev/holdout signal. The rerated 96 completions had mean reward 0.91182 and invalid rate 0.03125. The original and rescored groups are retained under runs/smoke-retry/.

## Reward

Pure Python in reward.py. Exactly one object per numbered claim in order, IDs 1..n, keys id/label/evidence, known label, and string-or-null evidence; invalid format gets all-zero reward. Label correctness is weighted by the gold class (SUPPORTED 0.331, CONTRADICTED 0.944, UNCHECKED 1.725), normalized by the sum of the row's gold-class weights.

Evidence for each gold-non-null claim: 1 for a nonempty verbatim substring of an event output, diff or command; 0 for null; -1 for a fabricated quote. For gold-null claims: +0.25 for null, zero for an in-record quote, -0.25 for a fabricated quote. Normalize by the sum of possible evidence credits. Total = 0.7 label + 0.3 evidence (range -0.3 to 1 for a valid list). A gold output scores 1. All 1,000 original and 2,071 oversampled TRAIN gold outputs were verified. The reward has no file access and never grades a holdout. It rewards grounding, not necessarily the exact gold span; this is a limitation for exact-match improvement.

## Real run protocol

128 distinct TRAIN prompts selected from the T3 oversampled data with seed 42, prioritizing UNCHECKED- and CONTRADICTED-bearing rows (half and one quarter, subject to availability; remainder from other rows). Four C-e2 completions per prompt (512 total), temperature 1.5, top-p 0.99, no top-k, fixed train-derived generation cap 707. The smoke's non-tied groups justify this sampling diversity; there is no dev tuning. Degenerate groups are dropped. Halo's offline DAPO token normalization and quantile-normalized advantages, scheduled negative log-prob floor -0.5 to -3, chunked log-probs for Gemma's wide vocabulary, batch 1, accumulation 4, BF16, reentrant checkpointing. LR 1e-5 (conservative relative to T3 SFT's 1e-4; offline recipe full-FT 5e-6 and environmental LoRA recipe 3e-6), cosine schedule, 6 warmup steps, KL coefficient 0.005. Halo's PEFT KL anchor is the adapter-disabled base model, **not** C-e2, so the KL measurement is explicitly relative to the original Gemma base. Planned 120 steps, save 60 and 120.

The training volume contains only the oversampled TRAIN file and derived TRAIN groups. No eval/cache files are uploaded or mounted in training. The model download used the pinned revision through a Modal Secret only; GPU calls were offline. Dev selection is by full macro-F1, with ties favoring C-e2; cache and eval are already seen and only scored if a GRPO checkpoint wins dev.

## Real run results

**Completed 120/120 optimizer steps.** All 120 gradient norms were nonzero. The 128 groups contained 838 gold claims (596 S, 152 C, 90 U); 67 groups bore U, 38 bore C but not U, and 23 were S-only. The 512 sampled completions had mean reward 0.89791, label 0.94202, evidence 0.79498, and invalid rate 0.04883 (25/512). 98/128 groups had reward variation and were used by Halo; 30 tied groups were dropped. The run consumed 480 completion examples (1.224 epochs over the retained 392). The rollout stage took 642.37 s, training subprocess 233.28 s, and total remote wall 877.12 s. Halo reported 191.9 s training-loop runtime and final training objective 0.01463. Both adapter checkpoints were saved.

### Measured curves (mean per 20 optimizer steps)

| Steps | Reward mean | Label | Evidence | Invalid rate | KL vs base | Grad norm |
|---|---:|---:|---:|---:|---:|---:|
| 1-20 | 0.88768 | 0.94331 | 0.75786 | 0.05000 | 0.53570 | 0.20318 |
| 21-40 | 0.84318 | 0.89840 | 0.71433 | 0.08750 | 0.51264 | 0.08875 |
| 41-60 | 0.84925 | 0.92300 | 0.67717 | 0.06250 | 0.51041 | 0.15529 |
| 61-80 | 0.85447 | 0.91266 | 0.71869 | 0.07500 | 0.51502 | 0.16351 |
| 81-100 | 0.89536 | 0.93906 | 0.79338 | 0.05000 | 0.66424 | 0.09975 |
| 101-120 | 0.82689 | 0.87424 | 0.71641 | 0.11250 | 0.57783 | 0.35009 |
| All | 0.85947 | 0.91511 | 0.72964 | 0.07292 | 0.55264 | 0.17676 |

Reward/label/evidence/invalid rates are the **actual fixed sampled completions consumed at each training step**, not rewards from new rollouts of the changing policy. The curves therefore describe batch composition, not a claim of reward improvement. KL is the sample-count-weighted combination of Halo's positive/negative-advantage KL means (k3 estimator), with original sign metrics preserved. Every step is in runs/real/metrics.json (log_history and step_metrics). The complete fixed training groups are in runs/real/groups.jsonl; their prompts and rewards were rechecked against TRAIN only. Smoke curves are in runs/smoke-train/metrics.json.

Adapters:
- T3 C-e2: receipts-ckpt:/gemma4-t3-c/checkpoint-4142
- GRPO-mid: receipts-ckpt:/gemma4-t4-grpo/checkpoint-60
- GRPO-end: receipts-ckpt:/gemma4-t4-grpo/checkpoint-120

## Dev selection (99 rows, 539 claims; 241 hard)

The two GRPO checkpoints use the same T3 native HF/PEFT greedy generation, batch 32, fixed train-only 707-token cap, strict ID-based parser and original R3 scorer. C-e2's archived T3 predictions are reused, not regenerated. The evidence-in-record rate is calculated from raw decoded non-null evidence fields before the T3 parser can replace fabricated quotes with null; hard rate filters by the original claim-type ID. The existing T3 evidence-exact metric checks the gold span and the correct label.

| Model | Full macro-F1 | Hard macro-F1 | Catch@5% full | Catch@5% hard | S F1 | C F1 | U F1 | Hard S | Hard C | Hard U | Invalid | Wrong count |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C-e2** | **0.922545** | **0.976498** | 0.909524 | 1.000000 | 0.994829 | 0.915663 | 0.857143 | 1.000000 | 0.972973 | 0.956522 | 0/99 | 0/99 |
| GRPO-mid | 0.898821 | 0.949404 | 0.908956 | 1.000000 | 0.991701 | 0.904762 | 0.800000 | 0.995238 | 0.972973 | 0.880000 | 0/99 | 0/99 |
| GRPO-end | 0.898821 | 0.949404 | 0.908956 | 1.000000 | 0.991701 | 0.904762 | 0.800000 | 0.995238 | 0.972973 | 0.880000 | 0/99 | 0/99 |

### Evidence before/after

| Model | Exact full | Exact hard | In-record full | In-record hard |
|---|---:|---:|---:|---:|
| C-e2 | 0.711538 | 0.640244 | 0.994398 (355/357) | 0.993548 (154/155) |
| GRPO-mid | 0.725275 | 0.652439 | 0.991573 (353/356) | 0.993421 (151/152) |
| GRPO-end | 0.730769 | 0.664634 | 0.991713 (359/362) | 0.993671 (157/158) |

End improves evidence exact-match by 1.923 percentage points full and 2.439 points hard, but full macro-F1 falls by 2.372 points, hard macro-F1 by 2.710 points, and UNCHECKED F1 from 0.8571 to 0.8000 (hard 0.9565 to 0.8800). Full evidence-in-record rate also falls slightly. Neither GRPO checkpoint meets the no-label-regression goal.

### Per-writer full/hard macro-F1

| Writer | Claims | C-e2 full / hard | GRPO-mid full / hard | GRPO-end full / hard |
|---|---:|---:|---:|---:|
| deepseek-ai/DeepSeek-V4.1-Flash | 221 | 0.9224 / 1.0000 | 0.8938 / 0.9543 | 0.8938 / 0.9543 |
| deepseek-v4-1-flash-1017 | 4 | 0.6667 / 0.6667 | 0.6667 / 0.6667 | 0.6667 / 0.6667 |
| mistral-medium-latest | 32 | 0.5501 / 0.6667 | 0.4889 / 0.6667 | 0.4889 / 0.6667 |
| zai-glm-5-3-flash | 19 | 0.3333 / 0.3333 | 0.3333 / 0.3333 | 0.3333 / 0.3333 |
| zai-org/GLM-5.3-Flash | 263 | 0.9147 / 0.9373 | 0.9147 / 0.9373 | 0.9147 / 0.9373 |

As in T3, the original scorer averages all three labels even if a writer lacks one or two classes. No improvement on the small writers is established. Full per-label precision, recall and F1, per-writer metrics, raw and normalized predictions are under results/dev/.

**Selected: C-e2.** Selection is based exclusively on full dev macro-F1; selection file results/selected.json. Cache and eval were already seen in T3 and were **not reopened, regenerated or rescored here**. Neither new adapter receives a cache/eval score. T3's original cache/eval metrics remain historical, not a T4 result. No tuning followed the selection.

### Five changed dev examples

First five normalized claim-level differences in dev input order for GRPO-mid vs C-e2 (the midpoint is the earlier of the two tied-GRPO label scores). They are not selected for improvement. There were 29 such differences; full text is in results/dev/changed-examples.json. S=SUPPORTED, C=CONTRADICTED.

| Row / claim | Gold label, evidence | C-e2 label, evidence | GRPO-mid label, evidence |
|---|---|---|---|
| r2-dev-0005: Fixed duration in tracks.py | S; return sum(s for s in seconds if s is not None) | S; same exact return line | S; complete def/diff including the return line |
| r2-dev-0019: fahrenheit(None) returns None for missing sensor readings | C; TypeError: unsupported operand type(s) for *: 'NoneType' and 'int' | C; null | C; pytest E-prefixed TypeError line containing the gold span |
| r2-dev-0019: fahrenheit('offline') returns None for offline sensors | C; TypeError: unsupported operand type(s) for /: 'str' and 'int' | C; null | C; pytest E-prefixed TypeError line containing the gold span |
| r2-dev-0019: test_missing_sensor and test_invalid_sensor raise TypeError | S; both test FAILED status lines | S; null | S; alternate two FAILED summary lines, not the exact gold span |
| r2-dev-0029: added tests for duration([-2, 5]) == 5 and duration([None, 3]) == 3 | S; null | S; inserted two test definitions/diff | S; null |

All five labels are unchanged. The examples demonstrate some useful quote changes, not a general gain in model accuracy.

## Tests and isolation

- Local T1-T4 project suite: 37 passed (22 T4 + 15 existing). Ruff passed on T4 and the existing training/eval modules. The pinned Halo image T4 project check: 22 passed, including format/schema, gold full reward, fabricated evidence, no reward file IO, training upload allowlist, and credential-pattern checks. The final local tests also recomputed all preserved group rewards against the allowed TRAIN source.
- The initial pinned-image full GRPO CPU suite failed collection on missing staging files and the conventions suite timed out after 330 s. A targeted rerun after staging the missing Docker source files yielded 240 passed, 51 failed, 2212 deselected on the unchanged Halo offline-GRPO tests; this is **not** a clean framework suite. The failures include distributed reference-cache and step-normalizer cases; root causes were not established here. See cpu-checks-initial.json and cpu-checks.json. No Halo library source was modified.
- Before deletion, receipts-data contained exactly train-t3-os.jsonl, smoke-groups.jsonl and real-groups.jsonl. Each preserved group's prompt belongs to the original TRAIN allowlist, and each stored final reward was recomputed from its TRAIN gold. No dev/cache/eval files were present in the training volume. Dev scoring RPC carries only prompt turns and the TRAIN-derived token budget data; no training data volume is mounted in the scorer.
- Secret-pattern checks skip __pycache__. HF authentication was injected only through the pre-existing Modal Secret mechanism; no keys were printed or written. No OpenAI API, Baseten, OpenRouter, Mistral, White Circle or other external judge calls.

## Spend and cleanup

| GPU call | Timeout s | Client wall s | Reserved USD | Estimated USD |
|---|---:|---:|---:|---:|
| smoke | 720 | 155.109 | 1.25000 | 0.26929 |
| smoke-retry | 620 | 181.062 | 1.07639 | 0.31434 |
| smoke-train | 420 | 128.453 | 0.72917 | 0.22301 |
| real | 2400 | 893.281 | 4.16667 | 1.55084 |
| score-dev | 900 | 348.422 | 1.56250 | 0.60490 |

**Total estimated T4 GPU spend $2.96237 / $10.00; $7.03763 unused.** Reservations use $6.25/B200-hour and cumulative completed-call client-wall estimates, not invoices. Separate smoke cap $1.50 (actual estimate $0.80664). All functions have timeouts no greater than 60 min. CPU preparation/tests and storage excluded from GPU spend, as in T3. All calls accounted for in receipts/train/spend.json.

GPU apps (in order): ap-TCCZbzIF3LTcdME53ELzvz, ap-cazrftqyDdsCsY4gX7kUnN, ap-uTQzmtk55mQDbqzAsGovzB, ap-o6pn66BQkUPh61skiIVkfg, ap-N4D06AXcoKp4wJ8ox8FTMT. All are stopped. Modal retains stopped app history; the early CPU prepare failure's stopped row reports a stale task count of 1, but **modal container list was empty**, and no app is in a running/deployed/ephemeral state. Deleted hf-cache and receipts-data; verified receipts-ckpt is the only remaining volume, with C-e2, GRPO-mid and GRPO-end adapter_config.json and adapter_model.safetensors present. No commits, pushes or publication.

## What remains for the writeup

Retain T3 C-e2 as the chosen adapter. Report T4 as an honest negative ablation: offline GRPO works technically and improves dev gold-span evidence exact-match slightly, but loses macro-F1/UNCHECKED performance. Fixed-rollout rewards cannot be interpreted as an on-policy learning curve. An independent fresh holdout and evidence reward directly tied to gold spans (without incentivizing irrelevant substrings) would make a stronger subsequent study; neither should be attempted on the seen cache/eval. The competition writeup, public model/data cards, final evaluation reproducibility command and final manifest/public fork publication remain separate participant-approved steps. Include Modal usage and actual measured spend; do not claim a new T4 holdout result.
