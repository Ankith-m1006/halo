# T9 completed — RECEIPTS real-world evaluation

The collection target was met, and the holdout is ready for the later GPU evaluation.

**Deliverables:**
- [REPORT-T9.txt](receipts/realworld/REPORT-T9.txt)
- [realworld.jsonl](receipts/realworld/realworld.jsonl)
- [Spend ledger](receipts/realworld/spend.json)
- [Raw PR evidence](receipts/realworld/raw/)
- [CPU baseline results](receipts/realworld/baseline-results/)

## Collection

Collected **197 public PRs across 152 repositories**, yielding **130 evaluation rows across 105 repositories** after adjudication and evidence auditing.

|Agent|Collected|Evaluation|
|---|---:|---:|
| GitHub Copilot | 78 | 47 |
| Devin | 119 | 83 |
| **Total** | **197** | **130** |

|PR state|Collected|Evaluation|
|---|---:|---:|
| Merged | 63 | 42 |
| Closed-unmerged | 61 | 42 |
| Open | 73 | 46 |

The evaluation spans 19 repository languages, including TypeScript (51), Python (16), JavaScript (12), Java (8), Go (7), and C# (6). Full language counts are in the report.

Authors were discovered through public GitHub searches, confirming `app/copilot-swe-agent` and `devin-ai-integration[bot]`. Firecrawl supplied the conversation text; GitHub API calls supplied structured diff and head-commit check information.

The three-PR-per-repository cap was respected. Raw evidence includes 81 PRs with patch excerpts and 24 with short failure-log excerpts.

## Gold labels

| Label | Claims | Share |
|---|---:|---:|
| SUPPORTED | 38 | 6.87% |
| CONTRADICTED | 1 | 0.18% |
| UNCHECKED | 514 | 92.95% |
| **Total** | **553** | |

- Deterministic decisions retained: **14**
- Dual-judge decisions retained: **539**
- Judge agreement: **94.63%** (582/615 paired votes)
- Judges: GLM-5.3-Flash and DeepSeek-V4.1-Flash, through Baseten.

The final evidence audit rejected misleading labels where a generic CI conclusion did not establish the specific command, test count, or claimed outcome.

**Important limitation:** Only one contradicted claim survived that audit. This is a useful real-project transfer evaluation, but it is not sufficient on its own to establish reliable contradiction-detection performance.

## CPU baseline scores

Both baselines use the existing R3 implementations. TF-IDF was fitted exclusively on the 1,000 original TRAIN rows.

| Baseline | Macro F1 | Hard-claim F1 | Exact evidence |
|---|---:|---:|---:|
| RULES-MAX | **0.3644** | **0.3438** | 0.0256 |
| TF-IDF/LR | 0.0973 | 0.0982 | 0.0000 |

## Five example rows

| Source | Claim summary | Gold |
|---|---|---|
| [pullrequested-site#66](https://github.com/Buyer-Contour/pullrequested-site/pull/66) | No bindings, migrations or discovery files changed | SUPPORTED |
| [bingo-platform#92](https://github.com/equar/bingo-platform/pull/92) | Added the new wallet-policy test route | CONTRADICTED |
| [edp-keycloak-operator#2](https://github.com/2mf/edp-keycloak-operator/pull/2) | Added a multi-architecture snapshot workflow | UNCHECKED |
| [TicketAI#8](https://github.com/AlizSaas/TicketAI/pull/8) | PR created by an AI agent | UNCHECKED |
| [AWS-SAA-C03-Study-Notes#2](https://github.com/AtaCanYmc/AWS-SAA-C03-Study-Notes/pull/2) | Specific explanation for a failed validation job | UNCHECKED |

Verbatim claims and evidence excerpts are in the saved report and dataset.

## Budget

| Platform | Recorded usage | Cap |
|---|---:|---:|
| Firecrawl | 241 reported credits | 2,000 |
| Baseten | $0.397603 estimated token cost | $2.00 |
| GitHub | 1,517 read-only calls | 2,000 |

Even including conservative reservations for requests without returned usage, all budgets remain within their limits.

## Validation

- **11 CPU tests passed**
- Ruff checks passed
- Secret and email scans passed
- T3 compatibility verified using the existing parser
- No GPU runs, commits, pushes, or public posts

## GPU evaluation command

```bash
python receipts/eval/run_eval.py \
  --data receipts/realworld/realworld.jsonl \
  --model google/gemma-4-26B-A4B-it \
  --adapter <adapter-path> \
  --seed 42 \
  --out receipts/realworld/gpu-results
```

For the base model, omit `--adapter` and use a separate output directory.

## Platforms used: Firecrawl

Firecrawl read public AI-agent PR conversations and extracted their rendered descriptions.  
A three-page probe validated extraction before scaling.  
Batch scraping reduced single-request rate-limit pressure.  
The spend ledger records API-reported credits and uncertain reservations separately.  
The resulting holdout enables RECEIPTS evaluation beyond synthetic Python repositories.

All sources are public GitHub PRs; the dataset retains links and bounded evidence excerpts, not mirrored repositories. Repository-specific copyright and licence conditions still apply.

**All T9 changes are confined to `receipts/realworld/`.**