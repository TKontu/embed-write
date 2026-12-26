# D-201 / D-202 Public-Only Dual-Teacher Labelling Report (`R313/A814`)

> **Basis & Provenance:** **LLM-built / public-only provisional** (`expert_count = 0`, `$0.00` USD cloud spend, offline local models only per `I9`, `private_data_used = false`, `ood_eval_doc_overlap = 0`). Unwired in product code by design; changes zero flags, gates, or defaults (`I6`). Zero raw corpus prose appears in this report.

## 1. Purpose & Decision Authority

- **Decisions:** `D-201` (public-only `ModernBERT-large` 9-head HF checkpoint trained strictly on verified open-license arXiv + Project Gutenberg papers, zero private data/paths/IDs), `D-202` (`R313/A813` Apache-2.0 teacher screen concluded `gemma_fallback`, so per `D-202` item 3 we ran **`gemma-26b` + `qwen3.8-27b-hq`** in parallel and will bundle Gemma `NOTICE`/Terms in the downstream HF package), `D-161` (wording M 8-role scheme + `other` + 8 trained marks), `D-196` (plain `$GQ_MODEL`), `D-089` (in-lease conditional unload), `D-069`/`D-081` (`gq` leases + math thread caps).
- **Pipeline:** `experiments/d201_public_dual_teacher_label.py` (`freeze`, `label`, `build-table`), offline unit tests in `tests/test_d201_public_dual_teacher_label.py`.
- **Output directory (gitignored, mode `0o600`):** `/work/embed-write/output/d201-public-labels-r313/`.

## 2. Corpus, Stratification & Strict Isolation

- **Input corpus ONLY:** `/work/embed-write/output/public-mv127/sections.jsonl` + `manifest.json` (`80` verified open-license documents; sentences re-segmented with `service.segment.segment_sentences`, deterministic `seed = 20261226`).
- **Disjointness verified:** `0` document-ID overlap against `/work/embed-write/output/public-ood-eval/sections.jsonl` (`40` held-out evaluation documents checked).
- **Zero private contamination:** `0` private Discovery documents, `0` `test_half` / `MV-33` paths or IDs; all `80` documents passed strict open-license verification.

| Metric | Value |
| --- | ---: |
| Documents (`n_docs`) | 80 |
| Selected complete sections (`n_sections`) | 251 |
| Unique labelled sentences (`n_sentences`) | 5,664 |
| Sentences per document (min / median / max) | 60 / 70 / 113 |
| `train` split (docs / sections / sentences) | 72 / 225 / 5,065 |
| `cal_val` split (docs / sections / sentences) | 8 / 26 / 599 |
| Self-repeat subset (chunks / sentences) | 8 / 80 |
| Jobs per reader (`main` + `repeat`) | 6,138 (6,066 + 72) |
| Held-out `public-ood-eval` doc overlap | 0 / 40 |

### License Breakdown (`80` documents)

| License | Documents |
| --- | ---: |
| `CC BY 4.0` | 58 |
| `CC BY-SA 4.0` | 2 |
| `Public Domain (Project Gutenberg)` | 20 |

### Stratum Breakdown (`8` strata, `10` docs each; `9` `train` + `1` `cal_val`)

| Stratum | Documents | Sentences |
| --- | ---: | ---: |
| `arxiv_cs` | 10 | 656 |
| `arxiv_econ_soc` | 10 | 734 |
| `arxiv_eess` | 10 | 693 |
| `arxiv_physics` | 10 | 779 |
| `arxiv_qbio` | 10 | 699 |
| `arxiv_stat` | 10 | 712 |
| `gutenberg_essays_humanities` | 10 | 705 |
| `gutenberg_social_treatises` | 10 | 686 |

## 3. Compute Leases, Thread Caps & Unload Outcomes (`D-069`, `D-081`, `D-089`, `D-196`)

Both teachers ran concurrently on the two RTX 3090s using plain model claims (`$GQ_MODEL`) and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`:

| Reader | Claim | `$GQ_MODEL` | `gq` Lease ID | Wall Time | `scripts/llm_unload.py` Outcome |
| --- | --- | --- | --- | ---: | --- |
| `gemma26b` | `llm=gemma-26b` | `gemma-26b` | `0709dd88e3` | `1h09m47s` | `unloaded: c2.gemma-26b` |
| `qwen27b` | `llm=qwen3.8-27b-hq` | `qwen3.8-27b-hq` | `35c47f0548` | `3h26m23s` | `left loaded: 2 leases name qwen3.8-27b-hq (own 1)` (respected active sibling lease) |

## 4. Per-Reader Validity & Self-Consistency

| Reader | Jobs OK / Total | Parse Error Rate | Total Request Time (s) | `s / sent` | Role Answered | Mark Answered Range | Role Repeat-Same (`n=80`) | Mark Repeat-Same Range (`n=80`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma26b` | 6,127 / 6,138 | 0.001792 | 3,406.559 | 0.6014 | 1.000000 (5,664/5,664) | 0.996822 – 0.999647 | 0.912500 | 0.974684 – 1.000000 |
| `qwen27b` | 6,122 / 6,138 | 0.002607 | 11,454.064 | 2.0223 | 0.992055 (5,619/5,664) | 0.999647 – 1.000000 | 1.000000 | 1.000000 – 1.000000 |

## 5. Dual-Teacher Agreement (`gemma-26b` vs `qwen3.8-27b-hq`)

All confidence intervals are 95% document-cluster bootstrap CIs (`2,000` draws, stratified by `source`, `seed = 20261227`).

### Role Head (Wording M: 8 D-161 Roles + `other`)

- **Overall Cohen's $\kappa$:** `0.650521` (95% CI `[0.626730, 0.673268]`)
- **Raw agreement:** `0.700481` (`n_both_answered = 5,619`)
- **Cell states (`n = 5,664`):** `agreed = 3,936`, `split = 1,683`, `none = 45`

| Role | `gemma26b` Count | `qwen27b` Count | Agreed Count | Cohen's $\kappa$ | 95% Doc-Bootstrap CI |
| --- | ---: | ---: | ---: | ---: | --- |
| `other` | 186 | 144 | 124 | 0.744123 | `[0.475893, 0.858444]` |
| `propose_or_recommend` | 135 | 282 | 122 | 0.575796 | `[0.505993, 0.639928]` |
| `state_limitation_or_caveat` | 303 | 499 | 247 | 0.589221 | `[0.534463, 0.643249]` |
| `compare_or_contrast` | 392 | 323 | 220 | 0.592374 | `[0.545217, 0.637052]` |
| `define_or_classify` | 481 | 590 | 370 | 0.662540 | `[0.623276, 0.701064]` |
| `describe_method_or_procedure` | 899 | 1,131 | 791 | 0.731934 | `[0.698786, 0.761149]` |
| `report_finding_or_observation` | 928 | 1,029 | 690 | 0.647032 | `[0.610438, 0.681726]` |
| `explain_mechanism_or_cause` | 882 | 718 | 561 | 0.657682 | `[0.617456, 0.694615]` |
| `provide_background_or_context` | 1,458 | 903 | 811 | 0.614953 | `[0.575342, 0.650690]` |

### Eight Binary Mark Heads (`7` `PASSING_MARKS` + `states_own_conclusion`)

| Mark | `n_both` | Raw Agree | Cohen's $\kappa$ | 95% Doc-Bootstrap CI | `gemma26b` Pos Rate | `qwen27b` Pos Rate | Agreed Pos Rate | `both_yes` / `both_no` / `split` / `none` |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| `hedged` | 5,647 | 0.961218 | 0.723939 | `[0.666789, 0.773838]` | 0.092084 | 0.059322 | 0.058585 | 318 / 5,110 / 219 / 17 |
| `cites_source` | 5,659 | 0.980385 | 0.919867 | `[0.896957, 0.938819]` | 0.150177 | 0.135087 | 0.135544 | 752 / 4,796 / 111 / 5 |
| `quantified` | 5,657 | 0.963231 | 0.829107 | `[0.792075, 0.858692]` | 0.136998 | 0.107698 | 0.107910 | 588 / 4,861 / 208 / 7 |
| `evaluative` | 5,655 | 0.896905 | 0.621121 | `[0.577289, 0.661152]` | 0.202404 | 0.117096 | 0.120662 | 612 / 4,460 / 583 / 9 |
| `comparative_or_contrastive` | 5,660 | 0.909364 | 0.586934 | `[0.544036, 0.627464]` | 0.162487 | 0.084246 | 0.085875 | 442 / 4,705 / 513 / 4 |
| `causal_or_explanatory` | 5,653 | 0.868565 | 0.644601 | `[0.619181, 0.669451]` | 0.287989 | 0.192831 | 0.201222 | 988 / 3,922 / 743 / 11 |
| `signposting_or_metadiscourse` | 5,660 | 0.954594 | 0.819763 | `[0.790742, 0.848989]` | 0.159364 | 0.135770 | 0.130853 | 707 / 4,696 / 257 / 4 |
| `states_own_conclusion` | 5,645 | 0.852613 | 0.672391 | `[0.638193, 0.702467]` | 0.387000 | 0.277640 | 0.303761 | 1,462 / 3,351 / 832 / 19 |

## 6. Artifact Digests for Downstream `ModernBERT-large` Training Lane

All artifacts live under `/work/embed-write/output/d201-public-labels-r313/` (mode `0o600`, gitignored):

| Artifact | SHA-256 |
| --- | --- |
| `table-public-train.jsonl` | `1f7c415dbe7af515c6f747b9c85e51a587ccbe93f9867bd458553340b25a28ae` |
| `sections-selected.jsonl` | `7f510ff5b9e4f57b5383e725e3746d654baaa0bdf67d9dcd3cc57effdcc7d834` |
| `sample.json` | `07454b3db9afb16b202cfc591051533870ce29c72d1d29ecd2dcc7b6ce665fb7` |

## 7. Residuals & Downstream Notes

- **Basis:** LLM-built / public-only provisional (`expert_count = 0`, `$0.00` USD cloud spend). Not an expert validation or gate pass.
- **License notice:** Because `gemma-26b` served as one of the two teachers per `D-202` item 3 (`gemma_fallback`), the downstream Hugging Face checkpoint package must bundle the Gemma `NOTICE` / Terms of Use alongside the model card.
- **Unwired by design:** `experiments/d201_public_dual_teacher_label.py` is a standalone CLI experiment script and is not imported by product code.
