# OOD-01 · D-116 Cross-Domain Public OOD Evaluation of Audited `5×` `MV-84`: Step 2b Results

> **Disclaimer (D-116, D-112, D-110, D-034, D-039):** This is a strictly **LLM-built / provisional** cross-domain public out-of-distribution (OOD) evaluation of D-023-audited **`5×` `MV-84`** (`ModernBERT-large` `395M`, 5 folds × 3 seeds = 15 checkpoints; PR #1549). The evaluation pool uses **exclusively verified permissive-license arXiv papers (`CC BY 4.0` / `CC BY-SA 4.0`) and US public-domain Project Gutenberg non-fiction prose** stored strictly separate from the private corpus under gitignored `/work/embed-write/output/public-ood-eval/`. The locked private `test_half` and `input/` are **completely untouched** (zero overlap, zero reads). This is **NOT** a gate pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.

- **Row & lane:** `OOD-01` Step 2b of `docs/todo-01-experiments.md` (authorized by **D-116** in `docs/decisions.md`, 2026-12-16), lane `R313/A492`, executing the D-034-approved Step 1b freeze (`PR #1566`, merge `2b173f6a3a2892cdb3f6e2091b919d7bd6736be0`, strong-model D-034 review `ready-with-nits` `issuecomment-7785517587`, `0` blocking, `0` material) on the 6 preserved `R313/A483` raw Step-2 files.
- **Step 2b cost & purity:** Pure CPU (`$0.00` USD cloud spend, `0` LLM calls, `0` GPU runs); zero edits to any frozen Step 1 / Step 1b code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, or preserved raw Step-2 artifacts.
- **Population & basis:** `40` public documents across `8` domain strata (`30` `stem_arxiv` + `10` `gutenberg_prose`), `433` body sections, `259` non-overlapping stretches, `3,360` eval sentences (`420` per domain; `2,520` `stem_arxiv`, `840` `gutenberg_prose`), `30`-chunk (`204`-sentence) intra-reader relabel subset. Reference labels are **LLM-built** dual-teacher consensus between `c0.gemma-26b` (Reader A) and `c2.qwen3.8-27b-hq` (Reader B) under the verbatim D-112 v3 scheme. Uncertainty intervals are `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOTSTRAP_SEED = 116100`, linear quantiles `[0.025, 0.975]`).
- **Artifacts (`gitignored`):** `/work/embed-write/output/public-ood-eval/table_compat.jsonl` and `/work/embed-write/output/public-ood-eval/results.json`.

## Pre-Registered Verdicts (All 4 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `ood_teacher_agreement_verdict` | **`ood_teachers_reliable`** | `teacher_role_kappa = 0.5991`, `ci_lo = 0.5626` (`>= 0.50`), `outside_rate = 0.0266` (`<= 0.15`) | `teacher_role_kappa_ci_lo >= 0.50 and outside_rate <= 0.15` |
| `ood_role_generalization_verdict` | **`strong_ood_generalization`** | `mv84_role_kappa = 0.7337` (`>= 0.65`), `ci_lo = 0.7049` (`>= 0.60`) | `mv84_role_kappa >= 0.65 and mv84_role_kappa_ci_lo >= 0.60` |
| `ood_marks_generalization_verdict` | **`all_7_passing_marks_generalize`** | All `7/7` passing marks have `kappa_050 >= 0.60` (range `0.7756`–`0.8951`; `kappa_t_in_domain` range `0.7616`–`0.9208`) | `all(kappa_050 >= 0.60 for m in PASSING_MARKS)` |
| `ood_stem_vs_prose_gap_verdict` | **`stem_vs_prose_gap_uncertain`** | `gutenberg_role_kappa = 0.6509` (`>= 0.55`), `stem_minus_prose = +0.1008`, 95% CI `[+0.0233, +0.1870]` (`ci_hi = 0.1870 > 0.15`, `ci_lo = 0.0233 <= 0.10`) | Neither `transfers_across_stem_and_prose` (`ci_hi <= 0.15`) nor `stem_only_prose_degrades` (`ci_lo > 0.10` or `gutenberg < 0.50`) holds |

## Dual-Teacher Coverage (`coverage` Block, `MIN_TEACHER_COVERAGE = 0.95`)

| Field | Value | Notes |
| --- | ---: | --- |
| `n_eval_total` (`n_eval_sentences`) | `3,360` | 40 docs × 84 sentences; 1:1 aligned with `mv84_predictions.npz` |
| `n_reader_a_ok` | `3,342` | 495/500 `status == "ok"` chunks (`c0.gemma-26b`) |
| `n_reader_b_ok` | `3,340` | 495/500 `status == "ok"` chunks (`c2.qwen3.8-27b-hq`) |
| `n_complete` (`n_both_ok`) | `3,322` | Both readers `status == "ok"` (0 overlap among partial chunks) |
| `n_missing_A` (`n_missing_a`) | `18` | 5 deterministic `status == "partial"` chunks (`finish_reason="stop"`, `cut=False`) |
| `n_missing_B` (`n_missing_b`) | `20` | 5 deterministic `status == "partial"` chunks (`finish_reason="stop"`, `cut=False`) |
| `n_missing_any` | `38` | `1.13%` of eval sentences (excluded from agreement/eval via `complete_mask`, never cherry-picked) |
| `teacher_coverage` | `0.9887` (`98.87%`) | `3,322 / 3,360`, exceeding `min_teacher_coverage = 0.95` |
| `min_teacher_coverage` | `0.9500` (`95.00%`) | Frozen in Step 1b (`freeze.json` + preregistration record), verified fail-closed |

## Role Classification: Overall, Super-Domain, and 8-Domain Breakdown

Basis: LLM-built dual-teacher consensus (`c0.gemma-26b` ∩ `c2.qwen3.8-27b-hq`) over `n_complete` sentences; `MV-84` zero-shot evaluated on dual-teacher agreed-role sentences (`n_agreed = 2,171` overall = `65.35%` of `3,322` complete sentences) using the 15-checkpoint mean ensemble (`5` folds × `3` seeds) alongside the fold-0 3-seed diagnostic.

### Overall & Super-Domain Summary

| Stratum | `n_sents` | `n_complete` | Coverage | Teacher Role κ | Outside Rate | `n_agreed` | MV-84 15-Model Role κ | MV-84 Role Acc | Fold-0 3-Seed κ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (40 docs)** | **3,360** | **3,322** | **98.87%** | **0.5991** `[0.5626, 0.6319]` | **2.66%** | **2,171** | **0.7337** `[0.7049, 0.7596]` | **77.38%** | **0.7228** |
| `stem_arxiv` (30 docs) | 2,520 | 2,492 | 98.89% | 0.6168 | 2.49% | 1,672 | 0.7517 | 79.07% | — |
| `gutenberg_prose` (10 docs) | 840 | 830 | 98.81% | 0.5229 | 3.19% | 499 | 0.6509 | 71.74% | — |
| **`stem_minus_prose` gap** | — | — | — | `+0.0939` | `-0.70 pp` | — | **`+0.1008`** `[+0.0233, +0.1870]` | `+7.32 pp` | — |

- **15-model ensemble vs fold-0 3-seed diagnostic:** Overall 15-model `role_kappa = 0.7337` outperforms fold-0 3-seed `0.7228` by **`+0.0109`** κ (winning on `6/8` domains; fold-0 edges out 15-model slightly on `arxiv_physics` `+0.0048` and `gutenberg_essays_humanities` `+0.0070`).
- **STEM vs prose interpretation:** `MV-84` achieves `0.6509` role κ on Project Gutenberg non-fiction prose (`gutenberg_essays_humanities = 0.6335`, `gutenberg_social_treatises = 0.6612`), well above the `0.55` prose floor, while `stem_arxiv` reaches `0.7517`. Because the whole-document cluster bootstrap 95% CI on `stem_minus_prose` (`[+0.0233, +0.1870]`, `2,000` valid draws) excludes `0` on the low end (`+0.0233`) and crosses `0.15` on the high end (`+0.1870`), the pre-registered verdict is **`stem_vs_prose_gap_uncertain`**: prose transfer is substantial (`0.6509`), yet a real STEM-over-prose advantage (`~0.10` κ) exists and cannot be bounded below `0.15` with 10 Gutenberg documents.

### Per-Domain Breakdown (8 Strata, 5 Docs / 420 Eval Sentences Each)

| Domain Stratum | Super-Domain | `n_complete` | Coverage | Teacher Role κ | Outside Rate | `n_agreed` | MV-84 15-Model κ | MV-84 Acc | Fold-0 3-Seed κ | Ensemble Gain (15m − f0) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arxiv_cs` | `stem_arxiv` | 409 | 97.38% | 0.6394 | 0.98% | 285 | 0.7588 | 80.00% | 0.7288 | `+0.0300` |
| `arxiv_physics` | `stem_arxiv` | 418 | 99.52% | 0.6404 | 1.20% | 291 | 0.7098 | 75.95% | 0.7146 | `-0.0048` |
| `arxiv_eess` | `stem_arxiv` | 420 | 100.00% | 0.6220 | 5.12% | 285 | 0.7629 | 80.35% | 0.7508 | `+0.0121` |
| `arxiv_qbio` | `stem_arxiv` | 415 | 98.81% | 0.5347 | 5.90% | 247 | 0.7552 | 79.35% | 0.7266 | `+0.0286` |
| `arxiv_stat` | `stem_arxiv` | 410 | 97.62% | 0.5614 | 0.61% | 254 | 0.7617 | 79.53% | 0.7570 | `+0.0046` |
| `arxiv_econ_soc` | `stem_arxiv` | 420 | 100.00% | 0.6846 | 1.07% | 310 | 0.7449 | 79.35% | 0.7402 | `+0.0047` |
| `gutenberg_essays_humanities` | `gutenberg_prose` | 410 | 97.62% | 0.4804 | 3.90% | 230 | 0.6335 | 70.43% | 0.6405 | `-0.0070` |
| `gutenberg_social_treatises` | `gutenberg_prose` | 420 | 100.00% | 0.5634 | 2.50% | 269 | 0.6612 | 72.86% | 0.6423 | `+0.0189` |

## Dual-Teacher Reliability: Inter-Reader Marks, Unsure Rates & Intra-Reader Relabel

### Inter-Reader Mark Agreement & Unsure Rates (`n_complete = 3,322`, `n_missing_teacher = 38`)

| Mark | Tier | Teacher κ | `n_decisive` | `n_unsure_any` | Unsure Rate (per-label) | Unsure Rate (any-reader) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `hedged` | Passing (7) | 0.7420 | 3,319 | 3 | 0.045% | 0.090% |
| `cites_source` | Passing (7) | 0.8869 | 3,322 | 0 | 0.000% | 0.000% |
| `quantified` | Passing (7) | 0.8524 | 3,315 | 7 | 0.105% | 0.211% |
| `evaluative` | Passing (7) | 0.5972 | 3,316 | 6 | 0.090% | 0.181% |
| `comparative_or_contrastive` | Passing (7) | 0.5977 | 3,321 | 1 | 0.015% | 0.030% |
| `causal_or_explanatory` | Passing (7) | 0.6442 | 3,316 | 6 | 0.090% | 0.181% |
| `signposting_or_metadiscourse` | Passing (7) | 0.7904 | 3,322 | 0 | 0.000% | 0.000% |
| `boosted` | **Rare (2)** | 0.4618 | 3,321 | 1 | 0.015% | 0.030% |
| `scope_or_limitation` | **Rare (2)** | 0.4420 | 3,321 | 1 | 0.015% | 0.030% |

### Intra-Reader Relabel Reliability (`30` Stratified Chunks, `n_matched = 204` Sentences, `RELABEL_SEED = 116050`)

Both local teachers are highly deterministic on re-labelling (`temperature = 0`):

- **Reader A (`c0.gemma-26b`):** `present = true`, `n_matched = 204`, `role_exact_match = 0.9853` (`98.53%`), `role_kappa = 0.9828`.
- **Reader B (`c2.qwen3.8-27b-hq`):** `present = true`, `n_matched = 204`, `role_exact_match = 0.9951` (`99.51%`), `role_kappa = 0.9943`.

| Mark | Reader A `n_decisive` | Reader A Unsure | Reader A Exact | Reader A κ | Reader B `n_decisive` | Reader B Unsure | Reader B Exact | Reader B κ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hedged` | 204 | 0.00% | 99.51% | 0.9448 | 204 | 0.00% | 100.00% | 1.0000 |
| `boosted` | 204 | 0.00% | 100.00% | 1.0000 | 204 | 0.00% | 100.00% | 1.0000 |
| `cites_source` | 204 | 0.00% | 100.00% | 1.0000 | 204 | 0.00% | 100.00% | 1.0000 |
| `quantified` | 204 | 0.00% | 99.51% | 0.9703 | 204 | 0.00% | 100.00% | 1.0000 |
| `evaluative` | 203 | 0.49% | 96.55% | 0.8831 | 204 | 0.00% | 100.00% | 1.0000 |
| `comparative_or_contrastive` | 204 | 0.00% | 100.00% | 1.0000 | 204 | 0.00% | 100.00% | 1.0000 |
| `scope_or_limitation` | 204 | 0.00% | 99.51% | 0.9629 | 204 | 0.00% | 100.00% | 1.0000 |
| `causal_or_explanatory` | 203 | 0.49% | 100.00% | 1.0000 | 204 | 0.00% | 100.00% | 1.0000 |
| `signposting_or_metadiscourse` | 204 | 0.00% | 100.00% | 1.0000 | 204 | 0.00% | 100.00% | 1.0000 |

## Zero-Shot `MV-84` Evaluation on All 9 Marks (15-Model Ensemble)

Basis: dual-teacher decisive agreed labels per mark (`n_agreed`); `t_in_domain` frozen from `mv90-r313/results.json` (`zero` OOD threshold tuning); `2,000`-draw whole-document cluster bootstrap 95% CIs on `kappa_050`.

| Mark | Tier | `n_agreed` | `n_pos` | Pos Rate | `t_in_domain` | `kappa_050` | `kappa_050` 95% CI | `kappa_t_in_domain` | PR-AUC | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `cites_source` | Passing (7) | 3,231 | 422 | 13.06% | 0.275 | **0.8951** | `[0.8455, 0.9344]` | 0.9208 | 0.9673 | 0.9914 |
| `hedged` | Passing (7) | 3,196 | 196 | 6.13% | 0.300 | **0.8699** | `[0.8306, 0.9044]` | 0.8910 | 0.9661 | 0.9927 |
| `quantified` | Passing (7) | 3,231 | 272 | 8.42% | 0.350 | **0.8629** | `[0.7963, 0.9040]` | 0.8414 | 0.9626 | 0.9952 |
| `signposting_or_metadiscourse` | Passing (7) | 3,128 | 458 | 14.64% | 0.325 | **0.8461** | `[0.8123, 0.8746]` | 0.8538 | 0.9482 | 0.9875 |
| `comparative_or_contrastive` | Passing (7) | 3,024 | 268 | 8.86% | 0.275 | **0.8078** | `[0.7626, 0.8463]` | 0.8045 | 0.9182 | 0.9878 |
| `evaluative` | Passing (7) | 2,916 | 395 | 13.55% | 0.350 | **0.7838** | `[0.7303, 0.8290]` | 0.8059 | 0.9235 | 0.9834 |
| `causal_or_explanatory` | Passing (7) | 2,889 | 561 | 19.42% | 0.375 | **0.7756** | `[0.7420, 0.8079]` | 0.7616 | 0.9052 | 0.9706 |
| `scope_or_limitation` | **Rare (2)** | 3,155 | 72 | **2.28%** | 0.125 | **0.4216** | `[0.2880, 0.5553]` | 0.4658 | 0.5366 | 0.9607 |
| `boosted` | **Rare (2)** | 3,271 | 22 | **0.67%** | 0.450 | **0.2181** | `[-0.0024, 0.4058]` | 0.3119 | 0.3502 | 0.9925 |

- **Passing 7 marks:** Every one of the 7 passing marks clears `0.60` by a wide margin (`0.7756`–`0.8951` at `0.50`, with all 7 lower 95% CI bounds `>= 0.7303`, PR-AUC `0.9052`–`0.9673`, ROC-AUC `0.9706`–`0.9952`). Applying frozen in-domain thresholds (`t_in_domain`) improves 4 of 7 passing marks (`cites_source`, `hedged`, `evaluative`, `signposting_or_metadiscourse`) and slightly lowers 3 (`quantified`, `comparative_or_contrastive`, `causal_or_explanatory`), with all 7 remaining `>= 0.7616`.
- **Rare marks (`boosted` & `scope_or_limitation`):** Both remain strongly class-imbalanced (`0.67%` and `2.28%` positive rate) and have lower teacher agreement (`0.4618` and `0.4420`). Their ranking separation is high (`ROC-AUC = 0.9925` for `boosted`, `0.9607` for `scope_or_limitation`), but precision-recall and thresholded κ are weak (`PR-AUC = 0.3502` / `0.5366`, `kappa_050 = 0.2181` / `0.4216`, `kappa_t_in_domain = 0.3119` / `0.4658`), mirroring in-domain behavior and confirming that these two rare marks are not reliable at default operating thresholds on OOD text.

## `max_prob` Error-Detection & Selective Triage (`triage`)

Basis: `MV-84` 15-model ensemble `max_prob` over `n_agreed = 2,171` dual-teacher agreed-role sentences (overall error rate `1 - 0.7738 = 22.62%`, overall role κ `0.7337`).

| Metric | Value | Notes |
| --- | ---: | --- |
| `error_auroc` | **0.8134** | AUROC of `1 - max_prob` for detecting MV-84 role errors on OOD agreed sentences |
| `cov_070.n_accepted` | **1,520** | `70.01%` of `2,171` agreed sentences accepted by highest `max_prob` |
| `cov_070.accepted_err` | **11.58%** (`0.1158`) | Error rate drops nearly in half from `22.62%` overall (`-11.04 pp`) |
| `cov_070.accepted_kappa` | **0.8616** | Role κ rises `+0.1278` from `0.7337` overall to `0.8616` on the accepted 70% slice |

## Compute & `gq` Lease Provenance (D-069, D-081, D-089)

### Step 1 & Step 1b Freeze Provenance (`A479`, `A489`)

| Stage / Lane | `gq` Lease ID | Claim / Thread Cap | Outcome |
| --- | --- | --- | --- |
| Step 1 `rebuild-sections` (`R313/A479-2`) | `0c8c0ea621` | `cpu:2`, cap `2` | `ok` |
| Step 1 `freeze` + `verify-freeze` (`R313/A479-2`) | `cd178a2000` | `cpu:2`, cap `2` | `ok = true` |
| Step 1b `freeze --pin-step2-raw` (`R313/A489`) | `267a7f3a8a` | `cpu:2`, cap `2` | `ok`, pinned 6 raw Step-2 files |
| Step 1b head `verify-freeze` (`R313/A489`) | `77f6494767` | `cpu:2`, cap `2` | `ok = true` |

### Step 2 Raw Collection Provenance (`R313/A483`)

| Stage | `gq` Lease ID | Claim | Outcome |
| --- | --- | --- | --- |
| Premise `verify-freeze` | `23e7a0bff8` | `cpu:2`, cap `2` | `ok = true` |
| Track C zero-shot `MV-84` 15-ckpt `score` | `4c090d81f8` | `gpu.3090:8GB cpu:2` | `ok` (`215.84 s`, `15/15` ckpts, `3,360` sents) |
| Track A Reader A (`c0.gemma-26b`) main + relabel | `d872063404` | `llm=c0.gemma-26b` | `495/500` ok + `5` partial; `30/30` relabel ok (`43m`) |
| Track A Reader A D-089 unload (post-main) | `f2d5ae895f` | `llm=c0.gemma-26b` | left loaded (`2` leases named `c0.gemma-26b`) |
| Track A Reader A clean retry | `ab8fab369b` | `llm=c0.gemma-26b` | same `5` partial deterministically at `temp=0` (`24 s`) |
| Track A Reader A D-089 unload (post-retry) | `52de9a231b` | `llm=c0.gemma-26b` | left loaded (`2` leases named `c0.gemma-26b`) |
| Track B Reader B unprefixed attempt (rejected) | `5b3290c0d1` | `llm=qwen3.8-27b-hq` | rejected by frozen `LOCAL_CARD_RE` (`^c[02]\.`) |
| Track B Reader B (`c2.qwen3.8-27b-hq`) main + relabel | `bf711d1a4e` | `llm=c2.qwen3.8-27b-hq` | `495/500` ok + `5` partial; `30/30` relabel ok (`2h13m`) |
| Track B Reader B D-089 unload (post-main) | `825f323fb3` | `llm=c2.qwen3.8-27b-hq` | left loaded (`2` leases named `c2.qwen3.8-27b-hq`) |
| Track B Reader B clean retry | `8893fab964` | `llm=c2.qwen3.8-27b-hq` | same `5` partial deterministically at `temp=0` (`54 s`) |
| Track B Reader B D-089 unload (post-retry) | `f981e5667c` | `llm=c2.qwen3.8-27b-hq` | left loaded (`2` leases named `c2.qwen3.8-27b-hq`) |

### Step 2b Pure-CPU Evaluation Provenance (`R313/A492`)

| Stage | `gq` Lease ID | Claim / Thread Cap | Duration | Outcome |
| --- | --- | --- | ---: | --- |
| `verify-freeze` | `97fc7d0ed2` | `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2` | `20 s` | `exit 0`, `ok = true` |
| `build-table` | `050872e96b` | `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2` | `22 s` | `exit 0`, `ok = true`, `n_both_ok = 3,322/3,360` (`0.9887`) |
| `evaluate` | `e45cb1aa52` | `cpu:4`, `OPENBLAS/OMP/MKL_NUM_THREADS=4` | `25 s` | `exit 0`, `results.json` written, `4/4` verdicts computed |

## SHA-256 Artifact Manifest (Step 1 + Step 1b + Step 2 + Step 2b)

| Stage | File | SHA-256 |
| --- | --- | --- |
| Step 1 (gitignored) | `/work/embed-write/output/public-ood-eval/manifest.json` | `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61` |
| Step 1 (gitignored) | `/work/embed-write/output/public-ood-eval/sections.jsonl` | `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc` |
| Step 1 (gitignored) | `/work/embed-write/output/public-ood-eval/eval_plan.json` | `b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d` |
| Step 1 (historical) | Original Step-1 `freeze.json` (superseded by Step 1b) | `f9977c74625796bddf25eae2323522898666be8efcb3f990b030a30a627f8c38` |
| Step 1b (gitignored) | `/work/embed-write/output/public-ood-eval/freeze.json` | `495649f3ba97fbbb4a11300bc5fa1f9e7dbf3bbb760d69084db2e5fadde1ce6f` |
| Step 1b (tracked) | `experiments/preregistration/d116_public_ood_eval.json` | `0f655944f682e26ac146c9926dd6d5e6cd4ee7629a117eea4f87a5a39c23b5d6` |
| Step 1b (tracked) | `experiments/d116_public_ood_eval.py` | `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2` |
| Step 1b (tracked) | `docs/discovery/d116-public-ood-eval-r313.md` | `5ea551280474d21328db167fdf18f024d2458702d29cbec2c26c1abcec519879` |
| Step 1b (external input) | `/work/embed-write/output/moves/mv90-r313/results.json` | `78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03` |
| Step 2 raw (gitignored, `A483`) | `/work/embed-write/output/public-ood-eval/labels_A.jsonl` | `9f03d5483097bb3dae5e7b006d9ea3cd493c84a9838067b0a9597d9710dc26cf` |
| Step 2 raw (gitignored, `A483`) | `/work/embed-write/output/public-ood-eval/relabel_A.jsonl` | `b64329b0e3d847c8aae3ca3ff154219a2eae7242e0db6bfe1b0db4d9d5970db1` |
| Step 2 raw (gitignored, `A483`) | `/work/embed-write/output/public-ood-eval/labels_B.jsonl` | `51f767ae8c46716be663e762181a10f901d5ff82fd2355bcc909b3d8a1634430` |
| Step 2 raw (gitignored, `A483`) | `/work/embed-write/output/public-ood-eval/relabel_B.jsonl` | `51edb5451f4d280b492ff0a4cffaaa388e66e6ce13bc36c8a5569fbaa3395ed9` |
| Step 2 raw (gitignored, `A483`) | `/work/embed-write/output/public-ood-eval/mv84_predictions.npz` | `f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927` |
| Step 2 raw (gitignored, `A483`) | `/work/embed-write/output/public-ood-eval/mv84_predictions.json` | `47571dcb6136b5396dc752a60c5b398252b20da9ffd2660690257dda3fb20b34` |
| Step 2b output (gitignored, `A492`) | `/work/embed-write/output/public-ood-eval/table_compat.jsonl` | `8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9` |
| Step 2b output (gitignored, `A492`) | `/work/embed-write/output/public-ood-eval/results.json` | `6211f5785c8ed02ef97be050d1bdd73a3eb81d508cdf9dd7fa4bac90f8c39927` |

## Residuals & Scope Boundaries

- **LLM-built / provisional only (D-116, D-110):** All reference labels in this report are LLM-built dual-teacher consensus (`c0.gemma-26b` + `c2.qwen3.8-27b-hq`), with zero human/expert annotation and zero operator judgment. This is not a gate pass and decides nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired by design:** `experiments/d116_public_ood_eval.py` remains CLI-only and unwired in product code.
- **Partial-chunk residual (`1.13%`):** `38/3,360` eval sentences (`10/500` deterministic `status == "partial"` chunks across both readers, `0` overlap) were excluded cleanly via `complete_mask` (`teacher_coverage = 0.9887 >= 0.95`), with zero cherry-picking of partial chunks.
- **Private corpus untouched:** Zero reads of `input/` or locked private `test_half`, and zero private corpus text, doc IDs, section IDs, or headings appear anywhere in this report or PR.
- **Pending D-023 clean-room audit:** Independent clean-room audit on this Step 2b PR is owned by the planner/reviewer lane before merge.
