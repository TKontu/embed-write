# D-192 Priority 1: Same-Section Natural Continuation vs Abstractive Paraphrase DeBERTa-NLI Contrast (`R313/A806`)

> **Basis & Status:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, zero private corpus text, zero `test_half`, not a gate verdict).** Per invariant `I6`, `DEFAULT_FLUFF_FLAG` (`contextual_density`) remains **OFF** and `analysis/signals.py` is unchanged.

## 1. Objective & Provenance

This pilot directly closes Residual #2 from `R313/A796` (`docs/discovery/d192-fluff-paraphrase-nli-pilot-r313.md`, `PR #1880`). `A796` showed `analysis.fluff_pacing.detect_fluff` (`contextual_restatement`) separates `40` local-LLM abstractive paraphrases (`gemma-26b-gguf`) from **cross-document** novel continuations at `AUROC = 0.99875` (`max novel entailment = 0.1641`), but noted that cross-document negatives are an easier contrast than **same-section natural continuations** (where `R313/A785` observed `4.64%` baseline firing at `>= 0.85`).

Using the **exact same `40` public open-license OOD-01 sections** and `40` accepted abstractive paraphrases from `R313/A796`, this study measures two harder same-section contrasts via live RTX 3090 batched `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` NLI:

- **Contrast A (paired next sentence):** `40` abstractive paraphrases vs the `39` actual natural sentences immediately following `anchor_node_id` in the same section (`1` of `40` sections had `anchor_node_id` as its final sentence, cleanly counted and excluded from the negative pool without fabrication).
- **Contrast B (full-section natural pool):** `40` abstractive paraphrases vs all `1,207` natural non-initial sentences across the full text of those `40` sections (`1,247` total sentences) evaluated through `detect_fluff` (`context_window=3`), yielding exact natural false-positive rates across `0.50`–`0.95`.

| Field | Value |
| --- | --- |
| Round / Assignment | `R313/A806` (`D-192` P1 / `LY-01`, `I4`, `I6`, `I8`, `I9`, `D-197`) |
| `gq` Lease ID | `ad6d111d88` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, `10m` est., `48s` wall / `41.1619 s` script) |
| GPU Device | `NVIDIA GeForce RTX 3090` |
| Batched NLI Scorer | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `batch_size=32`, `local_files_only=True`, `entail_label_index=0`) |
| Paraphrase Candidates Input | `/work/embed-write/output/d192-fluff-paraphrase-pilot-r313/candidates.jsonl` (`40 / 40` accepted, `0` verbatim, median token Jaccard `0.1897`, `34 / 40` `< 0.35`) |
| Candidates SHA-256 | `101ec6c901b4ca77ae27cd52545c8ba5bbcf6986ab312028b0f09354bd102830` |
| Public Text Input | `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`40` matched public OOD-01 sections streamed line-by-line, `use="main"`, `0` `test_half`, `0` private) |
| Public Text SHA-256 | `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7` |
| Summary Artifact (counts-only) | `/work/embed-write/output/d192-fluff-same-section-pilot-r313/summary.json` (`0o600`, zero raw text, gitignored) |
| Summary SHA-256 | `6081460dd6a66cad74ed9fc31c3a07d45468f23aa125c980d52c37b6c8203c66` |
| Protocol Parameters | `context_window=3`, `entailment_threshold=0.85`, `max_concrete_density=0.08`, `max_jaccard=0.85`, `low_jaccard_cutoff=0.35` |

### Runtime & Resource Profile

| Metric | Observed Value |
| --- | --- |
| NLI model load time (`local_files_only=True`) | `5.9081 s` |
| Total pilot elapsed time | `41.1619 s` (`48s` lease wall) |
| Peak PyTorch VRAM allocated | `2,130.38 MB` (`gq` GPU memory footprint: `1.8 / 24 GB`) |
| Total NLI pairs / batches scored | `1,678` pairs across `80` batched `score_batch` calls (`0` unbatched calls) |
| Batch latency (median / p95 / max) | `223.80 ms` / `805.02 ms` / `979.33 ms` |
| Section latency (median / p95 / max) | `229.00 ms` / `806.68 ms` / `1,007.58 ms` |

## 2. Side-by-Side Comparison: Same-Section Contrasts (`R313/A806`) vs Cross-Doc (`R313/A796`) & Baseline (`R313/A785`)

| Metric | Contrast A: Paired Next (`R313/A806`, `40` vs `39`) | Contrast B: Full-Section Pool (`R313/A806`, `40` vs `1,207`) | Cross-Doc Novel (`R313/A796`, `40` vs `40`) | Unperturbed Baseline (`R313/A785`, `<=12` sents, `431` pairs) |
| --- | ---: | ---: | ---: | ---: |
| Overall Mann-Whitney AUROC | **`0.991026`** (strictly paired: `0.990796`) | **`0.993020`** | `0.998750` | — |
| Low-Jaccard (`< 0.35`, `N=34`) AUROC | **`0.990196`** (strictly paired: `0.989899`) | **`0.992032`** | `0.998529` | — |
| Default (`0.85`) Paraphrase Recall (`TP / 40`) | `0.9500` (`38 / 40`) | `0.9500` (`38 / 40`) | `0.9500` (`38 / 40`) | — |
| Default (`0.85`) Natural FP Count / Rate | `2 / 39` (`5.13%`) | `50 / 1,207` (`4.14%`) | `0 / 40` (`0.00%`) | `20 / 431` (`4.64%`)\* |
| Default (`0.85`) Precision / F1 | `0.9500` / `0.9500` | `0.4318` / `0.5938` | `1.0000` / `0.9744` | — |
| Default (`0.85`) Specificity / Balanced Acc | `0.9487` / `0.9494` | `0.9586` / `0.9543` | `1.0000` / `0.9750` | `0.9536` / — |
| Negative `entailment_prob` (mean / median / p90 / p95 / max) | `0.0702` / `0.0014` / `0.0783` / `0.5053` / `0.9932` | `0.0767` / `0.0028` / `0.1743` / `0.7241` / `0.9981` | `0.0113` / `0.0039` / `0.0182` / `0.0256` / `0.1641` | `0.0772` / `0.0027` / `0.1382` / `0.7744` / `0.9973` |

\* Sanity cross-check: on the `first_12_sentences_subset` (`431` natural pairs) inside this run, `detect_fluff` produced the exact same `20 / 431` (`4.6404%`) firing rate and `mean=0.0773` / `p95=0.7744` / `max=0.9973` distribution observed in `R313/A785`. Across the full sections (`1,207` natural pairs), natural baseline firing at `>= 0.85` is slightly lower at `4.14%` (`50 / 1,207`).

## 3. Threshold Sensitivity Sweeps (`0.50`–`0.95`)

### Contrast A: Abstractive Paraphrases (`N=40`) vs Paired Same-Section Natural Next Sentences (`N=39`)

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | Balanced Acc | Natural FP Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 39 | 2 | 37 | 1 | 0.9512 | 0.9750 | 0.9630 | 0.9487 | 0.9619 | 5.13% |
| 0.55 | 39 | 2 | 37 | 1 | 0.9512 | 0.9750 | 0.9630 | 0.9487 | 0.9619 | 5.13% |
| 0.60 | 39 | 2 | 37 | 1 | 0.9512 | 0.9750 | 0.9630 | 0.9487 | 0.9619 | 5.13% |
| 0.65 | 39 | 2 | 37 | 1 | 0.9512 | 0.9750 | 0.9630 | 0.9487 | 0.9619 | 5.13% |
| 0.70 | 39 | 2 | 37 | 1 | 0.9512 | 0.9750 | 0.9630 | 0.9487 | 0.9619 | 5.13% |
| **0.75** | **39** | **2** | **37** | **1** | **0.9512** | **0.9750** | **0.9630** | **0.9487** | **0.9619** | **5.13%** |
| 0.80 | 38 | 2 | 37 | 2 | 0.9500 | 0.9500 | 0.9500 | 0.9487 | 0.9494 | 5.13% |
| **0.85** | **38** | **2** | **37** | **2** | **0.9500** | **0.9500** | **0.9500** | **0.9487** | **0.9494** | **5.13%** |
| **0.90** | **38** | **2** | **37** | **2** | **0.9500** | **0.9500** | **0.9500** | **0.9487** | **0.9494** | **5.13%** |
| 0.95 | 37 | 2 | 37 | 3 | 0.9487 | 0.9250 | 0.9367 | 0.9487 | 0.9369 | 5.13% |

Low-Jaccard (`< 0.35`, `N=34` vs `39`) Contrast A sweep: `0.50`–`0.75` gives `TP=33, FP=2, Recall=0.9706, F1=0.9565, Balanced Acc=0.9597`; `0.80`–`0.90` gives `TP=32, FP=2, Recall=0.9412, F1=0.9412, Balanced Acc=0.9449`; `0.95` gives `TP=31, FP=2, Recall=0.9118, F1=0.9254`.

### Contrast B: Abstractive Paraphrases (`N=40`) vs Full-Section Natural Continuation Pool (`N=1,207`)

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | Balanced Acc | Full-Section Natural FP Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 39 | 77 | 1,130 | 1 | 0.3362 | 0.9750 | 0.5000 | 0.9362 | 0.9556 | 6.38% |
| 0.55 | 39 | 76 | 1,131 | 1 | 0.3391 | 0.9750 | 0.5032 | 0.9370 | 0.9560 | 6.30% |
| 0.60 | 39 | 70 | 1,137 | 1 | 0.3578 | 0.9750 | 0.5235 | 0.9420 | 0.9585 | 5.80% |
| 0.65 | 39 | 68 | 1,139 | 1 | 0.3645 | 0.9750 | 0.5306 | 0.9437 | 0.9593 | 5.63% |
| 0.70 | 39 | 63 | 1,144 | 1 | 0.3824 | 0.9750 | 0.5493 | 0.9478 | 0.9614 | 5.22% |
| **0.75** | **39** | **57** | **1,150** | **1** | **0.4063** | **0.9750** | **0.5735** | **0.9528** | **0.9639** | **4.72%** |
| 0.80 | 38 | 54 | 1,153 | 2 | 0.4130 | 0.9500 | 0.5758 | 0.9553 | 0.9526 | 4.47% |
| **0.85** | **38** | **50** | **1,157** | **2** | **0.4318** | **0.9500** | **0.5938** | **0.9586** | **0.9543** | **4.14%** |
| **0.90** | **38** | **46** | **1,161** | **2** | **0.4524** | **0.9500** | **0.6129** | **0.9619** | **0.9559** | **3.81%** |
| 0.95 | 37 | 36 | 1,171 | 3 | 0.5068 | 0.9250 | 0.6549 | 0.9702 | 0.9476 | 2.98% |

Low-Jaccard (`< 0.35`, `N=34` vs `1,207`) Contrast B sweep: `0.75` gives `TP=33, FP=57, Recall=0.9706, FP Rate=4.72%, Balanced Acc=0.9617`; `0.85` gives `TP=32, FP=50, Recall=0.9412, FP Rate=4.14%, Balanced Acc=0.9499`; `0.90` gives `TP=32, FP=46, Recall=0.9412, FP Rate=3.81%, Balanced Acc=0.9515`; `0.95` gives `TP=31, FP=36, Recall=0.9118, FP Rate=2.98%`.

### Operating-Point Takeaway (`0.75` vs `0.85` vs `0.90`)

1. **Strong separability holds on the harder same-section task:** Moving from cross-document negatives (`AUROC = 0.99875`) to same-section natural continuations drops AUROC by only `-0.0077` (Contrast A: `0.991026`) and `-0.0057` (Contrast B: `0.993020`), with low-Jaccard (`< 0.35`) AUROC staying above `0.990` on both contrasts.
2. **Threshold `0.90` strictly dominates `0.85` on this public OOD-01 pool:** Raising the threshold from the current default `0.85` to `0.90` preserves identical paraphrase recall (`0.9500`, `38 / 40`) while trimming full-section natural FPs from `50 / 1,207` (`4.14%`) to `46 / 1,207` (`3.81%`), improving Contrast B precision (`0.4318 -> 0.4524`), F1 (`0.5938 -> 0.6129`), and balanced accuracy (`0.9543 -> 0.9559`).
3. **Threshold `0.75` vs `0.90`:** Lowering to `0.75` recovers `1` borderline paraphrase (`39 / 40`, `0.9750` recall, peak balanced accuracy `0.9639`) at the cost of `11` additional full-section natural FPs (`57 / 1,207`, `4.72%` vs `3.81%`). Because `DEFAULT_FLUFF_FLAG` remains OFF (`I6`) pending expert review, `0.90` (and `0.95`, `2.98%` natural FP at `0.9250` recall) should be the primary candidate thresholds presented to the expert alongside `0.85`.

## 4. Invariants Verified

- **`I4` (`DiagnosticSignal` metadata):** `i4_diagnostic_signal_metadata_valid = true` — all emitted `DiagnosticSignal` payloads carry valid `confidence`, `method_ref`, and `layer`.
- **`I6` (Default-OFF flag):** `DEFAULT_FLUFF_FLAG.enabled == False`; `analysis/signals.py` untouched (`6` registered kinds, `0` violations in `analysis.signal_gates`).
- **`I8` & `D-197` (Non-directive, zero aggregate terms):** `lint_non_directive_label` passed on `FLUFF_DISPLAY_NAME`, `DEFAULT_FLUFF_FLAG.kind`, `FLUFF_METHOD_REF`, and every emitted candidate/signal payload; zero `I8` banned terms in `summary.json`; `scripts/lint_no_aggregate.py` and `scripts/lint_levels.py` exited `0`.
- **`I9` (Offline & local-only):** Zero top-level `torch`, `transformers`, `onnxruntime`, or `numpy` imports; DeBERTa loaded with `local_files_only=True` and fail-fast `id2label` entailment check; `public.jsonl` streamed line-by-line keeping only the `40` target sections in memory; `$0.00` USD API spend; zero private corpus, `test_half`, annotation, or `.env` leakage; atomic `0o600` counts-only `summary.json`.

## 5. Residuals & Limits

1. **Provisional synthetic-perturbation basis (`expert_count = 0`):** This study uses public open-license OOD-01 documents and local-LLM synthetic paraphrases. It is **not** a gate verdict and does not pass `G-04` for `contextual_density`; `DEFAULT_FLUFF_FLAG` remains OFF until expert judgment is collected.
2. **Natural-pool "false positives" are unreviewed (`expert_count = 0`):** The `46`–`50` natural sentences firing at `0.85`–`0.90` (`3.81%`–`4.14%`) and the `2 / 39` paired next sentences firing at `>= 0.95` are treated conservatively as false positives, but some real scholarly sentences genuinely restate or summarize preceding sentences (e.g., recap/conclusion sentences). Only expert review can distinguish true natural restatements from unwanted NLI false positives.
3. **One section lacked a paired next sentence (`n_anchor_final_sentence = 1`):** In `1 / 40` sections, `anchor_node_id` was the final sentence of the section; it was cleanly counted and excluded from Contrast A's paired negative list (`N=39`), while all its non-initial sentences remained in Contrast B (`N=1,207`).
4. **In-CLI `gq_lease_id` field was `null` when `--lease-id` was not passed:** `gq run` prints the granted lease ID (`ad6d111d88`) to stderr without exporting `GQ_LEASE_ID` in the subprocess environment; the exact lease ID `ad6d111d88` is recorded here and in the assignment result JSON.

---

## 6. Paired `ModernBertFastPathScorer` `(role_label, active_marks)` Ablation (`R313/A849`)

> **Basis & Status:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, zero private corpus text, zero `test_half`, not a gate verdict).** Per invariant `I6`, `DEFAULT_FLUFF_FLAG` (`contextual_density`) remains **OFF** and `analysis/signals.py` is unchanged.

### 6.1 Objective & Provenance

In `R313/A806` above, `analysis/live_fluff_same_section_pilot.py` evaluated `detect_fluff` with placeholder roles and empty marks (`marks=()`). Following `D-206` Advisory Run #2 Section 1.3 and `R313/A833` (which wired `ModernBertFastPathScorer` into `service/live_analysis_server.py`), `R313/A849` adds an opt-in `--ablate-modernbert-marks` mode that tags the **exact same `40` public OOD-01 sections** and `40` abstractive paraphrases once with `ModernBertFastPathScorer` (`hf-rhetorical-moves-v1`, `strict_5pct`, `apply_d191_overrides=True`), evaluates NLI entailment once (reusing identical probabilities across both arms and both thresholds so the paired delta is exact and unconfounded), and compares:

- **`arm_no_marks`:** `role="other", marks=()` (matching `live_analysis_server.py`'s fallback and reproducing `A806`'s `contextual_restatement` baseline).
- **`arm_modernbert_marks`:** real `ModernBertFastPathScorer` `(role_label, active_marks)` passed into `detect_fluff`, plus a counterfactual **`substantive_marks_restatement_gated`** evaluation measuring what would happen if `SUBSTANTIVE_MARKS` also suppressed `contextual_restatement`.

| Field | Value |
| --- | --- |
| Round / Assignment | `R313/A849` (`D-192` P1 / `D-206` Section 1.3 / `LY-01`, `I4`, `I6`, `I8`, `I9`, `D-197`, `D-069`, `D-081`) |
| `gq` Lease ID | `fc75147de2` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=1`, `12m` est., `1m33s` wall / `76.747 s` script) |
| Thread Caps (D-081) | `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` |
| GPU Device & VRAM | `NVIDIA GeForce RTX 3090` — `2,895.42 MB` peak PyTorch VRAM allocated (`3.8 / 24 GB` `gq` GPU memory) |
| Role/Mark Tagger | `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1`, `bf16`, `strict_5pct`, `apply_d191_overrides=True`, `model_version=hf:strict_5pct:d191=1:308dd93d6b7733ea`, load `11.2233 s`, section latency median `248.00 ms` / p95 `614.21 ms` / max `636.79 ms`) |
| Batched NLI Model | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `batch_size=32`, `local_files_only=True`, `entail_label_index=0`, load `8.134 s`, `1,247` unique pairs in `1` batched call, `13,326.71 ms`) |
| Summary Artifact (counts-only) | `/work/embed-write/output/d192-fluff-modernbert-ablation-r313/summary.json` (`0o600`, zero raw text, gitignored) |
| Summary SHA-256 | `6d82b02cc609cd9670b2d26f9255b3d85dbeff8fcc3fb2b6e168e645737839b3` |
| Existing `A806` Artifact Untouched | `/work/embed-write/output/d192-fluff-same-section-pilot-r313/summary.json` (`6081460dd6a66cad74ed9fc31c3a07d45468f23aa125c980d52c37b6c8203c66`) |

### 6.2 Paired Arm Comparison (`arm_no_marks` vs `arm_modernbert_marks` & Counterfactual Restatement Gating)

#### Contrast A: Abstractive Paraphrases (`N=40`) vs Paired Same-Section Natural Next (`N=39`)

| Arm & Evaluation Mode | Thr | Overall AUROC | Low-Jacc (`<0.35`) AUROC | Recall (`TP/40`) | Natural FP (`FP/39`) | F1 | Paired Delta vs `arm_no_marks` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `arm_no_marks` (`detect_fluff` `contextual_restatement`) | 0.85 | `0.991026` | `0.990196` | `0.9500` (`38`) | `5.13%` (`2`) | `0.9500` | baseline |
| `arm_modernbert_marks` (`detect_fluff` `contextual_restatement`) | 0.85 | `0.991026` | `0.990196` | `0.9500` (`38`) | `5.13%` (`2`) | `0.9500` | `ΔAUROC=0.0`, `ΔRecall=0.0`, `ΔFP=0` |
| `arm_modernbert_marks` (counterfactual `SUBSTANTIVE_MARKS`-gated) | 0.85 | `0.494872` | `0.511312` | `0.2500` (`10`) | `2.56%` (`1`) | `0.3922` | `ΔAUROC=-0.4962`, `ΔRecall=-0.7000`, `ΔFP=-1` (`-2.56 pp`), `ΔF1=-0.5578` |
| `arm_no_marks` (`detect_fluff` `contextual_restatement`) | 0.90 | `0.991026` | `0.990196` | `0.9500` (`38`) | `5.13%` (`2`) | `0.9500` | baseline |
| `arm_modernbert_marks` (`detect_fluff` `contextual_restatement`) | 0.90 | `0.991026` | `0.990196` | `0.9500` (`38`) | `5.13%` (`2`) | `0.9500` | `ΔAUROC=0.0`, `ΔRecall=0.0`, `ΔFP=0` |
| `arm_modernbert_marks` (counterfactual `SUBSTANTIVE_MARKS`-gated) | 0.90 | `0.494872` | `0.511312` | `0.2500` (`10`) | `2.56%` (`1`) | `0.3922` | `ΔAUROC=-0.4962`, `ΔRecall=-0.7000`, `ΔFP=-1` (`-2.56 pp`), `ΔF1=-0.5578` |

#### Contrast B: Abstractive Paraphrases (`N=40`) vs Full-Section Natural Continuation Pool (`N=1,207`)

| Arm & Evaluation Mode | Thr | Overall AUROC | Low-Jacc (`<0.35`) AUROC | Recall (`TP/40`) | Natural FP (`FP/1,207`) | F1 | Paired Delta vs `arm_no_marks` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `arm_no_marks` (`detect_fluff` `contextual_restatement`) | 0.85 | `0.993041` | `0.992056` | `0.9500` (`38`) | `4.14%` (`50`) | `0.5938` | baseline |
| `arm_modernbert_marks` (`detect_fluff` `contextual_restatement`) | 0.85 | `0.993041` | `0.992056` | `0.9500` (`38`) | `4.14%` (`50`) | `0.5938` | `ΔAUROC=0.0`, `ΔRecall=0.0`, `ΔFP=0` |
| `arm_modernbert_marks` (`detect_fluff` any observation) | 0.85 | — | — | `0.9500` (`38`) | `6.55%` (`79`) | `0.4841` | `ΔFP=+29` (`+2.40 pp` from `low_concrete_density`), `ΔF1=-0.1097` |
| `arm_modernbert_marks` (counterfactual `SUBSTANTIVE_MARKS`-gated) | 0.85 | `0.517336` | `0.533164` | `0.2500` (`10`) | `1.41%` (`17`) | `0.2985` | `ΔAUROC=-0.4757`, `ΔRecall=-0.7000`, `ΔFP=-33` (`-2.73 pp`), `ΔF1=-0.2952` |
| `arm_no_marks` (`detect_fluff` `contextual_restatement`) | 0.90 | `0.993041` | `0.992056` | `0.9500` (`38`) | `3.81%` (`46`) | `0.6129` | baseline |
| `arm_modernbert_marks` (`detect_fluff` `contextual_restatement`) | 0.90 | `0.993041` | `0.992056` | `0.9500` (`38`) | `3.81%` (`46`) | `0.6129` | `ΔAUROC=0.0`, `ΔRecall=0.0`, `ΔFP=0` |
| `arm_modernbert_marks` (`detect_fluff` any observation) | 0.90 | — | — | `0.9500` (`38`) | `6.21%` (`75`) | `0.4967` | `ΔFP=+29` (`+2.40 pp` from `low_concrete_density`), `ΔF1=-0.1162` |
| `arm_modernbert_marks` (counterfactual `SUBSTANTIVE_MARKS`-gated) | 0.90 | `0.517336` | `0.533164` | `0.2500` (`10`) | `1.33%` (`16`) | `0.3030` | `ΔAUROC=-0.4757`, `ΔRecall=-0.7000`, `ΔFP=-30` (`-2.49 pp`), `ΔF1=-0.3099` |

### 6.3 Structural Subkind Firing (`low_concrete_density` & `framing_metadiscourse`)

| Bucket | `arm_no_marks` (`framing` / `low_density`) | `arm_modernbert_marks` (`framing` / `low_density`) | Paired Delta (`mb - no`) |
| --- | ---: | ---: | ---: |
| Full natural sections (`N=1,247`) | `1` / `0` | `0` / `36` | `-1` / `+36` |
| Non-initial natural sentences (`N=1,207`) | `0` / `0` | `0` / `31` | `0` / `+31` |
| Paired natural next sentences (`N=39`) | `0` / `0` | `0` / `0` | `0` / `0` |
| Abstractive paraphrases (`N=40`) | `0` / `0` | `0` / `0` | `0` / `0` |

With real `ModernBertFastPathScorer` predictions, `117 / 1,207` non-initial natural sentences receive the `signposting_or_metadiscourse` role (with zero substantive marks), and `31` of them (`36 / 1,247` full-section) satisfy `low_concrete_density` (`n_qty == 0` and `concrete_density <= 0.08`). The single `arm_no_marks` `framing_metadiscourse` hit (`1 -> 0`) is cleared because `ModernBERT-large` assigns a non-metadiscourse role to that sentence.

### 6.4 Per-Mark `SUBSTANTIVE_MARKS` Protection Breakdown (Counterfactual on `contextual_restatement`)

Sentences can carry more than one substantive mark; totals count unique protected sentences.

| Mark in `SUBSTANTIVE_MARKS` | Natural Pool Protected (`0.85` / `0.90`) | Paired Next Protected (`0.85` / `0.90`) | Paraphrases Protected (`0.85` / `0.90`) | Prevalence in Natural Pool (`N=1,207`) / Paraphrases (`N=40`) |
| --- | ---: | ---: | ---: | ---: |
| `states_own_conclusion` | `29` / `26` | `0` / `0` | `13` / `13` | `440` / `13` |
| `evaluative` | `14` / `13` | `0` / `0` | `6` / `6` | `184` / `6` |
| `causal_or_explanatory` | `13` / `12` | `1` / `1` | `12` / `12` | `294` / `12` |
| `comparative_or_contrastive` | `4` / `4` | `0` / `0` | `6` / `6` | `113` / `6` |
| `hedged` | `3` / `2` | `0` / `0` | `0` / `0` | `72` / `0` |
| `quantified` | `1` / `1` | `0` / `0` | `3` / `3` | `72` / `3` |
| `cites_source` | `0` / `0` | `0` / `0` | `11` / `11` | `157` / `11` |
| **Total unique sentences protected** | **`33 / 50`** / **`30 / 46`** | **`1 / 2`** / **`1 / 2`** | **`28 / 38`** / **`28 / 38`** | **`756 / 1,207` (`62.6%`)** / **`28 / 40` (`70.0%`)** |

### 6.5 Key Empirical Conclusions & Invariants (`R313/A849`)

1. **Current `detect_fluff` separation is empirically validated:** In `analysis/fluff_pacing.py`, `SUBSTANTIVE_MARKS` protects only the structural metadiscourse/low-density path while leaving `contextual_restatement` driven by NLI entailment. Passing real `ModernBertFastPathScorer` `(role_label, active_marks)` therefore preserves exact `contextual_restatement` separability (`AUROC = 0.991026` Contrast A / `0.993041` Contrast B, `0.9500` recall, `3.81%` natural FP at `0.90`) while cleanly activating `low_concrete_density` (`36` full-section / `31` non-initial hits) and clearing the spurious `framing_metadiscourse` hit (`1 -> 0`).
2. **Do NOT blanket-gate `contextual_restatement` on `SUBSTANTIVE_MARKS`:** Because abstractive paraphrases of substantive sentences inherit their rhetorical marks (`28 / 40 = 70.0%` carry at least one substantive mark, notably `states_own_conclusion` (`13`), `causal_or_explanatory` (`12`), and `cites_source` (`11`)), blanket-suppressing `contextual_restatement` whenever any substantive mark is active cuts natural-pool FPs (`4.14% -> 1.41%` at `0.85`, `3.81% -> 1.33%` at `0.90`) only by collapsing paraphrase recall from `0.9500` to `0.2500` (`-0.7000`, F1 `0.6129 -> 0.3030`, AUROC `0.9930 -> 0.5173`).
3. **All invariants verified (`0` violations):** `i4_diagnostic_signal_metadata_valid = true`, `i6_default_flag_off = true` (`DEFAULT_FLUFF_FLAG.enabled == False`), `d197_non_directive_labels_clean = true`, `i8_zero_aggregate_terms = true`, `i9_offline_public_only = true`, and zero top-level `torch`/`transformers` imports in `.venv`.
4. **Residuals:** Same provisional LLM-built / public-OOD basis (`expert_count = 0`, `$0.00` USD, not a gate verdict); `low_concrete_density` (`36` natural hits) and `contextual_restatement` (`46`–`50` natural hits) remain unreviewed by an expert; `gq_lease_id` in `summary.json` is `null` because `gq run` prints `fc75147de2` to stderr without exporting `GQ_LEASE_ID` in the subprocess environment.
