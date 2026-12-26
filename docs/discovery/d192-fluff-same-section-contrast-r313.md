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
