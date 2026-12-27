# D-192 Priority 2 — Live RTX 3090 Cross-Section Consistency & Batched DeBERTa-NLI Validation Pilot (R313/A784)

> **Basis & Provenance:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict).** All measurements were collected strictly offline (`local_files_only=True`, zero paid APIs, zero private corpus/annotations/`test_half`/edit-log access) on public open-license OOD-01 documents.

## Run Identity & Provenance

- **Round / Assignment:** `R313 / A784` (`D-192-consistency-nli-pilot`, `D-192` P2 / `LY-01`)
- **Pinned Base SHA:** `9dcc3a0a29ff681306032f1f6b0ed38811aa990d`
- **Module & Tests:** `analysis/live_consistency_pilot.py`, `tests/test_live_consistency_pilot.py`
- **Target Detector:** `analysis/cross_section_consistency.py` (`check_cross_section_consistency`)
- **NLI Model:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `batch_size=32`, `local_files_only=True`)
- **GPU & Lease:** `NVIDIA GeForce RTX 3090` (`gq` lease `677d42785f`, claim `gpu.3090:1`, estimate `12m`, wall `40s`, script `total_s = 32.3614 s`)
- **Seed:** `192201`
- **Public OOD-01 Inputs (read-only):**
  - Prose: `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`40` open-license arXiv + Gutenberg documents; SHA-256 `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`)
  - Distill-R313 provenance: `/work/embed-write/output/distill-r313/` (`documents.jsonl` SHA-256 `49b79c9e0522aa5eb01a4c0e5bbf2019c2da4ef9ab20ebe3846913f637611244`, `labels.jsonl` SHA-256 `2b94cb4e3c09ce15721cf960c9a2c8dabfc32933a472d9999459bfeb0b423b94`, `prepare_summary.json` SHA-256 `7bb8e0a7e1de1d813dc299a250e4f273532852f94c48db5e5405ec636328687a`)
- **Counts-Only Output Artifact (gitignored, `0o600`, zero raw prose):**
  - Path: `/work/embed-write/output/d192-consistency-pilot-r313/summary.json`
  - SHA-256: `3e0fd39eb67ccfb36437dfd3919d4e1cd15c8d65a553fd0d706bfa3d057f1768`

## Observed Results (Provisional, Public-OOD Synthetic Perturbations)

### 1. Runtime, VRAM & Latency (`RTX 3090`, `fp16`, `batch_size=32`)

| Metric | Observed Value |
| --- | --- |
| Model load time | `5.9833 s` |
| Peak CUDA VRAM (`max_memory_allocated`) | `1874.17 MB` (~`1.83 GB` / `24 GB`) |
| NLI directed pairs evaluated | `264` across `49` batches |
| Batch latency (median / p95 / max) | `126.31 ms` / `527.78 ms` / `1720.24 ms` (cold CUDA warmup) |
| Condition 4 amortized NLI latency | `14.74 ms/pair` (`449.31 ms` pos + `729.54 ms` ctrl for `80` bidirectional pairs) |
| End-to-end pilot runtime | `32.3614 s` |

### 2. Condition 1 — `unperturbed_baseline` (`n = 40` real public OOD-01 excerpts, `<= 12` sents, `>= 2` sections)

| Mode | Docs with Conflict | Firing Rate | Total Conflicts | Pairs Checked | Latency median / p95 |
| --- | --- | --- | --- | --- | --- |
| Rule-only (`nli_fn=None`) | `8 / 40` (`6` qty, `2` date) | `0.2000` | `70` (`66` qty, `4` date) | `818` | `4.17 ms` / `5.72 ms` |
| With batched DeBERTa-NLI | `0 / 40` factual (`8 / 40` any) | `0.0000` NLI (`0.2000` any) | `0` factual | `12` factual | `4.59 ms` / `437.02 ms` |

### 3. Conditions 2 & 3 — Deterministic `quantity_perturbed` & `date_perturbed` (`n = 40` pairs each)

| Condition | Detected / Total | Recall | Missed | Identical-Sentence Control FP | Latency median / p95 |
| --- | --- | --- | --- | --- | --- |
| `quantity_perturbed` | `40 / 40` | `1.0000` | `0` | `18 / 40` (multi-quantity cross-pairing; see Residuals) | `0.31 ms` / `0.76 ms` |
| `date_perturbed` | `40 / 40` | `1.0000` | `0` | `20 / 40` (multi-year range cross-pairing; see Residuals) | `0.42 ms` / `0.81 ms` |

### 4. Condition 4 — `semantic_negation_perturbed` (`40` perturbed vs `40` non-contradicting cross-section controls)

- **Exact Mann-Whitney AUROC (`contradiction_prob`):** **`0.975625`**
- **Positive `contradiction_prob` distribution:** median `0.993515`, mean `0.948419`, p10 `0.947099`, p90 `0.997992`, min `0.346950`, max `0.998803`.
- **Control `contradiction_prob` distribution:** median `0.006237`, mean `0.109542`, p10 `0.000724`, p90 `0.514802`, min `0.000375`, max `0.996047`.
- **Default threshold (`0.70`):** `TP=38, FP=3, TN=37, FN=2` → Precision `0.926829`, Recall `0.950000`, F1 `0.938272`, Specificity `0.925000`, Balanced Accuracy `0.937500`. End-to-end `check_cross_section_consistency` detected `38 / 40` (`0.95`).

#### Threshold Sweep (`0.50`–`0.95`)

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | Balanced Acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.50` | 38 | 5 | 35 | 2 | 0.883721 | 0.950000 | 0.915663 | 0.875000 | 0.912500 |
| `0.55` | 38 | 4 | 36 | 2 | 0.904762 | 0.950000 | 0.926829 | 0.900000 | 0.925000 |
| `0.60` | 38 | 3 | 37 | 2 | 0.926829 | 0.950000 | 0.938272 | 0.925000 | 0.937500 |
| `0.65` | 38 | 3 | 37 | 2 | 0.926829 | 0.950000 | 0.938272 | 0.925000 | 0.937500 |
| `0.70` | 38 | 3 | 37 | 2 | 0.926829 | 0.950000 | 0.938272 | 0.925000 | 0.937500 |
| `0.75` | 37 | 3 | 37 | 3 | 0.925000 | 0.925000 | 0.925000 | 0.925000 | 0.925000 |
| `0.80` | 37 | 3 | 37 | 3 | 0.925000 | 0.925000 | 0.925000 | 0.925000 | 0.925000 |
| `0.85` | 37 | 3 | 37 | 3 | 0.925000 | 0.925000 | 0.925000 | 0.925000 | 0.925000 |
| `0.90` | 37 | 2 | 38 | 3 | 0.948718 | 0.925000 | 0.936709 | 0.950000 | 0.937500 |
| `0.95` | 36 | 2 | 38 | 4 | 0.947368 | 0.900000 | 0.923077 | 0.950000 | 0.925000 |

## Invariants & Guardrails Verified

- **I2 (same-level only):** All comparisons operate strictly at `sentence` level.
- **I4 / I6 (unwired & default-OFF):** `analysis/signals.py` untouched; `default_flags()` verified all `False` (`i6_default_off_verified = true`).
- **D-197 (non-directive labels):** `lint_non_directive_label` verified on every emitted conflict (`d197_violations = 0`).
- **D-198 (symmetric pair structure):** Every emitted `NumericalConflict` and `FactualContradiction` carries distinct `section_id_a != section_id_b` and non-empty `node_id_a`/`node_id_b` (`d198_violations = 0`).
- **I8 (no aggregate score / counts-only):** Zero `BANNED_WORDS` in summary keys/metadata (`i8_clean = true`), zero raw prose in `summary.json`.
- **I9 (offline & public-only):** Zero top-level `numpy`/`torch`/`transformers` imports; `local_files_only=True`; zero private data; `$0.00` USD spend.

## Residuals & Limitations

1. **Multi-mention cross-pairing in identical-sentence controls (`18/40` quantity, `20/40` date):** When a single public-OOD sentence contains two or more distinct quantities of the same dimension (e.g., an interval or comparison) or two distinct years (e.g., a date range), placing that sentence in two sections causes `find_numerical_conflicts` to cross-pair mention 1 of section A with mention 2 of section B because both share the sentence's local anchor window. Similarly, the `20.0%` baseline rule-only firing rate (`8/40` excerpts, `70` conflicts) reflects multi-value comparison/range sentences across sections. Future precision hardening of `analysis/cross_section_consistency.py` should match identical values across paired sentences (1-to-1 set reconciliation) before flagging residual mismatches.
2. **Low lexical prefilter pass rate on unperturbed baseline (`12` pairs across `40` excerpts):** Without BGE-M3 sentence embeddings, `_scan_factual_contradictions` falls back to lexical Jaccard (`>= 0.25`), so only `12` cross-section pairs in the `40` unperturbed excerpts reached NLI. Wiring dense embeddings in a follow-up pilot will measure recall/precision on paraphrased cross-section claims.
3. **Synthetic perturbations, not expert-judged contradictions:** Polarity flips (`21/40` `is -> is not`, plus other auxiliaries/antonyms) test NLI sensitivity on real OOD prose but are easier than subtle domain-specific contradictions. `expert_count = 0`; this note is provisional discovery evidence, not a gate verdict.

---

## R313/A793 Re-Validation — 1-to-1 Set Reconciliation Hardening (2026-12-26)

> **Basis & Provenance:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict).** Re-run strictly offline (`local_files_only=True`, zero paid APIs, zero private data) on the exact same public OOD-01 dataset and seed (`192201`) after adding 1-to-1 set reconciliation per cross-section sentence pair in `analysis/cross_section_consistency.py`.

### Run Identity & Artifact Provenance

- **Round / Assignment:** `R313 / A793` (`D-192-consistency-set-reconcile`, `D-192` P2 / `LY-01`)
- **Pinned Base SHA:** `26661a8d9ce33cb7790d6e1eee73922b1486dae3`
- **GPU & Lease:** `NVIDIA GeForce RTX 3090` (`gq` lease `e6addb8297`, claim `gpu.3090:1`, estimate `12m`, wall `20s`, script `total_s = 17.0301 s`, model load `2.4092 s`)
- **Peak CUDA VRAM (`max_memory_allocated`):** `1874.17 MB` (~`1.83 GB` / `24 GB`)
- **Counts-Only Output Artifact (gitignored, `0o600`, zero raw prose):**
  - Path: `/work/embed-write/output/d192-consistency-pilot-r313-v2/summary.json`
  - SHA-256: `e6d3687aa35ab9a02a23d6e82037ac3a0a3cce571cfe1dac1c26fc3c523e84d9`

### Before (`A784`) vs After (`A793`) Comparison

| Metric | Before (`R313/A784`) | After (`R313/A793`) | Delta |
| --- | --- | --- | --- |
| Condition 2 (`quantity_perturbed`) Recall | `40 / 40` (`1.0000`) | `40 / 40` (`1.0000`) | Preserved (`0`) |
| Condition 2 Identical-Sentence Control FP | `18 / 40` (`0.4500`) | `0 / 40` (`0.0000`) | **`-18` (eliminated)** |
| Condition 3 (`date_perturbed`) Recall | `40 / 40` (`1.0000`) | `40 / 40` (`1.0000`) | Preserved (`0`) |
| Condition 3 Identical-Sentence Control FP | `20 / 40` (`0.5000`) | `0 / 40` (`0.0000`) | **`-20` (eliminated)** |
| Condition 1 Baseline Rule-Only Firing Rate | `8 / 40` (`0.2000`; `6` qty, `2` date) | `5 / 40` (`0.1250`; `4` qty, `1` date) | **`-3` excerpts (`-7.5 pp`)** |
| Condition 1 Baseline Rule-Only Total Conflicts | `70` (`66` qty, `4` date) | `63` (`60` qty, `3` date) | `-7` conflicts |
| Condition 1 Baseline Numerical Pairs Checked | `818` | `638` | `-180` pairs |
| Condition 1 Baseline NLI Factual Conflicts | `0 / 40` (`0.0000`, `12` pairs) | `0 / 40` (`0.0000`, `12` pairs) | Unchanged |
| Condition 4 DeBERTa-NLI Mann-Whitney AUROC | `0.975625` | `0.975625` | Unchanged |
| Condition 4 DeBERTa-NLI F1 @ `0.70` | `0.938272` (`TP=38, FP=3, TN=37, FN=2`) | `0.938272` (`TP=38, FP=3, TN=37, FN=2`) | Unchanged |
| Condition 4 E2E `check_cross_section_consistency` @ `0.70` | `38 / 40` (`0.9500`) | `38 / 40` (`0.9500`) | Unchanged |

### Invariants Verified (`R313/A793`)

- **I2 (same-level only):** Verified (`lint_levels.py` clean; sentence-level comparisons only).
- **I6 (unwired & default-OFF):** Verified (`i6_default_off_verified = true`, `signal_gates` 0 violations; `analysis/signals.py` untouched).
- **I8 (no aggregate score / counts-only):** Verified (`i8_clean = true`, `lint_no_aggregate.py` clean, zero raw prose in `summary.json`).
- **I9 (offline & pure-stdlib detector):** Verified (`i9_offline_local_only = true`, zero network calls, `$0.00` USD).
- **D-197 (non-directive labels):** Verified (`d197_violations = 0`).
- **D-198 (symmetric pair structure):** Verified (`d198_violations = 0`, distinct `section_id_a != section_id_b` and non-empty `node_id_a`/`node_id_b`).

### Residual #1 Closure

Residual #1 (`18/40` quantity and `20/40` date false positives on identical multi-mention sentences) is **closed**: 1-to-1 multiset reconciliation cancels identical/compatible values per cross-section sentence pair before comparing residual unmatched mentions, reducing both identical-sentence control FP rates to `0 / 40` while preserving `40 / 40` (`1.0000`) recall on quantity and date perturbations and reducing the unperturbed baseline rule-only firing rate from `20.0%` (`8/40`) to `12.5%` (`5/40`). Residuals #2 (lexical prefilter without dense embeddings) and #3 (synthetic perturbations, `expert_count = 0`) remain open.

---

## R313/A803 Comparison — Dense `BAAI/bge-m3` vs Lexical Jaccard Prefilter (2026-12-26)

> **Basis & Provenance:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict).** Run strictly offline (`local_files_only=True`, zero paid APIs, zero private corpus/annotations/`test_half`/edit-log access) on the exact same public OOD-01 dataset and seed (`192201`) with `--prefilter dense` (`BAAI/bge-m3` `bf16` CLS + L2-normalized `1024`-dim embeddings freed before loading `DeBERTa-v3-large` NLI `fp16`).

### Run Identity, Runtime & Artifact Provenance

- **Round / Assignment:** `R313 / A803` (`D-192-consistency-dense-prefilter-pilot`, `D-192` P2 / `LY-01`)
- **Pinned Base SHA:** `3efecbdef4c584d080249fc9cb99c0e5a42c2f65`
- **GPU & Lease:** `NVIDIA GeForce RTX 3090` (`gq` lease `9a09b94ee7`, claim `gpu.3090:1`, estimate `12m`, wall `2m14s`, script `total_s = 123.2910 s`)
- **BGE-M3 Embedder (`BAAI/bge-m3`, `bf16`, `cls_l2_norm`, `1024`-dim, `batch_size=32`):**
  - Unique sentences embedded: `602`
  - Model load time: `18.3546 s` · Embed time: `7.4642 s` · Peak VRAM: `2440.49 MB` (~`2.38 GB` / `24 GB`)
  - Model/tokenizer freed (`gc.collect()` + `torch.cuda.empty_cache()`) before loading DeBERTa-NLI
- **DeBERTa-NLI (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `fp16`, `batch_size=32`):**
  - Model load time: `8.3289 s` · NLI directed pairs evaluated: `926` across `73` batches · Peak VRAM: `1872.79 MB` (~`1.83 GB` / `24 GB`)
  - Overall peak CUDA VRAM: **`2440.49 MB`** (~`2.38 GB` / `24 GB`, well under 24 GB)
- **Counts-Only Output Artifact (gitignored, `0o600`, zero raw prose):**
  - Path: `/work/embed-write/output/d192-consistency-pilot-r313-dense/summary.json`
  - SHA-256: `c05bfc9f9b030a012233551faf3351201ea38ced94909abb0f61a4b2cb42659a`

### Lexical (`A793`) vs Dense `BAAI/bge-m3` (`A803`) Across Similarity Threshold Sweep (`0.55`–`0.75`)

Unperturbed baseline (`n = 40` public OOD-01 excerpts) and Condition 4 (`40` negated vs `40` non-contradicting cross-section controls; positive cosine similarity median `0.949795`, min `0.773041`; control cosine similarity median `0.496083`, p90 `0.596773`, max `0.759286`):

| Prefilter / Threshold | Baseline Pairs to NLI | Baseline Factual Conflicts (Docs / Rate) | Cond 4 Pos Pass Rate | Cond 4 Ctrl Pass Rate | Cond 4 E2E AUROC | Cond 4 E2E Recall @ `0.70` | Cond 4 E2E F1 @ `0.70` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lexical Jaccard `>= 0.25` (`A793`) | `12` | `0` (`0 / 40`, `0.0000`) | n/a (direct NLI) | n/a (direct NLI) | `0.975625` | `0.9500` (`38/40`) | `0.938272` (`FP=3`) |
| Dense BGE-M3 `>= 0.55` (`A803`) | `383` (`31.9x`) | `43` (`22 / 40`, `0.5500`) | `1.0000` (`40/40`) | `0.3000` (`12/40`) | `0.995625` | `0.9500` (`38/40`) | `0.962025` (`FP=1`) |
| Dense BGE-M3 `>= 0.60` (`A803`, default) | `161` (`13.4x`) | `17` (`15 / 40`, `0.3750`) | `1.0000` (`40/40`) | `0.1000` (`4/40`) | `1.000000` | `0.9500` (`38/40`) | `0.974359` (`FP=0`) |
| Dense BGE-M3 `>= 0.65` (`A803`) | `54` (`4.5x`) | `2` (`2 / 40`, `0.0500`) | `1.0000` (`40/40`) | `0.0500` (`2/40`) | `1.000000` | `0.9500` (`38/40`) | `0.974359` (`FP=0`) |
| Dense BGE-M3 `>= 0.70` (`A803`) | `22` (`1.8x`) | `1` (`1 / 40`, `0.0250`) | `1.0000` (`40/40`) | `0.0250` (`1/40`) | `1.000000` | `0.9500` (`38/40`) | `0.974359` (`FP=0`) |
| Dense BGE-M3 `>= 0.75` (`A803`) | `8` (`0.7x`) | `0` (`0 / 40`, `0.0000`) | `1.0000` (`40/40`) | `0.0250` (`1/40`) | `1.000000` | `0.9500` (`38/40`) | `0.974359` (`FP=0`) |

- **Conditions 1 (rule-only), 2 (`quantity_perturbed`), 3 (`date_perturbed`), and 4 (unfiltered NLI):** Identical to `A793` (`quantity` recall `40/40 = 1.0000` with `0/40` control FP; `date` recall `40/40 = 1.0000` with `0/40` control FP; rule-only baseline firing `5/40 = 0.1250`, `63` conflicts; unfiltered NLI AUROC `0.975625`, F1@0.70 `0.938272`).
- **Threshold tradeoff observation (provisional):** At `0.60`, dense BGE-M3 passes `161` baseline pairs (`13.4x` lexical `12`) and eliminates all `3` Condition 4 control FPs (`F1@0.70` `0.938272 -> 0.974359`, E2E AUROC `1.000000`), but raises unperturbed baseline NLI firing to `15 / 40` (`37.5%`). Raising the dense cosine prefilter threshold to `0.65`–`0.70` retains `4.5x`–`1.8x` more baseline pairs than lexical (`54`–`22` vs `12`), keeps Condition 4 E2E recall `0.9500` / precision `1.0000` / F1 `0.974359`, and holds baseline NLI firing at `5.0%`–`2.5%` (`2/40`–`1/40`).

### Invariants Verified (`R313/A803`)

- **I2 (same-level only):** Verified (`lint_levels.py` clean; sentence-level comparisons only).
- **I6 (unwired & default-OFF):** Verified (`i6_default_off_verified = true`, `signal_gates` 0 violations; `analysis/signals.py` untouched).
- **I8 (no aggregate score / counts-only):** Verified (`i8_clean = true`, `lint_no_aggregate.py` clean, `0o600` counts-only `summary.json`, zero raw prose).
- **I9 (offline & zero top-level ML imports):** Verified (`i9_offline_local_only = true`, AST check confirms zero top-level `numpy`/`torch`/`transformers` imports; `local_files_only=True`; `$0.00` USD).
- **D-197 (non-directive labels):** Verified (`d197_violations = 0`).
- **D-198 (symmetric pair structure):** Verified (`d198_violations = 0`).

### Residual #2 Closure

Residual #2 (lexical Jaccard prefilter passing only `12` baseline pairs without dense embeddings) is **closed** for provisional public-OOD evaluation: `analysis/live_consistency_pilot.py` now supports `--prefilter dense` (`BAAI/bge-m3`, `bf16`, `local_files_only=True`) with a `0.55`–`0.75` similarity threshold sweep while keeping `--prefilter lexical` 100% backward compatible. Residual #3 (synthetic perturbations, `expert_count = 0`; expert-judged calibration of the dense prefilter threshold `0.65`–`0.70` and NLI contradiction threshold) remains open.

---

## R313/A851 Paired Ablation — With vs Without `ModernBertFastPathScorer` Role Filtering (2026-12-27)

> **Basis & Provenance:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict).** Run strictly offline (`local_files_only=True`, zero paid APIs, zero private corpus/annotations/`test_half`/edit-log access) on the exact same `40` public OOD-01 documents and seed (`192201`) via opt-in `--ablate-modernbert-roles`.

### Run Identity, Runtime, VRAM & Artifact Provenance

- **Round / Assignment:** `R313 / A851` (`D-192-consistency-modernbert-role-filter-ablation`, `D-192` P2 / `D-206` / `D-161` / `LY-01`)
- **Pinned Base SHA:** `7adff566bc30d372dbcc39ec74e5f14dda5be107`
- **GPU & Lease (`D-069` / `D-081`):** `NVIDIA GeForce RTX 3090` (`gq` lease `625eeb3944`, claim `gpu.3090:1` + `cpu:4`, thread caps `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, estimate `15m`, wall `2m21s` incl. queue wait, script `total_s = 63.9102 s`)
- **ModernBERT Role Scorer (`/work/embed-write/output/hf-rhetorical-moves-v1`, `bf16`, `hf:strict_5pct:d191=1:308dd93d6b7733ea`):**
  - Load time: `1.9998 s` · Sections evaluated: `379` (`12,210` sentences) · Scoring total: `28.2878 s` · Section latency median / p95 / max: `67.77 ms` / `138.63 ms` / `677.11 ms` · Peak VRAM: `914.40 MB`
  - Freed cleanly (`gc.collect()` + `torch.cuda.empty_cache()`) before loading `BAAI/bge-m3`
- **BGE-M3 Embedder (`BAAI/bge-m3`, `bf16`, `cls_l2_norm`, `1024`-dim, `batch_size=32`):**
  - Unique sentences embedded: `602` · Load time: `3.5490 s` · Embed time: `1.5113 s` · Peak VRAM: `2440.49 MB`
  - Freed cleanly before loading `DeBERTa-v3-large` NLI
- **DeBERTa-NLI (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `fp16`, `batch_size=32`):**
  - Load time: `3.8120 s` · Directed pairs evaluated: `446` across `29` batches · Peak VRAM: `1874.17 MB` · Overall peak CUDA VRAM: **`2440.49 MB`** (~`2.38 GB` / `24 GB`)
- **Counts-Only Output Artifact (gitignored, `0o600`, zero raw prose):**
  - Path: `/work/embed-write/output/d192-consistency-modernbert-ablation-r313/summary.json`
  - SHA-256: `3db0f3a438e4742dc3d890c228964488e068b05453dee5be00e1e942e7cc24d2`

### Paired Comparison: `arm_no_roles` (Unfiltered Baseline) vs `arm_modernbert_roles` (`DEFAULT_TARGET_ROLES`)

Both arms share identical `BAAI/bge-m3` embeddings and cached `DeBERTa-v3-large` NLI probabilities on overlapping pairs so paired deltas are unconfounded; uncached NLI batch latencies are timed directly on each arm's exact candidate pairs.

#### 1. Condition 1 — `unperturbed_baseline` (`n = 40` public OOD-01 excerpts)

| Mode | `arm_no_roles` Pairs | `arm_modernbert_roles` Pairs | Paired Delta (`%` Cut) | `arm_no_roles` Conflicts (Docs / Rate) | `arm_modernbert_roles` Conflicts (Docs / Rate) | Uncached NLI Latency (`no_roles` → `mb_roles`, Delta) |
| --- | --- | --- | --- | --- | --- | --- |
| Rule-only (`nli_fn=None`) | `638` num | `638` num | `0` (`0.0%`) | `63` (`5/40`, `0.1250`) | `63` (`5/40`, `0.1250`) | n/a (median `3.21 ms` → `1.30 ms`) |
| Lexical Jaccard (`>= 0.25`) | `12` | `0` | **`-12` (`-100.0%`)** | `0` (`0/40`, `0.0000`) | `0` (`0/40`, `0.0000`) | `68.55 ms` → `0.00 ms` (`-68.55 ms`) |
| Dense `BAAI/bge-m3` (`>= 0.65`) | `54` | `0` | **`-54` (`-100.0%`)** | `2` (`2/40`, `0.0500`) | `0` (`0/40`, `0.0000`) | `429.81 ms` → `0.00 ms` (`-429.81 ms`) |
| Dense `BAAI/bge-m3` (`>= 0.70`) | `22` | `0` | **`-22` (`-100.0%`)** | `1` (`1/40`, `0.0250`) | `0` (`0/40`, `0.0000`) | `169.38 ms` → `0.00 ms` (`-169.38 ms`) |

#### 2. Conditions 2 & 3 — `quantity_perturbed` & `date_perturbed` (`n = 40` pairs each)

| Condition | `arm_no_roles` Recall (Det/Tot) | `arm_modernbert_roles` Recall (Det/Tot) | Recall Delta | `arm_no_roles` Control FP | `arm_modernbert_roles` Control FP | FP Delta |
| --- | --- | --- | --- | --- | --- | --- |
| `quantity_perturbed` | `1.0000` (`40/40`) | `1.0000` (`40/40`) | **`0.0000`** | `0 / 40` (`0.0000`) | `0 / 40` (`0.0000`) | `0` |
| `date_perturbed` | `1.0000` (`40/40`) | `1.0000` (`40/40`) | **`0.0000`** | `0 / 40` (`0.0000`) | `0 / 40` (`0.0000`) | `0` |

Role filtering drops **zero** perturbed numerical or date conflicts (`_scan_numerical_conflicts` evaluates all sentences regardless of `role`, even though `70.0%` of Condition 2 sentences and `91.25%` of Condition 3 sentences carry non-`DEFAULT_TARGET_ROLES` labels).

#### 3. Condition 4 — `semantic_negation_perturbed` (`40` positive vs `40` control pairs)

| Prefilter Mode | Arm | Pos Pass Rate | Ctrl Pass Rate | Exact AUROC | Precision @ `0.70` | Recall @ `0.70` | F1 @ `0.70` | TP / FP @ `0.70` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Role-gate only | `arm_no_roles` | `1.0000` (`40/40`) | `1.0000` (`40/40`) | `0.975625` | `0.926829` | `0.950000` | `0.938272` | `38 / 3` |
| Role-gate only | `arm_modernbert_roles` | `0.1500` (`6/40`) | `0.0000` (`0/40`) | `0.575000` (`-0.400625`) | `1.000000` (`+0.073171`) | `0.150000` (`-0.800000`) | `0.260870` (`-0.677402`) | `6 / 0` (`-32 / -3`) |
| Lexical (`>= 0.25`) | `arm_no_roles` | `1.0000` (`40/40`) | `0.0000` (`0/40`) | `1.000000` | `1.000000` | `0.950000` | `0.974359` | `38 / 0` |
| Lexical (`>= 0.25`) | `arm_modernbert_roles` | `0.1500` (`6/40`) | `0.0000` (`0/40`) | `0.575000` (`-0.425000`) | `1.000000` (`0.000000`) | `0.150000` (`-0.800000`) | `0.260870` (`-0.713489`) | `6 / 0` (`-32 / 0`) |
| Dense `0.65` | `arm_no_roles` | `1.0000` (`40/40`) | `0.0500` (`2/40`) | `1.000000` | `1.000000` | `0.950000` | `0.974359` | `38 / 0` |
| Dense `0.65` | `arm_modernbert_roles` | `0.1500` (`6/40`) | `0.0000` (`0/40`) | `0.575000` (`-0.425000`) | `1.000000` (`0.000000`) | `0.150000` (`-0.800000`) | `0.260870` (`-0.713489`) | `6 / 0` (`-32 / 0`) |
| Dense `0.70` | `arm_no_roles` | `1.0000` (`40/40`) | `0.0250` (`1/40`) | `1.000000` | `1.000000` | `0.950000` | `0.974359` | `38 / 0` |
| Dense `0.70` | `arm_modernbert_roles` | `0.1500` (`6/40`) | `0.0000` (`0/40`) | `0.575000` (`-0.425000`) | `1.000000` (`0.000000`) | `0.150000` (`-0.800000`) | `0.260870` (`-0.713489`) | `6 / 0` (`-32 / 0`) |

#### 4. `ModernBertFastPathScorer` Role-Retention Breakdown (`DEFAULT_TARGET_ROLES = ("report_finding_or_observation", "report_finding")`)

| Population | Total Sentences | Retained (`report_finding_or_observation`) | Filtered Out | Top Filtered `ModernBERT` Roles |
| --- | --- | --- | --- | --- |
| Condition 1 (baseline excerpts) | `480` | `18` (`3.75%`) | `462` (`96.25%`) | `provide_background_or_context` (`236`), `describe_method_or_procedure` (`75`), `define_or_classify` (`56`), `explain_mechanism_or_cause` (`38`), `compare_or_contrast` (`21`), `state_limitation_or_caveat` (`21`), `propose_or_recommend` (`8`), `other` (`7`) |
| Condition 2 (`quantity_perturbed`) | `80` | `24` (`30.00%`) | `56` (`70.00%`) | `provide_background_or_context` (`24`), `describe_method_or_procedure` (`12`), `compare_or_contrast` (`6`), `define_or_classify` (`6`), `explain_mechanism_or_cause` (`2`), `propose_or_recommend` (`2`), `state_limitation_or_caveat` (`2`), `other` (`2`) |
| Condition 3 (`date_perturbed`) | `80` | `7` (`8.75%`) | `73` (`91.25%`) | `provide_background_or_context` (`42`), `describe_method_or_procedure` (`18`), `compare_or_contrast` (`10`), `propose_or_recommend` (`2`), `state_limitation_or_caveat` (`1`) |
| Condition 4 positive sentences (`40` pairs) | `80` | `15` (`18.75%`; `6` both-retained, `3` one, `31` neither) | `65` (`81.25%`) | `provide_background_or_context` (`16`), `explain_mechanism_or_cause` (`15`), `state_limitation_or_caveat` (`11`), `propose_or_recommend` (`8`), `define_or_classify` (`7`), `describe_method_or_procedure` (`6`), `compare_or_contrast` (`2`) |
| Condition 4 control sentences (`40` pairs) | `80` | `10` (`12.50%`; `0` both-retained, `10` one, `30` neither) | `70` (`87.50%`) | `provide_background_or_context` (`46`), `describe_method_or_procedure` (`7`), `explain_mechanism_or_cause` (`7`), `propose_or_recommend` (`3`), `other` (`3`), `define_or_classify` (`2`), `compare_or_contrast` (`1`), `state_limitation_or_caveat` (`1`) |

### Key Provisional Findings & Follow-Up Signal

1. **Numerical/date consistency is invariant to role filtering (`0` recall loss):** Conditions 2 & 3 stay at `40/40` (`1.0000`) recall and `0/40` control FP, and Condition 1 rule-only stays at `5/40` (`63` conflicts).
2. **Strict `DEFAULT_TARGET_ROLES` filtering (`report_finding_or_observation` only) is ultra-conservative on public OOD-01:** It eliminates `100%` of Condition 1 unperturbed factual NLI candidates (`54 -> 0` at dense `0.65`, `22 -> 0` at dense `0.70`, `12 -> 0` lexical; `-429.81 ms` / `-169.38 ms` / `-68.55 ms` uncached NLI latency) and preserves `1.0000` precision on every retained Condition 4 pair (`6/6` detected at `0.70`, `0` FP), **but** drops Condition 4 overall recall from `0.9500` to `0.1500` (`-32` TP, F1 `-0.713489`, AUROC `-0.425000`) because `81.25%` of perturbed sentences carry non-finding claim roles (`explain_mechanism_or_cause`, `state_limitation_or_caveat`, `propose_or_recommend`, `define_or_classify`, `provide_background_or_context`). Note that this ablation passes `marks=()` to isolate `role_label` filtering; in wired production (`R313/A833`), `states_own_conclusion` is also unioned (`role_match or mark_match`). Future expert-calibrated work can weigh whether to keep finding-only filtering for ultra-low baseline NLI noise or expand `DEFAULT_TARGET_ROLES` to include claim-bearing roles such as `explain_mechanism_or_cause`, `state_limitation_or_caveat`, and `propose_or_recommend`.

### Invariants Verified (`R313/A851`)

- **I2 (same-level only):** Verified (`i2_sentence_level_only = true`, `lint_levels.py` clean).
- **I4 / I6 (unwired & default-OFF):** Verified (`i4_unwired_by_design = true`, `i6_default_off_verified = true`, `signal_gates` 0 violations).
- **I8 (no aggregate score / counts-only):** Verified (`i8_clean = true`, `lint_no_aggregate.py` clean, `0o600` counts-only `summary.json`, zero raw prose).
- **I9 (offline & zero top-level ML imports):** Verified (`i9_offline_local_only = true`, `"torch"`/`"transformers"`/`"numpy"` absent from `sys.modules` in `.venv`, `local_files_only=True`, `$0.00` USD).
- **D-197 (non-directive labels) & D-198 (symmetric pair structure):** Verified (`d197_violations = 0`, `d198_violations = 0`).

---

## R313/A853 4-Arm Pareto Sweep — ModernBERT `role_label` + `states_own_conclusion` Mark & Widened Claim Roles (2026-12-27)

> **Basis & Provenance:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict).** Run strictly offline (`local_files_only=True`, zero paid APIs, zero private corpus/annotations/`test_half`/edit-log access) on the exact same `40` public OOD-01 documents and seed (`192201`) via opt-in `--ablate-modernbert-marks-sweep`.

### Run Identity, Runtime, VRAM & Artifact Provenance

- **Round / Assignment:** `R313 / A853` (`D-192-consistency-modernbert-marks-and-role-sweep`, `D-192` P2 / `D-206` / `D-161` / `D-191` / `LY-01`)
- **Pinned Base SHA:** `263fc44c3ad5a5f77f8fce6f4b2c6c159cbdeb23`
- **GPU & Lease (`D-069` / `D-081`):** `NVIDIA GeForce RTX 3090` (`gq` lease `ff9cf075cf`, claim `gpu.3090:1` + `cpu:4`, thread caps `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, estimate `18m`, wall `41s`, script `total_s = 35.8339 s`)
- **ModernBERT Role+Mark Scorer (`/work/embed-write/output/hf-rhetorical-moves-v1`, `bf16`, `hf:strict_5pct:d191=1:308dd93d6b7733ea`, `apply_d191_overrides=true`, `states_own_conclusion` floor `0.50`):**
  - Load time: `1.1388 s` · Sections evaluated: `379` (`12,210` sentences) · Scoring total: `14.7378 s` · Section latency median / p95 / max: `34.88 ms` / `69.06 ms` / `204.83 ms` · Peak VRAM: `914.40 MB`
  - Freed cleanly (`gc.collect()` + `torch.cuda.empty_cache()`) before loading `BAAI/bge-m3`
- **BGE-M3 Embedder (`BAAI/bge-m3`, `bf16`, `cls_l2_norm`, `1024`-dim, `batch_size=32`):**
  - Unique sentences embedded: `602` · Load time: `2.7415 s` · Embed time: `1.2377 s` · Peak VRAM: `2440.49 MB`
  - Freed cleanly before loading `DeBERTa-v3-large` NLI
- **DeBERTa-NLI (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `fp16`, `batch_size=32`):**
  - Load time: `1.5640 s` · Directed pairs evaluated: `478` across `34` batches · Peak VRAM: `1874.17 MB` · Overall peak CUDA VRAM: **`2440.49 MB`** (~`2.38 GB` / `24 GB`)
- **Counts-Only Output Artifact (gitignored, `0o600`, zero raw prose):**
  - Path: `/work/embed-write/output/d192-consistency-modernbert-marks-sweep-r313/summary.json`
  - SHA-256: `0cc8ef66f1ab4e27428f46aefe7358bf2cd7ca5b18a0039b30b2c442e093b782`

### 4-Arm Pareto Frontier (Shared `BAAI/bge-m3` Embeddings & Cached `DeBERTa-v3-large` NLI)

Arms evaluated on identical documents and embeddings (`uncached_nli_latency_ms` timed directly on each arm's exact candidate pairs):
1. `arm_no_roles`: unfiltered baseline (reproducing `A793`/`A803`/`A851` baseline).
2. `arm_finding_only`: `role_label` in `DEFAULT_TARGET_ROLES` (`report_finding_or_observation`), `marks=()` (reproducing `A851`).
3. `arm_finding_plus_conclusion_mark`: `DEFAULT_TARGET_ROLES` OR `states_own_conclusion` (`>= 0.50` floor per `D-191` Option A, matching wired production `R313/A833` `role_match or mark_match`).
4. `arm_claim_roles_plus_conclusion_mark`: widened factual claim roles (`report_finding_or_observation`, `explain_mechanism_or_cause`, `propose_or_recommend`, `state_limitation_or_caveat`, `define_or_classify`) OR `states_own_conclusion`.

#### 1. Condition 1 (`unperturbed_baseline`) & Condition 4 (`semantic_negation_perturbed`) Pareto Table

| Prefilter | Arm | C1 Pairs (`%` Cut vs `no_roles`) | C1 Docs / Firing Rate | C1 Uncached NLI Latency (`Delta`) | C4 Pos Pass | C4 AUROC (`Delta`) | C4 Prec @ `0.70` | C4 Recall @ `0.70` (`Delta`) | C4 F1 @ `0.70` (`Delta`) | C4 TP / FP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lexical (`>= 0.25`) | `arm_no_roles` | `12` (`0.0%`) | `0/40` (`0.0000`) | `62.44 ms` (`0.00 ms`) | `1.0000` | `1.000000` (`0.000000`) | `1.000000` | `0.950000` (`0.000000`) | `0.974359` (`0.000000`) | `38 / 0` |
| Lexical (`>= 0.25`) | `arm_finding_only` | `0` (`-100.0%`) | `0/40` (`0.0000`) | `0.00 ms` (`-62.44 ms`) | `0.1500` | `0.575000` (`-0.425000`) | `1.000000` | `0.150000` (`-0.800000`) | `0.260870` (`-0.713489`) | `6 / 0` |
| Lexical (`>= 0.25`) | `arm_finding_plus_conclusion_mark` | `0` (`-100.0%`) | `0/40` (`0.0000`) | `0.00 ms` (`-62.44 ms`) | `0.5500` | `0.775000` (`-0.225000`) | `1.000000` | `0.500000` (`-0.450000`) | `0.666667` (`-0.307692`) | `20 / 0` |
| Lexical (`>= 0.25`) | `arm_claim_roles_plus_conclusion_mark` | `1` (`-91.67%`) | `0/40` (`0.0000`) | `43.75 ms` (`-18.69 ms`) | `0.7500` | `0.875000` (`-0.125000`) | `1.000000` | `0.700000` (`-0.250000`) | `0.823529` (`-0.150830`) | `28 / 0` |
| Dense `0.65` | `arm_no_roles` | `54` (`0.0%`) | `2/40` (`0.0500`) | `310.11 ms` (`0.00 ms`) | `1.0000` | `1.000000` (`0.000000`) | `1.000000` | `0.950000` (`0.000000`) | `0.974359` (`0.000000`) | `38 / 0` |
| Dense `0.65` | `arm_finding_only` | `0` (`-100.0%`) | `0/40` (`0.0000`) | `0.00 ms` (`-310.11 ms`) | `0.1500` | `0.575000` (`-0.425000`) | `1.000000` | `0.150000` (`-0.800000`) | `0.260870` (`-0.713489`) | `6 / 0` |
| Dense `0.65` | `arm_finding_plus_conclusion_mark` | `3` (`-94.44%`) | `0/40` (`0.0000`) | `34.14 ms` (`-275.98 ms`) | `0.5500` | `0.775000` (`-0.225000`) | `1.000000` | `0.500000` (`-0.450000`) | `0.666667` (`-0.307692`) | `20 / 0` |
| Dense `0.65` | `arm_claim_roles_plus_conclusion_mark` | `8` (`-85.19%`) | `1/40` (`0.0250`) | `51.93 ms` (`-258.19 ms`) | `0.7500` | `0.875000` (`-0.125000`) | `1.000000` | `0.700000` (`-0.250000`) | `0.823529` (`-0.150830`) | `28 / 0` |
| Dense `0.70` | `arm_no_roles` | `22` (`0.0%`) | `1/40` (`0.0250`) | `138.93 ms` (`0.00 ms`) | `1.0000` | `1.000000` (`0.000000`) | `1.000000` | `0.950000` (`0.000000`) | `0.974359` (`0.000000`) | `38 / 0` |
| Dense `0.70` | `arm_finding_only` | `0` (`-100.0%`) | `0/40` (`0.0000`) | `0.00 ms` (`-138.93 ms`) | `0.1500` | `0.575000` (`-0.425000`) | `1.000000` | `0.150000` (`-0.800000`) | `0.260870` (`-0.713489`) | `6 / 0` |
| Dense `0.70` | `arm_finding_plus_conclusion_mark` | `1` (`-95.45%`) | `0/40` (`0.0000`) | `34.53 ms` (`-104.40 ms`) | `0.5500` | `0.775000` (`-0.225000`) | `1.000000` | `0.500000` (`-0.450000`) | `0.666667` (`-0.307692`) | `20 / 0` |
| Dense `0.70` | `arm_claim_roles_plus_conclusion_mark` | `3` (`-86.36%`) | `0/40` (`0.0000`) | `39.25 ms` (`-99.68 ms`) | `0.7500` | `0.875000` (`-0.125000`) | `1.000000` | `0.700000` (`-0.250000`) | `0.823529` (`-0.150830`) | `28 / 0` |

#### 2. Conditions 1 (Rule-Only), 2 (`quantity_perturbed`), & 3 (`date_perturbed`) Invariance Across All 4 Arms

Across all 4 arms (`arm_no_roles`, `arm_finding_only`, `arm_finding_plus_conclusion_mark`, `arm_claim_roles_plus_conclusion_mark`), paired deltas vs `arm_no_roles` are identically `0`:
- **Condition 1 rule-only:** `5/40` (`0.1250`), `63` numerical conflicts (`60` qty, `3` date), `638` pairs checked (delta `0`).
- **Condition 2 (`quantity_perturbed`):** `40/40` (`1.0000`) recall, `0/40` control FP (delta `0.0000`).
- **Condition 3 (`date_perturbed`):** `40/40` (`1.0000`) recall, `0/40` control FP (delta `0.0000`).

#### 3. Role + `states_own_conclusion` Mark Retention Breakdown Across Filtered Arms

| Population | `arm_finding_only` (Role Only) | `arm_finding_plus_conclusion_mark` (`role_only` / `mark_only` / `both`) | `arm_claim_roles_plus_conclusion_mark` (`role_only` / `mark_only` / `both`) | `states_own_conclusion` Active |
| --- | --- | --- | --- | --- |
| Condition 1 sentences (`n=480`) | `18 / 480` (`3.75%`) | `133 / 480` (`27.71%`; `6` / `115` / `12`) | `210 / 480` (`43.75%`; `83` / `69` / `58`) | `127 / 480` (`26.46%`) |
| Condition 2 sentences (`n=80`) | `24 / 80` (`30.00%`) | `26 / 80` (`32.50%`; `24` / `2` / `0`) | `38 / 80` (`47.50%`; `36` / `2` / `0`) | `2 / 80` (`2.50%`) |
| Condition 3 sentences (`n=80`) | `7 / 80` (`8.75%`) | `14 / 80` (`17.50%`; `4` / `7` / `3`) | `17 / 80` (`21.25%`; `7` / `7` / `3`) | `10 / 80` (`12.50%`) |
| Condition 4 pos sentences (`n=80`) | `15 / 80` (`18.75%`) | `46 / 80` (`57.50%`; `7` / `31` / `8`) | `64 / 80` (`80.00%`; `25` / `8` / `31`) | `39 / 80` (`48.75%`) |
| Condition 4 pos pairs (`n=40`) | `6` both, `3` one, `31` neither | `22` both, `2` one, `16` neither | `30` both, `4` one, `6` neither | — |
| Condition 4 ctrl sentences (`n=80`) | `10 / 80` (`12.50%`) | `24 / 80` (`30.00%`; `5` / `14` / `5`) | `30 / 80` (`37.50%`; `11` / `7` / `12`) | `19 / 80` (`23.75%`) |
| Condition 4 ctrl pairs (`n=40`) | `0` both, `10` one, `30` neither | `4` both, `16` one, `20` neither | `6` both, `18` one, `16` neither | — |

### Key Provisional Findings (`R313/A853`)

1. **Wired production (`arm_finding_plus_conclusion_mark`, `R313/A833`) recovers `+35 pp` Condition 4 recall (`3.3x`) at `0/40` unperturbed baseline NLI firing:** Unioning `states_own_conclusion` (`>= 0.50` floor per `D-191`) lifts Condition 4 recall from `0.1500` (`6/40`) to `0.5000` (`20/40`, F1 `0.260870 -> 0.666667`, AUROC `0.575000 -> 0.775000`, Precision `1.000000`, `0` FP) while still cutting Condition 1 unperturbed NLI pairs by **`94.44%` at dense `0.65` (`54 -> 3`, `9.08x` speedup)** and **`95.45%` at dense `0.70` (`22 -> 1`, `4.02x` speedup)** with **`0/40` baseline factual firing** across all three prefilters.
2. **Widening `target_roles` to the 5 factual claim roles + `states_own_conclusion` (`arm_claim_roles_plus_conclusion_mark`) extends the Pareto frontier further:** Condition 4 recall rises to **`0.7000` (`28/40`, F1 `0.823529`, AUROC `0.875000`, Precision `1.000000`, `0` FP)** while cutting Condition 1 NLI pairs by **`86.36%` at dense `0.70` (`22 -> 3`, `3.54x` speedup, `0/40` baseline firing)** and **`85.19%` at dense `0.65` (`54 -> 8`, `5.97x` speedup, `1/40` baseline firing)**.
3. **Provisional caveat:** All metrics remain **LLM-built / public-OOD synthetic-perturbation provisional** (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict); any change to `DEFAULT_TARGET_ROLES` in product code awaits expert-calibrated evaluation.

### Invariants Verified (`R313/A853`)

- **I2 (same-level only):** Verified (`i2_sentence_level_only = true`, `lint_levels.py` clean).
- **I4 / I6 (unwired & default-OFF):** Verified (`i4_unwired_by_design = true`, `i6_default_off_verified = true`, `signal_gates` 0 violations).
- **I8 (no aggregate score / counts-only):** Verified (`i8_clean = true`, `lint_no_aggregate.py` clean, `0o600` counts-only `summary.json`, zero raw prose).
- **I9 (offline & zero top-level ML imports):** Verified (`i9_offline_local_only = true`, `"torch"`/`"transformers"`/`"numpy"` absent from `sys.modules` in `.venv`, `local_files_only=True`, `$0.00` USD).
- **D-197 (non-directive labels) & D-198 (symmetric pair structure):** Verified (`d197_violations = 0`, `d198_violations = 0`).
