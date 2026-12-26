# D-192 Priority 1: Live RTX 3090 Contextual Density & Batched DeBERTa-NLI Validation Pilot on Public OOD-01 Docs (R313/A785)

> **Basis & Status:** **LLM-built / public-OOD synthetic-perturbation provisional (`expert_count = 0`, `$0.00` USD, zero private corpus text, zero `test_half`, not a gate verdict).** Per invariant `I6`, `DEFAULT_FLUFF_FLAG` (`contextual_density`) remains **OFF** and `analysis/signals.py` is unchanged.

## 1. Run Provenance & Hardware

| Field | Value |
| --- | --- |
| Round / Assignment | `R313/A785` (`D-192` P1 / `LY-01`, `I4`, `I6`, `I8`, `I9`, `D-197`) |
| `gq` Lease ID | `8235194312` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=1`, wall time `59s` / `1m` of `12m` est.) |
| Device | `NVIDIA GeForce RTX 3090` |
| Batched NLI Scorer | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `batch_size=32`, `local_files_only=True`) |
| Public Text Input | `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`40` public open-license OOD-01 docs: `30` arXiv + `10` Project Gutenberg, `use="main"`, `0` `test_half`, `0` private) |
| Public Text SHA-256 | `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7` |
| Move Role Labels Input | `/work/embed-write/output/distill-r313/labels.jsonl` (LLM-built `mv135p-r313-bundle:0ac18493de05` consensus roles, read-only) |
| Move Role Labels SHA-256 | `2b94cb4e3c09ce15721cf960c9a2c8dabfc32933a472d9999459bfeb0b423b94` |
| Output Artifact | `/work/embed-write/output/d192-fluff-pilot-r313/summary.json` (counts-only, `0o600`, zero raw text, gitignored) |
| Output SHA-256 | `981c968fcb49185750de51dbd74310b56767e6a8735d3b4a424b026dc8b3040d` |
| Protocol Parameters | `seed=192101`, `n_sections=40` (`1` section per distinct doc, `5` per area across all `8` OOD-01 areas), `max_sentences=12`, `entailment_threshold=0.85`, `max_concrete_density=0.08`, `context_window=3` |

### Runtime & Resource Profile

| Metric | Observed Value |
| --- | --- |
| Model load time (`local_files_only=True`) | `9.6930 s` |
| Total pilot elapsed time | `54.1460 s` |
| Peak PyTorch VRAM allocated | `1,295.61 MB` (`gq` total GPU footprint: `1.8 / 24 GB`) |
| Total NLI pairs scored | `1,373` across `120` batched `score_batch` calls (`0` unbatched calls) |
| Overall batch latency (median / p95 / max) | `167.21 ms` / `377.11 ms` / `1,978.62 ms` (cold first batch) |

## 2. Evaluation Conditions & Results

All three conditions ran through `analysis.fluff_pacing.detect_fluff` (with batched `entailment_fn.score_batch` where NLI is enabled).

### Condition 1: `unperturbed_baseline` (`40` real public OOD-01 sections, `471` sentences, `431` NLI pairs)

| Metric | Observed Value |
| --- | --- |
| `metadiscourse_low_density` firing count / rate | `0 / 471` (`0.0000`) |
| `contextual_restatement` firing count / rate (`>= 0.85`) | `20 / 431` NLI pairs (`0.0464`, `4.25%` of all `471` sentences) |
| Combined candidate count / rate | `20 / 471` (`0.0425`) |
| Baseline `entailment_prob` (mean / median / p90 / p95 / max) | `0.0772` / `0.0027` / `0.1382` / `0.7744` / `0.9973` |
| Rule-only section latency (median / p95) | `1.47 ms` / `16.10 ms` |
| Batched NLI section latency (median / p95) | `257.24 ms` / `993.79 ms` |
| Batched NLI `score_batch` latency (median / p95) | `251.62 ms` / `992.48 ms` |

### Condition 2: `metadiscourse_inserted` (`40` inserted framing/metadiscourse sentences + `471` surrounding real sentences, rule-only)

| Metric | Observed Value |
| --- | --- |
| Inserted metadiscourse TP / FN | `40` / `0` |
| Inserted `metadiscourse_low_density` recall | `1.0000` |
| Surrounding real-sentence false positives / rate | `0 / 471` (`0.0000`, delta vs baseline `0`) |
| Precision / F1 | `1.0000` / `1.0000` |
| Rule-only section latency (median / p95) | `1.25 ms` / `10.39 ms` |

### Condition 3: `restatement_vs_novel` (`40` deterministic clause-extracted restatements vs `40` cross-doc novel continuations, batched GPU DeBERTa-NLI)

| Metric | Observed Value |
| --- | --- |
| Exact tie-aware Mann-Whitney AUROC | `0.9750` |
| Default threshold (`0.85`) TP / FP / TN / FN | `39` / `0` / `40` / `1` |
| Default threshold (`0.85`) Precision / Recall / F1 | `1.0000` / `0.9750` / `0.9873` |
| Default threshold (`0.85`) Specificity / Balanced Accuracy | `1.0000` / `0.9875` |
| `restatement` `entailment_prob` (mean / median / p10 / p90 / min / max) | `0.9649` / `0.9939` / `0.9767` / `0.9987` / `0.0002` / `0.9990` |
| `novel` `entailment_prob` (mean / median / p10 / p90 / p95 / max) | `0.0113` / `0.0039` / `0.0008` / `0.0182` / `0.0256` / `0.1641` |
| Restatement lexical overlap (`exact_match` / token Jaccard mean / median / p10 / p90) | `3 / 40` exact / `0.5569` / `0.5068` / `0.3109` / `0.8594` |
| Section latency (median / p95 across `80` sections) | `139.31 ms` / `314.86 ms` |
| Batched `score_batch` latency (median / p95 across `80` batches) | `135.28 ms` / `310.81 ms` |

#### Threshold Sensitivity Sweep (`0.50`–`0.95`, predicted restatement iff `entailment_prob >= threshold`)

| Threshold | TP | FP | TN | FN | Precision | Recall | F1 | Specificity | Balanced Acc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.55 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.60 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.65 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.70 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.75 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.80 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.85 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.90 | 39 | 0 | 40 | 1 | 1.0000 | 0.9750 | 0.9873 | 1.0000 | 0.9875 |
| 0.95 | 38 | 0 | 40 | 2 | 1.0000 | 0.9500 | 0.9744 | 1.0000 | 0.9750 |

## 3. Invariants Verified

- **`I4` (`DiagnosticSignal` metadata):** Verified `fluff_candidates_to_signals` produces valid `confidence`, `method_ref`, and `layer` across all emitted candidates.
- **`I6` (Default-OFF flag):** `DEFAULT_FLUFF_FLAG.enabled == False`; `analysis/signals.py` untouched (`6` registered kinds, `0` violations in `analysis.signal_gates`).
- **`I8` & `D-197` (Non-directive, zero aggregate quality/score terms):** `lint_non_directive_label` passed on `FLUFF_DISPLAY_NAME`, `DEFAULT_FLUFF_FLAG.kind`, `FLUFF_METHOD_REF`, and every emitted `FluffCandidate` / `DiagnosticSignal` payload; zero `I8` banned terms in `summary.json`.
- **`I9` (Offline & public-only):** Zero top-level `numpy`/`torch`/`transformers` imports in `analysis/live_fluff_pilot.py`; `local_files_only=True`; `$0.00` USD API spend; zero private corpus, `test_half`, annotation, or `.env` access; counts-only `summary.json` (`0o600`, zero raw text).

## 4. Residuals & Limits

1. **Provisional synthetic-perturbation basis (`expert_count = 0`):** This pilot uses public open-license OOD-01 documents and synthetic deterministic perturbations. It does **not** establish expert agreement or pass `G-04` for `contextual_density`; `DEFAULT_FLUFF_FLAG` stays OFF until expert validation.
2. **Deterministic clause-extraction lexical overlap:** Condition 3 restatements are constructed deterministically via parenthetical stripping and clause extraction (median token Jaccard `0.5068`, `3/40` exact matches when no clean subclause existed). Free-form abstractive paraphrases have lower lexical overlap and should be evaluated in a follow-up local-LLM paraphrase pass (mirroring D-192 P3's Gemma-26B paraphrase stress test) before fixing production thresholds.
3. **Single FN outlier (`entailment_prob = 0.0002`):** One of `40` clause-extracted restatements scored `0.0002`, likely because naive punctuation-based clause splitting extracted a clause that lost a crucial negation or conditional scope from its anchor sentence.
4. **Move-role label taxonomy in `distill-r313`:** `distill-r313/labels.jsonl` uses the 9-role distilled taxonomy (which maps metadiscourse into `other` rather than a dedicated `signposting_or_metadiscourse` label). Consequently, baseline `metadiscourse_low_density` firing (`0 / 471`) only exercised the `other` + framing-phrase path; natural unperturbed firing under a dedicated `signposting_or_metadiscourse` classifier remains untested.
5. **Cold-batch latency tail:** The first GPU batch after model load incurred a `1,978.62 ms` warmup tail before settling to `135`–`252 ms` median per section (`<= 12` sentences). Production loopback serving (`service/live_analysis_server.py`) should keep a warm dummy forward pass at startup if sub-`500 ms` p95 is required.
