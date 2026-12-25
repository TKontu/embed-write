# D-192 Priority 3: Live GPU Source-Coverage Validation on Public OOD-01 Docs (R313/A760)

> **Basis & Status:** **Public-OOD synthetic perturbation validation (provisional, `expert_count = 0`, `$0.00` USD, zero private corpus text, zero `test_half`).** This is an offline empirical calibration study, **not** a gate verdict. Per invariant `I6`, `DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"` remains **OFF** and `analysis/source_coverage.py` remains unwired from the live editor and `service/live_analysis_server.py`.

## 1. Run Provenance & Hardware

| Field | Value |
| --- | --- |
| Round / Assignment | `R313/A760` (`D-192` Priority 3, `AD-04`/`AD-08`, `D-195`, `D-197`, `I2`/`I4`/`I6`/`I8`/`I9`) |
| `gq` Lease ID | `1c1639e418` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=1`, wall time `1m46s` of `12m` est.) |
| Device | `NVIDIA GeForce RTX 3090` |
| Embedder | `BAAI/bge-m3` (`1024`-dim, `bf16` autocast, CLS pooling + L2 norm, `local_files_only=True`) |
| Directional NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `draft_sentence => input_fact`, `local_files_only=True`) |
| Input Dataset | `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`40` public open-license OOD-01 docs, `0` `test_half`, `0` private) |
| Input SHA-256 | `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7` |
| Output Artifact | `/work/embed-write/output/d192-source-coverage-r313/validation_summary.json` (counts-only, zero raw text) |
| Output SHA-256 | `85f4cc5a5fe61a461b9415830416d336a81fb822799c720ba13d28cbfaf51aee` |
| Protocol Parameters | `seed=192301`, `facts_per_doc=4`, `top_k=3`, `level="sentence"` (I2), default thresholds: sim `0.55` (partial `0.35`), ent `0.60` (partial `0.35`) |

### Runtime & Resource Profile

| Metric | Observed Value |
| --- | --- |
| Eligible documents evaluated | `40` (`7,581` draft sentences total; `7,573` unique sentences embedded once) |
| Facts evaluated per condition | `160` (`480` total fact evaluations across 3 conditions) |
| BGE-M3 embedding time | `12.7356 s` (`1.68 ms` / unique sentence) |
| Top-`k` retrieval time (`retrieval_only`) | `9.3828 s` (`19.55 ms` / fact across 480 evaluations) |
| DeBERTa-NLI time | `53.1616 s` across `1,440` NLI calls (`36.92 ms` / NLI call, `110.75 ms` / fact at `top_k=3`) |
| Peak PyTorch VRAM allocated | `2,703.92 MB` (`gq` total GPU memory footprint: `3.9 / 24 GB`) |

## 2. Perturbation Protocol

For each of the `40` public OOD-01 documents (all `40` have `>= 2` non-empty sections and at least one section with `>= 2` sentences), with `seed=192301`:

1. **`present_intact`** (ground truth: **addressed**): `4` sentences sampled from a randomly chosen target section checked against the intact document (`160` facts).
2. **`omitted_section_drop`** (ground truth: **omitted**, modulo natural cross-section restatement): the same `4` target-section sentences checked against the document with the target section removed (`160` facts).
3. **`omitted_cross_doc`** (ground truth: **omitted**, strict negative control): `4` sentences sampled from a different public OOD-01 document checked against the intact document (`160` facts).

Each condition was run through `analysis.source_coverage.check_source_coverage(..., top_k=3)` in two modes:
- `retrieval_only` (`entailment_fn=None`, `layer="provisional"`, `method_ref="d192-source-coverage-retrieval"`)
- `retrieval_plus_nli` (`entailment_fn=DeBERTa-NLI`, `layer="confirmed"`, `method_ref="d192-source-coverage-nli"`)

## 3. Per-Condition Distributions & Tallies

### `retrieval_only` (`layer="provisional"`, defaults: addressed `>= 0.55`, partial `[0.35, 0.55)`, unaddressed `< 0.35`)

| Condition | Facts | Addressed | Partial | Unaddressed | `best_similarity` Mean | Median | p10 | p90 | Min / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `present_intact` | 160 | 160 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 / 1.0000 |
| `omitted_section_drop` | 160 | 156 | 4 | 0 | 0.6556 | 0.6412 | 0.5754 | 0.7504 | 0.5108 / 0.9517 |
| `omitted_cross_doc` | 160 | 57 | 103 | 0 | 0.5330 | 0.5326 | 0.4573 | 0.6016 | 0.3778 / 0.7217 |

### `retrieval_plus_nli` (`layer="confirmed"`, defaults: addressed `>= 0.60`, partial `[0.35, 0.60)`, unaddressed `< 0.35`)

| Condition | Facts | Addressed | Partial | Unaddressed | `best_entailment` Mean | Median | p10 | p90 | Min / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `present_intact` | 160 | 160 | 0 | 0 | 0.9615 | 0.9746 | 0.9069 | 0.9945 | 0.7519 / 0.9981 |
| `omitted_section_drop` | 160 | 6 | 0 | 154 | 0.0573 | 0.0062 | 0.0008 | 0.1258 | 0.0000 / 0.9940 |
| `omitted_cross_doc` | 160 | 1 | 1 | 158 | 0.0277 | 0.0093 | 0.0013 | 0.0534 | 0.0000 / 0.6537 |

## 4. `retrieval_only` vs `retrieval_plus_nli` Separation Comparison

Omission detection metrics treat the omitted control as the positive class and `present_intact` as the negative class (`160` vs `160`). Both `strict_unaddressed` (`observation == "unaddressed_source_item"`) and `non_addressed` (`observation != "addressed_source_item"`) are reported.

### Pair A: `present_intact` vs `omitted_cross_doc` (strict negative control)

| Mode | AUROC (Sim) | AUROC (Ent) | Criterion | Precision | Recall | F1 | Balanced Acc | TP / FP / TN / FN |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `retrieval_only` | 1.0000 | — | `strict_unaddressed` (`< 0.35`) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 / 0 / 160 / 160 |
| `retrieval_only` | 1.0000 | — | `non_addressed` (`< 0.55`) | 1.0000 | 0.6438 | 0.7833 | 0.8219 | 103 / 0 / 160 / 57 |
| `retrieval_plus_nli` | 1.0000 | 1.0000 | `strict_unaddressed` (`< 0.35`) | 1.0000 | 0.9875 | 0.9937 | 0.9938 | 158 / 0 / 160 / 2 |
| `retrieval_plus_nli` | 1.0000 | 1.0000 | `non_addressed` (`< 0.60`) | 1.0000 | 0.9938 | 0.9969 | 0.9969 | 159 / 0 / 160 / 1 |

### Pair B: `present_intact` vs `omitted_section_drop` (same-doc section removal)

| Mode | AUROC (Sim) | AUROC (Ent) | Criterion | Precision | Recall | F1 | Balanced Acc | TP / FP / TN / FN |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `retrieval_only` | 1.0000 | — | `strict_unaddressed` (`< 0.35`) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 / 0 / 160 / 160 |
| `retrieval_only` | 1.0000 | — | `non_addressed` (`< 0.55`) | 1.0000 | 0.0250 | 0.0488 | 0.5125 | 4 / 0 / 160 / 156 |
| `retrieval_plus_nli` | 1.0000 | 0.9900 | `strict_unaddressed` (`< 0.35`) | 1.0000 | 0.9625 | 0.9809 | 0.9812 | 154 / 0 / 160 / 6 |
| `retrieval_plus_nli` | 1.0000 | 0.9900 | `non_addressed` (`< 0.60`) | 1.0000 | 0.9625 | 0.9809 | 0.9812 | 154 / 0 / 160 / 6 |

## 5. Threshold Sensitivity Sweep

Computed directly from the recorded per-fact `best_similarity` and `best_entailment` values (predicted omitted iff value `< threshold`, no extra GPU calls).

### Cosine Similarity Sweep (`BAAI/bge-m3`)

| Threshold | Cross-Doc Prec | Cross-Doc Rec | Cross-Doc F1 | Cross-Doc BalAcc | Section-Drop Prec | Section-Drop Rec | Section-Drop F1 | Section-Drop BalAcc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| 0.45 | 1.0000 | 0.0938 | 0.1714 | 0.5469 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| 0.55 | 1.0000 | 0.6438 | 0.7833 | 0.8219 | 1.0000 | 0.0250 | 0.0488 | 0.5125 |
| 0.65 | 1.0000 | 0.9625 | 0.9809 | 0.9812 | 1.0000 | 0.5375 | 0.6992 | 0.7688 |
| 0.75 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.8938 | 0.9439 | 0.9469 |
| 0.85 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9875 | 0.9937 | 0.9938 |

### Directional Entailment Sweep (`DeBERTa-v3-large-mnli-fever-anli-ling-wanli`)

| Threshold | Cross-Doc Prec | Cross-Doc Rec | Cross-Doc F1 | Cross-Doc BalAcc | Section-Drop Prec | Section-Drop Rec | Section-Drop F1 | Section-Drop BalAcc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35 | 1.0000 | 0.9875 | 0.9937 | 0.9938 | 1.0000 | 0.9625 | 0.9809 | 0.9812 |
| 0.45 | 1.0000 | 0.9938 | 0.9969 | 0.9969 | 1.0000 | 0.9625 | 0.9809 | 0.9812 |
| 0.55 | 1.0000 | 0.9938 | 0.9969 | 0.9969 | 1.0000 | 0.9625 | 0.9809 | 0.9812 |
| 0.65 | 1.0000 | 0.9938 | 0.9969 | 0.9969 | 1.0000 | 0.9688 | 0.9841 | 0.9844 |
| 0.75 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9750 | 0.9873 | 0.9875 |
| 0.85 | 0.9756 | 1.0000 | 0.9877 | 0.9875 | 0.9753 | 0.9875 | 0.9814 | 0.9812 |

## 6. Calibration Takeaways

1. **Default retrieval-only thresholds (`0.35` / `0.55`) are miscalibrated for BGE-M3 dense cosine similarity.** Because `BAAI/bge-m3` CLS embeddings on technical prose have a high cosine floor (`omitted_cross_doc` min `0.3778`, median `0.5326`; `omitted_section_drop` min `0.5108`, median `0.6412`), `retrieval_only` at the default thresholds flags `0 / 160` strict-unaddressed omissions in both controls and only `4 / 160` (`2.5%`) non-addressed omissions on `omitted_section_drop`. Retrieval alone should be treated strictly as candidate generation (not an omission detector) unless thresholds are re-calibrated upward (and even then, paraphrased real-world coverage will overlap heavily with same-doc `0.65–0.75` non-entailing neighbors).
2. **Directional DeBERTa-NLI (`retrieval_plus_nli`) is sharply bimodal and well-calibrated near `[0.45, 0.75]`.** Across `160` facts per condition, `omitted_cross_doc` and `omitted_section_drop` have median `best_entailment` of `0.0093` and `0.0062` (p90 `0.0534` and `0.1258`), while `present_intact` has median `0.9746` (min `0.7519`). At the default `0.60` / `0.35` NLI thresholds, `retrieval_plus_nli` achieves `F1 = 0.9969` (`non_addressed`) / `0.9937` (`strict_unaddressed`) on cross-doc omissions and `F1 = 0.9809` on section-drop omissions.
3. **Latency budget is practical for offline / background Stage-2 checks, not synchronous keystroke paths.** At `36.9 ms` per NLI call (`110.8 ms` per fact at `top_k=3`) and `2.7 GB` peak VRAM on RTX 3090, checking `20–40` source facts against a draft takes `~2–4.5 s` of NLI time after embeddings exist, fitting an asynchronous Stage-2 review lane (`AD-04`) once a gate passes.

## 7. Residuals & Limitations

- **Exact-sentence `present_intact` is an upper bound:** Because `present_intact` queries verbatim sentences present in the intact draft, `best_similarity = 1.0` and `best_entailment` (`min = 0.7519`, `median = 0.9746`) represent an upper bound. Real author drafts paraphrase, synthesize, or split source facts across sentences, which will lower both `best_similarity` and `best_entailment` for truly addressed facts; a future paraphrased-fact or human-annotated benchmark is required before setting production thresholds or opening a gate.
- **Natural cross-section restatement in `omitted_section_drop`:** Removing a section does not guarantee that none of its claims are restated in an abstract, introduction, or conclusion. The `6 / 160` section-drop facts with `best_entailment >= 0.60` (`max = 0.9940`) are consistent with legitimate cross-section restatement rather than necessarily NLI false negatives.
- **Zero expert judgment / zero private corpus:** `expert_count = 0`, zero private corpus text, and zero `test_half` rows were touched. No gate is opened or passed by this run, and `DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"` remains OFF (`I6`).

---

## 8. Paraphrased-Fact Validation Addendum (R313/A764)

> **Basis & Status:** **Public-OOD LLM-paraphrased synthetic perturbation provisional (`expert_count = 0`, `$0.00` USD, zero private corpus text, zero `test_half`).** This is an offline empirical calibration addendum addressing the Section 7 verbatim upper-bound residual, **not** a gate verdict. Per invariant `I6`, `DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"` remains **OFF** and `analysis/source_coverage.py` remains unwired from the live editor and `service/live_analysis_server.py`.

### 8.1 Run Provenance, `gq` Leases & Artifacts

| Field | Value |
| --- | --- |
| Round / Assignment | `R313/A764` (`D-192` Priority 3, `AD-04`/`AD-08`, `D-195`, `D-196`, `D-197`, `D-089`, `D-102`, `I2`/`I4`/`I6`/`I8`/`I9`) |
| Step 3a — Paraphrase Lease | `gq` lease `88220497ec` (`llm=gemma-26b-gguf`, `$GQ_MODEL=gemma-26b-gguf`, wall time `1m36s` of `10m` est., `90.2872 s` generation) |
| Step 3a — D-089/D-196 Unload | `unloaded: c0.gemma-26b-gguf` (unloaded inside the run's own lease via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`) |
| Step 3b — GPU Validation Lease | `gq` lease `c2c3801bf3` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `3.9 / 24 GB` GPU memory, `6m` active of `12m` est.) |
| Device & Models | `NVIDIA GeForce RTX 3090`; `BAAI/bge-m3` (`bf16`, `local_files_only=True`) + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`, `local_files_only=True`) |
| Input Dataset | `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`sha256: 81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`) |
| Paraphrases Artifact | `/work/embed-write/output/d192-source-coverage-r313/paraphrases_gemma26b.jsonl` (`0o600`, gitignored) |
| Paraphrases SHA-256 | `88d265986c3a1eb0da96154577faffe85f07145055681ae792f8711634e58f00` |
| Validation Summary Artifact | `/work/embed-write/output/d192-source-coverage-r313/validation_paraphrase_summary.json` (counts-only, zero raw text, `0o600`, gitignored) |
| Validation Summary SHA-256 | `90f79cdad06972e87de815e6ee4aff3474d76fd8af336dd99a3613a312e9f466` |
| Runtime Profile (Step 3b) | `40` docs, `7,581` draft sentences (`7,733` unique sentences incl. 160 paraphrases), `160` facts/condition (`640` fact evals across 4 conditions); BGE-M3 `20.0064 s`, retrieval `31.3640 s`, DeBERTa-NLI `223.4913 s` across `1,920` calls, peak PyTorch VRAM `2,703.92 MB` |

### 8.2 Paraphrase Diversity & Number-Preservation Diagnostics (LLM-Built, Counts-Only)

| Metric | Value |
| --- | ---: |
| Total `target_facts` paraphrased (`seed=192301`, `facts_per_doc=4`) | `160` |
| Non-exact paraphrases (`exact_match == False`) | `160 / 160` (`100.0%`) |
| Retries / Failures / Fallbacks | `0` / `0` / `0` |
| Token Jaccard (lowercase alphanumeric) — Mean / Median / p90 | `0.4434` / `0.4176` / `0.6770` |
| Numeric-token preservation rate (mean fraction preserved) | `0.9688` (`96.88%`) |
| Mean word-length ratio (`paraphrase / original`) | `0.9789` |

### 8.3 `present_paraphrased` vs `present_intact` and Omission Controls (4-Condition Distributions)

#### `retrieval_only` (`layer="provisional"`, defaults: addressed `>= 0.55`, partial `[0.35, 0.55)`, unaddressed `< 0.35`)

| Condition | Facts | Addressed | Partial | Unaddressed | `best_similarity` Mean | Median | p10 | p90 | Min / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `present_intact` | 160 | 160 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 / 1.0000 |
| `present_paraphrased` | 160 | 160 | 0 | 0 | 0.9128 | 0.9298 | 0.8265 | 0.9702 | 0.7087 / 0.9820 |
| `omitted_section_drop` | 160 | 156 | 4 | 0 | 0.6556 | 0.6412 | 0.5754 | 0.7504 | 0.5108 / 0.9517 |
| `omitted_cross_doc` | 160 | 57 | 103 | 0 | 0.5330 | 0.5326 | 0.4573 | 0.6016 | 0.3778 / 0.7217 |

#### `retrieval_plus_nli` (`layer="confirmed"`, defaults: addressed `>= 0.60`, partial `[0.35, 0.60)`, unaddressed `< 0.35`)

| Condition | Facts | Addressed | Partial | Unaddressed | `best_entailment` Mean | Median | p10 | p90 | Min / Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `present_intact` | 160 | 160 | 0 | 0 | 0.9615 | 0.9746 | 0.9069 | 0.9945 | 0.7519 / 0.9981 |
| `present_paraphrased` | 160 | 150 | 5 | 5 | 0.9480 | 0.9969 | 0.9341 | 0.9986 | 0.0184 / 0.9993 |
| `omitted_section_drop` | 160 | 6 | 0 | 154 | 0.0573 | 0.0062 | 0.0008 | 0.1258 | 0.0000 / 0.9940 |
| `omitted_cross_doc` | 160 | 1 | 1 | 158 | 0.0277 | 0.0093 | 0.0013 | 0.0534 | 0.0000 / 0.6537 |

### 8.4 Paraphrased Separation: `retrieval_only` vs `retrieval_plus_nli`

Omission detection treats the omitted control as the positive class and `present_paraphrased` as the negative class (`160` vs `160`).

#### Pair C: `present_paraphrased` vs `omitted_cross_doc`

| Mode | AUROC (Sim) | AUROC (Ent) | Criterion | Precision | Recall | F1 | Balanced Acc | TP / FP / TN / FN |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `retrieval_only` | 0.9999 | — | `strict_unaddressed` (`< 0.35`) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 / 0 / 160 / 160 |
| `retrieval_only` | 0.9999 | — | `non_addressed` (`< 0.55`) | 1.0000 | 0.6438 | 0.7833 | 0.8219 | 103 / 0 / 160 / 57 |
| `retrieval_plus_nli` | 0.9999 | 0.9971 | `strict_unaddressed` (`< 0.35`) | 0.9693 | 0.9875 | 0.9783 | 0.9781 | 158 / 5 / 155 / 2 |
| `retrieval_plus_nli` | 0.9999 | 0.9971 | `non_addressed` (`< 0.60`) | 0.9408 | 0.9938 | 0.9666 | 0.9656 | 159 / 10 / 150 / 1 |

#### Pair D: `present_paraphrased` vs `omitted_section_drop`

| Mode | AUROC (Sim) | AUROC (Ent) | Criterion | Precision | Recall | F1 | Balanced Acc | TP / FP / TN / FN |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `retrieval_only` | 0.9868 | — | `strict_unaddressed` (`< 0.35`) | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0 / 0 / 160 / 160 |
| `retrieval_only` | 0.9868 | — | `non_addressed` (`< 0.55`) | 1.0000 | 0.0250 | 0.0488 | 0.5125 | 4 / 0 / 160 / 156 |
| `retrieval_plus_nli` | 0.9868 | 0.9934 | `strict_unaddressed` (`< 0.35`) | 0.9686 | 0.9625 | 0.9655 | 0.9656 | 154 / 5 / 155 / 6 |
| `retrieval_plus_nli` | 0.9868 | 0.9934 | `non_addressed` (`< 0.60`) | 0.9390 | 0.9625 | 0.9506 | 0.9500 | 154 / 10 / 150 / 6 |

### 8.5 Paraphrased Threshold Sensitivity Sweep

#### Cosine Similarity Sweep (`BAAI/bge-m3`, `present_paraphrased` vs controls)

| Threshold | Cross-Doc Prec | Cross-Doc Rec | Cross-Doc F1 | Cross-Doc BalAcc | Section-Drop Prec | Section-Drop Rec | Section-Drop F1 | Section-Drop BalAcc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| 0.45 | 1.0000 | 0.0938 | 0.1714 | 0.5469 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| 0.55 | 1.0000 | 0.6438 | 0.7833 | 0.8219 | 1.0000 | 0.0250 | 0.0488 | 0.5125 |
| 0.65 | 1.0000 | 0.9625 | 0.9809 | 0.9812 | 1.0000 | 0.5375 | 0.6992 | 0.7688 |
| 0.75 | 0.9756 | 1.0000 | 0.9877 | 0.9875 | 0.9728 | 0.8938 | 0.9316 | 0.9344 |
| 0.85 | 0.8840 | 1.0000 | 0.9384 | 0.9344 | 0.8827 | 0.9875 | 0.9322 | 0.9281 |

#### Directional Entailment Sweep (`DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `present_paraphrased` vs controls)

| Threshold | Cross-Doc Prec | Cross-Doc Rec | Cross-Doc F1 | Cross-Doc BalAcc | Section-Drop Prec | Section-Drop Rec | Section-Drop F1 | Section-Drop BalAcc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35 | 0.9693 | 0.9875 | 0.9783 | 0.9781 | 0.9686 | 0.9625 | 0.9655 | 0.9656 |
| 0.45 | 0.9578 | 0.9938 | 0.9755 | 0.9750 | 0.9565 | 0.9625 | 0.9595 | 0.9594 |
| 0.55 | 0.9521 | 0.9938 | 0.9725 | 0.9719 | 0.9506 | 0.9625 | 0.9565 | 0.9562 |
| 0.65 | 0.9408 | 0.9938 | 0.9666 | 0.9656 | 0.9394 | 0.9688 | 0.9538 | 0.9531 |
| 0.75 | 0.9357 | 1.0000 | 0.9668 | 0.9656 | 0.9341 | 0.9750 | 0.9541 | 0.9531 |
| 0.85 | 0.9302 | 1.0000 | 0.9639 | 0.9625 | 0.9294 | 0.9875 | 0.9576 | 0.9562 |

### 8.6 Calibration Takeaways & Residuals

1. **Paraphrasing confirms the retrieval-only ceiling predicted in Section 6.** Under non-verbatim paraphrases (mean token Jaccard `0.4434`), `present_paraphrased` BGE-M3 similarity drops from `1.0000` to mean `0.9128` (`p10 = 0.8265`, `min = 0.7087`), overlapping with `omitted_section_drop` (`p90 = 0.7504`, `max = 0.9517`). On section-drop omissions, cosine AUROC drops from `1.0000` to `0.9868`, and even an oracle cosine threshold (`0.75` or `0.85`) caps at `F1 = 0.9316–0.9322` (`4` FPs at `0.75`, `21` FPs at `0.85`).
2. **Directional DeBERTa-NLI holds up strongly under non-verbatim paraphrasing.** `present_paraphrased` achieves `best_entailment` mean `0.9480` and median `0.9969` (`p10 = 0.9341`), with `150 / 160` addressed, `5 / 160` partial, and `5 / 160` unaddressed. Across the `160` vs `160` comparisons, NLI achieves `AUROC = 0.9971` (`F1 = 0.9783`, `BalAcc = 0.9781` at `< 0.35`) against `omitted_cross_doc` and `AUROC = 0.9934` (`F1 = 0.9655`, `BalAcc = 0.9656` at `< 0.35`) against `omitted_section_drop`.
3. **Strict unaddressed threshold (`0.35`) is better calibrated than `0.60` for flagging omissions on paraphrased facts.** In the entailment sweep, `0.35` maximizes both F1 and balanced accuracy on both controls (`0.9783` / `0.9655` vs `0.9666` / `0.9506` at `0.60`), because raising the omission cutoff from `0.35` to `0.60` doubles false-positive omission flags on paraphrased facts (`5` -> `10`) while recovering only `1` cross-doc and `0` section-drop omissions. Keeping `unaddressed_source_item` at `< 0.35` and `partial` in `[0.35, 0.60)` is empirically supported.
4. **Remaining residuals:**
   - **Single-sentence LLM paraphrases vs multi-sentence synthesis:** Real author drafts also split or synthesize source facts across multiple sentences, which single-sentence `level="sentence"` checks cannot capture (`I2`).
   - **Small tail of `5 / 160` (`3.1%`) low-entailment paraphrases (`min = 0.0184`):** Reflects a mix of minor LLM paraphrase drift (numbers preserved rate `96.88%`) and directional NLI false negatives on heavily reworded technical claims.
   - **Zero expert judgment / zero private corpus:** `expert_count = 0`, zero private corpus text, and zero `test_half` rows were touched. No gate is opened or passed, and `DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"` remains OFF (`I6`).
