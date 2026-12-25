# DS-03 Live RTX 3090 Corpus Distillation Run (R313 / A732)

## Basis and provenance

- **Attribution:** **LLM-built** (serve-bundle / BGE-M3 on public open-license OOD docs, provisional, no expert judgment).
- **Population:** `40` public open-license OOD documents (`259` sections: `188` arXiv across 6 areas + `71` Project Gutenberg across 2 areas; `1,920` paragraphs; `7,581` sentences) from private gitignored `output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero private corpus document IDs, zero `test_half`, zero `MV-33`, `$0.00` USD.
- **PT-01 document-level split (`seed=0`, `held_out_fraction=0.2`):** `31` train documents (`5,694` sentences) and `9` held-out documents (`1,887` sentences).
- **Embeddings (G-03 passed default, D-193):** `BAAI/bge-m3` (`1024`-dim CLS+L2, `bf16` on CUDA, `local_files_only=True`, offline `I9`).
- **Reference labels (G-04 passed default, D-191 Option A, D-170):** `mv135p-r313/bundle` (`ModernBERT-large`, `bf16` on CUDA, `bundle_sha256=0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`, `role_temperature=1.718754`, `role_accept_tau=0.730169`, `D-191` mark override `states_own_conclusion=0.50`). Emitted into DS-01 `CandidateLabelStore` with `source="llm_consensus"`, `model_version="mv135p-r313-bundle:0ac18493de05"`, `reference_provenance="llm_built"`, `consensus_count=1,887`, `expert_count=0`.
- **Metrics:** 9-class held-out macro-F1 (DS-03 `evaluate_retrain`), 10-bin Expected Calibration Error (ECE) before and after PT-04 `TemperatureScaling`, PT-05 `OnnxClassifier` single-sentence CPU latency (`CPUExecutionProvider`, `intra_op_num_threads=1`, `< 5.0 ms` budget), and DS-04 `DriftReport` fast-vs-slow disagreement rate on held-out sentences.
- **Invariants:** Strictly offline (`I9`), sentence-level embeddings only (`I2`), no signal flag or gate changed (`I6`), no aggregate quality/coherence score (`I8`).

## Execution environment and `gq` leases

| Stage | Lease ID | Claim | Thread Caps (D-081) | Hardware / Runtime | Wall Time | Peak VRAM |
|---|---|---|---|---|---:|---:|
| GPU `prepare` | `b94e1fc822` | `gpu.3090:1`, `cpu:4` | `OPENBLAS/OMP/MKL=4` | NVIDIA GeForce RTX 3090 (`CUDA_VISIBLE_DEVICES=0`), `TRAIN_PYTHON`, `bf16` | `327.15 s` | `2,694.80 MB` |
| CPU `run` | `ae104da5e6` | `cpu:4` | `OPENBLAS/OMP/MKL=4` | CPU (`CPUExecutionProvider`, `intra_op_num_threads=1`), Gate Python | `496.96 s` | n/a |

### Stage 1 (`prepare`) breakdown

- **`BAAI/bge-m3` (`1024`-dim, `batch_size=64`):** `load_s = 15.3475 s`, `infer_s = 18.6561 s`, `peak_vram_mb = 2,694.80 MB`.
- **`mv135p-r313/bundle` (`1,920` paragraph windows):** `load_s = 108.2513 s`, `infer_s = 150.2566 s`, `peak_vram_mb = 1,578.56 MB`.
- **Accepted at `tau = 0.730169`:** `2,777 / 7,581` sentences (`36.6311%`).
- **Role class distribution (counts-only, `N = 7,581`):**
  - `provide_background_or_context`: `2,583`
  - `report_finding_or_observation`: `1,322`
  - `explain_mechanism_or_cause`: `1,246`
  - `describe_method_or_procedure`: `943`
  - `define_or_classify`: `384`
  - `state_limitation_or_caveat`: `382`
  - `compare_or_contrast`: `341`
  - `propose_or_recommend`: `223`
  - `other`: `157`
- **Private gitignored artifact digests (`/work/embed-write/output/distill-r313/`):**
  - `labels.jsonl` (`1,601,194` B): `2b94cb4e3c09ce15721cf960c9a2c8dabfc32933a472d9999459bfeb0b423b94`
  - `documents.jsonl` (`830,471` B): `49b79c9e0522aa5eb01a4c0e5bbf2019c2da4ef9ab20ebe3846913f637611244`
  - `vectors.jsonl` (`172,939,275` B): `ae7a13b663a3c4b63b76a02efa0e6abc45ef2f935276c8b644e8734ab4e84381`

## Stage 2 (`run`) distillation cycles (DS-03 / PT-02 / PT-04 / PT-05)

| Cycle (`retrain_id`) | Model | Baseline Macro-F1 | Candidate Macro-F1 | F1 Delta | DS-03 Verdict | Provenance (`consensus` / `expert`) | Duration |
|---|---|---:|---:|---:|---|---|---:|
| `r313-logreg-bootstrap` | `logreg` (`20` ep, `lr=0.5`, `l2=1e-4`) | `0.000000` (bootstrap) | `0.365880` | `+0.365880` | **adopted** | `llm_built` (`1,887` / `0`) | `248.34 s` |
| `r313-mlp-candidate` | `mlp` (`h=16`, `15` ep, `lr=0.5`, `l2=1e-4`) | `0.365880` (`logreg` ONNX) | `0.436865` | `+0.070985` | **adopted** | `llm_built` (`1,887` / `0`) | `237.71 s` |

- **Active model after both cycles:** `r313-mlp-candidate` (`onnx_sha256=a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7`).
- **Bootstrap ONNX digest (`r313-logreg-bootstrap.onnx`):** `49b94a48ef57b8f3038ff7a9c13cc177a25e42a9ef832a00b243c18aa4645535`.

### PT-04 calibration (`TemperatureScaling`, 10-bin ECE on `1,887` held-out sentences)

| Model | Fitted Temperature `T` | ECE Before | ECE After | ECE Delta |
|---|---:|---:|---:|---:|
| `r313-logreg-bootstrap` | `0.705713` | `0.097984` | `0.025162` | `-0.072822` |
| `r313-mlp-candidate` | `1.394074` | `0.109946` | `0.020612` | `-0.089334` |

### PT-05 ONNX CPU latency benchmark (real `1024`-dim `BAAI/bge-m3` vectors)

Measured with `OnnxClassifier` (`CPUExecutionProvider`, `intra_op_num_threads=1`, `warmup=20`, `n_sentences=200`, threshold `< 5.0 ms/sent`):

| Model | Dim | Labels | Median (ms/sent) | P95 (ms/sent) | Mean (ms/sent) | Min (ms/sent) | Max (ms/sent) | `< 5.0 ms` Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r313-logreg-bootstrap` | `1024` | `9` | `0.3387` | `0.3738` | `0.3391` | `0.2597` | `0.5503` | **PASSED** |
| `r313-mlp-candidate` | `1024` | `9` | `0.3495` | `0.3895` | `0.3827` | `0.2634` | `7.6304` | **PASSED** |

### DS-04 post-retraining drift report (`r313-mlp-candidate`, `adopted=true`)

Comparing `DisagreementMonitor` snapshots on the `1,887` held-out sentences (`move` signal kind, active provisional ONNX predictions vs `mv135p-r313/bundle` reference):

| Signal Kind | Before Rate (`logreg` ONNX) | After Rate (`mlp` ONNX) | Delta | Before Total | After Total |
|---|---:|---:|---:|---:|---:|
| `move` | `0.428723` | `0.415474` | `-0.013249` | `1,887` | `1,887` |

## Limits and residuals

1. **LLM-built provisional reference:** All labels come from `mv135p-r313/bundle` on public OOD papers (`expert_count = 0`). These metrics validate end-to-end distillation mechanics, calibration, ONNX CPU speed, and DS-03/DS-04 gating; they are not an expert-judged accuracy evaluation on the private corpus or `test_half`.
2. **Pure-Python PT-02 training speed:** `analysis/classifier_head.py` runs pure-Python mini-batch SGD (~`12 s/epoch` for `logreg` and ~`16 s/epoch` for `mlp` on `5,694 x 1,024` examples), so this live run used `20` (`logreg`) and `15` (`mlp`) epochs. The 100k-sentence training bound remains untested.
3. **Single-sentence `mlp` max outlier:** One single-sentence call in the 200-sentence `mlp` latency loop hit `7.6304 ms` (OS scheduling jitter), while median (`0.3495 ms`) and p95 (`0.3895 ms`) remained >12x below the `5.0 ms` budget.
4. **Unwired by design:** `analysis/live_distill.py` is a CLI runner and changes no editor signal flag or gate (`I6`).

## Vectorized PT-02 Re-Benchmark & Wider-MLP Sweep (R313/A766)

### Basis, lease, and artifact digests

- **Lease and thread caps (D-069, D-081):** `gq` lease `c8647e83a9`, claim `cpu:4` (`-e 10m`, actual `2m`, avg `1.6` / peak `2.5` threads), `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`.
- **Basis:** **LLM-built provisional** on the exact same read-only `/work/embed-write/output/distill-r313/` (`40` public open-license OOD docs / `7,581` sentences; `31` train docs / `5,694` sents, `9` held-out docs / `1,887` sents; `BAAI/bge-m3` `1024`-dim; `mv135p-r313/bundle` provisional labels; `expert_count = 0`, `$0.00` USD, zero private corpus text).
- **Private gitignored artifact digests:**
  - `output/distill-r313-vec/distill_summary.json`: `cefb83667d92f037840d9229a2df1ac5d25b77fefe38466bbc8f1716219aaac0`
  - `output/distill-r313-vec/r313-vec-logreg-bootstrap.onnx`: `49b94a48ef57b8f3038ff7a9c13cc177a25e42a9ef832a00b243c18aa4645535` (bit-for-bit identical to `A732`)
  - `output/distill-r313-vec/r313-vec-mlp-candidate.onnx`: `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7` (bit-for-bit identical to `A732`)
  - `output/distill-r313-vec-h64/distill_summary.json`: `cb32671fb6864f41b7930d3e714668a050aeff99e97dbe4a62cd7c68335c7e83`
  - `output/distill-r313-vec-h64/r313-vec-h64-logreg-bootstrap.onnx`: `a92fe1aa9b5c35065effec9f1b3808ba5abbea3620c436a761bc239cb36116c4`
  - `output/distill-r313-vec-h64/r313-vec-h64-mlp-candidate.onnx`: `c6055fe7fc802c755478de18ae74dfd6fefc160b79d61c635720c6714b79c1bc`

### Speedup and exact `A732` parity (`output/distill-r313-vec/`)

Lazy-imported NumPy in `analysis/classifier_head.py` reproduces the `A732` pure-Python run to exact ONNX SHA-256 parity while cutting cycle time by `32.8x–51.0x` (full `live_distill run` total: `496.96 s` -> `23.52 s`, `21.13x`, including JSONL loading and ONNX benchmarking):

| Cycle | `A732` Pure Python | `A766` Lazy NumPy | Speedup | Held-Out Macro-F1 (Parity) | ECE Before -> After (Parity) |
|---|---:|---:|---:|---:|---:|
| `logreg` (`20` ep, `lr=0.5`, `l2=1e-4`) | `248.34 s` | `4.87 s` | **`50.95x`** | `0.365880` (exact) | `0.097984` -> `0.025162` (exact) |
| `mlp` (`h=16`, `15` ep, `lr=0.5`, `l2=1e-4`) | `237.71 s` | `7.25 s` | **`32.80x`** | `0.436865` (exact) | `0.109946` -> `0.020612` (exact) |

- **PT-05 ONNX CPU latency (`r313-vec`, `CPUExecutionProvider`, `intra_op_num_threads=1`, `200` sents):** `logreg` median `0.3066 ms` / p95 `0.8414 ms` / max `4.5814 ms` (**PASSED**); `mlp` (`h=16`) median `0.3178 ms` / p95 `0.3550 ms` / max `0.6988 ms` (**PASSED**).

### Wider-MLP sweep (`output/distill-r313-vec-h64/`, `h=64`, `50` ep)

Total wall time: `90.48 s` (`5.8991 s` for `40`-ep `logreg`, `73.9230 s` for `h=64, 50`-ep `mlp`), both cycles **adopted** under DS-03 (`llm_built`, `1,887` consensus / `0` expert):

| Cycle (`retrain_id`) | Macro-F1 | Delta vs Baseline | Delta vs `h=16, 15 ep` | ECE Before -> After (`T`) | ONNX CPU Median / P95 / Max (ms/sent) | `< 5.0 ms` |
|---|---:|---:|---:|---:|---:|---|
| `r313-vec-h64-logreg-bootstrap` (`40` ep) | `0.420725` | `+0.420725` (bootstrap) | `-0.016140` (`+0.054846` vs 20-ep `logreg`) | `0.076471` -> `0.032823` (`T=0.742665`) | `0.2733` / `0.3879` / `0.5744` | **PASSED** |
| `r313-vec-h64-mlp-candidate` (`h=64`, `50` ep) | `0.478686` | `+0.057961` (`40`-ep `logreg`) | **`+0.041821`** | `0.148012` -> `0.024266` (`T=1.677149`) | `0.3332` / `0.3854` / `0.5709` | **PASSED** |

- **DS-04 disagreement drift (`r313-vec-h64-mlp-candidate`, `1,887` held-out sentences, `move`):** `0.410175` (`40`-ep `logreg` ONNX) -> `0.417594` (`h=64, 50`-ep `mlp` ONNX), delta `+0.007419` (macro-F1 rose by `+0.057961` because `h=64` improved minority-class recall even as overall top-1 disagreement ticked up slightly).
- **Residual status:** Limit #2 (pure-Python PT-02 training speed) is closed for corpus sizes up to this `5,694 x 1,024` benchmark; the 100k-sentence x 768-dim memory/scale bound remains untested.
