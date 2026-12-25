# DS-03 Live Distillation of All 8 G-04 Passed Marks (`show_provisional`) to CPU ONNX Heads (R313 / A767)

## Basis and provenance

- **Attribution:** **LLM-built provisional** (`mv135p-r313/bundle` on public open-license OOD docs with `BAAI/bge-m3` embeddings, no expert judgment; `reference_provenance = "llm_built"`, `expert_count = 0`, `$0.00` USD).
- **Population:** `40` public open-license OOD documents (`259` sections: `188` arXiv across 6 areas + `71` Project Gutenberg across 2 areas; `1,920` paragraphs; `7,581` sentences) from gitignored `output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero private corpus document IDs, zero `test_half`, zero `MV-33`.
- **PT-01 document-level split (`seed=0`, `held_out_fraction=0.2`):** `31` train documents (`5,694` sentences) and `9` held-out documents (`1,887` sentences).
- **Reused embeddings (read-only, G-03 passed default, D-193):** Existing `1024`-dim `BAAI/bge-m3` sentence vectors in `/work/embed-write/output/distill-r313/` (`documents.jsonl`, `vectors.jsonl`), verified for exact ordered `(node_id, document_id)` alignment (`7,581 / 7,581`) and never modified.
- **Reference labels (G-04 passed `show_provisional`, D-194 / D-191 Option A, D-170):** `mv135p-r313/bundle` (`ModernBERT-large`, `bf16` on CUDA, `bundle_sha256=0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`) with `D-191` threshold override `states_own_conclusion = 0.50`. Emitted into per-mark DS-01 `CandidateLabelStore` JSONL files (`labels_<mark>.jsonl`) with `label` in `{"present", "absent"}`, `source = "llm_consensus"`, `model_version = "mv135p-r313-bundle:0ac18493de05"`, `consensus_count = 1,887`, `expert_count = 0`.
- **Metrics:** Per-mark held-out 2-class `macro_f1` (DS-03 `evaluate_retrain`), positive-class (`present`) precision/recall/F1/support, 10-bin Expected Calibration Error (ECE) before and after PT-04 `TemperatureScaling`, PT-05 `OnnxClassifier` single-sentence and combined 8-mark sequential CPU latency (`CPUExecutionProvider`, `intra_op_num_threads=1`, `warmup=20`, `n_sentences=200`, `< 5.0 ms/sent` budget), and DS-04 `DriftReport` disagreement rate (`before` untrained all-`absent` baseline -> `after` adopted ONNX head on `1,887` held-out sentences).
- **Invariants:** Strictly offline (`I9`, zero top-level `torch`/`transformers`/`safetensors`/`onnxruntime`/`numpy` imports in `analysis/live_mark_distill.py`), sentence-level vectors only (`I2`), I4 signals without mutating `analysis.signals._REGISTRY`, all product flags remain OFF (`I6`), and no aggregate rating across marks (`I8`).

## Execution environment and `gq` leases

| Stage | Lease ID | Claim | Thread Caps (D-081) | Hardware / Runtime | Wall Time | Peak VRAM |
|---|---|---|---|---|---:|---:|
| GPU `prepare` | `c5c6176cc7` | `gpu.3090:1` | none (note: 1.9 avg / 6.6 peak CPU threads) | NVIDIA GeForce RTX 3090 (`CUDA_VISIBLE_DEVICES=0`), `/opt/venv/bin/python3`, `bf16` | `81.97 s` | `1,579.57 MB` |
| CPU `run` | `431091fa78` | `cpu:4` | `OPENBLAS=4`, `OMP=4`, `MKL=4` | CPU (`CPUExecutionProvider`, `intra_op_num_threads=1`), `/work/embed-write/.venv/bin/python` | `261.49 s` | n/a |

### Stage 1 (`prepare`) breakdown

- **`mv135p-r313/bundle` (`1,920` paragraph windows, `7,581` sentences):** `load_s = 19.4870 s`, `infer_s = 53.4440 s`, `peak_vram_mb = 1,579.57 MB`, total `elapsed_s = 81.9739 s`.
- **Output directory (gitignored):** `/work/embed-write/output/distill-marks-r313/`
  - `prepare_marks_summary.json`: `bc34c128a44aad8b87d4ccc8f9036ecaae6ca8e6aa2133ffaf4834052c4054b5`
  - `distill_marks_summary.json`: `b24b6444135365686ae2c3d31b2e6bb1d2a316bbd8702399b9f13da238b9ef17`

## Stage 2 (`run`) 8-mark distillation results (`logreg`, 15 epochs, `lr=0.5`, `l2=1e-4`, `seed=0`)

All 8 marks adopted via DS-03 `run_distillation_cycle` (`reference_provenance = "llm_built"`, `consensus_count = 1,887`, `expert_count = 0`, `31` train / `9` held-out docs):

| Mark | Thr (`T_bundle`) | Pos Rate (All / Held-out) | Held-out Macro-F1 | `present` P / R / F1 (Support) | ECE Before -> After (`T_cal`) | ONNX CPU Med / P95 (ms) | DS-04 Drift (`before -> after`, `delta`) |
|---|---:|---:|---:|---|---:|---:|---:|
| `hedged` | `0.400` (`1.2365`) | `6.75%` / `6.09%` | `0.5014` | `0.6667` / `0.0174` / `0.0339` (`115`) | `0.0194 -> 0.0175` (`0.9703`) | `0.3052` / `0.3153` | `0.0609 -> 0.0604` (`-0.0005`) |
| `cites_source` | `0.450` (`1.3185`) | `11.41%` / `12.98%` | `0.7670` | `0.9619` / `0.4122` / `0.5771` (`245`) | `0.0333 -> 0.0208` (`0.7860`) | `0.3050` / `1.6764` | `0.1298 -> 0.0784` (`-0.0514`) |
| `quantified` | `0.425` (`1.2373`) | `10.97%` / `11.92%` | `0.7290` | `0.8876` / `0.3511` / `0.5032` (`225`) | `0.0311 -> 0.0109` (`0.7964`) | `0.3168` / `0.3373` | `0.1192 -> 0.0827` (`-0.0366`) |
| `evaluative` | `0.375` (`1.2998`) | `18.81%` / `16.69%` | `0.7596` | `0.8571` / `0.4381` / `0.5798` (`315`) | `0.0218 -> 0.0143` (`0.8420`) | `0.2100` / `0.2495` | `0.1669 -> 0.1060` (`-0.0609`) |
| `comparative_or_contrastive` | `0.375` (`1.2256`) | `9.87%` / `10.23%` | `0.6211` | `0.8095` / `0.1762` / `0.2894` (`193`) | `0.0356 -> 0.0215` (`0.8139`) | `0.2136` / `0.2469` | `0.1023 -> 0.0885` (`-0.0138`) |
| `causal_or_explanatory` | `0.400` (`1.3026`) | `23.99%` / `23.21%` | `0.7571` | `0.7178` / `0.5342` / `0.6126` (`438`) | `0.0614 -> 0.0103` (`0.6641`) | `0.3080` / `0.3524` | `0.2321 -> 0.1569` (`-0.0753`) |
| `signposting_or_metadiscourse` | `0.375` (`1.3884`) | `13.74%` / `14.41%` | `0.8033` | `0.8968` / `0.5110` / `0.6511` (`272`) | `0.0346 -> 0.0102` (`0.7589`) | `0.3215` / `0.4651` | `0.1441 -> 0.0790` (`-0.0652`) |
| `states_own_conclusion` | `0.500` (`1.4230`) | `38.62%` / `32.59%` | `0.8232` | `0.7898` / `0.7268` / `0.7570` (`615`) | `0.0216 -> 0.0154` (`0.8125`) | `0.3179` / `1.8361` | `0.3259 -> 0.1521` (`-0.1738`) |

## Combined 8-mark sequential CPU ONNX latency

Measured sequentially over all `8` exported `OnnxClassifier` heads (`CPUExecutionProvider`, `intra_op_num_threads=1`, `warmup=20`, `n_sentences=200` real `1024`-dim `BAAI/bge-m3` vectors, budget `< 5.0 ms/sent`):

| Metric | Value (ms/sent) | `< 5.0 ms` Budget |
|---|---:|---|
| Median (`combined_8mark_median_ms`) | `2.4498` | **PASSED** (`under_5ms_median = true`) |
| P95 (`combined_8mark_p95_ms`) | `3.4614` | **PASSED** (`under_5ms_p95 = true`) |
| Mean (`combined_8mark_mean_ms`) | `2.7943` | — |
| Min (`combined_8mark_min_ms`) | `2.2842` | — |
| Max (`combined_8mark_max_ms`) | `19.9041` | single-call OS scheduling jitter outlier |

All `8` individual heads (`0.2100–0.3215 ms` median, `0.2469–1.8361 ms` p95) and the combined 8-mark sequential pass (`2.4498 ms` median, `3.4614 ms` p95) clear the `< 5.0 ms/sent` single-sentence CPU budget.

## Artifact SHA-256 digests (`/work/embed-write/output/distill-marks-r313/`)

| Mark | `labels_<mark>.jsonl` SHA-256 | `r313-marks-<mark>.onnx` SHA-256 (`8,726` B each) |
|---|---|---|
| `hedged` | `02f35bc3d0fbd98fbc605869e95de9b8fe953b5f5ff562d961b47993e25602c4` | `e50bb193f7d72cf9277e20d69e8d209e9ccba9e6c91cc9b0d7c14de21034e3d4` |
| `cites_source` | `ac149a3bcb0efed6c4582dfab9d84dfd2523026247cc992940b24cd860d04964` | `fb65f6d631dcf210c8047fe073c0ae78db178c039375f3cab75b5f15d9850b66` |
| `quantified` | `0dde923f7ccdf7158fa9c96b2dd75ee30f8fa1434696382f002bc970f3ecdbc0` | `1d1989219ab0346669a21036c39e02b44e3793e85a2e4a8ea5dacb76d1e9e595` |
| `evaluative` | `d62135ac131166d72f0f035ed62a982f0a28381efc3ed1874c0274d0c1d98d83` | `af2eaf15525925f4f648b5bcc23331f0181a781313fe9a4acaa107d9c3ec4565` |
| `comparative_or_contrastive` | `6f6c73ab8ca9707a66bd4b0fcb0f04c9b794335e7ac6d0e3cdc75b6d3205cd76` | `8e32ea4f71c1cac575115d63e297576ca6d583c3eaa20a8377435b2d53d4efed` |
| `causal_or_explanatory` | `a71d627b7f4ab3192d4e826d9889559e69296fae4ffcd22d6ba578b71917bff5` | `c505d5f2882d6a7b58cdca0559a5ead031c9ba7e6fbef67f73f79dcd0ac9b549` |
| `signposting_or_metadiscourse` | `066de6b2ee19bc97febf4f944dcc4f9a1d9534baa71be4b71074d76f438431be` | `df81a4b469f4296d5f8cdfbe3233b964178515142587bd7952a259c23b79b29a` |
| `states_own_conclusion` | `a77c935cc3649f8dc7886fc85c2e8ada7c52dc45a77e33ccff5e0e20ee711daa` | `7e23d54efdc33ede999a0fb0925fcb4a689791986b0c309b5d7005870d33ec06` |

## Limits and residuals

1. **Provisional LLM-built public-OOD labels only:** All reference labels come from `mv135p-r313/bundle` on `40` public open-license OOD papers (`expert_count = 0`). These metrics validate end-to-end 8-mark distillation, PT-04 calibration, PT-05 ONNX CPU latency, and DS-03/DS-04 gating; they are not an expert-judged evaluation on the private corpus or `test_half`.
2. **Linear `logreg` heads only (imbalanced minority recall):** This run distills unweighted binary `logreg` heads (`15` epochs) onto `BAAI/bge-m3` vectors. Rare marks (`hedged` at `6.09%` held-out positive rate -> `present` F1 `0.0339`, recall `0.0174`; `comparative_or_contrastive` at `10.23%` -> `present` F1 `0.2894`, recall `0.1762`) achieve high precision (`0.6667`, `0.8095`) and low ECE (`0.0175`, `0.0215`) but low recall under an unweighted `0.5` argmax decision rule; class-balanced training, MLP heads, or post-hoc binary threshold tuning remain follow-up work.
3. **Combined 8-mark max latency outlier:** One call in the 200-sentence combined loop hit `19.9041 ms` (OS scheduling jitter), while median (`2.4498 ms`) and p95 (`3.4614 ms`) stayed well below the `5.0 ms/sent` budget.
4. **Unwired by design (`I6`):** All `8` exported ONNX mark heads remain unwired in `service/live_analysis_server.py` and the editor shell; all product flags remain OFF.
5. **GPU `prepare` CPU-thread accounting:** Lease `c5c6176cc7` claimed `gpu.3090:1` only and used `1.9` average CPU threads (peak `6.6`); future GPU `prepare` invocations should pair `gpu.3090:1` with `cpu:2` or explicit thread caps.

---

# R313 / A769 — MLP (`h=32`) + Train-Calibrated Threshold Sweep vs `A767` `logreg` Baseline (2026-12-25)

## Basis, provenance, and execution environment

- **Attribution:** **LLM-built provisional** (`mv135p-r313/bundle` on public open-license OOD docs with `BAAI/bge-m3` embeddings, no expert judgment; `reference_provenance = "llm_built"`, `expert_count = 0`, `$0.00` USD).
- **Population & split:** Identical `40` public open-license OOD documents (`7,581` sentences; `31` train / `9` held-out docs, `5,694` train / `1,887` held-out sentences, `seed=0`, `held_out_fraction=0.2`). Zero private corpus text, zero `test_half`. Both `/work/embed-write/output/distill-r313/` and `/work/embed-write/output/distill-marks-r313/` were mounted read-only and verified unchanged (`prepare_marks_summary.json` and `distill_marks_summary.json` SHA-256 hashes identical before and after the run).
- **DS-03 regression gating & train-only threshold calibration:** Each mark trained a vectorized PT-02 `MLP` (`hidden_size=32`, `epochs=30`, `lr=0.1`, `l2=1e-4`, `batch_size=32`, `seed=0`) gated directly against its `A767` `logreg` ONNX head (`--baseline-dir /work/embed-write/output/distill-marks-r313 --baseline-prefix r313-marks`, `max_f1_drop=0.0`). Binary threshold `tau_present` was selected strictly inside the `31` training documents via deterministic `25` inner-train / `6` inner-val (`1,154` sents) cross-fitting (`sha256(f"thresh:{seed}:{doc_id}")`) over `[0.10..0.85]` maximizing inner-val `present` F1 (tie-breaking closest to `0.50`), with zero held-out leakage.
- **`gq` lease & runtime:**
  - **Lease ID:** `7da8f9991e` (`cpu:4`, `OPENBLAS_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`; observed `2.2` avg / `2.5` peak threads).
  - **Wall time:** `74.1954 s` (`1m17s` end-to-end including 8-mark training, DS-03 gating, train-only threshold cross-fit, ONNX export, and benchmarks).
  - **Output directory (gitignored):** `/work/embed-write/output/distill-marks-mlp-r313/`
  - **`distill_marks_summary.json` SHA-256:** `345585764bf591cac92601c05ae04181b2a25efecd4720e88b09ff03c81d7bfc`

## Before (`A767` `logreg`) vs After (`A769` `mlp` `h=32`, `0.50` and train-calibrated `tau_present`)

DS-03 adopted **`7 / 8`** `MLP` heads and cleanly kept the `A767` `logreg` baseline for `states_own_conclusion` (`f1_delta = -0.001069`):

| Mark | DS-03 Status (`f1_delta`) | `A767` `logreg` Macro-F1 / `present` P·R·F1 | `A769` Active @ `0.50` Macro-F1 / `present` P·R·F1 | `tau_present` | `A769` Active @ `tau` Macro-F1 / `present` P·R·F1 | ECE Before -> After (`T_cal`) | ONNX CPU Med / P95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `hedged` | **adopted** (`+0.2185`) | `0.5014` / `0.6667·0.0174·0.0339` | `0.7199` / `0.6721·0.3565·0.4659` | `0.25` | `0.7395` / `0.4710·0.5652·0.5138` | `0.0089 -> 0.0073` (`1.0651`) | `0.2061` / `0.2455` |
| `cites_source` | **adopted** (`+0.0736`) | `0.7670` / `0.9619·0.4122·0.5771` | `0.8405` / `0.8289·0.6327·0.7176` | `0.40` | `0.8585` / `0.7892·0.7184·0.7521` | `0.0147 -> 0.0074` (`1.1270`) | `0.2031` / `0.2349` |
| `quantified` | **adopted** (`+0.1118`) | `0.7290` / `0.8876·0.3511·0.5032` | `0.8409` / `0.8718·0.6044·0.7139` | `0.25` | `0.8220` / `0.6412·0.7467·0.6899` | `0.0195 -> 0.0108` (`1.2170`) | `0.2762` / `3.2996` |
| `evaluative` | **adopted** (`+0.0324`) | `0.7596` / `0.8571·0.4381·0.5798` | `0.7920` / `0.7818·0.5460·0.6430` | `0.50` | `0.7920` / `0.7818·0.5460·0.6430` | `0.0325 -> 0.0115` (`1.3600`) | `0.2076` / `0.2517` |
| `comparative_or_contrastive` | **adopted** (`+0.1291`) | `0.6211` / `0.8095·0.1762·0.2894` | `0.7502` / `0.7900·0.4093·0.5392` | `0.35` | `0.7609` / `0.6250·0.5181·0.5666` | `0.0131 -> 0.0103` (`1.1104`) | `0.3028` / `0.3371` |
| `causal_or_explanatory` | **adopted** (`+0.0075`) | `0.7571` / `0.7178·0.5342·0.6126` | `0.7647` / `0.7437·0.5365·0.6233` | `0.45` | `0.7702` / `0.7075·0.5799·0.6374` | `0.0292 -> 0.0028` (`1.2354`) | `0.2710` / `0.3385` |
| `signposting_or_metadiscourse` | **adopted** (`+0.0570`) | `0.8033` / `0.8968·0.5110·0.6511` | `0.8603` / `0.8233·0.7022·0.7579` | `0.30` | `0.8537` / `0.7115·0.7978·0.7522` | `0.0060 -> 0.0034` (`1.0696`) | `0.2104` / `0.2681` |
| `states_own_conclusion` | kept `A767` baseline (`-0.0011`) | `0.8232` / `0.7898·0.7268·0.7570` | `0.8232` / `0.7898·0.7268·0.7570` | `0.30` | `0.8103` / `0.6883·0.8439·0.7582` | `0.0216 -> 0.0154` (`0.8125`) | `0.2062` / `0.2196` |

## Combined 8-mark active CPU ONNX latency (`A769`: 7 `MLP` `h=32` + 1 `logreg` baseline)

Measured sequentially over the `8` active `OnnxClassifier` heads (`CPUExecutionProvider`, `intra_op_num_threads=1`, `warmup=20`, `n_sentences=200` real `1024`-dim `BAAI/bge-m3` vectors, budget `< 5.0 ms/sent`):

| Metric | `A767` (`8 logreg`, ms/sent) | `A769` (`7 MLP + 1 logreg`, ms/sent) | `< 5.0 ms` Budget |
|---|---:|---:|---|
| Median (`combined_8mark_median_ms`) | `2.4498` | `1.8274` | **PASSED** (`under_5ms_median = true`) |
| P95 (`combined_8mark_p95_ms`) | `3.4614` | `2.1382` | **PASSED** (`under_5ms_p95 = true`) |
| Mean (`combined_8mark_mean_ms`) | `2.7943` | `1.8460` | — |
| Min (`combined_8mark_min_ms`) | `2.2842` | `1.6416` | — |
| Max (`combined_8mark_max_ms`) | `19.9041` | `2.6066` | — |

## Active ONNX artifact SHA-256 digests (`A769`)

| Mark | Active Source | ONNX Path (`~130 KB` MLP / `8.7 KB` baseline) | SHA-256 |
|---|---|---|---|
| `hedged` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-hedged.onnx` | `965157e757fa70e7979f2b3ffb15898363ed99f1e98ea17246f15857e9ba0844` |
| `cites_source` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-cites_source.onnx` | `b0283113c0254fbbba21d13f66cdc4f8b59f4095fb080607f838f040fe34106b` |
| `quantified` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-quantified.onnx` | `3442ccea4f55206983540bf538430a361025cd6d44432ad1759e685de84d0bb5` |
| `evaluative` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-evaluative.onnx` | `44e81a67498e8b0fd014af6f6f0707dd5339cd7658bb5a68963fe9fb29ecb0c5` |
| `comparative_or_contrastive` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-comparative_or_contrastive.onnx` | `4bab2fdd7a31311492485b8c487a9da04635ee71c9fe6cf395bfa4e781e627f6` |
| `causal_or_explanatory` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-causal_or_explanatory.onnx` | `f39c6d75fb21bc680ac5fef487af76b54ba5a45edaa912e779c49127e55bb3d7` |
| `signposting_or_metadiscourse` | candidate (`mlp`) | `/work/embed-write/output/distill-marks-mlp-r313/r313-marks-mlp-signposting_or_metadiscourse.onnx` | `0ef060ae2e8792c62bafee14d15d14ac12aff63c054ba76d1ae6622e0f774400` |
| `states_own_conclusion` | baseline (`logreg`) | `/work/embed-write/output/distill-marks-r313/r313-marks-states_own_conclusion.onnx` | `7e23d54efdc33ede999a0fb0925fcb4a689791986b0c309b5d7005870d33ec06` |

## Limits and residuals (`A769`)

1. **Provisional LLM-built public-OOD labels only (`D-170`):** All labels remain LLM-built (`mv135p-r313/bundle` on `40` public OOD papers, `expert_count = 0`); no private corpus or `test_half` evaluation was run.
2. **Unwired by design (`I6`):** All `8` active ONNX heads and tuned thresholds remain unwired in `service/live_analysis_server.py` and the editor shell; all product flags remain OFF.
3. **`states_own_conclusion` not adopted:** The `MLP` (`h=32`, `30` epochs) scored `0.8221` vs `0.8232` baseline (`-0.0011`), so DS-03 kept the `A767` `logreg` ONNX head. Note that `tau_present = 0.30` for `states_own_conclusion` was tuned via inner-train `MLP` cross-fit and applied to the surviving `logreg` head (raising recall `0.7268 -> 0.8439` and `present` F1 `0.7570 -> 0.7582`, while lowering macro-F1 `0.8232 -> 0.8103`).
4. **Rare-mark recall and train-vs-held-out threshold variance:** `MLP` + train-calibrated thresholds substantially lifted rare-mark recall (`hedged` `present` F1 `0.0339 -> 0.5138`, recall `0.0174 -> 0.5652`; `comparative_or_contrastive` `present` F1 `0.2894 -> 0.5666`, recall `0.1762 -> 0.5181`), though `hedged` (`0.5138` F1) and `comparative_or_contrastive` (`0.5666` F1) still trail higher-prevalence marks. For `quantified` (`0.7139 -> 0.6899`) and `signposting_or_metadiscourse` (`0.7579 -> 0.7522`), the lower train-selected `tau_present` (`0.25`, `0.30`) increased held-out recall (`+0.1422`, `+0.0956`) at a slight precision/F1 trade-off relative to `0.50` on the `9` held-out docs.
