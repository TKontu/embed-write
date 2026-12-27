# LY-02..LY-08 + DS-01 Live Two-Layer Public-OOD Pilot (R313/A802)

- **Round / Assignment:** R313 / A802 (`LY-02-live-two-layer-ood-pilot`)
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict)** — 12 stratified held-out sections (`92` sentences across `8` of `9` held-out public open-license OOD-01 documents; `0` train-doc overlap under `PT-01` split hash `seed=0, held_out_fraction=0.2`; zero private corpus text, zero `test_half`).
- **Cost:** `$0.00` USD (strictly local offline compute: CPU ONNX Runtime + local LAN `llama-swap`, invariant `I9`).
- **Untracked artifacts (gitignored, `0o600` atomic counts-only JSON + candidate store):**
  - `/work/embed-write/output/ly02-ood-pilot-r313/summary.json` (`sha256`: `e70018a556875b123de73ea1fb606b160e7f43da7d94435a0f6692ee436ff026`)
  - `/work/embed-write/output/ly02-ood-pilot-r313/candidates.jsonl` (`92` stored `slow_layer` candidate records)

## 1. Scope and Architecture

`analysis/live_two_layer_ood_pilot.py` upgrades `LY-02`–`LY-08` + `DS-01` live evidence beyond `R313/A772`'s 8-sentence synthetic draft (`docs/discovery/ly02-live-slow-path-r313.md`) by exercising the real two-layer stack over held-out public open-license OOD-01 sections from `/work/embed-write/output/distill-r313/` (read-only) and `/work/embed-write/output/moves/mv136-r313/public.jsonl` (read-only):

- **Fast layer (`PT-05`):** `analysis.onnx_export.OnnxClassifier` loading `r313-mlp-candidate.onnx` (`CPUExecutionProvider`, `intra_op_num_threads=1`) over real 1024-dim `BAAI/bge-m3` vectors streamed strictly for the 12 selected sections (`O(selected_sentences * dim)` memory).
- **Triage (`LY-03`):** `analysis.triage.TriageSession` swept across `tau in {0.50, 0.7302, 0.85, 1.00}`.
- **Slow layer (`LY-02`):** `analysis.slow_path.SlowPath` wired to `analysis.live_slow_review.make_local_llm_slow_review_fn` and `LocalGatewayClient` (loopback/RFC1918 local-only, proxy-free, redirect-free, `$0.00` USD).
- **Reconciliation / Staleness / Cache / Disagreement / Candidate store:** `LayerReconciler` (`LY-04`/`LY-11`), `StalenessGuard` (`LY-05`), `SlowLayerCache` (`LY-06`), `DisagreementMonitor` (`LY-08`), and `CandidateLabelStore` (`DS-01`).
- **Invariants (`I4`, `I6`, `I8`, `I9`, `D-197`):** Zero top-level `torch`/`transformers`/`requests`/`httpx` imports; `G-01` `move` kept default-OFF under `analysis.signal_gates.default_flags()` (`0` default-visible move signals verified); atomic `0o600` counts-only `summary.json` with zero raw passage text, zero secrets, and zero banned words.

`analysis/live_two_layer_ood_pilot.py` remains unwired in `service/live_analysis_server.py` and the Tauri desktop app shell by design until `G-01` passes (`I6`) and `AP-01` lands.

## 2. Live Local-LLM Run (`llm=gemma-26b-gguf`)

- **Exact command:**

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 15m -n "embed-write R313/A802 LY-02 OOD pilot" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m analysis.live_two_layer_ood_pilot run \
    --distill-dir /work/embed-write/output/distill-r313 \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/ly02-ood-pilot-r313; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **`gq` lease ID:** `d37877ebf9` (`llm=gemma-26b-gguf`, wall time `1m29s` of `15m` estimated)
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Model unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (executed inside lease `d37877ebf9` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`)
- **`summary.json` SHA-256:** `e70018a556875b123de73ea1fb606b160e7f43da7d94435a0f6692ee436ff026` (`0o600`)

### Dataset Selection & Guardrail Summary

| Check / Metric | Observed Value | Requirement / Basis |
| --- | --- | --- |
| Corpus split (`PT-01`, `seed=0`, `0.2`) | `31` train / `9` held-out docs (`40` total) | `train_doc_overlap = 0` |
| Selected held-out workload | `12` sections / `92` sentences (`8` held-out docs) | `5–9` sentences/section (`[8, 8, 8, 7, 7, 5, 8, 8, 8, 8, 8, 9]`) |
| `skipped_by_prompt_lint` | `30` eligible held-out sections | Tripped `live_slow_review.render_slow_review_prompt` prose lint (see §4) |
| `i6_default_move_flag_off` / default-visible moves | `true` / `0` | `I6` (`default_flags()["move"].enabled == False`) |
| `i8_d197_clean` | `true` | `I8` / `D-197` counts-only output, zero raw text, zero secrets |

### Fast ONNX vs Live Slow LLM Latency & Pipeline Counts

| Layer / Component | Metric | Observed Value |
| --- | --- | --- |
| Fast ONNX (`r313-mlp-candidate.onnx`, CPU) | Per-section median / p95 | `8.7153 ms` / `12.2397 ms` (min `2.4082 ms`, max `12.9435 ms`) |
| Fast ONNX (`r313-mlp-candidate.onnx`, CPU) | Per-sentence median / p95 | `1.1618 ms` / `1.4471 ms` (`i4_fields_valid = true`) |
| `SlowPath.submit` (non-blocking) | Median / min / p95 / max | `0.4630 ms` / `0.3124 ms` / `15.6987 ms` / `26.1016 ms` (first call spawns worker thread) |
| Live Slow LLM (`gemma-26b-gguf`) | Accepted sections / parse errors | `12 / 12` accepted, `0` parse errors (`13` total live LLM calls incl. stale probe) |
| Live Slow LLM (`gemma-26b-gguf`) | Cold-load first section (item 0) | `13779.8818 ms` |
| Live Slow LLM (`gemma-26b-gguf`) | Warm sections (`n = 11`, excl. item 0) median / p95 | `5126.7700 ms` / `6111.3790 ms` (mean `5048.9245 ms`, max `6198.6978 ms`) |
| Live Slow LLM (`gemma-26b-gguf`) | Overall (`n = 12`) median / p95 | `5129.6219 ms` / `9610.2306 ms` (mean `5776.5042 ms`, max `13779.8818 ms`) |
| `LY-04` / `LY-11` Reconciliation | `confirmed_replaced_provisional` / `i4_fields_valid` | `true` / `true` |
| `LY-06` `SlowLayerCache` | Warm re-submissions / hits / hit rate / extra LLM calls | `12` / `12` / `100.0%` (`1.0`) / `0` |
| `LY-05` `StalenessGuard` | `in_flight_observed` / `stale_status` / `stale_discard_count` | `true` / `"stale"` / `1` |
| `LY-08` `DisagreementMonitor` | Fast-vs-slow comparisons / disagreements / rate | `92` / `60` / `65.22%` (`0.652174`) |
| `DS-01` `CandidateLabelStore` | Stored `slow_layer` candidates / `model_version_match` | `92` / `true` (`0` written by cached replay or stale discard) |

### `LY-03` `TriageSession` Cutoff Sweep (`92` Held-Out Sentences, `12` Sections)

| Cutoff (`tau`) | Triaged Sentences | Skipped Sentences | Sentence Call Reduction | Edited Section + Sentence Calls (vs `104` Unfiltered) |
| --- | ---: | ---: | ---: | ---: |
| `0.50` | `21` | `71` | `77.17%` | `33` |
| `0.7302` | `63` | `29` | `31.52%` | `75` |
| `0.85` | `80` | `12` | `13.04%` | `92` |
| `1.00` | `92` | `0` | `0.00%` | `104` |

### Role Distribution Comparison (Fast ONNX vs Live `gemma-26b-gguf`, `92` Sentences)

- **Fast ONNX (`r313-mlp-candidate.onnx`):** `provide_background_or_context: 55`, `report_finding_or_observation: 16`, `explain_mechanism_or_cause: 12`, `define_or_classify: 3`, `compare_or_contrast: 2`, `describe_method_or_procedure: 2`, `state_limitation_or_caveat: 2`.
- **Slow LLM (`gemma-26b-gguf`):** `provide_background_or_context: 20`, `report_finding_or_observation: 15`, `describe_method_or_procedure: 13`, `compare_or_contrast: 12`, `explain_mechanism_or_cause: 11`, `define_or_classify: 10`, `other: 5`, `state_limitation_or_caveat: 5`, `propose_or_recommend: 1`.
- **Observation (provisional):** The distilled MLP fast head over-predicts `provide_background_or_context` (`55/92`) relative to live `gemma-26b-gguf` (`20/92`), explaining the `65.22%` (`60/92`) `LY-08` fast-vs-slow disagreement rate on held-out public OOD-01 prose.

## 3. Verification

- Offline TDD unit tests (`tests/test_live_two_layer_ood_pilot.py`, `tests/test_live_slow_review.py`, `tests/test_slow_path.py`): `75/75` passed (`0` skips; TDD red `ImportError` observed prior to implementation).
- Signal gates (`python -m analysis.signal_gates`): `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit 0).
- Level lint (`python scripts/lint_levels.py analysis/live_two_layer_ood_pilot.py tests/test_live_two_layer_ood_pilot.py`): `0` violations (exit 0).
- No-aggregate lint (`python scripts/lint_no_aggregate.py analysis/live_two_layer_ood_pilot.py tests/test_live_two_layer_ood_pilot.py`): `0` violations (exit 0).
- Full Python gate (`gq` lease `d2279d26f3`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`): `Ran 9169 tests in 664.9 s, skipped=64: OK` (`495` files, child math threads `1`, peak child RSS `2076 MiB`).

## 4. Residuals & Follow-Ups

- **Provisional basis (`expert_count = 0`, `$0.00` USD):** Public open-license OOD-01 benchmark only; no private corpus documents or `test_half` were read, and this is **not** a gate verdict (`G-01`/`G-04`).
- **Existing defect uncovered in `analysis/live_slow_review.py` (`render_slow_review_prompt`):** An initial live probe (lease `83dc19bd06`, unloaded `c0.gemma-26b-gguf`) revealed that `render_slow_review_prompt` applies `lint_non_directive_label(prompt)` to the entire prompt string including author prose, rejecting `30` of `63` eligible held-out OOD-01 sections containing ordinary words (`keeps`, `score`, `correct`, etc.) before reaching the LLM. Per assignment scope (`analysis/live_slow_review.py` read-only), this pilot filtered out prose-lint-tripping sections and logged the count (`skipped_by_prompt_lint = 30`). Follow-up fix: lint only the static instruction template in `render_slow_review_prompt`, never the author's input sentences.
- **First-submit thread-pool warm-up:** `SlowPath.submit` median latency is `0.4630 ms` (`< 5 ms`), while the first submission incurred `26.1016 ms` for lazy `ThreadPoolExecutor` worker creation.
- **Unwired by design (`I6`) & scale bound:** Unwired in `service/live_analysis_server.py` and the Tauri app shell until `G-01` passes and `AP-01` lands; 100k-sentence / multi-session live LLM latency remains untested.

---

## 5. R313/A850 Upgrade: `D-206` `ModernBertFastPathScorer` (`bf16` SDPA) Two-Phase Live Pilot vs `R313/A802` ONNX MLP

- **Round / Assignment:** R313 / A850 (`LY-02-modernbert-two-layer-ood-pilot`)
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict)** — exact same `12` stratified held-out public OOD-01 sections (`92` sentences across `8` of `9` held-out documents; `0` train-doc overlap; `skipped_by_prompt_lint = 30`).
- **Two-phase execution (`gq`, `D-069` / `D-081` / `D-089` / `D-196`):**
  - **Step A (RTX 3090 fast-path scoring, zero LLM calls):**
    - `gq` lease ID: `5347fea9a7` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=1`, wall time `1m0s` of `10m` estimated)
    - Math thread caps (`D-081`): `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
    - Fast model: `hf:strict_5pct:d191=1:308dd93d6b7733ea` (`/work/embed-write/output/hf-rhetorical-moves-v1/`, `bf16` SDPA, `role_accept_tau = 0.887082`, `model_load_seconds = 2.4946 s`, `peak_cuda_vram_mib = 792.2109 MiB`)
  - **Step B (Live slow-path `llama-swap`, unloaded inside lease):**
    - `gq` lease ID: `a6050d3696` (`llm=gemma-26b-gguf`, `$GQ_MODEL = gemma-26b-gguf`, wall time `1m43s` of `15m` estimated)
    - Math thread caps (`D-081`): `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
    - Model unload (`D-089` / `D-196`): `unloaded: c0.gemma-26b-gguf` (via `python3 scripts/llm_unload.py "$GQ_MODEL" --own-leases 1` inside lease `a6050d3696`)
- **Untracked artifacts (gitignored, `0o600` atomic counts/labels/confidences-only JSON, zero prose):**
  - `/work/embed-write/output/ly02-ood-pilot-r313/modernbert/fast_scores.json` (`sha256`: `70c7eaabbc93e9996c6b83ecbe4f74ad3f890e252d2e9cc1a2e0c0b0109c1f17`)
  - `/work/embed-write/output/ly02-ood-pilot-r313/modernbert/summary.json` (`sha256`: `4c31278bd44cba3b1cf4f35ba767ef056c13bee43ce3675eb147a173415d739c`)
  - `/work/embed-write/output/ly02-ood-pilot-r313/modernbert/candidates.jsonl` (`92` stored `slow_layer` candidate records, `model_version_match = true`)

### Side-by-Side Comparison: `R313/A802` (`DS-03` ONNX MLP) vs `R313/A850` (`D-206` ModernBERT `bf16` SDPA)

| Metric / Component | `R313/A802` (`DS-03` CPU ONNX MLP) | `R313/A850` (`D-206` ModernBERT `bf16` SDPA) | Delta / Notes |
| --- | --- | --- | --- |
| Held-out workload (`PT-01`, `seed=0`) | `12` sections / `92` sentences (`8` docs) | `12` sections / `92` sentences (`8` docs) | Identical held-out selection (`train_doc_overlap = 0`) |
| Fast-layer per-section latency (median / p95) | `8.7153 ms` / `12.2397 ms` (CPU) | `65.8224 ms` / `81.2285 ms` (RTX 3090 `bf16`) | Per-sentence median `8.4780 ms`, p95 `11.3839 ms` |
| Fast-layer peak CUDA VRAM / load time | N/A (CPU ONNX) | `792.2109 MiB` / `2.4946 s` | Single RTX 3090 (`CUDA_VISIBLE_DEVICES=1`) |
| `SlowPath.submit` (non-blocking median / p95) | `0.4630 ms` / `15.6987 ms` | `0.4717 ms` / `2.3171 ms` (max `3.2582 ms`) | Non-blocking submit confirmed |
| Slow LLM (`gemma-26b-gguf`) accepted / parse errors | `12 / 12`, `0` errors (`13` calls) | `12 / 12`, `0` errors (`13` calls) | `confirmed_replaced_provisional = true`, `i4_fields_valid = true` |
| Slow LLM cold first / warm median / warm p95 | `13779.88 ms` / `5126.77 ms` / `6111.38 ms` | `34557.29 ms` / `4999.91 ms` / `6028.15 ms` | Warm `n = 11` median `~5.0 s` |
| `LY-06` `SlowLayerCache` hits / hit rate / extra calls | `12 / 12` / `100.0%` / `0` | `12 / 12` / `100.0%` / `0` | Zero extra LLM calls on warm replay |
| `LY-05` `StalenessGuard` in-flight / status / discards | `true` / `"stale"` / `1` | `true` / `"stale"` / `1` | Stale edit-in-flight discarded cleanly |
| `LY-08` overall fast-vs-slow disagreement | `60 / 92` (`65.22%`) | `35 / 92` (`38.04%`) | **`-27.17 pp` lower disagreement** |
| `LY-08` `tau_5pct`-abstained (`tau >= 0.8871`) | Not applicable | `10 / 47` (`21.28%`) at `51.09%` coverage (`45` abstained) | Confident fast predictions agree `78.72%` with `gemma-26b-gguf` |
| `DS-01` `CandidateLabelStore` stored / version match | `92` / `true` | `92` / `true` | `0` written by cached replay or stale discard |
| `I6` default `move` flag OFF / visible moves | `true` / `0` | `true` / `0` | `G-01` gate preserved |
| `I8` / `D-197` counts-only hygiene (`i8_d197_clean`) | `true` | `true` | Zero prose, zero secrets, zero banned words |

### `LY-03` `TriageSession` 6-Cutoff Sweep Comparison (`92` Held-Out Sentences, `12` Sections)

| Cutoff (`tau`) | `A802` ONNX Triaged / Skipped | `A802` Call Reduction | `A850` ModernBERT Triaged / Skipped | `A850` Call Reduction | `A850` Edited Section + Sentence Calls (vs `104`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0.50` | `21` / `71` | `77.17%` | `14` / `78` | `84.78%` | `26` |
| `0.6903` (`tau_10pct`) | — | — | `26` / `66` | `71.74%` | `38` |
| `0.7302` (legacy default) | `63` / `29` | `31.52%` | `30` / `62` | `67.39%` | `42` |
| `0.85` | `80` / `12` | `13.04%` | `42` / `50` | `54.35%` | `54` |
| `0.8871` (`tau_5pct`) | — | — | `45` / `47` | `51.09%` | `57` |
| `1.00` | `92` / `0` | `0.00%` | `92` / `0` | `0.00%` | `104` |

### Role Distribution (`R313/A850`, `92` Sentences)

- **Fast ModernBERT (`hf:strict_5pct:d191=1:308dd93d6b7733ea`):** `provide_background_or_context: 29`, `describe_method_or_procedure: 17`, `explain_mechanism_or_cause: 10`, `report_finding_or_observation: 10`, `compare_or_contrast: 7`, `define_or_classify: 7`, `propose_or_recommend: 5`, `state_limitation_or_caveat: 5`, `other: 2` (all 9 `D-161` roles represented, removing the ONNX MLP's `55/92` collapse onto `provide_background_or_context`).
- **Slow LLM (`gemma-26b-gguf`):** `provide_background_or_context: 20`, `report_finding_or_observation: 15`, `describe_method_or_procedure: 13`, `compare_or_contrast: 12`, `explain_mechanism_or_cause: 11`, `define_or_classify: 10`, `other: 5`, `state_limitation_or_caveat: 5`, `propose_or_recommend: 1`.

### R313/A850 Verification & Residuals

- Targeted unit tests (`tests/test_live_two_layer_ood_pilot.py`): `10/10` passed (`0` skips; TDD red observed prior to implementation).
- `I9` runtime import isolation in `.venv`: `"torch"`, `"transformers"`, `"numpy"`, `"onnxruntime"` all absent from `sys.modules` on `import analysis.live_two_layer_ood_pilot`.
- Static lints: `analysis.signal_gates` (`0` violations), `scripts/lint_levels.py analysis service` (`0` violations), `scripts/lint_no_aggregate.py analysis service` (`0` violations).
- Full offline Python gate (`gq` lease `54a72fbeaa`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`): `Ran 9433 tests in 725.4 s, skipped=64: OK` (`510` files, child math threads `1`, peak child RSS `2096 MiB`).
- **Residuals:** Provisional LLM-built public-OOD basis (`expert_count = 0`, `$0.00` USD, not a gate verdict); `analysis/live_slow_review.py` `render_slow_review_prompt` prose-lint issue (`skipped_by_prompt_lint = 30`) remains out of scope for this assignment; module remains unwired in `service/live_analysis_server.py` and desktop app shell until `G-01` passes (`I6`) and `AP-01` lands.
