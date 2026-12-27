# DS-03 / DS-04 / LY-08 / LY-02 Live Local-LLM Fast-vs-Slow Disagreement, Retrain Gate & Drift Report Pilot (R313/A787)

- **Round / Assignment:** R313 / A787 (`DS-04-live-drift-retrain-pilot`)
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict)** — 12 deterministically sampled held-out public open-license OOD-01 multi-sentence sections (`91` sentences, `<= 8` sentences/section, `split_seed = 0`, `held_out_fraction = 0.2`, `sample_seed = 313`) from `/work/embed-write/output/distill-r313/` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero `test_half`, zero expert annotations, zero edit logs.
- **Cost:** `$0.00` USD (strictly local offline compute via CPU ONNX Runtime + local LAN `llama-swap`, invariant `I9`).
- **Untracked artifact (gitignored, counts-only JSON, `0o600`, zero raw text):**
  - `/work/embed-write/output/ds04-drift-pilot-r313/summary.json` (`sha256`: `4dbd234ad83692e0960f22afb6da4b4a023b87c810626c3efe53e27fd00fe6f3`)

## 1. Scope and Module Design

`analysis/live_drift_pilot.py` implements an offline/local-only pilot connecting:

- **Fast-layer CPU ONNX classifiers (`before` vs `after`):** lazy-imports `OnnxClassifier` (`CPUExecutionProvider`, `intra_op_num_threads = 1`) only inside `load_onnx_fast_classifier` so the module has zero top-level `numpy`/`onnxruntime`/`torch`/`transformers` imports (`I9`). Runs `r313-logreg-bootstrap.onnx` (`before`) and `r313-mlp-candidate.onnx` (`after`) on cached `1024`-dim `BAAI/bge-m3` sentence vectors streamed from `vectors.jsonl`.
- **Live local-LLM slow-layer section review (`LY-02`):** connects strictly to loopback or RFC1918 local LAN `llama-swap` (`http://192.168.0.94:9292/v1`) via stdlib `urllib.request` with `ProxyHandler({})` disabling proxies, redirects refused, bounded response read (`<= 4 MiB`), and optional `LOCAL_LLM_API_KEY` (never logged). Renders a deterministic non-directive `D-161` 9-role prompt (`render_drift_review_prompt`, linting the fixed instruction template via `lint_non_directive_label` per `I8`/`D-197`) and parses strict JSON via `parse_slow_review_response` into `I4`-complete confirmed `Signal` objects (`method_ref="slow_llm:gemma-26b-gguf"`).
- **Disagreement monitoring (`LY-08`), retrain regression gate (`DS-03`), and drift report (`DS-04`):** feeds both before and after fast-vs-slow pairs into `DisagreementMonitor`, evaluates adoption via `analysis.retrain_gate.evaluate_retrain` (`D-170` `reference_provenance="llm_built"`, `expert_count=0`; refuses `"expert"` sources), and builds a before-vs-after `DriftReport` via `build_drift_report`.

`analysis/live_drift_pilot.py` remains unwired in live editor/server orchestration by design until `G-01`/`G-04` pass (`I6`).

## 2. Live Local-LLM Run

- **Exact command:**

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 12m -n "embed-write R313/A787 DS-04 live drift pilot" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m analysis.live_drift_pilot run \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/ds04-drift-pilot-r313; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **`gq` lease ID:** `572c38d193` (`llm=gemma-26b-gguf`, wall time `1m11s` of `12m` estimated; prior attempt `e6a162bbef` failed fast in `20s` and unloaded cleanly after exposing a false-positive prompt lint on technical paper vocabulary `"bias-corrected"`, fixed before re-run).
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Model unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (executed inside lease `572c38d193` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`)
- **`summary.json` SHA-256:** `4dbd234ad83692e0960f22afb6da4b4a023b87c810626c3efe53e27fd00fe6f3`

### Observed Metrics (LLM-built / Public-OOD Provisional, `expert_count = 0`, `$0.00` USD)

| Metric / Check | Observed Value | Basis / Invariant |
| --- | --- | --- |
| `sections_sampled` / `sections_reviewed` | `12` / `12` | Held-out public OOD-01 (`sample_seed=313`, `<= 8` sents/section) |
| `sentences_sampled` / `sentences_evaluated` | `91` / `91` | Cached `1024`-dim `BAAI/bge-m3` vectors |
| `parse_error_count` | `0` | Strict D-161 JSON parsing across all 12 live `gemma-26b-gguf` calls |
| Slow-layer latency (`min` / `median` / `mean` / `p95` / `max`) | `2402.9` / `4786.9` / `5278.4` / `13241.9` / `13241.9 ms` | `12` live `gemma-26b-gguf` calls (call 1 includes cold model load) |
| `before_disagreement_rate` (`r313-logreg-bootstrap.onnx` vs `gemma-26b-gguf`) | `0.571429` (`52 / 91`) | `LY-08` `DisagreementMonitor` |
| `after_disagreement_rate` (`r313-mlp-candidate.onnx` vs `gemma-26b-gguf`) | `0.582418` (`53 / 91`) | `LY-08` `DisagreementMonitor` |
| `disagreement_delta` (`after - before`) | `+0.010989` (`+1 / 91`) | `DS-04` `DriftReport` (`retrain_id="r313-logreg-to-mlp-drift-pilot"`) |
| `before_macro_f1` / `after_macro_f1` / `macro_f1_delta` (primary `llm_consensus`) | `0.323149` / `0.397130` / `+0.073981` | `DS-03` `evaluate_retrain` (`reference_provenance="llm_built"`, `consensus_count=91`, `expert_count=0`) |
| `adopted` | `true` | `DS-03` candidate macro-F1 improved over baseline |
| Secondary `slow_layer_reference_eval` (`before` / `after` / `delta` vs `gemma-26b-gguf`) | `0.230682` / `0.301285` / `+0.070604` (`adopted=true`) | Single-model `slow_layer` diagnostic (`reference_provenance="llm_built"`, `expert_count=0`) |
| `i4_fields_valid` / `i6_default_move_flag_off` / `i8_d197_clean` | `true` / `true` / `true` | `I4`, `I6`, `I8` / `D-197` |

### Empirical Note

Even though raw fast-vs-slow disagreement against single-model `gemma-26b-gguf` changed by `+1` sentence (`52/91 -> 53/91`, `+0.0110`), `r313-mlp-candidate.onnx` improved macro-F1 over `r313-logreg-bootstrap.onnx` by `+0.0740` against the `llm_consensus` held-out reference (`0.3231 -> 0.3971`) and by `+0.0706` against the live `gemma-26b-gguf` labels (`0.2307 -> 0.3013`). This illustrates why `DS-03` class-balanced macro-F1 gating and `DS-04` disagreement drift tracking provide complementary signals: a linear bootstrap head can match majority-class agreement while under-predicting minority rhetorical roles.

## 3. Verification

- Offline TDD unit tests (`tests/test_live_drift_pilot.py`, `tests/test_retrain_gate.py`, `tests/test_disagreement_monitor.py`): `45/45` passed (`0` skips; TDD red `ModuleNotFoundError` observed prior to implementation).
- Signal gates (`python -m analysis.signal_gates`): `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit 0).
- Level & aggregate lints (`scripts/lint_levels.py`, `scripts/lint_no_aggregate.py` on `analysis/live_drift_pilot.py tests/test_live_drift_pilot.py`): `0` violations (exit 0).
- Full Python gate (`gq` lease `edb8a4497f`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`): `Ran 9079 tests in 723.1 s, skipped=64: OK` (`484` files, child math threads `1`, peak child RSS `2093 MiB`).

## 4. Residuals and Limits

- **LLM-built / public-OOD provisional only (`expert_count = 0`):** All figures are provisional on 12 public open-license OOD-01 sections (`91` sentences, `$0.00` USD); no private corpus documents, `test_half`, or expert annotations were touched, and this is not a gate verdict.
- **Unwired by design (`I6`):** `analysis/live_drift_pilot.py` is not wired into the editor or live analysis server until `G-01`/`G-04` pass.
- **Scale bound:** `vectors.jsonl`, `labels.jsonl`, and `public.jsonl` are streamed line-by-line retaining only sampled section IDs in memory (`O(n_sections * max_sentences)`), and `DisagreementMonitor` bounds its rolling window; large-scale live LLM throughput (e.g., 100k sentences) remains untested.

---

## 5. R313/A847 Extension: `ModernBertFastPathScorer` vs `DS-03` CPU ONNX MLP (`20` Held-Out Public OOD-01 Sections)

- **Round / Assignment:** R313 / A847 (`DS-04-modernbert-vs-onnx-live-drift-pilot`)
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict)** — 20 deterministically sampled held-out public open-license OOD-01 multi-sentence sections (`155` sentences, `<= 8` sentences/section, `split_seed = 0`, `held_out_fraction = 0.2`, `sample_seed = 313`) from `/work/embed-write/output/distill-r313/` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero `test_half`, zero expert annotations, zero edit logs.
- **Prior artifact preserved:** `/work/embed-write/output/ds04-drift-pilot-r313/summary.json` (`R313/A787`) was not overwritten.
- **Untracked artifacts (gitignored, counts/labels-only JSON, `0o600`, zero raw text, zero banned words):**
  - `/work/embed-write/output/ds04-drift-pilot-r313/modernbert-vs-onnx/slow_verdicts.json` (`sha256`: `405ceec826627562983d71e3684d20f87c46ddc5b7bb4a278d4ce118917e8e86`)
  - `/work/embed-write/output/ds04-drift-pilot-r313/modernbert-vs-onnx/summary.json` (`sha256`: `d0f3003028daced67571ef31b1242f14ae9d2195a607f8b19504a7634341d45b`)

### 5.1 Two-Phase `gq` Execution (`D-069` / `D-081` / `D-089` / `D-196`)

`analysis/live_drift_pilot.py` was extended (strictly backward-compatible, default `--after-classifier onnx`) with two-phase slow-verdict persistence (`--collect-slow-only`, `--save-slow-verdicts`, `--slow-verdicts-json`) and opt-in `--after-classifier modernbert-hf` (`--hf-model-dir`, `--device`) with lazy `torch`/`ModernBertFastPathScorer` imports (`I9`). This separates local `llama-swap` slow-layer collection (Step A) from RTX 3090 PyTorch `ModernBertFastPathScorer` evaluation (Step B) under independent `gq` leases with zero VRAM contention:

- **Step A (`gq` lease `6798ccb313`, claim `llm=gemma-26b-gguf`, D-081 thread caps `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, wall time `2m16s` of `12m` estimated):**
  - `$GQ_MODEL`: `gemma-26b-gguf`
  - Model unload (`D-089` / `D-196`, inside lease `6798ccb313` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`): `unloaded: c0.gemma-26b-gguf`
  - Output: `20/20` sections reviewed, `155/155` sentences evaluated, `0` parse errors, `slow_verdicts.json` SHA-256 `405ceec826627562983d71e3684d20f87c46ddc5b7bb4a278d4ce118917e8e86`.
- **Step B (`gq` lease `2a9c8b70a8`, claim `gpu.3090:1` + `cpu:4`, D-081 thread caps `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `/opt/venv/bin/python3`, `CUDA_VISIBLE_DEVICES=0`, zero LLM calls, run time `~2m` of `10m` estimated):**
  - Before classifier: `r313-mlp-candidate.onnx` (CPU ONNX Runtime, `intra_op_num_threads=1`)
  - After classifier: `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1/`, `bf16` + SDPA, `operating_point="strict_5pct"`, `role_accept_tau=0.8871`, `model_version="hf:strict_5pct:d191=1:308dd93d6b7733ea"`, `apply_d191_overrides=True`)
  - Output: `summary.json` SHA-256 `d0f3003028daced67571ef31b1242f14ae9d2195a607f8b19504a7634341d45b`.

### 5.2 Observed Metrics: `ModernBertFastPathScorer` vs `DS-03` CPU ONNX MLP (LLM-built / Public-OOD Provisional, `expert_count = 0`, `$0.00` USD)

| Metric / Check | Observed Value | Basis / Invariant |
| --- | --- | --- |
| `sections_sampled` / `sections_reviewed` | `20` / `20` | Held-out public OOD-01 (`sample_seed=313`, `<= 8` sents/section) |
| `sentences_sampled` / `sentences_evaluated` | `155` / `155` | Exact `node_id` alignment between Step A & Step B |
| `parse_error_count` | `0` | Strict D-161 JSON parsing across all 20 live `gemma-26b-gguf` calls |
| Slow-layer latency (`min` / `median` / `mean` / `p95` / `max`) | `2383.8` / `4903.3` / `6305.7` / `5303.3` / `36300.7 ms` | `20` live `gemma-26b-gguf` calls (call 1 includes cold model load) |
| `before_disagreement_rate` (`r313-mlp-candidate.onnx` vs `gemma-26b-gguf`) | `0.600000` (`93 / 155`) | `LY-08` `DisagreementMonitor` |
| `after_disagreement_rate` (`hf-rhetorical-moves-v1` vs `gemma-26b-gguf`, full coverage) | `0.329032` (`51 / 155`) | `LY-08` `DisagreementMonitor` |
| `disagreement_delta` (`after - before`) | `-0.270968` (`-42 / 155`, `-45.2%` relative) | `DS-04` `DriftReport` (`retrain_id="r313-r313-mlp-candidate-to-hf-rhetorical-moves-v1-drift-pilot"`) |
| `before_macro_f1` / `after_macro_f1` / `macro_f1_delta` (primary `llm_consensus`) | `0.396113` / `0.656698` / `+0.260585` | `DS-03` `evaluate_retrain` (`reference_provenance="llm_built"`, `consensus_count=155`, `expert_count=0`) |
| `adopted` | `true` | `DS-03` candidate macro-F1 improved by `+0.2606` |
| Secondary `slow_layer_reference_eval` (`before` / `after` / `delta` vs `gemma-26b-gguf`) | `0.289352` / `0.614404` / `+0.325052` (`adopted=true`) | Single-model `slow_layer` diagnostic (`reference_provenance="llm_built"`, `expert_count=0`) |
| Secondary `tau_5pct_abstained` (`role_accept_tau = 0.8871`, `strict_5pct`) | Coverage `81 / 155` (`52.26%`), `74` abstained; vs slow: agreement `64 / 81` (`79.01%`), disagreement `17 / 81` (`20.99%`); vs consensus: agreement `68 / 81` (`83.95%`) vs `108 / 155` (`69.68%`) full coverage | Secondary calibrated abstention diagnostic (`D-206`) |
| `before_fast_layer` (`r313-mlp-candidate.onnx`, CPU) latency | Section: `median 16.30 ms`, `mean 16.99 ms`; Sentence: `median 0.33 ms`, `mean 2.17 ms` | Cached `1024`-dim `bge-m3` vectors, `intra_op_num_threads=1` |
| `after_fast_layer` (`hf-rhetorical-moves-v1`, RTX 3090 `bf16` SDPA) latency & VRAM | Section: `min 147.65`, `median 235.86`, `mean 247.81`, `p95 443.82`, `max 460.84 ms`; Amortized sentence: `median 30.19 ms`, `mean 31.98 ms`; Load: `7.69 s`; Peak CUDA VRAM allocated: `798.85 MiB` (broker GPU mem `1.2 / 24 GB`) | Full-section `score_section(..., live=False)` on RTX 3090 |
| `i4_fields_valid` / `i6_default_move_flag_off` / `i8_d197_clean` | `true` / `true` / `true` | `I4`, `I6`, `I8` / `D-197` |

### 5.3 Empirical Takeaway (`D-206`)

On the same 20 held-out public OOD-01 sections (`155` sentences), replacing the demoted `DS-03` CPU ONNX MLP (`r313-mlp-candidate.onnx`) with the `D-206` primary GPU fast-path (`ModernBertFastPathScorer` / `hf-rhetorical-moves-v1`, `bf16` SDPA) cut live `LY-08` fast-vs-slow disagreement against `gemma-26b-gguf` nearly in half (`0.6000 -> 0.3290`, delta `-0.2710`) while raising `DS-03` held-out Macro-F1 by `+0.2606` against `llm_consensus` (`0.3961 -> 0.6567`, `adopted = true`) and `+0.3251` against `gemma-26b-gguf` (`0.2894 -> 0.6144`). Under `strict_5pct` abstention (`tau = 0.8871`, `52.3%` coverage), fast-vs-slow disagreement drops further to `20.99%` (`17 / 81`) and `llm_consensus` agreement reaches `83.95%` (`68 / 81`), with peak CUDA allocation under `0.8 GiB` (`~236 ms` median per full section).

### 5.4 Verification, Provenance, and Limits (R313/A847)

- **Targeted TDD tests (`tests/test_live_drift_pilot.py`):** `16/16` passed (`0` skips; TDD red `ImportError` observed prior to implementation).
- **`I9` import isolation:** fresh `.venv` import of `analysis.live_drift_pilot` confirmed `"torch"`, `"transformers"`, `"numpy"`, and `"onnxruntime"` absent from `sys.modules`.
- **Static lints:** `analysis.signal_gates` (`6 kinds, 6 gates, 1 passed, 0 violation(s)`), `scripts/lint_levels.py analysis service` (`0` violations), `scripts/lint_no_aggregate.py analysis service` (`0` violations).
- **Full offline Python gate (`gq` lease `e30cb536c1`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`):** `Ran 9415 tests in 1358.7 s, skipped=64: OK` (`510` files, child math threads `1`, peak child RSS `2076 MiB`).
- **LLM-built / public-OOD provisional only (`expert_count = 0`, `$0.00` USD, offline `I9`, not a gate verdict):** All figures are provisional on 20 public open-license OOD-01 sections (`155` sentences); no private corpus text, `test_half`, or expert annotations were touched.
- **Unwired by design (`I6`):** `analysis/live_drift_pilot.py` remains unwired in live editor/server orchestration until `G-01`/`G-04` pass.
