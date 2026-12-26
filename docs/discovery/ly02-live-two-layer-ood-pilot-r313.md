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
