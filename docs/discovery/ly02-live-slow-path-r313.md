# LY-02..LY-08 + DS-01 Live Local-LLM Slow-Path Exercise (R313/A772)

- **Round / Assignment:** R313 / A772 (`LY-02-live-local-llm-slow-path`)
- **Basis:** **LLM-built / synthetic benchmark (provisional)** — newly invented 2-section / 8-sentence synthetic technical draft (`SYNTHETIC_SLOW_REVIEW_SECTIONS` in `analysis/live_slow_review.py`); `expert_count = 0`, zero private corpus text, zero `test_half`, not a gate verdict.
- **Cost:** `$0.00` USD (strictly local offline compute via `llama-swap`, invariant `I9`).
- **Untracked artifacts (gitignored, counts-only JSON + candidate store):**
  - `/work/embed-write/output/ly02-live-slow-r313/summary.json` (`sha256`: `08abd108a3b73353b0a57477ca5ce6c8315835dd9786c8899660b901944e798c`)
  - `/work/embed-write/output/ly02-live-slow-r313/candidates.jsonl` (`5` stored `slow_layer` candidate records)

## 1. Scope and Adapter Design

`analysis/live_slow_review.py` adds a stdlib-only, offline/local-only slow-layer LLM review adapter (zero top-level `torch`, `transformers`, `numpy`, `onnxruntime`, `lmdb`, or third-party imports per `I9`) connecting:

- `SlowPath` (`LY-02`), `TriageSession` (`LY-03`), `LayerReconciler` (`LY-04`/`LY-11`), `StalenessGuard` (`LY-05`), `SlowLayerCache` (`LY-06`), `DisagreementMonitor` (`LY-08`), and `CandidateLabelStore` (`DS-01`)
- Local/LAN URL guard (loopback or RFC1918 LAN only, `ProxyHandler({})` disabling proxies, redirects refused, bounded response read `<= 4 MiB`, optional `LLAMASWAP_API_KEY` read from env or `/work/embed-write/.env` without ever logging credentials or raw model responses)
- Deterministic non-directive `D-161` 9-role prompt (`render_slow_review_prompt`, checked by `lint_non_directive_label` per `I8`/`D-197`) and strict JSON parser (`parse_slow_review_response`, emitting `I4`-complete confirmed `Signal` objects with `method_ref="slow_llm:<model_version>"`)

`analysis/live_slow_review.py` remains unwired in `service/live_analysis_server.py` and the Tauri desktop app shell by design until `G-01` passes (`I6`) and `AP-01` lands.

## 2. Live Local-LLM Two-Layer Exercise

- **Exact command:**

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 10m -n "embed-write R313/A772 live slow-path" -- bash -c 'set -o pipefail; echo "GQ_MODEL=$GQ_MODEL"; /work/embed-write/.venv/bin/python -m analysis.live_slow_review --model "$GQ_MODEL" --out /work/embed-write/output/ly02-live-slow-r313; rc=$?; /work/embed-write/.venv/bin/python scripts/llm_unload.py "$GQ_MODEL" --own-leases 1; exit $rc'
```

- **`gq` lease ID:** `efe097c629` (`llm=gemma-26b-gguf`, wall time `17 s` of `10 m` estimated)
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Model unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (executed inside lease `efe097c629` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`)
- **`summary.json` SHA-256:** `08abd108a3b73353b0a57477ca5ce6c8315835dd9786c8899660b901944e798c`

### Observed Timings and Pipeline Counts

| Check / Metric | Observed Value | Requirement / Invariant |
| --- | --- | --- |
| `default_move_flag_off` | `true` | `I6` (`default_flags()["move"].enabled == False`) |
| `fast_path_ms` | `3.1576 ms` | `LY-02` (`< 100.0 ms`; `FastPath.on_dirty` never blocks on slow LLM) |
| `slow_review_ms` | `11636.3541 ms` | Cold-start section review including `c0.gemma-26b-gguf` load (`1484.1887 ms` warm call) |
| `llm_call_latencies_ms` | `[10579.9311, 11458.0188, 1484.1887]` | `3` total live LLM calls (2 concurrent initial cold calls + 1 warm stale-test call) |
| `triage_calls` / `triage_busy` | `2` / `0` | `LY-03` (`triage_cutoff=0.7302`: edited section + 1 low-confidence sentence) |
| `initial_status` | `"accepted"` | `LY-04`/`LY-11` (`confirmed_replaced_provisional=true`, `i4_fields_valid=true`) |
| `cached_status` / `cached_extra_llm_calls` | `"cached"` / `0` | `LY-06` (re-submitted unchanged section served from cache with 0 extra LLM calls) |
| `stale_in_flight_observed` / `stale_status` / `stale_discard_count` | `true` / `"stale"` / `1` | `LY-05` (`note_edit` during in-flight slow review discarded stale result) |
| `disagreement_comparisons` / `disagreement_count` / `disagreement_rate` | `4` / `4` / `1.0` | `LY-08` (real fast-vs-slow comparison; synthetic fast hook emitted `"other"`, live LLM emitted specific `D-161` roles; zero aggregate quality/score words per `I8`) |
| `stored_candidates` / `candidates_model_version_match` | `5` / `true` | `DS-01` (`4` section sentences + `1` triaged sentence; cached replay and stale review wrote `0` records) |
| `i8_d197_clean` | `true` | `I8` / `D-197` counts-only output, zero raw text, zero banned words |

## 3. Verification

- Offline TDD unit tests (`tests/test_live_slow_review.py`): `13/13` passed (`0` skips; TDD red `ImportError` observed prior to implementation).
- Signal gates (`python -m analysis.signal_gates`): `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit 0).
- Level lint (`python scripts/lint_levels.py analysis/live_slow_review.py tests/test_live_slow_review.py`): `0` violations (exit 0).
- Full Python gate (`gq` lease `edbb9e7ab3`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`): `Ran 9026 tests in 749.9 s, skipped=64: OK` (`478` files, child math threads `1`, peak child RSS `2080 MiB`).

## 4. Residuals

- **Synthetic workload only:** Exercise ran on 2 newly invented synthetic sections (8 sentences, `expert_count = 0`, `$0.00` USD); no private corpus documents or `test_half` were read, and this is not a gate verdict.
- **Unwired by design (`I6`):** `analysis/live_slow_review.py` is not wired into `service/live_analysis_server.py` or the Tauri desktop app shell until `G-01` passes and `AP-01` lands.
- **Large-scale latency untested:** HTTP response size is bounded at `4 MiB`, `SlowPath` bounds `max_workers`/`max_pending`/`cache_entries`, `DisagreementMonitor` bounds `window_size`, and `CandidateLabelStore` streams line-by-line; 100k-sentence / multi-session live LLM latency remains untested.
