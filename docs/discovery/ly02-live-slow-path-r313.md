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

---

## 5. Prompt-Lint Fix & Held-Out Public OOD-01 Live Validation (R313/A811)

- **Round / Assignment:** R313 / A811 (`LY-02-slow-prompt-lint-fix-pilot`, pinned base `97da9525`)
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a gate verdict)** — read-only held-out public open-license OOD-01 sections from `/work/embed-write/output/distill-r313/` joined with `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`seed = 0`, `held_out_fraction = 0.2`, `train_doc_overlap = 0`, zero `test_half`, zero private corpus text).
- **Untracked artifacts (gitignored, atomic `0o600`, counts-only JSON + candidate store):**
  - `/work/embed-write/output/ly02-slow-prompt-lint-fix-r313/summary.json` (`sha256`: `789c6332b278ac61b8ec7ece869c2b8568c3a3bb437b63c9cfe787d28ef88b54`, mode `0600`)
  - `/work/embed-write/output/ly02-slow-prompt-lint-fix-r313/candidates.jsonl` (`92` stored `slow_layer` candidate records)

### 5.1 Defect & Fix

`R313/A772` (`PR #1856`) and `R313/A802` (`PR #1887`) exposed a defect in `analysis/live_slow_review.py`: `render_slow_review_prompt` ran `lint_non_directive_label(prompt)` on the entire rendered prompt including author prose (`Section context: {text}` and `sentence_lines`), rejecting `30/64` eligible held-out public OOD-01 sections (`30/63` in `R313/A802`) whose ordinary academic prose contained words overlapping `NON_DIRECTIVE_BANNED_TERMS` (e.g. `keeps`, `score`, `correct`, `quality`, `coherence`, `cut`, `remove`).

`analysis/live_slow_review.py` now extracts `_STATIC_PROMPT_TEMPLATE` and `_lint_static_prompt_template()`, restricting `lint_non_directive_label` strictly to the static instruction preamble and `D161_ROLES` taxonomy (never `section_id`, `text`, or author `sentence_lines`), while keeping all input validation, determinism, and `I2`/`I4`/`I6`/`I8`/`D-197`/`I9` invariants intact. It also adds the offline `probe-ood-lint` CLI subcommand enforcing public-only path and metadata guards.

### 5.2 Live Local-LLM Validation (`gemma-26b-gguf`)

- **Exact command:**

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 15m -n "embed-write R313/A811 LY-02 prompt-lint fix" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m analysis.live_slow_review probe-ood-lint \
    --distill-dir /work/embed-write/output/distill-r313 \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/ly02-slow-prompt-lint-fix-r313
  rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **`gq` lease ID:** `2d02358353` (`llm=gemma-26b-gguf`, wall time `1m21s` of `15m` estimated)
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Model unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (executed inside lease `2d02358353` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`)
- **`summary.json` SHA-256:** `789c6332b278ac61b8ec7ece869c2b8568c3a3bb437b63c9cfe787d28ef88b54`

| Check / Metric | Before Fix | After Fix (`R313/A811`) | Invariant / Note |
| --- | --- | --- | --- |
| Held-out OOD-01 selection | `30/64` eligible sections rejected by prompt lint | `12` previously-rejected sections selected across `9/9` held-out docs (`92` sentences, `train_doc_overlap = 0`) | Deterministic round-robin (`seed = 0`, `held_out_fraction = 0.2`) |
| Prompt-lint rejections on selected sections | `12/12` (`100%`) | `0/12` (`0%`) | Static template + `D161_ROLES` still linted (`I8`/`D-197`) |
| Acceptance rate (`SlowPath`) | `0/12` (`0.0`) | `12/12` (`1.0`, `92/92` sentences) | `confirmed_replaced_provisional = true`, `i4_fields_valid = true` |
| Parse errors | n/a (blocked pre-LLM) | `0` | All 9 `D-161` roles populated |
| Latency (cold first / warm median / warm p95 / warm max) | n/a | `15323.00 ms` / `5245.85 ms` / `5570.85 ms` / `5830.78 ms` (`11` warm sections) | `13` total live LLM calls (`12` sections + `1` stale check) |
| Cache hit (`LY-06`) | n/a | `12/12` (`1.0`), `0` extra LLM calls | Unchanged re-submissions served from `SlowLayerCache` |
| Stale discard (`LY-05`) | n/a | `in_flight_observed = true`, `stale_status = "stale"`, `stale_discard_count = 1` | `StalenessGuard` discarded in-flight edit |
| Disagreement monitor (`LY-08`) | n/a | `92` comparisons, `86` disagreements (`rate = 0.934783`) | Provisional `"other"` vs live confirmed `D-161` roles |
| Candidate store (`DS-01`) | n/a | `92` stored candidates, `model_version_match = true` | `source = "slow_layer"`, `model_version = "gemma-26b-gguf"` |
| Default `move` flag (`I6`) | `OFF` | `i6_default_move_flag_off = true` | `default_flags()["move"].enabled == False` |
| Hygiene (`I8` / `D-197`) | n/a | `i8_d197_clean = true` | Counts-only, `0o600`, zero raw prose, zero aggregate terms |

### 5.3 R313/A811 Verification & Residuals

- **TDD red observed before fix:** `tests.test_live_slow_review` failed on unmodified code (`ValueError` from `lint_non_directive_label` on author prose and missing `_STATIC_PROMPT_TEMPLATE`).
- **Targeted tests & lints:** `tests.test_live_slow_review` + `tests.test_slow_path` (`75/75` passed), `python -m analysis.signal_gates` (`0` violations), `scripts/lint_levels.py` (`0` violations), `scripts/lint_no_aggregate.py` (`0` violations).
- **Full Python gate (`gq` lease `f987187f43`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`):** `Ran 9244 tests in 1017.9 s, skipped=64: OK` (`497` files, child math threads `1`, peak child RSS `2074 MiB`).
- **Residuals:** Public-OOD provisional validation only (`expert_count = 0`, `$0.00` USD, not a gate verdict); `analysis/live_slow_review.py` remains unwired in `service/live_analysis_server.py` and the Tauri app shell by design until `G-01` passes (`I6`) and `AP-01` lands.

---

## 6. Live HTTP Server Slow-LLM Real E2E & PR #1981 Hardening (R313/A892)

- **Round / Assignment:** R313 / A892 (`LY-02-03-live-slow-llm-server-real-e2e-and-hardening`, pinned base `d12cd510`)
- **Basis:** **LLM-built / synthetic live-server E2E (provisional)** — newly invented 2-section / 8-sentence synthetic technical draft (`SYNTHETIC_SERVER_E2E_SECTIONS` in `analysis/live_slow_server_e2e.py`); `expert_count = 0`, `$0.00` USD, strictly offline (`I9`), zero private corpus text, zero `test_half`, not a gate verdict.
- **Untracked artifacts (gitignored, atomic `0o600`, counts-only JSON + candidate store):**
  - `/work/embed-write/output/ly02-live-slow-server-e2e-r313/summary.json` (`sha256`: `6e26994d11eaf37570bce271f93a624e68b5db56407878ffc41c310b5e61dd0b`, mode `0600`)
  - `/work/embed-write/output/ly02-live-slow-server-e2e-r313/slow-candidate-labels.jsonl` (`14` stored `slow_layer` candidate records, mode `0600`)

### 6.1 Hardening & Live-Run Wiring Fix (`service/live_analysis_server.py`)

- `_validate_candidate_labels_path(path)` now inspects `os.lstat(raw_path)` and refuses symlinks/non-regular files BEFORE `validate_safe_out_path(path)` calls `Path(path).resolve()`, closing intra-tempdir and intra-`output/` symlink bypasses (PR #1981 nit).
- `_RestrictedCandidateLabelStore.append(...)` now validates `node_id`, `label`, `model_version`, and finite non-bool `timestamp` BEFORE creating/touching the `0o600` file on disk (PR #1981 nit).
- `build_live_analysis_service(...)` keeps bind-host enforcement strictly loopback-only (`check_host(host, port, NetworkPolicy())`), while scoping outbound `NetworkPolicy` to loopback plus ONLY the already-validated RFC1918 LAN slow-LLM host when `--slow-llm-url` targets the local LAN `llama-swap` gateway (`192.168.0.94:9292`, discovered during live E2E).

### 6.2 Live Local-LLM HTTP Server E2E (`gemma-26b-gguf`)

- **Exact command:**

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 10m -n "embed-write R313/A892 live slow-LLM server E2E" -- bash -c '
  echo "GQ_LEASE_ID=${GQ_LEASE_ID:-$GQ_LEASE} GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m analysis.live_slow_server_e2e \
    --slow-llm-url http://192.168.0.94:9292/v1 \
    --slow-llm-model "$GQ_MODEL" \
    --out /work/embed-write/output/ly02-live-slow-server-e2e-r313/summary.json; rc=$?
  python3 scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **`gq` lease ID:** `aacbdd73f2` (`llm=gemma-26b-gguf`, wall time `52 s` of `10 m` estimated)
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Model unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (executed inside lease `aacbdd73f2` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`)
- **`summary.json` SHA-256:** `6e26994d11eaf37570bce271f93a624e68b5db56407878ffc41c310b5e61dd0b`

| Check / Metric | Observed Value | Requirement / Invariant |
| --- | --- | --- |
| `default_off_i6` | `slow_path_is_none=true`, `triage_is_none=true`, `http_status=200`, `move_gated_off=true`, `slow_calls=0` | `I6` (omitting slow-LLM flags keeps slow path OFF and `move` gated OFF) |
| `fast_path_ly02.fast_path_ms` | `20.2466 ms` (`http_status=200`, `under_100ms=true`) | `LY-02` (`POST /v1/batch` returns `< 100 ms` without blocking on slow LLM) |
| `triage_reconcile_ly03_ly04` | `triage_call_count=3`, `triage_busy_count=0`, `confirmed_count=8/8`, `batch_confirmed_count=8/8`, `slow_completion_ms=39075.6178 ms`, `i4_all_valid=true` | `LY-03` / `LY-04` / `I4` (cold load + initial section/sentence confirmation surfaced in HTTP `/v1/batch`) |
| `cache_ly06` | `repeat_http_status=200`, `repeat_batch_ms=16.1152 ms`, `calls_before_repeat=3`, `calls_after_repeat=3`, `extra_llm_calls=0` | `LY-06` (repeat `POST /v1/batch` hits `SlowLayerCache` with `0` extra slow LLM HTTP calls) |
| `staleness_ly05` | `edit1_http_status=200`, `edit2_http_status=200`, `in_flight_observed=true`, `discard_count=2`, `updated_revision_confirmed=true` | `LY-05` (`StalenessGuard` discarded in-flight review on concurrent edit and published Edit 2) |
| `debug_disagreement_ly08` | `http_status=200`, `move_total=9`, `move_disagreements=9`, `move_disagreement_rate=1.0`, `i8_clean=true` | `LY-08` / `I8` (`GET /v1/debug` exposes `DisagreementMonitor` with zero aggregate score keys) |
| `candidate_labels_ds01` | `file_exists=true`, `mode_octal="0o600"`, `record_count=14`, `all_slow_layer_source=true`, `all_model_version_match=true` | `DS-01` (`slow-candidate-labels.jsonl` written with `0o600` mode and valid `slow_layer` entries) |
| `llm_calls` | `total_calls=7`, `error_count=0`, `latencies_ms=[36640.3591, 37917.9241, 1810.1258, 1226.9596, 2530.8481, 2070.8948, 822.2104]` | Live `c0.gemma-26b-gguf` (`2` cold-load concurrent calls + `5` warm calls `822..2531 ms`) |
| `hygiene` / `all_checks_passed` | `i8_d197_clean=true`, `zero_prose=true`, `all_checks_passed=true` | `I8` / `D-197` counts-only `0o600` output |

### 6.3 R313/A892 Residuals

- **Synthetic live-server E2E only:** `expert_count = 0`, `$0.00` USD, zero private corpus text, not a gate verdict.
- **Default-OFF preserved (`I6`):** `service/live_analysis_server.py` keeps the slow-LLM path opt-in (`--slow-llm-url` + `--slow-llm-model`) and `move` gated OFF by default until `G-01` passes.
