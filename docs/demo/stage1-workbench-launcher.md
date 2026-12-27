# Stage-1 Semantic Text Workbench — One-Command Offline Launcher

`python3 -m service.workbench_launcher` starts and wires together the offline loopback Stage-1 Semantic Text Workbench (`AP-02` / `D-210` Priority #1):

1. **Local Python analysis server** (`service.live_analysis_server serve`) on loopback `127.0.0.1:<analysis_port>`.
2. **Local Node editor demo server** (`editor/demo/server.js`) on loopback `127.0.0.1:<ui_port>`, automatically wired with:
   - `--analysis-url http://127.0.0.1:<analysis_port>`
   - `--genres-dir <genres_dir>` (default `examples/demo`; mixed folders containing sidecar JSON files have only valid genre definitions staged into `<state_dir>/genres/`)
   - `--genre-store <state_dir>/genre-store.json`
   - `--settings-file <state_dir>/settings.json`
   - `--suppression-store <state_dir>/suppressions.jsonl`
   - `--report <path>` (`DE-05` single-document real Markdown mode) **or** `--dir <path>` (folder mode, default `examples/demo`).

Both servers are polled until `GET /v1/debug` and `GET /api/analysis/status` (`enabled: true`) return HTTP `200`, after which the launcher prints a ready banner (or single-line JSON with `--json`). Pressing `Ctrl+C` (`SIGINT`) or sending `SIGTERM` cleanly stops both child process groups with zero orphaned processes.

## Quick Start

### GPU profile (`ModernBERT-large` + `BGE-M3`, `D-209` RTX A2000 6 GB lease)

Real Markdown document mode (`DE-05`):

```sh
/work/gpuqueue/bin/gq run -c gpu.a2000:6GB -c cpu:4 -e 30m -n "embed-write stage1 workbench" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /opt/venv/bin/python3 -m service.workbench_launcher \
    --profile gpu \
    --report /path/to/your-report.md \
    --state-dir output/workbench-state
```

Folder mode (defaults to `examples/demo` when `--dir` is omitted):

```sh
/work/gpuqueue/bin/gq run -c gpu.a2000:6GB -c cpu:4 -e 30m -n "embed-write stage1 workbench" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /opt/venv/bin/python3 -m service.workbench_launcher \
    --profile gpu \
    --dir examples/demo \
    --state-dir output/workbench-state
```

Defaults for `--profile gpu`:
- `--fast-classifier modernbert-hf`
- `--embedder bge-m3`
- `--device cuda`
- `--hf-model-dir /work/embed-write/output/hf-rhetorical-moves-v1` (override with `--hf-model-dir`)

### CPU profile (offline zero-GPU smoke / development)

```sh
/work/embed-write/.venv/bin/python -m service.workbench_launcher \
  --profile cpu \
  --report /path/to/your-report.md \
  --state-dir output/workbench-state-cpu
```

Defaults for `--profile cpu`:
- `--fast-classifier onnx-mlp`
- `--embedder hash-stub`
- `--device cpu`
- `--onnx-model /work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (override with `--onnx-model`)

### Machine-readable startup (`--json`)

Pass `--json` to emit a single JSON line on stdout once both health checks succeed, containing `ui_url`, `analysis_url`, `ui_pid`, `analysis_pid`, `state_dir`, `profile`, `mode`, and `target`.

## Wired Panels & Capabilities

When launched via `service.workbench_launcher`, the editor UI automatically activates:

- **Milkdown editor + atomic Save** (`#editor`, `#save-btn`): rich/source Markdown editing with atomic disk persistence (`PUT /api/sample/<name>` with `ETag` / `If-Match`).
- **Live analysis & paired redundancy panel** (`#paired-signals-panel`): `G-04` cross-section `redundancy` signals live over loopback `/api/analysis/batch`.
- **Signal inspector** (`.inspector-mount .inspector`): displays per-signal metadata (`I4`: finite confidence, `method_ref`, layer) with zero aggregate quality scores (`I8`).
- **Per-document genre selector** (`#genre-selector-host`): backed by `/api/genres` and `/api/genre-selection` (`<state_dir>/genre-store.json`).
- **Local settings panel** (`#settings-panel-host`): backed by `/api/settings` (`<state_dir>/settings.json`).
- **Read-only local debug panel** (`#debug-panel-host`): backed by `/api/analysis/debug` -> `/v1/debug`.
- **Per-document suppression store**: backed by `/api/suppressions` (`<state_dir>/suppressions.jsonl`).

## Safety & Invariants

- **Offline loopback-only (`I9`):** refuses any non-loopback `--host` (only `127.0.0.1` and `localhost` are accepted), sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for the analysis child, and imports pure Python stdlib only (zero top-level `torch`, `transformers`, `numpy`, or `onnxruntime` imports).
- **Gate discipline (`I6`):** `move` and all `D-192` opt-in detectors (`--enable-provisional-moves`, `--enable-contextual-density`, `--enable-cross-section-consistency`, `--consistency-claim-roles`, `--enable-section-pacing`, `--enable-source-coverage`, `--enable-nli`, `--enable-async-nli`, `--enable-marks`) default to **OFF** and are forwarded only when explicitly passed on the CLI.
- **Fail-closed state directory:** `--state-dir` is accepted only inside `<repo_root>/output/` or the system temporary directory (`tempfile.gettempdir()`); tracked repository paths and arbitrary filesystem locations are refused. When omitted, a temporary `0o700` state directory is created and removed on shutdown.
- **Zero orphaned processes:** both child processes run in their own process groups (`start_new_session=True`) and are terminated via `SIGTERM` -> grace timeout -> `SIGKILL` in `finally` and signal handlers.

## Live `D-209` RTX A2000 6 GB Chromium E2E Verification

Verified end-to-end with `editor/bench/workbench-e2e-browser.js` against a synthetic multi-section Markdown report in real Headless Chromium (`Chrome/141.0.7390.37`), recorded in `experiments/results/STAGE1-workbench-e2e-browser.json`:

- **Provenance:** **LLM-built / synthetic E2E browser verification (provisional)** — `expert_count = 0`, `$0.00` USD, offline `I9`, `move` default-OFF `I6`.
- **Compute & lease:** `gq` lease `49cdb28aa2` (`gpu.a2000:6GB`, `cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `CUDA_VISIBLE_DEVICES=2`), `ModernBERT-large` + `BGE-M3`, `elapsed_ms = 23344` (~23.3 s total).
- **Matrix:** 4/4 viewport/theme cases passed (`desktop 1440×900` light/dark, `mobile 390×844` light/dark):
  - `console_page_errors = 0` (7 expected optional-sidecar `404` probes in `--report` mode filtered per existing bench convention and recorded separately)
  - `horizontal_overflow_px = 0`
  - `disk_diff_paragraphs = 1` (exact 1-paragraph atomic save diff on disk after Milkdown edit + Save)
  - `batch_http_status = 200`, `redundancy_signal_count = 2` (`G-04` paired panel visible), `move_signal_count = 0` (`I6` default-OFF), `i4_valid = true`
  - `inspector_mounted = true`, `genre_selector_mounted = true`, `settings_panel_reachable = true`, `debug_panel_reachable = true`, `paired_panel_visible = true`
  - `i8_d197_hits = 0`, `raw_html_injection_hits = 0`
  - `zero_orphaned_pids = true` (`launcher_alive = false`, `analysis_alive = false`, `ui_alive = false` after `SIGTERM`).
