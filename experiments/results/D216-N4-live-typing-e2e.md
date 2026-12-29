# D-216 Milestone N4 — Live `gpu.a2000:6GB` 60-WPM Typing Gate Report

- **Assignment:** `R313/A956` (`D216-N4-live-e2e-quickstart-preview`)
- **Basis / Provenance:** LLM-built / synthetic academic manuscript + synthetic JSON source pack (`expert_count = 0`, `cost_usd = 0.0`, offline `I9` verified)
- **Harness:** `editor/bench/d216-n4-live-typing-e2e.js`
- **Counts-Only Artifact:** `experiments/results/D216-N4-live-typing-e2e.json`
- **Overall Gate Verdict:** **PASS (`overall_ok: true`)**

## Compute & Resource Lease (`D-069`, `D-081`, `D-209`)

- **`gq` Lease ID:** `ed8dc35cd9` (`-c gpu.a2000:6GB -c cpu:4 -e 3m`)
- **Thread Cap (`D-081`):** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
- **GPU Device:** `NVIDIA RTX A2000 12GB` (`CUDA_VISIBLE_DEVICES=4`, shared card)
- **Peak Process VRAM (`peak_vram_mb`):** **`3194 MB`** (`3.12 GiB` < `5300 MB` limit — **PASS**; card total used including co-tenant: `5909 / 12282 MB`)
- **Total Wall Time:** `78.7 s` (`78662 ms`)

## Warm `/v1/batch` Latency (`< 100 ms` Gate)

- **Cold Warmup (2 requests, populating caches):** `86.92 ms`
- **Warm Fast-Path `/v1/batch` (`n = 25` steady-state interactive loop dispatches):**
  - **`warm_batch_p50_ms`:** `8.11 ms`
  - **`warm_batch_p95_ms`:** **`14.36 ms`** (`< 100 ms` — **PASS**)
  - **`warm_batch_max_ms`:** `126.87 ms`
- **Uncached 1-New-Sentence `/v1/batch` (`n = 20`, fresh text + hash each call, full GPU forward pass on shared A2000):**
  - `p50 = 50.32 ms`, `p95 = 159.07 ms`, `max = 172.10 ms` (shared-card contention tail)
- **Live Signal Kinds Observed:** `mark`, `move`, `redundancy`, `section_pacing`, `source_coverage`

## 60-WPM Live Keystroke Replay, Drawers & `RD-03` (Desktop Light)

- **Typing Cadence:** `74` chars at `185 ms/char` (~60 WPM, `18.5 s` elapsed), including academic abbreviations (`Fig. 1`, `et al.`, `0.95`) and an incomplete mid-sentence fragment
- **`mid_sentence_fetches`:** **`0`** (fast-layer-only typing test with `confirmPollMs=0`; see Residuals)
- **`active_sentence_dom_flips`:** **`0`**
- **`sealed_batch_dispatched`:** **`1`** (dispatched cleanly after `punctuation + space` + `350 ms` debounce)
- **Untouched `SCORED` Overlays:** `11` before typing -> `12` after seal (`0` flicker)
- **Paragraph Guiding-Note Pill Invariants:** `max_pills_per_paragraph = 1` (`<= 1`), hidden while caret is inside paragraph (`true`), visible when caret moves out (`true`)
- **`Sources` Drawer:** `4` synthetic source items rendered, `0` raw floats (`/\b0\.\d{3,}/`)
- **`Export` Drawer:** `POST /api/analysis/export-context` returned valid `stw.signal/v2` (`format_signals_for_llm_context`) JSON envelope (`31` signals) with Copy + Download controls
- **`RD-03` `"Mark intentional"`:** Peer-context popover opened with `0` `<del>` tags (`D-213`) and `0` raw floats; clicking `"Mark intentional"` dismissed the pill with **`0 px`** paper reflow

## Browser Parity Matrix (`1440x900` & `390x844`, Light & Dark)

| Viewport | Theme | Top Bar (`<= 56 px`) | Paper Top (`<= 110 px`) | Toggle Reflow | Raw Floats | `<del>` in Popovers | Max Pills / Para | Errors | External Reqs (`I9`) | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Desktop (`1440x900`) | Light | `52 px` | `68 px` | `0 px` | `0` | `0` | `1` | `0` | `0` | **PASS** |
| Desktop (`1440x900`) | Dark | `52 px` | `68 px` | `0 px` | `0` | `0` | `1` | `0` | `0` | **PASS** |
| Mobile (`390x844`) | Light | `52 px` | `64 px` | `0 px` | `0` | `0` | `1` | `0` | `0` | **PASS** |
| Mobile (`390x844`) | Dark | `52 px` | `64 px` | `0 px` | `0` | `0` | `1` | `0` | `0` | **PASS** |

- **Teardown:** `zero_orphaned_pids: true` (`launcher_alive: false`, `analysis_alive: false`, `ui_alive: false`)
- **Static Hygiene:** `0` `"Unlabeled passage"` / `"0 synthetic samples"` strings, `0` `I8`/`D-197` directive/aggregate hits across all 4 viewport/theme combinations.

## Launch Command for `embed-write-v1` `reviewserver` Preview (`D-215`)

```bash
PORT=$(/work/reviewserver/bin/review port)
/work/reviewserver/bin/review app embed-write-v1 "$PORT"
/work/gpuqueue/bin/gq run -c gpu.a2000:6GB -c cpu:4 -e 2h -n "embed-write v1.0 reviewserver preview" -- bash -c "
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python3 -m service.workbench_launcher \
    --profile gpu \
    --preset stage1-live \
    --ui-host 0.0.0.0 \
    --ui-port $PORT \
    --allow-lan-host embed-write-v1.review.lan.tuomovendelin.fi \
    --report /path/to/paper.md \
    --sources /path/to/sources.json
"
```

## Residuals

- **LY-04 confirmation polling when `--slow-llm-url` is absent:** The desktop 60-WPM typing test passed `?confirmPollMs=0` because `editor/demo/app.js` otherwise runs up to 8 bounded LY-04 provisional-to-confirmed polls (`1500 ms` interval) after a sealed dispatch even when no `--slow-llm-url` is configured. A small follow-up can auto-disable `confirmPoll` when slow-layer review is off.
- **Shared-card uncached tail:** Uncached 1-new-sentence GPU forward passes had `p50 = 50.32 ms` and `p95 = 159.07 ms` on shared `CUDA_VISIBLE_DEVICES=4` (co-tenant active on the same A2000 card), whereas steady-state warm `/v1/batch` cleared `< 100 ms` at `p95 = 14.36 ms`.
