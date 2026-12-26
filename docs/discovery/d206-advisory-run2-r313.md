# D-206 Advisory Run #2 — Live Workbench Fast-Path Architecture (`ModernBERT-large` vs `DS-03` ONNX MLP) & Non-Directive `D-192` 4-Signal API/UX Contract

- **Date / Round:** 2026-12-26, Supervised Round 287 (`R313`)
- **Governance:** Operator ruling `D-206` item 2 (`docs/decisions.md`), strictly read-only advisory on `gemini-4-carbon-high`; default-model (`gemini-4-neon-medium`) lanes implement and execute.
- **1-line keystone justification:** Decides the live workbench fast-path architecture (`ModernBERT-large` vs `DS-03` ONNX MLP) and locks the non-directive `D-192` 4-signal API/UX contract before Neon lanes implement them.
- **Observed Baseline (`main` @ `062acff0`, post-`R313/A828` `PR #1921` & `R313/A829` `PR #1920`):** Local `/work/embed-write/output/hf-rhetorical-moves-v1/` built and offline-verified (`LLM-built / public-OOD provisional`, `expert_count = 0`, `$0.00` USD).

---

## Part 1: Live Workbench Fast-Path — Demoting `DS-03` ONNX MLP in Favor of `ModernBERT-large`

### 1.1 Verdict: **DEMOTE** `DS-03` ONNX MLP (Do Not Delete); **PROMOTE** PyTorch `bf16` SDPA `ModernBERT-large` as Primary GPU Fast-Path

1. **Why `DS-03` cannot remain the primary GPU fast-path:**
   - **Accuracy ceiling (`D-085` confirmed empirically):** Sentence-independent `BGE-M3` -> `DS-03` CPU ONNX MLP plateaus at held-out `Macro-F1 = 0.4369` (`h=16`, `R313/A732`) to `0.4787` (`h=64`, `R313/A766`), and `PT-03` neighbour/section concatenation only reached `0.4389` (`R313/A739`). By contrast, section-span `ModernBertForRhetoricalMoves` (`A3_section_span_soft_split`, `ModernBERT-large` + `HybridSpanPool` `[mean_pool; attn_pool; sep_pool]` + decoupled `role_head` and `mark_head`) achieves **`role κ = 0.7946` (`[0.7680, 0.8205]`)**, **`Macro-F1 = 0.8087`**, **`ECE = 0.0183`**, **`56.90%` coverage at `4.08%` error** (`tau_5pct = 0.8871`, `T_role = 0.8872`), and **all 8 discourse marks `κ ∈ [0.6996, 0.9078]`** (mean `κ = 0.7951`) on disjoint 40-doc `public-ood-eval` (`R313/A824`, LLM-built provisional, `expert_count = 0`).
   - **Multi-sentence scaling inversion on marks:** In `R313/A782` (`service/live_analysis_server.py`), running 8 separate sequential `DS-03` CPU ONNX mark heads scaled to `marks_ms = 65.50 ms` (30 sents) and `138.73 ms` (60 sents), whereas `ModernBERT-large` computes **all 9 heads (`1` role + `8` marks) simultaneously in a single GPU forward pass** (`33.51 ms` p50 / `42.69 ms` p95 for an entire 814–1,560-token section in `R313/A828`).
2. **Why DEMOTE (keep as Tier-2 CPU / CI fallback) rather than delete `DS-03`:**
   - Gate Python (`/work/embed-write/.venv/bin/python`) and GitHub Actions `ubuntu-latest` (`editor tests` in `.github/workflows/nightly.yml`) have `onnxruntime 1.32.0` (`CPUExecutionProvider` only) + `numpy` + `tokenizers`, and **zero `torch`/`transformers`/`safetensors`**.
   - `ModernBERT-large` ONNX FP32 on CPU (`4` threads) achieves `100.00%` top-1 parity (`1,567/1,567`), but at **p50 `3,032 ms` / p95 `7,060 ms`** per section (`R313/A828`). Dynamic INT8 collapsed on real OOD prose (`69.75%` top-1 parity, `delta_kappa = 0.3482`) and is **permanently excluded** (`D-191`/`D-200`).
   - Keeping `DS-03` `OnnxClassifier` as `--fast-classifier onnx-mlp` preserves `< 2.5 ms` zero-PyTorch CI/Gate loopback E2E testing and sub-140 ms interactive CPU-only typing fallback.

### 1.2 Exact Recommended Fast-Path Architecture

#### (a) GPU-Equipped Local Box (RTX 3090 — Target `< 25–35 ms` p95 Classifier, `< 75 ms` p95 Full `/v1/batch`)
- **Runtime choice:** Persistent warm PyTorch `bf16` + SDPA (`attn_implementation="sdpa"`); do **not** install `onnxruntime-gpu` or TensorRT (avoids offline wheel conflicts and dual GPU memory pools alongside `BGE-M3`).
- **Deterministic `< 25–35 ms` p95 live-editing levers:**
  1. **Dirty-section-only GPU scoring:** Score only sections whose `section_hash` changed; unchanged sections hit LRU cache in `< 0.05 ms`.
  2. **Paragraph-aligned live token window cap (`max_live_tokens = 1024`, full `4096` on initial load / idle):** When a dirty section exceeds `1,024` tokens, pack `[CLS] Heading: <section_heading> [SEP]` + whole paragraphs centered around the dirty paragraph(s) up to `1,024` tokens, updating windowed spans and retaining cached predictions for untouched paragraphs.
  3. **Startup CUDA warmup at `L = 1024`:** Run `2` dummy `bf16` forward passes (`span_count = 32`) during server startup before emitting ready JSON to eliminate the `177.0 ms` first-allocation spike.
  4. **Optional bucketed `torch.compile` (`--compile-modernbert`, default `False`):** Keep eager `bf16` + SDPA as the fast-starting default.

#### (b) CPU-Only Fallback Mode (Split by Duty Cycle)
- **Synchronous interactive fast-path (`--device cpu` or `--fast-classifier onnx-mlp`):** Demoted `DS-03` CPU ONNX MLP + vectorized 8-mark ONNX pass over cached sentence vectors.
- **Asynchronous background / batch CPU path (zero PyTorch):** `RhetoricalMovesOnnx` (`onnx/model.onnx` FP32, `CPUExecutionProvider`, `D-081` thread cap via `_resolve_ort_thread_cap`) on offline batch/CLI or async `SlowPath` (`max_workers=1`, `StalenessGuard` `LY-05`).

### 1.3 Coexistence of `ModernBERT-large` and `BGE-M3` (and Opt-In `DeBERTa-NLI`) in `service/live_analysis_server.py`

- **Single shared sidecar process on one RTX 3090:** Combined `BGE-M3` (`bf16`) + `ModernBERT-large` (`bf16`) peak VRAM `~3.6–4.2 GB` (`< 4.85 GB` with opt-in `DeBERTa-v3-large` NLI `fp16`), guarded by a shared `_gpu_lock = threading.Lock()` under `torch.inference_mode()`.
- **Two-tier LRU caches:**
  1. **Sentence/Node Embedding LRU (`CachedEmbedder`):** `(content_hash, bge_model_id) -> tuple[float, ...]`, bounded `max_entries = 16_384` (`~64 MB` RAM), feeding `EX-01`, `RD-01`/`D-194`, and `D-192` P3 `source_coverage` with `single_embed_call_per_request = True`.
  2. **Section-Span `ModernBERT-large` LRU:** `(section_hash, model_version) -> dict[node_id, BundlePrediction]`, bounded `max_sections = 512` (`< 8 MB` RAM).
- **Downstream `D-192` synergy:** Pass cached `(role_label, active_marks)` from `ModernBERT-large` directly into `contextual_density` (re-enabling `SUBSTANTIVE_MARKS` protection), `section_pacing` (`role_counts`), and `cross_section_consistency` (eliminating unfiltered NLI pair explosion).

### 1.4 Feature Flag & Rollback Lifecycle (`I6`) and Acceptance Gates

- **Governance preserved:** `SF-04` (`analysis/signal_gates.py`) stays unchanged; `move` remains gated OFF by default (`--enable-provisional-moves`, default `False`, removal gate `G-01`) and enforces `G-04` `cautious` selective abstention (`confidence >= role_accept_tau`, syncing `LY-03` `triage_cutoff = role_accept_tau`). `redundancy` (`D-194` objective repetition) stays ON by default; `8` marks (`G-04` `passed`) apply `D-191` Option A `states_own_conclusion >= 0.50` floor.
- **Instant rollback:** `--fast-classifier onnx-mlp` (or omitting `--hf-model-dir`) reverts immediately to `DS-03` CPU ONNX MLP with zero client/schema changes.
- **Mandatory acceptance gates:**
  - Offline/Gate-Python isolation (`"torch" not in sys.modules`, `0` sockets).
  - Parity: `100.0%` vs `AutoModel.from_pretrained(...).predict()` at matching dtype; `bf16` vs `fp32` `top1_role_parity >= 0.995`.
  - RTX 3090 latency/VRAM: dirty-section `ModernBERT-large` `bf16` (`L <= 1024`) p50 `<= 25 ms` / p95 `<= 35 ms`; warm 1-paragraph edit `/v1/batch` p50 `<= 55 ms` / p95 `<= 75 ms` (`< 100 ms` `LY-01` bar); co-resident VRAM `<= 4,200 MB` (`<= 5,500 MB` with NLI).

---

## Part 2: Locking the Non-Directive (`D-197`, `I8`) API & UX Contract for the Four `D-192` Signals

### 2.1 Canonical Unified JSON Signal Schema (`stw.signal/v2`)

Every signal emitted over `/v1/batch` conforms to `stw.signal/v2` (`schema`, `node_id`, `level`, `kind`, `subkind`, `label`, `confidence`, `method_ref`, `layer`, `computed_at`, `provenance.{basis, expert_count, calibration}`, `value.{observation, section_id, section_heading, section_type, span, writer_note, evidence, pair?}`):

1. **Objective Paired Repetition (`D-194`, `D-197`, `D-199`):** `kind="redundancy"` (`display_name="Repetition"`), `subkind="repeated_passage"`, `label="Repeated passage"`, symmetric `PairedAnchor` (`anchor_a`/`anchor_b` with full surrounding paragraph `context_text`, `highlight_span`, `mention_span`).
2. **Contextual Density & Local Restatement (`D-192` P1, `D-197`):** `kind="contextual_density"`, `subkind` in `{"low_concrete_density", "framing_metadiscourse", "contextual_restatement"}`, NLI threshold `0.90` (`R313/A806`).
3. **Move-Budget & Length Pacing (`D-192` P1):** `kind="section_pacing"`, `subkind="section_pacing_envelope"`, `level="section"`, suppressed when `n_docs < 5`.
4. **Cross-Section Numerical & Factual Consistency (`D-192` P2, `D-199`):** `kind="cross_section_consistency"`, `subkind` in `{"quantity_conflict", "date_conflict", "factual_contradiction"}`, symmetric `PairedAnchor` (`D-199`).
5. **Source-Coverage / Omission Check (`D-192` P3, Stage-2 `AD-*`):** `kind="source_coverage"`, `subkind` in `{"unaddressed_source_item", "partial_source_coverage", "addressed_source_item"}`, `level="document"` or `"sentence"` (for partial match), carrying `fact_text` in live UI responses (counts-only in bench summaries).

- **Unified `I8` + `D-197` banned vocabulary** enforced identically in Python and JS (word-boundary regex adding `bloat(ed)?`, `verbose`, `verbosity`, `wordy`, `shorten*`, `condense*`, `eliminate*`, `must[_ -]fix`, `should[_ -](?:cut|trim|delete|remove|rewrite|shorten)`).
- **Stage-2 LLM consumer contract (`format_signals_for_llm_context`):** Carries mandatory non-directive `epistemic_notice`; grounding/consistency observations (`source_coverage`, `cross_section_consistency`) feed `AD-02`/`AD-03`/`AD-08` (still requiring human diff action under `I5`), whereas structural observations (`contextual_density`, `repeated_passage`, `section_pacing`) are strictly read-only awareness and never wired to an automated deletion/trimming loop.

### 2.2 Concrete Codebase Gaps Audited at `062acff0`

1. `service/server.py:59` (`_parse_items`): strips `hash`, `level`, `section_id`, `section_heading` from HTTP `POST /v1/batch`, collapsing real ULID blocks into 1-block sections.
2. `analysis/cross_section_consistency.py:39`: stale `DEFAULT_TARGET_ROLES = ("report_finding",)` instead of `D-161` `"report_finding_or_observation"`; missing `D-199` `context_text`/`highlight_span`.
3. `service/live_analysis_server.py`: `line 567` lacks embedding LRU; `line 1359` hard-codes `role="other", marks=()` (disabling `SUBSTANTIVE_MARKS`); `line 1466` hard-codes `role="report_finding"` on all sentences (causing NLI pair explosion); `line 1335` uses `0.85` instead of `0.90`; `lines 1891–1905` drop `fact_text`.
4. `analysis/signals.py:161` & `analysis/fluff_pacing.py`: `"Redundancy"` display name & retired `RD-02` limit; legacy `Fluff*`/`FILLER_ROLES` primary symbol names.
5. `editor/demo/live-analysis.js`, `editor/demo/app.js`, `editor/src/inspector.js`: missing `'document'` granularity; unanchored `FORBIDDEN_D197_RE` (false-positives on `"bookkeeping"`); `extractBatchItems` omits `section_heading`; paired panel lacks `D-199` side-by-side paragraph context & in-place dual ProseMirror highlight; `inspectSignal` returns `null` for non-move overlays.

### 2.3 Prioritized 4-Lane Execution Plan (`gemini-4-neon-medium`, `D-200` `<= 3` Cap, `D-102` Stocked)

- **Wave 1 (3 parallel lanes at `main`, zero file overlap):**
  1. **`R313/A830`** (`LY-01-modernbert-fast-path-and-cache`, `gpu.3090:1` + `cpu`): `analysis/modernbert_fast_path.py` + `CachedEmbedder` + `experiments/bench_fast_path_100k.py` `--classifier modernbert-hf` RTX 3090 100k-word & 60-section parity/latency benchmark.
  2. **`R313/A831`** (`SF-03-d192-signal-contract-and-server-metadata`, pure `cpu`): `analysis/signal_contract.py` (`stw.signal/v2` + `format_signals_for_llm_context`), `service/server.py` metadata preservation fix, `analysis/signals.py` + `analysis/fluff_pacing.py` + `analysis/cross_section_consistency.py` `D-194`/`D-197`/`D-199`/`D-161` upgrades.
  3. **`R313/A832`** (`DE-06-live-paired-context-and-inspector`, pure `cpu`): `editor/demo/live-analysis.js`, `editor/demo/app.js`, `editor/demo/demo.css`, `editor/src/inspector.js` — `D-199` side-by-side paired context + in-place dual highlight, synced word-boundary `D-197` guard, `section_heading` emission, non-move `inspectSignal`, and Chromium verification (`DE-06`).
- **Wave 2 (immediately after `A830` & `A831` merge):**
  4. **`R313/A833`** (`LY-01-wire-modernbert-fast-path-live-server`, `gpu.3090:1` + `cpu`): wire `ModernBertFastPathScorer`, `CachedEmbedder`, and `stw.signal/v2` into `service/live_analysis_server.py` + `service/analysis_handler.py` and run live RTX 3090 `/v1/batch` dirty-edit benchmark (`p95 <= 75 ms < 100 ms`).
