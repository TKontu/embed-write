# AD-03 Live Public-OOD Stage-2 Grounded Drafting Pilot (R313/A778)

## Basis and Guardrails

- **Basis:** LLM-built / public-OOD provisional (no expert judgment, not a `G-02` or `G-05` gate verdict).
- **Expert count:** `0` (`g02_gate_passed = false`, `g05_gate_passed = false`).
- **Monetary cost:** `$0.00` USD (100% local/offline execution; invariant `I9`).
- **Data boundary:** Public open-license OOD-01 documents only (`/work/embed-write/output/moves/mv136-r313/public.jsonl` joined read-only with `/work/embed-write/output/distill-r313/{documents,labels,vectors}.jsonl`). Zero private corpus text, zero `test_half`, zero writes into `distill-r313/`.
- **Stage-2 wiring:** Strictly unwired / default-OFF in the live UI and editor (`stage2_wired_in_ui = false`; invariant `I6`).
- **Draft status invariant (`I5`):** Every assembled draft remained `status="draft"` and every block carried `provenance="machine"`. `service.draft_status.mark_reviewed` was never called.
- **No aggregate score (`I8` / `D-197`):** Strictly separate per-check counts and descriptive coverage observations; zero combined quality or coherence scores; zero raw text in summary artifacts or this document.

## Compute Leases and Artifacts

| Step | Resource / Claim | `gq` Lease ID | Model(s) | Outcome |
|---|---|---|---|---|
| Step A (`generate`) | `llm=gemma-26b-gguf` | `e0817fcd3a` | `gemma-26b-gguf` (`$GQ_MODEL`) | Exit `0`; unloaded cleanly (`unloaded: c0.gemma-26b-gguf`) |
| Step B (`verify`) | `gpu.3090:1` (`CUDA_VISIBLE_DEVICES=0`) | `5c607d575d` | `BAAI/bge-m3` (`bf16`) + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`) | Exit `0`; peak VRAM `3495.97 MB` (`3.4 / 24 GB`) |

- **Runner module:** `service/live_draft_pilot.py` (`generate` and `verify` subcommands)
- **Output directory (gitignored, `0o600`):** `/work/embed-write/output/ad03-draft-pilot-r313/`
  - `drafts.jsonl` SHA-256: `863cdee713cf65e18f37c37ada13fab6d3cc4bef85882f87c5e2add0dadf6168`
  - `generate_manifest.json` SHA-256: `4a46b0902f902be6e51d1ab8de2870fb49955435bd061920f10692b2d13343bc`
  - `draft_pilot_summary.json` SHA-256: `9bd9ca251291ae7fd02f21c44e64e75f27fc60c01a0b0958b10b855db48bdf6b`

## Split and Planner Configuration

- **Document split (`seed=0`):** `40` public OOD-01 documents -> `31` train / `9` held-out (`zero_doc_leakage = true`).
- **Train-only models:** `SQ-01` `TransitionStats`, `SQ-02` `ExpectedMoves`, and `EX-01` `ExemplarIndex` with `128`-dim document-centered PCA (`D-193`) at `level="sentence"` (`I2`).
- **Target documents (`5` held-out, prioritized by numeric sentence density):**
  - `gutenberg_essays_humanities__pg16643`
  - `arxiv_physics__2612.24220`
  - `arxiv_stat__2612.22889`
  - `arxiv_stat__2612.23491`
  - `gutenberg_essays_humanities__pg4212`
- **Section plan (`AD-01`):** `section_types = ["introduction", "results"]`, `min_support = 5`, `include_optional = True`, `max_moves = 3` (`used_fallback_sections = false`, `6` planned moves per draft, `30` total).
- **Source items (`SR-02` / `AD-02`):** `12` validated `SourceItem` inputs per target document (`60` total), `k_sources = 5` per move using offline `lexical_score`.

## Aggregate Results (`AD-01`..`AD-08` + `D-192` P3)

| Check / Module | Metric | Observed Count / Value |
|---|---|---|
| `AD-01` / `AD-03` | Planned / generated moves | `30` / `30` (`5` drafts, `63` sentences) |
| `EX-01` / `EX-02` | Self-document or held-out exemplar leaks | `0` |
| `AD-06` / `AD-07` (`I5`) | `all_drafts_status_draft` / `all_blocks_machine_provenance` | `true` / `true` |
| `AD-04` (`check_grounding`) | Linked / unlinked / unknown-source sentences | `63` / `0` / `0` |
| `AD-05` (`check_quantities`) | Matched / unmatched quantities | `37` / `0` |
| `AD-08` (`open_draft_review`) | Open issues (`high` / `medium` / `low`) | `0` (`0` / `0` / `0`); `overlays.enabled = true`, severity-sorted |
| `D-192` P3 (`check_source_coverage`) | Addressed / partial / unaddressed source facts (`top_k=3`, `entailment_threshold=0.60`, `layer="confirmed"`) | `10` / `1` / `49` (of `60` total facts against `63` draft sentences; `180` NLI pairs) |

## Per-Draft Counts (Counts-Only, Zero Raw Text)

| Target Document | Moves | Sentences | `AD-04` Linked / Flagged | `AD-05` Qty Matched / Unmatched | `AD-08` Open Issues | `D-192` P3 Addressed / Partial / Unaddressed (of 12) | Gen Latency (s) | Verify Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gutenberg_essays_humanities__pg16643` | 6 | 12 | 12 / 0 | 0 / 0 | 0 | 0 / 0 / 12 | 14.412 | 5.861 |
| `arxiv_physics__2612.24220` | 6 | 12 | 12 / 0 | 4 / 0 | 0 | 2 / 0 / 10 | 6.279 | 1.413 |
| `arxiv_stat__2612.22889` | 6 | 12 | 12 / 0 | 14 / 0 | 0 | 5 / 0 / 7 | 6.568 | 0.381 |
| `arxiv_stat__2612.23491` | 6 | 15 | 15 / 0 | 0 / 0 | 0 | 0 / 0 / 12 | 6.621 | 0.948 |
| `gutenberg_essays_humanities__pg4212` | 6 | 12 | 12 / 0 | 19 / 0 | 0 | 3 / 1 / 8 | 6.904 | 0.760 |
| **Total** | **30** | **63** | **63 / 0** | **37 / 0** | **0** | **10 / 1 / 49** (of 60) | **41.012** | **9.362** |

## Latency and VRAM Breakdown

- **Step A (`generate`, `gemma-26b-gguf` via local `llama-swap`):** `41.012 s` generation total across `30` move calls (`~1.37 s/move`, excluding corpus load and cold model load).
- **Step B (`verify`, RTX 3090 `CUDA_VISIBLE_DEVICES=0`):**
  - `BAAI/bge-m3` (`bf16`): load `22.019 s`, embed `1.608 s`, peak VRAM `3458.04 MB`.
  - `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`): load `8.368 s`, NLI `7.697 s` (`180` pairs), peak VRAM `3495.97 MB`.
  - Total `check_source_coverage` wall time (retrieval + NLI across 5 drafts): `9.362 s`.

## Key Observation and Residuals

1. **Complementary coverage vs. link/quantity checks:** `AD-04` (`63/63` linked, `0` flagged) verifies structural span-to-source ID links, and `AD-05` (`37/37` matched, `0` unmatched) verifies that emitted numbers trace to source items without fabrication. Neither detects *omission* of unused source facts. `D-192` P3 (`10` addressed, `1` partial, `49` unaddressed of `60` source facts) directly surfaces omitted source items — largely because `AD-02` currently selects at most `k=5` items per move via `lexical_score` and each move generates only 2–3 sentences.
2. **Provisional OOD basis (not a gate):** All move labels (`llm_consensus`) and source items come from public OOD-01 documents with `0` expert ratings. Passing `G-02` and `G-05` still requires expert evaluation on real domain reports (`[H]`).
3. **Lexical source selection residual:** `AD-02` used `lexical_score` against `"<section_type>: <move>"` queries; replacing it with an embedding-based scorer (post `G-03`) is expected to improve source-item recall per move.
4. **Lease ID env propagation:** `gq run` did not export `GQ_LEASE_ID` into the subprocess environment, so `draft_pilot_summary.json` recorded `gq_leases: {generate: null, verify: null}`; the actual lease IDs (`e0817fcd3a` and `5c607d575d`) are recorded above and in the round result JSON.
5. **Scale bound:** Tested on `40` public OOD-01 documents (`31` train / `5` target drafts, `60` source facts, `63` draft sentences); full-corpus `100k`-passage memory and throughput remain an untested residual.

---

## Lexical vs. Embedding Source Selection Comparison (R313/A794, 2026-12-26)

### Basis and Guardrails

- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-02`/`G-05` verdict).**
- **Data boundary:** Identical `40`-document public OOD-01 split (`seed=0`, `31` train / `9` held-out, same `5` target documents, `60` validated `SourceItem` inputs, `30` planned moves). Zero private corpus text, zero `test_half`, zero writes into `distill-r313/` or `output/ad03-draft-pilot-r313/`.
- **Invariants:** `I5` (`all_drafts_status_draft = true`, `all_blocks_machine_provenance = true`, `mark_reviewed` never called), `I6` (`stage2_wired_in_ui = false`, default-OFF; `--source-scorer` defaults to `"lexical"`), `I8`/`D-197` (counts-only, zero aggregate quality scores, zero raw text), `I9` (pure-stdlib `make_embedding_scorer`, zero top-level ML imports, offline local models only).

### Compute Leases and Artifacts (`output/ad03-draft-pilot-r313-emb/`)

| Step | Resource / Claim | `gq` Lease ID | Model(s) | Outcome |
|---|---|---|---|---|
| Step A0 (`embed-sources`) | `gpu.3090:1` (`CUDA_VISIBLE_DEVICES=0`) | `61fbd11e53` | `BAAI/bge-m3` (`bf16`, `local_files_only=True`) | Exit `0`; `6` move queries + `60` source items (`1024`-d); load `4.3583 s`, embed `0.5657 s`, peak VRAM `2311.79 MB` |
| Step A (`generate --source-scorer embedding`) | `llm=gemma-26b-gguf` | `899a8e4239` | `gemma-26b-gguf` (`$GQ_MODEL`) | Exit `0`; `37.2485 s` total across `30` moves; unloaded cleanly (`unloaded: c0.gemma-26b-gguf`) |
| Step B (`verify`) | `gpu.3090:1` (`CUDA_VISIBLE_DEVICES=0`) | `2eec00033d` | `BAAI/bge-m3` (`bf16`) + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`) | Exit `0`; embed `0.5616 s`, NLI `1.4546 s` (`180` pairs), verify total `2.035 s`, peak VRAM `3502.66 MB` |

- **Output directory (gitignored, all files `0o600`, counts-only / zero raw text in JSON summaries & vectors):** `/work/embed-write/output/ad03-draft-pilot-r313-emb/`
  - `source_vectors.json` SHA-256: `c1e06a1be9f772ec6f40ae4d872793e971fd4c9fcdd8cb54c53a5ce5809dd046`
  - `drafts.jsonl` SHA-256: `6fa36168392ae3a3d3f4f5f1b51519305f15cc273942ada941f978ad93bd1c4a`
  - `generate_manifest.json` SHA-256: `4e1bd493f19d89e6fc781f08d236b2badae5742c61d8c26362bab69a8ed91c4b`
  - `draft_pilot_summary.json` SHA-256: `2d00bb05fcdb37f6c171fd1a5e5c7468aeb72e801705cd494d2f3a24e89a58ff`

### Aggregate Comparison: Lexical (`A778`) vs. Embedding (`A794`)

| Check / Module | Metric | `A778` Lexical Baseline | `A794` Embedding Scorer (`BGE-M3`) | Delta (`A794 - A778`) |
|---|---|---:|---:|---:|
| `AD-01` / `AD-03` | Planned / generated moves (`5` drafts) | `30 / 30` (`63` sents) | `30 / 30` (`62` sents) | `0 / 0` (`-1` sent) |
| `EX-01` / `EX-02` | Self-document or held-out exemplar leaks | `0` | `0` | `0` |
| `AD-06` / `AD-07` (`I5`) | `all_drafts_status_draft` / `all_blocks_machine_provenance` | `true / true` | `true / true` | unchanged |
| `AD-04` (`check_grounding`) | Linked / unlinked / unknown-source sentences | `63 / 0 / 0` | `62 / 0 / 0` | `-1 / 0 / 0` |
| `AD-05` (`check_quantities`) | Matched / unmatched quantities | `37 / 0` | `24 / 0` | `-13 / 0` |
| `AD-08` (`open_draft_review`) | Open issues (`high` / `medium` / `low`) | `0` (`0 / 0 / 0`) | `0` (`0 / 0 / 0`) | `0` |
| `D-192` P3 (`check_source_coverage`) | Addressed / partial / unaddressed (of `60` facts, `top_k=3`, `entailment_threshold=0.60`, `layer="confirmed"`) | `10 / 1 / 49` | `18 / 1 / 41` | **`+8` addressed / `0` partial / `-8` unaddressed** |
| Latency | Generation total / verify total (s) | `41.012 / 9.362` | `37.2485 / 2.035` | `-3.7635 / -7.327` |

### Per-Draft Comparison (Counts-Only, Zero Raw Text)

| Target Document | `AD-04` Linked / Flagged (Emb) | `AD-05` Qty Matched / Unmatched (Emb) | `AD-08` Open Issues (Emb) | `D-192` P3 Lexical (`A778`) A / P / U | `D-192` P3 Embedding (`A794`) A / P / U | Addressed Delta |
|---|---:|---:|---:|---:|---:|---:|
| `gutenberg_essays_humanities__pg16643` | `12 / 0` | `0 / 0` | `0` | `0 / 0 / 12` | `2 / 0 / 10` | `+2` |
| `arxiv_physics__2612.24220` | `12 / 0` | `12 / 0` | `0` | `2 / 0 / 10` | `3 / 0 / 9` | `+1` |
| `arxiv_stat__2612.22889` | `13 / 0` | `7 / 0` | `0` | `5 / 0 / 7` | `8 / 1 / 3` | `+3` |
| `arxiv_stat__2612.23491` | `13 / 0` | `0 / 0` | `0` | `0 / 0 / 12` | `1 / 0 / 11` | `+1` |
| `gutenberg_essays_humanities__pg4212` | `12 / 0` | `5 / 0` | `0` | `3 / 1 / 8` | `4 / 0 / 8` | `+1` |
| **Total** | **`62 / 0`** | **`24 / 0`** | **`0`** | **`10 / 1 / 49`** | **`18 / 1 / 41`** | **`+8`** |

### Observations and Remaining Residuals

1. **Residual #3 addressed:** Replacing `lexical_score` with `make_embedding_scorer` (`BAAI/bge-m3` cosine similarity) increased `D-192` P3 confirmed addressed source facts from `10` to `18` of `60` (`+8`, `+80%` relative) and reduced unaddressed facts from `49` to `41`, with positive gains on all `5` held-out documents and zero regressions on `AD-04` (`62/62` linked, `0` flagged), `AD-05` (`24/24` matched, `0` unmatched), or `AD-08` (`0` open issues).
2. **Remaining unaddressed facts (`41/60`):** Even with dense retrieval, each move selects at most `k=5` items and emits `2–3` sentences across `6` moves per document; source items whose topic does not align with the planned `introduction` + `results` moves remain unused. Coverage-aware selection (tracking unused items across moves) is a natural follow-up once `G-03` selects the production embedding model.
3. **Provisional OOD basis (`expert_count = 0`):** Still public OOD-01 with `llm_consensus` move labels; not a `G-02`/`G-05` gate verdict.
4. **Lease ID env propagation:** `gq run` does not export `GQ_LEASE_ID` into subprocesses, so `draft_pilot_summary.json` records `null` in `gq_leases`; actual lease IDs (`61fbd11e53`, `899a8e4239`, `2eec00033d`) are documented above and in the round result JSON.

---

## Coverage-Aware Cross-Move Source Selection 3-Way Comparison (R313/A804, 2026-12-26)

### Basis and Guardrails

- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-02`/`G-05` verdict).**
- **Data boundary:** Identical `40`-document public OOD-01 split (`seed=0`, `31` train / `9` held-out, same `5` target documents, `60` validated `SourceItem` inputs, `30` planned moves), reusing read-only pre-embedded `BAAI/bge-m3` vectors from `R313/A794` (`/work/embed-write/output/ad03-draft-pilot-r313-emb/source_vectors.json`, SHA-256 `c1e06a1be9f772ec6f40ae4d872793e971fd4c9fcdd8cb54c53a5ce5809dd046`). Zero private corpus text, zero `test_half`, zero writes into `distill-r313/` or earlier pilot output directories.
- **Invariants:** `I2` (sentence-level exemplars), `I5` (`all_drafts_status_draft = true`, `all_blocks_machine_provenance = true`, `mark_reviewed` never called), `I6` (`stage2_wired_in_ui = false`, default-OFF; `--coverage-penalty` defaults to `0.0`), `I8`/`D-197` (counts-only, zero aggregate quality scores, zero raw text), `I9` (pure-stdlib bounded-memory `coverage_penalty` in `service/source_selection.py`, zero top-level ML imports, offline local models only).

### Compute Leases and Artifacts (`output/ad03-draft-pilot-r313-cov/`)

| Step | Resource / Claim | `gq` Lease ID | Model(s) | Outcome |
|---|---|---|---|---|
| Step A0 (reused from `A794`) | `gpu.3090:1` (`CUDA_VISIBLE_DEVICES=0`) | `61fbd11e53` (reused read-only) | `BAAI/bge-m3` (`bf16`, `local_files_only=True`) | Pre-embedded `6` move queries + `60` source items (`1024`-d); SHA-256 `c1e06a1be9f772ec6f40ae4d872793e971fd4c9fcdd8cb54c53a5ce5809dd046` |
| Step A (`generate --source-scorer embedding --coverage-penalty 0.35`) | `llm=gemma-26b-gguf` | `c450df3555` | `gemma-26b-gguf` (`$GQ_MODEL`) | Exit `0`; `39.0862 s` total across `30` moves; unloaded cleanly (`unloaded: c0.gemma-26b-gguf`) |
| Step B (`verify`) | `gpu.3090:1` (`CUDA_VISIBLE_DEVICES=0`) | `be055a820f` | `BAAI/bge-m3` (`bf16`) + `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`fp16`) | Exit `0`; embed `1.8431 s`, NLI `3.8771 s` (`180` pairs), verify total `5.8261 s`, peak VRAM `3554.34 MB` |

- **Output directory (gitignored, all files `0o600`, counts-only / zero raw text in JSON summaries):** `/work/embed-write/output/ad03-draft-pilot-r313-cov/`
  - `drafts.jsonl` SHA-256: `60dbdf7ddbeaa2040f741e239970070a3ce12def89093189418e22b230339a7d`
  - `generate_manifest.json` SHA-256: `6c367abe045b058188db196e51a44c5ff92e708ebf9426a672a7e05a9094b32b`
  - `draft_pilot_summary.json` SHA-256: `166e98245c67ec757ce22524c2e53b40856d748f3941dceb4c7dacd72da63872`

### 3-Way Aggregate Comparison: Lexical (`A778`) vs. Embedding Independent (`A794`) vs. Embedding Coverage-Aware (`A804`, `coverage_penalty=0.35`)

| Check / Module | Metric | `A778` Lexical (`pen=0.0`) | `A794` Emb Indep (`pen=0.0`) | `A804` Emb Cov (`pen=0.35`) | Delta (`A804 - A794` / `A804 - A778`) |
|---|---|---:|---:|---:|---:|
| `AD-01` / `AD-03` | Planned / generated moves (`5` drafts) | `30 / 30` (`63` sents) | `30 / 30` (`62` sents) | `30 / 30` (`61` sents) | `0 / 0` (`-1` / `-2` sents) |
| `AD-02` (`select_sources`) | Unique selected / unused source items across draft (of `60`; per-section `unused_ids` sum) | `27 / 33` (`70`) | `41 / 19` (`53`) | **`60 / 0` (`0`)** | **`+19` / `+33` unique (`-19` / `-33` unused)** |
| `EX-01` / `EX-02` | Self-document or held-out exemplar leaks | `0` | `0` | `0` | `0` / `0` |
| `AD-06` / `AD-07` (`I5`) | `all_drafts_status_draft` / `all_blocks_machine_provenance` | `true / true` | `true / true` | `true / true` | unchanged |
| `AD-04` (`check_grounding`) | Linked / unlinked / unknown-source sentences | `63 / 0 / 0` | `62 / 0 / 0` | `61 / 0 / 0` | `-1 / 0 / 0` vs `A794` |
| `AD-05` (`check_quantities`) | Matched / unmatched quantities | `37 / 0` | `24 / 0` | `23 / 0` | `-1 / 0` vs `A794` |
| `AD-08` (`open_draft_review`) | Open issues (`high` / `medium` / `low`) | `0` (`0 / 0 / 0`) | `0` (`0 / 0 / 0`) | `0` (`0 / 0 / 0`) | `0` / `0` |
| `D-192` P3 (`check_source_coverage`) | Addressed / partial / unaddressed (of `60` facts, `top_k=3`, `entailment_threshold=0.60`, `layer="confirmed"`) | `10 / 1 / 49` | `18 / 1 / 41` | **`26 / 1 / 33`** | **`+8` vs `A794` (`+44.4%`), `+16` vs `A778` (`+160%`)** |
| Latency | Generation total / verify total (s) | `41.012 / 9.362` | `37.2485 / 2.035` | `39.0862 / 5.8261` | `+1.8377 / +3.7911` vs `A794` |

### 3-Way Per-Draft Comparison (Counts-Only, Zero Raw Text)

| Target Document | `AD-02` Unique Selected (`A778` / `A794` / `A804`, of 12) | `AD-04` Linked / Flagged (`A804`) | `AD-05` Qty Matched / Unmatched (`A804`) | `AD-08` Open Issues (`A804`) | `D-192` P3 `A778` A / P / U | `D-192` P3 `A794` A / P / U | `D-192` P3 `A804` A / P / U | Addressed Delta (`A804 - A794` / `A804 - A778`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gutenberg_essays_humanities__pg16643` | `5 / 8 / 12` | `12 / 0` | `0 / 0` | `0` | `0 / 0 / 12` | `2 / 0 / 10` | `2 / 0 / 10` | `0 / +2` |
| `arxiv_physics__2612.24220` | `6 / 8 / 12` | `12 / 0` | `10 / 0` | `0` | `2 / 0 / 10` | `3 / 0 / 9` | `8 / 0 / 4` | `+5 / +6` |
| `arxiv_stat__2612.22889` | `5 / 10 / 12` | `12 / 0` | `7 / 0` | `0` | `5 / 0 / 7` | `8 / 1 / 3` | `9 / 1 / 2` | `+1 / +4` |
| `arxiv_stat__2612.23491` | `6 / 8 / 12` | `13 / 0` | `2 / 0` | `0` | `0 / 0 / 12` | `1 / 0 / 11` | `2 / 0 / 10` | `+1 / +2` |
| `gutenberg_essays_humanities__pg4212` | `5 / 7 / 12` | `12 / 0` | `4 / 0` | `0` | `3 / 1 / 8` | `4 / 0 / 8` | `5 / 0 / 7` | `+1 / +2` |
| **Total** | **`27 / 41 / 60`** | **`61 / 0`** | **`23 / 0`** | **`0`** | **`10 / 1 / 49`** | **`18 / 1 / 41`** | **`26 / 1 / 33`** | **`+8 / +16`** |

### Observations and Remaining Residuals

1. **Coverage-aware residual closed:** Adding `coverage_penalty=0.35` to `AD-02` `select_sources` eliminated all unused source items (`unused_ids` dropped from `33` in `A778` and `19` in `A794` to `0` across all `5` target drafts; `60/60` unique source items surfaced to the generator) and lifted `D-192` P3 confirmed addressed source facts from `18/60` (`A794`) to `26/60` (`+8` vs `A794`, `+16` vs `A778`), with non-negative or positive gains on every target document and zero regressions on `AD-04` (`61/61` linked, `0` flagged), `AD-05` (`23/23` matched, `0` unmatched), or `AD-08` (`0` open issues).
2. **Remaining unaddressed facts (`33/60`):** Even with `60/60` source items presented across `30` moves (`k=5` items per move), each move generates only `2–3` concise prose sentences (`61` total sentences across `5` drafts), so the generator naturally synthesizes a subset of the `5` supplied items per move. Further gains would come from per-move budget tuning or multi-section plans rather than source selection alone.
3. **Provisional OOD basis (`expert_count = 0`, `$0.00` USD):** Still public OOD-01 with `llm_consensus` move labels; not a `G-02`/`G-05` gate verdict.
4. **Lease ID env propagation:** `gq run` does not export `GQ_LEASE_ID` into subprocesses, so `draft_pilot_summary.json` records `null` in `gq_leases`; actual lease IDs (`c450df3555`, `be055a820f`, reusing `61fbd11e53`) are documented above and in the round result JSON.
5. **Scale bound:** Tested on `40` public OOD-01 documents (`31` train / `5` target drafts, `60` source facts); `select_sources(..., coverage_penalty>0)` bounds per-move candidate memory to `O(len(requests)^2 * k)`, while full-corpus `100k`-passage end-to-end throughput remains an untested residual.

---

## 3-Arm ModernBERT Planned-Move Fidelity & Epistemic Mark Replay (R313/A863, 2026-12-27)

### Basis and Guardrails

- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, not a `G-02`/`G-05` verdict).**
- **Replay scope:** Zero LLM re-generation; replayed all `3` saved `drafts.jsonl` arms (`A778` lexical, `A794` embedding, `A804` coverage; `15` drafts / `90` planned moves / `186` generated sentences) grouped by `section_id` (`I2`) through `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1/`, `bf16` SDPA, `model_version = hf:strict_5pct:d191=1:308dd93d6b7733ea`, `D-191` `states_own_conclusion >= 0.50` floor active).
- **Invariants:** `I2` (`level="sentence"`, full-section context `live=False`), `I5` (`all_drafts_status_draft = true`, `all_blocks_machine_provenance = true`), `I6` (`stage2_wired_in_ui = false`), `I8`/`D-197` (counts-only, zero aggregate quality scores, zero directive terms, zero raw prose), `I9` (zero top-level `torch`/`transformers`/`numpy` imports in `service/live_draft_pilot.py`, `HF_HUB_OFFLINE=1`, `local_files_only=True`).

### Compute Lease and Artifact (`output/ad03-draft-pilot-r313-modernbert/`)

- **Resource / Claim:** `gpu.3090:1` + `cpu:4` (`CUDA_VISIBLE_DEVICES=0`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `/opt/venv/bin/python3`)
- **`gq` Lease ID:** `b15dbeded9` (exit `0`; model load `2.7063 s`, total scoring `1.2173 s` across `3` arms: lexical `0.3769 s`, embedding `0.4266 s`, coverage `0.4097 s`; peak VRAM `814.31 MB`)
- **Output artifact (gitignored, atomic `0o600`, counts-only, zero raw prose):** `/work/embed-write/output/ad03-draft-pilot-r313-modernbert/move_fidelity_summary.json`
  - SHA-256: `fc0223f89aa4ea5876dec166b5678b6f72d8e9af87e8a54fa3c2659612be6b3b`

### 3-Arm Aggregate Planned-Move Fidelity & `D-194` Epistemic Marks

| Metric | `A778` Lexical (`pen=0.0`) | `A794` Embedding (`pen=0.0`) | `A804` Coverage (`pen=0.35`) | Delta (`A804 - A794` / `A804 - A778`) |
|---|---:|---:|---:|---:|
| Drafts / planned moves / sentences | `5 / 30 / 63` | `5 / 30 / 62` | `5 / 30 / 61` | `0 / 0 / -1` (`-2` vs `A778`) |
| Unfiltered planned-move match (`matched / total`) | `32 / 63` (`50.79%`) | `33 / 62` (`53.23%`) | `26 / 61` (`42.62%`) | `-10.60 pp` / `-8.17 pp` |
| Mean planned-move probability | `0.4857` | `0.4453` | `0.4063` | `-0.0390` / `-0.0794` |
| `G-04` cautious (`tau = 0.7302`) coverage (`conf / total`) | `46 / 63` (`73.02%`) | `31 / 62` (`50.00%`) | `37 / 61` (`60.66%`) | `+10.66 pp` / `-12.36 pp` |
| `G-04` cautious accepted match (`conf_match / conf`) | `26 / 46` (`56.52%`) | `19 / 31` (`61.29%`) | `18 / 37` (`48.65%`) | `-12.64 pp` / `-7.87 pp` |
| Mark: `states_own_conclusion` (`tau >= 0.50`) | `12` (`19.05%`) | `11` (`17.74%`) | `17` (`27.87%`) | `+6` (`+10.13 pp`) / `+5` (`+8.82 pp`) |
| Mark: `causal_or_explanatory` | `9` (`14.29%`) | `5` (`8.06%`) | `11` (`18.03%`) | `+6` (`+9.97 pp`) / `+2` (`+3.75 pp`) |
| Mark: `cites_source` | `10` (`15.87%`) | `8` (`12.90%`) | `10` (`16.39%`) | `+2` (`+3.49 pp`) / `0` (`+0.52 pp`) |
| Mark: `evaluative` | `13` (`20.63%`) | `2` (`3.23%`) | `8` (`13.11%`) | `+6` (`+9.89 pp`) / `-5` (`-7.52 pp`) |
| Mark: `signposting_or_metadiscourse` | `6` (`9.52%`) | `4` (`6.45%`) | `4` (`6.56%`) | `0` (`+0.11 pp`) / `-2` (`-2.97 pp`) |
| Mark: `quantified` | `0` (`0.00%`) | `2` (`3.23%`) | `3` (`4.92%`) | `+1` (`+1.69 pp`) / `+3` (`+4.92 pp`) |
| Mark: `hedged` | `1` (`1.59%`) | `6` (`9.68%`) | `2` (`3.28%`) | `-4` (`-6.40 pp`) / `+1` (`+1.69 pp`) |
| Mark: `comparative_or_contrastive` | `4` (`6.35%`) | `1` (`1.61%`) | `1` (`1.64%`) | `0` (`+0.03 pp`) / `-3` (`-4.71 pp`) |

### Per-Move Breakdown Across Arms (Unfiltered Match / Cautious Accepted Match)

| Planned Move | `A778` Lexical (Unf / Cautious) | `A794` Embedding (Unf / Cautious) | `A804` Coverage (Unf / Cautious) | Top Non-Matching Predictions (`A804`) |
|---|---|---|---|---|
| `provide_background_or_context` | `15/22` (`68.2%`) / `14/20` (`70.0%`) | `14/21` (`66.7%`) / `7/8` (`87.5%`) | `13/21` (`61.9%`) / `9/10` (`90.0%`) | `describe_method_or_procedure` (`3`), `define_or_classify` (`2`) |
| `describe_method_or_procedure` | `10/21` (`47.6%`) / `7/13` (`53.8%`) | `12/21` (`57.1%`) / `8/13` (`61.5%`) | `9/20` (`45.0%`) / `6/14` (`42.9%`) | `define_or_classify` (`4`), `provide_background_or_context` (`3`) |
| `report_finding_or_observation` | `3/10` (`30.0%`) / `2/6` (`33.3%`) | `4/10` (`40.0%`) / `3/7` (`42.9%`) | `3/10` (`30.0%`) / `2/5` (`40.0%`) | `state_limitation_or_caveat` (`4`), `provide_background_or_context` (`2`) |
| `explain_mechanism_or_cause` | `4/10` (`40.0%`) / `3/7` (`42.9%`) | `3/10` (`30.0%`) / `1/3` (`33.3%`) | `1/10` (`10.0%`) / `1/8` (`12.5%`) | `state_limitation_or_caveat` (`4`), `provide_background_or_context` (`3`) |

### Observations and Residuals

1. **Source-coverage vs. planned-move fidelity trade-off:** `A794` (`embedding`, `pen=0.0`) achieved the highest unfiltered (`53.23%`) and `G-04` cautious (`61.29%`) planned-move fidelity. `A804` (`coverage_penalty=0.35`) achieved the highest `D-192` P3 addressed source coverage (`26/60`), but pushing previously unused source items into `explain_mechanism_or_cause` (`1/10`) and `report_finding_or_observation` (`3/10`) shifted predictions toward `state_limitation_or_caveat` (`4/10` each) and lowered overall planned-move match (`42.62%` unfiltered / `48.65%` cautious).
2. **Provisional OOD basis (`expert_count = 0`, `$0.00` USD):** Scores come from `hf-rhetorical-moves-v1` on `5` public OOD-01 target documents (`186` sentences across `3` arms); not a `G-02`/`G-05` gate verdict.
3. **Lease ID env propagation:** `gq run` does not export `GQ_LEASE_ID` into subprocesses, so `move_fidelity_summary.json` records `gq_lease_id: null`; actual lease ID `b15dbeded9` is recorded above and in the round result JSON.
4. **Scale bound:** Streams `drafts.jsonl` one draft at a time (`O(sentences_per_draft)` memory); tested on `15` drafts (`186` sentences); `100k`-sentence corpus throughput remains an untested residual.
