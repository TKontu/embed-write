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
