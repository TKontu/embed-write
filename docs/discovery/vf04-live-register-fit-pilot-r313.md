# VF-04 / VF-07 / VF-09 Live Public-OOD Register-Fit & Critic-Rerank Pilot (R313/A786)

- **Round / Assignment:** `R313` / `A786`
- **Items:** `VF-04`, `VF-07`, `VF-09`, `RG-01`, `GE-04`
- **Basis & Provenance:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-06` verdict)**. Zero private corpus documents, private annotations, `test_half`, or edit logs were touched.
- **Module / Tests:** `service/live_register_fit_pilot.py`, `tests/test_live_register_fit_pilot.py`
- **Summary artifact (gitignored, `0o600`, counts-only):** `/work/embed-write/output/vf04-register-fit-pilot-r313/summary.json`
  - **SHA-256:** `ec1b8b52cc217c218b6c1d64abd7e81e9173d2edc18f7c0f144f3185cedd31c6` (`3846` bytes)

## Execution, Leases & Unload (`D-069`, `D-089`, `D-196`)

| Step | Claim | Lease ID | Model / Card | Wall / Run Time | Peak VRAM | Unload / Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| Step A (`generate`) | `llm=gemma-26b-gguf` | `5647246f5f` | `$GQ_MODEL=gemma-26b-gguf` via `http://192.168.0.94:9292/v1` | `25.2141 s` (`29 s` total) | N/A (llama-swap) | `unloaded: c0.gemma-26b-gguf` inside same lease; `20/20` ok pairs (`40` rewrites) |
| Step B (`score`) | `gpu.3090:1` | `8345bab875` | `BAAI/bge-m3` (`bf16`, `local_files_only=True`) on NVIDIA GeForce RTX 3090 | `76.4100 s` (`load 13.0805 s`, `infer 0.7662 s`, `profile fit 42.6514 s`) | `2325.11 MB` | Released on exit (`0` errors) |

## Population & Split

- **Input:** Read-only public open-license OOD-01 artifacts under `/work/embed-write/output/distill-r313/` (`documents.jsonl`, `labels.jsonl`, `vectors.jsonl`) joined with public open-license `/work/embed-write/output/moves/mv136-r313/public.jsonl`.
- **Train profile (`RG-01`):** `31` public OOD-01 train documents, `5,694` sentence vectors (`dim = 1024`), `9` moves, `level = "sentence"`, `min_support = 5`, single streaming pass.
- **Held-out pilot set:** `20` deterministically sampled sentences (`seed = 0`, balanced round-robin across all `9` held-out public OOD-01 documents; `zero_doc_leakage = true`).
- **Controlled rewrites:** `40` total rewrites (`20` `formal_technical` register-matched + `20` `casual_colloquial` off-register; `0` errors).

## Observed Metrics (LLM-built / Public-OOD Provisional)

| Metric | Value | Notes |
| --- | --- | --- |
| Evaluated pairs | `20` (`0` unknown moves skipped) | `expert_count = 0`, `$0.00` USD |
| Original cosine distance to `(genre, move)` centroid | mean `0.366675`, median `0.364580` (`std = 0.060414`, range `[0.277694, 0.510752]`) | `BAAI/bge-m3` (`bf16`) |
| `formal_technical` cosine distance | mean `0.368921`, median `0.371555` (`std = 0.054038`, range `[0.289994, 0.483731]`) | Improvement vs original: mean `-0.002245`, median `+0.000482` |
| `casual_colloquial` cosine distance | mean `0.375068`, median `0.367623` (`std = 0.061520`, range `[0.270604, 0.479707]`) | Improvement vs original: mean `-0.008393`, median `-0.002786` |
| Paired formal win-rate (`formal_distance < casual_distance`) | `11 / 20` (`55.0%`) | Slight edge for formal over casual |
| Formal vs casual AUROC (lower distance = closer) | `0.530000` | Weak separation on raw semantic embeddings |
| `VF-09` `rerank_filtered` formal-ranked-first rate | `11 / 20` (`55.0%`) | Input order `[casual, formal]`; exact 1:1 agreement with `VF-04` distance comparison; `ordering_kind = "default"` |

## Invariant Verification (`I2`, `I4`, `I5`, `I6`, `I8`, `I9`, `D-197`)

- **I2 (same-level enforcement):** Verified (`i2_cross_level_error_verified = true`); querying `compare_register_fit` with `level="block"` against the `"sentence"` profile raises `CrossLevelError`.
- **I5 (expert decides / reporting only):** Verified (`i5_reporting_only_ordering_default = true`); all `20` `VF-09` proposals emit `ordering_kind = "default"` and report separate axis values without verdicts.
- **I6 (gate `G-06` default-OFF):** Verified (`i6_g06_default_off_verified = true`); `40` `register_fit_axis_entry(..., require_gate=True)` calls and `20` `build_full_panel(..., require_gate=True)` calls all returned `status = "not_available"` with `0` active register-fit entries (`g06_gate_passed = false`).
- **I8 & D-197 (no aggregate metric):** Verified (`i8_no_aggregate_metric = true`); `summary.json` passes `BANNED_WORDS` key checks and `service/live_register_fit_pilot.py` passes `scripts/lint_no_aggregate.py` and `scripts/lint_levels.py`.
- **I9 (offline / local-only, zero private data):** Verified (`offline = true`, `private_corpus_touched = false`, `test_half_touched = false`, `cost_usd = 0.0`); local/RFC1918 gateway guard disables proxies and redirects; `BAAI/bge-m3` runs with `local_files_only=True`.

## Finding & Implications for `G-06`

End-to-end wiring across `RG-01` -> `VF-04` -> `VF-07` -> `VF-09` is verified live on GPU (`0` errors, exact `11/20` parity between `VF-04` paired distance comparison and `VF-09` deterministic lexicographic rerank even when casual is placed at index `0`).

Empirically, however, raw `BAAI/bge-m3` sentence-centroid cosine distance only weakly separates formal technical rewrites from casual colloquial rewrites of the same sentence (`AUROC = 0.53`, paired win-rate `55%`, mean distance `0.3689` vs `0.3751`). Because `BAAI/bge-m3` is trained primarily for semantic content retrieval, meaning-preserving rewrites remain tightly clustered near their original content vector regardless of register shift. This reinforces keeping `G-06` default-OFF (`I6`) and evaluating dedicated style/register representations (e.g., `RG-03` register classifiers and `RG-04` surface features) before any `G-06` gate decision.

## Residuals & Limits

1. **Provisional LLM-built pilot only:** `expert_count = 0`; move labels in `distill-r313` are `llm_consensus` and rewrites are generated by `gemma-26b-gguf` on `20` public OOD-01 sentences. Not a `G-06` gate verdict.
2. **Sample size:** `N = 20` paired sentences (`40` rewrites) is sufficient for end-to-end pipeline verification and directional signal check, not statistical precision.
3. **Unwired in live UI by design:** `service/live_register_fit_pilot.py` is a standalone offline pilot CLI; live proposal UI wiring awaits `UX-01`/`UX-02` and a passing `G-06` gate.
4. **Scale bound:** `RG-01` profile fitting streamed `5,694` vectors in `42.65 s` (`O(moves * dim + moves * train_docs)` memory); 100k-sentence streaming throughput remains untested.
