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

---

# ModernBERT & `RG-04` Style Register-Fit Ablation (`R313/A859`)

- **Round / Assignment:** `R313` / `A859`
- **Items:** `VF-04`, `VF-07`, `VF-09`, `RG-01`, `RG-04`, `G-06`, `D-206`, `D-191`, `D-197`, `I2`, `I4`, `I5`, `I6`, `I8`, `I9`, `D-069`, `D-081`
- **Basis & Provenance:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, `G-06` default-OFF `I6`, not a `G-06` gate verdict)**. Reused the read-only `20` held-out pairs (`40` controlled rewrites) from `R313/A786` (`/work/embed-write/output/vf04-register-fit-pilot-r313/rewrites.jsonl`) and the `31` public OOD-01 train documents (`5,694` sentences) from `distill-r313` + `public.jsonl` with zero LLM re-generation and zero private corpus / `test_half` access.
- **Artifacts (gitignored, atomic `0o600`, zero prose):**
  - `/work/embed-write/output/vf04-register-fit-pilot-r313/modernbert/ablation_features.json`
    - **SHA-256:** `1e905d923cd2c538a5f2caea6c87366465a8b92a675ea131e191d6d8f195250b` (`3,189,221` bytes, `0o600`)
  - `/work/embed-write/output/vf04-register-fit-pilot-r313/modernbert/ablation_summary.json`
    - **SHA-256:** `45a309ac0e3a79344bb043328f4c2d87951db1fa9161ab1d8e029be0b1ce5405` (`24,963` bytes, `0o600`)

## Execution, Leases & Thread Caps (`D-069`, `D-081`)

| Step | Claim | Lease ID | Thread Caps (`D-081`) | Model / Hardware | Timing | Peak VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| Step A (`extract-modernbert`) | `gpu.3090:1`, `cpu:4` | `7f9b861692` | `OPENBLAS=4`, `OMP=4`, `MKL=4` | `ModernBertFastPathScorer` (`hf:strict_5pct:d191=1:308dd93d6b7733ea`, `bf16` SDPA) + `BAAI/bge-m3` (`bf16`, `local_files_only=True`) on NVIDIA GeForce RTX 3090 | Total `130.9415 s` (ModernBERT load `7.5259 s`, infer `116.4734 s` across `5,754` sentences; BGE-M3 load `2.6272 s`, infer `0.1116 s` across `60` held-out sentences) | `2325.11 MB` overall (`815.31 MB` ModernBERT, `2325.11 MB` BGE-M3) |
| Step B (`ablate-register-features`) | `cpu:4` | `2ec6ac70d8` | `OPENBLAS=4`, `OMP=4`, `MKL=4` | Pure stdlib Python (`RG-01` -> `VF-04` -> `VF-07` -> `VF-09`, `StyleFeatureScaler` train-only, `zero_doc_leakage=true`) | `66.0602 s` across all `10` arms (`9` moves, `5,694` train sentences, `20` held-out pairs) | N/A (CPU) |

## Ablation Comparison Across Feature Arms (`RG-01` -> `VF-04` -> `VF-07` -> `VF-09`)

All arms fit `RG-01` (`build_genre_profile`, `level="sentence"`, `min_support=5`) strictly on the `31` public OOD-01 train documents (`5,694` sentences; `zero_doc_leakage = true`) with train-only `StyleFeatureScaler` z-scoring, and evaluate on the `20` held-out pairs (`40` rewrites; `VF-09` input order `[casual_colloquial, formal_technical]`, `ordering_kind = "default"`). Exact tie-aware Mann-Whitney AUROC treats lower cosine distance as closer to the genre move centroid.

| Arm | Dim | Paired Formal Win-Rate (`formal < casual`) | Formal vs Casual AUROC | `VF-09` Formal-First Rate | Orig Dist Mean / Median | Formal Dist Mean / Median | Casual Dist Mean / Median | Fit Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_m3_only` (`A786` baseline) | `1024` | `11/20` (`55.0%`) | `0.530000` | `11/20` (`55.0%`) | `0.366675` / `0.364580` | `0.368921` / `0.371555` | `0.375068` / `0.367622` | `8.8767 s` |
| `style_features_only` (`RG-04` + L2) | `10` | `11/20` (`55.0%`) | `0.582500` | `11/20` (`55.0%`) | `0.840214` / `0.837561` | `0.881129` / `0.845741` | `0.972569` / `1.020140` | `0.1146 s` |
| `modernbert_epistemic_only` (`17`-dim + L2) | `17` | `11/20` (`55.0%`) | `0.585000` | `11/20` (`55.0%`) | `0.489636` / `0.482312` | `0.634332` / `0.830436` | `0.733009` / `0.917153` | `0.1604 s` |
| `style_plus_modernbert_epistemic` (`27`-dim + L2) | `27` | `13/20` (`65.0%`) | `0.577500` | `13/20` (`65.0%`) | `0.576440` / `0.566912` | `0.695610` / `0.846631` | `0.834370` / `0.963423` | `0.2159 s` |
| `bge_m3_plus_style_block_l2` (`alpha=0.10`) | `1034` | `14/20` (`70.0%`) | `0.552500` | `14/20` (`70.0%`) | `0.396118` / `0.400263` | `0.399782` / `0.401944` | `0.408980` / `0.399976` | `9.1149 s` |
| `bge_m3_plus_style_block_l2` (`alpha=0.25`) | `1034` | **`15/20` (`75.0%`)** | `0.582500` | **`15/20` (`75.0%`)** | `0.443254` / `0.447722` | `0.449337` / `0.434889` | `0.463765` / `0.449239` | `9.5007 s` |
| `bge_m3_plus_style_block_l2` (`alpha=0.50`) | `1034` | `12/20` (`60.0%`) | `0.575000` | `12/20` (`60.0%`) | `0.532600` / `0.525277` | `0.543897` / `0.538180` | `0.569773` / `0.575848` | `9.3791 s` |
| `bge_m3_plus_style_and_modernbert_block_l2` (`alpha=0.10`) | `1051` | `13/20` (`65.0%`) | `0.572500` | `13/20` (`65.0%`) | `0.379669` / `0.383442` | `0.390917` / `0.386868` | `0.407987` / `0.405942` | `9.0375 s` |
| `bge_m3_plus_style_and_modernbert_block_l2` (`alpha=0.25`) | `1051` | `14/20` (`70.0%`) | `0.610000` | `14/20` (`70.0%`) | `0.400737` / `0.426334` | `0.426159` / `0.445256` | `0.459990` / `0.470808` | `9.0469 s` |
| `bge_m3_plus_style_and_modernbert_block_l2` (`alpha=0.50`) | `1051` | `13/20` (`65.0%`) | **`0.620000`** | `13/20` (`65.0%`) | `0.441566` / `0.491340` | `0.492837` / `0.560532` | `0.555901` / `0.599270` | `9.3319 s` |

## Invariant Verification & Findings (`R313/A859`)

- **Invariants (`I2`, `I4`, `I5`, `I6`, `I8`, `D-197`, `I9`):** All `10` arms verified `CrossLevelError` (`i2_cross_level_error_verified = true`), preserved signal contracts (`i4_signal_contracts_preserved = true`), emitted `ordering_kind = "default"` (`i5_reporting_only_ordering_default = true`), kept `G-06` default-OFF (`400/400` gated `register_fit_axis_entry` checks and `200/200` gated `build_full_panel` checks returned `status = "not_available"`, `0` active fit entries, `g06_gate_passed = false`), emitted zero `BANNED_WORDS` / aggregate metrics (`i8_d197_no_aggregate_metric = true`), and ran strictly offline with zero top-level `torch`/`transformers`/`numpy` imports (`i9_local_only = true`, `offline = true`, `private_corpus_touched = false`, `test_half_touched = false`, `expert_count = 0`, `$0.00` USD).
- **Exact `A786` reproduction & `VF-04`/`VF-09` parity:** `bge_m3_only` reproduced `A786` (`11/20 = 55.0%` paired win-rate, `AUROC = 0.530000`, `VF-09 = 55.0%`), and every arm achieved exact 1:1 agreement between `VF-04` paired formal distance comparison and `VF-09` `rerank_filtered` formal-ranked-first count.
- **Empirical takeaway for `G-06`:** `block_l2` fusion with `RG-04` surface style features and `ModernBertFastPathScorer` epistemic probabilities measurably improves unsupervised `RG-01` `(genre, move)` centroid register-fit over raw `BAAI/bge-m3`: paired formal win-rate and `VF-09` formal-ranked-first rate increase from `55.0%` (`11/20`) to **`75.0%` (`15/20`)** at `bge_m3_plus_style_block_l2` (`alpha = 0.25`), and formal-vs-casual AUROC increases from `0.5300` to **`0.6200`** at `bge_m3_plus_style_and_modernbert_block_l2` (`alpha = 0.50`). However, unsupervised move-centroid cosine distance on globally z-scored features remains substantially weaker than the supervised `RG-03` binary classifier (`AUROC = 1.0000` on `formal_vs_casual` in `R313/A856`). Gate `G-06` therefore remains default-OFF (`I6`); this provisional public-OOD ablation is not a `G-06` gate verdict.
