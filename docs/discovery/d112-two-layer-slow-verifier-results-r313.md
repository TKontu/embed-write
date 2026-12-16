# MV-94 · D-112 Two-Layer Slow-Layer Local LLM Verifier Discovery (`G-05` Misplaced-Move & `G-07.3` Unsupported-Claim): Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-012, D-023, D-034, D-039, D-069, D-081, D-089, D-091, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** two-layer slow-layer local LLM verifier discovery (Diagnosing Round 182, D-012, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-two-layer-slow-verifier-r313.md`, `PR #1564`, merge `2b170aa55af40306c780b17bf84ac2fde7e5ca59`) over D-023-audited **`5×` `MV-84`** (`6,037` zero-overlap eval sentences / `24` non-MV-33 discovery documents / `327` unique sections / `5` verbatim folds; `PR #1549`) plus stored document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` or `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All verification ran 100% locally (`$0.00` USD cloud spend) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, or freeze files.

- **Row & lane:** MV-94 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A490` (2026-12-16).
- **Base commit:** `2b170aa55af40306c780b17bf84ac2fde7e5ca59` (Step 1 D-034 freeze merged via `PR #1564`).
- **Frozen module & preregistration (unmodified):** `experiments/d112_two_layer_slow_verifier.py` (`sha256: 0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`), `experiments/preregistration/d112_two_layer_slow_verifier.json` (`sha256: 4a8f3b50889292f871ea7be1b248637bc3ca5622c8d3eeb81648e29db836f4f9`), `/work/embed-write/output/moves/mv94-r313/freeze.json` (`sha256: 7e2147df42fcb8ffa5006969a6decdc47b8d79a364dd542bce95c544eba22533`).
- **Model & spend:** `llm=gemma-26b` via `$GQ_MODEL` (`gemma-26b`, routed by `gq` to `c2.gemma-26b` on GPU 0), `temperature = 0.0`, `max_tokens = 256`, `1,946` requests (`3` synthetic smoke + `1,421` Part A + `522` Part B), **`$0.00` USD** cloud spend.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `part_a_perturb = 91001`, `part_a_insert = 93001`, `part_b_ablation = 94001`, `part_a_boot = 94100`, `part_b_boot = 94200`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `two_layer_placement_verdict` | **`slow_layer_fails_to_rescue_placement`** | Neither `slow_gemma_score` (`precision_at_r50 = 0.3388`, `unperturbed_ff_per_doc_at_r50 = 10.17`) nor `two_layer_oof` (`precision_at_r50 = 0.3351`, `unperturbed_ff_per_doc_at_r50 = 10.17`) clears the `G-05` bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`). On the secondary improvement bar, `two_layer_oof` beats `fast_bge_centred_loo` on `delta_pr_auc = +0.1067` (`[+0.0619, +0.1627]`, `ci_lo > 0.0`) but lands exactly on the boundary for `delta_recall_at_1ff = +0.0407` (`[0.0000, +0.0880]`, `ci_lo = 0.0`, not strictly `> 0.0`). |
| `ablation_sensitivity_verdict` | **`ablation_signal_weak_or_null`** | `delta_flag_rate = +0.1757` (`[+0.0833, +0.2697]`, `ci_lo > 0.0`, `0` reverse flips), but `ablation_roc_auc = 0.5870` (`[0.5457, 0.6329]`) misses both pre-registered ROC-AUC bars (`>= 0.65` and `ci_lo > 0.55`). |
| `two_layer_unsupported_volume_verdict` | **`slow_layer_unsupported_unrescued_or_insensitive`** | Although binary `unsupported == true` reduces Part B1 `C5_high_conf` volume from `15.58` (`MV-93`) to `7.17` `flags_per_doc` (`<= 10.0`) and `severity >= 4` to `5.38` `flags_per_doc`, both actionable verdicts require `ablation_signal_verified`, which did not pass. |

---

## Part A — `G-05` Two-Layer Misplaced-Move Verification

### 1. Fast-Layer Parity & Stage 1 Candidate Funnel

- **Fast-layer parity check (`fast_bge_centred_loo` vs pinned `mv91-r313/results.json` and `mv93-r313/results.json`):** `ok = true`, `16` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Denominator:** `5,208` items (`246` planted cross-paragraph misplacements + `4,962` unperturbed negative controls across `246` multi-paragraph sections / `24` docs / `5` verbatim folds).
- **Stage 1 funnel (`tau_r65`, `fallback_triggered = false`):**
  - `funnel_recall_target_used`: `0.65` (cap `<= 2,500` not exceeded; fallback to `tau_r60` not triggered).
  - `n_funnel_candidates`: `1,421` (`27.28%` of `5,208`), comprising `160` planted positives (`65.04%` funnel recall) and `1,261` unperturbed negatives (`25.41%` of negatives).
  - Strictly OOF fold thresholds (`tau_r65` on `fold != k`):
    - Fold 0: `0.112987` · Fold 1: `0.097709` · Fold 2: `0.101586` · Fold 3: `0.101291` · Fold 4: `0.111108`.

### 2. Primary Ranking & Operating-Point Metrics (24 Docs, 2,000 Cluster Bootstrap Draws)

| Metric | `fast_bge_centred_loo` | `slow_gemma_score` | `two_layer_oof` |
| --- | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0870, 0.1808]`) | `0.3388` (`[0.2538, 0.4066]`) | `0.3351` (`[0.2513, 0.4035]`) |
| `recall_at_r50` | `0.4837` (`[0.3568, 0.6099]`) | `0.5081` (`[0.3917, 0.6312]`) | `0.5000` (`[0.3935, 0.6239]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[17.8740, 42.7917]`) | `10.1667` (`[5.3333, 15.2094]`) | `10.1667` (`[5.3750, 15.3344]`) |
| `recall_at_1ff` | `0.0732` (`[0.0409, 0.1223]`) | `0.1098` (`[0.0555, 0.1800]`) | `0.1138` (`[0.0535, 0.1915]`) |
| `precision_at_1ff` | `0.4186` (`[0.2766, 0.5652]`) | `0.5094` (`[0.3333, 0.6163]`) | `0.4516` (`[0.2857, 0.5769]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5000, 1.6250]`) | `1.0833` (`[0.5833, 1.6250]`) | `1.4167` (`[0.5833, 2.3750]`) |
| `pr_auc` | `0.1691` (`[0.1205, 0.2203]`) | `0.2846` (`[0.2091, 0.3643]`) | `0.2759` (`[0.2016, 0.3623]`) |
| `roc_auc` | `0.7792` (`[0.7283, 0.8274]`) | `0.8088` (`[0.7538, 0.8603]`) | `0.8004` (`[0.7404, 0.8620]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `125` / `244` | `123` / `244` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `27` / `26` | `28` / `34` |

### 3. Paired Differences vs `fast_bge_centred_loo`

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `slow_gemma_score` − `fast_bge_centred_loo` | `+0.1154` (`[+0.0676, +0.1625]`) | `+0.0366` (`[+0.0045, +0.0752]`) |
| `two_layer_oof` − `fast_bge_centred_loo` | `+0.1067` (`[+0.0619, +0.1627]`) | `+0.0407` (`[0.0000, +0.0880]`) |

### 4. Binary `misplaced == true` Operating Point & Target-Paragraph Recovery

- **Binary `misplaced == true` operating point (across all `5,208` items):**
  - `total_flagged = 392` (`tp = 130`, `fp = 262`).
  - `precision = 0.3316` (`95% CI [0.2424, 0.3969]`).
  - `recall = 0.5285` (`95% CI [0.4076, 0.6465]`).
  - `unperturbed_ff_per_doc = 10.9167` (`95% CI [6.2073, 16.2521]`).
- **`target_paragraph_hit_rate` (exact `better_paragraph == true_home_paragraph`):**
  - On detected planted positives (`misplaced == true`): **`92 / 130 = 0.7077`** (`70.77%`).
  - On all funnel planted positives: **`92 / 160 = 0.5750`** (`57.50%`).

### 5. `two_layer_oof` Newton-IRLS L2 Logistic Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

All `5` folds converged cleanly (`converged = true`, `grad_norm <= 1.11e-13`), placing roughly equal standardized weight on the fast-layer feature and slow-layer score:

| Fold | `converged` | `grad_norm` | `intercept` | `w_fast` (`bge_centred_loo`) | `w_slow` (`slow_gemma_score_raw`) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `1.11e-13` | `-3.6355` | `+0.5692` | `+0.6296` |
| 1 | `true` | `6.42e-14` | `-3.5298` | `+0.4769` | `+0.5928` |
| 2 | `true` | `8.22e-14` | `-3.4694` | `+0.5544` | `+0.5681` |
| 3 | `true` | `7.68e-14` | `-3.5842` | `+0.5328` | `+0.5793` |
| 4 | `true` | `1.10e-13` | `-3.6883` | `+0.5832` | `+0.6068` |

**Interpretation (Part A):** Adding `gemma-26b` as a slow-layer verifier produces a real, substantial ranking improvement over `fast_bge_centred_loo` alone (`+0.115` PR-AUC, `2.4×` higher precision at ~50% recall, `3×` fewer false flags per document at ~50% recall, and `70.8%` exact home-paragraph recovery on detected misplacements). However, it remains far short of the `G-05` operational bar (`precision_at_r50 = 0.339` vs `>= 0.70`, `unperturbed_ff_per_doc_at_r50 = 10.17` vs `<= 1.0`, `recall_at_1ff = 0.110`), and under the frozen pre-registered verdict rule (`two_layer_oof` `delta_recall_at_1ff` `ci_lo = 0.0`) lands in `slow_layer_fails_to_rescue_placement`.

---

## Part B — D-091 / `G-07.3` Two-Layer Unsupported-Claim Verification & Controlled Evidence-Ablation Sensitivity Test

### 1. Sub-task B1: Unperturbed `MV-93` `C5_high_conf` Volume (`n_candidates = 374` Paragraphs / `24` Docs)

| Operating Point | `total_flags` / `374` | `per_unit_rate` | `flags_per_doc` Mean (95% CI) | Median | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unsupported == true` | `172` | `0.4599` | `7.1667` (`[2.7083, 12.5417]`) | `2.5` | `47.0` |
| `severity >= 4` | `129` | `0.3449` | `5.3750` (`[1.8750, 9.9583]`) | `1.0` | `46.0` |
| `severity == 5` | `2` | `0.0053` | `0.0833` (`[0.0000, 0.2083]`) | `0.0` | `1.0` |

**Part B1 `reason_code_counts` (sum = `374`):**
- `supported_in_paragraph`: `173` (`46.26%`)
- `empirical_claim_no_citation_or_data`: `114` (`30.48%`)
- `causal_claim_unsubstantiated`: `42` (`11.23%`)
- `supported_in_section`: `34` (`9.09%`)
- `generalization_overstated`: `8` (`2.14%`)
- `common_or_methodological_context`: `2` (`0.53%`)
- `other`: `1` (`0.27%`)

### 2. Sub-task B2: Controlled Evidence-Ablation Sensitivity (`n_pairs = 74` Grounded Paragraphs / `148` Items)

| Metric | Point Estimate | 95% Cluster Bootstrap CI (`24` docs, `2,000` draws) | Pre-Registered Bar |
| --- | ---: | ---: | --- |
| `intact_flag_rate` | `0.3108` | `[0.2000, 0.4324]` | — |
| `ablated_flag_rate` | `0.4865` | `[0.3636, 0.6191]` | — |
| `delta_flag_rate` (`ablated − intact`) | `+0.1757` | `[+0.0833, +0.2697]` | `ci_lo > 0.0` (pass) |
| `paired_flip_rate` (`intact=0 -> ablated=1`) | `0.1757` | `[0.0857, 0.2728]` | — |
| `reverse_flip_rate` (`intact=1 -> ablated=0`) | `0.0000` | `[0.0000, 0.0000]` | — |
| `ablation_roc_auc` | `0.5870` | `[0.5457, 0.6329]` | `>= 0.65` AND `ci_lo > 0.55` (fail) |

**Interpretation (Part B):** The slow-layer verifier is directionally monotonic under controlled evidence removal (`delta_flag_rate = +0.1757`, `0` reverse flips out of `74` pairs) and cuts `C5_high_conf` volume by `54%` (`15.58 -> 7.17` `flags_per_doc`, `5.38` at `severity >= 4`). However, its baseline false-flag rate on intact grounded paragraphs is `31.1%` and `51.4%` of ablated paragraphs remain unflagged, keeping overall separation weak (`ablation_roc_auc = 0.5870`, 95% CI `[0.5457, 0.6329]`), so both `ablation_sensitivity_verdict` (`ablation_signal_weak_or_null`) and `two_layer_unsupported_volume_verdict` (`slow_layer_unsupported_unrescued_or_insensitive`) fail their pre-registered bars.

---

## Execution, Smoke Test, Parse Diagnostics & Compute Leases (D-069, D-081, D-089)

### 1. Verification Diagnostics (`verify_summary.json`)

| Field | Value |
| --- | ---: |
| `model` (`$GQ_MODEL`) | `gemma-26b` (routed to `c2.gemma-26b` on GPU 0) |
| `lease_id` | `c99907dae4` |
| `smoke_ok` | `true` (`3/3` synthetic smoke items passed before any real prompt) |
| `requests_sent` | `1,946` (`3` smoke + `1,421` Part A + `522` Part B) |
| `items_ok` / `items_failed` | `1,943` / `0` |
| `items_skipped_resume` | `0` |
| `http_errors` | `0` |
| `schema_fallbacks` | `0` |
| `parse_repairs` | `0` |
| `cloud_spend_usd` | `$0.00` |

### 2. Compute Leases & D-089 Unload Outcome

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise `verify-freeze` | `5c9afba251` | `cpu:2` | 2 | Exit `0`, `ok = true`, strictly `['freeze.json']` |
| `build-funnel` | `0b7bd8ff56` | `cpu:2` | 2 | Exit `0`, `part_a_funnel = 1,421`, `part_a_fallback = false`, `part_b_b1 = 374`, `part_b_ablation_pairs = 74` |
| `verify` | `c99907dae4` | `llm=gemma-26b` (`-> c2.gemma-26b`, GPU 0) | 2 | Initial `-e 90m`, revised honestly via `gq revise c99907dae4 --remaining 15m` after observing ~165 items/min; finished in `19m12s`, exit `0`, `1,943/1,943` items OK |
| D-089 conditional unload | `919598b9d9` | `llm=gemma-26b` | — | Resolved `MODEL_ID=gemma-26b` from `verify_summary.json['model']`. By grant time `gq` reported `gemma-26b is not loaded`; `curl` to `$LLAMASWAP_URL/api/models/unload/gemma-26b` returned HTTP 404 (model already unloaded / alias vs card id). Immediate `gq status` confirmed GPU 0 at `0.0/24 GB` VRAM and neither `gemma-26b` nor `c2.gemma-26b` loaded in `llama-swap`. |
| `evaluate` | `3833127b00` | `cpu:2` | 2 | Exit `0`, `ok = true`, `parity_check.max_abs_diff = 0.0` (`16` fields), 3 verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
- `experiments/preregistration/d112_two_layer_slow_verifier.json`: `4a8f3b50889292f871ea7be1b248637bc3ca5622c8d3eeb81648e29db836f4f9`
- `/work/embed-write/output/moves/mv94-r313/freeze.json`: `7e2147df42fcb8ffa5006969a6decdc47b8d79a364dd542bce95c544eba22533`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv94-r313/`, gitignored)

- `funnel_manifest.json`: `94953bc0336696171cd32b240e5ac043a473278147b631063b4ed23d5af413a9`
- `part_a_journal.jsonl`: `f454cce26e0e5457687e1654c84a449186c7522ece038f9047987cadd14eb205`
- `part_b_journal.jsonl`: `b0a951b3506d6fade08559c126912d452733082a6610a724862df99e7b2a9fad`
- `verify_summary.json`: `d2d4e16c53c561f41035cb4e1df50aa8959001f7702b3a2fad01a433871ddcf5`
- `results.json`: `065673e9f44a640e3c2185a37ac01aaf6119bede39d1c015c16f878abf2d185c`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_two_layer_slow_verifier.py` remains CLI-only and unwired in product code until `G-05` / `G-07` pass.
- **No frozen files modified:** Zero edits to `experiments/d112_two_layer_slow_verifier.py`, `experiments/preregistration/d112_two_layer_slow_verifier.json`, `docs/discovery/d112-two-layer-slow-verifier-r313.md`, `tests/`, `docs/todo*.md`, or `docs/decisions.md`.
- **Single-model local verifier scope:** Results characterize `gemma-26b` (`c2.gemma-26b`, `temperature = 0.0`) under the frozen single-pass blinded prompts; stronger reasoning/larger models or multi-pass verification were out of scope for MV-94.
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; NOT a `G-05` or `G-07` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
