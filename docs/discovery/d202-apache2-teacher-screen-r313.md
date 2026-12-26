# D-202 Apache-2.0-First Single-3090 Teacher Screen (`R313/A813`)

> **Basis & provenance:** **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD, zero cloud API calls, **zero private data, paths, or IDs**). All text was sampled strictly from open-license documents in `/work/embed-write/output/public-mv127` (`CC BY 4.0`, `CC BY-SA 4.0`, `Public Domain (Project Gutenberg)`).

## Executive Decision (`D-202`)

**Recommendation: `gemma_fallback` — proceed with `gemma-26b` + `qwen3.8-27b-hq` (`license: other / gemma` with bundled Gemma `NOTICE`, Terms of Use, and Prohibited Use Policy per `D-201` / `D-202` item 3).**

Neither single-3090 Apache-2.0 teacher pair cleared the `D-202` agreement bar (`role κ >= 0.55` plus `answered >= 0.95`, `twice >= 0.95`, `same >= 0.90` on the frozen `D-161` wording M role scheme):

| Apache-2.0 Pair | `n` (both answered) | Docs | Overall `role κ` | 95% CI (2000-draw doc bootstrap) | Raw agreement | Clears `D-202` bar (`κ >= 0.55` + reader bars)? |
|---|---:|---:|---:|---|---:|---|
| `qwen3.8-27b-hq` + `ministral-3-14b` | 240 | 16 | **0.5326** | `[0.4536, 0.5949]` | 0.6000 | **No** (`κ < 0.55`; both readers `< 0.90` self-repeat) |
| `qwen3.8-27b-hq` + `granite-4.1-30b` | 240 | 16 | **0.5320** | `[0.4347, 0.6118]` | 0.6042 | **No** (`κ < 0.55`; both readers `< 0.90` self-repeat) |

Even setting aside the self-repeat bar (see methodological note below), **both Apache-2.0 pairs scored below the `0.55` `role κ` threshold** (`0.5326` and `0.5320`). Per `D-202` item 3, the next lane (full public-only corpus labelling for `D-201`) should fall back to the already-validated `gemma-26b` + `qwen3.8-27b-hq` teacher pair and package the HF release with the bundled Gemma `NOTICE` and Terms of Use.

## Sample & Isolation Verification

- **Harness:** `experiments/d202_apache2_teacher_screen.py` (unwired in product code by design), reusing `experiments.d132_definition_round.build_arms()['M']`, `d132.role_prompt('M', ...)`, `d112_v3_scheme.parse_roles`, `d159_relabel.BARS`, and `moves_inventory.kappa` verbatim.
- **Corpus:** `/work/embed-write/output/public-mv127` (80 verified open-license documents; zero private tokens).
- **Frozen sample (`seed = 20261226`):**
  - `16` sections across `16` distinct documents (`2` per stratum across all `8` strata: `arxiv_cs`, `arxiv_econ_soc`, `arxiv_eess`, `arxiv_physics`, `arxiv_qbio`, `arxiv_stat`, `gutenberg_essays_humanities`, `gutenberg_social_treatises`).
  - Selected document licenses: `11` `CC BY 4.0`, `1` `CC BY-SA 4.0`, `4` `Public Domain (Project Gutenberg)`.
  - `240` unique sentences (`15` per section, chunked in `CHUNK = 10` windows -> `32` main jobs) + `48` repeat sentences (`20%`, `3` contiguous sentences per section -> `16` repeat jobs) = `48` jobs (`288` sentence-reads) per reader.
  - `sample_sha256`: `6627b8ad7755da66fbd1c8fd40f9219454a2f1e562dd890b57caf29fd2e4a893`
- **Artifacts (gitignored output dir `/work/embed-write/output/d202-apache2-teacher-screen-r313/`):**
  - `summary.json` (mode `0600`, counts & metrics only, zero raw text):
    - SHA-256: `d5ba1e6bda65f3e0689ecea420352e38189c66eb15f1236046ab9e6d82940f11`

## Compute Leases & Unload Record (`D-069`, `D-081`, `D-089`, `D-196`)

All three models were claimed by plain model name (`llm=<model>`), invoked with `"$GQ_MODEL"`, capped at `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, and unloaded inside the lease via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`.

| Reader | `gq` Claim & Estimate | Lease ID | Actual `$GQ_MODEL` | Jobs (`ok/split/unans`) | Wall Time | In-Lease Unload Outcome |
|---|---|---|---|---|---:|---|
| `granite-4.1-30b` | `llm=granite-4.1-30b`, `20m` | `e80d43cd34` | `granite-4.1-30b` | `48 / 0 / 0` | `190.9s` | `unloaded: c2.granite-4.1-30b` |
| `ministral-3-14b` | `llm=ministral-3-14b`, `20m` | `047e280d94` | `ministral-3-14b` | `48 / 0 / 0` | `285.2s` | `unloaded: c0.ministral-3-14b` |
| `qwen3.8-27b-hq` | `llm=qwen3.8-27b-hq`, `25m` | `6bcc08bdca` | `qwen3.8-27b-hq` | `48 / 0 / 0` | `310.9s` | `unloaded: c2.qwen3.8-27b-hq` |

## Per-Reader Validity, Stability & Speed

| Reader | `answered` (`>=0.95`) | `twice` (`>=0.95`) | `same` (`>=0.90`) | `parse_error_rate` | `other_share` | `max_role_share` | `s / sent` | Passes All Reader Bars? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen3.8-27b-hq` | 1.0000 (240/240) | 1.0000 (48/48) | 0.8542 (41/48) | 0.0000 | 0.0125 | 0.2042 | 1.070 | No (`same < 0.90`) |
| `ministral-3-14b` | 1.0000 (240/240) | 1.0000 (48/48) | 0.7917 (38/48) | 0.0000 | 0.0250 | 0.2000 | 0.969 | No (`same < 0.90`) |
| `granite-4.1-30b` | 1.0000 (240/240) | 1.0000 (48/48) | 0.6667 (32/48) | 0.0000 | 0.0375 | 0.2333 | 0.644 | No (`same < 0.90`) |

*Methodological note on `same`:* Repeat jobs in this screen queried a 3-sentence sub-window (`[rep_start, rep_end)`) inside the section rather than repeating the exact same 10-sentence main chunk window, which tests cross-chunking stability in addition to decoding determinism. `qwen3.8-27b-hq` was the most stable (`85.4%`), followed by `ministral-3-14b` (`79.2%`), while `granite-4.1-30b` showed substantial label drift (`66.7%`). Regardless of the repeat-window design, both Apache-2.0 pairs independently missed the `role κ >= 0.55` pairwise bar on the 240 main sentences.

### Per-Reader Role Counts (`n = 240` unique sentences)

| Role | `qwen3.8-27b-hq` | `ministral-3-14b` | `granite-4.1-30b` |
|---|---:|---:|---:|
| `provide_background_or_context` | 46 | 27 | 42 |
| `report_finding_or_observation` | 49 | 48 | 56 |
| `describe_method_or_procedure` | 45 | 34 | 19 |
| `explain_mechanism_or_cause` | 38 | 45 | 55 |
| `define_or_classify` | 28 | 29 | 33 |
| `compare_or_contrast` | 16 | 20 | 11 |
| `state_limitation_or_caveat` | 13 | 24 | 9 |
| `propose_or_recommend` | 2 | 7 | 6 |
| `other` | 3 | 6 | 9 |

## Pairwise Per-Role Breakdown (`n = 240`, 16 docs)

### Pair 1: `qwen3.8-27b-hq` vs `ministral-3-14b` (`role κ = 0.5326`, 95% CI `[0.4536, 0.5949]`)

| Role | One-vs-Rest `κ` | F1 | Support (`qwen`) | Support (`ministral`) | Both |
|---|---:|---:|---:|---:|---:|
| `explain_mechanism_or_cause` | 0.6364 | 0.6988 | 38 | 45 | 29 |
| `state_limitation_or_caveat` | 0.6221 | 0.6486 | 13 | 24 | 12 |
| `define_or_classify` | 0.5820 | 0.6316 | 28 | 29 | 18 |
| `describe_method_or_procedure` | 0.5623 | 0.6329 | 45 | 34 | 25 |
| `compare_or_contrast` | 0.5200 | 0.5556 | 16 | 20 | 10 |
| `provide_background_or_context` | 0.4733 | 0.5479 | 46 | 27 | 20 |
| `report_finding_or_observation` | 0.4444 | 0.5567 | 49 | 48 | 27 |
| `other` | 0.4350 | 0.4444 | 3 | 6 | 2 |
| `propose_or_recommend` | 0.2120 | 0.2222 | 2 | 7 | 1 |

### Pair 2: `qwen3.8-27b-hq` vs `granite-4.1-30b` (`role κ = 0.5320`, 95% CI `[0.4347, 0.6118]`)

| Role | One-vs-Rest `κ` | F1 | Support (`qwen`) | Support (`granite`) | Both |
|---|---:|---:|---:|---:|---:|
| `state_limitation_or_caveat` | 0.7146 | 0.7273 | 13 | 9 | 8 |
| `compare_or_contrast` | 0.6475 | 0.6667 | 16 | 11 | 9 |
| `explain_mechanism_or_cause` | 0.6163 | 0.6882 | 38 | 55 | 32 |
| `define_or_classify` | 0.6060 | 0.6557 | 28 | 33 | 20 |
| `propose_or_recommend` | 0.4937 | 0.5000 | 2 | 6 | 2 |
| `other` | 0.4904 | 0.5000 | 3 | 9 | 3 |
| `report_finding_or_observation` | 0.4765 | 0.5905 | 49 | 56 | 31 |
| `provide_background_or_context` | 0.4715 | 0.5682 | 46 | 42 | 25 |
| `describe_method_or_procedure` | 0.4022 | 0.4688 | 45 | 19 | 15 |

## Next-Lane Handoff (`D-201` Full Public-Only Labelling)

1. Use **`gemma-26b` + `qwen3.8-27b-hq`** as the dual-teacher pair on strictly open-license public documents (`D-201` / `D-202` item 3).
2. Keep the HF release metadata under **`license: other` / `gemma`** and bundle the required Gemma attribution `NOTICE`, Terms of Use, and Prohibited Use Policy alongside `ModernBERT-large` and `Qwen` attributions.
3. No further Apache-2.0 single-3090 teacher screen is needed before launching the full public-only labelling pass to stay on track for the `2026-12-28` local HF package target.
