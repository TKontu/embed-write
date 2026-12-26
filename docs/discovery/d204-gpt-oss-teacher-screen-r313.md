# D-204 Dual-GPU Apache-2.0 Teacher Screen (`gpt-oss-120b`) — `R313/A818`

> **Basis & provenance:** **LLM-built / public-only provisional** (`expert_count = 0`, `$0.00` USD, zero cloud API calls, **zero private data, paths, or IDs**). All inputs were drawn strictly from `A814`'s frozen open-license public set `/work/embed-write/output/d201-public-labels-r313/` (`CC BY 4.0`, `CC BY-SA 4.0`, `Public Domain (Project Gutenberg)`, `ood_eval_doc_overlap = 0`, `private_data_used = false`).

## Executive Decision (`D-204`)

**Recommendation: `gemma_fallback` — immediately train, calibrate, evaluate, and package `ModernBERT-large` from `A814`'s already-completed `gemma-26b` + `qwen3.8-27b-hq` labels (`license: other / gemma` with bundled Gemma `NOTICE`, Terms of Use, and Prohibited Use Policy per `D-201` / `D-204` item 4).**

`gpt-oss-120b` failed to serve on local `llama-swap` (`http://192.168.0.94:9292`) across **4 consecutive dual-RTX-3090 `gq` leases** (`0/56` jobs completed, timing out even on a 3-word / 16-token warmup probe at `750.1s` and returning `HTTP 500` on follow-up attempts after a `600s` timeout). Consequently, `gpt-oss-120b` fails all three `D-204` gates (`validity_and_stability = false`, `agreement = false`, `schedule = false`).

By contrast, on the exact same frozen 56-job public screen slice (`320` unique role sentences across `16` documents + `80` exact-chunk repeat sentences + `160` mark sentence decisions), `A814`'s completed **`gemma-26b` + `qwen3.8-27b-hq`** baseline achieved **`role κ = 0.6518`** (95% CI `[0.5743, 0.7259]`, raw agreement `70.94%`), with **both readers passing every validity, self-repeat, and mark-parse bar** (`>= 0.95` answered, `>= 0.95` twice, `>= 0.90` same, `>= 0.95` mark parse) and `88.68%` raw agreement across all 8 marks.

## Sample & Isolation Verification

- **Harness:** `experiments/d204_gpt_oss_teacher_screen.py` (unwired in product code by design), reusing `experiments.d132_definition_round.build_arms()['M']`, `d132.role_prompt('M', ...)`, `d112_v3_scheme.parse_roles`, `d112_v3_scheme.build_mark_prompt`, `d112_v3_scheme.parse_marks`, `d159_relabel.BARS`, and `moves_inventory.kappa` verbatim.
- **Input:** `/work/embed-write/output/d201-public-labels-r313/sample.json` (`6,138` jobs, `8` `repeat_chunks`, `ood_eval_doc_overlap = 0`, `private_data_used = false`), `run/gemma26b.jsonl` (`6,138/6,138` jobs), and `run/qwen27b.jsonl` (`6,138/6,138` jobs).
- **Frozen screen slice (`seed = 20261226`):**
  - `16` documents (`2` per stratum across all `8` strata: `arxiv_cs`, `arxiv_econ_soc`, `arxiv_eess`, `arxiv_physics`, `arxiv_qbio`, `arxiv_stat`, `gutenberg_essays_humanities`, `gutenberg_social_treatises`), including all `8` `repeat_chunks` documents plus `1` additional document per stratum.
  - Selected licenses: `12` `CC BY 4.0`, `4` `Public Domain (Project Gutenberg)`.
  - `56` total jobs sharing exact `job_key`s with `A814`:
    - `32` main `role` jobs (`2` chunks/doc, `320` unique sentences; includes all `8` main chunks matching `repeat_chunks`).
    - `8` repeat `role` jobs (`80` sentences, exact 10-sentence main chunks for pure decoding stability).
    - `16` main `mark:*` jobs (`2` chunks — `1` arXiv (`arxiv_cs`) + `1` Gutenberg (`gutenberg_social_treatises`) — across all `8` trained marks = `160` mark sentence decisions).
  - `screen_sample.json` SHA-256 (mode `0600`): `c71d78bde188ffe6288a780c7c65dda77136335f37042ff137aaee02fe89256a`
  - `summary.json` SHA-256 (mode `0600`, counts & metrics only, zero raw prose): `b792ee602c2ff129ef971de989258e388bf7acb4d2f99ce5d66b6aab90e88504`

## Compute Leases & Operational Failure Evidence (`D-069`, `D-081`, `D-089`, `D-196`)

All `gpt-oss-120b` attempts used the plain `D-196` claim `llm=gpt-oss-120b`, invoked `"$GQ_MODEL"`, capped math threads at `2`, and ran `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1` inside the lease.

| Lease ID | Claim & Estimate | `$GQ_MODEL` | Purpose / Probe | Observed Outcome | Lease Wall | In-Lease Unload Outcome |
|---|---|---|---|---|---:|---|
| `a6026766cb` | `llm=gpt-oss-120b`, `45m` | `gpt-oss-120b` | 56-job screen (`timeout=300s`, 3 attempts) | `0/56` jobs; no reply after `3 × 300s` | `16m` | `already unloaded: gpt-oss-120b` |
| `96b2450b66` | `llm=gpt-oss-120b`, `45m` | `gpt-oss-120b` | 56-job screen (`timeout=600s`, 3 attempts) | `0/56` jobs; attempt 1 `timeout` (`600s`), attempts 2–3 `HTTP 500` | `16m` | `already unloaded: gpt-oss-120b` |
| `e48ef8d9a5` | `llm=gpt-oss-120b`, `5m` | `gpt-oss-120b` | Minimal 16-token warmup probe (`timeout=240s`) | `TimeoutError` at `240.2s` (model still loading) | `5m` | `unloaded: gpt-oss-120b` |
| `c38f4992c8` | `llm=gpt-oss-120b`, `45m` | `gpt-oss-120b` | Minimal 16-token warmup (`timeout=750s`) + screen | `TimeoutError` at `750.1s` (zero tokens returned) | `13m` | `unloaded: gpt-oss-120b` |

*Diagnosis:* `gpt-oss-120b` is listed in `/v1/models` on `llama-swap` (`http://192.168.0.94:9292`), and `gq` reports its load time as unmeasured (`"load time not measured yet"`). Across 4 independent dual-RTX-3090 leases (`~50m` total GPU time), it never completed initialization/inference within `750.1s` (12.5 min) and returned `HTTP 500` on follow-up attempts after a `600s` wait.

## Per-Reader Validity, Stability & Speed (56-Job Frozen Screen Slice)

| Reader | `answered` (`>=0.95`) | `twice` (`>=0.95`) | `same` (`>=0.90`) | `mark_parse` (`>=0.95`) | `parse_err` | `other_share` | `max_role` | Mean `s/role_job` | Mean `s/mark_job` | `s/sent` | Passes All Bars? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gpt-oss-120b` | 0.0000 (0/320) | 0.0000 (0/80) | n/a | 0.0000 (0/160) | n/a | n/a | n/a | n/a | n/a | n/a | **No** (unavailable) |
| `qwen3.8-27b-hq` | 1.0000 (320/320) | 1.0000 (80/80) | 1.0000 (80/80) | 0.9938 (159/160) | 0.0175 | 0.0156 | 0.2250 | 2.967 | 2.052 | 0.271 | **Yes** |
| `gemma-26b` | 1.0000 (320/320) | 1.0000 (80/80) | 0.9125 (73/80) | 1.0000 (160/160) | 0.0000 | 0.0219 | 0.3406 | 1.444 | 0.523 | 0.118 | **Yes** |

## Head-to-Head Pairwise Role Agreement (`n = 320`, 16 Docs)

| Pair | `n` (both) | Docs | Overall `role κ` | 95% CI (2000-draw doc bootstrap) | Raw Agreement | Status |
|---|---:|---:|---:|---|---:|---|
| `gpt-oss-120b` + `qwen3.8-27b-hq` (Apache-2.0 candidate) | 0 | 0 | n/a | n/a | n/a | **Unavailable** |
| `gemma-26b` + `qwen3.8-27b-hq` (`A814` baseline) | 320 | 16 | **0.6518** | `[0.5743, 0.7259]` | 0.7094 | **Strong pass** (`>> 0.55` bar) |
| `gpt-oss-120b` + `gemma-26b` (diagnostic) | 0 | 0 | n/a | n/a | n/a | **Unavailable** |

### `gemma-26b` vs `qwen3.8-27b-hq` Per-Role Breakdown (`n = 320`, 16 Docs)

| Role | One-vs-Rest `κ` | F1 | Support (`gemma-26b`) | Support (`qwen3.8-27b-hq`) | Both |
|---|---:|---:|---:|---:|---:|
| `describe_method_or_procedure` | 0.7606 | 0.8034 | 50 | 67 | 47 |
| `define_or_classify` | 0.6975 | 0.7241 | 24 | 34 | 21 |
| `explain_mechanism_or_cause` | 0.6618 | 0.7097 | 54 | 39 | 33 |
| `other` | 0.6605 | 0.6667 | 7 | 5 | 4 |
| `report_finding_or_observation` | 0.6453 | 0.6957 | 41 | 51 | 32 |
| `provide_background_or_context` | 0.6438 | 0.7403 | 109 | 72 | 67 |
| `compare_or_contrast` | 0.5904 | 0.6154 | 20 | 19 | 12 |
| `state_limitation_or_caveat` | 0.4436 | 0.4706 | 12 | 22 | 8 |
| `propose_or_recommend` | 0.4200 | 0.4286 | 3 | 11 | 3 |

## Mark Probe Agreement (`16` Mark Jobs, `160` Sentence Decisions)

- **`gpt-oss-120b` vs `qwen3.8-27b-hq`:** unavailable (`0/160` answered by `gpt-oss-120b`).
- **`gemma-26b` vs `qwen3.8-27b-hq`:** `parse_rate_both = 0.9938 (159/160)`, `pos_rate(gemma) = 0.2642`, `pos_rate(qwen) = 0.2013`, `raw_agreement = 0.8868`.

| Mark | `n` (both) | `parse_rate_both` | `pos_rate` (`gemma-26b`) | `pos_rate` (`qwen3.8-27b-hq`) | Raw Agreement |
|---|---:|---:|---:|---:|---:|
| `hedged` | 20 | 1.0000 | 0.0500 | 0.0500 | 1.0000 |
| `signposting_or_metadiscourse` | 20 | 1.0000 | 0.1000 | 0.1000 | 1.0000 |
| `comparative_or_contrastive` | 20 | 1.0000 | 0.2000 | 0.1500 | 0.9500 |
| `evaluative` | 20 | 1.0000 | 0.2000 | 0.1000 | 0.9000 |
| `cites_source` | 19 | 0.9500 | 0.2632 | 0.1579 | 0.8947 |
| `quantified` | 20 | 1.0000 | 0.2000 | 0.1500 | 0.8500 |
| `causal_or_explanatory` | 20 | 1.0000 | 0.4500 | 0.5000 | 0.7500 |
| `states_own_conclusion` | 20 | 1.0000 | 0.6500 | 0.4000 | 0.7500 |

## Full-Set Schedule Projection (`D-204` Item 3)

- **Target full set:** `682` role jobs + `5,456` mark jobs = `6,138` total jobs (`1.15×` safety factor, target deadline `2026-12-28T18:00:00Z` leaving `>= 6 h` before end of `2026-12-28`).
- **`gpt-oss-120b` projection:** **Infeasible / `fits_2026_12_28_with_6h_margin = false`** — unable to complete a single 16-token warmup request within `750.1s` across 4 dual-3090 leases (`0/56` screen jobs completed).

## Next-Lane Handoff (`D-204` Item 4)

1. **Execute `gemma_fallback` immediately:** Train the `ModernBERT-large` 9-head checkpoint on `A814`'s already-saved, completed `gemma-26b` + `qwen3.8-27b-hq` public-only labels (`/work/embed-write/output/d201-public-labels-r313/`).
2. **Packaging:** Ship the local HF package under `license: other` / `gemma` with bundled Gemma `NOTICE`, Terms of Use, and Prohibited Use Policy alongside `ModernBERT-large` and `Qwen` attributions (`D-201`).
3. **Optional post-deadline infrastructure follow-up:** If pure Apache-2.0 dual-GPU teacher labelling is revisited after `2026-12-28`, diagnose `llama-swap`'s `gpt-oss-120b` startup/VRAM configuration on the host before queueing further `llm=gpt-oss-120b` leases.
