# D-192 P1 Offline Length-Only PacingEnvelope Build & Live Verification (R313/A756)

- **Date:** 2026-12-25
- **Round / Assignment:** R313 / A756 (`D-192-live-pacing-envelope`, `D-192` P1, `LY-01`, `D-197`, `I4`, `I6`, `I8`, `I9`)
- **Module:** `analysis/live_pacing_envelope.py`
- **Tests:** `tests/test_live_pacing_envelope.py`
- **Basis:** Public open-license OOD corpus (`output/moves/mv136-r313/public.jsonl`, `40` docs, `259` sections, `0` skipped; `expert_count = 0`; public-OOD provisional; `$0.00` USD; zero private corpus or annotation text)
- **Compute lease:** `gq` lease `8128c4f93a` (`cpu:2`, `-e 3m`), math threads capped at `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` (D-081)
- **Artifacts (gitignored runtime output):**
  - `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json` (`sha256: 98408cef775c6387e591522024fc40c9cab14a4e3261c56507214c623331241d`)
  - `/work/embed-write/output/d192-pacing-envelope-r313/summary.json`
- **Input SHA-256:** `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`

## Why Length-Only (`role_shares == {}`)

In `service/live_analysis_server.py`, `make_section_pacing_detector` constructs `SectionProfile(..., role_counts={})` because live move classification (`G-01`) remains gated off by default under `I6`. Fitting an envelope with `role_counts={}` guarantees `role_shares == {}` for every `SectionTypeEnvelope`, so `assess_section_pacing` evaluates only `word_count` and `sentence_count` and emits zero false `below_envelope` `role_share:*` hints (closing the PR #1837 nit).

## Empirical Length-Only Envelope Summary (`min_support = 5`)

- **Total section types observed:** `8`
- **Supported (`n_docs >= 5`):** `7` (`conclusion`, `discussion`, `introduction`, `methods`, `other`, `related_work`, `results`)
- **Unsupported (`n_docs < 5`, hints suppressed):** `1` (`abstract`, `n_docs = 1`, `n_sections = 1`)
- **`role_shares == {}` across all section types:** confirmed (`true` for all 8/8 section types)

| Section type | Supported | `n_docs` | `n_sections` | `word_count` p10 / p50 / p90 (min–max) | `sentence_count` p10 / p50 / p90 (min–max) | `role_shares` |
| --- | --- | ---: | ---: | --- | --- | --- |
| `abstract` | no | 1 | 1 | 284.0 / 284.0 / 284.0 (284–284) | 12.0 / 12.0 / 12.0 (12–12) | `{}` |
| `conclusion` | yes | 14 | 14 | 118.4 / 287.0 / 482.3 (89–527) | 6.3 / 12.0 / 21.7 (5–32) | `{}` |
| `discussion` | yes | 14 | 15 | 131.8 / 535.0 / 1102.8 (128–1389) | 5.0 / 24.0 / 43.0 (2–49) | `{}` |
| `introduction` | yes | 30 | 35 | 395.8 / 874.0 / 1433.8 (61–1876) | 16.4 / 36.0 / 63.8 (4–70) | `{}` |
| `methods` | yes | 26 | 37 | 208.4 / 498.0 / 1182.2 (62–1659) | 13.0 / 24.0 / 63.0 (4–74) | `{}` |
| `other` | yes | 33 | 114 | 164.8 / 929.5 / 1183.5 (15–1665) | 7.3 / 30.0 / 49.7 (1–84) | `{}` |
| `related_work` | yes | 9 | 10 | 236.5 / 378.5 / 650.8 (187–883) | 10.7 / 18.5 / 23.2 (8–34) | `{}` |
| `results` | yes | 25 | 33 | 205.6 / 430.0 / 1041.6 (77–2084) | 8.6 / 20.0 / 60.6 (4–83) | `{}` |

## Live Detector End-to-End Verification (`service.live_analysis_server`)

Loaded `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json` via `service.live_analysis_server.load_pacing_envelope` and executed `make_section_pacing_detector` over the first `200` non-empty sections streamed from `output/moves/mv136-r313/public.jsonl`:

- **Sections tested:** `200`
- **Signals emitted:** `104`
  - **By metric:** `sentence_count = 54`, `word_count = 50`
  - **By direction:** `above_envelope = 48`, `below_envelope = 56`
  - **By section type:** `other = 38`, `introduction = 16`, `results = 16`, `methods = 15`, `conclusion = 8`, `discussion = 7`, `related_work = 4` (`abstract = 0`, suppressed below `min_support`)
- **Role-share hints emitted:** `0`
- **Invariant checks:** `i4_all_valid = true` (`confidence`, `method_ref`, `layer`), `i8_d197_all_clean = true` (`lint_non_directive_label` on every emitted signal), offline (`I9`, zero `torch`/network imports), zero passage text written to JSON artifacts
- **Per-section detector latency (CPU):**
  - `min_ms`: `0.0203`
  - `median_ms`: `0.0615`
  - `mean_ms`: `0.0744`
  - `p95_ms`: `0.1726`
  - `max_ms`: `0.2139`

## Opt-In Live Server Invocation

```sh
/work/embed-write/.venv/bin/python -m service.live_analysis_server serve \
  --enable-section-pacing \
  --pacing-envelope-json /work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json
```

## Residuals

- Envelope is fit on `40` public open-license OOD papers (`expert_count = 0`); domain-specific calibration against the private corpus waits until private-corpus pacing evaluation is scheduled.
- `abstract` has only `1` distinct document in `mv136-r313/public.jsonl` (`< min_support = 5`), so abstract pacing hints remain suppressed by design.
- `role_shares` remains intentionally empty in the default length-only envelope (`pacing_envelope.json`) until live move classification (`G-01`) passes and `make_section_pacing_detector` supplies live `role_counts`.

---

# D-192 P1 Opt-In Role-Aware PacingEnvelope (`ModernBertFastPathScorer` on RTX 3090, R313/A846)

- **Date:** 2026-12-27
- **Round / Assignment:** R313 / A846 (`D-192-modernbert-role-pacing-envelope`, `D-192` P1, `D-206` Section 1.3, `LY-01`, `D-197`, `I4`, `I6`, `I8`, `I9`, `D-069`, `D-081`)
- **Module / Tests:** `analysis/live_pacing_envelope.py`, `tests/test_live_pacing_envelope.py`
- **Provenance:** **LLM-built / public-OOD provisional** (`output/moves/mv136-r313/public.jsonl`, `40` docs, `259` sections, `7,581` sentences, `0` skipped; `expert_count = 0`; `$0.00` USD; offline `I9`; not a gate verdict; zero private corpus or annotation text)
- **Model:** `/work/embed-write/output/hf-rhetorical-moves-v1` (`model_version: hf:strict_5pct:d191=1:308dd93d6b7733ea`, `bf16` SDPA, full-section pass `live=False`)
- **Role aggregation mode:** `top1_role_label` (`use_cautious_abstention = false`, `abstained_sentences = 0`, matching `service/live_analysis_server.py` `make_section_pacing_detector` which tallies `pred.role_label` directly for complete section role-share distributions; `role_accept_tau = 0.887082` recorded for reference)
- **Compute lease:** `gq` lease `ec7b67cb19` (`-c gpu.3090:1 -c cpu:4`, `-e 12m`, `CUDA_VISIBLE_DEVICES=0` / NVIDIA GeForce RTX 3090), math threads capped at `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4` (D-081)
- **Artifacts (gitignored runtime output, atomic `0o600`, counts/quantiles-only):**
  - `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json` (`sha256: f1c5d18dfef916ed43c8b002b3b86533f474d1e035d890d3204b098c29e5636b`)
  - `/work/embed-write/output/d192-pacing-envelope-r313/summary_roles.json` (`sha256: 09b4e0783cb11aff0a4fa4b75a17a8c035f4257deac3e286a60be471b8596ac0`)
  - Existing length-only `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json` (`sha256: 98408cef775c6387e591522024fc40c9cab14a4e3261c56507214c623331241d`) preserved untouched.

## RTX 3090 Build Performance & Resource Telemetry

- **Model load time:** `1.7713 s`
- **Build wall-clock (259 sections, 7,581 sentences):** `10.8967 s`
- **Per-section ModernBERT inference latency (`bf16` SDPA, RTX 3090):**
  - `min_ms`: `22.0597` · `median_ms`: `38.1066` · `mean_ms`: `41.7209` · `p95_ms`: `67.6515` · `max_ms`: `264.6636`
- **Peak CUDA VRAM:** `914.86 MB` allocated / `1266.00 MB` reserved (`1.5 GB` / `24 GB` reported by `gq`)
- **Corpus-wide predicted role totals (`7,581` sentences across `9` roles):**
  - `provide_background_or_context`: `1,720` · `report_finding_or_observation`: `1,374` · `describe_method_or_procedure`: `1,327` · `explain_mechanism_or_cause`: `1,011` · `define_or_classify`: `664` · `state_limitation_or_caveat`: `520` · `compare_or_contrast`: `507` · `propose_or_recommend`: `289` · `other`: `169`

## Empirical `role_shares` Quantiles by Supported Section Type (`min_support = 5`)

`abstract` (`n_docs = 1`, `n_sections = 1`, `n_role_keys = 5`) remains unsupported and suppressed below `min_support = 5`. Each of the `7` supported section types has empirical quantiles across all `9` roles (`p10 / p50 / p90 (min–max)`):

| Role | `introduction` (30d / 35s) | `related_work` (9d / 10s) | `methods` (26d / 37s) | `results` (25d / 33s) | `discussion` (14d / 15s) | `conclusion` (14d / 14s) | `other` (33d / 114s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `compare_or_contrast` | 0.000 / 0.033 / 0.125 (0.000–0.176) | 0.000 / 0.028 / 0.239 (0.000–0.273) | 0.000 / 0.000 / 0.080 (0.000–0.200) | 0.000 / 0.059 / 0.187 (0.000–0.296) | 0.000 / 0.000 / 0.158 (0.000–0.245) | 0.000 / 0.039 / 0.160 (0.000–0.429) | 0.000 / 0.061 / 0.165 (0.000–0.375) |
| `define_or_classify` | 0.000 / 0.069 / 0.272 (0.000–1.000) | 0.000 / 0.000 / 0.120 (0.000–0.455) | 0.000 / 0.176 / 0.360 (0.000–0.500) | 0.000 / 0.033 / 0.231 (0.000–0.750) | 0.000 / 0.000 / 0.036 (0.000–0.111) | 0.000 / 0.000 / 0.033 (0.000–0.062) | 0.000 / 0.032 / 0.168 (0.000–0.556) |
| `describe_method_or_procedure` | 0.055 / 0.152 / 0.273 (0.000–0.567) | 0.053 / 0.111 / 0.252 (0.000–0.273) | 0.182 / 0.375 / 0.565 (0.133–1.000) | 0.119 / 0.380 / 0.596 (0.000–0.706) | 0.000 / 0.091 / 0.400 (0.000–0.600) | 0.000 / 0.129 / 0.293 (0.000–0.381) | 0.000 / 0.000 / 0.422 (0.000–1.000) |
| `explain_mechanism_or_cause` | 0.000 / 0.086 / 0.192 (0.000–0.250) | 0.000 / 0.000 / 0.094 (0.000–0.118) | 0.000 / 0.088 / 0.177 (0.000–0.284) | 0.000 / 0.060 / 0.149 (0.000–0.375) | 0.000 / 0.061 / 0.261 (0.000–0.324) | 0.000 / 0.103 / 0.260 (0.000–0.333) | 0.000 / 0.137 / 0.351 (0.000–0.700) |
| `other` | 0.000 / 0.000 / 0.000 (0.000–0.053) | 0.000 / 0.000 / 0.064 (0.000–0.111) | 0.000 / 0.000 / 0.054 (0.000–0.143) | 0.000 / 0.000 / 0.013 (0.000–0.020) | 0.000 / 0.000 / 0.039 (0.000–0.111) | 0.000 / 0.000 / 0.000 (0.000–0.133) | 0.000 / 0.000 / 0.099 (0.000–0.347) |
| `propose_or_recommend` | 0.000 / 0.021 / 0.092 (0.000–0.167) | 0.000 / 0.000 / 0.006 (0.000–0.056) | 0.000 / 0.000 / 0.037 (0.000–0.100) | 0.000 / 0.000 / 0.000 (0.000–0.036) | 0.008 / 0.067 / 0.417 (0.000–0.600) | 0.050 / 0.140 / 0.251 (0.000–0.308) | 0.000 / 0.000 / 0.124 (0.000–1.000) |
| `provide_background_or_context` | 0.184 / 0.333 / 0.485 (0.000–0.588) | 0.341 / 0.567 / 0.835 (0.136–0.850) | 0.059 / 0.128 / 0.301 (0.000–0.429) | 0.000 / 0.082 / 0.213 (0.000–0.375) | 0.008 / 0.091 / 0.260 (0.000–0.286) | 0.017 / 0.118 / 0.258 (0.000–0.286) | 0.048 / 0.244 / 0.437 (0.000–1.000) |
| `report_finding_or_observation` | 0.000 / 0.071 / 0.209 (0.000–0.318) | 0.000 / 0.000 / 0.141 (0.000–0.182) | 0.000 / 0.067 / 0.206 (0.000–0.294) | 0.000 / 0.233 / 0.552 (0.000–0.750) | 0.000 / 0.143 / 0.377 (0.000–0.433) | 0.143 / 0.297 / 0.560 (0.000–0.625) | 0.000 / 0.161 / 0.358 (0.000–0.740) |
| `state_limitation_or_caveat` | 0.000 / 0.087 / 0.186 (0.000–0.222) | 0.000 / 0.086 / 0.217 (0.000–0.273) | 0.000 / 0.033 / 0.083 (0.000–0.143) | 0.000 / 0.023 / 0.089 (0.000–0.176) | 0.013 / 0.208 / 0.397 (0.000–0.500) | 0.000 / 0.033 / 0.182 (0.000–0.222) | 0.000 / 0.040 / 0.131 (0.000–0.500) |

## End-to-End Live Role-Aware Verification (`service.live_analysis_server`)

Loaded `/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json` via `load_pacing_envelope` and executed `make_section_pacing_detector` over the first `200` non-empty sections from `output/moves/mv136-r313/public.jsonl`:

- **With live `role_counts` (`predictions_provider` supplying ModernBERT roles):**
  - **Sections tested:** `200`
  - **Signals emitted:** `343` (`104` length hints: `word_count = 50`, `sentence_count = 54`; `239` `role_share:*` hints across all `9` roles: `provide_background_or_context = 46`, `describe_method_or_procedure = 42`, `define_or_classify = 29`, `report_finding_or_observation = 25`, `propose_or_recommend = 24`, `state_limitation_or_caveat = 22`, `explain_mechanism_or_cause = 18`, `compare_or_contrast = 17`, `other = 16`)
  - **By direction:** `above_envelope = 245`, `below_envelope = 98`
  - **By section type:** `other = 100`, `methods = 58`, `introduction = 56`, `results = 55`, `discussion = 30`, `conclusion = 29`, `related_work = 15` (`abstract = 0`, suppressed below `min_support`)
  - **Per-section detector latency (CPU):** `min_ms = 0.0821`, `median_ms = 0.3663`, `mean_ms = 0.3801`, `p95_ms = 0.6247`, `max_ms = 0.9151`
- **With `role_counts = {}` fallback (no live move predictions):**
  - **Sections tested:** `200`, **Signals emitted:** `443` (`104` length hints + `339` `below_envelope` `role_share:*` hints where `p10 > 0`), confirming that `pacing_envelope_roles.json` should only be paired with live move predictions (`--enable-move-classification`) while length-only `pacing_envelope.json` remains the `I6`-safe default.
- **Invariant checks:** `I4` (`i4_all_valid = true`), `I6` (default CLI & `write_pacing_envelope_artifacts` stay length-only), `I8`/`D-197` (`i8_d197_all_clean = true`, zero banned keys, zero leaked prose), `I9` (offline execution; `"torch"` and `"transformers"` absent from `sys.modules` in Gate Python `.venv`).

## Opt-In Live Server Invocation (Role-Aware)

```sh
/opt/venv/bin/python3 -m service.live_analysis_server serve \
  --enable-move-classification \
  --hf-model-dir /work/embed-write/output/hf-rhetorical-moves-v1 \
  --enable-section-pacing \
  --pacing-envelope-json /work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json
```

## Role-Aware Residuals

- Provisional **LLM-built / public-OOD** envelope (`40` public papers, `expert_count = 0`, `$0.00` USD, not a gate verdict); private-corpus domain calibration remains future work once private evaluation is scheduled.
- `abstract` remains unsupported (`n_docs = 1 < 5`) and suppressed by design.
- Pairing `pacing_envelope_roles.json` with a server that has move classification disabled (`role_counts = {}`) triggers `below_envelope` `role_share:*` hints wherever `p10 > 0`; keep `pacing_envelope.json` as the length-only default when move classification is off.
