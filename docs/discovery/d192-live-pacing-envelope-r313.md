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
- `role_shares` remains intentionally empty until live move classification (`G-01`) passes and `make_section_pacing_detector` supplies live `role_counts`.
