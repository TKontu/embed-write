# MV-146 step 2: Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging and clean-section false-flag results on Public OOD-01

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD cloud spend (`cloud_spend_usd = 0.0`), local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` via `gq` with mandatory D-089 unloads. Both local slow-layer readers and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes **no flag, gate, or default**. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-146` (`docs/todo-09-corpus.md`), `D-180` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`; lane `R313/A681`, pinned base `45a068c03959107bc1b331e896760dfc5322dc7d`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv146-slow-placement-flagging-r313.md` (`PR #1757`, merge `bc08357d`), frozen module `experiments/d180_mv146_slow_placement_flagging.py` (SHA-256 `fa092a2aae10196c9f8689579b5d38498f0331464bce5d6bf2c2d804a9b98562`; zero code, test, preregistration, or freeze mutations).
- **Frozen verdicts (`evaluate_verdicts` on unrounded figures in `results.json`):**
  - **`reader_validity_verdict`:** **`neither_reader_valid`**
  - **`slow_operational_bar_verdict`:** **`not_measured`**
- **Consequence under `D-180`:** Because neither `qwen` (`c0.qwen3.8-27b-hq`, `synthetic_accuracy = 11/16 = 0.6875 < 0.85`) nor `gemma` (`c2.gemma-26b`, `synthetic_accuracy = 13/16 = 0.8125 < 0.85`) cleared all `5` frozen per-reader validity bars, zero primary arms are valid under `D-180` and the operational bar verdict is strictly **`not_measured`**. No flag, gate, or default changes. All observed primary-arm and descriptive-arm numbers are reported below verbatim from `results.json` for transparency and diagnosis.
- **Population & isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Public OOD-01 (`arxiv` + `gutenberg`): `40` documents (all `40` hold `>= 1` eligible section), `181` `MV-142`–`MV-145` Part B teacher-agreed eligible multi-paragraph sections (`506` Part B eligible paragraphs, `1,657` Part B eligible sentences; `1,508` displayed natural paragraphs and `5,868` displayed sentences per arm).
  - Main benchmark: `181` perturbed + `181` clean = `362` blind items (`slot_buckets`: `start = 28`, `middle = 128`, `end = 25`), plus `30` repeat items (`15` perturbed + `15` clean) and `16` code-authored synthetic controls (`408` total calls per reader).
  - Isolation: `test_half_docs_checked = 29` (`test_half_overlap = 0`), `discovery_docs_checked = 24` (`discovery_overlap = 0`), `mv40_discovery_docs_checked = 33` (`mv40_discovery_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 documents (`draws_undefined = 0` on every metric); deterministic seeds `intruder = 145201`, `slot = 146001`, `shuffle = 146002`, `repeat = 146003`, `boot_qwen = 146100`, `boot_gemma = 146101`, `boot_consensus = 146102`, `boot_desc = 146103`.

## 1. Per-reader validity checks (`D-180` frozen bars)

All `5` bars are evaluated unrounded via exact `Fraction` in `experiments/d180_mv146_slow_placement_flagging.py`. Both readers passed `4 / 5` bars (all parse-rate and repeat-agreement bars) and failed exclusively `synthetic_accuracy >= 0.85`.

| Reader (`model`) | Validity bar | Frozen threshold | Observed count | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_parsed / 16` | `>= 15/16` (`0.9375`) | `16 / 16` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `synthetic_accuracy` | `>= 0.85` | `11 / 16` | `0.6875` | `0.6875` | **Fail** (`synthetic_accuracy_below_0.85`) |
| `qwen` (`c0.qwen3.8-27b-hq`) | `main_parsed / 362` | `>= 0.95` (`>= 344/362`) | `362 / 362` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_parsed / 30` | `>= 29/30` (`0.9667`) | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | `repeat_decision_agreement` | `>= 0.85` | `30 / 30` | `1.0000` | `1.0` | Pass |
| `qwen` (`c0.qwen3.8-27b-hq`) | **Overall reader validity** | All `5` bars pass | `4 / 5` | — | `valid: false` | **Invalid** |
| `gemma` (`c2.gemma-26b`) | `synthetic_parsed / 16` | `>= 15/16` (`0.9375`) | `15 / 16` | `0.9375` | `0.9375` | Pass |
| `gemma` (`c2.gemma-26b`) | `synthetic_accuracy` | `>= 0.85` | `13 / 16` | `0.8125` | `0.8125` | **Fail** (`synthetic_accuracy_below_0.85`) |
| `gemma` (`c2.gemma-26b`) | `main_parsed / 362` | `>= 0.95` (`>= 344/362`) | `355 / 362` | `0.9807` | `0.9806629834254144` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_parsed / 30` | `>= 29/30` (`0.9667`) | `29 / 30` | `0.9667` | `0.9666666666666667` | Pass |
| `gemma` (`c2.gemma-26b`) | `repeat_decision_agreement` | `>= 0.85` | `27 / 29` | `0.9310` | `0.9310344827586207` | Pass |
| `gemma` (`c2.gemma-26b`) | **Overall reader validity** | All `5` bars pass | `4 / 5` | — | `valid: false` | **Invalid** |

- **Verdict (`reader_validity_verdict`):** **`neither_reader_valid`** (both `qwen` and `gemma` failed `synthetic_accuracy_below_0.85`).
- **Verdict (`slow_operational_bar_verdict`):** **`not_measured`** (zero valid primary arms under `D-180` Priority 1).

## 2. Primary operational arms (`40` Public OOD-01 docs, `181` perturbed + `181` clean sections)

> **Status note:** Under `D-180`, none of the three primary arms below is eligible to clear or fail the operational bar because `reader_validity_verdict = neither_reader_valid` (`slow_operational_bar_verdict = not_measured`). The counts, bootstrap estimates (`2,000` whole-document cluster draws over `40` docs; `draws_undefined = 0` for all cells), and `G-05` operational bar checks (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean_per_doc <= 1.0`) are reported verbatim from `results.json` for full transparency.

### Counts

| Primary arm | Reader validity | `n_docs` | `n_perturbed` | `n_clean` | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_slow` | Invalid (`synthetic_accuracy = 0.6875`) | `40` | `181` | `181` | `27` | `0` | `0` | `27` |
| `gemma_slow` | Invalid (`synthetic_accuracy = 0.8125`) | `40` | `181` | `181` | `29` | `31` | `31` | `91` |
| `two_reader_consensus` | Invalid (neither reader valid) | `40` | `181` | `181` | `16` | `0` | `0` | `16` |

### Operational metrics with 95% whole-document cluster bootstrap CIs (`2,000` draws)

| Primary arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | `G-05` bar check (diagnostic; arm invalid) |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `qwen_slow` | `R_exact` | `0.1492` | `[0.0924, 0.2065]` | `0.14917127071823205` | `0.09239130434782608` | `0.20653621044507325` | Below `>= 0.50` (and CI lo `<= 0.30`) |
| `qwen_slow` | `P_op` | `1.0000` | `[1.0000, 1.0000]` | `1.0` | `1.0` | `1.0` | Meets `>= 0.70` |
| `qwen_slow` | `FF_clean_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | Meets `<= 1.0` |
| `qwen_slow` | `FF_total_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | — |
| `gemma_slow` | `R_exact` | `0.1602` | `[0.1092, 0.2197]` | `0.16022099447513813` | `0.10918290854572714` | `0.21965635520548812` | Below `>= 0.50` (and CI lo `<= 0.30`) |
| `gemma_slow` | `P_op` | `0.3187` | `[0.2165, 0.4444]` | `0.31868131868131866` | `0.21649484536082475` | `0.4444444444444444` | Below `>= 0.70` (and CI lo `<= 0.50`) |
| `gemma_slow` | `FF_clean_per_doc` | `0.7750` | `[0.5250, 1.0250]` | `0.775` | `0.525` | `1.025` | Meets `<= 1.0` (point est.) |
| `gemma_slow` | `FF_total_per_doc` | `1.5500` | `[1.0500, 2.0500]` | `1.55` | `1.05` | `2.05` | — |
| `two_reader_consensus` | `R_exact` | `0.0884` | `[0.0495, 0.1309]` | `0.08839779005524862` | `0.04945054945054945` | `0.13089648957171054` | Below `>= 0.50` (and CI lo `<= 0.30`) |
| `two_reader_consensus` | `P_op` | `1.0000` | `[1.0000, 1.0000]` | `1.0` | `1.0` | `1.0` | Meets `>= 0.70` |
| `two_reader_consensus` | `FF_clean_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | Meets `<= 1.0` |
| `two_reader_consensus` | `FF_total_per_doc` | `0.0000` | `[0.0000, 0.0000]` | `0.0` | `0.0` | `0.0` | — |

Even if either reader had cleared the `0.85` synthetic-accuracy bar, no primary arm would have approached the `G-05` operational recall bar (`R_exact >= 0.50`) or the `slow_partial_signal` bar (`R_exact` CI lo `> 0.30`): `qwen_slow` was ultra-conservative (`27` flags total across `362` items, `0` false flags, `P_op = 1.0000`, `R_exact = 0.1492`), while `gemma_slow` flagged `91` items (`29` exact TP, `31` clean FP, `31` wrong-sentence FP, `P_op = 0.3187`, `R_exact = 0.1602`).

## 3. Descriptive diagnostics (deciding nothing)

All tables in this section are strictly **descriptive** under `D-180` and decide no verdict, flag, gate, or default.

### 3.1 `R_exact_and_home` (exact misplaced sentence AND exact home paragraph)

| Arm | Tier | `tp_exact_and_home` | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| `qwen_slow` | Primary (invalid) | `25` | `0.1381` | `[0.0805, 0.1976]` | `0.13812154696132597` | `0.08045362345565185` | `0.19760817348354137` |
| `gemma_slow` | Primary (invalid) | `22` | `0.1215` | `[0.0706, 0.1792]` | `0.12154696132596685` | `0.07064262632197414` | `0.17919467831113342` |
| `two_reader_consensus` | Primary (invalid) | `12` | `0.0663` | `[0.0281, 0.1080]` | `0.06629834254143646` | `0.028089887640449437` | `0.10796996753246745` |
| `qwen_high_confidence_only` | Descriptive | `25` | `0.1381` | `[0.0805, 0.2012]` | `0.13812154696132597` | `0.08045977011494253` | `0.2011725031266749` |
| `gemma_high_confidence_only` | Descriptive | `20` | `0.1105` | `[0.0649, 0.1622]` | `0.11049723756906077` | `0.06486486486486487` | `0.16216569973114475` |
| `two_reader_union` | Descriptive | `35` | `0.1934` | `[0.1278, 0.2646]` | `0.19337016574585636` | `0.12777777777777777` | `0.26457492601560384` |

### 3.2 Descriptive arms (`qwen_high_confidence_only`, `gemma_high_confidence_only`, `two_reader_union`)

| Descriptive arm | `TP` | `FP_clean` | `FP_wrong_sent_in_perturbed` | `total_flagged` | `R_exact` (4 dec, 95% CI) | `P_op` (4 dec, 95% CI) | `FF_clean_per_doc` (4 dec, 95% CI) | `FF_total_per_doc` (4 dec, 95% CI) |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `qwen_high_confidence_only` | `27` | `0` | `0` | `27` | `0.1492` `[0.0936, 0.2120]` | `1.0000` `[1.0000, 1.0000]` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` |
| `gemma_high_confidence_only` | `24` | `23` | `24` | `71` | `0.1326` `[0.0843, 0.1833]` | `0.3380` `[0.2174, 0.4770]` | `0.5750` `[0.3500, 0.8250]` | `1.1750` `[0.7250, 1.6250]` |
| `two_reader_union` | `40` | `31` | `30` | `101` | `0.2210` `[0.1547, 0.2881]` | `0.3960` `[0.2843, 0.5181]` | `0.7750` `[0.5250, 1.0250]` | `1.5250` `[1.0250, 2.0250]` |

Exact unrounded descriptive-arm figures (`2,000` draws, `draws_undefined = 0`):
- `qwen_high_confidence_only`: `R_exact = 0.14917127071823205 [0.09355365157078743, 0.21198547754811103]`, `P_op = 1.0 [1.0, 1.0]`, `FF_clean_per_doc = 0.0 [0.0, 0.0]`, `FF_total_per_doc = 0.0 [0.0, 0.0]` (all `27` `qwen` flags carried `confidence = "high"`).
- `gemma_high_confidence_only`: `R_exact = 0.13259668508287292 [0.08426818450620935, 0.18333579881656803]`, `P_op = 0.3380281690140845 [0.21739130434782608, 0.47701298701298656]`, `FF_clean_per_doc = 0.575 [0.35, 0.825]`, `FF_total_per_doc = 1.175 [0.725, 1.625]`.
- `two_reader_union`: `R_exact = 0.22099447513812154 [0.15468675397312598, 0.2880616426412461]`, `P_op = 0.39603960396039606 [0.2843111455108359, 0.5180834448906737]`, `FF_clean_per_doc = 0.775 [0.525, 1.025]`, `FF_total_per_doc = 1.525 [1.025, 2.025]`.

### 3.3 Insertion-slot bucket breakdown (`start` = `28`, `middle` = `128`, `end` = `25`)

| Arm | `slot_bucket` | `n` | `tp` | `tp_exact_and_home` | `fp_wrong_sent` | `r_exact` (4 dec) | `r_exact` (unrounded) | `r_exact_and_home` (4 dec) | `r_exact_and_home` (unrounded) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_slow` | `start` | `28` | `0` | `0` | `0` | `0.0000` | `0.0` | `0.0000` | `0.0` |
| `qwen_slow` | `middle` | `128` | `22` | `20` | `0` | `0.1719` | `0.171875` | `0.1562` | `0.15625` |
| `qwen_slow` | `end` | `25` | `5` | `5` | `0` | `0.2000` | `0.2` | `0.2000` | `0.2` |
| `gemma_slow` | `start` | `28` | `3` | `2` | `8` | `0.1071` | `0.10714285714285714` | `0.0714` | `0.07142857142857142` |
| `gemma_slow` | `middle` | `128` | `22` | `17` | `16` | `0.1719` | `0.171875` | `0.1328` | `0.1328125` |
| `gemma_slow` | `end` | `25` | `4` | `3` | `7` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `two_reader_consensus` | `start` | `28` | `0` | `0` | `0` | `0.0000` | `0.0` | `0.0000` | `0.0` |
| `two_reader_consensus` | `middle` | `128` | `12` | `9` | `0` | `0.0938` | `0.09375` | `0.0703` | `0.0703125` |
| `two_reader_consensus` | `end` | `25` | `4` | `3` | `0` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `qwen_high_confidence_only` | `start` | `28` | `0` | `0` | `0` | `0.0000` | `0.0` | `0.0000` | `0.0` |
| `qwen_high_confidence_only` | `middle` | `128` | `22` | `20` | `0` | `0.1719` | `0.171875` | `0.1562` | `0.15625` |
| `qwen_high_confidence_only` | `end` | `25` | `5` | `5` | `0` | `0.2000` | `0.2` | `0.2000` | `0.2` |
| `gemma_high_confidence_only` | `start` | `28` | `2` | `1` | `6` | `0.0714` | `0.07142857142857142` | `0.0357` | `0.03571428571428571` |
| `gemma_high_confidence_only` | `middle` | `128` | `18` | `16` | `13` | `0.1406` | `0.140625` | `0.1250` | `0.125` |
| `gemma_high_confidence_only` | `end` | `25` | `4` | `3` | `5` | `0.1600` | `0.16` | `0.1200` | `0.12` |
| `two_reader_union` | `start` | `28` | `3` | `2` | `8` | `0.1071` | `0.10714285714285714` | `0.0714` | `0.07142857142857142` |
| `two_reader_union` | `middle` | `128` | `32` | `28` | `15` | `0.2500` | `0.25` | `0.2188` | `0.21875` |
| `two_reader_union` | `end` | `25` | `5` | `5` | `7` | `0.2000` | `0.2` | `0.2000` | `0.2` |

### 3.4 Side-by-side reference with pinned `MV-145` `fast_oof_logistic` on the same `40` Public OOD-01 docs

Note the protocol difference: `MV-145` evaluates sentence-level ranking across `181` perturbed sections (`181` positives + `1,476` unperturbed sentences in those sections, OOF-calibrated operating point `~R50`), whereas `MV-146` evaluates blind whole-section flagging across `181` perturbed + `181` clean sections (`362` items).

| Reference system | Metric | Estimate (4 dec) | 95% CI (4 dec) | Unrounded estimate | Unrounded CI lo | Unrounded CI hi | Docs | Valid draws |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `MV-145` `fast_oof_logistic` | `pr_auc` | `0.3825` | `[0.3035, 0.4727]` | `0.38252999107082114` | `0.3034909855692316` | `0.47268582355660116` | `40` | `2000` |
| `MV-145` `fast_oof_logistic` | `precision_at_r50` | `0.3745` | `[0.3110, 0.4352]` | `0.37446808510638296` | `0.3110105885736886` | `0.43523595229587275` | `40` | `2000` |
| `MV-145` `fast_oof_logistic` | `recall_at_r50` | `0.4862` | `[0.4045, 0.5622]` | `0.4861878453038674` | `0.4044943820224719` | `0.562170608108108` | `40` | `2000` |
| `MV-145` `fast_oof_logistic` | `ff_per_doc_at_r50` | `3.6750` | `[3.0500, 4.3250]` | `3.675` | `3.05` | `4.325` | `40` | `2000` |
| `MV-146` `qwen_slow` (invalid) | `P_op` / `R_exact` / `FF_clean` | `1.0000` / `0.1492` / `0.0000` | — | `1.0` / `0.14917127071823205` / `0.0` | — | — | `40` | `2000` |
| `MV-146` `gemma_slow` (invalid) | `P_op` / `R_exact` / `FF_clean` | `0.3187` / `0.1602` / `0.7750` | — | `0.31868131868131866` / `0.16022099447513813` / `0.775` | — | — | `40` | `2000` |
| `MV-146` `two_reader_consensus` (invalid) | `P_op` / `R_exact` / `FF_clean` | `1.0000` / `0.0884` / `0.0000` | — | `1.0` / `0.08839779005524862` / `0.0` | — | — | `40` | `2000` |

## 4. Artifact provenance, leases, wall-clock runtimes, and D-089 unloads

### Private Step 2 artifacts (`/work/embed-write/output/moves/mv146-r313/`, gitignored)

| File | SHA-256 |
| --- | --- |
| `freeze.json` | `366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8` |
| `qwen_reads.jsonl` | `d17ad5ddbb0d0698058507f970c2847562decfc94f75600d3759c7291eb68069` |
| `gemma_reads.jsonl` | `70876fc9d1a740f03e0ebde7b14c60bcb5d0d0e4e6d86fe66359bc46114cd1ca` |
| `results.json` | `b289ac58ba4a03f3e1aa938da14b4048b66178e7e6f8966f725d6ae99622b8a7` |

### `gq` leases, thread caps (`D-081`), runtimes, and D-089 unload outcomes

| Stage | Claim / estimate | Lease ID | Thread caps / env | Wall-clock / outcome |
| --- | --- | --- | --- | --- |
| Pre-run `verify-freeze` | `cpu:2`, `-e 5m` | `07ecbe8ea7` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json"]` |
| Parallel `read-qwen` (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq`, `-e 45m` | `6a00179502` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `1,032 s` (`17m 12s`), `408` items, `408` parsed |
| D-089 unload `c0.qwen3.8-27b-hq` | `llm=c0.qwen3.8-27b-hq`, `-e 1m` | `468ce9c2b5` | D-089 conditional unload | exit `0`, `OK` |
| Parallel `read-gemma` (`c2.gemma-26b`) | `llm=c2.gemma-26b`, `-e 45m` | `70607eeee5` | `PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1` | exit `0`, `733 s` (`12m 13s`), `408` items, `399` parsed |
| D-089 unload `c2.gemma-26b` | `llm=c2.gemma-26b`, `-e 1m` | `a40d82a9b0` | D-089 conditional unload | exit `0`, `OK` |
| Pure-CPU `score` | `cpu:2`, `-e 10m` | `30e3e015bf` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `results_sha256: b289ac58ba4a03f3e1aa938da14b4048b66178e7e6f8966f725d6ae99622b8a7` |
| Post-run `verify-freeze --allow-step2` | `cpu:2`, `-e 5m` | `ae02c105d2` | `OPENBLAS/OMP/MKL=2`, `LLAMASWAP_URL=http://127.0.0.1:9` | exit `0`, `ok: true`, `files: ["freeze.json", "gemma_reads.jsonl", "qwen_reads.jsonl", "results.json"]` |

Post-unload `gq status` confirmed `llama-swap models: none loaded` (both RTX 3090 GPUs at `0.0 / 24 GB`). Cloud spend: `$0.00` USD.

## 5. Limits, caveats, and next step

- **LLM-built and provisional:** both slow-layer readers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`) and `MV-134` Part B eligibility are LLM-built. **No person judged a sentence.**
- **Public OOD-01 only:** locked private `test_half` (`29` docs), private discovery (`24` / `33` docs), and `MV-33` (`7` docs) were never opened for text (`0` overlap). Zero corpus document IDs or sentences appear in this record.
- **Not a `G-05` pass & unwired by design:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; no flag, gate, or default changes.
- **Unaudited:** awaits independent D-023 clean-room audit of Step 2 before `MV-146` closes.
