# MV-154 step 2: Refined 3-gate `states_a_limitation` definition on held-out `public.jsonl` — results

> **Disclaimer (D-188, D-189, D-167, D-162, D-161, D-034, D-023, D-050, D-069, D-081, D-089, D-102):** strictly **LLM-built and provisional**, local compute only (`$0.00` USD cloud spend). **No person judged a held-out sentence** in Step 1 or Step 2; agreement is measured between two local language models (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`), and complementarity is measured against LLM-built `MV-134` Wording-M role labels. This is **unwired by design** in product code and changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) remain completely untouched.

**Frozen verdict:** **`definition_below_agreement_bar`** (`trigger_operator_page: false`). Both readers passed all validity gates with `0` repair passes and scored `24/24` (`6/6` on `external_work_polemic`) on the synthetic rule-check suite. `Arm V2` significantly improved inter-reader agreement over `Arm V1` (`delta_kappa = +0.1462`, 95% CI `[+0.0713, +0.2216]`) and tightened the base-rate ratio (`3.8159` -> `2.3654`), but missed two primary agreement/calibration bars: `kappa(V2) = 0.5280` (`< 0.60`) and `yes_rate_ratio(V2) = 2.3654` (`> 2.0`). Per the frozen D-189 protocol, no conditional operator review page is triggered.

- **Row, rulings, and lane:** `MV-154` (`docs/todo-09-corpus.md`), `D-188` and `D-189` (`docs/decisions.md`), under `D-167`, `D-162`, `D-161`, `D-034`, `D-023`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`; lane `R313/A710`, pinned base `38fce388d7270cd87c761a2fa925f8db02042659` (merged Step 1 blind freeze PR #1785), run on 2026-12-23 (UTC).
- **Preregistration:** `docs/discovery/mv154-limitation-redef-r313.md` (audited blind prior to any Step 2 LLM call).
- **Population & basis:** `40` disjoint held-out Public OOD-01 documents (`30` arXiv = `2,520` sentences; `10` Project Gutenberg = `840` sentences; `3,360` sentences total; `259` stretches), `0` overlap with `MV-139b` (`20`), `mv136/sample.jsonl` (`40`), Discovery (`24` / `33`), locked `test_half` (`29`), and `MV-33` (`7`). Metric: Cohen's kappa (`kappa`) and paired `delta_kappa = kappa(V2) - kappa(V1)` with 95% stratified whole-document cluster bootstrap CIs (`2,000` draws, seed `154001`). Reference: inter-reader agreement between `c2.gemma-26b` and `c0.qwen3.8-27b-hq` (LLM-built), plus stored `MV-134` `table-public.jsonl` role labels (LLM-built). All gate checks evaluated on exact unrounded `Fraction` values.

## 1. Execution record, `gq` leases, D-089 unloads, and artifact SHA-256 digests

Both 3090 readers ran concurrently under separate `gq` leases (D-102), each immediately followed by its D-089 unload lease, then pure-CPU `score` and `verify-freeze --allow-step2` (offline + blocked `LLAMASWAP_URL`).

| Step | Claim | Thread cap | `gq` lease ID | Outcome |
| --- | --- | ---: | --- | --- |
| Pre-flight `verify-freeze` | `cpu:2` (`5m`) | `2` | `843d5db9a3` | `ok: true`, `files: ["freeze.json"]` |
| `read-gemma` (`c2.gemma-26b`) | `llm=c2.gemma-26b` (`25m`) | `1` | `2caf00fa27` | `exit=0` (`14m58s`); `check-v2` `24/24` ok, `v1` `548` ok / `2` split (`2` sents unanswered), `v2` `550/550` ok |
| D-089 unload `c2.gemma-26b` | `llm=c2.gemma-26b` (`1m`) | — | `4cab3e4c35` | `OK` (`exit=0`) |
| `read-qwen` (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq` (`55m`) | `1` | `4390eede3a` | `exit=0` (`28m43s`); `check-v2` `24/24` ok, `v1` `550/550` ok, `v2` `550/550` ok |
| D-089 unload `c0.qwen3.8-27b-hq` | `llm=c0.qwen3.8-27b-hq` (`1m`) | — | `596c9c0730` | `OK` (`exit=0`) |
| Pure-CPU `score` | `cpu:2` (`10m`) | `2` | `1fb1886b8b` | `exit=0`, `results.json` written |
| Post-Step-2 `verify-freeze --allow-step2` | `cpu:2` (`5m`) | `2` | `f6b3e11891` | `ok: true`, `files: ["freeze.json", "results.json", "run"]`, `table_oob: 0` |

Post-run `gq status` confirmed `llama-swap models: none loaded`.

### Private Step 2 artifact SHA-256 digests (`output/moves/mv154-r313/`)

```text
eb927c84905a09f75b9fe77f9e2b2c23f8dbf4c4501a0525e22ce09cac1d8e36  output/moves/mv154-r313/freeze.json
7abc9559bc67de5c652a23ab40ff7e93a1a807ebb97f5e901fc14ff8c5295aeb  output/moves/mv154-r313/results.json
50f33ffe5bd3ab5056b3feaf0872d4da9d68efb66d779220c01dedb429f313ee  output/moves/mv154-r313/run/check-v2-gemma.jsonl
efa76a723d6599d6f1142bb7442ee04627d317d16a59b179439abd5af40331f8  output/moves/mv154-r313/run/check-v2-qwen.jsonl
4a0e547fd4612e06145202457f8725c8965711b73239b6638077d43174b98a8c  output/moves/mv154-r313/run/v1-gemma.jsonl
45192c94d152bc4a1e0c952806e850b35d64f3aa1b105c5475c202bba58e1355  output/moves/mv154-r313/run/v1-qwen.jsonl
2add591be6fd2e326a6a9fcef15edd7ce44ce9188d94af217ebbb7cbbec04af4  output/moves/mv154-r313/run/v2-gemma.jsonl
5e776d5c9d33fa63bfc64d9ee90630a6ba9b494a359cefcc2473734025616d09  output/moves/mv154-r313/run/v2-qwen.jsonl
```

## 2. Per-`(reader, arm)` validity and 24-item synthetic rule-check

### Validity (`validity.status = "measured"`, `repaired = []`, `0` repair passes)

Bars: `answered >= 0.95`, `repeat_answered_twice >= 0.95`, `repeat_same >= 0.90`. All four cells passed.

| `(reader, arm)` | Answered | Answered share (unrounded) | Repeat answered twice | Twice share | Repeat same | Same share (unrounded) | Repairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma-V1` | `3,357 / 3,360` | `0.9991` (`0.9991071428571429`) | `353 / 353` | `1.0000` (`1.0`) | `353 / 353` | `1.0000` (`1.0`) | `0` |
| `gemma-V2` | `3,360 / 3,360` | `1.0000` (`1.0`) | `353 / 353` | `1.0000` (`1.0`) | `352 / 353` | `0.9972` (`0.9971671388101983`) | `0` |
| `qwen-V1` | `3,360 / 3,360` | `1.0000` (`1.0`) | `353 / 353` | `1.0000` (`1.0`) | `353 / 353` | `1.0000` (`1.0`) | `0` |
| `qwen-V2` | `3,360 / 3,360` | `1.0000` (`1.0`) | `353 / 353` | `1.0000` (`1.0`) | `353 / 353` | `1.0000` (`1.0`) | `0` |

### Binding 24-item synthetic rule-check on `Arm V2`

Bars: `overall >= 21/24` (`0.875`) AND `external_work_polemic >= 5/6`. Both readers passed with zero errors.

| Reader | Model | Overall (`>= 21/24`) | `external_work_polemic` (`>= 5/6`) | Wrong by kind | Pass |
| --- | --- | ---: | ---: | --- | --- |
| `gemma` | `c2.gemma-26b` | `24 / 24` (`1.0000`) | `6 / 6` (`1.0000`) | `{}` | `true` |
| `qwen` | `c0.qwen3.8-27b-hq` | `24 / 24` (`1.0000`) | `6 / 6` (`1.0000`) | `{}` | `true` |

## 3. Inter-reader agreement (`Arm V1` vs `Arm V2`) and base-rate calibration

### Agreement tables (`2,000`-draw stratified whole-document cluster bootstrap, `0` NaN draws across all slices)

| Slice | Sents | `kappa(V1)` (exact) | `V1` 95% CI | `kappa(V2)` (exact) | `V2` 95% CI | `delta_kappa` (exact) | `delta_kappa` 95% CI |
| --- | ---: | ---: | --- | ---: | --- | ---: | --- |
| **overall** (`40` docs) | `3,360` | `0.3819` (`474892/1243645`, `0.38185495056869123`) | `[0.2715, 0.4798]` | `0.5280` (`6187/11717`, `0.5280361867372194`) | `[0.4362, 0.6081]` | `+0.1462` (`2130122051/14571788465`, `0.1461812361685282`) | `[+0.0713, +0.2216]` |
| `arxiv` (`30` docs) | `2,520` | `0.4295` (`39817/92695`, `0.4295485193376126`) | `[0.3014, 0.5447]` | `0.5335` (`10447/19582`, `0.5335001532019201`) | `[0.4391, 0.6150]` | `+0.1040` (`188688171/1815153490`, `0.10395163386430753`) | `[+0.0256, +0.1868]` |
| `gutenberg` (`10` docs) | `840` | `0.1940` (`12320/63499`, `0.19401880344572356`) | `[0.0572, 0.3257]` | `0.3761` (`823/2188`, `0.37614259597806216`) | `[0.0909, 0.5328]` | `+0.1821` (`25303517/138935812`, `0.1821237925323386`) | `[-0.1634, +0.3840]` |

Contingency counts (`both_yes`, `only_gemma`, `only_qwen`, `both_no`):

| Slice | `V1` (`both_yes` / `only_gemma` / `only_qwen` / `both_no`) | `V2` (`both_yes` / `only_gemma` / `only_qwen` / `both_no`) |
| --- | --- | --- |
| **overall** | `78` / `227` / `2` / `3,050` (`3,357` paired) | `96` / `150` / `8` / `3,106` (`3,360` paired) |
| `arxiv` | `70` / `166` / `2` / `2,280` (`2,518` paired) | `92` / `137` / `8` / `2,283` (`2,520` paired) |
| `gutenberg` | `8` / `61` / `0` / `770` (`839` paired) | `4` / `13` / `0` / `823` (`840` paired) |

### Base-rate and reader calibration (`overall`)

| Arm | Gemma `yes` rate (exact) | Qwen `yes` rate (exact) | `mean_yes_rate` (exact, bar `[0.02, 0.15]`) | `yes_rate_ratio` (exact, bar `<= 2.0`) |
| --- | ---: | ---: | ---: | ---: |
| `V1` | `305/3357` (`0.0909`, `0.09085492999702115`) | `80/3360` (`0.0238`, `1/42`) | `0.0573` (`5389/93996`, `0.05733222690327248`) | `3.8159` (`4270/1119`, `3.8159070598748883`) |
| `V2` | `246/3360` (`0.0732`, `41/560`) | `104/3360` (`0.0310`, `13/420`) | `0.0521` (`5/96`, `0.052083333333333336`) | `2.3654` (`123/52`, `2.3653846153846154`) |

## 4. D-162 role complementarity (`Arm V2` vs `mv134/table-public.jsonl`)

| Metric | Value (exact / unrounded) | Frozen bar | Pass |
| --- | ---: | --- | --- |
| `both_yes` (`V2`) | `96` (`agreed_yes_a_reader_gave_no_role = 0`) | — | — |
| `beside` (agreed `V2` yes outside `MV-134` limitation role) | `21` | — | — |
| `beside_share` (`beside / both_yes`) | `0.2188` (`7/32`, `0.21875`) | `>= 0.35` | `false` |
| `beside_of_all` (`beside / 3360`) | `0.0063` (`1/160`, `0.00625`) | `>= 0.01` | `false` |
| `beside_docs` | `15` | `>= 10` | `true` |

## 5. Exhaustive frozen gate checklist and verdict

| Frozen check | Result | Observed |
| --- | --- | --- |
| `validity_ok` | `true` | all 4 cells `>= 0.997` |
| `synthetic_ok` | `true` | `24/24` and `6/6` for both readers |
| `kappa_v2_ge_0_60` | `false` | `0.5280` (`6187/11717`) |
| `delta_kappa_ge_0_10` | `true` | `+0.1462` (`2130122051/14571788465`) |
| `delta_ci_lo_gt_0` | `true` | `+0.0713` (`0.07131287548457896`) |
| `mean_yes_rate_in_range` | `true` | `0.0521` (`5/96`) in `[0.02, 0.15]` |
| `yes_rate_ratio_le_2_0` | `false` | `2.3654` (`123/52`) |
| `beside_share_ge_0_35` | `false` | `0.2188` (`7/32`) |
| `beside_of_all_ge_0_01` | `false` | `0.0063` (`1/160`) |
| `beside_docs_ge_10` | `true` | `15` |
| **`verdict`** | **`definition_below_agreement_bar`** | — |
| **`trigger_operator_page`** | **`false`** | no conditional operator review page built |

## 6. Limits, caveats, and next steps

- **Strictly LLM-built and provisional:** every reading in Step 2 was produced by local models (`c2.gemma-26b`, `c0.qwen3.8-27b-hq`) at `$0.00` USD cloud spend, and complementarity uses LLM-built `MV-134` role labels. **No person judged a held-out sentence.**
- **Unwired by design:** `experiments/d189_mv154_limitation_redef.py` has no product caller and changes no flag, gate, or default.
- **Locked data untouched:** locked private `test_half` (`29` docs) and `MV-33` (`7` docs) were never opened or inspected (`0` overlap verified in `verify-freeze --allow-step2`).
- **Diagnostic observation (no post-hoc tuning):** even when both readers score `24/24` on synthetic rule checks and `Arm V2` lifts overall kappa by `+0.1462` (with Gutenberg `only_gemma` dropping from `61` to `13`), Gemma still marks `2.37x` as many real held-out sentences `"yes"` as Qwen (`246` vs `104`, leaving `150` `only_gemma` disagreements on `Arm V2`), and `78.1%` (`75/96`) of agreed `V2` positives already fall inside the `MV-134` role label. Any follow-up revision requires an independent D-023 audit of this result and a new frozen decision/row.
