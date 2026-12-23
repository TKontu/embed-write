# Gate G-01 & Gate G-04 Readiness Brief (`[A→H]`) — Audited Evidence Synthesis (`MV-123`, `G-01`, `OOD-04`–`09`, `D-190`)

> **Status & Disclaimer (`[A→H]`, `D-034`, `D-100`, `D-110`, `D-112`, `D-119`, `D-161`, `D-172`, `D-190`):** Prepared by an agent for the operator's `[H]` decision; **this brief decides no `[H]` item and changes no flag, gate, or default.** Every figure below is strictly **LLM-built and provisional**, drawn solely from D-023-audited tracked records (`docs/discovery/d119-mv123-test-half-one-shot-eval-results-r313.md`, `experiments/results/G-01.md`, `docs/discovery/mv135-*`, `docs/discovery/mv141-*`, `docs/discovery/d118-ood04-*`, `docs/discovery/d118-ood06-*`, `docs/discovery/ood07-*`, `docs/discovery/ood08-*`, `docs/discovery/g05-gate-readiness-brief-r313.md`, `docs/gate-readiness-brief-r313.md`, `docs/todo-01-experiments.md`, `docs/todo-09-corpus.md`, `docs/decisions.md`). **No expert or operator judged a label in `MV-123` or `OOD-04`–`08`.** Nothing here is a **`G-01` or `G-04` pass** (`0` of `12` gates read `passed`). All experiment harnesses are **unwired by design**. Cloud spend on `MV-123` and `OOD-06`–`08`: **`$0.00` USD**. Zero private corpus text, sentences, headings, or corpus document IDs/stems appear in this document.

---

## Executive Summary

Following operator ruling **`D-190`** (Option B + Option C1, 2026-12-23), the one-shot locked private `test_half` evaluation **`MV-123` Step 2** (`PR #1790`, D-023 clean-room audited `ready`, `0/0/0`) has completed at `$0.00` USD cloud spend on the `MV-135`/`MV-141`-cleared `D-161` production serve bundle (`bundle_sha256: 0ac18493…`, `9/9` heads). Together with the existing audited redundancy transfer line (`OOD-04`, `OOD-06`, `OOD-07`, `OOD-08`, `OOD-09`) and `experiments/results/G-01.md`, this brief synthesizes the evidence needed for the operator's `[H]` decisions on **Gate `G-01`** and **Gate `G-04`**:

1. **Headline `MV-123` Step 2 locked `test_half` result (`29` private docs, `603` sections, `2,074` planned sentences, `97.35%` dual-reader coverage, `0` isolation overlap, `$0.00` USD; **`read_sentences_score_higher = false`**):**
   - **`reader_agreement_verdict = ood_teachers_reliable`** (`reader_role_kappa = 0.6082 [0.5615, 0.6534]`, `outside_rate = 0.0359`).
   - **`role_verdict = strong_ood_generalization`** (`role_kappa = 0.7460 [0.7008, 0.7888]`, unfiltered `error = 0.2107 [0.1740, 0.2498] <= 0.30`; frozen role cutoff `tau = 0.7302`, `T = 1.7188`: `coverage = 0.5408 [0.4970, 0.5869]`, **`error_accepted = 0.0645 [0.0434, 0.0900]`**).
   - **`marks_verdict = all_7_passing_marks_generalize`** (all `7` kept `PASSING_MARKS` κ @ `0.50` in `0.7738`–`0.9212`, error @ `0.50` in `0.0168`–`0.0681 <= 0.10`; `states_own_conclusion` = `0.7953 [0.7523, 0.8304]`, error `0.0988` @ `0.50` / `0.1005` @ bundle `0.450`, `+0.0005` above `0.10` at the bundle threshold).
   - **`read_minus_unread` exposure check:** `read_sentences_score_higher = false` (model role κ `-0.0690 [-0.1321, +0.0000]`, reader role κ `+0.0066 [-0.0738, +0.0974]`). `unread_verdicts` (`n = 677`, `451` agreed roles; **no summary reads `unread_verdicts`**) yield the same three verdicts with `read_sentences_score_higher = false`.
2. **Gate `G-01` readiness:** `experiments/results/G-01.md` still reads **`run, not passed`** (two provisional detectors from the earlier epistemic-dimension framing; `attribution_frame` T3 failed, `general_particular` T3 passed with low reader κ `0.103`, T4 undecided `10/10`), and the gate table still lists `G-01` as blocking Track R. Under `D-039` and `D-161`, the project refocused on the frozen `8`-role + `7`-mark + `states_own_conclusion` move-and-mark scheme, which `MV-123` now validates on locked private `test_half`. An `[H]` ruling is needed to settle `G-01`'s disposition (or explicitly allow `G-04`/`G-03`/`G-05` to proceed formally while `G-01` stays provisional).
3. **Gate `G-04` readiness (`Is the fast layer close enough to the slow layer?`):**
   - **Moves & marks (`G-04.1`, `G-04.2`, `G-04.4`):** `MV-123` unfiltered role disagreement `21.07%` (`0.2107`) falls in `G-04`'s proposed `10%–30%` band ("show only above a confidence cutoff"), and the frozen cutoff `tau = 0.7302` accepts `54.08%` of agreed roles at **`6.45%` error (`<= 10%`)**; all `7` kept marks clear `<= 10%` error at `0.50` (and at bundle thresholds).
   - **Redundancy (`OOD-04`, `OOD-06`, `OOD-07`, `OOD-08`, `OOD-09`):** The private zero-shot NLI cutoff `5.5625` transfers unchanged to `40` public documents (`OOD-06`: `459/480` paraphrases, `100/108` recap, `233/240` topical; prose recap unmeasured) and to unseen paraphrasers (`OOD-07`: Gemma recall `0.9375`; Granite `0.9079` beside without a reading), and `OOD-08`/`OOD-09` confirmed the fast score alone (`bal_acc = 0.9635`) matches the uncertain-band slow verifier (`0.9615`).
   - **Remaining `[H]` items for `G-04`:** confirm the `G-04` visibility policy (`<=10%` / `10–30%` cutoff / `>30%` hide), clarify how `G-04.3` ("accuracy against expert labels") reads under `D-100`, and decide on `G-04.5` (`~50` redundancy flags operator audit page on `doc-review`, noting `LP-27` template pin status) + `G-04.6` verdict.

---

## 1. Audited `MV-123` Step 2 Evidence (`test_half` One-Shot, `PR #1790`)

`MV-123` Step 2 (`R313/A712`, `PR #1790`, merge `9ab3782b`, 2026-12-23) executed the frozen `v4` one-shot evaluation (`freeze_sha256: 61a22b2c…`) authorized by **`D-190` Option B** on the `MV-135`/`MV-141`-cleared production serve bundle (`bundle_sha256: 0ac18493…`, `9/9` heads, frozen `role_accept_tau = 0.7302`, `T = 1.7188`). Independent D-023 clean-room audit passed **`ready`** (`0/0/0`, `issuecomment-8006989635`: `1,666/1,667` clean-room `evaluate` leaves bitwise-exact with `0` non-lease diffs, `857/857` markdown parity checks exact, `16/16` artifact digests verified, `0` privacy/secret hits, `0` isolation overlaps, `i9_violations = 0`, `$0.00` USD, both `llama-swap` models unloaded cleanly per `D-089`).

### 1.1 Verdicts (Always Quoted with `read_sentences_score_higher = false`)

| Verdict block | `reader_agreement_verdict` | `role_verdict` | `marks_verdict` | `read_sentences_score_higher` | Agreed roles (`n`) |
| --- | --- | --- | --- | :---: | ---: |
| **`primary`** (official; `n = 2,074`, `29` docs) | **`ood_teachers_reliable`** | **`strong_ood_generalization`** | **`all_7_passing_marks_generalize`** | **`false`** | `1,348` |
| `unread_by_mv42` (`unread_verdicts`; `n = 677`, `14` docs; **no summary reads**) | `ood_teachers_reliable` | `strong_ood_generalization` | `all_7_passing_marks_generalize` | **`false`** | `451` |

- **Primary basis (`read_sentences_score_higher = false`):** `29` private `test_half` documents, `603` sections (`0` left out), `2,074` planned sentences, `97.35%` (`0.9735 >= 0.95`) dual-reader coverage (`c0.gemma-26b` + `c2.qwen3.8-27b-hq`), `0` document/section/unit overlap against `353` `MV-135` training units, `i9_violations = 0`.
  - **Reader agreement:** `reader_role_kappa = 0.6082 [0.5615, 0.6534]` (CI lower bound `>= 0.50`), `outside_rate = 0.0359` (`<= 0.15`).
  - **Role head:** `role_kappa = 0.7460 [0.7008, 0.7888]` (CI lower bound `>= 0.60`), unfiltered `error = 0.2107 [0.1740, 0.2498]` (`<= 0.30`); at frozen cutoff `tau = 0.7302`, `T = 1.7188`: `coverage = 0.5408 [0.4970, 0.5869]` (`0.4402` of all sentences), **`error_accepted = 0.0645 [0.0434, 0.0900]`**.
  - **Mark heads:** all `7` kept `PASSING_MARKS` exceed `0.60` κ at `0.50` (range **`0.7738`–`0.9212`**) and stay well below the `0.10` error bar at both `0.50` (`0.0168`–`0.0681`) and bundle thresholds (`0.0176`–`0.0658`). The 8th trained mark, `states_own_conclusion`, reaches κ **`0.7953 [0.7523, 0.8304]`** with `error = 0.0988 [0.0798, 0.1193]` at `0.50` (`<= 0.10`) and **`0.1005 [0.0786, 0.1232]`** at bundle threshold `0.450` (**`+0.0005` above `0.10` residual** at the bundle threshold).
- **Exposure check (`read_minus_unread`):** `test_half` was never used to train or calibrate `MV-135`, but it is not an unread split: `MV-42` had two cloud models label `2,502` of its sentences and `MV-63` diagnosed those readings when the `D-112` schemes were written (`1,397` of `primary`'s `2,074` planned sentences are `read_by_mv42`; `677` are `unread_by_mv42`, of which `202` stood in sections shown to `MV-42` as context). On `2,000` whole-document bootstrap draws:
  - Model `role` κ (`read` `0.7218` minus `unread` `0.7908`): **`-0.0690 [-0.1321, +0.0000]`**.
  - Reader-to-reader `role` κ (`read` `0.6090` minus `unread` `0.6024`): **`+0.0066 [-0.0738, +0.0974]`**.
  - Neither CI lower bound exceeds `0`, so **`read_sentences_score_higher = false`** (differences under `~0.06` cannot be detected, so `false` does not prove zero effect).
- **`unread_verdicts` (`n = 677`, `14` docs, `451` agreed roles; no summary reads `unread_verdicts`):** Same three verdicts (`ood_teachers_reliable`, `strong_ood_generalization`, `all_7_passing_marks_generalize`), `read_sentences_score_higher = false`, `role_kappa = 0.7908 [0.7239, 0.8419]`, unfiltered `error = 0.1685`, frozen cutoff `coverage = 0.5787`, `error_accepted = 0.0575`, `7` kept marks κ @ `0.50` in `0.6911`–`0.9267`, `states_own_conclusion` κ `0.7684` (error `0.0882` @ `0.50` / `0.0935` @ `0.450`). Excluding the `3` `MV-33`-overlapping documents (`primary_without_mv33_documents`, `26` docs, `1,892` sentences) yields `role_kappa = 0.7575 [0.7105, 0.8000]`, cutoff `coverage = 0.5507`, `error_accepted = 0.0609`.

### 1.2 Cross-Population Comparison (`MV-135` vs `MV-141` vs `MV-123`)

> **Population-difference caveat:** The three populations below differ (`24`-doc private Discovery 5-fold CV means of 3 seeds vs `40`-doc Public OOD-01 single checkpoint vs `29`-doc private `test_half` single checkpoint, where `test_half` was partially read by `MV-42`/`MV-63`). A difference between columns is **not** a measured gain or loss.

| Quantity | `MV-135` Step 2 (Discovery CV) | `MV-141` (Public OOD-01) | `MV-123` Step 2 (Private `test_half` `primary`) |
| --- | --- | --- | --- |
| Population & model | `24` private discovery docs, `4,165` agreed roles; 5-fold CV mean of `3` seeds (`15` models, incl. `2` collapsed folds) | `40` public docs (`30` arXiv + `10` Gutenberg), `2,283` agreed roles; single `MV-135` prod bundle (`seed 135101`) | `29` private `test_half` docs (`603` secs, `2,074` planned, `1,348` agreed roles; partially read by `MV-42`/`MV-63`); same single `MV-135` prod bundle |
| `read_sentences_score_higher` | n/a | n/a | **`false`** (`model -0.0690 [-0.1321, +0.0000]`, `reader +0.0066 [-0.0738, +0.0974]`) |
| Model `role` κ [95% CI] | `0.7268` `[0.6818, 0.7570]` | `0.7233` `[0.6974, 0.7482]` | **`0.7460`** `[0.7008, 0.7888]` |
| Unfiltered `role` error | — | `0.2339` | **`0.2107`** `[0.1740, 0.2498]` (`<= 0.30`) |
| Cutoff `coverage_agreed` (`tau = 0.7302`) | `0.5203` (nested OOF, prod bundle) | `0.5050` `[0.4736, 0.5340]` | **`0.5408`** `[0.4970, 0.5869]` |
| Cutoff `error_accepted` (`tau = 0.7302`) | `0.1032` (nested OOF, prod bundle) | `0.0781` `[0.0619, 0.0952]` | **`0.0645`** `[0.0434, 0.0900]` |
| `7` kept `PASSING_MARKS` κ range | `0.7691`–`0.9256` (`@ 0.50`) | `0.7575`–`0.9217` (bundle thr) | **`0.7738`–`0.9212`** (`@ 0.50`; `0.7784`–`0.9275` @ bundle thr) |
| `states_own_conclusion` κ | `0.8162` `[0.7774, 0.8411]` | `0.8291` `[0.7970, 0.8568]` (F1 `0.8817`) | **`0.7953`** `[0.7523, 0.8304]` (`err 0.0988 @ 0.50` / `0.1005 @ 0.450`) |

---

## 2. Gate `G-01` Readiness (`experiments/results/G-01.md` & `D-039`/`D-161`)

- **Current registry status (`docs/todo.md`, `experiments/results/G-01.md`):** `G-01` reads **`run, not passed`** (`provisionally passed` by `experiments.gates.g01.gate_reading`, LLM-built, no expert judgment) and is listed as blocking Track R (`G-03`–`G-08` and `G-12`).
- **What `experiments/results/G-01.md` measured (earlier epistemic-dimension framing, 2026-12-06):** Two detectors on sentence list v3 (`40,766` sentences):
  - `attribution_frame`: T1 pass (`0.759`, min rival `0.7139`), T2 pass (`distinct`), **T3 FAIL** (`minimax 0.40`, `deepseek 0.2667` vs `>= 2/3` bar), T4 undecided (`10/10`) → stays **provisional detector**.
  - `general_particular`: T1 pass (`0.7262`, min rival `0.7059`), T2 pass (`distinct`), T3 pass (`minimax 0.90` vs `0.5333` control, `deepseek 0.80` vs `0.4333` control; lift `0.367`, low inter-reader κ `0.103`), T4 undecided (`10/10`) → stays **provisional detector**.
- **How `D-039`, `D-161`, and `MV-123` relate to `G-01`:**
  - `D-039` refocused the project on **moves, structure, and placement first**, keeping the epistemic-grounds detector second.
  - `D-161` froze the move-and-mark scheme (`8` roles in wording M, `7` trained marks, `states_own_conclusion`, and `epistemic_certainty` as a word list).
  - `MV-123` Step 2 now supplies the strongest private-corpus reliability and transfer check on that frozen scheme (`reader_role_kappa = 0.6082`, `outside_rate = 0.0359 <= 0.15`, student `role_kappa = 0.7460`, all `7` kept marks `0.7738`–`0.9212`, `read_sentences_score_higher = false`), though still strictly LLM-built with `0` expert labels (`G-01`'s original `todo-01-experiments.md` proposed bar calls for expert vs model κ `>= 0.6`, expert self-agreement κ `>= 0.7`, `other <= 15%`, while `D-100` reframed expert labels as a `~60%` touchpoint rather than ground truth).
- **What `[H]` decision is needed:** `docs/gate-readiness-brief-r313.md` already flagged that the records do not settle whether formal runs of `G-03`–`G-08` may precede `G-01` passing. The operator needs to decide whether to (i) keep `G-01` as provisional (`run, not passed`) while explicitly **unblocking formal `G-04`/`G-03`/`G-05` runs**, or (ii) **settle `G-01` provisionally** on `G-01.md` + `MV-123` (under `D-039`/`D-100`/`D-161`).

---

## 3. Gate `G-04` Readiness (`Is the fast layer close enough to the slow layer?`)

### 3.1 Moves & Marks (`G-04.1`, `G-04.2`, `G-04.4`)

`docs/todo-01-experiments.md` proposes a three-band visibility policy for `G-04`:
- Disagreement `<= 10%`: show provisional results immediately.
- Disagreement `10%–30%`: show only above a confidence cutoff.
- Disagreement `> 30%`: hide until confirmed.

Across all three populations (and now confirmed on locked private `test_half` in `MV-123`), the fast `ModernBERT-large` move-and-mark serve bundle maps cleanly onto this policy:
- **Role head (`G-04.2`, `G-04.4`):** Unfiltered fast-vs-slow role disagreement on locked private `test_half` is **`21.07%`** (`0.2107 [0.1740, 0.2498]`, matching `MV-90`'s `21.45%` on Discovery and `MV-141`'s `23.39%` on Public OOD-01) — squarely inside the **`10%–30%` ("show only above a confidence cutoff")** band. Applying the frozen confidence cutoff `tau = 0.7302` (`T = 1.7188`, fitted on Discovery OOF, never refit on `test_half`) accepts **`54.08%`** (`[0.4970, 0.5869]`) of agreed roles (`44.02%` of all planned sentences) at **`6.45%` error (`[0.0434, 0.0900] <= 10%`)**, and improves NLL (`0.6740 -> 0.6318`) and ECE (`0.0621 -> 0.0573`).
- **Mark heads (`G-04.2`):** All `7` kept `PASSING_MARKS` clear **`<= 10%` error** unconditionally at both `0.50` (`1.68%`–`6.81%`) and bundle thresholds (`1.76%`–`6.58%`), placing them in the `<= 10%` ("show provisional results immediately") band. `states_own_conclusion` is borderline at the `10%` edge (`9.88%` error at `0.50`, `10.05%` at bundle threshold `0.450`, `+0.0005` residual).

### 3.2 Redundancy (`OOD-04`, `OOD-06`, `OOD-07`, `OOD-08`, `OOD-09`)

All redundancy checks below are D-023-audited, `$0.00` USD cloud spend on `OOD-06`–`08`, LLM-built and provisional, with `test_half` untouched:

| Row | Scope & Population | Audited Result | Caveat / Limit |
| --- | --- | --- | --- |
| **`OOD-04`** | Zero-shot `deberta_nli_bidir_min` on `40` public docs (`828` pairs: `480` paraphrases, `108` recap, `240` topical) | Strong ranking transfer (`ROC-AUC = 0.989`; refit `bal_acc = 0.9528`) | Cut-offs refit on public labels; audit marked transfer-only reading partial |
| **`OOD-06`** | Private Discovery (`MV-117`) zero-shot NLI cut-off **`5.5625`** applied unchanged (`0` refit) to `OOD-04`'s `40` public docs | **`cutoff_transfers`**: paraphrase recall **`0.9563`** (`459/480`, `[0.9333, 0.9750]`), recap specificity **`0.9259`** (`100/108`, `[0.8241, 0.9917]`; arXiv `93/96 = 0.9688`), topical specificity **`0.9708`** (`233/240`, `[0.9458, 0.9917]`) | Same Qwen paraphrasers; **prose recap unmeasured** (`12` pairs in `2` Gutenberg docs, `7/12 = 0.5833`, `5` identical sentences) |
| **`OOD-07`** | Unchanged cut-off **`5.5625`** on paraphrases by unseen model families (`40` public docs, `240` sentences) | **"the cut-off holds"** on Gemma (`c2.gemma-26b`): recall **`0.9375`** (`225/240`, `[0.9000, 0.9708]`, `Δ vs Qwen = -0.01875 [-0.0500, +0.0125]`); Granite (`c2.granite-4.1-30b`, beside without a reading): **`0.9079`** (`217/239`, `Δ = -0.0481 [-0.0816, -0.0126]`) | Writer-produced repetition and prose recap remain unmeasured; Granite lower than Qwen |
| **`OOD-08`** | Fast score alone (`F`, `>= 5.5625`) vs uncertain-band slow local LLM verifier (`B`, Gemma on `55` band pairs; `720` public pairs) | **"no gain shown" (D-164 end d)**: `F` balanced accuracy **`0.9635`** (`[0.9500, 0.9760]`) vs `B` **`0.9615`** (`[0.9479, 0.9750]`), `B - F = -0.0021 [-0.0146, +0.0115]` | `11` of `28` `F` errors fell in the band; small gains `< ~0.013` could be missed |
| **`OOD-09`** | Code alignment (`PR #1724`) | `analysis/redundancy_recap.py` defaults to fast score alone (`0.5` mapping raw `5.5625`) unless a caller names a band | Unwired until `G-04` passes |

### 3.3 Remaining `[H]` Items Blocking a Formal `G-04` Verdict

1. **Visibility policy confirmation (`G-04` threshold / `G-04.6`):** Confirm the proposed `<= 10%` / `10%–30%` confidence-cutoff / `> 30%` hide policy (and whether `states_own_conclusion`'s `0.1005` error at bundle threshold `0.450` vs `0.0988` at `0.50` uses threshold `0.50` or a confidence cutoff).
2. **`G-04.3` clarification under `D-100`:** `G-04.3` asks for "Accuracy of each layer against expert labels", whereas `D-100` rules that a person's marks are a `~60%` certainty touchpoint rather than ground truth. The operator must decide whether `G-04.3` is waived/reframed as a `D-100` touchpoint (or satisfied by existing/planned operator review pages) rather than a large expert-labelled test set.
3. **`G-04.5` redundancy precision audit (`[H]`, ~50 flags):** Requires an operator review page of `~50` real-corpus (or public-corpus) redundancy flags built on `/work/reviewserver/templates/doc-review/` (`D-079`, `D-080`). **Prerequisite note (`LP-27`):** `docs/todo-01-experiments.md` row `LP-27` (`[ ]`) notes that existing `doc-review` page builders still pin the pre-repair template hash (`4ae06ca1…`) rather than the repaired template (`12e7cfe80738…`, `D-153` item 3), so moving the builder's template pin (`LP-27`) is required before building the `G-04.5` page.
4. **Formal gate runner & `experiments/results/G-04.md` (`G-04.6`):** No `experiments/gates/g04.py` runner exists yet; once policy, `G-04.3`, and `G-04.5` are settled, a small frozen gate-aggregation run writes `experiments/results/G-04.md` for the operator's `G-04.6` verdict.

---

## 4. Explicit Basis, Isolation, and Caveats

- **Strictly LLM-built and provisional:** Reference labels in `MV-123` (`c0.gemma-26b` + `c2.qwen3.8-27b-hq`), `MV-135`/`MV-141` (`MV-134` dual local readers), and `OOD-04`–`08` (local-LLM paraphrases + rule-assumed section-type negatives) are machine-made. **No expert or operator judged a label in `MV-123` or `OOD-04`–`08`.**
- **Not a `G-01` or `G-04` pass:** `0` of `12` gates read `passed`. No product flag, gate status, or default has changed; all harnesses are unwired by design.
- **`test_half` exposure caveat:** `MV-123` is a one-shot evaluation on locked `test_half` (`29` docs, `0` training/calibration overlap), but `test_half` was partially read by `MV-42`/`MV-63`. Always read `MV-123` verdicts alongside **`read_sentences_score_higher = false`** (`model -0.0690 [-0.1321, +0.0000]`, `reader +0.0066 [-0.0738, +0.0974]`), noting that effects `< ~0.06` cannot be detected and `unread_verdicts` (`n = 677`) are reported beside `primary` without governing any summary.
- **Redundancy limits:** Prose recap specificity (`12` pairs in `2` Gutenberg docs) and real writer-produced repetitions remain unmeasured until `G-04.5`.
- **Zero cloud spend:** `MV-123` Step 2 and `OOD-06`–`08` ran locally at **`$0.00` USD**.

---

## 5. Concrete `[H]` Decision Options for the Operator

The agent prepares this synthesis and decides no `[H]` item. Recommended next path (for operator decision): **Option A + Option B (keep `G-01` provisional while unblocking `G-04`/`G-05`, or settle `G-01` provisionally)**. The operator may choose one option, combine compatible options, or direct another course:

- **Option A — Formalize `G-04` now (recommended):**
  1. Confirm `G-04`'s proposed visibility policy (`<= 10%` immediate, `10%–30%` confidence cutoff, `> 30%` hide; and whether `states_own_conclusion` uses `0.50` where error is `0.0988 <= 0.10` or a cutoff).
  2. Clarify `G-04.3` under `D-100` (e.g., treat `G-04.3` as a `D-100` touchpoint rather than a large expert ground-truth test set).
  3. Authorize updating the `doc-review` template pin (`LP-27`) and building the `G-04.5` `~50`-flag redundancy precision review page (`D-079`, `D-080`) for operator inspection, followed by writing `experiments/results/G-04.md` for operator verdict `G-04.6`.
- **Option B — Settle `G-01` disposition:**
  Choose between:
  - **B1 (keep `G-01` provisional, unblock downstream formal gates):** Leave `experiments/results/G-01.md` as `run, not passed` (provisional) for the older epistemic-dimension detectors, and record a decision explicitly unblocking formal `G-04`, `G-03`, and `G-05` runs under the `D-039`/`D-161` move-and-mark scheme.
  - **B2 (pass `G-01` provisionally):** Record an operator ruling settling `G-01` provisionally on `experiments/results/G-01.md` + `MV-123` (`D-039`/`D-100`/`D-161`) so Track R is formally unblocked.
- **Option C — Also formalize `G-05` (under `D-190` Option C1) or `G-03`:**
  - **C1 (`G-05`):** Alongside `G-04`, advance `G-05` under the re-scoped `D-190` Option C1 bar (`P >= 0.80`, `FF <= 0.50/doc`, conservative `R ~ 0.14–0.28`) toward `G-05.3` (`20` real-draft flags review page) and `G-05.4`.
  - **C2 (`G-03`):** Name the `G-03` general-purpose baseline (e.g., `BGE-M3` per `MV-92`/`BM-06`–`09`/`MV-137`) and authorize a formal `G-03` verdict run.
- **Option D — Hold:**
  Take no formal gate action now; keep all `12` gates open and await further operator direction.

---

## 6. Provenance Index (Tracked Records Only)

- **Decisions:** `docs/decisions.md` — `D-039` (moves/structure first), `D-100` (`~60%` touchpoint), `D-110` (provisional track), `D-112` (expanded scheme), `D-119` (`MV-122`/`MV-123`), `D-153` (template repair), `D-161` (frozen scheme), `D-164` (`OOD-08`/`OOD-09`), `D-171` (`MV-141`), `D-172` (`MV-123` rebuild), `D-190` (`MV-123` Step 2 + `G-05` Option C1).
- **Audited results & briefs:** `docs/discovery/d119-mv123-test-half-one-shot-eval-results-r313.md`, `experiments/results/G-01.md`, `docs/discovery/mv135-retrain-results-r313.md`, `docs/discovery/mv141-prod-ood-check-results-r313.md`, `docs/discovery/d118-ood04-redundancy-generalization-results-r313.md`, `docs/discovery/d118-ood06-cutoff-transfer-results-r313.md`, `docs/discovery/ood07-new-paraphraser-results-r313.md`, `docs/discovery/ood08-uncertain-band-results-r313.md`, `docs/discovery/g05-gate-readiness-brief-r313.md`, `docs/gate-readiness-brief-r313.md`.
- **Backlog & gate definitions:** `docs/todo-01-experiments.md` (`G-01`, `G-03`, `G-04`, `G-05`, `OOD-04`–`09`, `LP-27`), `docs/todo-09-corpus.md` (`MV-123`, `MV-135`, `MV-141`).
