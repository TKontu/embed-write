# MV-142 step 1: Stage-1 move structure, sequence, and paragraph-placement verification on the frozen D-161 scheme, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-161, D-171, D-176):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero real-data role labels or model probability arrays were read or aggregated in Step 1 (`predictions_npz_loaded: false`, `labels_inspected: false`, `step2_run: false`).

- **Row, rulings, and lane:** `MV-142` (`docs/todo-09-corpus.md`), `D-176` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-171`; lane `R313/A668`, pinned base `197e8de1bf8981834d8f3faa1327dc900c26b4b0`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d176_mv142_d161_structure_placement.py` (caller: its own CLI; unwired by design in product code), `tests/test_d176_mv142_d161_structure_placement.py` (synthetic fixtures only, sockets blocked, `LLAMASWAP_URL` blocked).
- **Private freeze:** `/work/embed-write/output/moves/mv142-r313/freeze.json`, SHA-256 `a7b6c48e6013e0352b958f44520d25e62327ebfd633a1b68c164af4ad00549ec` (strictly `1` file in `output/moves/mv142-r313/`, lease `85d168bfa7`).

## 1. Motivation and scope

Earlier Stage-1 `G-05` precursors for move structure/sequence (`MV-83`, `experiments/d112_structure_discovery.py`) and paragraph move cohesion / planted cross-paragraph misplacement (`MV-85`, `experiments/d112_placement_discovery.py`) ran on the pre-D-161 wording and superseded `MV-76`/`MV-84` checkpoints (`MV-134` changed `1,061` of `6,037` private role targets). Now that `D-161` is frozen (`8` named roles + `other` = `9` classes) and `MV-134`, `MV-135`, and `MV-141` are audited, `MV-142` verifies whether move structure/sequence (Part A) and role-only paragraph placement (Part B) hold and transfer under the frozen `D-161` scheme on both discovery 5-fold CV and external public OOD-01.

## 2. Population, isolation, and structural counts (blind — zero label or prediction reads)

All counts below come exclusively from structural document/section/paragraph/sentence indices and fold metadata. Zero role labels, label distributions, or prediction arrays were inspected.

### Isolation (document IDs only)

| Check | Count |
| --- | ---: |
| Private discovery documents | `24` |
| Public OOD-01 documents | `40` |
| Locked `test_half` documents checked (`mv40/freeze.json`) | `29` |
| `MV-33` documents checked (`mv33/freeze.json`) | `7` |
| `discovery` ∩ `public_ood` overlap | `0` |
| `(discovery ∪ public_ood)` ∩ `test_half` overlap | `0` |
| `(discovery ∪ public_ood)` ∩ `mv33` overlap | `0` |

### Structural counts

| Metric | Discovery CV (`24` docs) | Public OOD-01 (`40` docs) |
| --- | ---: | ---: |
| Documents | `24` | `40` |
| Sections | `327` | `259` |
| Evaluated sentences | `6,037` | `3,360` |
| Plan context sentences (`mv84/sections_compat.jsonl`) | `7,241` | — |
| Raw consecutive sentence pairs (`s_t == s_{t-1} + 1`) | `5,699` | `3,101` |
| Raw within-paragraph consecutive pairs | `4,008` | `2,346` |
| Raw cross-paragraph consecutive pairs | `1,691` | `755` |
| Sections with `>= 3` frame sentences (positional thirds) | `327` | `254` |
| Raw multi-paragraph sections (`>= 2` paragraphs of `>= 2` sents) | `246` | `220` |
| Raw eligible paragraphs in multi-paragraph sections | `1,241` | `718` |

Discovery 5-fold CV verbatim `MV-135` (`MV-84`) document folds: fold `0` (`5` docs, `1,252` sents), fold `1` (`5` docs, `1,596` sents), fold `2` (`5` docs, `917` sents), fold `3` (`4` docs, `1,252` sents), fold `4` (`5` docs, `1,020` sents).

## 3. Frozen evaluation design (Part A & Part B)

- **Role vocabulary (`9` classes, frozen D-161):** `provide_background_or_context`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `compare_or_contrast`, `state_limitation_or_caveat`, `propose_or_recommend`, `other`.
- **Smoothing & bootstrap:** Laplace `alpha = 1.0`, `2,000`-draw whole-document cluster bootstrap (linear 2.5%–97.5% quantiles), fixed deterministic seeds (`142100`–`142803`).
- **Part A — Move Structure & Sequence (`MV-83` protocol):**
  - Discovery 5-fold doc-level CV (models fit on `fold != k`, evaluated on `fold == k`) and external public OOD-01 (models fit on all `24` discovery docs, evaluated on `40` public OOD-01 docs; `0` doc overlap).
  - Consecutive frame pairs (`sentence_t == sentence_{t-1} + 1` within same `(doc, section)`) with valid agreed roles; disagreed/unanswered break sequences (never bridged).
  - Metrics: full Markov bigram lift `Δ_bigram` (overall, within-paragraph, cross-paragraph), non-self transition lift `Δ_nonself` (overall, within-paragraph, cross-paragraph), within-section positional lift `Δ_pos` (`opening`/`middle`/`closing` thirds for sections with `>= 3` frame sentences) and `Δ_pos_para`, planted 1-pair different-role swap AUC/accuracy, and teacher-vs-student transfer (`Pearson r` & `Spearman ρ` on empirical log-lift transition matrix over cells with teacher count `>= 10`, fallback `>= 5` if `< 10` qualifying cells, and on the `9×3` positional profile).
- **Part B — Paragraph Move Cohesion & Planted Cross-Paragraph Misplacement (`MV-85` role-only protocol):**
  - Multi-paragraph sections (`>= 2` eligible paragraphs, each `>= 2` valid-role sentences) on both discovery CV and public OOD-01.
  - Metrics: within-section paragraph role cohesion (`delta_cohesion_cosine`, `delta_cohesion_js`, `delta_same_para`, `delta_para_ll`) and planted cross-paragraph misplacement recovery (`role_loo`: `home_pair_acc`, `home_top1_acc`, `intruder_auc`, `intruder_top1`).
  - Arms per split: teacher agreed roles, student **soft** role probabilities (`MV-135` OOF 3-seed mean on discovery; `MV-141` cleared production serve bundle on public OOD-01) on teacher-eligible sentences (primary for `placement_verdict`), student **hard** `argmax` beside it as descriptive contrast (with paired `soft_minus_hard_home_pair_acc`), plus student soft on all eligible sentences as diagnostic.

## 4. Exhaustive frozen verdict rules (D-176 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` (non-finite or missing values fail every `>` / `>=` check):

| Axis | Priority 1 | Priority 2 | Priority 3 |
| --- | --- | --- | --- |
| `structure_verdict` | `order_beyond_stickiness_holds`: both discovery CV and public OOD-01 teacher `Δ_nonself` lower `95 %` CI `> 0.0` **AND** `Δ_pos` lower `95 %` CI `> 0.0` | `stickiness_or_position_only`: `Δ_bigram` or `Δ_pos` lower `95 %` CI `> 0.0` on at least one split, but `Δ_nonself` / `Δ_pos` does not hold on both | `no_held_out_structure_detected`: otherwise |
| `placement_verdict` | `placement_holds_and_transfers`: teacher **AND** student soft `home_pair_acc` lower `95 %` CI `> 0.55` **AND** `intruder_auc` lower `95 %` CI `> 0.55` on **both** discovery CV and public OOD-01 | `teacher_only_or_partial`: teacher holds (`home_pair_acc` CI lo `> 0.55` & `intruder_auc` CI lo `> 0.55`) on at least one split, **OR** student soft transfers on at least one split | `placement_not_shown`: otherwise |
| `student_structure_transfer` | `student_preserves_structure`: teacher-vs-student transition log-lift `r >= 0.85` **AND** positional `r >= 0.90` on **both** discovery CV and public OOD-01 | `partial_student_transfer`: any of discovery CV or public OOD-01 transition `r >= 0.70` **OR** positional `r >= 0.70` | `student_loses_structure`: otherwise |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-142 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d176_mv142_d161_structure_placement verify-freeze --out /work/embed-write/output/moves/mv142-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-142 Step 2 run" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d176_mv142_d161_structure_placement run --out /work/embed-write/output/moves/mv142-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-142 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d176_mv142_d161_structure_placement verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv142-r313
```

No GPU or llama-swap model is loaded (`D-089` unload N/A). An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv142-r313/freeze.json`):** `a7b6c48e6013e0352b958f44520d25e62327ebfd633a1b68c164af4ad00549ec`

- **Code closure:**

```text
2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a  experiments/d112_placement_discovery.py
7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709  experiments/d112_structure_discovery.py
73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a  experiments/d119_mv122_production_checkpoint.py
29e9989eef99af9a1c2f1fc45b225ed075b1ae36a54c27f16f088b6b076e88dc  experiments/d159_relabel.py
cabc48213ea739802afed36213e7afa25ee9b51172d1977d466496be99f6c283  experiments/d176_mv142_d161_structure_placement.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs:**

```text
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
ac5f641aa4f62125ae321b6e36e63356562472ce6309305fcf5d9dac301bd79a  mv135/results.json
6c78147f957e930fdfd9691425c10b1c7f4416abc8d44fe56096d16015b1bc5a  mv135/score/score.json
fded353a9d355e5ab582e131ca7b97938ac939bca914692ac3acd7a5c9c016b1  mv135/score/predictions.npz
50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320  mv141/predictions.npz
2ee9083c5bd2c2bc3497e015574e00b85ce44e8d11f8bd43b2df0c9c479016ad  mv141/results.json
8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7  mv141/score_meta.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  mv84/sections_compat.jsonl
b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a  mv84/plan.json
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 7. Limits and caveats

- **LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, and student predictions come from `MV-135` OOF and `MV-141` production serve bundle. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared for `0` overlap. Zero corpus document IDs appear in this record or in tracked code/tests.
- **Role-only placement:** Part B evaluates role-only paragraph cohesion and planted cross-paragraph misplacement (`MV-85` role-only protocol); marks and lexical/embedding signals are out of scope here.
