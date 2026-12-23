# MV-153 step 1: Stage-1 D-161 Missing-Move Operational Check on Discovery 5-fold CV and Public OOD-01, frozen blind

> **Disclaimer (D-187, D-186, D-034, D-023, D-039, D-050, D-069, D-081, D-161, D-171, D-176):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU fits, zero LLM calls, zero network calls. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero real-data role/mark labels, model probability values, or embedding float values were read or aggregated in Step 1 (`step2_run: false`, `gpu_fits_run: 0`, `llm_calls_made: 0`, `real_scores_read: false`, `predictions_values_loaded: false`, `vector_values_loaded: false`, `labels_inspected: false`).

- **Row, rulings, and lane:** `MV-153` (`docs/todo-09-corpus.md`), `D-187` (`docs/decisions.md`), under `D-186`, `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-161`, `D-171`, `D-176`; lane `R313/A706`, pinned base `f4559b19a8231467a68bc018480255b275531d54`, frozen on 2026-12-23 (UTC).
- **Code and tests:** `experiments/d187_mv153_d161_missing_move.py` (caller: its own CLI; unwired by design in product code), `tests/test_d187_mv153_d161_missing_move.py` (synthetic fixtures only, sockets blocked, `LLAMASWAP_URL` blocked).
- **Private freeze:** `/work/embed-write/output/moves/mv153-r313/freeze.json`, SHA-256 `3267ff807c7cd687d1833f1bd11542c9d211cafaeedf105b4a8854b98c3a7a0d` (strictly `1` file in `output/moves/mv153-r313/`, `gq` lease `6f2876144c`, `cpu:2`, thread caps `2`).

## 1. Motivation and scope

Under **D-186's binding terminal pivot rule**, synthetic single-sentence within-section misplacement iteration closed after audited `MV-152` (`PR #1780`). `MV-153` (`D-187`) evaluates the remaining untested half of `docs/architecture.md` §6's Stage-1 `G-05` operational bar on the frozen **`D-161` `9`-role + `8`-mark scheme** (`MV-134` agreed teacher roles + `MV-135` 5-fold OOF on Discovery + `MV-141` production serve bundle zero-shot on Public OOD-01):

1. Whether `D-161` missing-move operational flagging clears `G-05`'s operational bar (`Precision >= 0.70`, `Recall >= 0.50`, AND `FF_clean/doc <= 1.0`) zero-shot on Public OOD-01 (`40` docs) at Discovery-OOF-frozen `tau_oof`.
2. Whether `D-161` moves + marks add size-bias-free predictive power (`Task B` `presence_macro_auc`) beyond document-centered `BGE-M3` topic (`bge_topic`) on Public OOD-01 (`all_student_eligible` `soft`), with paired `2,000`-draw whole-document cluster bootstrap `95%` CIs.

## 2. Population, isolation, structural counts, and 100% alignment (blind — zero value reads)

All counts below come exclusively from structural document/section/paragraph/sentence indices, NPZ `.npy` headers (shape/dtype only), and Public OOD `sent_ids` string keys. Zero role/mark labels, probability arrays, or embedding float values were inspected.

### Isolation (6 pairwise document-ID checks)

| Check | Count |
| --- | ---: |
| Private Discovery documents | `24` |
| Private Discovery superset documents (`mv40/freeze.json`) | `33` |
| Public OOD-01 documents | `40` |
| Locked `test_half` documents checked (`mv40/freeze.json`) | `29` |
| `MV-33` documents checked (`mv33/freeze.json`) | `7` |
| `discovery (24)` ∩ `public_ood (40)` overlap | `0` |
| `discovery (24)` ∩ `test_half (29)` overlap | `0` |
| `discovery (24)` ∩ `mv33 (7)` overlap | `0` |
| `public_ood (40)` ∩ `test_half (29)` overlap | `0` |
| `public_ood (40)` ∩ `discovery_superset (33)` overlap | `0` |
| `public_ood (40)` ∩ `mv33 (7)` overlap | `0` |

### Structural counts & sentence alignment

| Metric | Discovery CV (`24` docs) | Public OOD-01 (`40` docs) |
| --- | ---: | ---: |
| Documents | `24` | `40` |
| Sections | `327` | `259` |
| Evaluated sentences | `6,037` | `3,360` |
| Plan context sentences (`mv84/sections_compat.jsonl`) | `7,241` | — |
| Table out-of-bounds indices (`discovery_table_oob` / `public_table_oob`) | `0` | `0` |
| Stored `BGE-M3` source rows (`1,024`-dim `float32`) | `6,037` (`bge_m3_indep`) | `13,015` pool (`vectors`) |
| Exact sentence key alignment (`BGE-M3` ↔ table) | `6,037 / 6,037` (`100.0%`) | `3,360 / 3,360` (`100.0%`) |
| Student role header (shape / dtype) | `(3, 7241, 9)` `float64` | `(3360, 9)` `float32` |
| Student mark heads verified (`(…, 2)` binary softmax) | `8 / 8` | `8 / 8` |

Discovery 5-fold CV verbatim `MV-135` (`MV-84`) document folds: fold `0` (`5` docs, `1,252` sents), fold `1` (`5` docs, `1,596` sents), fold `2` (`5` docs, `917` sents), fold `3` (`4` docs, `1,252` sents), fold `4` (`5` docs, `1,020` sents).

## 3. Frozen evaluation design (protocol, five models, calibration, surfaces)

- **Substantive roles (`R = 8`, excluding `other` at index `8`, frozen `D-161`):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`.
- **Trained binary mark heads (`8`, pinned `mv141.MARKS` verified in `MV-135` and `MV-141` NPZ headers, positive probability `[:, 1]`):** `hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`, `states_own_conclusion`. *(Schema alignment note: `D-187` prose listed `epistemic_certainty`, which is not a trained head in `MV-135`/`MV-141`; `MV-153` pins the exact upstream `mv141.MARKS` schema including `states_own_conclusion`.)*
- **Perturbation & negative controls (`MV-91` Part B operational protocol):** for each eligible section with `2 <= |M(sec)| <= 7` present substantive roles (retaining `other` sentences in the section while `M(sec)` counts substantive roles `0..7`):
  - **Positive `(S_{-r}, r)`:** delete all sentences of present substantive role `r in M(sec)`, recomputing section length (`[log1p(n_sents), n_sents]`), remaining role composition (counts and rates of the other `R - 1 = 7` substantive roles + `other`), remaining `8` mark section rates, and remaining document-centered `BGE-M3` unit-normalized centroid.
  - **Negative control `(S_orig, c)`:** unperturbed section `S_orig` paired with each genuinely absent substantive role `c not in M(S_orig)`.
- **Surfaces:** primary operational surface `all_student_eligible` (`soft` probabilities from `MV-135` 5-fold OOF on Discovery and `MV-141` production serve bundle on Public OOD-01 zero-shot; `M(sec)` defined via hard argmax role membership), plus secondary `all_student_eligible` `hard` and `teacher_eligible` (`teacher`, `student_soft`, `student_hard`).
- **Five pure-NumPy L2-logistic models (deterministic Newton-IRLS primal / Schur+Woodbury dual, unpenalized intercept, `max(|grad|) <= 1e-12`, fail-closed on non-convergence):**
  1. `length_base_rate`: `2`-dim `[log1p(n_sents), n_sents]`, `λ = 1.0`.
  2. `bge_topic`: `1,026`-dim `[log1p(n_sents), n_sents, unit_norm(mean(bge_centered))]`, `λ_len = 1.0` (standardized on train), `λ_topic = 10.0` (unit-sphere dims raw).
  3. `d161_move_cooc`: `18`-dim `[log1p(n_sents), n_sents, counts_other(8), rates_other(8)]`, `λ = 1.0`.
  4. `d161_move_plus_marks`: `26`-dim `d161_move_cooc` + remaining `8` D-161 mark section rates, `λ = 1.0`.
  5. `hybrid_oof`: strictly nested inner-4-fold LOFO grid `w in {0.00, 0.05, ..., 1.00}` (smallest-`w` tie-break) maximizing inner-LOFO operational `PR-AUC` over `(1 - w) * z(bge_topic) + w * z(d161_move_plus_marks)`, fit strictly on Discovery training folds (and full Discovery 5-fold OOF for zero-shot Public OOD-01 transfer; zero Public OOD-01 peeking).
- **Discovery-OOF frozen operational calibration (`tau_oof`, zero OOD-01 peeking):** for each arm, select `tau_oof` strictly on Discovery 5-fold OOF maximizing operational Recall (`R_op`) subject to `P_op >= 0.70` and `FF_clean/doc <= 1.0` (deterministic fallback: highest-`P_op` threshold with `FF_clean/doc <= 1.0` if none clears `P_op >= 0.70`, recorded explicitly in `tau_selection_mode`). Apply full-Discovery-trained models and Discovery-frozen `tau_oof` (plus Discovery-frozen `tau_r50`, `tau_1ff`) strictly zero-shot to Public OOD-01 (`40` docs).
- **Metrics & deterministic seeds (`2,000`-draw whole-document cluster bootstrap):** operational metrics (`precision`, `recall`, `ff_clean_per_doc`, `precision_at_recall_50`, `ff_clean_per_doc_at_r50`, `max_recall_at_1ff_per_doc`, `pr_auc`, `roc_auc`), Task A `missing_pair_acc` & `missing_top1_acc`, and size-bias-free Task B `presence_macro_auc` + per-role AUCs + paired deltas (`d161_move_plus_marks - bge_topic`, `hybrid_oof - bge_topic`, `d161_move_cooc - length_base_rate`, etc.). Seeds: `153100` (Discovery operational), `153150` (Discovery Task A), `153200` (Discovery Task B), `153300` (Public operational), `153350` (Public Task A), `153400` (Public Task B).

## 4. Exhaustive frozen verdict rules (D-187 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded Public OOD-01 zero-shot `all_student_eligible` `soft` figures at Discovery-frozen `tau_oof` (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 |
| --- | --- | --- | --- |
| `missing_move_g05_operational_verdict` | `clears_g05_missing_move_bar`: any of `d161_move_cooc`, `d161_move_plus_marks`, `hybrid_oof` clears `P_op >= 0.70`, `R_op >= 0.50`, AND `FF_clean/doc <= 1.0` | `partial_operational_signal_below_g05`: not clears, AND any of those three achieves `P_op >= 0.70`, `FF_clean/doc <= 1.0`, AND `R_op >= 0.25` | `missing_move_insufficient_for_g05`: otherwise |
| `missing_move_beyond_topic_verdict` | `d161_moves_add_beyond_topic`: Task B paired `Δ_presence_macro_auc` (`hybrid_oof - bge_topic` OR `d161_move_plus_marks - bge_topic`) has 95% CI lo `> 0.0` AND point `>= 0.02` | `d161_moves_marginal_or_redundant_vs_topic`: otherwise | — |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 pure-CPU commands

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-153 verify-freeze" -- env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d187_mv153_d161_missing_move verify-freeze --out /work/embed-write/output/moves/mv153-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-153 Step 2 run" -- env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d187_mv153_d161_missing_move run --out /work/embed-write/output/moves/mv153-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-153 verify-freeze step2" -- env PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d187_mv153_d161_missing_move verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv153-r313
```

No GPU or llama-swap model is loaded (`D-089` unload N/A). An independent D-023 clean-room audit follows Step 2, then the `G-05` Gate-Readiness Brief (`[A→H]`) for the operator.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv153-r313/freeze.json`):** `3267ff807c7cd687d1833f1bd11542c9d211cafaeedf105b4a8854b98c3a7a0d`

- **Code closure (`10` files):**

```text
0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf  experiments/d112_5x_g05_operational_discovery.py
8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14  experiments/d112_missing_move_discovery.py
2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a  experiments/d112_placement_discovery.py
7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709  experiments/d112_structure_discovery.py
73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a  experiments/d119_mv122_production_checkpoint.py
58d231ca5be036cf42a61655037430306d595a4d769e44624f0fd7a909ac9e22  experiments/d171_mv141_prod_ood_check.py
cabc48213ea739802afed36213e7afa25ee9b51172d1977d466496be99f6c283  experiments/d176_mv142_d161_structure_placement.py
0054adf9b4f282b4670db49d6d13a0c5d4b71ef237c7b83995f4f2628a85acbb  experiments/d177_mv143_hybrid_placement.py
ab0b84a74a777ff324b1bd0c0c9d1c97d5c9de25389236bd0115f6cdc90dc026  experiments/d187_mv153_d161_missing_move.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`20` files):**

```text
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
732147ff3847d3e52c49443611fc06f65ef64f031ac11af7651fed9b71b9e43f  mv135/freeze.json
ac5f641aa4f62125ae321b6e36e63356562472ce6309305fcf5d9dac301bd79a  mv135/results.json
fded353a9d355e5ab582e131ca7b97938ac939bca914692ac3acd7a5c9c016b1  mv135/score/predictions.npz
6c78147f957e930fdfd9691425c10b1c7f4416abc8d44fe56096d16015b1bc5a  mv135/score/score.json
384730648863c4470fd6d1c31e6246bb9e2eec44a21a096bc884c417f8e61d94  mv141/freeze.json
50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320  mv141/predictions.npz
2ee9083c5bd2c2bc3497e015574e00b85ce44e8d11f8bd43b2df0c9c479016ad  mv141/results.json
8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7  mv141/score_meta.json
a7b6c48e6013e0352b958f44520d25e62327ebfd633a1b68c164af4ad00549ec  mv142/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a  mv84/plan.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  mv84/sections_compat.jsonl
cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566  mv84/table_compat.jsonl
538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5  mv92/freeze.json
9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939  mv92/vectors.npz
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4  ood_rd04/ood_bge_vectors.npz
```

## 7. Limits and caveats

- **LLM-built and provisional:** both Discovery and Public OOD-01 reference roles (`MV-134`) are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` 5-fold OOF and `MV-141` production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. **No person judged a sentence.**
- **Synthetic deletion proxy:** single-role deletion (`S_{-r}`) tests whether a model can detect that a present substantive role was removed from a section relative to genuinely absent roles (`S_orig, c`); it is a Stage-1 operational benchmark, not a human-judged missing-move evaluation.
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` and `MV-33` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared for `0` overlap. Zero corpus document IDs appear in this record or in tracked code/tests.
- **Zero Public OOD-01 peeking:** `hybrid_oof` weights/standardization and operational thresholds (`tau_oof`, `tau_r50`, `tau_1ff`) are fit strictly on Discovery 5-fold OOF and transferred frozen zero-shot to Public OOD-01.
