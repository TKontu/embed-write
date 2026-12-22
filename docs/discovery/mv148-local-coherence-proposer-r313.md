# MV-148 step 1: Stage-1 fast-layer local-neighbor coherence + paragraph-centroid cross-paragraph misplacement flagging and two-layer proposer ceiling on Discovery CV and Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-177, D-178, D-179, D-180, D-181, D-182):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls, zero neural retraining. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero real-data role/mark labels, model probability values, embedding float values, or baseline metrics were read or aggregated in Step 1 (`predictions_values_loaded: false`, `vector_values_loaded: false`, `labels_inspected: false`, `step2_run: false`).

- **Row, rulings, and lane:** `MV-148` (`docs/todo-09-corpus.md`), `D-182` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-176`, `D-177`, `D-178`, `D-179`, `D-180`, `D-181`; lane `R313/A686`, pinned base `acf6184671534f7b1498bcd28147178891773dcf`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d182_mv148_local_coherence_proposer.py` (caller: its own CLI; unwired by design in product code), `tests/test_d182_mv148_local_coherence_proposer.py` (synthetic fixtures only, sockets blocked, `LLAMASWAP_URL` blocked).
- **Private freeze:** `/work/embed-write/output/moves/mv148-r313/freeze.json`, SHA-256 `a7274b49af69ba96fda0feff643bc6cb6a16cef8707649c29645943f4c468657` (strictly `1` file in `output/moves/mv148-r313/`, lease `32fb48201b`).

## 1. Motivation and scope

Audited `MV-147` (`PR #1762`, merge `1d31d24a`, `both_verifiers_valid`, `two_layer_insufficient_for_g05`) showed that focused slow verification clears `G-05` precision (`0.8077`) and clean-section false-flag (`0.0750`) bars, but `MV-145`'s bag-of-sentences fast proposer (`5` paragraph-centroid features, zero local-neighbor coherence features) caps top-2 proposer recall at `54.70%` (`99/181`) on Public OOD-01. `MV-148` tests whether adding `5` purely fast **local-neighbor coherence features** computed from the pinned document-centered `BGE-M3` embeddings and frozen `D-161` `9`-head role+mark predictions (`10` features total, exact `MV-145` `5`-fold OOF L2 logistic regression `C in {0.1, 1.0, 10.0}` on Discovery CV and frozen transfer to Public OOD-01) improves:

1. Operational `G-05` cross-paragraph misplacement flagging (`PR-AUC`, `ROC-AUC`, `funnel_recall_at_20pct`, OOF-calibrated `P@R50`, `R@R50`, `FF/doc@R50`, `P@1FF`, `R@1FF`, `FF/doc@1FF`) on Discovery CV (`24` docs) and Public OOD-01 (`40` docs); and
2. Two-layer proposer recall ceilings (`top1_recall_ceiling` through `top4_recall_ceiling`) on the exact `181` Public OOD-01 perturbed sections and deterministic insertion slots pinned in `output/moves/mv146-r313/freeze.json` (100% like-for-like with `MV-147`), plus descriptive ceilings on Discovery CV (`191` perturbed sections).

## 2. Population, isolation, structural counts, and 100% alignment (blind — zero value reads)

All counts below come exclusively from structural document/section/paragraph/sentence indices, NPZ `.npy` headers (shape/dtype only), Public OOD `sent_ids` string keys, and structural insertion-slot counts in `mv146/freeze.json`. Zero role/mark labels, probability arrays, embedding float values, or baseline metrics were inspected.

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

### Structural counts & sentence alignment

| Metric | Discovery CV (`24` docs) | Public OOD-01 (`40` docs) |
| --- | ---: | ---: |
| Documents | `24` | `40` |
| Sections | `327` | `259` |
| Evaluated sentences | `6,037` | `3,360` |
| Plan context sentences (`mv84/sections_compat.jsonl`) | `7,241` | — |
| Raw multi-paragraph sections (`>= 2` paras of `>= 2` sents) | `246` | `220` |
| Raw eligible paragraphs in multi-paragraph sections | `1,241` | `718` |
| Pinned `MV-146` perturbed sections (`start` / `middle` / `end`) | — | `181` (`28` / `128` / `25`) |
| Stored `BGE-M3` source rows (`1,024`-dim `float32`) | `6,037` (`bge_m3_indep`) | `13,015` pool (`vectors`) |
| Exact sentence key alignment (`BGE-M3` ↔ table) | `6,037 / 6,037` (`100.0%`) | `3,360 / 3,360` (`100.0%`) |
| Student role header (shape / dtype) | `(3, 7241, 9)` `float64` | `(3360, 9)` `float32` |
| Student mark heads verified (`(…, 2)` binary softmax) | `8 / 8` | `8 / 8` |

Discovery 5-fold CV verbatim `MV-135` (`MV-84`) document folds: fold `0` (`5` docs, `1,252` sents), fold `1` (`5` docs, `1,596` sents), fold `2` (`5` docs, `917` sents), fold `3` (`4` docs, `1,252` sents), fold `4` (`5` docs, `1,020` sents).

In Step 2, all arms evaluate on the exact `MV-142`–`MV-145` Part B teacher-agreed eligible multi-paragraph sections (`rec["role"] is not None`):
- **Discovery CV:** `24` docs / `191` eligible sections / `897` paragraphs / `3,157` sentences (`191` planted positives + `2,966` unperturbed negatives).
- **Public OOD-01:** `40` docs / `181` eligible sections / `506` paragraphs / `1,657` sentences (`181` planted positives + `1,476` unperturbed negatives).

## 3. Frozen evaluation design (perturbed sequences, 10 features, 3 arms, bootstrap)

- **Role vocabulary (`9` classes, frozen D-161):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, `other`.
- **Mark heads (`8` frozen D-161 trained binary marks, positive probability `[:, 1]`):** `hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`, `states_own_conclusion`.
- **Perturbed section sequence construction (exact deterministic insertion slots):**
  - **Discovery CV (`191` eligible sections):** deterministically draw `1` cross-paragraph relocation `(p_src, intr_idx, p_dest, insert_slot)` per eligible section (seed `148101`), removing the planted intruder from `p_src` and inserting it at `insert_slot` in `p_dest` so every sentence has well-defined immediate same-paragraph neighbors without leaking the intruder into `p_src`.
  - **Public OOD-01 (`181` eligible sections):** use the exact perturbed sections and insertion slots pinned in `output/moves/mv146-r313/freeze.json` (`28` `start`, `128` `middle`, `25` `end`), preserving exact perturbed `display_sent_idx` order (100% like-for-like with `MV-147`).
- **Ten features (evaluated blindly in perturbed section order):**
  - **Baseline `5` (`MV-145` exact):** `bge_centered_margin`, `bge_centered_own_sim`, `bge_centered_margin_sec_z`, `d161_margin`, `d161_own_sim`.
  - **New `5` local-neighbor coherence features (deterministic boundary handling):**
    1. `local_neighbor_sim`: mean cosine similarity of document-centered `BGE-M3` `s_i` to its immediate same-paragraph neighbors (`s_{i-1}` and/or `s_{i+1}`; single neighbor at paragraph start/end; `0.0` if singleton).
    2. `local_neighbor_sim_sec_z`: within-section z-score of `local_neighbor_sim` (`0.0` if section std `<= 1e-12`).
    3. `local_bridge_drop`: for interior sentences (`has_left` and `has_right`), `cos(s_{i-1}, s_{i+1}) - mean(cos(s_i, s_{i-1}), cos(s_i, s_{i+1}))`; `0.0` at paragraph boundaries or singletons.
    4. `local_best_other_neighbor_margin`: `max_{p != curr} max_{u in p} cos(s_i, u) - local_neighbor_sim`.
    5. `d161_neighbor_sim`: mean cosine similarity of `s_i`'s `D-161` `9`-head role+mark `17`-dim unit vector to its immediate same-paragraph neighbors (`0.0` if singleton).
- **Three arms (exact `MV-145` `5`-fold OOF L2 logistic regression, `C in {0.1, 1.0, 10.0}` selected on training folds via inner-LOFO PR-AUC, training-fold-only scaling and threshold calibration, refitted on all `24` Discovery docs for frozen transfer to Public OOD-01):**
  - **Primary baseline (`mv145_fast_oof_logistic`):** `5` `MV-145` features only (recomputed on the exact same perturbed sections for strict paired deltas).
  - **Primary candidate (`fast_local_coherence_logistic`):** all `10` features (`5` `MV-145` + `5` local-neighbor coherence).
  - **Descriptive ablation (`local_coherence_only_logistic`):** `5` local-neighbor coherence features only.
- **Metrics & bootstrap (`2,000`-draw whole-document cluster bootstrap, linear 2.5%–97.5% quantiles; seeds `148100`–`148102` Discovery CV, `148200`–`148202` Public OOD-01):**
  - Operational `G-05` metrics on both splits: `PR-AUC`, `ROC-AUC`, `funnel_recall_at_20pct`, `funnel_recall_at_15pct` (descriptive), OOF-calibrated `P@R50`, `R@R50`, `FF/doc@R50`, `P@1FF`, `R@1FF`, `FF/doc@1FF`.
  - Two-layer proposer recall ceilings (`top1`–`top4`, tie-breaking deterministically by `(score desc, sentence_index asc)`): primary on Public OOD-01 (`181` sections), descriptive on Discovery CV (`191` sections).
  - Paired whole-document cluster bootstrap deltas (`fast_local_coherence_logistic - mv145_fast_oof_logistic`): `Δ_pr_auc`, `Δ_funnel_recall_at_20pct` (both splits), and `Δ_top2_recall_ceiling` (Public OOD-01 primary, Discovery CV descriptive).
  - Descriptive beside: `local_coherence_only_logistic`, standardized full-discovery logistic weights, and `slot_bucket` (`start`/`middle`/`end`) breakdown of `top2_recall_ceiling`.

## 4. Exhaustive frozen verdict rules (D-182 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
| --- | --- | --- | --- | --- |
| `local_coherence_over_mv145_verdict` | `local_coherence_improves_proposer`: paired `Δ_pr_auc` CI lo `> 0.0` on **both** Discovery CV and Public OOD-01, **AND** paired Public OOD-01 `Δ_top2_recall_ceiling` CI lo `> 0.0`, **AND** no primary metric `ci_hi < 0.0` on either split (all 5 primary `ci_hi >= 0.0`) | `partial_local_coherence_gain`: not Priority 1, **AND** at least one of Discovery CV `Δ_pr_auc`, Public OOD-01 `Δ_pr_auc`, or Public OOD-01 `Δ_top2_recall_ceiling` has CI lo `> 0.0`, **AND** no primary metric `ci_hi < 0.0` on either split | `local_coherence_harms_proposer`: any primary paired delta `ci_hi < 0.0` on either split | `no_gain_over_mv145`: otherwise |
| `proposer_operational_bar_verdict` | `fast_clears_g05_bar`: `fast_local_coherence_logistic` clears OOF-calibrated `P@R50 >= 0.70`, `R@R50 >= 0.50`, **AND** `FF/doc@R50 <= 1.0` on **both** Discovery CV and Public OOD-01 | `proposer_ready_for_graded_verifier`: not Priority 1, **AND** (Public OOD-01 `top2_recall_ceiling` CI lo `>= 0.70` **OR** `funnel_recall_at_20pct` CI lo `>= 0.70` on **both** Discovery CV and Public OOD-01) | `proposer_still_insufficient`: otherwise | — |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-148 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d182_mv148_local_coherence_proposer verify-freeze --out /work/embed-write/output/moves/mv148-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-148 Step 2 run" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d182_mv148_local_coherence_proposer run --out /work/embed-write/output/moves/mv148-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-148 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d182_mv148_local_coherence_proposer verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv148-r313
```

No GPU or llama-swap model is loaded (`D-089` unload N/A). An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv148-r313/freeze.json`):** `a7274b49af69ba96fda0feff643bc6cb6a16cef8707649c29645943f4c468657`

- **Code closure (`12` files):**

```text
0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf  experiments/d112_5x_g05_operational_discovery.py
8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14  experiments/d112_missing_move_discovery.py
2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a  experiments/d112_placement_discovery.py
7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709  experiments/d112_structure_discovery.py
73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a  experiments/d119_mv122_production_checkpoint.py
58d231ca5be036cf42a61655037430306d595a4d769e44624f0fd7a909ac9e22  experiments/d171_mv141_prod_ood_check.py
cabc48213ea739802afed36213e7afa25ee9b51172d1977d466496be99f6c283  experiments/d176_mv142_d161_structure_placement.py
0054adf9b4f282b4670db49d6d13a0c5d4b71ef237c7b83995f4f2628a85acbb  experiments/d177_mv143_hybrid_placement.py
d4f523e0d48ca00f64f99913a2e646ac2e0b8cc5f76e48ea280caebfc41ac7d7  experiments/d178_mv144_centered_pca_placement.py
9054ff125b2fc1e03159fac84f165f0c44ee819b2b736916a6e0d50270e218c8  experiments/d179_mv145_operational_placement_flagging.py
772c446502aa4c5819ec7dd55d7dd0840c55a76827cac411912687a84e6c63e2  experiments/d182_mv148_local_coherence_proposer.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`19` files):**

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
cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566  mv84/table_compat.jsonl
b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a  mv84/plan.json
538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5  mv92/freeze.json
9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939  mv92/vectors.npz
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4  ood_rd04/ood_bge_vectors.npz
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8  mv146/freeze.json
9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99  mv145/results.json
```

## 7. Limits and caveats

- **LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF and `MV-141` production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared for `0` overlap. Zero corpus document IDs appear in this record or in tracked code/tests.
- **Zero test-set tuning:** all three arms (`mv145_fast_oof_logistic`, `fast_local_coherence_logistic`, `local_coherence_only_logistic`) fit feature scaling, `C in {0.1, 1.0, 10.0}`, logistic weights, and operational thresholds (`tau_r50`, `tau_1ff`) strictly on Discovery training folds (and all `24` Discovery docs for frozen transfer to Public OOD-01); no test-fold or Public OOD-01 tuning is permitted.
