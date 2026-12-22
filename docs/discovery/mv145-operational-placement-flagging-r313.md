# MV-145 step 1: Stage-1 operational G-05 cross-paragraph misplacement flagging and two-layer funnel recall on Discovery CV and Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176, D-177, D-178, D-179):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls. **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero real-data role/mark labels, model probability values, or embedding float values were read or aggregated in Step 1 (`predictions_values_loaded: false`, `vector_values_loaded: false`, `labels_inspected: false`, `step2_run: false`).

- **Row, rulings, and lane:** `MV-145` (`docs/todo-09-corpus.md`), `D-179` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-171`, `D-176`, `D-177`, `D-178`; lane `R313/A677`, pinned base `e88fbfebfea8e880d0d2b30d2fb85698622b5432`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d179_mv145_operational_placement_flagging.py` (caller: its own CLI; unwired by design in product code), `tests/test_d179_mv145_operational_placement_flagging.py` (synthetic fixtures only, sockets blocked, `LLAMASWAP_URL` blocked).
- **Private freeze:** `/work/embed-write/output/moves/mv145-r313/freeze.json`, SHA-256 `a921b53a0eb85121ecf6880fe065126f86e0d6f6811d5e20e8018d77f2191e95` (strictly `1` file in `output/moves/mv145-r313/`, lease `8e43dfd531`).

## 1. Motivation and scope

`MV-142`–`MV-144` (`PR #1753`, audited under `D-023`) measured ranking metrics (`home_pair_acc`, `intruder_auc`) and established that `bge_centered` strongly beats `bge_only` (`centering_improves_placement`) with `partial_hybrid_gain` from frozen `D-161` `roles_plus_marks`, but never tested `architecture.md` §6's operational `G-05` flagging bar (`Precision >= 0.70 @ Recall >= 0.50` and `<= 1.0` false flag per unperturbed document `FF/doc <= 1.0`) or two-layer Stage-1 funnel recall (`funnel_recall_at_20pct`) on Discovery CV (`24` docs) and external Public OOD-01 (`40` docs). `MV-145` runs a preregistered paired whole-document cluster bootstrap test of three Stage-1 operational questions on the exact `MV-142`–`MV-144` Part B teacher-agreed eligible multi-paragraph benchmark with zero test-set tuning:

1. Whether document-mean centering (`bge_centered_margin`) improves operational flagging over raw `bge_only_margin` on both Discovery 5-fold CV (`24` docs) and external Public OOD-01 (`40` docs).
2. Whether a strictly out-of-fold L2-regularized logistic combiner (`fast_oof_logistic`, `5` purely fast features from `bge_centered` and frozen `D-161` `roles_plus_marks`) improves operational flagging over `bge_centered_margin` alone on Discovery CV and Public OOD-01.
3. Whether `fast_oof_logistic` clears the operational `G-05` bar (`P@R50 >= 0.70`, `R@R50 >= 0.50`, `FF/doc@R50 <= 1.0`) directly on both splits, or clears the two-layer Stage-1 funnel readiness bar (`funnel_recall_at_20pct` lower 95% CI `>= 0.70` on both splits, needing a slow verifier), or is insufficient for a Stage-1 funnel.

## 2. Population, isolation, structural counts, and 100% alignment (blind — zero value reads)

All counts below come exclusively from structural document/section/paragraph/sentence indices, NPZ `.npy` headers (shape/dtype only), and Public OOD `sent_ids` string keys. Zero role/mark labels, probability arrays, or embedding float values were inspected.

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
| Stored `BGE-M3` source rows (`1,024`-dim `float32`) | `6,037` (`bge_m3_indep`) | `13,015` pool (`vectors`) |
| Exact sentence key alignment (`BGE-M3` ↔ table) | `6,037 / 6,037` (`100.0%`) | `3,360 / 3,360` (`100.0%`) |
| Student role header (shape / dtype) | `(3, 7241, 9)` `float64` | `(3360, 9)` `float32` |
| Student mark heads verified (`(…, 2)` binary softmax) | `8 / 8` | `8 / 8` |

Discovery 5-fold CV verbatim `MV-135` (`MV-84`) document folds: fold `0` (`5` docs, `1,252` sents), fold `1` (`5` docs, `1,596` sents), fold `2` (`5` docs, `917` sents), fold `3` (`4` docs, `1,252` sents), fold `4` (`5` docs, `1,020` sents).

In Step 2, all arms evaluate on the exact `MV-142`–`MV-144` Part B teacher-agreed eligible multi-paragraph sections (`rec["role"] is not None`):
- **Discovery CV:** `24` docs / `191` eligible sections / `897` paragraphs / `3,157` sentences (`191` planted positives + `2,966` unperturbed negatives).
- **Public OOD-01:** `40` docs / `181` eligible sections / `506` paragraphs / `1,657` sentences (`181` planted positives + `1,476` unperturbed negatives).

## 3. Frozen evaluation design (operational denominator, four primary arms + descriptive contrasts)

- **Role vocabulary (`9` classes, frozen D-161):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, `other`.
- **Mark heads (`8` frozen D-161 trained binary marks, positive probability `[:, 1]`):** `hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`, `states_own_conclusion`.
- **Operational cross-paragraph misplacement denominator (exact D-179):** in each eligible multi-paragraph section, deterministically sample `1` planted cross-paragraph relocation (`_sample_intruders`, exact `MV-142`/`MV-144` intruder draw: source sentence `s*` moved from `p_src` into foreign target paragraph `p_dest != p_src` of the same section, scored in its foreign paragraph `p_dest` with LOO centroids excluding `s*` from both `p_dest` and `p_src` -> positive `y = 1`). All remaining unperturbed eligible sentences `s != s*` in that section are scored in their true home paragraphs with exact LOO centroids `mean(p_home \ {s})` against other paragraphs `mean(p_q)` -> negative `y = 0`.
- **Bootstrap & seeds:** `2,000`-draw whole-document cluster bootstrap (linear 2.5%–97.5% quantiles), deterministic seeds (`145100` Discovery single-arm boot, `145101` Discovery intruder draw, `145102` Discovery paired-delta boot; `145200` Public single-arm boot, `145201` Public intruder draw, `145202` Public paired-delta boot). All arms share the exact same planted relocation per section and the exact same document bootstrap draws for paired deltas.
- **Four primary fast arms (zero test-set tuning):**
  - **Arm A (`bge_only_margin`):** raw `BGE-M3` `1,024`-dim LOO margin `max_{q != own} cos(s, mu_q) - cos(s, mu_{own \ {s}})`.
  - **Arm B (`bge_centered_margin`):** document-mean-centered `BGE-M3` `1,024`-dim LOO margin.
  - **Arm C (`d161_margin`):** frozen `D-161` `9`-head (`roles_plus_marks`, `17`-dim unit-normalized) LOO margin.
  - **Arm D (`fast_oof_logistic`):** strictly out-of-fold L2-regularized logistic regression (pure-numpy deterministic damped Newton-IRLS, `lam = 1 / C`, `C in {0.1, 1.0, 10.0}` selected on Discovery training folds via inner-LOFO maximizing `PR-AUC`, tie-breaking toward smaller `C`; features standardized on training folds only; fitted on all `24` Discovery docs for frozen transfer to Public OOD-01) over `5` purely fast features: (1) `bge_centered_margin`, (2) `bge_centered_own_sim`, (3) `bge_centered_margin_sec_z` (within-section z-scored margin, `0.0` if section std `<= 1e-12`), (4) `d161_margin`, (5) `d161_own_sim`.
- **Descriptive contrasts beside (deciding nothing):** `bge_centered_pca256_margin` (training-fold-only `256`-dim SVD PCA), `bge_centered_pca128_margin` (training-fold-only `128`-dim SVD PCA), and `bge_centered_margin_sec_z`.
- **Metrics & OOF-calibrated operating points:** `PR-AUC`, `ROC-AUC`, `funnel_recall_at_20pct` (deterministic tie-group recall of positives in top `20%` of scored sentences), `funnel_recall_at_15pct` (descriptive), and OOF-calibrated operational metrics (`precision_at_r50`, `recall_at_r50`, `ff_per_doc_at_r50`, `precision_at_1ff`, `recall_at_1ff`, `ff_per_doc_at_1ff`) using thresholds `tau_r50` (highest threshold achieving `recall >= 0.50` on training folds) and `tau_1ff` (lowest threshold achieving `FF/doc <= 1.0` on training folds) fitted strictly on Discovery training folds and frozen-transferred from all `24` Discovery docs to Public OOD-01. Split-level oracle `ff_per_doc_at_r50_oracle` and `recall_at_1ff_oracle` stand beside under `oracle_descriptive` as descriptive upper bounds.
- **Paired whole-document cluster bootstrap deltas:** `bge_centered_margin - bge_only_margin`, `fast_oof_logistic - bge_centered_margin`, `fast_oof_logistic - bge_only_margin`, and `fast_oof_logistic - d161_margin`, across `pr_auc`, `roc_auc`, and `funnel_recall_at_20pct` (plus `funnel_recall_at_15pct` descriptive).

## 4. Exhaustive frozen verdict rules (D-179 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
| --- | --- | --- | --- | --- |
| `centered_margin_verdict` | `centering_improves_flagging`: both Discovery CV and Public OOD-01 paired `Δ_PR_AUC(bge_centered_margin - bge_only_margin)` CI lo `> 0.0` **AND** neither split's `Δ_funnel_recall_at_20pct` CI hi `< 0.0` (all 4 primary `ci_hi >= 0.0`) | `centering_harms_flagging`: any primary metric paired delta `ci_hi < 0.0` on either split | `no_clear_centering_flagging_gain`: otherwise | — |
| `fast_oof_over_centered_verdict` | `fast_oof_improves_flagging`: both Discovery CV and Public OOD-01 paired `Δ_PR_AUC(fast_oof_logistic - bge_centered_margin)` CI lo `> 0.0` **AND** neither split's `Δ_funnel_recall_at_20pct` CI hi `< 0.0` (all 4 primary `ci_hi >= 0.0`) | `partial_fast_oof_gain`: lower 95% CI `> 0.0` on `Δ_PR_AUC` on at least one split with no primary metric harmed (`ci_hi < 0.0`) on either split | `fast_oof_harms_flagging`: any primary metric paired delta `ci_hi < 0.0` on either split | `no_gain_over_centered_margin`: otherwise |
| `fast_operational_bar_verdict` | `fast_clears_g05_bar`: `fast_oof_logistic` clears OOF-calibrated `P@R50 >= 0.70`, `R@R50 >= 0.50`, and `FF/doc@R50 <= 1.0` on **both** Discovery CV and Public OOD-01 | `fast_funnel_ready_needs_slow_verifier`: does not clear `fast_clears_g05_bar`, **AND** `fast_oof_logistic` `funnel_recall_at_20pct` lower 95% CI `>= 0.70` on **both** Discovery CV and Public OOD-01 | `fast_insufficient_for_funnel`: otherwise | — |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-145 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d179_mv145_operational_placement_flagging verify-freeze --out /work/embed-write/output/moves/mv145-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 15m -n "embed-write MV-145 Step 2 run" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d179_mv145_operational_placement_flagging run --out /work/embed-write/output/moves/mv145-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-145 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d179_mv145_operational_placement_flagging verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv145-r313
```

No GPU or llama-swap model is loaded (`D-089` unload N/A). An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv145-r313/freeze.json`):** `a921b53a0eb85121ecf6880fe065126f86e0d6f6811d5e20e8018d77f2191e95`

- **Code closure (`11` files):**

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
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`17` files):**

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
```

## 7. Limits and caveats

- **LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, student 9-head role+mark predictions come from `MV-135` OOF and `MV-141` production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared for `0` overlap. Zero corpus document IDs appear in this record or in tracked code/tests.
- **Zero test-set tuning:** `Arm D` (`fast_oof_logistic`) fits feature scaling, `C in {0.1, 1.0, 10.0}`, logistic weights, and operational thresholds (`tau_r50`, `tau_1ff`) strictly on Discovery training folds (and all `24` Discovery docs for frozen transfer to Public OOD-01); descriptive PCA contrasts fit PCA bases and thresholds strictly on Discovery training folds; no test-fold or Public OOD-01 tuning is permitted.
