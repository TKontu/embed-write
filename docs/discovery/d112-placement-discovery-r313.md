# MV-85 · D-112 v3 Stage-1 Paragraph Move Cohesion & Planted Cross-Paragraph Misplacement Discovery (G-05 placement precursor): Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-034, D-039):** This is a strictly **LLM-built / provisional** Stage-1 paragraph move cohesion & planted cross-paragraph misplacement discovery (`G-05` placement precursor) on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation, PR #1529), directly advancing Stage 1's D-039 Step 3 ("sentences that would fit better in another paragraph") after D-023-audited **MV-83** (PR #1534). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label or prediction reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-85 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A460` (2026-12-16).
- **Module & tests:** `experiments/d112_placement_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `score_role`, `score_marks`, `score_role_plus_marks`, `evaluate_homogeneity`, `evaluate_home_ranking`, `evaluate_planted_intruder`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_placement_discovery.py` (`8` tests, `0` failed, `0` skipped; TDD red commit `dec16f7e4065de858de99070df48afc6d224d365` under `gq` lease `00d5623001`, green run under `gq` lease `890ca092da`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_structure_discovery.py`, `experiments/d112_mv78_external_eval.py`, `experiments/d112_pooled_3x*_rehearsal.py`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_placement_discovery.json` (aggregate structural counts, 9-class role vocabulary & 9-mark head vocabulary order, Laplace/Beta smoothing & bootstrap seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests only; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label or prediction summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv85-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `3af01fd8b0` (`cpu:2`, thread cap `2`), exit `0`; `verify-freeze` under `gq` lease `7449618c82` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039)

MV-85 advances Stage 1's D-039 Step 3 ("sentences that would fit better in another paragraph") by testing:
1. Whether D-112 v3 sentence roles carry genuine paragraph-level cohesion (`Δ_same_para = rate_same - rate_cross` and leave-one-out Dirichlet-Multinomial log-likelihood gain `Δ_para_ll`) and support deterministic home-paragraph ranking (`home_pair_acc`, `home_top1_acc`) and planted cross-paragraph intruder detection (`intruder_auc`, `intruder_top1`) across `6,037` zero-overlap sentences (`MV-75` `3×` bank + `MV-78`/`MV-82` unseen external validation).
2. Whether the 9 D-112 v3 epistemic/rhetorical marks add placement signal beyond role alone (`role_plus_marks_loo` vs. `role_loo`, paired `marks_minus_role` 95% CI).
3. Whether `MV-76` (`ModernBERT-large`) transfers zero-shot to paragraph placement on unseen `MV-78` sections (`2,404` sentences) and whether continuous soft probabilities (`mv76_soft`) outperform hard argmax/thresholded labels (`mv76_hard`, paired `soft_minus_hard` 95% CI).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files across `mv75-r313`, `mv76-r313`, `mv78-r313`, and `mv82-r313` as raw bytes only, verify structural index/paragraph/fold/overlap alignment without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field, and never call `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`).

## Verified Structural Counts (Zero Overlap, 9/9 Fold Alignment)

| Split | Docs | Sections | Sentences | Context Sents | Raw Multi-Para Secs (`>= 2` paras `>= 2` sents) | Raw Eligible Paras | Raw Eligible Sents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` (`3x` CV bank) | 24 | 160 | 3,633 | 4,724 | 125 | 755 | 3,115 |
| `MV-82` (`MV-78` external) | 9 | 180 | 2,404 | 3,601 | 134 | 493 | 1,841 |
| **Combined** | **24** (unique) | **340** | **6,037** | **8,325** | **259** | **1,248** | **4,956** |

- **Zero overlap:** `0` sentence-key `(doc, section, sentence)` overlap between `mv75-r313/table_compat.jsonl` and `mv82-r313/table_compat.jsonl`; `0` document overlap with `MV-33` (`7` MV-33 docs checked on disk + `mv78-r313/freeze.json` `slice.exclusions` verified `0`).
- **9/9 verbatim fold alignment:** Every `MV-82` (`MV-78`) document belongs to its exact `MV-75` fold `k ∈ {0..4}` (`fold 0: 2 docs / 583 sents`, `fold 1: 2 docs / 639 sents`, `fold 2: 2 docs / 86 sents`, `fold 3: 1 doc / 646 sents`, `fold 4: 2 docs / 450 sents`; `0` document fold leakage).
- **Pinned 9-class role vocabulary (`mv75`/`mv76` `plan.json`):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, `other`.
- **Pinned 9 binary mark heads (`mv75`/`mv76` `plan.json`):** `hedged`, `boosted`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`.

## Frozen Evaluation Protocol & Verdicts (D-034)

- **Models (`laplace_alpha = 1.0`, `mark_beta_alpha = 1.0`, natural log in nats, `K = 9`, `M = 9`, `tie_atol = 1e-12`, zero fitted test parameters):**
  - **Eligibility:** Within each `(doc, section)`, keep valid-role sentences grouped by `para_idx`; retain paragraphs with `>= 2` valid sentences; retain sections with `>= 2` eligible paragraphs. Student arms are evaluated on both `teacher_eligible` (exact paired comparison with teacher) and `all_student_eligible` (full inference surface).
  - **Homogeneity lift:** Same-paragraph vs. cross-paragraph agreement rate `Δ_same_para = rate_same - rate_cross` over all unordered pairs in eligible paragraphs, plus LOO paragraph-vs-section Dirichlet-Multinomial log-likelihood gain `Δ_para_ll`.
  - **Unified LOO scorers:** `score_role(s, P) = sum_r q_s[r] * log((S_P[r] + 1.0) / (n_P + 9.0))` and `score_role_plus_marks(s, P) = score_role(s, P) + (1/9) * sum_{k: v_s[k]=1} [m_s[k] * log((M_P[k] + 1)/(N_P[k] + 2)) + (1 - m_s[k]) * log((N_P[k] - M_P[k] + 1)/(N_P[k] + 2))]`.
  - **Task A (home-paragraph ranking):** Deterministic enumeration over every eligible sentence `s` vs. every foreign paragraph `p_other` in the same section (`home_pair_acc`, `home_top1_acc`, `chance_top1`, paired `marks_minus_role`).
  - **Task B (planted-intruder detection):** One deterministically sampled cross-paragraph intruder per eligible section (`P' = p_dest ∪ {s}`), LOO fit `score(u, P' \ {u})` for all `u ∈ P'` (`intruder_auc`, `intruder_top1`, `chance_top1`).
  - **Zero-shot `MV-76` student transfer:** `mv76_hard` (argmax role + `0.50`-thresholded marks) vs. `mv76_soft` (ensemble mean softmax roles + sigmoid marks) on unseen `MV-78` (primary) and `MV-75` OOF (secondary diagnostic), with paired `soft_minus_hard` 95% CI.
- **Whole-document cluster bootstrap (`2,000` draws, linear quantiles `[0.025, 0.975]`):** `MV75_BOOT_SEED = 85100` (`24` docs), `MV78_BOOT_SEED = 85200` (`9` docs), `INTRUDER_TEACHER_SEED = 85300`, `INTRUDER_TEACHER_BOOT_SEED = 85301`, `INTRUDER_STUDENT_SEED = 85302`, `INTRUDER_STUDENT_BOOT_SEED = 85303`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `placement_signal_verdict` (teacher `role_loo` primary):
     - `"paragraph_move_cohesion_holds"`: `mv75_home_pair_ci_lo > 0.55` AND `mv78_home_pair_acc > 0.55` AND `mv78_home_pair_ci_lo > 0.50` AND `mv75_delta_same_para_ci_lo > 0.05` AND `mv78_delta_same_para_ci_lo > 0.0`.
     - `"weak_or_partial_cohesion"`: not above AND (`mv75_home_pair_ci_lo > 0.50` OR `mv75_delta_same_para_ci_lo > 0.0`).
     - `"no_paragraph_placement_signal"`: otherwise.
  2. `marks_placement_value_verdict` (teacher `role_plus_marks_loo - role_loo` `home_pair_acc`):
     - `"marks_improve_placement"`: `mv75_marks_minus_role_ci_lo > 0.0` AND `mv78_marks_minus_role_delta > 0.0`.
     - `"marks_neutral_or_mixed"`: not above AND `mv75_marks_minus_role_ci_hi >= 0.0` AND `mv78_marks_minus_role_ci_hi >= 0.0`.
     - `"marks_hurt_placement"`: otherwise.
  3. `student_placement_transfer_verdict` (`MV-76` zero-shot on unseen `MV-78`, `all_student_eligible` primary, `role_plus_marks_loo`; `teacher_eligible` also recorded as diagnostic):
     - `"student_soft_transfers_and_beats_hard"`: `mv78_student_soft_home_pair_ci_lo > 0.55` AND `mv78_soft_minus_hard_ci_lo > 0.0`.
     - `"student_transfers_placement"`: not above AND (`mv78_student_soft_home_pair_ci_lo > 0.55` OR `mv78_student_hard_home_pair_ci_lo > 0.55`).
     - `"student_weak_or_fails_placement"`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label or `.npz` Read)

MV-85 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`dec16f7e4065`) | `00d5623001` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `890ca092da` | `cpu:2` | 2 | 0 | `8` tests OK, `0` skipped (`12.186 s`) |
| Step 1 `freeze` | `3af01fd8b0` | `cpu:2` | 2 | 0 | `0` label/pred reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` | `7449618c82` | `cpu:2` | 2 | 0 | `ok = true`, `17` upstream file hashes + `freeze.json` + prereg + code hashes verified |

## Pinned Hashes (sha256)

- **MV-85 Step 1 private file (`/work/embed-write/output/moves/mv85-r313/`):**
  - `freeze.json`: `d0bd3e5ab8c4f0e18b6432b008fc947e039e9575698d1d304bde9d5cfb945ef3`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_placement_discovery.json`: `b2ff4c12af69df5881075ad96f0c067be2f24f3fd43fe75ac36e8aa9707261c5`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
- **Upstream audited inputs (`mv75`, `mv76`, `mv78`, `mv82`):** all `17` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_placement_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-85 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_placement_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv85-r313 \
  --record experiments/preregistration/d112_placement_discovery.json

# 2. Execute Step 2 placement discovery & zero-shot student transfer (~15 s pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-85 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_placement_discovery run \
  --out /work/embed-write/output/moves/mv85-r313 \
  --record experiments/preregistration/d112_placement_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_placement_discovery.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero real-data label reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-placement-discovery-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Finite-sample LOO size note:** In Task A (`home_pair_acc`), `p_home \ {s}` has size `n_home - 1` vs. `n_other` for foreign paragraphs under Laplace `alpha = 1.0`, so `Δ_same_para`, `Δ_para_ll`, and Task B (`intruder_auc`, where all sentences in `P'` share identical LOO size `|P'| - 1`) serve as size-matched complements alongside `home_pair_acc`.
- **9-document external cluster granularity:** Whole-document bootstrap on `MV-78`/`MV-82` resamples `9` documents (coarser CI granularity than `24`-doc `MV-75` bank).
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
