# MV-86 · D-112 v3 Stage-1 Topical-Rival & Hybrid Placement Discovery (G-05 placement rival test per D-040 item 4): Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-034, D-039, D-040):** This is a strictly **LLM-built / provisional** Stage-1 topical-rival & hybrid placement discovery (`G-05` placement rival test per D-040 item 4: "against a rival that uses topical similarity alone") on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), **MV-82** (zero-shot external validation, PR #1529), and **MV-85** (paragraph move cohesion discovery, PR #1538), compared against PL-01's winning document-mean-centred BGE-M3 sentence vectors (`output/epistemic-dims/v3-vectors/vectors-sentence.npy`). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label, prediction, or vector-value reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-86 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A462` (2026-12-16).
- **Module & tests:** `experiments/d112_placement_rival.py` (`verify_inputs`, `freeze`, `verify_freeze`, `compute_doc_centred_vectors`, `score_bge_loo`, `fit_hybrid_fold`, `evaluate_rival_split`, `evaluate_complementarity`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_placement_rival.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `4e9405dc54e9adf1dad63d3e681e72e4ca1ed85c` under `gq` lease `427fea4f47`, green run under `gq` lease `73d7ca391f`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves `experiments/d112_placement_discovery.py`, `experiments/d112_structure_discovery.py`, `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/placement_recovery.py`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_placement_rival.json` (aggregate structural & bijection counts, 9-class role & 9-mark vocabularies, exact hybrid grid & bootstrap seeds, exhaustive 3-axis pre-registered verdict rules, Step 2 commands, and SHA-256 digests for all `22` pinned upstream files; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label, prediction, or vector-value summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv86-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `f09a2c333f` (`cpu:2`, thread cap `2`), exit `0`; `verify-freeze` under `gq` lease `710e18642e` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-040)

MV-86 tests D-040 item 4 directly on the exact `MV-85` eligible paragraphs, Task A home-paragraph ranking pairs, and size-matched Task B planted cross-paragraph intruders (`6,037` zero-overlap sentences across `MV-75` + `MV-78`/`MV-82`):
1. **Topical rival vs. move-role cohesion (`bge_centred_loo` vs. `role_loo`):** Does PL-01's winning document-mean-centred BGE-M3 LOO centroid cosine beat `MV-85`'s `role_loo` (marks dropped per `MV-85`'s `marks_hurt_placement`), or vice versa? (`bge_raw_loo` without doc-mean removal is evaluated alongside as a diagnostic.)
2. **Incremental value of move roles beyond topical similarity (`hybrid_oof` vs. `bge_centred_loo`):** Does a strictly out-of-fold 1-parameter standardized hybrid `(1 - w) * (bge_centred_loo / σ_topic_k) + w * (role_loo / σ_role_k)` improve placement over `bge_centred_loo` alone on both `MV-75` and unseen `MV-78`? (Fixed `w = 0.20` diagnostic `hybrid_fixed_020` is also reported.)
3. **Zero-shot `MV-76` student hybrid transfer on unseen `MV-78`:** Does `hybrid_oof` using zero-shot `MV-76` (`ModernBERT-large`) soft role probabilities (`all_student_eligible` primary; `mv76_hard` and `teacher_eligible` diagnostics) beat `bge_centred_loo` externally?
4. **Complementarity & error-independence diagnostics:** Margin correlation (`pearson_r`, `spearman_rho` of `(Δ_topic, Δ_role)` with whole-document cluster bootstrap CIs), `role_on_topic_errors`, `topic_on_role_errors`, and 2×2 agreement/rescue contingency counts (`both_right`, `only_topic_right`, `only_role_right`, `both_wrong`, plus tie counts).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `22` pinned upstream files (`17` `MV-85` upstream files + `mv85-r313/{freeze.json,results.json}` + `units-sentence.jsonl` + `vectors-sentence.{npy,json}`) as raw bytes only, verify structural metadata, zero overlap, `9/9` fold alignment, and exact 1-to-1 sentence-to-unit bijection without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field, without reading `mv85/results.json` contents, and without ever calling `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`).

## Verified Structural & Bijection Counts (Zero Overlap, 9/9 Fold Alignment)

| Split | Docs | Sections | Sentences | Context Sents | Matched to `units-sentence.jsonl` | Misses / Dups | Raw Multi-Para Secs (`>= 2` paras `>= 2` sents) | Raw Eligible Paras | Raw Eligible Sents |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` (`3x` CV bank) | 24 | 160 | 3,633 | 4,724 | 4,724 | 0 / 0 | 125 | 755 | 3,115 |
| `MV-82` (`MV-78` external) | 9 | 180 | 2,404 | 3,601 | 3,601 | 0 / 0 | 134 | 493 | 1,841 |
| **Combined** | **24** (unique) | **340** | **6,037** | **8,325** | **8,325** | **0 / 0** | **259** | **1,248** | **4,956** |

- **Exact 1-to-1 vector bijection:** `units-sentence.jsonl` row count = `40,791` == `vectors-sentence.json` `done = 40,791`; `units_sha256` and `vectors_sha256` match on-disk SHA-256s; every context sentence in `mv75` (`4,724/4,724`) and `mv82` (`3,601/3,601`) maps uniquely via `(doc_id, membership.norm(text))` (`0` misses, `0` duplicates).
- **Zero overlap & 9/9 fold alignment:** `0` sentence-key overlap between `mv75` and `mv82`; `0` document overlap with `MV-33` (`7` MV-33 docs checked); `9/9` verbatim `mv75_fold` alignment (`0` document fold leakage).

## Frozen Evaluation Protocol & Verdicts (D-034)

- **Exact deterministic scorers (`laplace_alpha = 1.0`, `K = 9`, `tie_atol = 1e-12`, `norm_atol = 1e-12`, `std_atol = 1e-12`):**
  - `role_loo(s, P)`: identical to `MV-85` (`pd.score_role`); `run()` fail-closed asserts exact parity `<= 1e-12` against `mv85-r313/results.json` across all `24` (`6` arms × `4` metrics) `role_loo` point estimates.
  - `bge_centred_loo(s, P)` & `bge_raw_loo(s, P)`: memory-map `vectors-sentence.npy` (`mmap_mode='r'`) one document at a time, subtract `float64` doc mean `mu_d` across all `units-sentence.jsonl` rows of doc `d`, and compute unit-normalized cosine between `x_s` and LOO paragraph centroid `mean_{u in P} x_u` over the exact same eligible sentences in `P` (`0.0` if either norm `<= 1e-12`).
  - `hybrid_oof(s, P)`: for each fold `k ∈ {0..4}` and arm (`teacher` on `MV-75` `teacher_eligible`; `mv76_soft` and `mv76_hard` separately on `MV-75` OOF `all_student_eligible` and `teacher_eligible`), compute training-fold (`fold != k`) Task A pair-margin population stds `(σ_topic_k, σ_role_k)` (`ddof = 0`, fallback `1.0` if `<= 1e-12`) and select `w_k^* ∈ {0.00, 0.05, ..., 1.00}` (`21` grid points, smallest-`w` tie-break) maximizing training-fold Task A `home_pair_acc` of `(1 - w) * (bge_centred_loo / σ_topic_k) + w * (role_loo / σ_role_k)`. Apply `(σ_topic_k, σ_role_k, w_k^*)` strictly out-of-fold to `MV-75` fold `k` and unseen `MV-78` docs in `mv75_fold = k` on BOTH Task A and zero-shot size-matched Task B (verbatim `MV-85` planted-intruder draws `seed = 85300` teacher, `85302` student).
  - `hybrid_fixed_020(s, P)`: fixed diagnostic `w = 0.20` using the same training-fold `(σ_topic_k, σ_role_k)`.
- **Whole-document cluster bootstrap (`2,000` draws, linear quantiles `[0.025, 0.975]`):** `MV75_BOOT_SEED = 86100` (`24` docs), `MV78_BOOT_SEED = 86200` (`9` docs), `INTRUDER_TEACHER_SEED = 85300`, `TASKB_TEACHER_BOOT_SEED = 86301`, `INTRUDER_STUDENT_SEED = 85302`, `TASKB_STUDENT_BOOT_SEED = 86303`. Paired diffs on both Task A (`home_pair_acc`) and Task B (`intruder_auc`): `topic_minus_role`, `hybrid_minus_topic`, `hybrid_fixed_minus_topic`, `hybrid_minus_role`, `centred_minus_raw`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 3 axes):**
  1. `topic_vs_role_verdict` (teacher `bge_centred_loo - role_loo` Task A `home_pair_acc`):
     - `"topic_beats_role"`: `mv75_topic_minus_role_ci_lo > 0.0` AND `mv78_topic_minus_role_delta > 0.0`.
     - `"role_beats_topic"`: `mv75_topic_minus_role_ci_hi < 0.0` AND `mv78_topic_minus_role_delta < 0.0`.
     - `"comparable_or_mixed"`: otherwise.
  2. `hybrid_vs_topic_verdict` (teacher `hybrid_oof - bge_centred_loo` Task A `home_pair_acc`):
     - `"roles_add_beyond_topic"`: `mv75_hybrid_minus_topic_ci_lo > 0.0` AND `mv78_hybrid_minus_topic_delta > 0.0`.
     - `"roles_hurt_topic"`: `mv75_hybrid_minus_topic_ci_hi < 0.0` AND `mv78_hybrid_minus_topic_delta < 0.0`.
     - `"roles_redundant_or_marginal_vs_topic"`: otherwise.
  3. `student_hybrid_transfer_verdict` (`MV-76` zero-shot on unseen `MV-78`, `all_student_eligible` primary, `mv76_soft`, `hybrid_oof - bge_centred_loo` Task A `home_pair_acc`; diagnostics also recorded for `mv76_hard` and `teacher_eligible`):
     - `"student_hybrid_beats_topic_externally"`: `mv78_student_hybrid_minus_topic_ci_lo > 0.0`.
     - `"student_hybrid_hurts_topic_externally"`: `mv78_student_hybrid_minus_topic_ci_hi < 0.0`.
     - `"student_hybrid_neutral_or_mixed_externally"`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label, `.npz`, or `.npy` Read)

MV-86 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`4e9405dc54e9`) | `427fea4f47` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `73d7ca391f` | `cpu:2` | 2 | 0 | `6` tests OK, `0` skipped (`4.634 s`) |
| Step 1 `freeze` | `f09a2c333f` | `cpu:2` | 2 | 0 | `0` label/pred/vector reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` | `710e18642e` | `cpu:2` | 2 | 0 | `ok = true`, all `22` upstream file hashes + `freeze.json` + prereg + code hashes + bijection verified |

## Pinned Hashes (sha256)

- **MV-86 Step 1 private file (`/work/embed-write/output/moves/mv86-r313/`):**
  - `freeze.json`: `084b002e614860bcb0c244ed39c28c859f9adebe166ae6f25f9a1ea135e2fa62`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_placement_rival.json`: `ed4ceafaaf14c3ea5e4f8d7aafe64113c3c317690cbbb0ec5886c3acd51e2c7f`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/membership.py`: `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121`
- **Upstream audited inputs (`mv75`, `mv76`, `mv78`, `mv82`, `mv85`, `v3_units`, `v3_vectors`):** all `22` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_placement_rival.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label/vector reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-86 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_placement_rival verify-freeze \
  --out /work/embed-write/output/moves/mv86-r313 \
  --record experiments/preregistration/d112_placement_rival.json

# 2. Execute Step 2 topical-rival & hybrid placement discovery (~20 s pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-86 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_placement_rival run \
  --out /work/embed-write/output/moves/mv86-r313 \
  --record experiments/preregistration/d112_placement_rival.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_placement_rival.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero real-data label/prediction/vector-value reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `vectors_npy_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-placement-rival-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **9-document external cluster granularity:** Whole-document bootstrap on `MV-78`/`MV-82` resamples `9` documents (coarser CI granularity than `24`-doc `MV-75` bank).
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
