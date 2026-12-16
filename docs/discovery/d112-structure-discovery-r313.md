# MV-83 · D-112 v3 Stage-1 Move Structure & Sequence Discovery (G-05 precursor): Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-034, D-039):** This is a strictly **LLM-built / provisional** Stage-1 move structure & sequence discovery (`G-05` precursor) on D-023-audited **MV-75** (`3,633` sentences across `24` non-MV-33 discovery documents, `160` sections; PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), **MV-78** (`2,404` fresh zero-overlap sentences across `9` documents, `180` unique sections; PR #1527), and **MV-82** (zero-shot external validation, `0.7191`-κ external role generalization; PR #1529). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label or prediction reads**, **zero `numpy.load` calls**, **zero GPU fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-83 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A455` (2026-12-16).
- **Module & tests:** `experiments/d112_structure_discovery.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assign_third`, `fit_fold_model`, `evaluate_records`, `planted_swap_eval`, `evaluate_verdicts`, `run`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_structure_discovery.py` (`8` tests, `0` failed, `0` skipped; TDD red commit `a4f6a0ed67c826a746f9dea4a98b58c7abbefa79` under `gq` lease `eb226bb8d0`, green run under `gq` lease `09fc0bb1e0`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_mv78_external_eval.py`, `experiments/d112_pooled_3x*_rehearsal.py`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_structure_discovery.json` (aggregate structural counts, 9-class role vocabulary order, Laplace smoothing & bootstrap seeds, exhaustive pre-registered verdict rules, Step 2 commands, and SHA-256 digests only; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label or prediction summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv83-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `c2c306a67d` (`cpu:2`, thread cap `2`), exit `0`; `verify-freeze` under `gq` lease `172597a84b` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039)

MV-83 advances Stage 1's D-039 Step 2 ("how moves follow and mix against the patterns of the corpus") by testing:
1. Whether D-112 v3 sentence roles carry genuine held-out sequential transition structure **beyond same-role run-length stickiness** (`P(r_t | r_{t-1}, r_t != r_{t-1})` vs. exact conditional unigram null `P_uni(r_t) / (1 - P_uni(r_{t-1}))`), reported overall, `within_paragraph`, and `cross_paragraph`.
2. Whether D-112 v3 sentence roles carry genuine within-section positional structure (`opening` / `middle` / `closing` thirds on sections with `>= 3` frame sentences, plus `P(r | third, is_para_start)` secondary diagnostic).
3. Whether held-out local Markov + positional log-likelihood detects planted 1-pair different-role swaps on unseen `MV-78` sections (`G-05` precursor).
4. Whether `MV-76` (`ModernBERT-large`) preserves that transition and positional structure zero-shot on unseen `MV-78` sections (`2,404` sentences).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `17` pinned upstream files across `mv75-r313`, `mv76-r313`, `mv78-r313`, and `mv82-r313` as raw bytes only, verify structural index/paragraph/fold/overlap alignment without reading any `role`, `agreed_role`, `marks`, or `agreed_marks` field, and never call `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_and_label_inspection`).

## Verified Structural Counts (Zero Overlap, 9/9 Fold Alignment)

| Split | Docs | Sections | Sentences | Context Sents | Raw Adj Pairs | Same-Para Pairs | Cross-Para Pairs | Eligible Pos Secs (`>= 3`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MV-75` (`3x` CV bank) | 24 | 160 | 3,633 | 4,724 | 3,463 | 2,505 | 958 | 160 |
| `MV-82` (`MV-78` external) | 9 | 180 | 2,404 | 3,601 | 2,220 | 1,490 | 730 | 180 |
| **Combined** | **24** (unique) | **340** | **6,037** | **8,325** | **5,683** | **3,995** | **1,688** | **340** |

- **Zero overlap:** `0` sentence-key `(doc, section, sentence)` overlap between `mv75-r313/table_compat.jsonl` and `mv82-r313/table_compat.jsonl`; `0` document overlap with `MV-33` (`7` MV-33 docs checked on disk + `mv78-r313/freeze.json` `slice.exclusions` verified `0`).
- **9/9 verbatim fold alignment:** Every `MV-82` (`MV-78`) document belongs to its exact `MV-75` fold `k ∈ {0..4}` (`fold 0: 2 docs / 583 sents`, `fold 1: 2 docs / 639 sents`, `fold 2: 2 docs / 86 sents`, `fold 3: 1 doc / 646 sents`, `fold 4: 2 docs / 450 sents`; `0` document fold leakage).
- **Pinned 9-class role vocabulary (`mv75`/`mv76` `plan.json`):** `propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, `other`.

## Frozen Evaluation Protocol & Verdicts (D-034)

- **Models (`laplace_alpha = 1.0`, natural log in nats, `K = 9`):** Unigram `P_uni(r)`, full Markov bigram `Δ_bigram`, non-self transition control `Δ_nonself` (overall / within-paragraph / cross-paragraph) + self-transition rate vs. unigram expected, within-section positional `Δ_pos` (`opening` `< 1/3`, `middle` `[1/3, 2/3)`, `closing` `>= 2/3`) + secondary `Δ_pos_para` (`(third, is_para_start)`), planted-swap anomaly check (`>= 4` valid sentences & `>= 2` distinct roles; combined + bigram-only / position-only ablations), and `MV-76` zero-shot student structure transfer (empirical transition log-lift matrix Pearson `r` & Spearman `ρ` on teacher cells `>= 10` with documented `>= 5` fallback if `< 10` cells qualify; `9×3` positional matrix Pearson `r` & Spearman `ρ` across all `27` cells; held-out student `Δ_bigram` / `Δ_nonself` / `Δ_pos` scored by `MV-75` fold-`!= k` teacher models + secondary diagnostic scored by `MV-76` fold-`!= k` OOF student models).
- **Whole-document cluster bootstrap (`2,000` draws, linear quantiles `[0.025, 0.975]`):** `CV_BOOTSTRAP_SEED = 83100` (`24` docs), `EXT_BOOTSTRAP_SEED = 83200` (`9` docs), `SWAP_SEED = 83300`, `SWAP_TEACHER_BOOT_SEED = 83301`, `SWAP_STUDENT_SEED = 83302`, `SWAP_STUDENT_BOOT_SEED = 83303`.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`):**
  1. `structure_verdict`:
     - `"order_beyond_stickiness_holds"`: `cv_delta_nonself_ci_lo > 0.01` AND `cv_delta_pos_ci_lo > 0.01` AND `ext_delta_nonself > 0.0` AND `ext_delta_pos > 0.0` AND (`ext_delta_nonself_ci_lo > 0.0` OR `ext_delta_pos_ci_lo > 0.0`).
     - `"stickiness_or_position_only"`: not above AND (`cv_delta_bigram_ci_lo > 0.01` OR `cv_delta_pos_ci_lo > 0.01`).
     - `"no_held_out_structure_detected"`: otherwise.
  2. `student_structure_transfer`:
     - `"student_preserves_structure"`: `transition_pearson_r >= 0.70` AND `position_pearson_r >= 0.80` AND `student_ext_delta_bigram_ci_lo > 0.0`.
     - `"partial_student_transfer"`: not above AND (`transition_pearson_r >= 0.50` OR `position_pearson_r >= 0.60`) AND `student_ext_delta_bigram > 0.0`.
     - `"student_loses_structure"`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Label or `.npz` Read)

MV-83 Step 2 (`run`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`a4f6a0ed67c8`) | `eb226bb8d0` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `09fc0bb1e0` | `cpu:2` | 2 | 0 | `8` tests OK, `0` skipped (`0.982 s`) |
| Step 1 `freeze` | `c2c306a67d` | `cpu:2` | 2 | 0 | `0` label/pred reads, `0` `np.load`, `$0.00` USD, strictly `1` private file (`freeze.json`) + preregistration JSON |
| Step 1 `verify-freeze` | `172597a84b` | `cpu:2` | 2 | 0 | `ok = true`, `17` upstream file hashes + `freeze.json` + prereg + code hashes verified |

## Pinned Hashes (sha256)

- **MV-83 Step 1 private file (`/work/embed-write/output/moves/mv83-r313/`):**
  - `freeze.json`: `f0caa165e1091a4b3e6eda872d8055e9c183eb5a155a6872e858ae4f0a23da4a`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_structure_discovery.json`: `b220876fcf6952ed114fd965e0bff69782491a6b411a6f3627966c7810315de5`
  - `experiments/d112_structure_discovery.py`: `7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
- **Upstream audited inputs (`mv75`, `mv76`, `mv78`, `mv82`):** all `17` upstream file SHA-256s are pinned verbatim in `experiments/preregistration/d112_structure_discovery.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-83 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_structure_discovery verify-freeze \
  --out /work/embed-write/output/moves/mv83-r313 \
  --record experiments/preregistration/d112_structure_discovery.json

# 2. Execute Step 2 structure discovery & zero-shot student transfer (~10 s pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-83 Step 2 run" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_structure_discovery run \
  --out /work/embed-write/output/moves/mv83-r313 \
  --record experiments/preregistration/d112_structure_discovery.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_structure_discovery.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero real-data label reads, zero `np.load` calls, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `labels_inspected = false`); Step 2 (`run`, `docs/discovery/d112-structure-discovery-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **9-document external cluster granularity:** Whole-document bootstrap on `MV-78`/`MV-82` resamples `9` documents (coarser CI granularity than `24`-doc `MV-75` CV).
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
