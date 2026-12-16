# MV-82 · D-112 zero-shot external validation of audited MV-75, MV-76 & MV-79 on audited MV-78: Step 1 D-034 freeze

> **Disclaimer (D-110, D-112, D-034):** This is a strictly **LLM-built / provisional** external validation evaluating D-023-audited **MV-75** (`ModernBERT-base` `149M`, PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), and **MV-79** nested-CV calibrated per-mark thresholds (PR #1522) on D-023-audited **MV-78** (`2,404` fresh zero-overlap sentences across `9` non-MV-33 discovery documents, `4` areas, `180` unique sections, `190` stretches; PR #1527; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 performed **zero GPU inference**, **zero checkpoint loads** (all `60` `.safetensors` checkpoints hashed as raw bytes only), **zero fits**, **zero LLM requests**, and **`$0.00` USD** cloud spend (D-034 review-gated freeze).

- **Row & lane:** MV-82 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A451` (2026-12-16).
- **Module & tests:** `experiments/d112_mv78_external_eval.py` (`_load_archived_plan`, `verify_inputs`, `freeze`, `verify_freeze`, `score`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until MV-46 / G-01 / G-04 pass), `tests/test_d112_mv78_external_eval.py` (`7` tests, `0` failed, `0` skipped; TDD red commit `e8b707c1ce0ea25475fe8dfa54d58e94ff3500c4` under `gq` lease `9ef897c865`, green commit `f67184aeb66c493bbdd8ea1d9decd17ad4d2db5f` under `gq` lease `99f3347425`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`, `experiments/d112_mark_threshold_calibration.py`, `experiments/d112_v3_scale_batch.py`, `experiments/d112_pooled_3x*_rehearsal.py`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_mv78_external_eval.json` (aggregate counts, `60` selected checkpoint hashes, verbatim MV-79 threshold table, pinned MV-75/MV-76 internal `3x` CV & MV-78 LLM ceiling reference kappas, bootstrap seeds, exhaustive verdict rules, Step 2 commands, and SHA-256 digests only; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv82-r313/` containing strictly `3` files after Step 1 (`freeze.json`, `sections_compat.jsonl`, `table_compat.jsonl`; `0` predictions, `0` evaluations).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `407914e51d` (`cpu:2`, thread cap `2`, `7m57s`), exit `0`, `gpu_inference_run = false`, `checkpoints_loaded = false`, `cloud_spend_usd = 0.0`, `60` checkpoints pinned; `verify-freeze` under `gq` lease `aaa6071748` (`cpu:2`, thread cap `2`, `3m41s`), exit `0`, `ok = true`.

## Scientific Objective & Zero-Leakage Design

MV-82 measures true out-of-batch zero-shot generalization of our existing `3x`-trained multi-head encoders (`MV-75` `ModernBERT-base` `149M` and `MV-76` `ModernBERT-large` `395M`, both `shared` and `only:role` arms) and out-of-batch transfer of `MV-79`'s nested-CV calibrated per-mark thresholds `t_{h,k}` on `MV-78`'s completely unseen `2,404` fresh sentences (`9` docs, `4` areas, `180` unique `(doc, section)` sections, `190` stretches, `3,601` total context sentences across those `180` sections).

- **Strict zero-leakage fold assignment:** All `9` MV-78 documents map verbatim onto the `MV-75`/`MV-76` `5`-fold document split (`fold 0: 2 docs / 583 sents`, `fold 1: 2 docs / 639 sents`, `fold 2: 2 docs / 86 sents`, `fold 3: 1 doc / 646 sents`, `fold 4: 2 docs / 450 sents`; `100%` verified across `mv78-r313/freeze.json`, `mv75-r313/plan.json`, and `mv76-r313/plan.json`, `0` document fold leakage). Every MV-78 document in fold `k` is scored **only** by the `3` selected `shared` checkpoints and `3` selected `only:role` checkpoints in `fold-{k}/` of `mv75-r313` and `mv76-r313` (which were trained strictly on `3x` folds `!= k` and never saw that document or any MV-78 sentence), and its marks are thresholded with `MV-79`'s fold-specific `t_{h,k}` (calibrated strictly on `3x` folds `!= k`).
- **Selected checkpoints (`60` total):**
  - `mv75-r313`: `shared` folds `0..4` use `s75001, s75002, s75003`; `only:role` folds `0..4` use `s75001, s75002, s75003` (`30` checkpoints).
  - `mv76-r313`: `shared` folds `0, 2, 3, 4` use `s76001, s76002, s76003`, while `shared` **fold `1`** uses the audited replacement seed `s76001, s76002, s76004` (resolved directly from `mv76-r313/predictions.json['selected_models']`); `only:role` folds `0..4` use `s76001, s76002, s76003` (`30` checkpoints).
- **Zero overlap verified:** `0` sentence-key `(doc, section, sentence)` overlap with `mv75-r313/table_compat.jsonl` (`3,633` rows) and `mv76-r313/table_compat.jsonl` (`3,633` rows); `0` document overlap with `MV-33` (`7` MV-33 docs checked on disk + `mv78-r313/freeze.json` `slice.exclusions` verified `0`).
- **Archived-plan verification post-PR-#1525:** Because PR #1525 (`MV-58`) updated `experiments/move_tagger_multi.py` after `mv75-r313` and `mv76-r313` were frozen, `experiments/d112_mv78_external_eval.py` implements a local fail-closed `_load_archived_plan(run_dir, label)` helper (leaving `move_tagger_multi.py` and `move_tagger_serve.py` untouched) that verifies all `files_sha256` against disk, validates `code_sha256` as a non-empty `dict[str, str]` of 64-hex SHA-256 digests, rebuilds `mtm.build_plan(held['files'])`, and asserts exact snapshot equality on every key except `code_sha256`.

## Frozen Evaluation Protocol (D-034)

- **Agreed-pair filtering:** Matches `move_tagger_multi` (`role_other_is_miss = false`, `include_heading_and_para_marks = false`, `max_tokens = 2048`): only sentences where Reader A and Reader B both answered and agreed on a head enter that head's evaluation (`role: 1,694`, `hedged: 2,314`, `boosted: 2,358`, `cites_source: 2,099`, `quantified: 2,303`, `evaluative: 2,062`, `comparative_or_contrastive: 2,279`, `scope_or_limitation: 2,307`, `causal_or_explanatory: 2,139`, `signposting_or_metadiscourse: 2,342`).
- **Whole-document cluster bootstrap (`2,000` draws):** Fixed seeds `MV75_BOOTSTRAP_SEED = 82100`, `MV76_BOOTSTRAP_SEED = 82200`, `SCALING_BOOTSTRAP_SEED = 82300`, `THRESHOLD_BOOTSTRAP_SEED = 82400` (`+100` for `mv76`). **Granularity note:** resampling `9` documents (vs. `24` documents in internal `3x` CV) yields coarser bootstrap confidence-interval granularity (`fold 2` has `86` sentences across `2` docs; `fold 3` has `646` sentences in `1` doc).
- **Pinned `MV-79` fold-specific thresholds `t_{h,k}` (`k = 0..4`):**

| Mark | `MV-75` (`ModernBERT-base`) `[k=0..4]` | `MV-76` (`ModernBERT-large`) `[k=0..4]` |
| --- | --- | --- |
| `hedged` | `[0.25, 0.45, 0.375, 0.375, 0.225]` | `[0.275, 0.4, 0.4, 0.275, 0.25]` |
| `boosted` | `[0.075, 0.075, 0.075, 0.075, 0.075]` | `[0.1, 0.1, 0.175, 0.125, 0.1]` |
| `cites_source` | `[0.425, 0.425, 0.425, 0.425, 0.4]` | `[0.2, 0.2, 0.2, 0.2, 0.2]` |
| `quantified` | `[0.325, 0.325, 0.225, 0.325, 0.325]` | `[0.3, 0.35, 0.3, 0.225, 0.3]` |
| `evaluative` | `[0.275, 0.325, 0.5, 0.5, 0.225]` | `[0.375, 0.4, 0.45, 0.45, 0.35]` |
| `comparative_or_contrastive` | `[0.3, 0.325, 0.275, 0.325, 0.275]` | `[0.325, 0.325, 0.325, 0.325, 0.325]` |
| `scope_or_limitation` | `[0.125, 0.1, 0.275, 0.125, 0.125]` | `[0.225, 0.225, 0.225, 0.225, 0.225]` |
| `causal_or_explanatory` | `[0.375, 0.4, 0.4, 0.4, 0.4]` | `[0.3, 0.375, 0.3, 0.3, 0.375]` |
| `signposting_or_metadiscourse` | `[0.275, 0.25, 0.225, 0.175, 0.275]` | `[0.225, 0.225, 0.225, 0.325, 0.2]` |

- **Pre-registered exhaustive verdicts (`PASSING_MARKS` = the `7` non-rare marks):**
  1. `external_generalization` (on `MV-76` `shared` at `0.50`, vs. pinned internal `3x` `mv76_internal_role = 0.691148`):
     - `"holds_externally"`: `mv76_shared_role >= 0.60` AND `(mv76_shared_role - mv76_internal_role) >= -0.05` AND `sum(mv76_mark_050[m] >= 0.60 for m in PASSING_MARKS) >= 5`.
     - `"partial_external_generalization"`: not `"holds_externally"` AND (`mv76_shared_role >= 0.55` OR `sum(mv76_mark_050[m] >= 0.60 for m in PASSING_MARKS) >= 4`).
     - `"degrades_externally"`: otherwise.
  2. `external_backbone_scaling` (`MV-76` minus `MV-75` on `shared__role`, `9`-doc paired bootstrap 95% CI):
     - `"large_beats_base_externally"` if `delta_role_ci_lo > 0.0`; `"large_neutral_externally"` if `delta_role_ci_lo <= 0.0 <= delta_role_ci_hi`; `"base_beats_large_externally"` if `delta_role_ci_hi < 0.0`.
  3. `mv79_threshold_transfer` (separately for `mv75` and `mv76` on `PASSING_MARKS`):
     - `"thresholds_transfer_safely_with_gain"`: `all(delta_ci_hi[m] >= -0.02)` AND `any(delta_ci_lo[m] > 0.0)`.
     - `"thresholds_transfer_safely_neutral"`: `all(delta_ci_hi[m] >= -0.02)` AND `not any(delta_ci_lo[m] > 0.0)`.
     - `"thresholds_regressed_keep_050"`: otherwise (`any(delta_ci_hi[m] < -0.02)`).

## Step 2 Precondition (Mandatory Before Any Checkpoint Inference)

MV-82 Step 2 (`score` & `evaluate`) is executed **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`e8b707c1ce0e`) | `9ef897c865` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests (`f67184aeb66c`) | `99f3347425` | `cpu:2` | 2 | 0 | `7` tests OK, `0` skipped (`1.633 s`) |
| Step 1 `freeze` | `407914e51d` | `cpu:2` | 2 | 0 | `0` GPU inference, `0` checkpoint loads, `$0.00` USD, strictly `3` private files + preregistration JSON (`7m57s`) |
| Step 1 `verify-freeze` | `aaa6071748` | `cpu:2` | 2 | 0 | `ok = true`, all `60` checkpoint hashes + archived plans + `3` freeze files + prereg + code hashes verified (`3m41s`) |

## Pinned Hashes (sha256)

- **MV-82 Step 1 private files (`/work/embed-write/output/moves/mv82-r313/`):**
  - `freeze.json`: `85f9e694a76ae749c2cd09fe63581c640a09bd1bc93e10ad18b9d1b655f69502`
  - `sections_compat.jsonl`: `0713f83eae616676ec4898b8b8316515c8a7ff82df21eca08aad1d4e1b8e3f4a`
  - `table_compat.jsonl`: `a41161dab2cbafca804bdf92a86e890392622aa3aa7f45abe0ec5dc1d04003db`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_mv78_external_eval.json`: `4631f98b6d8f48a7cec0988e954e28d67dc9ae497f3611c7f64c10a7c34e6c37`
  - `experiments/d112_mv78_external_eval.py`: `6b4fc7f36a6fce1a04930402cf09fcd06ee0447737b924528b06b0367dc8ce7d`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/moves_inventory.py`: `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`
- **Upstream audited inputs (`mv78`, `mv75`, `mv76`, `mv79`):** all `16` upstream file SHA-256s and all `60` selected checkpoint `.safetensors` + `.json` SHA-256s are pinned verbatim in `experiments/preregistration/d112_mv78_external_eval.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero checkpoint loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-82 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv78_external_eval verify-freeze \
  --out /work/embed-write/output/moves/mv82-r313 \
  --record experiments/preregistration/d112_mv78_external_eval.json

# 2. Score MV-78 fold-k sections strictly with fold-k MV-75 and MV-76 checkpoints (~3 min RTX 3090)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 10m -n "embed-write MV-82 score" -- \
  env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv78_external_eval score \
  --out /work/embed-write/output/moves/mv82-r313 \
  --record experiments/preregistration/d112_mv78_external_eval.json

# 3. Evaluate external generalization, paired scaling, and MV-79 threshold transfer
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-82 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_mv78_external_eval evaluate \
  --out /work/embed-write/output/moves/mv82-r313 \
  --record experiments/preregistration/d112_mv78_external_eval.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv78_external_eval.py` is CLI-only and unwired in product code until MV-46 / G-01 / G-04 pass.
- **Step 1 only:** Zero GPU inference and zero real `.safetensors` checkpoint loads in this PR (`gpu_inference_run = false`, `checkpoints_loaded = false`); Step 2 (`score`, `evaluate`, `docs/discovery/d112-mv78-external-eval-results-r313.md`, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **9-document cluster granularity:** Whole-document bootstrap resamples `9` documents (coarser CI granularity than `24`-doc `3x` CV).
- **Provisional / LLM-built:** Carries zero expert/operator judgment and decides nothing for MV-33, MV-43, MV-44, or MV-46.
