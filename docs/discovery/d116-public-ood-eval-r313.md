# OOD-01 · D-116 Cross-Domain Public OOD Evaluation of Audited `5×` `MV-84`: Step 1 D-034 Freeze

> **Disclaimer (D-116, D-112, D-110, D-034, D-039):** This is a strictly **LLM-built / provisional** cross-domain public out-of-distribution (OOD) evaluation of D-023-audited **`5×` `MV-84`** (`ModernBERT-large` `395M`, 5 folds × 3 seeds = 15 checkpoints; PR #1549). The evaluation pool uses **exclusively verified permissive-license arXiv papers (`CC BY 4.0` / `CC BY-SA 4.0`) and US public-domain Project Gutenberg non-fiction prose** stored strictly separate from the private corpus under gitignored `/work/embed-write/output/public-ood-eval/`. The locked private `test_half` and `input/` are **completely untouched** (zero overlap, zero reads). This is **NOT** a gate pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM teacher calls**, **zero GPU runs / `MV-84` inference**, **zero `np.load` calls**, **zero private corpus reads**, and **`$0.00` USD** cloud spend.

- **Row & lane:** `OOD-01` Step 1 of `docs/todo-01-experiments.md` (authorized by **D-116** in `docs/decisions.md`, 2026-12-16), lane `R313/A479` (repaired in `A479-2` per D-034 strong-model review).
- **Module & tests:** `experiments/d116_public_ood_eval.py` (`fetch`, `rebuild-sections`, `freeze`, `verify-freeze`, `label`, `score`, `evaluate`, CLI; caller: CLI, unwired in product code by design), `tests/test_d116_public_ood_eval.py` (100% offline TDD suite on `.venv` without `torch`; `35` targeted + I9 guard tests OK, `0` failed, `0` skipped under `gq` lease `5cf861caa6`, `cpu:2`, thread cap `2`). Leaves all prior `experiments/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d116_public_ood_eval.json` (aggregate structural counts, domain distribution, license summary, frozen `t_in_domain` thresholds, SHA-256 digests, frozen protocol, exhaustive 4-axis verdicts, and Step 2 commands only; zero private corpus text or IDs).
- **Private/gitignored pool folder:** `/work/embed-write/output/public-ood-eval/` containing strictly Step 1 files (`raw/` with 40 raw downloads, `sections.jsonl`, `manifest.json`, `eval_plan.json`, `freeze.json`) and **zero** Step 2 outputs (`labels_*.jsonl`, `mv84_predictions.npz`, or `results.json`).
- **Offline rebuild, freeze & verify-freeze evidence:** `rebuild-sections` offline from existing `raw/` (`gq` lease `0c8c0ea621`) + `freeze` + `verify-freeze` under `gq` lease `cd178a2000` (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`), exit `0`, `ok = true`.

## Public OOD Pool Summary (40 Documents, 8 Domain Strata, 3,360 Eval Sentences)

| Domain Stratum | Super-Domain | Source | Docs | Eval Sentences |
| --- | --- | --- | ---: | ---: |
| `arxiv_cs` | `stem_arxiv` | arXiv HTML5 | 5 | 420 |
| `arxiv_physics` | `stem_arxiv` | arXiv HTML5 | 5 | 420 |
| `arxiv_eess` | `stem_arxiv` | arXiv HTML5 | 5 | 420 |
| `arxiv_qbio` | `stem_arxiv` | arXiv HTML5 | 5 | 420 |
| `arxiv_stat` | `stem_arxiv` | arXiv HTML5 | 5 | 420 |
| `arxiv_econ_soc` | `stem_arxiv` | arXiv HTML5 | 5 | 420 |
| `gutenberg_essays_humanities` | `gutenberg_prose` | Project Gutenberg | 5 | 420 |
| `gutenberg_social_treatises` | `gutenberg_prose` | Project Gutenberg | 5 | 420 |
| **Total** | **`stem_arxiv`: 30 / `gutenberg_prose`: 10** | **arXiv + PG** | **40** | **3,360** |

- **Sections & stretches:** `433` total body sections segmented via `service/segment.py` (`pysbd-0.3.4`, Gutenberg chapters bounded to `<= 50` sentences / `<= 7,000` chars with TOC-stub exclusion), `259` deterministic non-overlapping stretches (`STRETCH_SEED = 116000`), `84` eval sentences per document (`2,520` `stem_arxiv`, `840` `gutenberg_prose`), plus `30`-chunk (`204`-sentence) seeded intra-reader relabel subset stratified across all `8` domains (`RELABEL_SEED = 116050`). Hard prompt budget verified in `freeze()`: `max_role_prompt_bytes = 38,441` (`<= 45,000`), `max_mark_prompt_bytes = 11,830` (`<= 20,000`).
- **Verified License & Public-Domain Provenance (`manifest.json`):**
  - `CC BY 4.0`: `29` documents
  - `CC BY-SA 4.0`: `1` document
  - `Public Domain (Project Gutenberg)`: `10` documents
  - `0` arXiv non-exclusive-only, `0` CC BY-NC/ND, `0` unverified licenses.
  - Every document's source URL, license URL, verification UTC timestamp, `raw_sha256`, and `clean_sha256` are recorded in `/work/embed-write/output/public-ood-eval/manifest.json` (`sha256`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`).

## Frozen Protocol, Invariant I9 Guards & Exhaustive Verdicts (D-034, D-116)

- **Strict I9 isolation:**
  - `fetch` fails closed unless `--allow-network` is explicitly passed on the CLI and restricts requests to `arxiv.org`, `export.arxiv.org`, `www.gutenberg.org`, and `gutenberg.org` via `service.network_guard`.
  - `experiments/d116_public_ood_eval.py` imports cleanly on `.venv` without `torch`; `score()` verifies `enc_cfg['files_sha256']` before loading, lazy-imports `torch`/`transformers` after setting `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, passes `local_files_only=True, use_kernels=False, output_loading_info=True`, and fails closed on `missing_keys`, `mismatched_keys`, or `use_kernels=True`.
- **Dual-teacher closed-labelling (Step 2 `label`):** verbatim D-112 v3 scheme/prompts (`experiments/d112_v3_scheme.py`, unmodified) on `<= 10`-sentence sub-chunks (`max_tokens = 4096`, `timeout = 300 s`, per-chunk checkpointing, `v3run._TransientError` retry with exponential backoff) using local `c0.gemma-26b` (`A`) and `c2.qwen3.8-27b-hq` (`B`) via `llama-swap` (`$GQ_MODEL`, `$0.00` USD cloud spend), plus `30`-chunk (`204`-sentence) intra-reader relabel check (`--relabel`) wired into `evaluate()`.
- **Zero-shot `MV-84` scoring (Step 2 `score`):** all `15` audited `MV-84` checkpoints (`fold-{0..4}` × `shared-s8400{1,2,3}`), streamed one checkpoint at a time on full section context windows -> 15-model mean ensemble (+ fold-0 3-seed diagnostic).
- **Offline evaluation (Step 2 `evaluate`):** overall + `8` per-domain + `2` super-domain (`stem_arxiv` vs `gutenberg_prose`) breakdowns; explicit `'unsure'` teacher mark filtering & rate reporting; intra-reader relabel exact-match / κ for Readers A and B; all `9` marks κ at `0.50` AND frozen in-domain `t_in_domain` (pinned from `mv90-r313/results.json`, zero OOD threshold tuning, fail-closed if missing) + PR-AUC / ROC-AUC (explicitly including rare marks `boosted` and `scope_or_limitation`); `max_prob` error-detection AUROC & selective triage (`cov = 0.70`, empty-agreed guarded); `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOTSTRAP_SEED = 116100`, linear quantiles `[0.025, 0.975]`).
- **4 Exhaustive Pre-Registered Verdicts (`evaluate_verdicts`):**
  1. `ood_teacher_agreement_verdict`:
     - `ood_teachers_reliable`: `teacher_role_kappa_ci_lo >= 0.50` AND `outside_rate <= 0.15`
     - `ood_teachers_moderate`: otherwise if `teacher_role_kappa >= 0.45`
     - `ood_teachers_unreliable_on_ood`: otherwise
  2. `ood_role_generalization_verdict`:
     - `strong_ood_generalization`: `mv84_role_kappa >= 0.65` AND `mv84_role_kappa_ci_lo >= 0.60`
     - `moderate_ood_generalization`: otherwise if `mv84_role_kappa >= 0.55` AND `mv84_role_kappa_ci_lo >= 0.50`
     - `weak_ood_generalization`: otherwise
  3. `ood_marks_generalization_verdict` (evaluated on `kappa_050`; `kappa_t_in_domain` reported alongside):
     - `all_7_passing_marks_generalize`: all `7` passing marks have `kappa_050 >= 0.60`
     - `majority_passing_marks_generalize`: `>= 5` of `7` passing marks have `kappa_050 >= 0.60`
     - `marks_degrade_strongly_ood`: otherwise
  4. `ood_stem_vs_prose_gap_verdict`:
     - `transfers_across_stem_and_prose`: `gutenberg_role_kappa >= 0.55` AND `stem_minus_prose_ci_hi <= 0.15`
     - `stem_only_prose_degrades`: `stem_minus_prose_ci_lo > 0.10` OR `gutenberg_role_kappa < 0.50`
     - `stem_vs_prose_gap_uncertain`: otherwise

## Pinned Hashes (SHA-256)

- **Public OOD pool (`/work/embed-write/output/public-ood-eval/`):**
  - `manifest.json`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`
  - `sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
  - `eval_plan.json`: `b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d`
  - `freeze.json`: `f9977c74625796bddf25eae2323522898666be8efcb3f990b030a30a627f8c38`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d116_public_ood_eval.json`: `2399e1351ee5d5eafa577e7537b7a106057df13e8e3a61a8720ef35ebe4b0bb2`
  - `experiments/d116_public_ood_eval.py`: `c03063d924b538aa0c231fa4dc697d457ef619f4747eda26b35df302cf3aafb8`
- **Audited `MV-84` & `MV-90` inputs:** `mv84-r313/{config.json,results.json}`, all `30` checkpoint files (`fold-{0..4}/shared-s8400{1,2,3}.{safetensors,json}`), and `mv90-r313/results.json` (`sha256`: `78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03`, source of frozen `t_in_domain` thresholds) are pinned by SHA-256 in `experiments/preregistration/d116_public_ood_eval.json`.

## Step 2 Commands (Only After Step 1 Passes Strong-Model D-034 Review & Merges)

```sh
# 1. Verify Step 1 freeze integrity (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-01 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval verify-freeze \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --mv90-results /work/embed-write/output/moves/mv90-r313/results.json \
  --record experiments/preregistration/d116_public_ood_eval.json

# 2. Dual-teacher closed-labelling + intra-reader relabel: Reader A (c0.gemma-26b) + D-089 unload
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 90m -n "embed-write OOD-01 label A" -- \
  bash -c 'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval label --reader A --model "$GQ_MODEL" --out /work/embed-write/output/public-ood-eval --mv84-dir /work/embed-write/output/moves/mv84-r313 --mv90-results /work/embed-write/output/moves/mv90-r313/results.json --record experiments/preregistration/d116_public_ood_eval.json'
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 15m -n "embed-write OOD-01 relabel A" -- \
  bash -c 'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval label --reader A --relabel --model "$GQ_MODEL" --out /work/embed-write/output/public-ood-eval --mv84-dir /work/embed-write/output/moves/mv84-r313 --mv90-results /work/embed-write/output/moves/mv90-r313/results.json --record experiments/preregistration/d116_public_ood_eval.json'
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 1m -n "OOD-01 unload A" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.gemma-26b

# 3. Dual-teacher closed-labelling + intra-reader relabel: Reader B (c2.qwen3.8-27b-hq) + D-089 unload
/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 90m -n "embed-write OOD-01 label B" -- \
  bash -c 'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval label --reader B --model "$GQ_MODEL" --out /work/embed-write/output/public-ood-eval --mv84-dir /work/embed-write/output/moves/mv84-r313 --mv90-results /work/embed-write/output/moves/mv90-r313/results.json --record experiments/preregistration/d116_public_ood_eval.json'
/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 15m -n "embed-write OOD-01 relabel B" -- \
  bash -c 'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval label --reader B --relabel --model "$GQ_MODEL" --out /work/embed-write/output/public-ood-eval --mv84-dir /work/embed-write/output/moves/mv84-r313 --mv90-results /work/embed-write/output/moves/mv90-r313/results.json --record experiments/preregistration/d116_public_ood_eval.json'
/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 1m -n "OOD-01 unload B" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.qwen3.8-27b-hq

# 4. Zero-shot MV-84 15-checkpoint offline scoring on RTX 3090
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 30m -n "embed-write OOD-01 MV-84 score" -- \
  env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/.venv/bin/python -m experiments.d116_public_ood_eval score \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --mv90-results /work/embed-write/output/moves/mv90-r313/results.json \
  --record experiments/preregistration/d116_public_ood_eval.json

# 5. Offline evaluation, cluster bootstrap 95% CIs, and 4 exhaustive verdicts (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write OOD-01 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval evaluate \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --mv90-results /work/embed-write/output/moves/mv90-r313/results.json \
  --record experiments/preregistration/d116_public_ood_eval.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d116_public_ood_eval.py` is CLI-only and unwired in product code.
- **Step 1 / Step 1b only (strictly pre-evaluation):** Zero label/prediction reads, zero `np.load` calls, and neither `table_compat.jsonl` nor `results.json` exists. Step 2b (`verify-freeze` -> `build-table` -> `evaluate`, results report, D-023 clean-room audit) runs only after this Step 1b PR passes independent strong-model D-034 review and merges.
- **Private corpus untouched:** Zero overlap with private `input/` or locked `test_half`.

## D-034 Pre-Evaluation Amendment (Step 1b · Lane `R313/A489`)

- **Why this amendment is required:** Step 2 lane `R313/A483` completed 100% of zero-shot `MV-84` 15-checkpoint scoring (`3,360/3,360` sentences) and `495/500` main chunks + `30/30` relabel chunks per reader (`c0.gemma-26b` and `c2.qwen3.8-27b-hq`), hitting `10/500` deterministic `status='partial'` chunks (`5` Reader A = `18` sentences, `5` Reader B = `20` sentences, `0` overlap = `38/3,360` = `1.13%`; all `finish_reason='stop'`, `cut=False`, reproduced identically on retry at `temperature=0`). Frozen `_build_table_compat()` raised `SystemExit` on any missing sentence, blocking `table_compat.jsonl` construction and `evaluate()`.
- **Strict pre-evaluation blindness preserved:** All 6 raw Step-2 files from `A483` remain untouched on disk in `/work/embed-write/output/public-ood-eval/` with **zero** label/prediction/text reads, **zero** `np.load` calls, **zero** LLM calls, **zero** GPU runs, and **`$0.00` USD** spend. Neither `table_compat.jsonl` nor `results.json` exists.
- **Operational amendment (`experiments/d116_public_ood_eval.py`):**
  - Introduces `MIN_TEACHER_COVERAGE = 0.95` (recorded in `freeze.json` and `experiments/preregistration/d116_public_ood_eval.json`, verified fail-closed in `verify-freeze`, `_build_table_compat()`, and `evaluate()`).
  - `_build_table_compat()` continues to index strictly `status == 'ok'` chunks only (never cherry-picking partial chunks), retains all `3,360` eval sentences in exact 1:1 alignment with `mv84_predictions.npz` with `role[r]=None` / `agreed_role=None` / `marks[m][r]=None` / `agreed_marks[m]=None` / `teacher_complete=False` on missing sentences, and fails closed if dual-teacher coverage `< 0.95`.
  - Adds pure-CPU CLI subcommand `build-table` (`verify_freeze()` -> `_build_table_compat()`, `0` LLM calls).
  - Updates `evaluate()` to compute dual-teacher κ and `outside_rate` strictly over `complete_mask` (`role['A']` and `role['B']` both valid) overall, per domain, and per super-domain; compute `teacher_marks[m]` unsure counts/rates strictly over `complete_mask` rows (reporting `n_missing_teacher` separately so missing teacher rows are never miscounted as `'unsure'`); skip `row['role'][reader] is None` rows in `_evaluate_relabel()`; and record a `'coverage'` summary block in `results.json` plus `n_complete` / `teacher_coverage` per domain and super-domain.
  - **Unchanged under D-034:** `pool_sha256` (`manifest.json`, `sections.jsonl`, `eval_plan.json`), `mv84_sha256`, `t_in_domain`, `mv90_results_sha256`, `population`, `bootstrap` (`2,000` draws, `BOOTSTRAP_SEED = 116100`), and all `4` pre-registered `verdict_rules` (`evaluate_verdicts`) are **100% identical** to Step 1 (`f9977c74625796bddf25eae2323522898666be8efcb3f990b030a30a627f8c38`).
- **Immutable Step-2 raw artifact pinning (`freeze --pin-step2-raw`, `gq` lease `267a7f3a8a`, `cpu:2`, thread cap `2`):**
  - Original Step-1 `freeze.json` SHA-256: `f9977c74625796bddf25eae2323522898666be8efcb3f990b030a30a627f8c38`
  - Updated Step-1b `freeze.json` SHA-256: `495649f3ba97fbbb4a11300bc5fa1f9e7dbf3bbb760d69084db2e5fadde1ce6f`
  - Updated `experiments/preregistration/d116_public_ood_eval.json` SHA-256: `0f655944f682e26ac146c9926dd6d5e6cd4ee7629a117eea4f87a5a39c23b5d6`
  - Updated `experiments/d116_public_ood_eval.py` SHA-256: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - Pinned preserved `A483` raw Step-2 files (`step2_raw_sha256`, hashed as raw bytes only, verified fail-closed by `verify-freeze`):
    - `labels_A.jsonl`: `9f03d5483097bb3dae5e7b006d9ea3cd493c84a9838067b0a9597d9710dc26cf`
    - `relabel_A.jsonl`: `b64329b0e3d847c8aae3ca3ff154219a2eae7242e0db6bfe1b0db4d9d5970db1`
    - `labels_B.jsonl`: `51f767ae8c46716be663e762181a10f901d5ff82fd2355bcc909b3d8a1634430`
    - `relabel_B.jsonl`: `51edb5451f4d280b492ff0a4cffaaa388e66e6ce13bc36c8a5569fbaa3395ed9`
    - `mv84_predictions.npz`: `f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927`
    - `mv84_predictions.json`: `47571dcb6136b5396dc752a60c5b398252b20da9ffd2660690257dda3fb20b34`

### Step 2b Commands (Pure CPU, ~15 s, Only After Step 1b Passes Strong-Model D-034 Review & Merges)

```sh
# 1. Verify Step 1b freeze + all 6 pinned A483 raw Step-2 files (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-01 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval verify-freeze \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --mv90-results /work/embed-write/output/moves/mv90-r313/results.json \
  --record experiments/preregistration/d116_public_ood_eval.json

# 2. Build table_compat.jsonl from status=="ok" chunks only (MIN_TEACHER_COVERAGE = 0.95, pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-01 build-table" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval build-table \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --mv90-results /work/embed-write/output/moves/mv90-r313/results.json \
  --record experiments/preregistration/d116_public_ood_eval.json

# 3. Offline evaluation, cluster bootstrap 95% CIs, and 4 exhaustive verdicts (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write OOD-01 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval evaluate \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --mv90-results /work/embed-write/output/moves/mv90-r313/results.json \
  --record experiments/preregistration/d116_public_ood_eval.json
```
