# OOD-01 · D-116 Cross-Domain Public OOD Evaluation of Audited `5×` `MV-84`: Step 1 D-034 Freeze

> **Disclaimer (D-116, D-112, D-110, D-034, D-039):** This is a strictly **LLM-built / provisional** cross-domain public out-of-distribution (OOD) evaluation of D-023-audited **`5×` `MV-84`** (`ModernBERT-large` `395M`, 5 folds × 3 seeds = 15 checkpoints; PR #1549). The evaluation pool uses **exclusively verified permissive-license arXiv papers (`CC BY 4.0` / `CC BY-SA 4.0`) and US public-domain Project Gutenberg non-fiction prose** stored strictly separate from the private corpus under gitignored `/work/embed-write/output/public-ood-eval/`. The locked private `test_half` and `input/` are **completely untouched** (zero overlap, zero reads). This is **NOT** a gate pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM teacher calls**, **zero GPU runs / `MV-84` inference**, **zero `np.load` calls**, **zero private corpus reads**, and **`$0.00` USD** cloud spend.

- **Row & lane:** `OOD-01` Step 1 of `docs/todo-01-experiments.md` (authorized by **D-116** in `docs/decisions.md`, 2026-12-16), lane `R313/A479`.
- **Module & tests:** `experiments/d116_public_ood_eval.py` (`fetch`, `freeze`, `verify-freeze`, `label`, `score`, `evaluate`, CLI; caller: CLI, unwired in product code by design), `tests/test_d116_public_ood_eval.py` (100% offline TDD suite on `.venv` without `torch`; TDD red commit `f1bda212fa1f91bad0bbc9a08e295ee7d1181687` under `gq` lease `eedb65d147`, green targeted + I9 guard run `30` tests OK, `0` failed, `0` skipped under `gq` lease `1d5811f6d3`, `cpu:2`, thread cap `2`). Leaves all prior `experiments/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d116_public_ood_eval.json` (aggregate structural counts, domain distribution, license summary, SHA-256 digests, frozen protocol, exhaustive 4-axis verdicts, and Step 2 commands only; zero private corpus text or IDs).
- **Private/gitignored pool folder:** `/work/embed-write/output/public-ood-eval/` containing strictly Step 1 files (`raw/` with 40 raw downloads, `sections.jsonl`, `manifest.json`, `eval_plan.json`, `freeze.json`) and **zero** Step 2 outputs (`labels_*.jsonl`, `mv84_predictions.npz`, or `results.json`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `634b3b7e46` (`cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`), exit `0`, `ok = true`.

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

- **Sections & stretches:** `359` total body sections segmented via `service/segment.py` (`pysbd-0.3.4`), `265` deterministic non-overlapping stretches (`STRETCH_SEED = 116000`), `84` eval sentences per document (`2,520` `stem_arxiv`, `840` `gutenberg_prose`), plus `200`-sentence seeded intra-reader relabel subset (`RELABEL_SEED = 116050`).
- **Verified License & Public-Domain Provenance (`manifest.json`):**
  - `CC BY 4.0`: `29` documents
  - `CC BY-SA 4.0`: `1` document
  - `Public Domain (Project Gutenberg)`: `10` documents
  - `0` arXiv non-exclusive-only, `0` CC BY-NC/ND, `0` unverified licenses.
  - Every document's source URL, license URL, verification UTC timestamp, `raw_sha256`, and `clean_sha256` are recorded in `/work/embed-write/output/public-ood-eval/manifest.json` (`sha256`: `1913a4db5b348258edaa619a1e8ac7cca0b3e495e8b2ca41a483558f41b9a5b4`).

## Frozen Protocol, Invariant I9 Guards & Exhaustive Verdicts (D-034, D-116)

- **Strict I9 isolation:**
  - `fetch` fails closed unless `--allow-network` is explicitly passed on the CLI and restricts requests to `arxiv.org`, `export.arxiv.org`, `www.gutenberg.org`, and `gutenberg.org` via `service.network_guard`.
  - `experiments/d116_public_ood_eval.py` imports cleanly on `.venv` without `torch`; `score()` lazy-imports `torch`/`transformers` after setting `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, passes `local_files_only=True, use_kernels=False, output_loading_info=True`, and fails closed on `missing_keys`, `mismatched_keys`, or `use_kernels=True`.
- **Dual-teacher closed-labelling (Step 2 `label`):** verbatim D-112 v3 scheme/prompts (`experiments/d112_v3_scheme.py`, unmodified) on local `c0.gemma-26b` (`A`) and `c2.qwen3.8-27b-hq` (`B`) via `llama-swap` (`$GQ_MODEL`, resumable per stretch, `$0.00` USD cloud spend), plus `200`-sentence intra-reader relabel check.
- **Zero-shot `MV-84` scoring (Step 2 `score`):** all `15` audited `MV-84` checkpoints (`fold-{0..4}` × `shared-s8400{1,2,3}`), streamed one checkpoint at a time on full section context windows -> 15-model mean ensemble (+ fold-0 3-seed diagnostic).
- **Offline evaluation (Step 2 `evaluate`):** overall + `8` per-domain + `2` super-domain (`stem_arxiv` vs `gutenberg_prose`) breakdowns; all `9` marks κ at `0.50` AND frozen in-domain `t_in_domain` (zero OOD threshold tuning) + PR-AUC / ROC-AUC (explicitly including rare marks `boosted` and `scope_or_limitation`); `max_prob` error-detection AUROC & selective triage (`cov = 0.70`); `2,000`-draw whole-document cluster bootstrap 95% CIs (`BOOTSTRAP_SEED = 116100`, linear quantiles `[0.025, 0.975]`).
- **4 Exhaustive Pre-Registered Verdicts (`evaluate_verdicts`):**
  1. `ood_teacher_agreement_verdict`:
     - `ood_teachers_reliable`: `teacher_role_kappa_ci_lo >= 0.50` AND `outside_rate <= 0.15`
     - `ood_teachers_moderate`: otherwise if `teacher_role_kappa >= 0.45`
     - `ood_teachers_unreliable_on_ood`: otherwise
  2. `ood_role_generalization_verdict`:
     - `strong_ood_generalization`: `mv84_role_kappa >= 0.65` AND `mv84_role_kappa_ci_lo >= 0.60`
     - `moderate_ood_generalization`: otherwise if `mv84_role_kappa >= 0.55` AND `mv84_role_kappa_ci_lo >= 0.50`
     - `weak_ood_generalization`: otherwise
  3. `ood_marks_generalization_verdict`:
     - `all_7_passing_marks_generalize`: all `7` passing marks have `kappa >= 0.60`
     - `majority_passing_marks_generalize`: `>= 5` of `7` passing marks have `kappa >= 0.60`
     - `marks_degrade_strongly_ood`: otherwise
  4. `ood_stem_vs_prose_gap_verdict`:
     - `transfers_across_stem_and_prose`: `gutenberg_role_kappa >= 0.55` AND `stem_minus_prose_ci_hi <= 0.15`
     - `stem_only_prose_degrades`: `stem_minus_prose_ci_lo > 0.10` OR `gutenberg_role_kappa < 0.50`
     - `stem_vs_prose_gap_uncertain`: otherwise

## Pinned Hashes (SHA-256)

- **Public OOD pool (`/work/embed-write/output/public-ood-eval/`):**
  - `manifest.json`: `1913a4db5b348258edaa619a1e8ac7cca0b3e495e8b2ca41a483558f41b9a5b4`
  - `sections.jsonl`: `789d3e8d2288056fbf5ffa6fff8f0684a7db614d146f0e4703c013b459506b6b`
  - `eval_plan.json`: `3fc6a90b47cecbfab20a518c1dc20ed18db98a5ba15a9514ab57a8cc1d861bbb`
  - `freeze.json`: `dad26c8c349cd417c9ea68aeabd765f79ac28f503d56c0daea89c538c5a3eb28`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d116_public_ood_eval.json`: `4100906fb4bf618cb046dcefcf24121144e63d524864173202d103035d9a1d51`
  - `experiments/d116_public_ood_eval.py`: `dbab273f5db9d1c3269b7b01b688fb618ce2c1123bd1796d3ffe56f53421d74e`
- **Audited `MV-84` inputs:** `mv84-r313/{config.json,results.json}` and all `30` checkpoint files (`fold-{0..4}/shared-s8400{1,2,3}.{safetensors,json}`) are pinned by SHA-256 in `experiments/preregistration/d116_public_ood_eval.json`.

## Step 2 Commands (Only After Step 1 Passes Strong-Model D-034 Review & Merges)

```sh
# 1. Verify Step 1 freeze integrity (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write OOD-01 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval verify-freeze \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --record experiments/preregistration/d116_public_ood_eval.json

# 2. Dual-teacher closed-labelling: Reader A (c0.gemma-26b) + D-089 unload
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 90m -n "embed-write OOD-01 label A" -- \
  bash -c 'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval label --reader A --model "$GQ_MODEL" --out /work/embed-write/output/public-ood-eval --mv84-dir /work/embed-write/output/moves/mv84-r313 --record experiments/preregistration/d116_public_ood_eval.json'
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 1m -n "OOD-01 unload A" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.gemma-26b

# 3. Dual-teacher closed-labelling: Reader B (c2.qwen3.8-27b-hq) + D-089 unload
/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 90m -n "embed-write OOD-01 label B" -- \
  bash -c 'PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval label --reader B --model "$GQ_MODEL" --out /work/embed-write/output/public-ood-eval --mv84-dir /work/embed-write/output/moves/mv84-r313 --record experiments/preregistration/d116_public_ood_eval.json'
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
  --record experiments/preregistration/d116_public_ood_eval.json

# 5. Offline evaluation, cluster bootstrap 95% CIs, and 4 exhaustive verdicts (pure CPU)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write OOD-01 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d116_public_ood_eval evaluate \
  --out /work/embed-write/output/public-ood-eval \
  --mv84-dir /work/embed-write/output/moves/mv84-r313 \
  --record experiments/preregistration/d116_public_ood_eval.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d116_public_ood_eval.py` is CLI-only and unwired in product code.
- **Step 1 only:** Zero LLM calls, zero GPU/MV-84 inference, zero `np.load` calls, and zero Step 2 outputs in this PR. Step 2 (`label`, `score`, `evaluate`, results report, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Private corpus untouched:** Zero overlap with private `input/` or locked `test_half`.
