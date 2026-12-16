# MV-95 · D-112 `5×` `ModernBERT-base` (`MV-88`) vs `ModernBERT-large` (`MV-84`) Complete `G-04` / `G-03` (`EX-02`) / `LY-01` Live-Editor Deployment Frontier: Step 1 D-034 blind freeze

> **Disclaimer (D-110, D-112, D-115, D-034, D-039, D-023, I9):** This is a strictly **LLM-built / provisional** deployment-frontier discovery benchmark comparing `5×` `ModernBERT-base` (`149M`, `MV-88`) against `5×` `ModernBERT-large` (`395M`, `MV-84`) across `K=1` and `K=3` on all `24` non-MV-33 discovery documents (`6,037` zero-overlap eval sentences / `327` unique sections / `5` verbatim document folds, zero document leakage, private `test_half` untouched) using **100% locally cached offline models (invariant I9, `$0.00` USD, `0` LLM requests, `0` new training fits)**. It is **NOT** a `G-03` or `G-04` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data label, prediction, vector-value, or upstream `results.json` reads**, **zero `numpy.load` calls**, **zero `torch`/`transformers`/`tokenizers`/`safetensors` imports**, **zero GPU runs**, **zero LLM requests**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-95 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A488` (2026-12-16; directly following audited `MV-88` [`PR #1563`], `MV-90` [`PR #1555`], and `MV-92` [`PR #1562`] & freezing a second GPU Step 2 run ahead per D-102).
- **Module & tests:** `experiments/d112_5x_base_vs_large_deployment_frontier.py` (`verify_inputs`, `freeze`, `verify_freeze`, `evaluate_verdicts`, `summarize_latency_timings`, `extract`, `evaluate`, CLI; caller: CLI, unwired in product code by design until `G-03`/`G-04` pass), `tests/test_d112_5x_base_vs_large_deployment_frontier.py` (`8` tests, `0` failed, `0` skipped, running cleanly on `.venv` without `torch`; TDD red commit `d18138462a5c90a1348ff184da73a340a935cb6f` under `gq` lease `cced9a5f96`, green run under `gq` lease `ea3456e4fe`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` files, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json` (aggregate structural counts, 9-class role & 9-mark vocabularies, Parts A/B/C specifications, bootstrap seeds `95100`/`95200`/`95300`, `LY-01` latency benchmark specification, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and raw-byte SHA-256 digests for all `65` pinned upstream, checkpoint, and local offline model files; zero corpus text, zero document IDs, zero section IDs, zero headings, zero real-data label/prediction/vector/metric summaries).
- **Private freeze folder:** `/work/embed-write/output/moves/mv95-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `predictions_npz_loaded = false`, `vectors_npz_loaded = false`, `results_json_inspected = false`, `labels_inspected = false`, `gpu_runs = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` under `gq` lease `483eada43f` and `verify-freeze` under `gq` lease `c12d607aaa` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-112, D-115, I9)

MV-95 settles the live-editor fast-layer deployment trade-off between `5×` `ModernBERT-base` (`149M`, `MV-88`) and `5×` `ModernBERT-large` (`395M`, `MV-84`) across `K=1` vs `K=3` on all `24` non-MV-33 discovery documents (`6,037` zero-overlap eval sentences / `327` unique sections / `5` verbatim folds) across three operational modules (`2,000`-draw whole-document cluster bootstrap over `24` docs, seeds `PART_A_SEED = 95100`, `PART_B_SEED = 95200`, `PART_C_SEED = 95300`):

1. **Part A — `MV-88` Full 10-Head `G-04.2` / `G-04.4` / `LY-03` / `LY-07` Operational Disagreement, OOF Temperature Scaling, Selective Triage & Paired `MV-88` vs `MV-84` (`PART_A_SEED = 95100`):**
   - Full 10-head visibility bands (`<= 0.10` `show_provisional`, `(0.10, 0.30]` `cautious`, `> 0.30` `hide_provisional`) on `MV-88` (`role` + `9` binary marks at `0.50` and nested-CV `t_oof`).
   - Safeguarded 1D convex Newton-bisection OOF temperature scaling (`log(T) ∈ [-3, 3]`, `|g| <= 1e-12`, fit strictly on `fold != k`), `error_auroc`, `10`-bin `ECE`, `NLL`, `Brier`, tie-aware `AURC`/`E-AURC`, OOF `g04_10pct_policy`, `K=1` (seed-0 & 3-seed mean) vs `K=3` on `MV-88`.
   - Exact paired `MV-88 - MV-84` (`K=3`, `seed_0`, `k1_mean`) and `MV-84 K=1 - MV-88 K=3` with `2,000`-draw whole-document cluster bootstrap 95% CIs, plus fail-closed `<= 1e-12` parity verification of `MV-84` figures against pinned `mv90-r313/results.json`.
2. **Part B — `MV-88` OOF Hidden Representation (`768`-d) Cross-Document Exemplar Retrieval (`G-03.4` / `EX-02`) & Move Classification (`G-03.3`) (`PART_B_SEED = 95200`):**
   - Step 2 GPU `extract` extracts strictly out-of-fold `768`-d 3-seed mean-pooled last-hidden-state sentence representations from `MV-88`'s `fold-{k}` checkpoints (`shared-s8800{1,2,3}.safetensors`) on held-out fold-`k` documents only (`bf16` autocast, RTX 3090, `torch.cuda.synchronize()` before and after `reset_peak_memory_stats`, zero document leakage).
   - Task 1 OOF L2 multinomial logistic (`lambda = 1.0`, `||g||_inf <= 1e-10`) and Task 2 cross-document exemplar retrieval (`P@1`, `P@5`, `MRR`, strictly `same_doc_hits == 0`) for `mv88_oof_hidden` (`raw`, `doc_centred`), paired against `bge_m3_indep(doc_centred)` and `mv84_oof_hidden(raw)` (both fail-closed parity-checked `<= 1e-12` against pinned `mv92-r313/results.json`).
3. **Part C — `LY-01` (`< 100 ms/section`) Live Single-Section Streaming Latency & Peak VRAM (`PART_C_SEED = 95300`):**
   - Single-section `batch_size = 1` benchmark (`10` warmup sections excluded, `torch.cuda.synchronize()` around each of the `327` sections, `bf16` autocast on the same RTX 3090) using `fold-0` checkpoints for `MV-88` (`base`, `K=1` seed-0 & `K=3` 3-seed ensemble) and `MV-84` (`large`, `K=1` seed-0 & `K=3` 3-seed ensemble).
   - Reports `median_ms_per_section`, `p95_ms_per_section`, `mean_ms_per_section` (with cluster bootstrap 95% CI), `share_sections_under_100ms` (with cluster bootstrap 95% CI), `peak_vram_mb`, and paired latency deltas/speedups.

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `65` pinned files (`19` listed top-level upstream files across `mv88`/`mv84`/`mv90`/`mv92` + `30` `mv88` `fold-{0..4}` checkpoint/meta files + `6` `mv84` `fold-0` checkpoint/meta files + `10` local offline `ModernBERT-base`/`ModernBERT-large` files) as raw bytes only, and verify structural metadata, `mv88`/`mv84` table SHA-256 identity, `0` MV-33 overlap, and `0` fold leakage without reading any label, prediction, vector value, or upstream `results.json` content, without importing `torch`/`transformers`/`tokenizers`/`safetensors`, and without ever calling `numpy.load` (enforced by unit test `test_step1_blindness_forbids_np_load_torch_and_real_data_reads`).

## Verified Structural Counts (Zero Overlap, Zero Fold Leakage)

| Cohort | Docs | Sections | Paragraphs | Eval Sents | Context Sents | `MV-88`/`MV-84` Table Identity | MV-33 Overlap | Pinned Files |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `5×` pooled (`MV-88` / `MV-84`) | 24 | 327 | 3,301 | 6,037 | 7,241 | Identical SHA-256 | 0 / 7 | 65 |

- **Verbatim 5-fold document split (`0` document fold leakage):** fold 0 (`5` docs, `1,252` sents), fold 1 (`5` docs, `1,596` sents), fold 2 (`5` docs, `917` sents), fold 3 (`4` docs, `1,252` sents), fold 4 (`5` docs, `1,020` sents).
- **Pinned checkpoints:** `15` `MV-88` checkpoints (`fold-{0..4}` × seeds `{88001, 88002, 88003}`) + `3` `MV-84` `fold-0` checkpoints (seeds `{84001, 84002, 84003}`), with matching `.json` metadata files.

## Exhaustive 4-Axis Pre-Registered Verdicts (`evaluate_verdicts`, D-034)

1. **`base_triage_viability_verdict`:**
   - `base_clears_g04_bounds_and_triage_close_to_large`: `MV-88` `role_err <= 0.30` AND all `7` passing marks `err <= 0.10` AND paired `g04_10pct_coverage` `mv88 - mv84` `ci_lo >= -0.10`.
   - `base_clears_g04_bounds_with_wider_triage_gap`: `MV-88` `role_err <= 0.30` AND all `7` passing marks `err <= 0.10` (otherwise).
   - `base_fails_g04_visibility_bounds`: otherwise.
2. **`base_exemplar_retrieval_verdict`:**
   - `base_oof_matches_large_and_beats_bge`: `mv88 - bge` `delta_p5_ci_lo > 0.0` AND `delta_mrr_ci_lo > 0.0` AND `mv88 - mv84` `delta_p5_ci_lo >= -0.03`.
   - `base_oof_beats_bge_but_trails_large`: `mv88 - bge` `delta_p5_ci_lo > 0.0` AND `delta_mrr_ci_lo > 0.0` (otherwise).
   - `base_oof_fails_to_beat_bge`: otherwise.
3. **`live_latency_budget_verdict`:**
   - `both_k3_under_100ms`: both `MV-88 K=3` and `MV-84 K=3` `p95_ms_per_section <= 100.0`.
   - `base_k3_or_k1_unlocks_100ms_budget`: `MV-88 K=3 p95 <= 100.0` OR (`MV-88 K=1 p95 <= 100.0` AND `MV-84 K=3 p95 > 100.0`).
   - `only_k1_or_neither_under_100ms`: otherwise.
4. **`recommended_fast_layer_verdict`:**
   - `deploy_large_k3`: `MV-84 K=3 p95 <= 100.0`.
   - `deploy_large_k1`: `MV-84 K=1 p95 <= 100.0` AND `MV-84 K=1` beats `MV-88 K=3` on `role_kappa` (`ci_lo > 0.0`).
   - `deploy_base_k3`: `MV-88 K=3 p95 <= 100.0`.
   - `deploy_base_k1`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Run or Real-Data Read)

MV-95 Step 2 (`extract` on RTX 3090 -> `evaluate` on CPU) runs **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`d18138462a5c`) | `cced9a5f96` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Targeted unit tests | `ea3456e4fe` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`5.131 s`, no `torch`) |
| Step 1 `freeze` | `483eada43f` | `cpu:2` | 2 | 0 | `0` label/prediction/vector/metric reads, `0` `np.load`, `0` GPU runs, `$0.00` USD, strictly `1` private file (`freeze.json`) |
| Step 1 `verify-freeze` | `c12d607aaa` | `cpu:2` | 2 | 0 | `ok = true`, strictly `['freeze.json']`, all `65` pinned hashes verified |

## Pinned Hashes (sha256)

- **MV-95 Step 1 private file (`/work/embed-write/output/moves/mv95-r313/`):**
  - `freeze.json`: `1fabf72e38a7ed585ad61c3a60857043b2723ef9194cdd5abe497ddebf4a2022`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json`: `2f9e6f8961315e8de349b4b59be37a95cbbad01e66ebaed0a244cd443eee551f`
  - `experiments/d112_5x_base_vs_large_deployment_frontier.py`: `8ed554708c671ac1301be223cb9eb08178fce22b601aa804163d122c4a39cd7e`
  - `experiments/d112_5x_g04_operational_discovery.py`: `9fdada8be60b27cc3c5ccff2a6a33b90e51a44f222d8d92e84f236b83fef6e96`
  - `experiments/d112_g03_embedding_discovery.py`: `cff03ba56a16c294f22628543410f29cbd3c3a1c774c6bf0c39990b8039dd1ab`
  - `experiments/d112_confidence_triage_discovery.py`: `be46e04fbe48ed598bd40e128d92c72f1f9e39c3056f5d1df4337ebb82f6ef95`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_pooled_3x_rehearsal.py`: `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs, checkpoints & local offline models:** all `65` raw-byte SHA-256 digests (`mv88`, `mv84`, `mv90`, `mv92`, `modernbert_base`, `modernbert_large`) are pinned verbatim in `experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, zero label/prediction/vector/metric reads, zero np.load)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-95 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_base_vs_large_deployment_frontier verify-freeze \
  --out /work/embed-write/output/moves/mv95-r313 \
  --record experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json

# 2. Extract OOF MV-88 768-d hidden vectors + LY-01 live single-section latency benchmark (RTX 3090, bf16, offline I9)
/work/gpuqueue/bin/gq run -c "gpu.3090:8GB cpu:2" -e 15m -n "embed-write MV-95 Step 2 extract" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_5x_base_vs_large_deployment_frontier extract \
  --out /work/embed-write/output/moves/mv95-r313 \
  --record experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json

# 3. Evaluate Parts A, B & C + <= 1e-12 MV-90/MV-92 parity checks + 4 exhaustive pre-registered verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-95 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_5x_base_vs_large_deployment_frontier evaluate \
  --out /work/embed-write/output/moves/mv95-r313 \
  --record experiments/preregistration/d112_5x_base_vs_large_deployment_frontier.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_5x_base_vs_large_deployment_frontier.py` is CLI-only and unwired in product code until `G-03`/`G-04` pass.
- **Step 1 only:** Zero real-data label/prediction/vector/metric reads, zero `np.load` calls, zero GPU runs, and zero Step 2 outputs in this PR (`step2_run = false`, `predictions_npz_loaded = false`, `vectors_npz_loaded = false`, `results_json_inspected = false`, `labels_inspected = false`, `gpu_runs = 0`).
- **Offline I9 & memory bounds:** Step 2 `extract` enforces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, `local_files_only=True`, `use_kernels=False`, and `output_loading_info=True`, and streams `1` section/chunk at a time (`<= 8 GB` VRAM, zero new training fits).
