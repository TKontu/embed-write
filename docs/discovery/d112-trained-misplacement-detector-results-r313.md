# MV-97 · D-112 Self-Supervised Trained Cross-Paragraph Misplacement Detector (`ModernBERT-base` `149M`, 5-Fold Doc-Held-Out CV): Step 2 Execution & Offline Evaluation Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised trained cross-paragraph misplacement detector discovery (Round 187, D-112, D-115) executed on the frozen Step 1 protocol (`docs/discovery/d112-trained-misplacement-detector-r313.md`, `PR #1571`, merge `f2c64bba82939c4ba6da0bfe6c1dc5ab2f04abe5`) over `MV-91`/`MV-93`/`MV-94`'s exact `5,208`-item denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery documents / `5` verbatim folds). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All training, inference, latency benchmarking, and evaluation ran 100% locally and offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`, **`$0.00` USD** cloud spend, `0` LLM requests, invariant I9) under `gq` leases with zero modifications to frozen Step 1 code, preregistration, or freeze files.

- **Row & lane:** MV-97 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A496` (2026-12-16).
- **Base commit:** `f2c64bba82939c4ba6da0bfe6c1dc5ab2f04abe5` (Step 1 D-034 freeze merged via `PR #1571`).
- **Frozen module & preregistration (unmodified):**
  - `experiments/d112_trained_misplacement_detector.py` (`sha256: 06ef8072616b3f68d2e8570cdc169d02aef1d8876c6109eb441f2b907ca09f3c`)
  - `experiments/preregistration/d112_trained_misplacement_detector.json` (`sha256: adef0693e4d5fb7c420650ce865762922a5c162206fca534cba2c1aeef43c82d`)
  - `/work/embed-write/output/moves/mv97-r313/freeze.json` (`sha256: 9b2bbf16eeed3d6eb13077cc498de75facf95f28ead986d36b61ed6dcecfce37`)
- **Model, hardware & spend:** Local `ModernBERT-base` (`149M`, `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8`), `NVIDIA GeForce RTX 3090` (`CUDA_VISIBLE_DEVICES=0`, `bfloat16` autocast), `5` doc-held-out folds × `4` epochs (`K = 1` seed/fold), **`$0.00` USD** cloud spend, `0` LLM requests.
- **Bootstrap basis:** Whole-document cluster bootstrap (`2,000` draws across `24` documents, linear quantiles `[0.025, 0.975]`; seeds `part_a_perturb = 91001`, `part_a_insert = 93001`, `train_fold = 97000..97004`, `boot = 97100`).

---

## Pre-Registered Verdicts (Verbatim)

| Axis | Pre-Registered Verdict | Decision Basis |
| --- | --- | --- |
| `trained_placement_g05_verdict` | **`fails_to_beat_bge`** | Neither `trained_modernbert_base` (`precision_at_r50 = 0.1118`, `unperturbed_ff_per_doc_at_r50 = 40.04`) nor `hybrid_trained_bge_oof` (`precision_at_r50 = 0.2276`, `unperturbed_ff_per_doc_at_r50 = 17.25`) clears the `G-05` bar (`precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, `unperturbed_ff_per_doc_at_r50 <= 1.0`). On the secondary improvement bar, `hybrid_trained_bge_oof` beats `fast_bge_centred_loo` on `delta_pr_auc = +0.0973` (`[+0.0651, +0.1269]`, `ci_lo > 0.0`) but does NOT beat it on `delta_recall_at_1ff = +0.0041` (`[-0.0588, +0.0464]`, `ci_lo <= 0.0`), while `trained_modernbert_base` trails `fast_bge_centred_loo` on both (`delta_pr_auc = -0.0416`, `delta_recall_at_1ff = -0.0366`). |
| `hybrid_bge_gain_verdict` | **`hybrid_beats_both_components`** | Strictly OOF 2-feature L2-logistic `hybrid_trained_bge_oof` beats BOTH `fast_bge_centred_loo` (`delta_pr_auc = +0.0973`, 95% CI `[+0.0651, +0.1269]`, `ci_lo > 0.0`) AND `trained_modernbert_base` (`delta_pr_auc = +0.1389`, 95% CI `[+0.0776, +0.2147]`, `ci_lo > 0.0`). |
| `trained_latency_viability_verdict` | **`under_100ms_per_section`** | Live fold-0 CUDA inference (`LY-01`, `NVIDIA GeForce RTX 3090`, `batch_size = 1`, `bfloat16` autocast) achieved finite `median_ms_per_section = 19.6557 ms <= 100.0 ms` (`100%` of `246` sections under `100 ms`, `p95 = 27.5228 ms`, `peak_vram_mb = 1,457.77 MB`). |

---

## Parity Verification & Denominator

- **Upstream parity check (`fast_bge_centred_loo` vs pinned `mv91-r313/results.json` and `mv94-r313/results.json`; `slow_gemma_score` vs pinned `mv94-r313/results.json`):** `ok = true`, `24` checked fields, **`max_abs_diff = 0.0`** (tolerance `atol = 1e-12`).
- **Exact denominator:** `5,208` items (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` docs / `5` verbatim folds).

---

## Primary Ranking & Operating-Point Metrics (All 4 Arms, 24 Docs, 2,000 Cluster Bootstrap Draws)

| Metric | `fast_bge_centred_loo` | `slow_gemma_score` | `trained_modernbert_base` | `hybrid_trained_bge_oof` |
| --- | ---: | ---: | ---: | ---: |
| `precision_at_r50` | `0.1415` (`[0.0893, 0.1817]`) | `0.3388` (`[0.2461, 0.4068]`) | `0.1118` (`[0.0923, 0.1244]`) | `0.2276` (`[0.1864, 0.2574]`) |
| `recall_at_r50` | `0.4837` (`[0.3534, 0.6092]`) | `0.5081` (`[0.3911, 0.6325]`) | `0.4919` (`[0.3111, 0.6298]`) | `0.4959` (`[0.3722, 0.5783]`) |
| `unperturbed_ff_per_doc_at_r50` | `30.0833` (`[18.4573, 43.2510]`) | `10.1667` (`[5.7906, 15.3750]`) | `40.0417` (`[14.5417, 70.2979]`) | `17.2500` (`[7.2906, 29.5844]`) |
| `recall_at_1ff` | `0.0732` (`[0.0403, 0.1198]`) | `0.1098` (`[0.0552, 0.1791]`) | `0.0366` (`[0.0000, 0.0623]`) | `0.0772` (`[0.0357, 0.1065]`) |
| `precision_at_1ff` | `0.4186` (`[0.2667, 0.5556]`) | `0.5094` (`[0.3428, 0.6167]`) | `0.2647` (`[0.0000, 0.3571]`)† | `0.4222` (`[0.3077, 0.5263]`) |
| `realized_ff_per_doc_at_1ff` | `1.0417` (`[0.5000, 1.6250]`) | `1.0833` (`[0.5833, 1.6250]`) | `1.0417` (`[0.1667, 2.2500]`) | `1.0833` (`[0.2917, 2.0833]`) |
| `pr_auc` | `0.1691` (`[0.1187, 0.2213]`) | `0.2846` (`[0.2095, 0.3660]`) | `0.1275` (`[0.0894, 0.1597]`) | `0.2665` (`[0.2040, 0.3264]`) |
| `roc_auc` | `0.7792` (`[0.7300, 0.8259]`) | `0.8088` (`[0.7567, 0.8604]`) | `0.7204` (`[0.6813, 0.7556]`) | `0.8600` (`[0.8287, 0.8876]`) |
| `tp_at_r50` / `fp_at_r50` | `119` / `722` | `125` / `244` | `121` / `961` | `122` / `414` |
| `tp_at_1ff` / `fp_at_1ff` | `18` / `25` | `27` / `26` | `9` / `25` | `19` / `26` |

† `trained_modernbert_base` `precision_at_1ff` had `valid_draws = 1,996` / `2,000` (all other metrics across all four arms had `valid_draws = 2,000`).

---

## Paired Deltas (24 Docs, 2,000 Cluster Bootstrap Draws)

| Comparison | `delta_pr_auc` (95% CI) | `delta_recall_at_1ff` (95% CI) |
| --- | ---: | ---: |
| `trained_modernbert_base` − `fast_bge_centred_loo` | `-0.0416` (`[-0.1040, +0.0119]`) | `-0.0366` (`[-0.1049, +0.0122]`) |
| `hybrid_trained_bge_oof` − `fast_bge_centred_loo` | **`+0.0973`** (`[+0.0651, +0.1269]`) | `+0.0041` (`[-0.0588, +0.0464]`) |
| `trained_modernbert_base` − `slow_gemma_score` | `-0.1570` (`[-0.2579, -0.0628]`) | `-0.0732` (`[-0.1712, 0.0000]`) |
| `hybrid_trained_bge_oof` − `slow_gemma_score` | `-0.0181` (`[-0.0716, +0.0291]`) | `-0.0325` (`[-0.1132, +0.0326]`) |
| `hybrid_trained_bge_oof` − `trained_modernbert_base` | **`+0.1389`** (`[+0.0776, +0.2147]`) | **`+0.0407`** (`[+0.0094, +0.0724]`) |

### `hybrid_trained_bge_oof` Newton-IRLS L2 Logistic Diagnostics (`lambda = 1.0`, `gtol = 1e-12`)

All `5` folds converged cleanly (`converged = true`, `grad_norm <= 1.27e-13`), assigning comparable standardized positive weight to both `bge_centred_loo` and `trained_modernbert_base`:

| Fold | `converged` | `grad_norm` | `intercept` | `w_bge` (`bge_centred_loo`) | `w_trained` (`trained_modernbert_base`) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `true` | `3.15e-14` | `-3.9665` | `+1.2813` | `+1.0323` |
| 1 | `true` | `6.95e-14` | `-3.9047` | `+1.1629` | `+1.0355` |
| 2 | `true` | `4.24e-14` | `-3.7830` | `+1.1462` | `+0.9799` |
| 3 | `true` | `3.11e-14` | `-3.9977` | `+1.1496` | `+1.1043` |
| 4 | `true` | `1.27e-13` | `-4.0207` | `+1.2461` | `+1.0086` |

**Interpretation:** Standalone `trained_modernbert_base` (`PR-AUC = 0.1275`, `ROC-AUC = 0.7204`) is weaker than `fast_bge_centred_loo` (`PR-AUC = 0.1691`, `ROC-AUC = 0.7792`), likely reflecting both small self-supervised training volume (`18–19` docs/fold) and `max_length = 2048` truncation (`44` eval sections / `1,314` eval sentences truncated). However, its learned cross-paragraph discourse signal is strongly complementary to document-mean-centred BGE-M3: combining the two strictly OOF in `hybrid_trained_bge_oof` lifts `PR-AUC` from `0.1691` to `0.2665` (`+0.0973`, 95% CI `[+0.0651, +0.1269]`), lifts `ROC-AUC` to `0.8600` (above both `fast_bge_centred_loo` `0.7792` and `slow_gemma_score` `0.8088`), and cuts false flags per doc at ~50% recall from `30.08` to `17.25` at `19.66 ms/section` median GPU latency — approaching `slow_gemma_score`'s `PR-AUC` (`0.2846`) without an LLM call. Even so, both `trained_modernbert_base` and `hybrid_trained_bge_oof` remain far short of the `G-05` operational bar (`precision_at_r50 >= 0.70`, `unperturbed_ff_per_doc_at_r50 <= 1.0`), and `hybrid_trained_bge_oof` does not improve `recall_at_1ff` (`+0.0041`, 95% CI `[-0.0588, +0.0464]`).

---

## Training & Truncation Summary (`fit_summary.json`)

- **Device & precision:** `cuda` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=0`), `bfloat16_autocast`.
- **Leakage guard:** `zero_doc_leakage_verified = true` across all `5` folds.
- **Total wall time:** `855.39 s` (`14m21s`), `5` folds × `4` epochs, `moves_per_section_per_epoch = 2`, `pos_weight = 20.0` (clamped at `pos_weight_max = 20.0` in all `5` folds).
- **Truncation totals (`max_length = 2048`):**
  - Training: `n_train_truncated_sections = 1,056`, `n_train_truncated_sentences = 31,470`
  - Evaluation: `n_eval_truncated_sections = 44`, `n_eval_truncated_sentences = 1,314`
  - Combined: `n_truncated_sections = 1,100`, `n_truncated_sentences = 32,784`

| Fold | Seed | Train / Val Docs | Val Sections | Epoch 1 Loss | Epoch 2 Loss | Epoch 3 Loss | Epoch 4 Loss | Train Trunc (Sec / Sent) | Eval Trunc (Sec / Sent) | Wall (s) |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `97000` | `18` / `5` | `54` | `1.2996` | `1.2073` | `1.1955` | `1.1525` | `228` / `6,787` | `6` / `182` | `167.43` |
| 1 | `97001` | `18` / `5` | `69` | `1.3152` | `1.2627` | `1.2841` | `1.1943` | `180` / `5,755` | `14` / `354` | `153.71` |
| 2 | `97002` | `18` / `5` | `25` | `1.3021` | `1.2738` | `1.2137` | `1.2039` | `204` / `5,656` | `10` / `368` | `188.87` |
| 3 | `97003` | `19` / `4` | `59` | `1.3607` | `1.2899` | `1.2493` | `1.2396` | `216` / `6,898` | `8` / `161` | `163.04` |
| 4 | `97004` | `19` / `4` | `39` | `1.2562` | `1.1967` | `1.1837` | `1.1632` | `228` / `6,374` | `6` / `249` | `179.78` |

---

## `LY-01` Live Latency Benchmark (`latency.json`)

| Field | Value |
| --- | ---: |
| `benchmark_id` | `LY-01` |
| `checkpoint_fold` | `0` |
| `device` / `card` | `cuda` / `NVIDIA GeForce RTX 3090` |
| `precision` / `batch_size` | `bfloat16_autocast` / `1` |
| `timing_scope` | `gpu_forward_pass_after_pretokenization_and_h2d_copy` |
| `n_warmup` / `n_sections` | `10` / `246` |
| `median_ms_per_section` | **`19.6557 ms`** (budget `<= 100.0 ms`) |
| `p95_ms_per_section` | `27.5228 ms` |
| `mean_ms_per_section` | `20.4275 ms` |
| `share_sections_under_100ms` | `1.0000` (`246 / 246`) |
| `peak_vram_mb` | `1,457.77 MB` (`1457.7671 MB`, inference-only after optimizer free + peak reset) |

---

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Duration / Outcome |
| --- | --- | --- | ---: | --- |
| Premise `verify-freeze` | `8930feca74` | `cpu:2` | 2 | Exit `0`, `ok = true`, strictly `['freeze.json']`, all `17` upstream + code SHA-256 digests verified |
| Step 2 `fit` (5-fold train + OOF + `LY-01`) | `4827f2b42c` | `gpu.3090:12GB`, `cpu:4` (`NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=0`) | 4 | Exit `0`, `14m21s` (`855.39 s` wall, peak `4.3 / 12 GB` VRAM), `n_items = 5,208`, `latency_median_ms = 19.66 ms` |
| Step 2 `evaluate` | `efdc641e5b` | `cpu:4` | 4 | Exit `0`, `ok = true`, `parity_check.max_abs_diff = 0.0` (`24` fields), all `3` pre-registered verdicts emitted |

---

## SHA-256 Manifest (Step 1 Frozen + Step 2 Private Outputs)

### Frozen Step 1 Tracked & Freeze Files (Unmodified)

- `experiments/d112_trained_misplacement_detector.py`: `06ef8072616b3f68d2e8570cdc169d02aef1d8876c6109eb441f2b907ca09f3c`
- `experiments/preregistration/d112_trained_misplacement_detector.json`: `adef0693e4d5fb7c420650ce865762922a5c162206fca534cba2c1aeef43c82d`
- `/work/embed-write/output/moves/mv97-r313/freeze.json`: `9b2bbf16eeed3d6eb13077cc498de75facf95f28ead986d36b61ed6dcecfce37`

### Step 2 Private Outputs (`/work/embed-write/output/moves/mv97-r313/`, gitignored)

- `fit_summary.json`: `43ff1c2a04281309bac4dc2bf29e9289e3d126f5ff6d9ddece1d37ee0f3bdf3e`
- `latency.json`: `66046894d8ad562c4ea5779ede0516ac4a9b2be1e6c98d06f86203509190313a`
- `oof_predictions.npz`: `494e149ccf2ff1dee81b9e2fbef05a843df69e8f25eb458949d528f1e0d8505e`
- `results.json`: `e8184d93b359c425c3a6db9cd8ac06925b7181cd365b903211dd2b4fe314a07b`

---

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_trained_misplacement_detector.py` remains CLI-only and unwired in product code until `G-05` passes.
- **No frozen files modified:** Zero edits to `experiments/d112_trained_misplacement_detector.py`, `experiments/preregistration/d112_trained_misplacement_detector.json`, `docs/discovery/d112-trained-misplacement-detector-r313.md`, `tests/`, `docs/todo*.md`, `docs/decisions.md`, or `/work/embed-write/output/moves/mv97-r313/freeze.json`.
- **Single-seed / fixed-truncation scope:** `fit` trained `K = 1` seed per fold (`4` epochs, `max_length = 2048`), with `44` eval sections (`1,314` eval sentences) truncated at `2,048` tokens; longer-context or multi-seed sweeps were out of scope for MV-97.
- **Provisional / LLM-built:** Strictly LLM-built / provisional discovery; NOT a `G-05` pass; locked private `test_half` untouched; zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.
