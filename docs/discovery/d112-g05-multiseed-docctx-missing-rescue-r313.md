# MV-113 · D-112 G-05 Multi-Seed (`K = 3` `MV-84`) & Document-Context Missing-Move Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** self-supervised missing-move rescue discovery (Round 225, freezing a second RTX 3090 run ahead per D-102) on `MV-91`/`MV-93`/`MV-98`/`MV-101`'s exact `293`-section / `2,344`-pair denominator (`1,121` deleted positives + `1,223` naturally absent negatives across `24` non-MV-33 discovery documents / `5` verbatim `MV-84` folds; `len_gated_ge8`: `206` sections / `1,648` pairs, `883` pos + `765` neg). It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero model weight loads**, **zero `safetensors` loads**, **zero `numpy.load` calls**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or `mv91`/`mv93`/`mv98`/`mv101` `results.json`**, and **`$0.00` USD** cloud spend.

- **Row & lane:** `MV-113` Step 1 of `docs/todo-09-corpus.md`, lane `R313/A536` (2026-12-17).
- **Module & tests:** `experiments/d112_g05_multiseed_docctx_missing_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `assert_zero_doc_leakage`, `assert_mv84_fold_match`, `extract_mv84_encoder_state_dict`, `count_sents_in_view`, `compute_docctx_features`, `fit_per_role_platt_oof`, `paired_operational_diff_bootstrap_with_p50`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_g05_multiseed_docctx_missing_rescue.py` (`6` tests, `0` failed, `0` skipped; TDD red commit `ff7640a9350ce7e3519cf7a9f5f796e5be3d9c49` under `gq` lease `269be1ace3`, TDD green commit `dd52eb81c72733360e930444233c8de7ee3938be` under `gq` lease `6ab6c7ee61`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories completely unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json` (model/training/evaluation/latency specs, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, code SHA-256 digests, and raw-byte SHA-256 digests for all `51` pinned upstream files across `8` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv113-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `gpu_fits_run = 0`, `model_weights_loaded = false`, `np_load_called = false`, `upstream_contents_read = false`, `mv91_results_parsed = false`, `mv93_results_parsed = false`, `mv98_results_parsed = false`, `mv101_results_parsed = false`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `f32f507845` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

`MV-113` tests whether combining:

1. **Multi-Seed `MV-84`-Init `ModernBERT-large` Missing-Move Ensemble (`fit`, `gpu.3090:1 cpu:4`, `bfloat16`, `$0.00` USD):**
   - Reuses `MV-101`'s audited `s84001` OOF logits/probabilities verbatim from `mv101-r313/oof_predictions.npz` after fail-closed `<= 1e-12` parity verification against `mv101-r313/results.json`.
   - Trains the remaining two doc-matched `MV-84` seeds `s84002` and `s84003` (`fold-{k}/shared-s84002.safetensors` and `fold-{k}/shared-s84003.safetensors` — strictly `fold != k` only, zero document leakage verified via `assert_mv84_fold_match` with `expected_seed`) using `MV-101`'s exact recipe (`max_length = 4096`, `gradient_checkpointing` enabled during training / disabled during inference, `bfloat16` autocast, unweighted BCE `pos_weight = 1.0`, `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `AdamW` `lr = 3e-5`, `weight_decay = 0.01`, `10%` linear warmup + linear decay, `dropout = 0.10`, `max_grad_norm = 1.0`, deterministic seed bases `113002` and `113003`).
   - Forms the `K = 3` ensemble (`ens3_logits = mean(s84001, s84002, s84003)`) and saves `oof_predictions.npz`, `fit_summary.json`, and `latency.json` (RTX 3090 `bfloat16` pure-inference `K = 1` and `K = 3` single-section `median_ms`, `p95_ms`, `pct_under_100ms`, and `peak_vram_mb`).
2. **Zero-Leakage Document-Context Structural Feature Fusion (`evaluate`, `BOOT_SEED = 113100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity across all `10` upstream baseline arms against pinned `mv91-r313/results.json`, `mv93-r313/results.json`, `mv98-r313/results.json`, and `mv101-r313/results.json` (`344` checked fields across `full_denominator` and `len_gated_ge8`).
   - Computes strictly zero-leakage document-context features for each `(section s, role r)` pair:
     - `log1p_n_sents_view` (`log1p(n_sents_in_view)`): computed strictly on the exact zero-leakage role-`r` deletion view for positives and intact view for negatives (never from the undeleted positive sentence count).
     - `norm_sec_pos = sec_idx / max(n_secs_in_doc - 1, 1)`: normalized section position in document reading order (`0.0` for 1-section docs).
     - `other_sec_role_mean_prob` and `other_sec_role_max_prob`: leave-current-section-out document-level role `r` mean and max `MV-84` OOF sentence probability across all *other* sections of `doc(s)` strictly excluding section `s` (`0.0` if `doc(s)` has only 1 section).
     - `train_fold_role_prior`: training-fold prevalence of role `r` missingness computed strictly inside each outer fold `k` on `fold != k` only (zero fold-`k` leakage).
   - Evaluates **`4` primary arms** on both `full_denominator` (`293` sections / `2,344` pairs) and `len_gated_ge8` (`206` sections / `1,648` pairs), plus per-role breakdown across all `8` substantive roles and paired deltas (`delta_pr_auc`, `delta_recall_at_1ff`, `delta_precision_at_r50`):
     1. `mv113_multiseed_missing_large_ens3_cal_oof` (standalone `K = 3` ensemble with strictly OOF per-role Platt calibration)
     2. `hybrid_mv113_ens3_cooc_oof` (strictly OOF L2-logistic combining `[ens3_cal_oof, hybrid_oof]`, `lambda = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
     3. `hybrid_mv113_ens3_cooc_docctx_oof` (strictly OOF L2-logistic combining `[ens3_cal_oof, hybrid_oof, mv98_trained_modernbert_base, log1p_n_sents_view, norm_sec_pos, other_sec_role_mean_prob, other_sec_role_max_prob, train_fold_role_prior]`, `lambda = 1.0`, `gtol = 1e-12`, standardized inside each training fold)
     4. `hybrid_mv101_s1_cooc_docctx_oof` (fast `K = 1` ablation combining `[mv101_s1_cal_oof, hybrid_oof, mv98_trained_modernbert_base, docctx_features]` isolating the document-context gain without `K = 3` ensembling)

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `51` pinned upstream files (`mv84` 37 including all `15` `fold-{0..4}/shared-s8400{1,2,3}.{safetensors,json}` pairs, `mv91` 1, `mv93` 1, `mv98` 2, `mv101` 2, `v3_units` 1, `v3_vectors` 2, `modernbert_large` 5) as raw bytes ONLY without parsing any upstream JSON/JSONL, without calling `numpy.load`, and without loading model weights or safetensors (enforced by `test_step1_blindness_raw_byte_hashes_only_forbids_np_load_and_weight_load`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `MV84_INIT_SEEDS = (84001, 84002, 84003)`, `s84001` reused verbatim from `MV-101`, `s84002` train seeds `113002 + fold * 10` (`113002..113042`), `s84003` train seeds `113003 + fold * 10` (`113003..113043`), `BOOT_SEED = 113100` (`2,000` whole-document cluster bootstrap draws across `24` docs).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `mv113_missing_g05_full_verdict`:
     - `rescues_missing_move_to_g05_bar`: any of the `4` primary arms achieves `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0` on `full_denominator`.
     - `beats_mv101_hybrid_below_g05_bar`: else if any primary arm has `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` on `full_denominator`.
     - `no_gain_over_mv101_hybrid`: otherwise.
  2. `mv113_missing_len_gated_verdict`:
     - `clears_g05_bar_on_len_gated`: any of the `4` primary arms achieves `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0` on `len_gated_ge8`.
     - `beats_mv101_on_len_gated_below_bar`: else if any primary arm has `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` on `len_gated_ge8`.
     - `no_gain_on_len_gated`: otherwise.
  3. `mv113_multiseed_vs_docctx_verdict`:
     - `both_multiseed_and_docctx_help`: BOTH `hybrid_mv113_ens3_cooc_oof` AND `hybrid_mv101_s1_cooc_docctx_oof` have `delta_pr_auc.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` on `full_denominator`.
     - `multiseed_or_docctx_helps_alone`: else if at least one of those two has `delta_pr_auc.ci_lo > 0.0` vs `mv101_hybrid_mv84_large_cooc_oof` on `full_denominator`.
     - `neither_improves_over_mv101`: otherwise.
  4. `trained_latency_viability_verdict` (**strictly fail-closed raising `ValueError` on `None`/`NaN`/`inf`/`<= 0.0`/`bool`/non-numeric**):
     - `under_100ms_k1_and_k3`: BOTH `k1_median_ms <= 100.0` AND `k3_median_ms <= 100.0`.
     - `under_100ms_k1_only`: `k1_median_ms <= 100.0 < k3_median_ms`.
     - `above_100ms_per_section`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

`MV-113` Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`ff7640a9350c`) | `269be1ace3` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`dd52eb81c727`) | `6ab6c7ee61` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`3.876 s`) |
| Step 1 `freeze` + `verify-freeze` | `f32f507845` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `51` upstream raw-byte SHA-256s verified (`33 s`) |

## Pinned Hashes (sha256)

- **MV-113 Step 1 private file (`/work/embed-write/output/moves/mv113-r313/`):**
  - `freeze.json`: `239d8d4f3f670c45de75da59d19adc7157fdd114b77f2b7e901c0ba1f677f998`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json`: `12ad37fce30e3a1703f9944ddc93439d0b7a58c043cb76468517999bf4514aa6`
  - `experiments/d112_g05_multiseed_docctx_missing_rescue.py`: `3a72b075d47b0ff1a00de7e9a84368ecb2fe911697103ff3e12d5d2b09a8a956`
  - `experiments/d112_mv84_init_missing_move_detector.py`: `8c6bff62fb31fc331950065e1b0e01f61189edc0a16833d3027327529cae0b77`
  - `experiments/d112_mv99_long_context_multiseed_misplacement.py`: `65312be4fa6a6fa33e9eb03c83440e333260fc5e17cf92895c4cb7b33df5c103`
  - `experiments/d112_trained_missing_move_detector.py`: `5c97c57def6e42ff4c462a8b633ab5d4469682f3c182aaaccbccddfac02b82a5`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d112_placement_rival.py`: `f183a8966c1001c7436cc12dcadd134819e9e2b0c9bc62673c9f0b456f9f0dda`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
- **Upstream audited inputs (`mv84` 37, `mv91` 1, `mv93` 1, `mv98` 2, `mv101` 2, `v3_units` 1, `v3_vectors` 2, `modernbert_large` 5):** all `51` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weights)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-113 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_multiseed_docctx_missing_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv113-r313 \
  --record experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json

# 2. Reuse MV-101 s84001 OOF (<=1e-12 parity) + train s84002 & s84003 (5 folds) + K=1/K=3 LY-01 latency (RTX 3090, $0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 90m -n "embed-write MV-113 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g05_multiseed_docctx_missing_rescue fit \
  --out /work/embed-write/output/moves/mv113-r313 \
  --record experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json

# 3. Offline evaluation (344-field parity check vs mv91/mv93/mv98/mv101, zero-leakage doc-context fusion, 2,000-draw bootstrap, 4-axis verdicts)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-113 Step 2 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_multiseed_docctx_missing_rescue evaluate \
  --out /work/embed-write/output/moves/mv113-r313 \
  --record experiments/preregistration/d112_g05_multiseed_docctx_missing_rescue.json
```

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_g05_multiseed_docctx_missing_rescue.py` is CLI-only and unwired in product code until `G-05` passes.
- **Step 1 only:** Zero LLM calls, zero GPU fits, zero model weight loads, zero `safetensors` loads, zero `np.load` calls, zero real-data reads/parses, and zero Step 2 outputs in this PR (`step2_run = false`, strictly `1` private file `freeze.json`); Step 2 (`fit`, `evaluate`, results doc, D-023 clean-room audit) runs only after this PR passes strong-model D-034 review and merges.
- **Scale & memory bounds:** `fit` reuses `MV-101`'s `s84001` OOF predictions verbatim and trains `2` seeds (`s84002`, `s84003`) × `5` folds (`10` fits, `4` epochs, `batch_size = 1`, `sections_per_update = 8`, `max_length = 4096`, `bfloat16` autocast, `pos_weight = 1.0`), enables `gradient_checkpointing` during training, disables it and frees optimizer/grad/tensor references before eval and `LY-01` `K = 1` / `K = 3` pure-inference benchmarking, and frees models after each fold.
- **Provisional / LLM-built:** NOT a `G-05` pass, NOT MV-46's final scheme, carries zero expert/operator judgment, keeps private `test_half` completely untouched, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
