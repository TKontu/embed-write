# MV-152 step 1: Stage-1 comparative two-paragraph `D-161`-initialized `ModernBERT-large` cross-encoder + `MV-148` top-4 fast fusion (terminal synthetic single-sentence placement run), frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185, D-186):** strictly **self-supervised / LLM-built and provisional**, `$0.00` USD, pure CPU in Step 1 (zero model weights loaded, zero GPU fits, zero LLM calls, blocked `LLAMASWAP_URL`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened for text: only their document IDs were compared (`0` overlap). Zero real-data scores, thresholds, or label overlaps were computed in Step 1 (`step2_run: false`, `gpu_fits_run: 0`, `model_weights_loaded: false`, `llm_calls_made: 0`). **Binding terminal pivot rule (`D-186`):** upon `MV-152`'s D-023 audit under **any** verdict, close synthetic single-sentence placement iteration and proceed immediately to `MV-153` (`D-161` Missing-Move operational check) and the `G-05` Gate-Readiness Brief (`[A→H]`).

- **Row, rulings, and lane:** `MV-152` (`docs/todo-09-corpus.md`), `D-186` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`, `D-183`, `D-184`, `D-185`; initial blind freeze `R313/A699`, Step 1 loader-fix blind re-freeze `R313/A701` (`e9ed79a18f0c90664d1fb2fe748f37cc43d37075`), and Step 1 public `fast_score` fix blind re-freeze `R313/A703` (pinned base `fbd71919630d1718d1bfbc62279f261d7863c61c`, re-frozen on 2026-12-23 UTC to compute exact `MV-148` `fast_score` via `mv149._load_mv148_frozen_transfer_fit` + `mv147._load_public_feature_records` + `mv145._build_aligned_eligible` + `mv149.select_top4_fast_candidates` with 100% `mv149/freeze.json` parity verification in `_build_public_top4_eval_sections`, pin `mv141/predictions.npz` & `mv141/score_meta.json`, and add schema-exact synthetic tests).
- **Code and tests:** `experiments/d186_mv152_comp_xenc_placement.py` (caller: its own CLI; unwired by design in product code), `tests/test_d186_mv152_comp_xenc_placement.py` (synthetic fixtures only, zero `ModernBERT-large` or `mv135` weight loading, blocked `LLAMASWAP_URL`, runs on CPU in `< 2 s`).
- **Private freeze:** `/work/embed-write/output/moves/mv152-r313/freeze.json`, SHA-256 `ed41d6cf5a5b443b419c99c109faf1697959d91d340472f93cab40a30e7e0f8f` (strictly `1` file in `output/moves/mv152-r313/`, `gq` lease `2dfec06090`).

## 1. Motivation and scope

Audited `MV-151` (`PR #1775`, merge `a976c223`, independent D-023 clean-room audit `ready` `issuecomment-7975194453`) returned **`xenc_insufficient_for_g05`** (`0` sentences flagged at `tau_oof = 1.0`, Discovery OOF `PR-AUC = 0.1765`, Public OOD-01 full `PR-AUC = 0.1052` / Part B `0.2845`) due to three concrete architectural defects:

1. **No destination-paragraph comparison:** `MV-151` scored `(s, P_own)` in isolation without seeing the best alternative paragraph `P_{q*}`.
2. **Cold-start MLM weights on 1 static draw/sentence:** instead of initializing fold-for-fold from `D-161` move-trained `ModernBERT-large` (`mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors`, verified converged across all `5` folds `0..4`; seeds `84001` and `84003` had single-fold collapses and are NOT used).
3. **Calibration/objective mismatch:** `1:1` pairwise BCE calibrated via raw sigmoid across all `16–50` unscreened sentences rather than `MV-148` top-4 shortlisted candidates with within-section margin and fast-layer fusion.

`MV-152` addresses all three in one final, strictly bounded synthetic single-sentence placement run, evaluated zero-shot on the exact `724` perturbed + `724` clean pinned Public OOD-01 `MV-148` top-4 candidates (`40` docs, `$0.00` USD, zero LLM calls, locked `test_half` and `MV-33` untouched).

## 2. Population, isolation, and exact structural counts (blind — zero weights loaded, zero GPU fits)

### Isolation (document IDs only)

| Check | Count |
| --- | ---: |
| Discovery documents (`mv84/sections_compat.jsonl` & `mv134/table-discovery.jsonl`) | `24` |
| Discovery superset checked (`mv40/freeze.json`) | `33` |
| Public OOD-01 documents (`arxiv` + `gutenberg`) | `40` |
| Locked `test_half` documents checked (`mv40/freeze.json`) | `29` |
| `MV-33` documents checked (`mv33/freeze.json`) | `7` |
| `discovery` ∩ `public_ood` overlap | `0` |
| `discovery` ∩ `test_half` overlap | `0` |
| `discovery` ∩ `mv33` overlap | `0` |
| `public_ood` ∩ `test_half` overlap | `0` |
| `public_ood` ∩ `discovery` (`33` superset) overlap | `0` |
| `public_ood` ∩ `mv33` overlap | `0` |

### Discovery 5-fold CV & dynamic multi-epoch training-view counts (structural only)

- Discovery documents: `24` across `5` verbatim document-held-out folds (`fold 0..4`), `327` total sections, `104` multi-paragraph sections.
- Dynamic multi-epoch pair generation per training fold (`pair_gen_seed_base = 152010`, per fold `k` and epoch `e`: `152010 + 100*k + e`, strictly within `fold != val_fold` docs, zero Public OOD-01 text): each multi-paragraph training section produces `4` perturbed views/epoch (`1` planted intruder `y=1` + top-3 same-section hard negatives `y=0` by LOO doc-centered `BGE-M3` margin) plus `1` clean unperturbed view/epoch (top-4 hard negatives `y=0`), i.e., `20` training examples per section per epoch across `4` epochs.

| Fold | Train docs | Val docs | Train multi-para secs | Val multi-para secs | Perturbed views/ep | Clean views/ep | Examples/ep | Total examples (4 ep) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `19` | `5` | `80` | `24` | `320` | `80` | `1,600` | `6,400` |
| `1` | `19` | `5` | `70` | `34` | `280` | `70` | `1,400` | `5,600` |
| `2` | `19` | `5` | `94` | `10` | `376` | `94` | `1,880` | `7,520` |
| `3` | `20` | `4` | `79` | `25` | `316` | `79` | `1,580` | `6,320` |
| `4` | `19` | `5` | `93` | `11` | `372` | `93` | `1,860` | `7,440` |

### Public OOD-01 zero-shot evaluation counts

| Metric | Count |
| --- | ---: |
| Public OOD-01 documents (all `40` hold evaluation sections) | `40` |
| Pinned perturbed / clean sections (`mv146/freeze.json` & `mv149/freeze.json`) | `181` / `181` |
| Pinned `MV-148` top-4 candidates (perturbed / clean, from `mv149/freeze.json`) | `724` / `724` |
| Structural alignment checks (`discovery_table_oob` / `public_table_oob` / `mv149` top-4 aligned) | `0` / `0` / `1,448` |
| Perturbed insertion-slot buckets (`start` / `middle` / `end`) | `28` / `128` / `25` |

## 3. Frozen model, training, fusion, calibration, and evaluation design

- **Comparative two-paragraph input (`max_length = 768`):**
  For any candidate sentence `s` inside host paragraph `P_own`, compute its best alternative paragraph `q* = argmax_{q != own} cos(u_s, mu_q)` using LOO document-centered `BGE-M3` embeddings (deterministic tie-break by lowest paragraph index; single-paragraph sections excluded) and format deterministically as:
  `[TARGET] <s> [/TARGET] [OWN] <P_own with s replaced by [SLOT]> [/OWN] [ALT] <P_{q*}> [/ALT]`
- **Model, D-161 initialization, and optimization (Step 2 on `gpu.3090:1` under `/work/embed-write-train/venv/bin/python`):**
  - Local offline config/tokenizer: `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`).
  - Fold-matched `D-161` backbone initialization: strictly `/work/embed-write/output/moves/mv135-r313/fold-{k}/fold-{k}/shared-s84002.safetensors` (`k=0..4`, seed `84002` ONLY), stripping `encoder.` prefix into `model.base_model` with fail-closed `missing/unexpected` verification, ignoring only `heads.*` keys, and initializing a fresh 1-output linear classification head.
  - Optimization: `bf16` autocast, `attn_implementation='sdpa'`, `AdamW` with `encoder_lr = 2e-5`, `head_lr = 1e-4`, `weight_decay = 0.01`, linear warmup `0.1` + cosine decay, `epochs = 4`, `batch_size = 16` (`4` views/batch keeping every view intact), `grad_clip = 1.0`, deterministic per-fold seeds `152000..152004`.
  - Loss: `BCEWithLogitsLoss` + `0.5 * mean(max(0, 1.0 - (logit_pos - logit_hard_neg)))` over each perturbed view's `(pos, 3 hard negs)`.
- **Discovery 5-fold OOF 3-feature fusion & threshold calibration (zero Public OOD-01 peeking):**
  - Within-section gap: `comp_gap = comp_logit - second_best_comp_logit_in_sec` over each section's top-4 shortlist.
  - Primary Arm 1 (`comp_xenc_top4_argmax_tau_oof`): standalone comparative score `comp_logit + comp_gap` over top-4 shortlist, section `argmax`, flag iff `score >= tau_oof`.
  - Primary Arm 2 (`comp_xenc_mv148_hybrid_top4_argmax_tau_oof`): `3`-feature L2-regularized logistic combiner (`C in {0.1, 1.0, 10.0}` selected by inner Discovery fold CV maximizing PR-AUC) over `[comp_logit, comp_gap, mv148_fast_logit]`, fitted strictly OOF on Discovery `5` folds for calibration and fitted on all `24` Discovery docs for frozen zero-shot transfer to Public OOD-01, section `argmax`, flag iff `prob >= tau_oof`.
  - Operational threshold `tau_oof` per primary arm calibrated strictly on Discovery 5-fold OOF maximizing Discovery OOF `R_exact` subject to Discovery OOF `P_op >= 0.70` and `FF_clean/doc <= 1.0` (explicit deterministic fallback: highest-`P_op` threshold with `FF_clean/doc <= 1.0` recorded with `used_fallback: true` if none clears `P_op >= 0.70`).
- **Public OOD-01 zero-shot evaluation (`5`-fold mean logit ensemble, `2,000`-draw whole-document cluster bootstrap over `40` docs, seeds `152100`–`152102`):**
  - Exact `724` perturbed + `724` clean pinned `MV-148` top-4 candidates from `mv149/freeze.json`.
  - Paired `Δ_R_exact` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`50/181 = 0.2762`, parity-verified against `mv149/results.json`).
  - Paired `Δ_PR_AUC` vs audited `MV-148` `local_coherence_full` (`fast_score`) on the exact pinned top-4 candidates.
  - Descriptive diagnostics (deciding nothing): Discovery OOF & Public OOD-01 top-4 `PR-AUC`/`ROC-AUC`, `slot_bucket` (`start`/`middle`/`end`) breakdown, per-fold OOD variance (`fold 0..4`), and batched GPU inference latency (`ms/doc`) vs `MV-149`.

## 4. Exhaustive frozen verdict rule (D-186 verbatim) & binding terminal pivot rule

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures on Public OOD-01 primary arms at Discovery-frozen `tau_oof` (non-finite or missing values fail closed to `comp_xenc_insufficient_close_synthetic_placement`):

| Axis | Priority 1 | Priority 2 | Priority 3 |
| --- | --- | --- | --- |
| `comp_xenc_operational_verdict` | `comp_xenc_clears_g05_bar`: any primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean/doc <= 1.0` | `comp_xenc_fast_replaces_or_beats_mv149`: not `clears`, AND any primary arm achieves `P_op >= 0.70`, `FF_clean/doc <= 1.0`, `ensemble_5fold_sum_ms_per_doc < 5000.0`, AND either (`R_exact >= 0.30` with paired `Δ_R_exact` vs `MV-149` CI lo `>= -0.03`) OR (`R_exact >= 0.35` with paired `Δ_R_exact` vs `MV-149` CI lo `> 0.0`) | `comp_xenc_insufficient_close_synthetic_placement`: otherwise |

**Binding terminal pivot rule (`D-186`):** `MV-152` is the **final** synthetic single-sentence within-section misplacement modeling row. Immediately upon `MV-152`'s independent D-023 audit — under **any** of the three verdicts — close synthetic placement iteration and proceed to **`MV-153`** (`D-161` Missing-Move operational check on Discovery CV + Public OOD-01, pure CPU, `$0.00` USD) followed by the **`G-05` Gate-Readiness Brief (`[A→H]`)** for the operator. No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands (parallel `2 × gpu.3090:1` across folds `0..4`, then pure CPU `score`)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail

# 1. Verify blind freeze before any Step 2 GPU training
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-152 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d186_mv152_comp_xenc_placement verify-freeze --out /work/embed-write/output/moves/mv152-r313

# 2. Train folds 0,1,2 and folds 3,4 in parallel across both RTX 3090s (D-102)
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 45m -n "embed-write MV-152 Step 2 folds 0-2" -- bash -c 'set -euo pipefail; export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; for f in 0 1 2; do /work/embed-write-train/venv/bin/python -m experiments.d186_mv152_comp_xenc_placement train-fold --out /work/embed-write/output/moves/mv152-r313 --fold "$f"; done' &
PID_A=$!

/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 35m -n "embed-write MV-152 Step 2 folds 3-4" -- bash -c 'set -euo pipefail; export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; for f in 3 4; do /work/embed-write-train/venv/bin/python -m experiments.d186_mv152_comp_xenc_placement train-fold --out /work/embed-write/output/moves/mv152-r313 --fold "$f"; done' &
PID_B=$!

wait "$PID_A"
wait "$PID_B"

# 3. Score on pure CPU and verify Step 2 directory hygiene
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-152 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d186_mv152_comp_xenc_placement score --out /work/embed-write/output/moves/mv152-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-152 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d186_mv152_comp_xenc_placement verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv152-r313
```

An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv152-r313/freeze.json`):** `ed41d6cf5a5b443b419c99c109faf1697959d91d340472f93cab40a30e7e0f8f`

- **Code closure (`16` files):**

```text
0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf  experiments/d112_5x_g05_operational_discovery.py
854e9f968ac26280457806ee42ee0d7a0c186123a728c98ed31768dcb247d83a  experiments/d112_g07_modernbert_xenc_rescue.py
8925251078e8c5b82b96570823208909c49d9b17c40437aa8926324e69f59c14  experiments/d112_missing_move_discovery.py
3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388  experiments/d112_mv84_init_misplacement_detector.py
7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709  experiments/d112_structure_discovery.py
73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a  experiments/d119_mv122_production_checkpoint.py
dfe34d036ad268e8d48575cff7c9d53decc396a3c9bed91ca7d303650516418a  experiments/d173_mv131_paragraph_presence.py
0054adf9b4f282b4670db49d6d13a0c5d4b71ef237c7b83995f4f2628a85acbb  experiments/d177_mv143_hybrid_placement.py
9054ff125b2fc1e03159fac84f165f0c44ee819b2b736916a6e0d50270e218c8  experiments/d179_mv145_operational_placement_flagging.py
fa092a2aae10196c9f8689579b5d38498f0331464bce5d6bf2c2d804a9b98562  experiments/d180_mv146_slow_placement_flagging.py
53fcbdc3ee507c3d69828279b0b3eb05af58586b81756a9f829f1f45c9b7ab97  experiments/d181_mv147_two_layer_placement_verify.py
772c446502aa4c5819ec7dd55d7dd0840c55a76827cac411912687a84e6c63e2  experiments/d182_mv148_local_coherence_proposer.py
48afd32dcf41b98af85f6c3d4aa454510d71da2e3b219a3c961f184282a8e9ac  experiments/d183_mv149_graded_two_layer_verify.py
39bd20390f40820a0d24bd93cdace0f3bb6cfd47ed5b9c477d7d4fd85906fb5d  experiments/d185_mv151_xenc_placement.py
39bb90e3e8861a801d67f554a7f8f30a958e22b669cb16fd92c9b77e14d95814  experiments/d186_mv152_comp_xenc_placement.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned `ModernBERT-large` model directory (`5` files, `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13`, hashed raw-bytes only — never loaded in Step 1):**

```text
55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca  modernbert_large/config.json
44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f  modernbert_large/model.safetensors
ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049  modernbert_large/special_tokens_map.json
9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1  modernbert_large/tokenizer.json
3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2  modernbert_large/tokenizer_config.json
```

- **Pinned fold-matched `D-161` `mv135-r313` checkpoints (`5` files, seed `84002` ONLY, hashed raw-bytes only — never loaded in Step 1):**

```text
0a8435a44fd3583307f3c94cc9d8c29bed2284a329305f5ec1f2d8c2045f8302  mv135/fold-0/shared-s84002.safetensors
cf95497787ede503f8ad91a539058ad6391b90538708751666281a49bf9c3c08  mv135/fold-1/shared-s84002.safetensors
d072f7b29dd14d80e95bf9fbca71b87c5d4097d8ecc9523b543e9e53e7b8ab12  mv135/fold-2/shared-s84002.safetensors
070a8b79d9205befcf36358aed563b45055d3a5cc0bd85b6c136b2782b5572ec  mv135/fold-3/shared-s84002.safetensors
cc9ab2c4b26c2b8ae0024d966a75739f72586f66dd5932e1019e1901e2a9d3d4  mv135/fold-4/shared-s84002.safetensors
```

- **Pinned upstream inputs (`16` files):**

```text
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  mv84/sections_compat.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939  mv92/vectors.npz
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320  mv141/predictions.npz
8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7  mv141/score_meta.json
a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4  ood_rd04/ood_bge_vectors.npz
366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8  mv146/freeze.json
a7274b49af69ba96fda0feff643bc6cb6a16cef8707649c29645943f4c468657  mv148/freeze.json
be223d386e48438649b388c750c9d9b449f3bab0c5bcb44a3d65f93d0293e5b8  mv148/results.json
57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7  mv149/freeze.json
6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc  mv149/results.json
2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b  mv149/qwen_reads.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 7. Caveats and limits (D-186)

1. **Self-supervised / LLM-built and provisional:** training labels are dynamic synthetic cross-paragraph relocations from the `24` Discovery documents; Public OOD-01 evaluation sections and top-4 shortlists come from `MV-146`/`MV-149`. **No person judged a sentence**, this is **not a `G-05` pass**, and it changes no flag, gate, or default.
2. **Unwired by design:** `experiments/d186_mv152_comp_xenc_placement.py` is called only via its CLI; no product module imports or wires it.
3. **Domain & synthetic-to-real transfer:** self-supervised cross-paragraph relocations are a Stage-1 proxy for naturally misplaced sentences; strong performance on synthetic relocations is a necessary condition, not a guarantee of human-judged revision utility.
4. **Locked private splits untouched:** `test_half` (`29` docs) and `MV-33` (`7` docs) were never opened for text (`0` overlap verified mechanically).
5. **Step 1 blindness:** zero model weights were loaded, zero GPU fits were run, and zero real-data scores, thresholds, or label overlaps were computed in Step 1 (`step2_run: false`, `gpu_fits_run: 0`, `model_weights_loaded: false`, `llm_calls_made: 0`).
6. **Terminal synthetic placement run (`D-186`):** under any verdict after Step 2 audit, synthetic single-sentence placement iteration closes and the project pivots to `MV-153` and the `G-05` Gate-Readiness Brief (`[A→H]`).
