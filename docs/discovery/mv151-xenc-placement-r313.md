# MV-151 step 1: Stage-1 self-supervised fine-tuned `ModernBERT-large` cross-encoder for cross-paragraph misplacement flagging and clean-section false-flag check on Discovery 5-fold CV and Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184, D-185):** strictly **self-supervised / LLM-built and provisional**, `$0.00` USD, pure CPU in Step 1 (zero model weights loaded, zero GPU fits, zero LLM calls, blocked `LLAMASWAP_URL`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened for text: only their document IDs were compared (`0` overlap). Zero real-data scores, thresholds, or label overlaps were computed in Step 1 (`step2_run: false`, `gpu_fits_run: 0`, `model_weights_loaded: false`, `llm_calls_made: 0`).

- **Row, rulings, and lane:** `MV-151` (`docs/todo-09-corpus.md`), `D-185` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`, `D-183`, `D-184`; lane `R313/A696`, pinned base `8e7fae9533f92268f640c22fa2f930868d18ec4c`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d185_mv151_xenc_placement.py` (caller: its own CLI; unwired by design in product code), `tests/test_d185_mv151_xenc_placement.py` (synthetic fixtures only, zero `ModernBERT-large` loading, blocked `LLAMASWAP_URL`, runs on CPU in `< 2 s`).
- **Private freeze:** `/work/embed-write/output/moves/mv151-r313/freeze.json`, SHA-256 `a7fb0df0b4aa1a1e7e244c50b1d5a4ca6a4bde292d9cdac6bfde1d2dab496fcf` (strictly `1` file in `output/moves/mv151-r313/`, `gq` lease `286886cc1e`).

## 1. Motivation and scope

Prior audited rows established the Stage-1 cross-paragraph misplacement landscape on Public OOD-01 (`40` docs, `181` perturbed + `181` clean sections):

- Audited `MV-148` (`PR #1765`, merge `0dff9f9e`) showed that frozen fast linear features (`fast_local_coherence_logistic`) reach `top4_recall_ceiling = 81.22%` (`147/181`) but only `P@R50 = 0.3463` (`FF/doc@R50 = 3.3500`).
- Audited `MV-146`–`MV-150` (`MV-150` `PR #1772`, merge `83fda3c2`) closed zero-shot local `26B–27B` LLM verification as exhausted on Public OOD-01, with best operational arm `MV-149` `qwen_top4_argmax_fixed_ge6` at `R_exact = 50/181 = 0.2762`, `P_op = 0.8065`, `FF_clean/doc = 0.0750` (`1h 13m` per `40` docs).

`MV-151` tests whether a **fine-tuned local `ModernBERT-large` (`395M`) sentence-in-paragraph cross-encoder** trained strictly on self-supervised synthetic cross-paragraph relocations from the `24` Discovery documents (`5` verbatim document-held-out folds, threshold `tau_oof` calibrated strictly on Discovery 5-fold OOF) clears `G-05` (`P_op >= 0.70`, `R_exact >= 0.50`, `FF_clean/doc <= 1.0`) or significantly beats `MV-149` on the exact pinned `40` Public OOD-01 documents at fast-layer latency, with zero human labels, `$0.00` USD cloud spend, zero LLM calls, and locked `test_half` (`29` docs) + `MV-33` (`7` docs) completely untouched.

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

### Discovery 5-fold CV & self-supervised training-pair counts (structural only)

- Discovery documents: `24` across `5` verbatim document-held-out folds (`fold 0..4`), `327` total sections, `104` multi-paragraph sections (`104` perturbed + `104` clean Discovery evaluation sections; `1,804` sentences per arm).
- Self-supervised pair generation per training fold (`seed = 151010 + fold`, strictly within `fold != val_fold` docs, zero Public OOD-01 text): each sentence in every multi-paragraph training section produces `1` negative (native sentence in its true paragraph) and `1` positive (relocated to a different paragraph `p_dest != p_src` of the same section at a deterministic `insert_slot`).

| Fold | Train docs | Val docs | Train multi-para secs | Val multi-para secs | Train neg pairs | Train pos pairs | Train total pairs | Val eval secs (pert / clean) | Val eval sents/arm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `19` | `5` | `80` | `24` | `1,383` | `1,383` | `2,766` | `24 / 24` | `421` |
| `1` | `19` | `5` | `70` | `34` | `1,279` | `1,279` | `2,558` | `34 / 34` | `525` |
| `2` | `19` | `5` | `94` | `10` | `1,678` | `1,678` | `3,356` | `10 / 10` | `126` |
| `3` | `20` | `4` | `79` | `25` | `1,156` | `1,156` | `2,312` | `25 / 25` | `648` |
| `4` | `19` | `5` | `93` | `11` | `1,720` | `1,720` | `3,440` | `11 / 11` | `84` |

### Public OOD-01 zero-shot evaluation counts

| Metric | Count |
| --- | ---: |
| Public OOD-01 documents (all `40` hold evaluation sections) | `40` |
| Pinned perturbed / clean sections (`mv146/freeze.json` & `mv149/freeze.json`) | `181` / `181` |
| Total evaluation sentences per arm (all sentences in the `181` sections) | `5,868` |
| Pinned `MV-148` top-4 candidates (perturbed / clean, from `mv149/freeze.json`) | `724` / `724` |
| Perturbed insertion-slot buckets (`start` / `middle` / `end`) | `28` / `128` / `25` |

## 3. Frozen model, training, calibration, and evaluation design

- **Input formatting:** for any candidate sentence `s` at index `i` inside host paragraph `P = [s_1, ..., s_k]`, format deterministically as:
  `[TARGET] <s> [/TARGET] [PARAGRAPH] <P with s replaced by [SLOT]> [/PARAGRAPH]`
- **Model & optimization (Step 2 on `gpu.3090:1` under `/work/embed-write-train/venv/bin/python`):**
  - Local offline checkpoint: `/work/embed-write-train/ModernBERT-large/45bb4654a4d5aaff24dd11d4781fa46d39bf8c13` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=NO`).
  - Binary sequence classifier (`AutoModelForSequenceClassification`, `num_labels=1`, `BCEWithLogitsLoss`, `max_length=512`, `bf16` autocast, `attn_implementation='sdpa'`, `AdamW`, `lr=2e-5`, `weight_decay=0.01`, linear warmup `0.1` + cosine decay, `epochs=5`, `batch_size=16`, `grad_clip=1.0`, deterministic per-fold seeds `151000..151004`).
- **Threshold calibration (Discovery 5-fold OOF only, zero Public OOD-01 peeking):**
  - Compute Discovery 5-fold OOF section-argmax probabilities on the `104` perturbed + `104` clean Discovery evaluation sections (`DISCOVERY_EVAL_SEED = 151020`), and freeze a single operational threshold `tau_oof` maximizing Discovery OOF `R_exact` subject to Discovery OOF `P_op >= 0.70` and `FF_clean/doc <= 1.0` (fallback: highest-`P_op` threshold with `FF_clean/doc <= 1.0` if none clears `P_op >= 0.70`, recorded explicitly with `used_fallback: true`).
  - Because Discovery evaluation sections are text-only and do not carry `MV-148` top-4 candidate lists, `xenc_top4_argmax_tau_oof` explicitly shares `cal_all['tau_oof']` from `xenc_all_argmax_tau_oof` (strictly conservative on clean sections, zero Public OOD-01 peeking), recorded as `tau_oof_source: "shared_from_xenc_all_discovery_oof"` in `results.json` (`discovery_oof_calibration` and `arms`). Calling `_section_argmax_from_probs(..., restrict_to_top4=True)` on a section without non-empty `top4_sids` fails closed.
- **Public OOD-01 zero-shot evaluation (`5`-fold mean probability ensemble, `2,000`-draw whole-document cluster bootstrap over `40` docs, seeds `151100`–`151102`):**
  - `xenc_all_argmax_tau_oof`: score every sentence in the section, take section `argmax`, flag iff `prob >= tau_oof`.
  - `xenc_top4_argmax_tau_oof`: restrict to the pinned `MV-148` top-4 candidates per section from `mv149/freeze.json`, take `argmax`, flag iff `prob >= tau_oof`.
- **Paired comparisons (same `2,000`-draw whole-doc bootstrap):**
  - Paired `Δ_R_exact` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`50/181 = 0.2762`, reconstructed per-doc from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `freeze.json`, parity-verified against `mv149-r313/results.json`).
  - Paired `Δ_PR_AUC` vs audited `MV-148` `fast_local_coherence_logistic` (`local_coherence_full`) on Public OOD-01 perturbed sections.
- **Descriptive beside (Step 2 `score` ONLY, deciding nothing):** Discovery 5-fold OOF `PR-AUC`, `ROC-AUC`, `P@R50`, `FF/doc@R50`, `R_exact`/`P_op`/`FF_clean/doc` at `tau_oof`; Public OOD-01 `PR-AUC`, `ROC-AUC`, `P@R50`, `FF/doc@R50`, `slot_bucket` (`start`/`middle`/`end`) breakdown, per-fold OOD variance (`fold 0..4`), and batched GPU inference latency (`ms/doc`) vs `MV-149`.

## 4. Exhaustive frozen verdict rule (D-185 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures on Public OOD-01 primary arms at Discovery-frozen `tau_oof` (non-finite or missing values fail closed to `xenc_insufficient_for_g05`):

| Axis | Priority 1 | Priority 2 | Priority 3 |
| --- | --- | --- | --- |
| `xenc_operational_verdict` | `xenc_clears_g05_bar`: any primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean/doc <= 1.0` | `xenc_improves_over_mv149`: not `clears`, AND any primary arm has `P_op >= 0.70`, `FF_clean/doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-149` `qwen_top4_argmax_fixed_ge6` has CI lo `> 0.0` | `xenc_insufficient_for_g05`: otherwise |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands (parallel `2 × gpu.3090:1` across folds `0..4`, then pure CPU `score`)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail

# 1. Verify blind freeze before any Step 2 GPU training
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-151 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d185_mv151_xenc_placement verify-freeze --out /work/embed-write/output/moves/mv151-r313

# 2. Train folds 0,1,2 and folds 3,4 in parallel across both RTX 3090s (D-102)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 45m -n "embed-write MV-151 Step 2 folds 0-2" -- bash -c 'set -euo pipefail; export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; for f in 0 1 2; do /work/embed-write-train/venv/bin/python -m experiments.d185_mv151_xenc_placement train-fold --out /work/embed-write/output/moves/mv151-r313 --fold "$f"; done' &
PID_A=$!

/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 35m -n "embed-write MV-151 Step 2 folds 3-4" -- bash -c 'set -euo pipefail; export PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none; for f in 3 4; do /work/embed-write-train/venv/bin/python -m experiments.d185_mv151_xenc_placement train-fold --out /work/embed-write/output/moves/mv151-r313 --fold "$f"; done' &
PID_B=$!

wait "$PID_A"
wait "$PID_B"

# 3. Score on pure CPU and verify Step 2 directory hygiene
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-151 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d185_mv151_xenc_placement score --out /work/embed-write/output/moves/mv151-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-151 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d185_mv151_xenc_placement verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv151-r313
```

An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv151-r313/freeze.json`):** `a7fb0df0b4aa1a1e7e244c50b1d5a4ca6a4bde292d9cdac6bfde1d2dab496fcf`

- **Code closure (`13` files):**

```text
0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf  experiments/d112_5x_g05_operational_discovery.py
854e9f968ac26280457806ee42ee0d7a0c186123a728c98ed31768dcb247d83a  experiments/d112_g07_modernbert_xenc_rescue.py
3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388  experiments/d112_mv84_init_misplacement_detector.py
7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709  experiments/d112_structure_discovery.py
73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a  experiments/d119_mv122_production_checkpoint.py
dfe34d036ad268e8d48575cff7c9d53decc396a3c9bed91ca7d303650516418a  experiments/d173_mv131_paragraph_presence.py
9054ff125b2fc1e03159fac84f165f0c44ee819b2b736916a6e0d50270e218c8  experiments/d179_mv145_operational_placement_flagging.py
fa092a2aae10196c9f8689579b5d38498f0331464bce5d6bf2c2d804a9b98562  experiments/d180_mv146_slow_placement_flagging.py
53fcbdc3ee507c3d69828279b0b3eb05af58586b81756a9f829f1f45c9b7ab97  experiments/d181_mv147_two_layer_placement_verify.py
772c446502aa4c5819ec7dd55d7dd0840c55a76827cac411912687a84e6c63e2  experiments/d182_mv148_local_coherence_proposer.py
48afd32dcf41b98af85f6c3d4aa454510d71da2e3b219a3c961f184282a8e9ac  experiments/d183_mv149_graded_two_layer_verify.py
39bd20390f40820a0d24bd93cdace0f3bb6cfd47ed5b9c477d7d4fd85906fb5d  experiments/d185_mv151_xenc_placement.py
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

- **Pinned upstream inputs (`12` files):**

```text
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  mv84/sections_compat.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8  mv146/freeze.json
a7274b49af69ba96fda0feff643bc6cb6a16cef8707649c29645943f4c468657  mv148/freeze.json
be223d386e48438649b388c750c9d9b449f3bab0c5bcb44a3d65f93d0293e5b8  mv148/results.json
57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7  mv149/freeze.json
6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc  mv149/results.json
2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b  mv149/qwen_reads.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 7. Caveats and limits (D-185)

1. **Self-supervised / LLM-built and provisional:** training labels are synthetic cross-paragraph relocations from the `24` Discovery documents; Public OOD-01 evaluation sections come from `MV-146`/`MV-149`. **No person judged a sentence**, this is **not a `G-05` pass**, and it changes no flag, gate, or default.
2. **Unwired by design:** `experiments/d185_mv151_xenc_placement.py` is called only via its CLI; no product module imports or wires it.
3. **Domain & synthetic-to-real transfer:** self-supervised random cross-paragraph relocations are a proxy for naturally misplaced sentences; strong performance on synthetic relocations is a Stage-1 necessary condition, not a guarantee of human-judged revision utility.
4. **Locked private splits untouched:** `test_half` (`29` docs) and `MV-33` (`7` docs) were never opened for text (`0` overlap verified mechanically).
5. **Step 1 blindness:** zero model weights were loaded, zero GPU fits were run, and zero real-data scores, thresholds, or label overlaps were computed in Step 1 (`step2_run: false`, `gpu_fits_run: 0`, `model_weights_loaded: false`).
