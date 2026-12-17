# MV-118 · D-112 `G-07.3` Section-Context & Length-Debiased Fine-Tuned `MV-84`-Init `ModernBERT-large` Unsupported-Claim & Evidence-Ablation Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** Step 1 blind freeze for `MV-118` (`G-07.3` section-context & length-debiased fine-tuned `MV-84`-init `ModernBERT-large` unsupported-claim & evidence-ablation rescue + zero-new-LLM-cost two-layer decoupled-grounding fusion on `MV-104`/`MV-114`/`MV-116`'s exact frozen `250` `all_eligible_250` grounded claim+evidence paragraphs, `203` `len_ge2_both` pairs, `74` `mv94_b2_74_slice` parity pairs, and `374` unperturbed `B1` `C5_high_conf` paragraphs stratified into `b1_len1` and `b1_len_ge2` across `24` non-MV-33 discovery documents / `5` verbatim `MV-84` document folds; Round 241, freezing ahead per D-102). It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero LLM calls**, **zero GPU fits**, **zero `numpy.load` calls**, **zero model weight loads**, **zero reads or JSON parsing of real corpus text, labels, predictions, vectors, or upstream `results.json`**, and **`$0.00` USD** cloud spend (100% offline invariant I9).

- **Row & lane:** MV-118 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A551` (2026-12-17).
- **Module & tests:** `experiments/d112_g07_sec_context_unsupported_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `format_section_with_target_para`, `_extract_mv84_role_classes`, `_extract_mv84_mark_yes_idx`, `select_length_debiased_intact_negatives`, `_grad_accum_denom`, `fit`, `evaluate`, `evaluate_verdicts`, CLI; caller: CLI, unwired in product code by design until `G-07` passes), `tests/test_d112_g07_sec_context_unsupported_rescue.py` (`7` tests, `0` failed, `0` skipped; initial TDD red `b0e41e9df98f` lease `3da34c7b1d`, initial TDD green `abaf3e9b738a` lease `02285a6bf1`, repair TDD red `d03bb777063d` lease `4e15f8f35d`, repair TDD green `295b051b852d` lease `838d47e5bc`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py`, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and all prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json` (full-section `[TARGET_PARA]` & length-debiased negative specs, 2-arm 5-fold `MV-84`-init `ModernBERT-large` & latency specs, 5-arm evaluation & `MV-103`/`MV-104`/`MV-114` parity lock specs, `B1` `b1_len1`/`b1_len_ge2` stratification, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 `gq` commands, `15` code SHA-256 digests, and `29` pinned upstream raw-byte SHA-256 digests across `7` groups; zero corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv118-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_fits_run = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `1450dfa371` (`cpu:2`, thread cap `2`), exit `0`, `step2_run = false`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-102, D-112, D-115, I9)

Audited `MV-114` (`PR #1622`) established that a 5-fold `MV-84`-init `ModernBERT-large` detector achieves `0.9339` fast `ablation_roc_auc` at `23.15 ms/paragraph`, but failed `B1` volume (`14.4583 FF/doc` vs `<= 10.0`) because local-paragraph-only input lacks cross-paragraph section support and learns a 1-sentence prior (`101/101` 1-sentence `B1` paragraphs flagged). Audited `MV-116` (`PR #1625`) showed that zero-shot section-level NLI (`FactCG` / `DeBERTa-NLI`) sits near chance (`0.4853`–`0.5187`). `MV-118` synthesizes both findings (`0` new LLM calls, `$0.00` USD, 100% offline I9, private `test_half` untouched):

1. **Full-Section `[TARGET_PARA]` Representation & Length-Debiased Fine-Tuning (`fit`, RTX 3090 `gpu.3090:1 cpu:4`, `bfloat16`, `max_length = 4096`, `$0.00` USD):**
   - Renders each item as the full containing section in reading order with the target paragraph explicitly bracketed (`[TARGET_PARA] ... [/TARGET_PARA]`, preserving non-eval frame sentences cleanly, zero oracle markers), replacing ONLY the target paragraph with its ablated text on ablated items while keeping all other paragraphs of the section intact.
   - For each fold `k in 0..4`, loads `ModernBERT-large` initialized strictly from fold `k`'s own `MV-84` encoder checkpoint (`fold-{k}/shared-s84001.safetensors`, `170/170` exact encoder keys check, ignoring ONLY `heads.*`, strictly `fold != k` training docs only — zero document leakage), and trains two parallel 5-fold arms (`gradient_checkpointing` enabled during training / disabled during inference, `bfloat16` autocast on CUDA, unweighted `BCEWithLogitsLoss`, AdamW `lr = 2e-5`, `4` epochs, `batch_size = 2`, `grad_accum_steps = 2` [effective batch size `4`], cosine warmup `10%`):
     - **Arm 1 (`mv118_sec_only_oof`, seed `118000 + k`):** trained on the exact `train`-fold intact (`y = 0`) and ablated (`y = 1`) pairs formatted with full-section `[TARGET_PARA]` context.
     - **Arm 2 (`mv118_sec_debiased_oof`, seed `118500 + k`):** trained on the same `train`-fold pairs PLUS up to `200` deterministic **length-debiased intact negatives (`y = 0`)** drawn strictly from `train`-fold non-`B1` non-`all_eligible` paragraphs (stratified 50/50 between `1`-sentence and `>= 2`-sentence paragraphs, filling any shortfall from the other stratum) whose containing section has at least one `MV-84` OOF evidence-bearing sentence (`max(p_cites_source, p_quantified) >= 0.50`) in *another* paragraph of the same section (explicitly asserting `0` val-fold doc overlap, `0` `B1` overlap, and `0` `all_eligible` overlap).
   - Saves `oof_predictions.npz`, `fit_summary.json`, and `latency.json` (Fold-0 RTX 3090 `bfloat16` single-section `batch_size = 1` pure-inference `median_ms`, `median_ms_per_section`, `p95_ms`, `mean_ms`, `pct_under_100ms`, `peak_vram_mb` after `10` warmup sections with `torch.cuda.synchronize()`).
2. **5-Fold Doc-Held-Out Evaluation, `B1` Length Stratification & Two-Layer Fusion (`evaluate`, pure CPU `cpu:4`, `BOOT_SEED = 118100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs):**
   - Verifies `<= 1e-12` parity against `mv103-r313/results.json`, `mv104-r313/results.json`, and `mv114-r313/results.json`.
   - Evaluates all **`5` primary arms** alongside parity-locked `MV-103` and `MV-114` baselines:
     1. `mv118_sec_only_oof`
     2. `mv118_sec_debiased_oof`
     3. `mv118_sec_debiased_cal_oof` (strictly OOF Platt calibration of `mv118_sec_debiased_oof`, `λ = 1.0`, `gtol = 1e-12`)
     4. `two_layer_mv118_decoupled_qwen38_oof` (strictly OOF L2-logistic combining `[mv118_sec_debiased_logit, mv103_decoupled_qwen38_score]`, `λ = 1.0`, `gtol = 1e-12`)
     5. `two_layer_mv118_decoupled_qwen2m_oof` (strictly OOF L2-logistic combining `[mv118_sec_debiased_logit, mv103_decoupled_qwen4_score, mv103_decoupled_qwen38_score]`, `λ = 1.0`, `gtol = 1e-12`)
   - Evaluates across `all_eligible_250` (`250`), `len_ge2_both` (`203`), `mv94_b2_74_slice` (`74`), and `B1` (`374`, PLUS explicit `B1` stratification into `b1_len1` [`1`-sentence paragraphs] and `b1_len_ge2` [`>= 2`-sentence paragraphs]).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `29` pinned upstream files (`mv84` 14, `mv94` 2, `mv103` 4, `mv104` 2, `mv114` 1, `v3_units` 1, `modernbert_large` 5) as raw bytes ONLY via `os.path.realpath` without parsing any upstream JSON/JSONL/NPZ file, without calling `numpy.load`, and without loading model weights (enforced by `test_step1_blindness_raw_byte_hashes_only_and_verify_freeze_refusals`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `FIT_SEED_SEC_ONLY_BASE = 118000` (fold `k` uses `118000 + k`), `FIT_SEED_DEBIASED_BASE = 118500` (fold `k` uses `118500 + k`), `BOOT_SEED = 118100`, `MV84_INIT_SEED = 84001` (`2,000` whole-document cluster bootstrap draws across `24` docs).
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `g07_3_sec_ablation_verdict`:
     - `fast_sec_clears_ablation_and_len_ctrl_bar`: any arm in `FAST_SEC_ARMS` achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` across ALL THREE of `all_eligible_250`, `len_ge2_both`, and `mv94_b2_74_slice`.
     - `fast_sec_clears_all_eligible_only`: else if any arm in `FAST_SEC_ARMS` achieves `ablation_roc_auc >= 0.65` AND `ci_lo > 0.55` on `all_eligible_250`.
     - `fast_sec_ablation_weak_or_null`: otherwise.
  2. `g07_3_sec_b1_volume_verdict`:
     - `fast_sec_rescues_b1_to_actionable_bar`: exists an arm in `FAST_SEC_ARMS` clearing ALL THREE ablation bars (`all_eligible_250`, `len_ge2_both`, `mv94_b2_74_slice`) AND finite `0.0 <= b1_flags_per_doc <= 10.0` at `p >= 0.50`.
     - `fast_sec_high_conf_rescues_b1`: else if exists an arm in `FAST_SEC_ARMS` clearing ALL THREE ablation bars AND finite `0.0 <= b1_flags_per_doc_at_07 <= 10.0` at `p >= 0.70`.
     - `fast_sec_b1_still_unrescued`: otherwise.
  3. `g07_3_sec_vs_mv103_and_mv114_verdict`:
     - `beats_mv103_and_cuts_mv114_b1`: exists an arm in `FAST_SEC_ARMS` clearing ALL THREE ablation bars AND finite `0.0 <= b1_flags_per_doc < mv114_b1_flags_per_doc` AND on `mv94_b2_74_slice` (`ablation_roc_auc >= mv103_decoupled_qwen38_27b` OR paired `delta_ablation_roc_auc.ci_lo >= -0.05`).
     - `cuts_mv114_b1_below_mv103_auc`: else if exists an arm in `FAST_SEC_ARMS` clearing ALL THREE ablation bars AND finite `0.0 <= b1_flags_per_doc < mv114_b1_flags_per_doc`.
     - `no_b1_reduction_over_mv114`: otherwise.
  4. `trained_latency_viability_verdict`:
     - `under_100ms_per_section`: strictly finite non-bool `0.0 < median_ms_per_section <= 100.0`.
     - `above_100ms_per_section`: otherwise.

## Step 2 Precondition (Mandatory Before Any GPU Fit or Real-Data Read)

MV-118 Step 2 (`verify-freeze` -> `fit` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`.

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Initial TDD red (`b0e41e9df98f`) | `3da34c7b1d` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| Initial TDD green (`abaf3e9b738a`) | `02285a6bf1` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`0.366 s`) |
| Repair TDD red (`d03bb777063d`) | `4e15f8f35d` | `cpu:2` | 2 | 1 | Intended `1` error + `2` failures for `_grad_accum_denom`, `max_negatives=0`, NPZ metadata check |
| Repair TDD green (`295b051b852d`) | `838d47e5bc` | `cpu:2` | 2 | 0 | `7` tests OK, `0` failed, `0` skipped (`0.361 s`) |
| Step 1 re-freeze + `verify-freeze` | `1450dfa371` | `cpu:2` | 2 | 0 | `ok = true`, `step2_run = false`, strictly `1` private file (`freeze.json`), all `29` upstream raw-byte SHA-256s verified |

## Pinned Hashes (sha256)

- **MV-118 Step 1 private file (`/work/embed-write/output/moves/mv118-r313/`):**
  - `freeze.json`: `d9a3357b0570e187e8c3f560c27c0487ef344d945f44871123e2bf087ca8fdc3`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json`: `ebc15852cb3b733129b26d56217a84c2b8c779e9d350976069986b116f0fea31`
  - `experiments/d112_g07_sec_context_unsupported_rescue.py`: `78af8f5738180e6ad6e79d0c0f0f81e8c3134d022a6992ea01ec2448984ee726`
  - `experiments/d112_g07_zeroshot_nli_ablation_rescue.py`: `2af442f66087cd5e77e4bda7e0cb0333947f44296326b15639e804f5b5c2ec55`
  - `experiments/d112_g07_fast_unsupported_ablation.py`: `17da2f922f33f641b0b07c88572023eb51bd4e9e28640580f6435c783c8cd9d3`
  - `experiments/d112_g07_support_retrieval_and_cross_para.py`: `8504410f2e639e8f3984d2d3ce3ea9066c4f2cfad66fe73d9ff20e1c4839b51e`
  - `experiments/d112_mv99_funnel_and_decoupled_grounding.py`: `61e1dca7c6749c18a4d70a57e65c433afe3c7016a176f88f698845e7007ab749`
  - `experiments/d112_mv97_funnel_and_local_grounding.py`: `0482f68b01ab085ee16d7706f84a91eddde47da16a38aaca24d0dc88dfdec8f9`
  - `experiments/d112_mv84_init_misplacement_detector.py`: `3225afab6d6eed2b5a8de546f1a15ab4b5233cb06c689e395b714de95e99c388`
  - `experiments/d112_slow_verifier_scaling.py`: `53f0ca2dad5d5e7e1b524c07b8bc18ae754736202a7d8c52e8f0884fe7f68867`
  - `experiments/d112_two_layer_slow_verifier.py`: `0c9eac5a72237d919c4fb497daff6f96cd45bd6110b4123784c4f96277547ca2`
  - `experiments/d112_5x_g05_operational_rescue.py`: `9210a9f7bd70a0a5b2ff28684ff7feeb506000bda19df024c375521a79607e70`
  - `experiments/d112_5x_g05_operational_discovery.py`: `0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf`
  - `experiments/d112_placement_discovery.py`: `2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a`
  - `experiments/d116_public_ood_eval.py`: `7e2e895a4bd49dd0be629414bd2b2874be389b2e765fb7a942e8db7f91406ae2`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/preregistration.py`: `a3c518182a09062a9b7c558675ada24b8dba49eeff7f764623bbebec9c27bbe7`
- **Upstream audited inputs (`mv84` 14, `mv94` 2, `mv103` 4, `mv104` 2, `mv114` 1, `v3_units` 1, `modernbert_large` 5):** all `29` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json`.

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only, zero reads/np.load/weight loads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-118 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_sec_context_unsupported_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv118-r313 \
  --record experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json

# 2. Fast layer: two 5-fold MV-84-init ModernBERT-large full-section arms + fold-0 latency benchmark
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 60m -n "embed-write MV-118 Step 2 fit" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g07_sec_context_unsupported_rescue fit \
  --out /work/embed-write/output/moves/mv118-r313 \
  --record experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json

# 3. Evaluate 5 primary arms + MV-103/MV-104/MV-114 parity lock + B1 strata + 2,000-draw cluster bootstrap + 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-118 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g07_sec_context_unsupported_rescue evaluate \
  --out /work/embed-write/output/moves/mv118-r313 \
  --record experiments/preregistration/d112_g07_sec_context_unsupported_rescue.json
```
