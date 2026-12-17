# MV-121 · D-112 `G-05` Placement Cross-Paragraph Discourse-NLI Relocation-Margin & Two-Layer Rescue: Step 1 D-034 Freeze

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery freeze, freezing the next RTX 3090 zero-shot cross-encoder placement relocation-margin scoring run ahead per D-102. It is **NOT** a `G-05` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 1 enforced strict D-034 blindness: **zero real-data reads**, **zero JSON/JSONL/NPZ parsing of any upstream file** (raw-byte SHA-256 hashing of all `23` pinned upstream files ONLY, with HF snapshot symlinks resolved via `os.path.realpath`), **zero `numpy.load` calls**, **zero model weight loads**, **zero GPU runs**, **zero LLM calls**, and **`$0.00` USD** cloud spend.

- **Row & lane:** MV-121 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A558` (2026-12-17).
- **Module & tests:** `experiments/d112_g05_nli_relocation_placement_rescue.py` (`verify_inputs`, `freeze`, `verify_freeze`, `extract_candidate_zero_oracle_spec`, `aggregate_relocation_features`, `score`, `evaluate`, `evaluate_verdicts`, `check_nli_polarity_logits`, `check_factcg_polarity_logits`, CLI; caller: CLI, unwired in product code by design until `G-05` passes), `tests/test_d112_g05_nli_relocation_placement_rescue.py` (`8` tests, `0` failed, `0` skipped; initial TDD red `253caa0b3745ea72749b04545a87af6e8057446e` under `gq` lease `e7939455a8` / green `ece04825d265119c0e198023f53aa417e63d1935` under `gq` lease `5faeee8625`; repair R313/A558-2 TDD red `cad96f692ec63529d21b76f1bbab1c780a427d9b` under `gq` lease `d057ed7fad` / green `dd97b59b17feadc08396388292368cbea822823f` under `gq` lease `097cb6df5d`, `cpu:2`, `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`). Leaves all prior `experiments/*.py` modules, `analysis/*.py`, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories unmodified.
- **Preregistration record:** `experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json` (zero-shot bidirectional relocation-margin scoring spec for `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` with `entail=0, neutral=1, contra=2` and `yaxili96/FactCG-DeBERTa-v3-Large` with `grounded=1, ungrounded=0`, `factcg_score_definition = "logits[:, 1] - logits[:, 0]"`, synthetic polarity controls verified before real-data reads, strict zero-oracle feature extraction with clean `0.0` fallbacks and zero `NaN`s for 1-sentence paragraphs, RTX 3090 single-candidate batched pure-inference latency benchmark spec for both models, `<= 1e-12` parity lock against `MV-102`, `MV-108`, and `MV-111`, seeds, exhaustive 4-axis pre-registered verdict rules, Step 2 commands, and raw-byte SHA-256 digests for all `23` pinned upstream files; zero private corpus text, zero document IDs, zero section IDs, zero headings).
- **Private freeze folder:** `/work/embed-write/output/moves/mv121-r313/` containing strictly `1` file after Step 1 (`freeze.json`; `step2_run = false`, `upstream_json_parsed = false`, `np_load_called = false`, `model_weights_loaded = false`, `gpu_runs = 0`, `requests_sent = 0`, `cloud_spend_usd = 0.0`).
- **Freeze & verify-freeze evidence:** `freeze` + `verify-freeze` under `gq` lease `bb54984475` (`cpu:2`, thread cap `2`), exit `0`, `ok = true`, `files = ["freeze.json"]`.

## Scientific Objective & Strict Step-1 Blindness (D-034, D-039, D-102, D-112, D-115)

`MV-121` directly attacks the remaining `3`-false-flag gap (`FF/doc@R50 = 1.1250 -> <= 1.0000`, `R@1FF = 0.4959 -> >= 0.5000`) left open by audited `MV-108` (`PR #1602`) and `MV-111` (`PR #1624`) on `MV-91`..`MV-111`'s exact frozen `5,208`-item placement denominator (`246` planted cross-paragraph positives + `4,962` unperturbed negatives across `246` multi-paragraph sections / `24` non-MV-33 discovery docs / `5` verbatim `MV-84` folds) and `MV-108`'s exact frozen `989`-candidate zero-truncation `r85` funnel (`207` positives, `782` negatives; zero new LLM calls; 100% offline I9; `$0.00` USD):

1. **Cross-Paragraph Discourse-NLI & `FactCG` Relocation-Margin Scoring (`score` in Step 2, `gpu.3090:1 cpu:4`, `bfloat16_autocast`, `$0.00` USD):**
   - Verifies `DeBERTa-NLI` (`entail=0, contra=2`) and `FactCG` (`grounded=1`) polarity on deterministic synthetic controls **before** any real-data reads (`local_files_only=True`, `max_length = 512`, `truncation = True`).
   - Enforces a **strict zero-oracle-peeking invariant**: `score` never reads `origin_para_idx`, `true_home_paragraph`, `is_planted`, `label`, or `y` when computing features or selecting `nli_best_alt_para_idx`.
   - For each of `MV-108`'s `989` funnel candidates `(doc, section, current_para, target_sent)`, scores bidirectional `(target_sent, s)` and `(s, target_sent)` against every other sentence `s` in the candidate's containing section and aggregates `23` strictly zero-oracle paragraph-cohesion & relocation features:
     - Immediate neighbor (`prev_sent`, `next_sent` in `curr_para`) NLI `entail_minus_contra` & max contradiction (`has_prev`, `has_next`, `prev_nli_diff`, `next_nli_diff`, `curr_adj_nli_mean`, `curr_adj_contra_max`), with clean `0.0` fallbacks and zero `NaN`s for 1-sentence paragraphs (`curr_para_has_other = 0.0`).
     - `curr_para` max/mean bidirectional NLI (`curr_nli_max`, `curr_nli_mean`, `curr_nli_prob_max`) and `FactCG` (`curr_factcg_max`, `curr_factcg_mean`) over other sentences in `curr_para`, plus `curr_para_has_other` and `log1p_curr_para_len`.
     - `best_alt_para` (`max_{p != curr_para}`) max/mean bidirectional NLI (`alt_nli_max`, `alt_nli_mean`, `alt_nli_prob_max`) and `FactCG` (`alt_factcg_max`, `alt_factcg_mean`) across alternative paragraphs in the same section.
     - Explicit **relocation margins**: `alt_minus_curr_nli_max`, `alt_minus_curr_nli_mean`, `alt_minus_curr_nli_prob_max`, `alt_minus_curr_factcg_max`, `alt_minus_curr_factcg_mean`.
     - `nli_best_alt_para_idx`: deterministic argmax alternative paragraph ID by mean bidirectional NLI `entail_minus_contra`, tie-broken deterministically by earliest paragraph index (`-1` if none), strictly zero-oracle.
   - Benchmarks RTX 3090 single-candidate batched pure-inference latency (`median_ms`, `p95_ms`, `mean_ms`, `pct_under_250ms`, `peak_vram_mb`) for both `deberta_nli` and `factcg` (`5` warmup candidates, `50` timed candidates, `torch.cuda.synchronize()`).
   - Saves `nli_relocation_scores.npz` (with embedded `item_ids` and `fold_ids` metadata fail-closed cross-checked in `evaluate`), `score_summary.json`, and `latency_benchmark.json`.
2. **5-Fold Doc-Held-Out Evaluation (`evaluate` in Step 2, `BOOT_SEED = 121100`, `2,000`-draw whole-doc cluster bootstrap over `24` docs, OOF L2-logistic `λ = 1.0`, `gtol = 1e-12`, standardized strictly inside each training fold `fold != k`):**
   - Verifies `<= 1e-12` parity against `MV-102` (`hybrid_mv102_mv97_bge_oof`), `MV-108` (`two_layer_mv102_qwen2m_oof`), and `MV-111` (`two_layer_combined_generic_plus_contrastive_oof`) on the exact `5,208`-item denominator.
   - Evaluates **`4` primary OOF arms** on the exact `5,208`-item denominator:
     1. `nli_relocation_funnel_oof`: NLI+FactCG relocation features alone inside the `989`-candidate funnel (with non-funnel items scored deterministically below funnel min).
     2. `two_layer_mv102_nli_fast_oof`: Stage-1 `MV-102` hybrid + NLI+FactCG relocation features (**ZERO LLM calls**).
     3. `two_layer_mv108_qwen2m_nli_oof`: Stage-1 `MV-102` + `MV-108` generic Qwen + NLI+FactCG relocation features.
     4. `two_layer_mv111_combined_nli_oof`: Stage-1 `MV-102` + `MV-108` generic + `MV-111` contrastive + NLI+FactCG relocation features.
   - Computes `nli_best_alt_para_argmax_hit` target-paragraph localization hit rate on all `207` funnel positives AND on detected positives at `@R50` (comparing against `MV-111`'s `74.2%–78.4%`).

**Step-1 blindness verified:** `freeze()` and `verify_freeze()` hash all `23` pinned upstream files (`mv84` 3, `mv102` 2, `mv103` 1, `mv108` 4, `mv111` 3, `factcg` 5, `deberta_nli` 5) as raw bytes ONLY via `os.path.realpath`, never parse any upstream JSON/JSONL/NPZ file, never call `numpy.load`, and never load model weights (proven by `test_step1_blindness_hashes_23_opaque_bytes_only_via_realpath_and_verify_freeze`).

## Frozen Evaluation Protocol, Seeds & Exhaustive Verdicts (D-034)

- **Seeds:** `BOOT_SEED = 121100`, `2,000`-draw whole-document cluster bootstrap over `24` docs.
- **Exhaustive pre-registered verdicts (`evaluate_verdicts`, 4 axes, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `mv121_placement_g05_rescue_verdict`:
     - `clears_g05_placement_bar`: any primary arm clears `precision_at_r50 >= 0.70`, `recall_at_r50 >= 0.50`, AND `unperturbed_ff_per_doc_at_r50 <= 1.0` on exact `5,208`-item denominator.
     - `beats_mv108_and_mv111_below_bar`: else if any primary arm achieves strictly positive `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs BOTH `MV-108` (`two_layer_mv102_qwen2m_oof`) and `MV-111` (`two_layer_combined_generic_plus_contrastive_oof`).
     - `no_gain_over_mv108_and_mv111`: otherwise.
  2. `mv121_fast_nli_vs_stage1_verdict`:
     - `fast_nli_beats_mv102_stage1`: `two_layer_mv102_nli_fast_oof` clears `delta_pr_auc.ci_lo > 0.0` OR `delta_recall_at_1ff.ci_lo > 0.0` vs `hybrid_mv102_mv97_bge_oof`.
     - `fast_nli_neutral_or_worse`: otherwise.
  3. `mv121_target_para_hit_verdict`:
     - `nli_target_para_hit_clears_80pct`: `nli_best_alt_para_argmax_hit >= 0.80` on all `207` funnel positives OR on detected positives at `@R50`.
     - `nli_target_para_hit_below_80pct`: otherwise.
  4. `nli_relocation_latency_viability_verdict`:
     - `under_250ms_per_candidate`: both `deberta_nli.median_ms` and `factcg.median_ms` are strictly finite `> 0.0` (non-bool) AND `min(deberta_nli.median_ms, factcg.median_ms) <= 250.0`.
     - `over_250ms_per_candidate`: otherwise.

## Step 2 Precondition (Mandatory Before Any Real-Data Read or GPU Scoring)

MV-121 Step 2 (`verify-freeze` -> `score` -> `evaluate`) executes **only after** this Step 1 freeze PR passes independent strong-model D-034 review and merges to `main`. Zero fine-tuning and zero LLM calls are made in Step 2 (`$0.00` USD).

## Compute Leases (D-069, D-081)

| Step | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| TDD red (`253caa0b3745`) | `e7939455a8` | `cpu:2` | 2 | 1 | Intended `ImportError` before module creation |
| TDD green (`ece04825d265`) | `5faeee8625` | `cpu:2` | 2 | 0 | `6` tests OK, `0` failed, `0` skipped (`1.463 s`) |
| Step 1 `freeze` + `verify-freeze` (initial) | `a9fec8c749` | `cpu:2` | 2 | 0 | `ok = true`, `23` upstream raw-byte hashes via `realpath`, `files = ["freeze.json"]` |
| Repair TDD red (`cad96f692ec6`) | `d057ed7fad` | `cpu:2` | 2 | 1 | Intended `2` failures (FactCG gauge invariance & `scoring_spec` / strict bool check) |
| Repair TDD green (`dd97b59b17fe`) | `097cb6df5d` | `cpu:2` | 2 | 0 | `8` tests OK, `0` failed, `0` skipped (`1.667 s`) |
| Step 1 re-`freeze` + `verify-freeze` | `bb54984475` | `cpu:2` | 2 | 0 | `ok = true`, `23` upstream raw-byte hashes via `realpath`, `files = ["freeze.json"]`, `0` upstream reads, `0` `np.load`, `0` weight loads, `0` GPU runs, `0` LLM calls, `$0.00` USD |

## Pinned Hashes (sha256)

- **MV-121 Step 1 private file (`/work/embed-write/output/moves/mv121-r313/`):**
  - `freeze.json`: `988bf2d14e426bdd0a64fb0d9f6da3f2d265c21a54a287ad48546107aafe829e`
- **Tracked preregistration & code:**
  - `experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json`: `e26331709c906f300a01e76a0cd7f837bca59c76ca599bf5f1be07588146fccf`
  - `experiments/d112_g05_nli_relocation_placement_rescue.py`: `9417120dc496bbca7763e5b7692104e86377c79f191f32150c3d9432a0c14e2b`
- **Upstream audited inputs (`mv84` 3, `mv102` 2, `mv103` 1, `mv108` 4, `mv111` 3, `factcg` 5, `deberta_nli` 5 — `23` files total):** all `23` upstream raw-byte SHA-256 digests are pinned verbatim in `experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json` and `/work/embed-write/output/moves/mv121-r313/freeze.json`:
  - `mv84/plan.json`: `b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a`
  - `mv84/sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
  - `mv84/table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
  - `mv102/oof_predictions.npz`: `b4d62ee11addfa56012f341984ac4c055d2e63609baf0e5190cd7f9da4327a48`
  - `mv102/results.json`: `480c48babea3b3a8f651618c89f7d24d7975a564ee9748d9e6e52b1c56710a9e`
  - `mv103/results.json`: `91d029cd7392db7387157a1fe2e3fefc0e13bf6338bfbbfa23de28ec4d00e074`
  - `mv108/funnel_manifest.json`: `18b09bb5f896af2927efa6b924b9b4ae1c7cc50fbb4d3e9b83c4b89bf8b023c1`
  - `mv108/part_a_qwen4_35b.jsonl`: `5d892d791ff6ad7c4fece2210aaa7ba1eca6bd3c2d3b91f89d565a904d51ea07`
  - `mv108/part_a_qwen38_27b.jsonl`: `bf3c6010dd288e4e7a418a5519f7801beb682a8ec8f9968fec2f74c9df6559a3`
  - `mv108/results.json`: `c20f34b6e3227c04bada7887718c6c63555cc2489c5d21bd36e6c8fe1a82e3be`
  - `mv111/contrastive_qwen4_35b.jsonl`: `2741371fb674b99396ceacfdcd248f394b64e415de340c4963cffc6e68ae01ed`
  - `mv111/contrastive_qwen38_27b.jsonl`: `077e5d8f1999a9301ac2a4224856d13d18de4111ce5815b953969b251237edb0`
  - `mv111/results.json`: `829d0632667813e5abc7879c70ef64fa885fc3b75a83a73820d1065c205a1230`
  - `factcg/config.json`: `6cd7a7f11c44516a4a8e4378514ee0c18e4bf5fa252857fd56254db2e4279184`
  - `factcg/tokenizer_config.json`: `557b3d33d3f41b81ad769244e506549e98a1857d41dd58160aacd4d98d710b5a`
  - `factcg/tokenizer.json`: `05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202`
  - `factcg/spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`
  - `factcg/model.safetensors`: `379a343d1ca25c9dfe24ae149f76cc958ea4f09c00dae88bd49bbbf58c749d5e`
  - `deberta_nli/config.json`: `7f9d420b616691c5b575bab8839719aefbddc656d8e1316519414b097ce43e3d`
  - `deberta_nli/tokenizer_config.json`: `556a192d83e3edb45a09a6207095dd9295c3b2279062e5cc430feac4cb7a0817`
  - `deberta_nli/tokenizer.json`: `7aa118770f066a74530d161c7d0b994d0629cc0ff3a0df213f184192773f960a`
  - `deberta_nli/spm.model`: `c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd`
  - `deberta_nli/model.safetensors`: `c03cd208bf920b4fbbb182a0535859a566e8acc3477d2b536bf87b769978524b`

## Step 2 Commands (Only After Step 1 Passes D-034 Review & Merges)

```sh
# 1. Verify freeze integrity (pure CPU, raw-byte hashes only via realpath, zero JSON/NPZ/weight reads)
/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-121 verify-freeze" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_nli_relocation_placement_rescue verify-freeze \
  --out /work/embed-write/output/moves/mv121-r313 \
  --record experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json

# 2. Zero-oracle bidirectional DeBERTa-NLI + FactCG relocation scoring on 989 funnel items + RTX 3090 latency ($0.00 USD)
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 25m -n "embed-write MV-121 Step 2 score" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO \
  /work/embed-write-train/venv/bin/python -m experiments.d112_g05_nli_relocation_placement_rescue score \
  --out /work/embed-write/output/moves/mv121-r313 \
  --record experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json

# 3. Evaluate 4 primary OOF arms + MV-102/MV-108/MV-111 parity + target-para hit + 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write MV-121 evaluate" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_g05_nli_relocation_placement_rescue evaluate \
  --out /work/embed-write/output/moves/mv121-r313 \
  --record experiments/preregistration/d112_g05_nli_relocation_placement_rescue.json
```
