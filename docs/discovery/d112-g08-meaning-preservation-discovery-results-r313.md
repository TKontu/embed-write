# MV-107 · D-112 `G-08` Meaning-Preservation Discovery — Dual-Generator Preserve/Break Rewrite Pairs & Cross-Model Blinded Entailment / Offline Fast-Detector Benchmark: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** first operational discovery for `G-08` meaning preservation (`docs/todo-01-experiments.md` `G-08.1`–`G-08.3`; Round 213) on the `24`-doc `5×` `MV-84` discovery corpus (`5` verbatim document folds, `2,000`-draw whole-document cluster bootstrap). It is **NOT** a `G-08` pass, is **NOT** an `AN-06` expert benchmark, carries **zero expert or operator judgment**, spent **`$0.00` USD** (100% offline local models per invariant I9), leaves locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.

- **Row & lane:** MV-107 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A520` (2026-12-17), pinned to Step 1 freeze merge base `6e7d47eb742df9b82a4856dd4eb56d9b40023c78` (`PR #1593`).
- **Frozen Step 1 integrity:** Zero modifications to `experiments/d112_g08_meaning_preservation_discovery.py` (`0da30cf78db59fd292b93e4f9fd9fdec1a05fa3175bc6104e31e64a0fc2f175d`), `experiments/preregistration/d112_g08_meaning_preservation_discovery.json` (`e59ecf4e6cb4d559ea818aa1be1f2c0c0aab65b51db8ad914b71d91fc863c80d`), or `/work/embed-write/output/moves/mv107-r313/freeze.json` (`6dd34962054a62608fc330bfeec40e14522c9a3755175388207ddd14dd885740`).
- **Private Step 2 artifact directory:** `/work/embed-write/output/moves/mv107-r313/` (`13` files total: `freeze.json` + `12` Step 2 outputs; gitignored, zero private text quoted here).
- **Seeds & bootstrap:** `DRAW_SEED = 107001`, `QUERY_SHUFFLE_SEED = 107002`, `BOOT_SEED = 107100`, `BOOTSTRAP_DRAWS = 2000` whole-document cluster bootstrap draws across `24` docs (linear quantiles `[0.025, 0.975]`).

## Pre-Registered Verdicts (Verbatim 3-Axis Outcomes)

| Verdict Axis | Pre-Registered Outcome | Basis (`results.json`) |
| --- | --- | --- |
| `g08_meaning_bar_verdict` | `clears_g08_bar_cross_model` | `combined_all_cross_model_oof` pooled `balanced_accuracy = 0.9746 (0.9565–0.9907)`, `roc_auc = 0.9941 (0.9860–0.9992)` (also cleared by `llm_bidir_entailment_cross_model` at `0.9549` and `combined_fast_sp04_bge_surface_oof` at `0.8927`, all exceeding `>= 0.85`, `ci_lo >= 0.80`, `roc_auc >= 0.90`). |
| `g08_fast_vs_slow_verdict` | `fast_clears_or_matches_slow` | `combined_fast_sp04_bge_surface_oof` clears the pre-registered `>= 0.80` fast bar at pooled `balanced_accuracy = 0.8927 (0.8448–0.9374)`, `roc_auc = 0.9590 (0.9305–0.9835)`. Note nuance: `combined_all_cross_model_oof` still significantly improves over the fast layer by `Δ balanced_accuracy = +0.0819 (+0.0331 to +0.1327)` and `Δ roc_auc = +0.0351 (+0.0141 to +0.0600)`, and also edges out `llm_bidir_entailment_cross_model` alone by `Δ balanced_accuracy = +0.0197 (+0.0003 to +0.0433)` and `Δ roc_auc = +0.0370 (+0.0157 to +0.0641)`. |
| `g08_subtype_coverage_verdict` | `all_four_subtypes_detected` | Best-`balanced_accuracy` arm (`combined_all_cross_model_oof`) achieves pooled break-detection recall `>= 0.75` on all 4 failure modes: `polarity_or_hedge_flip = 0.9833`, `scope_or_qualifier_shift = 0.9667`, `causal_or_direction_reversal = 0.9333`, `number_or_unit_drift = 1.0000`. |

## Stage 1–3 Operational Telemetry

### 1. Pair Sampling (`build-pairs`)

- **Eligible prose sentences:** `4510` from the `6,037` zero-overlap `MV-84` eval sentences.
- **Sampled pairs:** `238` across all `24` docs (`5` verbatim `MV-84` folds: fold `0`: `50`, fold `1`: `50`, fold `2`: `50`, fold `3`: `40`, fold `4`: `48`).
- **Label & subtype balance:** `preserve` (`meaning_preserving`): `119`; `break`: `119` (`polarity_or_hedge_flip`: `30`, `scope_or_qualifier_shift`: `30`, `causal_or_direction_reversal`: `30`, `number_or_unit_drift`: `29`).

### 2. Dual-Generator Validity Telemetry (`generate`, `$0.00` USD)

| Generator Arm | Local Model (`$GQ_MODEL`) | `max_tokens` | Lease ID | `smoke_ok` | `n_sampled` | `n_ok` | `n_valid` | `valid_rate` | `n_failed` | `n_truncated` | `requests_sent` | `http_errors` | `schema_fallbacks` | `parse_repairs` | Rejections (`identical` / `len` / `preserve_num` / `drift_unchanged`) |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen38_27b` | `qwen3.8-27b-hq` | 8192 | `30585b2e68` | `true` | 238 | 238 | 219 | 0.9202 | 0 | 0 | 240 | 0 | 0 | 0 | 3 / 0 / 3 / 15 |
| `qwen4_35b` | `qwen4-35b-a3b-iq4` | 16384 | `19d0ce65c3` | `true` | 238 | 238 | 222 | 0.9328 | 0 | 0 | 240 | 0 | 0 | 0 | 3 / 0 / 1 / 14 |

- Both generators exceed the pre-registered `valid_rate >= 0.85` fail-closed floor with `n_failed = 0`, `n_truncated = 0`, `http_errors = 0`, `schema_fallbacks = 0`, and `parse_repairs = 0`. Items valid under both generators: `n_both_valid = 214` / `238`.

### 3. Cross-Model Blinded Verification Telemetry (`verify`, Zero Self-Judging)

| Pair Tag | Verifier Arm (`$GQ_MODEL`) | Generator Arm | Lease ID | `smoke_ok` | `n_verified` (`n_valid_pairs`) | `n_ok` | `n_failed` | `ok_rate` | `truncated_max_tokens` | `requests_sent` | `http_errors` | `schema_fallbacks` | `parse_repairs` |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4_on_qwen38` | `qwen4_35b` (`qwen4-35b-a3b-iq4`) | `qwen38_27b` | `536ea61f03` | `true` | 219 | 219 | 0 | 1.0000 | 0 | 221 | 0 | 0 | 0 |
| `qwen38_on_qwen4` | `qwen38_27b` (`qwen3.8-27b-hq`) | `qwen4_35b` | `8817979399` | `true` | 222 | 222 | 0 | 1.0000 | 0 | 224 | 0 | 0 | 0 |

### 4. Offline `BAAI/bge-m3` Embedding & `mv92` Parity Check (`embed-pairs`)

- **Final run (`--device cpu`, full `float32`, `/work/embed-write-train/venv/bin/python`, lease `eb82ae96df`, `cpu:8`, thread cap `8`):** `parity_ok = true`, `n_items = 238`, `dim = 1024`, `n_qwen4_valid = 222`, `n_qwen38_valid = 219`, `n_both_valid = 214`, `max_abs_diff = 3.862528e-07` (`<= 1e-3`), `min_cosine = 0.999999999995` (`>= 0.9999`).
- **Operational note (zero frozen code modified):** Two earlier `embed-pairs` attempts failed closed before the `--device cpu` pass: (1) lease `a5051f7acb` (`gpu.3090:1`) failed with `ModuleNotFoundError: No module named 'torch'` in `/work/embed-write/.venv`, so subsequent runs used `/work/embed-write-train/venv/bin/python`; (2) lease `efa60c4062` (`gpu.3090:1`, `CUDA_VISIBLE_DEVICES=0`, default `--device auto`) failed the parity gate (`max_abs_diff = 0.00228468`, `min_cosine = 0.99976`) because `encode_texts_bge_m3` enables `torch.autocast('cuda', dtype=torch.bfloat16)` on CUDA whereas `mv92` vectors were computed in full `float32`. Passing the existing CLI flag `--device cpu` uses `torch.autocast('cpu', enabled=False)` (`float32`) and cleared parity at `3.86e-07` max abs diff.

## 6-Arm 5-Fold Doc-Held-Out OOF Results

### Pooled (Equal-Weight Mean Across Both Cross-Model Regimes, `24` Docs)

| Arm | Balanced Acc (95% CI) | TPR / Preserve Recall (95% CI) | TNR / Break Recall (95% CI) | Flagged Precision (95% CI) | ROC-AUC (95% CI) | PR-AUC Break (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 0.5817 (0.5569–0.6182) | 1.0000 (1.0000–1.0000) | 0.1634 (0.1137–0.2364) | 1.0000 (1.0000–1.0000) | 0.5817 (0.5569–0.6182) | 0.5580 (0.4568–0.6680) |
| `bge_m3_cosine_oof` | 0.5685 (0.4939–0.6503) | 0.7767 (0.7192–0.8318) | 0.3603 (0.2286–0.5080) | 0.5896 (0.3643–0.7560) | 0.5524 (0.4405–0.6670) | 0.6088 (0.4089–0.7580) |
| `surface_and_lexical_oof` | 0.8499 (0.7906–0.9061) | 0.8199 (0.7574–0.8795) | 0.8798 (0.7778–0.9719) | 0.8145 (0.6737–0.9065) | 0.8982 (0.8385–0.9493) | 0.9011 (0.8267–0.9511) |
| `llm_bidir_entailment_cross_model` | 0.9549 (0.9272–0.9798) | 0.9871 (0.9721–1.0000) | 0.9227 (0.8684–0.9697) | 0.9849 (0.9620–1.0000) | 0.9570 (0.9286–0.9817) | 0.9518 (0.9136–0.9797) |
| `combined_fast_sp04_bge_surface_oof` | 0.8927 (0.8448–0.9374) | 0.9056 (0.8541–0.9511) | 0.8798 (0.7938–0.9611) | 0.8927 (0.7960–0.9551) | 0.9590 (0.9305–0.9835) | 0.9596 (0.9200–0.9830) |
| `combined_all_cross_model_oof` | 0.9746 (0.9565–0.9907) | 0.9828 (0.9616–1.0000) | 0.9664 (0.9390–0.9909) | 0.9805 (0.9475–1.0000) | 0.9941 (0.9860–0.9992) | 0.9946 (0.9860–0.9992) |

### Regime A — `qwen4_pairs_judged_by_qwen38` (`n_pairs = 222`)

| Arm | Balanced Acc (95% CI) | TPR / Preserve Recall (95% CI) | TNR / Break Recall (95% CI) | Flagged Precision (95% CI) | ROC-AUC (95% CI) | PR-AUC Break (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 0.5857 (0.5603–0.6238) | 1.0000 (1.0000–1.0000) | 0.1714 (0.1207–0.2475) | 1.0000 (1.0000–1.0000) | 0.5857 (0.5603–0.6238) | 0.5633 (0.4576–0.6743) |
| `bge_m3_cosine_oof` | 0.5927 (0.5099–0.6757) | 0.7949 (0.7143–0.8762) | 0.3905 (0.2531–0.5300) | 0.6308 (0.4000–0.8024) | 0.6181 (0.5094–0.7222) | 0.6640 (0.4750–0.7959) |
| `surface_and_lexical_oof` | 0.8313 (0.7492–0.9043) | 0.7863 (0.6837–0.8772) | 0.8762 (0.7573–0.9896) | 0.7863 (0.6116–0.9024) | 0.8742 (0.7940–0.9465) | 0.8818 (0.7796–0.9494) |
| `llm_bidir_entailment_cross_model` | 0.9724 (0.9484–0.9933) | 0.9829 (0.9550–1.0000) | 0.9619 (0.9184–1.0000) | 0.9806 (0.9484–1.0000) | 0.9759 (0.9525–0.9957) | 0.9714 (0.9402–0.9934) |
| `combined_fast_sp04_bge_surface_oof` | 0.8958 (0.8485–0.9428) | 0.9060 (0.8581–0.9535) | 0.8857 (0.8020–0.9667) | 0.8942 (0.7868–0.9587) | 0.9655 (0.9366–0.9883) | 0.9641 (0.9184–0.9882) |
| `combined_all_cross_model_oof` | 0.9724 (0.9482–0.9939) | 0.9829 (0.9572–1.0000) | 0.9619 (0.9189–1.0000) | 0.9806 (0.9462–1.0000) | 0.9963 (0.9903–1.0000) | 0.9965 (0.9891–1.0000) |

### Regime B — `qwen38_pairs_judged_by_qwen4` (`n_pairs = 219`)

| Arm | Balanced Acc (95% CI) | TPR / Preserve Recall (95% CI) | TNR / Break Recall (95% CI) | Flagged Precision (95% CI) | ROC-AUC (95% CI) | PR-AUC Break (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 0.5777 (0.5500–0.6188) | 1.0000 (1.0000–1.0000) | 0.1553 (0.1000–0.2375) | 1.0000 (1.0000–1.0000) | 0.5777 (0.5500–0.6188) | 0.5526 (0.4490–0.6631) |
| `bge_m3_cosine_oof` | 0.5444 (0.4609–0.6333) | 0.7586 (0.6752–0.8293) | 0.3301 (0.1842–0.4904) | 0.5484 (0.3095–0.7313) | 0.4867 (0.3550–0.6222) | 0.5535 (0.3427–0.7266) |
| `surface_and_lexical_oof` | 0.8685 (0.8177–0.9219) | 0.8534 (0.7931–0.9134) | 0.8835 (0.7881–0.9722) | 0.8426 (0.7236–0.9225) | 0.9222 (0.8671–0.9683) | 0.9204 (0.8548–0.9654) |
| `llm_bidir_entailment_cross_model` | 0.9374 (0.8889–0.9777) | 0.9914 (0.9717–1.0000) | 0.8835 (0.7879–0.9625) | 0.9891 (0.9571–1.0000) | 0.9382 (0.8890–0.9785) | 0.9323 (0.8702–0.9751) |
| `combined_fast_sp04_bge_surface_oof` | 0.8895 (0.8188–0.9533) | 0.9052 (0.8316–0.9652) | 0.8738 (0.7461–0.9872) | 0.8911 (0.7831–0.9615) | 0.9525 (0.9093–0.9872) | 0.9552 (0.9073–0.9852) |
| `combined_all_cross_model_oof` | 0.9768 (0.9533–0.9956) | 0.9828 (0.9434–1.0000) | 0.9709 (0.9394–1.0000) | 0.9804 (0.9250–1.0000) | 0.9918 (0.9778–0.9996) | 0.9928 (0.9776–0.9995) |

## Per-Subtype Break-Detection Recall (4 Subtle Failure Modes)

### Pooled Per-Subtype Break Recall (95% CI)

| Arm | `polarity_or_hedge_flip` | `scope_or_qualifier_shift` | `causal_or_direction_reversal` | `number_or_unit_drift` |
| --- | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 0.0167 (0.0000–0.0560) | 0.0167 (0.0000–0.0556) | 0.0500 (0.0000–0.1111) | 1.0000 (1.0000–1.0000) |
| `bge_m3_cosine_oof` | 0.7500 (0.5213–0.8876) | 0.2029 (0.0672–0.3668) | 0.2500 (0.0998–0.4167) | 0.1024 (0.0000–0.2821) |
| `surface_and_lexical_oof` | 0.9333 (0.8333–1.0000) | 0.8483 (0.5948–1.0000) | 0.8000 (0.5227–1.0000) | 1.0000 (1.0000–1.0000) |
| `llm_bidir_entailment_cross_model` | 0.9833 (0.9417–1.0000) | 0.9155 (0.8636–1.0000) | 0.8500 (0.7097–1.0000) | 0.9643 (0.8846–1.0000) |
| `combined_fast_sp04_bge_surface_oof` | 0.9667 (0.9286–1.0000) | 0.8483 (0.6361–1.0000) | 0.7667 (0.6000–1.0000) | 1.0000 (1.0000–1.0000) |
| `combined_all_cross_model_oof` | 0.9833 (0.9417–1.0000) | 0.9667 (0.8889–1.0000) | 0.9333 (0.8864–1.0000) | 1.0000 (1.0000–1.0000) |

### Regime A (`qwen4_pairs_judged_by_qwen38`) Per-Subtype Break Recall (95% CI)

| Arm | `polarity_or_hedge_flip` | `scope_or_qualifier_shift` | `causal_or_direction_reversal` | `number_or_unit_drift` |
| --- | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 0.0333 (0.0000–0.1120) | 0.0333 (0.0000–0.1111) | 0.0333 (0.0000–0.1074) | 1.0000 (1.0000–1.0000) |
| `bge_m3_cosine_oof` | 0.7333 (0.4000–0.8681) | 0.2333 (0.0000–0.4091) | 0.3333 (0.0665–0.6250) | 0.1333 (0.0000–0.3571) |
| `surface_and_lexical_oof` | 0.9333 (0.7778–1.0000) | 0.8000 (0.4839–1.0000) | 0.8333 (0.4987–1.0000) | 1.0000 (1.0000–1.0000) |
| `llm_bidir_entailment_cross_model` | 1.0000 (1.0000–1.0000) | 0.9000 (0.7778–1.0000) | 0.9667 (0.8929–1.0000) | 1.0000 (1.0000–1.0000) |
| `combined_fast_sp04_bge_surface_oof` | 0.9333 (0.8571–1.0000) | 0.8000 (0.5556–1.0000) | 0.8667 (0.6818–1.0000) | 1.0000 (1.0000–1.0000) |
| `combined_all_cross_model_oof` | 1.0000 (1.0000–1.0000) | 0.9333 (0.7778–1.0000) | 0.9333 (0.8667–1.0000) | 1.0000 (1.0000–1.0000) |

### Regime B (`qwen38_pairs_judged_by_qwen4`) Per-Subtype Break Recall (95% CI)

| Arm | `polarity_or_hedge_flip` | `scope_or_qualifier_shift` | `causal_or_direction_reversal` | `number_or_unit_drift` |
| --- | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 0.0000 (0.0000–0.0000) | 0.0000 (0.0000–0.0000) | 0.0667 (0.0000–0.1333) | 1.0000 (1.0000–1.0000) |
| `bge_m3_cosine_oof` | 0.7667 (0.5333–0.9333) | 0.1724 (0.0000–0.4000) | 0.1667 (0.1000–0.2333) | 0.0714 (0.0000–0.2500) |
| `surface_and_lexical_oof` | 0.9333 (0.8667–1.0000) | 0.8966 (0.7000–1.0000) | 0.7667 (0.5277–1.0000) | 1.0000 (1.0000–1.0000) |
| `llm_bidir_entailment_cross_model` | 0.9667 (0.8833–1.0000) | 0.9310 (0.8648–1.0000) | 0.7333 (0.5000–1.0000) | 0.9286 (0.7692–1.0000) |
| `combined_fast_sp04_bge_surface_oof` | 1.0000 (1.0000–1.0000) | 0.8966 (0.7000–1.0000) | 0.6667 (0.3182–1.0000) | 1.0000 (1.0000–1.0000) |
| `combined_all_cross_model_oof` | 0.9667 (0.8833–1.0000) | 1.0000 (1.0000–1.0000) | 0.9333 (0.8667–1.0000) | 1.0000 (1.0000–1.0000) |

## Calibrated Silent-Filter Summary (`experiments.metrics.meaning`)

### Regime A (`qwen4_pairs_judged_by_qwen38`, `N = 222`)

| Arm | `p95` Threshold | `p95` Precision | `p95` Flagged / N | `p95` TPR | `p95` TNR | `p95` Bal Acc | `p90` Threshold | `p90` Precision | `p90` Flagged / N | `p90` Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 1.000000 | 1.0000 | 18/222 | 1.0000 | 0.1714 | 0.5857 | 1.000000 | 1.0000 | 18/222 | 0.5857 |
| `bge_m3_cosine_oof` | 0.867253 | 1.0000 | 1/222 | 1.0000 | 0.0095 | 0.5048 | 0.867253 | 1.0000 | 1/222 | 0.5048 |
| `surface_and_lexical_oof` | 0.003291 | 1.0000 | 1/222 | 1.0000 | 0.0095 | 0.5048 | 0.003291 | 1.0000 | 1/222 | 0.5048 |
| `llm_bidir_entailment_cross_model` | 0.166667 | 1.0000 | 60/222 | 1.0000 | 0.5714 | 0.7857 | 0.166667 | 1.0000 | 60/222 | 0.7857 |
| `combined_fast_sp04_bge_surface_oof` | 0.000093 | 1.0000 | 1/222 | 1.0000 | 0.0095 | 0.5048 | 0.000093 | 1.0000 | 1/222 | 0.5048 |
| `combined_all_cross_model_oof` | 0.000495 | 1.0000 | 1/222 | 1.0000 | 0.0095 | 0.5048 | 0.000495 | 1.0000 | 1/222 | 0.5048 |

### Regime B (`qwen38_pairs_judged_by_qwen4`, `N = 219`)

| Arm | `p95` Threshold | `p95` Precision | `p95` Flagged / N | `p95` TPR | `p95` TNR | `p95` Bal Acc | `p90` Threshold | `p90` Precision | `p90` Flagged / N | `p90` Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sp04_numbers_only` | 1.000000 | 1.0000 | 16/219 | 1.0000 | 0.1553 | 0.5777 | 1.000000 | 1.0000 | 16/219 | 0.5777 |
| `bge_m3_cosine_oof` | 0.882216 | 1.0000 | 1/219 | 1.0000 | 0.0097 | 0.5049 | 0.882216 | 1.0000 | 1/219 | 0.5049 |
| `surface_and_lexical_oof` | 0.000577 | 1.0000 | 1/219 | 1.0000 | 0.0097 | 0.5049 | 0.000577 | 1.0000 | 1/219 | 0.5049 |
| `llm_bidir_entailment_cross_model` | 0.166667 | 1.0000 | 39/219 | 1.0000 | 0.3786 | 0.6893 | 0.166667 | 1.0000 | 39/219 | 0.6893 |
| `combined_fast_sp04_bge_surface_oof` | 0.000382 | 1.0000 | 1/219 | 1.0000 | 0.0097 | 0.5049 | 0.000382 | 1.0000 | 1/219 | 0.5049 |
| `combined_all_cross_model_oof` | 0.000179 | 1.0000 | 1/219 | 1.0000 | 0.0097 | 0.5049 | 0.000179 | 1.0000 | 1/219 | 0.5049 |

> **Silent-filter calibration note:** Because `experiments.metrics.meaning.calibrate_silent_filter` scans discrete score thresholds on the empirical OOF distribution, continuous logistic scores (`surface_and_lexical_oof`, `combined_fast_sp04_bge_surface_oof`, `combined_all_cross_model_oof`) and raw cosine (`bge_m3_cosine_oof`) hit `n_flagged = 1` at `precision = 1.0` when `p95`/`p90` selects the tightest pure-break tail, whereas the discrete 7-level `llm_bidir_entailment_cross_model` score flags `60/222` (`TNR = 0.5714`, `precision = 1.0`) on Regime A and `39/219` (`TNR = 0.3786`, `precision = 1.0`) on Regime B, and deterministic `sp04_numbers_only` flags `18/222` and `16/219` at `precision = 1.0`.

## Paired Arm Deltas (Pooled, `2,000`-Draw Whole-Doc Bootstrap)

| Paired Comparison (A − B) | Δ Balanced Acc (95% CI) | Δ ROC-AUC (95% CI) | Δ PR-AUC Break (95% CI) |
| --- | ---: | ---: | ---: |
| `combined_fast_sp04_bge_surface_oof_minus_combined_all_cross_model_oof` | -0.0819 (-0.1327 to -0.0331) | -0.0351 (-0.0600 to -0.0141) | -0.0350 (-0.0710 to -0.0147) |
| `combined_all_cross_model_oof_minus_combined_fast_sp04_bge_surface_oof` | +0.0819 (+0.0331 to +0.1327) | +0.0351 (+0.0141 to +0.0600) | +0.0350 (+0.0147 to +0.0710) |
| `llm_bidir_entailment_cross_model_minus_combined_fast_sp04_bge_surface_oof` | +0.0623 (+0.0072 to +0.1172) | -0.0019 (-0.0370 to +0.0314) | -0.0078 (-0.0415 to +0.0290) |
| `combined_all_cross_model_oof_minus_llm_bidir_entailment_cross_model` | +0.0197 (+0.0003 to +0.0433) | +0.0370 (+0.0157 to +0.0641) | +0.0428 (+0.0179 to +0.0779) |
| `combined_fast_sp04_bge_surface_oof_minus_bge_m3_cosine_oof` | +0.3241 (+0.2384 to +0.4161) | +0.4066 (+0.2937 to +0.5240) | +0.3509 (+0.2140 to +0.5251) |
| `combined_fast_sp04_bge_surface_oof_minus_surface_and_lexical_oof` | +0.0428 (+0.0073 to +0.0784) | +0.0608 (+0.0273 to +0.0976) | +0.0585 (+0.0262 to +0.1040) |
| `combined_fast_sp04_bge_surface_oof_minus_sp04_numbers_only` | +0.3110 (+0.2482 to +0.3650) | +0.3773 (+0.3355 to +0.4122) | +0.4017 (+0.3070 to +0.4846) |
| `llm_bidir_entailment_cross_model_minus_bge_m3_cosine_oof` | +0.3864 (+0.3123 to +0.4555) | +0.4047 (+0.3002 to +0.5070) | +0.3431 (+0.2124 to +0.5237) |

## Key Findings & Provisional Interpretation

1. **Raw `BAAI/bge-m3` cosine alone fails on subtle meaning breaks:** Pooled `balanced_accuracy = 0.5685`, `roc_auc = 0.5524` (near chance on `qwen38_pairs_judged_by_qwen4` at `roc_auc = 0.4867`), with especially weak recall on `number_or_unit_drift` (`0.1024`), `scope_or_qualifier_shift` (`0.2029`), and `causal_or_direction_reversal` (`0.2500`).
2. **Fast offline layer (`combined_fast_sp04_bge_surface_oof`) clears `0.89` balanced accuracy:** Combining `SP-04` numeric consistency, `BAAI/bge-m3` cosine, and lexical/surface cues reaches pooled `balanced_accuracy = 0.8927 (0.8448–0.9374)` and `roc_auc = 0.9590 (0.9305–0.9835)` (`+0.3241` bal acc over `bge_m3_cosine_oof`, `+0.3110` over `sp04_numbers_only`, `+0.0428` over `surface_and_lexical_oof`, all CIs strictly positive). Its main remaining soft spot is `causal_or_direction_reversal` on `qwen38` pairs (`0.6667`).
3. **Cross-model blinded local LLM entailment + fast features (`combined_all_cross_model_oof`) reaches `0.9746` balanced accuracy / `0.9941` ROC-AUC:** Adding the zero-self-judging cross-model bidirectional entailment score lifts pooled `balanced_accuracy` by `+0.0819 (+0.0331 to +0.1327)` and `roc_auc` by `+0.0351 (+0.0141 to +0.0600)` over the fast layer, lifting every single subtype recall to `>= 0.9333` across both generator regimes (`0.9833` polarity/hedge, `0.9667` scope/qualifier, `0.9333` causal/direction, `1.0000` number/unit).
4. **Provisional boundary (D-110, D-115):** All pairs and entailment judgments here are LLM-built (`qwen4-35b-a3b-iq4` and `qwen3.8-27b-hq`). Human-authored rewrites and expert `AN-06` judgments remain required before any `G-08` gate pass or product-code wiring.

## Compute Leases & D-089 Unload Outcomes (D-069, D-081, D-089)

| Stage | Lease ID | Claim | Thread Cap | Exit | Outcome |
| --- | --- | --- | ---: | ---: | --- |
| Premise check `verify-freeze` | `4dd1a19d0d` | `cpu:2` | 2 | 0 | `ok = true`, strictly `1` file (`freeze.json`), hashes verified |
| Stage 1 `build-pairs` | `7b3f7226b3` | `cpu:2` | 2 | 0 | `n_eligible = 4510`, `n_sampled = 238`, `24` docs (`119` preserve / `119` break) |
| Stage 2a `generate qwen38_27b` | `30585b2e68` | `llm=qwen3.8-27b-hq` | 2 | 0 | `n_valid = 219/238` (`valid_rate = 0.9202`, `n_failed = 0`, `4m24s`) |
| Stage 2a D-089 unload (`qwen3.8-27b-hq`) | `4400d9c197` | `llm=qwen3.8-27b-hq` | — | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (shared with active lane) |
| Stage 2b `generate qwen4_35b` | `19d0ce65c3` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `n_valid = 222/238` (`valid_rate = 0.9328`, `n_failed = 0`) |
| Stage 3a `verify qwen4_on_qwen38` | `536ea61f03` | `llm=qwen4-35b-a3b-iq4` | 2 | 0 | `n_ok = 219/219` (`ok_rate = 1.0`, `n_failed = 0`) |
| Stage 3a D-089 unload (`qwen4-35b-a3b-iq4`) | `c171e635de` | `llm=qwen4-35b-a3b-iq4` | — | 0 | `OK` (unloaded cleanly) |
| Stage 3b `verify qwen38_on_qwen4` | `8817979399` | `llm=qwen3.8-27b-hq` | 2 | 0 | `n_ok = 222/222` (`ok_rate = 1.0`, `n_failed = 0`, `7m35s`) |
| Stage 3b D-089 unload (`qwen3.8-27b-hq`) | `6fda103d25` | `llm=qwen3.8-27b-hq` | — | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (queued lease naming model) |
| Stage 4 `embed-pairs` attempt 1 | `a5051f7acb` | `gpu.3090:1` | 2 | 1 | Failed: `No module named 'torch'` in `/work/embed-write/.venv` |
| Stage 4 `embed-pairs` attempt 2 | `efa60c4062` | `gpu.3090:1` | 2 | 1 | Refused parity on CUDA `bfloat16` (`max_abs_diff = 0.00228468`, `min_cosine = 0.99976`) |
| Stage 4 `embed-pairs --device cpu` | `eb82ae96df` | `cpu:8` | 8 | 0 | `parity_ok = true` (`max_abs_diff = 3.86e-07`, `min_cosine = 0.999999999995`, `float32`) |
| Stage 5 `evaluate` | `e46f5e0ebb` | `cpu:4` | 4 | 0 | `ok = true`, `n_docs = 24`, all 3 pre-registered verdicts emitted |

## Pinned Artifact SHA-256 Digests

- **Private Step 1 & Step 2 files (`/work/embed-write/output/moves/mv107-r313/`):**
  - `embed_summary.json`: `bb7ee872611d21dcb4751c3d604dc62564ddbd15b5b4e525f4638b727e709fba`
  - `freeze.json`: `6dd34962054a62608fc330bfeec40e14522c9a3755175388207ddd14dd885740`
  - `generate_summary_qwen38_27b.json`: `fdcad959f13860778bcb1657830ad34ac40923a06f9e93338d509acfe7f73a91`
  - `generate_summary_qwen4_35b.json`: `a3aa161703be4967610728d536e5583d528ace5bf66611ac2fcea49c8c6328ee`
  - `generated_qwen38_27b.jsonl`: `5d338851833c5c23d521192983b63ad87cdd7722339edbe439c5683901e47117`
  - `generated_qwen4_35b.jsonl`: `f874f186fa8640ddcd00de3c0b8ecd252895c7af9510d4a84a984232ac34f39b`
  - `pair_embeddings.npz`: `d60ef5feab2616ae81c51ec957be6bcb8d21bd41bd6500365b7738ced1079a6c`
  - `pairs_manifest.json`: `b918d753257c12f4ab33af678d20337633866195b68743cc8e41baabe45abb76`
  - `results.json`: `f40231f2f23eb4a237b4cd2145cf5475dcc85c3d605a4489200d80fbb758f710`
  - `verify_qwen38_on_qwen4.jsonl`: `4798529e164fbb088f9a1e8f2d80d3a51137371cf545fbc2feba7856dc734cd3`
  - `verify_qwen4_on_qwen38.jsonl`: `39eda44ad4673994891c34a2587adca729d586c6e1581b4406b2630ad69e51ec`
  - `verify_summary_qwen38_on_qwen4.json`: `4e9d7ed971a009931df0d165b576f2ed1f5befe3333c36ae27581056fe0dc2af`
  - `verify_summary_qwen4_on_qwen38.json`: `140ae2f28d19f45c4444c61f604606072fe199b1ac155840832088eec5023f1f`
- **Frozen Step 1 tracked files (unmodified):**
  - `experiments/d112_g08_meaning_preservation_discovery.py`: `0da30cf78db59fd292b93e4f9fd9fdec1a05fa3175bc6104e31e64a0fc2f175d`
  - `experiments/preregistration/d112_g08_meaning_preservation_discovery.json`: `e59ecf4e6cb4d559ea818aa1be1f2c0c0aab65b51db8ad914b71d91fc863c80d`
