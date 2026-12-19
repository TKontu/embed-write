# MV-120 · D-112 `G-06` Register-Fit Cross-Family Generalization (`gemma-26b` + `granite-4.1-30b`) & Full-Corpus `6,037`-Sentence Unperturbed False-Flag Audit: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-108, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result, run 100% offline on local hardware at **`$0.00` USD** cloud spend. It is **NOT** a `G-06` pass and is **NOT** MV-46's final operator-edited scheme. It carries **zero expert or operator judgment**: every rewrite, validity check and score below was produced by a local model or a script. The detector is **unwired by design** in product code until `G-06` passes, the locked private `test_half` is untouched, and the result **decides nothing for MV-33, MV-43, MV-44, or MV-46**. The frozen Step-1 module, its tests, the preregistration record, the Step-1 discovery document, `freeze.json`, `docs/todo*.md`, `docs/decisions.md` and every earlier `output/moves/` directory are unmodified.

- **Row & lane:** `MV-120` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A561` (2026-12-17 and 2026-12-18), executing the Step-1 freeze merged by `PR #1633` (merge `9a87e288a22d6a1fda68e691a3b61f5ef1ee93a1`). Frozen runbook: `docs/discovery/d112-g06-cross-family-and-corpus-ff-audit-r313.md`.
- **Basis & population:** `459` `n_both_valid` source sentences of `MV-106` / `MV-109`, each paired with a default-style rewrite from two model families the detector never saw (`gemma_26b`: `457` valid pairs; `granite_30b`: `445` valid pairs; `444` sentences have a valid rewrite from all four generators), plus all `6,037` unperturbed natural sentences of the `24` non-MV-33 discovery documents, in the `5` verbatim `MV-84` document folds. Metric reference: the source sentence is the negative and its rewrite the positive; every flag on an unperturbed natural sentence is counted as a false flag **by construction** (nobody judged whether a natural sentence reads as default-style). Built by: LLM rewrites and scripts only.
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs over the `24` documents (`BOOT_SEED = 120100`, linear quantiles `[0.025, 0.975]`); `n_boot = 2,000` on every metric and paired delta in `results.json`.
- **Executors:** the lane was started on the agy CLI and finished on Claude Code after operator ruling D-120. The agy executor ran Stage 1 (`verify-freeze`) and Stage 2 (both `generate` arms and their D-089 unloads) on 2026-12-17; the Claude Code executor verified that state read-only, then ran Stage 3 (`embed-rewrites`), Stage 4 (`fit`) and Stage 5 (`evaluate`) and wrote this document on 2026-12-18. Nothing from Stage 2 was regenerated.
- **Private artifacts (gitignored):** `/work/embed-write/output/moves/mv120-r313/` (`10` files: `freeze.json` + `9` Step-2 artifacts; SHA-256 manifest at the end).

## What the run shows

1. **The pairwise signal transfers across model families.** A detector trained only on Qwen rewrites separates Gemma and Granite rewrites from their source sentences at pooled `roc_auc = 0.8530` `[0.8179, 0.8851]` (`gemma_26b`: `0.8506`; `granite_30b`: `0.8554`), with `|r_topic| = 0.0878`.
2. **Training on a second family adds nothing measurable.** Leave-one-family-out training changes pooled `roc_auc` by `+0.0002` `[-0.0110, +0.0114]`.
3. **As a corpus flagger the detector is far outside the pre-registered volume budget.** On the `6,037` unperturbed sentences the Qwen-only detector flags `2,944` (`48.8%`) at `p >= 0.50`, i.e. `122.67` false flags per document against a bar of `5.0`; the leave-one-family-out detectors flag more (`150.31` per document). With the threshold calibrated out-of-fold to `5` false flags per document, recall on the unseen-family rewrites is `0.2683` `[0.2014, 0.3451]` (Qwen-only) and `0.2128` `[0.1563, 0.2673]` (leave-one-family-out), against a bar of `0.50`.
4. **Net:** the content-controlled signal is real on matched pairs and holds for two unseen families, but it does not yield a usable flag list on natural text at the pre-registered budgets. This is a provisional discovery reading, not a gate outcome.

## Pre-Registered Verdicts (All 4 Axes, Verbatim)

| Verdict axis | Verbatim pre-registered verdict | Governing observed values | Rule |
| --- | --- | --- | --- |
| `g06_cross_family_transfer_verdict` | **`qwen_transfers_cross_family`** | `modernbert_qwen_only` on `pooled_unseen_gemma_granite`: `roc_auc = 0.8530`, `ci_lo = 0.8179`, `\|r_topic\| = 0.0878`; `gemma_26b` `roc_auc = 0.8506`; `granite_30b` `roc_auc = 0.8554` | `roc_auc >= 0.75`, `ci_lo >= 0.70`, `\|r_topic\| <= 0.25`, and both families individually `roc_auc >= 0.70` |
| `g06_lofo_multifamily_gain_verdict` | **`lofo_matches_or_trails_qwen_only`** | `modernbert_lofo_multifamily - modernbert_qwen_only` on `pooled_unseen_gemma_granite`: `delta_roc_auc = +0.0002`, `ci_lo = -0.0110`, `ci_hi = +0.0114` | `lofo_beats_qwen_only` needs `delta_roc_auc.ci_lo > 0.0`; otherwise this verdict |
| `g06_unperturbed_ff_volume_verdict` | **`corpus_ff_volume_too_high`** | Best cross-family-verified ModernBERT arm by pooled `roc_auc`: `modernbert_lofo_multifamily` (`0.8532` vs `0.8530`): `unperturbed_ff_per_doc_at_p050 = 150.3125`, `recall_at_5ff_per_doc = 0.2128`, `unperturbed_ff_per_doc_at_p080 = 142.8542`, `recall_at_p080 = 0.9512`. `modernbert_qwen_only` fails the same conditions (`122.6667`, `0.2683`, `114.2917`), so the verdict does not hinge on which arm is picked | `actionable_corpus_ff_volume` needs `ff_per_doc_at_p050 <= 5.0` or `recall_at_5ff_per_doc >= 0.50`; `high_conf_actionable_ff_volume` needs `ff_per_doc_at_p080 <= 5.0` and `recall_at_p080 >= 0.40`; otherwise this verdict |
| `g06_topic_confound_cross_family_verdict` | **`content_controlled_cross_family`** | Best unseen-family arm by pooled `roc_auc`: `modernbert_lofo_multifamily`: `roc_auc = 0.8532`, `ci_lo = 0.8192`, `\|r_topic\| = 0.0697` | `roc_auc >= 0.65`, `ci_lo >= 0.60`, `\|r_topic\| <= 0.25` |

## Rewrite Generation Telemetry (Stage 2, agy executor, 2026-12-17)

Both arms reuse the exact `MV-106` rewrite prompt at `temperature = 0.0`, `max_tokens = 2048`, with the `SP-04` content-preservation validators and the fail-closed `valid_rate >= 0.80` floor. Figures are read from `rewrite_summary_{arm}.json` and the `rewrites_{arm}.jsonl` journals.

| Arm | Family | Claim | Model id sent (`$GQ_MODEL`) and card it ran on | Lease | Schema-valid | Content-valid (`n_valid`) | `valid_rate` | Failed | Truncated | Identical | Length out of range | Number mismatch |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma_26b` | `google_gemma` | `llm=gemma-26b` | `gemma-26b` on `c0.gemma-26b` | `f303ba490c` | `459/459` | `457/459` | 0.9956 | 0 | 0 | 0 | 0 | 2 |
| `granite_30b` | `ibm_granite` | `llm=granite-4.1-30b` | `granite-4.1-30b` on `c2.granite-4.1-30b` | `eca904833e` | `459/459` | `445/459` | 0.9695 | 0 | 0 | 0 | 0 | 14 |

| Arm | Requests sent | HTTP errors | Schema fallbacks | Parse repairs | Skipped on resume | Attempts | `finish_reason` | Request latency s (mean / median / p95 / max) | Length ratio mean (min–max) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `gemma_26b` | 461 (`2` smoke + `459`) | 0 | 0 | 0 | 0 | `1` attempt: 459 | `stop`: 459 | 0.313 / 0.296 / 0.474 / 0.698 | 0.969 (0.536–1.750) |
| `granite_30b` | 461 (`2` smoke + `459`) | 0 | 0 | 0 | 0 | `1` attempt: 459 | `stop`: 459 | 1.244 / 1.196 / 1.934 / 2.684 | 1.011 (0.595–1.923) |

Every invalid rewrite (`2` for `gemma_26b`, `14` for `granite_30b`) was rejected for a numeric mismatch with its source; none failed the schema, the length band or the non-identity check. The smoke batch passed on both arms (`smoke_ok = true`). Latency is the per-request figure journaled by the client and excludes model load.

## Embedding Parity and Upstream Parity Lock

| Check | Observed | Frozen bound | Status |
| --- | --- | --- | --- |
| `BAAI/bge-m3` float32 parity vs pinned `mv92-r313/vectors.npz` (`embed_summary.json`) | `max_abs_diff = 7.750e-07`, `min_cosine = 0.999999999975` on the `32`-sentence deterministic subset; device `cpu`, `dim = 1024`, `457` + `445` rewrites encoded | `max_abs_diff <= 1e-3` and `min_cosine >= 0.9999` | Pass |
| `MV-106` parity lock (`results.json`) | `n_checked = 40`, `max_abs_diff = 0.0` | `<= 1e-12` | Pass |
| `MV-109` parity lock (`results.json`) | `n_checked = 10`, `max_abs_diff = 0.0` | `<= 1e-12` | Pass |
| Fold and leakage checks (`fit_summary.json`) | `zero_doc_leakage_verified = true`, `mv84_fold_doc_match_verified = true`, `170` encoder keys loaded and `20` head keys ignored on `20/20` fold fits | all true; `170` / `20` | Pass |

## Cross-Family Metrics on the Unseen Families

Each cell is the point figure with its 95% CI. `modernbert_lofo_multifamily` and `bge_doc_centred_lofo` are trained on both Qwen generators plus the *other* unseen family (target `gemma_26b`: regime `lofo_train_qwen_granite`; target `granite_30b`: regime `lofo_train_qwen_gemma`), so the target family is unseen in every row. `pooled_unseen_gemma_granite` is the unweighted mean of the two per-family figures, taken per bootstrap draw; it is not a metric over the merged sample. `|r_topic|` is `abs_pearson_r_with_topic_cosine`.

### `gemma_26b` (`n_valid_pairs = 457`)

| Arm | `roc_auc` | `pr_auc` | `within_pair_accuracy` | `mean_score_gap` | `\|r_topic\|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | 0.6276 `[0.6032, 0.6531]` | 0.6100 `[0.5862, 0.6407]` | 0.7604 `[0.7112, 0.8079]` | 0.1452 `[0.1021, 0.1914]` | 0.0675 `[0.0047, 0.1575]` |
| `bge_doc_centred_lofo` | 0.6340 `[0.6104, 0.6608]` | 0.6216 `[0.5983, 0.6525]` | 0.7910 `[0.7500, 0.8315]` | 0.1869 `[0.1425, 0.2326]` | 0.0149 `[0.0015, 0.1092]` |
| `modernbert_qwen_only` | 0.8506 `[0.8137, 0.8841]` | 0.8301 `[0.7874, 0.8728]` | 0.9059 `[0.8602, 0.9475]` | 0.5131 `[0.4253, 0.5959]` | 0.0889 `[0.0050, 0.1869]` |
| `modernbert_lofo_multifamily` | 0.8443 `[0.8080, 0.8804]` | 0.8228 `[0.7808, 0.8667]` | 0.9037 `[0.8599, 0.9422]` | 0.4233 `[0.3467, 0.5020]` | 0.0524 `[0.0031, 0.1616]` |

### `granite_30b` (`n_valid_pairs = 445`)

| Arm | `roc_auc` | `pr_auc` | `within_pair_accuracy` | `mean_score_gap` | `\|r_topic\|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | 0.6496 `[0.6218, 0.6809]` | 0.6375 `[0.6067, 0.6769]` | 0.7730 `[0.7396, 0.8096]` | 0.2009 `[0.1517, 0.2489]` | 0.0805 `[0.0055, 0.1755]` |
| `bge_doc_centred_lofo` | 0.6611 `[0.6283, 0.6971]` | 0.6510 `[0.6174, 0.6903]` | 0.8056 `[0.7619, 0.8516]` | 0.2332 `[0.1807, 0.2848]` | 0.0190 `[0.0012, 0.1211]` |
| `modernbert_qwen_only` | 0.8554 `[0.8205, 0.8875]` | 0.8361 `[0.7963, 0.8744]` | 0.9146 `[0.8797, 0.9477]` | 0.5329 `[0.4468, 0.6166]` | 0.0866 `[0.0056, 0.1858]` |
| `modernbert_lofo_multifamily` | 0.8620 `[0.8275, 0.8934]` | 0.8338 `[0.7897, 0.8783]` | 0.9258 `[0.9038, 0.9466]` | 0.4476 `[0.3528, 0.5423]` | 0.0870 `[0.0061, 0.1883]` |

### `pooled_unseen_gemma_granite` (macro-average of the two families)

| Arm | `roc_auc` | `pr_auc` | `within_pair_accuracy` | `mean_score_gap` | `\|r_topic\|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | 0.6386 `[0.6137, 0.6657]` | 0.6238 `[0.5976, 0.6568]` | 0.7667 `[0.7330, 0.8007]` | 0.1730 `[0.1277, 0.2180]` | 0.0740 `[0.0076, 0.1658]` |
| `bge_doc_centred_lofo` | 0.6475 `[0.6210, 0.6765]` | 0.6363 `[0.6091, 0.6698]` | 0.7983 `[0.7645, 0.8326]` | 0.2101 `[0.1657, 0.2543]` | 0.0170 `[0.0053, 0.1079]` |
| `modernbert_qwen_only` | 0.8530 `[0.8179, 0.8851]` | 0.8331 `[0.7914, 0.8728]` | 0.9103 `[0.8725, 0.9441]` | 0.5230 `[0.4376, 0.6046]` | 0.0878 `[0.0060, 0.1851]` |
| `modernbert_lofo_multifamily` | 0.8532 `[0.8192, 0.8854]` | 0.8283 `[0.7879, 0.8701]` | 0.9148 `[0.8854, 0.9422]` | 0.4355 `[0.3512, 0.5189]` | 0.0697 `[0.0131, 0.1638]` |

Arms: `bge_doc_centred_qwen_only` = Baseline: doc-centred `BAAI/bge-m3` logistic regression, trained on Qwen pairs; `bge_doc_centred_lofo` = Baseline: same, trained on Qwen + the other unseen family; `modernbert_qwen_only` = `ModernBERT-large`, trained on Qwen pairs only; `modernbert_lofo_multifamily` = `ModernBERT-large`, trained on Qwen + the other unseen family.

### Paired Deltas on `pooled_unseen_gemma_granite`

| Paired comparison | `delta_roc_auc` | `delta_pr_auc` | `delta_within_pair_accuracy` |
| --- | ---: | ---: | ---: |
| `modernbert_lofo_multifamily_minus_modernbert_qwen_only` | +0.0002 `[-0.0110, +0.0114]` | -0.0048 `[-0.0243, +0.0144]` | +0.0045 `[-0.0161, +0.0240]` |
| `modernbert_qwen_only_minus_bge_doc_centred_qwen_only` | +0.2144 `[+0.1892, +0.2395]` | +0.2093 `[+0.1781, +0.2379]` | +0.1435 `[+0.1123, +0.1771]` |
| `modernbert_lofo_multifamily_minus_bge_doc_centred_lofo` | +0.2056 `[+0.1824, +0.2296]` | +0.1920 `[+0.1625, +0.2193]` | +0.1165 `[+0.0925, +0.1404]` |
| `bge_doc_centred_lofo_minus_bge_doc_centred_qwen_only` | +0.0089 `[+0.0021, +0.0169]` | +0.0125 `[+0.0040, +0.0215]` | +0.0316 `[+0.0125, +0.0513]` |

The pre-registered delta is the first row (`modernbert_lofo_multifamily - modernbert_qwen_only`).

### Reverse Direction: `lofo_train_gemma_granite` Scored on Held-Out Qwen (`n = 459` pairs per generator)

| Target | Arm | `roc_auc` | `pr_auc` | `within_pair_accuracy` | `mean_score_gap` | `\|r_topic\|` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4_35b` | `bge_doc_centred_lofo_gemma_granite` | 0.6131 `[0.5872, 0.6399]` | 0.5932 `[0.5711, 0.6231]` | 0.7505 `[0.7037, 0.7955]` | 0.1496 `[0.1036, 0.1962]` | 0.0550 `[0.0032, 0.1545]` |
| `qwen4_35b` | `modernbert_lofo_gemma_granite` | 0.7950 `[0.7582, 0.8337]` | 0.7741 `[0.7297, 0.8237]` | 0.8758 `[0.8249, 0.9196]` | 0.4422 `[0.3744, 0.5139]` | 0.0841 `[0.0041, 0.2042]` |
| `qwen38_27b` | `bge_doc_centred_lofo_gemma_granite` | 0.6455 `[0.6142, 0.6773]` | 0.6291 `[0.5975, 0.6671]` | 0.7985 `[0.7447, 0.8508]` | 0.2021 `[0.1536, 0.2497]` | 0.0550 `[0.0032, 0.1545]` |
| `qwen38_27b` | `modernbert_lofo_gemma_granite` | 0.8510 `[0.8125, 0.8860]` | 0.8339 `[0.7833, 0.8813]` | 0.9020 `[0.8589, 0.9409]` | 0.5402 `[0.4570, 0.6165]` | 0.0841 `[0.0041, 0.2042]` |
| `pooled_qwen` | `bge_doc_centred_lofo_gemma_granite` | 0.6293 `[0.6013, 0.6572]` | 0.6111 `[0.5852, 0.6445]` | 0.7745 `[0.7277, 0.8204]` | 0.1758 `[0.1301, 0.2196]` | 0.0550 `[0.0032, 0.1545]` |
| `pooled_qwen` | `modernbert_lofo_gemma_granite` | 0.8230 `[0.7879, 0.8587]` | 0.8040 `[0.7571, 0.8510]` | 0.8889 `[0.8429, 0.9294]` | 0.4912 `[0.4220, 0.5616]` | 0.0841 `[0.0041, 0.2042]` |

For reference, audited `MV-109` reported `0.8049` pooled `roc_auc` for one Qwen generator scored by a detector trained on the other (`MV-109` parity re-derived here at `max_abs_diff = 0.0`). That figure comes from a different training set (one generator) and is not a paired comparison with the rows above.

## Full-Corpus Unperturbed False-Flag Audit (`6,037` Natural Sentences, `24` Documents)

Each natural sentence is scored only by the fold model that never saw its document. "False flags per document" is the flag count divided by `24`. Recall is the share of valid unseen-family rewrites at or above the same threshold, with its 95% CI.

### Fixed Thresholds

**Target `gemma_26b`**

| Arm | Threshold | Flagged natural sentences | Flag rate | False flags per document | Recall on rewrites |
| --- | --- | ---: | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | `p >= 0.50` | `2,320/6,037` | 0.3843 | 96.6667 | 0.5492 `[0.4902, 0.6076]` |
| `bge_doc_centred_qwen_only` | `p >= 0.70` | `2,125/6,037` | 0.3520 | 88.5417 | 0.5186 `[0.4574, 0.5773]` |
| `bge_doc_centred_qwen_only` | `p >= 0.80` | `1,996/6,037` | 0.3306 | 83.1667 | 0.5011 `[0.4427, 0.5598]` |
| `bge_doc_centred_qwen_only` | `p >= 0.90` | `1,843/6,037` | 0.3053 | 76.7917 | 0.4836 `[0.4223, 0.5451]` |
| `bge_doc_centred_lofo` | `p >= 0.50` | `2,385/6,037` | 0.3951 | 99.3750 | 0.6018 `[0.5436, 0.6591]` |
| `bge_doc_centred_lofo` | `p >= 0.70` | `2,200/6,037` | 0.3644 | 91.6667 | 0.5777 `[0.5210, 0.6324]` |
| `bge_doc_centred_lofo` | `p >= 0.80` | `2,105/6,037` | 0.3487 | 87.7083 | 0.5624 `[0.5021, 0.6234]` |
| `bge_doc_centred_lofo` | `p >= 0.90` | `1,943/6,037` | 0.3218 | 80.9583 | 0.5274 `[0.4693, 0.5899]` |
| `modernbert_qwen_only` | `p >= 0.50` | `2,944/6,037` | 0.4877 | 122.6667 | 0.9059 `[0.8643, 0.9400]` |
| `modernbert_qwen_only` | `p >= 0.70` | `2,830/6,037` | 0.4688 | 117.9167 | 0.8950 `[0.8556, 0.9286]` |
| `modernbert_qwen_only` | `p >= 0.80` | `2,743/6,037` | 0.4544 | 114.2917 | 0.8884 `[0.8512, 0.9198]` |
| `modernbert_qwen_only` | `p >= 0.90` | `2,574/6,037` | 0.4264 | 107.2500 | 0.8796 `[0.8369, 0.9146]` |
| `modernbert_lofo_multifamily` | `p >= 0.50` | `3,577/6,037` | 0.5925 | 149.0417 | 0.9540 `[0.9284, 0.9763]` |
| `modernbert_lofo_multifamily` | `p >= 0.70` | `3,463/6,037` | 0.5736 | 144.2917 | 0.9497 `[0.9239, 0.9716]` |
| `modernbert_lofo_multifamily` | `p >= 0.80` | `3,384/6,037` | 0.5605 | 141.0000 | 0.9497 `[0.9239, 0.9716]` |
| `modernbert_lofo_multifamily` | `p >= 0.90` | `3,246/6,037` | 0.5377 | 135.2500 | 0.9453 `[0.9193, 0.9680]` |

**Target `granite_30b`**

| Arm | Threshold | Flagged natural sentences | Flag rate | False flags per document | Recall on rewrites |
| --- | --- | ---: | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | `p >= 0.50` | `2,320/6,037` | 0.3843 | 96.6667 | 0.6202 `[0.5563, 0.6828]` |
| `bge_doc_centred_qwen_only` | `p >= 0.70` | `2,125/6,037` | 0.3520 | 88.5417 | 0.5955 `[0.5312, 0.6572]` |
| `bge_doc_centred_qwen_only` | `p >= 0.80` | `1,996/6,037` | 0.3306 | 83.1667 | 0.5685 `[0.5043, 0.6305]` |
| `bge_doc_centred_qwen_only` | `p >= 0.90` | `1,843/6,037` | 0.3053 | 76.7917 | 0.5438 `[0.4802, 0.6057]` |
| `bge_doc_centred_lofo` | `p >= 0.50` | `2,422/6,037` | 0.4012 | 100.9167 | 0.6674 `[0.6045, 0.7255]` |
| `bge_doc_centred_lofo` | `p >= 0.70` | `2,221/6,037` | 0.3679 | 92.5417 | 0.6472 `[0.5826, 0.7062]` |
| `bge_doc_centred_lofo` | `p >= 0.80` | `2,105/6,037` | 0.3487 | 87.7083 | 0.6180 `[0.5550, 0.6786]` |
| `bge_doc_centred_lofo` | `p >= 0.90` | `1,931/6,037` | 0.3199 | 80.4583 | 0.5865 `[0.5195, 0.6490]` |
| `modernbert_qwen_only` | `p >= 0.50` | `2,944/6,037` | 0.4877 | 122.6667 | 0.9371 `[0.9154, 0.9579]` |
| `modernbert_qwen_only` | `p >= 0.70` | `2,830/6,037` | 0.4688 | 117.9167 | 0.9236 `[0.8954, 0.9506]` |
| `modernbert_qwen_only` | `p >= 0.80` | `2,743/6,037` | 0.4544 | 114.2917 | 0.9169 `[0.8891, 0.9428]` |
| `modernbert_qwen_only` | `p >= 0.90` | `2,574/6,037` | 0.4264 | 107.2500 | 0.8966 `[0.8658, 0.9257]` |
| `modernbert_lofo_multifamily` | `p >= 0.50` | `3,638/6,037` | 0.6026 | 151.5833 | 0.9596 `[0.9374, 0.9779]` |
| `modernbert_lofo_multifamily` | `p >= 0.70` | `3,533/6,037` | 0.5852 | 147.2083 | 0.9528 `[0.9305, 0.9710]` |
| `modernbert_lofo_multifamily` | `p >= 0.80` | `3,473/6,037` | 0.5753 | 144.7083 | 0.9528 `[0.9305, 0.9710]` |
| `modernbert_lofo_multifamily` | `p >= 0.90` | `3,357/6,037` | 0.5561 | 139.8750 | 0.9506 `[0.9297, 0.9686]` |

**`pooled_unseen_gemma_granite`** (mean of the two targets; the `*_qwen_only` arms use one detector for both targets, so their false-flag columns are identical across targets)

| Arm | Threshold | False flags per document | Recall on rewrites |
| --- | --- | ---: | ---: |
| `bge_doc_centred_qwen_only` | `p >= 0.50` | 96.6667 | 0.5847 `[0.5253, 0.6426]` |
| `bge_doc_centred_qwen_only` | `p >= 0.70` | 88.5417 | 0.5571 `[0.4967, 0.6150]` |
| `bge_doc_centred_qwen_only` | `p >= 0.80` | 83.1667 | 0.5348 `[0.4755, 0.5918]` |
| `bge_doc_centred_qwen_only` | `p >= 0.90` | 76.7917 | 0.5137 `[0.4526, 0.5738]` |
| `bge_doc_centred_lofo` | `p >= 0.50` | 100.1458 | 0.6346 `[0.5759, 0.6883]` |
| `bge_doc_centred_lofo` | `p >= 0.70` | 92.1042 | 0.6124 `[0.5568, 0.6660]` |
| `bge_doc_centred_lofo` | `p >= 0.80` | 87.7083 | 0.5902 `[0.5342, 0.6454]` |
| `bge_doc_centred_lofo` | `p >= 0.90` | 80.7083 | 0.5569 `[0.4991, 0.6149]` |
| `modernbert_qwen_only` | `p >= 0.50` | 122.6667 | 0.9215 `[0.8950, 0.9462]` |
| `modernbert_qwen_only` | `p >= 0.70` | 117.9167 | 0.9093 `[0.8807, 0.9358]` |
| `modernbert_qwen_only` | `p >= 0.80` | 114.2917 | 0.9026 `[0.8754, 0.9284]` |
| `modernbert_qwen_only` | `p >= 0.90` | 107.2500 | 0.8881 `[0.8580, 0.9167]` |
| `modernbert_lofo_multifamily` | `p >= 0.50` | 150.3125 | 0.9568 `[0.9354, 0.9745]` |
| `modernbert_lofo_multifamily` | `p >= 0.70` | 145.7500 | 0.9512 `[0.9295, 0.9687]` |
| `modernbert_lofo_multifamily` | `p >= 0.80` | 142.8542 | 0.9512 `[0.9295, 0.9687]` |
| `modernbert_lofo_multifamily` | `p >= 0.90` | 137.5625 | 0.9479 `[0.9263, 0.9665]` |

### Out-of-Fold-Calibrated Budgets (`1`, `3`, `5` False Flags per Document)

For each fold `k` the threshold `tau_k` is set on the natural sentences of the other folds so that they carry at most the budget, then applied to fold `k`. "Achieved" is the resulting held-out false-flag rate per document; it can differ from the budget.

| Arm | Budget (FF/doc) | `gemma_26b` achieved | `gemma_26b` `recall_at_kff_per_doc` | `granite_30b` achieved | `granite_30b` `recall_at_kff_per_doc` | Pooled achieved | Pooled `recall_at_kff_per_doc` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | `1` | 0.9583 | 0.0153 `[0.0043, 0.0289]` | 0.9583 | 0.0180 `[0.0047, 0.0320]` | 0.9583 | 0.0166 `[0.0055, 0.0295]` |
| `bge_doc_centred_qwen_only` | `3` | 3.0000 | 0.0350 `[0.0175, 0.0541]` | 3.0000 | 0.0404 `[0.0189, 0.0652]` | 3.0000 | 0.0377 `[0.0200, 0.0583]` |
| `bge_doc_centred_qwen_only` | `5` | 5.0833 | 0.0547 `[0.0352, 0.0756]` | 5.0833 | 0.0607 `[0.0357, 0.0885]` | 5.0833 | 0.0577 `[0.0378, 0.0793]` |
| `bge_doc_centred_lofo` | `1` | 0.9583 | 0.0219 `[0.0086, 0.0371]` | 1.0000 | 0.0157 `[0.0046, 0.0277]` | 0.9792 | 0.0188 `[0.0080, 0.0310]` |
| `bge_doc_centred_lofo` | `3` | 2.9583 | 0.0416 `[0.0241, 0.0614]` | 2.8750 | 0.0427 `[0.0246, 0.0615]` | 2.9167 | 0.0421 `[0.0278, 0.0572]` |
| `bge_doc_centred_lofo` | `5` | 5.0417 | 0.0678 `[0.0469, 0.0897]` | 5.1250 | 0.0764 `[0.0515, 0.1054]` | 5.0833 | 0.0721 `[0.0535, 0.0921]` |
| `modernbert_qwen_only` | `1` | 1.5000 | 0.0919 `[0.0556, 0.1371]` | 1.5000 | 0.1213 `[0.0732, 0.1803]` | 1.5000 | 0.1066 `[0.0668, 0.1562]` |
| `modernbert_qwen_only` | `3` | 3.5417 | 0.2188 `[0.1523, 0.2921]` | 3.5417 | 0.2135 `[0.1490, 0.2860]` | 3.5417 | 0.2162 `[0.1555, 0.2858]` |
| `modernbert_qwen_only` | `5` | 5.2917 | 0.2691 `[0.1979, 0.3496]` | 5.2917 | 0.2674 `[0.1964, 0.3458]` | 5.2917 | 0.2683 `[0.2014, 0.3451]` |
| `modernbert_lofo_multifamily` | `1` | 1.5417 | 0.1028 `[0.0528, 0.1553]` | 1.1667 | 0.0697 `[0.0390, 0.1028]` | 1.3542 | 0.0863 `[0.0494, 0.1240]` |
| `modernbert_lofo_multifamily` | `3` | 3.3750 | 0.1532 `[0.0964, 0.2118]` | 3.8333 | 0.1461 `[0.0996, 0.1941]` | 3.6042 | 0.1496 `[0.1029, 0.1968]` |
| `modernbert_lofo_multifamily` | `5` | 5.3333 | 0.2210 `[0.1475, 0.2910]` | 5.7083 | 0.2045 `[0.1497, 0.2611]` | 5.5208 | 0.2128 `[0.1563, 0.2673]` |

Distance of the calibrated thresholds from `1.0` (`1 - tau_k`, range over the `5` folds):

| Arm | Target | Budget `1` | Budget `3` | Budget `5` |
| --- | --- | ---: | ---: | ---: |
| `bge_doc_centred_qwen_only` | `gemma_26b` | 1.28e-11 to 2.06e-11 | 8.55e-10 to 2.80e-09 | 6.70e-09 to 1.50e-08 |
| `bge_doc_centred_qwen_only` | `granite_30b` | 1.28e-11 to 2.06e-11 | 8.55e-10 to 2.80e-09 | 6.70e-09 to 1.50e-08 |
| `bge_doc_centred_lofo` | `gemma_26b` | 4.42e-12 to 5.43e-12 | 2.04e-10 to 5.68e-10 | 1.41e-09 to 5.77e-09 |
| `bge_doc_centred_lofo` | `granite_30b` | 2.10e-12 to 1.42e-11 | 2.14e-10 to 3.33e-10 | 1.22e-09 to 3.34e-09 |
| `modernbert_qwen_only` | `gemma_26b` | 4.64e-05 to 5.91e-05 | 6.78e-05 to 8.32e-05 | 8.29e-05 to 1.04e-04 |
| `modernbert_qwen_only` | `granite_30b` | 4.64e-05 to 5.91e-05 | 6.78e-05 to 8.32e-05 | 8.29e-05 to 1.04e-04 |
| `modernbert_lofo_multifamily` | `gemma_26b` | 1.84e-05 to 2.38e-05 | 2.44e-05 to 3.19e-05 | 3.07e-05 to 3.77e-05 |
| `modernbert_lofo_multifamily` | `granite_30b` | 1.75e-05 to 2.09e-05 | 2.27e-05 to 2.74e-05 | 2.68e-05 to 3.05e-05 |

### Per-Document Distribution of Flags (Descriptive)

This table is **not** part of `results.json`, is not pre-registered and feeds no verdict. It was derived read-only from the frozen `cross_family_oof_predictions.npz` (natural-sentence probabilities grouped by document) to show how the totals above spread over documents. It covers the four `ModernBERT-large` training regimes; the BGE baseline scores of natural sentences are not stored. Regime to arm: `qwen_only` = `modernbert_qwen_only`; `lofo_train_qwen_granite` / `lofo_train_qwen_gemma` = `modernbert_lofo_multifamily` for target `gemma_26b` / `granite_30b`; `lofo_train_gemma_granite` = `modernbert_lofo_gemma_granite`.

| Regime | Threshold | Flags | Mean per doc | Min | Q1 | Median | Q3 | Max | Docs with 0 flags | Docs with <= 5 flags | Largest doc share of all flags | Per-doc flag-rate range |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_only` | `p >= 0.50` | 2,944 | 122.6667 | 1 | 10.0 | 30.5 | 140.2 | 658 | 0 | 2 | 0.224 | 0.021–0.710 |
| `qwen_only` | `p >= 0.70` | 2,830 | 117.9167 | 1 | 9.8 | 29.5 | 130.2 | 640 | 0 | 2 | 0.226 | 0.021–0.690 |
| `qwen_only` | `p >= 0.80` | 2,743 | 114.2917 | 0 | 9.0 | 28.5 | 127.0 | 622 | 1 | 2 | 0.227 | 0.000–0.670 |
| `qwen_only` | `p >= 0.90` | 2,574 | 107.2500 | 0 | 8.0 | 26.5 | 120.2 | 590 | 1 | 3 | 0.229 | 0.000–0.636 |
| `lofo_train_qwen_gemma` | `p >= 0.50` | 3,638 | 151.5833 | 0 | 18.2 | 39.5 | 193.0 | 756 | 1 | 1 | 0.208 | 0.000–0.955 |
| `lofo_train_qwen_gemma` | `p >= 0.70` | 3,533 | 147.2083 | 0 | 16.0 | 36.5 | 184.2 | 746 | 1 | 1 | 0.211 | 0.000–0.909 |
| `lofo_train_qwen_gemma` | `p >= 0.80` | 3,473 | 144.7083 | 0 | 16.0 | 35.5 | 181.2 | 737 | 1 | 1 | 0.212 | 0.000–0.818 |
| `lofo_train_qwen_gemma` | `p >= 0.90` | 3,357 | 139.8750 | 0 | 14.8 | 33.5 | 174.8 | 723 | 1 | 1 | 0.215 | 0.000–0.818 |
| `lofo_train_qwen_granite` | `p >= 0.50` | 3,577 | 149.0417 | 3 | 17.5 | 40.5 | 186.8 | 766 | 0 | 1 | 0.214 | 0.062–0.825 |
| `lofo_train_qwen_granite` | `p >= 0.70` | 3,463 | 144.2917 | 0 | 17.5 | 38.0 | 174.8 | 752 | 1 | 1 | 0.217 | 0.000–0.818 |
| `lofo_train_qwen_granite` | `p >= 0.80` | 3,384 | 141.0000 | 0 | 16.2 | 37.5 | 168.2 | 743 | 1 | 1 | 0.220 | 0.000–0.818 |
| `lofo_train_qwen_granite` | `p >= 0.90` | 3,246 | 135.2500 | 0 | 15.8 | 35.0 | 154.5 | 720 | 1 | 1 | 0.222 | 0.000–0.818 |
| `lofo_train_gemma_granite` | `p >= 0.50` | 2,675 | 111.4583 | 0 | 8.5 | 28.0 | 121.2 | 651 | 1 | 2 | 0.243 | 0.000–0.702 |
| `lofo_train_gemma_granite` | `p >= 0.70` | 2,519 | 104.9583 | 0 | 8.5 | 26.5 | 113.2 | 619 | 1 | 4 | 0.246 | 0.000–0.667 |
| `lofo_train_gemma_granite` | `p >= 0.80` | 2,435 | 101.4583 | 0 | 7.8 | 25.5 | 105.8 | 599 | 1 | 4 | 0.246 | 0.000–0.649 |
| `lofo_train_gemma_granite` | `p >= 0.90` | 2,314 | 96.4167 | 0 | 7.5 | 25.0 | 101.8 | 574 | 1 | 4 | 0.248 | 0.000–0.622 |

Documents hold between `18` and `928` natural sentences (median `120`, mean `251.5`), so the per-document mean is pulled up by the longest documents; the per-doc flag-rate range shows that the share of flagged sentences also varies widely between documents.

Two further descriptive readings of the same artifact (also outside the pre-registration):

- **Source sentences vs the rest of the corpus at `p >= 0.50`.** The `459` paired source sentences are themselves unperturbed natural sentences.

| Regime | Source sentences flagged (`n = 459`) | Other natural sentences flagged |
| --- | ---: | ---: |
| `qwen_only` | `178/459` (0.3878) | `2,766/5,578` (0.4959) |
| `lofo_train_qwen_gemma` | `234/459` (0.5098) | `3,404/5,578` (0.6103) |
| `lofo_train_qwen_granite` | `243/459` (0.5294) | `3,334/5,578` (0.5977) |
| `lofo_train_gemma_granite` | `147/459` (0.3203) | `2,527/5,578` (0.4530) |

- **Score distribution on natural sentences.** Most scores sit near `0` or near `1`.

| Regime | Mean | P5 | P25 | Median | P75 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen_only` | 0.4850 | 0.0001 | 0.0004 | 0.3834 | 0.9979 | 0.9998 |
| `lofo_train_qwen_gemma` | 0.6005 | 0.0000 | 0.0015 | 0.9866 | 0.9998 | 1.0000 |
| `lofo_train_qwen_granite` | 0.5913 | 0.0000 | 0.0013 | 0.9762 | 0.9997 | 1.0000 |
| `lofo_train_gemma_granite` | 0.4400 | 0.0000 | 0.0002 | 0.0986 | 0.9963 | 0.9998 |

## Notes on Reading These Figures

- **Ranking within a pair is much easier than an absolute threshold.** `modernbert_qwen_only` scores the rewrite above its own source in `91.0%` of unseen-family pairs, yet about four in ten source sentences and about half of all other natural sentences sit above `p = 0.50` (table above). The detector orders a sentence and its rewrite well; it does not place natural sentences below a common cut-off.
- **The low-volume operating points sit inside the saturated top of the score range.** Final-epoch mean training loss is at most `0.0013` on every fold, most natural-sentence scores are near `0` or near `1`, and the thresholds calibrated for `1`–`5` false flags per document lie within about `1e-4` of `1.0` for `ModernBERT-large` and within about `2e-8` for the BGE baseline. Recall at those budgets therefore depends on the ordering among near-certain scores. The achieved held-out volume also overshoots the smallest budget for `ModernBERT-large` (`1.17`–`1.54` false flags per document at budget `1`).
- **"False flag" is a definition, not a judgment.** Every flag on a natural sentence counts as false. The run cannot say how many flagged natural sentences a reader would also call default-style.
- **Scope of "cross-family".** Both unseen families received the same `MV-106` rewrite prompt at temperature `0.0` as the Qwen generators. The transfer shown is across model families under one instruction; other prompts, sampling settings and human edits are untested.
- **Leave-one-family-out raises volume without raising discrimination.** The two regimes trained on three generators flag `59`–`60%` of natural sentences at `p >= 0.50` against `49%` for `qwen_only`, at equal pooled `roc_auc`.

## `fit` Telemetry (`fit_summary.json`)

`4` regimes x `5` folds of fold-matched `MV-84`-init `ModernBERT-large` (`epochs = 6`, `batch_size = 16`, `max_length = 256`, `bfloat16` autocast, `FIT_SEED = 120001`), one RTX 3090 (`CUDA_VISIBLE_DEVICES=0`), total `fit` wall `2584.8 s` (`43m 05s`), peak GPU memory `8.9 / 24 GB` as reported by `gq`. Each fold fit scores its held-out pairs for all four generators and its held-out natural sentences.

| Regime | Fold | Seed | Train / val docs | Train examples | Val pairs | Val natural sentences | Epoch mean training loss (E1 / E2 / E3 / E4 / E5 / E6) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `qwen_only` | 0 | 120001 | 19 / 5 | 1444 | 98 | 1,252 | 0.6807 / 0.4239 / 0.1214 / 0.0194 / 0.0006 / 0.0003 | 92.3 |
| `qwen_only` | 1 | 120002 | 19 / 5 | 1448 | 97 | 1,596 | 0.6924 / 0.4103 / 0.1248 / 0.0222 / 0.0014 / 0.0005 | 85.7 |
| `qwen_only` | 2 | 120003 | 19 / 5 | 1444 | 98 | 917 | 0.6920 / 0.4259 / 0.1355 / 0.0343 / 0.0049 / 0.0003 | 79.1 |
| `qwen_only` | 3 | 120004 | 20 / 4 | 1520 | 79 | 1,252 | 0.6868 / 0.4568 / 0.1960 / 0.0403 / 0.0035 / 0.0013 | 142.1 |
| `qwen_only` | 4 | 120005 | 19 / 5 | 1488 | 87 | 1,020 | 0.6941 / 0.4168 / 0.1004 / 0.0299 / 0.0005 / 0.0003 | 148.0 |
| `lofo_train_qwen_gemma` | 0 | 120011 | 19 / 5 | 2162 | 98 | 1,252 | 0.6351 / 0.2182 / 0.0503 / 0.0059 / 0.0002 / 0.0001 | 174.7 |
| `lofo_train_qwen_gemma` | 1 | 120012 | 19 / 5 | 2168 | 97 | 1,596 | 0.6347 / 0.2352 / 0.0365 / 0.0080 / 0.0016 / 0.0002 | 144.8 |
| `lofo_train_qwen_gemma` | 2 | 120013 | 19 / 5 | 2162 | 98 | 917 | 0.6481 / 0.2449 / 0.0380 / 0.0018 / 0.0002 / 0.0001 | 135.5 |
| `lofo_train_qwen_gemma` | 3 | 120014 | 20 / 4 | 2278 | 79 | 1,252 | 0.6231 / 0.2292 / 0.0441 / 0.0098 / 0.0002 / 0.0001 | 167.4 |
| `lofo_train_qwen_gemma` | 4 | 120015 | 19 / 5 | 2230 | 87 | 1,020 | 0.6462 / 0.2827 / 0.0360 / 0.0020 / 0.0025 / 0.0001 | 236.0 |
| `lofo_train_qwen_granite` | 0 | 120021 | 19 / 5 | 2142 | 98 | 1,252 | 0.6323 / 0.2645 / 0.0522 / 0.0100 / 0.0002 / 0.0002 | 152.4 |
| `lofo_train_qwen_granite` | 1 | 120022 | 19 / 5 | 2152 | 97 | 1,596 | 0.6232 / 0.2155 / 0.0319 / 0.0102 / 0.0002 / 0.0001 | 126.8 |
| `lofo_train_qwen_granite` | 2 | 120023 | 19 / 5 | 2140 | 98 | 917 | 0.6412 / 0.2329 / 0.0430 / 0.0030 / 0.0002 / 0.0001 | 124.4 |
| `lofo_train_qwen_granite` | 3 | 120024 | 20 / 4 | 2262 | 79 | 1,252 | 0.6298 / 0.2281 / 0.0532 / 0.0047 / 0.0001 / 0.0001 | 127.7 |
| `lofo_train_qwen_granite` | 4 | 120025 | 19 / 5 | 2208 | 87 | 1,020 | 0.6568 / 0.2874 / 0.0382 / 0.0056 / 0.0002 / 0.0001 | 117.3 |
| `lofo_train_gemma_granite` | 0 | 120031 | 19 / 5 | 1416 | 98 | 1,252 | 0.6805 / 0.3665 / 0.0976 / 0.0191 / 0.0005 / 0.0003 | 77.2 |
| `lofo_train_gemma_granite` | 1 | 120032 | 19 / 5 | 1424 | 97 | 1,596 | 0.6758 / 0.3636 / 0.1009 / 0.0162 / 0.0047 / 0.0005 | 124.8 |
| `lofo_train_gemma_granite` | 2 | 120033 | 19 / 5 | 1414 | 98 | 917 | 0.6621 / 0.3420 / 0.0652 / 0.0166 / 0.0012 / 0.0003 | 128.1 |
| `lofo_train_gemma_granite` | 3 | 120034 | 20 / 4 | 1500 | 79 | 1,252 | 0.6560 / 0.3059 / 0.0905 / 0.0125 / 0.0008 / 0.0005 | 111.0 |
| `lofo_train_gemma_granite` | 4 | 120035 | 19 / 5 | 1462 | 87 | 1,020 | 0.6877 / 0.4070 / 0.1233 / 0.0180 / 0.0004 / 0.0002 | 86.6 |

Fold `k` of every regime starts from `fold-k/shared-s84001.safetensors` (`170` encoder keys loaded, `20` `heads.*` keys ignored).

## Execution Record, Compute Leases and D-089 Unloads (D-069, D-081, D-089, D-102, D-120)

| Step | Executor | Requested (UTC) | Lease | Claim | Thread cap | Queued | Held | Exit | Outcome |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Stage 1 `verify-freeze` | agy | 2026-12-17 15:48 | `27a182ff3e` | `cpu:2` | 2 | 0.1 s | 9.1 s | 0 | `ok = true`, `files = ["freeze.json"]` (as reported in the agy log) |
| Stage 2a `generate` `gemma_26b` | agy | 2026-12-17 15:49 | `f303ba490c` | `llm=gemma-26b` (granted `c0.gemma-26b`) | 2 | 0.2 s | 8m 20s | 0 | `457/459` valid |
| D-089 unload `gemma_26b` | agy | 2026-12-17 15:57 | `f4803168d3` | `llm=gemma-26b` (granted `c0.gemma-26b`) | — | 0.1 s | 0.3 s | 0 | See unload table |
| Stage 2b `generate` `granite_30b` | agy | 2026-12-17 15:49 | `eca904833e` | `llm=granite-4.1-30b` (granted `c2.granite-4.1-30b`) | 2 | 8m 30s | 10m 09s | 0 | `445/459` valid; estimate revised once (`90m` to `20m`) while queued |
| D-089 unload `granite_30b` | agy | 2026-12-17 16:08 | `aaae097a2e` | `llm=granite-4.1-30b` (granted `c2.granite-4.1-30b`) | — | 0.1 s | 1.0 s | 0 | See unload table |
| Stage 3 `embed-rewrites` | Claude Code | 2026-12-18 22:17 | `d66d09afe4` | `cpu:8` | 8 | 12m 01s | 4m 30s | 0 | `parity_ok = true`, `max_abs_diff = 7.750e-07` |
| Stage 4 `fit`, runbook spelling | Claude Code | 2026-12-18 22:34 | none | `-c "gpu.3090:1 cpu:4"` | 4 | — | — | 1 | `gq` refused the request (`bad claim syntax`) before any lease or process; nothing ran |
| Stage 4 `fit` | Claude Code | 2026-12-18 22:36 | `009c587f62` | `gpu.3090:1` + `cpu:4` | 4 | 13m 35s | 43m 16s | 0 | `459` pairs, `6,037` natural sentences, `20/20` fold fits |
| Stage 5 `evaluate` | Claude Code | 2026-12-18 23:32 | `3552b06176` | `cpu:4` | 4 | 3m 15s | 1m 58s | 0 | Parity `0.0` on both locks; four verdicts written |

Thread caps are the `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` / `MKL_NUM_THREADS` values of the frozen commands; for the agy stages they are taken from the runbook, since the agy log does not echo its command lines. Lease times come from `gq show`.

**Stage 2 placement.** Both `generate` requests were submitted within five seconds of each other. `gemma_26b` was granted at once on card `c0`; `granite_30b` waited `8m 30s` in the queue and was granted on card `c2` `14 s` after the `gemma_26b` lease ended, so the two arms ran one after the other rather than side by side.

**Resume check before Stage 3 (read-only, 2026-12-18 22:17 UTC).** The agy log stops at its quota error while `granite_30b` was still reported as running. The Claude Code executor confirmed completion as the frozen module defines it: lease `eca904833e` ended `exit 0`; `rewrite_summary_granite_30b.json` exists (written last by `generate`, and only after the journal is complete) with `n_total = 459`, `n_ok = 459`, `n_valid = 445`, `queried_this_run = 459`, `http_errors = 0` and the frozen `freeze_sha256`; `rewrites_granite_30b.jsonl` holds `459` parseable rows for `459` distinct items, all `status = ok`, all from lease `eca904833e` and model `granite-4.1-30b`, ending in a newline. No process of the earlier executor was alive and no `gq` lease of the lane remained. Neither arm was regenerated.

**Stage 4 lease request: deviation from the runbook text.** The frozen runbook writes the Stage 4 lease as `gq run -c "gpu.3090:1 cpu:4"`. `gq` takes one claim per `-c` flag and refused that string. The stage was then requested as `gq run -c gpu.3090:1 -c cpu:4 -e 120m`: the same two claims, the same estimate and note, and the frozen command after `--` byte for byte (same environment, thread cap `4`, interpreter, module and arguments). No frozen file was changed. The frozen runbooks of `MV-109` and `MV-118` carry the same quoted form, and their Step-2 fits were leased as two claims (`a6129fc0d6`, `a36e9ee78f`). The packet asks for a blocked result when a frozen step fails; the executor judged that a refused lease request is not a failure of the frozen `fit` step, and records the choice here so the reviewer can overrule it.

| Arm | Unload lease | Run by | Exit | Recorded outcome | State observed at resume |
| --- | --- | --- | ---: | --- | --- |
| `gemma_26b` | `f4803168d3` | agy, 2026-12-17 15:57:41 | 0 | The line the command printed was not preserved in the agy log. | At 2026-12-18 22:17 UTC `c0.gemma-26b` was loaded and named by a granted lease of another project, so it was left alone; at 22:57 UTC no llama-swap model was loaded. |
| `granite_30b` | `aaae097a2e` | agy, 2026-12-17 16:08:05 | 0 | The line the command printed was not preserved: the agy session ended on its quota error in the same second. | At 2026-12-18 22:17 UTC `granite-4.1-30b` was not among the loaded llama-swap models and no lease named it, so the unload was not run again. |

Stages 3 to 5 load no llama-swap model, so no further unload applies. Cloud spend: **`$0.00` USD**; no request left the machine.

Head-bound verification (`verify-freeze --allow-step2-outputs`, the module's unit tests, `analysis.signal_gates`, the privacy / secret / corpus 6-gram scan of this file, and the full gate) is run at the final PR head and recorded in the PR description and the lane result, not here.

## SHA-256 Manifest of the Private Artifacts

`/work/embed-write/output/moves/mv120-r313/` after Step 2 (`10` files):

| File | Written by | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `freeze.json` | Step 1 | 19,146 | `982954291e0704552f97a8ada2ff8da2d866775d0b483672ee129829a88ac05f` |
| `rewrites_gemma_26b.jsonl` | Stage 2a | 244,593 | `8c45d3c162933e8bce85bfda3ba2912af8414a52a62c64d18c73e1db9a313269` |
| `rewrite_summary_gemma_26b.json` | Stage 2a | 692 | `4288bd47339a76454c578183118c7e50ec05918ba7d29154aca0b4a8eb779a0c` |
| `rewrites_granite_30b.jsonl` | Stage 2b | 252,507 | `c9037e42b08fd7033f85bf3cb573d048d8e32194ed2eea72996320947e623c03` |
| `rewrite_summary_granite_30b.json` | Stage 2b | 700 | `367f2358e9d36568d5ee2784b978c81e1a2be2d8b9df3167e352f8658826b2c2` |
| `cross_family_embeddings.npz` | Stage 3 | 3,784,670 | `f4b654653b6ba2bfc8d16aef2c24f3f6174bbc358ae5c41ae9ba6081936784a8` |
| `embed_summary.json` | Stage 3 | 556 | `4223e705c6badc10396ef75ebba7be1b3220c9e55861616b91e28a3f065a9541` |
| `cross_family_oof_predictions.npz` | Stage 4 | 1,972,616 | `e13bb950c2f7ca55928ab74a4cc7b31138637dd787e25f78ffd5d14f8329468b` |
| `fit_summary.json` | Stage 4 | 12,936 | `53a84e6acaea36a567795001cc183b5b3dbdd01b8baef1ea6f35d41746d40057` |
| `results.json` | Stage 5 | 52,043 | `7caafdf5e899dde1c55925623b407da229859fe769e28ab4676efb8847f879b4` |

Frozen Step-1 code and preregistration record (unmodified):

- `experiments/d112_g06_cross_family_and_corpus_ff_audit.py`: `c3598adb3d878c905909413294c1ca9c6bd7506d6d511998f4cfddf58e7fe884`
- `experiments/preregistration/d112_g06_cross_family_and_corpus_ff_audit.json`: `6f828a39d2e7a892baae676c24540e47a7ca39abaa183dfa8f3ea2dd2972379d` (equals `record_sha256` in `results.json`)
- `freeze_sha256` recorded in every Step-2 summary and in `results.json`: `982954291e0704552f97a8ada2ff8da2d866775d0b483672ee129829a88ac05f`
