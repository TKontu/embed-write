# MV-110 · D-112 `G-07.2` Two-Layer Evidence-Prior Support Retrieval Rescue: Step 2 Results

> **Disclaimer (D-023, D-034, D-039, D-069, D-074, D-081, D-089, D-102, D-110, D-112, D-115, I9):** This is a strictly **LLM-built / provisional** D-112 discovery result (Round 219, D-115) executed 100% offline/locally at **`$0.00` USD** cloud spend. It is **NOT** a `G-07` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, keeps locked private `test_half` completely untouched, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. All frozen Step-1 code, preregistration JSON, tests, `docs/todo*.md`, `docs/decisions.md`, and prior `output/moves/` directories remain strictly unmodified.

- **Row & lane:** `MV-110` Step 2 of `docs/todo-09-corpus.md`, lane `R313/A530` (2026-12-17), executing the D-034-approved Step-1 freeze (`PR #1604`, merge `87527bc08bf58d6eaa2cef0ae0131cf914d1f9c4`, strong-model D-034 review `ready` `issuecomment-7798040760`).
- **Basis & population:** `6,037` eval sentences across `24` non-MV-33 discovery documents (`5` verbatim `MV-84` folds, `327` sections) aligned 1:1 between D-023-audited `mv84` and `mv92/vectors.npz`, with `250` `all_eligible` grounded claim+evidence paragraphs (`74` in the exact `MV-94` `B2` slice; `0` position/distance/paragraph-index/section-id features used by any retriever, reranker, or two-layer fusion).
- **Stage-1 candidate pool & `MV-104` parity lock:** `hybrid_bge_bm25_evprior_oof` top-`20` (`TOP_K_RERANK = 20`, shuffled deterministically per query with `SHUFFLE_SEED = 110001`), verified at `max_abs_diff = 0.0` (`<= 1e-12`) against `MV-104` across all 4 parity-locked metrics (`all_eligible` `Recall@5 = 0.6140`, `Recall@15 = 0.7873`; `mv94_b2_74_slice` `Recall@5 = 0.6881`, `Recall@15 = 0.8750`).
- **Uncertainty intervals:** `2,000`-draw whole-document cluster bootstrap 95% CIs across all `24` documents (`BOOT_SEED = 110100` on `all_eligible`, `BOOT_SEED + 1000 = 111100` on `mv94_b2_74_slice`, linear quantiles `[0.025, 0.975]`, `valid_draws = 2,000` on every metric and delta).
- **Local LLM execution & cost:** `qwen4-35b-a3b-iq4` (`max_tokens = 16384`, `smoke_ok = true`, `252` requests, `250/250` items OK, `0` failed, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs, `0` truncated) and `qwen3.8-27b-hq` (`max_tokens = 8192`, `smoke_ok = true`, `252` requests, `250/250` items OK, `0` failed, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs, `0` truncated) at `temperature = 0.0`, **`$0.00` USD** cloud spend.
- **Private artifacts (`gitignored`):** `/work/embed-write/output/moves/mv110-r313/` (`7` files: `freeze.json` + `6` Step-2 artifacts).

## Pre-Registered Verdicts (All 3 Exhaustive Axes, Verbatim)

| Verdict Axis | Verbatim Pre-Registered Verdict | Governing Observed Values | Pre-Registered Rule Triggered |
| --- | --- | --- | --- |
| `g07_2_rescue_bar_verdict` | **`beats_mv104_below_g07_2_bar`** | Max rescue `Recall@5 = 0.6863` `[0.6415, 0.7500]` (`two_layer_evprior_qwen38_oof`, `< 0.80`), with `two_layer_evprior_qwen38_oof` (`+0.0723` `[+0.0125, +0.1482]`) and `two_layer_evprior_2m_oof` (`+0.0697` `[+0.0151, +0.1371]`) achieving strictly positive `delta_recall_at_5.ci_lo > 0.0` vs `mv104_evprior_oof` on `all_eligible` | No rescue arm clears `Recall@5 >= 0.80` AND `ci_lo >= 0.75`; `>= 1` rescue arm has `delta_recall_at_5.ci_lo > 0.0` vs `mv104_evprior_oof` on `all_eligible` |
| `g07_2_two_layer_vs_rerank_only_verdict` | **`rerank_only_matches_or_beats_two_layer`** | `two_layer_evprior_2m_oof - evprior_rerank_2m_qwen`: `Δ Recall@5 = +0.0157` `[-0.0034, +0.0315]` (`ci_lo = -0.0034 <= 0.0`) on `all_eligible` (single-model two-layer deltas are strictly positive: `qwen4` `+0.0253` `[+0.0064, +0.0437]`, `qwen38` `+0.0157` `[+0.0075, +0.0210]`) | Pre-registered 2-model comparison `two_layer_evprior_2m_oof - evprior_rerank_2m_qwen` does not have `delta_recall_at_5.ci_lo > 0.0` on `all_eligible` |
| `g07_2_b2_slice_bar_verdict` | **`b2_slice_below_g07_2_bar`** | Max rescue `Recall@5 = 0.7410` `[0.6218, 0.8356]` (`two_layer_evprior_qwen38_oof`, `< 0.80`) on `mv94_b2_74_slice` | No rescue arm clears `Recall@5 >= 0.80` on `mv94_b2_74_slice` |

## Slice 1: `all_eligible` (`n_queries = 250`, `24` docs, `2,000` bootstrap draws)

### All 7 Arms

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@20` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Fast baseline (Stage-1 OOF L2-logistic) | 0.6140 `[0.5143, 0.6997]` | 0.7160 `[0.6161, 0.8182]` | 0.2797 `[0.2335, 0.3559]` | 0.8197 `[0.7683, 0.8796]` | 0.5124 `[0.4501, 0.5994]` | 0.4891 `[0.4194, 0.5725]` | 0.4368 `[0.3354, 0.5560]` |
| `evprior_rerank_qwen4_35b` | Slow LLM rerank (top-20, `qwen4_35b`) | 0.6373 `[0.5727, 0.7103]` | 0.7400 `[0.6666, 0.8272]` | 0.2847 `[0.2318, 0.3611]` | 0.8197 `[0.7694, 0.8797]` | 0.5333 `[0.4784, 0.6102]` | 0.5144 `[0.4647, 0.5849]` | 0.5544 `[0.4621, 0.6670]` |
| `evprior_rerank_qwen38_27b` | Slow LLM rerank (top-20, `qwen38_27b`) | 0.6707 `[0.6262, 0.7377]` | 0.7720 `[0.7003, 0.8435]` | 0.3207 `[0.2708, 0.3869]` | 0.8197 `[0.7705, 0.8782]` | 0.5549 `[0.5060, 0.6191]` | 0.5422 `[0.4973, 0.6090]` | 0.5592 `[0.4765, 0.6752]` |
| `evprior_rerank_2m_qwen` | Slow LLM rerank (2-model Borda) | 0.6680 `[0.6247, 0.7278]` | 0.7680 `[0.7021, 0.8520]` | 0.3173 `[0.2600, 0.3937]` | 0.8197 `[0.7697, 0.8798]` | 0.5616 `[0.5061, 0.6360]` | 0.5437 `[0.4934, 0.6100]` | 0.5616 `[0.4768, 0.6786]` |
| `two_layer_evprior_qwen4_oof` | Two-layer 5-fold OOF fusion (`qwen4_35b`) | 0.6627 `[0.6095, 0.7247]` | 0.7640 `[0.7006, 0.8404]` | 0.3107 `[0.2568, 0.3858]` | 0.8197 `[0.7658, 0.8776]` | 0.5570 `[0.4999, 0.6341]` | 0.5390 `[0.4876, 0.6080]` | 0.5552 `[0.4648, 0.6681]` |
| `two_layer_evprior_qwen38_oof` | Two-layer 5-fold OOF fusion (`qwen38_27b`) | 0.6863 `[0.6415, 0.7500]` | 0.7880 `[0.7222, 0.8620]` | 0.3380 `[0.2904, 0.4038]` | 0.8197 `[0.7684, 0.8768]` | 0.5768 `[0.5143, 0.6463]` | 0.5616 `[0.5138, 0.6287]` | 0.5544 `[0.4729, 0.6756]` |
| `two_layer_evprior_2m_oof` | Two-layer 5-fold OOF fusion (2-model) | 0.6837 `[0.6306, 0.7490]` | 0.7800 `[0.7113, 0.8634]` | 0.3327 `[0.2839, 0.3866]` | 0.8197 `[0.7694, 0.8820]` | 0.5757 `[0.5225, 0.6454]` | 0.5605 `[0.5125, 0.6241]` | 0.5552 `[0.4717, 0.6745]` |

### Paired Deltas on `all_eligible` (`n_queries = 250`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `evprior_rerank_qwen4_35b_minus_mv104_evprior_oof` | +0.0233 `[-0.0258, +0.0763]` | +0.0240 `[-0.0313, +0.0899]` | +0.0209 `[-0.0486, +0.0829]` | +0.0253 `[-0.0326, +0.0783]` |
| `evprior_rerank_qwen38_27b_minus_mv104_evprior_oof` | +0.0567 `[-0.0012, +0.1315]` | +0.0560 `[-0.0172, +0.1480]` | +0.0425 `[-0.0161, +0.0946]` | +0.0531 `[-0.0068, +0.1122]` |
| `evprior_rerank_2m_qwen_minus_mv104_evprior_oof` | +0.0540 `[+0.0000, +0.1244]` | +0.0520 `[-0.0085, +0.1342]` | +0.0492 `[-0.0125, +0.0984]` | +0.0546 `[-0.0005, +0.1069]` |
| `two_layer_evprior_qwen4_oof_minus_mv104_evprior_oof` | +0.0487 `[+0.0000, +0.1076]` | +0.0480 `[-0.0060, +0.1171]` | +0.0445 `[-0.0226, +0.1045]` | +0.0499 `[-0.0125, +0.1085]` |
| `two_layer_evprior_qwen38_oof_minus_mv104_evprior_oof` | +0.0723 `[+0.0125, +0.1482]` | +0.0720 `[+0.0000, +0.1582]` | +0.0643 `[+0.0050, +0.1146]` | +0.0725 `[+0.0133, +0.1330]` |
| `two_layer_evprior_2m_oof_minus_mv104_evprior_oof` | +0.0697 `[+0.0151, +0.1371]` | +0.0640 `[+0.0063, +0.1354]` | +0.0633 `[+0.0048, +0.1171]` | +0.0715 `[+0.0187, +0.1232]` |
| `two_layer_evprior_qwen4_oof_minus_evprior_rerank_qwen4_35b` | +0.0253 `[+0.0064, +0.0437]` | +0.0240 `[+0.0056, +0.0428]` | +0.0236 `[+0.0133, +0.0329]` | +0.0246 `[+0.0168, +0.0323]` |
| `two_layer_evprior_qwen38_oof_minus_evprior_rerank_qwen38_27b` | +0.0157 `[+0.0075, +0.0210]` | +0.0160 `[+0.0057, +0.0269]` | +0.0218 `[+0.0031, +0.0373]` | +0.0194 `[+0.0065, +0.0296]` |
| `two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen` | +0.0157 `[-0.0034, +0.0315]` | +0.0120 `[-0.0099, +0.0275]` | +0.0141 `[-0.0053, +0.0326]` | +0.0169 `[+0.0018, +0.0272]` |

## Slice 2: `mv94_b2_74_slice` (`n_queries = 74`, `24` docs, `2,000` bootstrap draws)

### All 7 Arms

| Arm | Layer | `Recall@5` (95% CI) | `Hit@5` (95% CI) | `Recall@1` (95% CI) | `Recall@20` (95% CI) | `MRR` (95% CI) | `NDCG@5` (95% CI) | `same_section_hit_share` (RO diag.) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mv104_evprior_oof` | Fast baseline (Stage-1 OOF L2-logistic) | 0.6881 `[0.6051, 0.7690]` | 0.7973 `[0.7042, 0.8824]` | 0.4088 `[0.3113, 0.5051]` | 0.8863 `[0.8099, 0.9490]` | 0.6185 `[0.5224, 0.7204]` | 0.5909 `[0.4996, 0.6817]` | 0.5216 `[0.4268, 0.6308]` |
| `evprior_rerank_qwen4_35b` | Slow LLM rerank (top-20, `qwen4_35b`) | 0.6903 `[0.5776, 0.7883]` | 0.8108 `[0.6892, 0.9054]` | 0.3029 `[0.2033, 0.4055]` | 0.8863 `[0.8098, 0.9536]` | 0.5676 `[0.4724, 0.6625]` | 0.5507 `[0.4535, 0.6384]` | 0.6000 `[0.5037, 0.7097]` |
| `evprior_rerank_qwen38_27b` | Slow LLM rerank (top-20, `qwen38_27b`) | 0.7309 `[0.6179, 0.8276]` | 0.8378 `[0.7101, 0.9286]` | 0.3806 `[0.2750, 0.4782]` | 0.8863 `[0.8109, 0.9502]` | 0.6170 `[0.5183, 0.7062]` | 0.6055 `[0.5026, 0.6948]` | 0.6216 `[0.5143, 0.7390]` |
| `evprior_rerank_2m_qwen` | Slow LLM rerank (2-model Borda) | 0.7309 `[0.6402, 0.8105]` | 0.8514 `[0.7500, 0.9265]` | 0.3727 `[0.2679, 0.4754]` | 0.8863 `[0.8119, 0.9482]` | 0.6223 `[0.5218, 0.7144]` | 0.6044 `[0.5035, 0.6958]` | 0.6189 `[0.5162, 0.7313]` |
| `two_layer_evprior_qwen4_oof` | Two-layer 5-fold OOF fusion (`qwen4_35b`) | 0.7173 `[0.6169, 0.8076]` | 0.8378 `[0.7176, 0.9286]` | 0.3435 `[0.2361, 0.4488]` | 0.8863 `[0.8114, 0.9492]` | 0.6039 `[0.4914, 0.6985]` | 0.5866 `[0.4852, 0.6737]` | 0.6000 `[0.4968, 0.7164]` |
| `two_layer_evprior_qwen38_oof` | Two-layer 5-fold OOF fusion (`qwen38_27b`) | 0.7410 `[0.6218, 0.8356]` | 0.8514 `[0.7342, 0.9419]` | 0.4178 `[0.3135, 0.5063]` | 0.8863 `[0.8118, 0.9483]` | 0.6601 `[0.5564, 0.7512]` | 0.6348 `[0.5165, 0.7267]` | 0.6135 `[0.5105, 0.7265]` |
| `two_layer_evprior_2m_oof` | Two-layer 5-fold OOF fusion (2-model) | 0.7320 `[0.6300, 0.8277]` | 0.8378 `[0.7381, 0.9243]` | 0.3874 `[0.2847, 0.4789]` | 0.8863 `[0.8135, 0.9470]` | 0.6411 `[0.5477, 0.7282]` | 0.6178 `[0.5180, 0.7004]` | 0.6027 `[0.5040, 0.7200]` |

### Paired Deltas on `mv94_b2_74_slice` (`n_queries = 74`)

| Paired Comparison | `Δ Recall@5` (95% CI) | `Δ Hit@5` (95% CI) | `Δ MRR` (95% CI) | `Δ NDCG@5` (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| `evprior_rerank_qwen4_35b_minus_mv104_evprior_oof` | +0.0023 `[-0.0770, +0.0680]` | +0.0135 `[-0.0617, +0.0870]` | -0.0508 `[-0.1803, +0.0715]` | -0.0402 `[-0.1498, +0.0617]` |
| `evprior_rerank_qwen38_27b_minus_mv104_evprior_oof` | +0.0428 `[-0.0269, +0.1077]` | +0.0405 `[-0.0380, +0.1127]` | -0.0015 `[-0.1170, +0.1030]` | +0.0145 `[-0.0906, +0.1039]` |
| `evprior_rerank_2m_qwen_minus_mv104_evprior_oof` | +0.0428 `[-0.0180, +0.0931]` | +0.0541 `[+0.0000, +0.1067]` | +0.0038 `[-0.1002, +0.1093]` | +0.0135 `[-0.0816, +0.0972]` |
| `two_layer_evprior_qwen4_oof_minus_mv104_evprior_oof` | +0.0293 `[-0.0376, +0.0867]` | +0.0405 `[-0.0286, +0.1071]` | -0.0146 `[-0.1348, +0.1049]` | -0.0043 `[-0.1105, +0.0849]` |
| `two_layer_evprior_qwen38_oof_minus_mv104_evprior_oof` | +0.0529 `[-0.0215, +0.1159]` | +0.0541 `[-0.0154, +0.1184]` | +0.0416 `[-0.0562, +0.1289]` | +0.0439 `[-0.0524, +0.1235]` |
| `two_layer_evprior_2m_oof_minus_mv104_evprior_oof` | +0.0439 `[-0.0235, +0.1047]` | +0.0405 `[-0.0159, +0.0938]` | +0.0226 `[-0.0808, +0.1217]` | +0.0268 `[-0.0609, +0.1064]` |
| `two_layer_evprior_qwen4_oof_minus_evprior_rerank_qwen4_35b` | +0.0270 `[+0.0000, +0.0676]` | +0.0270 `[+0.0000, +0.0658]` | +0.0363 `[+0.0046, +0.0745]` | +0.0359 `[+0.0123, +0.0610]` |
| `two_layer_evprior_qwen38_oof_minus_evprior_rerank_qwen38_27b` | +0.0101 `[+0.0000, +0.0250]` | +0.0135 `[+0.0000, +0.0455]` | +0.0431 `[+0.0037, +0.1030]` | +0.0294 `[+0.0021, +0.0711]` |
| `two_layer_evprior_2m_oof_minus_evprior_rerank_2m_qwen` | +0.0011 `[-0.0396, +0.0422]` | -0.0135 `[-0.0617, +0.0328]` | +0.0187 `[-0.0182, +0.0530]` | +0.0134 `[-0.0161, +0.0377]` |

## Diagnostic Summary

- **Significant gain over `MV-104`, but still below the proposed `0.80` `Recall@5` bar:** Lifting Stage-1 from `hybrid_bge_bm25_rrf` top-15 (`Recall@15 = 0.5963`) to `hybrid_bge_bm25_evprior_oof` top-20 lifts the Stage-1 candidate ceiling to `Recall@20 = 0.8197` on `all_eligible` (`0.8863` on `mv94_b2_74_slice`). Two-layer fusion (`two_layer_evprior_qwen38_oof`) reaches `Recall@5 = 0.6863` `[0.6415, 0.7500]` (`+0.0723` `[+0.0125, +0.1482]` over `mv104_evprior_oof`, `Hit@5 = 0.7880`, capturing `83.7%` of the Stage-1 `Recall@20` ceiling) and `0.7410` `[0.6218, 0.8356]` on `mv94_b2_74_slice` (`Hit@5 = 0.8514`), beating `MV-104` reliably on `all_eligible` but remaining below the proposed `0.80` `Recall@5` bar on both slices.
- **Two-layer fusion helps each individual model, while 2-model Borda already narrows the gap:** Combining Stage-1 `hybrid_bge_bm25_evprior_oof` scores with LLM rerank features via 5-fold doc-held-out L2-logistic significantly improves each single model over its rerank-only counterpart on `all_eligible` (`qwen4`: `+0.0253` `[+0.0064, +0.0437]`; `qwen38`: `+0.0157` `[+0.0075, +0.0210]`). For the pre-registered 2-model comparison (`two_layer_evprior_2m_oof - evprior_rerank_2m_qwen`), the gain is `+0.0157` `[-0.0034, +0.0315]` (95% CI crosses `0.0`), yielding `rerank_only_matches_or_beats_two_layer`.
- **Position-blindness diagnostic (`same_section_hit_share`):** Across all 7 arms on `all_eligible`, `same_section_hit_share` spans `0.4368` (`mv104_evprior_oof`) to `0.5616` (`evprior_rerank_2m_qwen`), confirming `43.8%`–`56.3%` of top-5 hits originate from *other* sections with zero position or section-id features.

## Parity, Convergence & Verifier Execution Checks

| Check | Observed Value | Status |
| --- | --- | --- |
| Premise SHA-256 (`d112_g07_evprior_rerank_rescue.py`, prereg JSON, `freeze.json`) | Exact 3/3 match against pinned Step-1 digests | Pass |
| `verify-freeze` (pre-Step-2) | `ok = true`, `17` upstream raw-byte hashes, `1` file (`freeze.json`) | Pass |
| `MV-104` parity lock (`atol = 1e-12`) | `ok = true`, `max_abs_diff = 0.0` across all `4` checks (`all_eligible` `Recall@5 = 0.6140`, `Recall@15 = 0.7873`; `mv94_b2_74_slice` `Recall@5 = 0.6881`, `Recall@15 = 0.8750`) | Pass |
| Query & slice parity (`mv104-r313/candidates_manifest.json`) | `n_all_eligible = 250`, `n_mv94_b2_slice = 74` | Pass |
| `two_layer_evprior_qwen4_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 5.436e-13` | Pass |
| `two_layer_evprior_qwen38_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 8.105e-14` | Pass |
| `two_layer_evprior_2m_oof` 5-fold L2-logistic convergence (`gtol = 1e-12`) | `converged = true` on `5/5` folds, max `grad_norm = 1.207e-13` | Pass |
| Arm 1 `qwen4_35b` (`qwen4-35b-a3b-iq4`, `max_tokens = 16384`) | `smoke_ok = true`, `requests_sent = 252`, `items_ok = 250`, `items_failed = 0`, `http_errors = 0`, `schema_fallbacks = 0`, `parse_repairs = 0`, `truncated_max_tokens = 0` | Pass |
| Arm 2 `qwen38_27b` (`qwen3.8-27b-hq`, `max_tokens = 8192`) | `smoke_ok = true`, `requests_sent = 252`, `items_ok = 250`, `items_failed = 0`, `http_errors = 0`, `schema_fallbacks = 0`, `parse_repairs = 0`, `truncated_max_tokens = 0` | Pass |
| Bootstrap validity | `valid_draws = 2,000 / 2,000` across `24` docs on every metric and delta across both slices | Pass |

## Compute Leases & D-089 Unload Outcomes (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Premise `verify-freeze` | `69ec2c80ca` | `cpu:2` | 2 | `< 5 s` | 0 | `ok = true`, `freeze.json` + `17` upstream hashes verified |
| `build-candidates` | `6a3e6401c5` | `cpu:2` | 2 | `22 s` | 0 | `ok = true`, `250` `all_eligible` (`74` B2 slice), `mv104_parity_max_abs_diff = 0.0` |
| Arm 1 `verify --model-arm qwen4_35b` | `7c3767df07` | `llm=qwen4-35b-a3b-iq4` | 2 | `7m 54s` | 0 | `smoke_ok = true`, `250/250` OK, `0` failed, `0` HTTP/schema/parse/truncation errors, `$0.00` USD |
| Arm 1 D-089 conditional unload | `b7cca61c12` | `llm=qwen4-35b-a3b-iq4` | — | `< 5 s` | 0 | `OK` (unloaded from llama-swap; sole lease) |
| Arm 2 `verify --model-arm qwen38_27b` | `40ce5490be` | `llm=qwen3.8-27b-hq` | 2 | `24m 13s` | 0 | `smoke_ok = true`, `250/250` OK, `0` failed, `0` HTTP/schema/parse/truncation errors, `$0.00` USD |
| Arm 2 D-089 conditional unload | `17a9571ecb` | `llm=qwen3.8-27b-hq` | — | `< 5 s` | 0 | `left loaded: 2 leases name qwen3.8-27b-hq` (shared with active/queued lease; D-089 conditional guard preserved) |
| `evaluate` | `a7c16b9734` | `cpu:2` | 2 | `1m 10s` | 0 | `ok = true`, all `3` pre-registered verdicts emitted |

## Pinned Step-2 Artifact Hashes (`sha256`)

- **Private output folder (`/work/embed-write/output/moves/mv110-r313/`):**
  - `freeze.json`: `f10a0bdd1cd6d858790f918b0bce67b33e71dc4ab6bd1385b388efba659c0502`
  - `candidates_manifest.json`: `974b6484fb787aa3eb3f861c6404cb669e8a46261af34765001096acd8cf396f`
  - `rerank_qwen4_35b.jsonl`: `e8ae0cac314849ceeed2a1b8201d151b1c98e4728279c5d87225ab6afca576ea`
  - `verify_summary_qwen4_35b.json`: `de4a7586102c82d222027ea46e433965b9666138ae67f68624bd6a550605a91b`
  - `rerank_qwen38_27b.jsonl`: `cf13726a1721d5472a9f01cdf51df504d20c2336435518ae41e8973ec2449631`
  - `verify_summary_qwen38_27b.json`: `fe4481a1834114994f71e9dda56a02cb35842bd7cbd5aa33b2b283aa824631c9`
  - `results.json`: `03b2e8ca51313f360f1e4776f388aed39fa99ffc626f0b066cc862b15f1ab203`
- **Frozen Step-1 code & preregistration (unmodified):**
  - `experiments/d112_g07_evprior_rerank_rescue.py`: `3b6cc7afc34dafa38eff919355a35e531d77f91d4f1b28b71ae5f9ddd6a21288`
  - `experiments/preregistration/d112_g07_evprior_rerank_rescue.json`: `60f7efcdfbed2ac4229b95e5506f6fa6ab5852ef14e4d87b6700e0d050a51d44`
