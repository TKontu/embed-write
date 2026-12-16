# MV-92 · D-112 `G-03` (`G-03.2`–`G-03.5`) Late-Chunking, Per-Level Whitening & `MV-84` OOF Representation Embedding Discovery: Step 2 Results

> **Disclaimer (D-110, D-112, D-115, D-034, D-039, D-023, I9):** This is a strictly **LLM-built / provisional** Stage-1 embedding discovery benchmark exercising `G-03.2`–`G-03.5` across all `24` non-MV-33 discovery documents (`6,037` zero-overlap eval sentences / `327` unique sections / `5` verbatim document folds, zero document leakage; `4,102` agreed-role sentences on Tasks 1–2; `246` eligible multi-paragraph sections / `1,241` paragraphs / `4,962` sentences on Task 3) using **100% locally cached offline models (invariant I9, `$0.00` USD cloud spend)**. It is **NOT** a `G-03` pass, is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**.

- **Row & lane:** MV-92 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A481` (2026-12-16), follow-up to D-034-approved MV-92 Step 1 (`PR #1554`, merge `12e3fbe19e9cc98d8acb740dd322b23b306b17a1`).
- **Frozen inputs & code integrity:** Zero Step 1 code, test, preregistration, or freeze files were modified. `experiments/d112_g03_embedding_discovery.py` (`cff03ba56a16c294f22628543410f29cbd3c3a1c774c6bf0c39990b8039dd1ab`), `experiments/preregistration/d112_g03_embedding_discovery.json` (`d3516c8df3ba85cbc008a8130446f724a35fc6f19c43abe56078fbc3b26378e6`), and `/work/embed-write/output/moves/mv92-r313/freeze.json` (`538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5`) remained byte-identical before and after Step 2.
- **Bootstrap & reproducibility:** All confidence intervals are `2,000`-draw whole-document cluster bootstrap 95% CIs across `24` documents (linear quantiles `[0.025, 0.975]`, `valid_draws = 2000` for every metric and paired delta; seeds `92100..92400`). Task 1 OOF L2 multinomial logistic regression converged to `||g||_inf <= 1.00e-10` on every arm × normalization. Task 2 cross-document retrieval enforced `same_doc_hits == 0` on every arm × normalization and truncation level.
- **Unwired by design:** `experiments/d112_g03_embedding_discovery.py` remains CLI-only and unwired in product code until `G-03` passes.

## Exhaustive Pre-Registered Verdicts (5 Axes)

| Verdict Axis | Pre-Registered Rule | Observed Value(s) | Verdict |
| --- | --- | --- | --- |
| `late_chunking_verdict` | Paired `bge_m3_late - bge_m3_indep` (`doc_centred`): beats if `ΔF1_lo > 0` AND `ΔP@5_lo > 0`; hurts if `ΔF1_hi < 0` OR `ΔP@5_hi < 0`; else mixed/marginal | `Δmacro_f1 = -0.2694 [-0.3040, -0.2332]`; `ΔP@5 = -0.1486 [-0.1723, -0.1212]` (both `ci_hi < 0`) | **`late_chunking_hurts_vs_independent`** |
| `whitening_verdict` | Paired `zca_whitened - doc_centred` on `bge_m3_indep`: helps broadly if `ΔP@5_lo > 0` AND `Δplace_lo >= -0.01`; hurts if `ΔP@5_hi < 0` AND `Δplace_hi < 0`; else mixed/marginal | `ΔP@5 = -0.0184 [-0.0253, -0.0104]` (`ci_hi < 0`); `Δhome_pair_acc = -0.0053 [-0.0135, +0.0008]` (`ci_hi > 0`) | **`whitening_mixed_or_marginal`** |
| `oof_representation_retrieval_verdict` | Paired `mv84_oof_hidden(raw) - best_frozen_bge(doc_centred)` (`best_frozen_bge = bge_m3_indep`): beats if `ΔP@5_lo > 0` AND `ΔMRR_lo > 0`; else frozen matches/beats | `ΔP@5 = +0.2585 [+0.2431, +0.2769]`; `ΔMRR = +0.1831 [+0.1669, +0.2023]` (both `ci_lo > 0`) | **`mv84_oof_beats_frozen_for_exemplars`** |
| `placement_embedding_verdict` | Paired best non-baseline arm (`modernbert_large_late`, `zca_whitened`) minus `bge_m3_indep(doc_centred)` on Task 3 `home_pair_acc`: beats if `Δplace_lo > 0`; else baseline remains best | `Δhome_pair_acc = +0.0018 [-0.0261, +0.0250]` (`ci_lo <= 0`) | **`bge_m3_indep_remains_best_on_placement`** |
| `latency_bar_verdict` | Task 4 RTX 3090 `cold_s_per_1k_words < 2.0` for `winner_latency_arm` (`bge_m3_late`, live-timed fallback for stored `bge_m3_indep`; all live GPU arms also `< 2.0`) | `bge_m3_late` `cold_s_per_1k_words = 0.0901 s/1k words < 2.0` (`full_corpus_amortized_cold` basis; see Task 4 note) | **`winning_arm_clears_2s_cold_bar`** |

## Task 1 (`G-03.3`): Move Classification (9 Classes, OOF L2 Multinomial Logistic Regression)

Evaluated on `4,102` agreed-role sentences across `24` documents (`5` verbatim folds, `lambda = 1.0`, deterministic L-BFGS `||g||_inf <= 1e-10`, `2,000`-draw whole-document cluster bootstrap).

| Arm | Normalization | `n_eval` | `max_grad_inf` | `macro_f1` [95% CI] | `cohen_kappa` [95% CI] |
| --- | --- | ---: | ---: | --- | --- |
| `bge_m3_indep` | `raw` | 4,102 | `9.63e-11` | `0.4292` `[0.3895, 0.4604]` | `0.4455` `[0.3999, 0.4789]` |
| `bge_m3_indep` | `doc_centred` | 4,102 | `9.97e-11` | `0.4397` `[0.3951, 0.4781]` | `0.4264` `[0.3668, 0.4671]` |
| `bge_m3_indep` | `zca_whitened` | 4,102 | `8.62e-11` | `0.4436` `[0.4020, 0.4755]` | `0.4498` `[0.3970, 0.4839]` |
| `bge_m3_late` | `raw` | 4,102 | `9.98e-11` | `0.1448` `[0.1265, 0.1547]` | `0.1508` `[0.1182, 0.1773]` |
| `bge_m3_late` | `doc_centred` | 4,102 | `9.76e-11` | `0.1704` `[0.1491, 0.1815]` | `0.1640` `[0.1224, 0.1941]` |
| `bge_m3_late` | `zca_whitened` | 4,102 | `9.73e-11` | `0.1855` `[0.1538, 0.2061]` | `0.1976` `[0.1574, 0.2326]` |
| `minilm_indep` | `raw` | 4,102 | `9.79e-11` | `0.3636` `[0.3303, 0.3943]` | `0.3719` `[0.3174, 0.4097]` |
| `minilm_indep` | `doc_centred` | 4,102 | `1.00e-10` | `0.3624` `[0.3284, 0.3934]` | `0.3519` `[0.2952, 0.3938]` |
| `minilm_indep` | `zca_whitened` | 4,102 | `9.73e-11` | `0.3759` `[0.3381, 0.4122]` | `0.3698` `[0.3135, 0.4075]` |
| `modernbert_large_late` | `raw` | 4,102 | `9.22e-11` | `0.2544` `[0.2282, 0.2829]` | `0.3064` `[0.2710, 0.3509]` |
| `modernbert_large_late` | `doc_centred` | 4,102 | `9.53e-11` | `0.4081` `[0.3613, 0.4447]` | `0.4276` `[0.3696, 0.4712]` |
| `modernbert_large_late` | `zca_whitened` | 4,102 | `7.54e-11` | `0.4423` `[0.4047, 0.4698]` | `0.4569` `[0.4117, 0.4865]` |
| `mv84_oof_hidden` | `raw` | 4,102 | `9.89e-11` | `0.7384` `[0.7023, 0.7673]` | `0.7169` `[0.6794, 0.7443]` |
| `mv84_oof_hidden` | `doc_centred` | 4,102 | `9.45e-11` | `0.7198` `[0.6831, 0.7482]` | `0.6916` `[0.6456, 0.7222]` |
| `mv84_oof_hidden` | `zca_whitened` | 4,102 | `8.03e-11` | `0.7343` `[0.6960, 0.7635]` | `0.7050` `[0.6615, 0.7349]` |

## Task 2 (`G-03.4` / `EX-02`): Cross-Document Exemplar Retrieval

Evaluated on `4,102` agreed-role queries across `24` documents, strictly excluding same-document sentences (`same_doc_hits == 0` verified across all `15` arm × normalization cells).

| Arm | Normalization | `n_queries` | `same_doc_hits` | `P@1` [95% CI] | `P@5` [95% CI] | `MRR` [95% CI] |
| --- | --- | ---: | ---: | --- | --- | --- |
| `bge_m3_indep` | `raw` | 4,102 | 0 | `0.3862` `[0.3503, 0.4109]` | `0.3657` `[0.3257, 0.3920]` | `0.5588` `[0.5280, 0.5801]` |
| `bge_m3_indep` | `doc_centred` | 4,102 | 0 | `0.4178` `[0.3765, 0.4463]` | `0.3859` `[0.3415, 0.4192]` | `0.5810` `[0.5441, 0.6064]` |
| `bge_m3_indep` | `zca_whitened` | 4,102 | 0 | `0.3818` `[0.3394, 0.4131]` | `0.3675` `[0.3253, 0.3988]` | `0.5579` `[0.5228, 0.5845]` |
| `bge_m3_late` | `raw` | 4,102 | 0 | `0.2355` `[0.2043, 0.2571]` | `0.2451` `[0.2126, 0.2675]` | `0.3944` `[0.3579, 0.4192]` |
| `bge_m3_late` | `doc_centred` | 4,102 | 0 | `0.2406` `[0.2172, 0.2576]` | `0.2373` `[0.2121, 0.2536]` | `0.3960` `[0.3708, 0.4120]` |
| `bge_m3_late` | `zca_whitened` | 4,102 | 0 | `0.2494` `[0.2116, 0.2843]` | `0.2429` `[0.2119, 0.2672]` | `0.4029` `[0.3719, 0.4310]` |
| `minilm_indep` | `raw` | 4,102 | 0 | `0.3233` `[0.2853, 0.3478]` | `0.3107` `[0.2779, 0.3336]` | `0.5021` `[0.4697, 0.5243]` |
| `minilm_indep` | `doc_centred` | 4,102 | 0 | `0.3476` `[0.3074, 0.3788]` | `0.3257` `[0.2908, 0.3513]` | `0.5175` `[0.4816, 0.5444]` |
| `minilm_indep` | `zca_whitened` | 4,102 | 0 | `0.3140` `[0.2828, 0.3377]` | `0.3028` `[0.2670, 0.3292]` | `0.4941` `[0.4630, 0.5170]` |
| `modernbert_large_late` | `raw` | 4,102 | 0 | `0.3635` `[0.3199, 0.4025]` | `0.3407` `[0.3009, 0.3777]` | `0.5241` `[0.4851, 0.5564]` |
| `modernbert_large_late` | `doc_centred` | 4,102 | 0 | `0.3701` `[0.3394, 0.3960]` | `0.3500` `[0.3195, 0.3752]` | `0.5309` `[0.5017, 0.5553]` |
| `modernbert_large_late` | `zca_whitened` | 4,102 | 0 | `0.3883` `[0.3402, 0.4342]` | `0.3617` `[0.3141, 0.4037]` | `0.5417` `[0.4997, 0.5779]` |
| `mv84_oof_hidden` | `raw` | 4,102 | 0 | `0.6570` `[0.6092, 0.6894]` | `0.6444` `[0.6020, 0.6762]` | `0.7640` `[0.7288, 0.7879]` |
| `mv84_oof_hidden` | `doc_centred` | 4,102 | 0 | `0.6558` `[0.6258, 0.6794]` | `0.6429` `[0.6094, 0.6706]` | `0.7633` `[0.7382, 0.7819]` |
| `mv84_oof_hidden` | `zca_whitened` | 4,102 | 0 | `0.6131` `[0.5661, 0.6502]` | `0.6075` `[0.5705, 0.6378]` | `0.7353` `[0.6997, 0.7626]` |

## Task 3 (`MV-86` / `G-05`): Cross-Paragraph Placement (Task A & Task B)

Evaluated across all `246` eligible multi-paragraph sections (`1,241` paragraphs, `4,962` sentences; `41,646` Task A home-vs-non-home pairs, `246` Task B size-matched intruder sections).

| Arm | Normalization | `home_pair_acc` [95% CI] | `home_top1_acc` [95% CI] | `intruder_auc` [95% CI] | `intruder_top1` [95% CI] |
| --- | --- | --- | --- | --- | --- |
| `bge_m3_indep` | `raw` | `0.7946` `[0.7621, 0.8217]` | `0.5050` `[0.4530, 0.5400]` | `0.7342` `[0.6875, 0.7760]` | `0.5163` `[0.4413, 0.5906]` |
| `bge_m3_indep` | `doc_centred` | `0.8345` `[0.8099, 0.8542]` | `0.5328` `[0.4836, 0.5652]` | `0.7412` `[0.6998, 0.7856]` | `0.5325` `[0.4583, 0.6193]` |
| `bge_m3_indep` | `zca_whitened` | `0.8292` `[0.8016, 0.8506]` | `0.5320` `[0.4860, 0.5632]` | `0.7392` `[0.6939, 0.7841]` | `0.5366` `[0.4823, 0.5958]` |
| `bge_m3_late` | `raw` | `0.7915` `[0.7411, 0.8294]` | `0.4025` `[0.3365, 0.4465]` | `0.6328` `[0.5900, 0.6699]` | `0.3537` `[0.3059, 0.4194]` |
| `bge_m3_late` | `doc_centred` | `0.7998` `[0.7536, 0.8366]` | `0.4093` `[0.3424, 0.4539]` | `0.6459` `[0.6105, 0.6835]` | `0.3821` `[0.3345, 0.4662]` |
| `bge_m3_late` | `zca_whitened` | `0.8132` `[0.7674, 0.8489]` | `0.4444` `[0.3848, 0.4850]` | `0.6898` `[0.6616, 0.7224]` | `0.4390` `[0.3964, 0.4920]` |
| `minilm_indep` | `raw` | `0.7979` `[0.7699, 0.8218]` | `0.4885` `[0.4392, 0.5207]` | `0.7271` `[0.6910, 0.7868]` | `0.5041` `[0.4600, 0.5714]` |
| `minilm_indep` | `doc_centred` | `0.8166` `[0.7940, 0.8365]` | `0.5058` `[0.4503, 0.5420]` | `0.7498` `[0.7224, 0.7909]` | `0.5407` `[0.4747, 0.6144]` |
| `minilm_indep` | `zca_whitened` | `0.8059` `[0.7808, 0.8265]` | `0.4923` `[0.4428, 0.5256]` | `0.7466` `[0.7154, 0.7997]` | `0.5244` `[0.4734, 0.5855]` |
| `modernbert_large_late` | `raw` | `0.7883` `[0.7414, 0.8235]` | `0.4819` `[0.4410, 0.5161]` | `0.6634` `[0.6322, 0.7004]` | `0.4146` `[0.3672, 0.4565]` |
| `modernbert_large_late` | `doc_centred` | `0.8343` `[0.7926, 0.8668]` | `0.5147` `[0.4728, 0.5471]` | `0.7156` `[0.6952, 0.7411]` | `0.4553` `[0.3986, 0.5000]` |
| `modernbert_large_late` | `zca_whitened` | `0.8363` `[0.7901, 0.8709]` | `0.5302` `[0.4920, 0.5611]` | `0.7139` `[0.6841, 0.7466]` | `0.4634` `[0.4066, 0.5154]` |
| `mv84_oof_hidden` | `raw` | `0.7441` `[0.7164, 0.7647]` | `0.4242` `[0.3710, 0.4593]` | `0.7265` `[0.7087, 0.7500]` | `0.4675` `[0.4300, 0.5000]` |
| `mv84_oof_hidden` | `doc_centred` | `0.7654` `[0.7424, 0.7838]` | `0.4399` `[0.3844, 0.4776]` | `0.7485` `[0.7320, 0.7761]` | `0.5081` `[0.4645, 0.5556]` |
| `mv84_oof_hidden` | `zca_whitened` | `0.7876` `[0.7589, 0.8094]` | `0.4730` `[0.4259, 0.5076]` | `0.7571` `[0.7246, 0.7953]` | `0.5285` `[0.4861, 0.5827]` |

## Paired Deltas & 95% Whole-Document Cluster Bootstrap CIs

| Comparison | Metric | `n` (`n_docs`) | Paired Delta | 95% Bootstrap CI |
| --- | --- | ---: | ---: | --- |
| `bge_m3_late - bge_m3_indep` (`doc_centred`) | Task 1 `macro_f1` | 4,102 (24) | `-0.2694` | `[-0.3040, -0.2332]` |
| `bge_m3_late - bge_m3_indep` (`doc_centred`) | Task 1 `cohen_kappa` | 4,102 (24) | `-0.2623` | `[-0.2946, -0.2217]` |
| `bge_m3_late - bge_m3_indep` (`doc_centred`) | Task 2 `P@5` | 4,102 (24) | `-0.1486` | `[-0.1723, -0.1212]` |
| `zca_whitened - doc_centred` (`bge_m3_indep`) | Task 1 `macro_f1` | 4,102 (24) | `+0.0038` | `[-0.0310, +0.0411]` |
| `zca_whitened - doc_centred` (`bge_m3_indep`) | Task 1 `cohen_kappa` | 4,102 (24) | `+0.0234` | `[-0.0048, +0.0582]` |
| `zca_whitened - doc_centred` (`bge_m3_indep`) | Task 2 `P@5` | 4,102 (24) | `-0.0184` | `[-0.0253, -0.0104]` |
| `zca_whitened - doc_centred` (`bge_m3_indep`) | Task 3 `home_pair_acc` | 41,646 (24) | `-0.0053` | `[-0.0135, +0.0008]` |
| `mv84_oof_hidden(raw) - bge_m3_indep(doc_centred)` | Task 2 `P@5` | 4,102 (24) | `+0.2585` | `[+0.2431, +0.2769]` |
| `mv84_oof_hidden(raw) - bge_m3_indep(doc_centred)` | Task 2 `MRR` | 4,102 (24) | `+0.1831` | `[+0.1669, +0.2023]` |
| `modernbert_large_late(zca_whitened) - bge_m3_indep(doc_centred)` | Task 3 `home_pair_acc` | 41,646 (24) | `+0.0018` | `[-0.0261, +0.0250]` |

## Task 4 (`G-03.5`): RTX 3090 Latency, Peak VRAM & OOF PCA Truncation

### RTX 3090 Latency & Peak VRAM (`bf16`, 100% Offline I9)

> **Cold-latency basis note (PR #1554 review nit #1):** `cold_s_per_1k_words` is measured on the **`full_corpus_amortized_cold`** basis (`cold_seconds / (total_words / 1000)` over all `169,149` context words for section-level arms and `141,854` eval words for `minilm_indep`), and on the **`single_model_single_pass_full_corpus_amortized_cold`** basis for `mv84_oof_hidden` (single-model load + single-pass forward amortized over `169,149` context words; the full 3-seed OOF wall time `cold_seconds_3seed_oof_wall = 31.2148 s` corresponds to `0.1845 s / 1k words`). On a single `1,000`-word document without a warm model in memory, unamortized cold latency is approximately `model_load_seconds + warm_s_per_1k_words` (`~4.66 s` for `bge_m3_late`, `~0.92 s` for `minilm_indep`, `~0.50 s` for `modernbert_large_late`, `~0.63 s` for single-model `mv84_oof_hidden`).

| Arm | `total_words` | `model_load_seconds` | `cold_seconds` | `warm_seconds` | `cold_s_per_1k_words` | `warm_s_per_1k_words` | `peak_vram_mb` | Cold Basis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `bge_m3_indep` | 169,149 | — (load `0.4948 s`) | — | — | `null` | `null` | `0.00` | `stored_v3_vectors` |
| `bge_m3_late` | 169,149 | `4.6040` | `15.2347` | `9.3708` | `0.0901` | `0.0554` | `2,231.98` | `full_corpus_amortized_cold` |
| `minilm_indep` | 141,854 | `0.9118` | `2.9103` | `1.8633` | `0.0205` | `0.0131` | `615.12` | `full_corpus_amortized_cold` |
| `modernbert_large_late` | 169,149 | `0.4461` | `10.1784` | `9.6187` | `0.0602` | `0.0569` | `1,595.02` | `full_corpus_amortized_cold` |
| `mv84_oof_hidden` | 169,149 | `0.5693` (`tokenize 0.4439 s`) | `10.2246` (`3-seed OOF wall 31.2148 s`) | `9.6553` (`3-seed 28.0781 s`) | `0.0604` (`3-seed wall 0.1845`) | `0.0571` (`3-seed 0.1660`) | `1,594.66` | `single_model_single_pass_full_corpus_amortized_cold` |

### OOF PCA Truncation (`d ∈ {128, 256, 512, full}`) on Tasks 1–3

Evaluated for the winning frozen BGE arm (`bge_m3_indep`, `doc_centred`) and `mv84_oof_hidden` (`raw`).

> **OOF PCA coordinate-alignment observation:** `project_oof_pca` fits a separate SVD basis on each training split (`fold != k`) and projects held-out fold `k` into that fold's own PCA basis before pooling folds into a single `(N, d)` matrix. Because independent fold-wise SVDs have arbitrary eigenvector sign flips and subspace rotations across folds, within-section cosine similarity (Task 3, where all compared sentences belong to the same fold) is rotation-invariant and retains full accuracy at `d = 256`–`512`, whereas cross-fold linear probes (Task 1) and cross-document cosine retrieval (Task 2) compare vectors across unaligned fold bases, explaining the sharp drop on Tasks 1–2 for `d ∈ {128, 256, 512}` vs `full`. A future production truncation test (or Matryoshka-native truncation) should align fold bases (e.g., Procrustes alignment) or fit PCA inside each fold's downstream probe/index.

| Arm (`norm`) | Dim | Task 1 `macro_f1` [95% CI] | Task 1 `cohen_kappa` [95% CI] | Task 2 `P@1` [95% CI] | Task 2 `P@5` [95% CI] | Task 2 `MRR` [95% CI] | Task 3 `home_pair_acc` [95% CI] | Task 3 `home_top1_acc` [95% CI] | Task 3 `intruder_auc` [95% CI] | Task 3 `intruder_top1` [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bge_m3_indep` (`doc_centred`) | `128` | `0.0761` `[0.0647, 0.0883]` | `-0.0651` `[-0.1113, -0.0123]` | `0.2552` `[0.2351, 0.2723]` | `0.2419` `[0.2236, 0.2578]` | `0.4268` `[0.4039, 0.4487]` | `0.8176` `[0.7910, 0.8409]` | `0.5185` `[0.4653, 0.5535]` | `0.7281` `[0.6855, 0.7718]` | `0.5285` `[0.4619, 0.6063]` |
| `bge_m3_indep` (`doc_centred`) | `256` | `0.0742` `[0.0649, 0.0834]` | `-0.0728` `[-0.1081, -0.0315]` | `0.2611` `[0.2412, 0.2786]` | `0.2465` `[0.2273, 0.2629]` | `0.4313` `[0.4072, 0.4523]` | `0.8307` `[0.8054, 0.8525]` | `0.5339` `[0.4870, 0.5649]` | `0.7515` `[0.7088, 0.7955]` | `0.5569` `[0.4860, 0.6372]` |
| `bge_m3_indep` (`doc_centred`) | `512` | `0.0745` `[0.0656, 0.0829]` | `-0.0684` `[-0.1040, -0.0257]` | `0.2694` `[0.2509, 0.2866]` | `0.2464` `[0.2271, 0.2621]` | `0.4392` `[0.4143, 0.4601]` | `0.8337` `[0.8090, 0.8537]` | `0.5304` `[0.4796, 0.5642]` | `0.7428` `[0.6993, 0.7879]` | `0.5407` `[0.4704, 0.6170]` |
| `bge_m3_indep` (`doc_centred`) | `full` | `0.4397` `[0.3941, 0.4770]` | `0.4264` `[0.3630, 0.4679]` | `0.4178` `[0.3745, 0.4449]` | `0.3859` `[0.3379, 0.4167]` | `0.5810` `[0.5409, 0.6056]` | `0.8345` `[0.8099, 0.8546]` | `0.5328` `[0.4826, 0.5660]` | `0.7412` `[0.6984, 0.7879]` | `0.5325` `[0.4572, 0.6169]` |
| `mv84_oof_hidden` (`raw`) | `128` | `0.0469` `[0.0393, 0.0581]` | `-0.1556` `[-0.1880, -0.1091]` | `0.5488` `[0.4930, 0.6060]` | `0.5103` `[0.4593, 0.5623]` | `0.6733` `[0.6290, 0.7170]` | `0.7455` `[0.7200, 0.7651]` | `0.4065` `[0.3456, 0.4491]` | `0.7206` `[0.6914, 0.7570]` | `0.4797` `[0.4433, 0.5345]` |
| `mv84_oof_hidden` (`raw`) | `256` | `0.0427` `[0.0339, 0.0564]` | `-0.1649` `[-0.1925, -0.1184]` | `0.5685` `[0.5110, 0.6262]` | `0.5248` `[0.4739, 0.5787]` | `0.6890` `[0.6447, 0.7335]` | `0.7513` `[0.7255, 0.7711]` | `0.4192` `[0.3630, 0.4584]` | `0.7286` `[0.7005, 0.7628]` | `0.4837` `[0.4518, 0.5379]` |
| `mv84_oof_hidden` (`raw`) | `512` | `0.0385` `[0.0289, 0.0529]` | `-0.1723` `[-0.2072, -0.1176]` | `0.5829` `[0.5254, 0.6392]` | `0.5411` `[0.4891, 0.5959]` | `0.7016` `[0.6574, 0.7456]` | `0.7553` `[0.7297, 0.7747]` | `0.4289` `[0.3745, 0.4678]` | `0.7323` `[0.7099, 0.7608]` | `0.4919` `[0.4560, 0.5422]` |
| `mv84_oof_hidden` (`raw`) | `full` | `0.7384` `[0.7026, 0.7673]` | `0.7169` `[0.6783, 0.7444]` | `0.6570` `[0.6071, 0.6890]` | `0.6444` `[0.5992, 0.6748]` | `0.7640` `[0.7269, 0.7873]` | `0.7441` `[0.7164, 0.7660]` | `0.4242` `[0.3729, 0.4618]` | `0.7265` `[0.7081, 0.7536]` | `0.4675` `[0.4291, 0.5023]` |

## Key Findings (Strictly Provisional / LLM-Built)

1. **Late-chunking `BAAI/bge-m3` hurts sharply vs independent sentences (`late_chunking_hurts_vs_independent`):** Under `doc_centred`, `bge_m3_late` drops `-0.2694` `macro_f1` and `-0.1486` `P@5` relative to `bge_m3_indep`, and also loses on Task 3 (`home_pair_acc = 0.7998` vs `0.8345`, `home_top1_acc = 0.4093` vs `0.5328`, `intruder_auc = 0.6459` vs `0.7412`). Mean-pooling sentence spans inside a 2,048-token section window smears section-wide context across sentences in a `[CLS]`-trained bi-encoder.
2. **OOF ZCA whitening is mixed/marginal on `bge_m3_indep` (`whitening_mixed_or_marginal`):** Relative to `doc_centred`, `zca_whitened` is statistically flat on Task 1 (`+0.0038 [-0.0310, +0.0411]` `macro_f1`), significantly hurts Task 2 `P@5` (`-0.0184 [-0.0253, -0.0104]`), and is statistically flat on Task 3 (`-0.0053 [-0.0135, +0.0008]` `home_pair_acc`). By contrast, `modernbert_large_late` benefits strongly from `doc_centred` and `zca_whitened` over `raw` (Task 1 `macro_f1` `0.2544 -> 0.4081 -> 0.4423`; Task 3 `home_pair_acc` `0.7883 -> 0.8343 -> 0.8363`).
3. **`MV-84` OOF hidden states dominate move classification & cross-document exemplar retrieval (`mv84_oof_beats_frozen_for_exemplars`), while `bge_m3_indep` stays best on placement (`bge_m3_indep_remains_best_on_placement`):** `mv84_oof_hidden` (`raw`) beats `bge_m3_indep` (`doc_centred`) by `+0.2585 [+0.2431, +0.2769]` on `P@5` (`0.6444` vs `0.3859`) and `+0.1831 [+0.1669, +0.2023]` on `MRR` (`0.7640` vs `0.5810`), with `macro_f1 = 0.7384` vs `0.4397`, while `bge_m3_indep` (`doc_centred`) remains undefeated on Task 3 placement (`0.8345` vs `modernbert_large_late` `zca_whitened` `0.8363`, `Δ = +0.0018 [-0.0261, +0.0250]`, and vs `mv84_oof_hidden` `raw` `0.7441`). This supports a clean functional separation: task-adapted OOF move representations excel at rhetorical move retrieval (`EX-02`), whereas general semantic sentence embeddings (`bge_m3_indep`, `doc_centred`) excel at topical/cohesion placement (`MV-86` / `G-05`).
4. **All live GPU arms clear the `< 2.0 s / 1k words` full-corpus amortized cold latency bar (`winning_arm_clears_2s_cold_bar`):** `0.0205`–`0.0901 s / 1k words` (`0.1845` for 3-seed `mv84_oof_hidden` OOF wall), with peak VRAM `615`–`2,232 MB` on RTX 3090.

## Compute Leases, Runtime & Execution Notes (D-069, D-081, D-089)

| Step | Lease ID | Claim | Thread Cap | Duration | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 `verify-freeze` | `557999cf0f` | `cpu:2` | 2 | 58 s | 0 | `ok = true`, `freeze.json` + `record` + `6` code files + `56` pinned upstream/model files verified |
| Step 2 `embed` (attempt 1) | `8a3044108b` | `gpu.3090:14GB`, `cpu:2` | 2 | ~1 m (after queue) | 1 | `RuntimeError: Invalid device argument` at `experiments/d112_g03_embedding_discovery.py:1600` (`torch.cuda.reset_peak_memory_stats(device)` called one line before `torch.cuda.synchronize(device)` prior to lazy CUDA allocator init) |
| Step 2 `embed` (attempt 2) | `3f6ae48302` | `gpu.3090:14GB`, `cpu:2` | 2 | ~1 m (after queue) | 1 | Passed `torch.cuda.init()` and loaded `bge-m3` weights, then hit `torch.OutOfMemoryError` on `CUDA_VISIBLE_DEVICES=1` because unleased idle `c0.gemma-26b` occupied `22.9/24 GB` VRAM |
| D-089 unload idle `c0.gemma-26b` | `5982ac852d` | `llm=c0.gemma-26b` | — | <5 s | 0 | Verified no other granted lease held `c0.gemma-26b` and unloaded idle model on GPU 1 |
| Step 2 `embed` (final) | `68fa8a85f1` | `gpu.3090:14GB`, `cpu:2` | 2 | 1 m 50 s | 0 | Invoked `torch.cuda.init()` before `experiments.d112_g03_embedding_discovery.main(['embed', ...])` without modifying any frozen file; `CUDA_VISIBLE_DEVICES=1`, peak `2.2 GB` VRAM, `$0.00` USD, 100% offline I9 |
| Step 2 `evaluate` | `4e93f7c5a0` | `cpu:4` | 4 | 2 m 31 s | 0 | Used `3.0` threads (peak `3.6` of `4`); wrote `results.json` with all 5 arms × 3 normalizations, Task 4 OOF PCA, and 5 verdicts |

- **PyTorch lazy-init quirk (transparent execution note):** Frozen `experiments/d112_g03_embedding_discovery.py:1600-1601` calls `torch.cuda.reset_peak_memory_stats(device)` one line before `torch.cuda.synchronize(device)`. Under PyTorch's lazy CUDA allocator initialization, calling `reset_peak_memory_stats` before CUDA is initialized raises `RuntimeError: Invalid device argument`. Rather than modifying the D-034-frozen module, Step 2 invoked `torch.cuda.init()` immediately before `experiments.d112_g03_embedding_discovery.main(['embed', ...])` — functionally identical to synchronizing before resetting peak stats prior to `t_cold0`, with zero change to model weights, inputs, pooling, normalization, seeds, or timings. A future maintenance PR may swap lines 1600–1601 if the module is reused.

## Private Output Manifest (`/work/embed-write/output/moves/mv92-r313/`, Gitignored)

| File | Size | SHA-256 | Status |
| --- | ---: | --- | --- |
| `freeze.json` | 12,861 B | `538b1127376c73252c0cc55e35f81dc2fc342ead901c6a03c1ef3baccb72dbb5` | Byte-identical to Step 1 |
| `vectors.npz` | 104 MB | `9a4e1dab2a16a8c8c3fce0468b4f9813cbff7555633621a66a508901007f7939` | Generated by Step 2 `embed` (`68fa8a85f1`) |
| `timings.json` | 2.1 KB | `4214875a1449b556e445b379db0948cc0da6fed47ec8b18226e10d3ad6902ff9` | Generated by Step 2 `embed` (`68fa8a85f1`) |
| `results.json` | 65 KB | `65afe839826c3b444cc15d340338557c9abe9b3c9f4d45634b36b936da7b8db2` | Generated by Step 2 `evaluate` (`4e93f7c5a0`) |

## Residuals & Scope Boundaries

- **Strictly provisional / LLM-built (D-110):** NOT a `G-03` pass, NOT MV-46's final scheme, carries zero expert or operator judgment, and decides nothing for MV-33, MV-43, MV-44, or MV-46.
- **Unwired by design:** `experiments/d112_g03_embedding_discovery.py` remains unwired in product code until `G-03` passes.
- **OOF PCA cross-fold alignment:** Fold-wise PCA bases in `project_oof_pca` are not Procrustes-aligned across folds, which affects cross-fold Tasks 1–2 at `d ∈ {128, 256, 512}` (while within-fold Task 3 is rotation-invariant).
- **Single-document vs full-corpus cold latency:** `cold_s_per_1k_words` uses the full-corpus amortized cold basis (`169,149` / `141,854` words); unamortized single-document cold latency includes `model_load_seconds` (`0.45`–`4.60 s`).
- **Frozen Step 1 line-order quirk:** `experiments/d112_g03_embedding_discovery.py:1600-1601` requires CUDA initialization prior to `reset_peak_memory_stats(device)` (resolved at invocation via `torch.cuda.init()` with zero edits to frozen files).
