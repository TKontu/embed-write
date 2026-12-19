# OOD-04 · D-118 public out-of-domain check of the `MV-117` redundancy-versus-recap detectors: Step 2 results (R313)

> **Disclaimer (D-023, D-034, D-069, D-081, D-089, D-102, D-110, D-115, D-118, D-120, D-123, I9):** this is an **LLM-built, provisional** result. It carries **no expert or operator judgment**, cost **`$0.00` USD** (local models only, offline), is **not a gate pass** (not `G-04`), stays **unwired by design** in product code, left the private `test_half` and the whole private corpus untouched, and **decides nothing for MV-33, MV-43, MV-44 or MV-46**. The positive class is synthetic: sentences paraphrased by a local LLM and treated as planted repetitions. This record holds no document text, no document ids, no section ids and no headings.

- **Row and lane:** `OOD-04` Step 2 of `docs/todo-01-experiments.md`, lane `R313/A568` (2026-12-18 to 2026-12-19 UTC), run on the Claude Code CLI (D-120).
- **Frozen protocol:** Step 1 freeze merged by PR `#1635` (merge `e4f43d2b35a8b4d4d9b273534006a7f2b46cbeff`) after the D-034 audit; runbook `docs/discovery/d118-ood04-redundancy-generalization-r313.md`, record `experiments/preregistration/d118_ood04_redundancy_generalization.json`. No frozen file was changed.
- **Which tree the code came from:** the lane worktree at `663c01a8b8fdf76267e4a4bfeb481ece1a0769e7` (the audited head of PR `#1635`), every stage with `PYTHONPATH=.` from that worktree, never from the main checkout. On `main` one of the 15 pinned code files differs (PR `#1634`), so the freeze check refuses there; it passed here before and inside every stage.
- **Private output folder:** `/work/embed-write/output/public-ood-rd04/` (`16` files: the unchanged Step 1 `freeze.json`, `freeze_sha256 = a5dec943a3ab0796846af8575d5632a6a32bb1b42736de7a449c6b7dad2b3c08`, and `15` Step 2 artifacts; section 12).
- **Inputs read:** the public pool `/work/embed-write/output/public-ood-eval/` (`manifest.json`, `sections.jsonl`), the pinned local model files, and this row's own output folder. Nothing else.

## 1. What the run shows

Lead arm, **`deberta_nli_bidir_min` alone** (the public NLI model's two-way entailment score; nothing was fit to produce it, on private or public text): on `828` pooled pairs from `40` public documents it ranks planted repetitions above recap and topical-overlap pairs with `repetition_roc_auc = 0.988931` (95 % interval `0.983241` to `0.994060`, `2,000` whole-document bootstrap draws). On the private discovery documents `MV-117` reported `0.9812` for the same score, so the ranking did not weaken on public text.

Three limits a reader needs before using any figure below:

1. **Zero-shot covers the ranking by the standalone scores and the three slow arms, and nothing else.** `fast_rd_ood_oof` and `two_layer_rd_ood_oof` are logistic models **refit on the public labels** (out-of-fold by document). The fitted `MV-117` models were not carried over: no weight from the private fit is used anywhere in this run. For the standalone scores, `balanced_accuracy` and both specificities also use a cut-off fit out-of-fold on public labels. Section 3 tags every arm.
2. **`section_rule` equals the recap class by construction** (`588` of `588` manifest pairs: the rule is true exactly for the `108` recap pairs). The refit arms take it as a feature, so their recap specificity (`1.0000` for `fast_rd_ood_oof`) is given by how the benchmark was built, not found by the detector.
3. **Recap figures for prose rest on 2 documents.** Recap pairs exist in `16` of `30` arXiv documents (`96` pairs) and in `2` of `10` Gutenberg documents (`12` pairs). `5` of those `12` prose pairs are the same sentence twice (identical text after whitespace and case folding). The standalone NLI arm's prose recap specificity is `0.5833` (interval `0.1667` to `1.0000`, `1,791` of `2,000` draws valid). The stem-versus-prose verdict does not look at this figure: it compares ROC-AUC only.

## 2. Pre-registered verdicts, verbatim from `results.json`

| Verdict axis | Outcome (verbatim) | Which arm earned it, and how |
| --- | --- | --- |
| `ood_rd02_generalization_verdict` | **`strong_ood_rd02_generalization`** | The rule is "any of four arms". Three clear it, each alone: `deberta_nli_bidir_min` (zero-shot score: ROC-AUC `0.988931`, lower bound `0.983241`; recap specificity `0.935185` and topical-overlap specificity `0.970833` at a **cut-off refit on public labels**), `fast_rd_ood_oof` (**refit**: ROC-AUC `0.996169`, lower bound `0.992852`, recap `1.000000`, topical `0.983333`) and `two_layer_rd_ood_oof` (**refit**: ROC-AUC `0.997288`, lower bound `0.995043`, recap `0.962963`, topical `0.966667`). `slow_rd02_2m` (zero-shot) does not: topical-overlap specificity `0.591667` is below `0.80`. So the verdict does not depend on a refit arm, but no arm clears it with zero fitting on public labels: the two ROC-AUC conditions are met zero-shot, the two specificity conditions need the refit cut-off. |
| `ood_fast_vs_slow_verdict` | **`fast_matches_or_beats_slow_ood`** | Compared pair: `fast_rd_ood_oof` (**refit**, the higher of the two fast arms) against `slow_rd02_2m` (the highest slow arm, zero-shot), on the **same** `828` pooled rows: paired `delta_roc_auc = +0.013745`, interval `+0.005498` to `+0.025527`, lower bound `>= -0.05`. The verdict was earned by a refit arm. The zero-shot `deberta_nli_bidir_min` against the same slow arm gives `+0.006507` (`-0.002164` to `+0.017724`), which also meets the bar; that is a reading of the table in section 6, not the pre-registered comparison. |
| `ood_stem_vs_prose_gap_verdict` | **`holds_across_stem_and_prose`** | Read on the arm with the highest overall ROC-AUC, `two_layer_rd_ood_oof` (**refit**): arXiv `0.998752`, Gutenberg `0.992130`, absolute gap `0.006622` (`<= 0.10`, both `>= 0.80`). For the zero-shot `deberta_nli_bidir_min` the same reading is `0.992200` against `0.984780`, gap `0.007420`. The rule uses ROC-AUC only; see limit 3 at the top of this record for what it leaves out. |
| `ood_rd01_volume_verdict` | **`actionable_ood_volume`** | No arm is involved: `rd01_ff_per_doc_at_085 = 1.075` (`43` non-recap pairs in `40` unperturbed documents at `BGE-M3` cosine `>= 0.85` after the normalized `section_rule`), inside `[0.0, 5.0]`. |

**Verdicts from missing inputs: none.** Three of the four rules have two labels and fall to their second label when an input is missing (`slow_beats_fast_ood`, `stem_prose_gap_detected`, `high_ood_volume_needs_slow_filter`). Here every input was present and finite: the paired difference has `2,000` valid draws, both strata have an ROC-AUC for the arm the rule reads, and the volume figure is a number. No verdict in this record is a default.

## 3. Arm tags: zero-shot or refit on public labels

| Arm | Score | Cut-off for `balanced_accuracy` and the two specificities | Tag used below |
| --- | --- | --- | --- |
| `deberta_nli_bidir_min` | Public NLI model, lower of the two directions; no fitting anywhere | Best balanced-accuracy cut-off on the other four folds' **public labels** | zero-shot score; cut-off refit |
| `bge_cosine` | `BGE-M3` cosine; no fitting | as above | zero-shot score; cut-off refit |
| `factcg_bidir_min` | `FactCG` grounded-minus-ungrounded margin, lower of the two directions; no fitting | as above | zero-shot score; cut-off refit |
| `fast_rd_ood_oof` | L2 logistic model on four features (`bge_cosine`, `factcg_bidir_min`, `deberta_nli_bidir_min`, `section_rule`), **fit on public labels**, out-of-fold by document | Fit inside the training folds on public labels | **refit on public labels** |
| `slow_rd02_qwen4` | `qwen4-35b-a3b-iq4` judging only `qwen3.8-27b-hq`'s paraphrases, plus all recap and topical pairs; prompt frozen from `MV-117` | The judge's own label | zero-shot |
| `slow_rd02_qwen38` | `qwen3.8-27b-hq` judging only `qwen4-35b-a3b-iq4`'s paraphrases, plus all recap and topical pairs | The judge's own label | zero-shot |
| `slow_rd02_2m` | Planted pairs: the one cross-model judge's score; recap and topical pairs: mean of the two judges | Planted pairs: that judge's label; other pairs: mean score `>= 0.5` | zero-shot |
| `two_layer_rd_ood_oof` | L2 logistic model on the four fast features plus the slow score, **fit on public labels**, out-of-fold by document | Fit inside the training folds on public labels | **refit on public labels** |

ROC-AUC and PR-AUC do not use a cut-off, so for the three standalone scores and the three slow arms those two columns are zero-shot in full. "Zero-shot" in this record never refers to `fast_rd_ood_oof` or `two_layer_rd_ood_oof`.

## 4. Basis and population

- **Documents:** the `40` public `OOD-01` documents, all open-licence or public domain: `30` arXiv (`stem_arxiv`, six subject groups of five) and `10` Project Gutenberg (`gutenberg_prose`, two groups of five); `13,015` sentences. Five folds by document, each with `6` arXiv and `2` Gutenberg documents.
- **Who built what:** every label is built by rule or by a local LLM. "Planted repetition" is a body sentence paired with an LLM paraphrase of itself, assigned to another body section; "intentional recap" and "topical overlap" are natural sentence pairs sorted by the section-type rule. No person judged any pair.
- **Manifest (`pairs_manifest.json`, at most `6` pairs of each class for each document):**

| Stratum | Documents | Planted repetition (label 1) | Intentional recap (label 0) | Topical overlap (label 0) | Documents with a recap pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stem_arxiv` | `30` | `180` | `96` | `180` | `16` of `30` |
| `gutenberg_prose` | `10` | `60` | `12` | `60` | `2` of `10` |
| All | `40` | `240` | `108` | `240` | `18` of `40` |

- **Evaluated rows:** each single-judge arm has `588` rows (`240` planted pairs written by the other model, `108` recap, `240` topical). The pooled set used by the fast arms, `slow_rd02_2m` and the two-layer arm has `828` rows: `480` planted (both generators' paraphrases; arXiv `360`, Gutenberg `120`), `108` recap (arXiv `96`, Gutenberg `12`), `240` topical (arXiv `180`, Gutenberg `60`). Nothing was dropped: all `480` paraphrases were valid and all `1,176` judgments parsed.
- **Recap pairs are not all "high cosine":** their `BGE-M3` cosine runs from `0.5942` to `1.0000`; `39` of `108` are below `0.75` (the mining takes the highest-cosine recap-section pairs above `0.50`). Topical-overlap pairs run from `0.6786` to `0.9078`.
- **`section_rule`:** with normalized section types it is true for exactly the `108` recap pairs (the class is defined by it). With the raw section types of the pool it is true for `90` of them and for no other pair.
- **Generate (`temperature = 0.0`):** `qwen4_35b` `240` of `240` ok and valid, `242` requests, `133.81 s`; `qwen38_27b` `240` of `240` ok and valid, `242` requests, `295.82 s`. Both: smoke check ok, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs, `0` retries.
- **Verify (each model judges the other model's paraphrases, never its own; `zero_self_judging = true`):** `qwen4_35b` `588` of `588` ok, `590` requests, `544.30 s`; `qwen38_27b` `588` of `588` ok, `590` requests, `1428.75 s`. Both: smoke check ok, `0` HTTP errors, `0` schema fallbacks, `0` parse repairs, `0` retries.
- **What the judges said (label `repetition`):**

| Judge | Planted pairs | Recap pairs: arXiv / Gutenberg | Topical pairs: arXiv / Gutenberg |
| --- | ---: | ---: | ---: |
| `qwen4_35b` | `240` of `240` | `22` of `96` / `5` of `12` | `99` of `180` / `23` of `60` |
| `qwen38_27b` | `240` of `240` | `0` of `96` / `2` of `12` | `78` of `180` / `20` of `60` |

Both judges call every planted pair a repetition, and they call `122` and `98` of the `240` topical-overlap pairs a repetition too. That is why the slow arms rank well but have low topical-overlap specificity at their own labels.

## 5. Metrics with 95 % intervals

Whole-document cluster bootstrap, `2,000` draws, `BOOT_SEED = 404100`; point estimate and 2.5th to 97.5th percentile. Columns marked "(cut-off)" depend on the cut-off described in section 3. Every cell has `2,000` valid draws unless stated.

### All 40 documents

| Arm | Tag | `repetition_roc_auc` | `repetition_pr_auc` | `balanced_accuracy` (cut-off) | `recap_specificity` (cut-off) | `topical_overlap_specificity` (cut-off) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `deberta_nli_bidir_min` | zero-shot score; cut-off refit | `0.9889` [`0.9832`, `0.9941`] | `0.9927` [`0.9894`, `0.9959`] | `0.9528` [`0.9310`, `0.9700`] | `0.9352` [`0.8235`, `1.0000`] | `0.9708` [`0.9458`, `0.9917`] |
| `bge_cosine` | zero-shot score; cut-off refit | `0.9412` [`0.9030`, `0.9681`] | `0.9195` [`0.8489`, `0.9769`] | `0.8705` [`0.8305`, `0.9053`] | `0.8426` [`0.7291`, `0.9479`] | `0.8917` [`0.8292`, `0.9500`] |
| `factcg_bidir_min` | zero-shot score; cut-off refit | `0.4826` [`0.4374`, `0.5287`] | `0.5597` [`0.5201`, `0.6062`] | `0.5054` [`0.4708`, `0.5406`] | `0.2037` [`0.1042`, `0.3250`] | `0.2292` [`0.1542`, `0.3083`] |
| `fast_rd_ood_oof` | **refit on public labels** | `0.9962` [`0.9929`, `0.9986`] | `0.9976` [`0.9957`, `0.9990`] | `0.9682` [`0.9543`, `0.9807`] | `1.0000` [`1.0000`, `1.0000`] | `0.9833` [`0.9667`, `0.9958`] |
| `slow_rd02_qwen4` | zero-shot | `0.9746` [`0.9537`, `0.9885`] | `0.9362` [`0.8835`, `0.9717`] | `0.7859` [`0.7532`, `0.8197`] | `0.7500` [`0.6222`, `0.8731`] | `0.4917` [`0.4042`, `0.5792`] |
| `slow_rd02_qwen38` | zero-shot | `0.9447` [`0.9252`, `0.9633`] | `0.8591` [`0.8222`, `0.9018`] | `0.8563` [`0.8246`, `0.8851`] | `0.9815` [`0.9375`, `1.0000`] | `0.5917` [`0.5125`, `0.6625`] |
| `slow_rd02_2m` | zero-shot | `0.9824` [`0.9694`, `0.9913`] | `0.9845` [`0.9703`, `0.9936`] | `0.8549` [`0.8233`, `0.8839`] | `0.9722` [`0.9259`, `1.0000`] | `0.5917` [`0.5125`, `0.6625`] |
| `two_layer_rd_ood_oof` | **refit on public labels** | `0.9973` [`0.9950`, `0.9990`] | `0.9981` [`0.9966`, `0.9993`] | `0.9651` [`0.9486`, `0.9786`] | `0.9630` [`0.8750`, `1.0000`] | `0.9667` [`0.9417`, `0.9875`] |

### `stem_arxiv` (30 documents; recap pairs from 16 of them)

| Arm | Tag | `repetition_roc_auc` | `repetition_pr_auc` | `balanced_accuracy` (cut-off) | `recap_specificity` (cut-off) | `topical_overlap_specificity` (cut-off) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `deberta_nli_bidir_min` | zero-shot score; cut-off refit | `0.9922` [`0.9879`, `0.9962`] | `0.9944` [`0.9913`, `0.9972`] | `0.9608` [`0.9466`, `0.9742`] | `0.9792` [`0.9479`, `1.0000`] | `0.9889` [`0.9722`, `1.0000`] |
| `bge_cosine` | zero-shot score; cut-off refit | `0.9633` [`0.9421`, `0.9811`] | `0.9699` [`0.9485`, `0.9863`] | `0.8931` [`0.8490`, `0.9323`] | `0.8750` [`0.7750`, `0.9630`] | `0.8667` [`0.7778`, `0.9389`] |
| `factcg_bidir_min` | zero-shot score; cut-off refit | `0.4523` [`0.4019`, `0.5008`] | `0.5286` [`0.4818`, `0.5842`] | `0.4855` [`0.4427`, `0.5258`] | `0.1667` [`0.0952`, `0.2381`] | `0.2500` [`0.1556`, `0.3500`] |
| `fast_rd_ood_oof` | **refit on public labels** | `0.9981` [`0.9961`, `0.9995`] | `0.9986` [`0.9973`, `0.9996`] | `0.9704` [`0.9551`, `0.9844`] | `1.0000` [`1.0000`, `1.0000`] | `0.9944` [`0.9833`, `1.0000`] |
| `slow_rd02_qwen4` | zero-shot | `0.9845` [`0.9768`, `0.9918`] | `0.9603` [`0.9427`, `0.9781`] | `0.7808` [`0.7421`, `0.8189`] | `0.7708` [`0.6429`, `0.8824`] | `0.4500` [`0.3556`, `0.5500`] |
| `slow_rd02_qwen38` | zero-shot | `0.9570` [`0.9360`, `0.9763`] | `0.8837` [`0.8408`, `0.9286`] | `0.8587` [`0.8229`, `0.8924`] | `1.0000` [`1.0000`, `1.0000`] | `0.5667` [`0.4778`, `0.6556`] |
| `slow_rd02_2m` | zero-shot | `0.9891` [`0.9830`, `0.9946`] | `0.9919` [`0.9878`, `0.9958`] | `0.8569` [`0.8211`, `0.8900`] | `0.9896` [`0.9667`, `1.0000`] | `0.5667` [`0.4778`, `0.6556`] |
| `two_layer_rd_ood_oof` | **refit on public labels** | `0.9988` [`0.9974`, `0.9997`] | `0.9991` [`0.9981`, `0.9998`] | `0.9715` [`0.9586`, `0.9839`] | `1.0000` [`1.0000`, `1.0000`] | `0.9722` [`0.9444`, `0.9944`] |

### `gutenberg_prose` (10 documents; recap pairs from 2 of them)

| Arm | Tag | `repetition_roc_auc` | `repetition_pr_auc` | `balanced_accuracy` (cut-off) | `recap_specificity` (cut-off) | `topical_overlap_specificity` (cut-off) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `deberta_nli_bidir_min` | zero-shot score; cut-off refit | `0.9848` [`0.9698`, `0.9967`] | `0.9928` [`0.9872`, `0.9980`] | `0.9181` [`0.8506`, `0.9778`] | `0.5833` [`0.1667`, `1.0000`] | `0.9167` [`0.8500`, `0.9833`] |
| `bge_cosine` | zero-shot score; cut-off refit | `0.8987` [`0.7764`, `0.9835`] | `0.8497` [`0.7124`, `0.9901`] | `0.8056` [`0.7281`, `0.8811`] | `0.5833` [`0.1667`, `1.0000`] | `0.9667` [`0.9167`, `1.0000`] |
| `factcg_bidir_min` | zero-shot score; cut-off refit | `0.5351` [`0.4110`, `0.6365`] | `0.6184` [`0.5582`, `0.7053`] | `0.5653` [`0.5000`, `0.6272`] | `0.5000` [`0.0000`, `1.0000`] | `0.1667` [`0.0833`, `0.2500`] |
| `fast_rd_ood_oof` | **refit on public labels** | `0.9900` [`0.9768`, `0.9993`] | `0.9954` [`0.9901`, `0.9996`] | `0.9583` [`0.9292`, `0.9819`] | `1.0000` [`1.0000`, `1.0000`] | `0.9500` [`0.9000`, `1.0000`] |
| `slow_rd02_qwen4` | zero-shot | `0.9399` [`0.8782`, `0.9939`] | `0.8770` [`0.7559`, `0.9875`] | `0.8056` [`0.7416`, `0.8681`] | `0.5833` [`0.1667`, `1.0000`] | `0.6167` [`0.4833`, `0.7500`] |
| `slow_rd02_qwen38` | zero-shot | `0.9007` [`0.8655`, `0.9343`] | `0.7994` [`0.7406`, `0.8762`] | `0.8472` [`0.7833`, `0.8958`] | `0.8333` [`0.6667`, `1.0000`] | `0.6667` [`0.5333`, `0.7667`] |
| `slow_rd02_2m` | zero-shot | `0.9591` [`0.9176`, `0.9939`] | `0.9691` [`0.9294`, `0.9968`] | `0.8472` [`0.7833`, `0.8958`] | `0.8333` [`0.6667`, `1.0000`] | `0.6667` [`0.5333`, `0.7667`] |
| `two_layer_rd_ood_oof` | **refit on public labels** | `0.9921` [`0.9851`, `0.9982`] | `0.9957` [`0.9925`, `0.9990`] | `0.9389` [`0.8944`, `0.9792`] | `0.6667` [`0.3333`, `1.0000`] | `0.9500` [`0.9000`, `1.0000`] |

In the Gutenberg table every `recap_specificity` cell has `1,791` valid draws of `2,000`: `209` draws picked neither of the two documents that hold the `12` recap pairs. Those intervals describe two documents and should not be read as a property of prose. The logistic models and cut-offs were fit once on all strata together; the stratum tables only re-score the same out-of-fold predictions.

## 6. Paired differences in ROC-AUC (fast minus slow, all 40 documents)

| Comparison | `delta_roc_auc` | 95 % interval | Valid draws | Rows compared |
| --- | ---: | :---: | ---: | --- |
| `deberta_nli_bidir_min` minus `slow_rd02_qwen4` | `+0.014314` | [`+0.001026`, `+0.033549`] | `2000` | **different rows**: `828` pooled (fast) against `588` (one judge) |
| `deberta_nli_bidir_min` minus `slow_rd02_qwen38` | `+0.044211` | [`+0.027230`, `+0.063044`] | `2000` | **different rows**: `828` pooled (fast) against `588` (one judge) |
| `deberta_nli_bidir_min` minus `slow_rd02_2m` | `+0.006507` | [`-0.002164`, `+0.017724`] | `2000` | same `828` pooled rows |
| `fast_rd_ood_oof` minus `slow_rd02_qwen4` | `+0.021552` | [`+0.008257`, `+0.041161`] | `2000` | **different rows**: `828` pooled (fast) against `588` (one judge) |
| `fast_rd_ood_oof` minus `slow_rd02_qwen38` | `+0.051449` | [`+0.033895`, `+0.070652`] | `2000` | **different rows**: `828` pooled (fast) against `588` (one judge) |
| `fast_rd_ood_oof` minus `slow_rd02_2m` | `+0.013745` | [`+0.005498`, `+0.025527`] | `2000` | same `828` pooled rows |

The differences against a single judge are not differences on the same pairs. The fast arm is scored on both generators' paraphrases (`480` planted pairs), the single-judge arm only on the other model's (`240`); the recap and topical pairs are the same. The bootstrap is paired by document only (same seed, same documents in each draw). The pre-registered comparison uses `slow_rd02_2m`, where the rows are identical.

## 7. Unperturbed `RD-01` volume (`rd01_sweep.json`)

Cross-section sentence pairs in the untouched documents, adjacent sentences excluded. `rd01_ff_per_doc_at_085 = 1.075` overall, `1.2333` for arXiv (`37` pairs in `30` documents) and `0.6000` for Gutenberg (`6` pairs in `10`). These are counts; the record defines no interval for them. `MV-117` reported `1.6667` on its `24` private discovery documents.

### All 40 documents

| `BGE-M3` threshold | Pairs | Pairs / doc (mean / median / max) | Raw-type recap hits | Normalized recap hits | Non-recap pairs after normalized `section_rule` (mean / median / max per doc) |
| ---: | ---: | :---: | ---: | ---: | :---: |
| `0.75` | `701` | `17.5250` / `14.0` / `58` | `122` (`17.40%`) | `140` (`19.97%`) | `561` (`14.0250` / `12.0` / `41`) |
| `0.80` | `202` | `5.0500` / `3.0` / `16` | `44` (`21.78%`) | `54` (`26.73%`) | `148` (`3.7000` / `3.0` / `12`) |
| `0.85` | `65` | `1.6250` / `1.0` / `7` | `15` (`23.08%`) | `22` (`33.85%`) | `43` (`1.0750` / `1.0` / `5`) |
| `0.90` | `25` | `0.6250` / `0.0` / `5` | `4` (`16.00%`) | `9` (`36.00%`) | `16` (`0.4000` / `0.0` / `2`) |

### `stem_arxiv` (30 documents)

| `BGE-M3` threshold | Pairs | Pairs / doc (mean / median / max) | Raw-type recap hits | Normalized recap hits | Non-recap pairs after normalized `section_rule` (mean / median / max per doc) |
| ---: | ---: | :---: | ---: | ---: | :---: |
| `0.75` | `558` | `18.6000` / `16.5` / `58` | `122` (`21.86%`) | `126` (`22.58%`) | `432` (`14.4000` / `12.0` / `41`) |
| `0.80` | `178` | `5.9333` / `5.5` / `16` | `44` (`24.72%`) | `45` (`25.28%`) | `133` (`4.4333` / `3.0` / `12`) |
| `0.85` | `52` | `1.7333` / `1.0` / `6` | `15` (`28.85%`) | `15` (`28.85%`) | `37` (`1.2333` / `1.0` / `5`) |
| `0.90` | `14` | `0.4667` / `0.0` / `2` | `4` (`28.57%`) | `4` (`28.57%`) | `10` (`0.3333` / `0.0` / `2`) |

### `gutenberg_prose` (10 documents)

| `BGE-M3` threshold | Pairs | Pairs / doc (mean / median / max) | Raw-type recap hits | Normalized recap hits | Non-recap pairs after normalized `section_rule` (mean / median / max per doc) |
| ---: | ---: | :---: | ---: | ---: | :---: |
| `0.75` | `143` | `14.3000` / `13.0` / `32` | `0` (`0.00%`) | `14` (`9.79%`) | `129` (`12.9000` / `10.0` / `32`) |
| `0.80` | `24` | `2.4000` / `2.0` / `9` | `0` (`0.00%`) | `9` (`37.50%`) | `15` (`1.5000` / `1.5` / `3`) |
| `0.85` | `13` | `1.3000` / `1.0` / `7` | `0` (`0.00%`) | `7` (`53.85%`) | `6` (`0.6000` / `0.5` / `2`) |
| `0.90` | `11` | `1.1000` / `1.0` / `5` | `0` (`0.00%`) | `5` (`45.45%`) | `6` (`0.6000` / `0.5` / `2`) |

## 8. Checks against the pinned upstream material

The frozen module has **no numeric parity check against an upstream results file** (unlike several earlier rows), so none can be reported. What it does check, and what this run can add:

| Check | Result |
| --- | --- |
| Raw-byte SHA-256 of the `18` pinned upstream files (`2` public pool files, `6` `BGE-M3`, `5` `FactCG`, `5` NLI) against the freeze and the record | Passed in `verify-freeze` before Step 2 and again inside every stage (each stage re-runs the freeze check before it reads anything) |
| The 15 pinned code files against the freeze | Passed in the same checks; this is what ties the run to the tree at `663c01a8` |
| Public-only provenance (`40` documents, allowed licences, path containment, pool hash) | Passed in `build-pairs` (fail-closed check) |
| `freeze_sha256` carried by `pairs_manifest.json`, `rd01_sweep.json`, `ood_bge_vectors.npz`, `fast_scores.npz`, `latency_benchmark.json` | Equal to the freeze in every stage that reads them |
| Pair-to-document metadata inside `fast_scores.npz` against the manifest | Passed in `evaluate` (`828` entries) |
| Polarity controls of both fast models (same two synthetic sentence pairs as `MV-117`) | `FactCG`: ok, entailed `+0.7832`, contradicted `-0.3926`; NLI: ok, entailed minus contradiction `+8.4688`, contradicted `-8.7969`. These four values equal the ones in the tracked `MV-117` results record, which shows the same weights and label order were scored. |
| Cross-model rule | `evaluate` refuses any planted row whose generator is the judge's own model; none was found |

For orientation only, the tracked `MV-117` results record (`docs/discovery/d112-rd02-redundancy-vs-recap-discovery-results-r313.md`; `24` private discovery documents, `523` pooled pairs, also LLM-built) against this run. These are different documents, different pairs and, for the two fitted arms, different models, so the columns are not a parity check:

| Arm (this row / `MV-117` name) | `MV-117` ROC-AUC, private discovery | This run, public | Comparable? |
| --- | ---: | ---: | --- |
| `deberta_nli_bidir_min` | `0.9812` | `0.9889` | Same score, no fitting in either |
| `bge_cosine` | `0.9335` | `0.9412` | Same score, no fitting in either |
| `factcg_bidir_min` | `0.5387` | `0.4826` | Same score; at chance in both |
| `slow_rd02_qwen4` | `0.9684` | `0.9746` | Same judge and prompt |
| `slow_rd02_qwen38` | `0.9278` | `0.9447` | Same judge and prompt |
| `slow_rd02_2m` | `0.9724` | `0.9824` | Same rule |
| `fast_rd_ood_oof` / `fast_rd_oof` | `0.9856` | `0.9962` | **No**: five features fit on private labels there, four features fit on public labels here |
| `two_layer_rd_ood_oof` / `two_layer_rd_oof` | `0.9924` | `0.9973` | **No**: same reason |

`MV-117` reported slow-arm topical-overlap specificities of `0.6966`, `0.6690` and `0.6690`; here they are `0.4917`, `0.5917` and `0.5917`.

## 9. Latency of the fast models (`score-fast`)

`NVIDIA GeForce RTX 3090`, `bfloat16_autocast`, `5` warm-up and `50` timed single pairs (both directions in one batch of two, timed after the text is encoded). The whole stage scored `828` pairs in `51.10 s`.

| Model | Median (ms) | p95 (ms) | Mean (ms) | Timed pairs at or under 100 ms | Peak VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `FactCG-DeBERTa-v3-Large` | `58.97` | `219.24` | `96.64` | `70.0%` | `2,299.41` |
| `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | `87.50` | `219.74` | `106.39` | `54.0%` | `896.05` |

This row has **no latency verdict** (section 11). The medians are under 100 ms, but slower than `MV-117` measured on the same card type (`39.27 ms` and `36.50 ms`, all timed pairs under 100 ms), and here `30 %` and `46 %` of the timed pairs took longer than 100 ms. The card was leased to this stage alone; other projects' CPU jobs were running on the machine at the time. The cause was not investigated, so these figures should not be used as a latency result in either direction.

## 10. Leases, deviations and unload outcomes (D-069, D-081, D-089, D-102, D-123)

**Submission-form deviation (D-123), two commands.** The runbook writes the claims of `build-pairs` and of `score-fast` as one quoted string, `-c "gpu.3090:1 cpu:4"`. `gq` takes one claim for each `-c` and refused that string at submission in the lane's first session (`bad claim syntax`, exit 1, no lease, nothing ran). By the planner's ruling D-123 both commands were submitted as `-c gpu.3090:1 -c cpu:4`. Every other part of each frozen command is unchanged (estimate, note, environment, interpreter, module arguments), and no frozen file was changed. `MV-117`'s `score-fast` was submitted the same way.

**Estimates.** Each frozen estimate was submitted as written and then revised with `gq revise`, as the Step 1 audit required. `build-pairs` took `1 h 52 min`, more than the audit's projected `40` to `90` minutes: the pair mining is single-threaded Python over `3,381,696` cross-section pairs, twice.

| Stage | Lease | Claim | Thread cap | Granted to ended (UTC) | Exit | Outcome and estimate revisions |
| --- | --- | --- | ---: | --- | ---: | --- |
| `verify-freeze` (first session) | `9cda715460` | `cpu:2` | `2` | 2026-12-18 22:49 | `0` | `ok = true`, `files = ["freeze.json"]` |
| `build-pairs`, frozen claim string (first session) | none | refused | — | 22:50:32 to 22:50:34 | `1` | `gq: bad claim syntax`; blocked result, then ruling D-123 |
| `verify-freeze` (second session) | `b713392f85` | `cpu:2` | `2` | 22:59 | `0` | `ok = true`, `files = ["freeze.json"]` |
| `build-pairs` (D-123 form) | `99b8b50bfc` | `gpu.3090:1`, `cpu:4` | `4` | 23:00:08 to 00:52:00 | `0` | `40` documents, `13,015` sentences, `588` pairs. Frozen `15m`; revised to `90m` at grant (audit requirement), `+30m` at 69 min, then `45m` remaining at 88 min after timing the cosine step |
| `generate qwen4_35b` | `de545d1c49` | `llm=qwen4-35b-a3b-iq4` (card c0) | `2` | 00:52:04 to 00:55:07 | `0` | `240` of `240`. Frozen `45m`; revised to `20m` remaining after 18 items |
| unload after it | `97d9a7042f` | same model | — | 00:55:08 to 00:55:09 | `0` | `already unloaded: qwen4-35b-a3b-iq4` |
| `generate qwen38_27b` | `a851c77aad` | `llm=qwen3.8-27b-hq` (card c2) | `2` | 00:52:04 to 00:59:50 | `0` | `240` of `240`. Frozen `60m`; an automatic revision set `72m` remaining because it counted the model load, corrected by hand to `4m` at the measured `49` items a minute |
| unload after it | `1b4dd4eed6` | same model | — | 00:59:50 to 00:59:54 | `0` | `left loaded: 3 leases name qwen3.8-27b-hq` (this unload, this lane's running `verify qwen38_27b`, one queued lease of another project) |
| `verify qwen38_27b` | `219ec8dc1f` | `llm=qwen3.8-27b-hq` (card c2) | `2` | 00:55:13 to 01:19:14 | `0` | `588` of `588`. Frozen `120m`; revised to `52m`, then `30m` remaining. Shared the loaded model with `generate qwen38_27b` until that ended |
| unload after it | `a941feb57a` | same model | — | 01:19:14 | `0` | `left loaded: 2 leases name qwen3.8-27b-hq` (this unload and one queued lease of another project that names the model) |
| `verify qwen4_35b` | `a59ac2f564` | `llm=qwen4-35b-a3b-iq4` (card c0) | `2` | 01:02:11 to 01:11:37 | `0` | `588` of `588`. Frozen `90m`; revised to `15m` while queued (measured rate of this model in `MV-117`), then `36m` remaining by the automatic revision |
| unload after it | `0a0211dc25` | same model | — | 01:11:37 to 01:11:38 | `0` | `already unloaded: qwen4-35b-a3b-iq4` |
| `score-fast` (D-123 form) | `665b1d4694` | `gpu.3090:1`, `cpu:4` | `4` | 01:00:47 to 01:02:10 | `0` | `828` pairs, both polarity controls ok. Frozen `20m`; revised to `8m` |
| `evaluate` | `2c1d89bcba` | `cpu:4` | `4` | 01:19:18 to 01:19:33 | `0` | All four verdicts written, overall and for both strata |

- **Both cards were used.** The two generate arms ran at the same time, one model on each RTX 3090, and so did the two verify arms from 01:02 to 01:11. `build-pairs` and `score-fast` ran on the card that `gq` assigned.
- **Unload outcomes (D-089).** The runbook's conditional unload command ran after each of the four LLM arms, unchanged, and exited `0` each time. `qwen4-35b-a3b-iq4`: the command found nothing to unload both times; `gq status` afterwards listed no such model and showed its card with `0.0 GB` in use, so it was not left loaded. The command cannot tell "not running" from "could not list the running models"; the outcome was therefore checked with `gq status` and not taken from the message alone. `qwen3.8-27b-hq`: left loaded by rule both times, the second time because a queued lease of another project names that model on that card. No model was unloaded by this lane, and none was swapped outside a lease.
- **One lease that ran nothing:** `0b1df8e103` (`cpu:2`), a count-only look at the public inputs for this record, was withdrawn while still queued.
- **Head-bound verification** (freeze check with Step 2 outputs, the row's unit tests, the signal gates, the privacy scan of this record and the full gate) is recorded with its lease ids in the pull request and in the lane result, because this file cannot cite its own commit.

## 11. Differences from the `MV-117` protocol that the frozen record gives no reason for

The Step 1 audit asked that these be listed. They are properties of the frozen design, not choices made in Step 2.

1. **At most `6` pairs of each class for each document, where `MV-117` used `10`.** With `40` documents this gives `240`, `108` and `240` pairs.
2. **A wider set of arms can earn "strong".** `MV-117` let only the cross-model arms clear its bar (the two single judges, the two-judge mean and the two-layer model). Here the set is `deberta_nli_bidir_min`, `fast_rd_ood_oof`, `slow_rd02_2m` and `two_layer_rd_ood_oof`, which adds two fast arms and drops the single judges. Read with `MV-117`'s set, this run would still clear through `two_layer_rd_ood_oof` (a refit arm) and through no zero-shot arm.
3. **No latency verdict.** `MV-117` had one (`under_100ms_per_pair`); this row measures latency and passes no judgment on it. Given section 9, that verdict would have been worth having.
4. Noted by this lane, same kind: the fast-versus-slow rule takes the better of two fast arms where `MV-117` fixed one (`fast_rd_oof`), and the fitted fast model has four features where `MV-117`'s had five (the record states that the fifth, the `MV-84` role feature, is left out; this lane's reading is that it was only ever computed for the private documents).

## 12. Private artifacts (`/work/embed-write/output/public-ood-rd04/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `freeze.json` (Step 1, unchanged) | `21,091` | `a5dec943a3ab0796846af8575d5632a6a32bb1b42736de7a449c6b7dad2b3c08` |
| `fast_scores.npz` | `308,600` | `bea4585fcd40e1a0f7d4147f03992aa445b4e8a0e1a04bb6e04e9a123158a8ef` |
| `generate_summary_qwen38_27b.json` | `623` | `b87148975d60e0b4bbb0a9a33c0f9c839cc19e6bf3fa8c13e845c86286987cd8` |
| `generate_summary_qwen4_35b.json` | `625` | `b43e35ac5c5b4d545ee3aa5884c8fbde14b4eb11ec02e3efedd2d5b622773f88` |
| `generated_qwen38_27b.jsonl` | `128,009` | `0bb9750ffb9c6ec9d591f72abb0615f92ae2ad48f2a7845fe8cafe86aa78c1fa` |
| `generated_qwen4_35b.jsonl` | `130,769` | `aa1e5461fe02be01fe58b65c0f4b8745bce0852472bbe090240a62c9d7274796` |
| `latency_benchmark.json` | `938` | `38148b255c04759860b2b21f8f6ca2b178dd5de7c73febbd3a2deda180d02adf` |
| `ood_bge_vectors.npz` | `57,996,116` | `a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4` |
| `pairs_manifest.json` | `719,917` | `4bb081cee2dc739a74bc507229ea9b0bd4971f6b04e25f6dd3923a8142f5ed51` |
| `rd01_sweep.json` | `8,102` | `adbf72119db3d5425fb5522346f2c7bc48af6454eb32bcb3f6a0c60eceb3990a` |
| `results.json` | `35,126` | `b37b0adb7381ac7094a3166a6a543d86e892ce945c6f9473cb09bb16dc491ac1` |
| `score_fast_summary.json` | `1,907` | `6de5bd43199dbcf48362d96a09831679becf870aca19c437aa80e22c6e9a2f1c` |
| `verify_qwen38_27b.jsonl` | `455,472` | `96c8e649fe828fde9722997631a2995e00b75cee3ab1e7db6626ab5369969707` |
| `verify_qwen4_35b.jsonl` | `475,488` | `835b06f88cbcf169b7f06c794f284494159a657a19f02a5d12b6f47a54169755` |
| `verify_summary_qwen38_27b.json` | `669` | `a851d637d7aa1a23ba8e8248a2dec4255bb794751985661d3a0c437127053600` |
| `verify_summary_qwen4_35b.json` | `672` | `256f4756c9cb11aa0e79c85996d38b9e15c40dc3141d3e64f13b267b687b1ee5` |

## 13. What this does and does not support

- **Supported, with no fitting on public text:** the two-way NLI score separates LLM-paraphrased sentences from natural recap and topical-overlap pairs on `40` public documents about as well as it did on the private discovery documents (ROC-AUC `0.9889` here, `0.9812` there), in arXiv papers and in older prose alike (`0.9922` and `0.9848`). The cross-model LLM judges also rank well (`0.9824` for the two-judge mean) but call `41 %` to `51 %` of the topical-overlap pairs a repetition.
- **Supported only with a refit on public labels:** the figures of `fast_rd_ood_oof` and `two_layer_rd_ood_oof`, every specificity and balanced accuracy of the standalone scores, and the arm that formally earned the fast-versus-slow and stem-versus-prose verdicts.
- **Not supported:** that the models fitted in `MV-117` transfer (they were not applied); anything about telling a recap from a repetition in prose (two documents, `12` pairs, `5` of them the same sentence twice, where no content-based score can tell the classes apart); anything about repetitions a writer makes unintentionally (the positives are paraphrases written by the same two models that later judge them, each judging the other's); any latency claim.
- **Next, by the row:** the planner's D-023 audit of this record. Nothing here changes a gate, a flag or product code.
