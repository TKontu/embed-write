# MV-82 · D-112 zero-shot external validation of audited MV-75, MV-76 & MV-79 on audited MV-78: Step 2 results

> **Disclaimer (D-110, D-112, D-034, D-023):** This is a strictly **LLM-built / provisional** zero-shot external validation evaluating D-023-audited **MV-75** (`ModernBERT-base` `149M`, PR #1514), **MV-76** (`ModernBERT-large` `395M`, PR #1517), and **MV-79** nested-CV calibrated per-mark thresholds (PR #1522) on D-023-audited **MV-78** (`2,404` fresh zero-overlap sentences across `9` non-MV-33 discovery documents, `4` areas, `180` unique sections, `190` stretches; PR #1527; labels of two local language models, `c0.qwen3.8-27b-hq` and `c2.gemma-26b`). It is **NOT** MV-46's final operator-edited scheme, carries **zero expert or operator judgment**, and **decides nothing for MV-33, MV-43, MV-44, or MV-46**. Step 2 performed **`$0.00` USD** cloud spend, **`0`** LLM requests, and **`0`** new training fits.

- **Row & lane:** MV-82 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A453` (2026-12-16), executing frozen Step 1 (`PR #1528`, merge `718d3971cd451bef6db2f75ab0c6623f9aaf0347`, D-034 review `ready-with-nits` `issuecomment-7761885074`).
- **Scope integrity:** Zero modifications to Step 1 freeze files (`freeze.json`, `sections_compat.jsonl`, `table_compat.jsonl` all byte-identical), code (`experiments/d112_mv78_external_eval.py`, `experiments/move_tagger_multi.py`, `experiments/move_tagger_serve.py`), tests, preregistration JSON (`experiments/preregistration/d112_mv78_external_eval.json`), `docs/discovery/d112-mv78-external-eval-r313.md`, `docs/todo*.md`, or prior `output/moves/` directories.
- **Evaluation population & basis:** Strictly out-of-fold zero-shot inference of all `60` selected `MV-75` + `MV-76` checkpoints on `MV-78`'s `180` unique sections (`3,601` total context sentences; `2,404` fresh zero-overlap evaluation sentences across `9` documents and `4` areas; `0` sentence-key overlap with `mv75`/`mv76`; `0` document overlap with `MV-33`; `0` document fold leakage). Metric: Cohen's kappa on agreed LLM-built pairs (plus precision, recall, F1, PR-AUC, ROC-AUC, Brier, ECE-10 for threshold transfer). Reference: LLM-built `MV-78` two-reader consensus.
- **9-document bootstrap granularity note:** Whole-document cluster bootstrap (`2,000` draws; fixed seeds `82100`, `82200`, `82300`, `82400`/`82500`) resamples `9` documents (vs. `24` documents in internal `3x` CV), yielding coarser bootstrap confidence-interval granularity (`fold 2` has `86` sentences across `2` docs; `fold 3` has `646` sentences in `1` doc).

## Pre-Registered Exhaustive Verdicts

| Verdict axis | Outcome | Supporting diagnostics |
| --- | --- | --- |
| `external_generalization` | **`holds_externally`** | `MV-76` `shared__role = 0.7191` (`>= 0.60`), `delta_vs_internal_3x = +0.0279` (`>= -0.05`), `7/7` `PASSING_MARKS >= 0.60` (`>= 5`) |
| `external_backbone_scaling` | **`large_beats_base_externally`** | `MV-76` minus `MV-75` on `shared__role = +0.0658`, 95% CI `[+0.0497, +0.0948]` (`ci_lo > 0.0`) |
| `mv79_threshold_transfer` (`mv75`) | **`thresholds_transfer_safely_with_gain`** | All `7` `PASSING_MARKS` have `delta_ci_hi >= -0.02`; `2` passing marks (`hedged` `[+0.0031, +0.0373]`, `quantified` `[+0.0019, +0.0305]`) have `delta_ci_lo > 0.0` |
| `mv79_threshold_transfer` (`mv76`) | **`thresholds_transfer_safely_with_gain`** | All `7` `PASSING_MARKS` have `delta_ci_hi >= -0.02`; `4` passing marks (`hedged` `[+0.0238, +0.0747]`, `quantified` `[+0.0085, +0.0568]`, `evaluative` `[+0.0084, +0.0453]`, `comparative_or_contrastive` `[+0.0017, +0.0930]`) have `delta_ci_lo > 0.0` |

## External Generalization at `t = 0.50` (`mv75_external` & `mv76_external`)

### `MV-75` (`ModernBERT-base`, `149M`)

| Head | Arm | `N` (docs) | External `kappa` | 95% CI | Internal `3x` `kappa` | `delta_vs_internal_3x` | `MV-78` LLM ceiling | `delta_vs_mv78_llm_ceiling` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `role` | `shared` | 1,694 (9) | `0.6533` | `[0.6013, 0.6741]` | `0.6440` | `+0.0093` | `0.6525` | `+0.0008` |
| `role` | `only:role` | 1,694 (9) | `0.6495` | `[0.5832, 0.6829]` | `0.6388` | `+0.0106` | `0.6525` | `-0.0030` |
| `hedged` | `shared` | 2,314 (9) | `0.7753` | `[0.7225, 0.8616]` | `0.8151` | `-0.0399` | `0.7935` | `-0.0182` |
| `boosted` *(rare)* | `shared` | 2,358 (9) | `0.0000` | `[0.0000, 0.0000]` | `0.0000` | `+0.0000` | `0.4867` | `-0.4867` |
| `cites_source` | `shared` | 2,099 (9) | `0.5841` | `[0.4213, 0.7422]` | `0.7347` | `-0.1506` | `0.5198` | `+0.0643` |
| `quantified` | `shared` | 2,303 (9) | `0.9119` | `[0.8576, 0.9384]` | `0.8849` | `+0.0271` | `0.8679` | `+0.0440` |
| `evaluative` | `shared` | 2,062 (9) | `0.7336` | `[0.6973, 0.7672]` | `0.7426` | `-0.0090` | `0.6478` | `+0.0858` |
| `comparative_or_contrastive` | `shared` | 2,279 (9) | `0.6741` | `[0.5809, 0.7657]` | `0.7100` | `-0.0359` | `0.5923` | `+0.0818` |
| `scope_or_limitation` *(rare)* | `shared` | 2,307 (9) | `0.1262` | `[-0.0171, 0.3122]` | `0.1639` | `-0.0378` | `0.4618` | `-0.3356` |
| `causal_or_explanatory` | `shared` | 2,139 (9) | `0.7884` | `[0.7465, 0.8212]` | `0.7589` | `+0.0296` | `0.7140` | `+0.0744` |
| `signposting_or_metadiscourse` | `shared` | 2,342 (9) | `0.7452` | `[0.6874, 0.7677]` | `0.6936` | `+0.0517` | `0.7682` | `-0.0230` |

### `MV-76` (`ModernBERT-large`, `395M`)

| Head | Arm | `N` (docs) | External `kappa` | 95% CI | Internal `3x` `kappa` | `delta_vs_internal_3x` | `MV-78` LLM ceiling | `delta_vs_mv78_llm_ceiling` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `role` | `shared` | 1,694 (9) | `0.7191` | `[0.6735, 0.7539]` | `0.6911` | `+0.0279` | `0.6525` | `+0.0666` |
| `role` | `only:role` | 1,694 (9) | `0.7158` | `[0.6699, 0.7399]` | `0.7037` | `+0.0122` | `0.6525` | `+0.0633` |
| `hedged` | `shared` | 2,314 (9) | `0.7578` | `[0.6872, 0.8225]` | `0.8132` | `-0.0555` | `0.7935` | `-0.0357` |
| `boosted` *(rare)* | `shared` | 2,358 (9) | `0.0000` | `[0.0000, 0.0000]` | `0.0000` | `+0.0000` | `0.4867` | `-0.4867` |
| `cites_source` | `shared` | 2,099 (9) | `0.6449` | `[0.5109, 0.7986]` | `0.7048` | `-0.0599` | `0.5198` | `+0.1251` |
| `quantified` | `shared` | 2,303 (9) | `0.9046` | `[0.8422, 0.9316]` | `0.8863` | `+0.0183` | `0.8679` | `+0.0367` |
| `evaluative` | `shared` | 2,062 (9) | `0.7245` | `[0.6966, 0.7543]` | `0.7509` | `-0.0264` | `0.6478` | `+0.0767` |
| `comparative_or_contrastive` | `shared` | 2,279 (9) | `0.6926` | `[0.5989, 0.7829]` | `0.7579` | `-0.0653` | `0.5923` | `+0.1003` |
| `scope_or_limitation` *(rare)* | `shared` | 2,307 (9) | `0.1774` | `[0.0458, 0.3884]` | `0.1850` | `-0.0076` | `0.4618` | `-0.2844` |
| `causal_or_explanatory` | `shared` | 2,139 (9) | `0.8238` | `[0.7729, 0.8455]` | `0.7848` | `+0.0390` | `0.7140` | `+0.1098` |
| `signposting_or_metadiscourse` | `shared` | 2,342 (9) | `0.7692` | `[0.6484, 0.8046]` | `0.6817` | `+0.0876` | `0.7682` | `+0.0010` |

### Role Interference `D = shared - only:role` (`N = 1,694`, `9` docs)

| Backbone | Metric | `D` | 95% CI |
| --- | --- | ---: | --- |
| `MV-75` (`ModernBERT-base`) | `D` | `+0.0038` | `[-0.0145, +0.0239]` |
| `MV-75` (`ModernBERT-base`) | `D_without_1` | `+0.0485` | `[+0.0174, +0.1024]` |
| `MV-75` (`ModernBERT-base`) | `D_without_2` | `-0.0139` | `[-0.0200, -0.0040]` |
| `MV-75` (`ModernBERT-base`) | `D_without_3` | `+0.0230` | `[-0.0006, +0.0846]` |
| `MV-76` (`ModernBERT-large`) | `D` | `+0.0032` | `[-0.0211, +0.0257]` |
| `MV-76` (`ModernBERT-large`) | `D_without_1` | `+0.0038` | `[-0.0227, +0.0261]` |
| `MV-76` (`ModernBERT-large`) | `D_without_2` | `-0.0064` | `[-0.0433, +0.0293]` |
| `MV-76` (`ModernBERT-large`) | `D_without_3` | `+0.0031` | `[-0.0146, +0.0194]` |

## Paired External Backbone Scaling (`mv76_vs_mv75_external`: `MV-76` minus `MV-75`)

| Arm & head | `N` (docs) | `MV-75` `kappa` (95% CI) | `MV-76` `kappa` (95% CI) | Paired `delta` | Paired 95% CI |
| --- | ---: | --- | --- | ---: | --- |
| `shared__role` | 1,694 (9) | `0.6533` `[0.5989, 0.6740]` | `0.7191` `[0.6729, 0.7531]` | **`+0.0658`** | `[+0.0497, +0.0948]` |
| `only:role__role` | 1,694 (9) | `0.6495` `[0.5826, 0.6838]` | `0.7158` `[0.6647, 0.7398]` | **`+0.0664`** | `[+0.0440, +0.0987]` |
| `shared__hedged` | 2,314 (9) | `0.7753` `[0.7236, 0.8662]` | `0.7578` `[0.6898, 0.8276]` | `-0.0175` | `[-0.0678, +0.0069]` |
| `shared__boosted` *(rare)* | 2,358 (9) | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `+0.0000` | `[+0.0000, +0.0000]` |
| `shared__cites_source` | 2,099 (9) | `0.5841` `[0.4244, 0.7409]` | `0.6449` `[0.5103, 0.7970]` | **`+0.0608`** | `[+0.0184, +0.0948]` |
| `shared__quantified` | 2,303 (9) | `0.9119` `[0.8570, 0.9400]` | `0.9046` `[0.8394, 0.9329]` | `-0.0074` | `[-0.0253, +0.0036]` |
| `shared__evaluative` | 2,062 (9) | `0.7336` `[0.6926, 0.7686]` | `0.7245` `[0.6953, 0.7537]` | `-0.0092` | `[-0.0593, +0.0309]` |
| `shared__comparative_or_contrastive` | 2,279 (9) | `0.6741` `[0.5866, 0.7593]` | `0.6926` `[0.6000, 0.7868]` | `+0.0185` | `[-0.0719, +0.0615]` |
| `shared__scope_or_limitation` *(rare)* | 2,307 (9) | `0.1262` `[-0.0180, 0.3110]` | `0.1774` `[0.0451, 0.3935]` | `+0.0512` | `[-0.0626, +0.2877]` |
| `shared__causal_or_explanatory` | 2,139 (9) | `0.7884` `[0.7444, 0.8212]` | `0.8238` `[0.7740, 0.8457]` | **`+0.0353`** | `[+0.0061, +0.0575]` |
| `shared__signposting_or_metadiscourse` | 2,342 (9) | `0.7452` `[0.6938, 0.7688]` | `0.7692` `[0.6596, 0.8052]` | `+0.0240` | `[-0.0487, +0.0513]` |

## `MV-79` Threshold Transfer (`mv79_threshold_transfer`)

### `MV-75` (`ModernBERT-base`) — Verdict: `thresholds_transfer_safely_with_gain`

| Mark | `N` (`yes`) | `kappa_050` (95% CI) | `kappa_mv79` (95% CI) | Paired `delta` (95% CI) | `0.50` P / R / F1 (`tp`/`fp`/`fn`) | `MV-79` P / R / F1 (`tp`/`fp`/`fn`) | PR-AUC | ROC-AUC | Brier | ECE-10 |
| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `hedged` | 2,314 (172) | `0.7753` `[0.7241, 0.8725]` | `0.7996` `[0.7506, 0.8758]` | **`+0.0244`** `[+0.0031, +0.0373]` | `0.9508 / 0.6744 / 0.7891` (`116/6/56`) | `0.9130 / 0.7326 / 0.8129` (`126/12/46`) | `0.9003` | `0.9850` | `0.0210` | `0.0159` |
| `boosted` *(rare)* | 2,358 (18) | `0.0000` `[0.0000, 0.0000]` | `0.4416` `[0.2836, 0.5981]` | **`+0.4416`** `[+0.2836, +0.5981]` | `0.0000 / 0.0000 / 0.0000` (`0/0/18`) | `0.6667 / 0.3333 / 0.4444` (`6/3/12`) | `0.4507` | `0.9612` | `0.0067` | `0.0063` |
| `cites_source` | 2,099 (212) | `0.5841` `[0.4275, 0.7404]` | `0.6205` `[0.4564, 0.7842]` | `+0.0364` `[-0.0116, +0.0545]` | `0.9074 / 0.4623 / 0.6125` (`98/10/114`) | `0.8790 / 0.5142 / 0.6488` (`109/15/103`) | `0.8033` | `0.9545` | `0.0452` | `0.0373` |
| `quantified` | 2,303 (414) | `0.9119` `[0.8568, 0.9391]` | `0.9226` `[0.8749, 0.9526]` | **`+0.0106`** `[+0.0019, +0.0305]` | `0.9660 / 0.8913 / 0.9271` (`369/13/45`) | `0.9502 / 0.9227 / 0.9363` (`382/20/32`) | `0.9798` | `0.9938` | `0.0192` | `0.0134` |
| `evaluative` | 2,062 (457) | `0.7336` `[0.6954, 0.7695]` | `0.7683` `[0.7265, 0.8023]` | `+0.0347` `[-0.0026, +0.0681]` | `0.9204 / 0.6827 / 0.7839` (`312/27/145`) | `0.8617 / 0.7768 / 0.8170` (`355/57/102`) | `0.9086` | `0.9640` | `0.0615` | `0.0419` |
| `comparative_or_contrastive` | 2,279 (96) | `0.6741` `[0.5809, 0.7621]` | `0.7072` `[0.6099, 0.8060]` | `+0.0331` `[-0.0070, +0.0627]` | `0.9286 / 0.5417 / 0.6842` (`52/4/44`) | `0.9048 / 0.5938 / 0.7170` (`57/6/39`) | `0.8253` | `0.9792` | `0.0172` | `0.0150` |
| `scope_or_limitation` *(rare)* | 2,307 (39) | `0.1262` `[-0.0167, 0.3122]` | `0.1220` `[0.0321, 0.2139]` | `-0.0041` `[-0.1137, +0.1111]` | `0.1071 / 0.2308 / 0.1463` (`9/75/30`) | `0.0842 / 0.6154 / 0.1481` (`24/261/15`) | `0.1061` | `0.8763` | `0.0339` | `0.0414` |
| `causal_or_explanatory` | 2,139 (449) | `0.7884` `[0.7457, 0.8223]` | `0.7958` `[0.7627, 0.8200]` | `+0.0073` `[-0.0025, +0.0169]` | `0.9008 / 0.7684 / 0.8293` (`345/38/104`) | `0.8702 / 0.8062 / 0.8370` (`362/54/87`) | `0.9296` | `0.9749` | `0.0484` | `0.0237` |
| `signposting_or_metadiscourse` | 2,342 (107) | `0.7452` `[0.6948, 0.7674]` | `0.8280` `[0.6965, 0.8771]` | `+0.0828` `[-0.0077, +0.1253]` | `0.9706 / 0.6168 / 0.7543` (`66/2/41`) | `0.9310 / 0.7570 / 0.8351` (`81/6/26`) | `0.8540` | `0.9643` | `0.0145` | `0.0140` |

### `MV-76` (`ModernBERT-large`) — Verdict: `thresholds_transfer_safely_with_gain`

| Mark | `N` (`yes`) | `kappa_050` (95% CI) | `kappa_mv79` (95% CI) | Paired `delta` (95% CI) | `0.50` P / R / F1 (`tp`/`fp`/`fn`) | `MV-79` P / R / F1 (`tp`/`fp`/`fn`) | PR-AUC | ROC-AUC | Brier | ECE-10 |
| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `hedged` | 2,314 (172) | `0.7578` `[0.6955, 0.8246]` | `0.8025` `[0.7512, 0.8629]` | **`+0.0448`** `[+0.0238, +0.0747]` | `0.9492 / 0.6512 / 0.7724` (`112/6/60`) | `0.9197 / 0.7326 / 0.8155` (`126/11/46`) | `0.8991` | `0.9784` | `0.0216` | `0.0184` |
| `boosted` *(rare)* | 2,358 (18) | `0.0000` `[0.0000, 0.0000]` | `0.1988` `[0.0000, 0.3983]` | `+0.1988` `[+0.0000, +0.3983]` | `0.0000 / 0.0000 / 0.0000` (`0/0/18`) | `1.0000 / 0.1111 / 0.2000` (`2/0/16`) | `0.3936` | `0.9257` | `0.0072` | `0.0066` |
| `cites_source` | 2,099 (212) | `0.6449` `[0.5095, 0.7996]` | `0.7581` `[0.6555, 0.8615]` | `+0.1132` `[-0.0612, +0.1554]` | `0.9328 / 0.5236 / 0.6707` (`111/8/101`) | `0.8378 / 0.7311 / 0.7809` (`155/30/57`) | `0.8344` | `0.9544` | `0.0399` | `0.0341` |
| `quantified` | 2,303 (414) | `0.9046` `[0.8384, 0.9319]` | `0.9254` `[0.8891, 0.9434]` | **`+0.0208`** `[+0.0085, +0.0568]` | `0.9783 / 0.8696 / 0.9207` (`360/8/54`) | `0.9550 / 0.9227 / 0.9386` (`382/18/32`) | `0.9784` | `0.9923` | `0.0199` | `0.0173` |
| `evaluative` | 2,062 (457) | `0.7245` `[0.6955, 0.7538]` | `0.7506` `[0.7101, 0.7909]` | **`+0.0261`** `[+0.0084, +0.0453]` | `0.9017 / 0.6827 / 0.7771` (`312/34/145`) | `0.8715 / 0.7418 / 0.8014` (`339/50/118`) | `0.9002` | `0.9639` | `0.0637` | `0.0410` |
| `comparative_or_contrastive` | 2,279 (96) | `0.6926` `[0.6002, 0.7917]` | `0.7364` `[0.6270, 0.8252]` | **`+0.0438`** `[+0.0017, +0.0930]` | `0.9636 / 0.5521 / 0.7020` (`53/2/43`) | `0.9231 / 0.6250 / 0.7453` (`60/5/36`) | `0.8412` | `0.9793` | `0.0162` | `0.0143` |
| `scope_or_limitation` *(rare)* | 2,307 (39) | `0.1774` `[0.0465, 0.3900]` | `0.1496` `[0.0490, 0.2768]` | `-0.0278` `[-0.1553, +0.0201]` | `0.1398 / 0.3333 / 0.1970` (`13/80/26`) | `0.1028 / 0.5641 / 0.1739` (`22/192/17`) | `0.1818` | `0.8766` | `0.0341` | `0.0450` |
| `causal_or_explanatory` | 2,139 (449) | `0.8238` `[0.7804, 0.8454]` | `0.8357` `[0.8047, 0.8506]` | `+0.0119` `[-0.0028, +0.0319]` | `0.9231 / 0.8018 / 0.8582` (`360/30/89`) | `0.8758 / 0.8641 / 0.8700` (`388/55/61`) | `0.9454` | `0.9800` | `0.0418` | `0.0157` |
| `signposting_or_metadiscourse` | 2,342 (107) | `0.7692` `[0.6581, 0.8052]` | `0.7807` `[0.6615, 0.8427]` | `+0.0115` `[-0.0607, +0.0455]` | `0.9589 / 0.6542 / 0.7778` (`70/3/37`) | `0.9036 / 0.7009 / 0.7895` (`75/8/32`) | `0.8507` | `0.9741` | `0.0156` | `0.0152` |

## Key Observations

1. **Zero-shot external generalization holds cleanly (`holds_externally`):** On completely unseen `MV-78` sentences (`2,404` eval sentences, `9` non-MV-33 documents), `MV-76` (`ModernBERT-large`) achieves `shared__role = 0.7191` (`+0.0279` vs. internal `3x` CV `0.6911`, `+0.0666` above the `MV-78` two-LLM ceiling `0.6525`) and passes `>= 0.60` at `t = 0.50` on all `7/7` non-rare marks (`quantified 0.9046`, `causal_or_explanatory 0.8238`, `signposting_or_metadiscourse 0.7692`, `hedged 0.7578`, `evaluative 0.7245`, `comparative_or_contrastive 0.6926`, `cites_source 0.6449`). Role interference remains near zero (`D = +0.0032`, 95% CI `[-0.0211, +0.0257]` for `MV-76`; `D = +0.0038`, 95% CI `[-0.0145, +0.0239]` for `MV-75`).
2. **External backbone scaling replicates internal CV (`large_beats_base_externally`):** `ModernBERT-large` beats `ModernBERT-base` externally on `shared__role` by `+0.0658` (`[+0.0497, +0.0948]`), on `only:role__role` by `+0.0664` (`[+0.0440, +0.0987]`), on `cites_source` by `+0.0608` (`[+0.0184, +0.0948]`), and on `causal_or_explanatory` by `+0.0353` (`[+0.0061, +0.0575]`).
3. **`MV-79` thresholds transfer safely with real external gains on both backbones (`thresholds_transfer_safely_with_gain`):** Every one of the `7` non-rare `PASSING_MARKS` improves in point-estimate kappa on both `MV-75` and `MV-76`, with `0` regressions; `MV-76` shows strictly positive 95% CIs on `4/7` passing marks (`hedged`, `quantified`, `evaluative`, `comparative_or_contrastive`) and lifts `cites_source` from `0.6449` to `0.7581` (`+0.1132`). Rare marks remain threshold/class-imbalance limited (`boosted` lifts from `0.0000` to `0.4416` on `MV-75` and `0.1988` on `MV-76`; `scope_or_limitation` stays weak at `0.1220` / `0.1496` despite `ROC-AUC ~0.876`, motivating `MV-80`/`MV-81` rare-mark `pos_weight` training).

## Inference Runtime, VRAM & Compute Leases (D-069, D-081)

- **Inference details (`score_meta.json`):** `n_eval_sentences = 2,404`, `n_total_section_sentences = 3,601`, `60` selected checkpoints (`30` `mv75` + `30` `mv76`), card `NVIDIA GeForce RTX 3090`, precision `bfloat16 autocast` (both `mv75` and `mv76`), inference duration `321.749 s` (`6m24s` total lease wall time including freeze verification), peak PyTorch VRAM `1,594.99 MB` (`gq` observed `2.0 / 8.0 GB` claimed).

| Step | Lease ID | Claim | Thread cap | Wall time | Exit | Outcome |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Step 2 `verify-freeze` | `e8a52e0226` | `cpu:2` (`-e 10m`) | 2 | `46s` | 0 | `ok = true`, `60` checkpoints pinned, strictly `3` Step 1 files verified |
| Step 2 `score` (`/work/embed-write-train/venv/bin/python`) | `cee72093d7` | `gpu.3090:8GB`, `cpu:2` (`-e 12m`) | 2 | `6m24s` | 0 | `complete = true`, `321.749 s` inference, `1,594.99 MB` peak VRAM, `0` fits, `$0.00` USD |
| Step 2 `evaluate` | `0c99f310df` | `cpu:4` (`-e 8m`) | 4 | `2m43s` | 0 | `complete = true`, `2,000` bootstrap draws (`9` docs), all 3 verdicts computed |

## Complete SHA-256 Manifest

- **Step 1 private freeze files (byte-identical, `/work/embed-write/output/moves/mv82-r313/`):**
  - `freeze.json`: `85f9e694a76ae749c2cd09fe63581c640a09bd1bc93e10ad18b9d1b655f69502`
  - `sections_compat.jsonl`: `0713f83eae616676ec4898b8b8316515c8a7ff82df21eca08aad1d4e1b8e3f4a`
  - `table_compat.jsonl`: `a41161dab2cbafca804bdf92a86e890392622aa3aa7f45abe0ec5dc1d04003db`
- **Step 2 private outputs (`/work/embed-write/output/moves/mv82-r313/`):**
  - `mv75_predictions.npz`: `79724a71be9cb24fa427aacf2f5b3cc014eaaeb049d7c0cb82506a1dca9b80c0`
  - `mv76_predictions.npz`: `fed53b05fb4c1233dd35c80a2017bdf0c6f1b3d45cd67da71179a89633df21f9`
  - `score_meta.json`: `349e8b0dbd52f17aac26a4490d3c82a35a73a674f80cf98e83d767875bb58b67`
  - `eval_results.json`: `1f2d10bb8afa87aa1d75ddc41d40c9a75007a0678396255cb10963b19962c25a`
- **Tracked preregistration & code (unmodified):**
  - `experiments/preregistration/d112_mv78_external_eval.json`: `4631f98b6d8f48a7cec0988e954e28d67dc9ae497f3611c7f64c10a7c34e6c37`
  - `experiments/d112_mv78_external_eval.py`: `6b4fc7f36a6fce1a04930402cf09fcd06ee0447737b924528b06b0367dc8ce7d`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/moves_inventory.py`: `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487`

## Residuals & Scope Boundaries

- **Unwired by design:** `experiments/d112_mv78_external_eval.py` remains CLI-only and unwired in product code until MV-46 / G-01 / G-04 pass.
- **9-document cluster granularity:** Whole-document bootstrap resamples `9` documents (coarser CI granularity than `24`-doc `3x` CV; `fold 2` has `86` sentences across `2` docs and `fold 3` has `646` sentences in `1` doc).
- **Provisional / LLM-built (D-110):** Evaluates against LLM-built two-reader `MV-78` consensus only; carries zero expert/operator judgment and decides nothing for MV-33, MV-43, MV-44, or MV-46.
- **Audit pending (D-023):** Requires independent clean-room audit on this Step 2 PR before reconciling `docs/todo*.md`.
