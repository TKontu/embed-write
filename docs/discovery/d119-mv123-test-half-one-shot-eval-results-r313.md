# MV-123 · D-119 / D-172 / D-190 one-shot evaluation on the locked `test_half`: Step 2 results

> **Basis and caveat disclaimer (D-034, D-110, D-112, D-119, D-159, D-161, D-172, D-190):** Strictly **LLM-built and provisional**. The reference labels are the agreement of two local language models (`c0.gemma-26b` and `c2.qwen3.8-27b-hq`, `$0.00` USD cloud spend); **no expert or operator judged a label**. Nothing here is a gate pass or decides anything for MV-33, MV-43, MV-44, or MV-46. The harness (`experiments/d119_mv123_test_half_one_shot_eval.py`) is **unwired by design**; **no flag, gate, or default was changed**. `test_half` was never used to train or calibrate MV-135, but **it is not an unread half**: MV-42 had two cloud models label `2,502` of its sentences, and MV-63 diagnosed those readings when the D-112 schemes were written. **The three populations differ:** MV-135 step 2's figures are cross-validated on 24 private discovery documents (means of 3 seeds); MV-141's are from this single production checkpoint on 40 public OOD-01 documents; these are from the same checkpoint on the 29-document private `test_half`. A difference between them is not a measured gain or loss. **No corpus text, sentence, heading, or corpus document ID appears in this record.**

- **Row and lane:** MV-123 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A712` (2026-12-23), authorized by operator ruling **D-190** (Option B, `PR #1789`), pinned base `0483dee6fe7a5666985fabda5bb58f08a0f789a7`.
- **Frozen runbook:** `docs/discovery/d119-mv123-test-half-one-shot-eval-r313.md` (freeze v4, `freeze_sha256`: `61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6`).
- **Evaluated bundle (MV-135 production serve bundle, MV-141 cleared):** `output/moves/mv135p-r313/bundle/` (`bundle_sha256`: `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`), `9/9` heads (`role` + `7` kept D-112 v3 marks + `states_own_conclusion`), frozen `role_accept_tau = 0.7301686230853879` (`T = 1.7187544612595582`).
- **Cost and compute:** `$0.00` USD; all heavy steps ran locally under `gq` leases (D-069, D-081, D-089, D-102) with both 3090s stocked in parallel during labelling and both models unloaded on exit.
- **Next step:** Independent D-023 clean-room audit before any downstream decision.

## Verdicts (always quoted with `read_sentences_score_higher`)

The three frozen verdicts read `primary` (`n = 2,074` planned sentences across `29` documents; `1,348` agreed roles, `97.35 %` dual-reader coverage, `0` isolation violations). The `unread_verdicts` block applies the same rules without the `1,000`-sentence floor to `unread_by_mv42` (`n = 677` planned sentences across `14` documents; `451` agreed roles). **No summary reads `unread_verdicts`**; they stand beside `primary` with their sentence count.

| Verdict block | `reader_agreement_verdict` | `role_verdict` | `marks_verdict` | `read_sentences_score_higher` | Agreed roles (`n`) |
| --- | --- | --- | --- | --- | ---: |
| **`primary`** (official) | `ood_teachers_reliable` | `strong_ood_generalization` | `all_7_passing_marks_generalize` | **`false`** | 1348 |
| `unread_by_mv42` (`unread_verdicts`; no summary reads) | `ood_teachers_reliable` | `strong_ood_generalization` | `all_7_passing_marks_generalize` | **`false`** | 451 |

- **Verdict-basis metrics (`primary`, `read_sentences_score_higher: false`):** `document_overlap = 0`, `section_overlap = 0`, `unit_overlap = 0` (`353` MV-135 training units, `29` `test_half` documents, `i9_violations = 0`), `reader_coverage = 0.9735` (`>= 0.95`), `n_agreed_roles = 1,348` (`>= 1,000`), `reader_role_kappa = 0.6082` (95 % CI lower end `0.5615 >= 0.50`), `outside_rate = 0.0359` (`<= 0.15`), `role_kappa = 0.7460` (95 % CI lower end `0.7008 >= 0.60`), and all `7` kept `PASSING_MARKS` exceed `0.60` kappa at threshold `0.50` (range `0.7738`–`0.9212`; `states_own_conclusion` = `0.7953`).
- **Verdict-basis metrics (`unread_by_mv42`, `read_sentences_score_higher: false`; no summary reads):** `reader_coverage = 0.9735`, `n_agreed_roles = 451`, `reader_role_kappa = 0.6024` (95 % CI lower end `0.5210`), `outside_rate = 0.0281`, `role_kappa = 0.7908` (95 % CI lower end `0.7239`), and all `7` kept `PASSING_MARKS` exceed `0.60` kappa at threshold `0.50` (range `0.6911`–`0.9267`; `states_own_conclusion` = `0.7684`).
- **Terminology note:** The verdict strings (`ood_teachers_reliable`, `strong_ood_generalization`, `all_7_passing_marks_generalize`) are OOD-01's frozen rule names; `test_half` is the same private corpus, not another domain.

## `read_minus_unread` contrast (`MV-42` exposure check)

Both contrasts come from the same `2,000` whole-document bootstrap draws of `primary`. `read_sentences_score_higher` is `true` if the lower end of either contrast's `95 %` interval is above `0`, `null` if not `true` and an interval could not be computed, else `false`. Differences under about `0.06` cannot be seen, so `false` does not prove there is none; `202` of the `677` `unread_by_mv42` sentences stood inside sections shown to MV-42 as context.

| Contrast (`read_by_mv42` minus `unread_by_mv42`) | `read` | `unread` | Difference | 95 % CI | Valid draws | Skipped draws | Seed |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Model `role` kappa | 0.7218 | 0.7908 | -0.0690 | [-0.1321, 0.0000] | 2000 | 0 | `123170` |
| Reader-to-reader `role` kappa | 0.6090 | 0.6024 | +0.0066 | [-0.0738, 0.0974] | 2000 | 0 | `123171` |

- **`read_sentences_score_higher`:** **`false`** (neither CI lower bound is above `0`; in fact, model `role` kappa is numerically higher on `unread_by_mv42` than on `read_by_mv42`, `0.7908` vs `0.7218`, difference `-0.0690`, 95 % CI `[-0.1321, +0.0000]`).

## Corpus counts, isolation, left-out sections, cautions, and failed chunks

| Quantity | Value |
| --- | ---: |
| Documents in `test_half` | 29 |
| Sections total | 603 |
| Sections left out before planning (total) | 0 |
| Sections left out for prompt length (`> 90,000` B) | 0 |
| Sections left out for encoder length (`> 2,048` tokens) | 0 |
| Sections left out for tokenizer refusal | 0 |
| Sections left out for training-unit match | 0 |
| Sections unreadable / missing / sentence-count mismatch | 0 |
| Sections left out by `predict` (non-finite probabilities) | 0 |
| Sentences left out by `predict` (non-finite probabilities) | 0 |
| Planned stretches | 134 |
| Planned sentences (`primary`) | 2074 |
| Relabel subset sentences | 209 |
| Planned sentences labelled by MV-42 (`read_by_mv42`) | 1397 |
| Planned sentences not labelled by MV-42 (`unread_by_mv42`) | 677 |
| Unread sentences inside sections shown to MV-42 as context | 202 |
| Documents with fewer than 84 planned sentences (kept in) | 11 |
| Documents without a planned sentence | 0 |
| Documents overlapping MV-33 | 3 |
| Longest role prompt (bytes; bound `90,000`) | 56689 |
| Longest mark prompt (bytes) | 10181 |

- **Isolation:** `document_overlap = 0`, `section_overlap = 0`, `unit_overlap = 0` (checked against `353` MV-135 training units), `i9_violations = 0`.
- **Cautions:** `share_of_sections_left_out = 0.0000`, `over_10_percent_of_sections_left_out = false`, `documents_without_a_section = 0`, `read_sentences_score_higher = false`.
- **Failed chunks (after `3` counted attempts, `0` uncounted outages):** `label A`: `1` (`no full answer in the reply`), `relabel A`: `0`, `label B`: `5` (`no full answer in the reply`), `relabel B`: `0`. Combined dual-reader sentence coverage on `primary` is `97.35 %` (`0.9735 >= 0.95`).

## Summary across all 5 populations (`role`, reader agreement, and role cutoff)

Frozen role cutoff from MV-135 production bundle: `role_accept_tau = 0.7302` (`0.7301686230853879`), `T = 1.7188` (`1.7187544612595582`). Reference values beside (different populations, not a measured gain/loss): MV-135 nested OOF `coverage = 0.5203`, `error_accepted = 0.1032`; MV-141 public OOD-01 `role_kappa = 0.7233`, `error = 0.2339`, `coverage_agreed = 0.5050`, `error_accepted = 0.0781`. MV-90 error bar for `role`: `0.30`.

| Population | Docs | Planned | Reader cov | Reader role κ [95 % CI] | Outside | Agreed roles | Model role κ [95 % CI] | Model role err [95 % CI] | ≤ 0.30 | Cutoff cov [95 % CI] | Cutoff err [95 % CI] | Cutoff cov (all) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- | :---: | --- | --- | ---: |
| `primary` | 29 | 2074 | 0.9735 | 0.6082 [0.5615, 0.6534] | 0.0359 | 1348 | 0.7460 [0.7008, 0.7888] | 0.2107 [0.1740, 0.2498] | yes | 0.5408 [0.4970, 0.5869] | 0.0645 [0.0434, 0.0900] | 0.4402 |
| `unread_by_mv42` | 14 | 677 | 0.9970 | 0.6024 [0.5210, 0.6800] | 0.0281 | 451 | 0.7908 [0.7239, 0.8419] | 0.1685 [0.1232, 0.2288] | yes | 0.5787 [0.4883, 0.6460] | 0.0575 [0.0382, 0.0833] | 0.4860 |
| `read_by_mv42` | 28 | 1397 | 0.9621 | 0.6090 [0.5626, 0.6540] | 0.0398 | 897 | 0.7218 [0.6762, 0.7667] | 0.2319 [0.1946, 0.2692] | yes | 0.5217 [0.4818, 0.5662] | 0.0684 [0.0384, 0.1002] | 0.4180 |
| `primary_without_mv33_documents` | 26 | 1892 | 0.9709 | 0.6045 [0.5544, 0.6546] | 0.0386 | 1222 | 0.7575 [0.7105, 0.8000] | 0.2005 [0.1645, 0.2397] | yes | 0.5507 [0.5035, 0.5998] | 0.0609 [0.0393, 0.0873] | 0.4461 |
| `unread_by_mv42_without_mv33_documents` | 13 | 646 | 0.9969 | 0.6054 [0.5200, 0.6873] | 0.0280 | 432 | 0.7992 [0.7295, 0.8501] | 0.1620 [0.1127, 0.2185] | yes | 0.5880 [0.5029, 0.6561] | 0.0551 [0.0351, 0.0808] | 0.4954 |

## All 9 heads on `primary` (`n = 2,074`, `29` documents)

MV-90 error bars: `role <= 0.30`, marks `<= 0.10`. The `7` kept `PASSING_MARKS` (`hedged` through `signposting_or_metadiscourse`) govern `marks_verdict` at threshold `0.50`; `states_own_conclusion` (8th trained mark, `shown: true`) is reported with the same metrics and thresholds. Reference columns (`MV-135` 24-doc 3-seed CV kappa, `MV-141` 40-doc public OOD-01 kappa) come from different populations and are not a measured gain or loss.

| Head | Agreed (`n`) | Pos (`n`) | Reader κ | Bundle thr | κ @ 0.50 [95 % CI] | Err @ 0.50 [95 % CI] | ≤ bar | κ @ thr [95 % CI] | Err @ thr [95 % CI] | ≤ bar | PR-AUC | ROC-AUC | MV-135 κ | MV-141 κ |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: | --- | --- | :---: | ---: | ---: | ---: | ---: |
| `role` | 1348 | — | 0.6082 | `τ=0.7302` | 0.7460 [0.7008, 0.7888] | 0.2107 [0.1740, 0.2498] | yes | — | — | — | — | — | — | 0.7233 |
| `hedged` | 1907 | 232 | 0.7757 | 0.400 | 0.9212 [0.8827, 0.9518] | 0.0168 [0.0118, 0.0216] | yes | 0.9169 [0.8836, 0.9450] | 0.0178 [0.0134, 0.0221] | yes | 0.9704 | 0.9944 | 0.8769 | 0.9217 |
| `cites_source` | 1933 | 142 | 0.7450 | 0.450 | 0.8583 [0.8120, 0.8969] | 0.0181 [0.0119, 0.0251] | yes | 0.8512 [0.8030, 0.8916] | 0.0191 [0.0125, 0.0266] | yes | 0.9306 | 0.9841 | 0.7691 | 0.9063 |
| `quantified` | 1928 | 277 | 0.8325 | 0.425 | 0.9182 [0.8814, 0.9547] | 0.0197 [0.0102, 0.0309] | yes | 0.9275 [0.8955, 0.9602] | 0.0176 [0.0086, 0.0279] | yes | 0.9793 | 0.9960 | 0.9256 | 0.8559 |
| `evaluative` | 1734 | 322 | 0.6095 | 0.375 | 0.8040 [0.7570, 0.8462] | 0.0559 [0.0405, 0.0728] | yes | 0.8233 [0.7790, 0.8600] | 0.0525 [0.0373, 0.0690] | yes | 0.9263 | 0.9801 | 0.8021 | 0.8114 |
| `comparative_or_contrastive` | 1889 | 99 | 0.5738 | 0.375 | 0.7738 [0.7073, 0.8368] | 0.0206 [0.0145, 0.0266] | yes | 0.7784 [0.7151, 0.8369] | 0.0206 [0.0146, 0.0270] | yes | 0.8720 | 0.9847 | 0.7919 | 0.8080 |
| `causal_or_explanatory` | 1777 | 328 | 0.6654 | 0.400 | 0.7762 [0.7255, 0.8202] | 0.0681 [0.0530, 0.0839] | yes | 0.7899 [0.7431, 0.8356] | 0.0658 [0.0513, 0.0812] | yes | 0.9120 | 0.9748 | 0.8394 | 0.7575 |
| `signposting_or_metadiscourse` | 1957 | 142 | 0.8044 | 0.375 | 0.7856 [0.6521, 0.8777] | 0.0271 [0.0160, 0.0419] | yes | 0.7973 [0.6840, 0.8812] | 0.0266 [0.0152, 0.0397] | yes | 0.8791 | 0.9847 | 0.7696 | 0.8443 |
| `states_own_conclusion` | 1701 | 687 | 0.6887 | 0.450 | 0.7953 [0.7523, 0.8304] | 0.0988 [0.0798, 0.1193] | yes | 0.7924 [0.7453, 0.8326] | 0.1005 [0.0786, 0.1232] | no | 0.9509 | 0.9652 | 0.8162 | 0.8291 |

- Note on MV-90 error bar (`0.10`) for `states_own_conclusion`: at threshold `0.50`, `error_050 = 0.0988` (95 % CI `[0.0798, 0.1193]`, within `0.10`); at bundle threshold `0.450`, `error_threshold = 0.1005` (95 % CI `[0.0786, 0.1232]`, `0.0005` above `0.10`). All `7` kept `PASSING_MARKS` are well below `0.10` at both `0.50` and bundle thresholds (`0.0168`–`0.0681`).

## Calibration (`NLL` and `ECE`, raw vs with bundle temperatures)

Temperatures were fitted on MV-135 out-of-fold predictions and frozen in `calibration.json`; none were fitted on `test_half`.

### `primary` (`n = 2,074`, `29` documents)

| Head | Raw NLL | Temp NLL | Raw ECE | Temp ECE |
| --- | ---: | ---: | ---: | ---: |
| `role` | 0.6740 | 0.6318 | 0.0621 | 0.0573 |
| `hedged` | 0.0546 | 0.0548 | 0.0037 | 0.0062 |
| `cites_source` | 0.0624 | 0.0604 | 0.0080 | 0.0055 |
| `quantified` | 0.0591 | 0.0576 | 0.0083 | 0.0041 |
| `evaluative` | 0.1442 | 0.1388 | 0.0183 | 0.0077 |
| `comparative_or_contrastive` | 0.0602 | 0.0572 | 0.0095 | 0.0044 |
| `causal_or_explanatory` | 0.1664 | 0.1564 | 0.0262 | 0.0130 |
| `signposting_or_metadiscourse` | 0.0834 | 0.0744 | 0.0144 | 0.0065 |
| `states_own_conclusion` | 0.2512 | 0.2350 | 0.0333 | 0.0121 |

## Other 4 populations: all 8 marks and calibration

### `unread_by_mv42` (`n = 677`, `14` documents)

Planned sentences not labelled by MV-42 (`unread_verdicts`; no floor, no summary reads them).

| Mark | Agreed (`n`) | Pos (`n`) | Reader κ | Thr | κ @ 0.50 [95 % CI] | Err @ 0.50 [95 % CI] | ≤ 0.10 | κ @ thr [95 % CI] | Err @ thr [95 % CI] | ≤ 0.10 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: | --- | --- | :---: | ---: | ---: |
| `hedged` | 641 | 59 | 0.7492 | 0.400 | 0.9179 [0.8572, 0.9654] | 0.0140 [0.0064, 0.0212] | yes | 0.9011 [0.8404, 0.9534] | 0.0172 [0.0084, 0.0250] | yes | 0.9766 | 0.9979 |
| `cites_source` | 641 | 39 | 0.6706 | 0.450 | 0.8159 [0.6561, 0.8717] | 0.0203 [0.0124, 0.0293] | yes | 0.8042 [0.6521, 0.8602] | 0.0218 [0.0154, 0.0308] | yes | 0.8975 | 0.9716 |
| `quantified` | 645 | 130 | 0.8684 | 0.425 | 0.9267 [0.8937, 0.9660] | 0.0233 [0.0090, 0.0374] | yes | 0.9422 [0.9045, 0.9793] | 0.0186 [0.0053, 0.0335] | yes | 0.9812 | 0.9943 |
| `evaluative` | 587 | 76 | 0.5630 | 0.375 | 0.8719 [0.7933, 0.9257] | 0.0273 [0.0143, 0.0424] | yes | 0.8693 [0.7597, 0.9350] | 0.0290 [0.0138, 0.0509] | yes | 0.9363 | 0.9911 |
| `comparative_or_contrastive` | 646 | 31 | 0.6601 | 0.375 | 0.6911 [0.4877, 0.8287] | 0.0248 [0.0139, 0.0376] | yes | 0.7154 [0.5165, 0.8399] | 0.0232 [0.0136, 0.0345] | yes | 0.8635 | 0.9853 |
| `causal_or_explanatory` | 592 | 78 | 0.5915 | 0.400 | 0.7677 [0.6867, 0.8264] | 0.0557 [0.0391, 0.0771] | yes | 0.7942 [0.7019, 0.8545] | 0.0507 [0.0346, 0.0713] | yes | 0.8875 | 0.9793 |
| `signposting_or_metadiscourse` | 663 | 60 | 0.8993 | 0.375 | 0.9055 [0.8085, 0.9584] | 0.0151 [0.0049, 0.0272] | yes | 0.8800 [0.7737, 0.9440] | 0.0196 [0.0081, 0.0344] | yes | 0.9618 | 0.9918 |
| `states_own_conclusion` | 567 | 143 | 0.6343 | 0.450 | 0.7684 [0.7089, 0.8122] | 0.0882 [0.0645, 0.1184] | yes | 0.7572 [0.6763, 0.8173] | 0.0935 [0.0628, 0.1372] | yes | 0.9070 | 0.9620 |

| Head | Raw NLL | Temp NLL | Raw ECE | Temp ECE |
| --- | ---: | ---: | ---: | ---: |
| `role` | 0.5041 | 0.5164 | 0.0449 | 0.0815 |
| `hedged` | 0.0372 | 0.0403 | 0.0080 | 0.0088 |
| `cites_source` | 0.0665 | 0.0641 | 0.0120 | 0.0068 |
| `quantified` | 0.0784 | 0.0760 | 0.0157 | 0.0111 |
| `evaluative` | 0.0835 | 0.0847 | 0.0110 | 0.0171 |
| `comparative_or_contrastive` | 0.0622 | 0.0587 | 0.0136 | 0.0107 |
| `causal_or_explanatory` | 0.1367 | 0.1301 | 0.0206 | 0.0126 |
| `signposting_or_metadiscourse` | 0.0537 | 0.0511 | 0.0133 | 0.0128 |
| `states_own_conclusion` | 0.2379 | 0.2160 | 0.0432 | 0.0202 |

### `read_by_mv42` (`n = 1397`, `28` documents)

Planned sentences labelled by MV-42.

| Mark | Agreed (`n`) | Pos (`n`) | Reader κ | Thr | κ @ 0.50 [95 % CI] | Err @ 0.50 [95 % CI] | ≤ 0.10 | κ @ thr [95 % CI] | Err @ thr [95 % CI] | ≤ 0.10 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: | --- | --- | :---: | ---: | ---: |
| `hedged` | 1266 | 173 | 0.7847 | 0.400 | 0.9221 [0.8686, 0.9579] | 0.0182 [0.0115, 0.0257] | yes | 0.9224 [0.8755, 0.9556] | 0.0182 [0.0120, 0.0246] | yes | 0.9688 | 0.9929 |
| `cites_source` | 1292 | 103 | 0.7777 | 0.450 | 0.8751 [0.8169, 0.9204] | 0.0170 [0.0097, 0.0260] | yes | 0.8700 [0.8097, 0.9186] | 0.0178 [0.0095, 0.0269] | yes | 0.9443 | 0.9891 |
| `quantified` | 1283 | 147 | 0.8028 | 0.425 | 0.9092 [0.8396, 0.9561] | 0.0179 [0.0085, 0.0303] | yes | 0.9134 [0.8448, 0.9603] | 0.0171 [0.0075, 0.0307] | yes | 0.9783 | 0.9969 |
| `evaluative` | 1147 | 246 | 0.6233 | 0.375 | 0.7783 [0.7185, 0.8321] | 0.0706 [0.0514, 0.0908] | yes | 0.8051 [0.7605, 0.8459] | 0.0645 [0.0461, 0.0824] | yes | 0.9237 | 0.9744 |
| `comparative_or_contrastive` | 1243 | 68 | 0.5401 | 0.375 | 0.8092 [0.7387, 0.8861] | 0.0185 [0.0103, 0.0265] | yes | 0.8052 [0.7321, 0.8802] | 0.0193 [0.0109, 0.0276] | yes | 0.8809 | 0.9849 |
| `causal_or_explanatory` | 1185 | 250 | 0.6924 | 0.400 | 0.7769 [0.7130, 0.8280] | 0.0743 [0.0563, 0.0937] | yes | 0.7861 [0.7245, 0.8408] | 0.0734 [0.0557, 0.0944] | yes | 0.9201 | 0.9728 |
| `signposting_or_metadiscourse` | 1294 | 82 | 0.7468 | 0.375 | 0.6940 [0.5430, 0.8313] | 0.0332 [0.0176, 0.0517] | yes | 0.7356 [0.5963, 0.8656] | 0.0301 [0.0142, 0.0489] | yes | 0.8004 | 0.9790 |
| `states_own_conclusion` | 1134 | 544 | 0.6959 | 0.450 | 0.7916 [0.7425, 0.8361] | 0.1041 [0.0827, 0.1265] | no | 0.7918 [0.7384, 0.8396] | 0.1041 [0.0810, 0.1294] | no | 0.9607 | 0.9634 |

| Head | Raw NLL | Temp NLL | Raw ECE | Temp ECE |
| --- | ---: | ---: | ---: | ---: |
| `role` | 0.7593 | 0.6899 | 0.0770 | 0.0542 |
| `hedged` | 0.0634 | 0.0621 | 0.0060 | 0.0051 |
| `cites_source` | 0.0604 | 0.0585 | 0.0107 | 0.0060 |
| `quantified` | 0.0494 | 0.0483 | 0.0072 | 0.0033 |
| `evaluative` | 0.1753 | 0.1665 | 0.0267 | 0.0095 |
| `comparative_or_contrastive` | 0.0592 | 0.0564 | 0.0093 | 0.0040 |
| `causal_or_explanatory` | 0.1813 | 0.1695 | 0.0290 | 0.0141 |
| `signposting_or_metadiscourse` | 0.0987 | 0.0864 | 0.0185 | 0.0091 |
| `states_own_conclusion` | 0.2579 | 0.2445 | 0.0319 | 0.0140 |

### `primary_without_mv33_documents` (`n = 1892`, `26` documents)

`primary` without the 3 documents that are also MV-33's.

| Mark | Agreed (`n`) | Pos (`n`) | Reader κ | Thr | κ @ 0.50 [95 % CI] | Err @ 0.50 [95 % CI] | ≤ 0.10 | κ @ thr [95 % CI] | Err @ thr [95 % CI] | ≤ 0.10 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: | --- | --- | :---: | ---: | ---: |
| `hedged` | 1738 | 208 | 0.7791 | 0.400 | 0.9239 [0.8841, 0.9536] | 0.0161 [0.0109, 0.0210] | yes | 0.9191 [0.8804, 0.9493] | 0.0173 [0.0127, 0.0217] | yes | 0.9750 | 0.9957 |
| `cites_source` | 1764 | 131 | 0.7611 | 0.450 | 0.8699 [0.8259, 0.9073] | 0.0170 [0.0106, 0.0245] | yes | 0.8661 [0.8241, 0.9048] | 0.0176 [0.0110, 0.0249] | yes | 0.9368 | 0.9840 |
| `quantified` | 1753 | 243 | 0.8261 | 0.425 | 0.9096 [0.8724, 0.9467] | 0.0211 [0.0107, 0.0332] | yes | 0.9202 [0.8871, 0.9555] | 0.0188 [0.0090, 0.0303] | yes | 0.9755 | 0.9953 |
| `evaluative` | 1583 | 273 | 0.6022 | 0.375 | 0.7886 [0.7399, 0.8355] | 0.0569 [0.0400, 0.0749] | yes | 0.8158 [0.7690, 0.8571] | 0.0518 [0.0360, 0.0693] | yes | 0.9182 | 0.9809 |
| `comparative_or_contrastive` | 1721 | 86 | 0.5681 | 0.375 | 0.7637 [0.6897, 0.8325] | 0.0203 [0.0137, 0.0272] | yes | 0.7693 [0.6962, 0.8360] | 0.0203 [0.0141, 0.0267] | yes | 0.8842 | 0.9850 |
| `causal_or_explanatory` | 1611 | 295 | 0.6570 | 0.400 | 0.7830 [0.7276, 0.8298] | 0.0652 [0.0496, 0.0824] | yes | 0.7994 [0.7493, 0.8458] | 0.0621 [0.0476, 0.0780] | yes | 0.9156 | 0.9760 |
| `signposting_or_metadiscourse` | 1782 | 135 | 0.8147 | 0.375 | 0.8015 [0.6683, 0.8897] | 0.0264 [0.0143, 0.0424] | yes | 0.8036 [0.6792, 0.8907] | 0.0269 [0.0150, 0.0415] | yes | 0.8825 | 0.9843 |
| `states_own_conclusion` | 1555 | 604 | 0.6937 | 0.450 | 0.7911 [0.7442, 0.8287] | 0.0997 [0.0797, 0.1222] | yes | 0.7868 [0.7374, 0.8287] | 0.1023 [0.0788, 0.1287] | no | 0.9482 | 0.9655 |

| Head | Raw NLL | Temp NLL | Raw ECE | Temp ECE |
| --- | ---: | ---: | ---: | ---: |
| `role` | 0.6372 | 0.6075 | 0.0532 | 0.0645 |
| `hedged` | 0.0481 | 0.0495 | 0.0026 | 0.0073 |
| `cites_source` | 0.0587 | 0.0575 | 0.0057 | 0.0062 |
| `quantified` | 0.0634 | 0.0611 | 0.0099 | 0.0056 |
| `evaluative` | 0.1404 | 0.1357 | 0.0194 | 0.0089 |
| `comparative_or_contrastive` | 0.0564 | 0.0538 | 0.0098 | 0.0053 |
| `causal_or_explanatory` | 0.1612 | 0.1513 | 0.0256 | 0.0121 |
| `signposting_or_metadiscourse` | 0.0856 | 0.0761 | 0.0162 | 0.0072 |
| `states_own_conclusion` | 0.2504 | 0.2337 | 0.0349 | 0.0121 |

### `unread_by_mv42_without_mv33_documents` (`n = 646`, `13` documents)

`unread_by_mv42` without those same documents.

| Mark | Agreed (`n`) | Pos (`n`) | Reader κ | Thr | κ @ 0.50 [95 % CI] | Err @ 0.50 [95 % CI] | ≤ 0.10 | κ @ thr [95 % CI] | Err @ thr [95 % CI] | ≤ 0.10 | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | --- | --- | :---: | --- | --- | :---: | ---: | ---: |
| `hedged` | 611 | 52 | 0.7319 | 0.400 | 0.9078 [0.8472, 0.9615] | 0.0147 [0.0068, 0.0222] | yes | 0.8892 [0.8256, 0.9418] | 0.0180 [0.0095, 0.0261] | yes | 0.9731 | 0.9977 |
| `cites_source` | 610 | 37 | 0.6582 | 0.450 | 0.8397 [0.7143, 0.8796] | 0.0180 [0.0110, 0.0260] | yes | 0.8274 [0.7018, 0.8657] | 0.0197 [0.0142, 0.0270] | yes | 0.9072 | 0.9711 |
| `quantified` | 617 | 121 | 0.8733 | 0.425 | 0.9217 [0.8896, 0.9609] | 0.0243 [0.0096, 0.0396] | yes | 0.9383 [0.9014, 0.9771] | 0.0194 [0.0058, 0.0357] | yes | 0.9786 | 0.9938 |
| `evaluative` | 564 | 70 | 0.5699 | 0.375 | 0.8705 [0.7888, 0.9318] | 0.0266 [0.0133, 0.0426] | yes | 0.8679 [0.7529, 0.9412] | 0.0284 [0.0127, 0.0514] | yes | 0.9390 | 0.9935 |
| `comparative_or_contrastive` | 619 | 30 | 0.6865 | 0.375 | 0.7046 [0.5116, 0.8420] | 0.0242 [0.0135, 0.0366] | yes | 0.7291 [0.5465, 0.8513] | 0.0226 [0.0125, 0.0340] | yes | 0.8819 | 0.9881 |
| `causal_or_explanatory` | 563 | 74 | 0.5840 | 0.400 | 0.7681 [0.6760, 0.8313] | 0.0551 [0.0379, 0.0759] | yes | 0.7962 [0.7006, 0.8603] | 0.0497 [0.0337, 0.0701] | yes | 0.8872 | 0.9795 |
| `signposting_or_metadiscourse` | 632 | 60 | 0.8988 | 0.375 | 0.9051 [0.8016, 0.9600] | 0.0158 [0.0057, 0.0286] | yes | 0.8794 [0.7723, 0.9437] | 0.0206 [0.0089, 0.0362] | yes | 0.9622 | 0.9918 |
| `states_own_conclusion` | 542 | 130 | 0.6309 | 0.450 | 0.7820 [0.7273, 0.8224] | 0.0812 [0.0585, 0.1099] | yes | 0.7701 [0.6916, 0.8255] | 0.0867 [0.0589, 0.1250] | yes | 0.9129 | 0.9671 |

| Head | Raw NLL | Temp NLL | Raw ECE | Temp ECE |
| --- | ---: | ---: | ---: | ---: |
| `role` | 0.4866 | 0.5018 | 0.0415 | 0.0834 |
| `hedged` | 0.0378 | 0.0405 | 0.0076 | 0.0095 |
| `cites_source` | 0.0626 | 0.0611 | 0.0103 | 0.0069 |
| `quantified` | 0.0817 | 0.0790 | 0.0166 | 0.0121 |
| `evaluative` | 0.0771 | 0.0800 | 0.0134 | 0.0187 |
| `comparative_or_contrastive` | 0.0567 | 0.0543 | 0.0126 | 0.0125 |
| `causal_or_explanatory` | 0.1358 | 0.1289 | 0.0212 | 0.0118 |
| `signposting_or_metadiscourse` | 0.0562 | 0.0531 | 0.0141 | 0.0129 |
| `states_own_conclusion` | 0.2173 | 0.2003 | 0.0390 | 0.0180 |

## Intra-reader relabel consistency (`n = 209` sentences)

| Head | Reader A exact match | Reader A κ | Reader A unsure | Reader B exact match | Reader B κ | Reader B unsure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `role` | 0.9569 | 0.9466 | — | 1.0000 | 1.0000 | — |
| `hedged` | 0.9952 | 0.9769 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `cites_source` | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `quantified` | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `evaluative` | 0.9904 | 0.9764 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `comparative_or_contrastive` | 0.9952 | 0.9671 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `causal_or_explanatory` | 0.9904 | 0.9764 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `signposting_or_metadiscourse` | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 |
| `states_own_conclusion` | 0.9712 | 0.9417 | 0.0048 | 1.0000 | 1.0000 | 0.0000 |

## Served-model metadata (reported by gateway and vLLM upstream)

| Reader | Gateway alias | Gateway owner | Upstream ID | Upstream engine | Upstream `root` | `max_model_len` |
| --- | --- | --- | --- | --- | --- | ---: |
| Reader A | `c0.gemma-26b` | `llama-swap` | `c0.gemma-26b` | `vllm` | `cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4` | `65536` |
| Reader B | `c2.qwen3.8-27b-hq` | `llama-swap` | `qwen3.8-27b` | `vllm` | `/app/models/Qwen3.8-27B-W4A16-AutoRound` | `32768` |

- All `stages.jsonl` entries recorded `unpinned_modules: []`.

## Execution log: `gq` leases and D-089 unload outcomes

| Stage | Claim | Thread cap | `gq` lease ID | Outcome | D-089 unload |
| --- | --- | --- | --- | --- | --- |
| `verify-freeze` | `cpu:2`, `3m` | `2` | `253863c194` | `ok: true`, `files: ["freeze.json"]` | n/a |
| `preflight` | `cpu:2`, `10m` | `2` | `cb3c533c58` | `ready: true`, `29` docs, `0` overlap | n/a |
| `open` | `cpu:2`, `15m` | `2` | `0dd2245775` | `29` docs, `603` sections (`0` left out), `2,074` sentences | n/a |
| `predict` | `gpu.3090:1`, `cpu:4`, `10m` | `4` | `d64a961e1d` | `2,074` sentences (`0` left out), `bfloat16 autocast`, RTX 3090 | n/a |
| `label A` (unprefixed attempt) | `llm=gemma-26b`, `cpu:2`, `50m` | `2` | `e00db41562` | Refused before load: frozen script requires `c0.`/`c2.` prefix | n/a (not loaded; 404) |
| `label B` (unprefixed attempt) | `llm=qwen3.8-27b-hq`, `cpu:2`, `2h` | `2` | `95e2ca65c4` | Refused before load: frozen script requires `c0.`/`c2.` prefix | n/a (not loaded; 404) |
| `label A` + `relabel A` (pass 1) | `llm=c0.gemma-26b`, `cpu:2`, `50m` | `2` | `615a7df83e` | `label`: `264` answered / `1` open; `relabel`: `25/25` (`0` open) | `OK` (`c0.gemma-26b` unloaded) |
| `label A` (retry passes 2–3) | `llm=c0.gemma-26b`, `cpu:2`, `12m` | `2` | `9f89010f5e` | `label`: `264` answered / `1` failed (3 attempts) / `0` open | `OK` (`c0.gemma-26b` unloaded) |
| `label B` + `relabel B` (pass 1) | `llm=c2.qwen3.8-27b-hq`, `cpu:2`, `2h` | `2` | `71205bfda3` | `label`: `260` answered / `5` open; `relabel`: `25/25` (`0` open) | `OK` (`c2.qwen3.8-27b-hq` unloaded) |
| `label B` (retry passes 2–3) | `llm=c2.qwen3.8-27b-hq`, `cpu:2`, `15m` | `2` | `64dacaf283` | `label`: `260` answered / `5` failed (3 attempts) / `0` open | `OK` (`c2.qwen3.8-27b-hq` unloaded) |
| `evaluate` | `cpu:2`, `10m` | `2` | `b436ee478f` | Exit `0`, wrote `run/results.json` | n/a |

- Confirmed via `gq status` after labelling: `llama-swap models: none loaded`.
- Zero commits were made in the worktree between `open` and `evaluate`.

## Artifact digests (SHA-256)

- Operator authorization (`experiments/preregistration/d119_mv123_operator_authorization.json`): `e1e32d751dab778f4418428c4c4ec581c98afcd0bdc54f04dfafdbb1794db092` (`decision`: `D-190`).
- MV-135 production bundle manifest digest (`bundle_sha256`): `0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c`.
- Predictions digest printed before any reference label existed (`run/predictions/predictions.npz`): `67f87bb27d600c7a1bd1aee61018eddc98939704ea5fba2985c21440f6ded19d`.

All private artifacts under `output/moves/mv123b-r313/` (gitignored):

| Relative path | Bytes | SHA-256 |
| --- | ---: | --- |
| `freeze.json` | 32522 | `61a22b2c3109825c6e3fd978831f3eb647ab3d14a58220bce5cf2c19a87098b6` |
| `opened.json` | 398 | `6e3c9afab37d4c02e0a76aa595cbeae6804e896d8828b0f27d4aae2a3ae73fc9` |
| `run/eval_plan.json` | 71730 | `dabcae251e86820949d13af481b914c6a9802f6e28d257dcc1d2b8231348e619` |
| `run/labels_A.jsonl` | 738430 | `a9527f87481fb9b8181144942934c786358dea6767cebb772c0b3b6ab41900fa` |
| `run/labels_B.jsonl` | 732560 | `c2a5223f67c7f072a482177da42dd15ce2e05062eb1106bf6dc0784af2d833ad` |
| `run/open.json` | 1553 | `3bee9e10eee7aa273385051cea94e99f73e39fc3f149b4ded5557fd85fa54ff9` |
| `run/population.json` | 503299 | `398334fc516a59f06fe9671e9cada8878e4ed6043456cbc78bbeaa91a472efe9` |
| `run/predictions/predictions.json` | 686 | `97e6f5c5af894ff6b1851249149cc6ee674a04ee8bc9c6556454f9c5536b13cc` |
| `run/predictions/predictions.npz` | 419508 | `67f87bb27d600c7a1bd1aee61018eddc98939704ea5fba2985c21440f6ded19d` |
| `run/relabel_A.jsonl` | 73130 | `ff1d3f9a3124ba753d8b330f72f725e6a4c66d05424b230a0e221cff37d4bbba` |
| `run/relabel_B.jsonl` | 72888 | `19b248c6eac46129af33cf5c3cb8bb30b3c71dd95bbb6424295ee368d178b26f` |
| `run/results.json` | 88028 | `bb5af40569b600f02b5add9ecd2ea84976e90945251e60706327a4e43e3817d3` |
| `run/sections.jsonl` | 1167734 | `fe8261b5bef4fa6e4d288a06d031d1c0c840a2673a2f28601fd2dbaf279424dd` |
| `run/stages.jsonl` | 9171 | `c82cab650629a058580db7698fc0219a0335f2cf6b1226365346b630bf9151a9` |
| `run/table_compat.jsonl` | 1950664 | `485ccf0eb601f2006778e97ab49a712d36984d56da32c859096d128d05aeb206` |
| `run/units.jsonl` | 593306 | `9645308aa151e5ba7d194ab2fea1438f579c58f88b8838522eea5fed66d849e7` |
