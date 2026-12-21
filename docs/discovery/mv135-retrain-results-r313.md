# MV-135 step 2: MV-84's recipe fitted again on MV-134's labels, read beside MV-84

- **Status:** run once, as frozen. LLM-built and provisional: the training labels and the reference are two local models agreeing. No person judged a label, and it is no gate pass. The D-023 audit has not happened yet.
- **Row and lane:** MV-135 of `docs/todo-09-corpus.md`, lane `R313/A642`, Claude Opus 5.5 on Claude Code, base `14418edf302b00638c737dd4202cf0142bfcab51`, `$0.00` USD.
- **Bound by:** the freeze `docs/discovery/mv135-retrain-r313.md`, `experiments/d159_mv135_retrain.py` and `experiments/preregistration/d159_mv135_retrain.json`; D-165, which drops the mark, so there are 9 heads. No frozen file was changed. `test_half` was not opened; only its list of document ids is compared.
- **N** is the new model, 15 models (MV-84's five document folds, three seeds each). **O** is MV-84's stored predictions, not refitted. Both are read against MV-134's new labels on which both readers agree: (a) private, MV-84's sentences out of fold, mean of 3 seeds; (b) public, OOD-01's sentences, mean of 15 models.

## The readings

| Reading | Value | What decides it |
| --- | --- | --- |
| Role | **no clear difference** | not worse: both upper ends are above 0; not better: the lower end on (a) is -0.0170, not above 0 |
| Seven kept marks | **uncertain** | not harmed: no upper end is under -0.02; not safe: 4 of the 14 lower ends are under -0.02 |
| New head `states_own_conclusion` | **usable** | kappa 0.8162 on (a), at least 0.60; lower end 0.7774, at least 0.50 |
| What they lead to | **production checkpoint** | the role is not "worse" and no mark is "harmed" |

**In plain words.** Retrained on the new labels, the model assigns roles as well as MV-84 did, measured against those new labels: -0.0000 on private text, +0.0020 on public text. So by its rule this run does not show that the new role labels were taken up, nor that they did harm. Beside, deciding nothing: where the agreed role changed or is new, N is ahead of O, and where it stayed N is a little behind (section 7). The seven kept marks show no harm beyond the margin, but the run cannot show that there is none. The new head agrees with the two readers at 0.8162 on private text and 0.8339 on public text.

**What it leads to (frozen rule):** a production checkpoint with its own calibration, in a freeze of its own (R313/A641 holds it). MV-122's checkpoint stays until then. No flag, gate or default changes.

**Two of the 17 models failed on unseen text, and the readings use both** (section 7, "Each single model"). They passed every frozen check, so the rules count them. Their effect on the readings was not computed: the freeze allows no other subset.

- **Fold 0, seed 84001,** kept for `role` and `quantified`: `role` 0.2513 on (a), against 0.6704 and 0.6649 for the other seeds of the fold.
- **Fold 2, seed 84003,** kept for `role` and six other heads: `comparative_or_contrastive` 0.2003 on (a), against 0.8427 and 0.8911.

## 1. The role

<!-- role -->
| Population | Sentences | Documents | O | N | N - O | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) private | 4,165 | 24 | 0.7268 | 0.7268 | -0.0000 | -0.0170 to +0.0149 |
| (b) public | 2,283 | 40 | 0.7199 | 0.7219 | +0.0020 | -0.0123 to +0.0162 |

**Rule, in this order:** "worse" if the upper end of N - O is under 0 on (a) or on (b); "better" if the lower end is above 0 on (a) and above -0.02 on (b); otherwise "no clear difference".

- On (a) the difference is -0.0000 (-0.0000106 unrounded), from -0.0170 to +0.0149. On (b) it is +0.0020, from -0.0123 to +0.0162. The lower end on (b) is above -0.02, but the lower end on (a) is not above 0.
- **The kappas themselves**, with their 95 % intervals:

<!-- role_own -->
| Population | Interval of O | Interval of N |
| --- | ---: | ---: |
| (a) private | 0.6825 to 0.7559 | 0.6818 to 0.7570 |
| (b) public | 0.6924 to 0.7449 | 0.6998 to 0.7430 |

## 2. The seven kept marks

**Rule:** "harmed" if the upper end of any of the 14 differences is under -0.02; "safe" if every lower end is above -0.02; otherwise "uncertain".

<!-- marks -->
| Mark | Population | Sentences | Yes | O | N | N - O | 95 % interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hedged` | (a) private | 5,749 | 439 | 0.8725 | 0.8769 | +0.0044 | -0.0165 to +0.0223 |
| `cites_source` | (a) private | 5,465 | 495 | 0.7647 | 0.7691 | +0.0044 | -0.0184 to +0.0206 |
| `quantified` | (a) private | 5,734 | 948 | 0.9328 | 0.9256 | -0.0073 | -0.0172 to +0.0007 |
| `evaluative` | (a) private | 5,199 | 999 | 0.7984 | 0.8021 | +0.0037 | -0.0142 to +0.0160 |
| `comparative_or_contrastive` | (a) private | 5,699 | 263 | 0.7891 | 0.7919 | +0.0028 | -0.0198 to +0.0273 |
| `causal_or_explanatory` | (a) private | 5,383 | 1,046 | 0.8344 | 0.8394 | +0.0050 | -0.0098 to +0.0210 |
| `signposting_or_metadiscourse` | (a) private | 5,814 | 309 | 0.7788 | 0.7696 | -0.0091 | -0.0332 to +0.0085 |
| `hedged` | (b) public | 3,196 | 196 | 0.8699 | 0.8632 | -0.0066 | -0.0190 to +0.0055 |
| `cites_source` | (b) public | 3,231 | 422 | 0.8951 | 0.8873 | -0.0078 | -0.0211 to +0.0039 |
| `quantified` | (b) public | 3,231 | 272 | 0.8629 | 0.8662 | +0.0033 | -0.0101 to +0.0194 |
| `evaluative` | (b) public | 2,916 | 395 | 0.7838 | 0.7806 | -0.0032 | -0.0204 to +0.0152 |
| `comparative_or_contrastive` | (b) public | 3,024 | 268 | 0.8078 | 0.7743 | -0.0335 | -0.0639 to -0.0062 |
| `causal_or_explanatory` | (b) public | 2,889 | 561 | 0.7756 | 0.7769 | +0.0013 | -0.0137 to +0.0151 |
| `signposting_or_metadiscourse` | (b) public | 3,128 | 458 | 0.8461 | 0.8515 | +0.0053 | -0.0057 to +0.0174 |

- **Not harmed:** the lowest upper end is -0.0062, `comparative_or_contrastive` on (b). It is under 0 but not under -0.02.
- **Not safe:** 4 lower ends are under -0.02: `signposting_or_metadiscourse` on (a) (-0.0332), and on (b) `comparative_or_contrastive` (-0.0639), `cites_source` (-0.0211) and `evaluative` (-0.0204). The freeze expected this: "safe" was nearly out of reach.
- **"Uncertain" is neither harm nor its absence.**
- Beside: **`comparative_or_contrastive` on (b) is lower,** -0.0335, with an interval that excludes 0 but not the margin. MV-126 saw the same mark fall on public text. One of the 15 models reaches 0.2440 on it there (section 7); whether that explains the fall was not computed.

## 3. The new head, `states_own_conclusion`

**Rule, on (a) only:** "usable" if kappa is at least 0.60 and its lower end at least 0.50; otherwise "weak". (b) stands beside it.

<!-- head -->
| Population | Sentences | Documents | Yes | Kappa | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| (a) private | 5,131 | 24 | 1,418 | 0.8162 | 0.7774 to 0.8411 |
| (b) public | 2,869 | 40 | 864 | 0.8339 | 0.8006 to 0.8606 |

- Only the 5,131 private sentences on which both readers agree count. The 868 where they differ train as half yes, half no, and have no figure (MV-134).
- O has no such head, so there is no difference to read.

## 4. Was the run valid

Yes. Each check of the freeze passed, or the command would have stopped without a figure.

| Check | Bar | Measured |
| --- | --- | --- |
| A stored MV-84 model read by this scorer: role labels that differ from OOD-01's, in each of the five `fit` and again in `score` | at most 0.5 % of 3,360 | 0 each time; largest difference of a probability 0.0 |
| Lowest training agreement of a head, on a model it uses | 0.60 | 0.9163 |
| The 16 stored kappas of MV-84 and OOD-01, against the stored labels | within `1e-9` | all 16 |
| Bootstrap draws with a finite figure | all 2,000 | all 2,000 |
| Labels the same in every fold and in `score` and `evaluate` | the same | the same; nothing was not measured |

## 5. What differs between N and O beside the labels

A difference cannot be put down to the labels alone:

1. The shared encoder learns another set of tasks: `boosted` and `scope_or_limitation` have no head any more, `states_own_conclusion` has one.
2. There are 8 marks, so each weighs 1/8 and not 1/9 of the mark loss.
3. The positive weight of 10 for `boosted` is gone with its head.
4. The same seed is not the same run: the start of the later heads and all dropout masks differ. The order of the sections is the same.
5. Two failed models of N count in its means. O had none (section 7).

## 6. Limits

- **LLM-built and provisional.** The training labels and the reference are the same two local models agreeing. No person judged a label. This is no gate pass.
- **"Better" would say that the new labels were taken up,** not that they are right. O never saw the new wording. Here neither model is ahead.
- Only sentences with one agreed label count: 4,165 private and 2,283 public ones for the role.
- The intervals cover which documents were drawn, not which seeds were trained. The two failed models show why that matters.
- Many figures stand beside the readings, without a correction for looking many times. They decide nothing.

## 7. Beside, deciding nothing

### Each role against the rest

<!-- each_role -->
| Role | Population | Sentences with it | O | N | N - O | 95 % interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | (a) private | 301 | 0.8274 | 0.8215 | -0.0059 | -0.0363 to +0.0296 |
| `state_limitation_or_caveat` | (a) private | 313 | 0.7082 | 0.7218 | +0.0136 | -0.0156 to +0.0603 |
| `compare_or_contrast` | (a) private | 161 | 0.6142 | 0.5978 | -0.0164 | -0.0620 to +0.0278 |
| `define_or_classify` | (a) private | 161 | 0.7484 | 0.6955 | -0.0530 | -0.0888 to -0.0204 |
| `describe_method_or_procedure` | (a) private | 311 | 0.7571 | 0.7460 | -0.0111 | -0.0314 to +0.0096 |
| `report_finding_or_observation` | (a) private | 1,463 | 0.7312 | 0.7397 | +0.0085 | -0.0102 to +0.0306 |
| `explain_mechanism_or_cause` | (a) private | 443 | 0.7192 | 0.7094 | -0.0098 | -0.0370 to +0.0286 |
| `provide_background_or_context` | (a) private | 910 | 0.7017 | 0.7066 | +0.0049 | -0.0377 to +0.0352 |
| `propose_or_recommend` | (b) public | 88 | 0.7262 | 0.7331 | +0.0069 | -0.0509 to +0.0790 |
| `state_limitation_or_caveat` | (b) public | 182 | 0.7123 | 0.7150 | +0.0027 | -0.0302 to +0.0389 |
| `compare_or_contrast` | (b) public | 175 | 0.6638 | 0.6385 | -0.0253 | -0.0822 to +0.0323 |
| `define_or_classify` | (b) public | 194 | 0.7827 | 0.7450 | -0.0377 | -0.0764 to +0.0011 |
| `describe_method_or_procedure` | (b) public | 446 | 0.7896 | 0.7672 | -0.0224 | -0.0426 to -0.0034 |
| `report_finding_or_observation` | (b) public | 452 | 0.6804 | 0.6985 | +0.0181 | -0.0116 to +0.0487 |
| `explain_mechanism_or_cause` | (b) public | 318 | 0.6908 | 0.7430 | +0.0522 | +0.0211 to +0.0853 |
| `provide_background_or_context` | (b) public | 400 | 0.7153 | 0.7068 | -0.0085 | -0.0373 to +0.0184 |

On (a), `define_or_classify` is lower (-0.0530, the interval excludes 0). On (b), `explain_mechanism_or_cause` is higher (+0.0522) and `describe_method_or_procedure` lower (-0.0224); both intervals exclude 0.

### The role where the agreed role changed, stayed or is new

<!-- by_change -->
| The agreed role | Population | Sentences | O right | N right | Kappa of O | Kappa of N | N - O | 95 % interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| changed | (a) private | 45 | 0.4222 | 0.5556 | 0.2888 | 0.4431 | +0.1543 | +0.0503 to +0.2403 |
| stayed | (a) private | 3,691 | 0.8109 | 0.8017 | 0.7574 | 0.7456 | -0.0119 | -0.0284 to -0.0004 |
| is new | (a) private | 429 | 0.6037 | 0.6690 | 0.5049 | 0.5783 | +0.0734 | +0.0191 to +0.1267 |
| changed | (b) public | 6 | 0.3333 | 0.5000 | none | none | none | none |
| stayed | (b) public | 2,045 | 0.7897 | 0.7878 | 0.7523 | 0.7496 | -0.0027 | -0.0177 to +0.0121 |
| is new | (b) public | 232 | 0.5388 | 0.5733 | 0.4340 | 0.4718 | +0.0379 | -0.0166 to +0.0878 |

- "Right" is the share of sentences where the model gives the agreed role. Where it changed, N is right more often than O on (a): 0.5556 against 0.4222, on 45 sentences. On the 429 private sentences that only now have an agreed role, N gains +0.0734. Where it stayed, N is a little lower: -0.0119.
- On (b) only 6 sentences changed their agreed role, too few for a kappa.

### arXiv and books apart

<!-- by_source -->
| Head | Part of (b) | Sentences | O | N | N - O | 95 % interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `role` | arXiv | 1,776 | 0.7262 | 0.7351 | +0.0089 | -0.0074 to +0.0252 |
| `hedged` | arXiv | 2,428 | 0.8753 | 0.8808 | +0.0055 | +0.0000 to +0.0197 |
| `cites_source` | arXiv | 2,447 | 0.9216 | 0.9127 | -0.0089 | -0.0217 to +0.0017 |
| `quantified` | arXiv | 2,418 | 0.8589 | 0.8658 | +0.0069 | -0.0076 to +0.0243 |
| `evaluative` | arXiv | 2,284 | 0.7545 | 0.7688 | +0.0143 | -0.0110 to +0.0440 |
| `comparative_or_contrastive` | arXiv | 2,298 | 0.8136 | 0.7827 | -0.0309 | -0.0585 to -0.0021 |
| `causal_or_explanatory` | arXiv | 2,151 | 0.7916 | 0.7925 | +0.0008 | -0.0184 to +0.0181 |
| `signposting_or_metadiscourse` | arXiv | 2,325 | 0.8532 | 0.8558 | +0.0027 | -0.0086 to +0.0151 |
| `states_own_conclusion` | arXiv | 2,161 |  | 0.7718 |  |  |
| `role` | books | 507 | 0.6745 | 0.6529 | -0.0216 | -0.0529 to +0.0056 |
| `hedged` | books | 768 | 0.8574 | 0.8388 | -0.0185 | -0.0435 to +0.0000 |
| `cites_source` | books | 784 | 0.7066 | 0.7066 | +0.0000 | -0.0696 to +0.0590 |
| `quantified` | books | 813 | 0.8799 | 0.8635 | -0.0164 | -0.0707 to +0.0295 |
| `evaluative` | books | 632 | 0.7451 | 0.7249 | -0.0202 | -0.0463 to +0.0065 |
| `comparative_or_contrastive` | books | 726 | 0.7930 | 0.7536 | -0.0394 | -0.1151 to +0.0260 |
| `causal_or_explanatory` | books | 738 | 0.7340 | 0.7363 | +0.0023 | -0.0141 to +0.0156 |
| `signposting_or_metadiscourse` | books | 803 | 0.5259 | 0.5936 | +0.0677 | +0.0000 to +0.2177 |
| `states_own_conclusion` | books | 708 |  | 0.7991 |  |  |

### Each seed

The kappa of each seed place, over all folds: on (a) each of the 3 seed places, on (b) the mean of the 5 models of that place.

<!-- each_seed -->
| Head | Population | O, its three seeds | N, its three seeds |
| --- | --- | ---: | ---: |
| `role` | (a) private | 0.7157, 0.7142, 0.7098 | 0.6404, 0.7221, 0.6609 |
| `hedged` | (a) private | 0.8647, 0.8548, 0.8550 | 0.8656, 0.8756, 0.8510 |
| `cites_source` | (a) private | 0.7680, 0.7507, 0.7577 | 0.7701, 0.7735, 0.6926 |
| `quantified` | (a) private | 0.9263, 0.9251, 0.9297 | 0.8330, 0.9253, 0.8884 |
| `evaluative` | (a) private | 0.7779, 0.7893, 0.8008 | 0.7974, 0.7943, 0.7502 |
| `comparative_or_contrastive` | (a) private | 0.7702, 0.7746, 0.7978 | 0.7682, 0.7729, 0.6551 |
| `causal_or_explanatory` | (a) private | 0.8233, 0.8310, 0.8246 | 0.8271, 0.8377, 0.7654 |
| `signposting_or_metadiscourse` | (a) private | 0.7924, 0.7795, 0.7696 | 0.7689, 0.7712, 0.7628 |
| `states_own_conclusion` | (a) private |  | 0.8022, 0.7965, 0.7633 |
| `role` | (b) public | 0.7168, 0.7214, 0.7152 | 0.7120, 0.7268, 0.7086 |
| `hedged` | (b) public | 0.8666, 0.8732, 0.8659 | 0.8632, 0.8566, 0.8539 |
| `cites_source` | (b) public | 0.8821, 0.8768, 0.9061 | 0.8940, 0.8969, 0.8720 |
| `quantified` | (b) public | 0.8662, 0.8721, 0.8465 | 0.8662, 0.8600, 0.8645 |
| `evaluative` | (b) public | 0.7835, 0.7858, 0.7766 | 0.7858, 0.7883, 0.7798 |
| `comparative_or_contrastive` | (b) public | 0.7862, 0.8117, 0.7797 | 0.7688, 0.7696, 0.7605 |
| `causal_or_explanatory` | (b) public | 0.7636, 0.7727, 0.7604 | 0.7611, 0.7722, 0.7636 |
| `signposting_or_metadiscourse` | (b) public | 0.8536, 0.8416, 0.8440 | 0.8488, 0.8443, 0.8425 |
| `states_own_conclusion` | (b) public |  | 0.8396, 0.8337, 0.8238 |

### Each single model

On (a) the held-out part of the fold; on (b) all public sentences. Seeds in the order the heads use them.

<!-- each_model -->
| Head | Population | Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `role` | (a) private | O | 0.6700, 0.6725, 0.6592 | 0.7339, 0.7227, 0.7290 | 0.7459, 0.7333, 0.7554 | 0.7316, 0.7452, 0.7351 | 0.6746, 0.6759, 0.6472 |
| `role` | (a) private | N | 0.2513, 0.6704, 0.6649 | 0.7456, 0.7378, 0.7420 | 0.7784, 0.7547, 0.4285 | 0.7281, 0.7424, 0.7312 | 0.6953, 0.6850, 0.6399 |
| `hedged` | (a) private | O | 0.8790, 0.8951, 0.8681 | 0.8364, 0.8331, 0.8414 | 0.8897, 0.8897, 0.8951 | 0.8966, 0.8608, 0.8427 | 0.8189, 0.8027, 0.8365 |
| `hedged` | (a) private | N | 0.8772, 0.8862, 0.8790 | 0.8477, 0.8715, 0.8753 | 0.8870, 0.9123, 0.8502 | 0.8966, 0.8862, 0.8523 | 0.8151, 0.8209, 0.7957 |
| `cites_source` | (a) private | O | 0.8412, 0.8031, 0.8022 | 0.7123, 0.7136, 0.6955 | 0.8223, 0.8129, 0.8617 | 0.7457, 0.7221, 0.7326 | 0.7055, 0.6633, 0.7124 |
| `cites_source` | (a) private | N | 0.8300, 0.8425, 0.8622 | 0.6943, 0.7123, 0.6876 | 0.8546, 0.8315, 0.3323 | 0.7576, 0.7508, 0.7221 | 0.7539, 0.7310, 0.7149 |
| `quantified` | (a) private | O | 0.9005, 0.9115, 0.9080 | 0.9273, 0.9129, 0.9330 | 0.9554, 0.9276, 0.9431 | 0.9616, 0.9583, 0.9419 | 0.8439, 0.9126, 0.9069 |
| `quantified` | (a) private | N | 0.4092, 0.9142, 0.9146 | 0.9135, 0.9252, 0.9333 | 0.9149, 0.9082, 0.6488 | 0.9321, 0.9486, 0.9386 | 0.8796, 0.9185, 0.9117 |
| `evaluative` | (a) private | O | 0.7958, 0.7721, 0.8152 | 0.8004, 0.8287, 0.8131 | 0.8045, 0.7945, 0.7902 | 0.7735, 0.7973, 0.8202 | 0.6971, 0.7384, 0.7394 |
| `evaluative` | (a) private | N | 0.8245, 0.7972, 0.8158 | 0.8152, 0.7939, 0.8135 | 0.7775, 0.8325, 0.3834 | 0.8049, 0.7994, 0.8238 | 0.7301, 0.7453, 0.7524 |
| `comparative_or_contrastive` | (a) private | O | 0.6798, 0.6468, 0.6936 | 0.7755, 0.7850, 0.8142 | 0.8608, 0.9153, 0.9114 | 0.8420, 0.8035, 0.8481 | 0.6201, 0.6805, 0.6786 |
| `comparative_or_contrastive` | (a) private | N | 0.6712, 0.7692, 0.6712 | 0.7847, 0.7847, 0.8117 | 0.8427, 0.8911, 0.2003 | 0.8263, 0.7233, 0.8510 | 0.6581, 0.6572, 0.6805 |
| `causal_or_explanatory` | (a) private | O | 0.8369, 0.8384, 0.8214 | 0.8392, 0.8613, 0.8407 | 0.8276, 0.8596, 0.8369 | 0.8362, 0.8028, 0.8438 | 0.7491, 0.7780, 0.7559 |
| `causal_or_explanatory` | (a) private | N | 0.7976, 0.8346, 0.8293 | 0.8613, 0.8728, 0.8565 | 0.8624, 0.8624, 0.4266 | 0.8238, 0.8271, 0.8029 | 0.7747, 0.7637, 0.7734 |
| `signposting_or_metadiscourse` | (a) private | O | 0.8823, 0.8147, 0.8450 | 0.7652, 0.6830, 0.6598 | 0.7972, 0.7910, 0.8294 | 0.7995, 0.8505, 0.8073 | 0.7384, 0.7671, 0.7671 |
| `signposting_or_metadiscourse` | (a) private | N | 0.8147, 0.8450, 0.8596 | 0.6995, 0.6958, 0.6690 | 0.7436, 0.7799, 0.7737 | 0.8282, 0.8245, 0.8339 | 0.7580, 0.7236, 0.6952 |
| `states_own_conclusion` | (a) private | N | 0.7691, 0.7778, 0.7845 | 0.8116, 0.8100, 0.8114 | 0.8174, 0.7686, 0.5463 | 0.8030, 0.8191, 0.8041 | 0.7939, 0.7763, 0.7954 |
| `role` | (b) public | O | 0.6904, 0.7027, 0.6779 | 0.6879, 0.6877, 0.6845 | 0.6974, 0.7024, 0.7025 | 0.6910, 0.6865, 0.6780 | 0.6993, 0.7161, 0.7045 |
| `role` | (b) public | N | 0.1217, 0.7135, 0.7040 | 0.6914, 0.7076, 0.7082 | 0.6980, 0.7161, 0.3325 | 0.6869, 0.6899, 0.6965 | 0.7060, 0.7277, 0.7045 |
| `hedged` | (b) public | O | 0.8771, 0.8621, 0.8511 | 0.8255, 0.8343, 0.8430 | 0.8562, 0.8640, 0.8647 | 0.8514, 0.8506, 0.8438 | 0.8344, 0.8757, 0.8419 |
| `hedged` | (b) public | N | 0.8529, 0.8705, 0.8496 | 0.8420, 0.8490, 0.8498 | 0.8725, 0.8635, 0.8789 | 0.8428, 0.8267, 0.8428 | 0.8647, 0.8378, 0.8783 |
| `cites_source` | (b) public | O | 0.8194, 0.7762, 0.8589 | 0.8642, 0.8691, 0.9042 | 0.8784, 0.8687, 0.8962 | 0.8867, 0.8700, 0.8919 | 0.8763, 0.8700, 0.9008 |
| `cites_source` | (b) public | N | 0.8189, 0.8409, 0.8547 | 0.8881, 0.9013, 0.8920 | 0.8951, 0.8907, 0.2909 | 0.8914, 0.8882, 0.8818 | 0.8813, 0.8808, 0.8920 |
| `quantified` | (b) public | O | 0.8574, 0.8679, 0.8616 | 0.8616, 0.8765, 0.8290 | 0.8530, 0.8363, 0.8295 | 0.8522, 0.8483, 0.8116 | 0.8591, 0.8654, 0.8391 |
| `quantified` | (b) public | N | 0.3042, 0.8742, 0.8683 | 0.8602, 0.8516, 0.8645 | 0.8444, 0.8551, 0.4654 | 0.8502, 0.8317, 0.8342 | 0.8700, 0.8637, 0.8552 |
| `evaluative` | (b) public | O | 0.7899, 0.7561, 0.7706 | 0.7692, 0.7713, 0.7663 | 0.7758, 0.7635, 0.7768 | 0.7671, 0.7884, 0.7716 | 0.7751, 0.7656, 0.7679 |
| `evaluative` | (b) public | N | 0.7584, 0.7750, 0.7932 | 0.7821, 0.7657, 0.7779 | 0.7752, 0.7772, 0.4583 | 0.7747, 0.7447, 0.7763 | 0.7637, 0.7552, 0.7811 |
| `comparative_or_contrastive` | (b) public | O | 0.7613, 0.7730, 0.7651 | 0.7523, 0.7439, 0.7559 | 0.7787, 0.8060, 0.7966 | 0.7892, 0.7715, 0.7789 | 0.7658, 0.7737, 0.7723 |
| `comparative_or_contrastive` | (b) public | N | 0.7476, 0.7849, 0.8000 | 0.7379, 0.7412, 0.7568 | 0.7880, 0.8009, 0.2440 | 0.7859, 0.7667, 0.7641 | 0.7477, 0.7465, 0.7496 |
| `causal_or_explanatory` | (b) public | O | 0.7658, 0.7434, 0.7626 | 0.7627, 0.7571, 0.7417 | 0.7471, 0.7480, 0.7455 | 0.7332, 0.7534, 0.7252 | 0.7468, 0.7618, 0.7432 |
| `causal_or_explanatory` | (b) public | N | 0.7555, 0.7558, 0.7328 | 0.7581, 0.7484, 0.7532 | 0.7624, 0.7605, 0.3867 | 0.7207, 0.7414, 0.7385 | 0.7445, 0.7535, 0.7383 |
| `signposting_or_metadiscourse` | (b) public | O | 0.8470, 0.8357, 0.8383 | 0.8262, 0.8216, 0.8428 | 0.8363, 0.8351, 0.8259 | 0.8176, 0.8195, 0.8289 | 0.8187, 0.8324, 0.8240 |
| `signposting_or_metadiscourse` | (b) public | N | 0.8339, 0.8349, 0.8425 | 0.8235, 0.8238, 0.8257 | 0.8490, 0.8175, 0.8367 | 0.8327, 0.8157, 0.8177 | 0.8307, 0.8335, 0.8189 |
| `states_own_conclusion` | (b) public | N | 0.8126, 0.8052, 0.7966 | 0.8192, 0.8107, 0.8111 | 0.8334, 0.8293, 0.6053 | 0.8177, 0.8032, 0.8225 | 0.8118, 0.8129, 0.8091 |

**Under 0.60, all from the two failed models:**

- Fold 0, seed 84001 (heads `role` and `quantified`): `role` 0.2513 on (a) and 0.1217 on (b); `quantified` 0.4092 and 0.3042. In training it reached 0.9797 on `role` and 0.9163 on `quantified`. Seven of its other heads were stalled and replaced.
- Fold 2, seed 84003 (heads `role`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `states_own_conclusion`): on (a) `role` 0.4285, `cites_source` 0.3323, `evaluative` 0.3834, `comparative_or_contrastive` 0.2003, `causal_or_explanatory` 0.4266, `states_own_conclusion` 0.5463; on (b) `role` 0.3325, `cites_source` 0.2909, `quantified` 0.4654, `evaluative` 0.4583, `comparative_or_contrastive` 0.2440, `causal_or_explanatory` 0.3867. In training it reached at least 0.9753 on every head. Only `hedged` and `signposting_or_metadiscourse` were stalled and replaced.
- **The checks of the freeze do not catch such a model:** the training agreement and the stall at epoch 12 both read the training text. The production checkpoint trains one model on all discovery documents, with no held-out text to show this.

## 8. Training

17 fits: 15 planned and 2 replacements. No fold crashed, and none was run twice.

- **Fold 0, seed 84001 started badly.** At epoch 12, where the frozen rule judges, 7 of its 9 heads were stalled; they use seed 84004.
- **Fold 2, seed 84003 was stalled on 2 heads,** `hedged` and `signposting_or_metadiscourse`; they use seed 84004.
- All other heads use seeds 84001 to 84003.

The targets of training, the same in every fold:

<!-- targets -->
| Head | One label | Split | None |
| --- | ---: | ---: | ---: |
| `role` | 4,165 | 1,815 | 57 |
| `hedged` | 5,749 | 264 | 24 |
| `cites_source` | 5,465 | 570 | 2 |
| `quantified` | 5,734 | 297 | 6 |
| `evaluative` | 5,199 | 805 | 33 |
| `comparative_or_contrastive` | 5,699 | 332 | 6 |
| `causal_or_explanatory` | 5,383 | 623 | 31 |
| `signposting_or_metadiscourse` | 5,814 | 207 | 16 |
| `states_own_conclusion` | 5,131 | 868 | 38 |

<!-- folds -->
| Fold | Fits | Training units | Updates a fit | Minutes of training | Lowest training agreement of a model in use | Role labels that differ in the check | Largest difference of a probability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 280 | 6,720 | 89.1 | 0.9163 | 0 | 0.000000 |
| 1 | 3 | 269 | 6,456 | 55.4 | 1.0000 | 0 | 0.000000 |
| 2 | 4 | 314 | 7,536 | 82.8 | 0.9859 | 0 | 0.000000 |
| 3 | 3 | 280 | 6,720 | 50.4 | 1.0000 | 0 | 0.000000 |
| 4 | 3 | 269 | 6,456 | 65.6 | 1.0000 | 0 | 0.000000 |

<!-- fits -->
| Fold | Seed | Minutes | Peak memory (MB) | Lowest training agreement | Lease |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 84001 | 31.5 | 7,802 | 0.8473 | `b665fb1ba6` |
| 0 | 84002 | 18.3 | 7,801 | 1.0000 | `b665fb1ba6` |
| 0 | 84003 | 19.8 | 7,797 | 1.0000 | `b665fb1ba6` |
| 0 | 84004 | 19.1 | 7,803 | 1.0000 | `b665fb1ba6` |
| 1 | 84001 | 17.7 | 7,799 | 1.0000 | `2996a2019f` |
| 1 | 84002 | 19.1 | 7,799 | 1.0000 | `2996a2019f` |
| 1 | 84003 | 18.3 | 7,804 | 1.0000 | `2996a2019f` |
| 2 | 84001 | 17.8 | 7,796 | 1.0000 | `e1a33540f8` |
| 2 | 84002 | 21.0 | 7,797 | 1.0000 | `e1a33540f8` |
| 2 | 84003 | 18.0 | 7,795 | 0.9753 | `e1a33540f8` |
| 2 | 84004 | 25.6 | 7,801 | 1.0000 | `e1a33540f8` |
| 3 | 84001 | 15.7 | 7,802 | 1.0000 | `75d5c33647` |
| 3 | 84002 | 19.0 | 7,804 | 1.0000 | `75d5c33647` |
| 3 | 84003 | 15.5 | 7,800 | 1.0000 | `75d5c33647` |
| 4 | 84001 | 22.7 | 7,800 | 1.0000 | `214f7e817f` |
| 4 | 84002 | 21.3 | 7,802 | 1.0000 | `214f7e817f` |
| 4 | 84003 | 21.4 | 7,804 | 1.0000 | `214f7e817f` |

## 9. Run facts

- **Times (UTC, 2026-12-20):** the five `fit` were queued together at 14:13 and waited behind another project. Fold 0 ran 16:18 to 17:49 on card 0, fold 1 16:49 to 17:45 on card 1, fold 2 17:45 to 19:08 on card 1, fold 3 17:49 to 18:40 on card 0, fold 4 18:40 to 19:46 on card 0. `score` was queued at 19:46 and waited behind another project again; it ran 22:24 to 22:31 on card 1. `evaluate` took 37 seconds, from 22:31.
- **Card time:** 5.72 hours of training, against 4.6 to 5.5 in the freeze. The two replacement fits and a slow first fit on a loaded machine (31.5 minutes) make the difference.
- **Leases:** `ready` `b06a07858f`, `verify-freeze` `5e1006b033`; `fit` folds 0 to 4 `b665fb1ba6`, `2996a2019f`, `e1a33540f8`, `75d5c33647`, `214f7e817f`; `score` `d7caad454d`; `evaluate` `c4abfee0bf`. Claims as frozen: `gpu.3090:1` with `cpu:2` for each fold and `score`, thread caps as claimed. GPU 3 was not used. The fold leases were revised to the measured times, up for the two replacement fits and down for fast folds.
- **Cards:** two RTX 3090s, `bfloat16 autocast`, peak 7,804 MB a fit.
- **Labels:** MV-134's `table-discovery.jsonl` and `table-public.jsonl`, with the digests on `origin/main`; the line of D-165. These records did not change on `origin/main` between the folds.
- **Scoring:** 17 models, 7,241 private positions and 3,360 public sentences, 369.4 seconds.
- **Exit codes:** `ready` 0, `verify-freeze` 0, the five `fit` 0, `score` 0, `evaluate` 0.

The three files that the production checkpoint's freeze (R313/A641) reads, as `sha256sum` printed them in `/work/embed-write/output/moves/mv135-r313`:

```text
ac5f641aa4f62125ae321b6e36e63356562472ce6309305fcf5d9dac301bd79a  results.json
6c78147f957e930fdfd9691425c10b1c7f4416abc8d44fe56096d16015b1bc5a  score/score.json
fded353a9d355e5ab582e131ca7b97938ac939bca914692ac3acd7a5c9c016b1  score/predictions.npz
```

All other files the run wrote, and every model:

```text
6a484b7a57a774288ec59382967a11d97ad681a07abdcde7c93ec7e53ec859a9  fold-0/fold-0/shared-s84001.json
315e6ca7cb827f49058cdbebc8f5996942b9571ba70dc2bbe3d3754690f0511c  fold-0/fold-0/shared-s84001.safetensors
d24bde05d91add9497cb3c4c9260cb2e4173c8792b5e2bf25e811d23943e60d5  fold-0/fold-0/shared-s84002.json
0a8435a44fd3583307f3c94cc9d8c29bed2284a329305f5ec1f2d8c2045f8302  fold-0/fold-0/shared-s84002.safetensors
c179afecad985490c3ec53e60c28bcef01febb2808f1d3b7d55322c1e6998aa6  fold-0/fold-0/shared-s84003.json
965f36d8ed79e0018065aa7e4e8b6635ca7dd6f919c51f6dd5d6b1a823df68f2  fold-0/fold-0/shared-s84003.safetensors
15a01a3b0fc820f416d2482e1fe503d28d0ae81456ee5ad8701394092c846a8e  fold-0/fold-0/shared-s84004.json
001a96b7499684eeb7c051b44dac89984a8d59874aed425b2308ec070fa3a8b3  fold-0/fold-0/shared-s84004.safetensors
8a656fe728cb335458028be692404c7479c28f1e8656116a7fc65d1bb58b525f  fold-0/fold_summary.json
4bbe4c86adc992c0c6160c338dc2059584b18ab26f50b8d04be3d7095dd5798f  fold-0/inputs/config.json
02046368a165f94dec734200a56e823160a5c03a99a17b37b7e91b1964706217  fold-0/inputs/report.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  fold-0/inputs/sections.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  fold-0/inputs/table.jsonl
6b77d6cf1888177e38ee8d51da0da3cb97c3143b524b0b9e4962512cc3617cfe  fold-0/plan.json
a885f012f94eedb3d22ca3fdd278fdf262383fc397983ebd5926f695b0a2acd2  fold-1/fold-1/shared-s84001.json
b39ecaf1bdd9a8cb7c026dcc0bd884337f4f34e88556da02707ab751aa1e89c9  fold-1/fold-1/shared-s84001.safetensors
3d1b8eb39c66fb19108eec592c6ce5d859b7a7325d6fc8ec3a76bff086c3bc6b  fold-1/fold-1/shared-s84002.json
cf95497787ede503f8ad91a539058ad6391b90538708751666281a49bf9c3c08  fold-1/fold-1/shared-s84002.safetensors
2432364b63eb23003d3ed782943d3a522ed30cd9326fe8223485ed7eac82ba60  fold-1/fold-1/shared-s84003.json
ce472c72800c61c56049f01ebd2924c0524a54cdf3588e2884bef3cb0ad52654  fold-1/fold-1/shared-s84003.safetensors
630c170b0cfada153fdfa47ad0b9798978ccab44f75ee771b59d1107ca1a8c9d  fold-1/fold_summary.json
4bbe4c86adc992c0c6160c338dc2059584b18ab26f50b8d04be3d7095dd5798f  fold-1/inputs/config.json
02046368a165f94dec734200a56e823160a5c03a99a17b37b7e91b1964706217  fold-1/inputs/report.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  fold-1/inputs/sections.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  fold-1/inputs/table.jsonl
bbc765cca7e6311307dee8a98f9d3d15e8a6644f1b5f5d50c9a4bbf18426fc8e  fold-1/plan.json
16aae0d8d11eae10e28e1529e7c8fddb9175b5f2e312327d29d7c020de294d49  fold-2/fold-2/shared-s84001.json
43171167e65522d8474dceee22e33be2f28e78eb241bbff06ebae864ca651fde  fold-2/fold-2/shared-s84001.safetensors
eb220774da53c5b45d91b2d199e952ee48d3f8bcce4990424d4adc84fb036caf  fold-2/fold-2/shared-s84002.json
d072f7b29dd14d80e95bf9fbca71b87c5d4097d8ecc9523b543e9e53e7b8ab12  fold-2/fold-2/shared-s84002.safetensors
7f4598f4e242b03a523e711d00a9072a03b04fc3aec7795a0ec01384f20cad3d  fold-2/fold-2/shared-s84003.json
28d494b441863f1c4aa4d3b8f64b324aa26542594d9992232a9cfe0d9648f616  fold-2/fold-2/shared-s84003.safetensors
3ffb328d9ca039b9a64fc7eff236a6294b141cc2ac033d07823270167821fd52  fold-2/fold-2/shared-s84004.json
5970f2eb838536138cdcd73aa96be9f09bfc164d5ab71ee31510f6990578be61  fold-2/fold-2/shared-s84004.safetensors
f91b4d28a0301821de4dd230df01b10e6cafa78a0877293e43cd6571df6a9927  fold-2/fold_summary.json
4bbe4c86adc992c0c6160c338dc2059584b18ab26f50b8d04be3d7095dd5798f  fold-2/inputs/config.json
02046368a165f94dec734200a56e823160a5c03a99a17b37b7e91b1964706217  fold-2/inputs/report.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  fold-2/inputs/sections.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  fold-2/inputs/table.jsonl
94601d65f0bef5297391b670dbdb20747b410a5c819e495bec1ffb3986b6892d  fold-2/plan.json
a796aee7d4b0a265d12c819c808f5e3ea69b9d1d06fb3cdcdea6405fac27d47a  fold-3/fold-3/shared-s84001.json
e3db75ed96f727f76d1c1ca9f2a9366d6196f47c22da61b748e4a421eb54242a  fold-3/fold-3/shared-s84001.safetensors
750ed228bb78d5736f7e76af0f27c050ce5c078d13fe0baa23c5158641f63fe8  fold-3/fold-3/shared-s84002.json
070a8b79d9205befcf36358aed563b45055d3a5cc0bd85b6c136b2782b5572ec  fold-3/fold-3/shared-s84002.safetensors
5d15fc9f5a9488667da6a1ab41c85b8e93ce91272471080059d716c414089b83  fold-3/fold-3/shared-s84003.json
70f20317f2e5484055903e0039a287d6cdbb5cdac9b3a08a9060e9df1f419527  fold-3/fold-3/shared-s84003.safetensors
a704d092daf969206f9d4d5ef72f68f18a30cd26abdab94a7076f250dce14a3c  fold-3/fold_summary.json
4bbe4c86adc992c0c6160c338dc2059584b18ab26f50b8d04be3d7095dd5798f  fold-3/inputs/config.json
02046368a165f94dec734200a56e823160a5c03a99a17b37b7e91b1964706217  fold-3/inputs/report.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  fold-3/inputs/sections.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  fold-3/inputs/table.jsonl
7dd407a4ed2c953557acf80a4e967c53ed3d1f4a41fac8908287a32bbf92fc5d  fold-3/plan.json
b6335209b7183f62a722d3aa36ac44c322ba33e28dcb496a74d28c984428f369  fold-4/fold-4/shared-s84001.json
b11f585bae7fbc873844c8df596eb17d484f3d4ab881c696a6ecb8189ebd8125  fold-4/fold-4/shared-s84001.safetensors
195135da69587295538763bb8190b10233b302ae7838e22b086ab4cf1588a1ef  fold-4/fold-4/shared-s84002.json
cc9ab2c4b26c2b8ae0024d966a75739f72586f66dd5932e1019e1901e2a9d3d4  fold-4/fold-4/shared-s84002.safetensors
9fa6d9c05422444fb29b7d2395d961530c643ce6463e1d2ad980e41875859aa8  fold-4/fold-4/shared-s84003.json
bc1d266184acbc4062fefca87d9a03cafc0e12c44108e1c5170a38302bf82221  fold-4/fold-4/shared-s84003.safetensors
bc05dcf62659617efdeec77e2d0cf4bd63f90cf49d1f381f8077af2dbd29bf69  fold-4/fold_summary.json
4bbe4c86adc992c0c6160c338dc2059584b18ab26f50b8d04be3d7095dd5798f  fold-4/inputs/config.json
02046368a165f94dec734200a56e823160a5c03a99a17b37b7e91b1964706217  fold-4/inputs/report.json
276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1  fold-4/inputs/sections.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  fold-4/inputs/table.jsonl
8d65e23899d6d10d2fab55c6143d5c64cd0dd9ebfb3bcb1a3e2598d5a68a95fc  fold-4/plan.json
732147ff3847d3e52c49443611fc06f65ef64f031ac11af7651fed9b71b9e43f  freeze.json
```
