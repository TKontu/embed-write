# MV-126 · Does the public top-up set make the role model better? Step 2 results

> **Standing (D-034, D-110, D-112, D-115, D-119):** LLM-built and provisional, `$0.00` USD, local and offline. No expert or operator judgment, not a gate pass, and it decides nothing for MV-33, MV-43, MV-44 or MV-46. The locked private `test_half` is not read; only its list of document ids is compared. The D-023 clean-room audit recomputed the figures of `results.json` with 0 differences and asked for the after-the-fact notes below (PR #1671).

- **Row and lane:** MV-126 Step 2 of `docs/todo-09-corpus.md`, lane `R313/A585`, Claude Code CLI, Claude Opus 5.5, pinned base `6c058e25b93830806961169da6f492e96b5a8795`.
- **Frozen by:** `docs/discovery/d119-mv126-topup-effect-r313.md` and `experiments/preregistration/d119_mv126_topup_effect.json`, audited in PR #1661. No frozen file was changed.

**Plain reading: partly, and at a price.** With this set added, the recipe assigns roles better on public sections it was not trained on (+0.0357, 95 % interval +0.0049 to +0.0720), and private text loses no more than the margin of 0.02. But one mark, `comparative_or_contrastive`, gets clearly worse on public text (-0.1220). And over all public sentences, reading (c), the role gain is absent (+0.0005). The role gain is also fragile: without one failed model of the 15, its interval would include 0 (after the fact, by the audit; see Training).

## Pre-registered verdicts

Verbatim from `results.json`. The rules are in the frozen record.

### Verdicts

| Verdict | Value |
| --- | --- |
| `topup_effect_verdict` | `topup_helps_public_without_private_harm` |
| `topup_marks_verdict` | `marks_harmed` |

### Conditions

| Condition | Value |
| --- | --- |
| `enough_public_sentences` | `true` |
| `public_gain` | `true` |
| `public_loss` | `false` |
| `private_loss_excluded` | `true` |
| `private_loss` | `false` |

- **Role:** the lower end is above 0 on (b) (+0.0049) and above the margin on (a) (-0.0138). That meets the frozen rule, narrowly on (b): checked after the fact, the lower end falls to 0 or below when any one of 3 of the 15 models is left out (see Training).
- **Marks:** one of the 14 differences read by this verdict has its upper end below the margin: `comparative_or_contrastive` on (b), -0.1871 to -0.0666. One is enough for `marks_harmed`.
- **The two verdicts stand side by side.** Neither cancels the other, and the freeze defines no combined verdict.
- **"Helps" and "harmed" describe the recipe with this set, not the labels.** See the limits below.

## What is compared

MV-84's recipe was trained again on the same five document folds with the same seeds. The one change: OOD-05's public role labels join the training part of every fold. MV-84's stored predictions are the baseline and were not refitted. All figures are Cohen's kappa against labels on which two local language models agree. Intervals are 95 %, from whole-document bootstrap draws, both models read on the same draw.

| Reading | What it is | Read by a verdict |
| --- | --- | --- |
| (a) `private` | Private sentences, out of fold, mean of 3 seeds | yes |
| (b) `public_clean`, primary | Public evaluation sentences in sections without a top-up row, mean of 15 models | yes |
| (c) `public_all_context_exposed` | All public evaluation sentences, also those in top-up sections | **no** |

**(b) is not fully new text:** its documents are shared with the top-up set, only the sections are not. **(c) is context-exposed:** the new models were trained on labels in some of the same sections.

### Populations

| Population | Figure | Value |
| --- | --- | ---: |
| `private` | `sentences` | 6,037 |
| `private` | `agreed_role_sentences` | 4,102 |
| `public_all` | `sentences` | 3,360 |
| `public_all` | `documents` | 40 |
| `public_all` | `agreed_role_sentences` | 2,171 |
| `public_clean` | `sentences` | 1,372 |
| `public_clean` | `documents` | 37 |
| `public_clean` | `agreed_role_sentences` | 890 |
| `public_clean` | `sections_dropped` | 140 |
| `public_clean` | `documents_shared_with_topup` | 36 |

## Role

| Reading | Sentences | Documents | MV-84 | With top-up | Difference | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `private` | 4,102 | 24 | 0.7257 [0.6850, 0.7521] | 0.7189 [0.6825, 0.7438] | -0.0068 | [-0.0138, +0.0015] |
| `public_clean` | 890 | 37 | 0.6994 [0.6633, 0.7280] | 0.7351 [0.7010, 0.7674] | +0.0357 | [+0.0049, +0.0720] |
| `public_clean_stem` | 674 | 27 | 0.7044 [0.6649, 0.7363] | 0.7538 [0.7155, 0.7947] | +0.0494 | [+0.0088, +0.0945] |
| `public_clean_prose` | 216 | 10 | 0.6512 [0.5828, 0.7058] | 0.6411 [0.5663, 0.6739] | -0.0100 | [-0.0805, +0.0500] |
| `public_all_context_exposed` | 2,171 | 40 | 0.7337 [0.7044, 0.7604] | 0.7343 [0.7093, 0.7587] | +0.0005 | [-0.0217, +0.0245] |

STEM and prose are parts of (b) and are read by no verdict. MV-84's intervals differ slightly from those in its own record, because the bootstrap draws here use another seed.

### Each role against the rest

Read by no verdict. Sixteen intervals are shown without a correction for looking many times.

### Roles, private

| Role | Positives | Sentences | Documents | MV-84 | With top-up | Difference | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 303 | 4,102 | 24 | 0.8246 [0.6651, 0.8958] | 0.8217 [0.6901, 0.8840] | -0.0029 | [-0.0433, +0.0537] |
| `state_limitation_or_caveat` | 279 | 4,102 | 24 | 0.6767 [0.6137, 0.7220] | 0.6664 [0.6077, 0.7095] | -0.0103 | [-0.0342, +0.0154] |
| `compare_or_contrast` | 147 | 4,102 | 24 | 0.6198 [0.5204, 0.7143] | 0.5769 [0.4940, 0.6599] | -0.0429 | [-0.0929, +0.0043] |
| `define_or_classify` | 159 | 4,102 | 24 | 0.7186 [0.6424, 0.7720] | 0.7138 [0.6216, 0.7709] | -0.0048 | [-0.0357, +0.0226] |
| `describe_method_or_procedure` | 302 | 4,102 | 24 | 0.7258 [0.6689, 0.7861] | 0.7193 [0.6524, 0.7837] | -0.0065 | [-0.0399, +0.0216] |
| `report_finding_or_observation` | 1500 | 4,102 | 24 | 0.7408 [0.6810, 0.7739] | 0.7413 [0.6829, 0.7781] | +0.0006 | [-0.0104, +0.0150] |
| `explain_mechanism_or_cause` | 514 | 4,102 | 24 | 0.7318 [0.6978, 0.7585] | 0.7196 [0.6878, 0.7454] | -0.0122 | [-0.0300, +0.0110] |
| `provide_background_or_context` | 790 | 4,102 | 24 | 0.6997 [0.6619, 0.7361] | 0.6916 [0.6439, 0.7341] | -0.0081 | [-0.0283, +0.0107] |

### Roles, public_clean

| Role | Positives | Sentences | Documents | MV-84 | With top-up | Difference | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `propose_or_recommend` | 44 | 890 | 37 | 0.5391 [0.3172, 0.6951] | 0.7751 [0.6938, 0.8412] | +0.2360 | [+0.0828, +0.4484] |
| `state_limitation_or_caveat` | 83 | 890 | 37 | 0.6466 [0.4870, 0.7374] | 0.5932 [0.4592, 0.6970] | -0.0533 | [-0.1329, +0.0286] |
| `compare_or_contrast` | 59 | 890 | 37 | 0.6419 [0.5198, 0.7316] | 0.5883 [0.4121, 0.7220] | -0.0536 | [-0.2228, +0.0830] |
| `define_or_classify` | 90 | 890 | 37 | 0.7987 [0.7083, 0.8755] | 0.8417 [0.7685, 0.9050] | +0.0430 | [-0.0414, +0.1282] |
| `describe_method_or_procedure` | 173 | 890 | 37 | 0.7891 [0.7413, 0.8375] | 0.8267 [0.7733, 0.8787] | +0.0376 | [-0.0105, +0.0853] |
| `report_finding_or_observation` | 142 | 890 | 37 | 0.6444 [0.5588, 0.7324] | 0.6464 [0.5418, 0.7334] | +0.0020 | [-0.0924, +0.0791] |
| `explain_mechanism_or_cause` | 125 | 890 | 37 | 0.6867 [0.5839, 0.7642] | 0.7659 [0.6940, 0.8236] | +0.0792 | [+0.0205, +0.1544] |
| `provide_background_or_context` | 153 | 890 | 37 | 0.6967 [0.6238, 0.7560] | 0.7303 [0.6592, 0.7977] | +0.0336 | [-0.0330, +0.1036] |

- **The gain on (b) is small and its interval wide.** It may be close to nothing or twice as large.
- **Reading (c) does not show it.** (c) holds the 890 sentences of (b) and 1,281 more from the 140 sections that carry top-up rows. There the opposite was to be expected, since the new models saw those sections. What happened there, counted after the fact by the audit: -0.0241 [-0.0513, +0.0060] on those 1,281 sentences, which cancels the gain on (b). No verdict reads (c) and the cause was not looked into, but the gain should not be quoted without it.
- **Prose is open.** STEM gains +0.0494; prose shows -0.0100 with an interval from -0.0805 to +0.0500, from 216 sentences in 10 documents.
- **Private text:** -0.0068, from -0.0138 to +0.0015. This excludes a loss beyond the margin, not a small loss.
- **Single roles:** on (b) the largest change is `propose_or_recommend`, 0.5391 to 0.7751, on only 44 positives. `explain_mechanism_or_cause` is the only other interval that excludes 0. `compare_or_contrast` is lower on both readings (-0.0429 and -0.0536), with intervals that include 0.

## Marks

The top-up set holds no mark label and gives the mark heads no loss. They can move only through the shared encoder.

### Marks, private

| Mark | Sentences | Documents | MV-84 | With top-up | Difference | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hedged` | 5,749 | 24 | 0.8725 [0.8426, 0.9120] | 0.8679 [0.8376, 0.9091] | -0.0046 | [-0.0178, +0.0115] |
| `cites_source` | 5,465 | 24 | 0.7647 [0.6698, 0.8570] | 0.7697 [0.6728, 0.8613] | +0.0050 | [-0.0073, +0.0213] |
| `quantified` | 5,734 | 24 | 0.9328 [0.8984, 0.9510] | 0.9262 [0.8880, 0.9437] | -0.0067 | [-0.0201, +0.0057] |
| `evaluative` | 5,199 | 24 | 0.7984 [0.7663, 0.8337] | 0.8015 [0.7720, 0.8305] | +0.0031 | [-0.0072, +0.0130] |
| `comparative_or_contrastive` | 5,699 | 24 | 0.7891 [0.7254, 0.8453] | 0.7527 [0.6811, 0.8072] | -0.0364 | [-0.0786, +0.0021] |
| `causal_or_explanatory` | 5,383 | 24 | 0.8344 [0.7879, 0.8613] | 0.8358 [0.7832, 0.8643] | +0.0014 | [-0.0120, +0.0102] |
| `signposting_or_metadiscourse` | 5,814 | 24 | 0.7788 [0.6994, 0.8400] | 0.7939 [0.7158, 0.8531] | +0.0151 | [-0.0060, +0.0373] |

### Marks, public_clean

| Mark | Sentences | Documents | MV-84 | With top-up | Difference | 95 % interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hedged` | 1,317 | 37 | 0.8383 [0.7776, 0.8996] | 0.8112 [0.7655, 0.8683] | -0.0271 | [-0.0867, +0.0359] |
| `cites_source` | 1,326 | 37 | 0.8910 [0.8316, 0.9320] | 0.8624 [0.8023, 0.9078] | -0.0286 | [-0.0496, -0.0073] |
| `quantified` | 1,334 | 37 | 0.8691 [0.7613, 0.9292] | 0.8590 [0.7592, 0.9180] | -0.0101 | [-0.0494, +0.0373] |
| `evaluative` | 1,223 | 37 | 0.8276 [0.7674, 0.8744] | 0.7967 [0.7331, 0.8527] | -0.0310 | [-0.0611, +0.0062] |
| `comparative_or_contrastive` | 1,257 | 37 | 0.8075 [0.6983, 0.8877] | 0.6855 [0.5662, 0.7702] | -0.1220 | [-0.1871, -0.0666] |
| `causal_or_explanatory` | 1,207 | 37 | 0.7926 [0.7385, 0.8402] | 0.7769 [0.7192, 0.8262] | -0.0157 | [-0.0529, +0.0205] |
| `signposting_or_metadiscourse` | 1,277 | 37 | 0.8499 [0.8010, 0.8915] | 0.8344 [0.7764, 0.8895] | -0.0155 | [-0.0621, +0.0300] |

- **`comparative_or_contrastive` falls on public text** from 0.8075 to 0.6855. Private text points the same way (-0.0364), with an interval that just includes 0.
- **`cites_source` is also lower on public text:** -0.0286, from -0.0496 to -0.0073. That is below 0 but not beyond the margin.
- **All 7 marks have a lower point estimate on (b).** None of the 14 intervals lies above 0.
- **The other marks are not shown to be unharmed.** A loss beyond the margin is excluded for 5 of the 14 differences, all on private text. For rare marks the margin is nearly out of reach on (b).
- **The reference for the fallen mark is itself weak.** On public text the two local readers agree on `comparative_or_contrastive` at a kappa of only 0.598 (D-134). This does not explain the fall, since both models are read against the same labels.
- **The failed seed of fold 1 is not the cause** of the fall: there this mark uses three seeds with a training agreement of exactly 1.0.
- **The cause is not known.** The shared encoder gets about half of its updates from sections that train the role head only. That is a possible reason, not a tested one.

## Training

### Folds

| Fold | Seeds trained | Private units | Top-up units | Updates per fit | MV-84 updates | Ratio | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 84001, 84002, 84003 | 280 | 268 | 13,152 | 6,720 | 1.96 | 6,616.5 |
| 1 | 84001, 84002, 84003, 84004 | 269 | 268 | 12,888 | 6,456 | 2.00 | 8,895.7 |
| 2 | 84001, 84002, 84003 | 314 | 268 | 13,968 | 7,536 | 1.85 | 7,246.6 |
| 3 | 84001, 84002, 84003 | 280 | 268 | 13,152 | 6,720 | 1.96 | 6,476.9 |
| 4 | 84001, 84002, 84003 | 269 | 268 | 12,888 | 6,456 | 2.00 | 6,787.0 |

### Fits

| Fold | Seed | Finite | Lowest training agreement | Seconds | Peak memory (MB) | Card | Lease |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 84001 | true | 1.000000 | 2,182.5 | 7,849.52 | NVIDIA GeForce RTX 3090 | 2afa16be8e |
| 0 | 84002 | true | 1.000000 | 2,139.1 | 7,846.32 | NVIDIA GeForce RTX 3090 | 2afa16be8e |
| 0 | 84003 | true | 1.000000 | 2,281.6 | 7,848.54 | NVIDIA GeForce RTX 3090 | 2afa16be8e |
| 1 | 84001 | true | 0.804009 | 2,195.6 | 7,847.74 | NVIDIA GeForce RTX 3090 | b1cc5aabe7 |
| 1 | 84002 | true | 1.000000 | 2,138.7 | 7,848.00 | NVIDIA GeForce RTX 3090 | b1cc5aabe7 |
| 1 | 84003 | true | 1.000000 | 2,063.1 | 7,849.70 | NVIDIA GeForce RTX 3090 | b1cc5aabe7 |
| 1 | 84004 | true | 1.000000 | 2,465.5 | 7,846.49 | NVIDIA GeForce RTX 3090 | b1cc5aabe7 |
| 2 | 84001 | true | 1.000000 | 2,725.9 | 7,847.96 | NVIDIA GeForce RTX 3090 | 662128d04f |
| 2 | 84002 | true | 1.000000 | 2,425.0 | 7,848.72 | NVIDIA GeForce RTX 3090 | 662128d04f |
| 2 | 84003 | true | 1.000000 | 2,084.1 | 7,852.18 | NVIDIA GeForce RTX 3090 | 662128d04f |
| 3 | 84001 | true | 0.999740 | 2,224.6 | 7,849.42 | NVIDIA GeForce RTX 3090 | fc82217aa2 |
| 3 | 84002 | true | 1.000000 | 2,151.9 | 7,849.89 | NVIDIA GeForce RTX 3090 | fc82217aa2 |
| 3 | 84003 | true | 1.000000 | 2,087.4 | 7,845.94 | NVIDIA GeForce RTX 3090 | fc82217aa2 |
| 4 | 84001 | true | 1.000000 | 2,498.6 | 7,847.85 | NVIDIA GeForce RTX 3090 | add5e92b14 |
| 4 | 84002 | true | 1.000000 | 2,287.1 | 7,847.16 | NVIDIA GeForce RTX 3090 | add5e92b14 |
| 4 | 84003 | true | 1.000000 | 1,985.4 | 7,845.60 | NVIDIA GeForce RTX 3090 | add5e92b14 |

### Selected seeds

| Fold | Seeds of every head |
| --- | --- |
| 0 | 84001, 84002, 84003 |
| 1 | 84001, 84002, 84003; 84002, 84003, 84004 |
| 2 | 84001, 84002, 84003 |
| 3 | 84001, 84002, 84003 |
| 4 | 84001, 84002, 84003 |

- **16 fits ran, one of them a replacement** (seed `84004`, fold 1). MV-84 needed no replacement in its 15 fits. No fold crashed and none was run again.
- **Why it was needed:** in fold 1, seed `84001` started badly. At epoch 12, where the frozen rule judges, 7 mark heads still had at least 95 % of the loss of a constant guess. They use seeds `84002` to `84004`; `role`, `boosted` and `quantified` keep `84001`.
- **One failed model counts under the frozen rule, for `role` and `quantified`.** In training, that seed reached a training agreement of 0.9149 on `role` and 0.8832 on `quantified`, against 1.0 in almost every other case. `quantified` passed the stall bar narrowly, at 0.931 of the constant-guess loss. Both are above the frozen floor of 0.60. Each is one of three seeds in fold 1's part of (a) and one of 15 models in (b). On text it was not trained on, it collapsed (after the fact, by the audit, from the stored predictions):

  | Fold 1, seed 84001 | This model | Same fold, the two other seeds | MV-84, same fold and seed |
  | --- | ---: | ---: | ---: |
  | `role`, private held-out | 0.209 | 0.726, 0.724 | 0.725 |
  | `role`, clean public | 0.114 | 0.693, 0.683 | 0.677 |
  | `quantified`, private held-out | 0.234 | 0.921, 0.923 | 0.927 |

- **How much the role gain rests on single models (after the fact, by the D-023 audit, from the stored predictions; read by no verdict and replacing none):**
  - Without that one model, (b) is +0.0318 [-0.0012, +0.0690], which the frozen rule would read as `no_clear_difference`. (a) is then -0.0029 [-0.0100, +0.0045].
  - Leaving out one of the 15 models at a time, the lower end on (b) is at or below 0 in 3 of 15 cases: fold 0 seed 84002, fold 1 seed 84001, fold 3 seed 84003.
  - The frozen bootstrap seed gives a high lower end: +0.0049, against +0.0002 to +0.0039 over 20 other seeds. It stays above 0 in all of them.
  - The effect of replacing the failed model for `role` is unknown, because seed 84004's role predictions were not stored.
- **Convergence:** 145 of the 150 selected head slots reach a training agreement of exactly 1.0. The models have memorised their training labels, as MV-84's did. This says nothing about new text.
- **Time:** 35,936.0 s of fitting, 9.98 card hours, against the 13.4 expected. One fit took 1,985 to 2,726 s. Peak memory was 7,852 MB.
- **Updates rose 1.85 to 2.00 times** (column "Ratio").
- **Top-up set:** 639 role labels in 263 sections of 39 documents, in the training part of every fold.
- **Isolation, the same in every fold:** 0 of 24 private documents are among the 29 locked `test_half` documents, 0 among the 7 of MV-33. Mark loss and gradient on a section without mark labels are exactly 0.

## What this does not show

- **Whether the labels help.** The result describes the recipe *with this set*. The set also nearly doubles the number of updates at the same 24 epochs, and its labels come from another reader. These causes cannot be told apart here.
- **That the labels are right.** The top-up labels are one cloud model agreeing with itself. The reference labels are two local models agreeing. No person judged any of them.
- **An answer for a later scheme.** D-132 (2026-12-19, after this freeze) finds that the top-up rows and the private rows follow two different role wordings, and reopens the definitions. This result holds for the present labels only.
- **Transfer to new public documents.** Reading (b) shares its documents with the top-up set.
- **Seed noise.** The intervals cover which documents were drawn, not which seeds were trained.
- **A set like ordinary text.** The top-up set is cue-enriched: cue words steered which sentences were chosen. So no threshold or temperature is fitted on it.
- **Weight of a label.** The role loss is a mean over the labelled sentences of a section, so one top-up label weighs more than one private label.

## Proposed follow-up, not run

- **The fold-0 control `topup_equal_updates`** of the runbook: the same set with fewer epochs, so that the updates match MV-84's. The freeze names both a help and a harm as reasons to run it. It needs its own freeze and three more fits, and one fold cannot repeat the 15-model mean of (b).
- **For the planner:** as trained here, the 15-model mean trades a small, fragile role gain on clean public sections for a clear loss on one mark. The gain of a single checkpoint was not measured. On its own this is weak ground for a production freeze; the planner decides. D-132 also holds any retraining until the definitions are closed.

## Runs

| Stage | Lease | Claim | Card | Ended (UTC) | Run time | Card memory | Exit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| verify-freeze | `1087fc475f` | `cpu:2` | none | 07:50 | under 1m | none | 0 |
| parity check | `f1e317b7b8` | `gpu.3090:1 + cpu:4` | 0 | 07:53 | 1m | 2.1 GB | 0 |
| fit, fold 0 | `2afa16be8e` | `gpu.3090:1 + cpu:4` | 0 | 14:30 | 1h51m | 9.4 GB | 0 |
| fit, fold 1 | `b1cc5aabe7` | `gpu.3090:1 + cpu:4` | 1 | 10:25 | 2h29m | 9.4 GB | 0 |
| fit, fold 2 | `662128d04f` | `gpu.3090:1 + cpu:4` | 0 | 12:17 | 2h02m | 9.3 GB | 0 |
| fit, fold 3 | `fc82217aa2` | `gpu.3090:1 + cpu:4` | 0 | 09:44 | 1h49m | 9.1 GB | 0 |
| fit, fold 4 | `add5e92b14` | `gpu.3090:1 + cpu:4` | 1 | 12:19 | 1h54m | 9.3 GB | 0 |
| score | `eb53cf7982` | `gpu.3090:1 + cpu:4` | 0 | 15:40 | 11m | 2.2 GB | 0 |
| evaluate | `68f8266281` | `cpu:4` | none | 15:47 | 1m | none | 0 |

- **Order as the packet sets it:** freeze check, parity check, the five folds submitted together, then `score` and `evaluate` once each.
- **Parity before any fit:** the frozen `_parity` was called by a small script outside the repository and wrote nothing. A stored MV-84 model gave 0 different role labels on 3,360 sentences, with a largest probability difference of 0.0. `score` repeated the check with the same outcome; the figures here are from `score.json`.
- **Only `-e` differs from the frozen commands:** the folds were submitted with `192m` instead of `160m` and revised once their times were known. Thread caps equal the `cpu` claims.
- **`score`** used 16 models, because fold 1 selects from four seeds. Every reading still averages 3 seeds a fold.
- **Other lanes:** the folds and `score` waited in the queue for other projects and for lane A591. GPU 3 was not used. No pinned file changed on `main` during the run.

## Private artifacts

All in `/work/embed-write/output/moves/mv126-r313/`. Model weights are listed by size only.

| File | Bytes | SHA-256 |
| --- | ---: | ---: |
| `fold-0/fold-0/.lock` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `fold-0/fold-0/shared-s84001.json` | 7,844 | `80e70a9fbbe252f1cc82929e8119c9da2470a014c3287358b7a3af407bde5cb9` |
| `fold-0/fold-0/shared-s84001.safetensors` | 1,579,257,692 | weights, size only |
| `fold-0/fold-0/shared-s84002.json` | 7,834 | `9df55e8ded3718a3da45d066881ffd519dfdc38460df3cbaa8577f04890773da` |
| `fold-0/fold-0/shared-s84002.safetensors` | 1,579,257,692 | weights, size only |
| `fold-0/fold-0/shared-s84003.json` | 7,841 | `574fd99b45584aeefc6c6ffd2b807994e4b38614d229cad5c4ce3631f9a09d0f` |
| `fold-0/fold-0/shared-s84003.safetensors` | 1,579,257,692 | weights, size only |
| `fold-0/fold_summary.json` | 3,520 | `65c99ce2aa1c230c99e47466f83fa47414738a9588412ea23f1161d31a33e4e4` |
| `fold-0/inputs/config.json` | 3,947 | `1942edb716ef5d861ab55c13fa651ccdc2a93bc6b57026c5bd28374ded4a61ea` |
| `fold-0/inputs/report.json` | 726 | `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48` |
| `fold-0/inputs/sections.jsonl` | 5,698,756 | `9130509db66c970739ea6276638aa8fbc2c2d8a135167805a1770a2decc4a374` |
| `fold-0/inputs/table.jsonl` | 5,769,975 | `108baee9a7bc0ead3ff8e229fe45d67b0f2dae20595b831d40dcd1724cccf273` |
| `fold-0/plan.json` | 4,559 | `8e0c81c1395fc2204d68f1930f6e8e07541207d8ba14095e7332dac62a5ba3f8` |
| `fold-1/fold-1/.lock` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `fold-1/fold-1/shared-s84001.json` | 7,847 | `149c34acfa5dc040eec660c79dd3602ae164416af958a597858355cc7771585b` |
| `fold-1/fold-1/shared-s84001.safetensors` | 1,579,257,692 | weights, size only |
| `fold-1/fold-1/shared-s84002.json` | 7,846 | `a837678baad9fa81bc921480084c77726d95b096be14d8a0cdadb040dc5087a7` |
| `fold-1/fold-1/shared-s84002.safetensors` | 1,579,257,692 | weights, size only |
| `fold-1/fold-1/shared-s84003.json` | 7,837 | `2d2f8f4b3ccf60b97b2d2efc0673d7f9fee6854a43ab235984ddd86a1cea2824` |
| `fold-1/fold-1/shared-s84003.safetensors` | 1,579,257,692 | weights, size only |
| `fold-1/fold-1/shared-s84004.json` | 7,840 | `7dd7cd55e20888c1de859cd7ba29210215fa75b1265d67bb95c427fc7537dd09` |
| `fold-1/fold-1/shared-s84004.safetensors` | 1,579,257,692 | weights, size only |
| `fold-1/fold_summary.json` | 4,360 | `41f7d1fd013e707bdd2a85d5a4b4600924c1e0690c2583c97f1d93541aa52e8f` |
| `fold-1/inputs/config.json` | 3,947 | `1942edb716ef5d861ab55c13fa651ccdc2a93bc6b57026c5bd28374ded4a61ea` |
| `fold-1/inputs/report.json` | 726 | `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48` |
| `fold-1/inputs/sections.jsonl` | 5,698,756 | `9130509db66c970739ea6276638aa8fbc2c2d8a135167805a1770a2decc4a374` |
| `fold-1/inputs/table.jsonl` | 5,769,975 | `7f2a5a38bbfa0a990192b20d17f35b6cb709d0a6136f64cf0c32c72458036b8b` |
| `fold-1/plan.json` | 4,558 | `5f0c847afdad99fb66c5d0c158e0c80defd99da771f1e19cd9006a8bd7688026` |
| `fold-2/fold-2/.lock` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `fold-2/fold-2/shared-s84001.json` | 7,848 | `e65ae85391fdbf067555b5d9d3a97fc40f1e10b6813fb974189c4f7193e0b50f` |
| `fold-2/fold-2/shared-s84001.safetensors` | 1,579,257,692 | weights, size only |
| `fold-2/fold-2/shared-s84002.json` | 7,841 | `30776eee325b412eb4f7beb2cb1bde712dd4e0ca354dfbdb1be150a75554fe27` |
| `fold-2/fold-2/shared-s84002.safetensors` | 1,579,257,692 | weights, size only |
| `fold-2/fold-2/shared-s84003.json` | 7,834 | `d71254da263e9d7aaa90a0b568a702a4b81ea02d37f20784db56bf795a7419e9` |
| `fold-2/fold-2/shared-s84003.safetensors` | 1,579,257,692 | weights, size only |
| `fold-2/fold_summary.json` | 3,520 | `37761dcca481e81cad8290a418783bbb50f7afcc309dee5db16f3585c0e1134f` |
| `fold-2/inputs/config.json` | 3,947 | `1942edb716ef5d861ab55c13fa651ccdc2a93bc6b57026c5bd28374ded4a61ea` |
| `fold-2/inputs/report.json` | 726 | `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48` |
| `fold-2/inputs/sections.jsonl` | 5,698,756 | `9130509db66c970739ea6276638aa8fbc2c2d8a135167805a1770a2decc4a374` |
| `fold-2/inputs/table.jsonl` | 5,769,975 | `16df73709146f181b09406855ffcb3002104ae83ab0947bb1734ca52ad1b312f` |
| `fold-2/plan.json` | 4,555 | `dde287966d18299dae03a4f2fc90d4d927316439ac3d0ef6aef86897da36bba2` |
| `fold-3/fold-3/.lock` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `fold-3/fold-3/shared-s84001.json` | 7,869 | `89b4bf00498806569ce81f8208348824f2c28ddd9d84de5a2603019be057faec` |
| `fold-3/fold-3/shared-s84001.safetensors` | 1,579,257,692 | weights, size only |
| `fold-3/fold-3/shared-s84002.json` | 7,852 | `3b8d68a5cee0830538c0f23c45bd7474fe08d79360c532cd370311320ae11f09` |
| `fold-3/fold-3/shared-s84002.safetensors` | 1,579,257,692 | weights, size only |
| `fold-3/fold-3/shared-s84003.json` | 7,855 | `e91f674e31116804f3be311cfa03d225721d6cde940dc590a36c14d82307198d` |
| `fold-3/fold-3/shared-s84003.safetensors` | 1,579,257,692 | weights, size only |
| `fold-3/fold_summary.json` | 3,549 | `36f555c8597d5b8ce4e517b63b2a42f33b798d364039d936e902dc18c9c8286d` |
| `fold-3/inputs/config.json` | 3,947 | `1942edb716ef5d861ab55c13fa651ccdc2a93bc6b57026c5bd28374ded4a61ea` |
| `fold-3/inputs/report.json` | 726 | `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48` |
| `fold-3/inputs/sections.jsonl` | 5,698,756 | `9130509db66c970739ea6276638aa8fbc2c2d8a135167805a1770a2decc4a374` |
| `fold-3/inputs/table.jsonl` | 5,769,975 | `859cb54b9e96b35f56780a04690c6909a075968987c83509f1df490ca6e5088b` |
| `fold-3/plan.json` | 4,554 | `a8db9f0e32669f7859c4fdc3fee89f9336c6601015493745c1e1a569531f58e0` |
| `fold-4/fold-4/.lock` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `fold-4/fold-4/shared-s84001.json` | 7,851 | `a4ca3bd4b0cc48ba5caf1b5926d1ff43830088c791a0f8564d77ecc00f14de41` |
| `fold-4/fold-4/shared-s84001.safetensors` | 1,579,257,692 | weights, size only |
| `fold-4/fold-4/shared-s84002.json` | 7,849 | `01579178b796c76806a8eed5420e6de8032833a8e36676d12761da242704caa1` |
| `fold-4/fold-4/shared-s84002.safetensors` | 1,579,257,692 | weights, size only |
| `fold-4/fold-4/shared-s84003.json` | 7,846 | `78ab3a93815a9ed1fb8962b267565870ac0861539bbab30f0c5611eb857f711c` |
| `fold-4/fold-4/shared-s84003.safetensors` | 1,579,257,692 | weights, size only |
| `fold-4/fold_summary.json` | 3,517 | `95ddc31a749bc253a491d0cc004e5ce1027631612ccfe7d0fed4f2bbb2dd1e79` |
| `fold-4/inputs/config.json` | 3,947 | `1942edb716ef5d861ab55c13fa651ccdc2a93bc6b57026c5bd28374ded4a61ea` |
| `fold-4/inputs/report.json` | 726 | `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48` |
| `fold-4/inputs/sections.jsonl` | 5,698,756 | `9130509db66c970739ea6276638aa8fbc2c2d8a135167805a1770a2decc4a374` |
| `fold-4/inputs/table.jsonl` | 5,769,975 | `e95fe3024b6f95aa8709148be29f263c69c32ab65fafdfc47cde2f5daa837757` |
| `fold-4/plan.json` | 4,556 | `1ec87f5eee4655e0a303d4d597e18bd3b835505c6f12a4658bc4f662f9ce9600` |
| `freeze.json` | 20,191 | `4a6cc43ceaabfa8e3bbf8e208d2191088be4c0eb4a5747d3ee7da8587d0771fd` |
| `results.json` | 20,280 | `b664f921560949b834c16909a6d41da613809c2fc1c2d1f6584d79f30a038403` |
| `score/predictions.npz` | 8,188,501 | `288347add6fa3bb539eee73354d7ff002d427c714138ca00709ae725ed4e4422` |
| `score/score.json` | 2,238 | `b8dfedcd671cbded2f693e421dadf8a0813c6ef9ef8ab5db51087067209a47c9` |
