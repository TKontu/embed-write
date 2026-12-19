# MV-122 · D-119 production checkpoint and calibrated serve bundle: Step 2 results

> **Disclaimer (D-034, D-110, D-112, D-115, D-119):** strictly **LLM-built / provisional**, `$0.00` USD, everything local and offline. It carries **no expert or operator judgment**, is **not a gate pass**, is **unwired by design**, and **decides nothing for MV-33, MV-43, MV-44 or MV-46**. The locked private `test_half` is untouched: no stage read its text. **No figure here estimates how well this checkpoint generalises**; that is `MV-123`, which needs the operator.

- **Lane:** R313/A570, Step 2 of `MV-122` (`docs/todo-09-corpus.md`), run on 2026-12-18 and 2026-12-19 (UTC) at base `51b4540e75cdbbbc6653fadd4bc7bac85b75a7bf`.
- **Frozen by:** `docs/discovery/d119-mv122-production-checkpoint-r313.md` and `experiments/preregistration/d119_mv122_production_checkpoint.json`. No frozen file was changed.
- **Outcome:** `production_bundle_ready`. All five stages ran once and exited 0. The first seed (`122001`) was accepted and no replacement seed was used.

## Pre-registered verdicts

Verbatim from `verify-bundle` (`results.json`). The rules are in the frozen record.

| Verdict | Value |
| --- | --- |
| `isolation_verdict` | `isolated` |
| `training_verdict` | `trained_ok` |
| `calibration_verdict` | `calibration_improves` |
| `serve_verdict` | `serve_ready` |
| `production_bundle_verdict` | `production_bundle_ready` |

`production_bundle_ready` means the run was isolated, the fit converged, the bundle reproduces the trained model within the latency bar, and the calibration figures are finite. It is not a statement about quality on unseen text.

## What each stage measures

| Stage | What is measured | What it does not show |
| --- | --- | --- |
| `train` | Agreement with the labels the model was trained on | Held-out quality |
| `calibrate` | MV-84's 15 fold models (5 folds, 3 seeds) on their held-out sentences | Anything about this checkpoint: it made none of these predictions |
| `verify-bundle` | Load-and-predict parity, timing, and agreement carried from the training set | Held-out quality or product latency |

**None of these is a generalisation estimate for this checkpoint.** The calibration values are transferred from models trained on about 80% of the documents to one trained on all of them, and nothing in this run can test that transfer.

## Population and labels

- 24 non-MV-33 discovery documents, 327 sections, 353 units, 6,037 labelled sentences.
- The reference labels are MV-84's, built by two local LLM readers. "Agreed" means that both readers gave the same answer. No person made any of them.
- **No public top-up.** The default command ran without `--topup-dir` (`topup = null`, `topup_used = false`). `calibrate` fits temperatures and thresholds only on MV-84's out-of-fold predictions, so a checkpoint trained with the top-up would carry calibration from models that never saw it (material finding of the D-034 audit, PR #1638). A checkpoint with the top-up needs its own freeze.

| Isolation figure | Value |
| --- | --- |
| `discovery_docs` | 24 |
| `test_half_docs_checked` | 29 |
| `mv33_docs_checked` | 7 |
| `test_half_docs_overlap` | 0 |
| `mv33_docs_overlap` | 0 |
| `i9_violations` | 0 |

The overlaps compare document ids only. `i9_violations` is a **constant of the default path, not a measurement**: the frozen code writes a literal 0.

### `epistemic_certainty`: read this before using the head

- It was trained on MV-84's `boosted` column under a new name. Only **1,201 of 6,037 sentences (19.9%)**, the MV-73 rows, were read with the new definition. The other **4,836 (80.1%)** used the older, looser `boosted` definition.
- The D-117 advisory asked to mask agreed positives that rest on a bare "must" or "shall". **That mask was not applied.**
- There are only 53 agreed positives.
- MV-84's audited agreement for this head is kappa **0.4589**, below the 0.60 bar. The head is in the schema **by ruling (D-117, D-119)**, not because it passed.
- Its positive weight of 10 is MV-84's own value for `boosted`, carried over unchanged.

**On all heads:** MV-84's audited kappas score the mean of three seeds. They therefore overstate what a one-seed checkpoint like this one can be expected to reach.

## Training (`train`)

| Figure | Value |
| --- | --- |
| Seed | `122001` |
| Finite | `true` |
| Stalled heads | 0 |
| Updates | 8,472 |
| Fit time | 1341.2 s |
| Peak VRAM while training | 7800.72 MB |
| Precision | bfloat16 autocast |
| Card | NVIDIA GeForce RTX 3090 |
| Minimum training agreement (bar 0.60) | 1.0 |

The recipe is MV-84's. The mark loss weights are 1/8 because there are now 8 marks: this keeps the marks' total weight equal to the role head's, as 1/9 did for MV-84's 9 marks.

Training agreement is the share of agreed sentences where the model gives the label it was trained on. The class-share loss is the reference loss of a constant guess, used only to detect a stalled fit. The last column counts every sentence with a training target, including those where the readers disagreed.

| Head | Training agreement | Agreed sentences | Class-share loss | Training targets |
| --- | --- | --- | --- | --- |
| `role` | 1.0 | 4,102 | 1.850684 | 5,940 |
| `hedged` | 1.0 | 5,749 | 0.296549 | 6,013 |
| `epistemic_certainty` | 1.0 | 5,925 | 0.290315 | 6,015 |
| `cites_source` | 1.0 | 5,465 | 0.400575 | 6,035 |
| `quantified` | 1.0 | 5,734 | 0.479882 | 6,031 |
| `evaluative` | 1.0 | 5,199 | 0.543497 | 6,004 |
| `comparative_or_contrastive` | 1.0 | 5,699 | 0.235230 | 6,031 |
| `causal_or_explanatory` | 1.0 | 5,383 | 0.526414 | 6,006 |
| `signposting_or_metadiscourse` | 1.0 | 5,814 | 0.236412 | 6,021 |

**Agreement of 1.0 on every head means that the model has memorised its training labels.** It shows that the fit converged and says nothing about new text.

## Calibration (`calibrate`)

Population: MV-84's out-of-fold predictions on agreed sentences, with the three seeds pooled as single-model predictions (so each sentence counts three times). Reference: the LLM-built agreed labels. "Nested" scores each fold with values fitted on the other four. The served values are fitted on all five folds. Figures are rounded to six decimals; full precision is in `calibration.json`.

### Served values

| Head | Temperature | Mark threshold |
| --- | --- | --- |
| `role` | 1.514274 | see role cutoff |
| `hedged` | 1.231500 | 0.325 |
| `epistemic_certainty` | 1.285091 | 0.375 |
| `cites_source` | 1.292209 | 0.275 |
| `quantified` | 1.181567 | 0.325 |
| `evaluative` | 1.241251 | 0.375 |
| `comparative_or_contrastive` | 1.181663 | 0.25 |
| `causal_or_explanatory` | 1.243281 | 0.425 |
| `signposting_or_metadiscourse` | 1.361173 | 0.3 |

### Role cutoff

- `role_accept_tau` = **0.7166348850787811**. It is **not null**, so the bundle accepts some roles and abstains on the rest. This had to be checked because `production_bundle_ready` can also be reached with a null cutoff, which always abstains.

| `nested_triage` | Value |
| --- | --- |
| `coverage` | 0.629693 |
| `error_all` | 0.223712 |
| `error_accepted` | 0.101432 |

The cutoff aims for at most 10% error among accepted sentences. The nested figure, 10.14%, is **slightly above that target**. No pre-registered verdict tests it.

### Nested calibration error

Lower is better for all three measures.

| Head | Predictions | NLL raw | NLL nested | NLL change | ECE raw | ECE nested | Brier raw | Brier nested |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `role` | 12,306 | 0.685146 | 0.621156 | -0.063990 | 0.075889 | 0.011909 | 0.327540 | 0.317479 |
| `hedged` | 17,247 | 0.061131 | 0.059185 | -0.001946 | 0.006368 | 0.000919 | 0.029713 | 0.029449 |
| `epistemic_certainty` | 17,775 | 0.027314 | 0.025408 | -0.001906 | 0.004403 | 0.001581 | 0.013249 | 0.012840 |
| `cites_source` | 16,395 | 0.105322 | 0.102441 | -0.002881 | 0.012135 | 0.002208 | 0.055347 | 0.054979 |
| `quantified` | 17,202 | 0.060216 | 0.058905 | -0.001311 | 0.005142 | 0.001140 | 0.031033 | 0.030841 |
| `evaluative` | 15,597 | 0.157627 | 0.153419 | -0.004209 | 0.016667 | 0.003120 | 0.092573 | 0.091309 |
| `comparative_or_contrastive` | 17,097 | 0.052079 | 0.051372 | -0.000708 | 0.005602 | 0.001462 | 0.027516 | 0.027224 |
| `causal_or_explanatory` | 16,149 | 0.140625 | 0.136765 | -0.003859 | 0.014962 | 0.003424 | 0.081277 | 0.080146 |
| `signposting_or_metadiscourse` | 17,442 | 0.065602 | 0.060573 | -0.005029 | 0.009382 | 0.002241 | 0.032311 | 0.031467 |

### Mark agreement before and after the thresholds

The first two kappas are for single fold models, from `calibrate`. The last column is MV-84's audited three-seed mean, for comparison.

| Mark | Agreed positives | Kappa at 0.50 | Nested kappa at threshold | MV-84 audited kappa |
| --- | --- | --- | --- | --- |
| `hedged` | 439 | 0.858199 | 0.868833 | 0.8725 |
| `epistemic_certainty` | 53 | 0.464639 | 0.435929 | 0.4589 |
| `cites_source` | 495 | 0.758803 | 0.766580 | 0.7647 |
| `quantified` | 948 | 0.927059 | 0.924236 | 0.9328 |
| `evaluative` | 999 | 0.789346 | 0.798652 | 0.7984 |
| `comparative_or_contrastive` | 263 | 0.780890 | 0.796910 | 0.7891 |
| `causal_or_explanatory` | 1,046 | 0.826313 | 0.827584 | 0.8344 |
| `signposting_or_metadiscourse` | 309 | 0.780545 | 0.787309 | 0.7788 |

The fitted threshold lowers nested kappa for `epistemic_certainty` and `quantified`. For `epistemic_certainty`, with only 53 agreed positives, the threshold is poorly determined.

### Temperatures by held-out fold

| Head | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | --- | --- | --- | --- | --- |
| `role` | 1.487721 | 1.515427 | 1.532725 | 1.522558 | 1.511580 |
| `hedged` | 1.227619 | 1.259115 | 1.251532 | 1.262897 | 1.156258 |
| `epistemic_certainty` | 1.263466 | 1.284426 | 1.291615 | 1.303728 | 1.281464 |
| `cites_source` | 1.329041 | 1.152475 | 1.308311 | 1.366931 | 1.270638 |
| `quantified` | 1.182205 | 1.146029 | 1.186591 | 1.222304 | 1.164033 |
| `evaluative` | 1.240196 | 1.252720 | 1.254677 | 1.257236 | 1.201460 |
| `comparative_or_contrastive` | 1.137967 | 1.215449 | 1.223402 | 1.211049 | 1.115467 |
| `causal_or_explanatory` | 1.262849 | 1.259066 | 1.267762 | 1.238714 | 1.188949 |
| `signposting_or_metadiscourse` | 1.402744 | 1.280449 | 1.391462 | 1.367641 | 1.346447 |

## Serve bundle (`export-bundle`, `verify-bundle`)

`bundle_sha256` (the manifest's own digest): `7a13a7f93dd7f521a163e0b1df681467817397575d4bb382607f842e3a81c93f`.

| Check | Value | Bar |
| --- | --- | --- |
| `parity_max_abs_diff`: bundle against the trained model in memory | 0.0 | 1e-6 |
| `reload_max_abs_diff`: first load against second load | 0.0 | 1e-6 |
| `decisions_identical_on_reload` | `true` | none |
| `role_accept_share_on_training_text` | 0.6780831376881646 | none |

Parity covers all 7,241 sentences of the training sections, labelled or not. The accept share is on that same training text, so it does not predict the accept share on new text.

Digests the stages printed: training units `a6fabcd4ebe7148ea8fd811e06daea83124e63c822e7b9e5834229521ff8e206` (`verify-bundle` tokenized to the same digest), `freeze.json` `a5d179efaaa61509304f712bd64ae58f3ab3ba85cc45f7f46edb86e14ac677e4`, and the preregistration record `42eea67180f6d4faa84e85cfdde24ebcbca71a977ad8ff9500b27796e7d7b3c1`.

### Latency and memory

| Figure | Value |
| --- | --- |
| `latency_mean_ms` | 34.93442002930237 |
| `latency_p50_ms` | 30.45920201111585 |
| `latency_p95_ms` (bar 100) | 65.41423379676415 |
| `latency_max_ms` | 157.74616098497063 |
| `sections_timed` | 327 |
| `peak_vram_mb` | 1595.1220703125 |
| `card` | NVIDIA GeForce RTX 3090 |

Population: the 327 training sections, one unbatched forward pass per unit, with a whole RTX 3090 leased to the job. Tokenization and model load are excluded. **This is not a product latency claim.** The slowest section took 157.7 ms, above the 100 ms that the bar sets for the p95.

## Leases and model unloading

| Stage | Lease | Claims | Thread cap | Exit |
| --- | --- | --- | --- | --- |
| `verify-freeze` | `483ad083cf` | `cpu:2` | 2 | 0 |
| `calibrate` | `14d44a81be` | `cpu:2` | 2 | 0 |
| `train` | `369937a3ec` | `gpu.3090:1`, `cpu:4` | 4 | 0 |
| `export-bundle` | `828e222eb3` | `cpu:2` | 2 | 0 |
| `verify-bundle` | `d93c5f03f0` | `gpu.3090:1`, `cpu:4` | 4 | 0 |

- **D-089 unload: not applicable to any stage.** No llama-swap model was loaded; the GPU work ran inside the two leased processes and ended with them.
- The leases of the checks at the final head are in the pull request, because they run after this file is committed.

## Deviations

1. **Submission form.** The frozen `train` and `verify-bundle` commands give two claims as one string, `-c "gpu.3090:1 cpu:4"`. `gq` rejects that as bad claim syntax because it takes one claim per `-c`. They were submitted as `-c gpu.3090:1 -c cpu:4`, with every other token unchanged (planner's ruling for this run).
2. **Queue estimate.** While `train` was queued, its estimate was revised from 75 to 45 minutes with `gq revise`, based on MV-84's fit times. This affects scheduling only.
3. **Order.** `calibrate` ran before `train` finished. It reads only MV-84's files, so the order does not affect it.

No stage was repeated.

## Software and unpinned code

The frozen record pins five code files but not the library versions or the other repository modules they import (audit minor 8). They are recorded here.

| Package in `/work/embed-write-train/venv` | Version |
| --- | --- |
| `python` | 3.12.3 |
| `torch` | 2.15.0 |
| `transformers` | 5.27.1 |
| `tokenizers` | 0.23.3 |
| `numpy` | 2.5.5 |
| `safetensors` | 0.8.0 |

`calibrate` and `export-bundle` ran in `/work/embed-write/.venv`, which has no PyTorch. The audit comment names this gap without listing files, so the list below is every unpinned repository module loaded when the frozen module is imported (67 files), as SHA-256 at the base.

| Module | SHA-256 |
| --- | --- |
| `analysis/__init__.py` | `3236a8067aae4c8d626a9fef0d6097d303bb2bd310a326f527d9aaa0fd246217` |
| `analysis/signal_gates.py` | `5d1d947303094c5ae74e010c46d57f10f37a5e3e53f25e72c3bff98fdff12aab` |
| `analysis/signals.py` | `1a07d7d5089e32c1ac609f63bafedfba165fe95b45f974438b3e78ce50f04d91` |
| `experiments/__init__.py` | `d4b1271070ed50649e17d0888e43afbe6a57942f252fbfc1ebd1ecf281f47892` |
| `experiments/annotate.py` | `eee140fe7f9798569532f5ecfbd94b5a453b91f260775242791a6bd163aac085` |
| `experiments/annotation_sample.py` | `623ffe876e4245fecf9be69619cf56d08b103fc190909d45f170a7cd178be882` |
| `experiments/candidate_test.py` | `9ca45cc9d206999c5c6f7ebc900e573bf77c70d760ea084cfffa7606d25c499e` |
| `experiments/card_rule.py` | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |
| `experiments/closed_labelling.py` | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/corpus.py` | `254eb68a5d4cca48d57f7ba3c9245a86f3233e7e413eb3fffc8767c58e78523e` |
| `experiments/d112_pooled_3x_rehearsal.py` | `a2283126b847c441730ef4431d9c924db1042f211dd9fa78199e5571ecff8140` |
| `experiments/d112_pooled_scaling_rehearsal.py` | `033a8c1e56844a36235d1af5de6988990bfe9aa3411538345e52729463205224` |
| `experiments/d112_v2_balanced_loss_rehearsal.py` | `f1894f40a744b4fb0c1c658e4eb711e9f2a9d99200fbbf3381f9d89a9bbaf03f` |
| `experiments/d112_v2_multihead_rehearsal.py` | `1987de7611ec41a19b5e71915a2249064cf22c2ad8dd7f899b7ec5df2d131919` |
| `experiments/d112_v3_multihead_rehearsal.py` | `ed2fa06fd83b63190967c7a3a9cac19c773b167323ad936efc913fde6d8dd33b` |
| `experiments/epistemic_anchor.py` | `d37faec173856594081ad79c13ded12468b85ff1349be34d9a42221ebe0e5b0a` |
| `experiments/epistemic_corpus.py` | `033c336a01e7091f8e941f6603fa91e3f803424b7c73693be0815c4c7f621d91` |
| `experiments/epistemic_critic.py` | `c8aa024846b49e594319eddc3fe1586bf851e733edbaaaed1dd8dce34c19f3f1` |
| `experiments/epistemic_directions.py` | `31be59bf78d9a054efc07daacbfe1eb91a26fad4a9546bd0b347f63eb459c66c` |
| `experiments/epistemic_frame.py` | `ad8f6e2daed960f1ef5c5f86e466d189bd8abcb0b850de94e4e5fd384a16cc64` |
| `experiments/epistemic_markers.py` | `d4ec2ab449509d6151604541e2ffac3817cd0c950860ba481b515f54be31d4b8` |
| `experiments/epistemic_probe_vs_direction.py` | `847e1ef0da06f4d89999192d73c1b713da93862d112457b27e58077dba58d418` |
| `experiments/epistemic_stats.py` | `bdfaba64bbe23cefdaffb1723da3e7f8c3c036ef783bab687dc67ce3da34b32b` |
| `experiments/epistemic_support.py` | `8bb734ef705a11fc798d05495682d3d99416c31f531dae1f105827ba1463c359` |
| `experiments/epistemic_units.py` | `44d02214632e8caa8c4d8d171034022d6c6a34e75d8029e8e87b25391ff86054` |
| `experiments/membership.py` | `88dab100f22e0a4c70b106831ad9ca0734bebb6e17233d641d06cd5e6fb0a121` |
| `experiments/move_categories.py` | `64109c03d3375d83ceaae5be32441a835649aadf20c06c3092fb5260f4bbbdbc` |
| `experiments/move_discovery.py` | `5ec4b82dea8e0120d6b5e44018adfd2bd105663f333059c1daac04904ddad8e6` |
| `experiments/move_line.py` | `41b91c0ad36d2fde69d64b617f112e489ed7b385ddeb10cd085dd15d809ac9f3` |
| `experiments/move_order.py` | `9e3401817f851bee61dccc17b35b06163aa3fe8a9210399dd25f59931765b1c5` |
| `experiments/move_paragraphs.py` | `44fe035222c11130c26f2312db45bbe0669c050f1c4adbc0b33a9fe16345ccbb` |
| `experiments/move_reports.py` | `f27ef05bd156f2039d799ff866c1134494dde8e17d05897627b3bfb064486f85` |
| `experiments/move_segments.py` | `b58480a2a5a56324818b4ade4afb5757d9f1fc54fe004ebd8cbbe7a790f0b799` |
| `experiments/move_windows.py` | `54470a61b345456adda7192494cb061db5c5d7f60e90fa8459a8090457c33550` |
| `experiments/moves_inventory.py` | `87613248b7e01d0d88870d045ae9f2c9b4668cc944b9beb987f20ebe3db23487` |
| `experiments/moves_paragraphs.py` | `8eb81c84c13884962408cc2f2257321de34cba7a374b3d7ca83a893792e3f376` |
| `experiments/moves_reader_budget.py` | `2a3afa876c30716c7a696e382b9680c8fa2677e21d616fd6287b1971dbe2f619` |
| `experiments/moves_reader_local.py` | `ee7df31133dfe1eebf6b745aaa4a0a06827805e9f93cb0d7c0f192dcd121a542` |
| `experiments/moves_targets.py` | `7cec8a46a2200417bfaf30fd824ff29fee052485e2223facf4f54f577ba402f7` |
| `experiments/moves_zones.py` | `de910ad70918724cdb92791742865908cee22eac4c64a63fe5f468037eafd96d` |
| `experiments/open_codebook.py` | `62e42cc04c67e0cffd08f581b28e24fe4217751683a54532d5aec1297b35b43e` |
| `experiments/open_labels.py` | `c55ca51207d909c49a8e14aea623efb47cad1fafa36998f2587e8fc12bc36a91` |
| `experiments/placement_recovery.py` | `bb389702521394720c8fe9f2e761cd112728062ae0e5206dabceb928a1b9fc52` |
| `experiments/prelabel.py` | `53daa3401c06ce239b15ce2196c82212c1cdb4259603905a15a2e0fc7138206f` |
| `experiments/preregistration.py` | `a3c518182a09062a9b7c558675ada24b8dba49eeff7f764623bbebec9c27bbe7` |
| `experiments/splits.py` | `525503daa772c7285624c5182887b4d7abf17fe8d9bdcd0d52fe2f1dcfa8eeea` |
| `experiments/trial_provider.py` | `01b8e6fdf5a3fce94ae7d8ada0ecba2244a11196c6255d405e78a957f879208a` |
| `experiments/zone_probe.py` | `add315647cbb08d1d817ec0f22ea204c679ca71bea8e8be9e252002741b10b45` |
| `experiments/zone_reader_local.py` | `6606273844913f45d02a04e02e610f2a8e741b4da63ce3e4cfce693846e7bae6` |
| `experiments/zone_sequences.py` | `820f2c1156930b87a5a8403168343a23e1016a1727090b980b3995beed49d969` |
| `service/__init__.py` | `2b439ffb8b076320b72e5e5548652e161df6484d4b2ab2769afbb4ca26e75014` |
| `service/annotation_store.py` | `0d1e33fe3105c2a5ce7b7094a4107a689259c0afd188a02ad0ed5f3da698df5e` |
| `service/candidates.py` | `35aabf8c696fbf07311278d64212256c1b00f9227856151237dcbb47e16b363b` |
| `service/embedder.py` | `6b68ef6e4a6f43928a0d6fde16bdf12c2467f553225b459190f0aac38cefc04a` |
| `service/genre.py` | `6f96d2a07eaf08e379fd53c58654c7eb7dfcd75772a0d99424cb6fc52cfdb79f` |
| `service/genre_scaffold.py` | `d34333c848ddb7918995e37c7e449449de324ccd0dbc6cf96d679e786ae47398` |
| `service/network_guard.py` | `f9e0031586e474adb009ec9b4641de92a7e09d9b0f8b77c336447f81331d14c3` |
| `service/normalize.py` | `74ed72c8077727e8b3967a0fa8cf38fe3bbbbba9dc001fa0c073b76fd24c0826` |
| `service/review_calibration.py` | `e5594cf0676153a219a8a8356ab8472b1770a4ce5582772da06f7a88560c43a2` |
| `service/review_import.py` | `8c10eee707a679a8587e4283de42acbdc0773d7c7f3c754dc111223a763ad1ec` |
| `service/review_moves.py` | `32ae5e9102e488b1a7ff95deddfc35ffd99713b52c255ec614b4fee3c7c083f4` |
| `service/review_moves_gold.py` | `e1bcba93c97a5485bf5d1c6736bc78879cd1d332b6c0df21dbbf520a43c18c60` |
| `service/review_pages.py` | `4cfbc426ab6e331989b452ded6811098f6c72cc6bfe12d3b23379de2128c0d95` |
| `service/review_placement.py` | `6689582a54b36314116cad47b7bbe27536b5790964decc5d328520d8940365db` |
| `service/segment.py` | `5f72f6201dcefc760fda11161b419e711f658b7b4d20d7511842fd10feb50383` |
| `service/sentence_keys.py` | `0b0fc564ad87e4f2a33b124b98c8987cd7c3cdf1468ee5042e4f3d8da2f4b712` |
| `service/vectors.py` | `7bfcc0e8439636d74a4375f216ea0000116b03fe36719ab79e49c084d923fab3` |

## Private artifacts (SHA-256)

All are under `/work/embed-write/output/moves/mv122-r313/`. `freeze.json` comes from Step 1 and is unchanged; the rest were written by Step 2.

| File | SHA-256 |
| --- | --- |
| `bundle/bundle_manifest.json` | `d9ea2b21b7c9f8baddb74f6fe9187b196536f29405bb7fbb6b62b7afc2a56dc8` |
| `bundle/calibration.json` | `b78976d6084585558837301b5eddb620ad590ee756802cba53a5bb190eb5f164` |
| `bundle/config.json` | `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca` |
| `bundle/model.safetensors` | `7f9705491e03e2b442f0ae899c4fda7906b2a601aee5218ada525c3feb1a7a03` |
| `bundle/special_tokens_map.json` | `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049` |
| `bundle/tokenizer.json` | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `bundle/tokenizer_config.json` | `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2` |
| `calibration.json` | `b78976d6084585558837301b5eddb620ad590ee756802cba53a5bb190eb5f164` |
| `checkpoint/model.safetensors` | `7f9705491e03e2b442f0ae899c4fda7906b2a601aee5218ada525c3feb1a7a03` |
| `checkpoint/parity_reference.npz` | `cb298018928a0c77ce84a6c6de80df63eddf2efcc6b1a7f73c8537000e0c82a1` |
| `checkpoint/train_summary.json` | `c81ffcfe641ec3cd7cd02e79133db90f098877cebe7f614dc02b7f026c441c73` |
| `freeze.json` | `a5d179efaaa61509304f712bd64ae58f3ab3ba85cc45f7f46edb86e14ac677e4` |
| `inputs/config.json` | `98fe7e5580131ee2b4acf97e3b3017b18bbd9a1aebde5c0b2ad539116ea12a21` |
| `inputs/plan.json` | `435ed81656ea156fb4b424ccc0c878c5fd1523ee5480d00b22b73ee025255e14` |
| `inputs/report.json` | `6d0497362676b1c17f6ef2888ef1003f823f9543d81f8d85c055e33063931c5f` |
| `inputs/sections.jsonl` | `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1` |
| `inputs/table.jsonl` | `56935b75a645570ce91076eab217b0ed2800d95a59f1d57d10d230008d7667bb` |
| `results.json` | `6071118ee28747724ffd9f1bfa1b636158086fd353589f4fb6d435942c4462c1` |

## Residuals

- The checkpoint's quality on unseen documents is unknown until `MV-123` is authorised and run.
- The calibration is transferred and untested for this checkpoint, which also fits its training labels perfectly.
- `epistemic_certainty` remains a weak head with mixed label definitions.
- Nothing in `analysis/` or `service/` loads the bundle.
- The planner's D-023 audit of this run is still to come.
