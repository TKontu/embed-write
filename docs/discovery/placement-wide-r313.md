# PL-05: document-wide placement reading (R313/A116)

Row PL-05 in `docs/todo-09-corpus.md` (D-049 item 3). The criteria were frozen in PR #990. The run used base `60b4e74` plus this
PR's module (commit `787789f`). The run's `code_sha256` `926780c6…752e70c` equals `experiments/placement_wide.py` at that
commit. Basis: machine-computed, no expert judgment, no provider call. This record holds counts and figures only.
Private output: `output/moves/pl05-r313/results.json`, sha256
`4565558a26c0d2bc77b9ce1ec343362a82df1664fae6559b838672f612589b11`, and `candidates.jsonl` (938 rows).
Command: `OMP_NUM_THREADS=2 nice -n 15 python -m experiments.placement_wide run --root /work/embed-write/output
--membership .../paragraphs-r313/membership.jsonl --out .../pl05-r313` (172 s).

## Reading

**Document-wide placement holds.** Machine-planted calibration; real misplacements not measured.

None of the three kills applies: (a) far detection, (b) far naming and (c) cost for neighbours all clear their bars.

Limits, in the row's words: planted, not real. Far plants are copies and differ in topic more than a real misplacement may.
The source is assumed mostly well placed. There is one draw. A candidate is not shown to be misplaced. A further limit: W's rivals grow
with the document's length, so pooled W is not like for like across documents (see the per-document median below).

## Re-derived inputs (the run stops on any difference)

| Figure | Expected (PL-04) | Got |
| --- | --- | --- |
| centred N sentence AUC near / far / foreign | 0.8369 / 0.7282 / 0.7288 | 0.8369 / 0.7282 / 0.7288 |
| plants near / far (hosts skipped) / foreign | 6,008 / 6,007 (1) / 6,008 | 6,008 / 6,007 (1) / 6,008 |
| share at or above PL-03's threshold | 0.3331 / 0.0478 / 0.0283 | 0.3331 / 0.0478 / 0.0283 |
| PL-03's threshold (draw 0, unrounded) | 0.248831 | 0.248831107 (from 3,831 PL-02 hits) |

PL-01's population counts also matched, as did 65 documents, 27,707 native host sentences and PL-03's 938 candidates.

## Deciding figures (95 % percentile intervals, 2,000 resamples of the 65 documents, seed 20261209)

| Part | Figure | Point [95 %] | Kill if |
| --- | --- | --- | --- |
| (a) | far, centred W sentence AUC | 0.9214 [0.9050, 0.9320] | under 0.75 |
| (a) | far, centred W − N sentence AUC (paired) | 0.1932 [0.1796, 0.2039] | interval includes 0 or lies below |
| (b) | far, centred hit rate (home strictly best of all rivals) | 0.2983 (1,792 / 6,007; 0 ties) | under 0.25 |
| (b) | far, centred (hits − chances) / plants | 0.2881 [0.2637, 0.3210] | interval includes 0 or lies below |
| (c) | near, centred W sentence AUC | 0.7842 [0.7687, 0.8006] | under 0.75 |

Every AUC uses 27,707 negatives, and no resample was dropped for any AUC or naming figure (counted by the module, which does not
rely on `boot_metric` for this count). The far mean chance is 0.0102 (1 / rivals per plant).

## Beside it (decides nothing)

**Detection, sentence AUC [95 %]** (positives: near 6,008, far 6,007, foreign 6,008; eligible 4,279 / 4,278 / 4,279 against 20,164 natives):

| Kind | Score | Centred | TF-IDF | Centred, eligible | TF-IDF, eligible |
| --- | --- | --- | --- | --- | --- |
| near | N | 0.8369 [0.8220, 0.8505] | 0.7779 [0.7628, 0.7931] | 0.8326 [0.8164, 0.8490] | 0.7777 [0.7608, 0.7968] |
| near | W | 0.7842 [0.7687, 0.8006] | 0.7264 [0.7134, 0.7417] | 0.7792 [0.7632, 0.7987] | 0.7261 [0.7116, 0.7445] |
| near | O | 0.7426 [0.7272, 0.7593] | 0.7031 [0.6895, 0.7173] | 0.7355 [0.7228, 0.7505] | 0.7012 [0.6876, 0.7173] |
| far | N | 0.7282 [0.7179, 0.7375] | 0.6692 [0.6568, 0.6822] | 0.7268 [0.7165, 0.7362] | 0.6662 [0.6546, 0.6800] |
| far | W | 0.9214 [0.9050, 0.9320] | 0.8287 [0.8131, 0.8429] | 0.9245 [0.9062, 0.9355] | 0.8334 [0.8154, 0.8489] |
| far | O | 0.9262 [0.9076, 0.9382] | 0.8627 [0.8368, 0.8808] | 0.9294 [0.9095, 0.9412] | 0.8725 [0.8444, 0.8906] |
| foreign | N | 0.7288 [0.7178, 0.7398] | 0.6484 [0.6359, 0.6613] | 0.7290 [0.7174, 0.7415] | 0.6461 [0.6344, 0.6597] |
| foreign | W | 0.8116 [0.7887, 0.8269] | 0.5048 [0.4875, 0.5232] | 0.8168 [0.7914, 0.8331] | 0.5054 [0.4863, 0.5260] |
| foreign | O | 0.9358 [0.9155, 0.9480] | 0.9284 [0.9091, 0.9421] | 0.9413 [0.9195, 0.9533] | 0.9388 [0.9201, 0.9513] |

Centred minus TF-IDF for the three deciding AUCs: far W 0.0927 [0.0823, 0.1012], far N 0.0591 [0.0495, 0.0663], near W 0.0577
[0.0508, 0.0641]. W − N, paired: near centred −0.0527 [−0.0607, −0.0436] and TF-IDF −0.0514 [−0.0576, −0.0413]; far TF-IDF
0.1595 [0.1449, 0.1710]; foreign centred 0.0829 [0.0631, 0.0983] and TF-IDF −0.1436 [−0.1621, −0.1261]. The centred arm has no tied pairs.
TF-IDF tied pairs are highest for O (near 6,972, far 12,948, foreign 23,406).

**Naming** (hit rate; (hits − chances) / plants [95 %]; no ties unless stated):

| Kind | Measure | Centred | TF-IDF |
| --- | --- | --- | --- |
| far | document-wide, all | 0.2983; 0.2881 [0.2637, 0.3210] | 0.2477; 0.2375 [0.2107, 0.2684] |
| far | document-wide, eligible (4,278) | 0.2950; 0.2851 [0.2594, 0.3205] | 0.2466; 0.2367 [0.2072, 0.2711] |
| far | top 3 (mean chance 0.0306) | 0.4914; 0.4608 [0.4243, 0.5045] | 0.4273; 0.3967 [0.3662, 0.4350] |
| near | document-wide, all (mean chance 0.0103) | 0.3217; 0.3115 [0.2821, 0.3495] | 0.2645; 0.2542 [0.2281, 0.2894] |
| near | document-wide, eligible (4,279) | 0.3169; 0.3069 [0.2781, 0.3469] | 0.2648; 0.2547 [0.2281, 0.2914] |
| near | top 3 (mean chance 0.0308) | 0.5133; 0.4826 [0.4486, 0.5250] | 0.4293; 0.3985 [0.3680, 0.4397] |
| near | among q's two neighbours (mean chance 0.5051) | 0.8369; 0.3318 [0.3190, 0.3416] | 0.7879; 0.2829 [0.2663, 0.2973], 6 ties |

61 near plants have a q with one neighbour (hit, chance 1, counted). The top-3 chance min(3, rivals) / rivals is approximate under ties.
PL-02's 0.6376 is a different measure and is not compared.

**Thresholds: the 938th largest native value** (each has exactly 938 natives at or above it and 1 tied at it). Each cell gives
the share of plants at or above the threshold, near / far / foreign:

| Arm | Score | Threshold | Shares near / far / foreign |
| --- | --- | --- | --- |
| centred | N (PL-03's 0.248831 used; N's own 938th 0.248846) | 0.248831 | 0.3331 / 0.0478 / 0.0283 |
| centred | W | 0.397621 | 0.2285 / 0.5578 / 0.1272 |
| centred | O | 0.014240 | 0.1826 / 0.5072 / 0.4539 |
| TF-IDF | N | 0.184537 | 0.2062 / 0.0115 / 0.0000 |
| TF-IDF | W | 0.321766 | 0.1193 / 0.2332 / 0.0002 |
| TF-IDF | O | −0.016166 | 0.0791 / 0.1518 / 0.2651 |

**Far by distance** (population positions; W sentence AUC as a point; centred naming hit rate; excess [95 %]):

| Band | Plants | Centred W AUC | TF-IDF W AUC | Centred naming | TF-IDF naming |
| --- | --- | --- | --- | --- | --- |
| 2 | 118 | 0.7934 | 0.7005 | 0.3814; 0.3451 [0.2533, 0.4474] | 0.3390; 0.3027 [0.2142, 0.3929] |
| 3–5 | 328 | 0.8397 | 0.7355 | 0.3872; 0.3514 [0.2996, 0.4043] | 0.3079; 0.2721 [0.2173, 0.3283] |
| 6+ | 5,561 | 0.9289 | 0.8369 | 0.2913; 0.2832 [0.2588, 0.3167] | 0.2422; 0.2341 [0.2063, 0.2670] |

**Other figures:**
- Natives whose best other paragraph is not a neighbour: 0.8349 (centred) and 0.8475 (TF-IDF).
- Median over documents of the per-document centred W AUC for far plants: 0.9132 (64 documents; 1 document had no far plant, left out and counted).
- Candidates: 938 natives are at or above W's 938th largest centred value (0.397621). 270 of them are among PL-03's 938 candidates. The private list is `candidates.jsonl`.

## Choices fixed before the run (module docstring at `787789f`)

1. Draws: `placement_far.draw_all(structure, 1)`, which gives near k = 0 plus PL-04's far and foreign draws. The generators are separate, so the draws equal PL-04's.
2. N, W and O come from one score vector per sentence over every population paragraph, so W ≥ N exactly. N is recomputed rather than taken from `misfit_vec`; it is equal to rounding, and the re-derivation stop guards it.
3. Centroids and TF-IDF vectors are computed once per document. A plant replaces only the rival it alters (near: home without s; far: home without the copied s). A plant's own score is against q as it was.
4. PL-02's near verdict (from `misfit_vec`, centred arm) is used only for PL-03's threshold. The run checks that this threshold rounds to 0.248831.
5. Naming hit: the home strictly above every other rival. A tie with the best other rival is no hit and is counted. Chance is 1 / rivals.
6. Top 3: a hit when there are fewer than four rivals or the home is strictly above the third-best other rival. Chance is min(3, rivals) / rivals.
7. Near naming among q's two neighbours: the home is strictly above q's other neighbour, and ties are counted. Chance is 1/2. A q with one neighbour is a hit with chance 1 and is counted.
8. (Hits − chances) / plants uses `boot_metric` over per-document sums of all 65 documents. Dropped resamples are counted separately on the same resample index. All intervals share one resample matrix, and the differences are taken per resample.
9. Thresholds are the 938th largest native value per score and arm, with ties reported. N uses PL-03's threshold, and its own 938th value is shown beside it.
10. "Best other paragraph is not a neighbour" means the best non-neighbour score is strictly above the best neighbour score. A tie counts as a neighbour.
11. Per-document W AUC: each document's far plants against that document's natives, as points.
12. Eligibility and distance bands follow PL-04. Eligibility is applied to both detection and naming.
13. Candidate rows hold the sentence id, doc index, W, N and the best paragraph's (section key, paragraph). Overlap with PL-03's file is matched by id.
