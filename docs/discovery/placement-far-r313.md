# PL-04: far and foreign plants, draw stability (R313/A115)

Row PL-04 in `docs/todo-09-corpus.md` (D-049 item 3). The criteria were frozen in PR #988. The run used base `579aacb`
plus this PR's module (commit `16edf49`). Basis: machine-computed, no expert judgment, no provider call. This record
holds counts and figures only.
Private output: `output/moves/pl04-r313/results.json`, sha256
`78c11006bc1be5c446a96ad3ec8a3875d368fc878e609f001e914084f4f15062`.
Command: `OMP_NUM_THREADS=2 nice -n 15 python -m experiments.placement_far run --root /work/embed-write/output
--membership .../paragraphs-r313/membership.jsonl --out .../pl04-r313` (116 s).

## Reading

**Placement detection holds beyond the neighbour.** Machine-planted calibration; real misplacements not measured.

No kill applies: far and foreign each clear their bar, and the near kind is stable over 20 draws.

Limits: the plants are planted, not real. Far and foreign plants differ in topic more than a real misplacement may. There was one draw
each for far and foreign. The kinds are not like for like: near shortens the home, which is a rival of q, and its q may
have one neighbour, while far and foreign leave every rival unaltered and their q has two. So the reading says whether each kind clears its bar,
not which kind is easier.

## Re-derived inputs

PL-01's counts match: 28,379 sentences, 6,138 paragraphs, 65 documents, 27,707 interior sentences. With draw k = 0 the
run reproduced PL-03's three deciding figures (0.8369, 0.7361, 0.0590), PL-02's counts (6,008 plants, 3,831 centred
and 3,290 TF-IDF hits, hit rate 0.6376, 0 tied plants per arm) and PL-03's 938 candidates. Any difference would have stopped the run.

## Deciding figures (95 % percentile intervals, 2,000 document resamples, seed 20261209, paired across arms)

| Kind | Figure | Point [95 %] | Kill if |
| --- | --- | --- | --- |
| far | centred sentence AUC | 0.7282 [0.7179, 0.7375] | under 0.65 or interval includes 0.5 |
| foreign | centred sentence AUC | 0.7288 [0.7178, 0.7398] | under 0.65 or interval includes 0.5 |
| near, 20 draws | smallest centred sentence AUC | 0.8300 | under 0.70 |
| near, 20 draws | smallest centred − TF-IDF sentence AUC (point) | 0.0546 | at or below 0 in any draw |

No resample was dropped. Far plants: 6007 (1 host skipped: no paragraph two or more positions away, counted, drew nothing;
its natives stay negatives). Foreign plants: 6,008 (4308 distinct donor sentences). Negatives for every kind: the 27,707 native host sentences.

## Per kind (decide nothing apart from the rows above)

| Kind | Subset | Arm | Test | Positives | Negatives | AUC [95 %] | Tied pairs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| near | all | centred | sentence | 6008 | 27707 | 0.8369 [0.8220, 0.8505] | 0 |
| near | all | centred | paragraph | 6008 | 6008 | 0.7361 [0.7160, 0.7552] | 0 |
| near | all | TF-IDF | sentence | 6008 | 27707 | 0.7779 [0.7628, 0.7931] | 156 |
| near | all | TF-IDF | paragraph | 6008 | 6008 | 0.6677 [0.6469, 0.6878] | 20 |
| near | eligible | centred | sentence | 4279 | 20164 | 0.8326 [0.8164, 0.8490] | 0 |
| near | eligible | centred | paragraph | 4279 | 4279 | 0.7311 [0.7110, 0.7528] | 0 |
| near | eligible | TF-IDF | sentence | 4279 | 20164 | 0.7777 [0.7608, 0.7968] | 22 |
| near | eligible | TF-IDF | paragraph | 4279 | 4279 | 0.6613 [0.6400, 0.6845] | 13 |
| far | all | centred | sentence | 6007 | 27707 | 0.7282 [0.7179, 0.7375] | 0 |
| far | all | centred | paragraph | 6007 | 6007 | 0.6399 [0.6306, 0.6474] | 0 |
| far | all | TF-IDF | sentence | 6007 | 27707 | 0.6692 [0.6568, 0.6822] | 624 |
| far | all | TF-IDF | paragraph | 6007 | 6007 | 0.5621 [0.5532, 0.5704] | 50 |
| far | eligible | centred | sentence | 4278 | 20164 | 0.7268 [0.7165, 0.7362] | 0 |
| far | eligible | centred | paragraph | 4278 | 4278 | 0.6374 [0.6276, 0.6448] | 0 |
| far | eligible | TF-IDF | sentence | 4278 | 20164 | 0.6662 [0.6546, 0.6800] | 143 |
| far | eligible | TF-IDF | paragraph | 4278 | 4278 | 0.5590 [0.5502, 0.5672] | 16 |
| foreign | all | centred | sentence | 6008 | 27707 | 0.7288 [0.7178, 0.7398] | 0 |
| foreign | all | centred | paragraph | 6008 | 6008 | 0.6340 [0.6204, 0.6434] | 0 |
| foreign | all | TF-IDF | sentence | 6008 | 27707 | 0.6484 [0.6359, 0.6613] | 1352 |
| foreign | all | TF-IDF | paragraph | 6008 | 6008 | 0.5494 [0.5412, 0.5567] | 101 |
| foreign | eligible | centred | sentence | 4279 | 20164 | 0.7290 [0.7174, 0.7415] | 0 |
| foreign | eligible | centred | paragraph | 4279 | 4279 | 0.6323 [0.6175, 0.6422] | 0 |
| foreign | eligible | TF-IDF | sentence | 4279 | 20164 | 0.6461 [0.6344, 0.6597] | 418 |
| foreign | eligible | TF-IDF | paragraph | 4279 | 4279 | 0.5474 [0.5396, 0.5539] | 40 |

| Kind | Centred − TF-IDF sentence AUC, all | Same, eligible | Tied plants (centred, TF-IDF) | Share of plants at or above 0.2488 (centred) |
| --- | --- | --- | --- | --- |
| near | 0.0590 [0.0514, 0.0649] | 0.0549 [0.0466, 0.0619] | 0, 0 | 0.3331 |
| far | 0.0591 [0.0495, 0.0663] | 0.0606 [0.0501, 0.0683] | 0, 0 | 0.0478 |
| foreign | 0.0804 [0.0725, 0.0869] | 0.0829 [0.0748, 0.0905] | 0, 0 | 0.0283 |

For far and foreign, the centred − TF-IDF difference decides nothing. Eligible subset: near by home, far and foreign by q; natives
from eligible hosts (20164).

Far plants by distance (population positions; centred sentence AUC, point only):

| Distance | Plants | AUC |
| --- | --- | --- |
| 2 | 118 | 0.7315 |
| 3-5 | 328 | 0.7335 |
| 6+ | 5561 | 0.7279 |

## Stability (near kind, `default_rng(20261208 + k)`, points; hit rate = raw hits over plants)

| k | Centred sentence AUC | TF-IDF sentence AUC | Centred paragraph AUC | TF-IDF paragraph AUC | Centred hit rate | TF-IDF hit rate | Tied plants (centred, TF-IDF) | Centred − TF-IDF | Threshold | Natives at or above |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.8369 | 0.7779 | 0.7361 | 0.6677 | 0.6376 | 0.5476 | 0, 0 | 0.0590 | 0.2488 | 938 |
| 1 | 0.8365 | 0.7743 | 0.7336 | 0.6569 | 0.6441 | 0.5414 | 0, 1 | 0.0622 | 0.2469 | 969 |
| 2 | 0.8314 | 0.7749 | 0.7306 | 0.6570 | 0.6267 | 0.5404 | 0, 0 | 0.0566 | 0.2473 | 963 |
| 3 | 0.8350 | 0.7742 | 0.7353 | 0.6591 | 0.6403 | 0.5448 | 0, 0 | 0.0609 | 0.2444 | 999 |
| 4 | 0.8355 | 0.7791 | 0.7350 | 0.6604 | 0.6362 | 0.5516 | 0, 0 | 0.0564 | 0.2463 | 978 |
| 5 | 0.8325 | 0.7761 | 0.7318 | 0.6607 | 0.6298 | 0.5449 | 0, 0 | 0.0565 | 0.2441 | 1000 |
| 6 | 0.8335 | 0.7764 | 0.7284 | 0.6596 | 0.6335 | 0.5491 | 0, 0 | 0.0571 | 0.2456 | 985 |
| 7 | 0.8326 | 0.7744 | 0.7341 | 0.6598 | 0.6337 | 0.5346 | 0, 0 | 0.0582 | 0.2486 | 941 |
| 8 | 0.8300 | 0.7755 | 0.7302 | 0.6594 | 0.6343 | 0.5521 | 0, 0 | 0.0546 | 0.2523 | 908 |
| 9 | 0.8328 | 0.7760 | 0.7329 | 0.6593 | 0.6275 | 0.5453 | 0, 0 | 0.0569 | 0.2477 | 956 |
| 10 | 0.8346 | 0.7793 | 0.7370 | 0.6621 | 0.6348 | 0.5538 | 0, 0 | 0.0552 | 0.2480 | 952 |
| 11 | 0.8337 | 0.7745 | 0.7303 | 0.6569 | 0.6308 | 0.5433 | 0, 0 | 0.0591 | 0.2453 | 986 |
| 12 | 0.8333 | 0.7755 | 0.7329 | 0.6577 | 0.6313 | 0.5464 | 0, 1 | 0.0578 | 0.2493 | 931 |
| 13 | 0.8370 | 0.7755 | 0.7355 | 0.6617 | 0.6413 | 0.5421 | 0, 1 | 0.0615 | 0.2489 | 936 |
| 14 | 0.8339 | 0.7766 | 0.7314 | 0.6613 | 0.6357 | 0.5536 | 0, 0 | 0.0573 | 0.2444 | 999 |
| 15 | 0.8344 | 0.7746 | 0.7336 | 0.6609 | 0.6332 | 0.5429 | 0, 0 | 0.0598 | 0.2486 | 940 |
| 16 | 0.8342 | 0.7767 | 0.7308 | 0.6624 | 0.6325 | 0.5423 | 0, 0 | 0.0575 | 0.2466 | 973 |
| 17 | 0.8336 | 0.7768 | 0.7323 | 0.6591 | 0.6406 | 0.5453 | 0, 0 | 0.0568 | 0.2469 | 969 |
| 18 | 0.8313 | 0.7765 | 0.7302 | 0.6587 | 0.6355 | 0.5431 | 0, 0 | 0.0548 | 0.2509 | 920 |
| 19 | 0.8368 | 0.7789 | 0.7389 | 0.6664 | 0.6433 | 0.5573 | 0, 0 | 0.0579 | 0.2472 | 965 |

Each draw has 6,008 plants.

| Figure | Min | Median | Max | SD (ddof 1) |
| --- | --- | --- | --- | --- |
| centred_sentence_auc | 0.8300 | 0.8338 | 0.8370 | 0.0019 |
| centred_paragraph_auc | 0.7284 | 0.7329 | 0.7389 | 0.0027 |
| centred_hit_rate | 0.6267 | 0.6346 | 0.6441 | 0.0049 |
| tfidf_sentence_auc | 0.7742 | 0.7760 | 0.7793 | 0.0016 |
| tfidf_paragraph_auc | 0.6569 | 0.6597 | 0.6677 | 0.0028 |
| tfidf_hit_rate | 0.5346 | 0.5451 | 0.5573 | 0.0054 |
| centred_minus_tfidf_sentence | 0.0546 | 0.0574 | 0.0622 | 0.0021 |
| threshold | 0.2441 | 0.2473 | 0.2523 | 0.0021 |

PL-03's 938 candidates at or above the largest of the 20 thresholds (0.2523): 908.

## Choices where the row is silent (fixed in the module docstring before the run)

- Population documents are the 65 documents with at least one host, in frame order (others: 64).
- All draws come from structure alone and are made before scoring, in this order: near k = 0..19, then far, then foreign; each kind has its own generator.
- A far or foreign plant is appended as the last sentence of q. The paragraph test compares altered q against q unaltered. A far plant in the centred arm is h's centred row.
- The centred foreign plant is the donor's raw vector minus the receiving document's mean (the mean of all its frame sentences, as PL-02).
- Eligibility: near by its home, far and foreign by q. Only hosts are looked up.
- Re-derivation compares four-decimal figures, PL-02's counts, the hit rate and PL-03's 938 candidates.
- "PL-03's threshold 0.2488" is draw 0's threshold, unrounded (0.248831). Threshold shares and distance bands use the centred arm.
- The sentence score is the plant's misfit; the paragraph score is the largest misfit of altered q, and its negative is the native score of q unaltered.
- The foreign TF-IDF plant is the donor sentence's token list, weighted with PL-02's idf.
- Hit rate is raw hits over plants (as PL-02's 0.6376).
- Far plants by distance: the centred sentence AUC is read against all 27,707 natives, point only.
- Stability reports both arms per draw, including tied plants. The SD is the sample SD (ddof 1). Intervals are given for draw 0 only (near); the other draws are points.
