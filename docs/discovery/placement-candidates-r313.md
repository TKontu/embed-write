# PL-03: placement candidates and calibration against plants (R313/A114)

Row PL-03 in `docs/todo-09-corpus.md` (D-049 item 3 follow-on). The criteria were frozen in PR #986. The run used
base `fc9ff65` plus this PR's module. Basis: machine-computed, no expert judgment, no provider call. This record holds
counts and figures only.
Private output: `output/moves/pl03-r313/results.json`, sha256
`f8b5d8c8f6deeebc1cf8253aa95a17ce46ee4520a1e33cc41c72aa8f3a550507`; candidate list `candidates.jsonl` (938 rows).
Command: `OMP_NUM_THREADS=2 python -m experiments.placement_candidates run --root /work/embed-write/output --membership
.../paragraphs-r313/membership.jsonl --out .../pl03-r313` (128 s).

## Reading

**Placement candidates calibrated.** Machine-planted calibration; real misplacements not measured.

Limits: a candidate is not shown to be misplaced. The source is assumed mostly well placed. There was one draw. The
altered and unaltered q differ in size by one sentence.

## Re-derived inputs

PL-01's counts match: 28,379 sentences, 6,138 paragraphs, 65 documents, 27,707 interior sentences.
PL-02's figures match: 6,008 plants, 3,831 centred hits (hit rate 0.6376), 3,290 TF-IDF hits, 0 tied plants per arm.
Native host-paragraph sentences: 27,707. D-047-eligible plants: 4,279; natives from eligible hosts: 20,164.

## Deciding figures (95 % percentile intervals, 2,000 document resamples, seed 20261209, paired across arms)

| Figure | Point | 95 % interval | Kill if |
| --- | --- | --- | --- |
| centred sentence AUC | 0.8369 | [0.8220, 0.8505] | interval includes 0.5, or under 0.70 (a low bar given PL-02) |
| centred paragraph AUC | 0.7361 | [0.7160, 0.7552] | under 0.60, or interval includes 0.5 |
| centred − TF-IDF sentence AUC | 0.0590 | [0.0514, 0.0649] | interval includes 0 or lies below 0 |

No kill applies. No resample was dropped.

## Side figures (these decide nothing)

| Subset | Arm | Test | Positives | Negatives | AUC [95 %] | Tied pairs |
| --- | --- | --- | --- | --- | --- | --- |
| all | centred | sentence | 6008 | 27707 | 0.8369 [0.8220, 0.8505] | 0 |
| all | centred | paragraph | 6008 | 6008 | 0.7361 [0.7160, 0.7552] | 0 |
| all | TF-IDF | sentence | 6008 | 27707 | 0.7779 [0.7628, 0.7931] | 156 |
| all | TF-IDF | paragraph | 6008 | 6008 | 0.6677 [0.6469, 0.6878] | 20 |
| eligible | centred | sentence | 4279 | 20164 | 0.8326 [0.8164, 0.8490] | 0 |
| eligible | centred | paragraph | 4279 | 4279 | 0.7311 [0.7110, 0.7528] | 0 |
| eligible | TF-IDF | sentence | 4279 | 20164 | 0.7777 [0.7608, 0.7968] | 22 |
| eligible | TF-IDF | paragraph | 4279 | 4279 | 0.6613 [0.6400, 0.6845] | 13 |

Centred − TF-IDF sentence AUC on eligible hosts: 0.0549 [0.0466, 0.0619].

Candidates (centred misfit at or above 0.2488, the median misfit of planted sentences that were hits): 938 of 27,707
native host sentences (0.0339); per document share min 0.0000, median 0.0347, max 0.1121. On eligible hosts: 687 of
20,164 (0.0341). Hits at or above the threshold: 0.5001 (at least half by construction; not a recall figure). All
plants at or above it: 0.3331.

Paragraph-score deciles (10th to 90th percentile):

| Arm | Paragraphs | Deciles |
| --- | --- | --- |
| centred | native hosts | −0.1076, −0.0324, 0.0206, 0.0594, 0.0963, 0.1320, 0.1723, 0.2142, 0.2810 |
| centred | altered q | 0.0491, 0.1017, 0.1411, 0.1802, 0.2161, 0.2536, 0.2973, 0.3519, 0.4308 |
| TF-IDF | native hosts | −0.0458, 0.0006, 0.0270, 0.0488, 0.0717, 0.0943, 0.1224, 0.1567, 0.2096 |
| TF-IDF | altered q | 0.0207, 0.0531, 0.0788, 0.1013, 0.1247, 0.1511, 0.1822, 0.2225, 0.2852 |

## Choices where the row is silent (fixed in the module docstring before the run)

AUC ties are counted as tied (positive, negative) pairs. A resampled AUC weights each unit by its document's draw
count. Candidates use the centred arm; each candidate's neighbour is the best-scoring neighbour of its paragraph. The
eligible subset takes plants whose host is eligible and natives from eligible hosts.
