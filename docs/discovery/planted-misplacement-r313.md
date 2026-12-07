# PL-02: planted misplacement detection (R313/A113)

Row PL-02 in `docs/todo-09-corpus.md` (D-049 item 3). The criteria were frozen in PR #983. The run used code base `87f09f9`.
Basis: machine-computed, no expert judgment, no provider call. This record holds counts and figures only.
Private output: `output/moves/pl02-r313/results.json`, sha256 `ed912ea759bc7c845a764caea87b89befde9d2d4470313a7894920cbe9882d52`.
Command: `OMP_NUM_THREADS=2 python -m experiments.planted_misplacement run --root /work/embed-write/output --membership .../paragraphs-r313/membership.jsonl --out .../pl02-r313` (9.5 s).

## Reading

**Planted misplacements found.** This covers machine-planted moves between neighbouring paragraphs; real misplacements were not measured.

Limits: a move between neighbours is a synthetic misplacement and may be easier or harder than a real one. The source is assumed to be well placed. There was one draw.

## Population and plants

PL-01's counts were re-derived and match: 28,379 sentences, 6,138 paragraphs, 65 documents, 27,707 interior sentences.
Hosts: 6,008. Plants: 6,008. Documents with no host: 0. D-047-eligible hosts: 4,279 (ineligible 1,729).

## Deciding figures (95 % percentile intervals, 2,000 document resamples, seed 20261208, paired)

| Figure | Point | 95 % interval | Kill if |
| --- | --- | --- | --- |
| centred hit rate − mean chance | 0.4425 | [0.4062, 0.4711] | interval includes 0, or under 0.10 |
| centred − TF-IDF hit rate | 0.0900 | [0.0753, 0.1030] | interval includes 0 or lies below 0 |

No kill applies.

## Side figures (these decide nothing)

| Subset | Arm | Plants | Hits | Hit rate | Mean chance | Hit − chance [95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| all | centred | 6008 | 3831 | 0.6376 | 0.1952 | 0.4425 [0.4062, 0.4711] |
| all | TF-IDF | 6008 | 3290 | 0.5476 | 0.1952 | 0.3524 [0.3219, 0.3783] |
| all | raw | 6008 | 3781 | 0.6293 | 0.1952 | 0.4342 [0.3981, 0.4618] |
| eligible | centred | 4279 | 2700 | 0.6310 | 0.1943 | 0.4367 [0.4020, 0.4656] |
| eligible | TF-IDF | 4279 | 2306 | 0.5389 | 0.1943 | 0.3446 [0.3118, 0.3748] |
| eligible | raw | 4279 | 2671 | 0.6242 | 0.1943 | 0.4299 [0.3932, 0.4586] |
| s first in p | centred | 1479 | 892 | 0.6031 | 0.1984 | 0.4047 [0.3601, 0.4413] |
| s first in p | TF-IDF | 1479 | 784 | 0.5301 | 0.1984 | 0.3316 [0.2922, 0.3635] |
| s first in p | raw | 1479 | 873 | 0.5903 | 0.1984 | 0.3918 [0.3509, 0.4275] |
| s interior in p | centred | 3074 | 2051 | 0.6672 | 0.1922 | 0.4750 [0.4392, 0.5066] |
| s interior in p | TF-IDF | 3074 | 1760 | 0.5725 | 0.1922 | 0.3803 [0.3483, 0.4125] |
| s interior in p | raw | 3074 | 2033 | 0.6614 | 0.1922 | 0.4691 [0.4316, 0.5000] |
| s last in p | centred | 1455 | 888 | 0.6103 | 0.1981 | 0.4122 [0.3684, 0.4459] |
| s last in p | TF-IDF | 1455 | 746 | 0.5127 | 0.1981 | 0.3146 [0.2782, 0.3462] |
| s last in p | raw | 1455 | 875 | 0.6014 | 0.1981 | 0.4033 [0.3562, 0.4394] |

Centred − TF-IDF by subset: eligible 0.0921 [0.0756, 0.1072]; first 0.0730 [0.0474, 0.0991]; interior 0.0947
[0.0740, 0.1121]; last 0.0976 [0.0745, 0.1195].

Hits whose best other paragraph is home p: centred 3393 of 3831 (0.8857), TF-IDF 2813 of 3290 (0.8550), raw 3211 of 3781 (0.8492).
Tied plants: 0 in every arm.

## Choices where the row is silent (fixed in the module docstring before the run)

Ties use exact float equality, as in PL-01. Resamples draw from the 65 documents that have plants. A subset is resampled on the same draws with its own per-document sums. Eligibility is `eligible_flags` over the converted source paragraphs, indexed by MV-11's paragraph number, as `review_placement.load_report` does.
