# PL-06: centroid-matched plants (R313/A118)

Row PL-06 of `docs/todo-09-corpus.md` as amended before any corpus figure (PR #993). Module
`experiments/placement_matched.py`; choices fixed in its docstring at commit `89e8b07` before the run.
Machine-computed, no expert judgment; no provider call. Counts and figures only.

This is the second lane. The first (R313/A117) stopped blocked before its run: with the home chosen by a
centroid that held the later planted sentence, one-topic synthetic data gave a matched W sentence AUC of
0.346 (4 sentences a paragraph) and 0.386 (12), so the frozen one-topic check could not be met. This lane
started from its module and tests (local commit e8992a9) and changed the matching to the amended row.

Command: `OMP_NUM_THREADS=2 nice -n 15 python -m experiments.placement_matched run --root /work/embed-write/output
--membership .../paragraphs-r313/membership.jsonl --out .../pl06-r313` (503.5 s, run once).
Private `output/moves/pl06-r313/results.json` sha256
`4b40571b29510070910f7fd2784168e57a631cd8ebaf527c17085927d95d8c6d`.

## Reading

**document-wide placement holds for centroid-matched plants** (no kill) — machine-planted calibration; real
misplacements not measured.

| Kill (centred arm) | Figure [95 % interval, 2,000 document resamples] | Bar | Killed |
| --- | --- | --- | --- |
| (a) matched W sentence AUC | 0.7363 [0.7220, 0.7568] | < 0.70 or lower end ≤ 0.5 | no |
| (b) matched hit rate | 0.3294 (1,979 / 6,007) | < 0.25 | no |
| (b) naming gain (hit rate − native pull 0.1277) | +0.2017 [+0.1801, +0.2335] | lower end ≤ 0 | no |
| (c) W − O matched sentence AUC, paired | +0.0806 [+0.0701, +0.0915] | lower end ≤ 0 | no |

No resample dropped in any interval. Kill bars tested at their boundary values in the unit tests (0.70 and
0.25 no kill; a lower end of exactly 0.5 or 0 a kill).

## Re-derivation and counts

PL-05 results sha256 4565558a…9b11 checked; centred thresholds 0.248831, 0.397621, 0.014240. PL-05's far
draw re-derived: centred far W 0.9214, O 0.9262, 6,007 plants with 1 host skipped, 1,792 centred hits.
Matched plants 6,007 with 1 host skipped; natives 27,707; ties in choosing the home 0; naming ties 0.

## Beside it, deciding nothing

Matched sentence AUC per score: N centred 0.5851 [0.5725, 0.6040], TF-IDF 0.5844 [0.5721, 0.6021];
W TF-IDF 0.6974 [0.6847, 0.7171]; O centred 0.6556 [0.6441, 0.6765], TF-IDF 0.6497 [0.6381, 0.6699].
Centred − TF-IDF: W +0.0388 [+0.0322, +0.0471] (not like for like: homes matched in the centred space);
N +0.0008 [−0.0044, +0.0068]; O +0.0059 [−0.0034, +0.0142].
W − N: centred +0.1511 [+0.1432, +0.1591], TF-IDF +0.1130 [+0.1059, +0.1203]; W − O TF-IDF +0.0477
[+0.0401, +0.0549].

Naming, TF-IDF: hit rate 0.2494 (1,498); native pull 0.1010 (1 tie); gain +0.1483 [+0.1271, +0.1775].
(hits − chances) / plants (chance 1 / rivals, mean 0.0102; ignores the matching's pull): centred +0.3193
[+0.2957, +0.3489], TF-IDF +0.2392 [+0.2127, +0.2674].

Share of matched plants at or above PL-05's thresholds: centred N 0.0418, W 0.1147, O 0.0916;
TF-IDF N 0.0321, W 0.0954, O 0.0608.

How matched (6,007 hosts): median similarity of q to the matched home (without its drawn sentence) 0.4250,
to PL-05's far home −0.0219, to the more similar neighbour 0.3124; share of hosts whose matched home is more
similar than both neighbours 0.7328.

Matched homes by distance band: 2 — 801 plants, centred W AUC 0.7007, hit rate 0.3920; 3–5 — 1,067,
0.7206, 0.3421; 6+ — 4,139, 0.7472, 0.3141.

PL-05's far plants by similarity rank of their home: top — 1,974, W 0.8610, O 0.8456, hit rate 0.3019;
middle — 1,962, 0.9352, 0.9491, 0.3017; bottom — 2,071, 0.9659, 0.9812, 0.2916.

## Choices the row left open (module docstring)

Three passes (matching on centred rows only; PL-05 far draw; matched draw with the native pull per document
before scoring); unit centroids by float64 norm, dot product; first maximum via argmax, one tie per host with
two or more exact maxima; a candidate of several hosts draws once per host; a host with no candidate does not
advance the generator; candidate draws held as indices for the native pull; the native's home matched in the
centred space for both arms; whole-centroid similarity only for neighbours, PL-05's far home and rank bands;
gain interval as the per-resample difference of ratios of resampled sums, 2.5 / 97.5 percentiles, a resample
with no plant or no host dropped and counted; thresholds `threshold_used` per arm and score from PL-05;
no eligibility split.

## Synthetic checks (fixed seeds, 40 documents of 8 paragraphs, 1,000 resamples)

One-topic data, amended code: W AUC 0.497 [0.450, 0.541] at 4 sentences, 0.464 [0.421, 0.510] at 12;
hit rate 0.142 / 0.158 against chance 0.143; native pull 0.130 / 0.152; gain +0.011 [−0.034, +0.062] /
+0.006 [−0.031, +0.048]. The cherry-picked code on the same data: W 0.346 [0.309, 0.384] and 0.386
[0.350, 0.424]; native pull 0.302 and 0.240.

## Limits (the row's words)

Planted, not real; matched plants are copies; the home is matched in the centred arm's own space, which may
make detection harder for that arm (own fit is high) and naming easier (the home is the paragraph nearest q;
the native pull rate allows for it only as far as natives stand in for a sentence that fits q; a native's
home is scored whole and a plant's without the planted sentence), and the arms are not like for like; the
home is matched on its other sentences only, so the planted sentence may be unlike the rest of its paragraph;
one sentence is drawn per candidate and the home follows from those draws, one draw; the rank bands of
PL-05's far plants read whole centroids, the far home's own sentence included; similarity of centroids
stands in for topic and no one has read the pairs; the source is assumed mostly well placed; a candidate is
not shown to be misplaced.
