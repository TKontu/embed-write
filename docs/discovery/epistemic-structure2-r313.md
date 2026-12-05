# Structure check with known sensitivity, part 2a (R313/A31, EP-25 = EP-14 part 2a): numbers only

**LLM-built.** An LLM executor (Claude) wrote the code, the detectors, the reading rule, the calibration and this
record. No human labels; nobody has checked the result yet. Every figure below comes from **surrogate scores**, not
from the corpus: no clustering, mixture, dip, stability or other detector figure was computed on the real scores.
This record says nothing about whether the corpus has groups, gives no verdict on G-01 and proposes no threshold.

Basis of the surrogates: the 40,830 deduplicated version-2 body sentences of the 65 documents (as in run ep17), their
stored BAAI/bge-m3 vectors, and the four ep17 headline directions (general vs particular, attribution frame,
prescriptive vs descriptive, hedged vs asserted; 284, 277, 284 and 283 pairs). Hashes of units, vectors and headline
pairs equal `output/epistemic-dims/ep17/freeze.json` (premise checked). Private outputs:
`output/epistemic-structure/r313-part2a/` (`document-run3/` is the run of this record, master seed 7250;
`document-run1/` and `document/` are two earlier runs under master seed 3132, see "Deviations").

## Result in short

- **Rule**: eleven figures (a dip and a shape figure per dimension; a scan, and two cross-fitted valley figures for the
  four together), one alpha from 2,000 unplanted surrogates (0.0045), four readings: "groups" (a valley and a shape
  figure on the same axis), "figures disagree", "seen by one figure only", "nothing seen"; and with a group mask, an
  anchor reading.
- **False alarms**: the whole rule fires on 0.046 of the bank and 0.051 of 1,000 fresh unplanted surrogates (bound
  0.05, acceptance bound 0.071). On clouds without groups that break the surrogate model the shape figures fire every
  time; "groups" stays at most 0.02. The anchor with a mask drawn without any group (fresh surrogates, 1,000 draws)
  reads other than "not apart" in 0.04 of them, for random and for clumped masks alike.
- **Smallest region** (16 of 20 seeds there and at every longer distance; 20 seeds in every cell): "groups" for halves
  from 1.8 SD on all four dimensions along the main axis (2.9 joint SD) and from 1.4 SD on two dimensions against their
  correlation (2.8 joint SD); two against, 30 % with its own narrower spread, from 1.0 SD (2.0 joint SD). On one
  dimension: random layout from 2.5 SD for halves and 3 to 6 SD for 2 % to 30 %, never up to 6 SD for 1 %; clumped
  under 50 % never up to 6 SD except 6 SD for 30 % on general; own narrower spread from 1.8 SD for 30 %. "Seen" (any
  figure) from 0.7 to 1 SD (1.1 to 2.0 joint) for 5 % and more on four dimensions or two against, and from 1 to 2.5 SD
  on one dimension for shares of 2 % and more, random layout.
- **The known marker groups (0.4 to 1.8 SD)**, one dimension: below what the rule calls "groups" for random and clumped
  layouts (at most 5 of 20 seeds read "groups" in any such cell up to 1.8 SD; 5 of 20 for hedged, halves, 1.8 SD).
  At the top edge a large group with its own narrower spread is seen: 30 % at 1.8 SD reads "groups" in 20 of 20 seeds
  on general and on prescriptive (halves at 1.8 SD: 10 and 2 of 20). With the anchor every moved dimension stands
  apart from 0.4 SD (0.7 SD for 1 % clumped), which a graded tendency in one cloud gives as well; "apart, with a valley"
  comes inside the range only at its top edge (1.8 SD: 30 % narrower spread 20 of 20 on general and prescriptive,
  halves narrower 14 of 20 on general, hedged halves random 10 of 20) and otherwise from 2.5 SD. Shape figures alone
  ("seen") reach into the top of the range and also fire on one skewed cloud.
- Nothing here was computed on the corpus beyond the properties above; the rule's false alarm rate on the real
  unplanted scores (audit point 1) belongs to part 2b.

## What was built

`experiments/epistemic_structure2.py`, called by its own command line; 34 tests in
`tests/test_epistemic_structure2.py` (synthetic data only). `experiments/epistemic_structure.py` is unchanged
(byte-identical to the start commit); the new module imports its dip, k-means, standardising, rounding and
autocorrelation. Experiment code, no product code, no flag. `run` is unwired on the corpus by design until EP-14
part 2b.

```
P="python -m experiments.epistemic_structure2"; O=output; D=$O/epistemic-structure/r313-part2a
$P directions --pairs-dir $O/epistemic-dims/ep17/headline-pairs --pair-vectors $O/epistemic-dims/ep17 --directions $D/directions.npy
A="--units $O/epistemic-corpus-v2/units/units-sentence.jsonl --vectors $O/epistemic-dims/v2-vectors/vectors-sentence.npy --directions $D/directions.npy"
$P properties $A --out $D/document                       # also: --space length, --space section --frame $O/epistemic-corpus-v2/frame.jsonl
$P tune  --out $D/document --workers 3                   # tuning seeds (family 1; earlier run, master seed 3132)
mkdir $D/document-run3 && cp $D/document/properties.json $D/document-run3/   # master seed 7250 from here on
$P bank  --out $D/document-run3 --workers 3              # bank (family 3), fresh check with null masks (4), clouds (6); alpha
$P power --out $D/document-run3 --workers 3              # planted groups (family 5), 20 seeds per cell; resumable
$P refit --out $D/document-run3 --workers 3              # six cells read as part 2b would (family 7)
# part 2b only:  $P freeze $A --mask MASKS.npy --out DIR ;  $P run $A --mask MASKS.npy --out DIR
```

Order of work: tuning on family 1 (detectors chosen), then the rule written into the code; then two runs of bank,
fresh check, clouds, power and refit under master seed 3132 (`document-run1/`, `document/`; see "Deviations"); then the
run of this record under master seed 7250, never used before, with the rule and bounds unchanged from `document/`
(decided before this run; nothing was tuned on its table). Tuning (`document/tune.json`, master seed 3132, family 1)
shares no per-draw seed with the run of this record, since every seed of it starts with 7250. `properties.json` was
copied from `document/` (the surrogate fit, family 9 under 3132; not a table seed). Run times on this host (3
processes, shared with other lanes, load average about 75): tune about 8 minutes (1,395 draws, earlier run), bank 526 s
(3,500 draws, with null masks on the 1,000 fresh ones), power 6,373 s for 16,200 planted data sets, refit about 1,440 s (about 300 s until the
background limit of the chain stopped it, then 1,138 s resumed; 18 data sets, each with its own fit and 300 bank draws).

**Scale.** Vectors are memory-mapped and read in blocks of 8,192; peak vectors held: 8,192 (plus the four
directions). After projection only 40,830 x 5 numbers are held.

## Surrogates

Taken from the real scores, after centring on documents, and nothing else: the correlation of the four scores and
log word count; a smooth marginal of each (a polynomial of degree 5 in the normal score, fitted to 61 quantiles, so
fine detail of the marginal is not carried); the document sizes and order; the cross-correlations inside documents at
lags 1, 2, 3, 5, 10 and 20. Surrogate = a sum of five vector AR(1) processes (phi 0, 0.5, 0.8, 0.95, 0.99, restarted
in each document) whose lagged covariances were fitted to the measured ones, passed through the marginals, centred on
documents and standardised again. The fit is corrected six times against the surrogates' own measured matrices.

| Space | Correlation, largest error | Autocorrelation (lags 1 to 20), largest error | Quantiles 2 % to 98 %, largest error (SD) |
| --- | ---: | ---: | ---: |
| document | 0.009 | 0.013 | 0.033 |
| length | 0.008 | 0.013 | 0.042 |
| section | 0.003 | 0.024 | 0.032 |

Bounds (stated before, tested): 0.03, 0.03 and 0.06. Lag-1 autocorrelation of the document-centred scores: 0.300,
0.369, 0.354, 0.275 (order as above), log length 0.113; at lag 20: 0.110, 0.130, 0.115, 0.078. Correlation of the
scores: frame with hedged 0.476, general with hedged 0.283, general with prescriptive 0.173, general with frame 0.112,
frame with prescriptive 0.090, prescriptive with hedged -0.013; with log length 0.277, 0.208, 0.097, 0.436.

Not carried, so a limit for part 2b: spread that differs between documents, dependence that is not a Gaussian
copula, and any shape finer than the smooth marginals. What happens when the real scores have them is in "Clouds
without groups" below.

## Detectors

All figures are computed on the 40,830 x 4 scores of each data set. "Whitened" = multiplied by the inverse square
root of the scores' own covariance; "normal scores" = ranks turned into normal quantiles per column, which removes the
marginals. Larger is more.

| Figure | Kind | Definition |
| --- | --- | --- |
| dip:j | valley | Hartigan's dip of dimension j (every 8th order statistic) |
| shape:j | shape | Jarque-Bera form (n (skew^2/6 + excess kurtosis^2/24)) of the residual of j on the other three, in whitened normal scores |
| scan | shape | the largest Jarque-Bera value over 2,000 fixed directions of the whitened normal scores |
| valley | valley | k-means (k = 2, 3 restarts) on the whitened scores of a random subsample of 10,000, fitted on a random half of the documents; dip along its axis on the other half, both ways, mean, times sqrt(n) |
| valley_scan | valley | the same with the scan direction of one half read on the other |
| anchor | with a mask | per dimension the difference of means of marked and unmarked units, against 999 rotations of the mask inside each document; along the whitened axis from unmarked to marked, Jarque-Bera (normal scores) and dip, each against the same figure along a random axis in the bank |

**Dropped after tuning** (tuning seeds, 300 draws per reference, 15 per cloud, 5 per planted cell on a grid of 5
cases x 3 shares x 6 distances; limit = the 99th percentile of the reference draws):

- marginal:j (skewness and kurtosis of the scores against a Gaussian): false alarm 0.997 to 1.000 on unplanted matched surrogates; fires on any skewed marginal.
- mixture:j (two-component normal mixture of the residual, likelihood ratio, binned EM): false alarm 0.003 to 0.027; cells of the tuning grid where it reaches 8 of 10 and shape:j does not: 0 of 90.
- dip of the residual: false alarm 0.003 to 0.020; cells where it sees and dip:j does not: 0.
- kmeans (share of the spread k-means takes out): false alarm 0.073 to 0.073; cells where it sees and scan does not: 0. Its axis stays, for valley.
- k-means on normal scores: false alarm 0.007 to 0.007; cells where it sees and neither kmeans nor scan does: 0.
- Gaussian and uniform references for the dip: matched surrogates against a Gaussian bank give dip false alarms of 0.010 to 0.017, as against their own; against uniform draws the dip loses power (halves at 2.5 SD: general 0.4 of the seeds against 1.0, prescriptive 0.2 against 1.0). The rule ranks every figure against the matched bank.
- Kept after tuning because it adds: valley_scan, which reaches 8 of 10 in 7 cells where no other valley figure does (two dimensions against, and all four, shares 2 to 10 %).

## Rule (in the code before the final bank and table; `RULE`, `RULE_TEXT`)

Constants: `whole_alarm` 0.05, `agree` 0.8, `anchor_alpha` 0.01, `seen_share` 0.8; bank 2,000 draws, fresh check
1,000, clouds 5 x 100, `rotations` 999, `run_seeds` 20.

- **figures:** Per dimension j: dip:j, the dip of the scores of j (a valley figure), and shape:j, skewness and kurtosis (Jarque-Bera form) of the residual of j on the other three in normal-score space (a shape figure). Together: scan, the largest Jarque-Bera value over 2,000 fixed directions of the whitened normal scores (a shape figure); valley, the dip along the axis of k-means with k = 2 on the whitened scores, fitted on a random subsample of one random half of the documents and read on the other, both ways, mean of the two (a valley figure); valley_scan, the same with the scan direction of one half read on the other (a valley figure). Larger is more.
- **rank:** p of a figure = (1 + bank draws at least as large) / (1 + bank draws), against the unplanted surrogates of the bank. A figure fires when p <= alpha.
- **alpha:** One alpha for every figure: the largest value at which at most whole_alarm of the bank draws have any figure firing (each bank draw ranked against the others).
- **groups:** A valley figure and a shape figure both fire, and their axes agree: |cosine| >= agree between the axes in whitened space (dip:j and shape:j: the residual axis of j; scan: its direction; valley and valley_scan: the sum of the axes of the two halves).
- **dropped:** Computed but not in the rule, because on the tuning surrogates they saw nothing that a kept figure did not: kmeans (the spread k-means takes out), a two-component mixture fit of the residual, the dip of the residual, k-means on normal scores; marginal skewness and kurtosis against a Gaussian (false alarm on every unplanted surrogate).
- **figures disagree:** Two or more figures fire, and not as "groups": shape figures without a valley, a valley without a shape figure, or axes that do not agree.
- **seen by one figure only:** Exactly one figure fires.
- **nothing seen:** No figure fires.
- **scopes:** The same rule for each dimension (its two figures) and for the dimensions together (scan, valley, valley_scan); the whole reading uses all eleven figures.
- **anchor:** With a group mask: per dimension, the difference of the means of marked and unmarked units in SD, against rotations of the mask inside each document (rotations draws; two-sided). A dimension stands apart when p <= anchor_alpha. Along the whitened axis from unmarked to marked: anchor shape (Jarque-Bera in normal-score space) and anchor valley (dip), each against the same figure along a random axis in the bank, p <= anchor_alpha. Reading: "apart, with a valley", "apart, shape beyond one cloud", "apart", "not apart".
- **seen:** In the power table a region is seen when a reading other than "nothing seen" comes in at least seen_share of the seeds; "groups" when that reading does.

## False alarms

Bank (2,000 unplanted surrogates, family 3): alpha = 0.0045; any figure fires in 0.046 of the bank draws
(each ranked against the others). Fresh unplanted surrogates (family 4, 1,000 draws), the rule's false alarm rate:

| Fresh draws | dip:0 | shape:0 | dip:1 | shape:1 | dip:2 | shape:2 | dip:3 | shape:3 | scan | valley | valley_scan | whole rule | two or more | valley and shape | anchor shape | anchor valley |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rate | 0.003 | 0.008 | 0.003 | 0.002 | 0.004 | 0.005 | 0.002 | 0.006 | 0.004 | 0.009 | 0.006 | 0.051 | 0.001 | 0.000 | 0.012 | 0.010 |

The whole rule lies just above its bound of 0.05 on fresh draws, inside 0.05 plus three binomial standard errors
(0.071; the test's acceptance bound). valley fires about twice alpha (0.009 against 0.0045). Neither was tuned away.
(The run under master seed 3132 gave 0.058 for the whole rule and 0.014 for valley_scan.)

**Anchor with a null mask** (fresh unplanted surrogates, 1,000 draws; a mask of half of a 10 % group drawn without any
move, plus 20 % wrong members): any reading other than "not apart" in 0.040 of the draws for random masks and 0.040
for clumped ones (four dimensions at anchor_alpha 0.01 each).

**Clouds without groups** that break the surrogate model (family 6, 100 draws each), rate per reading element:

| Cloud | any figure | two or more | valley and shape (upper bound of "groups") | anchor shape, random axis | anchor valley, random axis |
| --- | ---: | ---: | ---: | ---: | ---: |
| common skewed factor | 1.000 | 1.000 | 0.020 | 0.820 | 0.000 |
| heavier tails | 1.000 | 1.000 | 0.010 | 0.970 | 0.000 |
| document spread | 1.000 | 0.980 | 0.010 | 0.920 | 0.010 |
| no correlation | 0.000 | 0.000 | 0.000 | 0.010 | 0.010 |
| stronger correlation | 0.570 | 0.100 | 0.010 | 0.000 | 0.010 |

So any departure from one Gaussian-copula cloud with the measured autocorrelation (a common skewed factor, heavier
tails, spread that differs by document by 20 %, stronger correlation with its lagged covariance) makes the shape
figures fire; the readings "seen by one figure only" and "figures disagree" therefore do not show groups. Only the
valley figures stay near their rate; "groups" (a valley and a shape figure on agreeing axes) is at most 0.02 on these
clouds. A skewed cloud without groups is **not** called "groups" by the anchor-free detectors (tested), but it is
called something.

## Power table

Groups planted in fresh surrogates: a share of the units moved by a distance in SD of each moved dimension (before
planting), then centred on documents and standardised again, as part 2b's scores would be. Cases: one dimension (each
of the four); two dimensions, frame and hedged (the most correlated pair), along and against their correlation; all
four along the main axis. Layouts: `random`; `clumped` (passages of 10 units in documents that hold the group at about
60 %); `spread` (random members with their own spread 0.5 of the rest's). Anchor mask: half of the group plus 20 %
wrong members. Each cell: 20 seeds (every cell, every row; the Seeds column). Every seed draws its own surrogate,
group, mask, subsample, halves and rotations.

Cell = seen / groups / apart, in tenths of the seeds: **seen**: any reading other than "nothing seen"; **groups**: the
whole reading is "groups"; **apart**: the anchor finds every moved dimension apart. Columns: distance in SD per moved
dimension. Joint SD (Mahalanobis) per 1 SD: one: general_particular 1.06; one: attribution_frame 1.15; one: prescriptive_descriptive 1.02; one: hedged_asserted 1.19; two: along 1.20; two: against 2.00; four: main axis 1.62.

| Case | Layout | Share | Seeds | 0.4 | 0.7 | 1 | 1.4 | 1.8 | 2.5 | 3 | 4 | 6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one: general_particular | random | 0.01 | 20 | 0/0/10 | 0/0/10 | 2/0/10 | 0/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 |
| one: general_particular | random | 0.02 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 4/0/10 | 9/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: general_particular | random | 0.05 | 20 | 0/0/10 | 2/0/10 | 2/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/2/10 | 10/10/10 |
| one: general_particular | random | 0.1 | 20 | 1/0/10 | 0/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: general_particular | random | 0.3 | 20 | 0/0/10 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: general_particular | random | 0.5 | 20 | 1/0/10 | 0/0/10 | 0/0/10 | 8/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: general_particular | clumped | 0.01 | 20 | 1/0/6 | 1/0/8 | 0/0/10 | 1/0/10 | 2/0/10 | 6/0/10 | 6/0/10 | 10/0/10 | 10/2/10 |
| one: general_particular | clumped | 0.02 | 20 | 0/0/8 | 0/0/10 | 0/0/10 | 2/0/10 | 1/0/10 | 6/0/10 | 8/0/10 | 10/0/10 | 10/3/10 |
| one: general_particular | clumped | 0.05 | 20 | 0/0/10 | 0/0/10 | 1/0/10 | 0/0/10 | 2/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/2/10 |
| one: general_particular | clumped | 0.1 | 20 | 1/0/10 | 0/0/10 | 0/0/10 | 2/0/10 | 2/0/10 | 8/0/10 | 9/0/10 | 10/0/10 | 10/2/10 |
| one: general_particular | clumped | 0.3 | 20 | 0/0/10 | 0/0/10 | 1/0/10 | 0/0/10 | 0/0/10 | 4/0/10 | 10/0/10 | 10/2/10 | 10/10/10 |
| one: general_particular | clumped | 0.5 | 20 | 0/0/10 | 0/0/10 | 1/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/6/10 | 10/10/10 | 10/10/10 |
| one: general_particular | spread | 0.01 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: general_particular | spread | 0.02 | 20 | 1/0/10 | 1/0/10 | 4/0/10 | 6/0/10 | 9/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: general_particular | spread | 0.05 | 20 | 7/0/10 | 7/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: general_particular | spread | 0.1 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: general_particular | spread | 0.3 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: general_particular | spread | 0.5 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/5/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: attribution_frame | random | 0.01 | 20 | 1/0/10 | 0/0/10 | 0/0/10 | 3/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 |
| one: attribution_frame | random | 0.02 | 20 | 1/0/10 | 1/0/10 | 1/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: attribution_frame | random | 0.05 | 20 | 0/0/10 | 0/0/10 | 3/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: attribution_frame | random | 0.1 | 20 | 0/0/10 | 0/0/10 | 7/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/10/10 | 10/10/10 |
| one: attribution_frame | random | 0.3 | 20 | 0/0/10 | 0/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: attribution_frame | random | 0.5 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | random | 0.01 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 0/0/10 | 6/0/10 | 8/0/10 | 10/0/10 | 10/0/10 |
| one: prescriptive_descriptive | random | 0.02 | 20 | 1/0/10 | 0/0/10 | 1/0/10 | 0/0/10 | 3/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: prescriptive_descriptive | random | 0.05 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 9/0/10 | 10/0/10 | 10/0/10 | 10/2/10 | 10/10/10 |
| one: prescriptive_descriptive | random | 0.1 | 20 | 2/0/10 | 0/0/10 | 2/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | random | 0.3 | 20 | 0/0/10 | 0/0/10 | 1/0/10 | 2/0/10 | 6/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | random | 0.5 | 20 | 0/0/10 | 0/0/10 | 1/0/10 | 1/0/10 | 8/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | clumped | 0.01 | 20 | 0/0/6 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 2/0/10 | 6/0/10 | 10/0/10 |
| one: prescriptive_descriptive | clumped | 0.02 | 20 | 0/0/8 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 2/0/10 | 6/0/10 | 8/0/10 | 10/2/10 |
| one: prescriptive_descriptive | clumped | 0.05 | 20 | 0/0/10 | 1/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 2/0/10 | 6/0/10 | 9/0/10 | 10/2/10 |
| one: prescriptive_descriptive | clumped | 0.1 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 4/0/10 | 5/0/10 | 10/0/10 |
| one: prescriptive_descriptive | clumped | 0.3 | 20 | 0/0/10 | 1/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 2/0/10 | 2/0/10 | 6/0/10 | 10/8/10 |
| one: prescriptive_descriptive | clumped | 0.5 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 2/0/10 | 10/1/10 | 10/2/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | spread | 0.01 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 0/0/10 | 1/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: prescriptive_descriptive | spread | 0.02 | 20 | 1/0/10 | 0/0/10 | 2/0/10 | 4/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | spread | 0.05 | 20 | 8/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | spread | 0.1 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | spread | 0.3 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: prescriptive_descriptive | spread | 0.5 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: hedged_asserted | random | 0.01 | 20 | 0/0/10 | 2/0/10 | 0/0/10 | 6/0/10 | 9/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 |
| one: hedged_asserted | random | 0.02 | 20 | 0/0/10 | 0/0/10 | 1/0/10 | 7/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: hedged_asserted | random | 0.05 | 20 | 0/0/10 | 0/0/10 | 6/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| one: hedged_asserted | random | 0.1 | 20 | 0/0/10 | 1/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| one: hedged_asserted | random | 0.3 | 20 | 0/0/10 | 0/0/10 | 6/0/10 | 10/0/10 | 10/0/10 | 10/4/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| one: hedged_asserted | random | 0.5 | 20 | 0/0/10 | 1/0/10 | 6/0/10 | 10/0/10 | 10/2/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: along | random | 0.01 | 20 | 0/0/10 | 0/0/10 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 |
| two: along | random | 0.02 | 20 | 0/0/10 | 1/0/10 | 0/0/10 | 8/0/10 | 10/1/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| two: along | random | 0.05 | 20 | 0/0/10 | 2/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/6/10 | 10/10/10 |
| two: along | random | 0.1 | 20 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| two: along | random | 0.3 | 20 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: along | random | 0.5 | 20 | 0/0/10 | 1/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | random | 0.01 | 20 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| two: against | random | 0.02 | 20 | 0/0/10 | 7/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | random | 0.05 | 20 | 0/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | random | 0.1 | 20 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | random | 0.3 | 20 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | random | 0.5 | 20 | 1/0/10 | 10/0/10 | 10/2/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | clumped | 0.01 | 20 | 0/0/4 | 0/0/8 | 2/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/3/10 | 10/5/10 |
| two: against | clumped | 0.02 | 20 | 0/0/5 | 1/0/10 | 4/0/10 | 9/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/5/10 | 10/8/10 |
| two: against | clumped | 0.05 | 20 | 0/0/10 | 2/0/10 | 6/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/5/10 | 10/8/10 |
| two: against | clumped | 0.1 | 20 | 0/0/10 | 0/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/5/10 | 10/9/10 |
| two: against | clumped | 0.3 | 20 | 0/0/10 | 0/0/10 | 8/0/10 | 10/0/10 | 10/0/10 | 10/6/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | clumped | 0.5 | 20 | 0/0/10 | 9/0/10 | 10/0/10 | 10/3/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | spread | 0.01 | 20 | 0/0/10 | 1/0/10 | 4/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | spread | 0.02 | 20 | 2/0/10 | 6/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | spread | 0.05 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | spread | 0.1 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/9/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | spread | 0.3 | 20 | 10/0/10 | 10/0/10 | 10/8/10 | 10/9/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| two: against | spread | 0.5 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | random | 0.01 | 20 | 0/0/10 | 0/0/10 | 5/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 |
| four: main axis | random | 0.02 | 20 | 0/0/10 | 0/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/10/10 | 10/10/10 |
| four: main axis | random | 0.05 | 20 | 0/0/10 | 8/0/10 | 10/0/10 | 10/1/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | random | 0.1 | 20 | 0/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | random | 0.3 | 20 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/6/10 | 10/8/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | random | 0.5 | 20 | 1/0/10 | 3/0/10 | 10/0/10 | 10/7/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | clumped | 0.01 | 20 | 0/0/3 | 0/0/8 | 2/0/10 | 3/0/10 | 6/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/2/10 |
| four: main axis | clumped | 0.02 | 20 | 0/0/4 | 0/0/10 | 2/0/10 | 5/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/4/10 | 10/6/10 |
| four: main axis | clumped | 0.05 | 20 | 0/0/9 | 1/0/10 | 4/0/10 | 7/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/6/10 |
| four: main axis | clumped | 0.1 | 20 | 0/0/10 | 0/0/10 | 4/0/10 | 9/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/8/10 |
| four: main axis | clumped | 0.3 | 20 | 0/0/10 | 2/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/1/10 | 10/2/10 | 10/2/10 | 10/10/10 |
| four: main axis | clumped | 0.5 | 20 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/4/10 | 10/10/10 | 10/5/10 | 10/10/10 | 10/10/10 |
| four: main axis | spread | 0.01 | 20 | 0/0/10 | 0/0/10 | 2/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 |
| four: main axis | spread | 0.02 | 20 | 0/0/10 | 4/0/10 | 6/0/10 | 10/1/10 | 10/0/10 | 10/2/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | spread | 0.05 | 20 | 8/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | spread | 0.1 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | spread | 0.3 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |
| four: main axis | spread | 0.5 | 20 | 10/0/10 | 10/0/10 | 10/0/10 | 10/0/10 | 10/9/10 | 10/10/10 | 10/10/10 | 10/10/10 | 10/10/10 |

Groups with their own spread are "seen" from 0.4 to 1 SD at shares of 5 % and more: the narrower spread is itself a
departure from one cloud, which the shape figures see without any distance.

**Where power does not grow with distance.** Every distance whose rate lies below the highest rate at a shorter distance
in the same row (90 rows, 8 steps each): seen 41 (8 of them by 0.1 or more), groups 61 (6 by 0.1 or more), apart 0.
Flagged (a drop of more than two standard errors and 0.1): four: main axis, clumped, share 0.5, 3 SD (groups).

### Smallest region the rule can see

Per row the shortest distance from which at least 16 of 20 seeds (and at every longer distance) read: seen; groups. In
SD per moved dimension (joint SD); "-" never up to 6 SD.

| Case | Layout | 0.01 | 0.02 | 0.05 | 0.1 | 0.3 | 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one: general_particular | random | 2.5 (2.7); - | 1.8 (1.9); 6 (6.4) | 1.8 (1.9); 6 (6.4) | 1.4 (1.5); 4 (4.2) | 1.4 (1.5); 3 (3.2) | 1.8 (1.9); 2.5 (2.7) |
| one: general_particular | clumped | 4 (4.2); - | 3 (3.2); - | 3 (3.2); - | 3 (3.2); - | 3 (3.2); 6 (6.4) | 1.8 (1.9); 4 (4.2) |
| one: general_particular | spread | 2.5 (2.7); 6 (6.4) | 1.8 (1.9); 4 (4.2) | 1 (1.1); 4 (4.2) | 0.4 (0.4); 3 (3.2) | 0.4 (0.4); 1.8 (1.9) | 0.4 (0.4); 2.5 (2.7) |
| one: attribution_frame | random | 1.8 (2.1); - | 1.8 (2.1); 6 (6.9) | 1.4 (1.6); 6 (6.9) | 1.4 (1.6); 4 (4.6) | 1 (1.1); 3 (3.4) | 1.4 (1.6); 2.5 (2.9) |
| one: prescriptive_descriptive | random | 4 (4.1); - | 2.5 (2.6); 6 (6.1) | 1.8 (1.8); 6 (6.1) | 1.8 (1.8); 4 (4.1) | 2.5 (2.6); 3 (3.1) | 1.8 (1.8); 2.5 (2.6) |
| one: prescriptive_descriptive | clumped | 6 (6.1); - | 4 (4.1); - | 4 (4.1); - | 6 (6.1); - | 6 (6.1); - | 2.5 (2.6); 4 (4.1) |
| one: prescriptive_descriptive | spread | 2.5 (2.6); 6 (6.1) | 1.8 (1.8); 4 (4.1) | 0.4 (0.4); 4 (4.1) | 0.4 (0.4); 3 (3.1) | 0.4 (0.4); 1.8 (1.8) | 0.4 (0.4); 2.5 (2.6) |
| one: hedged_asserted | random | 1.8 (2.1); - | 1.8 (2.1); 6 (7.1) | 1.4 (1.7); 6 (7.1) | 1.4 (1.7); 4 (4.7) | 1.4 (1.7); 3 (3.6) | 1.4 (1.7); 2.5 (3.0) |
| two: along | random | 1.8 (2.2); - | 1.4 (1.7); 6 (7.2) | 1.4 (1.7); 6 (7.2) | 1 (1.2); 4 (4.8) | 1 (1.2); 3 (3.6) | 1.4 (1.7); 2.5 (3.0) |
| two: against | random | 1 (2.0); 4 (8.0) | 1 (2.0); 3 (6.0) | 0.7 (1.4); 2.5 (5.0) | 0.7 (1.4); 2.5 (5.0) | 0.7 (1.4); 1.8 (3.6) | 0.7 (1.4); 1.4 (2.8) |
| two: against | clumped | 1.8 (3.6); - | 1.4 (2.8); 6 (12.0) | 1.4 (2.8); 6 (12.0) | 1.4 (2.8); 6 (12.0) | 1 (2.0); 3 (6.0) | 0.7 (1.4); 1.8 (3.6) |
| two: against | spread | 1.4 (2.8); 3 (6.0) | 1 (2.0); 2.5 (5.0) | 0.4 (0.8); 1.8 (3.6) | 0.4 (0.8); 1.4 (2.8) | 0.4 (0.8); 1 (2.0) | 0.4 (0.8); 1.8 (3.6) |
| four: main axis | random | 1.4 (2.3); 6 (9.7) | 1 (1.6); 4 (6.5) | 1 (1.6); 3 (4.9) | 0.7 (1.1); 2.5 (4.0) | 0.7 (1.1); 2.5 (4.0) | 1 (1.6); 1.8 (2.9) |
| four: main axis | clumped | 2.5 (4.0); - | 1.8 (2.9); - | 1.8 (2.9); - | 1.4 (2.3); 6 (9.7) | 1.4 (2.3); 6 (9.7) | 1 (1.6); 4 (6.5) |
| four: main axis | spread | 1.4 (2.3); 4 (6.5) | 1.4 (2.3); 3 (4.9) | 0.4 (0.6); 2.5 (4.0) | 0.4 (0.6); 1.8 (2.9) | 0.4 (0.6); 1.8 (2.9) | 0.4 (0.6); 1.8 (2.9) |

With the anchor: apart; apart with shape or valley; apart with a valley (SD per moved dimension):

| Case | Layout | 0.01 | 0.02 | 0.05 | 0.1 | 0.3 | 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| one: general_particular | random | 0.4; 2.5; 6 | 0.4; 2.5; 6 | 0.4; 1.8; 4 | 0.4; 1.4; 4 | 0.4; 1.8; 3 | 0.4; 1.8; 2.5 |
| one: general_particular | clumped | 0.7; 4; - | 0.4; 4; - | 0.4; 3; - | 0.4; 4; - | 0.4; 4; 6 | 0.4; 2.5; 4 |
| one: general_particular | spread | 0.4; 2.5; 6 | 0.4; 2.5; 4 | 0.4; 2.5; 4 | 0.4; 1.8; 3 | 0.4; 1.4; 1.8 | 0.4; 0.4; 2.5 |
| one: attribution_frame | random | 0.4; 1.8; 6 | 0.4; 1.8; 6 | 0.4; 1.4; 4 | 0.4; 1.4; 4 | 0.4; 1; 3 | 0.4; 1.4; 2.5 |
| one: prescriptive_descriptive | random | 0.4; -; - | 0.4; 6; 6 | 0.4; 4; 6 | 0.4; 4; 4 | 0.4; 3; 3 | 0.4; 2.5; 2.5 |
| one: prescriptive_descriptive | clumped | 0.7; -; - | 0.4; -; - | 0.4; -; - | 0.4; -; - | 0.4; 6; 6 | 0.4; 4; 4 |
| one: prescriptive_descriptive | spread | 0.4; 6; 6 | 0.4; 4; 4 | 0.4; 3; 4 | 0.4; 3; 3 | 0.4; 1.8; 1.8 | 0.4; 2.5; 2.5 |
| one: hedged_asserted | random | 0.4; 1.8; 6 | 0.4; 1.8; 6 | 0.4; 1.4; 4 | 0.4; 1.4; 4 | 0.4; 1.4; 2.5 | 0.4; 1.4; 2.5 |
| two: along | random | 0.4; 1.8; 6 | 0.4; 1.4; 6 | 0.4; 1.4; 4 | 0.4; 1; 4 | 0.4; 1; 2.5 | 0.4; 1.4; 2.5 |
| two: against | random | 0.4; 1; 4 | 0.4; 0.7; 3 | 0.4; 0.7; 2.5 | 0.4; 0.7; 2.5 | 0.4; 0.7; 1.8 | 0.4; 0.7; 1.4 |
| two: against | clumped | 0.7; 1.4; - | 0.7; 1.4; 6 | 0.4; 1; 6 | 0.4; 1; 4 | 0.4; 1; 3 | 0.4; 0.7; 1.8 |
| two: against | spread | 0.4; 1.4; 2.5 | 0.4; 1; 2.5 | 0.4; 0.4; 1.8 | 0.4; 0.4; 1.4 | 0.4; 0.4; 1 | 0.4; 0.4; 1 |
| four: main axis | random | 0.4; 1; 4 | 0.4; 1; 4 | 0.4; 0.7; 3 | 0.4; 0.7; 2.5 | 0.4; 0.7; 1.8 | 0.4; 0.7; 1.8 |
| four: main axis | clumped | 0.7; 2.5; - | 0.7; 1.8; - | 0.4; 1.4; 6 | 0.4; 1.4; 6 | 0.4; 1.4; 4 | 0.4; 1; 2.5 |
| four: main axis | spread | 0.4; 1.4; 3 | 0.4; 1.4; 2.5 | 0.4; 0.7; 2.5 | 0.4; 0.4; 1.8 | 0.4; 0.4; 1 | 0.4; 0.4; 1.4 |

**The known marker groups** (0.4 to 1.8 SD from unmarked text on their own dimension; audit 1's figure, iteration-1
directions), one dimension:
- **Random and clumped layouts: below what the rule calls "groups".** No such cell up to 1.8 SD reads "groups" in more
  than 5 of 20 seeds (that one: hedged, halves, random, 1.8 SD); the rows reach 16 of 20 from 2.5 SD for halves, 3 to
  6 SD for 2 % to 30 %, never up to 6 SD for 1 % or (except general, 30 %, 6 SD) for clumped groups under 50 %.
- **At the top edge a large group with its own narrower spread is seen**: 30 % at 1.8 SD reads "groups" in 20 of 20
  seeds on general and on prescriptive; halves narrower at 1.8 SD in 10 and 2 of 20; 5 % and 10 % narrower at most 1 of
  20 up to 1.8 SD.
- **Without the anchor** "seen" (shape figures) reaches into the top of the range: random layout from 1 to 1.8 SD for
  shares of 2 % and more on frame, hedged and general, 1.8 to 2.5 SD on prescriptive, 1.8 to 6 SD when clumped; narrower
  groups of 5 % and more from 0.4 to 1 SD. "Seen" alone does not say "groups" (clouds above).
- **With the anchor** every moved dimension stands apart from 0.4 SD in every random and spread row and from 0.4 to
  0.7 SD in the clumped ones; but a mask drawn from one cloud with a probability that rises with the score stands apart
  too (tested), so "apart" shows a shift of the marked units, not a group. "Apart, with a valley" in 16 of 20 seeds
  comes inside the range only at its top edge, for narrower groups (1.8 SD: 30 % on general and prescriptive, 20 of
  20); otherwise from 2.5 SD (general and frame halves, random) or later. Below 16 of 20: hedged halves, random, 1.8 SD,
  10 of 20; general halves narrower, 1.8 SD, 14 of 20.

Two dimensions against their correlation (2.0 joint SD per SD) reach "groups" inside the same per-dimension range:
halves from 1.4 SD (2.8 joint SD; 20 of 20), 30 % narrower from 1.0 SD (2.0 joint SD; 16 of 20), 10 % narrower from
1.4 SD (18 of 20). Four dimensions along the main axis: halves from 1.8 SD (2.9 joint SD).

### Read again as part 2b would (refit)

Six cells, 3 seeds each: properties fitted again to the planted scores, a bank of 300 own draws and its own alpha,
as part 2b would do on real scores that hold such a group. The reading with the refitted bank equals the reading with
the fixed bank in 17 of 18 data sets ("groups" in 15; all four dimensions, clumped, 30 %, 1.8 SD: "figures disagree"
with the fixed bank in 3, with the refitted bank in 2 and "seen by one figure only" in 1). Fewer figures fired with the
refitted bank in 4 of 18 (shape figures in the three clumped data sets, dip:0 once), more in none. So the
fixed bank does not make the table look better at these points; at 300 draws the refit check is coarse.

## Space options for part 2b

- `length`: each score regressed on log word count with one constant per document (`without_length`). Correlation of
  the scores with log length then 0.000; their correlations fall to: frame with hedged 0.438, general with hedged 0.187, general with prescriptive 0.153, general with frame 0.058, frame with prescriptive 0.071, prescriptive with hedged -0.061.
- `section`: centred on sections, a section being a run of one heading inside one document of the version-2 frame
  (`sections`, `without_sections`); sections under 5 units use their document's mean. 3,012 sections; 2,372 units in
  small sections. Autocorrelation of the four scores, document-centred before and section-centred after:

| Lag | before | after |
| ---: | --- | --- |
| 1 | 0.300, 0.368, 0.354, 0.275 | 0.117, 0.154, 0.154, 0.111 |
| 2 | 0.238, 0.290, 0.278, 0.206 | 0.046, 0.060, 0.063, 0.033 |
| 5 | 0.177, 0.213, 0.196, 0.150 | -0.006, -0.009, -0.008, -0.006 |
| 20 | 0.110, 0.130, 0.114, 0.078 | -0.011, -0.011, -0.005, -0.011 |

  Section-mean removal takes out most of the slow drift (lag 20 from 0.08 to 0.13 down to -0.01) and leaves a short
  one (lag 1: 0.11 to 0.15), with the small negative bias that centring on short sections gives. Heading levels are not
  stored, so nested sections and two neighbouring sections with the same heading cannot be told apart.

Both spaces have their own `properties.json` (bounds met: table above). Part 2a calibrated the `document` space only.

## Freeze and run (part 2b)

`freeze` records the hashes of the four code files, the rule and its text, the bounds, the parameters, the seeds
(master and families), the space, `properties.json`, `bank.jsonl`, `calibration.json`, `power.json`, the directions,
units, vectors, group masks and frame, and refuses when properties, bank, calibration and power table do not belong
to each other or to the inputs, when the surrogate fit in `properties.json` is outside its bounds, and when `run`
has already been made in that directory (`metrics.json`: no second freeze after run). `calibration.json` carries the
code hashes, and `power` refuses a calibration made with other code. `run` refuses without `freeze.json` and names every part that differs. It reads the
real scores 20 times with independent subsample, halves and rotations, decides on the median p of each figure, and
gives the anchor reading for every row of `--mask` (one mask per dimension, for EP-21's markers). Built and tested on
synthetic files only; not run on the corpus.

**Must be calibrated again when the directions or the covariance change** (EP-21's pairs, another space): the
properties, the whole bank with alpha, the fresh check, the clouds and the power table. The figures are not free of
the covariance: the cloud "stronger correlation" (correlations times 1.8, with the lagged covariances changed with
them) made the rule fire in 0.52 of the draws against a bank of the measured process. Distances in SD and joint SD
also depend on the correlation.

## The eight points of structure audit 2 ("For part 2")

| Point | State | How |
| --- | --- | --- |
| 1. Independent randomness per seed; 20 seeds near each threshold; false alarm rate on the unplanted real scores from 20 subsamples | **repaired** for the first two; the real false alarm rate **left to part 2b** | every seed draws its own surrogate, subsample, halves, rotations, group and mask (tested); 20 seeds in every power cell (810 cells, so at and away from each threshold), on master seed 7250 that no earlier step used; `run` reads the real scores with 20 seeds. On the real scores nothing was computed here, by design. Not met in part 2a: the refit check has 3 seeds per cell, not 20 |
| 2. Calibrated rank among many draws; false alarm rate per figure and for the whole rule | **repaired** | rank among 2,000 bank draws; one alpha; rates per figure and whole rule on 1,000 fresh draws and on 5 clouds |
| 3. Power grows with distance, or the table flags it | **repaired** | flagged places listed, and every drop below an earlier maximum counted (all, and by 0.1 or more); the bank is not refitted per data set, and the refit check shows what refitting changes |
| 4. Joint SD beside SD per dimension | **repaired** | in every table |
| 5. Grid with 2.5 SD and shares of 1, 2, 5, 30 % | **repaired** | 0.4 to 6 SD (9 distances), shares 1 to 50 % |
| 6. Groups that clump in documents and passages, and groups with their own spread | **repaired**, for 4 of the 7 cases | `clumped` and `spread` rows |
| 7. Detectors aimed at 0.4 to 1.8 SD; say if halves under 2 SD on one dimension stay invisible and if shape figures cannot tell a mixture from one skewed cloud | **repaired** (stated) | "groups" on one dimension from 2.5 SD for halves in random layout, at most 5 of 20 seeds up to 1.8 SD for random and clumped groups, 20 of 20 at 1.8 SD for a 30 % group with its own narrower spread; shape figures fire on every cloud that is not one Gaussian copula; the anchor sees 0.4 SD shifts, not groups |
| 8. "Inconclusive" split into "seen by one figure only" and "figures disagree" | **repaired** | four readings, per dimension and together |

## Deviations

- **Two earlier runs, both under master seed 3132, were superseded.** (1) `document-run1/`: bank, power table and
  refit with a twelfth figure, `kmeans` (the spread k-means takes out). The tracked tuning showed it never saw what the
  scan did not, and the packet says such a detector is dropped, so it was taken out of the rule (its axis stays, for
  valley); the decision was taken on the tuning figures, not on that table (alpha 0.004, fresh whole-rule rate 0.057).
  (2) `document/`: the same with the eleven-figure rule, 8 seeds per cell and 20 only where the first 8 were not
  unanimous (9,552 data sets, 1,919 s). It reused run 1's per-cell seeds (same master seed, same cell keys), so its table
  was not on seeds that no earlier step used, and its seed counts depended on its own first results (audit of PR #863,
  points M2 and M3). (3) `document-run3/`, this record: master seed 7250, which no earlier step used; rule, bounds,
  parameters and grid as in run 2 except the seed count (20 in every cell) and the master seed; four checks added to
  `freeze`/`power` and the null-mask line (code changes below) do not change any figure of the rule. Both earlier runs
  are kept private and not used.
- `tune.json` was written by the code before valley_scan entered the rule and kmeans left it (its header holds that
  code's hash); the figures it compares are computed by the same functions.
- Seeds: 20 in every cell of the power table (810 cells); 18 refit data sets (3 per cell).
- `clumped` and `spread` rows only for 4 of the 7 cases (time); 16,200 planted data sets in 6,373 s.
- The whole rule's fresh false alarm rate (0.051) is just above its nominal 0.05; valley alone fires 0.009 against an
  alpha of 0.0045. Not tuned away.
- Code changes after the audit (tests first, seen failing): `PARAMS['seeds']` 20 for every cell (replacing
  `first_seeds`/`near_seeds`); `drops` counts every fall below an earlier maximum; `calibration.json` carries the code
  hashes and `power` refuses a calibration of other code; `freeze` refuses a surrogate fit outside its bounds and a
  second freeze after `run` (`metrics.json` present); the fresh check draws null masks. The synthetic test fixture of
  the file tests now gives a smooth log length and 20 fit draws so that its fit is inside the bounds `freeze` now
  demands; one anchor test reads 12 clouds instead of one (a single draw at alpha 0.01 against a bank of 200 is too
  coarse).
- The dip is computed on every 8th order statistic (error at most about 1e-4, against bank spreads of about 1e-3).
- The anchor mask has a fixed recall of 0.5 and 20 % wrong members; other shares are not tabled.
- The known marker range (0.4 to 1.8 SD) is audit 1's, from the iteration-1 directions, not from the ep17 or EP-21 ones.
- The real scores' smooth marginals, correlations, autocorrelations and the section and length figures above were
  computed and seen, as the packet allows; no detector figure was.
- Not used: the model (no text was embedded; the directions come from stored pair vectors), any corpus text.

## What this does not show

- Anything about the corpus. The rule is blind to the real scores; part 2b applies it once, after a freeze.
- That the surrogates are right: they carry correlation, smooth marginals, layout and short-lag autocorrelation only.
  If the real scores differ in another way (spread by document, a non-Gaussian dependence), the shape figures will
  fire (clouds table) and only "groups" keeps its stated false alarm rate (at most 0.03 on the five clouds tried).
- Power for other groups than those planted: groups that differ in shape rather than place, several groups, groups on
  three dimensions, clumped groups on frame, hedged or two along, other anchor recall or wrong shares.
- The anchor's power to tell a group from a graded tendency: none shown; "apart" is a shift.
- The two- and three-sentence windows (EP-24), the `length` and `section` spaces (no bank or table), other
  directions (EP-21), a second embedding model.
- An independent check: the strong-model audit (D-023, D-014) is the planner's.
