# Outside anchor on the EP-17 directions (EP-31, R313/A41)

**LLM-built.** Made by an LLM executor (R313/A41); no expert judged anything here. **An unmarked sentence is not proof of an
unsupported claim. None of these figures is critic performance.**

One frozen run each of `epistemic_anchor` (out `anchor-ep17`) and `epistemic_support` (out `support-ep17`), at main
9bbb7d7, with no code change. Version-2 sentences (frame 577930ddf634, 65 documents, 40,830 sentences after the anchor's
rules) and their stored bge-m3 vectors. Directions: the stored ep17 pair vectors in the selection EP-21 and EP-27 use
(headline writers, pairs of 15 to 30 words in both poles), read from `epistemic-dims/ep21/headline-pairs`: 284 pairs for
general_particular, 277 for attribution_frame, 284 for prescriptive_descriptive, 283 for hedged_asserted. Marker lexicon 6.
Headline dimensions, fixed by the planner before any figure: **general_particular** (high pole: general) and
**attribution_frame**. Obligation (prescriptive_descriptive) and hedged_asserted are further rows, labelled "further row, not
headline (audit 6)". Stance and inferred are not in the pair folder and were not scored ("not judged").

## Result

- **Position.** general_particular rises with place in the document as expected: mean Spearman 0.091 (0.054 to 0.129), 45 of
  64 documents above 0, 0.080 with length removed, no one of 200 random directions as far. Its marker score alone rises by
  0.046 (0.024 to 0.072) and loses the trend with length removed (0.020, -0.011 to 0.050). attribution_frame shows a trend
  that was not expected: 0.065 (0.016 to 0.109), 1.5 % of random directions as far; its marker score alone shows none.
- **Support (citations and notes, ten fold-seed pairs).** Neither headline dimension is decided: both read **not decided**
  on 10 of 10 pairs (gain over baseline 0.009 to 0.014 for general, 0.010 to 0.016 for frame, with intervals reaching past
  0.02, so not "no gain"; added to the cues 0.001 to 0.002 and -0.002 to 0.001). The ceiling itself is not decided on 10 of
  10: no score did show help on this label, and a "no gain" here cannot park a dimension. A row is read whatever the
  ceiling does, so this does not show that help was impossible. Obligation and hedged read **no gain** on 10 of 10.
- **Against the expectations written before:** frame's position trend and general's "not decided" (expected "no gain")
  differ from them; the other frozen rows agree (4 of 5 support rows, 1 of 2 position rows). The two further position
  rows, whose expectations were not frozen, both differ too: hedged shows a trend (none expected), obligation shows none
  (later expected).

## Expectations, written before either freeze

Written at 06:21 UTC from the published r313 figures (`epistemic-anchor-r313.md`, the "Second check" of
`epistemic-support-r313.md`), **with those figures known**; no ep17 anchor figure existed. The r313 attributed direction was
built from other pairs than the ep17 frame direction; its figures were used as the nearest known ones.

| Row | Expected | Reason (one line) |
| --- | --- | --- |
| position, general_particular | later | r313 general rose with position, 0.081 (0.041 to 0.122); conclusions come after methods and results |
| position, attribution_frame | none | r313 attributed showed no trend, 0.009 (-0.025 to 0.045); reports of others' work sit early and late |
| position, prescriptive_descriptive | later | r313 0.122; recommendations near the end (further row: the anchor freezes no expectation for it) |
| position, hedged_asserted | none | r313 0.041 with 14.5 % of random directions as far; a U, not a slope (further row, as above) |
| support, headline together | not decided | it holds the frame score, whose r313 counterpart gained 0.022 to 0.035 over baseline |
| support, general_particular | no gain | r313 general gained 0.001 to 0.006, no gain on 10 of 10 |
| support, attribution_frame | not decided | r313 attributed gained 0.022 to 0.035 over baseline, -0.002 to 0.003 over cues |
| support, prescriptive_descriptive | no gain | r313 -0.001 to 0.002, no gain on 10 of 10 |
| support, hedged_asserted | no gain | r313 -0.007 to -0.001, no gain on 10 of 10 |

The anchor freeze stores the position expectation of the two headline dimensions only (the module's design); the two further
rows are kept in the private `anchor-ep17/expected-position.json` (sha256 5fa00d5c9b49) beside it. The support freeze stores
all five readings (`expected-readings.json`, sha256 c7191fe179b9).

## Commands and times

All under `nice -n 15`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`, at 9bbb7d7; the private script
`anchor-ep17/run.sh` holds them.

```sh
R=/work/embed-write/output; D=$R/epistemic-dims; A=$D/anchor-ep17; S=$D/support-ep17; PAIRS=$D/ep21/headline-pairs
cp $D/anchor-r313/masked-vectors.npy $D/anchor-r313/masked-vectors.json $A/
cp $D/support-r313/reach-vectors.npy $D/support-r313/reach-vectors.json $S/
python -m experiments.epistemic_anchor freeze --out $A --lexicon 6 \
  --frame $R/epistemic-corpus-v2/frame.jsonl --units $R/epistemic-corpus-v2/units/units-sentence.jsonl \
  --vectors $D/v2-vectors/vectors-sentence.npy --pairs $PAIRS \
  --pair-vectors $D/ep17/pair-vectors.npy --pair-index $D/ep17/pair-vectors.json \
  --model-dir $HOME/.cache/embed-write/models/bge-m3 --verdicts $D/anchor-r313/verdicts.jsonl \
  --headline general_particular attribution_frame --other-note "further row, not headline (audit 6)" \
  --expect $A/expected-position.json
python -m experiments.epistemic_anchor run --out $A
python -m experiments.epistemic_support freeze --out $S --anchor $A --pairs $PAIRS \
  --converted $R/epistemic-corpus-v2/converted --expect-readings $S/expected-readings.json
python -m experiments.epistemic_support run --out $S
```

| Step | UTC, 2026-12-05 | Output |
| --- | --- | --- |
| expected readings written | 06:21:58 | `support-ep17/expected-readings.json`, `anchor-ep17/expected-position.json` |
| anchor freeze | 06:22 to 06:23:25 | `freeze.json` sha256 fbe0048b6b0c; lexicon 6 (89c18d4226c7), lowest cosine of 64 re-embedded checks 0.99999994 |
| anchor run | 06:23:29 to 06:23:56 | `results.json` 0e6a9750a3a2; no masked text embedded (stored key 3c877f95ead4 matched) |
| support freeze | 06:25:56 | `freeze.json` sha256 c1eba6f16afb; 5 rows read, 10 seed pairs (201/301 to 210/310), 16 cues |
| support run | 06:26:03 to 12:26:35 | stopped twice by the executor's tool time limit (08:32, 10:36); the same `run` given again each time, resuming from `fits.json`; no second freeze |

Module hash: from R313/A62-A65 (PR #902) on, the tracked `experiments/epistemic_support.py` (sha256 8bb734ef705a) no
longer matches the module sha256 stored in the support-ep17 freeze (frozen: the module at fdf702e, sha256 4c2c182d4c4b).

The support run needed 6 hours of wall time on a host shared with two other lanes (load about 25). Its difference from the
anchor run on the shared figures is 0.0 (the module's own check).

## Position: mean over documents of Spearman(score, place)

Basis: population the 40,830 kept version-2 sentences of 65 documents, the 64 documents with at least 30 sentences counted;
metric the mean over documents of Spearman's rho between score and the frame's place; interval 95 % document bootstrap, 1000
draws; null circular shift inside each document; reference 200 random directions. Scores: projections of the stored sentence
vectors on the ep17 directions (LLM-written pairs, bge-m3), or the lexicon-6 marker score (LLM-built lexicon). Built by this
executor's run.

| Dimension | Score | Mean (95 %) | Shift p | Documents above 0 | Random directions as far | Expected | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| general_particular | direction, raw | 0.091 (0.054 to 0.129) | 0.001 | 45 of 64 | 0.000 | later | as expected |
| general_particular | direction, without length | 0.080 (0.042 to 0.120) | 0.001 | 42 of 64 | | later | as expected |
| general_particular | marker score alone, raw | 0.046 (0.024 to 0.072) | 0.001 | 45 of 63 | | | |
| general_particular | marker score alone, without length | 0.020 (-0.011 to 0.050) | 0.114 | 36 of 63 | | | |
| attribution_frame | direction, raw | 0.065 (0.016 to 0.109) | 0.002 | 43 of 64 | 0.015 | none | trend, none was expected |
| attribution_frame | direction, without length | 0.059 (0.009 to 0.103) | 0.002 | 41 of 64 | | none | trend, none was expected |
| attribution_frame | marker score alone, raw | 0.012 (-0.013 to 0.038) | 0.287 | 29 of 62 | | | |
| attribution_frame | marker score alone, without length | -0.017 (-0.042 to 0.016) | 0.140 | 32 of 62 | | | |
| hedged_asserted | direction, raw (further row) | 0.088 (0.051 to 0.123) | 0.001 | 49 of 64 | 0.000 | (none) | trend, none was expected |
| hedged_asserted | direction, without length (further row) | 0.082 (0.045 to 0.119) | 0.001 | 46 of 64 | | (none) | trend, none was expected |
| prescriptive_descriptive | direction, raw (further row) | -0.010 (-0.048 to 0.027) | 0.584 | 27 of 64 | 0.730 | (later) | no trend found |
| prescriptive_descriptive | direction, without length (further row) | -0.015 (-0.054 to 0.023) | 0.404 | 24 of 64 | | (later) | no trend found |

The marker rows were made after the run by a private script (`anchor-ep17/marker_position.py`) with the module's own
`position_figures` and `without_length` on the same rows; a document where the marker score is constant has no rank
correlation and drops out (63 and 62 documents). Expectations in brackets were not frozen; the module reads further rows
against "none". By area, general's trend is clear in engineering (0.254) and top10 (0.133) and absent in computing (-0.011);
frame's in computing (0.110) and engineering (0.155).

Against r313: obligation's position trend there (0.122) is gone on the ep17 direction (-0.010), which agrees with audit 6's
finding that the ep17 obligation direction does not measure what its name says. Hedged's trend is larger here (0.088 against
0.041).

## Support: citations and notes over the ten fold-seed pairs

Basis: population the natural sample of 4,036 sentences, 258 marked with a citation or note, from 22 documents; metric AUC of a
logistic model fitted on held-out whole documents (10 folds), gain = difference in AUC; intervals 95 % document bootstrap;
reference the baseline (log length, place, place squared, area) and, for "added to cues", the baseline with the sixteen
surface cues. Labels: the authors' own marks, removed from the text before embedding (LLM-built masking; mark precision read
by one LLM evaluator in r313, reused). The reading of a row is what at least 8 of 10 seed pairs give. **5 rows are read; no
correction is made for the number of rows.** Baseline 0.624; baseline and cues 0.674 (0.623 to 0.721).

| Row | Helps / no gain / not decided of 10 | Rule met without the cues | Gain over baseline, range over seeds | Added to cues, range | Reading | Expected before |
| --- | --- | --- | --- | --- | --- | --- |
| ceiling, full vectors | 0 / 0 / 10 | 0 of 10 | 0.026 to 0.044 | -0.004 to 0.015 | not decided | |
| headline together | 0 / 0 / 10 | 0 | 0.019 to 0.028 | -0.001 to 0.002 | not decided | not decided |
| general_particular | 0 / 0 / 10 | 0 | 0.009 to 0.014 | 0.001 to 0.002 | not decided | no gain |
| general_particular, marker score alone | 0 / 10 / 0 | 0 | -0.005 to -0.000 | -0.004 to -0.001 | no gain | (not frozen) |
| attribution_frame | 0 / 0 / 10 | 0 | 0.010 to 0.016 | -0.002 to 0.001 | not decided | not decided |
| attribution_frame, marker score alone | 0 / 0 / 10 | 0 | 0.017 to 0.023 | 0.008 to 0.010 | not decided | (not frozen) |
| hedged_asserted (further row) | 0 / 10 / 0 | 0 | -0.009 to -0.001 | -0.005 to 0.000 | no gain (ceiling: not decided) | no gain |
| prescriptive_descriptive (further row) | 0 / 10 / 0 | 0 | -0.002 to -0.000 | -0.003 to -0.001 | no gain (ceiling: not decided) | no gain |

The marker rows were made after the run by a private script (`support-ep17/marker_rows.py`) with the module's own `others`,
`judge_score` and `over_seeds` on the same natural sample and seeds, the marker score in place of the direction score; they
are not among the 5 rows read. For a marker score "rule met without the cues" cannot be met, since one of its rivals is the
same marker score. The frame's marker score adds 0.008 to 0.010 to the cues; its direction adds -0.002 to 0.001.

On the frozen split (16/19, deciding nothing) the main ceiling gains 0.039 (0.016 to 0.059) and adds 0.005 (-0.007 to 0.017)
to the cues, as in r313. The other label groups (all marks, pointers, marks in reach) are description only and stand in the
private `tables.md`; marks in reach stopped at the ceiling again.

One description row is named here so that it is not later taken for a reading: on the pointer label (195 pairs from 29
documents, the frozen split only, no seed pairs) the frame score meets the full rule, gain over baseline 0.082 (0.037 to
0.127), added to the cues 0.048 (0.018 to 0.076), while the full-vector ceiling does not. The freeze names this label
"description only"; it is not among the 5 rows read, is one of many uncorrected rows, and its matched AUC is 0.431 (0.336
to 0.511), under 0.5: the frame score goes with the absence of a pointer. It is not a "helps" reading.

## How to read it

- The general direction follows a fact outside the pairs: later sentences score more general, beyond random directions and
  beyond its marker score once length is removed. That is weak support: position is a coarse outside fact, and r313's
  obligation trend went with between-section structure (anchor audit 1).
- The frame direction also follows position, which nobody predicted; its marker score does not. What the direction picks up
  there is not known from this run.
- For citations and notes, nothing is decided for the two headline dimensions. The ceiling of the full vectors is itself not
  decided, so it is not known that this label can show a gain; no score did, and neither direction adds anything sure to
  the surface cues.
- Expected readings agreed on 4 of 5 support rows and on 1 of 2 frozen position rows; they were written with the r313 figures
  known, so the agreement shows little.

## What this does not show

- An unmarked sentence is not proof of an unsupported claim. The authors' marks are a weak, partial label.
- No critic was run; no figure here is critic performance.
- One embedding model (bge-m3); another model may give other directions.
- The version-2 frame, not version 3.
- Position is a weak outside fact: a trend says the score follows the build of documents, not that it measures its name.
- No G-01 threshold follows from this run.

## Scale

Texts streamed; corpus vectors memory-mapped and projected in blocks of 8,192; the probes hold at most 5,696 distinct masked
vectors. Peak resident memory of the support run 1.5 GB (1,508,844 kB). Nothing embedded in either run: 5,276 masked vectors
from anchor-r313 and 4,988 reach vectors from support-r313 were copied and their stored keys (texts and model hashes) matched.
Each freeze re-embeds 64 stored texts to check the stored vectors (module design).

## Deviations

- Pairs folder: the stored `ep21/headline-pairs` (premise: cosine 1.0 to the EP-27 direction for all four judged dimensions,
  pair counts 277 / 284 / 284 / 283) instead of a new folder; no code change.
- The anchor run came before the support freeze, as the module requires (support freezes on the anchor's run). No anchor
  figure was read before the support freeze; the expected readings file predates both freezes.
- The support run was stopped twice by the executor's tool limit and resumed with the same command.
- The marker-score rows were made after the runs, outside the freezes, by private scripts using the modules' own functions.

## Residuals

- The frame direction's position trend is unexplained.
- The rows for the marker scores alone are post hoc and were not frozen.
- Private files: `epistemic-dims/anchor-ep17/`, `epistemic-dims/support-ep17/`.

## Audit and repair

T4 audit (strong model, LLM-built, 2026-12-05, at dfed621): not yet, 2 material, both wording; every table figure, the
freeze order and the resumes were recomputed or checked and hold. Repaired by the planner in this file only, no figure
changed: the two sentences that said the label could not show help (the frozen definitions say only that it is not known),
with the pointer description row named; and the count of agreeing expectations (4 of 5, not 3 of 5). Noted from the audit,
not changed: the ceiling meets the rule without the cues on 0 of 10 seed pairs here against 9 of 10 in r313, because the
lexicon-6 marker score is among its rivals (gain over markers 0.008 to 0.022, every interval including 0); the support
`results.json` field "embedded: 4988" counts texts taken from the reach store, nothing was embedded; the masked file holds
5,277 rows, 5,276 distinct; the freeze names 3 threads, the run used 2.

## T4 re-read under D-030 item 11 (EP-38, R313/A62)

D-030 item 11 aligns the T4 reading rule to D-029's wording: a row helps when **at least one** of the ten fold-seed pairs
reads "helps" (`experiments.epistemic_support.t4_reading`; `over_seeds` now also returns it as `t4`). Without a pair that
helps, "no gain" still needs 8 of 10 pairs and anything else is "not decided". The 8-of-10 share still reads the other rows.
Re-read from the frozen results of this run (`output/epistemic-dims/support-ep17/results.json`, private), citations-and-notes
label, by the executor (LLM-built, no expert judgment):

| Row | Helps / no gain / not decided of 10 | Old reading (8 of 10) | T4 under D-030 |
| --- | --- | --- | --- |
| ceiling, full vectors | 0 / 0 / 10 | not decided | not decided |
| headline together | 0 / 0 / 10 | not decided | not decided |
| general_particular | 0 / 0 / 10 | not decided | not decided |
| attribution_frame | 0 / 0 / 10 | not decided | not decided |
| hedged_asserted | 0 / 10 / 0 | no gain | no gain |
| prescriptive_descriptive | 0 / 10 / 0 | no gain | no gain |

No row changes: no pair helps anywhere. Both detectors stay provisional, so under D-030 item 12
(`experiments.gates.g01.gate_reading`) G-01 can read at most "provisionally passed".
