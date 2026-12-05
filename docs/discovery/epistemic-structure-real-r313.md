# Structure check on the real scores, part 2c (R313/A47, EP-14 part 2c, EP-25)

**LLM-built.** An LLM executor (Claude) rebuilt the mask, recalibrated, wrote the expected readings, froze, ran the
rule once on the real scores and wrote this record. No human labels; nobody has checked the result yet. No G-01
threshold is proposed and no verdict on G-01 is given.

Basis of every figure unless said otherwise: the 40,830 deduplicated version-2 body sentences of the 65 documents
(document space: scores centred on documents), their stored BAAI/bge-m3 vectors, the four ep17 headline directions of
part 2a (general vs particular, attribution frame, prescriptive vs descriptive, hedged vs asserted), the structure2
rule of part 2a unchanged (`RULE`, parameters, master seed 7250). Private outputs:
`output/epistemic-structure/r313-part2c/`.

## Why part 2c

Part 2b (A46) returned blocked before any figure: `freeze` refused the part-2a calibration
(`r313-part2a/document-run3/`) because (1) it was made without a mask (`properties.json` inputs.mask null) while the
run needs the lexicon-6 marker mask, and (2) it was made under `experiments/epistemic_stats.py` as of 3e09e4f (hash
88711c8e...), which EP-21 (343ddc2) has since changed (bdfaba64...). The planner ruled this a repair of inputs, not a
new structure iteration (D-029): the same rule recalibrated under current code with the mask as an input, then one
freeze and one run. No code was changed: `properties` takes `--mask` and hashes it.

## Commands and times

Host shared with other lanes; every command under `nice -n 15`, `OMP/OPENBLAS/MKL_NUM_THREADS=2`, `--workers 2`.
Bank and power ran in the foreground in chunks of at most 570 s (`timeout`), each resumed by the same command
(the commands are resumable; incomplete trailing lines would have been dropped before resuming).

```
P="python -m experiments.epistemic_structure2"; O=output; D=$O/epistemic-structure/r313-part2c
A="--units $O/epistemic-corpus-v2/units/units-sentence.jsonl --vectors $O/epistemic-dims/v2-vectors/vectors-sentence.npy --directions $O/epistemic-structure/r313-part2a/directions.npy"
# mask: per unit and dimension (DIMS order), any high-pole match of epistemic_markers.matches(text, 6) -> $D/masks.npy
$P properties $A --mask $D/masks.npy --out $D           # 26 s
$P bank  --out $D --workers 2                            # 802 s (2 chunks)
$P power --out $D --workers 2                            # 5,990 s wall (11 chunks), 16,200 planted data sets
# expected readings written to $D/expected.md (sha256 8be43463...) before freeze
$P freeze $A --mask $D/masks.npy --out $D                # once
$P run    $A --mask $D/masks.npy --out $D                # once, 12.6 s, no stop
```

Not rerun: `tune` (tuning is part 2a's, not repeated) and `refit` (part 2a's coarse check, not in the packet list).

**Scale.** Vectors memory-mapped and read in blocks; peak vectors held 8,192 (properties and run). After projection
40,830 x 5 numbers are held.

## Mask

Lexicon 6 high-pole hits on the 40,859 version-2 sentence units: general 1,460, frame 3,305, obligation 912, hedged
1,704; after deduplication (40,830 units) 1,456, 3,305, 912, 1,703. The rebuilt mask is byte-identical to A46's
(sha256 76baae5e...). Basis: lexicon matching (LLM-built lexicon, version 6), not expert labels.

## Premises

- Units c092da57..., vectors 58337dd6..., directions 69ae8028...: equal to part-2a `properties.json` inputs. Met.
- Lexicon 6 gives hits for general and frame: 1,456 and 3,305. Met.
- Calibration runs under current code: code hashes in `calibration.json`, `power.json` and `freeze.json` are the
  current files (epistemic_stats.py bdfaba64...). Met.

## Hashes

| File | sha256 |
| --- | --- |
| properties.json (inputs.mask = 76baae5e...) | 26453805a0f7b41355f567c2cce13ad3b55a567d98e1f87f7a5432c8155d4706 |
| bank.jsonl | e348f77f94833a0b1593c2a7b762ee91c275e94fcf0ae29959b2b50b7e96fdca |
| calibration.json | 68f5ed81b29d1a5f3462a7336e7b88e5dd94f60c23669d94a1cdbcc2b58014ca |
| power.json | 846135ded7e3084c447041d943e46cd651155f98ad5ab942e4d702d0e7e8f9dd |
| expected.md | 8be434636d50a33d8e62275f57e49e193ad5b2570c751a6758b5fcaf45b75b8d |
| freeze.json | 07895d0c2b9d2a96af208ce63ed994382fa6ad69d43f4bcc4258786b2b2214e8 |
| metrics.json (carries the freeze hash) | 3bb9fbcc3ddb2a905645aca4efebef99538e493a22cdef3b1da3a0b1c8d77c2a |

Code at freeze: epistemic_structure2.py d7284309..., epistemic_structure.py 0045b821..., epistemic_stats.py
bdfaba64..., epistemic_corpus.py 033c336a....

## Part 2a against part 2c (surrogates only)

All on matched surrogates of the real scores (LLM-built surrogate model, part 2a), not on the corpus.

| Figure | Part 2a (run3) | Part 2c |
| --- | ---: | ---: |
| Surrogate fit, largest error: correlation / autocorrelation / quantiles (SD) | 0.009 / 0.013 / 0.033 | 0.005 / 0.010 / 0.020 |
| alpha (2,000 bank draws) | 0.0045 | 0.0045 |
| Bank draws with any figure firing | 0.0455 | 0.0485 |
| Whole rule on 1,000 fresh surrogates | 0.051 | 0.038 |
| valley on fresh surrogates | 0.009 | 0.001 |
| Anchor with null mask, random / clumped | 0.040 / 0.040 | 0.036 / 0.038 |
| "valley and shape" on the five clouds, largest | 0.02 | 0.03 |
| Power cells (810, 20 seeds each): mean change of seen / groups / apart | | -0.002 / -0.001 / 0.000 |
| Cells changing by 0.3 or more: seen / groups / apart | | 2 / 0 / 0 |
| Smallest-region entries (270) that moved | | 23, each by one grid step, both ways |
| Drops below an earlier maximum: seen / groups (all; by 0.1 or more) | 41 (8) / 61 (6) | 45 (12) / 74 (8) |
| Flagged falls | four, clumped, 0.5, 3 SD | the same |

The surrogate fit differs a little because part 2a's `properties.json` was a copy of a fit under master seed 3132;
part 2c fits it under 7250 (family 9), as the current code does. **Not materially different**: the known-marker
statements of part 2a hold unchanged — on one dimension, random and clumped layouts up to 1.8 SD read "groups" in at
most 5 of 20 seeds (hedged, halves, 1.8 SD); 30 % with its own narrower spread at 1.8 SD reads "groups" in 20 of 20 on
general and prescriptive (halves: 12 and 2 of 20, part 2a 10 and 2); the anchor finds one-dimension shifts apart from
0.4 SD (0.7 to 1 SD for 1 % clumped). Nothing was tuned.

## Expected and read

Expected readings were written before freeze and run, with the published part-2a figures and the part-2c bank known,
no real detector figure seen (`expected.md`). Headline dimensions fixed by the planner before any figure:
general_particular and attribution_frame; obligation (prescriptive_descriptive) and hedged are further rows.

Real scores, 20 seeds (each its own subsample, halves, rotations); the rule decides on the median p of each figure
against the 2,000 bank draws (smallest possible p 1/2001 = 0.0005), alpha 0.0045. All 20 seeds gave the same reading
and the same five fired figures. Rows read: 40,830 units x 4 scores (plus log length), 4 mask rows.

| Dimension | Expected | Read (scope) | median p dip | median p shape | Anchor row (own mask): reading; shift in SD, p | Match |
| --- | --- | --- | ---: | ---: | --- | --- |
| general_particular (headline) | one figure only, or figures disagree | seen by one figure only (shape) | 0.739 | 0.0005 | apart, shape beyond one cloud; 0.73, 0.001 | yes |
| attribution_frame (headline) | figures disagree, or one figure only | seen by one figure only (shape) | 0.601 | 0.0005 | apart, shape beyond one cloud; 0.81, 0.001 | yes |
| prescriptive_descriptive (obligation, further) | nothing seen, or one figure only | seen by one figure only (shape) | 0.788 | 0.0005 | apart; 0.96, 0.001 | yes |
| hedged_asserted (further) | one figure only, or figures disagree; anchor "apart" | seen by one figure only (shape) | 0.513 | 0.0005 | apart, shape beyond one cloud; 0.89, 0.001 | reading yes; anchor adds "shape beyond one cloud" |
| joint | — | seen by one figure only (scan) | valley 0.455, valley_scan 0.373 | scan 0.0005 | — | — |
| whole | figures disagree; not groups | **figures disagree** (shape:0-3 and scan) | | | | yes |

Anchor rows in full (four masks, each against all four dimensions; difference of means marked minus unmarked in SD,
p from 999 rotations inside documents; anchor shape/valley p against the bank's random-axis figures):

| Mask | Differences (general, frame, prescriptive, hedged) | Apart | p shape | p valley | Reading |
| --- | --- | --- | ---: | ---: | --- |
| general | 0.73, 0.03, 0.40, 0.28 | general, prescriptive, hedged | 0.0005 | 0.164 | apart, shape beyond one cloud |
| frame | 0.12, 0.81, 0.01, 0.32 | general, frame, hedged | 0.0030 | 0.795 | apart, shape beyond one cloud |
| obligation | 0.60, 0.58, 0.96, 0.62 | all four | 0.615 | 0.651 | apart |
| hedged | 0.12, 0.28, -0.54, 0.89 | all four | 0.0005 | 0.271 | apart, shape beyond one cloud |

**How to read this.** Every shape figure fires and no valley figure comes near alpha (median p 0.37 to 0.79). By part
2a's clouds table, shape figures fire on any departure from one Gaussian-copula cloud (a skewed factor, heavier tails,
spread that differs by document), so "figures disagree" and "seen by one figure only" do not show groups. No valley
was seen on any dimension, jointly, or along any marker axis (anchor valley p 0.16 to 0.80). Each lexicon-6 mask marks
units shifted 0.73 to 0.96 SD on its own dimension; "apart" shows a shift, which a graded tendency in one cloud gives
too (part 2a, tested). Inside the rule's power (below) this agrees with no separated groups of the sizes the rule can
see; it does not exclude smaller ones.

**Real false-alarm check (audit point 1).** `run` does not compute a false-alarm rate on the unplanted real scores;
it reports only the agreement of its 20 seeds (20 of 20 the same). Not done here; it stays open.

## Deviations

- `properties.json` fitted under seed 7250 instead of copied from the 3132 fit (above); the rule, parameters, grid,
  space, directions and units are part 2a's.
- `--workers 2` instead of 3, so per-cell process assignment differs; each draw's seed depends only on its key.
- Bank and power were run in `timeout` chunks and resumed; trailing incomplete lines were dropped before each resume (count not kept); the power table holds all 16,200 data sets.
- `freeze.json` does not hold the expected readings (the code has no such field; no code change was in scope); its
  hash and the order (written before freeze) are recorded here.
- `tune` and `refit` not rerun.

## What this does not show

- Anything beyond one embedding model (BAAI/bge-m3), the version-2 frame and the document space (`length` and
  `section` spaces were not calibrated or run).
- Groups below the rule's power: on one dimension, halves under 2.5 SD and random groups of 2 % to 30 % under 3 to
  6 SD are not read as "groups"; 1 % random and most clumped groups are never read so up to 6 SD; the known marker
  range (0.4 to 1.8 SD) lies below it except large groups with their own narrower spread.
- Whether the shape departures are groups, a skewed or heavy-tailed cloud, or spread that differs by document: the
  rule cannot tell these apart.
- That the markers mark groups: "apart" is a shift of the marked units, not a cluster; the lexicon is LLM-built.
- A false-alarm rate on the real unplanted scores, an independent check (the strong-model audit is the planner's), or
  any G-01 threshold.
