# EP-27: one distinctness rule on the stored vectors (run ep27)

**LLM-built.** Code, rule, run and this record were written by an LLM lane (R313/A35, Claude); no expert judged anything
here. Private outputs: `output/epistemic-dims/ep27/` (`freeze.json`, `run.json`). Answers audit 6 work list 3
(`docs/discovery/epistemic-dims-audit-log.md`). No G-01 threshold is set or read here.

## Commands

```sh
O=/work/embed-write/output; E=$O/epistemic-dims
P="--out $E/ep27 --units $O/epistemic-corpus-v2/units --vectors $E/v2-vectors --ep17 $E/ep17"
/work/embed-write/.venv/bin/python -m experiments.epistemic_distinct freeze $P
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 /work/embed-write/.venv/bin/python -m experiments.epistemic_distinct run $P
```

`freeze` refuses when the sentence vectors or the ep17 pair vectors differ from the ep17 freeze, and when a freeze is
already there; `run` refuses without the freeze and when the rule (`RULE`), the code or the inputs differ from it.
No new pairs, nothing embedded.

## The rule (written and frozen before any figure on the real vectors)

The full wording is `RULE['text']` in `experiments/epistemic_distinct.py`, hashed into the freeze. In short, for each
of the four judged dimensions D (frame, general, obligation, hedged):

- **Scores:** the direction of D from the stored ep17 pair vectors, headline writers, pairs of 15 to 30 words in both
  poles (set ep21); lexicon 6 markers.
- **One reference for all groups compared:** kept sentences free of the markers and wide families of all four judged
  dimensions, without negation; general's wide family (past auxiliaries) is a named rival, so it is left out too.
- **Groups:** the high and low marked group of each judged dimension, plus two named rival groups: past auxiliary and
  negation. A rival group of D drops every sentence marked on D.
- **Length:** a stratum: pairs count only inside one document and one length class (word counts within a factor 1.1).
- **Distance:** AUC of a group against the reference, minus 0.5. Own: the larger of D's own groups on D's direction,
  signed. Column margin: own minus the largest absolute distance of a rival group on D's direction. Row margin: own
  minus the largest absolute distance of D's own groups (without sentences marked on the other dimension) on another
  judged direction.
- **Bounds:** a group counts with at least 300 sentences; intervals are the 2.5 and 97.5 percentiles over 1000 document
  resamples (seed 313).
- **Answer:** distinct when both lower bounds are above 0; not distinct when either upper bound is below 0; undecided
  otherwise; too few without an own group or a rival of 300.

## Variant list (frozen with the rule)

| Variant | What changes |
|---|---|
| frozen | the rule |
| document_only | no length class; pairs inside one document |
| length_removed | scores after least squares on log word count and one constant per document; pairs inside one document |
| least_200, least_500 | least group 200 or 500 instead of 300 |
| as_strata | past auxiliary and negation as strata (document × length class × past × negation) instead of rival groups; the reference keeps them |
| all_writers | directions from every writer's pairs (15 to 30 words); the rest as the rule |

The synthetic tests (`tests/test_epistemic_distinct.py`) show the rule giving both answers, "distinct" and "not
distinct", and keeping each under every variant but all_writers, which changes the directions and has no synthetic
counterpart.

## Order of work

Code, tests and the rule section above: commit bdabc20. Freeze `ep27/freeze.json` 2026-12-05 04:06:25 UTC, then the
run, `run.json` at 04:07:21 UTC (51 s, peak 290 MB resident, at most 8192 vectors held, 3 threads). No figure on the real
vectors existed before the freeze. Premises at the base 13c4f98: `epistemic_dims.check_freeze` passes on ep21; the
version-2 sentence and window vectors, the ep17 pair vectors (and the r313 and ep15 ones it names), the headline pairs
and the raw pairs match the hashes in the ep17 freeze. These were checked directly; ep17's own `check_freeze` was not
run because its code is at 996dacd.

## Figures

Basis: 40,830 kept version-2 sentences from 65 documents; scores on the stored ep17 directions (set ep21, headline
writers); lexicon 6 markers; LLM-built markers, pairs and run. Metric: the margins of the rule above, with 95 %
intervals from 1000 document resamples. The reference has 17,232 sentences (27,473 in as_strata). Group sizes:
frame high 3,305; general high 1,442, low 3,624; obligation high 912; hedged high 1,703 (no low groups for frame,
obligation and hedged); past auxiliary 11,350; negation 7,475. A rival group of D is smaller by the sentences marked on
D; the smallest counted is 811.

| Dimension | frozen | document_only | length_removed | least_200 | least_500 | as_strata | all_writers |
|---|---|---|---|---|---|---|---|
| Frame | distinct | distinct | distinct | distinct | distinct | distinct | distinct |
| General | distinct | distinct | distinct | distinct | distinct | distinct | undecided |
| Obligation | not distinct | not distinct | not distinct | not distinct | not distinct | undecided | not distinct |
| Hedged | not distinct | undecided | not distinct | not distinct | not distinct | undecided | not distinct |

Margins, column then row, value (interval); the largest rival is named where it matters:

| Variant | Frame col | Frame row | General col | General row | Obligation col | Obligation row | Hedged col | Hedged row |
|---|---|---|---|---|---|---|---|---|
| frozen | 0.065 (0.039 to 0.095) | 0.085 (0.060 to 0.109) | 0.091 (0.038 to 0.132) | 0.072 (0.023 to 0.104) | -0.137 (-0.198 to -0.102) | -0.039 (-0.078 to -0.011) | 0.027 (-0.012 to 0.083) | -0.058 (-0.093 to -0.017) |
| document_only | 0.060 (0.038 to 0.090) | 0.100 (0.073 to 0.118) | 0.075 (0.017 to 0.095) | 0.079 (0.021 to 0.111) | -0.102 (-0.146 to -0.068) | -0.067 (-0.094 to -0.042) | 0.036 (0.009 to 0.084) | 0.014 (-0.005 to 0.062) |
| length_removed | 0.045 (0.017 to 0.087) | 0.063 (0.041 to 0.089) | 0.107 (0.047 to 0.136) | 0.069 (0.012 to 0.110) | -0.133 (-0.180 to -0.103) | -0.023 (-0.063 to 0.012) | 0.020 (-0.026 to 0.089) | -0.078 (-0.131 to -0.019) |
| least_200 / least_500 | as frozen | as frozen | as frozen | as frozen | as frozen | as frozen | as frozen | as frozen |
| as_strata | 0.060 (0.030 to 0.095) | 0.162 (0.127 to 0.181) | 0.080 (0.027 to 0.107) | 0.081 (0.032 to 0.115) | -0.015 (-0.068 to 0.018) | -0.001 (-0.034 to 0.025) | 0.024 (-0.018 to 0.096) | 0.010 (-0.021 to 0.057) |
| all_writers | 0.057 (0.032 to 0.088) | 0.059 (0.031 to 0.089) | 0.098 (0.043 to 0.124) | 0.064 (-0.002 to 0.091) | -0.140 (-0.198 to -0.107) | 0.003 (-0.034 to 0.026) | 0.031 (0.007 to 0.054) | -0.063 (-0.096 to -0.015) |

Largest rivals under the frozen rule: frame's and general's column, the obligation high group; obligation's column,
**negation** (own distance 0.183, negation's larger by 0.137); hedged's column, the obligation high group, and its row,
hedged's own group on the obligation direction. Own distances: frame 0.246, general 0.214, obligation 0.183, hedged 0.249.

Read under this rule: frame keeps "distinct" in all seven variants. General keeps it in six; with every writer its row
lower bound is -0.002, "undecided". Obligation is "not distinct" in six: on its own direction negation stands further
from the reference than the obligation-marked sentences do. With past auxiliary and negation as strata it is
"undecided", not "distinct". Hedged is "not distinct" in five: its own group sits further out on the obligation
direction than on its own. Without the length stratum, and as strata, it is "undecided". No variant turns a "not
distinct" into "distinct" or the other way round. The changes are all between a decided answer and "undecided".

## What this does not show

- It sets no G-01 threshold and decides nothing for EP-06. It is one rule on one embedding model, one marker lexicon
  and one set of LLM-written pairs. No second model, no outside anchor, no reading by an expert or by an LLM evaluator.
- "Distinct" means separate from the named rivals under this reference. It does not mean the direction measures what
  its name says: audit 6 material 2 (obligation and hedged follow tense, negation and sentence build) is consistent with
  these figures and not tested further here.
- least_200 and least_500 change nothing: no counted group lies between 200 and 500 (smallest 811, the rest 0). So these
  two variants do not test the bound on this data.
- Only past auxiliary and negation are named rivals. Contrast connectives, "if/whether", sentence build and dates are
  not rivals here (audit 6 names them), and length is only a stratum.
- The rival exclusion uses lexicon 6 markers. Sentences with an unlisted marker of D stay in the rival groups and the
  reference.
- Sentence units only; windows and the frame detector's own checks are not part of this run.
