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
