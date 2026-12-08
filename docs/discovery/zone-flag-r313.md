# ZP-05: the out-of-order flag on machine-moved paragraphs (R313/A156)

Row ZP-05 of `docs/todo-09-corpus.md` (D-056, frozen under D-034). Module `experiments/zone_flag.py`
(commands `power`, then `read`, each run once; caller its own command line, unwired by design). No provider
call, no reader, no new label. Counts and figures only.

**LLM-built labels, agreed by two readers; no expert judgment.** Machine-moved paragraphs, not real
misplacements; one draw.

## Inputs

ZP-03's sections rebuilt by `experiments.zone_role.build_sections` from the hash-checked inputs: 1,622 agreed
labels, 330 sections of 2 or more agreed paragraphs, engineering 395 and social-science 262 paragraphs (the run
stops on other counts); ZP-03's `count.json` (bd07f751…) and `part_o_sequences.json` (f00d794d…) pinned.

| Kind | documents | documents with natives | sections (2+) | sections (3+) | natives | plants | invisible plants | fold sizes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 9 | 8 | 127 | 60 | 261 | 261 | 107 | 2, 2, 2, 2, 1 |
| social-science | 11 | 10 | 60 | 47 | 236 | 236 | 55 | 3, 2, 2, 2, 2 |

## Readings (deciding: AUC 97.5 % interval, bar 0.60, then 0.5)

| Kind | AUC | 97.5 % | 95 % | power | independent-zones rate | reading |
| --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.5700 | 0.5303 – 0.6032 | 0.5367 – 0.5999 | 0.975 | 0.050 | **the flag finds moved paragraphs weakly in engineering; the interval includes 0.60** |
| social-science | 0.6762 | 0.6069 – 0.7437 | 0.6136 – 0.7349 | 0.995 | 0.040 | **the flag finds moved paragraphs in social-science** |

Power: 200 sets from the kind's first-order model, 300 resamples each, share of sets whose 97.5 % interval lies
wholly over 0.5; indicative only (fitted on the same sections, so overstated; against 0.5 only). The
independent-zones rate is the same procedure on 200 sets of independently drawn zones, nominally 0.0125:
neither kind's rate is over 0.05 (engineering 0.050, social-science 0.040), so no reading carries the caveat.
Wall time of `power`: 7.1 s, the command's total for both kinds (400 sets by 300 resamples per kind; engineering
3.2 s, social-science 2.4 s).

## Beside, deciding nothing

| Kind | visible-only AUC | invisible share | rank-only AUC | persistence-only AUC | permuted AUC |
| --- | --- | --- | --- | --- | --- |
| engineering | 0.7051 | 0.4100 | 0.5819 | 0.5193 | 0.4866 |
| social-science | 0.7483 | 0.2331 | 0.6610 | 0.5441 | 0.4656 |

Shares flagged at the native-score quantiles (flagged if strictly over the threshold; realised native share shown):

| Kind | q 0.95: natives / plants | q 0.90: natives / plants | q 0.80: natives / plants |
| --- | --- | --- | --- |
| engineering | 0.0460 / 0.0881 | 0.0958 / 0.1303 | 0.1954 / 0.2835 |
| social-science | 0.0508 / 0.2203 | 0.1017 / 0.2458 | 0.1992 / 0.4619 |

To carry with the readings: in engineering 41 % of plants are invisible to any zone flag (the moved paragraph
lands among zones equal to its own), which holds its AUC down; on visible plants it is 0.71. Persistence-only
AUC beside the main AUC: engineering 0.5193 against 0.5700, social-science 0.5441 against 0.6762; in each kind
the persistence-only figure is lower. The permuted figures (0.49, 0.47) sit near 0.5. The permuted figure
permutes the agreed paragraphs of the sections of 2 or more only.

## Limits (the row's)

- a first-order model also scores a broken run of one zone, so the main figure is order and persistence
  together; read the persistence-only figure with it;
- a ceiling: the zones are the agreed labels of two LLM readers, which no single reader of new text will match;
- the two kinds were chosen for having shown order on these same documents, so the figure is optimistic even
  held out by document;
- machine-moved paragraphs are not real misplacements; a move stays inside its section;
- only agreed paragraphs, so sequences are broken;
- a moved paragraph also changes its old neighbours' steps, which the natives do not show;
- few documents (9 and 11), percentile intervals narrower than nominal;
- LLM-built labels, no expert judgment, one draw.

Points the row leaves silent are fixed in the module's docstring before any figure (section text order by the
section's index in its document, checked against its smallest paragraph number, the run stopping if they
disagree; beside figures are points; raw zone shares for the independent sets; the permuted figure over the
sections of 2 or more).

## Superseded first run

The first run (at d2857c0) is void: it put a document's sections in order by their smallest sentence-id string,
which is hash-like and not text order, so the plant and power draws did not follow the row's "a document's
sections in text order". The order was the cause; no criterion changed. Its files stay untouched in
`output/moves/zp05-r313/`: `power.json` sha256 fee3081c2cebf25da18c8d1b513ae1755eccf58ac94bc5972a8da74077212412,
`results.json` sha256 33f382bcac5176ee1f2721ffec236c4eae1d7b11c17bf5f8fc3eb59c714a7a6e. Its readings
(superseded): engineering "weakly; the interval includes 0.60" with the caveat; social-science "finds".

## Provenance

Private output `output/moves/zp05-r313/corrected/`: `power.json` sha256
f31b587aae52303ed803acdb5e6ba62be8f575db0e09e592abd4681a0a5ba86f; `results.json` sha256
**720ee4981dd094d98ac1b33b6c04638883de39f1f09537f3893f90ff0a26bc89**. Red 92ce866, green 02bd6fe; repair
(D-057) red b2e98b4, green b0a1330. Every figure above equals the corrected `results.json`. A
strong-model audit recomputes the readings before they are reported (D-023).
