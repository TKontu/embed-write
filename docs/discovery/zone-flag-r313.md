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
| social-science | 11 | 10 | 60 | 47 | 236 | 236 | 44 | 3, 2, 2, 2, 2 |

## Readings (deciding: AUC 97.5 % interval, bar 0.60, then 0.5)

| Kind | AUC | 97.5 % | 95 % | power | independent-zones rate | reading |
| --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.5745 | 0.5298 – 0.6191 | 0.5359 – 0.6133 | 0.99 | 0.080 | **the flag finds moved paragraphs weakly in engineering; the interval includes 0.60** (caveat: the independent-zones false-positive rate of the procedure is over 0.05) |
| social-science | 0.6850 | 0.6174 – 0.7862 | 0.6249 – 0.7691 | 1.00 | 0.045 | **the flag finds moved paragraphs in social-science** |

Power: 200 sets from the kind's first-order model, 300 resamples each, share of sets whose 97.5 % interval lies
wholly over 0.5; indicative only (fitted on the same sections, so overstated; against 0.5 only). The
independent-zones rate is the same procedure on 200 sets of independently drawn zones, nominally 0.0125:
engineering's 0.080 is over 0.05, so its reading carries the caveat. Wall time of `power`: 7.4 s for both kinds
(400 sets by 300 resamples per kind; engineering 3.3 s, social-science 2.5 s).

## Beside, deciding nothing

| Kind | visible-only AUC | invisible share | rank-only AUC | persistence-only AUC | permuted AUC |
| --- | --- | --- | --- | --- | --- |
| engineering | 0.7108 | 0.4100 | 0.5876 | 0.5280 | 0.5009 |
| social-science | 0.7385 | 0.1864 | 0.6849 | 0.5557 | 0.4884 |

Shares flagged at the native-score quantiles (flagged if strictly over the threshold; realised native share shown):

| Kind | q 0.95: natives / plants | q 0.90: natives / plants | q 0.80: natives / plants |
| --- | --- | --- | --- |
| engineering | 0.0460 / 0.1034 | 0.0958 / 0.1648 | 0.1954 / 0.2912 |
| social-science | 0.0508 / 0.2288 | 0.1017 / 0.2712 | 0.1992 / 0.4788 |

To carry with the readings: in engineering 41 % of plants are invisible to any zone flag (the moved paragraph
lands among zones equal to its own), which holds its AUC down; on visible plants it is 0.71. The
persistence-only figures (0.53, 0.56) are well under the main ones, so most of each main figure is not from
broken runs alone; the permuted figures sit near 0.5 as expected.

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

Points the row leaves silent are fixed in the module's docstring before any figure (section text order by first
membership sentence; beside figures are points; raw zone shares for the independent sets).

## Provenance

Private output `output/moves/zp05-r313/`: `power.json` sha256 fee3081c2cebf25da18c8d1b513ae1755eccf58ac94bc5972a8da74077212412;
`results.json` sha256 **33f382bcac5176ee1f2721ffec236c4eae1d7b11c17bf5f8fc3eb59c714a7a6e**. Red 92ce866, green
02bd6fe. Every figure above equals `results.json`. A strong-model audit recomputes the readings before they are
reported (D-023).
