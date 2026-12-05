# EP-34: does the citation family of the attribution frame mark attributed claims? (R313/A50)

**LLM-built.** Both readers are LLMs (D-019 trial models MiniMax-M3 and deepseek-v4-flash). Nothing here is an expert
judgment. Counts only; no sentence from the corpus appears here.

## What was asked

Stream audit 3, finding 5 (a Claude evaluator, 30 sentences) read 12 of 30 citation-only frame sentences as
attribution, against 22 to 28 of 30 for the other three families. This run gives a seeded, frozen read by two models
of 100 citation-only sentences, with blind controls, and decides by a rule frozen before any label.

## Run

Code `experiments/epistemic_family_read.py` (unwired by design; row EP-34, used by EP-33 and EP-06). All commands under
`nice -n 15`, 2 BLAS threads, foreground; output private under `output/epistemic-dims/citation-read-r313/`.

| Step | Time (UTC, 2026-12-05) | Result |
|---|---|---|
| smoke, one synthetic non-corpus sentence per model | 11:18 | both answer (2 calls) |
| `sample --units` (version-3 sentences, lexicon 6, seed 7306) | 11:21 to 11:23 | sample sha256 `b9a2b351e215d457db5dfc78db608959a845d022fc48f6395b48895ba74ea715` |
| `freeze --prior-calls 2` | 11:23 | freeze sha256 `3c2ff585f7e88b0a625b0e8ec1b8c984d1c12dda32ee52faa318f58cd4c92708` |
| `label` (once, not resumed) | 11:23 to 11:30 | 320 answered |
| `t1`, then `report` | 11:30 to 11:32 | below |

Calls: 324 of the 400 allowed (2 smoke, 322 in `label`: 320 answered, 2 transport errors retried and then answered).
0 failed items, 0 unparsed replies, 0 "unsure".

Population (kept sentences): citation family alone on the frame's marked group 556 (the audit's 556; no difference);
any citation hit in the group 668; the group 3,296; reporting verbs alone 1,561; no marker on any dimension and no wide
family word 19,610. Sample: 100, 30, 30; documents 28, 17, 20; at most 10, 3, 3 per document (the 10 % cap).

Question (version 1): "does the sentence attribute a claim to a source: yes / no / unsure", sentence shown with one
sentence before and after (same document), items shuffled together, the group never shown, temperature 0. The frozen
prompt also carries a one-line gloss for each of yes, no and unsure.

## Read

Agreed item: both models give the same yes or the same no. Rate: yes among agreed items.

| Group | Items | MiniMax-M3 yes / no | deepseek-v4-flash yes / no | Agreed | Agreed yes | Rate | Expected (frozen) |
|---|---|---|---|---|---|---|---|
| citations only | 100 | 76 / 24 | 71 / 29 | 85 | 66 | **0.776** | 0.40 |
| control: reporting verbs only | 30 | 20 / 10 | 16 / 14 | 26 | 16 | **0.615** | 0.75 |
| control: no marker | 30 | 7 / 23 | 7 / 23 | 28 | 6 | 0.214 | 0.10 |

Agreement between the two models, 160 items: raw 0.869 (0.816 to 0.910), kappa 0.724 (0.618 to 0.808); intervals over
1,000 document resamples. Expected (frozen): raw 0.80, kappa 0.60. Disagreements: 15 MiniMax yes / deepseek no, 6 the
reverse.

## Decision by the frozen rule

The controls must separate: reporting verbs at 0.70 or more and unmarked at 0.30 or less on agreed items. Unmarked
separates (0.214); reporting verbs do not (0.615 < 0.70). **Reading: "not decided, readers do not separate". Nothing is
recommended.** The citation rate (0.776 on 85 agreed items, above the 0.70 floor) is reported but does not decide
anything under the rule. Expected was "drop"; that expectation is not borne out, but neither is "keep".

## T1 beside the frozen run (not a new verdict)

Frame high marked group against the EP-27 frozen reference (17,134 sentences), ep21 frame direction, inside documents,
the draws and seed of `epistemic_rivals.RULE`; functions imported unchanged. These are figures beside the frozen ep32
run, not a new verdict: no lexicon change, no new pair, no new rule, no T2 re-run.

| Group | T1 raw AUC (interval) | Marked n |
|---|---|---|
| (a) as frozen in ep32 | 0.759 (0.738 to 0.773), reproduces ep32 | 3,296 |
| (b) citation-only sentences taken out | 0.767 (0.746 to 0.780) | 2,740 |
| (c) every citation-marked sentence taken out | 0.765 (0.743 to 0.779) | 2,628 |

The (a) figure was first computed in the premise check, before the freeze; it does not depend on any label.

## What the frame detector fires on (for the page)

On version 3 with lexicon 6, 556 of the frame's 3,296 marked sentences (17 %) are marked by citations alone. The two
LLM readers read about three in four of them as attributing a claim, but they read the reporting-verb control at only
0.615, so the frozen control condition is not met and the rule gives no reading of the citation family; the
reporting-verb family alone read below the 0.70 floor here (16 of 26).

## What this does not show

- It is not an expert judgment; both readers are LLMs. The reporting-verb control read 16 of 26 agreed items (the
  audit: 22 of 30); with this few items the two figures are not distinguishable, and this run cannot tell whether the
  control failed because the readers read differently or because sentences marked by reporting verbs alone are
  themselves attribution less often than 0.70. The 30-item control was too small to test a 0.70 bar against an
  expected 0.75. The frozen reading string "readers do not separate" is the rule's name for the unmet control
  condition, not a finding about the readers.
- It does not decide keep or drop; the rule withholds a recommendation. A second read would need a new freeze, which
  D-029's one-repair budget and this assignment exclude here.
- 30 items per control: the reporting-verb rate rests on 26 agreed items.
- The T1 figures (b) and (c) do not change any verdict; they say taking the family out moves the frame figure by under
  0.01.
- Context is one sentence each side; reference entries without context may read differently.
