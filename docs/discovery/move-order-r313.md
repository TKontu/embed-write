# SQ-03: do sentence moves follow an order inside a section (R313/A231)

**Reading: "no order of sentence moves shown"** (reading 3 of the frozen rule; D-023 audit by an LLM auditor on the strong model: passes with notes, folded in here and at the end), on labels of language models, one section from each of 40 documents, no expert or operator judgment.

Gain (a) is shown for neither deciding reader, and its power is 0.95 for both. No interval lies wholly below 0. What the rule attaches to this reading: no further order test on this corpus, and D-039's step 2 stays at description. This rests less on the frozen power figure than on the auditor's post hoc simulation: an order of about 0.085 bits per transition or more would have been shown for a reader in 80 % of cases. It holds for which move stands next to which on these labels (κ 0.65); a weaker order, or one that better labels would show, is not ruled out.

"Not shown" is not "absent". Two things weaken it:

- **The power figure is generous.** It simulates from the fitted table, which carries the sampling noise of its counts as if it were order. On ten invented data sets of about this size with no order at all, the same procedure (40 simulated sets each) gave a power of 0.68 to 1.00 for (a) and 0.45 to 0.90 for (b). This was found and written into the module before the run; the frozen rule was not changed. The row itself calls the figure indicative only. The fitted table carries about 0.12 bits per transition (auditor's figure), six times the measured gain, so 0.95 is the power to find an order of that size. In the auditor's simulation about three in four data sets of this size with no order pass the 0.8 bar, so the bar did not separate reading (3) from (4).
- **The intervals of (a) reach just above the 0.05 floor** (0.055 for L, 0.057 for D), and they are narrower than their nominal 95 %, since the documents are resampled without a refit: with no order they held 0 in about 80 % of the auditor's data sets. An order up to about 0.08 bits per transition is not excluded.

## Basis

Row SQ-03 of `docs/todo-09-corpus.md`, frozen before the run. The labels are MV-20's stored ones (`docs/discovery/moves-targets-r313.md`): L is the local reader `c0.qwen4-35b-a3b-iq4`, D is `deepseek-v4-flash`, M is MiniMax-M3 with thinking off. L and D decide; M stands beside. No request went to any model. The run rebuilt 926 sentences in 40 sections of 40 documents and MV-20's unanswered shares exactly (1 sentence for L, none for D and M).

| Reader | Labelled sentences | Runs | Transitions | Sections under 4 runs | Longer sections whose shuffles never moved |
| --- | ---: | ---: | ---: | ---: | ---: |
| L | 925 | 600 | 560 | 3 | 1 |
| D | 926 | 586 | 546 | 3 | 2 |
| M | 926 | 593 | 553 | 1 | 2 |

Sections in the last two columns add 0 to both gains and their transitions to the count. The row says so for those under 4 runs. For the longer ones it follows because no proposed swap was allowed or changed anything.

## Gains and power

Gains are in bits per transition between runs, for held-out sections, against 200 shuffles of the same section. Intervals come from 2,000 resamples of the 40 documents. "T on shuffles" is the order model's bits per transition on the shuffles. A gain is shown at 0.05 or more with the interval's lower end above 0.

| Reader | Transitions | (a) adjacency | 95% interval | (b) direction | 95% interval | T on shuffles | Power (a) | Power (b) | Power both |
| --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| L | 560 | 0.017 | [-0.022, 0.055] | 0.021 | [-0.003, 0.042] | 2.744 | 0.950 | 0.775 | 0.775 |
| D | 546 | 0.022 | [-0.014, 0.057] | 0.008 | [-0.021, 0.033] | 2.694 | 0.950 | 0.580 | 0.580 |
| M | 553 | 0.010 | [-0.022, 0.041] | 0.008 | [-0.012, 0.027] | 2.673 | not computed | not computed | not computed |

Nothing is shown for any reader, though every gain is small and positive. Power for (b) is under 0.8 for both deciding readers, so the run supports no statement on direction by itself.

## Beside, deciding nothing

**A model fitted on one reader, scored on another**

| | Transitions | (a) bits | 95% interval | (b) bits | 95% interval |
| --- | ---: | ---: | --- | ---: | --- |
| L on D | 546 | 0.034 | [0.002, 0.068] | 0.027 | [0.002, 0.051] |
| L on M | 553 | 0.026 | [-0.015, 0.068] | 0.024 | [-0.007, 0.054] |
| D on L | 560 | 0.029 | [-0.011, 0.067] | 0.029 | [0.008, 0.050] |
| D on M | 553 | 0.026 | [-0.009, 0.061] | 0.016 | [-0.007, 0.037] |
| M on L | 560 | 0.026 | [-0.018, 0.067] | 0.046 | [0.022, 0.073] |
| M on D | 546 | 0.040 | [0.010, 0.071] | 0.027 | [0.002, 0.048] |

Four of the six pairs have an interval above 0 for at least one gain, and every gain is under the 0.05 floor, so none is shown.

**Runs of `other` taken out before runs are formed**

| | Transitions | (a) bits | 95% interval | (b) bits | 95% interval |
| --- | ---: | ---: | --- | ---: | --- |
| L | 558 | 0.013 | [-0.024, 0.051] | 0.020 | [-0.003, 0.042] |
| D | 544 | 0.027 | [-0.010, 0.063] | 0.013 | [-0.018, 0.037] |
| M | 543 | 0.018 | [-0.011, 0.047] | 0.014 | [-0.005, 0.035] |

**Gain (a) by place in the reader's own prompts**

| Reader | Place | Transitions | (a) bits | 95% interval |
| --- | --- | ---: | ---: | --- |
| L | into a chunk | 106 | 0.016 | [-0.111, 0.140] |
| L | rest | 454 | 0.017 | [-0.038, 0.073] |
| D | into a chunk | 50 | 0.253 | [0.041, 0.451] |
| D | rest | 496 | -0.001 | [-0.046, 0.043] |
| M | into a chunk | 97 | -0.010 | [-0.215, 0.189] |
| M | rest | 456 | 0.014 | [-0.036, 0.070] |

D's transitions into a chunk stand out, on 50 transitions and as one of six such figures. Off those 50 transitions D's gain is -0.001, so D's 0.022 comes wholly from the seams between its own prompts. That points at the reader, not the text, if it is anything. It is not a reading.

**Counts of run to next run** (row: from; column: to)

**L** (39 cells have a shuffle mean of at least 5)

| from \ to | apparatus | orient | describe | explain | report | support | qualify | conclude | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | - | 1 | 4 | 0 | 3 | 1 | 1 | 4 | 0 |
| orient | 1 | - | 34 | 6 | 11 | 8 | 3 | 12 | 0 |
| describe | 3 | 13 | - | 12 | 24 | 13 | 15 | 25 | 2 |
| explain | 1 | 7 | 10 | - | 11 | 9 | 3 | 17 | 0 |
| report | 2 | 8 | 14 | 11 | - | 10 | 8 | 28 | 0 |
| support | 2 | 7 | 9 | 7 | 9 | - | 8 | 20 | 0 |
| qualify | 2 | 6 | 8 | 3 | 10 | 10 | - | 12 | 0 |
| conclude | 4 | 20 | 23 | 20 | 12 | 16 | 15 | - | 0 |
| other | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | - |

**D** (36 cells have a shuffle mean of at least 5)

| from \ to | apparatus | orient | describe | explain | report | support | qualify | conclude | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | - | 2 | 4 | 0 | 4 | 1 | 0 | 3 | 0 |
| orient | 2 | - | 26 | 7 | 6 | 3 | 1 | 10 | 0 |
| describe | 3 | 15 | - | 29 | 43 | 13 | 20 | 20 | 0 |
| explain | 1 | 8 | 24 | - | 16 | 5 | 5 | 15 | 0 |
| report | 3 | 10 | 32 | 11 | - | 8 | 9 | 23 | 0 |
| support | 2 | 3 | 8 | 6 | 9 | - | 6 | 4 | 0 |
| qualify | 2 | 5 | 13 | 5 | 7 | 5 | - | 9 | 1 |
| conclude | 4 | 11 | 21 | 18 | 9 | 6 | 7 | - | 1 |
| other | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | - |

**M** (32 cells have a shuffle mean of at least 5)

| from \ to | apparatus | orient | describe | explain | report | support | qualify | conclude | other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | - | 2 | 3 | 0 | 6 | 0 | 0 | 2 | 0 |
| orient | 3 | - | 19 | 7 | 12 | 3 | 0 | 7 | 0 |
| describe | 2 | 8 | - | 29 | 44 | 11 | 10 | 12 | 2 |
| explain | 0 | 11 | 20 | - | 24 | 7 | 7 | 19 | 1 |
| report | 5 | 11 | 45 | 24 | - | 10 | 7 | 28 | 4 |
| support | 2 | 2 | 5 | 6 | 11 | - | 2 | 5 | 0 |
| qualify | 1 | 4 | 5 | 8 | 8 | 1 | - | 5 | 1 |
| conclude | 3 | 9 | 13 | 16 | 19 | 5 | 8 | - | 0 |
| other | 0 | 1 | 1 | 1 | 3 | 0 | 1 | 2 | - |

Among the cells with a shuffle mean of at least 5, one is marked by the row's rule (at least twice or at most half that mean): describe to apparatus for D, 3 against 6.08. None is marked for L or M.

## Limits

- LLM labels, with no expert or operator judgment.
- κ is 0.65 between the deciding readers, so noise can hide an order.
- An order could also have come from the reader, since each reader saw the sentences in order.
- Frame sentences only: neighbours in a sequence can have unlabelled text between them.
- One section per document, with kinds of document pooled.
- Openings and endings are held fixed and not read. A section is never joined to the next.
- The power figure and the width of the intervals, as said at the top.

## Choices the row left open

All were fixed in the docstring of `experiments/move_order.py` before the run. In short: one power generator per reader serves simulation, shuffles and one document draw for both gains; a transition is into a chunk when its two facing sentences lie in different chunks, and it is compared at the same place of the run sequence; a cross-fitted model is scored on the scored reader's own main shuffles; without `other`, everything is refitted and reshuffled with the same seeds and 72 cells.

## The run

One run at clean commit `b3496737724f018f322b93faef49ebed4ca7cc5a`, 2026-12-12, lease `f366dfac57` (`cpu:4`), exit 0, 97.5 s, peak memory 62,444 KiB. Thread cap 4 (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `MKL_NUM_THREADS`), numpy 2.5.5. `power.json` was written at 14:44:52 UTC, before the reading was formed; `results.json` at 14:45:03. There was no crash and no second run. Both files are private, under `output/moves/sq03-r313/`.

```
power.json=778166dd7967b1636cd84caa470ec9f8957fcf6f5db9a241af9d5a6d9aaaaf6f
results.json=90e499ca22a1beb4b725786a3cfdd3e56536538e891773b70d9d38006d351d3b
experiments/move_order.py=9e3401817f851bee61dccc17b35b06163aa3fe8a9210399dd25f59931765b1c5
```

## The audit

D-023, PR #1231 at head `0743f0c95290c36bd044be6fab0d7391dc17c1e6`, issuecomment-7654265222 and its second part issuecomment-7654536037. An LLM auditor on the strong model, no expert or operator judgment; its simulations are post hoc. Gains, intervals and counts were recomputed from the stored labels by code written from the row and agree to 1e-15; the mapping of requests to sections was MV-20's own and was not rebuilt independently. Not checked: the labels themselves, and power for both readers at once. With no order, (a) was shown in 2 to 3 % of the auditor's data sets. The power for (b) above is a high draw of its seed; the auditor's runs give about 0.70 for L and 0.51 for D, under 0.8 either way.
