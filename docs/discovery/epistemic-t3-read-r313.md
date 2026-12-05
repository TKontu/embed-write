# EP-39: T3 by stand-in readers, and the level of "agrees" for general (R313/A63)

**LLM-built.** Both readers are LLMs (D-019 trial models MiniMax-M3 and deepseek-v4-flash), stand-ins under D-031 for
"a reader outside the pair writers' model family". Nothing here is an expert judgment. Counts only; no sentence from the
corpus appears here.

## What was asked

D-029 T3 for the two detectors (general, high pole; attribution frame), and D-030 item 7 for general: the median level
of "the direction agrees" against the marker alone. Both decision rules were fixed by the planner (delegated, D-031) and
copied into the freeze before any label.

## Who the readers are, checked against the run's direction set

The stand-in readers are also two of the four "all writers" pair writers, but not writers of the headline directions
used here. Checked on the run's direction set (`epistemic_dims.pair_rows('ep17', length=True)`): the headline directions
are built from Claude-written pairs only (general: claude 143, claude_b 141; frame: claude 143, claude_b 134);
`left_out_writers('ep17')` drops deepseek and minimax for both. The "all writers" set adds deepseek (37 general, 130
frame) and minimax (144 general, 126 frame); it is not used here.

## Run

Code `experiments/epistemic_t3_read.py` (unwired by design; row EP-39; its own command line). Output private under
`output/epistemic-dims/t3-read-r313/`. Scores: the version-3 sentence vectors projected on the ep17 headline
directions (length-bounded pairs) through `epistemic_run_v3.scores`, the model hashes of the ep30 freeze; before
sampling, the run checked that reference (17,134), marked groups and point T1 equal ep32, and that the median level
removes 302 of 1,443 marked general sentences (level-table-r313). Context and blind order as in EP-34.

| Step | Time (UTC, 2026-12-05) | Result |
|---|---|---|
| `sample` (seed 3913) | to 22:14 | sample sha256 `ff0758eb4bc3d5b1d60cf0e08e1cd262fea08f45b313d82835269fc5b38197f7` |
| `freeze --prior-calls 0` | 22:15 | freeze sha256 `c16e9c1901b8228b22d4483566a1af5d7b1d15327afd2e912db2fa619ad0224b` |
| `label` (first start found no key in the worktree, sent 0 calls; restarted with the keys in the environment) | 22:15 to 22:23 | 480 answered |
| `report` | 22:23 | results sha256 `7fcc9e63741217d6d468fd4bf425d9d484c679fd7f09a5718ad8b116c21e0467` |

Calls: 481 of the 600 allowed (480 answered; 1 MiniMax reply empty or truncated, retried and answered). 0 failed items,
0 unparsed, 1 "unsure" (deepseek, Part B kept).

Questions (version 1), one per detector, with a one-line gloss for yes, no and unsure; Part B uses the general question:
- general: "is the sentence general: yes / no / unsure" (yes: about a kind of thing, or what holds as a rule);
- frame: "does the sentence frame its statement as coming from a source: yes / no / unsure".

### Populations and sample

Population: 40,766 kept version-3 sentences; marker-free (no lexicon-6 match on any dimension, no wide-family word)
19,610. Top fiftieth: 815 sentences per detector.

| Group | Population | Drawn | Documents | Most per document |
|---|---:|---:|---:|---:|
| general, top fiftieth, marker-free | 382 | 30 | 18 | 3 |
| general, control (marker-free, rest) | 19,228 | 30 | 21 | 3 |
| frame, top fiftieth, marker-free | 220 | 30 | 21 | 3 |
| frame, control (marker-free, rest) | 19,390 | 30 | 19 | 3 |
| general marked, median keeps | 1,141 | 60 | 29 | 6 |
| general marked, median removes | 302 | 60 | 32 | 6 |

All groups drawn under the 10 % per-document cap. 240 items; one sentence sits in two groups (frame top and general
control) and was read once per question.

## Part A: T3 per detector

Rate: yes (the pole) among a reader's usable answers (yes or no). Agreed: both give the same yes or no.

| Group | MiniMax-M3 yes / usable | rate | deepseek-v4-flash yes / usable | rate | Agreed (yes) | Raw agreement | Kappa |
|---|---|---:|---|---:|---|---:|---:|
| general, top | 27 / 30 | **0.900** | 24 / 30 | **0.800** | 23 (22) | 0.767 | 0.103 |
| general, control | 16 / 30 | 0.533 | 13 / 30 | 0.433 | 23 (11) | 0.767 | 0.537 |
| frame, top | 12 / 30 | **0.400** | 8 / 30 | **0.267** | 24 (7) | 0.800 | 0.559 |
| frame, control | 5 / 30 | 0.167 | 3 / 30 | 0.100 | 26 (2) | 0.867 | 0.429 |

Agreement and kappa over the 30 items of each group both readers answered. The low kappa on general top comes with
high rates on both sides (few "no" answers), not with disagreement on the pole.

**Frozen rule:** PASS if both readers each read at least two in three of at least 20 top sentences as the pole and each
reader's top rate is above its control rate; FAIL if either is under two in three; otherwise NOT DECIDED.

- **General: PASS.** 0.900 and 0.800, each above its control (0.533, 0.433). Under D-029 this makes general eligible to
  be read as a score (T1, T2 and T3 passed); no gate code and no page is changed here.
- **Attribution frame: FAIL.** 0.400 and 0.267, both under two in three. It stays a detector under D-029.

## Part B: the level for general

| Group | MiniMax-M3 yes / usable | rate | deepseek-v4-flash yes / usable | rate | Agreed (yes) | Raw agreement | Kappa |
|---|---|---:|---|---:|---|---:|---:|
| median keeps | 57 / 60 | 0.950 | 50 / 59 | 0.847 | 53 (50) | 0.883 | 0.419 |
| median removes | 50 / 60 | 0.833 | 47 / 60 | 0.783 | 49 (43) | 0.817 | 0.411 |
| kept minus removed | | **0.117** | | **0.064** | | | |

Pooled (both readers, yes over usable answers): kept 0.899 (119 answers), removed 0.808 (120); difference 0.091, 90 %
bootstrap interval 0.006 to 0.182 (2,000 draws resampling sentences within each group, seed 3914).

**Frozen rule:** MEDIAN if, for both readers, kept minus removed is at least 0.15 and the pooled difference's 90 %
interval lies above 0; otherwise MARKER ALONE. The interval lies above 0, but neither reader reaches 0.15 (0.117,
0.064). **Reading: MARKER ALONE** for general.

## Residuals

- Readers are LLMs and are two of the four "all writers" pair writers (not of the headline directions used here, checked
  above). The D-029 alternative, the operator's sanity check on the dims page, outranks this read when given (D-031).
- 30 top sentences per detector, from 382 and 220; figures are sample rates with their population, not corpus rates.
- The strong-model audit (D-023) of this record is still to run; it is not done by the executor.
- Nothing is wired: the general score eligibility and the general level (marker alone) are readings for the planner to
  carry into D-029/D-030 records, the gate and the page; this lane changes none of them.
- The label log, replies and sample stay private; one MiniMax transport retry is in the log.
