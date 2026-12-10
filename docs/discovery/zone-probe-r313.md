# ZP-01 part 1: counts (R313/A132)

Counts only, machine-computed by `experiments/zone_probe.py` at commit a4ab5d0 (`count` and
`freeze --counts-only` on the draft record `experiments/preregistration/zone_probe.draft.json`). No provider call,
no label, nothing written under the output folder. No expert or LLM judgment enters these figures. Parts 2 and 3
add their figures here after the record is promoted (D-034).

## Population

Source paragraphs of the MV-12 membership with 3 or more frame sentences that pass D-047's filter, outside the
90 sections MV-10 and MV-16 spent.

| Step | Paragraphs |
| --- | ---: |
| mapped paragraphs | 15,433 |
| under 3 frame sentences | 9,295 |
| in spent sections (3 or more sentences) | 280 |
| failing D-047's filter | 1,702 |
| **population** | **4,156** |

They lie in 1,464 sections of 65 documents. By kind: engineering 1,849, top10 994, social-science 496, computing 447,
physics 199, biology 102, essays 69. Uncapped, the three largest documents hold 35.4 % of the population; the
largest holds 733 paragraphs.

## Draw, cap and halves

- Per-document cap **125**: the smallest cap (in steps of 5) at which the seeded draw reaches the 2,500 target
  (cap 100 draws 2,327; cap 120 draws 2,497).
- Drawn: 2,500 paragraphs in 837 whole sections from 65 documents. The largest document gives 5.0 % and the
  three largest 15.0 %; 7 documents are at the cap. No section is larger than the cap.
- Halves (documents dealt before the draw): 33 and 32 documents; 1,246 and 1,254 drawn paragraphs.
- Drawn by kind (half 0 / half 1): engineering 412 / 454, social-science 237 / 246, computing 223 / 214,
  top10 186 / 173, physics 101 / 84, biology 52 / 49, essays 35 / 34.
- Expected agreed labels: about 1,569 (2,500 × 0.913 both answered × 0.6875 raw agreement, both from MV-16).
  That is a thin margin over the kill's 1,500.

## Window and calls

- Sections over the 40-frame-sentence window: 174 of the population's 1,464, and 122 of the 837 drawn. Drawn
  sections are shown in 1,006 windows that hold a drawn paragraph.
- Planned first attempts: 2,041 (MiniMax 1,033, DeepSeek 1,006, smoke 2). Call cap 2,453 (adds 20 % retries and
  4 smoke retries).

## Part 2: the labelling run (R313/A134)

**Outcome: labelling completed** (`labelling.json`: completed true, no reading, not capped). No probe reading exists
yet: the reading is part 3's. Every label is LLM-built (MiniMax-M3 and deepseek-v4-flash, MV-16's settings); no expert
judged anything; one draw. One run under the confirmed record `experiments/preregistration/zone_probe.json`
(PR #1029), from the worktree at b17d8ef, the three commands of the record's `part_2_commands`, each once.
Figures below are counts taken from the stages' printed summaries, `early.json`, `labelling.json`, `smoke.json` and
counts of log lines by event and provider; no label or reply was read.

### Freeze

- Frozen at 2026-12-07T22:46:17Z; `freeze.json` sha256 `6f2e9519f55e227545ae51500efc6cacc8a6f48d7c6e13cc28905a2823967d16`.
- It binds the record (sha256 a03cb112…6453b144), the harness and the 26 code files by sha256, and every input's
  sha256; its counts equal the dry check's (population 4,156 / 1,464 / 65; drawn 2,500; halves 1,246 / 1,254;
  1,006 windows; planned first attempts 2,041).

### Smoke

| Reader | Attempts | Parsed |
| --- | ---: | --- |
| MiniMax-M3 | 1 | yes |
| deepseek-v4-flash | 1 | yes |

Passed; 2 calls.

### First-400 checkpoint

| Figure | Value | Bar |
| --- | ---: | --- |
| paragraphs | 400 | |
| both answered | 389 | |
| Kz | 0.6117 | early stop under 0.50: not met |
| MiniMax unanswered | 2.75 % | unsteady over 10 %: not met |
| DeepSeek unanswered | 0.00 % | unsteady over 10 %: not met |

No stop; the rest was sent. 345 calls had been made at the checkpoint (smoke included).

### Calls

| Phase | MiniMax | DeepSeek | Total |
| --- | ---: | ---: | ---: |
| smoke | 1 | 1 | 2 |
| first 400 | 178 | 165 | 343 |
| rest | 921 | 879 | 1,800 |
| **all** | **1,100** | **1,045** | **2,145** |

2,145 of the cap of 2,453 (87.4 %); the cap was not reached. Jobs with an outcome: 327 in the first phase,
1,712 in the rest.

Failed attempts, as counts by kind: replies that did not parse, MiniMax 15 + 67, DeepSeek 3 + 39 (first + rest);
client errors, all of kind `length` (reply budget reached): MiniMax 2 + 4, DeepSeek 0 + 9.

### Interruptions, wall time, files

- Interruptions: 0; continuations: 0. Both logs end in a newline (last byte checked); step (i) not needed.
- Wall time: freeze 22:46:16Z, smoke 22:46:25–22:46:27Z, label 22:46:31–22:56:06Z (9 min 35 s).
- sha256 (private, `output/moves/zp01-r313/`):
  - `first.jsonl` a51089e57b368465d74b5b1bb07fd59f7b97fc995375afbddea26e895e0167c2
  - `early.json` 4d92754042717e88a4d7d3fe49cca8057f1ec7e88fdc7e7cef0bb926385a83d1
  - `rest.jsonl` 84b5215c2909b9dfcdf5d718d512658a78752ed23eb9c1ff2f040ab42461fcaf
  - `labelling.json` b8ba2e9f3830f29ba59a22306bbbda3a582b873c79f33a6130818af5e31e41b4

### Deviations

None in the run. The last-byte check used `tail -c 1 | od` in place of `xxd` (absent on this host); same byte.

## Part 3: the probe run and the reading (R313/A135)

**Reading: cannot tell at this size**, labelled "one half killed, the other not". LLM-built labels, agreed by two
readers; no expert judgment; one draw. **Confirmed by the planner's strong-model audit (D-023)**, which recomputed it
from the stored replies (see "Audit" below; LLM-built, no expert or operator judgment).

One `read` under the confirmed record `experiments/preregistration/zone_probe.json`, the record's `part_3_command`
run once from the worktree at 3a44014; no provider call (arm C embedded locally with the record's BGE-M3 folder).
Every figure below is copied from `results.json` (4 decimals); "test half h" means the arm was trained on the other
half and read on half h.

### Labels and reader agreement

- Agreed labels: **1,622** in all (kill size 1,500 reached); half 0 holds 844, half 1 holds 778.
- Paragraphs both readers answered: 2,441; Kz 0.5836. Per half: half 0 0.6097 (1,234), half 1 0.5552 (1,207).
- Kz per kind: biology 0.5920 (99), computing 0.5457 (429), engineering 0.5700 (849), essays 0.5746 (69),
  physics 0.5812 (176), social-science 0.5989 (464), top10 0.5440 (355).
- Unanswered at the end: MiniMax 1.52 %, DeepSeek 1.28 % (bar 10 %); first 400: 2.75 % and 0.00 %, Kz 0.6117 (no
  early stop). Calls 2,145.
- EP-52 profile: 8,110 sentences of agreed paragraphs, all scored, 0 without a store row.

### Arms (kappa against the agreed zone, 95 % interval over 2,000 resamples of test documents)

| Arm | test half 1 (778 par., 31 docs) | test half 0 (844 par., 33 docs) |
| --- | --- | --- |
| A baseline | 0.1348 [0.0897, 0.1778] | 0.1316 [0.0683, 0.1792] |
| B sentence mean | 0.2367 [0.1730, 0.2893] | 0.2359 [0.1594, 0.3018] |
| C paragraph whole | 0.1870 [0.1286, 0.2328] | 0.1737 [0.1171, 0.2216] |
| D B + profile | 0.2670 [0.2086, 0.3065] | 0.2481 [0.1711, 0.3145] |
| E connectives | 0.1048 [0.0438, 0.1487] | 0.1028 [0.0479, 0.1488] |

**Best embedding arm** (5 folds by document inside the training half): D in both directions. Selection kappas,
B / C / D: trained on half 0: 0.1799 / 0.2116 / 0.2128; trained on half 1: 0.2849 / 0.2304 / 0.3149.
Trained on half 0, D leads C in selection by 0.0012 (320 against 318 correct of 844 out of fold, the audit's count);
with C chosen there, test half 1 would read 0.1870 and the reading would be the kill.

**Best minus A, paired:** test half 1 +0.1321 [0.0551, 0.1956]; test half 0 +0.1165 [0.0309, 0.1919].

### Bars, per half

| Check | Bar | test half 1 | test half 0 |
| --- | --- | --- | --- |
| pass: best kappa | ≥ 0.40 | 0.2670: no | 0.2481: no |
| pass: best − A | ≥ 0.10 | 0.1321: yes | 0.1165: yes |
| **pass** | both | no | no |
| kill: best kappa | < 0.25 | 0.2670: no | 0.2481: yes |
| kill: interval of best − A at or under 0 | low end ≤ 0 | 0.0551: no | 0.0309: no |
| **kill** | either | no | **yes** |

No pass in either half; kill in one half only: "cannot tell at this size" (the record's rule). The killed half misses
the 0.25 bar by 0.0019 on the point estimate.

### Beside it, deciding nothing

- D minus B, paired: test half 1 +0.0303 [0.0014, 0.0484]; test half 0 +0.0123 [−0.0115, 0.0290].
- Profile alone (4 features): 0.2816 [0.1571, 0.3556]; 0.2031 [0.1146, 0.2791] (test half 1; test half 0).
- A + profile: 0.3098 [0.2457, 0.3548]; 0.2178 [0.1407, 0.2850]. Minus A: +0.1749 [0.1230, 0.2200];
  +0.0862 [0.0375, 0.1265].
- Learning curve (D / A, agreed labels of the training half in draw order):

  | Trained on | test half 1 | test half 0 |
  | --- | --- | --- |
  | 125 | 0.2410 / 0.1144 | 0.2409 / 0.1282 |
  | 250 | 0.2252 / 0.1001 | 0.2317 / 0.1802 |
  | 500 | 0.2834 / 0.1170 | 0.2548 / 0.1470 |
  | all (844; 778) | 0.2670 / 0.1348 | 0.2481 / 0.1316 |

  Neither half holds 1,000.
- Engineering against the rest (kappa on engineering test paragraphs / on the others / trained within engineering
  only; test half 1 has 289 / 489 paragraphs, test half 0 282 / 562):

  | Arm | test half 1 | test half 0 |
  | --- | --- | --- |
  | A | 0.0753 / 0.1207 / 0.0633 | 0.1166 / 0.0792 / 0.0754 |
  | B | 0.1546 / 0.2745 / 0.2800 | 0.2307 / 0.2228 / 0.2368 |
  | C | 0.1607 / 0.1970 / 0.2960 | 0.2029 / 0.1538 / 0.2730 |
  | D | 0.1983 / 0.2808 / 0.2955 | 0.2368 / 0.2285 / 0.2438 |
  | E | 0.0635 / 0.0707 / −0.0006 | 0.1121 / 0.0588 / 0.1170 |
  | profile | 0.3191 / 0.1889 / 0.3834 | 0.2565 / 0.1179 / 0.2497 |
  | A + profile | 0.2114 / 0.3026 / 0.2594 | 0.2315 / 0.1546 / 0.2286 |

- One zone against the rest (best arm D), test half 1 / test half 0: frame 0.1927 / 0.2284, grounding 0.2001 /
  0.2558, method 0.2431 / 0.1589, findings 0.4390 / 0.3253, reasoning 0.2476 / 0.2426, verdict 0.1037 / 0.0997,
  other 0.0000 / 0.0000.
- Each reader's share per zone (answered paragraphs), MiniMax / DeepSeek: frame 0.1771 / 0.1921, grounding 0.2108 /
  0.1378, method 0.0605 / 0.0976, findings 0.2697 / 0.2447, reasoning 0.2254 / 0.2468, verdict 0.0500 / 0.0754,
  other 0.0065 / 0.0057.
- Confusion, agreed zone (rows) by D's prediction (columns: frame, grounding, method, findings, reasoning, verdict,
  other):

  | Agreed | test half 1 | test half 0 |
  | --- | --- | --- |
  | frame | 64, 12, 8, 10, 27, 8, 0 | 62, 25, 3, 21, 64, 8, 0 |
  | grounding | 31, 31, 7, 27, 22, 12, 0 | 11, 44, 4, 24, 26, 2, 0 |
  | method | 6, 5, 12, 7, 1, 2, 0 | 11, 12, 10, 34, 13, 3, 0 |
  | findings | 39, 16, 12, 134, 31, 5, 0 | 25, 21, 2, 115, 53, 5, 0 |
  | reasoning | 63, 10, 9, 29, 79, 10, 0 | 27, 20, 2, 35, 109, 6, 0 |
  | verdict | 20, 2, 4, 2, 11, 7, 0 | 10, 9, 0, 3, 17, 5, 0 |
  | other | 1, 1, 0, 1, 0, 0, 0 | 0, 1, 0, 1, 1, 0, 0 |

- 5 folds by document over all 1,622 agreed labels: A 0.1523, B 0.2552, C 0.2131, D 0.2924, E 0.1007,
  profile 0.2417. Against MV-16's 0.06 on 159 agreed paragraphs the like arm is B (0.2552), not D: MV-16's probe
  was a 5-fold on centred sentence means. The populations differ (MV-16: paragraphs of any length, not filtered
  by D-047, in sections of 10 to 40 sentences), so the two figures are not like for like.

### Limits (the row's)

The labels are LLM-built and their agreement is of middling steadiness (Kz 0.5836), so a kappa against agreed labels
reads the easy paragraphs; eligible paragraphs of 3 or more sentences only; the zone list was built on MV-10's
development sections and never judged by a person; MiniMax with thinking off; a window in place of the whole section
for long sections; one split, one draw; a pass would not show order or structure (D-049 stands) nor that an expert
would give these zones; arm D's profile comes from the same vectors; each probe is trained on about half the agreed
labels, while the 5-fold figure uses four fifths. From the record: engineering documents give about a third of
the draw; the connective list (arm E) is English and the corpus's language mix is not known from the frame. The
row's two limits on the early stop (a point estimate) and on the expected count of agreed labels are moot after
the run: no early stop, 1,622 agreed.

### Run

- Peak memory 4,935,996 kB RSS (about 4.7 GiB; `ps` sampled every 2 s, `/usr/bin/time` absent); wall time
  4,476 s (74.6 min, the run's own `seconds`); exit 0; `results.json` written 2026-12-08T00:58:37Z.
- `results.json` sha256 `1f930642f9789519d623e13c5dcf8cdc356927f68ccb668e5d95db8ee0ed4104` (private,
  `output/moves/zp01-r313/`).
- Deviations: none.

### Audit (D-023; strong model, LLM-built; no expert or operator judgment)

Two passes on head 646205b (PR #1032, comments issuecomment-7502091635, audit 1, and
issuecomment-7503280178, audit 2). **Passes D-023:
reading confirmed**, 0 material, 6 minor.

- Recomputed from the stored replies with the auditor's own code (reply parsing, labels, Kz, shares, arms A, B, D,
  E, the profile, folds, selection, kappa, resamples, paired differences, the reading rule): 289 figures compared
  with `results.json`, 0 mismatches.
- Arm C's vectors are not stored. The audit re-embedded the 1,246 drawn paragraphs of the half-0 documents (its own
  script, not a `read`) and reproduced C's selection kappa trained on half 0 at 9 decimals (0.211569370 against D's
  0.212815493; no tie). Not recomputed: C's test kappas, its engineering and 5-fold figures and its selection kappa
  trained on half 1 (0.2304 against D's 0.3149); none can change the reading, since test half 0 is killed under
  either arm.
- The rule at 9 decimals: test half 0, D 0.248119656, under 0.25 by 0.001880344.
- Beside it, deciding nothing: D is under 0.25 in 54 % of the resamples of test half 0 and in 28 % of those of test
  half 1; no resample reaches 0.40 in either half; arm B is under 0.25 in both halves. The reading rests on two
  margins of one or two paragraphs each (0.0019 and 0.0012), and the nearer other reading is the kill. That D beats
  A in both halves, with intervals that exclude 0, is the solid part.
- A limit of the labels no record states: 689 of 2,004 accepted replies carry more lines than the paragraphs asked
  (the parser the record binds takes the first n). Kz is 0.6793 on the 1,380 paragraphs where both replies had
  exactly n lines and 0.4565 on the other 1,061 (confounded with the make-up of sections).
- Harness against the record: no difference found (fits on the training half only, selection on training rows,
  split and folds by document, intervals over test documents with paired differences). Minor: the arm C model
  files are not hash-checked at `read` (checked by the audit: equal to the record's); the module docstring says
  the peak memory is in `results.json`, which holds none.

## Fit check (ZP-16)

R313/A210, `python3 -m experiments.zone_probe fitcheck` on 2026-12-10, offline and with no provider call
(arm C embedded again with the local BGE-M3, as `read` did). The first attempt refused before any refit (a rebuilt Kz
differed from `results.json` in the last float digit; nothing was written); the pre-probe input comparison was then
set to 9 decimals, as the rule's reproduce criterion, and the check ran once to completion. Rule frozen in packet A210 before any figure. The rule
is the planner's; every figure here is LLM-built (the agreed labels) and machine-computed, with no expert judgment.

- Inputs: freeze, record, code and input hashes checked; ZP-01 `results.json` sha256
  `1f930642f9789519d623e13c5dcf8cdc356927f68ccb668e5d95db8ee0ed4104`; 1,622 agreed labels. The harness hash is not
  checked, because the subcommand was added after the freeze (frozen 760d07a9…, now add31564…). The reproduction
  below takes its place.
- Reproduce check: every figure of ZP-01's stored probe (all arms, intervals, selection, curves, engineering, 5-fold)
  came out the same at 9 decimals with the unchanged fit (lr 0.5, 400 steps). **Passed.**
- `fitcheck.json` sha256 `7993020c2b9c21fe8438a9276ddf10845476996c50a732fa1642a6491c48868f` (private, not committed).
- Training cross-entropy beside ln 7 = 1.946. Kappa on the test half, at step 400 against the refit
  (lr 0.05, 4,000 steps):

| Test half | Arm | CE 400 | CE refit | kappa 400 | kappa refit | change |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | A | 0.574 | 0.571 | 0.135 | 0.142 | +0.007 |
| 1 | B | 0.096 | 0.096 | 0.237 | 0.237 | 0.000 |
| 1 | C | 0.089 | 0.089 | 0.187 | 0.187 | 0.000 |
| 1 | D | 0.089 | 0.089 | 0.267 | 0.267 | 0.000 |
| 1 | E | 1.348 | 1.348 | 0.105 | 0.105 | 0.000 |
| 1 | P | 1.456 | 1.456 | 0.282 | 0.282 | 0.000 |
| 1 | A+P | 0.482 | 0.482 | 0.310 | 0.310 | 0.000 |
| 0 | A | 0.537 | 0.537 | 0.132 | 0.132 | 0.000 |
| 0 | B | 0.071 | 0.071 | 0.236 | 0.236 | 0.000 |
| 0 | C | 0.071 | 0.071 | 0.174 | 0.174 | 0.000 |
| 0 | D | 0.067 | 0.067 | 0.248 | 0.248 | 0.000 |
| 0 | E | 1.215 | 1.215 | 0.103 | 0.103 | 0.000 |
| 0 | P | 1.302 | 1.302 | 0.203 | 0.203 | 0.000 |
| 0 | A+P | 0.433 | 0.433 | 0.218 | 0.219 | +0.001 |

- Best (D) minus A: test half 1, 0.132 at step 400 against 0.125 refit (−0.007); test half 0, 0.117 against 0.116
  (−0.0001).
- **Reading (ZP-16's rule): "ZP-01's fit is stable at 0.03"**. The largest move is 0.007. D-023 audit on the strong
  model (PR #1185, issuecomment-7591699509): the reading holds as recorded under the frozen rule; every figure
  recomputed from `fitcheck.json`; 0 material against the reading, 2 limits stated below (same total step length;
  selection not refit). Consequence: an annotation on ZP-01's row only. ZP-01's reading is unchanged.
- Beside it, deciding nothing: the embedding arms fit their training half almost perfectly (cross-entropy 0.07 to
  0.10 against 1.946). The step-400 and refit cross-entropies agree within 2e-5 in the embedding arms and their
  test kappas are identical, so the BM-04 part P instability does not show here.
- Limit, step length: both fits have the same total step length (lr × steps = 200), so "stable" means insensitive to
  a ten times smaller step, the BM-04 part P failure; it does not show the fit is at its optimum (the refit
  cross-entropy is not lower in 8 of 14 cells).
- Limit, selection: the best arm stays the one selected with the unchanged fit (D in both halves); selection was not
  redone with the refit. In train half 0, D was selected over C by 0.0012 (0.2128 against 0.2116, inner 5-fold);
  the fit check does not cover that choice.
