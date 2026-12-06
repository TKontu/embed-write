# MV-10: the run, moves and zones on whole sections (R313/A100)

## Verdict

**Instrument unsteady: more than 10 % unanswered; zones unsteady.** No verdict follows (record s6.2 step 1).

This is the record's verdict for the one MV-10 run. It is a completed run, not a pass and not a fail. In the record's
words (`rules.reading`; the s numbers here are sections of the design note, which the record cites), "instrument
unsteady: no verdict, a new decision before any rerun, which must be on fresh sections". For **SQ-01** and **OP-01** this means that MV-10 gives them no frozen, checked instrument yet: neither
the zone level nor the move level is shown to hold or to fail on whole sections. Whether SQ-01 and OP-01 go ahead
on this instrument, wait for a rerun on fresh sections, or change, is for the planner to decide (D-034, D-043).

Why it came out this way, in short: the hard cap of 700 provider attempts ran out during the main draw, so the
MiniMax re-read (65 jobs) was never sent. With no re-read the re-read is "not readable", which makes both levels
"unsteady" by definition (s6.1). Independently, MiniMax left 52.9 % of main-draw sentences without a move and
DeepSeek 30.0 %, well over the 10 % limit; MiniMax's zone share (10.5 %) is over it too. Most of the spent attempts
went on MiniMax attempts that failed before a usable reply and on DeepSeek move replies that the harness's parser
refused (see Deviations). The figures below are still reported as
the record asks; none of them is read as a pass or a fail.

All labels are **LLM-built** (two trial readers, MiniMax and DeepSeek). The zone file is **LLM-built** (written by
this executor lane). No expert judged anything. One draw. Figures are machine-computed from private outputs.

## Freezes

| Freeze | File | sha256 | Time (UTC) |
| --- | --- | --- | --- |
| 1 (sample, prompts, code) | `freeze.json` | `9bbea0021c80e9636fd326007b1e1e07f6858de8200cf3d0609894e81e0273ec` | 2026-12-06 21:49:46 |
| 2 (zone list and zone prompt) | `zones_freeze.json` | `0b99fe2c29307873842292f727fc4ccacc6f4c175e83fb93144d7df5798eed18` | 2026-12-06 21:51:07 |

- Record sha256 (in freeze 1): `80e5b94be925c481bedfa75bd5c1217c95d8f994c8f129900c8e393f5976683b`.
- Harness sha256 (in freeze 1): `6f320cff6b7dd94d8d95d34bbc430235564d81d9ad5f91d5be719df784fd3d2e` (merged head 3d9cc15).
- Zone file `docs/discovery/moves-zones-zone-file-r313.json`, sha256
  `f708df21d87621d6a170e7b16d2568a5474a491b4c525fe62b7f3141e7e565cf`; zones: frame, grounding, method, findings,
  reasoning, verdict, plus other. It was built from both readers' development-draw phrases alone; how each zone
  was merged with or rewritten from a move is written in the file (`move_overlap`).
- Results: `output/moves/zones-r313/results.json` (private), sha256
  `73f9cab723ea2f73724d3960348f2dea6feede0f8a3ef3cd9de5b68d9f9ad6eb`, written 22:58:11.
- Sequences for SQ-01: `output/moves/zones-r313/sequences.jsonl` (private), sha256
  `0ed76017653963124e92867bcdaced4277c4d8efff478af1972fac25475a0fdc`.

## The draw's own counts

- Eligible: 479 sections from 38 documents (sections with mapped sentences 3,021; free of MV-09 draws 1 to 3:
  2,109); 414 eligible sections lie in the 8 documents with the most eligible sections; 11 documents have one
  eligible section. Mapped sentences 40,607, unmapped 184.
- Development: 10 sections, 8 documents, 191 sentences, 53 paragraphs (5 areas; no physics or essays).
- Main: 40 sections, 30 documents, 773 sentences, 266 paragraphs, all 7 areas; 29 non-frame sentences,
  17 non-frame paragraphs, 1 child section.
- Re-read: 10 sections, 8 documents, 209 sentences, 92 paragraphs.
- Planned first attempts 466 (plan limit 500); cap 700; 3 attempts per job.

## Calls against the cap (700)

| Stage | MiniMax sent | DeepSeek sent | Total |
| --- | --- | --- | --- |
| dev (open zone phrases) | 14 | 11 | 25 |
| main (moves and zones, main draw) | 483 | 192 | 675 |
| main, re-read (MiniMax) | 0 | — | 0 (65 jobs refused at the cap) |
| repair | — | — | not due |
| **All** | 497 | 203 | **700 of 700** |

Of the 675 main-draw attempts: 238 replies accepted; MiniMax 184 "request failed" and 150 "reply truncated or
empty"; DeepSeek 6 "truncated or empty"; 97 replies refused by the parser (MiniMax 21, DeepSeek 76). Of the 366
main jobs, 361 finished (with an answer or after 3 failed attempts); 5 were stopped at the cap (2 never sent, 3 cut
after 1 or 2 attempts).

## Unanswered shares (main draw)

| Level | MiniMax | DeepSeek | Limit |
| --- | --- | --- | --- |
| Zones (266 paragraphs) | 10.5 % | 6.0 % | 10 % |
| Moves (773 sentences) | 52.9 % | 30.0 % | 10 % |

## Agreement between the readers (main draw, document resampling, 95 % intervals)

- **Kz** (zones, Cohen's kappa MiniMax vs DeepSeek over the 222 paragraphs both answered): **0.602 [0.500, 0.699]**;
  147 agreed. On paragraphs of sections with 2 or more paragraphs (144): 0.667 [0.548, 0.773].
- **Km** (moves, over the 234 sentences both answered): **0.444 [0.357, 0.525]**; 124 agreed.
- Km minus MV-09 (MV-09 Km 0.652 [0.612, 0.695] on 590 sentences of its draw 2): point −0.208, main-resampled
  interval [−0.295, −0.127]. Described, not tested.
- **Basis:** Km covers 234 of 773 sentences (30 %) and Kz 222 of 266 paragraphs (83 %): the items for which both
  readers' calls happened to succeed, in whole calls, not a random part of the draw. The comparison with MV-09 and
  the rivals below, most of all for moves, are indicative only.

Per-zone kappa (one zone against the rest; same population): frame 0.72 [0.60, 0.85], grounding 0.58 [0.31, 0.76],
method 0.50 [0.29, 0.69], findings 0.56 [0.35, 0.77], reasoning 0.67 [0.55, 0.79], verdict 0.57 [0.34, 0.77],
other 0.57 [0.12, 0.84]. Shares (MiniMax / DeepSeek): frame 16 / 15 %, grounding 20 / 15 %, method 14 / 14 %,
findings 17 / 18 %, reasoning 16 / 21 %, verdict 13 / 9 %, other 5 / 9 %.

Per-move kappa (same population as Km): apparatus 0.84 [0.45, 1.00], orient 0.44 [0.16, 0.62], describe 0.35
[0.24, 0.46], explain 0.47 [0.32, 0.59], report 0.46 [0.21, 0.63], support 0.43 [0.25, 0.62], qualify 0.42
[0.29, 0.59], conclude 0.42 [0.22, 0.65], other 0 (never used). DeepSeek gave describe to 41 % of shared
sentences, MiniMax to 20 %.

## The rivals (leave-one-document-out kappa against the agreed labels)

| Rival | Zones kappa | Reader Kz beyond it | Moves kappa | Reader Km beyond it |
| --- | --- | --- | --- | --- |
| position | 0.12 [0.05, 0.19] | yes | 0.01 [−0.08, 0.13] | yes |
| area | 0.12 [0.03, 0.21] | yes | −0.01 [−0.11, 0.07] | yes |
| length | −0.01 [−0.09, 0.09] | yes | 0.07 [0.01, 0.15] | yes |
| EP-52 scores | 0.01 [−0.06, 0.09] | yes | 0.08 [0.00, 0.17] | yes |
| heading | 0.19 [−0.03, 0.39] | yes | 0.38 [0.20, 0.51] | **no** |
| document | 0.11 [−0.08, 0.26] | yes | 0.38 [0.20, 0.51] | **no** |

In-sample (not held out) heading and document: zones 0.44 and 0.37, moves 0.53 and 0.50. All 773 drawn sentences
had an EP-52 store row (none needed its own bin). The EP-52 refit read MV-09's draw-2 agreed sentences: 416, as
the record expects.

## The only-headings check (s5.3)

Does not hold: the agreed zones take 2 or more values in 88 % of the 34 sections counted (part a needs under 25 %),
and the heading rival's held-out kappa 0.19 is not within 0.05 of Kz (part b).

## The re-read

Not readable at either level: the MiniMax re-read was never sent (cap reached), so 0 of 209 sentences and 0 of 92
paragraphs have two MiniMax readings. By s6.1 both levels are therefore "unsteady". For reference only, the
cross-model kappa on the re-read items: zones 0.40 [0.23, 0.56] on 67 paragraphs, moves 0.40 [0.27, 0.61] on
85 sentences.

## The probe line (beside the verdict, does not change it)

- Zones: **probe partial**: held-out probe kappa 0.08 [0.01, 0.17] against the agreed zones; best rival heading;
  probe minus heading −0.11 [−0.33, 0.15].
- Moves: **probe partial**: 0.40 [0.29, 0.49]; best rival document; probe minus document 0.02 [−0.15, 0.20].

## The repair

None was due: the trigger needs a first reading that is neither FAIL nor instrument unsteady (s6.4), and `read`
printed `"repair": false` (trigger lists empty, plan null). No calls were left for one in any case.

## Readings of the record (accepted by the planner, applied unchanged)

1. Sentences without an EP-52 store row get their own bin (none occurred: 0 of 773).
2. "8 largest documents" = the documents with the most eligible sections.
3. Km minus MV-09 is the resampled Km minus MV-09's point estimate, described, not tested.
4. A repair that would fold every zone into other is refused by the harness (not reached: no repair was due).
5. `read_labels` applies MV-09's deviation files, guarded by the 416 count (416 counted).

## Deviations (reported, not repaired)

1. **The cap ran out before the re-read.** The freeze planned 466 first attempts (the record's own estimate at
   expected sizes: 457, plus about 70 retries); the run spent 675 attempts on the main draw alone. The 65 re-read jobs and 5 main jobs were refused at
   the cap. This alone forces "zones unsteady".
2. **MiniMax failures.** 334 of 483 MiniMax main-draw attempts failed before a usable reply (184 request failures,
   150 truncated or empty replies; the log holds only the error line, so the 150 are not shown to be transport).
3. **DeepSeek move replies refused by the parser.** 76 DeepSeek attempts were refused. 70 of them (format only)
   number their lines `[n]: label` with brackets: the harness shows the items to the reader as `[n] text` (MV-09
   showed `n.`), and the parser needs a line that starts with a bare number. The other 6 failed otherwise. 29 jobs
   met a bracketed refusal: 19 spent all 3 attempts on brackets, 6 recovered on a retry, the rest failed in mixed
   ways or were cut by the cap. About 200 of DeepSeek's 232 unanswered sentences come from these jobs (the D-023
   audit counts 195, the planner's recount 205; they differ on the job cut by the cap); without them DeepSeek would
   be near 5 % unanswered. The development draw gave no warning: all 25 replies parsed first time. Under the record
   a malformed reply is a failed attempt (s6.1), so this is counted, not corrected. The cause is in the harness (the
   display and the parser disagree), found by the planner's audit after the run.
4. The development draw holds no physics or essays document (known in the design note), so the zones were
   consolidated without those areas.

No harness file, record or output file was changed after freeze 1; every stage ran once (none needed a resume).

## Bounds observed

- Times (UTC): freeze 21:49; dev 21:49 to 21:50 (25 calls); freeze-zones 21:51; main 21:51 to 22:49 (58 min);
  read 22:49 to 22:58 (9 min, EP-52 refit). Peak memory not measured: the lane's first `read` command, wrapped
  in a timing tool, failed before Python started (exit 127, the tool is not installed), so `read` still ran once.
- Run under `OMP_NUM_THREADS=2 nice -n 15`.
