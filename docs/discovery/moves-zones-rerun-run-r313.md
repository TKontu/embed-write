# MV-16: the zones rerun under record moves_zones_2 (R313/A106)

## Verdict

**WEAK: moves do not hold on whole sections (Kz under 0.60; Km under 0.55; Km low end under 0.40; move rivals
not beaten: ep52, heading, document).**

This is the verdict of the one run under the confirmed record `moves_zones_2` (step 5 of the threshold: no
step 1 to 4 matched). The instrument was steady: both readers stayed under 10 % unanswered at both levels, and
the re-read was readable and steady at both levels. Zones did not fail (Kz 0.515 ≥ 0.40, not only headings) but
missed the PASS bar of 0.60. Moves came in at Km 0.292 [0.240, 0.340], under the 0.40 line.

What the record's `rules.reading.kills` says this means:
- **Moves:** "Km < 0.40: moves reported as not steady in context, SQ-01 needs a new decision."
- **Zones:** neither zone kill holds (Kz is not under 0.40, the zones are not only headings), so the zone level
  is not dropped from SQ-01 and OP-01 by the record; it is WEAK, not PASS. The record says a PASS would mean
  the sequences are steady enough to feed SQ-01 and OP-01; it is silent on WEAK, which neither drops nor clears
  them.
- **Hand-offs (`rules.hand_offs`):** for SQ-01, the private `sequences.jsonl` named under Freeze (one line per
  main-draw section; this run applies the instrument to no more sections); for OP-01, the frozen instrument
  (zone file, prompts, inventory hash, reader settings) and the per-zone and per-move kappas below. OP-01
  chooses its report; the run does not.
- The record's phrase "heading not excluded" belongs to the zone level (the interval of Kz minus the heading
  rival including 0); here that interval excludes 0 (+0.35 [0.17, 0.56]), so the verdict line, which is the
  harness's own, does not carry it. For moves the heading rival is named among the rivals not beaten.
- What follows for SQ-01, OP-01 and the readers is for the planner to decide; this lane decides nothing.

All labels are **LLM-built** (two trial readers, MiniMax with thinking disabled, and DeepSeek). The zone list is
MV-10's frozen **LLM-built** zone list, pinned by the freeze. No expert judged anything. One draw. Figures are
machine-computed from private outputs; every kappa below is Cohen's kappa on the main draw (40 sections) unless
named otherwise, with 95 % intervals from document resampling.

## Freeze

| File | sha256 | Time (UTC) |
| --- | --- | --- |
| `freeze.json` | `c5ce5e66532ef360b8b46b2ae727d9a126440bd3cebf44ae9d72b3c5d0309b1d` | 2026-12-07 02:45:06 |
| `zones_freeze.json` (MV-10's zone freeze, pinned) | `f87874b3e25c10362aa86c62cac141a392bb9e8de5592a73af4c9a2bd994e6e3` | written by the same freeze |

- Record sha256 (in the freeze): `dd7d5c1abbe716a2e8b579cff1b65e40718beed798b7c1dc974e7d11da239767`.
- Harness sha256 (in the freeze): `de910ad70918724cdb92791742865908cee22eac4c64a63fe5f468037eafd96d` (main cc60e58).
- Prompt sha256: move `14788fec…a0eeb`, zone `411f948a…7d480d`.
- Results: `output/moves/zones2-r313/results.json` (private), sha256
  `1d098c123445cf1261442ecebda6c85b1a558689bc9db8202f4757920e9adf6c`, written 02:59:36.
- Sequences for SQ-01: `output/moves/zones2-r313/sequences.jsonl` (private), sha256
  `989ec77b20b49d2b287faaa111001108acb48697ee36281abca0b756436b4834`.

## The draw's own counts

- Eligible: 429 sections in 25 documents (sections with mapped sentences 3,021; free of MV-09 draws 1 to 3:
  2,109; 479 before excluding the 50 sections MV-10 spent); 399 eligible sections lie in the 8 documents with the
  most eligible sections; 5 documents have one eligible section. Mapped sentences 40,607, unmapped 184.
- Development: 10 sections, 8 documents, 191 sentences, 53 paragraphs (MV-10's development sections, pinned).
- Main: 40 sections, 25 documents, all 7 areas, 733 sentences, 267 paragraphs; 30 of the 40 sections
  have non-frame sentences, 20 have non-frame paragraphs, 1 has child sections; 5 documents shared with development.
- Re-read: 10 sections, 10 documents, 180 sentences, 61 paragraphs.
- Planned first attempts 503 (plan limit 520); cap 750; 3 attempts per job (development: first attempts only).
- The embedding move probe took MV-09's draw-2 agreed sentences as extra training rows: 416, as the record
  expects. The EP-52 refit (the EP-52 scores rival) trains on its own agreed items, 1,001 to 1,603 labels per
  dimension; all 733 drawn sentences had an EP-52 store row and were scored.

## Smoke

Passed: 4 jobs (each reader, moves and zones), all parsed within 3 attempts. 5 attempts: MiniMax moves needed 2
(the first reply was cut at the 4,096-token limit), the other three parsed first time.

## Development (first attempts only, bar 90 %)

| Reader | Task | First attempts | Parsed | Share | Failure kinds |
| --- | --- | --- | --- | --- | --- |
| MiniMax | moves | 42 | 41 | 97.6 % | refused 1 |
| MiniMax | zones | 14 | 14 | 100 % | — |
| DeepSeek | moves | 23 | 21 | 91.3 % | refused 2 |
| DeepSeek | zones | 11 | 11 | 100 % | — |

Bar met for every reader and task; the main stage was allowed.

## Calls against the cap (750)

| Stage | MiniMax | DeepSeek | Total |
| --- | --- | --- | --- |
| smoke | 3 | 2 | 5 |
| dev | 56 | 34 | 90 |
| main (main draw) | 238 | 148 | 386 |
| main, re-read (MiniMax) | 55 | — | 55 |
| repair | — | — | not due |
| **All** | 352 | 184 | **536 of 750** |

Jobs count every job sent, answered or not; a job left unanswered used 3 attempts. Main draw by task: MiniMax
moves 176 attempts for 161 jobs, zones 62 for 60; DeepSeek moves 105 for 91, zones 43 for 43. Re-read: moves 41 for 40 jobs, zones 14 for 14. The cap was never reached.

Failure kinds (main draw and re-read, from the log and `last_failure_meta`): 14 MiniMax replies truncated at the
4,096-token limit (`finish_reason: length`, 0 reasoning tokens; 13 main, 1 re-read); 28 replies refused by the
parser (MiniMax 7, DeepSeek 21). No request failures.

## Unanswered shares (main draw, after 3 attempts)

| Level | MiniMax | DeepSeek | Limit |
| --- | --- | --- | --- |
| Zones (267 paragraphs) | 0.0 % | 0.0 % | 10 % |
| Moves (733 sentences) | 2.0 % | 8.7 % | 10 % |

## Agreement between the readers

- **Kz** (zones, 267 paragraphs both answered, 159 agreed): **0.515 [0.403, 0.621]**. On paragraphs of 2 or more
  frame sentences (163): 0.577 [0.482, 0.666].
- **Km** (moves, 654 sentences both answered, 284 agreed): **0.292 [0.240, 0.340]**.
- Km minus MV-09 (MV-09 Km 0.652 [0.612, 0.695] on 590 sentences of its draw 2, thinking on): point −0.360,
  main-resampled interval [−0.412, −0.312]. Described, not tested.

Per-zone kappa (one zone against the rest): frame 0.50 [0.31, 0.70], grounding 0.49 [0.34, 0.64], method 0.53
[0.27, 0.70], findings 0.59 [0.44, 0.70], reasoning 0.56 [0.39, 0.69], verdict 0.69 [0.50, 0.83], other 0.14
[−0.11, 0.57]. Shares (MiniMax / DeepSeek): frame 13 / 14 %, grounding 27 / 20 %, method 6 / 11 %, findings
23 / 19 %, reasoning 17 / 18 %, verdict 6 / 9 %, other 7 / 8 %.

Per-move kappa: apparatus 0.38 [0.06, 0.66], orient 0.35 [0.24, 0.47], describe 0.37 [0.28, 0.48], explain 0.17
[0.08, 0.26], report 0.32 [0.22, 0.40], support 0.21 [0.07, 0.32], qualify 0.16 [0.00, 0.32], conclude 0.22
[0.11, 0.32], other −0.00 [−0.01, 0.00]. Shares (MiniMax / DeepSeek): describe 28 / 34 %, report 31 / 24 %,
explain 15 / 10 %, conclude 7 / 12 %.

## The rivals (held-out kappa against the agreed labels)

Agreed labels: 159 paragraphs (zones), 284 sentences (moves). Position, area, length and EP-52 scores are
predicted in 5 folds by document; heading and document are leave-one-item-out majorities within the item's own
section or document.

| Rival | Zones kappa | Kz beyond it | Moves kappa | Km beyond it |
| --- | --- | --- | --- | --- |
| position | −0.03 [−0.09, 0.05] | yes | −0.05 [−0.16, 0.07] | yes |
| area | −0.08 [−0.17, 0.04] | yes | 0.07 [−0.08, 0.23] | yes |
| length | −0.09 [−0.16, −0.01] | yes | −0.10 [−0.20, −0.02] | yes |
| EP-52 scores | 0.04 [−0.05, 0.16] | yes | 0.29 [0.18, 0.37] | **no** (+0.01 [−0.08, 0.11]) |
| heading | 0.17 [0.01, 0.28] | yes (+0.35 [0.17, 0.56]) | 0.32 [0.16, 0.42] | **no** (−0.02 [−0.14, 0.13]) |
| document | 0.20 [0.01, 0.34] | yes (+0.31 [0.11, 0.57]) | 0.30 [0.14, 0.40] | **no** (−0.01 [−0.10, 0.14]) |

In-sample (not held out) heading and document: zones 0.51 and 0.43, moves 0.43 and 0.37.

## The only-headings check

Does not hold: the agreed zones take 2 or more values in 89 % of the 36 sections counted (part a needs under
25 %), and the heading rival's held-out kappa 0.17 is not within 0.05 of Kz (part b).

## The re-read (MiniMax twice, 10 sections)

- Zones: readable (61 of 61 paragraphs answered in both readings). Re-read kappa 0.78 [0.64, 0.90]; cross-model
  kappa on the same paragraphs 0.59 [0.42, 0.72]. Not unsteady.
- Moves: readable (180 of 180 sentences). Re-read kappa 0.45 [0.36, 0.51]; cross-model 0.30 [0.16, 0.40]. Not
  unsteady.

## The probe line (beside the verdict, does not change it)

- Zones: **probe does not recover**: held-out probe kappa 0.06 [−0.02, 0.14]; best rival document; probe minus
  document −0.14 [−0.28, 0.06].
- Moves: **probe partial**: 0.20 [0.10, 0.28]; best rival heading; probe minus heading −0.12 [−0.25, 0.05].

## The repair

None was due: the trigger lists are empty (no zone under the kappa or share bar) and `read` printed
`"repair": false`; plan null. No `repair` stage was run.

## Stated limits (the record's)

1. Lower document floor: 23 documents (25 drawn), 38 sections; biology, essays and physics rest on one document
   each; document-resampled intervals are wider.
2. Development documents in the main draw: 5 documents, 9 of 40 sections, 49 of 267 paragraphs, 148 of 733
   sentences. The zone list was built from development phrases of other sections of those documents. No split
   by this overlap is given here.
3. MiniMax thinking off against the thinking-on MV-09 reference: Km minus MV-09 is described only.
4. Zone label quality with thinking off is unmeasured (smoke and development only show that zone calls are
   answered).

## Deviations (reported, not repaired)

1. `freeze.json` and `results.json` carry `"row": "MV-15"` (the harness's row label, from the lane that wrote it);
   the run is MV-16's. Labelling only; no figure depends on it.
2. 15 MiniMax replies ran into the 4,096-token reply limit with thinking off (smoke 1, main 13, re-read 1); each
   counted as a failed attempt, as the record says.

No harness file, record or output file was changed after the freeze; every stage ran once (none needed a
resume); no call was made outside the harness.

## Bounds observed

- Times (UTC): freeze 02:45:06; smoke 02:45; dev 02:45 to 02:46; main 02:46:25 to 02:51:03 (under 5 min);
  read 02:51:10 to 02:59:36 (8.5 min, EP-52 refit).
- Peak memory not measured (no timing tool on the host).
- Run under `OMP_NUM_THREADS=2 nice -n 15`.
