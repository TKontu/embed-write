# Page results from the frozen version-3 runs (EP-33, R313/A49, 2026-12-05)

**LLM-built. No expert judgment.** Every figure below was built by language models and code; the read in section 5 is
by a Claude evaluator, not the expert. Counts only: no corpus sentence, heading, title, document id or file name.

Disposition of stream audit 3, findings 1 and 2 (with 3, 5 and 6 as context). The operator page now has a results
file from the runs whose figures it shows. The page itself is not published by this lane (D-023): it stays offline
until the audit and the loop manager's check.

## 1. What was run

All commands under `nice -n 15`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`, in the foreground, with
`/work/embed-write/.venv/bin/python`. `ROOT` = the private output folder; `OUT` = `ROOT/epistemic-dims/page-r313/`
(gitignored).

| Step | Command | Time (UTC) | Result |
|---|---|---|---|
| Premises | own script: freeze hashes, ep32 inputs, T1 to three places, vector rows | before 11:25 | all hold (section 2) |
| Freeze | `python -m experiments.epistemic_page_results freeze --root ROOT --out OUT` | 11:25:45 | `freeze.json` SHA-256 `c35832cd1c3ab9ebe6997af1293b9b4b3344e036496d0577e03aac3c948b1efb`; level and seed inside |
| Write (once) | `python -m experiments.epistemic_page_results write --root ROOT --out OUT` | 11:25:52 to 11:26:34 | 40 s, peak RSS 222 MB, at most 8,192 vector rows held; `results.json` SHA-256 `8bc3ef811bdbc738254d27a33ea5ce172d358464d9c9578c2cceb9c0400b379a` |
| Build | `python -m service.review_dimensions build --root SCRATCH --page … --results …` | 11:26 to 11:28 | real file: 2 dimensions; tracked v3 example: 2; tracked v2 example: 6. `SCRATCH` is a temporary folder outside the repository, not the live review root; no server was touched |

The write refuses unless its own marked groups, reference group and point T1 figure equal those of ep32 (group sizes,
reference size, AUC to 0.0005). It passed: the groups and scores are those of ep32.

## 2. Premises (all hold)

- `run.json` of ep30 and ep32 carry the hash of their freeze: ep30 `7fb62d60aad21d3c22d710256d47ad6b3f1fdae39a7f2b9f6907c88629409a83`,
  ep32 `8378fd4dc5ddcaa2b9b00760054db06953102b37ce57af1472bcc153117ce42e`. All nine inputs of the ep32 freeze hash to the
  stored files; the ep30 vectors, unit files, frame and pair vectors hash to the ep30 freeze.
- Code drift against the freezes: one file, `experiments/epistemic_rivals.py`, already at base (commit e631b3a, the
  table printer, after the ep32 run; recorded with EP-32). This lane changes no frozen file.
- T1 raw in ep32: 0.726 (general) and 0.759 (frame) to three places.
- Version-3 sentence vectors: 40,791 rows, one per frame unit (40,791 frame lines, 40,791 sentence units).
- Marked counts computed here equal the ep32 group sizes: 1,443 (general, high) and 3,296 (frame); reference 17,134.

## 3. Figures shown (copied, never recomputed)

Basis for every T1 figure: per dimension, the high marked group (lexicon 6) against one marker-free reference of
17,134 kept sentences, on the dimension's direction (ep17 pairs, selection ep21), AUC with pairs only inside one
document; interval 2.5 to 97.5 percentiles over document resamples. 65 documents, 40,791 sentences, 40,766 after exact
duplicates, frame version 3, lexicon 6. Built by: LLM-built, no expert judgment.

| Dimension | T1 raw (interval), n | Lowest under a rival | T2 | T3 | T4 | Outcome | Source |
|---|---|---|---|---|---|---|---|
| General vs particular (high pole) | 0.726 (0.704 to 0.741), 1,443 | 0.706, modal word (matched) | pass: distinct; 1 variant undecided | open | open (EP-31 running) | detector, provisional | ep32 `run.json` (T1, T2); tracked input (T3, T4) |
| Attribution frame | 0.759 (0.738 to 0.773), 3,296 | 0.714, length (removed) | pass: distinct in 7 of 7 | failed, as recorded | open (EP-31 running) | detector, provisional | same |
| Obligation wording (word list) | 0.689 (0.660 to 0.714), 912 | not shown | fail: not distinct | – | – | marker score only, outside the G-01 claim | ep32 |
| Hedging wording (word list) | 0.791 (0.764 to 0.834), 1,707 | not shown | fail: not distinct | – | – | marker score only, outside the G-01 claim | ep32 |
| Stance; inferred vs observed | no figure | | | | | parked | – |

T3 and T4 come from the tracked file `experiments/data/epistemic_page_tests_v3.json`. No window figure appears
anywhere: the D-028 check beside them failed in ep30 (16 of 24 material).

## 4. What the detectors fire on, and the provisional level

Coverage (kept sentences, 40,766): a marker of the dimension, either pole: general 12.5 %, frame 8.2 %; a marker of any
of the six dimensions: 25.9 %.

**Level (provisional, to be confirmed or changed in EP-06), fixed in the freeze before any example was drawn:** the
direction agrees when the sentence's score is at or above the median score of the marker-free reference sentences of
the same document. No marked sentence sat in a document without a level (0 for both).

| Dimension | Family | Marked sentences | The level removes |
|---|---|---|---|
| General | bare plural subject | 509 | 47 (9.2 %) |
| General | indefinite subject | 172 | 68 (39.5 %) |
| General | habitual adverbs | 571 | 101 (17.7 %) |
| General | restrictive "when" | 245 | 89 (36.3 %) |
| General | all marked | 1,443 | 302 (20.9 %) |
| Frame | reporting verbs | 1,896 | 238 (12.6 %) |
| Frame | source phrases | 293 | 75 (25.6 %) |
| Frame | citations | 668 | 149 (22.3 %) |
| Frame | quotations | 874 | 91 (10.4 %) |
| Frame | all marked | 3,296 | 524 (15.9 %) |

A sentence can carry several families, so the family rows do not add up to the "all" row. Example candidates
(neither debris nor non-sentence): general 1,027 agree, 268 disagree; frame 2,438 agree, 441 disagree.

## 5. Examples and the read

Sample (rule and seed in the freeze and the file): seed 20261206; per dimension 12 where a marker fires and the direction
agrees and 6 where it disagrees; seeded random order, rounds over the high-pole families, at most 2 per document, no
sentence twice on the page; no score enters the order (not the extremes). Families drawn: general agrees 3 per family,
disagrees 2, 2, 1, 1; frame agrees reporting verbs 4, source phrases 3, citations 3, quotations 5 (a sentence may
carry two), disagrees 2, 2, 1, 1. No marker-free group is kept.

Read once, after the build, from the built page data; the sample was not changed after reading. Claude evaluator,
not expert; one reader, of the same model family as the pair writers.

| Group | Read as the high pole | Not | Unsure |
|---|---|---|---|
| General, agrees (detector's set) | 11 of 12 | 1 | 0 |
| General, disagrees | 5 of 6 | 1 | 0 |
| Frame, agrees (detector's set) | 10 of 12 | 2 | 0 |
| Frame, disagrees | 2 of 6 | 3 | 1 |

What could mislead the operator:

- In the general "disagrees" group 5 of 6 still read as general: the provisional level removes true cases (as audit 3,
  finding 3 found). The page says this group lies outside the detector's set; the level is EP-06's to settle.
- Both frame misses in the detector's set are "according to" hits of the source-phrase family alone that are not
  attribution; two of the three "no" in the frame "disagrees" group are the same kind. The citation family hits once on
  a bare reference in "disagrees" (read unsure).
- One frame example shows conversion debris from the source (broken bracket, odd capitals inside a quoted transcript).
- The marker words line shows the family id with underscores (for example `bare_plural_subject: …`).

## 6. The page (results version 3)

`service/review_dimensions.py` accepts version 3 (`validate_v3`; versions 1 and 2 unchanged; any other version
refused): basis with both runs and freeze hashes, frame version, lexicon, documents, sentences and "LLM-built"; the
level, which must be marked provisional; the sample rule and seed; per dimension T1 to T4, the outcome (detector or
score only, consistent with the tests), what it fires on and what the level removes, and examples in two groups
("agrees", "disagrees"; the kind must match score and level). Unknown fields, non-finite numbers, a repeated sentence,
"pole measured", a third dimension or a window field are refused. The renderer shows the level with EP-06 named, the
tests table, the family tables, the word lists and the parked dimensions, and drops the version 1 and 2 reading aids
on a version-3 page. Tracked synthetic example: `experiments/data/epistemic_results_v3_example.json`.

## 7. What this does not show

- Whether a marked sentence is the pole in general: the read is 36 sentences by one Claude reader. T3 stays open
  (general) and failed (frame); T4 is open for both.
- Whether the median level is the right one; it is provisional (EP-06).
- Any sentence without a marker, any window figure, any figure for obligation and hedging beyond ep32's T1 and T2,
  any figure for stance or inferred vs observed.
- The page has not been shown to the operator or checked by the loop manager; it is not published.
