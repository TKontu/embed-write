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

Basis for every T1 figure: per dimension, the high marked group (lexicon 6) against one reference of 17,134 kept
sentences (marker-free, and also without a past auxiliary or a negation; the page names this in the T1 cell), on the dimension's direction (ep17 pairs, selection ep21), AUC with pairs only inside one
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

What the detector can fire on (kept sentences, 40,766): the high-pole marked group, general 1,443 (3.5 %), 1,141
(2.8 %) after the provisional level; frame 3,296 (8.1 %), 2,772 (6.8 %) after the level. For comparison only: a
marker of the dimension on either pole, general 12.5 %, frame 8.2 %; a marker of any of the six dimensions 25.9 %.
The page computes the detector's shares in the renderer from fields of the file (marked, removed, kept).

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
agrees and 6 where it disagrees; seeded random order, rounds over the high-pole families, at most 2 per document within each
group (the cap holds per group only: one document supplies 3 examples in general, 4 in frame and 5 on the page; the 36
examples come from 22 documents; audit 1 counts, the file carries no document id), no sentence twice on the page; no score enters the order (not the extremes). Families drawn: general agrees 3 per family,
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
- Conversion debris from the source is in two frame "agrees" examples (in the context of both, in the text of one),
  with lesser slips in 12 more examples, 2 of them in the sentence text (counted in the second write's read, section 10;
  first given here as one example, then as three after audit 1; audit 2 counted about eight with one in a sentence text).
- The marker words line showed the family id with underscores; repaired on the page (section 8).

## 6. The page (results version 3)

`service/review_dimensions.py` accepts version 3 (`validate_v3`; versions 1 and 2 unchanged; any other version
refused): basis with both runs and freeze hashes, frame version, lexicon, documents, sentences and "LLM-built"; the
level, which must be marked provisional; the sample rule and seed; per dimension T1 to T4, the outcome (detector or
score only, consistent with the tests), what it fires on and what the level removes, and examples in two groups
("agrees", "disagrees"; the kind must match score and level). Unknown fields, non-finite numbers, a repeated sentence,
"pole measured", a third dimension or a window field are refused. The renderer shows the level with EP-06 named, the
tests table, the family tables, the word lists and the parked dimensions, and drops the version 1 and 2 reading aids
on a version-3 page. Tracked synthetic example: `experiments/data/epistemic_results_v3_example.json`.

## 7. Residuals

- `write` copies the ep30 and ep32 freeze hashes into the file without asserting them against the stored freeze files
  (audit 1 checked them equal). Example kinds are decided before the scores are rounded to 4 places. Both are review
  nits in `experiments/epistemic_page_results.py`, which is inside the page freeze and is not changed.
- The level rule and two caveats are file text and say "marker-free reference"; the reference also excludes sentences
  with a past auxiliary or a negation. The page states the full definition in the T1 cell; the file is not rewritten.
- Corpus sentences shown on the page keep their conversion debris (a stray " ." and an underscore in three card texts);
  the examples are not changed.

## 8. Audit 1 and repair (R313/A51)

Audit 1 (strong model, LLM-built) at head 86fd2d1: "not yet, 3 material"; code review: "needs-fix". Every figure, the
freeze order and the sample were confirmed. No new freeze, no second write; `results.json` is byte-identical
(SHA-256 `8bc3ef81…379a` before and after) and is accepted by the repaired builder.

- M1, per-document cap: the page and section 5 now say "at most 2 per document within each group (a document can
  appear in several groups)" and give 3, 4 and 5 examples from one document (general, frame, page) and 22 documents
  for 36 examples.
- M2, coverage: the page leads with the detector's own share (general 1,443, 3.5 %; 1,141, 2.8 % after the level;
  frame 3,296, 8.1 %; 2,772, 6.8 %), computed in the renderer; either-pole and any-dimension coverage follow "for
  comparison". Section 4 mirrors it.
- M3, broken cell text: version-3 tables render verbatim (versions 1 and 2 unchanged), so the four cells read
  "outside the G-01 claim" and "still running (EP-31)."; the doubled level note is gone. A render test on the tracked
  example refuses any double space, " .", empty parenthesis or underscore in any rendered text.
- Validator (code review): `validate_v3` now refuses a removal share that does not equal round(removed / marked, 4),
  an "all" marked count or family marked counts that differ between the two tables, a T1 figure outside its interval
  (also for word lists), kept above sentences, marked above kept, kept unlike the basis, T1 n unlike marked, and runs
  other than two distinct runs. One refusal test each (12). The real file passes all of them.
- Minors (page only): one plain line defines "Separation" in place of the version-2 reading paragraph; family names in
  plain words; word-list figures labelled "separation on the learned direction (not used)"; thousands separators;
  "1 variant" / "n variants"; the sample shown as seed, group sizes and one sentence (the full rule stays in the file
  and section 5); a half-line gloss for EP-06, the source runs, lexicon 6 and frame version 3; one line under the
  "disagrees" group; page title "Epistemic dimensions: two provisional detectors" set by the renderer for version 3.

## 9. What this does not show

- Whether a marked sentence is the pole in general: the read is 36 sentences by one Claude reader. T3 stays open
  (general) and failed (frame); T4 is open for both.
- Whether the median level is the right one; it is provisional (EP-06).
- Any sentence without a marker, any window figure, any figure for obligation and hedging beyond ep32's T1 and T2,
  any figure for stance or inferred vs observed.
- The page has not been shown to the operator or checked by the loop manager; it is not published.

## 10. Second write (EP-35, R313/A52)

**LLM-built. No expert judgment.** One new freeze and one write of a second file, private under
`ROOT/epistemic-dims/page-r313-2/`, because EP-31 has ended and the first file said in both T4 cells that it was still
running. The first folder `page-r313/` is unchanged: `results.json` SHA-256 `8bc3ef81…379a`, `freeze.json` `c35832cd…1efb`
before and after.

| Step | Command | Time (UTC) | Result |
|---|---|---|---|
| Premises | own script: first file hash, builder at base, first freeze inputs and code | before 12:50 | all hold: file accepted (2 dimensions); all 13 inputs and all 6 code files hash to `c35832cd`; EP-31 record gives 10 of 10 "not decided" for both |
| Code | tests first (9 new or changed, seen failing), then code; commit `c26b050` | 12:53 | 47 module and page tests OK |
| Freeze | `python -m experiments.epistemic_page_results freeze --root ROOT --out ROOT/epistemic-dims/page-r313-2` | 12:53:45 | `freeze.json` SHA-256 `4da9fe2c07212bfcc677baeffda999b73cb6308beaa6f1f532810df8f147079e` |
| Write (once) | `python -m experiments.epistemic_page_results write --root ROOT --out ROOT/epistemic-dims/page-r313-2` | 12:53:45 to 12:54:12 | 27 s, peak RSS 224 MB, at most 8,192 vector rows held; "groups and scores are those of ep32"; `results.json` SHA-256 `184443dba1e9eba9c8a66f77d099552eb2d5cffc1d4a2da56cf12edb6b345dde` |
| Build | `python -m service.review_dimensions build --root SCRATCH …` for the new file, the first file, the tracked v3 and v2 examples | 12:55 | 2, 2, 2 and 6 dimensions. `SCRATCH` under `/tmp`, not the live review root; no server touched |

**Freezes and the module.** The first freeze (`c35832cd`) holds the hash of `experiments/epistemic_page_results.py` as
committed in `ef3c5ec` (merged by `e3a5066`). From commit `c26b050` on, the tracked module and its T3/T4 input no longer
match the first freeze; the second freeze (`4da9fe2c`) holds their new hashes. No file hashed in the ep30 or ep32 freezes
changed.

**Results version 4.** The smaller change: version 4 is version 3 with "not decided" allowed for T3 and T4
(`validate_v3` takes both; `V4_TESTS`). A version-3 file with "not decided" is refused, so the first file keeps its exact
meaning, and the page lines e. to g. are switched on by the version alone, with no new field. Versions 1 to 3 render
unchanged: the first file, the tracked v3 example and the tracked v2 example give the same rendered text with the old and
the new renderer.

**What changed against the first file** (a field-by-field comparison; nothing else differs): `version`, `run`,
`basis.page_freeze_sha256`, `level.rule`, `caveats[3]`, both `t4` (state and basis), both `outcome_reason`, the frame `t3`
basis.

- a. T4 for both: state "not decided"; basis as in the packet, figures copied from `epistemic-anchor-ep17.md` at base
  (general: gain over the baseline 0.009 to 0.014, added to the cues 0.001 to 0.002; frame 0.010 to 0.016 and -0.002 to
  0.001; 10 of 10 not decided; the full vectors not decided either), the reading rule (at least 8 of 10 fold-seed pairs on
  the citations-and-notes label; description rows not read); no position figure. The packet's figures equal the record's.
- b. Outcome "detector (provisional)"; reason now "T1 and T2 pass; T3 is open (general) / failed (frame) and T4 is not
  decided, so it is used only where a marker fires and the direction agrees", built from the states.
- c. Frame T3: "read by LLM readers (not the expert)". Corrected by the third write (below): this write also said all
  three reads were "on frame version 2", which is untrue; per the audit log, 5 of 12 is audit 5 (ep17, frame version 2)
  and both 3 of 10 are on frame version 1 (audit 3, ep15; audit 2, r313, the older direction).
- d. Level rule and the separation caveat give the reference in full (marker-free and without a past auxiliary or a
  negation). Only one caveat said "marker-free"; section 7's "two caveats" was one caveat and the level rule.
- e. Intro "Two separate measurements" (version 4 only).
- f. "Example text is shown as converted from the source documents; conversion slips are left as they are." above the
  example groups of each dimension (version 4 only).
- g. Version 4: no "-0.000" (one score in the first file printed it); "Check the high pole — …" and "High pole — … · Low
  pole — …" in place of the double colons; T1 "passed (floor 0.65; at least 0.60 with each rival matched or removed)".
  The validator refuses a file with zero kept sentences (versions 3 and 4).

**Same sample.** The 36 examples of the two files compared by SHA-256 of text, both contexts, and by score, level,
families and marker hits, in order: 36 of 36 identical, groups 12, 6, 12, 6. Candidates unchanged (general 1,027 and 268,
frame 2,438 and 441).

**Read of the rendered new page** (every cell, note and all 36 examples; Claude evaluator, not expert):

| Group | Read as the high pole | Not | Unsure |
|---|---|---|---|
| General, agrees | 11 of 12 | 1 | 0 |
| General, disagrees | 5 of 6 | 1 | 0 |
| Frame, agrees | 10 of 12 | 2 | 0 |
| Frame, disagrees | 2 of 6 | 3 | 1 |

Nothing untrue or stale found in the cells and notes; the T4 cells agree with the EP-31 record. Conversion debris: heavy in
2 frame "agrees" examples (context of both, text of one), lesser slips in 12 more (footnote or page numbers, formula markup,
misspellings, a split parenthesis), 3 of them in the sentence text (corrected from 2 by the third write: frame
"agrees" 9 and 10, frame "disagrees" 4).

**Unit gate** at `c26b050`: 3,078 tests OK, 21 skipped. **Privacy:** counts only here.

**Residuals.**
- The marker words line still reads "family: words" after "Marker words:" (a double colon not in the list; versions 3 and 4).
- The T4 cell keeps terms a non-statistician may not know ("fold-seed pairs", "baseline") and names D-029 and EP-31 verbatim.
- Section 7's two module nits (freeze hashes copied without assertion; kinds decided before rounding) are not repaired.
- The page is not published (D-023); the audit and the loop manager's check follow.

### Third write (EP-35 repair, R313/A54)

**LLM-built. No expert judgment.** Why: the Fable audit of PR #890 at `34cab6c` (not yet, 1 material) found the frame T3
cell untrue: it said all three reads were on frame version 2. Checked in `epistemic-dims-audit-log.md`: 5 of 12 is audit 5
(run ep17, frame version 2); one 3 of 10 is audit 3 (run ep15, 37,401 sentences, frame version 1, ep15 directions); the
other 3 of 10 is audit 2 (run r313, same basis, the older attributed_own direction). The tracked input
`experiments/data/epistemic_page_tests_v3.json` now gives, for `attribution_frame.t3.basis`: "As recorded: read by LLM
readers (not the expert), too few of the top marker-free sentences read as attributed: 5 of 12 on frame version 2, and 3 of
10 twice on frame version 1 with earlier forms of the direction (floor two in three). None of these reads is on frame
version 3." No test pinned the old string; no code changed; results version stays 4.

| Step | Command | Time (UTC) | Result |
|---|---|---|---|
| Freeze | `python -m experiments.epistemic_page_results freeze --root ROOT --out ROOT/epistemic-dims/page-r313-3` | 13:17:35 | `freeze.json` SHA-256 `f271da55d6065f1e75fa1a6f23598fd74890eb5772c3b31547339ed31dcf34a9` |
| Write (once) | `python -m experiments.epistemic_page_results write --root ROOT --out ROOT/epistemic-dims/page-r313-3` | 13:17:38 to 13:18:04 | `results.json` SHA-256 `9219ec8b623dc1423fbc72094661da63f66a7dbb13f61030d44fe90ff618e6eb` |
| Build | `python -m service.review_dimensions build --root SCRATCH --page p3 --results …/page-r313-3/results.json` | 13:18:19 | 2 dimensions; `SCRATCH` under `/tmp`; no server touched |

All under `nice -n 15`, 2 threads, foreground. A first write attempt at 13:17:35 did not start (a missing timing wrapper);
nothing was written by it.

| Write | Freeze SHA-256 | Results SHA-256 |
|---|---|---|
| `page-r313/` (first) | `c35832cd1c3ab9ebe6997af1293b9b4b3344e036496d0577e03aac3c948b1efb` | `8bc3ef811bdbc738254d27a33ea5ce172d358464d9c9578c2cceb9c0400b379a` |
| `page-r313-2/` (second) | `4da9fe2c07212bfcc677baeffda999b73cb6308beaa6f1f532810df8f147079e` | `184443dba1e9eba9c8a66f77d099552eb2d5cffc1d4a2da56cf12edb6b345dde` |
| `page-r313-3/` (third) | `f271da55d6065f1e75fa1a6f23598fd74890eb5772c3b31547339ed31dcf34a9` | `9219ec8b623dc1423fbc72094661da63f66a7dbb13f61030d44fe90ff618e6eb` |

The first two folders are unchanged (hashes taken after the third write).

**Diff proof** (structural, leaf by leaf, second file against third): exactly 2 leaves differ, `basis.page_freeze_sha256`
and `dimensions[1].t3.basis`; `run` is equal. The 36 example records (SHA-256 of each whole record) are identical and in
the same order. The rendered page shows the new frame T3 cell and both outcome lines ("T3 is open and T4 is not decided";
"T3 failed and T4 is not decided").

**`page-r313-3/results.json` is the file the page is to be built from.** The page is not published (D-023).
