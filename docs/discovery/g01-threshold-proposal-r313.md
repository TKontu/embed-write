# G-01 thresholds: a proposal for the operator (EP-06, R313/A53, repaired by R313/A55, 2026-12-05)

**LLM-built proposal, nothing here is decided; the operator confirms or changes each line.**

Written by executor lanes (Claude, R313/A53; repair R313/A55). Every figure is copied from one of three kinds of
source, each named where it is used: a frozen run file, a tracked record, or the private stream audit 3 report
(`output/audit_20261205-3/report.md`, marked "private": a reader of the repository cannot open it). The only new
computation is the level table in section 4 (run `level-table-r313`). Every reading of a sentence quoted here was
made by an LLM, not by the expert. No corpus text appears in this record. G-01's verdict file
(`experiments/results/G-01.md`) is not written: no threshold here is a gate result.

## Words used here

- **Sentence list version N**: the corpus split into sentences, build N. Version 3 has 40,766 kept sentences; older
  figures are on version 2 or 1.
- **The general detector**: general vs particular, only its "general" side. **The attribution detector**: whether a
  sentence attributes a claim to someone (reporting verbs, source phrases, citations, quotations).
- **Marker family**: one word list (for example "habitual adverbs"). **Marked sentence**: a sentence where at least
  one family of the detector fires (word list version 6).
- **Direction and score**: a direction is built from LLM-written example pairs (one sentence on each side, written
  by several LLM "pair writers"); a sentence's score is how far it lies along that direction.
- **Detector**: counts a sentence only where a marker fires and the score agrees (section 4 fixes "agrees").
- **Reference sentences**: sentences with no marker of any dimension, no past auxiliary ("had", "was" + verb) and no
  negation: 17,134 of 40,766 (version 3). The comparison group for the main figure.
- **Separation**: of all pairs (one marked sentence, one reference sentence, same document), the share where the
  marked one has the higher score. 0.50 = no separation, 1.00 = always higher. 0.65 means "higher in 65 of 100
  pairs". The record calls it AUC.
- **Interval**: the range the figure stays in when the documents are drawn again at random (95 %).
- **Surface rival**: a plain cue that could explain the separation instead of the meaning: document, length, past
  tense, negation, first person, quotation marks, share of words like "the" and "a", modal words ("may", "must").
  "Matched or removed": the figure computed again with the cue held equal or its sentences left out.
- **Correlation of order** (Spearman): 1 = two scores put the sentences in the same order, 0 = unrelated order.
- **Undecided variant**: the distinctness rule (T2) is also run in 7 published variations; each says "distinct",
  "not distinct" or "undecided".
- **Provisional**: D-029's word for a detector that passes T1 and T2 while T3 or T4 is not met.

## 1. What G-01 would claim, and what it would not

1. G-01 is judged on two detectors: the general detector and the attribution detector.
2. Nothing is claimed about sentences without a marker.
3. Obligation and hedging stay as word lists (counts) under plain names, outside the G-01 claim.
4. Stance (other vs own) and inferred vs observed are parked for this method.
5. No figure for two- or three-sentence windows is used (the check of D-028 beside them failed).

## 2. Proposed thresholds

Sources: ep32 = run ep32, `docs/discovery/epistemic-rivals-ep32.md`; ep30 = run ep30, private run file
`output/epistemic-dims/ep30/run.json`; ep21 = `docs/discovery/epistemic-dims-pilot-ep21.md`; EP-31 =
`docs/discovery/epistemic-anchor-ep17.md`; page = `docs/discovery/epistemic-page-results-r313.md`; D-029 rule =
`docs/discovery/epistemic-convergence-r313.md` section 2; audit log = `docs/discovery/epistemic-dims-audit-log.md`;
stream audit = the private report named above.

| Figure | General: measured | Attribution: measured | Proposed | Met? |
|---|---|---|---|---|
| T1 separation | 0.726 (0.704 to 0.741) | 0.759 (0.738 to 0.773) | 0.65; interval low end 0.60 | both yes |
| T1 under each rival | lowest 0.706 | lowest 0.714 | 0.60 | both yes |
| T2 distinct | distinct, 1 undecided | distinct, 0 undecided | distinct, at most 1 undecided | both yes; general at the edge |
| Stability, writers | 0.956 / 0.857 | 0.945 / 0.612 | operator decides (Q4) | not judged |
| Stability, batches | 0.877 / 0.759 | 0.812 / 0.533 | operator decides (Q4) | not judged |
| Lowest document | 0.620 | 0.571 | operator decides (Q6) | not judged |
| Lowest area | 0.637 | 0.694 | operator decides (Q6) | not judged |
| Coverage | 3.5 % before | 8.1 % before | reported, no floor | n/a |
| T3 beyond the words | open | fails | D-029 rule | general open, attribution no |
| T4 outside check | not decided | not decided | D-029 rule | neither |

**T1 separation.** Plain meaning: marked sentences score higher than reference sentences of the same document in
about 73 (general) and 76 (attribution) of 100 pairs. Basis: sentence list version 3; 1,443 and 3,296 marked
sentences against the 17,134 reference sentences; LLM-built directions and code; ep32 `run.json`. Reason for the
value: 0.65 and 0.60 are D-029's floors, written in the convergence record when the version-2 figures (0.707 and
0.745) were already known. They sit 0.076 and 0.109 under the measured values; the low ends of the intervals sit
0.104 and 0.138 over 0.60. No record gives a reason why 0.65 marks "stable and consistent"; the only basis is that
D-029 confirmed it.

**T1 under each rival.** Plain meaning: the separation stays at least this high when each surface rival is matched
or removed; the lowest of all forms is shown (general: modal word matched; attribution: length removed). Basis: as
T1, ep32. Reason: D-029's floor, set with the version-2 figures known; it sits 0.106 and 0.114 under the measured
lowest. No reason beyond "inherited from D-029".

**T2 distinct.** Plain meaning: the detector is not another dimension or a surface rival under another name.
Basis: the EP-27 rule as frozen in run ep27, run on version 3 with one reference group and 7 published variants;
LLM-built; ep32. General: 0 variants "not distinct", 1 "undecided" (the variant with all pair writers);
attribution: 7 of 7 distinct. Reason: D-029's rule. Its allowance "at most one undecided" was written when
general's version-2 figure (6 distinct, 1 undecided) was known, and it equals what general shows: general uses
the whole allowance. No reason beyond "inherited from D-029".

**Stability between pair writers.** Plain meaning: directions built from different writers' pairs put the
sentences in the same order. Basis: sentence list version 2; correlation of order between two directions built
from separate pairs, lowest pair of writers; no reference group; ep21. First figure: the two "headline" writers
(the writers used for the judged directions), both of one model family. Second figure: all writers, only pairs of
15 to 30 words (ep21's "all writers, 15 to 30 words" set, the set that matches the judged directions; the
any-length set reads 0.857 and 0.605). Reason: no value is proposed. The working value 0.5 comes from the old
distinctness rule (ep17, ep21), whose record names it as not a G-01 threshold. Against the only figures across
model families it sits just under the attribution detector (0.612). A higher floor on the headline figure would
mostly test one model family against itself. The operator decides (Q4), and whether it is measured on version 3
first (Q5).

**Stability between batches.** Plain meaning: two batches of pairs (each one writer's single generation; any two
batches, from the same writer or not) give the same order. Basis: as above, lowest / median of all compared
batches; headline writers first figure: general 0.877 lowest (median 0.886), attribution 0.812 (0.876); second
figure: all writers, 15 to 30 words: general 0.759 (0.844), attribution 0.533 (0.706); ep21. Reason: the old
rule's working values were "median 0.5 or more and lowest above 0". "Lowest above 0" excludes almost nothing; the
lowest all-writers figure (0.533) sits just over 0.5. No reason beyond the old rule exists. Folded into Q4.

**Lowest document and lowest area.** Plain meaning: the separation in the weakest single document, and in the
weakest subject area. Basis: private ep30 `run.json`; reference: the marker-free sentences of that dimension only
(26,159 general, 37,432 attribution), **not** the T1 reference; only documents (or areas) where both groups hold
at least 30 sentences count (the rule stated in the ep11 and ep15 records for the same code): 15 of 65 documents
for general, 18 of 65 for attribution; 6 and 7 areas. The area figure pools pairs across the documents of an area,
so it is not an inside-document figure like T1. The two lowest-document figures are the same as audit 6 records
for ep21. Beside it, the stream audit (private), with its own code on the T1 groups and documents with 20 or more
sentences in each group: lowest document 0.625 general (23 documents), 0.616 attribution (22), none under 0.60.
Reason: no value is proposed. A document floor of 0.60 on the ep30 reference would fail the attribution detector
(0.571); on the stream audit's count it would pass. No source measures how much a single document's figure varies
by chance, so "reported, no floor" has no measured reason either. The operator decides (Q6).

**Coverage.** Plain meaning: share of the 40,766 kept sentences the detector can fire on. Basis: word list version
6; page run and level-table-r313. General 3.5 % (1,443) with marker alone, 2.8 % (1,141) at the median level;
attribution 8.1 % (3,296), 6.8 % (2,772) at the median level (the level recommended in section 4). Reason: neither
D-026 nor the product's goal fixes a reach; a floor would be arbitrary. It is reported so a reader sees how little
of the text the claim covers.

**T3 agrees beyond the words.** Plain meaning: the top-scoring sentences without any marker read as the side.
D-029 rule: at least 20 of the top fiftieth of marker-free sentences, two in three must read as the side, read by
a reader outside the pair writers' model family or by the operator's sanity check. Reads so far (all LLM): general
8 of 12 (audit 5, version 2, same model family); stream audit (private, version 3): 15 of 20, same model family, so
it does not count. Attribution: 5 of 12 (audit 5, version 2); 3 of 10 twice (audits 3 and 2, version 1, earlier
forms of the direction); stream audit 8 of 20 (version 3). Proposed: D-029's rule, unchanged (Q9). Under D-029 a
detector does not need T3; a score does.

**T4 outside check.** Plain meaning: the score helps, beyond 16 plain surface cues, to predict whether the author
attached a citation or note to the sentence. Basis: sentence list version 2, 4,036 sentences, 258 with a citation
or note, 22 documents; 10 repeated splits ("seed pairs"); LLM-built code, no reader; EP-31. Both detectors read
"not decided" on 10 of 10, and so does the ceiling (the best the full vectors can do) on 10 of 10. D-029: "helps"
at least once passes; "not decided" leaves the detector provisional; "no gain" beside a ceiling that passes parks
it. The anchor code reads a row only where at least 8 of 10 seed pairs agree, which is stricter than D-029's
"helps at least once". With 0 "helps" of 10 both readings give the same answer now. Proposed: Q10.

## 3. What G-01 would read if every recommended answer is confirmed

- **Conditions of the gate:** T1 and T1 under each rival, T2 (both detectors pass now on ep32); the level of
  "agrees" fixed before the run; the marker families as confirmed.
- **Only reported:** coverage; T3 and T4 (D-029 lets a detector ship with them open, with one exception: "no
  gain" on T4 beside a ceiling that passes parks the detector); stability and the lowest document and area unless
  the operator sets a floor in Q4 or Q6.
- **Not covered here:** the structure check, which architecture names as G-01 evidence. D-029 bounds it to one run
  on real scores for the two detectors, read once; this proposal sets no threshold for it.
- With T3 open (general) or failed (attribution) and T4 "not decided", both stay **provisional detectors** under
  D-029, whatever the gate run reads.
- Whether the gate run may read "passed" for two provisional detectors, or only once T3 and T4 are met, is Q12.
  D-029 defines the outcomes per dimension but not the gate; architecture G-01 asks for "stable, consistent
  measurability across the corpus" with thresholds confirmed before the run. Neither settles it.

## 4. The level of "the direction agrees"

Stream audit 3 (finding 3, private) found that no code or record fixes this level. Run `level-table-r313`
(`experiments/epistemic_level_table.py`): the four candidate levels, fixed by the planner, were written into the
freeze (sha256 368926c3…, 2026-12-05T12:52:58) before any share was computed. One run, 27 s, peak 223 MB resident,
at most 8,192 vectors held (memory-mapped, read in blocks); sentence texts streamed. Groups, reference and T1
figures were checked equal to ep32's before counting. Candidates: (i) no level, the marker alone; (ii) score at or
above the 25th percentile of the same document's reference sentences (the score a quarter of them stay under);
(iii) at or above their median (half of them under; the provisional level of EP-33); (iv) at or above their 75th
percentile. No marked sentence lies in a document without reference sentences. The median row equals the page's.

Removed of marked (share). A sentence can carry more than one family, so the family rows add up to more than the
total.

| Detector, family | Marked | (i) none | (ii) 25th | (iii) median | (iv) 75th |
|---|---:|---:|---:|---:|---:|
| General, all | 1,443 | 0 | 103 (7.1 %) | 302 (20.9 %) | 648 (44.9 %) |
| bare plural subject | 509 | 0 | 13 (2.6 %) | 47 (9.2 %) | 137 (26.9 %) |
| indefinite subject | 172 | 0 | 35 (20.3 %) | 68 (39.5 %) | 113 (65.7 %) |
| habitual adverbs | 571 | 0 | 20 (3.5 %) | 101 (17.7 %) | 258 (45.2 %) |
| restrictive "when" | 245 | 0 | 35 (14.3 %) | 89 (36.3 %) | 154 (62.9 %) |
| Attribution, all | 3,296 | 0 | 120 (3.6 %) | 524 (15.9 %) | 1,296 (39.3 %) |
| reporting verbs | 1,896 | 0 | 47 (2.5 %) | 238 (12.6 %) | 665 (35.1 %) |
| source phrases | 293 | 0 | 22 (7.5 %) | 75 (25.6 %) | 146 (49.8 %) |
| citations | 668 | 0 | 33 (4.9 %) | 149 (22.3 %) | 318 (47.6 %) |
| quotations | 874 | 0 | 21 (2.4 %) | 91 (10.4 %) | 271 (31.0 %) |
| Coverage after, general | 40,766 kept | 3.5 % | 3.3 % | 2.8 % | 2.0 % |
| Coverage after, attribution | 40,766 kept | 8.1 % | 7.8 % | 6.8 % | 4.9 % |

**What LLM readers found at the median level** (counts only; LLM readers, none of them the expert):

- Stream audit 3 (private; two Fable readers, Claude, blind; its own groups, 299 of 1,426 general and 520 of 3,283
  attribution removed at the median). Its packets drew 30 sentences per marker family, from sentences marked by
  that family alone, and count only items both readers agreed on; the report says pooled counts are **not corpus
  rates**. Kept by the median against removed: general 69 of 83 kept read as general, against 26 of 37 removed;
  attribution 77 of 102 kept read as attribution, against 9 of 18 removed.
- Same report, separation of sentences marked by one family alone (its own code): the two general families the
  median cuts most read 0.531 (indefinite subject) and 0.601 (restrictive "when"); both read as general as often
  as the others (25 and 23 of 30).
- Page audits of EP-33 (three LLM readers), the "disagrees" groups: general 4 to 5 of 6 read as general,
  attribution 1 to 3 of 6; the "agrees" groups: general 11 of 12, attribution 10 of 12.
- No reader has read sentences at or near the 25th percentile.

**Proposal and reason.**

- **General: the operator's sanity check on the page decides between (i) marker alone and (iii) median.** At the
  median, the removed sentences read as general less often than the kept ones, but still often; so the median
  separates somewhat and also removes many sentences that read as general. The two most-cut families are the ones
  whose own separation is weakest. (ii) is an untested middle: it removes 7.1 %, close to marker alone, and no read
  shows whether what it removes is false. The evidence does not choose between (i) and (iii).
- **Attribution: (iii) the median.** The removed sentences read as attribution about half the time (9 of 18; 1 to
  3 of 6) against three in four kept (77 of 102; 10 of 12): the median does filtering work. It removes 15.9 %; by
  count most come from reporting verbs (238 of 524), by share from source phrases (25.6 %) and citations (22.3 %).
  (ii) removes 3.6 %, close to marker alone, as for general; (iv) removes 39.3 %, beyond what the reads cover.
- The argument is the same for both: a level is worth its cost where removed sentences read clearly worse than
  kept ones. For attribution the gap is wide; for general it is narrower and the reads are few.

**What follows and what does not.** It follows that for general the median removes sentences readers still read
as general. It does not follow that any level removes only false cases, nor that the reads would hold on a larger
sample (37 and 18 items; 6 and 6). No reader in these lanes read anything.

## 5. Marker families

**Attribution.** Citations: the frozen read of EP-34 (`docs/discovery/epistemic-citation-family-r313.md`; two
D-019 trial models, LLM readers) reads "not decided": its citation rate is 66 of 85 agreed items (0.776), but its
reporting-verb control read only 16 of 26 (0.615), under the 0.70 floor, so the rule gives no reading. The stream
audit (private, Claude readers) read citations 12 of 30. The two reads conflict. A third, earlier read is in the
family table of the ep21 record ("Every marker family of lexicon 6"; one LLM reader, who also wrote the patterns):
citations 21 right, 4 wrong, 5 unclear of 30 (0.70, sentence list version 1); reporting verbs 35 right of 50 (0.70,
version 2); source phrases 0.73 (version 1); quotations 0.82 (version 2). Taking the family out moves the
T1 figure by under 0.01 (0.759 as frozen; 0.767 without citation-only sentences; 0.765 without any citation-marked
sentence; EP-34 record). Reporting verbs: 16 of 26 in EP-34's control against 22 of 30 in the stream audit. A read
that would settle both: one blind read by readers outside the pair writers' model family, with its sample size and
decision rule frozen before any label. EP-34 used 100 citation items; no record gives a reason for a particular
size, so it is the operator's choice.

**General.** The stream audit (private) read each family 30 times: bare plural subject 26, indefinite subject 25,
restrictive "when" 23, habitual adverbs 21 of 30. Habitual adverbs, the largest family (571), sits exactly at the
0.70 floor in that read. The ep21 family table (the pattern writer's read, an LLM; 30 hits per family, sentence list
version 1) reads them 0.70, 0.77, 0.70 and, for habitual adverbs, 0.83 (25 right of 30). The two reads differ by 2 to 5
of 30 per family, most on bare plural subject (26 against 21), then habitual adverbs (21 against 25); all eight
figures are at or above 0.70.

**Obligation and hedging.** For both, the directions add nothing shown over the words: T2 fails (ep32: not
distinct in 5 and 4 variants), and marker-free top sentences do not read as the side (0 of 8 and 2 of 8, audit 5).
D-029 keeps a word list "under a plain name" only if it passes its precision read (of the sentences a family
fires on, the share that read as the side), 0.70 per family. The ep21 family table holds such a read for every
family of word list version 6. Obligation: modal words of duty 0.83, directive phrases 0.77, imperatives 0.90.
Hedging: adverbs of likelihood 0.77, appearance verbs 0.90, hedging modals 0.73. All six are at or above 0.70.
Limits: these figures are by one LLM reader, who also wrote the patterns; 30 hits per family; read on sentence list
version 1 or 2, none on version 3. The audit log holds smaller reads by LLM auditors (12 hits per family, not
blind; audits 3 and 4) for five of the six families; hedging modals has no read other than the pattern writer's.
No reader outside the model family and no expert has read them.

## 6. What the operator is asked to decide

One decision each. "Confirm" or "change"; the recommendation is given, or "no recommendation" where the evidence
does not carry one.

1. **Two detectors only.** G-01 is judged on the general and attribution detectors; obligation and hedging stay
   as word lists outside the claim, each kept only after a precision read of 0.70 per family (D-029). All six
   families read at or above 0.70, by the LLM that wrote the patterns, on sentence list version 1 or 2; none is
   read on version 3, by a reader outside the model family or by the expert (section 5). **Recommended: confirm** (D-029's current reading).
2. **T1 floors.** 0.65 with the interval's low end at 0.60; 0.60 under each rival. **Recommended: confirm**, knowing
   they were set with version-2 figures known and have no reason beyond D-029.
3. **T2.** EP-27 rule as frozen, no variant "not distinct", at most one "undecided" (general uses it).
   **Recommended: confirm** as D-029 has it, knowing the allowance equals what general shows.
4. **Stability threshold.** Options: report only; or a floor (0.5, the old working value, never meant for G-01).
   **No recommendation: the operator decides.**
5. **Stability on version 3.** Must stability be measured on sentence list version 3 before the gate run (a new
   run)? **Recommended: yes**: architecture names stability as G-01 evidence and the only figures are version 2.
6. **Lowest document and area.** Options: a floor of 0.60 (the attribution detector would fail on the ep30
   reference, 0.571), or reported with no floor (no measured reason either way). **No recommendation: the operator
   decides.**
7. **Level of "agrees".** General: the operator's sanity check decides between marker alone and the median ((ii)
   is an untested middle close to marker alone). Attribution: the median. **Recommended: confirm.**
8. **Attribution families.** Keep all four, citations included; reporting verbs stay open with the two conflicting
   reads named in section 5. **Recommended: keep citations** (the reads conflict, the one read under a frozen rule
   gives no reading, and taking them out moves T1 by under 0.01). **Whether to commission one more read on reporting verbs and citations, and its size:
   no recommendation, the operator decides.**
9. **General families.** Keep all four. Three of them sit exactly at the 0.70 floor (21 of 30) in one of the two
   LLM reads: habitual adverbs in the stream audit; bare plural subject and restrictive "when" in the ep21 table.
   None is under it. **Recommended: confirm.**
10. **T3.** D-029's rule: at least 20 marker-free top sentences, two in three, by a reader outside the pair
    writers' model family or the operator. **Recommended: confirm.**
11. **T4 reading rule.** D-029's wording ("helps" at least once; "not decided" leaves provisional; "no gain"
    beside a passing ceiling parks it), or the code's stricter 8 of 10 seed pairs. Same answer now. **No
    recommendation: the operator decides.**
12. **Gate reading.** May the gate run read "passed" with two provisional detectors, or only when T3 and T4 are
    met? D-029 and architecture G-01 do not settle it. **No recommendation: the operator decides.**

## What this does not show

- That either detector measures what its name says beyond these figures: every reading is by LLMs, mostly of the
  same model family as the pair writers, and no expert has read a sentence.
- Stability on version 3: the stability rows are from version 2 (ep21); none were computed here.
- That any level removes only false cases (section 4).
- That the T4 outcome would change under either reading rule; it says nothing about support itself.
- That G-01 has passed: no gate run exists, and `experiments/results/G-01.md` is not written.
- Window units, a second embedding model, and the "particular" side of general.

## Command and artefacts

`python -m experiments.epistemic_level_table freeze|run --root <private output> --out <private output>/epistemic-dims/level-table-r313`
(caller: its own command line; unwired by design, row EP-06). Private outputs: `freeze.json` (sha256 368926c3…),
`table.json` (sha256 fef255e6…), `run.log`. Tests: `tests/test_epistemic_level_table.py` (synthetic data).

## Audit and repair

Code review and Fable audit (LLM auditor, not expert) at head a11fefe: code sound; record "not yet", 4 material
(M1 to M4), 14 minor, plus L1 to L5 from the code review. All figures, the freeze and the level table were checked
true. Repair R313/A55: plain-words list and a 5-column table with one paragraph per row (M4); for every threshold,
whether it was set with the value known, how far under it sits, and its only basis (M2); stability uses the 15 to
30 word all-writers set (L1); document and area name the private run file, reference and counting rule (L2); T3
reads named with their audits and versions (L3); kept against removed reads and family separations quoted, general
left to the operator's sanity check (M1); section 3 and twelve one-decision questions (M3); minors 1 to 14, L4 and
L5 ("four of ten runs" removed: no source states it). Not changed: the code, the level table, any figure. No new
run, freeze, computation or read.

Fable audit 2 at head 4de572b: "not yet", 1 material, 11 minor; all new figures checked true. Material: the record
said no complete precision read per family existed for the two word lists; the ep21 record holds one for every
family. Planner repair (Claude, document only, figures copied from that record): section 5 and question 1 now
carry those reads with their limits, question 9 the floor cases, question 8 a reason; section 3 names the T4
exception and the structure check. Fable audit 3 at head d3c7fed: "not yet", 2 material, both sentences the
planner repair had added: it said no reader but the pattern writer had read the word-list families (LLM auditors
read five of the six, 12 hits each), and that the two general reads differ most on habitual adverbs (it is bare
plural subject). Both corrected by the planner, with questions 1, 8 and 9 reworded to match. Minors left as they
are (D-029, the loop stops polishing): Q4 and Q6 do not say which figure or reference a floor would sit on; Q7
holds both detectors; some terms keep their record names (EP-27 rule, top fiftieth, full vectors).
