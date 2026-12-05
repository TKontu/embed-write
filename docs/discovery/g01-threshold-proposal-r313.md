# G-01 thresholds: a proposal for the operator (EP-06, R313/A53, 2026-12-05)

**LLM-built proposal, nothing here is decided; the operator confirms or changes each line.**

Written by an executor lane (Claude, R313/A53) at main 73305d1. Every figure below is copied from a frozen run or
an audited record and names it; the only new computation is the level table in section 3 (run `level-table-r313`).
Every reading of a sentence quoted here was made by an LLM, not by the expert. No corpus text appears in this
record. G-01's verdict file (`experiments/results/G-01.md`) is not written: no threshold here is a gate result.

Words used throughout:

- **Marked sentence**: a kept sentence where at least one marker family of the dimension's high pole fires
  (lexicon 6). The **detector** counts a sentence where a marker fires and the direction agrees.
- **Reference**: the marker-free sentences without a past auxiliary or a negation, 17,134 of 40,766 kept sentences
  (frame version 3), the one reference group of D-029 and EP-27.
- **Separation (AUC)**: the chance that a marked sentence scores higher on the direction than a reference sentence
  of the same document; 0.5 is no separation, 1.0 full separation.
- Directions are built from LLM-written contrast pairs (ep17 pairs, ep21 selection); all figures are LLM-built.

## 1. What G-01 would claim, and what it would not

1. G-01 is judged on two detectors: general vs particular (high pole, "general") and the attribution frame
   ("frame"); a sentence counts where a marker fires and the direction agrees at the level of section 3.
2. Nothing is claimed about sentences without a marker.
3. Obligation and hedging are word lists (marker scores) under plain names, outside the G-01 claim.
4. Stance (other vs own) and inferred vs observed are parked for this method.
5. No figure for two- or three-sentence windows is used (the D-028 check beside them failed, 16 of 24 material).

## 2. Proposed thresholds

Sources: ep32 = `docs/discovery/epistemic-rivals-ep32.md`, run ep32 (`run.json`, frame version 3); ep30 =
`docs/discovery/epistemic-dims-run-v3.md`, run ep30 (frame version 3); ep21 = `docs/discovery/epistemic-dims-pilot-ep21.md`,
run ep21 (frame version 2); EP-31 = `docs/discovery/epistemic-anchor-ep17.md`; page = `docs/discovery/epistemic-page-results-r313.md`,
run page-r313; convergence = `docs/discovery/epistemic-convergence-r313.md` section 2 (D-029).

| Row | Plain meaning | Basis (population, metric, reference, who built it) | General: measured (run) | Frame: measured (run) | Proposed threshold | Reason | Meets? |
|---|---|---|---|---|---|---|---|
| T1 raw | Marked sentences score higher than plain ones of the same document | Kept sentences, frame v3; AUC inside documents, 95 % document interval; reference 17,134; LLM-built directions and code | 0.726 (0.704 to 0.741), n 1,443 (ep32) | 0.759 (0.738 to 0.773), n 3,296 (ep32) | 0.65 or more, lower end of the interval 0.60 or more | The D-029 floor, already confirmed as the stopping rule; nothing measured since argues for another value | general yes, frame yes |
| T1 lowest under a rival | The same, with each surface rival of the fixed list (document, length, past tense, negation, first person, quotation marks, determiner share, modal word) matched or removed; the lowest of all forms | As T1 raw, one figure per rival and form | 0.706, modal word matched, n 1,442 (ep32) | 0.714, length removed, n 3,296 (ep32) | 0.60 or more | The D-029 floor | general yes, frame yes |
| T2 distinctness | The dimension is not another dimension or a rival under another name | EP-27 rule as frozen in ep27, run on frame v3: margins of own against largest other group, document bootstrap; one reference; 7 published variants; LLM-built | "distinct"; 0 variants "not distinct"; 1 undecided (all writers) (ep32) | "distinct"; 0 not distinct; 0 undecided (ep32) | "distinct" as frozen, no variant "not distinct", at most 1 variant undecided | The D-029 rule. Audit 1's "own minus largest cross-dimension agreement" is what the rule's margins measure | general yes (at the edge: its one allowed undecided is used), frame yes |
| Stability between pair writers | Directions built from different writers' pairs give the same order of sentences | Frame v2 sentences (ep21 judged set, ep17 headline pairs); Spearman of scores under directions from disjoint pairs, lowest pair of writers; no reference; LLM pair writers (the two headline writers are of one model family, audit 5 minor 2) | 0.956 headline writers; 0.857 all writers (ep21) | 0.945 headline writers; 0.605 all writers (ep21) | Lowest between-writer correlation 0.5 or more, reported for headline and all writers | 0.5 is the working value the old distinct rule used (ep17, ep21), named there as not a G-01 threshold; I propose it because no run gives a better-grounded value, and the headline figure is one model family against itself, so a higher floor would mostly test that family's consistency | general yes, frame yes (all writers 0.605 is close) |
| Stability between regenerated pairs | Pairs written again by the same writer give the same order | As above; correlation between two single generations, lowest and median (ep21) | lowest 0.877, median 0.886 headline; all writers 0.800 / 0.886 (ep21) | lowest 0.812, median 0.876 headline; all writers 0.533 / 0.701 (ep21) | Median 0.5 or more and lowest above 0 | The old rule's condition (6), same caveat as the row above | general yes, frame yes |
| Lowest document and area for T1 | The separation in the weakest document or subject area with both groups | Frame v3; AUC inside each document or area holding both groups; reference: marker-free sentences of the dimension (26,159 general, 37,432 frame), not the T1 reference; LLM-built | lowest of 15 documents 0.620; lowest of 6 areas 0.637 (ep30) | lowest of 18 documents 0.571; lowest of 7 areas 0.694 (ep30) | Lowest area 0.60 or more; lowest document reported, no floor | Areas hold enough sentences for the T1 floor to mean the same as overall. A single document holds few marked sentences and no interval is given, so the lowest of 15 or 18 is expected to fall well under the pooled figure by chance alone; a floor on it would test luck | areas: general yes, frame yes; documents: reported (frame 0.571 is under 0.60) |
| Coverage | Share of kept sentences (40,766) the detector can fire on, before and after the level | Frame v3, lexicon 6 high-pole families; LLM-built word lists; counted in the page run and in level-table-r313 | 3.5 % (1,443) before; 2.8 % (1,141) after the median level (page; level-table-r313) | 8.1 % (3,296) before; 6.8 % (2,772) after the median level (page; level-table-r313) | Reported beside every result, no floor | Nothing in D-026 or the product's goal fixes how many sentences a detector must reach; a floor would be arbitrary. The reader needs the figure to see how little of the text the claim covers | not applicable |
| T3 agrees beyond the words | Sentences without any marker that score at the top read as the pole | Top fiftieth of marker-free sentences, at least 20 per dimension, read blind; two in three must read as the pole; a reader outside the pair writers' model family, or the operator's sanity check (convergence section 2) | open: 8 of 12, same model family (audit 5) | fail: 5 of 12, 3 of 10, 3 of 10 (audits 5, 6) | As D-029: at least 20 sentences, 2 in 3, outside reader or the operator | The D-029 rule. Needed only to ship general as a score; a detector does not need T3 | general open, frame fails; both stay detectors |
| T4 outside check | The score adds to plain surface cues in predicting whether the author attached citations or notes | Frame v2 sentences, EP-23 readings on 10 fold-seed pairs with 16 surface cues as rival; citations-and-notes label; LLM-built code, no reader | "not decided" on 10 of 10 (EP-31) | "not decided" on 10 of 10 (EP-31) | A row is read from at least 8 of 10 fold-seed pairs on the citations-and-notes label; description rows never. "Helps" passes, "not decided" leaves the dimension provisional | The 8-of-10 rule is what the anchor code applies (stream audit 3, finding 8); D-029 says "helps at least once". With 0 "helps" of 10, both rules give the same answer now | not met: both detectors stay provisional |

## 3. The level of "the direction agrees"

Stream audit 3 (finding 3) found that no code or record fixes this level. Run `level-table-r313`
(`experiments/epistemic_level_table.py`): the four candidate levels, fixed by the planner, were written into
the freeze (sha256 368926c3…, 2026-12-05T12:52:58) before any share was computed. One run, 27 s, peak 223 MB
resident, at most 8,192 vectors held (memory-mapped, read in blocks); unit texts streamed. Groups, reference and
point T1 figures were checked equal to ep32's before counting. Candidates: (i) no level, the marker alone;
(ii) score at or above the 25th percentile of the same document's reference sentences; (iii) at or above their
median (the provisional level of EP-33); (iv) at or above their 75th percentile. No marked sentence of either
detector lies in a document without reference sentences. The median row equals the page's figures.

Removed of marked (share). A sentence can carry more than one family, so the family rows add up to more than
the total.

| Detector, family | Marked | (i) none | (ii) 25th | (iii) median | (iv) 75th |
|---|---:|---:|---:|---:|---:|
| General, all | 1,443 | 0 | 103 (7.1 %) | 302 (20.9 %) | 648 (44.9 %) |
| bare plural subject | 509 | 0 | 13 (2.6 %) | 47 (9.2 %) | 137 (26.9 %) |
| indefinite subject | 172 | 0 | 35 (20.4 %) | 68 (39.5 %) | 113 (65.7 %) |
| habitual adverbs | 571 | 0 | 20 (3.5 %) | 101 (17.7 %) | 258 (45.2 %) |
| restrictive "when" | 245 | 0 | 35 (14.3 %) | 89 (36.3 %) | 154 (62.9 %) |
| Frame, all | 3,296 | 0 | 120 (3.6 %) | 524 (15.9 %) | 1,296 (39.3 %) |
| reporting verbs | 1,896 | 0 | 47 (2.5 %) | 238 (12.6 %) | 665 (35.1 %) |
| source phrases | 293 | 0 | 22 (7.5 %) | 75 (25.6 %) | 146 (49.8 %) |
| citations | 668 | 0 | 33 (4.9 %) | 149 (22.3 %) | 318 (47.6 %) |
| quotations | 874 | 0 | 21 (2.4 %) | 91 (10.4 %) | 271 (31.0 %) |
| Coverage after, general | 40,766 kept | 3.5 % | 3.3 % | 2.8 % | 2.0 % |
| Coverage after, frame | 40,766 kept | 8.1 % | 7.8 % | 6.8 % | 4.9 % |

**What LLM readers found on sentences the median level removes** (counts only; readers are LLMs, none of them
the expert; the samples are small):

- Stream audit 3 (Claude readers; its own groups, 299 of 1,426 general and 520 of 3,283 frame removed): of 37
  removed general sentences, 26 still read as general; of 18 removed frame sentences, 9 read as attribution.
- Page audits of EP-33 (three LLM readers: executor, auditor, planner), the "disagrees" groups: general 4 to 5
  of 6 read as general; frame 1 to 3 of 6. Beside them, the "agrees" groups: general 11 of 12, frame 10 of 12.

**Proposal and reason.**

- **General: (ii), the 25th percentile.** At the median, about seven in ten of the removed general sentences
  (26 of 37; 4 to 5 of 6) still read as general, close to the rate a marker family must reach to be kept at all
  (0.70). The median therefore throws away mostly true cases: 302 sentences, a fifth of the detector's reach,
  and over a third of two families (indefinite subject 39.5 %, restrictive "when" 36.3 %). The 25th percentile
  keeps the condition D-029 names ("the direction agrees") while removing only the lowest-scoring 103 (7.1 %).
  Costs of the others: (i) removes nothing and makes the direction play no part per sentence, which changes what
  D-029 calls a detector; (iii) the loss above; (iv) removes 44.9 %, two families lose most of their sentences.
- **Frame: (iii), the median.** Here the removed sentences read as attribution about half the time or less
  (9 of 18; 1 to 3 of 6) against 10 of 12 in the kept group, so the median does filtering work. It costs 15.9 %,
  most from source phrases (25.6 %) and citations (22.3 %). Costs: (i) keeps the weaker-reading half; (ii)
  removes 3.6 % and so filters little; (iv) removes 39.3 %, beyond what the reads support.
- **Alternative the operator may prefer:** the operator's sanity check on the page decides between (i) and (iii)
  for each detector.

**What follows and what does not.** It follows that for general the median level costs true cases at a rate
the reads can see. It does not follow that the 25th percentile removes only false cases: no reader has read the
sentences between the 25th percentile and the median, or those under the 25th. It does not follow that the frame
reads would hold on a larger sample (18 and 6 items). No reader in this lane read anything.

## 4. Marker families of the frame (EP-34)

The citation family stays in the frame detector's set: the frozen read of EP-34 reads "not decided"
(`docs/discovery/epistemic-citation-family-r313.md`; two D-019 trial models, LLM readers), and taking the family
out moves the frame's T1 by under 0.01 (0.759 as frozen, 0.767 without citation-only sentences, 0.765 without any
citation-marked sentence; ep32 groups). Open: in that read the reporting-verb control read 16 of 26 as attribution
(0.615), under the 0.70 family floor, on a 30-item control that fails that bar in about four of ten runs by chance
at an expected 0.75; the audit's readers read 22 of 30 for that family. Under the median level the reporting-verb
family loses 12.6 %.

**Proposal:** keep all four families. The further read that would settle it, if the operator wants one: a blind
read of reporting-verb-only sentences with a control of at least 100 items, against the 0.70 floor, with the
decision rule frozen before any label.

## 5. Obligation and hedging (audit 5's open question)

D-026 asks for two measurements that agree. For obligation and hedging the directions add nothing shown over the
marker words: T2 fails for both (ep32: not distinct in 5 and 4 variants), and the marker-free top sentences do not
read as the pole (0 of 8 and 2 of 8, audit 5). D-029's current reading keeps them as marker scores (word lists)
under plain names ("obligation wording", "hedging words"), outside the G-01 claim. This proposal asks the
operator to confirm that G-01 is judged on the two detectors only, and that the two word lists may stay in the
product as named word counts without a G-01 claim behind them.

## 6. What the operator is asked to decide

Each question can be answered "confirm" or "change"; the recommended answer is given.

1. G-01 is judged on two detectors only (general, high pole; the attribution frame); obligation and hedging stay
   as word lists outside the claim; stance and inferred are parked; no window figure. **Recommended: confirm.**
2. T1 floors (0.65 raw with the interval's lower end at 0.60; 0.60 under each rival) and the T2 rule (at most one
   undecided variant) are G-01's figures for separation and distinctness. **Recommended: confirm.** Note: general
   uses its one allowed undecided variant.
3. Stability: lowest between-writer correlation 0.5 or more, and between regenerated pairs median 0.5 or more with
   the lowest above 0, as reported by ep21 on frame version 2 (no frame-version-3 run reports it); lowest area 0.60
   or more; lowest document reported without a floor. **Recommended: confirm.**
4. Coverage is reported beside every result, before and after the level, without a floor. **Recommended: confirm.**
5. The level of "the direction agrees": general at the 25th percentile of the document's reference sentences,
   frame at the median. **Recommended: confirm**; the alternative is that the operator's sanity check on the page
   decides between no level and the median for each detector.
6. The frame keeps all four marker families, the citation family included; the reporting-verb question stays
   open until a larger control is read. **Recommended: confirm.**
7. T3 and T4: T3 is needed only to ship general as a score (at least 20 marker-free top sentences, two in three,
   by an outside reader or the operator); T4 is read by at least 8 of 10 fold-seed pairs on the
   citations-and-notes label; with EP-31's "not decided" on 10 of 10 both detectors stay provisional.
   **Recommended: confirm.**

## What this does not show

- That either detector measures what its name says beyond these figures: every reading is by LLMs, mostly of the
  same model family as the pair writers, and no expert has read a sentence.
- The stability rows are from frame version 2 (ep21) and from pairs of one model family for the headline writers;
  no frame-version-3 run reports them, and they were not computed here.
- That the proposed level for general removes only false cases (see section 3).
- That the T4 outcome would change under the D-029 wording ("helps at least once"): with 0 of 10 "helps" it does
  not; it says nothing about the support question itself.
- That G-01 has passed: no gate run exists, and `experiments/results/G-01.md` is not written.
- Window units, a second embedding model, and the low pole of general.

## Command and artefacts

`python -m experiments.epistemic_level_table freeze|run --root <private output> --out <private output>/epistemic-dims/level-table-r313`
(caller: its own command line; unwired by design, row EP-06). Private outputs: `freeze.json` (sha256 368926c3…),
`table.json` (sha256 fef255e6…), `run.log`. Tests: `tests/test_epistemic_level_table.py` (synthetic data).
