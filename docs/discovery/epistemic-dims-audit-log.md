# Audit log: measured epistemic dimensions (EP-07)

LLM-built throughout: the pilot, the audits and every tally below are model work. No expert
judgment and no human labels. Numbers only; no corpus text. Each audit is an independent
strong-model review (D-023, D-014) with the added question "is any agreement figure explained by
shared surface cues or by topic?". Nothing here is a G-01 verdict; thresholds are the operator's.

## Audit 1: pilot R312 (2026-12-04)

Result set: `docs/discovery/epistemic-dims-pilot-r312.md` (PR #808, merge 436d557, head 2c79704),
private outputs of the second frozen run. Auditor: Fable, read-only, own measurements on the
stored vectors; sentence units only. Freeze hashes matched the head; the five sentence-level
headline figures were reproduced exactly.

**Verdict: not yet, close. 5 material, 7 minor.**

Basis of the table: 37,420 body sentences of 65 documents; M = marker score, D = direction score
(BGE-M3, model-written pairs); AUC of D between the named groups; interval = document bootstrap;
"fit" = the auditor's own reading of 20 seeded top-decile and 20 bottom-decile sentences.

| Dimension | Spearman M vs D | AUC high-marker vs marker-free | AUC low-marker vs marker-free (below 0.5 is correct) | AUC high vs low marker (95 %) | Agreement left after document, length, 20 PCs | Agreement, direction from marker-free pairs only | Marker gap closed by deleting markers (high / low) | Fit top / bottom of 20 |
|---|---|---|---|---|---|---|---|---|
| attributed_own | 0.319 | 0.76 | 0.35 | 0.87 (0.84 to 0.89) | 0.25 | 0.20 | 42 % / 44 % | 10 / 17 |
| inferred_observed | 0.260 | 0.68 | 0.32 | 0.84 (0.83 to 0.86) | 0.09 | 0.25 | 30 % / 17 % | 5 / 12 |
| general_particular | 0.466 | 0.62 | 0.23 | 0.84 (0.83 to 0.85) | 0.06 | 0.43 | 48 % / 15 % | 16 / 19 |
| prescriptive_descriptive | 0.285 | 0.90 | 0.51 | 0.90 (0.88 to 0.91) | 0.13 | 0.27 | 59 % / none | 13 / 18 |
| hedged_asserted | 0.307 | 0.82 | 0.59 (wrong side) | 0.76 (0.74 to 0.78) | 0.26 | 0.28 | 66 % / 5 % | 11 / 18 |

### Material findings

1. **inferred_observed is not a distinct measurement.** Its direction agrees better with the
   general_particular markers (0.335) than with its own (0.260); on the corpus its scores
   correlate 0.65 with general_particular scores (the record's direction cosine 0.42 understates
   this); it separates 99 % of the general_particular pairs. The three writers wrote three
   different contrasts (a generalisation against a dated event; "suggests" against first-person
   watching; past-perfect reconstruction against eyewitness narrative), which is the low
   between-writer figure (0.27). Made orthogonal to the general direction it keeps 0.21 agreement
   and AUC 0.70. Weaker, same pattern: the hedged direction separates 90 % of the prescriptive
   pairs, and hedged scores correlate 0.32 to 0.39 with three other dimensions.
2. **Three low poles are not measured.** Descriptive markers score like unmarked text (AUC 0.51);
   boosters score more hedged than unmarked text (0.59); the largest "general" family (universal
   quantifiers, 12.5 % of sentences) sits on the particular side (0.43); "own" is first-person
   pronouns. Bottom deciles are short default sentences (median 13 to 17 words against 24 to 29
   at the top), 94 to 97 % marker-free for prescriptive and hedged.
3. **The headline statistic and its null mislead.** With more than 80 % of units tied at M = 0, a
   Spearman of 0.3 mostly says that sentences with a high-pole marker score higher than unmarked
   ones 7 to 9 times in 10. The published null is a mean of absolute values (signed means −0.003
   to 0.037); random directions already give 0.03 to 0.11; shuffled directions keep 0.10 to 0.19
   cosine with the real one. The null is a floor, not chance, and is not to be subtracted.
   "Agreement rises with unit length" is a coverage effect: among marked units it falls for three
   dimensions from sentence to three-sentence window. The unit rule could not separate the unit
   types, because one measure rises and one falls mechanically with length.
4. **Entanglement with the main corpus axes.** 20 principal components explain 92 % of the
   general direction's scores and 71 to 76 % of the others; after removing document, length and
   20 components only attributed and hedged keep their agreement. This is an upper bound on
   confounding (those axes may themselves be epistemic). Document identity alone is mild
   (within-document agreement 0.23 to 0.38; 4 to 17 % of score variance between documents).
5. **The examples rule shows only cases the markers already decided.** Rule-chosen extremes look
   convincing for four dimensions; among marker-free top-decile sentences the auditor judged
   fitting 4 of 12 (attributed), 4 of 19 (inferred), 1 of 8 (hedged), 6 of 10 (prescriptive),
   9 of 11 (general). Three documents hold 51 % of the attributed top decile. One sentence appears
   twice in one example group (17 cross-document duplicate groups exist); conversion debris is
   present.

**On the risk named in R312 (shared surface cues):** shared lexicon words are not the main
explanation. Directions built only from pairs with no marker in either pole have cosine 0.76 to
0.97 with the full ones and keep the agreement; held-out separation with markers deleted from
both poles stays at 0.86 to 1.00; deleting fired markers from 300 corpus sentences per dimension
closes 15 to 66 % of the gap (random deletion about 0). The hedged and prescriptive high poles
are largely word-carried, as expected.

### Minor findings

Attributed agreement is uneven by area (0.01 to 0.38). Direction scores correlate with length up
to 0.41. Held-out 0.95 to 1.00 is a ceiling figure. Pairs are in everyday narrative register, not
the corpus's. Five documents hold 48 % of the sentences. The unit "stability 0.68" is set by one
dimension. The record states nothing false but omits per-pole results, cross-dimension agreement
and corpus-level overlap. From the PR review (review-lens, ready with nits): the null is the mean
of absolute values and the signed mean is not in the record; coherence scales with member count;
`pairs.per_dimension` is the minimum total across writers.

### Stability (D-026 "across models and seeds")

Shown: 20 pair halvings (each half mixes writers, so high by construction) and three writers.
Not shown: a second embedding model, regenerated pairs, paraphrase robustness, more than one
clause-sample seed.

### Operator page

Direction bars are clipped to ±1 while scores reach 3.5; "chance" labels the absolute null;
strength words are applied to a tie-laden Spearman; low-pole groups are shown for poles that are
not measured; the instruction for disagreements is ambiguous. The page tool also refuses the real
results file (clause coherence is `null`).

### Next iteration (EP-09), in order

1. Pairs: a new inferred instruction (same event, tense and person; only the basis of the claim
   changes); corpus-like register; explicit bans on changing person, tense or specificity; two
   seeds per writer; a cross-dimension leakage check in the pair filter.
2. Markers: per-pole scores; remove or repair universal quantifiers and boosters; deduplicate
   sentences.
3. Null: signed shuffled distribution, a random-direction floor, the 5 × 5 marker-by-direction
   matrix.
4. Statistics: per-pole AUC with document intervals and the lowest document or area; marked-only
   agreement for the unit comparison; within-document and per-area figures.
5. Examples rule: seeded marker-free top and bottom decile samples; one per document and area;
   debris and duplicates filtered.
6. Record: the above, and corpus-level overlap.

Not yet: a second embedding model, classifier heads, thresholds, the operator's sanity check.

### For planning

EP-04 can start on the current vectors as method work; topic is defined by document or area
centroids, not top principal components (those would delete general_particular); inferred is
provisional. EP-05 waits (it leans on inferred and the low poles). Candidate G-01 figures for
EP-06, no values proposed: per-pole AUC against marker-free units with the lowest document or
area; lowest between-writer score correlation with regenerated pairs; own-dimension agreement
minus the largest cross-dimension agreement.

Not checked by the audit: clause and window units; a second embedding model; the page rendered
on the real results (the planner did that, below); the tallies are one model reader's judgement
of 200 sentences truncated to 240 characters.

### Planner page check (2026-12-04)

Scratch root, headless Chromium 1194, real `results.json`: `review_dimensions build` refuses the
file (`unit_comparison.rows.coherence: missing or invalid`; clause coherence is `null`). With that
value filled in a scratch copy the page loads at once and shows 5 dimensions, tables, bars and
examples. Not ready for the operator: bare figures, the points under "Operator page" above, and
the group buttons run into the comment label (EP-08).
