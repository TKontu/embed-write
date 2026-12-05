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
   ones about 6 to 9 times in 10 (AUC 0.62 to 0.90). The published null is a mean of absolute values (signed means −0.003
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

## Stream audit of 2026-12-04 (Fable, read-only, pinned at bbc5b9d): what it adds here

Private report `output/audit_20261204/report.md`; claims register `output/stream_audit/claims.md`
(30 claims, 26 verified, 4 partly). Basis words as in the report: Recorded = the build's own
files, Measured = counted by the audit, Read = Claude evaluator, not expert. Counts only.

Upstream of everything audit 1 measured:

1. The sentence frame is written by an untracked private script and is not covered by the pilot's
   freeze beyond the frame file's hash. It drops 36,140 of 73,560 source sentences (49.1 %,
   Recorded); kept share per document from 10.8 % to a median of 60.5 %. → EP-10.
2. Its length rule drops every sentence under 40 characters: 10,336 sentences, 14.1 % (Recorded).
   Short assertions and directives are poles of two dimensions. → EP-10.
3. Non-prose and damaged text is scored: 4.4 % of sentence units carry escape residue (over 10 %
   in 17 documents), 2.2 % hold math markup, 9.7 % have no closing punctuation (Measured); in a
   seeded read of 320 sentences 52 were not a clean sentence. → EP-10.
4. Unit types cover different sentences: 75.9 % of adjacent sentence pairs become 2-sentence
   windows; 9.1 % of sentences are in no 2-sentence window and 17.0 % in no 3-sentence window;
   clauses cover 15,314 of 37,420 sentences (Measured, Recorded). → EP-11.
5. The clause splitter returns the whole sentence for 79.2 % of sampled sentences; in a read of
   241, 55 had a clause fault. → EP-11.
6. All unit types and pair texts share one level tag and the stored vectors carry none
   (invariant I2). → EP-12.
8. About a third of marker hits do not signal the pole: 260 of 795 in 320 seeded sentences
   (Read), 148 of them in general vs particular (label numerals, capitalised labels, participles).
   → EP-11.
9. Start-anchored marker patterns match only at the first character of a unit, so they are lost
   inside windows (5 of 23 families; 1.6 % of 2-sentence and 3.0 % of 3-sentence windows lose a
   hit). → EP-11.
10. Sentence coherence 0.975 is high by construction: over multi-clause sentences only it is about
    0.88, against 0.85 for 2-sentence windows. → EP-11.
11. Contrast pairs: in 45 seeded pairs, 19 carried only by a stock marker word, 14 change tense,
    8 change person (Read; known from audit 1, EP-09); a writer batch counts as done with one
    parsed pair and missing topics are not in the counts file. → EP-11 for the accounting.
12. Review page and answers: the verbal grade printed "not at all (0.000)" for an undefined value
    (repaired by EP-08); answers of a withdrawn page stay in the live store (12 held) and history
    snapshots are read by no importer. → todo-09 RS-11.

Findings 7 and 13 were already owned (audit 1 finding 3, EP-09; todo-07 EL-02). The audit's
"unmeasured" table is row SA-01. Where both methods agree at an extreme, the audit's reading
agrees (49 of 50); where they disagree, neither is reliably right.

Consequence for reading iteration 2 (EP-09): it reuses the version-1 frame, units and vectors, so
findings 1 to 5 and 8 to 10 still bind on its figures. Its code, pairs and statistics carry over;
the run that counts is EP-11 on the rebuilt frame.

## Structure audit 1: structure check EP-04, run R313 (2026-12-04)

LLM-built: this audit and every figure in it are model work (Fable, read-only, own measurements on
the stored sentence vectors; D-023, D-014). No expert judgment, no human labels. Numbers and area
names only. Nothing here is a G-01 verdict or a threshold. This is the first audit of the structure
check; "audit 2" of the pilot (EP-09's iteration 2) is a separate entry still to come.

Result set: `docs/discovery/epistemic-structure-r313.md` and `experiments/epistemic_structure.py`,
PR #819, head 3b97fa1, base bbc5b9d; private outputs `output/epistemic-structure/r313/`. The PR was
merged (dfd804f) on its code review while this audit ran, as R312/A1 was; the record on main got an
audit pointer in the R313 part 3 reconcile, and the repairs below are row EP-14.

**Verdict: not yet, close. 3 material, 8 minor.** The figures are correct and the frozen rule was
applied honestly. The reading's name claims more than the check can see; a wording change and a
power table settle it.

### What was checked, and how

- Recomputed from the raw vectors (pairs re-embedded locally with BGE-M3, scores rebuilt for all five
  spaces, a trimmed copy of the pipeline with the same seeds): variance removed and cosines, all 30
  cells, match to the stored 5 digits; correlation matrices, all five spaces; cluster shares and NMI
  with document and area, all five spaces; the document variant's headline (silhouette 0.2488 against
  the highest Gaussian draw 0.2374; gap gain 0.109 against 0.145; stability 0.929 against 0.946;
  largest dip 0.00110), all exact; silhouette, real and highest Gaussian draw, for raw, subspace and
  local, exact.
- Re-read only: gap gain and stability for the other four spaces, the shuffled-pole and
  random-direction baselines, the per-dimension tables, Hopkins.
- Freeze: hashes of code and pairs match head 3b97fa1; parameters and rule text in `freeze.json`
  equal the module's. Frozen 15:14:05 UTC; `metrics.json` written 16:44:57 after a 5,443 s run and
  carrying the hash of that freeze. The executor's scratch scripts from before the freeze are a
  synthetic Hopkins probe, a synthetic rule trial and one corpus premise check that does no
  clustering: consistent with "Hopkins was removed before any corpus clustering", not provable
  beyond that.

### Is the reading supported under the frozen rule?

Yes. All three deciding variants meet the three conditions of "no structure beyond covariance".
Rules that could as reasonably have been fixed in advance read differently in places:

- "Above every Gaussian draw on any figure" would make the document variant, and so the whole
  reading, "inconclusive". It hangs on one sample: over 21 seeded samples the real document
  silhouette is 0.238 on average (0.230 to 0.251), the stored 0.249 is the second highest, 11 of 21
  exceed the highest Gaussian draw and none by 0.02. The systematic excess over the Gaussian mean is
  0.0075 for document and 0.012 for raw, zero for subspace and local.
- Margin 0.01: "inconclusive", as the record says.
- The same rule on single dimensions: general vs particular after document centring reads
  "inconclusive" (silhouette 0.583 against 0.562, gap gain above every draw).
- No alternative tried reads "structure remains".

### Could the check have found structure?

Only compact clusters that differ on several dimensions at once. Mixtures planted on the real
document-space scores and on a Gaussian with the same covariance, 37,420 units, the frozen rule with
20 Gaussian draws; separation in standard deviations of the dimension before planting; one planted
seed per cell (cells next to a threshold could move one step).

| Planted | Reads "no structure beyond covariance" up to | Reads "structure remains" from |
|---|---|---|
| One dimension, 50/50 (prescriptive, or general) | 2 SD | never up to 6 SD ("inconclusive" from 3 SD, by the dip only) |
| One dimension, 10/90 | 4 SD | 6 SD on the Gaussian base only ("inconclusive" on the real base) |
| Two dimensions, 50/50 | 2 SD | 4 SD on the Gaussian base; "inconclusive" at 3 to 6 SD on the real base |
| Two dimensions, 10/90 | 2 SD real base, 3 SD Gaussian base | 4 SD real base, 6 SD Gaussian base |
| All five along the main axis, 50/50 | 1.5 SD real base, 1 SD Gaussian base | 2 SD real base, 1.5 SD Gaussian base |
| All five along the main axis, 10/90 | 2 SD real base, 1.5 SD Gaussian base | 3 SD |
| Two dimensions against the main axis, 50/50 or 10/90 | 2 SD real base, 1.5 to 2 SD Gaussian base | 3 SD |

- Why single-dimension structure is missed: the largest eigenvalue of the score correlation is 2.09
  (document) and 1.97 (local). Cutting a Gaussian along that axis removes more squared error than a
  perfect split of any one standardised dimension can, so k = 2 always cuts the main axis, and the
  silhouette falls as a planted one-dimension split grows (0.242 at 1 SD to 0.225 at 6 SD).
- The dip against the uniform null gave p 1.000 for a 10 % region 4 SD away.
- Against regions known to exist: audit 1's marker groups sit 0.4 to 1.8 SD from unmarked text on
  their own dimension (from its AUC 0.62 to 0.90; re-read). Regions of that size are invisible here.
- The code reviewer's own synthetic runs agree: a joint two-cluster mixture reads "structure remains"
  from a Mahalanobis separation of 3 and is missed at 2; one-dimension clusters read "inconclusive"
  at best.

### Topic removal

- Document centring removes exactly the between-document variance (3.8 to 17.5 %, of which 0.7 to
  10.5 points are between areas) and keeps the dimensions. Topic drift inside documents stays:
  lag-1 autocorrelation of the centred scores 0.18 to 0.48, still 0.05 to 0.18 at lag 20.
- The span of document means is not topic removal: the 64-dimensional centred span holds 30 % of the
  within-document vector variance (five times a random subspace of that rank) and removes 56 to 89 %
  of the within-document score variance. Its "no structure" is empty.
- Local neighbourhood: no leak across documents. Neighbours are the surrounding kept sentences (the
  frame dropped 49.1 % of source sentences) and cross section boundaries; it leaves an artefact
  (lag-5 autocorrelation −0.17) and deletes runs of like sentences, which may be epistemic passages
  as much as topic.
- NMI 0.000 is correct and nearly forced: recomputed 0.0003 with document and 0.0001 with area, the
  level of random labels. A balanced two-way cut through clouds centred per document splits every
  document near the middle. It says nothing about topic within documents.

### Surface cues and the audit-1 concerns

- Length: in document space the main axis correlates 0.40 with log word count; the high cluster has
  a median of 26 words against 18 (AUC 0.69). Length explains 15 % of the attributed and hedged
  score variance and 4 to 5 % of the other three. The top eigenvalue falls only from 2.09 to 1.90
  with length removed.
- Inferred vs observed still correlates 0.59 to 0.60 with general vs particular (audit 1, finding 1).
  With three low poles unmeasured a dimension can at most show a tail, not two regions.
- Hints the check cannot settle: general vs particular is flat-topped after document centring
  (excess kurtosis −0.41), as flat as two equal regions about 1.8 SD apart and equally a flat single
  cloud; prescriptive is right-skewed (0.39), as a 10 % region 2 SD away would make it, or a skewed
  single cloud.

### The only text fit for the operator

> On the first-iteration directions, the 37,420 sentences form no compact groups that differ on
> several of the five dimensions at once; the cloud looks like one correlated cloud, whichever way
> document topic is taken out. That is all this run shows. It could not have seen a group that
> differs on only one or two dimensions unless it lay more than three to four standard deviations
> away, and the marker groups we already know lie at 0.4 to 1.8. So it says nothing yet about
> whether, for example, prescriptive or general sentences form a region of their own. Two hints
> (general vs particular is flatter than one cloud would be; prescriptive has a long upper tail) are
> compatible with either answer. The directions are iteration 1's, inferred vs observed is still
> mostly general vs particular, three low poles are unmeasured, and sentences under 40 characters
> are not in the data. D-026's "classes only if the data shows them" is neither met nor refuted by
> this run.

### Material findings

1. **The reading's name overstates what the check can see** (the power table). The record admits
   single-dimension clusters read "inconclusive at best", but the bold reading and the PR headline
   say "no structure beyond covariance" without that limit, and unequal regions were never tried.
   Repair: "no compact multi-dimension clusters beyond covariance; regions on one or two dimensions
   are not testable by this check below 3 to 4 SD", with the power table in the record.
2. **"All three variants" counts one that deleted the signal** (the span of document means).
   Repair: "two usable variants (document, local); the span variant removes the dimensions and
   decides nothing"; demote it in the next frozen rule.
3. **The one cell that clears the rule's own margin is not in the Reading, and the closest call
   rests on one sample.** General vs particular alone, after document centring, reads
   "inconclusive"; the joint document silhouette 0.249 is a high draw of a figure whose sample
   spread (SD 0.006) is as large as its excess over Gaussian. Repair: state both; in the next rule
   average the real figure over as many samples as the baselines.

### Minor findings

1. "The clusters are not topic again" is true by construction after centring; topic within
   documents is not tested.
2. Sentence length is absent from the record.
3. "Dip far below the uniform null" reads as strength; the uniform null is the most conservative
   reference.
4. Shuffled-pole directions give silhouettes as high as the real ones in subspace and local
   (highest draws 0.188 and 0.226 against 0.175 and 0.223); the record mentions only random
   directions.
5. Real stability is below every Gaussian draw in raw (0.846 against a lowest draw of 0.912) and
   subspace (0.817 against 0.853); "no more stable" hides that it is less stable. Cause unexamined.
6. "The rule is conservative" holds only against claiming structure; it is liberal in declaring none.
7. "What this does not show" lacks: the frame (49.1 % of source sentences dropped, every sentence
   under 40 characters, damaged text scored); unequal and small regions (clustering fits 5,000
   units); one-sided dimensions; length; one run with one seed.
8. The record on main carried the bold reading without an audit pointer (added in the R313 part 3
   reconcile).

### For planning

- EP-04 stays open: method delivered, reading not yet fit to show. Nothing from the record goes to
  the operator except the paragraph above.
- The re-run on EP-09's directions must not reuse this rule unchanged; it would return the same
  reading whatever the directions hold.
- Next iteration, in order (EP-14): (1) the record's wording repairs with the power table; (2) a new
  rule frozen before the re-run: a per-dimension decision, real figures averaged over 20 samples,
  the span variant reported but not deciding, a planted-mixture power table on the real covariance
  frozen before any corpus figure; (3) detectors with power for one or two dimensions and unequal
  sizes: k-means and silhouette on whitened scores, per-dimension dip against Gaussian and matched
  references, a skew and kurtosis scan of projections against the matched baseline, a two-component
  mixture fit per dimension and per pair; (4) anchor on what is known: where marker-carrying
  sentences sit relative to unmarked ones, per dimension; (5) a space with log length regressed out;
  (6) topic removal by section means where headings exist, with within-document autocorrelation
  before and after; (7) the run that counts is on the rebuilt frame (EP-10, EP-11), with
  two-sentence windows completed.
- Not checked by this audit: line-by-line code correctness (the review of PR #819 has it); gap gain
  and stability baselines outside the document variant; clause and window units; a second embedding
  model.

## Audit 2: pilot iteration 2, EP-09, run R313 (2026-12-04)

Result set: `docs/discovery/epistemic-dims-pilot-r313.md` (PR #820, merge b28a3e2, head e4df1e7).
Auditor: Fable, read-only, own measurements on the stored vectors. LLM-built; no expert judgment.

**Verdict: not yet, close. 4 material, 8 minor.** The record is honest and its figures reproduce.
The high poles of prescriptive and hedged hold under every variation tried. The shapes of the other
three depend on the rule and on overlapping marker lists; the attributed and inferred pair sets do
not each measure one thing.

Basis of both tables: 37,401 deduplicated sentences of 65 documents, r313 directions, lexicon
version 2, 300-draw document bootstrap. Table A: AUC against marker-free units, in brackets inside
documents; margin = own Spearman minus the largest cross agreement, in brackets the lower bound.

| Dimension | High pole AUC | Low pole AUC | Margin as frozen | Margin, general markers without names and numerals | Row margin (its markers, other directions) | Lowest correlation between two single generations |
|---|---|---|---|---|---|---|
| attributed_own | 0.763 (0.745) | 0.601 (0.490) | +0.024 (-0.070) | +0.193 (+0.115) | +0.189 (+0.119) | 0.17 |
| inferred_observed | 0.621 (0.634) | 0.660 (0.624) | -0.003 (-0.045) | +0.049 (+0.024) | +0.073 (+0.054) | -0.09 |
| general_particular | 0.706 (0.704) | 0.655 (0.647) | +0.154 (+0.122) | +0.121 (+0.096) | +0.034 (-0.035) | 0.59 |
| prescriptive_descriptive | 0.902 (0.921) | 0.501 (0.498) | +0.189 (+0.138) | same | +0.217 (+0.180) | 0.88 |
| hedged_asserted | 0.812 (0.822) | 0.506 (0.465) | +0.273 (+0.227) | +0.276 (+0.251) | +0.166 (+0.146) | 0.50 |

Table B: gap closed = 200 seeded marked sentences per pole with the fired markers deleted and
re-embedded, in brackets the same number of random words deleted. Fit = the auditor's blind reading
of 20 top-decile and 20 bottom-decile non-debris sentences (seed 313, 240 characters); iteration 1
by the same reader and standard. Example groups were read unblinded.

| Dimension | High gap closed (random) | Agreement, direction from marker-free pairs (full) | Agreement left after document, length, 20 components | Fit top / bottom, iteration 2 | Fit top / bottom, iteration 1 | Marker-free top-decile fit | Example groups, high / low of 5 |
|---|---|---|---|---|---|---|---|
| attributed_own | 48 % (25 %) | 0.219 (0.282) | 0.214 | 11 / 19 (3 explicit own) | 11 / 18 | 3 of 10 | 0 / 5 (none explicit) |
| inferred_observed | 21 % (0 %) | 0.197 (0.210) | 0.046 | 8 / 9 | 8 / 15 | 6 of 18 | 1 / 2 |
| general_particular | 45 % (13 %) | 0.160 (0.292) | 0.001 | 15 / 20 | 18 / 20 | 11 of 15 | 4 / 5 |
| prescriptive_descriptive | 66 % (3 %) | 0.297 (0.295) | 0.208 | 16 / 19 | 12 / 20 | 7 of 8 | 3 / 5 |
| hedged_asserted | 67 % (0 %) | 0.292 (0.328) | 0.289 | 12 / 18 | 11 / 15 | 5 of 11 | 4 / 5 |

Bottom fit is lenient for own, descriptive and asserted: a plain unmarked sentence counts.

### Material findings (audit 2)

1. **"Distinct" is decided by overlapping marker lists, not by the directions.** Marker scores of
   inferred and general correlate 0.31; 3,838 of 3,930 sentences hit by the measurement and date
   families are also hit by "numerals". The attributed direction's -0.258 against general markers
   comes from proper names and numerals (-0.089 without them). Without those two families attributed
   and inferred pass the margin; in the row view general fails. So "attributed is not distinct" and
   "general is two-sided" are not robust; prescriptive and hedged (high) are. Leaving out any one
   writer keeps every verdict; generation 2 alone would pass inferred. Repair: marker lists disjoint
   at span level, both margin views, distinctness also from score correlation and pair leakage.
2. **Attributed vs own is two measurements, split by writer.** Own is the bare statement in 94 to
   99 % of DeepSeek's pairs, 85 to 97 % of MiniMax's and 1 to 4 % of Claude's, which keep a
   length-matched first-person stance; MiniMax often wrote a source reporting "we" (72 to 97 %).
   The direction from bare pairs puts own-marked sentences on the wrong side inside documents (0.45),
   from stance pairs 0.61. The outlier is Claude generation 1, not Claude as a whole. The high pole
   is a usable detector of attribution frames; own is not measured. Repair: two pair sets, (a) frame
   against none, declared one-sided, (b) another's stance against the writer's, both framed and
   length-matched, all writers; ban a source reporting "we".
3. **Inferred vs observed is still three contrasts; two generations sample templates.** DeepSeek's
   generations use different contrasts (the -0.090: generation 2 agrees 0.07 with the markers);
   MiniMax swaps cue verbs that are marker words. Likely mechanism (not tested): a writer is shown
   its last four pairs and settles on a template. "Still present" is right, but overlap with general
   is no longer the main reason. Repair: one written definition (how the claim is known, not why it
   holds), no feedback of earlier pairs, at least three generations; provisional, out of EP-05.
4. **The universal-quantifier row is "family removed, pole thinly measured", not "repaired".**
   1,917 sentences left the general-marked group and 1,792 now sit in the marker-free reference
   group (13.6 % of it); 10 of 20 read as general. The pole rests on 1,085 sentences (2.9 %).
   Agreement fell because the old figure was inflated by tense (agreement with the past-word family
   alone 0.549 then, 0.258 now; without it 0.275 then, 0.242 now). New shared cue: 29 % of the new
   particular poles carry a proper name. Reading supports the direction; the marker list is the weak
   side. Repair: rebuild the general markers; half of the particular poles without names or numbers.

### Minor findings (audit 2)

1. The asserted pole flips by writer (0.427 to 0.542); "not measured" is robust and the factive
   family adds nothing.
2. Own inside documents is 0.490 (0.466 to 0.502); the record's caveat is right.
3. Three documents hold 55 % of the attributed top decile and 30 % of the sentences; 11 have none.
4. High poles are longer in the pairs; scores correlate 0.19 to 0.40 with length.
5. The tense filter let at least one tense change through.
6. About 10 of 440 sentences read were conversion debris that passed the filter.
7. 8 of 20 hedged top-decile sentences read as plainly asserted.
8. Document minima rest on few documents (9 for the general pole, 5 for the asserted pole).

### What reproduced, and what was not checked

- Reproduced: freeze hashes; all 30 sentence-level pole AUCs of both iterations, group sizes, own
  agreements, both margin views, generation minima, entanglement. Not exact: inferred high pole
  0.621 against 0.622; two margin lower bounds (other seed, 300 draws). Writer-level minima were not
  recomputed by the audit (the review of PR #820 did: 0.397 and 0.622 exact).
- Not checked: clause and window units, nulls, position, coherence, a second embedding model,
  paraphrase robustness, the rendered page. The tallies are one model reader with one seed.

### For planning (audit 2)

1. EP-15 before EP-11's freeze: new attributed and inferred pairs, disjoint marker spans, both margin
   views, rebuilt general markers.
2. EP-11: frame and embedding do not depend on the pairs and can start. Use r313 pairs for
   prescriptive, hedged and general; do not pool general with r312 (that brings tense back).
3. EP-14 part 2 may proceed as method work on r313 directions, decided per dimension, inferred
   provisional. EP-13 may proceed, but must not print "not distinct" for attributed until the margin
   is repaired. EP-05 waits or is re-scoped to the hedged, prescriptive and attribution-frame high
   poles. EP-06 waits.
4. Can be dropped: the unit-type comparison until EP-11, the two candidate splits, the factive
   family, further tuning of the leakage filter, split-half stability as a headline.

## Structure audit 2: repaired record and power table, EP-14 part 1 (2026-12-04)

Result set: `docs/discovery/epistemic-structure-r313.md` and `experiments/epistemic_structure.py`
(PR #825, merge 2133db1, head b89a843), private outputs `output/epistemic-structure/r313/` and
`r313-power/`. Auditor: Fable, read-only, own measurements on the stored sentence vectors (D-023,
D-014). LLM-built; no expert judgment and no human labels.

**Verdict: nothing material. 0 material, 8 minor.** The record says what the frozen run can and cannot
show. The thresholds hold under the auditor's own planting code. The minor findings concern how firm
single cells of the power table are, and matter most for part 2.

**Recomputed:** the document-centred scores (correlation equal to 0.000005), length, autocorrelation
and document shares, and 40 power cells with own planting, k-means, silhouette, gap, stability and
rule (only the dip function came from the module). Of 16 positions on the record's grid, 10 agree, 3
differ in both of the auditor's cells and 3 in one of two, always by one step of the reading. **Read
only:** the match of `power.json` and `describe.json` to the record, the frozen functions and hashes.
**Not done:** the full 364-cell command, the test suite (the PR review ran it), other spaces than
document centring, other unit types, a second embedding model.

### Minor findings

1. The three seeds are not independent trials. On the real base all cells share the fitted units, the
   stability splits and the random streams of the 20 Gaussian draws; only the planted group changes.
   48 of 360 planted cells have a deciding figure within 0.006 of its limit (the sample SD of the
   silhouette), so "3 of 3" is weaker than it looks.
2. "No split on one dimension read 'structure remains', even at 6 SD" holds for this table only: with
   other subsamples a tenth at 6 SD on prescriptive read "structure remains" in 2 of 2.
3. The bold sentence mixes two thresholds: for one dimension 3 and 6 SD are where "inconclusive"
   starts, for two dimensions 3 to 4 SD are where "structure remains" starts. The claim about several
   dimensions carries no limit: a tenth of the units or more, from 2 SD (halves) or 4 SD (a tenth) on
   all five.
4. SD per dimension hides the joint distance. One planted SD is 1.10 joint SD (Mahalanobis) for
   prescriptive, 1.30 for general, 1.63 for two along the axis, 1.76 for two against it, 1.59 for all
   five. The rule calls 3.2 joint SD along the main axis "structure remains", and 6.6 to 7.8 on one
   dimension "inconclusive" at best in the record's table.
5. The table is kind to the rule in two more ways: the planted group is random over documents and
   positions, where real regions would clump (autocorrelation 0.18 to 0.48), and it keeps the spread
   and correlation of the rest.
6. The false alarm rate is not stated: one in 21 per figure. Four of the six single "inconclusive"
   cells at 1 to 2 SD fit it; the two for two dimensions against the axis (halves, 2 SD) do not, so
   there "inconclusive" starts at 2 SD.
7. Halves on one dimension at 2.5 SD read "inconclusive" in 2 of 2, so "below 3 SD" is really "up to
   2 SD".
8. Two hints of audit 1 are missing from the record: general vs particular is flat-topped (excess
   kurtosis -0.41) and prescriptive is right-skewed (0.39).

### Findings of structure audit 1

Material 1 to 3 and minor 1 to 7: all repaired (thresholds, length and autocorrelation confirmed by
recomputation, the rest by reading). Minor 8 was repaired before this PR.

### For part 2: the smallest region the frozen rule can see

| Planted | "No structure" up to | "Structure remains" from |
| --- | --- | --- |
| One dimension, halves | 2 SD (2.2 to 2.6 joint SD) | not reliably at any distance ("inconclusive" from 2.5 SD) |
| One dimension, a tenth | 4 SD | mixed at 6 SD (6.6 to 7.8 joint SD) |
| Two dimensions, halves | 1.5 to 2 SD | 3 SD against the axis (5.3 joint SD), 4 to 6 SD along it |
| Two dimensions, a tenth | 2 to 3 SD | 3 SD against the axis but not at 4 SD; never reliably along it |
| Five dimensions, halves | 1 SD | 2 SD (3.2 joint SD); mixed at 1.5 SD |
| Five dimensions, a tenth | 2 SD | 4 SD (6.3 joint SD); mixed at 3 SD |

Under a tenth the rule is erratic (three cells). The known marker groups (0.4 to 1.8 SD on one
dimension) lie below every row. To fix before the part-2 rule is frozen:

1. Independent randomness per seed (subsample, splits, baseline streams); at least 20 seeds near each
   threshold; the false alarm rate on the unplanted real scores from at least 20 subsamples.
2. A calibrated rank among many more draws instead of "above the highest of 20 on three figures at
   once", with the false alarm rate per figure and for the whole rule.
3. Power grows with distance, or the table flags where it does not. Cause now: the Gaussian baseline is
   refitted to the planted data and takes up the separation, and the best k flips between 2 and 3.
4. Distances in joint SD beside SD per dimension.
5. Grid: add 2.5 SD and shares of 1, 2, 5 and 30 %.
6. Plant groups that clump in documents and passages, and groups with their own spread.
7. Aim the detectors at 0.4 to 1.8 SD. Halves under 2 SD on one dimension have one mode, so the dip
   cannot see them at any sample size; mixture fits and the shape scan cannot tell a mixture from one
   skewed or flat cloud without the marker anchor. The frozen table says so if it stays true.
8. Split "inconclusive" into "seen by one figure only" and "figures disagree".

## Audit 3: pilot iteration ep15, EP-15 (2026-12-04)

Result set: `docs/discovery/epistemic-dims-pilot-ep15.md` (PR #829, head 4f219b8), private run `ep15`.
Auditor: Fable, read-only, own measurements on the stored vectors; nothing embedded again. LLM-built. Every
reading is by an LLM evaluator, not an expert: one reader, seed 1515, 240 characters a sentence. Basis:
37,401 deduplicated sentences of 65 documents, ep15 directions, lexicon version 3. AUC = a marked group
against the marker-free sentences of its dimension; "inside" = only sentences of the same document.

**Verdict: not yet. 3 material, 6 minor.** The record is honest and its figures reproduce. Prescriptive
(high) and general hold. The stance score measures the first person, the pairs are further from "only the
target differs" than the record says, and inferred vs observed reads hedging as well as inference.

### Material findings (audit 3)

1. **stance_other_own measures the first person, not whose stance it is.** About 4,100 sentences with a
   first-person word and no stance marker score like the 293 own-marked ones (AUC between them 0.505, inside
   0.516) and far from sentences without one (0.862, inside 0.779). Such a word is in 60 % of the bottom
   tenth, 0.6 % of the top tenth, 11.8 % of all. The 163 sentences marked as another's stance stand at 0.613
   inside on their own direction, 0.663 on the frame direction, 0.548 with the frame score removed. "Own
   pole measured (0.763)" is true by the rule and wrong as a reading. Repair: say "first person"; new pairs.
2. **The pairs are further from the operator's standard than the record says** ("a few pairs miss the
   contrast"). Of 144 new pairs read, 55 differ only on the target (69 with the first person allowed for
   stance). Over all pairs: 167 of MiniMax's 215 inferred pairs swap "inferred" for "observed" over the same
   evidence; 135 of its 144 frames use "according to" or a stock reporting verb (DeepSeek 58, Claude 18); 3
   pairs carry words of the instruction. No shape hangs on MiniMax, so the figures stand. Repair: new pairs.
3. **inferred_observed reads hedging at least as well as inference; its markers are the weakest.** On its
   direction hedge-marked sentences stand at 0.734 inside, its own inferred-marked ones at 0.717: the failed
   column margin (-0.049), in a form that coverage cannot cause. Its marked groups are 590 and 213 sentences; three of its four
   families fall under 0.70 in my read. New: hedged and general owe their small row margins to this
   direction alone (hedged 0.025 with it, 0.123 without; general 0.113 and 0.136). Repair: pairs equally
   sure in both poles; narrowed markers; margins shown with and without a direction that fails itself.

### Minor findings (audit 3)

1. Hedged is one-sided by a hair: row margin lower bound 0.011; without one writer-generation stream (9
   cases, 300 draws) -0.000 to +0.027. Rule 6 lets a lowest 0.497 pass; values set with r313 known (record).
2. Frame and length: the high pole is longer in 431 of 431 pairs. Word count alone separates frame-marked
   sentences at 0.667 inside; the frame score at 0.733, and 0.676 with length and document removed.
3. 9,232 of 11,755 particular-marked sentences carry only a past auxiliary (0.573 inside). The direction
   does not follow `indefinite_subject` (0.546 inside): 20 of MiniMax's particular poles start "A ...".
4. Hedged: 5 of Claude's 8 pairs read have a boosted low pole ("proven", "certain"). 3,376 marker-free
   sentences with may, might, could or the like score 0.796 above the rest (pole AUC 0.762; 0.791 without).
5. Example groups, read unblinded: marker-free high groups fit in 12 of 30 (frame 2, stance 1, inferred 3,
   general 3, prescriptive 2, hedged 1 of 5). Non-sentences pass the debris filter (3 of 5 in one group).
6. Marker reads: 213 of 276 hits right (0.77; published 539 of 681, 0.79), but 5 of 23 families fall under
   the floor on the fresh seed (12 hits each, about +-0.25); re-reading until pass favours such families.

### State of the audit-2 findings

1. Overlapping marker lists: **repaired, true** (0 overlapping spans in 30,849 matches; largest -0.100).
2. Attributed split by writer: **split repaired, true** (lowest between-writer 0.803 and 0.822); "own pole
   measured" is material 1. The 0.671 of frame and stance scores is 0.525 with length and document removed.
3. Inferred: **still present, true** (lowest between generations 0.525; margins -0.049 and +0.023).
4. General pole thinly marked: **still present, true** (1,306 sentences). Not material now: the reading fits.

### What holds

- Reproduced: freeze hashes equal the head (21 files); both freezes give the same 4,845 values; both 6 x 6
  matrices; all pole AUCs; both margins (lower bounds within 0.005 on two other seeds); stability minima.
- Prescriptive high: 0.932 inside, 0.902 with length and document removed, every leave-out, 11 of 14 read.
- General high: 0.780 inside; not tense (0.768 against marker-free sentences without a past cue), not length
  (0.744). Hedged high reads 10 of 14. Frame fails only on its twin (row margin 0.167 without stance).
- Robustness as the record says: general fails only without all of Claude's pairs (+0.014 to +0.069 over
  the 9 streams), hedged without DeepSeek or generation 2; frame, stance and inferred never pass.
- Shared cues, topic, length, templates: MiniMax's pairs carry lexicon words (frame 89 %), no shape needs
  them; every AUC here is inside documents; length explains part of frame only; one template, MiniMax's.

### Blind reading: 14 top-tenth, 14 bottom-tenth, 8 middle per dimension, labelled before the key

| Dimension | Top read as high pole | of the marker-free top | Bottom read as low pole | Middle: high / low |
|---|---|---|---|---|
| attribution_frame | 6 of 14 | 3 of 10 | 13 of 14 (no frame; lenient) | 0 / 8 |
| stance_other_own | 2 of 14 | 2 of 14 | 5 of 14; a first-person word in 8 (top 0, middle 0) | 0 / 0 |
| inferred_observed | 7 of 14 | 7 of 14 | 7 of 14, all marker-free | 1 / 2 |
| general_particular | 10 of 14 | 7 of 9 | 11 of 14; 5 of 8 marker-free | 2 / 6 |
| prescriptive_descriptive | 11 of 14 | 3 of 6 | 13 of 14 (lenient) | 0 / 7 |
| hedged_asserted | 10 of 14 | 7 of 9 | 12 of 14 (lenient) | 0 / 7 |

### Pair quality: pairs read that differ only on the target (same tense, person, content; no stock marker word)

| Set (pairs read per writer) | DeepSeek | MiniMax | Claude | Typical failure |
|---|---|---|---|---|
| attribution_frame (12) | 6 | 0 | 9 | "according to", "stated that"; invented names and years |
| stance_other_own (12); in brackets: person set aside | 0 (3) | 0 (1) | 0 (10) | no stance in 11 of 36 |
| inferred_observed (12) | 7 | 0 | 12 | one-word swap; the same evidence in both poles |
| general_particular (12) | 9 | 4 | 8 | "generally" added; "A ..." still generic; names, clock times |
| prescriptive_descriptive, r313 (8) | 4 | 1 | 5 | the modal is the marker ("should", "must") |
| hedged_asserted, r313 (8) | 3 | 4 | 5 | "seems", "might"; boosted low pole; a changed clause |

**Marker families** (right of 12 hits, seed 1515; published right of 30). Under 0.70: `evidential_verbs` 6
(25), `others_stance` 7 (22), `perception_record_verbs` 7 (22), `deontic_modals` 7 (22),
`inferential_connectives` 8 (24); the other 18: 9 to 12. Narrow: "indicates that" (a document that says),
"observed that" (a remark), "regard", "think of", "must" of necessity, "which means that", reference lines
and titles as citations or quotations. Drop as a pole: `descriptive_predicates` (AUC 0.504 inside).

### Work list

- EP-11 (version-2 frame): (1) these pairs only for prescriptive, hedged, general and frame; stance reported
  as first person, inferred provisional, MiniMax's frame and inferred pairs left out or shown apart. (2) The
  coverage-free table beside the margins. (3) Every pole AUC also with length and document removed. (4) The
  blind reading inside the run. (5) The narrowing above, one read on a fresh seed. (6) A non-sentence filter.
- New pairs: (1) the operator's standard as a seeded read per set and writer, floor fixed before. (2) Stance:
  drop it, or hold the person equal ("the panel holds" against "the panel reports"); the operator decides.
  (3) Frame: no lexicon word; a control set with a neutral phrase of the same length. (4) Inferred: different
  evidence named in each pole (Claude's form), equal sureness, no "inferred", "observed", "indicate". (5)
  General: a definite single thing without name, number or clock time; no "generally"; same tense and aspect.
  (6) Hedged: a plain low pole, nothing else changed. (7) A writer that only swaps one word is replaced.

**Not checked:** clause and window units, nulls and floors, the deletion check, the 20-component figures,
the page, a second embedding model. Pair and marker reads were not blind; 8 to 14 items a cell: rough shares.

**Planner reading (2026-12-04):** no ruling is owed on stance. D-026 already lets a dimension be split or
dropped by a rule fixed before the run. EP-11 reports it as "first person"; EP-17 rebuilds it with the
person held equal in both poles, or drops it when those pairs fail their read.

## Anchor audit 1: outside anchor, EP-16, run anchor-r313 (2026-12-04)

Result set: `docs/discovery/epistemic-anchor-r313.md`, PR #831, head d73ee4f5eb9bea08b31e532707b8dd5882f8568b.
Auditor: Fable, read-only, own code on the stored vectors; 24 masked texts embedded again (cosine 1.000000).
LLM-built. Readings are by an LLM evaluator, not an expert (one reader, seeds 4242, 4243). 40,830 sentences.

**Verdict: not yet, close. 1 material, 5 minor.** Every figure reproduces and the order of the freeze holds.
The position result is what the record calls it. The support result is true as counted, but the test could
hardly have said anything else, and the record and its proposal read it as a failure of the scores.

### Material finding (anchor audit 1)

1. **"A dimension does not help" was the only reachable answer: a limit of the label, not of the scores.**
   A probe trained on the authors' marks themselves (30 components of the masked vectors, documents held
   out) reaches a matched AUC of 0.598 (0.558 to 0.638); 0.579 with 10 or 100. Added to the baseline it gains
   +0.024 (-0.009 to 0.065), within documents +0.009: it fails the frozen "helps" rule too. A planted score
   needs an AUC of its own near 0.57 to gain 0.02. The run had the precision (gain interval 0.005 each way),
   but the sentence holds next to nothing for a line through this space to find. With the mark left in the
   probe reaches 0.814: masking was needed. Repair, no new freeze: the probe as a ceiling row; result line 4
   and proposal line 1 say "cannot be told from this label".

### Minor findings (anchor audit 1)

1. The prescriptive trend lies between sections and in the outer fifths: mean score per heading 0.262,
   inside a heading 0.033; the middle three fifths alone 0.032 (-0.006 to 0.074), 34 of 61 documents. It
   fits the expectation, and front and back matter by heading do not make it (0.113 without them).
2. Random directions are a weak floor. The second within-document component follows position by -0.128, the
   only one of 50 as far as prescriptive; all five directions lean on it (cosine -0.23 to -0.39). Without it
   prescriptive keeps 0.074 (50 of 64). 10 of the 50 are as far as hedged (0.041): "says little" is right.
3. The label mixes two things: 195 of 791 pairs carry only a pointer to the document's own tables or
   sections; 5 of 60 comparison sentences read name their source in the prose. The baseline is length (alone
   0.596; position alone 0.423, area 0.496). The name-and-year rule alone shuts out 204, 118 plain dates.
4. Masking: 58 of 60 marks read are real (record: 94 of 100). 2 are false and delete a number of the
   content, 1 leaves a note number (such a number in 21 of 1,541 note sentences), 3 change punctuation. No
   missed mark in 60 comparison sentences. About 5 of 60 in each group are fragments or garbled text.
5. Order by file times: commit 20:48:01, sample 20:48:07, verdicts 20:49:03, freeze 20:49:35, first masked
   vector 20:49:48. The read of 100 took under a minute. Work in memory before the freeze leaves no file.

### What holds

- Reproduced with own code: freeze hashes equal the head (10 code files) and the stored inputs; counts
  2,400, 36,178 and 2,252; both samples (hash equal); the ten position rows (intervals within 0.003 on
  another seed); five matched AUCs and ten group rows; baseline 0.609 and 0.601, headline 0.604 and 0.599,
  gain -0.005 (-0.009 to -0.001), and -0.004 to 0.000 on ten other fold seeds.
- Prescriptive and position: 0.122, 56 of 64; not length (0.118), not one area (0.101 to 0.142 leaving one
  out), not the other four scores (0.085, 52 of 64); a block null gives -0.031 to 0.028. The marker score,
  with no model in it, gives 0.055 (46 of 64). Matching is tight (mean gaps 0.019 log words, 0.014 place).

### For G-02 and EP-05

- May be said: the r313 prescriptive score follows a fact no model made, in the direction written before,
  small and between sections. Neither headline score goes with the authors' marks (beyond about 0.06 AUC for
  hedged, 0.04 for prescriptive). Attributed is a lead only: 0.531, and 0.612 at numbered citations.
- May not be said: that a dimension cannot help the critic, or that this run keeps hedged and prescriptive
  out of the flag rule. Whether a dimension helps flag a claim without support is still open.
- Next step: proposal line 3 ("in reach") is sound and comes first. Line 2 is no rule: about 92 % of the
  sentences in documents that use marks carry none. Line 5 returns the same "no" while the label stays.

**Not checked:** tests and code conformance (other reviewer), the model files and the 64 rows of the freeze
check, per-area intervals, other units, a second embedding model, ep15 directions, marks lost in conversion.

**Planner reading (2026-12-04):** the merged record keeps its wording until EP-19 repairs it. Until then "a
dimension does not help" is not to be quoted: the test could not tell. EP-05 stays open.

## Audit 4: pilot run ep11 on the version-2 frame, EP-18 (2026-12-04)

Result set: `docs/discovery/epistemic-dims-pilot-ep11.md` (PR #834, head efaf449), private run `ep11`.
Auditor: Fable, read-only, own code on the stored vectors (marker matcher, AUC, document bootstrap); nothing
embedded again. LLM-built. Readings are by an LLM evaluator, not an expert: one reader, seeds 4404 to 4406.

**Verdict: not yet. 2 material, 6 minor.** The record is honest and every figure checked reproduces. The
frame changed nothing. Prescriptive (high) and general hold, hedged (high) by the rule and weakly by reading.
The unit result is made by the rule, and the prescriptive score reads the modal word more than a prescription.

### Material findings (audit 4)

1. **"The sentence is favoured" comes from the construction, not from the units.** The deciding pole figure
   falls from 0.805 (sentence) to 0.746 and 0.716 (windows of two and three). A control with no window vector
   in it, the mean of the member sentences' own scores under the window's groups, gives 0.760 and 0.734: of
   the falls of 0.059 and 0.089, 0.045 and 0.071 are dilution; 0.014 and 0.018 are left, under the set 0.02.
   Windows whose members are all marked stand above the sentence (general 0.864 against 0.768, prescriptive
   0.968 against 0.944, hedged 0.802 against 0.779). Stability: sentence minus window of two is 0.017 to
   0.031. Repair, no new freeze: result line and table say "not decided"; EP-17 adds the control.
2. **The prescriptive score reads a modal of obligation or necessity, and the narrowing hides it.** The 1,760
   sentences that left the marked group stand at 0.917 inside documents (the 879 kept: 0.955) and are now
   4.4 % of the reference group. Marker-free sentences with "must" stand at 0.960 (571), "should" or "shall"
   0.929 (1,005), "have to" or "need to" 0.888 (622), and "should have" or "must have", which prescribe
   nothing, 0.935 (148). Of 16 dropped hits read, 6 or 7 prescribe. Top tenth: 18 % marked, 32 % marker-free
   with such a word, 50 % neither. So "marker-free top read as high, 10 of 21" and "top tenth marker-free
   82 %" do not mean "found without a cue": 4 of the run's 10 carry the word, 7 of my 9. Repair: the name
   "obligation wording" until pairs hold the modal in both poles; marker-free also free of the wide family.

### Minor findings (audit 4)

1. Coverage-free "unclear" for hedged and frame hangs on one group of 51 sentences (another's stance, which
   the run itself counts as a frame). With other groups of 300 or more: hedged own, 0.158 (0.057 to 0.192);
   general 0.075 (0.001 to 0.113); frame 0.026 (-0.028 to 0.055). Result line 3 understates hedged.
2. Observed pole "no longer measured": made by the narrowing. The 149 sentences dropped stand at 0.719, the
   81 kept at 0.547; 8 of 10 dropped hits read right. 3. Evidential: 263 of 382 hits are "conclude(s/d) that".
4. Hedged: 2,706 marker-free sentences with may, might or could stand at 0.816, above the marked pole (0.778).
5. State words. Stream 5 is "dropped", not repaired (D-026 names the clause). Stream 8: 17 of 22 families
   carry version-1 reads. Marker-free high examples of the three that hold fit in 5 or 6 of 15 (unblinded).
6. Reads are single fast passes (149 marker verdicts in 19 s, 312 blind labels in 35 s); no second reader.

### What holds

- Reproduced: 18 frozen files equal the head; group sizes of both lexicons (exact); all pole AUCs of the three
  sets, also with length and document removed; both margins (bounds within 0.006); the matrices; the
  coverage-free and unit tables; stability; leakage; the blind tally and key. States: true, bar minor 5.
- Order by files: lexicon and floor committed 21:31:48 without read counts, verdicts 21:32:21; code commit
  21:41:22, freeze 21:41:24, blind items 21:41:38, labels 21:42:13, key and figures 22:00:17.
- Narrowed markers, 12 hits each, fresh seed: 10, 12, 12, 9 or 10, 9 right (deontic last); all pass 0.70.
  Blind items show no group or score; my labels on them agree in 46 and 43 of 52 (general, hedged).
- General high 0.772 (0.791 against marker-free sentences without a past cue); its low pole is weak (0.588).

### Blind reading, own draw: read as the high pole (bottom: as the low pole; lenient for unmarked poles)

| Dimension | Top fiftieth, of 8 | Top tenth, of 14 | Run ep11, of 14 | Bottom, of 14 | Middle: high of 8 |
|---|---|---|---|---|---|
| attribution_frame | 3 | 6 | 4 | 13 | 1 |
| inferred_observed | 2 | 1 | 4 | 11 | 0 |
| general_particular | 7 | 5 | 9 | 8 | 0 |
| prescriptive_descriptive | 6 | 9 | 8 | 11 | 0 |
| hedged_asserted | 4 | 4 | 6 | 13 | 0 |

### Work list for EP-17, in order of value

1. Prescriptive: the modal in both poles (an instruction against a necessity or a judgment of the past).
2. Inferred against hedged: equally sure poles naming different evidence; a plain hedged low pole; a family
   for may, might, could. 3. Observed: take back the passive forms; evidential: cap one formula.
4. Frame: a control of equal length; stance with the person held equal, or dropped. 5. Fixed before the run:
   least group size for the coverage-free table, the unit control, a top-fiftieth blind group, second reader.

**For the operator now:** no page, no examples. In words: three scores hold by the frozen rule (obligation
wording, general statements, hedging), attribution works as a detector, inferred and stance fail, the unit
is not decided. Generality, commitment and direction of fit are distinct kinds; the scores follow word forms.

**Not checked:** tests and code conformance, model files, nulls and floors, the 20-component figures, the
deletion check, the topic table, the page, a second model. Marker and example reads were not blind.

**Planner reading (2026-12-04):** the merged record keeps its wording until EP-17 corrects it. Until then "the
sentence is favoured" and "prescriptive" without "obligation wording" are not to be quoted. Nothing is shown.

## Anchor audit 2: support ceiling, label split, marks in reach, EP-19, run support-r313 (2026-12-04)

Result set: `docs/discovery/epistemic-support-r313.md`, PR #837, head 6c2f382b1a81a7b1fba39b3d2e715f0c5a5a5da1.
Auditor: Fable, read-only, own code on the stored masked vectors. LLM-built. Readings are by an LLM
evaluator, not an expert (one reader, seed 20261204).

**Verdict: not yet, close. 1 material, 6 minor.** The figures the auditor recomputed reproduce and the freeze
holds. The whole-label result stands under every probe tried. For citation and note marks "cannot be told from
this label" is a property of the frozen probe.

### Material finding (anchor audit 2)

1. **For outside-source marks "the ceiling fails" says something about the probe, not about the label.** The
   frozen probe (30 components, penalty 1, in effect unregularised) misses one interval by 0.001. Outside
   group, 4,036 sentences, 258 marked, 22 documents:

| Probe | Gain over baseline | Within documents | "Helps" rule |
|---|---|---|---|
| Frozen, 30 components | +0.044 (0.012 to 0.078) | +0.036 (-0.001 to 0.077) | fails; passes on 1 of 12 other fold seeds |
| Full vectors, ridge 3,000 (chosen after the figures) | +0.039 (0.017 to 0.059) | +0.031 (0.010 to 0.057) | passes; also on 12 of 12 other fold seeds |
| Full vectors, ridge 10,000 | +0.023 (0.012 to 0.032) | +0.017 (0.008 to 0.030) | passes |
| Full vectors, penalty by inner document folds | +0.032 (0.002 to 0.062) | +0.027 (0.002 to 0.061) | fails by under 0.001 on the interval over random directions |

   So this label can, at the edge, show a gain. Hedged gains -0.004 (-0.007 to -0.001) and prescriptive +0.001
   (-0.002 to 0.005) there: a small real "no" for these two against citation and note marks. Repair, no new
   freeze: these rows beside the outside ceiling, cited as the audit's; result bullet 2, the six outside
   readings, EP-05 line 1 and the anchor record's result line 4 reworded.

### Minor findings (anchor audit 2)

1. Whole label: regularised probes meet the pooled conditions; it is the within-document condition that none
   of 27 probes meets. 2. "Outside source": 1,533 of 1,885 sentences carry only a note number whose content
   was never read; 352 carry a citation. Say "citations and notes".
3. In the 22 documents that use marks, 17.0 % of the plain sentences have a mark within two sentences (12.8 %
   over all documents), so a nearby mark does not explain most unmarked ones. The record should say so.
4. Deviation 1 sets blocks against frame sentences; the cleaned documents hold 52,480 splitter sentences, about
   1.3 per block. Paragraphs are still gone, and "in the paragraph" stays untested.
5. "More marked documents would help" is a guess. 6. Audit 1's minor findings 2 (weak random floor) and 4
   (masking errors) are in neither record; they were not on the EP-19 list.

### What holds

- Reproduced: ceilings and gains of the four groups, the five whole-label matched AUCs; the samples equal the
  freeze; only prose changed in the anchor record. Split read: 40 of each group, none misfiled.
- In reach: the 1,086 pairs are comparable, 23 probes fail, stopping was justified and hid nothing.
- Pointers to own parts: too few marks to say more.
- EP-05: no dimension is admitted or excluded for the flag rule; the test with the critic stays open.

**Recommendation:** keep one cheap row, citation and note marks beside a regularised ceiling with a nested
penalty frozen beforehand, and read it for attributed, the only dimension with a lead. Drop the whole-label and
the two-sentence tests as tests of help. The position anchor stays.

**Not checked:** tests and code conformance, model files, sentences without a masked vector (about 1,300 marked),
paragraphs before cleaning, the content of notes, areas, other units, a second embedding model.

**Planner reading (2026-12-04):** the merged records keep their wording until EP-20 corrects them. Until then
"cannot be told from this label" is not to be quoted for citation and note marks. Nothing is shown.

## Anchor audit 3: reworded records, new main ceiling, next-run commands, EP-20 (2026-12-05)

Result set: `docs/discovery/epistemic-support-r313.md` and `epistemic-anchor-r313.md`, PR #841, head
46e754fa190638b370e8d2ff730bd926aada1707. Auditor: Fable, read-only, own ridge fits on the stored private files.
LLM-built; no expert judged anything. Sample: 4,036 sentences, 258 marked, 22 documents.

**Verdict: not yet, close. 2 material, 5 minor.** The seven repairs of anchor audit 2 are all made and the new
ceiling reproduces to the last digit. Its pass turns on the fold split, and surface cues reach the same gain.

### Material findings (anchor audit 3)

1. **The pass of the new ceiling depends on the fold split, so "does not help" hangs on a seed.**

| Variant (citations and notes) | Gain over baseline | "Helps" rule |
|---|---|---|
| Frozen recipe, outer seed 16, inner seed 19 | 0.039 (0.016 to 0.059) | passes |
| Same, inner seed 101 / 102 | 0.034 (0.014 to 0.054) / 0.033 (0.003 to 0.061) | passes / fails by under 0.001 |
| Same recipe, 8 other outer seeds | 0.019 to 0.034 | passes on 5 of 8 |
| Fixed penalty 3,000, the same 8 seeds | 0.026 to 0.038 | passes on 8 of 8 |
| Penalty chosen by inner AUC instead of log loss, 3 inner seeds | 0.026 to 0.029 | fails 3 of 3 |
| Grid without 3,000 | 0.011 to 0.026 | passes on 1 of 3 inner seeds |
| Baseline penalised like the vectors | 0.008 (-0.034 to 0.063) | fails |

   The rule has no "not decided" reading: attributed gets "does not help" with a gain of 0.026 (0.002 to 0.049).
   "Does not help" is to be taken back for attributed, general, inferred and the headline scores together. For
   the next run: "no gain" only when the upper end of the interval is under 0.02, otherwise "not decided", and
   the ceiling over fold seeds named beforehand. → EP-23.
2. **Surface cues with no model in them reach the ceiling, and the attributed lead disappears beside them.**
   Sixteen cues of the masked text (word length, digits, years, capitals, punctuation, masking residue), written
   once, gain 0.042 (0.017 to 0.066), within documents 0.039 (0.010 to 0.068), and pass on 7 of 9 fold seeds. Mean
   word length alone gains 0.034, mostly between documents; the masking residue alone gains nothing, so the mark
   does not leak. The full vectors over the surface model gain -0.003 (-0.035 to 0.027); vectors and cues together
   over the cues 0.021 (0.003 to 0.038). Attributed over the surface model gains 0.001 (-0.011 to 0.012). A
   surface-cue model, fixed in the freeze, becomes a rival in the next run. → EP-23.

### Minor findings (anchor audit 3)

1. Another inner split is enough to explain the difference from audit 2's nested figure; not proven. 2. No sign of
tuning, and it cannot be excluded: the grid is centred on the value known to pass. 3. A single score passes the
rule only if it is about as good as the trained probe (the label's own direction gains 0.017 and fails); the
record should say so. 4. The support record's Result section ends at the audit's probe and not at its own check;
the anchor record's proposal line 4 proposes a use no run tested, and line 6 names the weak random floor. 5. Next
run: the `known` text overlooks that the ceiling's gain over markers changes with lexicon 5; six or seven rows are
read without a correction for their number; no expected reading per dimension.

### What holds

- The recipe is sound: the penalty is chosen inside the training documents only.
- Hedged, -0.004 (-0.007 to -0.001), and prescriptive, 0.001 (-0.002 to 0.005): no gain above 0.005 in predicting
  citation and note marks in these 22 documents. This says nothing about support, the critic or other directions.
- The ceiling's gain is not one document or one area. No claim of help, of critic performance or of missing support
  was found in either record.

**Not checked:** tests and code conformance, whole-label, pointer and reach ceilings beyond the stored files,
matched AUCs, topic within a document, the content of notes, model files, anything of EP-17 or lexicon 5, a second
embedding model. The surface cues are one set of the auditor's choosing.

**Planner reading (2026-12-05):** PR #841 was merged with its wording; EP-23 corrects it. Until then "does not
help" for attributed, general, inferred and the headline scores, and the lead of attributed, are not to be quoted.
The anchor is not run on the EP-17 directions before EP-23. Nothing is shown.

## Audit 5: pilot run ep17, pairs that differ only on the target, EP-17 (2026-12-05)

Result set: `docs/discovery/epistemic-dims-pilot-ep17.md` (PR #845, head 19dfb01, not merged), private run `ep17`.
Auditor: Fable, read-only, own code on the stored vectors (marker matcher, AUC, document bootstrap of 200 to 300
draws, unit control); nothing embedded again. LLM-built. Readings are by an LLM evaluator, not an expert, and of the
same model family as the run's passing writers and both its readers: one reader, seeds 5505 (pairs) and 5506
(sentences), writer and group hidden until labelled.

**Verdict: not yet. 2 material, 7 minor.** The record is honest, the order holds and every figure checked reproduces.
But "no dimension is distinct" is an answer of the rule, the markers and one faulty pair set more than of the
dimensions. General (high) and the frame detector keep their evidence, stance and inferred cannot pass at all.

### Material findings (audit 5)

1. **The prescriptive pairs are two unrelated contrasts, and the one that carries the figure is tense.** Of 284
   headline pairs, 143 set the modal against the modal with "have" and a participle, 141 against a necessity; every
   "should" and "ought to" pair is of the first kind, every "must", "has to" and "needs to" pair of the second. The
   two half directions have cosine 0.125 and their scores correlate 0.141. Past-judgement half: marked sentences
   0.810 inside documents, but its agreement with the general markers is 0.464 against 0.136 with its own, and
   past-auxiliary sentences stand at 0.242. Necessity half: marked 0.626 (0.596 to 0.663), imperatives and directive
   phrases without a modal 0.630, marker-free "must" 0.468, correlation with the inferred score -0.660. So the 0.795
   is mostly "not past", and the row margin of general (0.315) and the -0.657 with inferred come from this set. The
   code leaves the aspect check off for this dimension; the record names the modal exception only. The form came
   from audit 4's work list, not from the lane. Repair, no freeze: say so; row "audit 3, material 2" is not
   "repaired" for this set; "may be part of what it reads" becomes "is", with these figures cited as the audit's.
2. **"No dimension is distinct" and "the pairs cause this, not the markers" hold only as rule output.** (a) Stance
   and inferred cannot pass whatever the pairs: a direction taken from their own marked sentences (33 documents
   fitted, 32 judged) gives column margins -0.272 and -0.312; general and hedged pass both margins there. (b) Frame
   and hedged fail on each other by a hair: 0.474, upper bound 0.513 and 0.523 on my seeds (limit 0.5); hedged's
   column bound is -0.010 to -0.013. With the pairs of all four writers frame meets all six conditions (0.414, upper
   bound 0.451; margins 0.151 and 0.149; leakage 0.279; writers 0.605; generations 0.533, median 0.701; high pole
   0.733); hedged's bound is then 0.002, not callable. (c) General fails only its row margin, and its marker is a past
   auxiliary (11,327 of 12,620 low hits; audit 3 minor 3, "not addressed"): without that family its agreement with
   the prescriptive score is 0.018 (own 0.159, hedged 0.133); with the prescriptive direction left out the largest
   other is stance (-0.156), margin 0.031, bound -0.035. The first sentence is true; the second is true only as "same
   shapes under lexicon 4". Repair: reword both result lines, and show the all-writer shape.

### Minor findings (audit 5)

1. EP-24: the member-mean figure is missing beside the window agreement (0.224, 0.246; mine for the control 0.225,
   0.248) and marked-only agreement. The rise from 0.187 is aggregation. The mean hides opposite signs: general
   0.324 against 0.260 and 0.393 against 0.297, frame 0.237 against 0.271, hedged 0.175 against 0.202.
2. The replacement is a choice made after the result: by the frozen rule five dimensions were "not measurable" after
   the first read; the new writer's instructions are dated 13 s later, with notes on form, and the first reader knew
   the sheet held one writer. It does not flatter the result (finding 2b). The 0.945 to 0.968 is Claude against
   Claude; headline against cloud-only scores: 0.73 (inferred), 0.81, 0.88, 0.91, 0.95, 0.98 (stance).
3. Stance now reads a self-reference phrase: 341 sentences with "this" or "the present" before study, paper or
   report stand at 0.916 on the low side; "present" is in 63 % of the low poles. One cue replaced another.
4. Hedged is not specific. With length and document removed: own 0.709, own-stance marked 0.692, prescriptive marked
   0.683. The added phrase is not the cause (cosine 0.238 with the neutral-phrase direction; 0.760 without it).
5. General: "the" is in the low pole only in 99 % of the pairs, and the low pole is the longer in all. The score
   correlates -0.309 with the share of the, this, that; high pole 0.683 with that, length and document removed.
6. Marker reads: 90 verdicts 14 s after the sample, by the pattern writer; hedging modals at 0.73 (floor 0.70).
7. Second blind pass 17 s after the first (the record says "minutes"; it calls 0.944 an upper limit).

### State words of the record

- Audit 4: material 1 right (minor 1); material 2 right, understated (material 1); minor 1 to 6 right.
- Audit 3: material 1 half right (minor 3); material 2 right for frame, inferred, general, hedged, **wrong for
  prescriptive**, stance by a noun swap; material 3 right (0.664 against 0.625); minor 1 to 5 right.
- Unit "not decided": right. The design cannot favour a window: markers and directions are sentence instruments.

### What holds

- Reproduced: 24 code and data files, 46 raw files, 6 headline files and the pair vectors equal the freeze; all pole
  AUCs of three sets, also with length and document removed; both margins (bounds within 0.006); both matrices;
  leakage; stability; the ep11 correlations; the modal table; first person; the wording cap (0.482 of 220); the unit
  table (0.752, 0.699, 0.676; controls 0.715, 0.699; effects -0.016, -0.022); the blind tally from labels and key.
- Order by files: definitions and read rule 22:50:39, lexicon without counts 22:53:30, verdicts 22:53:58; first
  read 00:38:55; pair vectors 01:23:01, freeze 01:23:30, blind items 01:23:56, labels 01:24:35 and 01:24:52, key
  and figures 01:45:28. The code of the freeze is the code of the head.
- Shared cues: no frame pair carries a lexicon word; 4 to 28 pairs in four sets; prescriptive 85 of 284.

### Own blind reading (pairs: differ only on the target; sentences: read as the high pole, bottom as the low)

| Dimension | Headline pairs, of 16 | Cloud pairs, of 16 | Top fiftieth, of 5 | Top tenth, of 9 | Run, of 14 | Bottom, of 9 | Marker-free top as high |
|---|---|---|---|---|---|---|---|
| attribution_frame | 16 | 9 | 2 | 5 | 5 | 9 | 5 of 12 |
| stance_other_own | 13 | 6 of 8 | 0 | 1 | 2 | 1 | not counted |
| inferred_observed | 15 | 1 | 1 | 2 | 2 | 2 | not counted |
| general_particular | 15 | 3 | 5 | 4 | 8 | 4 (3 as high) | 8 of 12 |
| prescriptive_descriptive | 4 (14 if the perfect is allowed) | 0 (6) | 3 | 2 | 6 | 8 | 0 of 8 |
| hedged_asserted | 16 | 4 | 3 | 2 | 5 | 9 | 2 of 8 |

### Work list, in order of value

1. No fourth pair set for six dimensions. By D-026: stance and inferred vs observed are dropped as directions
   (three runs, three pair designs, no margin ever held; 51 to 324 marked sentences; another's stance stands at 0.894
   on the frame score and goes there). Obligation and hedging are kept as marker scores: with modal and tense held a
   direction reads 0.63, and no marker-free top sentence reads as an instruction (0 of 8; run 2 of 18).
2. The outside anchor (EP-16, EP-23) on what has evidence: general (high), the frame detector, the two marker scores.
3. Before any next run, one rule change, both reported: margins from the coverage-free table, not from Spearman
   over markers of 0.9 % to 34.5 % coverage; a particular pole that is not a past auxiliary. 4. EP-21, EP-24.

**For the operator now:** no page, no examples. In words: with stricter pairs one score holds up by reading, general
statements; attribution works as a detector; obligation and hedging are word lists, the directions add nothing
shown; whose stance it is and inferred against observed are not measurable this way. The unit is not decided.

**Not checked:** tests and code conformance, nulls and floors, the deletion check, the 20-component figures, the
topic table, the ep11 rewording beyond its markers, a second model. One reader, 5 to 16 items a cell: rough shares.

**Planner reading (2026-12-05):** three passages of the ep17 record were corrected before the merge (head 86165a9, marked ‡), no
figure of the run changed; 143 and 141 pairs, 0.125, 0.810 and 0.626, and 0.414, 0.151 and 0.149 were recomputed by the reviewer.
Work list 1 is followed: no fourth pair set. Stance and inferred against observed leave the set that is judged, as the D-026 reading
allows; their figures stay published. Keeping obligation and hedging as marker scores alone is not covered by D-026, which asks for two
measurements that agree: it is a proposal, open (EP-06). Work list 3 goes into EP-21. Nothing is shown.

## Audit 6: pilot run ep21, two rules and a judged set of four, EP-21 (2026-12-05)

Result set: `docs/discovery/epistemic-dims-pilot-ep21.md` (PR #850, head 4386b8b, merge d0a7377), private run `ep21`.
Auditor: Fable, read-only, at the pinned head before the merge (D-023, D-014). LLM-built. Own code on the stored vectors for
directions, AUC inside documents, margins and a document bootstrap (400 draws, seed 6606; 300 draws, seeds 6607 to 6609, for
correlations); nothing embedded again; the marker matcher and the pair selection are the head's own. Readings by one LLM evaluator,
not an expert, of the same model family as the run's writers and readers: seed 6611 (blind sentences) and 6612 (marker hits).

**Verdict: not yet. 2 material, 6 minor.** The record is honest, the order holds, every figure checked reproduces, and the negative
result is stated plainly. The new rule is not a stable instrument: two of its four headline answers flip under an equally reasonable
reference group. Obligation and hedged do not measure what their names say. General (high pole) and the frame detector keep their
evidence.

### Material findings (audit 6)

1. **The new rule's answers for general and obligation come from its reference groups; hedged's do not survive length control.**
   Each marked group is set against the marker-free sentences of its own dimension: on the general direction, general's group against
   26,250 sentences, obligation's against 37,740, the difference mostly the 11,350 past-auxiliary sentences lexicon 6 took out of
   general's reference. Marker-free past-auxiliary sentences stand at 0.274 (0.241 to 0.294) on the obligation score. Margins
   (column / row, bounds in brackets), headline set, four rivals, least group 300:

   | Variant | General col | General row | Obligation col | Obligation row | Hedged col | Hedged row |
   |---|---|---|---|---|---|---|
   | Frozen rule (reproduced) | 0.019 (-0.044 to 0.053) | 0.101 (0.033 to 0.136) | 0.102 (0.069 to 0.151) | 0.084 (0.054 to 0.100) | 0.049 (0.010 to 0.103) | 0.067 (0.039 to 0.116) |
   | One reference for all (19,981 free of all four) | 0.070 (0.015 to 0.093) | 0.091 (0.032 to 0.124) | -0.039 (-0.081 to 0.013) | -0.028 (-0.058 to -0.004) | 0.034 (0.005 to 0.077) | 0.023 (0.003 to 0.076) |
   | Reference = marker-free of the direction's dimension | 0.076 (0.020 to 0.107) | 0.030 (0.008 to 0.068) | 0.119 (0.083 to 0.159) | 0.077 (0.044 to 0.097) | 0.043 (0.007 to 0.094) | 0.087 (0.058 to 0.136) |
   | Length and document removed | 0.039 (-0.015 to 0.090) | 0.073 (0.032 to 0.099) | 0.081 (0.048 to 0.127) | 0.105 (0.068 to 0.125) | 0.026 (-0.035 to 0.091) | 0.002 (-0.050 to 0.061) |
   | Length-matched | 0.026 (-0.013 to 0.086) | 0.074 (0.047 to 0.096) | 0.082 (0.051 to 0.121) | 0.099 (0.062 to 0.119) | 0.030 (-0.031 to 0.096) | 0.014 (-0.032 to 0.067) |

   With one reference, general passes and obligation fails both margins, the reverse of the frozen answer; frame passes in every
   variant. All writers: hedged's row fails with length and document removed (-0.057 to 0.057) and length-matched (-0.042 to 0.064).
   Six rivals: the bound of 300 lies between groups of 273 and 324; at 200 and 300 frame and hedged fail the column, at 350 and 500
   both pass. Removing dates and times makes general's row fail; removing hedging modals makes hedged's column fail. The rule also
   penalises real co-occurrence: 12 of 20 obligation-marked sentences read as statements about a kind or a rule. Shaped by ep17? File
   order holds (code 02:31:11, freeze 02:31:29, blind items 02:31:46, figures 02:45), but the ep17 record had printed the column
   figures of general and obligation; no sign of tuning toward a good figure (the outcome is negative). Repair, no new freeze: the
   variant table in the record; obligation's "separate" and "one-sided (high)" reworded as answers of this reference choice. Blocks
   any use of the new rule for EP-06.
2. **Obligation and hedged are not measured as directions; their pole figures are tense, negation and sentence build.** Still present
   from audit 5 (material 1, minor 4). Obligation read as the pole: top fiftieth 2 of 10, top tenth 3 of 10, middle 0 of 8; high pole
   0.795 against all marker-free, 0.728 (0.705 to 0.749) without past auxiliaries, 0.661 among past-auxiliary sentences only; in the
   19,981 sentences free of all markers: negation 0.283, but/however/although 0.350, because/therefore 0.388; cutting the marker
   closes -2 % of the gap. Hedged read as the pole: 4 of 10, 3 of 10, 0 of 8; long sentences 0.726, but/however 0.736, if/whether
   0.706, "that" 0.700, negation 0.692 against a marked pole of 0.760 (0.709 with length and document removed); Spearman with word
   count 0.419; hedge words outside the lexicon 0.786 (1,090 sentences), so some hedging, not apart from sentence build. Repair: no
   threshold for either as a direction; the "measurable" cells reworded with the tense and length figures beside them.

### Minor findings (audit 6)

1. The new particular family is mostly one noun (0.54 of 1,336 hits; 61 % in three documents); precision 19 of 20; the cue is the
   determiner (topic word alone 0.510); the score against the share of the, this, that is -0.327 (-0.364 with length and document
   removed).
2. Frame against hedged still decided by a hair: 0.474, upper bounds 0.517 and 0.524 (limit 0.5); 0.436 with length and document
   removed; all writers 0.403.
3. Reporting verbs at the floor: 22 right, 6 wrong, 2 unclear of 30; narrowed quotations 18, 1, 1 of 20.
4. Audit 5 material 2a is "dropped from the judged set", not "repaired"; the length check removes none of the headline pairs.
5. General grades weakly below the very top: 7 of 10, 5 of 10, middle 3 of 8; bottom as particular 5 of 8.
6. Reads fast and by the pattern writer (49 s and 39 s for marker verdicts, 20 s for 240 blind labels, 13 s to the second pass).

### State of the audit 5 findings

Material 1 still present (tense, as material 2 above); 2a dropped from judging, not repaired; 2b shown, close call still present and
not length-robust for hedged with all writers; 2c marker repair right, the new failure made by the reference groups. Minor 1 and 3 not
addressed, 2, 6 and 7 still present, 4 still present and wider, 5 still present. Stream audit 2 findings 4, 5 and 7: as recorded,
with minor 4.

### What holds

The 24 frozen files equal the head; group sizes, the coverage-free table, both rules' margins and the blind tally reproduce.
General, high pole 0.707 (0.680 to 0.724), lowest of 15 documents 0.620, 0.692 without the three largest. Frame, high pole 0.745,
lowest of 18 documents 0.571; bottom read as the plain side 8 of 8. Document share of score variance 6 % to 14 %.

### Work list (audit 6)

1. Record, no new freeze: the variant table; tense and length figures beside obligation and hedged; obligation's deletion figure in
   the result lines; "dropped" for 2a; the one-noun share.
2. EP-06 proposes figures only for what has evidence: the general high pole and the frame detector. Obligation and hedging as marker
   scores outside the G-01 claim, or left out: the operator's decision.
3. Before any distinctness figure is used: one rule on the stored vectors, fixed before the run, published with its variant table;
   one reference group for all; past tense, negation and length as named rival groups or strata; the rival's group without sentences
   marked on the judged dimension.
4. A cap on one wording for every marker family; the outside anchor (EP-16, EP-23) for general and frame before anything is shown.

Not done by the auditor: tests and code conformance (the PR review did that), the synthetic tests, unit comparison, deletion check,
nulls and floors (read only), stance, inferred, windows, a second embedding model. One reader, 8 to 30 items a cell.

**Planner reading (2026-12-05):** merged after review with 0 material findings (the record is honest about its figures); the audit's
repairs are work list 1 as row EP-26 (record only) and work list 3 as row EP-27; work list 2 goes into EP-06; work list 4 into EP-26
and the anchor re-run. Nothing is shown to the operator.

## Structure audit 3: part 2a on surrogates, EP-25 (2026-12-05)

LLM-built audit (Fable), read-only, of PR #863 at head aab82b6; no expert judgment. **Verdict: not yet, close, 3 material, 7 minor.**
What holds: no detector figure on the real scores; tuning seeds disjoint from final seeds apart from M2; whole-rule false alarm rate
0.043 on 1,000 fresh surrogates (record 0.058); freeze and run refusals; memory; privacy of the diff.

- M1: the record says the marker groups (0.4 to 1.8 SD) are below "groups" in every one-dimension row; its own table shows a 30 % group
  with a narrower spread at 1.8 SD read "groups" (20 of 20 on fresh seeds), and two-against, spread, 30 % at 1.0 SD in 16 of 20.
- M2: the final table reused the per-cell seeds of an earlier run (same master seed) after the rule changed; "not used before" is false.
- M3: most cells, including threshold cells, have 8 seeds, not 20; halves on all four dimensions at 1.4 SD is 8 of 8 in the record and
  14 of 20 on fresh seeds.
- Minor: power drops filtered before flagging (91 drops, 25 of at least 0.1, 3 flagged); freeze does not check the surrogate fit or tie
  the bank to the code hash; a second freeze is not refused; null-mask anchor rate (0.028) not in the record; small items.

**Planner reading (2026-12-05):** the code is sound; the repair is a rerun under a new master seed with 20 seeds per cell, the
rewording of M1 to what the new table shows, and the minor freeze checks, as R313/A38 on the same PR. Rule and bounds stay as
decided. Nothing is shown to the operator.

## Audit 7: run ep30, the frozen dimension run on frame version 3, EP-30 (2026-12-05)

Result set: `docs/discovery/epistemic-dims-run-v3.md` (PR #869, audited head f091767, merged head 8a656c4), private run
`ep30`. Auditor: Fable, read-only, own code on the stored version-3 vectors (D-023, D-014). LLM-built audit, one model reader, no
expert judgment; nothing was read by an evaluator and nothing embedded. Numbers only.

**Verdict: not yet, close. 1 material, 5 minor.** Every figure recomputed matches to four decimals, the freeze and the order hold,
and nothing moved against ep21 and ep27 beyond what 322 changed sentences can cause. The one material point is how the record
explained the failed window expectation.

### Material finding (audit 7)

1. **The window expectation was already false on ep21's own figures; the record said the opposite.** Window pole figure against
   the member-sentence mean, ep21 then ep30: hedged, window of two, 0.032 and 0.032; frame, window of three, 0.024 and 0.023;
   general, window of three, 0.022 and 0.022; hedged, window of three, 0.043 and 0.043 (bound 0.02). Version 3 did not cause the
   failure. All 8 window pole figures lie below their member mean and all 8 resample intervals exclude 0, obligation's included
   (-0.014 to -0.005 and -0.019 to -0.008): its "within the bound" is a threshold outcome. **Consequence for D-028:** the check
   kept beside the exception has failed since ep21, so the exception as a whole comes back for a decision, not only the 16
   flagged figures. Sentence figures are untouched. Repair, record only, no new freeze: made before the merge (head 8a656c4).

### Minor findings (audit 7)

1. Obligation and hedged poles stood without their rival figures: obligation 0.795 against its own marker-free sentences, 0.689
   (0.660 to 0.714) against the one reference, negation at -0.320 on its direction against the group's own 0.183; hedged 0.759,
   and 0.709 (0.660 to 0.767) with length and document removed, Spearman with word count 0.419. Added to the record before the
   merge.
2. Four of the eight pole "material" flags are not settled by their interval (frame -0.024 to -0.016 and -0.029 to -0.020;
   general -0.023 to -0.000 and -0.038 to -0.005); hedged is settled as material, obligation as not material.
3. General's "undecided" with all writers is seed-fragile: row lower end -0.002 with seed 313, +0.002 with the auditor's seed.
4. "No margin moved by more than 0.003" holds for the values (largest 0.0030); interval ends moved by up to 0.004.
5. The record does not print the version-3 group sizes: reference 17,232 to 17,134; past auxiliary 11,350 to 11,376; negation
   7,475 to 7,501; frame 3,305 to 3,296; hedged 1,703 to 1,707.

### What holds

- Freeze: all 31 code hashes equal the head; vectors, units, frame, pair vectors and the old-run files equal their hashes; the
  rule equals ep27's. Order: code commit 06:19:05, freeze 06:19:09, run output 06:20:02, record commit 06:29:58; expected
  readings inside the freeze.
- Poles reproduce: frame 0.743, general 0.706 (low 0.658), obligation 0.795, hedged 0.759. Rule: all 7 variants by 4 dimensions
  reproduce and match ep27 in all 28 cells. Windows: all 24 figures and member means reproduce; 16 material.
- Change against ep21 and ep27: poles at most 0.002, margins 0.003, window figures 0.006.
- Surface cues and topic (auditor's own): frame among quotation-mark sentences only 0.674 (0.650 to 0.707); without the three
  largest documents frame 0.745, general 0.710, obligation 0.684, hedged 0.802.

### T1 and T2 of the draft stopping rule on version 3 (a reading for the planner, not a G-01 verdict)

The rule is `docs/discovery/epistemic-convergence-r313.md` section 2, a draft the operator has not confirmed. T1: the high group
against the one reference, inside documents; "all matched" = length, past, negation, first person, quotation marks,
determiner-share class and modal word at once.

| Dimension | T1 | T1 figures | T2 | T2 figures |
|---|---|---|---|---|
| Frame | pass, on the rivals measured | 0.759 (0.738 to 0.773); lowest single rival 0.714; all matched 0.720 | pass | 7 of 7 distinct |
| General, high | pass, on the rivals measured | 0.726 (0.704 to 0.741); lowest single rival 0.709 (determiner share); all matched 0.649 | pass, by a hair | 6 distinct, 1 undecided (-0.002) |
| Obligation | pass, narrowly | 0.689 (0.660 to 0.714); lowest single rival 0.672; all matched 0.731 | fail | 6 not distinct, 1 undecided; column -0.137 |
| Hedged | pass | 0.791 (0.764 to 0.834); lowest single rival 0.717 (0.660 to 0.780); all matched 0.759 | fail | 5 not distinct, 2 undecided; row -0.059 |

Limits: the modal word cannot be matched (the reference holds no such sentence), only removed; past tense cannot be told for
general (1 marked sentence); quotation and determiner share use the auditor's own crude patterns.

**Not checked:** ep21 and ep27 values (re-read), stance and inferred (re-read), tests and mutations (the PR review ran the
targeted tests: 33 OK), the frame and vector builds. A run deleted before the freeze would leave no trace.

**Planner reading (2026-12-05):** the record was repaired by a fixer before the merge and re-reviewed with 0 material findings.
Left as residuals of the merged record: its line "ep30: 0.033" for hedged, window of two, should read 0.032; the 0.689 figure
should carry "audit 7; not in run.json" directly beside it; one bullet still names only three dimensions for unusable window
figures. No window figure is quoted anywhere until D-028 is decided again (news item `d028-window-check`). The T1 and T2
reading agrees with the strategic record: frame and general pass both on the rivals measured, obligation and hedged fail T2.
Nothing is shown to the operator.
