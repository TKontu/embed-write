# Strategic evaluation: is D-026 converging? (R313, 2026-12-05)

**LLM-built.** Written by the round planner (Claude Fable, D-014) on the operator's authorisation, passed on by
the loop manager on 2026-12-05. It is a reading of the records on main at 9bbb7d7, above all
`docs/discovery/epistemic-dims-audit-log.md`. No new measurement was made for it. Every figure is quoted from an
audit or a run record, and every reading in those is by an LLM evaluator, not an expert. Counts only, no corpus
text. Nothing here is a G-01 verdict or a threshold; the stopping rule in section 2 is a **draft for the operator
to confirm** (news item `d029-stopping-rule`), not a ruling.

## Verdict

**Converged for two dimensions, not converging for four; the loop has been polishing since audit 3.**
"Converged" here means the evidence stopped improving, not that it is strong.

- **General statements (high pole)** and the **attribution frame (as a detector)** reached their present
  evidence by audit 3 and have not improved through three more runs. More iteration of the same kind will not
  change them much. They are ready to be judged against a fixed rule and shown.
- **Obligation and hedging** are word lists. The directions add nothing shown to the markers, and three runs
  with three pair designs have not changed that.
- **Whose stance it is** and **inferred against observed** are not measurable by a direction per sentence.
  They already left the judged set (audit 5).
- What kept the loop busy after that is the instrument, not the dimensions: rules, reference groups, records,
  freezes and a frame change after which 322 of about 40,800 sentences are kept in only one of the two versions.

## 1. Convergence read

Twelve strong-model audits in R313: six of the dimensions, three of the outside anchor, three of the structure
check. Eleven read "not yet"; one (structure audit 2, a record repair) found nothing material.

| Audit | Run | Verdict | Material | The new surface feature it found |
|---|---|---|---|---|
| 1 | r312 | not yet, close | 5 | sentence length (correlation up to 0.41); tense; first-person pronouns as the "own" pole |
| 2 | r313 | not yet, close | 4 | proper names and numerals; tense (agreement with the past-word family alone was 0.549) |
| 3 | ep15 | not yet | 3 | first person (stance: 0.505 between marked and merely first-person); stock reporting words; length (frame pole longer in 431 of 431 pairs) |
| 4 | ep11 | not yet | 2 | the modal word (marker-free "must" at 0.960 on the prescriptive score) |
| 5 | ep17 | not yet | 2 | tense again (143 of 284 obligation pairs are a perfect-tense contrast); the determiner (in the low pole only in 99 % of general pairs); a self-reference phrase for stance |
| 6 | ep21 | not yet | 2 | negation, connectives and sentence build (obligation, hedged); length (hedged row fails when length is matched); the reference group decides two of four answers |
| Anchor 1 to 3 | r313 directions | not yet, close (3 times) | 1, 1, 2 | the label could not show help; the pass hangs on a fold seed; sixteen surface cues gain 0.042, as much as the full vectors |

**What improved, and stayed improved**

- The sentence frame: from an untracked script that dropped 49.1 % of source sentences to tracked, hashed
  code (versions 2 and 3).
- Shared marker words are not the explanation: marker lists are disjoint (0 overlapping spans in 30,849
  matches, audit 3), and directions from pairs without marker words keep the agreement (audit 1).
- Pair quality: pairs read as differing only on the target rose from 55 of 144 (audit 3, four dimensions) to 79 of 96
  headline pairs (audit 5, six dimensions).
- The statistic: from a tie-laden Spearman with a null that was a floor, to pole figures inside documents,
  to one rule with one reference group whose published variants never flip a decided answer (EP-27).
- Honest naming: one-sided poles, "obligation wording", "first person", "not decided" for the unit.

**What has not improved since audit 3** (the directions and the lexicon changed between the columns, so the
figures are not one series)

| Dimension | Audit 3 | Audit 4 | Audit 6 / EP-27 |
|---|---|---|---|
| General, high pole (marked against unmarked, inside documents) | 0.780 | 0.772 | 0.707 (0.680 to 0.724); distinct in 6 of 7 variants |
| Attribution frame, high pole | 0.733 | not stated (frame unchanged) | 0.745; distinct in 7 of 7 variants |
| Obligation, top sentences without a marker read as the pole | 3 of 6 | top tenth: 18 % marked, 32 % carry a modal word | 0 of 8 (audit 5); not distinct in 6 of 7 |
| Hedged, top tenth read as the pole | 10 of 14 | 4 of 14 | 3 of 10; not distinct in 5 of 7 |
| Inferred, margins | fail | fail | cannot pass even with a direction from its own marked sentences (-0.312) |

**What keeps recurring, and why**

Every audit found a surface feature the scores follow, and every repair replaced one cue with another (audit
5 says so in those words). Three causes, in order of weight:

1. **In this corpus the distinction is its surface form.** An obligation is said with a modal, a hedge with a
   hedge word, a past event in the past tense, a general statement without a definite determiner. A direction
   taken from the difference between two poles picks up whatever differs most regularly between them. When
   one cue is held equal in the pairs, the next most regular cue carries the contrast. For obligation and
   hedging nothing is left once the word is held equal (cutting the marker closes -2 % of the gap; 0 of 8).
   This is a property of the method, not a fault of one pair set.
2. **The check is circular without an outside fact.** Markers are surface features by design, and the
   requirement that markers and directions agree rewards whatever surface they share. The outside anchors so
   far are weak: position gives a small effect for one score, and for citation marks cheap surface cues do as
   well as the vectors. No anchor figure exists for the directions that are judged now (all four anchor lanes
   used the r313 directions, replaced twice since).
3. **The audits have no fixed bar.** Each audit may name a new rival feature, and each has. Without a list of
   rivals and floors fixed beforehand, "not yet" is always reachable, and each "not yet" made one to three new
   rows. Of the 22 rows EP-09 to EP-30, seven are measurement runs on the dimensions (EP-09, 15, 17, 18, 21,
   27, 30; EP-11 is counted as its vector step), four are anchor work,
   two the structure check, and nine concern frames, units, records, the page and freezes.

## 2. Stopping rule (draft D-029, for the operator to confirm or change)

Applied per dimension to **one frozen run**, sentence unit, inside documents, with one reference group for all
groups (the EP-27 form). The floors are proposals.

**Rival list, fixed:** document, length (word counts within a factor 1.1), past tense, negation, first person,
quotation marks, determiner share, modal word. A new rival found later goes on the list for the next version.
It reopens a verdict only if its group stands further from the reference than the dimension's own group.

| Test | A dimension passes when |
|---|---|
| T1 Holds under controls | its marked group stands at 0.65 or more against the reference on its own direction (lower end of the interval at 0.60 or more), and stays at 0.60 or more with each rival on the list matched or removed |
| T2 Distinct | the EP-27 rule reads "distinct" as frozen, no published variant reads "not distinct", and at most one reads "undecided" |
| T3 Agrees beyond the words | of at least 20 top-fiftieth sentences without any marker, two in three read as the pole, by a reader outside the pair writers' model family or by the operator's own sanity check |
| T4 Outside check | on the anchor with the surface-cue rival (EP-23 readings) it reads "helps" at least once. "Not decided" leaves the dimension provisional; "no gain" beside a ceiling that passes parks it |

**Outcomes**

- **Ship as a score:** T1, T2 and T3 pass. It enters the G-01 proposal (EP-06) and the operator's page. T4 is
  shown beside it.
- **Ship as a detector:** T1 and T2 pass, T3 fails or is still open. It is used only where a marker fires and the direction
  agrees; no claim is made about sentences without a marker.
- **Marker score only:** T2 fails and the word list passes its precision read (0.70 per family). The word
  list is kept under a plain name ("obligation wording"), outside the G-01 claim. Whether it may stay in the product is the operator's question in EP-06.
- **Parked:** T1 fails, or T2 fails without a usable word list (fewer than 300 marked sentences, or a
  family under the floor). No further run under this method.

**Budget:** the verdict is read from the first frozen run after confirmation. One repair run per dimension at
most. Audits judge against this rule and list anything else as minor.

**Each dimension against it now** (evidence on frame version 2; to be read again once on EP-30's version-3
figures and on the anchor run EP-31, both running):

*Correction (planner, R313 part 37, after the page audit on PR #890):* "evidence on frame version 2" is too wide for
the blind reads. Of the attribution frame's T3 reads, 5 of 12 is on frame version 2 (audit 5, run ep17); both 3 of 10
are on frame version 1 with earlier forms of the direction (audit 3, run ep15; audit 2, run r313). No read is on
frame version 3. The states in the table are unchanged.

| Dimension | T1 | T2 | T3 | T4 | Now |
|---|---|---|---|---|---|
| General vs particular, high pole only | pass on the rivals measured: 0.707 (0.681 to 0.724), 0.704 (0.676 to 0.720) with length and document removed (ep21); not tense (audit 3); first person, quotation marks and the modal word wait for EP-32 | pass: 6 distinct, 1 undecided | **open**: 8 of 12 top sentences without a marker (audit 5), under the 20 asked for and read by the same model family | open (EP-31); the r313 score read no gain on citation marks, ceiling not decided | **ship as a detector, provisional; as a score only if T3 passes (the operator's sanity check)** |
| Attribution frame | pass on the rivals measured: 0.745 (0.728 to 0.759), 0.716 (0.692 to 0.734) with length and document removed (ep21); the rest wait for EP-32 | pass: 7 of 7 | fail: 5 of 12, 3 of 10, 3 of 10 | open (EP-31); the r313 score added 0.001 to surface cues | **ship as a detector, provisional** |
| Obligation | passes the floor on the rivals measured: 0.795, and 0.661 among past-tense sentences (audit 6) | fail: not distinct in 6 of 7; negation stands further than its own group by 0.137 | fail: 0 of 8 | no gain (r313) | **marker score only; direction parked** |
| Hedged | passes the floor on the rivals measured: 0.760, and 0.709 with length and document removed | fail: not distinct in 5, undecided in 2; the row margin fails when length is matched | fail: 2 of 8 | no gain (r313) | **marker score only; direction parked** |
| Stance (other vs own) | reads first person, then a self-reference phrase | cannot pass; 51 to 324 marked sentences for stance and inferred | 2 of 14 | not run | **parked** |
| Inferred vs observed | 51 to 324 marked sentences | cannot pass (-0.272 and -0.312 from its own marked sentences) | 2 of 9 | no gain (r313) | **parked for this method; see 3c** |

The unit (sentence or window) is "not decided" and stays so: the sentence remains the working default.

## 3. The method is the limit for four dimensions. Proposed change

a. **No fourth pair set, and no "minimal pairs only" run.** EP-17 was that run: 79 of 96 headline pairs
   differ only on the target, and the cue moved instead of going away.
b. **Surface features become part of the instrument, once.** Every figure is reported raw and with the fixed
   rival list matched or removed (EP-27 already does this for length, past tense and negation; first person,
   quotation marks, determiners and the modal word are added). One run on the stored vectors, about a minute
   of CPU, after the operator confirms the rule: row EP-32. This is T1, not a new research line.
c. **Inference and missing support go to the slow layer.** Whether a claim is inferred, and whether its
   grounds are given, is a relation between sentences. Three per-sentence designs failed. The architecture
   leaves the slow layer's role for these dimensions open, and D-027 names the critic as the second outside
   anchor. First step, EP-05 re-scoped: a critic (two models, D-019 trial models allowed) reads a seeded
   sample of claims with their neighbourhood and marks "grounds given in reach or not"; agreement between the
   two critics is reported; then the EP-23 rule asks whether general, frame and the two word lists add
   anything to predicting that mark beyond surface cues. This is the first evidence toward G-02 and the only
   outside check that matches the goal ("a claim with no reasoning behind it").
d. **Obligation and hedging are accepted as lexical.** No further direction work.

**Next two rounds**

1. Take over the three running lanes with audits bounded to the stopping rule: A38 (re-audit of its three
   material points only), A40 (EP-30: T1 and T2 on version 3), A41 (EP-31: T4). Start EP-13, the page for
   two dimensions, on the tracked example file. Write the EP-05 critic packet.
2. EP-06, the threshold proposal for general and frame from the floors above; the page on real results; the
   loop manager's check; then the operator's sanity check of extremes. That would be the first result shown
   to the operator since D-026 (2026-12-02). Run the EP-05 pilot beside it.

**Stop doing** (proposed; the unit comparison and the structure check are asked for by D-026, so dropping or
bounding them waits for the operator's confirmation of the draft rule)

- New pair sets, new distinctness rules, new variants of the reference group.
- Lanes that only reword a record, each with its own full audit. Fold wording into the next PR.
- The unit comparison, beyond the window figures EP-30 already reports.
- The structure check beyond one run on real scores for the two shipped dimensions (EP-14 part 2b), read
  once, whatever it says. Three audits went into a check that cannot see groups of the size the markers show.
- The whole-label and two-sentence support tests, and anchor runs on directions that are no longer judged.
- A second embedding model, until something has shipped.
- Open-ended audits. An audit states pass or fail per test of the rule.

## 4. Does recent work serve the operator's priorities?

Priorities (D-027): the epistemic layer first; an outside anchor soon; editor and document model paused.
Standing above them (D-009): the earliest real feedback.

R313 has 41 assignments (5 cancelled, 3 running):

| Class | Lanes | Read |
|---|---|---|
| Dimension runs, rules and records | 10 | on priority; the last four (EP-21, EP-26, EP-27, EP-30) refine the instrument |
| Frame, units, vectors, freezes | 7 | on priority at first (EP-10, EP-11). **Off-priority at the margin:** frame version 3 and the freeze compatibility around it took 5 assignments across two classes of this table (A29, A33, A34, A39, A40), 2 of them blocked on hash drift, for 322 sentences kept in only one version (0.8 %; 127 embedded anew) |
| Structure check | 4 | required by D-026, but **ahead of its turn**: three audits on directions that have since changed; part 2a works on surrogates only |
| Outside anchor | 5 with EP-31 | on priority, **late**: "soon" on 2026-12-04, yet the run on the judged directions waited eight records (parts 17 to 24) behind prerequisites and CPU held by the structure check. Started this round as A41 |
| Operator page | 1 | on priority; the version-2 page (EP-13) has waited since audit 1 |
| Loop tooling (LP-01 to LP-08) | 7 | **not an operator priority.** Each followed a real halt or a refused record. Keep to cases where the loop is blocked |
| Editor and document model | 5 | four started before the pause; the fifth was cancelled because of it. None since. The pause is kept |
| Stream-audit dispositions | 2 | small, on priority |

The largest gap is not a lane: **nothing has been shown to the operator since D-026**, in three days and about
40 assignments, because every audit read "not yet" against an open bar. The stopping rule and the page for two
dimensions are the remedy.

## What this record does not show

- No new figure. If an audit's figure is wrong, so is this reading.
- The verdicts in section 2 are the planner's application of a draft rule to version-2 figures. EP-30 and EP-31
  may change them, and the operator may change the rule and its floors.
- All blind readings are by one model family, the same as most pair writers. T3 for general is therefore open
  until the operator's own sanity check, and general is a detector until then.
- "Converged" means the evidence stopped moving, not that the two scores mean what their names say. Top-tenth
  sentences on the general score read as general in about half the cases below the very top (7 of 10, then 5
  of 10); of the frame score's top sentences without a marker, under half read as attribution (5 of 12, 3 of 10).
