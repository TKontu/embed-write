# G-01 feasibility on the current corpus (R283, strategic round)

**What this is:** a planner estimate (LLM-built) from the gate definitions and the existing
counts-only records. The power figures come from a synthetic simulation, not from corpus data or
any label. Nothing here is expert judgment, a threshold confirmation or gate evidence. No corpus
text, heading, document id, file or area name appears.

## Answer in short

- **As a measurement, G-01 is reachable.** It needs one genre file, about 300 labelled sentences,
  a repeat pass and one local model. Sentences are not scarce: every one of the 65 documents
  reached the 40-sentence cap in discovery (`docs/discovery/genre-candidates-r276.md`).
- **As the fatal gate of the architecture, not with this corpus as it stands.** G-01 asks whether
  *the genre's* moves are recoverable. The corpus has no confirmed genre. Its three candidate kinds
  differ mainly by length and numeral density, not by a shared section structure (see
  `docs/discovery/genre-name-suggestions-r283.md`). A pass on such a candidate would show that an
  expert and a model can agree on broad moves in mixed published papers. It would not show that a
  report genre the expert writes in is regular, which is the premise in architecture section 10.
- **Two parts of the current design mislead even with perfect data:** the 30-sentence repeat
  pass is too small to decide, and the interval the draft prints ignores that sentences come in
  documents. The draft's hint uses the point value only, so the interval matters to the person
  reading the draft, not to the hint. Both are cheap to change before the thresholds are confirmed
  (recommendations below).

## What G-01 compares

Source: `experiments/gates/g01.py` (`PROPOSED_THRESHOLDS`), todo-01 G-01.1 to G-01.6,
architecture section 6.

| Quantity | Proposed threshold | Sample in the current design |
| --- | --- | --- |
| kappa, expert against model | at least 0.60 | 300 sentences, first pass |
| kappa, expert against the same expert a week later | at least 0.70 | 30 sentences (10 %) |
| share of `other` | at most 0.15 | 300 sentences |

The draft's hint compares the point value with the threshold. The interval is a bootstrap over
sentences. On failure the architecture allows one retry after merging moves, then a stop.

The real sample (R261 intake) is 300 sentences from 32 held-out documents of the whole corpus.
Per genre (D-018) a candidate has 21 or 22 documents; R280 split one into 11 held-out and 11
training documents (`docs/intake/g02-chain-rehearsal-r279.md`).

## Power

Basis for the kappa tables: planner simulation, seed 0, 8 labels with a skewed share, the second
rater copies the first with a per-document probability and otherwise draws independently, so the
true kappa is known. "Document effect" is how much that probability varies between documents
(intra-document correlation; 0 means none). Its real size is unknown until labels exist. The first
table uses 4 000 simulated runs per cell. The self-agreement table uses 20 000 and no document
effect. The two coverage tables use 300 runs per cell with 400 resamples each (the gate uses
1 000) at a true kappa of 0.60, so each coverage figure is uncertain by about 0.02 to 0.04. The
per-move figures are the normal approximation for a proportion at an assumed true recall of 0.7.
Script: `power.py` in the private out dir `r283-a1-out` (not in git; synthetic only).

**Expert against model, 300 sentences. Chance that the point value reaches 0.60:**

| Documents | Document effect | SD of the estimate | True 0.50 | 0.55 | 0.60 | 0.65 | 0.70 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 0 | 0.034 | 0.00 | 0.06 | 0.49 | 0.93 | 1.00 |
| 11 | 0.05 | 0.047 | 0.02 | 0.14 | 0.50 | 0.86 | 0.99 |
| 11 | 0.15 | 0.066 | 0.06 | 0.23 | 0.49 | 0.77 | 0.95 |
| 20 | 0 | 0.033 | 0.00 | 0.06 | 0.49 | 0.94 | 1.00 |
| 20 | 0.05 | 0.040 | 0.01 | 0.11 | 0.49 | 0.89 | 0.99 |
| 20 | 0.15 | 0.052 | 0.03 | 0.17 | 0.50 | 0.84 | 0.97 |

Reading: 300 sentences decide when the true kappa is below about 0.50 or above about 0.70. Between
0.55 and 0.65 the outcome is close to a coin toss whatever the corpus. With 11 documents and a
moderate document effect, a true 0.65 still fails about one time in four.

**Expert against self. Chance that the point value reaches 0.70:**

| Repeat sentences | SD at true 0.70 | True 0.50 | 0.60 | 0.70 | 0.80 | 0.90 |
| --- | --- | --- | --- | --- | --- | --- |
| 30 (current) | 0.097 | 0.03 | 0.15 | 0.49 | 0.88 | 1.00 |
| 60 | 0.068 | 0.00 | 0.08 | 0.50 | 0.95 | 1.00 |
| 100 | 0.052 | 0.00 | 0.03 | 0.49 | 0.98 | 1.00 |
| 150 | 0.043 | 0.00 | 0.01 | 0.50 | 0.99 | 1.00 |

Reading: with 30 repeats the 95 % range is about plus or minus 0.19. A consistent expert (true
0.80) is reported as failing about one time in eight, and an inconsistent one (true 0.60) passes
about one time in seven. 100 repeats bring both errors to 3 % or less.

**The gate's interval is too narrow when sentences cluster in documents.** Share of simulated
runs in which the sentence-level 95 % interval (mean width 0.13) contains the true value:

| Documents | Document effect 0 | 0.05 | 0.15 |
| --- | --- | --- | --- |
| 11 | 0.93 | 0.83 | 0.71 |
| 20 | 0.93 | 0.85 | 0.78 |

With no document effect the interval is about right (0.93 is within simulation error of 0.95).

**A document-level interval repairs this only with enough documents.** Same question for an
interval that resamples whole documents (coverage, mean width in brackets):

| Documents | Document effect 0.05 | 0.15 |
| --- | --- | --- |
| 5 | 0.84 (0.19) | 0.81 (0.29) |
| 8 | 0.86 (0.18) | 0.89 (0.26) |
| 11 | 0.91 (0.17) | 0.89 (0.24) |
| 20 | 0.93 (0.15) | 0.93 (0.20) |

**Per move.** A move that takes 5 % of 300 sentences has 15 expert items. Recall for it is then
known to about plus or minus 0.23 (0.16 at 30 items, 0.12 at 60; at a true recall of 0.7). The "merge moves and retry once"
decision reads the confusion matrix, so a move under about 10 % of the sample cannot be judged at
300 sentences.

## True fail, or too little data

Proposed reading rules, for the expert to confirm or change with the thresholds (G-01.1 is `[H]`).

| Observation | Reading |
| --- | --- |
| Self kappa at least 0.70 on 100 or more repeats, and the document-level upper bound of expert-model kappa below 0.60 | **True fail.** The expert is consistent and the model cannot follow. Merge moves and retry once (architecture section 6) |
| Self kappa clearly below 0.70 on 100 or more repeats | **Inventory fail, not a model fail.** The moves are not defined well enough for one person to repeat. Rework the inventory; this is not yet the retry |
| Expert-model interval (document-level) spans 0.60 | **Too little data.** Label more sentences from more documents; do not read a verdict |
| Fewer than 100 repeats and self kappa between 0.55 and 0.85 | **Too little data** on the self-agreement arm |
| Fewer than about 10 documents in the sample | **Too little data** for any claim beyond those documents, whatever the kappa (the document-level interval covers 81 to 89 % at 5 and 8 documents in the simulation; the cut at 10 is a planner judgment) |
| `other` above 0.15 | **Inventory incomplete** for this candidate, or the candidate mixes kinds. Check before reading kappa |
| A pass with the same model replies under a second prompt wording far apart | Not checked today. Recorded as a residual, not a fail |

A fail with a small model is not a true fail of the premise either: the gate's model side should be
the best model the operator is willing to serve (see `docs/operator-brief.md`, `local-llm`).

## What the existing records say about the outcome

They do not predict kappa. They do bear on what a result would mean.

| Record | Figure | Bearing on G-01 |
| --- | --- | --- |
| Clusters against subject area (R261, R275) | NMI 0.082 to 0.089 | Supports D-018 (area is not genre). Says nothing about moves |
| Clusters against position in the document (R275) | NMI 0.029, permutation mean 0.006, p95 0.007 | Unsupervised sentence clusters carry almost no functional order. This is a warning for the fast layer and the sequence model (G-04, G-05), not for G-01, where the model sees section context |
| Shared headings (R274) | 438 of 4030 heading occurrences; 16 of 65 documents match no section-type candidate | Section types barely exist across documents. Expected move order per section, which the pattern model needs, has little to stand on |
| Candidate kinds (R276) | k = 3: 22, 22, 21; stability 0.64; agreement NMI 0.134 against p95 0.077 | Three near-equal groups with membership that changes between seeds look more like a cut through a continuum than three kinds |
| Structural profile of the three (R283) | length explains most of the split (rank eta squared 0.69), then heading count 0.55 and numeral density 0.49; no section role exceeds 0.21 | The candidates separate by size and numbers, weakly by structure |
| G-02 selection on one candidate (R280, R281) | 7 selectable sections of the 30 the gate wants; 8 of 80 held-out sections typed | G-02 cannot run at its designed size on a 22-document candidate with a stand-in genre file |

## Smallest corpus that makes G-01 decisive

"Decisive" here means: a pass or a fail would change what is built next.

1. **One genre the expert confirms as one kind of writing** (D-018, run-sheet step 0.0). Without
   this, no result is about a genre.
2. **At least 12 documents in the labelled sample, better 15 to 20,** with about 15 to 25
   sentences each, 300 in total. In the simulation a document-level interval covers 81 to 89 % at
   5 and 8 documents, about 90 % at 11 and 93 % at 20; where to draw the line is a planner
   judgment, not a tested limit. All three k = 3 candidates meet this if the sample may draw on every document of
   the genre except those that supply the inventory's example sentences. G-01 trains nothing, so
   it does not need a training half.
3. **100 repeat sentences, not 30,** labelled at least a week after the first pass.
4. **An inventory in which every move is expected in at least about 10 % of sentences,** or more
   labelled sentences. Ten moves at 300 sentences leaves the rare ones unjudgeable; five to seven
   moves fit.
5. **A document-level interval** in the gate (resample documents, then sentences). This is a code
   change in gate code, so it needs its own reviewed lane (D-014) before thresholds are confirmed.

For the gate to answer the architecture's own question, the corpus also needs what CO-01 and CO-02
ask for and nobody has yet decided: reports of the one type the expert will write with this tool,
about 20 of them judged good. If the 65 publications are that corpus, items 1 to 5 are enough. If
they are a stand-in, G-01 on them is a rehearsal with real judgment, useful for the tooling and the
expert's time estimate, and its verdict should not be read as the fatal gate. Which of the two it
is belongs to the operator (`docs/operator-brief.md`, item 5).

## Expert time

Planner estimate, not measured: 400 sentence judgments (300 plus 100 repeats) at 20 to 40 seconds
each are about 2.5 to 4.5 hours, in two sittings a week apart. The scripted rehearsal
(`docs/intake/g01-chain-rehearsal-r275.md`) shows the tool keeps up; it does not show how fast a
person labels. The earliest G-01 result is therefore at least a week after the first sitting, and
that clock has not started.

## Residuals

- The gate's interval resamples sentences (`experiments/gates/g01.py`, `_bootstrap_kappa`); see
  the coverage table. Not changed in this docs-only round.
- The run sheet draws 30 repeats (10 %). Raising it is a preregistration choice for the expert.
- The simulation's label shares, the copy model and the document effects are assumptions. Real
  confusions between two similar moves would lower kappa further than the model here suggests.
- G-02 at 30 blind pairs with a 0.70 pass line passes a true 0.70 preference 59 % of the time and
  a true 0.60 preference 18 % of the time. At 60 pairs the second figure is 7 %. Basis: exact
  binomial, not the simulation; 21 of 30 needed; independent pairs and no ties. The gate scores a
  tie as half and sections cluster in reports, so real reliability is lower.
