# The probe's gate run on fresh data: design note and preregistration draft (R313/A83, EP-50)

**LLM-built, no expert judgment.** Every label quoted here comes from the two D-019 trial models (MiniMax-M3,
deepseek-v4-flash). The executor (Claude) wrote this note and its counting script. No provider was called, no sentence was
drawn or labelled, no vector was read. Counts only; no corpus text. Nothing here was shown to the operator.

## Summary (the recommended design and its cost)

1. **Claim:** a pass says the probe reproduces, on fresh sentences without a word-list hit, what each trial LLM reader
   marks for the dimension. It is a distilled slow-layer reading, not one of D-026's two measurements.
2. **Population (the rule):** fresh no-hit sentences, 600 for general and 1,500 for each other dimension. Hit sentences:
   300 for general and frame, reported only.
3. **Training:** EP-45's and EP-48's agreed labels together (1,001 to 1,603 per dimension); test documents held out by fold.
4. **Labels guard:** the rule must hold on the agreed labels and on each model's labels alone. No third reader (none allowed).
5. **Tests:** AUC at least 0.80 (low end 0.70); gain over the direction at least 0.05 (low end above 0); at least 0.65 with
   each of EP-32's rivals and each other probe removed; each model alone at least 0.75 (low end 0.65); probe trained on one
   model, read on the other, at least 0.70.
6. **Hedged:** same rule; expected near its edge; not decided is a stated, likely outcome.
7. **Pass:** probe wired behind flag `epistemic_probe` (removed by G-04); architecture 5.5/5.6 change by a new decision.
8. **Cost:** about 2,280 calls (cap 3,000), under 2 hours, under 1 GB. Then three rows: promote, run, record.

## How to reproduce the counts

All counts come from one read-only script and two stored files. No provider call, no vector.

```
OUT=/work/embed-write/output/epistemic-dims/probe-gate-design-r313
OMP_NUM_THREADS=2 nice -n 15 python -m experiments.probe_gate_counts --root /work/embed-write/output --out $OUT
c() { python3 -c "import json,sys; v=json.load(open('$OUT/counts.json'))
for k in sys.argv[1].split('.'): v=v[k]
print(v)" "$1"; }
r48() { python3 -c "import json,sys; v=json.load(open('/work/embed-write/output/epistemic-dims/probe-confirm-r313/results.json'))
for k in sys.argv[1].split('.'): v=v[k]
print(v)" "$1"; }
```

In every command below `D.` stands for `dimensions.<dimension name>.`: `c D.no_hit.fresh` is typed
`c dimensions.general_particular.no_hit.fresh` (and so on per dimension), and `r48 D.minimax_alone.auc_probe` is typed
`r48 dimensions.general_particular.minimax_alone.auc_probe` and reads EP-48's stored figure. Short names: G = general_particular, F = attribution_frame, P = prescriptive_descriptive,
H = hedged_asserted. The script ran once (exit 0, peak memory 61 MB; `c peak_rss_mb`).

## Premises

1. **Holds, with one gap.** EP-45's and EP-48's private folders hold the sample (ids, document, hit flag for EP-45), each
   model's label and the results. EP-48's sample has no hit flag; every EP-48 sentence is no-hit by its frozen draw rule
   (`pool_of`), so the gap does not matter. The evidence is EP-48's freeze (`rules.draw`: "no lexicon-6 hit for the
   dimension"; `sample.<dimension>.no_hit_population`), not the script's `ep48_hit_flag_in_sample`, which is False for
   want of the field and proves nothing.
2. **Holds.** The version-3 frame gives hit and no-hit counts per dimension and their documents: 40,766 kept sentences in
   65 documents (`c kept`, `c documents`), streamed through EP-45's `_numbers`.
3. **Holds.** `experiments/preregistration/g01_epistemic.json` is confirmed (PR #915, D-034); its fields are the
   template of the draft below.

## 1. The claim

D-026 asks for two independent measurements that agree: marker words and concept directions. Architecture 5.5 says a
supervised head trained on labels is not part of D-026. The probe is such a head: trained on LLM labels. Three honest
readings:

- **(a) The probe replaces the direction as D-026's embedding-side measurement.** Not honest: the direction is built from
  contrast pairs with no labels; the probe learns from labels. It would change D-026, which this lane may not propose.
- **(b) The probe is a distillation of the slow layer into the fast layer.** The trial LLM readers judge a sentence
  slowly; the probe gives the same judgement in milliseconds from the stored vector. A pass says: "on fresh sentences
  without a word-list hit, the probe ranks sentences the way each trial LLM reader marks them, beyond the direction and
  beyond the fixed surface rivals." D-026's two measurements and the G-01 result (PR #917) are untouched.
- **(c) The probe is a third measurement that "agrees" with the markers.** Not testable: in the no-hit population the
  word list is silent by definition, so there is nothing to agree with.

**Recommendation: (b).** The claim is per dimension and names its basis: LLM-built labels, two trial models, no expert.
It does not say the probe measures the dimension as an expert would. No D-030 threshold and no G-01 reading changes.

## 2. The population

| Dimension | Hit (docs) | No hit (docs) | Command |
| --- | --- | --- | --- |
| general | 5,081 (63) | 35,685 (65) | `c D.hit.frame`, `c D.hit.frame_documents`, `c D.no_hit.frame`, … |
| attribution frame | 3,334 (62) | 37,432 (65) | same |
| prescriptive | 912 (58) | 39,854 (65) | same |
| hedged | 1,707 (64) | 39,059 (65) | same |

What EP-45's labels show in the hit stratum (agreed positives / agreed negatives, `c D.hit.ep45_labels`): general 128 / 145,
frame 183 / 73, prescriptive 253 / 7, hedged 268 / 7. In prescriptive and hedged both readers call almost every hit
sentence positive. With 7 negatives an AUC there is not a test. In general and frame the hit stratum is mixed.

Options: (i) all sentences weighted to the frame, as EP-45 did; (ii) the no-hit stratum only; (iii) both, one as the rule.
The no-hit stratum is 87 % to 98 % of the frame, so a weighted figure is nearly the no-hit figure anyway, with extra
variance from the weights. The no-hit sentences are also where nothing else ranks (the word list ties there).

**Recommendation: (iii) with the no-hit stratum as the rule.** The hit stratum is drawn for general and frame only (300
each) and reported beside the rule, deciding nothing. It is not drawn for prescriptive and hedged: the agreed labels
there are 97 % positive (253 of 260, 268 of 275), so the word list already marks those sentences. The claim then reads "on
sentences without a word-list hit"; the product would show the word list where it fires and the probe elsewhere.

## 3. The labels: a guard against a pass on easy cases

EP-48's figures cover only sentences both models read alike. Kappa on fresh sentences was 0.43 to 0.66. In hedged MiniMax
said yes 203 times, deepseek 92 (`c H.no_hit.ep48_labels`).

Candidate guards:

- **(A) Each model alone.** The rule must also hold on each model's own labels, which include the sentences the two
  disagree on. Cost: none (both models label anyway).
- **(B) Cross-training.** A probe trained on one model's labels is read on the other model's fresh labels. Cost: none.
- **(C) A third reader** outside both families settles disagreements. D-019 allows only MiniMax-M3 and deepseek-v4-flash
  as cloud trial models, and a local GPU model on loopback; no GPU is reachable from this container (R284/A2). A third
  family would need a new provider: operator approval and spending beyond the configured trial models (D-031, "absolutely
  required"). If it were allowed, it would read EP-48-sized disagreement sets: 110 + 130 + 114 + 172 = 526 sentences,
  106 calls at 5 per call (`c D.no_hit.ep48_labels` → `disagree_or_unsure`); at the recommended sizes about 130 calls.

How (A) and (B) would have read on EP-48, under the thresholds proposed in item 5. **A yardstick for power only; it
decides nothing.** Figures: `r48 D.minimax_alone.auc_probe`, `.ci_probe`, `.ci_gain`; `r48 D.cross_deepseek_to_minimax.auc_probe`, etc.

| Dimension | MiniMax alone: AUC (low end), gain low end | deepseek alone | Cross, lower of the two directions | (A) at 0.75 / 0.65 / gain > 0 | (B) at 0.70 |
| --- | --- | --- | --- | --- | --- |
| general | 0.880 (0.845), 0.092 | 0.896 (0.862), 0.168 | 0.872 | holds | holds |
| attribution frame | 0.800 (0.759), 0.084 | 0.818 (0.772), 0.086 | 0.773 | holds | holds |
| prescriptive | 0.914 (0.895), 0.158 | 0.915 (0.881), 0.135 | 0.891 | holds | holds |
| hedged | 0.788 (0.755), 0.024 | 0.824 (0.778), 0.039 | 0.739 | holds, by 0.038 | holds, by 0.039 |

Said plainly about this table. The margins shown are on the AUC; hedged's narrowest margin under (A) is its gain low end
on MiniMax's labels, 0.024 above the line. The floor 0.75 for (A) was chosen in this note after EP-48's single-model
figures were known (lowest 0.788); EP-48's own rule had no single-model floor. (B) tests the AUC only. The gain of the
cross-trained probe over the direction is reported beside it and decides nothing: on EP-48 it was above 0 at its low
end in seven of the eight readings, and for hedged trained on deepseek and read on MiniMax it was +0.009 (−0.042 to
0.060; `r48 D.cross_deepseek_to_minimax.gain`, `.ci_gain`). With a gain condition on (B), hedged would have read not
decided on EP-48. It is left out because (B) asks whether the score survives a change of label source; the gain claim
is carried by the agreed labels and by (A).

**Recommendation: (A) and (B), no third reader.** The headline stays on agreed labels (comparable with EP-48); a pass also
needs each model alone and the cross reading.

## 4. Fresh data, training data and sample sizes

Fresh sentences outside EP-45's and EP-48's draws and the ep17 length-bounded pair sentences (`c D.no_hit.fresh`,
`c D.no_hit.fresh_per_document`, `c D.no_hit.pair_sentences`):

| Dimension | No hit: frame − EP-45 − EP-48 − pairs = fresh | Per document min / median / max (docs) | Hit: fresh | Per document (docs) |
| --- | --- | --- | --- | --- |
| general | 35,685 − 300 − 600 − 0 = 34,785 | 21 / 213 / 4,670 (65) | 4,781 | 1 / 14 / 838 (63) |
| attribution frame | 37,432 − 300 − 1,200 − 0 = 35,932 | 19 / 215 / 4,981 (65) | 3,034 | 1 / 10.5 / 588 (62) |
| prescriptive | 39,854 − 300 − 1,200 − 0 = 38,354 | 20 / 218 / 5,169 (65) | 612 | 1 / 1.5 / 166 (22) |
| hedged | 39,059 − 300 − 1,200 − 0 = 37,559 | 20 / 208 / 5,061 (65) | 1,407 | 1 / 12 / 195 (64) |

No pair sentence sits in any stratum (`c D.hit.pair_sentences`, `c D.no_hit.pair_sentences`: 0). The no-hit pool is
large in every document, so a draw capped at 5 % per document fills easily. The prescriptive hit pool is nearly spent
(612 left in 22 documents), one more reason not to draw it.

**Training set.** (i) EP-45's agreed labels alone (516 to 544; only 21 to 117 no-hit positives), or (ii) EP-45's and
EP-48's agreed labels together. Then EP-48's sentences are training data and never test data.

| Dimension | EP-45 agreed (pos) | EP-48 agreed (pos) | Together (pos) | No-hit positives together |
| --- | --- | --- | --- | --- |
| general | 516 (245) | 485 (215) | 1,001 (460) | 117 + 215 = 332 |
| attribution frame | 522 (211) | 1,050 (116) | 1,572 (327) | 28 + 116 = 144 |
| prescriptive | 532 (274) | 1,071 (100) | 1,603 (374) | 21 + 100 = 121 |
| hedged | 544 (294) | 1,028 (78) | 1,572 (372) | 26 + 78 = 104 |

Commands: `c D.hit.ep45_labels`, `c D.no_hit.ep45_labels`, `c D.no_hit.ep48_labels` (agreed_pos, agreed_neg).

**Recommendation: (ii).** It gives the probe 2.8 to 5.8 times the no-hit positives it had, in the population it is
tested on. It also means the run tests a probe that was never read before, not EP-48's probe again. **Hold-out:** 10
folds of whole documents over all 65 documents (fixed seed); a fresh sentence is scored by the probe trained without its
document's fold, so no test document is ever in training. **Penalty grid:** in EP-48 the chosen ridge penalty was the
grid's smallest (100) in 113 of 132 fits; the grid is widened downward to 10 and 30 (choice by the same 5 inner document
folds, before any test label is read). Single-model probes (item 5, stability) use that model's labels of EP-45 and EP-48.

**Sample sizes.** Expected positives use EP-48's rates on drawn sentences; half-widths are Hanley–McNeil at EP-48's AUC,
scaled by EP-48's ratio of bootstrap to Hanley–McNeil width, computed with
`experiments.probe_gate_counts.auc_half_width` (tested in `tests/test_probe_gate_counts.py`) from
`r48 D.headline.positives`, `.negatives`, `.auc_probe`, `.ci_probe` and `.ci_gain`. That ratio was 1.15 for general and
0.80 to 0.88 for the other three: EP-48's document resampling gave narrower intervals than the formula there, so the
formula is not a floor and the expected widths are rough.

| Dimension | Draw (no hit) | Expected agreed pos / neg | Expected yes: MiniMax / deepseek | AUC half-width (EP-48 / expected) | Gain half-width (EP-48 / expected) |
| --- | --- | --- | --- | --- | --- |
| general | 600 | 215 / 270 | 231 / 290 | 0.027 / 0.027 | 0.050 / 0.050 |
| attribution frame | 1,500 | 145 / 1,168 | 265 / 176 | 0.037 / 0.033 | 0.039 / 0.035 |
| prescriptive | 1,500 | 125 / 1,214 | 204 / 154 | 0.025 / 0.022 | 0.049 / 0.044 |
| hedged | 1,500 | 98 / 1,188 | 254 / 115 | 0.044 / 0.040 | 0.048 / 0.043 |

Rates: agreed positives 215/600, 116/1,200, 100/1,200, 78/1,200; MiniMax yes 231/600, 212/1,200, 163/1,200, 203/1,200;
deepseek yes 290/600, 141/1,200, 123/1,200, 92/1,200 (`c D.no_hit.ep48_labels`). Gain half-widths scale EP-48's by
the square root of the positives ratio. General keeps 600: it already had 215 positives. 1,500 for the others lifts
hedged from 78 to about 98 expected positives and keeps the call count under the cap.

## 5. The tests

| D-029 test | For the probe | Threshold | Why this value | EP-48's figure (could it fail?) |
| --- | --- | --- | --- | --- |
| T1 | AUC of the probe on agreed no-hit labels, documents resampled | ≥ 0.80, low end ≥ 0.70 | EP-48's frozen values; D-029's 0.65 is for a direction with no training and would not test a probe that read 0.856 to 0.948; no information reads 0.5 | 0.856 lowest (hedged), low end 0.809: margin 0.056, can fail |
| T1, beside | probe minus direction | ≥ 0.05, low end > 0 | EP-48's values; the D-035 kill size; the probe must add to what the fast layer already has | hedged +0.101, low end 0.051: can fail |
| T1 under rivals | AUC with each of EP-32's eight rivals removed (residualised within the fresh sentences; matched form not used) | ≥ 0.65 | EP-48's value, above D-029's 0.60; reused unchanged from EP-48 | lowest 0.804: margin 0.154. A weak test on EP-48's figures; kept because a rival that carried the score would pull it toward 0.5 |
| T2 | the four probes are distinct: AUC of each probe with each of the other three probe scores removed (same removed form) | ≥ 0.65 | treats the other probes as rivals; same floor as T1 under rivals. The EP-27 rule needs pair-group references a probe does not have, so this is the stated equivalent | not in EP-48's outputs (other probes not scored on each sentence); no yardstick, said so |
| Labels guard (A) | each model alone: AUC, low end, gain low end | ≥ 0.75, ≥ 0.65, > 0 | single-model labels hold the disagreements, so they read lower than agreed ones: EP-48 0.788 to 0.915 against 0.856 to 0.948; 0.05 below the agreed floor | hedged MiniMax 0.788 (0.755), gain low end 0.024: can fail |
| Stability (B) | probe trained on one model's labels, read on the other's fresh labels, both directions | ≥ 0.70 | the line under which EP-48 read NOT CONFIRMED | hedged 0.739: can fail |
| Stability, reported | Spearman correlation of the two single-model probe scores on all fresh sentences | no floor | as D-030 item 4 (stability reported only); no stored figure to set one | not stored |
| T3 | no meaning here | — | T3 asks whether a direction agrees beyond the marker words by a reader outside the pair writers' family. The probe has no pair writers, and the no-hit population is beyond the marker words by construction; the readers are the labels | — |
| T4 | not run | — | D-035 item 5 stopped T4 on citation marks; the claim (item 1) does not include the outside anchor | — |

**What each line is read on.** The headline, the gain, the rivals and T2 use the probe trained on agreed labels, read
on the fresh no-hit sentences of the dimension that both models labelled alike; a rival or another probe's score is
removed by residualising within those same sentences (as EP-48). The other probes' scores in T2 are the agreed-label
probes of the other three dimensions, each scoring the sentence with its document's fold held out. "Each model alone"
is the same agreed-label probe, read against that model's own yes or no on every fresh no-hit sentence it answered;
its gain is against the direction on the same labels. The cross reading is the only one that uses a single-model
probe: trained on one model's EP-45 and EP-48 labels, read against the other model's fresh labels.

**Reading per dimension, in this order.** (1) FAIL if the agreed AUC is under 0.70, or the gain over the direction is 0
or less, or either model alone reads under 0.65; this is checked first, whatever the number of positives (EP-48's
order). (2) Otherwise NOT DECIDED, with the reason, if there are fewer than 60 agreed positives or fewer than 60
positives on either model alone, or if any threshold of the table is missed; a miss on a rival, on T2 or on the cross
reading alone therefore gives NOT DECIDED, never FAIL. (3) Otherwise PASS. The FAIL lines (0.70, 0.65) are ones
EP-48's figures could not have reached (lowest 0.856 and 0.788): they mark a collapse; the tests are the PASS lines.

## 6. Hedged

It enters with the same rule and thresholds as the other three. Stated before the run: on EP-48's yardstick it would
clear the guards by 0.038 (MiniMax alone) and 0.039 (cross), so NOT DECIDED is a likely outcome and would not be repaired
after the fact. **Recommendation: no special rule; this expectation is written into the draft.**

## 7. The outcomes

| Outcome, per dimension | Probe | Word list | Direction |
| --- | --- | --- | --- |
| PASS | may be wired as a provisional fast-layer score behind flag `epistemic_probe`; architecture changes by a new decision with the wording below | stays: shown where it fires (no-hit is the claim) | stays stopped (D-036 item 1) |
| FAIL | dropped for that dimension; no new probe run for it without a new decision | stays the marker score (D-029) | stays stopped |
| NOT DECIDED | stays a candidate, unwired; no second run on these data; a new run needs a new decision and fresh data (D-034) | stays | stays stopped |

The two G-01 detectors and the G-01 result (PR #917) are not touched by any outcome.

**Flag.** `epistemic_probe` (off by default), per dimension. It names gate G-04 as the gate that removes it: whether the
fast layer is close enough to the slow layer is exactly what a distilled head must show in use.

**Architecture lines a pass would change** (quoted; proposed wording; not edited here):

- 5.5, Rules: "**Distillation.** Training a supervised epistemic head on labels is not part of D-026. Whether one is
  trained later is open (D-026 does not specify)."
  Proposed: "**Distillation.** A linear probe on the stored sentence vectors, trained on the two trial LLM readers' labels,
  scores the dimensions that passed its review-gated run (D-0xx), on sentences without a word-list hit. It is a distilled
  slow-layer reading, not one of D-026's two measurements, and does not count toward their agreement. It is shown as
  provisional; G-04 decides when it may be trusted."
- 5.5, table, Method / Fast layer: "Markers + direction projections (epistemic dimensions)".
  Proposed: "Markers + direction projections (epistemic dimensions); a distilled probe for dimensions that passed its run".
- 5.6, Epistemic dimensions / Fast layer: "Linguistic markers + concept-direction projections".
  Proposed: "Linguistic markers + concept-direction projections; distilled probe (passed dimensions, no-hit sentences)".
- Two more lines say the same thing and would follow the new decision's wording: the layer paragraph "Epistemic
  dimensions use markers and projections in the fast layer; their slow-layer role is open (D-026 does not specify)", and
  the stack table's Epistemic scorers row, "D-026 measurement; a later classifier head is open (D-026 does not specify)".

## 8. Cost and order

- **Calls:** (600 + 3 × 1,500 + 2 × 300) / 5 = 1,140 batches, 2,280 planned calls; EP-48 needed 5 % more than planned
  (1,768 for 1,680), so about 2,400. **Cap 3,000**, smoke calls included.
- **Run time:** EP-48 labelled 1,768 calls in about 21 minutes with 4 workers (freeze 10:36, labels end 10:57); about
  30 minutes here. Fits: 4 dimensions × 3 label sets × 10 folds × 5 inner folds × 9 penalties on up to about 1,600 rows;
  EP-48 took about 15 minutes on about 550 rows. **Bound: 2 hours.**
- **Peak memory:** EP-48 225 MB. Vectors read only for the training and test rows (at most about 3,700 × 1,024 float32 per
  dimension, 15 MB). **Bound: 1 GB.**
- **Rows that follow (proposed texts):**
  1. *Promotion.* "`[A]` Promote the EP-50 draft to `experiments/preregistration/probe_epistemic.json`, unchanged but for
     `confirmed_by` and `confirmed_at`, in a PR
     that changes only the record; strong-model (Fable) review item by item against D-026, D-029, D-034, D-036, D-038 and
     the EP-50 note; merged by merge_guard before any fresh label. — check: the record equals the draft; review comment."
  2. *Run.* "`[A]` One run of the confirmed record: `experiments/probe_gate_run.py` (`freeze`, `run`; one-shot, tests for
     the draw, the hold-out and the reading only, D-035 item 5), freeze before any fresh label, at most 3,000 calls, no
     second run. — check: freeze sha256 and time before the first label; one run; results private."
  3. *Record.* "`[A]` Record `docs/discovery/probe-gate-run-r3xx.md`, counts only, reading per dimension by the record's
     rule; strong-model audit (D-023). A pass then needs its own decision for the architecture lines of EP-50 item 7."
- **Operator sanity look** at rule-chosen probe extremes on the existing dimensions page: preparing it costs one page lane
  (top and bottom 10 no-hit sentences per pole per dimension, chosen by rank, no hand picking) and a D-023 audit, and about
  10 minutes of the operator's time. **Recommendation: worth it only after a pass, for passed dimensions;** nothing now.

## Choices made (each answerable "as recommended")

1. The claim is reading (b): a distilled slow-layer reading, not one of D-026's two measurements.
2. The rule is read on fresh no-hit sentences; the hit stratum is drawn for general and frame only and reported.
3. The guard is each model alone plus cross-training; no third reader.
4. The probe is trained on EP-45's and EP-48's agreed labels together; 10 document folds; penalty grid widened to 10 and 30.
5. Draw sizes: 600 general, 1,500 for each other dimension (no hit); 300 hit for general and frame.
6. Thresholds as in item 5: 0.80 / 0.70; gain 0.05, low end above 0; rivals and other probes 0.65; each model 0.75 / 0.65
   / gain above 0; cross 0.70; Spearman reported only; T3 and T4 not part of the run.
7. Hedged enters unchanged, with not decided stated as a likely outcome.
8. A pass leads to flag `epistemic_probe` (removed by G-04) and a new decision for the architecture wording of item 7.
9. Cap 3,000 calls; the three rows of item 8; the operator sanity look only after a pass.

## DRAFT preregistration (not a confirmed record; for the promotion PR)

> **DRAFT.** Fields as in `experiments/preregistration/g01_epistemic.json`. `confirmed_by` and `confirmed_at` are left
> for the promotion PR (D-034). Not valid for any run until promoted, reviewed and merged.

```json
{
  "gate": "probe_epistemic",
  "threshold": "per dimension (general, attribution frame, prescriptive, hedged), on fresh no-hit sentences: at least 60 agreed positives and at least 60 positives on each model alone; probe AUC >= 0.80 with 95 % low end >= 0.70 (agreed labels); probe minus direction >= 0.05 with low end > 0; AUC >= 0.65 with each of EP-32's eight rivals removed and with each other probe score removed; each model alone AUC >= 0.75, low end >= 0.65, gain low end > 0; cross-trained AUC >= 0.70 both directions. FAIL if agreed AUC < 0.70, or gain <= 0, or either model alone < 0.65; else NOT DECIDED with the reason",
  "metric": "unweighted Mann-Whitney AUC (ties 0.5) of document-held-out probe scores on LLM-built labels; 95 % intervals from 2,000 document resamples; removed form = score residualised on the rival within the fresh sentences",
  "confirmed_by": null,
  "confirmed_at": null,
  "confirmation_basis": "EP-50 design note (docs/discovery/probe-gate-design-r313.md), choices 1 to 9 as recommended; D-034 (review-gated record); D-036 item 1, D-038 items 2 to 4. Not a G-01 record; no D-030 threshold and no G-01 reading changes",
  "rules": {
    "claim": {"value": "the probe reproduces each trial LLM reader's marking of the dimension on fresh sentences without a word-list hit, beyond the direction and the fixed rivals; a distilled slow-layer reading, not one of D-026's two measurements; labels LLM-built, no expert", "source": "EP-50 item 1, reading (b)"},
    "dimensions": {"value": ["general_particular", "attribution_frame", "prescriptive_descriptive", "hedged_asserted"], "source": "D-038 item 1"},
    "population": {"rule": "kept version-3 sentences with no lexicon-6 hit for the dimension, not in EP-45's or EP-48's sample for that dimension (a sentence drawn for another dimension stays eligible: it was never labelled or trained on for this one, and every probe scores it with its document's fold held out), not an ep17 length-bounded pair text; epistemic_critic.draw of 600 (general) or 1,500 (others), seed 5021 + 10 x dimension number (dimensions numbered 0 to 3 in the order of the dimensions field), at most 5 % per document; reads no vector or score", "beside": "hit stratum, 300 for general and attribution frame only, same exclusions, seed 5021 + 10 x dimension number + 5, reported, deciding nothing", "source": "EP-50 items 2 and 4"},
    "labels": {"rule": "EP-45 prompt version 1, both D-019 trial models (MiniMax-M3 and deepseek-v4-flash; provider keys minimax and deepseek; prompts sha256 b00601cf1ef01b0415db9045d58cab391b5b123918392bdc0cebc7d590103608), 5 sentences of one dimension per call, batch order by seed 5021, temperature 0, 3 attempts, 4 call workers; agreed = both yes or both no; each model alone = that model's yes or no on every sentence it answered", "source": "EP-45; EP-50 item 3"},
    "probe": {"rule": "epistemic_support._fit, unweighted, on EP-45 and EP-48 agreed labels of the dimension; penalty by epistemic_support.choose_penalty (5 inner document folds) from 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000; 10 folds of whole documents over all 65 documents (epistemic_anchor.folds, 10, seed 16), a fresh sentence scored by the probe trained without its document's fold; single-model probes the same on that model's EP-45 and EP-48 labels", "source": "EP-50 item 4"},
    "read_on": {"rule": "headline, gain, rivals and t2: the agreed-label probe on the fresh no-hit sentences of the dimension both models labelled alike, a rival or other probe score removed by residualising within those sentences; other probe scores in t2 are the agreed-label probes of the other three dimensions with the sentence's document fold held out; each model alone: the same agreed-label probe against that model's own labels, gain against the direction on the same labels; cross: the single-model probe of one model against the other model's fresh labels, AUC only, its gain reported and deciding nothing; intervals: epistemic_probe_vs_direction.gains, 2,000 document resamples, seed 4514", "source": "EP-50 item 5; EP-48"},
    "t1": {"point_min": 0.80, "ci_low_min": 0.70, "gain_min": 0.05, "gain_ci_low_above": 0.0, "least_positives": 60, "source": "EP-48 rule values; EP-50 item 5"},
    "rivals": {"rival_min": 0.65, "rivals": ["document", "length", "past tense", "negation", "first person", "quotation marks", "determiner share", "modal word"], "form": "removed only", "source": "EP-32 list; EP-48; EP-50 item 5"},
    "t2": {"rule": "AUC of each probe with each of the other three probe scores removed", "min": 0.65, "source": "EP-50 item 5, stated equivalent of the EP-27 rule"},
    "labels_guard": {"each_model_point_min": 0.75, "each_model_ci_low_min": 0.65, "each_model_gain_ci_low_above": 0.0, "least_positives": 60, "source": "EP-50 item 3 (A)"},
    "stability": {"cross_min": 0.70, "rule": "probe trained on one model's labels read on the other model's fresh labels, both directions", "reported_only": "Spearman of the two single-model probe scores on all fresh sentences", "source": "EP-50 items 3 (B) and 5; D-030 item 4 for reported-only"},
    "t3_t4": {"value": "not part of this run", "source": "EP-50 item 5; D-035 item 5"},
    "hedged": {"value": "same rule; NOT DECIDED stated in advance as a likely outcome; no rule added after the run", "source": "EP-50 item 6"},
    "reading": {"rule": "in this order per dimension: FAIL if agreed AUC < 0.70, or gain <= 0, or either model alone < 0.65, whatever the positives; else NOT DECIDED with the reason if fewer than 60 agreed positives, fewer than 60 positives on either model alone, or any threshold missed (a miss on a rival, t2 or cross alone is NOT DECIDED, never FAIL); else PASS; no second run; no change after merge (D-034)", "source": "EP-50 items 5 and 7"},
    "outcomes": {"pass": "probe may be wired behind flag epistemic_probe (removed by G-04); architecture wording of EP-50 item 7 by a new decision", "fail": "probe dropped for the dimension", "not_decided": "candidate, unwired; new run only by a new decision on fresh data", "source": "EP-50 item 7"},
    "calls": {"max": 3000, "planned": 2280, "source": "EP-50 item 8"}
  },
  "inputs": {
    "ep45": {"path": "epistemic-dims/probe-r313/freeze.json", "sha256": "6ef1d9c207dc64b8af967c0d108d39fa234eb881e8ad5a835ace1fa00248ba96"},
    "ep48": {"path": "epistemic-dims/probe-confirm-r313/freeze.json", "sha256": "769e022f41785cf0821a6472daac5e5c61ad44c69aa6823a9262f9cd80579947"},
    "ep45 labels.jsonl": "19639a35c65b305a655bf629b6e9df6e377485ed845c08dbcba32f23171d3980",
    "ep45 sample.jsonl": "4e6767b17c09760f734f4c7a800e1d3bcc1544bcaec8157f6fd36176bf5452b3",
    "ep48 labels.jsonl": "a45c406b401f836c435b5bbab518ae26fc5c9a3b076ea3c1b105061d636e4625",
    "ep48 sample.jsonl": "b8dca2f1cd37f664dc97058f423d2341a247dd88bb1fcbf28b00c13167eb1d32",
    "frame.jsonl": "cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab",
    "units-sentence.jsonl": "67bd4ab68d2532bbf0ba43cee13457fc74c76cb06b9cd1a15234d91c7737cdef",
    "vectors-sentence.npy": "5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d",
    "ep17 pair-vectors.npy": "5ca9d6d904374f559641c2e9ef5649de64b34ca61a9baf4f22ce993be4c4011c",
    "ep30 freeze.json": "7fb62d60aad21d3c22d710256d47ad6b3f1fdae39a7f2b9f6907c88629409a83",
    "note": "the last five as pinned in EP-48's freeze; the run's freeze checks every hash here and stops if one differs. The run script does not exist yet: its sha256 and those of the modules it imports are recorded in its freeze before the first fresh label, the one thing this record cannot pin"
  },
  "part_2_command": "OMP_NUM_THREADS=2 nice -n 15 /work/embed-write/.venv/bin/python -m experiments.probe_gate_run run --root /work/embed-write/output --out /work/embed-write/output/epistemic-dims/probe-gate-run"
}
```

## What this note does not settle

- Whether the probe measures any dimension as an expert would: every label is an LLM's.
- The T2 equivalent and the Spearman figure have no yardstick in the stored outputs; their behaviour is unknown before the run.
- Hanley–McNeil half-widths assume independent sentences; the clustering ratio is borrowed from EP-48 and is a guess.
- Whether the widened penalty grid changes the probe much: not tested (no vector was read).
- The run script and its freeze: written by the run row, not here. The record fixes the seeds, the models, the input
  hashes and the command; the script's own hash is recorded in its freeze before the first fresh label.
- The hit stratum: no claim is made there for any dimension.
- Whether a pass should change D-026's wording: this note proposes only 5.5 and 5.6 lines, under a new decision.
