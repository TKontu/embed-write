# PL-13: the epistemic profile on centroid-matched plants (R313/A131)

Row PL-13 of `docs/todo-09-corpus.md` (D-051 item 3). Module `experiments/placement_profile.py`; choices the
row left open fixed in its docstring at commit `37e1d07` before the run. No provider call, no reader. The
epistemic scores are LLM-built probes; nothing here is a person's judgment. Counts and figures only.

Command: `OMP_NUM_THREADS=2 nice -n 15 python -m experiments.placement_profile run --root /work/embed-write/output
--membership .../paragraphs-r313/membership.jsonl --out .../pl13-r313` at commit `2414c77` (926.3 s). A first
attempt at `37e1d07` stopped on importing scipy (absent from the venv) before any figure or output; `2414c77`
replaces that one call with a numpy Spearman (mid-ranks) and changes nothing else.
Private `output/moves/pl13-r313/results.json` sha256
`89418c81c1f3bae1975f8324302c2708eac969e378c7a9339a458bf80b21a662`.

## Reading

**the epistemic profile adds nothing to W on matched plants** (kills (a) and (b)) — machine-planted
calibration; real misplacements not measured; LLM-built epistemic scores.

| Kill (centred arm, matched plants) | Figure [95 % interval, 2,000 document resamples] | Bar | Killed |
| --- | --- | --- | --- |
| AUC(W) | 0.7363 [0.7220, 0.7568] | — | — |
| AUC(W+E), held out by document | 0.7355 [0.7212, 0.7564] | — | — |
| (a) AUC(W+E) − AUC(W), paired | −0.0008 [−0.0012, −0.0002] | lower end ≤ 0 | yes |
| (b) the same, point | −0.0008 | < 0.01 | yes |

6,007 plants, 27,707 natives, 65 documents; no resample dropped. Kill bars tested at their boundary values in
the unit tests (a lower end of exactly 0 a kill; a point of exactly 0.01 not).

W+E does not beat the two controls (below), so even an "adds" would not have been specific to the epistemic
labels.

## Re-derivation, stops and counts

PL-06 results sha256 `4b40571b29510070910f7fd2784168e57a631cd8ebaf527c17085927d95d8c6d` checked. Re-derived:
matched centred W AUC 0.7363 [0.7220, 0.7568], 6,007 plants with 1 host skipped, 1,979 centred naming hits.
PL-05 results sha256 checked (thresholds as PL-06). EP-52 files and code accepted by `ep52_scores`' hash check;
28,379 population sentences sent, 28,379 scored, 0 without a store row (natives 0 / 27,707; matched plants
0 / 6,007; far 0 / 6,007; near 0 / 6,008), under the 1 % stop. Every plant and native has an E.

## Beside it, deciding nothing

E alone (matched): AUC 0.5450 [0.5360, 0.5541], lower end above 0.5.

| Plants | Base | AUC(base) | AUC(base+E) | Difference, paired | E alone |
| --- | --- | --- | --- | --- | --- |
| matched (6,007) | O | 0.6556 [0.6441, 0.6765] | 0.6547 [0.6431, 0.6759] | −0.0009 [−0.0017, +0.0001] | 0.5450 |
| PL-05 far (6,007) | W | 0.9214 [0.9050, 0.9320] | 0.9217 [0.9050, 0.9328] | +0.0003 [−0.0008, +0.0012] | 0.6701 [0.6435, 0.6871] |
| PL-05 far | O | 0.9262 [0.9076, 0.9382] | 0.9260 [0.9074, 0.9382] | −0.0002 [−0.0010, +0.0006] | 0.6701 |
| PL-02 near (6,008) | W | 0.7842 [0.7687, 0.8006] | 0.7840 [0.7685, 0.8004] | −0.0002 [−0.0011, +0.0005] | 0.5838 [0.5678, 0.5949] |
| PL-02 near | O | 0.7426 [0.7272, 0.7593] | 0.7419 [0.7267, 0.7588] | −0.0006 [−0.0015, +0.0004] | 0.5838 |

One dimension as E (matched, with W): general/particular E 0.5333 [0.5231, 0.5430], W+E − W −0.0008
[−0.0014, −0.0001]; attribution E 0.5103 [0.4995, 0.5184], −0.0006 [−0.0013, +0.0005]; prescriptive E 0.5144
[0.5057, 0.5231], −0.0007 [−0.0012, −0.0002]; hedged E 0.5265 [0.5175, 0.5384], −0.0005 [−0.0012, +0.0002].

Spearman correlation of E_own and centred W over the 27,707 natives: 0.1973.

Share of matched plants at or above the threshold: W+E (938th largest native value, 938 natives at or above,
1 tied) 0.1119; W at PL-05's centred W threshold 0.1147 (the row's 11.5 %).

Eligible hosts (D-047's filter; 4,278 plants, 20,164 natives): W 0.7336 [0.7184, 0.7575], W+E 0.7330
[0.7177, 0.7573], difference −0.0006 [−0.0010, −0.0002].

Controls (matched, with W): E from the first four principal directions of the natives' centred vectors: E
0.5350 [0.5261, 0.5456], W+E 0.7390 [0.7252, 0.7601], W+E − W +0.0028 [+0.0012, +0.0043]; EP-52 W+E minus
this control's W+E −0.0036 [−0.0051, −0.0019]. E from four seeded random directions (seed 20261214): E 0.5395
[0.5302, 0.5514], W+E 0.7353 [0.7211, 0.7563], W+E − W −0.0009 [−0.0015, −0.0003]; EP-52 W+E minus this
control's W+E +0.0001 [−0.0002, +0.0005]. W+E beats both controls: no.

## Choices the row left open (module docstring)

Profiles standardised over natives (ddof 0); a sentence without a store row is left out of paragraph means and
of comparisons (none occurred); W+E is a two-class `placement_recovery._fit_softmax` (L2 0.01, 400 steps), the
two features standardised on the training folds, held-out logit; folds: sorted ids, `default_rng(20261213)`
permutation, dealt round-robin; each kind and base fitted on its own plants with the same natives; control
directions: top four eigenvectors of the natives' centred covariance, and four unit standard-normal vectors
from `default_rng(20261214)`; one-dimension E is the absolute standardised difference; W+E threshold = 938th
largest native value, as PL-05 set W's; Spearman by numpy mid-ranks; "beats those two controls" = the paired
interval of AUC(W+E) minus AUC(W+E with the control E) above 0 for each control, a label that decides nothing.

## Limits (the row's words)

"adds" is not specific to the epistemic labels unless W+E beats those two controls; planted, not real, and the
plants are copies; the scores are LLM-built probes on the same stored vectors, so E is not independent of W,
and "adds" means the labelled directions weigh something the centroid cosine does not; the probes were trained
on sentences of these documents (each sentence's own fold held out, other documents in training, as record
`moves_zones_2` states for its rival); a matched plant shares its home's topic by construction, so a gain here
may not carry to far plants (read beside); one draw; the 0.01 bar was set with PL-06's W minus O (+0.0806) in
view; the combination is fitted, W is not, so the comparison favours W+E slightly (the fit is held out by
document to bound it).
