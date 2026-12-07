# SQ-01: sequence regularity of zones (R313/A107)

**Reading: no zone order shown**, on WEAK LLM-built zones (Kz 0.515), 40 sections, one draw. The kill applies
because the 95 % interval of gain (a) includes 0 for DeepSeek: [-0.039, 0.247]. Every other gain interval
excludes 0.

Row SQ-01 in `docs/todo-09-corpus.md` (D-043 item 4, re-scoped by D-046). The criteria were frozen in that row
before the run. No provider call and no network were used. The zone labels are LLM-built (MV-16, first reading).
Every figure below is machine-computed by `experiments/zone_sequences.py`, and no expert judged anything. The run
was made once, at commit 364d5ac, with input `sequences.jsonl` sha256 `989ec77b…6b4834`. Private results are in
`output/moves/sq01-r313/results.json` (sha256 `b25d1288fe7901e48df47491234953b0569212b913ebae70139db65e89074df2`).

## Population

- 40 sections, 25 documents, 7 areas. Each reader has 267 zoned paragraphs and no unanswered zone. Every section
  has 3 or more zoned paragraphs.
- Each section's first paragraph is scored from the start state, which leaves 227 paragraphs after the first.
- 20 sections have non-frame paragraphs between zoned ones.

## Figures per reader

Population: the 267 zoned paragraphs. Each paragraph is held out by leaving its document out and fitting on the
other 24 documents. Metric: summed log2-probability per paragraph. The reference is named in each column. The
intervals are 95 % percentile intervals from 2,000 resamples of the 25 documents (seed 20261207).

| Reader | transition | unigram | transition, permuted mean | gain (a): transition − unigram | gain (b): true − permuted |
| --- | --- | --- | --- | --- | --- |
| MiniMax | −2.509 | −2.716 | −2.856 | +0.207 [0.059, 0.379] | +0.348 [0.227, 0.480] |
| DeepSeek | −2.707 | −2.814 | −3.101 | +0.107 [**−0.039**, 0.247] | +0.394 [0.283, 0.513] |

**Kill applied:** the row kills when either gain's interval includes 0 for either reader. DeepSeek's gain (a)
interval includes 0, so the reading is "no zone order shown". No interval lies wholly below 0.

## Beside the reading (these decide nothing)

**Paragraphs after the first only.** Same fitted models, same split, same intervals, 227 paragraphs:

| Reader | gain (a) | gain (b) |
| --- | --- | --- |
| MiniMax | +0.179 [0.013, 0.381] | +0.269 [0.104, 0.463] |
| DeepSeek | −0.019 [−0.164, 0.130] | +0.117 [0.0003, 0.223] |

**Fitted on one reader, scored on the other** (267 paragraphs):

| Fitted → scored | gain (a) | gain (b) |
| --- | --- | --- |
| MiniMax → DeepSeek | +0.142 [−0.017, 0.293] | +0.305 [0.165, 0.443] |
| DeepSeek → MiniMax | +0.122 [−0.052, 0.314] | +0.351 [0.244, 0.451] |

**Split by the development overlap.** The development documents were identified by hashing the document ids in the
`development` field of MV-16's private `freeze.json` (sha256) and matching them to `doc_key`. That gives
5 documents, 9 sections and 49 paragraphs, which matches the run record. The fitted models are the same and the
intervals resample within each part.

| Reader | part | gain (a) | gain (b) |
| --- | --- | --- | --- |
| MiniMax | development documents (5, 49 paragraphs) | +0.162 [−0.027, 0.418] | +0.247 [0.101, 0.437] |
| MiniMax | other documents (20, 218 paragraphs) | +0.218 [0.046, 0.411] | +0.370 [0.230, 0.522] |
| DeepSeek | development documents | −0.053 [−0.410, 0.259] | +0.346 [0.116, 0.636] |
| DeepSeek | other documents | +0.143 [−0.021, 0.289] | +0.405 [0.278, 0.528] |

**Agreed sequence, described only.** The two readers give the same zone on 159 of 267 paragraphs and differ on 108.
5 of the 40 sections are agreed throughout. No gain is read from the agreed sequence.

## Stated limits

- Adjacency runs across non-frame paragraphs in 20 sections.
- Each first paragraph is scored from the start state, so both gains include first-zone regularity. The
  after-first figures above show the gains without it.
- The zones are WEAK (Kz 0.515), not PASS, and LLM-built.
- 40 sections from 25 documents, one draw. Three areas rest on one document each.
- With two readers and two gains, any one of four intervals can kill, which makes the kill conservative.
- Under independent zones, gain (a) is biased below 0, because the transition model has more parameters than the
  unigram model (seen in the synthetic tests). This pulls gain (a) towards a kill.

## Deviations

- Test wording. The row's check says "independently drawn zones give intervals including 0". The synthetic test
  asserts this for gain (b). For gain (a) it asserts that the lower bound is at or below 0 and that the reading is
  never "regular", because the bias above can put gain (a)'s interval wholly below 0. No criterion changed.
- An interval wholly below 0 was settled before the run. The row's kill is silent on that case, so the code would
  have labelled it "ambiguous" and returned it to the planner. It did not occur.
- The run's command-line flag `--expected-sha256` defaults to the frozen value. It exists only so the tests can
  run; the run used the default.

## Time

About 35 minutes in the lane. The run itself took 1.4 s wall time.
