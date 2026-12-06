# PL-01: own-paragraph recovery (R313/A93)

Row PL-01 in `docs/todo-09-corpus.md`, D-043 item 2. The criteria were frozen in commit b2d1656 before the run.
No provider call was made. All figures below are machine-computed by `experiments/placement_recovery.py`. No expert
judged anything, and none of this is gate evidence. Private results: `output/moves/pl01-r313/results.json`
(sha256 b306d526…49522). Run time 29 s.

## Population

- 40,791 version-3 frame sentences. MV-11 maps 28,379 of them to 6,138 source paragraphs of 3 or more frame
  sentences, across all 65 documents. No document was skipped.
- Reading (a), interior: 27,707 sentences with two neighbours (chance 1/3). First paragraphs: 341 sentences. Last
  paragraphs: 331 sentences. Both have one neighbour (chance 1/2).
- Reading (b): 25,050 sentences whose section holds 2 or more population paragraphs (mean chance 0.213).

## Top-1, with 95 % intervals from 2000 document resamples

| Reading | raw | centred (document mean removed) | TF-IDF |
| --- | --- | --- | --- |
| (a) interior | 64.5 % [62.9, 66.0] | **67.3 % [65.7, 68.7]** | 62.0 % [60.6, 63.5] |
| (a) first paragraphs | 78.6 % [73.2, 83.4] | 79.2 % [74.4, 83.4] | 70.1 % [63.5, 76.0] |
| (a) last paragraphs | 82.2 % [76.9, 86.8] | 84.6 % [80.1, 88.6] | 78.2 % [72.2, 83.4] |
| (b) same section | 53.0 % [50.2, 55.2] | 55.9 % [52.8, 58.2] | 50.2 % [47.4, 52.4] |

The best vector arm is **centred**, picked on (a) interior. Its gain over TF-IDF (paired interval):

- (a) interior: +5.2 points [4.3, 6.0]
- first: +9.1 [3.9, 14.9]
- last: +6.3 [0.9, 12.0]
- (b): +5.7 [4.8, 6.5]

## Companion: which third of the document

A paragraph's mean raw vector predicts the third of the document it sits in (first, middle or last). The model is a
numpy multinomial logistic regression, trained and tested in 5 folds split by document. Over 6,138 paragraphs it is
right 40.8 % of the time [37.8, 42.9]. The largest class is 34.0 %, and the folds range from 36.0 % to 44.5 %. That
is under 45 %, so the **companion is killed**.

## Reading by the frozen rule

- Main kill not met. Top-1 of 67.3 % is at or above 50 %. The gain of +5.2 points is at least 5, and its interval
  excludes 0.
- Reading: **placement signal**, with the companion killed beside it.
- In plain terms: a sentence's vector usually finds its own paragraph against the paragraphs next to it. It does
  only slightly better than word overlap, though. A paragraph's mean vector says little about where in the document
  the paragraph sits.

## Residuals

- The gain is barely over the 5-point line. Its interval runs from 4.3 to 6.0, so the lower end is under 5. The
  frozen rule reads the point estimate against 5 and only asks that the interval exclude 0. A stricter reading,
  with the whole interval at 5 or more, would kill the main reading.
- Choices the row left open were fixed in the module docstring before the run:
  - Neighbours and section sets count population paragraphs only.
  - A tie counts as a miss.
  - The kill reads interior sentences.
  - TF-IDF tokens are lower-cased letter runs, weighted `log(N/df)+1`.
  - The third of a paragraph comes from the mean frame `pos` of its sentences.
- The classifier and its settings (L2 0.01, 400 steps) were not tuned. A stronger classifier might pass 45 %, so the
  companion kill stands for this classifier only.
- Paragraph sizes count kept frame sentences only, as in MV-11. The 184 unmapped sentences are left out.
- Memory: the frame is streamed per document and the vectors are memory-mapped. The companion keeps 6,138 × 1024
  float32 values (about 25 MB). Larger corpora were not tested.
