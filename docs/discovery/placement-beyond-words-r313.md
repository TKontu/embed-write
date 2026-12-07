# PL-09: the placement score beyond shared words, on plants (R313/A124)

Row PL-09 in `docs/todo-09-corpus.md` (D-049 item 3; the loop manager's D-050 check). Its criteria were frozen in
PR #1004 before any run (D-034). The run used base `4d6ae82` plus this PR's module at commit `bd6db32` (module sha256
`ac75ef39d390ff5ce9ff7d5f13bee0ef2581bbb4b6ade52670a805c952e8702b`). Basis: machine-computed, no person's judgment, no
provider call. This record holds counts and figures only.
Private output: `output/moves/pl09-r313/results.json`, sha256
`e78e3c25ce80a289cd5c35978220ca846c69a915530f53ad61e588e6ec3c2958`; `units.jsonl` and
`candidates-beyond-words.jsonl` (151 rows) beside it.
Commands: `OMP_NUM_THREADS=2 nice -n 15 python -m experiments.placement_beyond_words check --root
/work/embed-write/output --membership .../paragraphs-r313/membership.jsonl` (passed, 14 s), then the one `run` with
`--out .../pl09-r313` (23 s, peak memory 338 MB). There was one run; nothing was repaired or re-run.

## Reading (1)

**The vector score finds plants where the unweighted shared-word rule names no other paragraph.**
Machine-planted moves between neighbouring paragraphs; real misplacements not measured; no person's judgment.

A strong-model audit that recomputes both readings from `units.jsonl` is owed before the reading is reported (D-023).

## Reading (2), beside reading (1), not changing it

**Words alone do not find plants at PL-02's and PL-03's bars.** **The vector score beats the word rule.**
This is the outcome stated beforehand for the first statement.

## Limits

- machine-planted moves between neighbours, the home is always one of the rivals read;
- the stratum is selected on the word rule, so its plants are a different, harder subset and its figures are not
  comparable with PL-02's or PL-03's;
- the same selection is applied to natives, but word-silent natives are expected to be most natives and word-silent
  plants a minority (neither share is known before the run, and both are reported), and the two may differ in length
  and kind. In this run 2,085 of 6,008 plants (0.347) and 17,487 of 27,707 natives (0.631) are word-silent;
- B controls |S| in three bands only, and nothing else about kind;
- the cut points are fixed on the full data and not drawn again in a resample, so B's interval does not carry their
  sampling variation (small with 300 or more natives);
- B not computable can have a length-coverage cause (plants and natives in different length bands), which more data of
  the same kind would not settle; the record says which cause fired. Here B was computable: all three bands usable,
  none left out;
- inside the stratum H's chance (1 divided by the size of q) is not conditioned on word status, which biases H low, so
  a "not shown" that rests on H is not "absent";
- a plant's receiving paragraph q can stand at a document edge with one neighbour (the home), so the word rule has
  fewer chances to name another paragraph for plants than for natives, which always have two;
- the altered and unaltered q differ in size by one sentence (PL-03's limit);
- a pass does not show a signal other than lexical or topical similarity;
- the word rule counts function words of 3 letters or more and reads frame sentences, not displayed paragraphs;
- "word-silent" is this rule's silence only (TF-IDF and any other lexical measure may still speak; (c) reads one of
  them);
- "not shown where the unweighted shared-word rule names no other paragraph" means not shown at these bars, not shown
  absent;
- a planted sentence is appended last in q; the source is assumed well placed; one draw; no person's judgment; real
  misplacements not measured; nothing here says a reader would agree.

Two differences from PL-08's Arm 1, stated with every figure: paragraphs are sets of population frame sentences, not
the displayed source paragraph; and the rule reads both neighbours, not the one other paragraph an item showed. PL-08's
counts (50 of 60) are not re-derived here and are no stop.

## Pins and re-derived inputs

All five pinned inputs had the sha256 the row states. PL-01's counts match: 28,379 sentences, 6,138 paragraphs, 65
documents, 27,707 interior sentences. PL-02's figures match: 6,008 plants, 3,831 centred hits (hit rate 0.6376), 3,290
TF-IDF hits, 0 tied plants per arm. PL-03's match: 27,707 native host sentences; centred sentence AUC 0.8369, TF-IDF
0.7779; 4,279 plants with an eligible host and 20,164 natives from eligible hosts; candidate threshold 0.2488, 938
candidates, their sentence ids equal to the pinned set.

## Main figures, the word-silent stratum (reading (1))

2,085 stratum plants, 17,487 stratum natives. Intervals: 95 % percentile intervals, 2,000 resamples of the 65
documents, `resample_index(65, 2000, 20261209)`, one index set for every figure; differences paired.

| Figure | Point | 95 % interval | Resamples dropped | Counts |
| --- | --- | --- | --- | --- |
| H, centred hit rate − mean chance | 0.2515 | [0.2095, 0.2843] | 0 | 910 hits of 2,085 (0.4365); mean chance 0.1850 |
| A, centred sentence AUC | 0.8110 | [0.7934, 0.8250] | 0 | 2,085 plants v. 17,487 natives; 0 tied pairs |
| wm sentence AUC (for D) | 0.6422 | [0.6288, 0.6587] | 0 | 4,563,711 tied pairs |
| D, A − wm AUC | 0.1688 | [0.1475, 0.1838] | 0 | same units |
| B, banded AUC | 0.8120 | [0.7939, 0.8254] | 0 | three bands usable, none left out |

Bars: H ≥ 0.10, A ≥ 0.70, B ≥ 0.60, lower ends above 0, 0.5, 0, 0.5; at least 300 plants and natives; at most 5 % of
resamples dropped. All are met.

## Reading (2) figures (all 6,008 plants, all 27,707 natives)

| Figure | Point | 95 % interval | Resamples dropped | Counts |
| --- | --- | --- | --- | --- |
| word arm hit rate − mean chance | 0.2770 | [0.2488, 0.3028] | 0 | 2,837 hits (0.4722); mean chance 0.1952; 194 tied plants |
| word arm sentence AUC | 0.6932 | [0.6770, 0.7130] | 0 | 5,304,556 tied pairs |
| centred hit rate − mean chance | 0.4425 | [0.4086, 0.4711] | 0 | 3,831 hits |
| centred sentence AUC | 0.8369 | [0.8220, 0.8505] | 0 | 0 tied pairs |
| centred − word, hit rate | 0.1654 | [0.1460, 0.1821] | 0 | paired |
| centred − word, sentence AUC | 0.1437 | [0.1290, 0.1550] | 0 | paired |

The word arm's AUC 0.6932 is below the 0.70 bar; this is why words alone do not find plants at the bars.

## Beside it, deciding nothing

(a) Counts. Plants: 2,085 word-silent, 3,923 named, 0 empty (1,159 strict). Natives: 17,487 word-silent, 10,220 named,
0 empty (12,869 strict).

| Plants | centred hit | centred miss |
| --- | --- | --- |
| word-silent | 910 | 1,175 |
| named | 2,921 | 1,002 |

- Complementary stratum (the rule names another paragraph), 3,923 plants v. 10,220 natives: H 0.5440 [0.5096,
  0.5755], A 0.8169 [0.8005, 0.8337].
- Stratum hits whose best other paragraph is the home p: 792 of 910 (0.8703).
- Stratum by s's original place in p: first 249 of 595 (0.4185, H 0.2284); interior 393 of 911 (0.4314, H 0.2510);
  last 268 of 579 (0.4629, H 0.2759).
- Word arm with a tie at the top credited 1 divided by the number tied: hit rate 0.4867, minus chance 0.2915 [0.2638,
  0.3170].
- H with the rivals limited to the word-silent sentences of the altered q: 0.3407 [0.3057, 0.3673]; 1,257 hits of
  2,085, mean chance 0.2622.
- Banded D: 0.1723 [0.1511, 0.1877], 0 resamples dropped.
- Cut points c1 = 12, c2 = 18.

| Band | Plants | Natives | A_b | wm AUC in band |
| --- | --- | --- | --- | --- |
| low (size ≤ 12) | 738 | 6,393 | 0.7970 | 0.6493 |
| middle (12 < size ≤ 18) | 623 | 5,594 | 0.8195 | 0.6457 |
| high (size > 18) | 724 | 5,500 | 0.8208 | 0.6248 |

(b) Strict stratum (own share strictly larger), 1,159 plants v. 12,869 natives: H 0.1933 [0.1499, 0.2287], A 0.8090
[0.7926, 0.8255].

(c) Both-silent stratum (word-silent and TF-IDF misfit at or below 0), 1,027 plants v. 14,366 natives: H 0.1268
[0.0838, 0.1644], A 0.7809 [0.7642, 0.7955].

(d) The loop manager's restrictions. Each is a subset reading, not the row's reading. 178 of 27,707 host sentences had
a `None` span (rule-2 flag False).

| Subset | Stratum plants / natives | H | A | D | B (c1, c2) | Words reading (1)'s rule would give |
| --- | --- | --- | --- | --- | --- | --- |
| body | 1,419 / 12,810 | 0.2274 [0.1943, 0.2546] | 0.7985 [0.7805, 0.8144] | 0.1517 [0.1291, 0.1699] | 0.7997 [0.7821, 0.8156] (12, 19) | the vector score finds plants where the unweighted shared-word rule names no other paragraph |
| long | 1,849 / 15,901 | 0.2539 [0.2111, 0.2895] | 0.8148 [0.7962, 0.8304] | 0.1732 [0.1506, 0.1887] | 0.8159 [0.7973, 0.8311] (13, 19) | the vector score finds plants where the unweighted shared-word rule names no other paragraph |
| both | 1,331 / 12,012 | 0.2285 [0.1913, 0.2592] | 0.8009 [0.7822, 0.8183] | 0.1569 [0.1327, 0.1751] | 0.8023 [0.7835, 0.8196] (13, 19) | the vector score finds plants where the unweighted shared-word rule names no other paragraph |

Reading (2) in the subsets (a subset reading, not the row's reading):

| Subset | Plants / natives | Word arm H | Word AUC | Centred − word H | Centred − word AUC | Statements |
| --- | --- | --- | --- | --- | --- | --- |
| body | 4,279 / 20,164 | 0.2731 [0.2421, 0.3027] | 0.7044 [0.6862, 0.7276] | 0.1636 [0.1429, 0.1828] | 0.1282 [0.1134, 0.1398] | words alone find plants; the vector score beats the word rule |
| long | 5,476 / 25,246 | 0.2807 [0.2513, 0.3076] | 0.6987 [0.6818, 0.7194] | 0.1669 [0.1462, 0.1855] | 0.1424 [0.1288, 0.1532] | words alone do not find plants at PL-02's and PL-03's bars; the vector score beats the word rule |
| both | 4,069 / 18,990 | 0.2759 [0.2445, 0.3063] | 0.7058 [0.6877, 0.7297] | 0.1656 [0.1439, 0.1868] | 0.1297 [0.1155, 0.1410] | words alone find plants; the vector score beats the word rule |

The words statement differs from the main one in the body and both subsets: the word AUC passes 0.70 there. This is
reported as a difference and decides nothing. No resample was dropped for any subset figure.

(e) Product. Of PL-03's 938 native candidates, 151 are word-silent (43 of 65 documents hold at least one, at most 13
in one document); 65 of the 151 are in the strict stratum and 34 in the both-silent stratum. For 744 of the 938 the
rule names the very neighbour the vector points to. The list is for a later reading by the operator's marks or a
reader; a candidate is not shown to be misplaced, and being word-silent does not make it more likely so.

## Choices where the row is silent (fixed in the module docstring before the run)

wm is the float (best − own) / |S|, the naming decision read on the integer counts; the neighbour the rule names is the
first in source order with the largest count; in H with word-silent rivals a tie at the top is a miss; NaN resamples
are dropped from percentile intervals and counted.
