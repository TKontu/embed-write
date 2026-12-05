# Epistemic dimensions, run ep30: the frozen dimension run on frame version 3

**LLM-built.** Contrast pairs, their reads, the marker lists, the rule and the code come from language models. No expert and
no human label was used. This is not a G-01 result and proposes no threshold. Numbers only; no corpus text.

Run `ep30` (R313/A40, item EP-30), 2026-12-05. Basis: the 40,791 sentences of frame version 3 (65 documents; 40,766 after
removing exact duplicates), their stored vectors (`output/epistemic-dims/v3-vectors/`, EP-29: 127 sentences embedded new,
the rest copied byte for byte from version 2), and the directions of the stored ep17 pair vectors, set ep21 (headline
writers, pairs of 15 to 30 words). No new pair, no new direction, no writer call, nothing embedded. One freeze, one run.
Private outputs: `output/epistemic-dims/ep30/`. Code: `experiments/epistemic_run_v3.py`. Not yet audited (D-023).

## Commands and times (UTC)

```sh
R=/work/embed-write/output; M=/home/dev/.cache/embed-write/models/bge-m3
python -m experiments.epistemic_run_v3 old-freezes --root $R --model-dir $M   # 06:18:48, 7 s, exit 0
python -m experiments.epistemic_run_v3 freeze      --root $R --model-dir $M   # frozen 06:19:09
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 python -m experiments.epistemic_run_v3 run --root $R --model-dir $M   # 06:19:13 to 06:20:02
```

The run took 46 s on 3 threads. CPU only. Peak resident memory was 273 MB. Vectors were memory-mapped and read in blocks of
at most 8,192 rows.

## The freeze (before any figure)

`ep30/freeze.json`, SHA-256 `7fb62d60aad2…`, written at 06:19:09 from the code of commit `02fbba1`. The run refuses when
anything below differs from it.

- Frame version 3. The frame is pinned to SHA-256 `cf6037973a91…`. The record also holds the hashes of the splitter, the
  Markdown reader, the word list and the builder, each checked against the frame build. A frame of version 2, or any other
  frame hash, is refused.
- The vectors of `sentence`, `window2` and `window3`: `5e94f8d6…`, `a92c8f30…`, `b592324b…`. Each is checked against its
  mark (units, completeness, model files). `check.txt` of `epistemic_vectors_v3` must pass for all three types.
- The ep17 pair vectors (`5ca9d6d9…`) are checked against the ep17 freeze. Also hashed: the tracked pair rows, the files ep17
  `freeze.json`, ep21 `metrics.json`, ep27 `freeze.json` and ep27 `run.json`, and the model files.
- The rule is `epistemic_distinct.RULE`, imported. The freeze refuses if it differs from the rule in the ep27 freeze. It was
  not re-tuned.
- Code hashes: the files of the ep27 code set, plus `epistemic_run_v3.py` (`7a5dd63b…`), `epistemic_projection.py`,
  `epistemic_vectors_v3.py`, `epistemic_frame_v3.py` and `epistemic_reuse.py`.
- Seeds: 1,000 document resamples, seed 313 (the rule's). The bound for a material window difference is 0.02
  (`epistemic_dims.UNIT_MARGIN`).
- `definitions['units']` names "Version-3 sentences". This was fixed in `epistemic_dims.definitions` (the EP-29 residual).
  Version-2 freezes keep their old text.
- Expected readings, written into the freeze:
  - Rule: the frozen variant gives ep27's answers (frame distinct, general distinct, obligation not distinct, hedged not
    distinct).
  - Poles: every judged pole AUC inside documents is within 0.01 of ep21.
  - Windows: each window pole AUC is within the bound of its member mean, as in ep21.
    This clause was an error in the frozen expectation: ep21's own figures were already past the bound in four cells (see the reading below).
  - Window agreement and marked-only agreement beside their member means: no expectation, because they are measured here for
    the first time.

## Old freezes still check

The check is `old-freezes`. It reports two parts per freeze: (a) the recorded data hashes, meaning vectors, units, frame, pair
vectors, headline pairs, published outputs and raw pairs, together with the consistency checks of the data; (b) the code drift,
listed. Drift is allowed only where the file already differed from its recorded hash at base `74ef3a3` or `28e1024`, checked
with `git show`.

| Freeze | Data | Code drift (listed, all already present at the bases) |
| --- | --- | --- |
| ep17 | all match | `epistemic_dims.py`, `epistemic_examples.py`, `epistemic_markers.py`, `epistemic_pairs.py`, `epistemic_stats.py`, `data/epistemic_lexicons.json`; 18 `definitions` entries; the headline-pairs comparison with the current code's rows |
| ep21 | all match | `epistemic_dims.py` |
| ep27 | all match | `epistemic_dims.py` |

The only old-freeze file this change alters is `epistemic_dims.py`, which had already drifted for all three freezes. ep21's
recorded `definitions` still match.

## Figures

**Who built them:** LLM-built pairs, markers and code. No expert.

**Basis, unless a section says otherwise:**

- Population: the 40,766 deduplicated version-3 sentences of 65 documents.
- Markers: lexicon 6.
- Scores: dot products with the ep21-set directions, computed through the projection step of EP-24.
- Intervals: 2.5 to 97.5 percentiles over the 1,000 document resamples.

### Poles (AUC inside documents, against marker-free sentences) and the change against ep21

| Dimension | Pole | n marked | ep30 | Interval | ep21 | Change |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Frame | high | 3,296 | 0.743 | 0.725 to 0.758 | 0.745 | -0.002 |
| General | high | 1,443 | 0.706 | 0.681 to 0.722 | 0.707 | -0.001 |
| General | low | 3,625 | 0.658 | 0.608 to 0.722 | 0.658 | 0.000 |
| Obligation | high | 912 | 0.795 | 0.776 to 0.810 | 0.795 | 0.000 |
| Hedged | high | 1,707 | 0.759 | 0.730 to 0.806 | 0.760 | -0.001 |
| Stance (reported, not judged) | high / low | 51 / ‑ | 0.805 / 0.630 | | 0.806 / 0.629 | -0.001 / 0.001 |
| Inferred (reported, not judged) | high / low | 273 / ‑ | 0.625 / 0.567 | | 0.625 / 0.569 | 0.000 / -0.002 |

Frame, obligation and hedged have no low pole: it was declared absent, as in ep21.

Documents that hold both groups, and so count in each within-document figure (`documents_counted` in run.json): frame 18,
general 15, obligation 7, hedged 12.

Beside the obligation and hedged pole figures (audit 6, material 2): obligation stands at 0.795 against its own marker-free sentences but at 0.689 (0.660 to 0.714) against the one reference of the rule, and negation stands further out on its direction than its own group (audit 7); hedged stands at 0.759, and at 0.709 with length and document removed. Neither 0.795 nor 0.759 is to be quoted without these.

### The ep27 rule on version 3 (frozen variant): margin (interval), and the change against ep27

| Dimension | Column margin | Row margin | Answer | ep27 answer | Column change | Row change |
| --- | --- | --- | --- | --- | ---: | ---: |
| Frame | 0.064 (0.039 to 0.093) | 0.085 (0.059 to 0.108) | distinct | distinct | -0.002 | -0.001 |
| General | 0.094 (0.041 to 0.133) | 0.074 (0.024 to 0.107) | distinct | distinct | +0.002 | +0.002 |
| Obligation | -0.137 (-0.202 to -0.102) | -0.039 (-0.081 to -0.010) | not distinct | not distinct | -0.000 | +0.000 |
| Hedged | 0.026 (-0.014 to 0.084) | -0.059 (-0.096 to -0.017) | not distinct | not distinct | -0.001 | -0.001 |

Variants, with answers and margins in `run.json`:

- Every answer of every published variant is the same as in ep27. The variants are document only, length removed, least 200,
  least 500, as strata and all writers.
- The answer flips against the frozen variant are also the same as in ep27:
  - general: all writers gives undecided;
  - obligation: as strata gives undecided;
  - hedged: document only and as strata give undecided.
- Across all variants and dimensions, no margin moved by more than 0.003.

### Windows beside their member mean (EP-24; audit 5's open part)

**Population:** units that cover the same sentences for every type. There are 36,130 sentences, 32,131 windows of two and
28,132 windows of three.

**Figures:**

- pole AUC: high-marked units against marker-free units, inside documents;
- agreement: Spearman of the marker score with the score;
- marked-only: the same Spearman over marked units only.

**Member mean:** the same figure computed on the mean of the member sentences' own scores.

**Material:** a difference above 0.02.

| Type | Dimension | Pole AUC: window / member mean | Agreement: window / member mean | Marked-only: window / member mean |
| --- | --- | --- | --- | --- |
| sentence | Frame | 0.751 | 0.223 | 0.101 |
| sentence | General | 0.704 | 0.200 | 0.520 |
| sentence | Obligation | 0.792 | 0.134 | 0.066 |
| sentence | Hedged | 0.765 | 0.181 | 0.141 |
| window2 | Frame | 0.700 / 0.718 | 0.217 / 0.249 **material** | 0.109 / 0.158 **material** |
| window2 | General | 0.635 / 0.647 | 0.291 / 0.231 **material** | 0.553 / 0.480 **material** |
| window2 | Obligation | 0.761 / 0.770 | 0.158 / 0.166 | 0.148 / 0.157 |
| window2 | Hedged | 0.684 / 0.716 **material** | 0.175 / 0.202 **material** | 0.101 / 0.141 **material** |
| window3 | Frame | 0.684 / 0.707 **material** | 0.218 / 0.268 **material** | 0.105 / 0.166 **material** |
| window3 | General | 0.594 / 0.616 **material** | 0.339 / 0.251 **material** | 0.573 / 0.473 **material** |
| window3 | Obligation | 0.742 / 0.756 | 0.169 / 0.183 | 0.207 / 0.221 |
| window3 | Hedged | 0.657 / 0.700 **material** | 0.179 / 0.218 **material** | 0.106 / 0.161 **material** |

What the windows show:

- **16 of the 24 window figures differ materially from their member mean.** All of them belong to frame, general or hedged.
  By D-028 and EP-24, each of those window figures is unusable until a new decision.
- Obligation stays within the bound for all six of its window figures, but that is a threshold outcome only (see the reading below).
- For frame and hedged, the member mean is higher than the window score on every figure. For general, the window is higher
  on both agreements and lower on pole AUC.
- **Against ep21:**
  - Every window figure changes by at most 0.006 in absolute value.
  - ep21's window pole AUC and its control are reproduced to within 0.003.
  - The window agreement and the marked-only agreement had no member mean in ep21. They have one here.

### Against the expected readings

| Dimension | Rule answer | Poles within 0.01 | Window pole AUC not material |
| --- | --- | --- | --- |
| Frame | as expected | as expected | **not** (window3) |
| General | as expected | as expected | **not** (window3) |
| Obligation | as expected | as expected | as expected |
| Hedged | as expected | as expected | **not** (window2 and window3) |

The window pole expectation was wrong for three of the four judged dimensions. The expectation "within the bound, as in
ep21" was wrong when it was written. ep21's own stored figures already had the window pole figure further than 0.02 from its
member-sentence mean in four cells: hedged, window of two, 0.032; hedged, window of three, 0.043; frame, window of three,
0.024; general, window of three, 0.022 (ep30: 0.033, 0.043, 0.023, 0.022). Version 3 did not cause the failure; ep30
reproduces ep21's window figures to within 0.006.

Consequence, stated plainly: the check kept beside the D-028 exception has failed since ep21, so the exception as a whole
goes back for a decision. Until then no window figure of this run is to be quoted, obligation's included (all 8 window pole
figures lie below their member mean and all 8 resample intervals exclude 0, obligation's -0.014 to -0.005 and -0.019 to
-0.008, audit 7; its "within the bound" is a threshold outcome, not evidence that window scores compare). Sentence figures
are not affected.

## Change against ep21 and ep27, per judged dimension

| Dimension | Pole change against ep21 | Answer change against ep27 | Margin change against ep27 |
| --- | --- | --- | --- |
| Frame | at most 0.002 | none | at most 0.003 |
| General | at most 0.001 | none | at most 0.003 |
| Obligation | at most 0.000 | none | at most 0.003 |
| Hedged | at most 0.001 | none | at most 0.003 |

The changed sentences can be named as a cause **only by count**. Between version 2 and version 3:

- Sentences: 40,859 became 40,791 (40,830 and 40,766 after deduplication).
- 127 sentences are new and were embedded.
- The changes also include sentences dropped from the frame.

This run does not separate the effect of the new sentences from the effect of the dropped ones.

## What this does not show

- That any dimension is measured, or that it is distinct, by expert judgment. Everything here is LLM-built, and no answer here
  is a G-01 threshold.
- That the rule is a stable instrument. Its answers were already known from ep27, and the rule was imported, not blinded to
  them.
- That window scores are comparable with sentence scores. The material differences say the opposite for frame, general and
  hedged.
- Which of the version-3 frame changes moved any figure. The changes are at most 0.003 (values; interval ends moved by up to 0.004, audit 7) and are not attributed.

## Deviations and residuals

- **Directions.** The packet's "ep17 headline directions" is read as the directions of the ep17 pairs in set ep21. That is the
  set the frozen rule names. The six directions use the same tracked rows as ep21 and ep27.
- **Tests after the draft.** The tests were written after a first draft of the module. A failing test is shown for the
  `definitions` fix. For the new module, each of 8 targeted code mutations made its test fail, and all tests pass on the code
  as it stands.
- **ep27's `pairs` key.** It hashes only the dimension names, because `_lines` was applied to a dict, so it does not detect a
  changed pair row. ep30 hashes the rows themselves. The ep27 freeze is unchanged.
- **Drift lists.** The code-derived drift of ep17 (the `definitions` entries and the headline comparison) is a constant
  measured at `28e1024`. File drift is checked with git at run time.
- **Window figures.** They are unusable, obligation's included, until a decision on the D-028 exception as a whole.
