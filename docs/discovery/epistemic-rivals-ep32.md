# EP-32: tests T1 and T2 of D-029 under the fixed rival list (run ep32)

**LLM-built.** Code, rival rules, run and this record were written by an LLM lane (R313/A44, Claude). No expert and no
reader judged anything here. Numbers only; no corpus text. No G-01 threshold is set or read. Not yet audited (D-023).
Private outputs: `output/epistemic-dims/ep32/` (`freeze.json`, `run.json`, `run.log`). Code: `experiments/epistemic_rivals.py`.

## Commands and times (UTC, 2026-12-05)

```sh
O=/work/embed-write/output; E=$O/epistemic-dims
P="--out $E/ep32 --units $O/epistemic-corpus-v3/units --vectors $E/v3-vectors --frame $O/epistemic-corpus-v3/frame.jsonl --ep17 $E/ep17 --ep30 $E/ep30"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
nice -n 15 /work/embed-write/.venv/bin/python -m experiments.epistemic_rivals freeze $P   # frozen 07:52:47
nice -n 15 /work/embed-write/.venv/bin/python -m experiments.epistemic_rivals run $P      # 07:52:54 to 07:55:08
```

One freeze, one run, no stop. The run took 127 s of computation on 2 threads, CPU only; peak resident memory 273 MB;
vectors memory-mapped and projected in blocks of at most 8,192 rows. Rows read: 40,791 sentences (40,766 kept after
removing exact duplicates), 65 documents. No row was corrected.

## Premises (checked before any code)

- The version-3 sentence vectors (`5e94f8d6…`), their mark, the sentence units, `units.json`, the frame (`cf603797…`), the
  ep17 pair vectors, the pair rows and the EP-27 rule all equal what the ep30 freeze records.
- The four directions EP-30 used are rebuilt from the stored ep17 pair vectors and the tracked pair rows (set ep21);
  `epistemic_run_v3.directions` and `scores`, unchanged, through the EP-24 projection step.
- The rival cues are computed from the version-3 sentence text (`units-sentence.jsonl`, the frame's sentences), streamed.
- Marked sentences (high pole, lexicon 6): frame 3,296; general 1,443; obligation 912; hedged 1,707. All at least 300.

## The freeze (before any figure)

`ep32/freeze.json`, SHA-256 `8378fd4d…`, from the code of commit `d99c40e`. It holds `RULE` of `epistemic_rivals.py` (the
T1, reopen and T2 texts, the cue rules, the floors, the strata, least group 300, 1,000 document resamples with seed 313), the
EP-27 rule, the code hashes (the ep30 code set plus `epistemic_rivals.py`), the input hashes above and the hashes of the ep30
`freeze.json` and `run.json`. `freeze` refuses when one is there; `run` refuses without it, when anything differs, and when
`run.json` is there.

Frozen definitions, in short:

- **Population and reference:** kept version-3 sentences. One reference for all groups, the EP-27 one: sentences free of the
  markers and wide families of the four judged dimensions, without negation and past auxiliary (17,134 sentences).
- **Group:** the high marked group of each dimension. **Score:** dot product with its direction.
- **Raw T1 figure:** AUC of group against reference, pairs only inside one document, 95 % interval from document resamples.
- **Rival cues (from text, fixed rules in `CUE_RULES`):** past tense: was, were, had, did or a word ending in "-ed", minus a
  stoplist; negation: the EP-27 pattern; first person: the `epistemic_dims` pattern; quotation marks: straight or curly
  double marks, guillemets, the left single mark (not the apostrophe); modal word: can, could, may, might, must, shall,
  should, will, would, ought, can't, won't; determiner share: listed determiners per word; length: word count.
- **Matched:** pairs only inside one document and one stratum: length class (factor 1.1), determiner-share class (width 0.05,
  seven classes), or cue present or absent. **Removed:** binary cue: cue sentences dropped from group and reference;
  length and determiner share: scores after least squares on the cue and one constant per document; document: the lowest AUC
  with one document left out. Every figure is already inside documents, so for document the matched figure is the raw one.
- **Defined:** a form counts when at least 300 group sentences share a stratum with a reference sentence (removed: remain).
- **T1 pass:** raw at least 0.65, its lower end at least 0.60, and under every rival at least one defined form and every
  defined form at least 0.60.
- **Reopen (D-029):** the rival's own group (cue sentences not marked on the dimension; for length and determiner share the
  further of the reference's bottom and top quartile groups) against the same reference on the dimension's direction:
  |AUC − 0.5| larger than the dimension's own |AUC − 0.5|.
- **T2 pass:** the EP-27 rule as frozen reads "distinct", no published variant reads "not distinct", at most one reads
  "undecided" or "too few".

## T1: the table

Basis for every figure: the 40,766 kept version-3 sentences of 65 documents; LLM-built markers (lexicon 6), pairs, directions
and code; metric AUC inside documents against the one reference (17,134), 95 % interval from 1,000 document resamples
(seed 313). n is the group sentences counted. Rival distance: |AUC − 0.5| of the rival's own group, with its size. Own
distance is the raw |AUC − 0.5|: frame 0.259, general 0.226, obligation 0.189, hedged 0.291.

| Dimension | Rival | Matched AUC (interval), n | Removed AUC (interval), n | Rival distance (n) | Reopens | Pass (≥ 0.60) |
|---|---|---|---|---|---|---|
| Frame | raw | 0.759 (0.738 to 0.773), 3,296 | | | | pass |
| Frame | document | as raw | 0.752 (lowest of 65 left out), 3,296 | – | no | pass |
| Frame | length | 0.745 (0.722 to 0.758), 3,154 | 0.714 (0.683 to 0.737), 3,296 | 0.069 (13,046) | no | pass |
| Frame | past tense | 0.750 (0.727 to 0.767), 3,296 | 0.750 (0.735 to 0.770), 552 | 0.025 (24,484) | no | pass |
| Frame | negation | 0.757 (0.740 to 0.770), 2,486 | 0.757 (0.740 to 0.770), 2,486 | 0.041 (6,677) | no | pass |
| Frame | first person | 0.758 (0.731 to 0.776), 3,296 | 0.758 (0.730 to 0.777), 2,855 | 0.099 (4,519) | no | pass |
| Frame | quotation marks | 0.736 (0.708 to 0.756), 3,289 | 0.740 (0.711 to 0.760), 1,999 | 0.155 (2,651) | no | pass |
| Frame | determiner share | 0.751 (0.729 to 0.767), 3,293 | 0.758 (0.738 to 0.771), 3,296 | 0.033 (8,660) | no | pass |
| Frame | modal word | 0.754 (0.727 to 0.771), 3,296 | 0.755 (0.727 to 0.770), 2,389 | 0.101 (8,621) | no | pass |
| General (high) | raw | 0.726 (0.704 to 0.741), 1,443 | | | | pass |
| General (high) | document | as raw | 0.717, 1,443 | – | no | pass |
| General (high) | length | 0.715 (0.689 to 0.730), 1,401 | 0.712 (0.689 to 0.727), 1,443 | 0.113 (7,031) | no | pass |
| General (high) | past tense | 0.723 (0.704 to 0.735), 1,443 | 0.733 (0.704 to 0.762), 753 | 0.003 (23,383) | no | pass |
| General (high) | negation | 0.723 (0.697 to 0.740), 1,174 | 0.723 (0.697 to 0.740), 1,174 | 0.017 (6,585) | no | pass |
| General (high) | first person | 0.728 (0.705 to 0.741), 1,443 | 0.729 (0.705 to 0.741), 1,318 | 0.021 (4,676) | no | pass |
| General (high) | quotation marks | 0.724 (0.700 to 0.739), 1,442 | 0.724 (0.700 to 0.740), 1,349 | 0.044 (3,385) | no | pass |
| General (high) | determiner share | 0.715 (0.697 to 0.730), 1,439 | 0.717 (0.693 to 0.733), 1,443 | 0.133 (8,322) | no | pass |
| General (high) | modal word | 0.706 (0.682 to 0.721), 1,442 | 0.706 (0.684 to 0.721), 929 | 0.087 (8,429) | no | pass |
| Obligation | raw | 0.689 (0.660 to 0.714), 912 | | | | pass |
| Obligation | document | as raw | 0.678, 912 | – | no | pass |
| Obligation | length | 0.683 (0.633 to 0.711), 886 | 0.672 (0.640 to 0.697), 912 | 0.133 (7,584) | no | pass |
| Obligation | past tense | 0.697 (0.670 to 0.722), 912 | not tested (267 left) | 0.148 (26,608) | no | pass |
| Obligation | negation | 0.716 (0.695 to 0.739), 784 | 0.716 (0.695 to 0.739), 784 | **0.292** (7,373) | **yes** | pass |
| Obligation | first person | 0.693 (0.663 to 0.724), 912 | 0.694 (0.663 to 0.726), 850 | 0.094 (4,900) | no | pass |
| Obligation | quotation marks | 0.699 (0.663 to 0.721), 912 | 0.700 (0.664 to 0.722), 813 | 0.116 (3,854) | no | pass |
| Obligation | determiner share | 0.684 (0.653 to 0.712), 910 | 0.689 (0.660 to 0.713), 912 | 0.144 (9,170) | no | pass |
| Obligation | modal word | 0.699 (0.677 to 0.738), 910 | not tested (270 left) | 0.079 (8,900) | no | pass |
| Hedged | raw | 0.791 (0.764 to 0.834), 1,707 | | | | pass |
| Hedged | document | as raw | 0.779, 1,707 | – | no | pass |
| Hedged | length | 0.748 (0.705 to 0.785), 1,615 | 0.717 (0.659 to 0.780), 1,707 | 0.186 (14,032) | no | pass |
| Hedged | past tense | 0.787 (0.756 to 0.831), 1,707 | 0.780 (0.757 to 0.824), 551 | 0.061 (26,097) | no | pass |
| Hedged | negation | 0.766 (0.740 to 0.817), 1,281 | 0.766 (0.740 to 0.817), 1,281 | 0.186 (7,075) | no | pass |
| Hedged | first person | 0.790 (0.763 to 0.837), 1,707 | 0.790 (0.762 to 0.837), 1,422 | 0.132 (4,677) | no | pass |
| Hedged | quotation marks | 0.787 (0.759 to 0.833), 1,707 | 0.786 (0.759 to 0.833), 1,521 | 0.160 (3,767) | no | pass |
| Hedged | determiner share | 0.779 (0.752 to 0.827), 1,705 | 0.789 (0.762 to 0.833), 1,707 | 0.035 (8,950) | no | pass |
| Hedged | modal word | 0.756 (0.724 to 0.810), 1,706 | 0.758 (0.723 to 0.817), 905 | 0.226 (8,740) | no | pass |

Lowest figure under any rival: frame 0.714 (length removed), general 0.706 (modal word), obligation 0.672 (length removed),
hedged 0.717 (length removed).

Notes on reading the table:

- The reference holds no negated sentence (EP-27 form), so for negation the matched and removed figures are the same pairs.
- For obligation, the modal-word and past-tense removed forms leave under 300 sentences and are not tested; the matched forms
  are (0.699 and 0.697). The obligation markers contain modal words, so "modal word removed" removes most of the group by
  construction.
- Counts of the cues over the 40,766 sentences: past tense 27,253; negation 7,501; first person 4,962; quotation marks 3,953;
  modal word 9,542; median determiner share 0.130.

## T2: the EP-27 rule and its published variants on the same scores

Basis: the same sentences, scores and reference; the EP-27 rule as frozen in ep27 (imported, unchanged), 1,000 document
resamples; LLM-built. Answers identical to ep30's.

| Dimension | frozen | document_only | length_removed | least_200 | least_500 | as_strata | all_writers |
|---|---|---|---|---|---|---|---|
| Frame | distinct | distinct | distinct | distinct | distinct | distinct | distinct |
| General | distinct | distinct | distinct | distinct | distinct | distinct | undecided |
| Obligation | not distinct | not distinct | not distinct | not distinct | not distinct | undecided | not distinct |
| Hedged | not distinct | undecided | not distinct | not distinct | not distinct | undecided | not distinct |

Margins are in `run.json` (`rule`).

## Pass or fail per test (floors frozen before the run; nothing tuned after)

| Dimension | T1 (raw ≥ 0.65, lower end ≥ 0.60, ≥ 0.60 under each rival) | T2 (frozen distinct; no "not distinct"; ≤ 1 undecided) | Reopen condition |
|---|---|---|---|
| General vs particular (high pole) | **pass** (0.726; lower 0.704; lowest under a rival 0.706) | **pass** (1 undecided: all_writers) | none |
| Attribution frame | **pass** (0.759; lower 0.738; lowest 0.714) | **pass** (7 of 7 distinct) | none |
| Obligation | **pass** (0.689; lower 0.660; lowest 0.672) | **fail** (frozen not distinct; 5 variants not distinct) | **negation** stands further (0.292 against 0.189) |
| Hedged | **pass** (0.791; lower 0.764; lowest 0.717) | **fail** (frozen not distinct; 4 variants not distinct, 2 undecided) | none |

Read against D-029: frame and general pass T1 and T2, which is what "ship as a detector" needs; T3 and T4 are open.
Obligation and hedged fail T2. For obligation, the negation group stands further from the reference on its direction than
the obligation group does; this is the rule's reopen condition and the same finding as EP-27's column margin.

## What this does not show

- T3 (agreement beyond the marker words) and T4 (the outside check) are not tested here.
- One embedding model (bge-m3), one marker lexicon (6), one set of LLM-written pairs. No reader, expert or LLM evaluator
  judged any sentence; all figures are LLM-built.
- The cue rules are word lists and patterns. Irregular past forms ("said") are not past tense here; "that" counts as a
  determiner wherever it stands; first person and modal words are matched by form, not by use.
- A rival not on the list is not controlled. Rivals are controlled one at a time, not jointly.
- It sets no G-01 threshold, builds no operator page and decides nothing for EP-06.

## Deviations and residuals

- **Table printer after the run.** `run.json` was written by the frozen code (`d99c40e`); the command then stopped in
  `table()`, which formats the output, on an interval that is absent for the document rival. The printer was fixed in the
  next commit (presentation only; no computation changed) and the table above was printed from the stored `run.json`. The
  run was not given again: `run.json` exists and `check_freeze` would now report the changed code hash.
- **"Matched or removed".** Read as: both forms reported; each defined form must reach 0.60, and at least one must be
  defined. Fixed in the freeze before the run.
- **Raw figure.** Against the one EP-27 reference, not against each dimension's own marker-free sentences; so it differs
  from ep30's pole figures (for example general 0.726 here, 0.706 in ep30).
- **Tests.** Written before the module and seen failing (import error), then passing; a mutation that ignores the rivals in
  the T1 pass makes the planted-cue test fail.
