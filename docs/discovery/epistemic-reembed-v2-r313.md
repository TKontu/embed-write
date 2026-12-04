# Vectors for the version-2 units, the word floor and the clause unit (R313/A14, EP-11): counts only

LLM-built by the executor (Claude). Nobody has checked it. No direction, marker score or statistic was
computed. This file holds counts only. Vectors, samples and verdicts are private and gitignored, under
`output/epistemic-dims/v2-vectors/`.

## Result

- Sentences, windows of 2 and windows of 3 of version 2 have complete vectors. All three pass `check`.
- The clause unit **failed** its read (64 of 100 splits right, floor 80). It was not embedded and should
  be dropped from the unit comparison.
- The word floor should **stay** at three words: 4 of 60 dropped one- and two-word sentences are real
  (6.7 %, limit 20 %).
- The source count is confirmed by a second path: 73,560. The 156 more in version 2 are explained below.

## Floors, fixed before any text was read or embedded

Only the counts of the populations were known (2,141 dropped sentences of one or two words; 8,367
sentences the splitter cuts). This section was committed before the reads.

- **Word floor.** 60 of the 2,141 are drawn by seed 31314, uniformly over both lengths. Real: prose
  that states, asks, answers or directs something as it stands, such as a two-word directive. Debris:
  headings, labels, names, references, table or formula pieces, remains of a wrong cut. The floor should
  be lowered when **more than 20 %** of the 60 are real. Unclear counts as not real. (20 % is the limit
  the version-2 rules used for re-examining a drop rule.)
- **Clause unit.** 100 of the 8,367 are drawn by the same seed. A split is right when every cut falls
  between two clauses, every part has its own predicate (a subject may be shared), and no boundary that
  the splitter's written rules are meant to cut is missed. Relative and complement clauses are not
  boundaries. The clause unit is dropped from the comparison when **fewer than 80 of 100** are right.
  Unclear counts as not right.
- **Reused vectors.** A reused vector is rejected when a fresh embedding of the same text has a cosine
  **below 0.9999** with it. One such row in the sample rejects the reuse for that unit type.

Commit of this section: `78e5c0a41495e224bcb13379af015f8b7b426868`.

## Commands

```sh
python -m experiments.epistemic_reuse embed --units NEW --reuse OLD --out VEC --model-dir M \
    --types sentence window2 window3 --threads 4 --minutes 8   # exit 3: run it again
python -m experiments.epistemic_reuse check --units NEW --reuse OLD --out VEC --model-dir M \
    --types sentence window2 window3 --threads 4
```

`NEW` is `output/epistemic-corpus-v2/units`, `OLD` is `output/epistemic-dims/r312`, `VEC` is
`output/epistemic-dims/v2-vectors`. The run was stopped and resumed by `--minutes` about ten times.

## Vectors

Reused: the exact text is a unit of any type in the old run, in any document. Repeated: the same text
occurs earlier in the same new type, so its vector is copied. Seconds are wall time on 4 threads of a
shared host.

| Type | Units | Reused | Embedded | Repeated | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| sentence | 40,859 | 33,452 | 7,402 | 5 | 746 |
| window of 2 | 33,458 | 24,556 | 8,900 | 2 | 2,029 |
| window of 3 | 28,387 | 19,158 | 9,229 | 0 | 2,836 |
| clause | 50,949 | not run | not run | not run | |

The reused counts are higher than in the frame record (33,445, 24,438 and 18,977) because that one
compared within one document and type.

| Check | sentence | window of 2 | window of 3 |
| --- | ---: | ---: | ---: |
| Rows zero, not finite or not of length 1 (tolerance 0.0001) | 0 | 0 | 0 |
| Reused rows that differ from their source row (all compared) | 0 | 0 | 0 |
| Repeated rows that differ from the first copy (all compared) | 0 | 0 | 0 |
| Reused rows embedded again / lowest cosine | 64 / 1.0 | 64 / 1.0 | 64 / 1.0 |
| Embedded rows embedded again / lowest cosine | 64 / 1.0 | 64 / 1.0 | 64 / 1.0 |

A lowest cosine of exactly 1.0 looked too good, so it was examined outside `check`:

- For sentences and windows of 3, all 64 reused and all 64 embedded sample rows are equal to the fresh
  vectors bit for bit.
- 20 other sentences gave the same bits alone and padded to the longest sentence. Batching and padding
  do not change a vector on this host.
- The comparison can fail. The same 20 texts without their last character gave 0 equal rows and a lowest
  cosine of 0.958. A vector compared with that of the next sample row gave 0.39 to 0.52.

Memory: at most 2,304 vectors are held in `embed` (2,048 copied, 256 embedded). `check` holds two blocks
of 2,048. Of the old units only hashes and row numbers are held. Peak resident size of `check`, model
included: 3.0 GB. The peak of `embed` was not measured.

## Word floor

Population: sentences of the cleaned documents that version 2 drops as short debris. The count of all of
them, 4,861, equals the one in the frame's `stats.json`. "Form" means that the sentence meets the other
conditions of `is_full_sentence`, so a lower word floor alone would keep it.

| Area | One word | of these form | Two words | of these form |
| --- | ---: | ---: | ---: | ---: |
| biology | 50 | 31 | 28 | 7 |
| computing | 122 | 54 | 77 | 30 |
| engineering | 797 | 449 | 563 | 200 |
| essays | 8 | 1 | 9 | 5 |
| physics | 52 | 34 | 32 | 10 |
| social science | 164 | 111 | 95 | 19 |
| top10 | 53 | 22 | 91 | 15 |
| **all** | **1,246** | **702** | **895** | **286** |

Read (**LLM evaluator, Claude, not expert**; one reader, one pass, text only): 60 drawn.

| | Real | Debris | Unclear |
| --- | ---: | ---: | ---: |
| one word | 0 | 27 | 0 |
| two words | 4 | 25 | 4 |
| **all** | **4** | **52** | **4** |
| of these with the form | 2 | 27 | 3 |

**Recommendation: keep the floor of three words.** 6.7 % are real, 13.3 % if every unclear one counts.
A floor of two or one would let in at most 286 or 988 sentences, and of the 32 drawn that have the form 2 are
real. The frame was not changed. One- and two-word list items dropped by the list rule are not counted.

## Clause unit

The splitter returns one clause for 32,492 of the 40,859 sentences (**79.5 %**). It cuts 8,367.

Read (**LLM evaluator, Claude, not expert**; one reader, one pass, text only) of 100 cut sentences:
**64 right, 34 wrong, 2 unclear.** Below the floor of 80, so the clause unit is dropped.

| Main fault of a wrong split | Count |
| --- | ---: |
| noun or preposition phrase cut off as if it were a clause | 13 |
| complement clause cut from its verb | 9 |
| label, list or reference piece | 9 |
| cut inside a connective, or a boundary missed | 3 |

The strictest part of the rule does not decide it: with the 9 complement clauses and the 2 unclear
counted as right the result is 75. The splitter was not changed. Sentences it leaves whole were not read,
so boundaries missed there are not in these figures.

## Source count

Source: the 65 converted documents of the corpus intake. Independent path:
`annotation_sample.section_paragraphs` and the tracked sentence splitter, without `epistemic_frame`.
It gives **73,560**, the same as `document_sentences` and the recorded version-1 count. The two paths
share the paragraph reader and the splitter with the frame, but not its counter.

Version 2 counts 73,716. The stages were counted one after another:

| Cause | Sentences |
| --- | ---: |
| paragraph splitter on the original documents | 73,560 |
| split line by line instead of by paragraph | -12 |
| escapes removed, in lines that are not dropped (the splitter then finds fewer ends) | -864 |
| list markers removed (a marker was a sentence of its own) | -76 |
| broken paragraphs joined | -460 |
| extra cuts at merged sentences | +1,568 |
| cleaned document split again by the frame | 0 |
| **version 2** | **73,716** |

7 of 65 documents have the same count on both sides. The 1,568 is a net figure; `stats.json` records
1,589 cuts because it does not subtract where a cut lowers the count. The stage figures use the line
functions of `epistemic_frame`; only the 73,560 is independent of it.

## What the later freeze must hash

- The four unit files, or the three used, and `units.json`; the version-2 frame; the private bounds and
  boilerplate files; `experiments/epistemic_frame.py`, `epistemic_units.py`, `epistemic_corpus.py` and
  `epistemic_reuse.py`.
- The vector files and their marks:

| File | SHA-256 |
| --- | --- |
| `vectors-sentence.npy` | `58337dd641dcedf9c061a4f76a3a8ed72de4a67d6a76aecb6ddb81962e8d6448` |
| `vectors-window2.npy` | `2da80d13ad5b43c25801802bf0275e557ea7c570ff3ff3c615d3a569b8fafd91` |
| `vectors-window3.npy` | `f13260b31581daca732f36fa41a6b57e2d3aedbce8eb07a2e7fc7d7a1f77a224` |

- The model files. Each mark records their hashes and those of the old vectors and `freeze.json`. The
  pilot's `run` has to compare them; today it does not.

## Residuals

- The pilot's reader (`reused_files`) expects units, vectors and `freeze.json` in one folder and all four
  unit types. Here units and vectors are in two folders and there are no clause vectors. EP-11 must
  handle both.
- The pilot's coherence measure uses clauses as members. Without the clause unit it needs sentences as
  members, or it is not defined.
- The r312 freeze holds no hash of the old vectors. That they are unchanged since the pilot rests on the
  64 sampled reused rows per type, not on a hash.
- The counting and drawing scripts and the verdicts are private one-off files under `v2-vectors/reads/`
  (`reads.py` `a0e99b3d...`, `sources.py` `603f4037...`), because they sit next to the samples.
- The frame's own stats test still compares its count with itself; that file was out of scope.

## What this does not show

- Nothing about any dimension, direction or marker, or whether version 2 gives better scores.
- The two reads are one model's judgment of small samples. No expert has seen them.
- That the embedded texts are good prose: damage from conversion is embedded as it stands.
- Equal bits were seen on this host and these library versions only.
- `check` embeds 128 rows per type again. A wrong vector in another embedded row would have the right
  length and would not be seen.
