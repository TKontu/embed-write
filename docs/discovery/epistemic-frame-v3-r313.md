# Epistemic sentence frame: rules version 3 (R313/A29, EP-22 part 1; R313/A34, EP-29 = part 2)

LLM-built by the executors (Claude). Nobody has checked it. Part 1 counts; part 2 embedded the changed units
and wired version 3 into the freeze of the dimension run. Nothing was scored.

## Result

- The frame of a document now depends on that document and on the input files only. Version 2 took the known
  words of its OCR rule from all documents of the build.
- Version 3 keeps 40,791 sentences (version 2: 40,859): 40,664 in both, 195 only in version 2, 127 only in
  version 3.
- The `ocr` rule is **not narrowed**: the read gave 19 of 100 prose, one below the limit set beforehand. Only
  its word list changed. The lower-case rule and the short-sentence test are narrowed.
- Each of the 73,560 source sentences is accounted for. Counted before any rule, the total no longer depends on
  the rules.
- Part 2 embedded 127 sentences, 147 windows of 2 and 136 windows of 3, and reused the stored version-2 vectors
  for all other units.

## The three audit findings

| Audit 2 finding | Part | State | Before (v2) | After (v3) |
| --- | --- | --- | --- | --- |
| 1 | OCR rule depends on the other documents | repaired | word list made from the build | fixed list file, hash in the build record |
| 1 | OCR rule drops readable prose | still present | 2,627 dropped; 19 of 100 read as prose, 26 unsure | 2,680 dropped, same rule |
| 1 | lower-case rule drops prose | still present, smaller | 1,329 dropped; 20 of 100 read as prose, 19 unsure | 1,148 dropped, 127 more kept |
| 2 | kept sentences under 40 characters that are not prose | still present, smaller | 1,391 kept; 28 of 100 no, 4 unsure (audit: 25 and 1) | 1,196 kept; 19 of 100 no, 4 unsure |
| 2 | clear short sentences without a marker hit | not addressed | markers are not part of this row | |
| 3 | source total depends on the rules | repaired | 73,716 (73,560 under v1) | 73,560, counted before any rule |
| 3 | no count of kept sentences with changed text | repaired | lines only | 2,583 changed in characters, 1,947 in boundaries |
| 3 | splitter, reader and source not in the freeze | repaired in the build record; still present in the freeze of the dimension run | builder and bounds | see "Build record"; the freeze is part 2 |
| 3 | a drop is counted under the first matching rule only | not addressed | same | same |

## Read protocol (committed before any sentence was read and before any rule was written)

Judge: **one LLM evaluator (Claude), not an expert**, one pass, sentence text only.

Question: **is this a prose sentence that carries a claim?**

- **yes**: running text with a subject and a finite verb (or an instruction or question), and the claim
  can be understood from the text alone. A few damaged letters, a leading note number or a missing first
  word do not matter if the claim is still clear.
- **no**: label, heading, lead-in without its content, name, bibliographic entry, table, formula or list
  residue, a tail without its main clause, or text so damaged that the claim cannot be told.
- **unsure**: everything else.

Samples are drawn with `random.Random(seed).sample(group, 100)`; the group is in frame order (document id,
then position).

| Read | Group | Seed | Used for |
| --- | --- | ---: | --- |
| 1 | version-2 `ocr` drops (2,627 recorded) | 2201 | whether and how the rule is narrowed |
| 2 | version-2 `fragment` drops (1,329 recorded) | 2202 | whether and how the rule is narrowed |
| 3 | version-2 kept sentences under 40 characters | 2203 | how the full-sentence test is tightened |
| 4 | sentences version 3 keeps and version 2 dropped | 2204 | report only |
| 5 | version-3 kept sentences under 40 characters | 2205 | report only |

How a read decides:

- **`ocr`, `fragment`**: the rule is narrowed only if 20 or more of the 100 are yes (the limit version 2
  used for its section rules). A condition that lets sentences through is adopted only if it lets
  through at least 10 sentences of the sample and at least 80 % of those are yes (unsure counts as not
  yes). If several conditions pass, the one with the most yes is taken. Otherwise the rule stays.
- **Full-sentence test under 40 characters**: the audit read already found 26 of 100 not prose. A
  tightened test is adopted only if it removes at least 5 sentences of read 3 and at least 80 % of those
  are no (unsure counts as not no).
- The fixed word list does not depend on a read.
- Reads 4 and 5 are made once, after the rules are committed. Sentences of reads 1 to 3 are left out of
  their groups; if fewer than 100 then remain, the whole group is read and the repeats are counted.
  Nothing is tuned after them.

## What the reads gave

Judge of all five: **one LLM evaluator (Claude), not an expert**, one pass.

| Read | Population | Read | Yes | No | Unsure |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1: version-2 `ocr` drops, seed 2201 | 2,627 | 100 | 19 | 55 | 26 |
| 2: version-2 `fragment` drops, seed 2202 | 1,329 | 100 | 20 | 61 | 19 |
| 3: version-2 kept under 40 characters, seed 2203 | 1,391 | 100 | 68 | 28 | 4 |
| 4: kept by version 3, dropped by version 2, seed 2204 | 127 (118 not read before) | 100 | 75 | 7 | 18 |
| 5: version-3 kept under 40 characters, seed 2205 | 1,196 (1,115 not read before) | 100 | 77 | 19 | 4 |

The drops were regenerated from the same inputs. Their counts equal the record (2,627 and 1,329) and the
version-2 rebuild has the recorded `frame_sha256`.

Decisions, by the rules above:

- **`ocr`: stays.** 19 is below 20. No form condition would have passed either: of four tried (few unknown
  words, full sentence), the best let through 11 sentences with 7 yes. One verdict decides this, so a larger
  read could come out differently.
- **`fragment`: narrowed, exactly at the limits.** 20 yes. The condition lets through 10 sentences of read 2, 8
  yes and 2 unsure. It was chosen from about 35 variants on the same 100 sentences, so read 4 is the figure
  to use: 75 yes, 7 no, 18 unsure.
- **Short sentences: tightened.** The two new rules remove 19 sentences of read 3, 18 no and 1 unsure.

## Rules that differ from version 2

| Rule | Version 3 |
| --- | --- |
| `ocr` | same test (over 15 % unknown words); known are the words of the list file and the words the document itself uses three times or more |
| `fragment` | a lower-case start is kept if one to six words, none of them a subordinator, "and", "to", "by" or "for", stand before the first auxiliary, and the sentence has closing punctuation; it must still pass all later rules |
| `short_lead_in` (new) | under 40 characters and ends in a colon |
| `short_label` (new) | under 40 characters, "of" or "on" after one to three words, no finite-verb cue and no subject pronoun |

The cleaning of lines is that of version 2; a test compares the two.

Known cost (reworded for EP-28): the rule does not find labels, it finds short sentences whose verb it does not
know. Any sentence under 40 characters with "of" or "on" after one to three words is dropped when none of its
words matches the finite-verb cues of `epistemic_units` and `epistemic_frame` and it has no subject pronoun.
So a short full sentence whose verb is not in the cue list is dropped as a label as well, not only an
instruction of the form "Think of ...". The rule dropped 54 sentences in the corpus; how many of them were prose
was not read. Verbless labels without "of" or "on" stay.

### The word list

- 16,655 words with three or more occurrences in the 65 unchanged documents. This is the list version 2 computed
  for itself, so it changes no `ocr` decision on these documents. It is private
  (`output/epistemic-corpus-v3/words.txt`). `build` refuses to run without it, and `words` does not overwrite it.
- Misreadings that occur three times or more are in the list and count as known, as before.
- **A document added later**: its own new terms are unknown, so more of its prose is dropped than if the list
  had been made with it. For this reason a word that the document itself uses three times or more is known. On
  the 65 documents that changes nothing, because such a word is in the list already.
- Does it help? Each of the 65 documents was treated once as the added one, with a list made from the other 64
  (`heldout`). Sum of the `ocr` drops over the 65:

| Known words | `ocr` drops |
| --- | ---: |
| list made with the document | 2,680 |
| list of the others only | 5,898 |
| list of the others and the document's own repeated words | 2,994 |

This is a count of drops, not of prose: nobody read these sentences. A misreading that a new document repeats
three times also becomes known.

## From source to kept

Source sentences are the sentences the project's splitter finds in the unchanged Markdown. Each step is
measured on its own and the build stops if a document does not add up.

| Step | Cuts (+) | Joins (-) |
| --- | ---: | ---: |
| **source sentences** | **73,560** | |
| paragraphs taken line by line | 17 | 29 |
| escapes removed | 8 | 872 |
| broken paragraphs joined | 0 | 460 |
| list markers removed | 1 | 77 |
| merged sentences cut | 1,589 | 21 |
| cleaned file read again | 0 | 0 |
| **sentences to decide** | **73,716** | |

| Cause | v2 | v3 |
| --- | ---: | ---: |
| ocr | 2,627 | 2,680 |
| fragment | 1,329 | 1,148 |
| duplicate | 272 | 252 |
| short_lead_in | - | 162 |
| short_label | - | 54 |
| after_body | 7,293 | 7,293 |
| short_debris | 4,861 | 4,861 |
| before_body | 2,915 | 2,915 |
| table | 2,817 | 2,817 |
| reference_section | 2,239 | 2,239 |
| equation | 2,203 | 2,203 |
| caption | 1,609 | 1,609 |
| skip_section | 871 | 871 |
| nonalpha | 689 | 689 |
| footnote | 640 | 640 |
| reference | 631 | 631 |
| list_fragment | 522 | 522 |
| url | 499 | 499 |
| appendix_section | 335 | 335 |
| image | 238 | 238 |
| contents_section | 194 | 194 |
| list 31, caps 17, contents 14, noword 6, boilerplate 5 | 73 | 73 |
| **kept** | **40,859** | **40,791** |
| **sum** | **73,716** | **73,716** |

- Of the 181 sentences that leave `fragment`, 127 are kept, 53 are dropped as `ocr` and 1 as a duplicate. The
  new short rules take 195 kept sentences and 21 that were duplicates.
- Kept sentences with changed text: 2,583 in characters only (escapes or a list marker removed) and 1,947 in
  boundaries (joined or cut). White space is not counted as a change.

| Kept share per document, of the 73,560 source sentences | Minimum | Median | Maximum |
| --- | ---: | ---: | ---: |
| v2 | 26.2 % | 67.9 % | 98.0 % |
| v3 | 25.0 % | 67.7 % | 98.0 % |

The version-2 record gives 30.1, 68.2 and 98.0 %, because it divides by its own totals.

## Units, and what part 2 must embed

| Unit type | v2 | v3 | Without an equal text of that type in v2 |
| --- | ---: | ---: | ---: |
| sentence | 40,859 | 40,791 | 127 |
| window of 2 | 33,458 | 33,307 | 147 |
| window of 3 | 28,387 | 28,171 | 136 |

All 410 texts are distinct within their type. Equal text is looked for in all documents.

## Build record

`stats.json` keeps `rules`, `code_sha256` (the builder, now `epistemic_frame_v3.py`), `frame_sha256` and `kept`.
New are `files_sha256` (the new module, `epistemic_frame.py`, the splitter `service/segment.py`, the reader
`experiments/annotation_sample.py`, and `epistemic_units.py`, `service/genre.py`, `service/sentence_keys.py`),
`inputs_sha256` (word list, bounds, boilerplate), `sources_sha256` (one hash over the ids and contents of the
source documents) and `versions` (Python, PySBD).

Frame SHA-256: `cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab`.

## Commands

```sh
python -m experiments.epistemic_frame_v3 words --converted DIR --out OUT/words.txt
python -m experiments.epistemic_frame_v3 build --converted DIR --out OUT --words OUT/words.txt \
    --bounds BOUNDS.json --boilerplate BOILERPLATE.json
python -m experiments.epistemic_corpus units --frame OUT/frame.jsonl --converted OUT/converted --out OUT/units \
    --clause-share 0
python -m experiments.epistemic_frame_v3 compare --old V2 --new OUT
python -m experiments.epistemic_frame_v3 heldout --converted DIR --cleaned OUT/converted
python -m experiments.epistemic_frame_v3 sample --group ocr|fragment|short-old|new|short-new --seed N \
    --old V2 --new OUT --words OUT/words.txt --boilerplate BOILERPLATE.json --out FILE [--exclude FILE ...]
```

The build reads one document at a time: 52 MB peak resident, 5 min 41 s on one thread. The module's other commands peak
at 54 MB or less; the units command was not measured.

## Part 2: vectors and the freeze (R313/A34, EP-29)

Vectors: `python -m experiments.epistemic_vectors_v3 embed|check --units V3/units --old-units V2/units
--old-vectors V2VEC --out VEC --model-dir M --threads 3`. A unit whose exact text is a version-2 sentence or
window gets the stored version-2 vector, copied byte for byte; the others are embedded with the local BGE-M3
model. Clause units are not embedded.

| Unit type | Units | Reused | Embedded | Vectors SHA-256 |
| --- | ---: | ---: | ---: | --- |
| sentence | 40,791 | 40,664 | 127 | `5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d` |
| window of 2 | 33,307 | 33,160 | 147 | `a92c8f3006856a6408c0f151ef961b5323ae5e239abd515844a4375ace43a176` |
| window of 3 | 28,171 | 28,035 | 136 | `b592324b07efb47c4ae20ed95ddbdd5e575a9ab95805d06cafbab1358828b387` |

No text was embedded twice (0 repeated). The embedded counts are those of the table above. The reused
version-2 vector files have the hashes in their own marks (sentence `58337dd6…`, window of 2 `2da80d13…`, window
of 3 `f13260b3…`), and the vector marks name the units, the model files and these hashes. The check: every row
of unit length, every reused row equal to its version-2 row (0 differing in each type), 64 reused and 64
embedded rows per type embedded again, lowest cosine 1.0. Batches of 32 texts; at most 2,048 copied and 256
embedded vectors held; old vectors memory-mapped; 2 min 18 s on 3 threads, 2.6 GB peak resident (mostly the
model).

Freeze of `experiments/epistemic_dims.py`: the frame version comes from `rules` in the frame's `stats.json`
(`v2` or `v3`; anything else is refused). For version 3 the freeze records `frame_version`, `frame_code` (the
splitter `service/segment.py` and the Markdown reader `experiments/annotation_sample.py`) and
`word_list_sha256` (`words.txt` beside the frame), compares the builder with `epistemic_frame_v3.py`, and refuses
when the splitter, reader or word list differ from the hashes in the build's `stats.json`. A check refuses a
freeze of another frame version, and any field that only the freeze or only the inputs have. A freeze without
these fields is of version 2, and on a version-2 frame none of them is computed; the version-2 freezes ep17 and
ep21 are read as version 2. The units definition text of the run still says version 2; the gate run on version
3 is to reword it, which changes the frozen `definitions`.

## Deviations

- Read 3 is an addition to the assignment. The audit's read gave a share, but a rule needs sentences to look at.
- Long sentences were read up to a length only: the first 400 characters in read 1, 330 in reads 2 and 3, 350 in
  read 4.
- Reads 1 to 3 were drawn with a private script before the module existed. The `sample` command draws the
  same sentences in the same order.
- The units command cannot leave clauses out. With share 0 it still writes its minimum of three blocks per
  document: 2,373 clause units, which are not to be embedded.

## Residuals

- EP-22 part 2 is done (above). A version-2 freeze still records no splitter, reader or word list.
- The `ocr` rule still drops readable prose. A larger read would have to decide it.
- The lower-case rule still drops prose whose first auxiliary comes late or that has none.

## What this does not show

- The reads are one model's judgment of seeded samples of 100. No expert has seen them, and the limits of
  the decisions are close to the figures found.
- Reads 3 and 5 are different samples of different groups. The fall from 28 to 19 no is within what two samples
  of 100 can differ by chance; that the removed sentences were mostly not prose rests on read 3 alone, which the
  rules were made from.
- Nothing is said about the dimensions: nothing was scored, and no dimension run is frozen on version 3.
