# Epistemic sentence frame: tracked builder and rules version 2 (R313/A6, EP-10): counts only

LLM-built by the executor (Claude). Nobody has checked it. No labels were read, nothing was embedded
or scored. This file holds counts only. The frames, cleaned documents, units, samples and verdicts are
private and gitignored, under `output/epistemic-corpus-v2/`.

## Result

- The frame builder is now tracked: `experiments/epistemic_frame.py`. It produces the frame that
  `python -m experiments.epistemic_corpus units --frame` reads.
- The version-1 rebuild is **not** byte-identical. 24 of 73,560 source sentences are decided
  differently: 2 stored sentences are missing and 22 are extra.
- Version 2 keeps 40,859 sentences (version 1: 37,420). Escape residue falls from 4.2 % to 0.04 % of
  the kept sentences. Dollar-sign math and missing end punctuation do not improve (see below).
- 33,445 of the pilot's 37,420 sentence texts are unchanged. 7,414 version-2 sentences need a new vector.

## Commands

```sh
python -m experiments.epistemic_frame build --converted DIR --out OUT --rules v1|v2 \
    --bounds BOUNDS.json --boilerplate BOILERPLATE.json
python -m experiments.epistemic_corpus units --frame OUT/frame.jsonl --converted OUT/converted --out OUT/units
python -m experiments.epistemic_frame compare --old DIR --new OUT --old-units DIR --new-units OUT/units
```

- `--bounds` (hand-set body bounds of seven documents) and `--boilerplate` (the intake report) hold
  document ids, headings and passages, so they are private files and not code. Both were used here.
  Without them the result differs.
- Version 2 writes cleaned Markdown to `OUT/converted`. **The units step must be given that folder**,
  not the original one, because it looks the sentence ids up there.
- Id rule, both versions: document id, hash of the sentence text, and `#n` for the n-th repeat.
  Unchanged text keeps its id and changed text gets a new one. Of the 33,445 unchanged sentences, 9 have
  a different `#n`, so join on document and text, not on the id alone.
- Memory: documents are read one at a time. Peak 42 MB resident for either build.

## Version 1: reproduction

**The sentence rules are a reconstruction, not a copy.** The private script took them from a second
script that exists only under `output/proposal-c3/`. The packet asks for that script to be found and
also forbids reading that folder. The prohibition was followed and the script was not opened. The
section and body-bound rules were copied from the first script, which was allowed. The sentence rules
were inferred from the stored frame (which sentences survived) and the recorded drop counts per
document. They were fitted to that frame, so the agreement below is not an independent check.

| Rule (first match wins) | Recorded | Rebuilt |
| --- | ---: | ---: |
| after body: past the end heading (first reference, bibliography, appendix or index heading after 30 %; hand-set in seven documents) | 11,980 | 11,980 |
| short: under 40 characters | 10,336 | 10,336 |
| before body: before the hand-set start heading | 2,915 | 2,915 |
| OCR: over 15 % of the words (2+ letters, not all capitals) occur under 3 times in the corpus | 2,276 | 2,280 |
| skipped section: heading matches an unanchored list | 1,623 | 1,623 |
| fragment: starts with a lower-case letter | 1,573 | 1,574 |
| table: holds a pipe character | 1,521 | 1,521 |
| non-alphabetic: under 60 % letters | 1,120 | 1,078 |
| caption: caption or note word first, or a verbless lettered label of at most 120 characters | 681 | 677 |
| footnote: number, then a capital, quotation mark or bracket, with a verb cue | 665 | 725 |
| reference: the same without a verb cue | 649 | 618 |
| URL | 495 | 495 |
| duplicate within the document | 230 | 230 |
| list: upper-case code, spaced dash | 28 | 27 |
| all capitals | 16 | 16 |
| contents leader: four dots in a row | 14 | 14 |
| no word (rebuilt as mail header lines) | 7 | 6 |
| transcript residue | 6 | not recovered |
| intake boilerplate | 5 | 5 |
| **kept** | **37,420** | **37,440** |
| **source sentences** | **73,560** | **73,560** |

- Recorded frame SHA-256 `264c25af1293612eba050a7d3c1827ca3fd9bc7da9e695b0418afe7ed310c23c`. Rebuilt
  `576d10432666e329980b4ce3c940ea970dbd60d4093695667bb9d707416ecf93`. Not equal.
- 57 of 65 documents have the same number of kept sentences.
- Differing lines: 2 only in the stored frame, 22 only in the rebuilt one, and 16,608 in both with a
  different `pos` only (the position is a share of the document's kept sentences, so one extra
  sentence moves it for the whole document). No other field differs.
- Cause of the 24: lettered labels 9 (the 2 missing and 7 extra: the original verb list is unknown),
  numbered notes of another form 6, caption text without a caption word 6, cut transcript lines 3.
- Reason counts for footnote, reference and non-alphabetic differ more than the kept set does,
  because the order and the verb list behind them are guesses. They do not change what is kept.

## Seeded read of what version 1 drops

Judge: **Claude evaluator, not expert**, one reader, one pass, text only. Question: is this a prose
sentence that carries a claim? Seed 31306. OCR and fragment were drawn from the rebuilt reasons.

| Reason | Read | Yes | No | Unsure |
| --- | ---: | ---: | ---: | ---: |
| short | 100 | 5 | 92 | 3 |
| after body | 30 | 10 | 17 | 3 |
| before body | 30 | 2 | 28 | 0 |
| OCR | 30 | 6 | 13 | 11 |
| skipped section | 30 | 9 | 19 | 2 |
| fragment | 30 | 4 | 19 | 7 |

- Most short drops are debris. 5 % of 10,336 is still about 500 sentences, with a wide margin at this
  sample size.
- After body (33 %) and skipped section (30 %) are above the 20 % limit, so their bounds were
  re-examined. Before body (7 %) was left.
- After body by kind of bound: hand-set 6 of 21 yes, generic 4 of 9. Skipped section: in documents with
  hand-set bounds 1 of 13, in the others 8 of 17.

## Version 2 rules

Version 2 cleans the lines of a document before sentence splitting, then applies sentence rules.
Dropped lines are counted in sentences (the same splitter), so kept and dropped add up to the source
count. That count is 73,716, not 73,560, because joins and cuts change the number of sentences.

| Rule | Basis | Count |
| --- | --- | ---: |
| (a) Backslash escapes removed, the character stays; one level only inside `$...$` | audit: 4.4 % residue | 2,818 lines changed |
| (b) Table row: starts with a pipe or holds three or more | audit | 2,817 dropped |
| (b) Equation line: display block, LaTeX environment, or one formula alone | audit | 2,203 dropped |
| (b) Caption, note or source line, dropped whole; a sentence whose subject is a figure or table stays | audit | 1,609 dropped |
| (b) Image placeholder | audit | 238 dropped |
| (b) List marker removed, the item stays if it is a full sentence or has several sentences | audit | 1,500 markers removed |
| (b) Other list items (lower-case start, no end punctuation, names) | audit | 522 dropped |
| (c) Short debris: under 40 characters and not a full sentence | read: 5 % prose | 4,861 dropped |
| (d) Reference list: ends only its own section, the body goes on at the next heading | read: 33 % | 2,239 dropped |
| (d) Appendix or index heading: the same | read: 33 % | 335 dropped |
| (d) Skipped section: headings anchored at the start | read: 30 % | 871 dropped |
| (d) Contents section: only full sentences of 8 or more words stay | read: 30 % | 194 dropped |
| (e) Paragraph broken in mid-sentence joined to its lower-case continuation, also across a dropped line, never across a heading | mechanical cause | 454 joins |
| (e) Extra sentence cut after a citation number, at a period with no space after it, and at a sentence end inside quotation marks or brackets | mechanical cause | 1,589 cuts |
| after body, hand-set bounds only | unchanged | 7,293 dropped |
| before body | unchanged | 2,915 dropped |
| OCR | unchanged | 2,627 dropped |
| fragment | unchanged | 1,329 dropped |
| non-alphabetic | unchanged | 689 dropped |
| footnote | unchanged | 640 dropped |
| reference | unchanged | 631 dropped |
| URL | unchanged | 499 dropped |
| duplicate | unchanged | 272 dropped |
| list 31, all capitals 17, contents leader 14, no word 6, boilerplate 5 | unchanged | 73 dropped |
| **kept** | | **40,859** |
| **source sentences** | | **73,716** |

- "Full sentence" is a rule of form: three or more words, upper-case start, closing punctuation
  (colon and semicolon count), and a lower-case share of 60 % or more after the first word. It has no
  verb list, so short directives pass. So do verbless noun phrases with a full stop.
- Causes found for (d): the old heading pattern was not anchored, so it also skipped sections whose
  heading only ended in or mentioned one of the words. And the first reference list ended the body for
  good, although some documents go on after it.
- The hand-set bounds of the seven documents were not changed. Their after-body drops (29 % prose in
  the sample, 6 of 21) are appendices and statements that were left out on purpose.

Check read of version 2 (**Claude evaluator, not expert**, seed 2, sentences not in version 1; made
while the rules were being written, so it is not a held-out test):

| New in version 2 | Population | Read | Prose sentence | Not | Unsure |
| --- | ---: | ---: | ---: | ---: | ---: |
| under 40 characters | 1,379 | 50 | 33 | 15 | 2 |
| 40 characters or more | 3,795 | 50 | 46 | 1 | 3 |

## Version 1 against version 2

The version-1 side is the stored frame the pilot used, not the rebuild.

| Measure | v1 | v2 |
| --- | ---: | ---: |
| Sentences kept | 37,420 | 40,859 |
| Kept share per document, minimum | 10.8 % | 30.1 % |
| Kept share per document, median | 60.5 % | 68.2 % |
| Kept share per document, maximum | 94.0 % | 98.0 % |
| Documents under 25 % kept | 5 | 0 |
| Backslash before punctuation | 1,567 (4.2 %) | 17 (0.04 %) |
| Any dollar sign | 815 (2.2 %) | 1,081 (2.6 %) |
| A `$...$` pair | 611 (1.6 %) | 879 (2.2 %) |
| No closing `.`, `?` or `!` | 3,642 (9.7 %) | 3,800 (9.3 %) |

| Sentences | Count |
| --- | ---: |
| in both, same text | 33,445 |
| in both, changed text (same letters and digits after removing escapes and a list marker) | 2,237 |
| only in v1 | 1,738 |
| only in v2 | 5,177 |

- Inline math rose. Formula-heavy sections came back into the body, and removing escapes lifts some
  sentences over the 60 % letter rule. Only formulas alone on a line are dropped.
- "Only in v1" is not all loss. A sentence that was joined or cut counts as one only in v1 and one or
  more only in v2. Of the v1 sentences with no equal in v2, the largest groups were: cut into shorter
  sentences 515, caption lines 441, inside a longer sentence 289, list items 219, table rows 89.
  Some of the caption group are prose in the same paragraph as a caption.

## Units for version 2, and what the next run must embed

All clauses were built, because the units command does that by default at no extra cost. The pilot
took 40 % of the blocks. "Unchanged" means that the pilot has a unit of that type with the same text in
the same document, so its vector can be reused.

| Unit type | v1 (pilot) | v2 | Unchanged | To embed | Sentences covered |
| --- | ---: | ---: | ---: | ---: | ---: |
| clause, all | not built | 50,949 | 17,563 | 33,386 | 40,859 |
| clause, 40 % sample as in the pilot | 19,192 | 20,781 | 10,019 | 10,762 | 16,624 |
| sentence | 37,420 | 40,859 | 33,445 | 7,414 | 40,859 |
| window of 2 | 28,370 | 33,458 | 24,438 | 9,020 | 38,529 |
| window of 3 | 22,709 | 28,387 | 18,977 | 9,410 | 36,299 |

- Sentences covered by all four unit types (audit finding 4): 36,299 with all clauses, 14,849 with the
  40 % sample. In the pilot: 12,771.
- The stored vector code reuses vectors per whole file, not per unit. Without a join on document and
  text, the next run embeds every unit.
- Windows gain partly because dropped captions, tables and formulas no longer stand between two
  sentences. Two sentences around such a line now count as neighbours.

## Residuals

- EP-11: add the hash of `experiments/epistemic_frame.py` (and of the private bounds file) to the
  pilot's freeze. Not done here, that file belongs to another lane. `stats.json` records the code hash.
- The exact version-1 sentence rules stay in a script this lane was not allowed to read. Someone who may
  read it can replace the reconstruction and close the gap of 24.
- Sentences cut after an abbreviation (such as the ones for "equation" or "number") are still cut: the
  tracked splitter does it and the units step splits again, so a join here would not hold.
- Numbered paragraphs keep their number, lettered labels inside a paragraph keep their letter, and
  list items that start in lower case are dropped even when they hold a verb.
- The footnote and OCR rules are unchanged. The OCR rule drops readable sentences with rare words (6 of
  30 in the read).
- 17 sentences still hold a backslash before punctuation, all in sentences with formulas.

## What this does not show

- The reads are one model's judgment of small seeded samples. No expert has seen them.
- Damage from conversion inside kept sentences is reduced, not removed. Scanned documents still hold
  garbled words.
- The converted documents themselves were not converted again.
- It does not show that version 2 gives better scores: nothing was embedded or scored.
- The agreement of the version-1 rebuild does not prove that the rules are the original ones.
