# MV-139 · A 10-minute page: which of these sentences state a limitation?

Lane R313/A646 (2026-12-20; Claude Code, Claude Opus 5.5), row MV-139 of `docs/todo-09-corpus.md`, decisions D-167, D-079,
D-080, D-165, D-162, D-034, D-023, D-069, D-081. Base `f7f806ab`. Code: `service/review_limitation.py` (caller: its command
line and the page server). Tests: `tests/test_review_limitation.py`.

The text is public. The stored answers are those of two local language models (MV-136); no person has judged a sentence yet.
This file holds rules, counts, hashes and the page's own wording. No sentence, heading, title or document id of the sample is
quoted. The page is private and linked nowhere.

**Order.** Sections 1 to 4 were committed and pushed with the code and the tests before any sentence of the pool was read and
before any count of it was printed. Until then this lane had looked at the fields of the stored files, the hashes and the
number of rows. Sections 5 and later come after the freeze.

## 1. Which sentences qualify

From MV-136's `3,360` public sentences and the first reading of the mark by each of its two readers. By code only:

- **Whole:** MV-124's rule for an example (`may_be_example` of `service/scheme_inputs.py`, Amendments 2 and 3): it starts with
  an uppercase letter or an opening quotation mark, ends in `.`, `?` or `!`, is not cut at an abbreviation and does not follow a
  sentence that is. **My reading:** the packet names the start and the sentence before; the end of the sentence belongs to the
  same function and is kept with it.
- **Length:** `8` to `45` words, in a paragraph of at most `180` words, both counted as the page shows them, and the sentence
  stands in its paragraph letter for letter.
- **Document:** title, an http or https address and a licence in MV-136's manifest.
- **Groups:** the readers differ (one yes, one no), both yes, both no. A sentence without a yes or no from one of them is in no
  group.

## 2. The draw

- **`30` sentences:** `18` on which the readers differ, `6` both yes, `6` both no. If the page would take more than 10 minutes:
  `25` (`15`, `5`, `5`), the only smaller number from 24 up with the same proportions. The seeds stay the same.
- **At most** `2` from one document and `1` from one paragraph. Both arXiv papers and books appear.
- **Criticism of other people's work,** at least `6`, also if only 25 are drawn. They are drawn first, from the three groups in
  turn (differ, both yes, both no), so that they do not all come from the largest group; the turn is my choice. Then each group is
  filled. If fewer can be had, all that fit are taken and the number is said here.
- **The rule for such a case** is `is_criticism`: the sentence holds a pointer to somebody else's work (a citation in brackets
  or with a year, "et al.", a title with a name, a name with a verb of saying or with "'s theory" and the like, or a word for
  earlier or other work such as "previous studies", "existing methods", "most writers", "the literature") **and** a word for
  a fault (lack, fail, ignore, neglect, limited, incomplete, mistaken, biased, cannot, do not, and so on). Both lists stand in
  the code. It is a rule on words: it finds cases and proves none. It is not loosened after the count.
- **Seeds:** `139001` with the number of the attempt for the draw, `139002` for the order. A draw that misses a number, or one of
  the two kinds of text, is drawn again with the next number (at most `200`).
- **Order on the page:** by document; the documents in an order drawn from their ids alone; inside a document as the text runs.

## 3. The page

- The shared template, pinned by sha256 `12e7cfe807387e91fe999e41ecd9fb817f9f59e0f6b3ffdfe7725035291fad8e` and copied to the
  private folder; the page is built from the copy.
- Heading, paragraph, the sentence highlighted, the question in the right margin, title, address and licence in the left margin.
  Where a paragraph shows a trace of something the conversion lost, the note on the left says that the text is rough.
- **Question:** "Does this sentence state a limitation?" Yes, No, Not sure, an optional note. Nothing is preselected. **At the
  end, once:** "Does criticism of other people's work count as a limitation?" with the same answers. No definition is given,
  and the first lines say why: the answer is to be the operator's own.
- **Nothing gives the choice away.** The function that makes the page gets a sentence's record without the readers' answers, the
  group, the criticism flag and the document id. `give_aways` then searches the finished page for unknown fields, telling ids, a
  question unlike the others and telling words in everything that is not a document's own text; `build` refuses if it finds one.
  The key stays outside the folder that the page server reads.
- **Time:** 200 words a minute for the highlighted sentences and the questions, 8 seconds an answer. The lines at the top and the
  end are counted too, which the packet does not ask for; this makes the estimate a little longer. `build` refuses above 10
  minutes.

## 4. What will be reported, fixed before any answer

`report` prints counts only and refuses without the freeze, for another build, and once the code has changed:

- For each reader: of the sentences shown that the operator answered with yes or no, on how many its answer is the same, with the
  four counts (both yes, only the operator yes, only the reader yes, both no). The same for each of the three groups.
- "Not sure" and unanswered, counted apart, in all and for each group.
- The criticism cases by answer, beside the answer to the general question.
- The number of notes; the notes themselves stay private.
- With the words "one person, a chosen sample". No kappa, no rate for all text and no figure for the scheme.
