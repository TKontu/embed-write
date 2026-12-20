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

**Amendment 1 (the planner's, 2026-12-20), before any answer.** The first page was audited (D-023) and is superseded; nobody is
asked to answer it. The executor, the reviewer and the planner had read it for damage to the text: 5 of its 30 highlighted
sentences had lost a formula, symbol or number. Hence a new rule, **clean section** (section 1), and with it a new draw. The
decision was made for the damage alone, without a look at which sentences would leave or come. The reviewer had tried the rule
in a scratch folder and knew its counts and the highlights of that draw; so this draw is not blind as the first one was. No
sentence is chosen, dropped or exchanged by hand, and whatever the rule draws, stands. The mark for rough text, the words on the
time and one name in the report change too (sections 3 and 4). Seeds, sizes, limits and the question stay. This
paragraph and the changes in sections 1 to 4 were committed and pushed with the code before the new freeze, which is made once, in a
new folder and under the page id `limitation-public-r313-b`.

## 1. Which sentences qualify

From MV-136's `3,360` public sentences and the first reading of the mark by each of its two readers. By code only:

- **Whole:** MV-124's rule for an example (`may_be_example` of `service/scheme_inputs.py`, Amendments 2 and 3): it starts with
  an uppercase letter or an opening quotation mark, ends in `.`, `?` or `!`, is not cut at an abbreviation and does not follow a
  sentence that is. **My reading:** the packet names the start and the sentence before; the end of the sentence belongs to the
  same function and is kept with it.
- **Length:** `8` to `45` words, in a paragraph of at most `180` words, both counted as the page shows them, and the sentence
  stands in its paragraph letter for letter.
- **Clean section (Amendment 1):** no sentence of the section, whether read by the two readers or not, shows a gap that the
  conversion left, such as a space before a comma or an empty bracket. This is the project's own rule for a public page
  (`clean_section` of `service/scheme_inputs.py`, MV-124, Amendment 2).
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
  Where a paragraph or its heading (Amendment 1) shows a trace of something the conversion lost, the note on the left says that
  the text is rough.
- **Question:** "Does this sentence state a limitation?" Yes, No, Not sure, an optional note. Nothing is preselected. **At the
  end, once:** "Does criticism of other people's work count as a limitation?" with the same answers. No definition is given,
  and the first lines say why: the answer is to be the operator's own.
- **Nothing gives the choice away.** The function that makes the page gets a sentence's record without the readers' answers, the
  group, the criticism flag and the document id. `give_aways` then searches the finished page for unknown fields, telling ids, a
  question unlike the others and telling words in everything that is not a document's own text; `build` refuses if it finds one.
  The key stays outside the folder that the page server reads.
- **Time:** 200 words a minute for the highlighted sentences and the questions, 8 seconds an answer. The lines at the top and the
  end are counted too, which the packet does not ask for; this makes the estimate a little longer. `build` refuses above 10
  minutes. The page says that the time is the one for the highlighted sentences (Amendment 1).

## 4. What will be reported, fixed before any answer

`report` prints counts only and refuses without the freeze, for another build, and once the code has changed:

- For each reader: of the sentences shown that the operator answered with yes or no, on how many its answer is the same, with the
  four counts (both yes, only the operator yes, only the reader yes, both no). The same for each of the three groups.
- "Not sure" and unanswered, counted apart, in all and for each group.
- The sentences that the word rule for criticism finds, by answer, beside the answer to the general question. The name of this
  count says so (`found_by_the_word_rule_for_criticism`, Amendment 1), because the rule proves no case.
- The number of notes; the notes themselves stay private.
- With the words "one person, a chosen sample". No kappa, no rate for all text and no figure for the scheme.

## 5. What the rule gave

Frozen once from the code of commit `22bcf429` (Amendment 1), then not changed. Sentences that qualify, and those drawn:

| | Qualify | Drawn | found by the word rule for criticism: qualify | drawn |
| --- | --- | --- | --- | --- |
| Readers differ | 62 | 18 | 3 | 2 |
| Both yes | 27 | 6 | 2 | 2 |
| Both no | 654 | 6 | 9 | 2 |
| **All** | **743** | **30** | **14** | **6** |

- The pool is all `3,360` sentences in `40` documents; those that qualify come from `35`. The `30` come from `20` documents: `22`
  sentences from arXiv papers, `8` from books. `2` of the `30` are marked as rough. The executor had read the reviewer's counts of
  this draw before the freeze; they are the same.
- **Criticism cases:** the word rule finds the `6` asked for. It finds cases and proves none: in the first draw a reviewer (an LLM)
  read 2 of the 6 as no criticism and 2 as doubtful, and at least 9 other sentences as criticism in other words. `14` sentences in
  the pool meet the rule; it was not changed.
- **The numbers of the packet hold:** the groups have more than `18`, `6` and `6` qualifying sentences.
- **Time: 9.42 minutes** with `30` sentences, so `25` was not needed. `778` words of highlighted sentences, `190` of questions and
  `89` of first and last lines at 200 a minute are `317.1` seconds; `31` answers at `8` seconds are `248`.

| File (private, `output/moves/mv139b-r313/`) | sha256 |
| --- | --- |
| `freeze.json` | `09fcbb2e5cf6e2a21e832d27229a5ffe0744962740f99d3acf5687d144b3482a` |
| `doc-review-template.html` (the copy) | `12e7cfe807387e91fe999e41ecd9fb817f9f59e0f6b3ffdfe7725035291fad8e` |
| `preview-root/pages/limitation-public-r313-b.html` | `8cd35ee7fc846a5c00a1b7b854bd3075bbd93782fcc484ed4690e1727c05a480` |
| the page's own number (`page_sha256`) | `e58c307aa3570b5b703815139f37cc6c361dcdd6092a054f555e230f5a7aa754` |

Inputs, refused if changed (under `output/`):

| File | sha256 |
| --- | --- |
| `moves/mv136-r313/sample.jsonl` | `262af980936ab88caa83104ad8b722d81ef80ad9cc73853424183e00d3fd0189` |
| `moves/mv136-r313/run/mark-gemma.jsonl` | `279138039c1f7f7ba7693863640f29878c5f3cbb946c7785c414ea0b38fb3650` |
| `moves/mv136-r313/run/mark-qwen.jsonl` | `ab90bd1c086bbf9590a47bcf923c880fdbae07aba95a896c77082b76cf6475ad` |
| `public-mv136/manifest.json` | `52706a8312df90e44a79f9c181f1f42730705fca82743df842a121ab58c47883` |

Two freezes in two folders and two builds in two roots gave the same bytes, the keys too (leases `00e484dc95`, `054e31e217`;
`b5e39bb752`, `33bfae3582`); `verify-freeze` made the freeze again (`c09cac65c8`).

**The first draw, superseded.** Its page was never shown for answers. It was replaced because the conversion had damaged 5 of its 30
highlighted sentences, so that "Not sure" could have meant "I cannot read it" (Amendment 1). Its private folder
`output/moves/mv139-r313/` stays as it was.

| | First draw | This draw |
| --- | --- | --- |
| Code | `a9335f8c` | `22bcf429` |
| Qualify (differ / both yes / both no) | 1,870 (103 / 51 / 1,716) | 743 (62 / 27 / 654) |
| Found by the word rule in the pool | 25 | 14 |
| Drawn (differ / both yes / both no) | 30 (18 / 6 / 6) | 30 (18 / 6 / 6) |
| arXiv / books | 25 / 5 | 22 / 8 |
| Marked as rough | 6 | 2 |
| Highlighted sentences that lost a formula, symbol or number (an LLM's reading) | 5 | 0 |
| Minutes | 8.94 | 9.42 |
| `freeze.json` | `777c2a5e…` | `09fcbb2e…` |
| Page | `d28a6eac…` | `8cd35ee7…` |

`4` sentences stand in both draws.

## 6. The look in a real browser

Headless Chromium, offline, on loopback copies of the new preview root, stopped at the end; real mouse, touch and key input; one
lease for each width (`c25274572f`, `9fd9d15dd8`, `300506eeba`).

| Width | Input | Anchors exact | Overlaps | Sideways scroll | First press saved | Keys alone answer all | Holds after reload / from the server alone | Console errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1440 | mouse, keys | 58/58 | 0 | 0 px | 93/93 | 31/31 | yes / yes | 0 |
| 1000 | mouse, keys | 58/58 | 0 | 0 px | 93/93 | 31/31 | yes / yes | 0 |
| 390 | touch, keys | 58/58 | 0 | 0 px | 93/93 | 31/31 | yes / yes | 0 |

- The `58` items are `31` questions and `27` sources. `93` presses are each of the three answers of each question, once; each was
  saved at the first press and changed no other answer. Digits typed into a note change no answer.
- **Traffic:** the page, its answers, the icon and one blocked host with the two font files. What is sent holds the page's number, the
  question, the answer, the note and times; no telling word.
- **`report`** on invented answers (a seeded coin) gave the same counts as a count written apart from it, `0` differences
  (`7a279b7eab`), and refused when the freeze was taken away.

## 7. Read once as the expert would: what still reads badly

An LLM's reading after the freeze, for damage and readability only. Nothing was changed for it and no sentence was exchanged.

1. **No highlighted sentence lost a symbol or number** that I could see. One (place 19, marked as rough) shows the underscores of
   italics inside a word; it can be read and judged.
2. **The other rough mark** (place 28) is for a phrase with such underscores before the highlighted sentence, which is whole.
3. **Two paragraphs are a single sentence** of a book with no text around it (places 4 and 5). Several other highlights lean on the
   sentence before them, for example place 15.
4. **Some sentences are hard for a reader from another field** (places 3, 16, 25 and 27), and the books use old English. That is the
   text, not damage; "Not sure" may stand for it there.
5. **Headings of books** often say only a chapter or section number with "Part" and a number, which comes from how the text was cut.
6. **The title of a document stands again at each of its headings,** so some sources appear twice in a row.
7. **On a phone** the arrows of the sheet also stop at the sources ("2 of 58"); tapping the sentences goes faster.
8. **Papers about language models** name such models in their own text and titles; the paragraph at place 25 names the families of both
   readers among others. That is the papers' text and says nothing about how a sentence came to the page; the search for telling
   words leaves the documents' own text out for that reason.

## 8. Limits

- One person and a chosen sample: what comes back settles a wording (MV-140) and is no rate for any text and no figure for the
  scheme.
- A third of the criticism cases comes from each group, by my turn, not by how often they occur.
- The rule for criticism works on words. Some cases may be no criticism, and criticism in other words is not counted. The general
  answer should be set beside the sentences themselves, not beside this count alone.
- The clean-section rule leaves out whole sections in which something was lost (`743` of `1,870` sentences stay), so the page says
  nothing about such text. It sees only losses that leave a gap.
- **The time holds for the highlighted sentences only.** If the one sentence before each is read too, it is `11.9` minutes; with all
  paragraphs, `21.6` (lease `d0edce980a`; the same count gives `11.9` and `20` for the first draw).
- The page is not live. The D-023 audit of this version and the loop-manager's look come first. After answers exist, `report` needs
  this file's code unchanged.
