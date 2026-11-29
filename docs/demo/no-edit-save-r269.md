# No-edit save recount (R269/A3, DM-02 / DE-05)

Counts only. The figures are automatic executor counts (scripts run by the R269/A3 agent lane, kept
outside git). No expert judged them. No document text, URLs, titles or file names appear here.

## Method

- Input: the two private R260 report copies (`copies.orig`, read-only, not in git). File 1 is the
  smaller report (325 lines), file 2 the larger (4514 lines).
- For each file: `parseMarkdown` → `serializeMarkdown` with no edit, compared line by line with the
  original (line counts are equal, so positional), with the R262 `recount.mjs`.
- Classes: every changed line differs only by backslashes. Each added or dropped `\` is classed by
  the character it precedes and a coarse context of its line (line start, heading, table cell, list
  item, other). Document equality: `parseMarkdown(serializeMarkdown(parseMarkdown(src)))` equals
  `parseMarkdown(src)` (ProseMirror `eq`, as the R261 check).
- Run at base 55a3891 and at the head of this PR.

## Classes and counts

| class (`\` added or dropped, before, context) | file 1 base | file 1 head | file 2 base | file 2 head |
| --- | --- | --- | --- | --- |
| added before `.`, ATX heading (after a leading number) | 0 | 0 | 105 | **0** |
| added before `~`, paragraph | 1 | **0** | 7 | 2 |
| added before `~`, table cell | 0 | 0 | 2 | **0** |
| dropped before `.`, table cell | 0 | 0 | 3 | 3 |
| dropped before `>`, paragraph | 0 | 0 | 2 | 2 |
| **changed lines** | **1** | **0** | **117** | **5** |
| document equality after the save | yes | yes | yes | yes |

## Changes (both on the reparse-verified relaxed form, `relaxedOk`)

- ATX headings skip the line-start escapes (`#`, `>`, `+`, `-`, `=`, digit then `.` or `)`): after
  the opening `#` run and a space none of them opens a block. Setext headings and paragraphs keep
  them. The closing-`#` escape (`escapeClosingHashes`) is unchanged.
- A textblock whose text holds exactly one `~` writes it bare: one `~` can neither open
  strikethrough (needs a closer) nor a fence (needs three). Cost: one pass over the block's text.
- Both stay guarded: the relaxed form is used only when the block reparses to the same content.

## Residuals (unchanged, no safe change shown)

- `~` added, 2 lines: blocks holding more than one `~`; a bare pair can read as strikethrough, so
  telling a safe pair apart needs pairing analysis (not done).
- `\.` dropped in table cells, 3 lines: the source escape is unneeded and the model does not keep
  source escapes; keeping it would need source-text tracking.
- `\>` dropped, 2 lines: the `\>` link-target design choice (non-goal).

## R270/A2 recount

Same method and scripts (automatic executor counts, no expert judgment), base dc72244 vs the
R270/A2 head. Change: on the reparse-verified relaxed form, a `~` in a run of 1-2 with no
same-length run it could pair with (GFM opener left-flanking, closer right-flanking) is written
bare, in blocks holding any number of `~`. Runs of 3+ and pairable runs stay escaped.

| class | file 1 base | file 1 head | file 2 base | file 2 head |
| --- | --- | --- | --- | --- |
| added before `~`, paragraph | 0 | 0 | 2 | **0** |
| dropped before `.`, table cell | 0 | 0 | 3 | 3 |
| dropped before `>`, paragraph | 0 | 0 | 2 | 2 |
| **changed lines** | **0** | **0** | **5** | **4** |
| document equality after the save | yes | yes | yes | yes |

Remaining residuals: the `\.` table-cell and `\>` classes above (non-goals).
