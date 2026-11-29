# No-edit save recount (R262/A1, DM-02 / DE-05)

Counts only. The figures are automatic executor counts (a script run by the R262/A1 agent lane). No
expert judged them. No document text, URLs, titles or file names appear here.

## Method

- Input: the two private R260 report copies (`copies.orig`, read-only, not in git). File 1 is the
  smaller report (325 lines), file 2 the larger (4514 lines).
- For each file: `parseMarkdown` (docmodel) → `serializeMarkdown` with no edit. Then compare line
  by line against the original. The line counts are equal in both files, so the comparison is
  positional.
- Each changed line goes into one class. "Backslash only" means the line is identical once all
  `\` are removed. It counts as "in a URL" when a whitespace-separated token holding a `\` also
  holds `://`, `www.` or `@` (the converter-origin case, `docs/intake/link-backslash-r261.md`).
- Run at the head of this PR and at base af0e619. The two runs gave identical counts.

## Counts

| | file 1 | file 2 |
| --- | --- | --- |
| reference: base bff06fa (R260) | 19 | 528 |
| reference: head bc33b15 (R261/A2 review) | 2 | 323 |
| **this head (= base af0e619)** | **1** | **117** |
| of which backslash-only, in a URL | 0 | 0 |
| of which backslash-only, not in a URL | 1 | 117 |
| of which other differences | 0 | 0 |
| changed lines where the output adds a `\` / drops a `\` | 1 / 0 | 113 / 4 |
| URL tokens with a `\` in the original (kept unchanged) | 0 | 225 |

Share of the remaining changed lines whose difference is a backslash in a URL: 0 of 1 and 0 of 117
(0 %). The converter-origin URL backslashes go through the save unchanged. All the remaining
difference is escape backslashes outside URLs.
