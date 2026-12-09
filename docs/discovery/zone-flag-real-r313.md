# ZP-14: the flag on real paragraphs (part 1 counts, R313/A193)

Row ZP-14 of `docs/todo-09-corpus.md`, D-059. Part 1 only: harness `experiments/zone_flag_real.py`, synthetic tests
`tests/test_zone_flag_real.py`, draft record `experiments/preregistration/zone_flag_real.draft.json`. **No provider
call.** These counts come from one `count` run on the real inputs (read-only; nothing was written under `output/`):
`python -m experiments.zone_flag_real count --root /work/embed-write/output`. They are counts only: no corpus text and
no label of any single paragraph.

Checks run before counting: ZP-01's rebuilt counts are 2,500 drawn, 2,441 answered by both and 1,622 agreed
(`zone_reader_local.check_counts`); the recount of ZP-01's population equals its freeze (`zone_probe.check_population`).

## Part L: unlabelled population (new calls in part 2)

| Kind | Paragraphs | Sections | Documents | Windows | MiniMax calls | DeepSeek calls | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| engineering | 983 | 372 | 7 | 399 | 415 | 399 | 814 |
| social-science | 13 | 3 | 3 | 4 | 4 | 4 | 8 |
| computing | 10 | 2 | 2 | 3 | 3 | 3 | 6 |
| **total** | 1,006 | 377 | 12 | 406 | 422 | 406 | 828 |

Planned calls are first attempts only (ZP-01's chunks: 6 paragraphs a call for MiniMax, 12 for DeepSeek). There is no smoke step.

## The flag using ZP-01's stored labels only (before part L)

| Kind | Flagged in sections of 3+ agreed | Pairs kept | Pairs dropped (no control) | Control candidates | Positive-control sections available | Positive-control sections kept | Skipped (window) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| engineering | 32 | 30 | 2 | 58 | 74 | 58 | 2 |
| social-science | 31 | 31 | 0 | 92 | 34 | 30 | 4 |
| computing | 29 | 29 | 0 | 88 | 29 | 24 | 5 |
| **total** | 92 | 90 | 2 | 238 | 137 | 112 | 11 |

Control candidates are the unflagged, non-first agreed paragraphs in sections of 3 or more agreed paragraphs that hold a
flagged paragraph. Part L adds engineering labels, so the engineering rows will change when part 2 runs; the
social-science and computing rows can change only a little.

## Judge calls, caps, cost (calls only)

- Planned judge calls using ZP-01's labels only: 404 items × 2 judges = **808** first attempts.
- The most the row allows: 2 judges × 3 kinds × (2 × 150 + 2 × 60) = **2,520**.
- Proposed caps (for the promotion review): label **994** (828 + 20 % retries, ZP-01's arithmetic); judge **3,024**
  (2,520 + 20 %).
- Estimated cost: 828 label calls + about 808 judge calls (more once part L's engineering labels add targets) =
  1,636 first attempts, about **1,964** with 20 % retries; at most 994 + 3,024 = 4,018 under the caps.

The figures and the reading come in part 3.
