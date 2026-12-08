# ZP-02: a context encoder on ZP-01's agreed zones (R313)

Row ZP-02 of `docs/todo-09-corpus.md`; D-051 item 5, D-052. No provider call, no reader, no new label. Counts only;
no figure of S0 or S1 exists at part 1.

## Part 1: harness and draft record (R313/A136)

Harness `experiments/zone_context.py` (`count`, `freeze`, `read`; caller its own command line, unwired by design);
draft record `experiments/preregistration/zone_context.draft.json`, promoted by the planner under strong-model review
before the run (D-034, D-014). Counts by `count` on the stored inputs; `freeze --counts-only` re-derived them
identically. After the repairs that followed the review (A136-fix1), `count` (no timed sample) and
`freeze --counts-only` ran again at commit 0c61493. Every count was the same, and the two counts they added (needed
sentences with no S0 token, and with no S1 token) are both 0. Nothing was written under the output root.

| Count | Value |
| --- | --- |
| Documents holding an agreed paragraph (of 65 drawn) | 64 |
| Drawn sections of those documents | 833 |
| Drawn paragraphs needing vectors | 2,494 |
| Sentences to embed alone (S0) | 12,339 |
| Context passes (S1) | 881 |
| of them whole sections / windows | 831 / 50 |
| Sections over the 8,192-token limit (windowed) | 2 |
| Paragraphs whose S1 comes from a window | 50 |
| Tokens in all context passes | 1,049,512 |
| Tokens at the largest pass | 8,192 |
| Passes over 4,096 / over 2,048 tokens | 62 / 102 |
| Tokens of all sentences alone; largest sentence | 424,735; 191 |
| Sentences whose S1 token ids differ from their S0 ids | 8 (0.065 %, under the 1 % stop) |
| Tokens straddling two sentences by their offsets | 285, all in one window pass |
| Needed sentences with no S0 token / with no S1 token (the freeze stops over 0) | 0 / 0 |
| Drawn paragraphs / both answered / agreed (ZP-01) | 2,500 / 2,441 / 1,622 |
| Agreed per half (0 / 1) | 844 / 778 |
| Agreed, both accepted replies exactly n lines / other | 1,024 / 598 |
| Both answered, exactly n lines / other (equal to ZP-01's audit) | 1,380 / 1,061 |

The 8 differing sentences and the 285 straddling tokens are all in one window pass. Its text holds a control
character that the tokenizer's normalizer drops, and after it the tokenizer's character offsets lag the text by one
character. The sentences are kept, as the row says.

Timed sample (20 passes including the largest, 200 sentences alone; states discarded): the 8,192-token pass took 92 s
and the process peaked at about 12.2 GB resident. The estimated embedding time is about 9,450 s; with ZP-01's feature
rebuild and the probe, the run should take about 3 to 4 hours. The sample ran once, at commit 0790d79, and was not repeated.

Part 2 (the run and its figures) has not started.
