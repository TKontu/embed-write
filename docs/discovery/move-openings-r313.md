# SQ-06 · Is the opening in the text or in the reader's eye: step 1 (draft)

R313/A238 froze the draw, both displays, the scores and the readings. **No request was sent and there is no reading.** Step 2 fills this page in. The rule is row SQ-06 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_openings.json`, which takes effect when the strong-model review passes and the planner merges (D-034). The labels will be those of two language models; no expert or operator judges anything here.

## Population and draw

Of MV-20's 918 eligible sections, 40 fall at (a), 0 at (b), 112 at (c), 3 at (d), 307 at (e) and 26 at (f). 430 sections in 31 documents remain, and 65 are drawn: 13 documents give one, 2 give two and 16 give three. The sections hold 1,526 sentences to label and their leads another 447.

## Planned first requests

| Reader | Seen | Hidden | Smoke | Total | Cap, retries and smoke included |
| --- | ---: | ---: | ---: | ---: | ---: |
| D, `deepseek-v4-flash`, 10 sentences a request | 182 | 223 | 2 | 407 | 600 |
| L, `c0.qwen4-35b-a3b-iq4`, 5 sentences a request | 329 | 419 | 2 | 750 | 1,000 |

The smoke has its own ceiling of 6 cloud and 6 local requests.

## Choices the row left open, fixed before any label

- A neighbour without a frame sentence has no lead, so the section falls at (e).
- The smoke section is the first development section of MV-16, in stored order, with a lead; it is the first one.
- The unanswered share of *hidden* counts the lead's sentences, since the display asks for them.
- The kappa of reading (3) covers the sentences after the first of all 65 sections that a reader answered in both displays, also in a section left out of E.
- With no section left, E is not a number and is neither shown nor ruled out.
- The start condition is checked while the journal holds no request. It reads MV-22's stored answers through `service.review_moves.summary`. No answer counts as met; a page or an answer that cannot be read refuses.
- Each pass sends *seen* before *hidden*.
- Beside: the false opening leaves out sections whose first lead sentence is unanswered; the kappa between L and D covers the sections' own sentences in both displays.

## Known before the run

- MV-09 read a sentence of 51 of the 65 sections in isolation, so the figure without them will rest on 14 sections at most.
- In *hidden* the opening stands first in its chunk in 25 sections for L and in 2 for D.
- **A fault in one display, found in review before any label:** in one of the 65 hidden displays (position 63 of the draw, counted from 0) the neighbour's last source paragraph is, character for character, the drawn section's own heading. It is a frame sentence, so it is the last lead sentence the reader labels, and the section's opening follows it directly. There the display clause "no heading between them" does not hold, and the fault favours reading (4). The section stays in the draw, the display, every figure and the module's reading, which are unchanged. **Added rule:** the D-023 audit computes E in *hidden* for both readers once more without this section (same scores, same formula and interval, n_docs recounted), and the planner writes it into the record beside the reading, before the reading is reported. If the module reads (4), then, unless E in *hidden* without the section is shown for L and is also shown for D, reading (4) is reported with the words "but it rests on one faulty display", and what (6) leads to holds in place of what (4) leads to. Under any other reading the figure decides nothing.

```
freeze_sha256=957494ff984e14cc9bdf80fe52e558575b10cd7a3e944c38d8761de03ac9c665
module_sha256=3d544dd45198fe709ca4bb020b4fadce0cf9be4ec1fd6a08fdb1f91cbcc19685
```
