# SQ-06 · Is the opening in the text or in the reader's eye

R313/A238 froze the draw, both displays, the scores and the readings in step 1, before any request. R313/A240 ran step 2; its result, audited (D-023), is under "The run (step 2)" and "The audit". The rule is row SQ-06 of `docs/todo-09-corpus.md`; the record is `experiments/preregistration/move_openings.json`, in force since PR #1243 (D-034). The labels are those of two language models; no expert or operator judged anything here.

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

## The run (step 2)

R313/A240 ran the frozen passes and the one `read` on 2026-12-12 (times UTC). **The D-023 strong-model audit passes with notes ("The audit", below).** Basis: labels of two language models on 65 sections of 31 documents, no expert or operator judgment. L is the local reader `c0.qwen4-35b-a3b-iq4`, D is `deepseek-v4-flash`. Figures are rounded to three places; the reading comes from the unrounded ones.

**The module's reading, before the added rule** (verbatim from `results.json`; the module does not know that rule)

> reading (4): the opening still stands out when the heading and the visible start are hidden
>
> qualifier: on labels of two language models, 65 sections of 31 documents, no expert or operator judgment; the text's own change of subject and its paragraph break at the start stay in view
>
> consequence: the readers do not need the heading and the visible start; step 2 may describe openings on this corpus, as labels of language models, and the planner may draft one row that names them, after MV-22's answers; it does not show that the labels are right, and a change of subject at the start is a cue of the text that stays

**What the added rule asks.** One hidden display is faulty (see "Known before the run"), and the row's amendment of 2026-12-12 guards reading (4), which is the one the module gives. The guarding figure is the audit's. This lane did not compute it.

| Reader | E in *hidden* without that section | 95% interval | Shown | Sections | Documents |
| --- | ---: | --- | --- | ---: | ---: |
| L | 1.121 | [0.835, 1.418] | yes | 64 | 30 |
| D | 0.910 | [0.725, 1.091] | yes | 64 | 30 |

Shown for both, so by the rule reading (4) is reported without "but it rests on one faulty display", and what (4) leads to holds. The figures are the audit's.

| Reader | Display | Unanswered share | E | 95% interval | Shown | Ruled out | Sections | Documents |
| --- | --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| L | seen | 0.000 | 1.370 | [1.048, 1.676] | yes | no | 65 | 31 |
| L | hidden | 0.000 | 1.099 | [0.811, 1.402] | yes | no | 65 | 31 |
| D | seen | 0.000 | 0.779 | [0.557, 0.992] | yes | no | 65 | 31 |
| D | hidden | 0.000 | 0.902 | [0.723, 1.078] | yes | no | 65 | 31 |

Sections left out of E: L 0, D 0. Cohen's κ between a reader's two displays, on the sections' sentences after the first: L 0.791, D 0.840 (bar 0.55).

### Beside, deciding nothing

E of *seen* minus *hidden*, paired, same resamples:

| Reader | Difference | 95% interval | Sections | Documents |
| --- | ---: | --- | ---: | ---: |
| L | 0.272 | [-0.007, 0.566] | 65 | 31 |
| D | -0.123 | [-0.288, 0.039] | 65 | 31 |

Other figures of E. "Shown" and "ruled out" are the module's flags by the same bars, and here they decide nothing:

| Figure | E | 95% interval | Shown | Ruled out | Sections | Documents |
| --- | ---: | --- | --- | --- | ---: | ---: |
| False opening, L | 0.553 | [0.252, 0.864] | yes | no | 65 | 31 |
| False opening, D | 0.534 | [0.343, 0.721] | yes | no | 65 | 31 |
| *Hidden*, opening first in its chunk, L | 1.053 | [0.679, 1.467] | yes | no | 25 | 17 |
| *Hidden*, opening first in its chunk, D | 0.221 | [-1.187, 1.629] | no | no | 2 | 2 |
| *Hidden*, opening later in its chunk, L | 1.127 | [0.704, 1.527] | yes | no | 40 | 26 |
| *Hidden*, opening later in its chunk, D | 0.923 | [0.741, 1.103] | yes | no | 63 | 30 |
| Without sections MV-09 read from, L, *seen* | 0.868 | [0.245, 1.579] | yes | no | 14 | 9 |
| Without sections MV-09 read from, L, *hidden* | 1.231 | [0.720, 1.823] | yes | no | 14 | 9 |
| Without sections MV-09 read from, D, *seen* | 0.379 | [0.128, 0.637] | yes | no | 14 | 9 |
| Without sections MV-09 read from, D, *hidden* | 0.601 | [0.365, 0.903] | yes | no | 14 | 9 |

The false opening is the gain of the lead's first sentence, the first one listed in *hidden*. It opens no section, but it does begin a paragraph. It meets the "shown" bar for both readers and is 0.50 (L) and 0.59 (D) of E in *hidden*, so part of the contrast is not the section's opening; no frozen figure tests the gap (the audit's post hoc figures are below). D's figure for an opening first in its chunk rests on 2 sections.

κ between L and D on the sections' own sentences: *seen* 0.676, *hidden* 0.692.

Move given to the section's first sentence, number of sections:

| Move | L seen | L hidden | D seen | D hidden |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 2 | 3 | 4 | 2 |
| orient | 32 | 24 | 14 | 14 |
| describe | 17 | 19 | 26 | 33 |
| explain | 0 | 0 | 0 | 0 |
| report | 6 | 6 | 14 | 8 |
| support | 1 | 0 | 1 | 0 |
| qualify | 1 | 3 | 0 | 1 |
| conclude | 6 | 10 | 6 | 6 |
| other | 0 | 0 | 0 | 1 |
| unanswered | 0 | 0 | 0 | 0 |

### Requests

Every job has an outcome. Cloud used 407 of 600 attempts and local 750 of 1,000 requests, smoke included; neither cap nor the smoke ceiling was reached.

| Arm | Requests | Attempts | Failed jobs | Length cuts |
| --- | ---: | ---: | ---: | ---: |
| smoke L seen | 1 | 1 | 0 | 0 |
| smoke L hidden | 1 | 1 | 0 | 0 |
| smoke D seen | 1 | 1 | 0 | 0 |
| smoke D hidden | 1 | 1 | 0 | 0 |
| D seen | 182 | 182 | 0 | 0 |
| D hidden | 223 | 223 | 0 | 0 |
| L seen | 329 | 329 | 0 | 0 |
| L hidden | 419 | 419 | 0 | 0 |

### Starts

| Stage, start | Invoked | Ended | Lease | Exit | Stop line |
| --- | --- | --- | --- | ---: | --- |
| smoke 1 | 18:40:40 | 18:40:45 | `7ffa325e09` | 1 | `waiting: card occupied or not loaded` |
| smoke 2 | 19:11:39 | 19:11:45 | `13256c4f22` | 1 | the same |
| smoke 3 | 19:42:02 | 19:42:08 | `1f717ed8bf` | 1 | the same |
| smoke 4 | 20:13:03 | 20:13:08 | `eb6478b8af` | 1 | the same |
| smoke 5 | 20:23:23 | 21:10:25 | `52f54b9d7d`, never granted | 1 | `gq: no such lease`; the module did not start |
| smoke 6 | 21:21:17 | 21:43:32 | `17ab36d96b`, granted 21:43:27 | 1 | `waiting: card occupied or not loaded` |
| smoke 7 | 22:43:18 | 22:43:24 | `26a29a9197` | 1 | the same |
| smoke 8 | 22:56:51 | 22:56:59 | `f29efcf47b` | 0 | complete |
| cloud 1 | 22:57:05 | 23:01:40 | none needed | 0 | complete |
| local 1 | 23:01:51 | 23:10:00 | `53df643935` | 0 | complete |
| read | 23:10:11 | 23:10:15 | none needed | 0 | complete |

- Starts 1 to 7 sent no label request: the journal was empty until start 8. In start 5 the broker answered the queued client once with "no such lease" while it still listed the lease; the lane cancelled that leftover itself and counts the start.
- The lane loaded, swapped and evicted nothing, and sent the gateway nothing but the module's own requests. The planner loaded the alias under D-083, last under lease `b65aca08ba` (ended 22:55:29). By D-083, such a load takes one one-token request without corpus text, which is not in this journal.
- `read` ran once with the OpenBLAS, OMP and MKL thread variables at 2. Its peak resident memory was 95,944 KiB (about 94 MiB), taken from `getrusage` of the child process because `/usr/bin/time` is not on this host.
- The passes ran at main ac93267, with the module and freeze hashes above.

SHA-256 digests of the private files:

```
freeze.json=957494ff984e14cc9bdf80fe52e558575b10cd7a3e944c38d8761de03ac9c665
requests.jsonl=cf1052909bb6b6ead517177daf38da8bdd70ce47b1d6b5161734c92af8b69e60
results.json=fb13415a1cc8e78c135d20b7bac9e1209f05984010d3ab0333a9ed7fa7c55d0b
```

### The audit

D-023 strong-model audit of head dfe7b08 (itself LLM-built): passes with notes, 0 material findings, 423 values recomputed with 0 mismatches ([comment](https://github.com/TKontu/embed-write/pull/1259#issuecomment-7661907677)). What follows is post hoc, LLM-on-LLM, and decides nothing:

- **Any paragraph start carries part of it.** In *hidden* the first sentences of later paragraphs inside the sections gain 0.419 [0.259, 0.599] (L) and 0.262 [0.064, 0.446] (D). The section's opening exceeds them by 0.680 [0.332, 1.016] and 0.640 [0.420, 0.904], and the false opening by 0.546 [0.103, 0.946] and 0.367 [0.150, 0.600]. A row that names openings should compare them with paragraph starts, not with all sentences.
- **Not a drift by position, nor one document.** In *hidden* the gain falls to 0.202 (L) and 0.223 (D) at the second sentence, and lies between -0.223 and -0.010 (L) and between -0.082 and 0.073 (D) at the third to fifth. Leaving out any one document keeps E within 1.019 to 1.143 (L) and 0.873 to 0.934 (D).
- **The reading's "do not need" holds by the bars.** L's contrast is still smaller in *hidden*, by 0.272 [-0.007, 0.566], an interval that takes in 0.

Two limits the frozen row does not name:

- **Fresh sections, not fresh documents.** 23 of the 31 documents also gave a section to MV-20's draw, on which the scores were fitted. On the other 8 (21 sections) E in *hidden* is 1.356 [0.775, 1.928] (L) and 1.088 [0.879, 1.332] (D).
- **The journal keeps parsed labels only,** no reply text and no digest of the prompt sent, so the parsing cannot be audited afterwards.

### Limits, from the frozen row

> LLM labels; the hidden display takes away the heading and the visible start together and cannot say which matters; the prompt still says "one section"; 13 of the 31 documents give one section, and the population favours long documents with clean conversion; the two displays give the opening another place in its chunk; the scores come from 40 sections the pattern was first seen in, so a pattern of another kind would be missed, and a smaller E on fresh sections is partly expected; no reader is asked twice with one display, so reading (3) cannot tell a change of display from a reader's own unsteadiness.
