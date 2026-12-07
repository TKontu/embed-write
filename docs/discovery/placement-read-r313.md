# PL-07: stand-in read of native placement candidates (R313/A119)

LLM-built stand-in read by the two D-019 trial readers (MiniMax-M3, thinking disabled; deepseek-v4-flash). No expert
judgment. Counts and figures only; the sample, prompt and raw replies are private in `output/moves/pl07-r313/`.

## Freeze (committed before any provider call)

- Module and tests committed at `8458f42` before `sample`; the module docstring fixes every open choice.
- `sample`: natives 27,707 (population as PL-01: 28,379 sentences, 6,138 paragraphs, 65 documents). Re-derivation stop
  passed: the natives at or above centred N 0.248831 equal PL-03's 938 (id, neighbour) pairs, those at or above
  centred W 0.397621 equal PL-05's 938 (id, best) pairs.
- Showable: 9,427 under N, 9,073 under W. Medians of all natives: N −0.0798, W 0.0812.
- Pools / drawn (documents): N candidates 335 / 60 (30), W candidates 326 / 60 (29), N controls 4,414 / 60 (28),
  W controls 4,313 / 60 (30). Largest per document 3 in every group; own paragraph first in 30 of 60 per group.
  Development items: 8 from 8 documents.
- sha256: sample.jsonl `4e787317998a7da3446f9122509d2f7afc71544cadf5cc0598d4b20ca5f2b404`; development.jsonl
  `8f186c863cbfb7eaa85a57f20becc3f676a0695482e3d52f0e112d3f259f13a2`; sample.json
  `99c78a9fa7b070775beec397060518734bdaaa6e0f380f644b2a21db1e191c90`; freeze.json
  `bcba1562244028aec01ed50a8f095e9ecb45086b918c9cf084d3e674876e9243`.

## Choices the row left open (as in the module docstring)

- Reply budget 1,024 tokens; timeout 120 s; temperature 0; one item to a call; MiniMax
  `extra_body={'thinking': {'type': 'disabled'}}`.
- Prompt: the sentence, then paragraphs headed A and B, then "In which paragraph does the sentence fit better, A, B, or
  cannot tell? Reply with exactly one of: A, B, CANNOT TELL." No score, group, id, name, heading or position.
- Parse rule: thinking block removed, surrounding whitespace and punctuation trimmed, case ignored; exactly A or B, or
  A or B followed by `. : , ( ) [ ] { }` or a line end; begins with CANNOT TELL; else unparsed.
- Attempts: every request sent counts against the cap (reply, unparsed reply, error, timeout or truncated reply);
  at most 3 per item and reader; a non-retryable error ends that item and reader. Smoke cap 24; main cap 800, main
  attempts only. Unanswered = no parsed reply after the attempts or never sent.
- Draw: "not already drawn" applied before each group's permutation; A/B by the same generator after the draws.
- Reading order per score: size, then unsteady, then dropped resamples, then the three readings.

## Run

- Smoke step: 16 of 24 attempts; parsed 8 of 8 (MiniMax), 8 of 8 (DeepSeek); passed. Main read: 480 of 800
  attempts, 0 errors, 480 of 480 item-reader pairs answered, cap not reached. Unanswered 0 in every group.
- results.json sha256 `d6ade7e36f256db22a56ea29a735764e33a025e6aedc4af95b7e48bef41b39e3`.

## Reading

Label for both: LLM-built stand-in read on 60 candidates, one draw; no expert judgment; the operator's marks outrank it.

| Score | Reader | Candidates' rival rate | Controls' rival rate | Difference [95 % CI, 65 documents, 2,000 resamples] |
| --- | --- | --- | --- | --- |
| N | MiniMax | 39/60 = 0.650 | 7/60 = 0.117 | 0.533 [0.388, 0.664] |
| N | DeepSeek | 40/60 = 0.667 | 7/60 = 0.117 | 0.550 [0.411, 0.683] |
| W | MiniMax | 47/60 = 0.783 | 13/60 = 0.217 | 0.567 [0.397, 0.728] |
| W | DeepSeek | 42/60 = 0.700 | 11/60 = 0.183 | 0.517 [0.366, 0.660] |

- **The neighbour list (N): readers agree with the list.** (Read with the Audit section below: the readers follow shared words.) Both lower ends are above 0 and both candidate rates are at
  least 0.25.
- **The document-wide list (W): readers agree with the list.** (Read with the Audit section below: the readers follow shared words.) Both lower ends are above 0 and both candidate rates are
  at least 0.25.
- No resamples dropped. "Cannot tell": 1 (MiniMax, N candidates), 1 (MiniMax, W candidates), otherwise 0.

## Beside it, deciding nothing

- Kappa on the three-way answer (60 both answered per group): N candidates 0.668 [0.469, 0.833]; W candidates 0.726
  [0.530, 0.887]; N controls 0.797 [0.643, 0.927]; W controls 0.733 [0.585, 0.877].
- Share of A among answers, MiniMax / DeepSeek: N candidates 0.350 / 0.300; W candidates 0.383 / 0.400; N controls
  0.450 / 0.417; W controls 0.483 / 0.483.
- Rival rate when the own paragraph stood first / second, MiniMax; DeepSeek: N candidates 0.800 / 0.500; 0.867 / 0.467.
  W candidates 0.900 / 0.667; 0.800 / 0.600. N controls 0.167 / 0.067; 0.200 / 0.033. W controls 0.233 / 0.200;
  0.200 / 0.167. Both readers name the paragraph shown second more often than the one shown first (an order habit).
- W candidates by whether the best paragraph is a neighbour (8 are, 52 are not): MiniMax 0.750 / 0.788; DeepSeek
  0.625 / 0.712.
- Candidates' rival rate in the upper / lower half of drawn scores: N, MiniMax 0.867 / 0.433, DeepSeek 0.833 / 0.500;
  W, MiniMax 0.733 / 0.833, DeepSeek 0.700 / 0.700.
- Both readers name the other paragraph: N candidates 35, W candidates 41, N controls 4, W controls 8 (88 in the
  private `agreed.jsonl`: sentence id, score, other paragraph key; no text).

## Limits (the row's words)

LLM readers, not people, and not shown to judge placement well (no figure of theirs on planted sentences exists;
reading plants is not part of this row); a reader may prefer the paragraph that still holds a full run of sentences
over the one with a sentence taken out, which the controls share; the controls are the lower half of the score, an
easy contrast, so agreement shows that readers see what the score sees and not yet that a sentence is misplaced;
D-047's filter leaves out most of the corpus and the reading holds for showable sentences only; the lists were
calibrated on the same vectors the candidates come from; a sentence that fits elsewhere better is not thereby
misplaced; one draw. Before the reading is reported anywhere, a strong-model audit recomputes it from the private
replies (D-023).

## Audit (D-023; added by the planner after the merge of PR #995, R313 part 84)

A strong-model audit, itself LLM-built and no expert judgment (its report went to the planner's session and is not
stored; the recomputation can be repeated from the private files), recomputed the reading from the private replies with
its own parser and resampling: 0 mismatches in the rates, differences, intervals, kappa, attempts and side figures.
The sample reproduces byte for byte from the committed code; the freeze precedes the first reply; one prompt hash
throughout. Verdict: pass, with one material finding on what the reading means.

- **Material: the readers follow shared words.** A rule that picks the paragraph sharing more of the sentence's
  words agrees with each reader on 73 % of the 240 items. Under N the rule nearly equals the group (it favours the
  other paragraph for 51 of 60 candidates and 8 of 60 controls), so reader judgment and word matching are not
  separated there. Under W the candidate-minus-control difference persists inside both overlap strata (MiniMax 0.54
  and 0.44; DeepSeek 0.51 and 0.33). The auditor's own blind read of 18 candidates named the other paragraph on 3,
  against 13 (MiniMax) and 14 (DeepSeek); on 14 controls 1, against 1 and 3. The auditor's read is one draw and
  leans the other way: it can see the gap a removed sentence leaves. Read with the reading: two quick readers echo
  the score's topical signal; that a careful reader would call a candidate misplaced is not shown.
- Minor: the order habit cannot produce the difference (own first in 30 of 60 of every group; the difference within
  each order has all 8 lower ends above 0, 0.60 to 0.67 own first, 0.43 to 0.47 own second).
- Minor: the controls are built as the row says; within the band of rival-to-sentence similarity that candidates
  and controls share the difference remains. Nothing between the median and the threshold was read.
- Minor: candidates are more often the first sentence of their paragraph (N 28 of 60 against 14 controls; W 24
  against 17); the difference holds among interior sentences.
- Minor: the prompt is blind; the few cues in the texts (a short remaining paragraph in 28 of 240 items) point to
  the own paragraph and cannot raise the difference.
- Minor: the two readers' agreement is not independent evidence (both track the same word rule).
