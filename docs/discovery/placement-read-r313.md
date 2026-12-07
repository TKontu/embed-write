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

(pending)
