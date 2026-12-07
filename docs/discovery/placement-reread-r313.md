# PL-08: re-read of PL-07's items, word rule and careful reader (R313/A120)

LLM-built stand-in re-read by the two D-019 trial readers (MiniMax-M3, thinking left on; deepseek-v4-flash). No expert
judgment. Counts and figures only; the items, prompt and raw replies are private in `output/moves/pl08-r313/`.

## Freeze (committed before any provider call)

- Module and tests committed at `5f1400a` before `check` and `freeze`; the module docstring fixes every open choice.
  Module sha256 `379ebc544220a3434b0646c9a5acec708c26462397362b9f0cb316ee5c61031e`.
- `check`: PL-07's sample.jsonl, development.jsonl and labels.jsonl matched the pinned sha256; PL-07's labels read
  with its frozen prompt hash give its eight counts (39, 7, 40, 7, 47, 13, 42, 11). All 248 items matched exactly one
  source paragraph and the marked text gives back the frozen own paragraph. Sentence opens its paragraph: N candidates
  25, W candidates 24, N controls 13, W controls 16, development 1.
- sha256: items.jsonl `ad9419b22a49e12a27498094a9a47290823947ef3a0bf5f312315cbd122e5a67`; development.jsonl
  `4bc540058f53ff2ad6f0c9edeabfc6091b235faa0a3958b36ecf4bff2fe00fd0`; check.json
  `9354609677db332d040259a6c307e6de7d558abdcafb2577b1904b8867d43e58`; prompt (with parse rule)
  `95558bcf816dc17757b8012acdf75a8b2c4d0f91c6428b00d83c74aee49ea0a8`; freeze.json
  `2c1235988cc9e2024a6eb9731c8b0827a9af6874e3381e192f4ba692375c3230`.
