# ZP-14: the out-of-order flag on real paragraphs (R313/A196)

**Reading, pooled: noise on real text.** The instrument check passes. Moved minus unmoved is +0.220, with
interval [0.124, 0.344]. The controls' base is 0.048. Then there are 126 flagged pairs, which is at least 60.
The flag's difference is +0.016, interval [−0.034, 0.064], so the interval includes 0. Precision is 0.063,
which is under 0.10. Rule (3) therefore applies: precision under 0.10 with the interval including 0.

**Per kind (indicative only):**

- engineering: **instrument blind.** Its own moved minus unmoved is +0.130, which is under 0.20.
- social-science: **cannot tell at this size.** It has 32 flagged pairs, under 60.
- computing: **cannot tell at this size.** It has 31 flagged pairs, under 60.

The pooled reading is the reading.

Row ZP-14 in `docs/todo-09-corpus.md` (D-059) and the confirmed record
`experiments/preregistration/zone_flag_real.json` fixed the criteria before any call. Labels and judgments
come from two LLMs acting as stand-in readers, MiniMax-M3 and deepseek-v4-flash (D-019 cloud exception, counts
only). No expert judged anything. `experiments/zone_flag_real.py` computed every figure. The five commands
(freeze, format, label, judge, read) each ran once, at run commit `bbc27eb8de3fdf8718c7f72b0678e36758262527`
(the merge of PR #1156), from a clean checkout. No command was continued or given again. The private results
are in `output/moves/zp14-r313/results.json` (sha256
`50a659dc93246fe5f43a958aa92358bc93a87344ab66fb47e068a1e9b00a9cd9`). Other hashes:

- `freeze.json`: sha256 `17c01ff36951d76a3d765e80673ead46f12c6d3078d8f0a4cefc872ed01a9d85`
- `judge_plan.json`: sha256 `f2f6f0694301364aa2cb07ab8b5e5ef6b53911854fc645a4dc596f0e4b819ae3`

## Format check (before label; decides nothing beyond go or stop)

The record's `format_check` sent 20 calls: the fixed judge prompt on 10 synthetic sections, one attempt each,
to each judge. Parsed answers were MiniMax 10 of 10 and DeepSeek 10 of 10, against a pass mark of 8, so the
check passed. These 20 calls are outside both caps. The answers themselves are not read.

Before freeze, and again before format, each provider got one neutral key-check call with the prompt "Reply
with the single word ready." and nothing else. Both replied each time. That is 4 calls, made outside the
harness, carrying no judge prompt and no corpus text.

## Calls against the caps

| Stage | jobs | calls sent | cap | capped |
| --- | --- | --- | --- | --- |
| format | 20 | 20 (MiniMax 10, DeepSeek 10) | outside caps | — |
| label (part L) | 828 planned and run (MiniMax 422, DeepSeek 406) | 869 (MiniMax 449, DeepSeek 420) | 994 | no |
| judge | 940 (470 items × 2 judges) | 940 (470 each) | 3,024 | no |

Part L's population, as counted by freeze: 1,006 paragraphs in 377 sections and 406 windows.

## Instrument check first (positive control)

- **Population:** per kind, up to 60 sections with no flagged paragraph and at least 4 shown paragraphs.
- **Moved item:** one agreed non-first paragraph moved at least 2 places.
- **Unmoved item:** the same section unmoved, with the same target.
- **Metric:** the share of items that would move, meaning both judges answer `earlier` or `later`.
- **Interval:** 95 %, from 2,000 resamples of documents (seed 20261219).
- **Kappa:** stays against move, over targets where both judges gave a placed answer.

| | pairs | documents | moved | unmoved | moved − unmoved | 95 % interval | kappa (n) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pooled | 109 | 24 | 0.284 | 0.064 | +0.220 | [0.124, 0.344] | 0.103 (216) |
| engineering | 54 | 7 | 0.222 | 0.093 | +0.130 | [0.047, 0.286] | 0.073 (107) |
| social-science | 30 | 9 | 0.400 | 0.067 | +0.333 | [0.115, 0.516] | 0.162 (59) |
| computing | 25 | 8 | 0.280 | 0.000 | +0.280 | [0.129, 0.526] | 0.100 (50) |

Pooled, the check is not blind on any of its three tests:

- moved minus unmoved is 0.220, which is at least 0.20;
- the lower end of the interval is over 0;
- the controls' base is 0.048, which is at most 0.70.

## The flag

- **Population:** flagged paragraphs in sections of 3 or more agreed paragraphs, up to 150 drawn per kind,
  each paired with an unflagged non-first control from the same section.
- **Metric:** precision is the share of flagged targets that would move. Base is the same share for controls.
  The difference is precision minus base over the kept pairs.
- **Interval and kappa:** as above.

| | pairs | documents | precision | base | difference | 95 % interval | kappa (n) | reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **pooled** | 126 | 24 | 0.063 | 0.048 | +0.016 | [−0.034, 0.064] | 0.013 (250) | **noise on real text** |
| engineering | 63 | 7 | 0.095 | 0.063 | +0.032 | [−0.054, 0.106] | 0.035 (124) | instrument blind |
| social-science | 32 | 7 | 0.031 | 0.031 | 0.000 | [−0.091, 0.095] | −0.046 (64) | cannot tell at this size |
| computing | 31 | 10 | 0.032 | 0.032 | 0.000 | [−0.087, 0.133] | 0.006 (62) | cannot tell at this size |

Judge agreement is near chance on the flag items (kappa 0.013 pooled) and low on the instrument items (0.103).

## Non-answers, drops, skips

**Non-answers** are targets where a judge answered `cannot tell`, gave an unparsed reply or gave no reply. They
stay in every denominator as not would-move.

| | judged items | non-answers | flagged available (sections of 3+) | pairs kept | pairs dropped (no control) | control sections available | positive kept | positive skipped (window) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 234 | 3 | 67 | 63 | 4 | 165 | 54 | 6 |
| social-science | 124 | 1 | 32 | 32 | 0 | 35 | 30 | 5 |
| computing | 112 | 0 | 31 | 31 | 0 | 30 | 25 | 5 |
| pooled | 470 | 4 | 130 | 126 | 4 | 230 | 109 | 16 |

## Asked once, read literally (decides nothing)

Under `clarifications.asked_once`, the figures are recomputed with every judge job that needed more than one
attempt counted as a non-answer. No such job occurred: 0 of 940 jobs needed a second attempt. The literal
figures are therefore identical to the ones above, and the literal reading is also "noise on real text". These
figures decide nothing.

## Limits stated with the readings (row ZP-14)

- The judges are the two models that read the zones, with another question and no zone in view, so a shared
  habit of the two models can raise the figure.
- Stand-in readers, LLM-built, no expert judgment.
- "Would move" is an editor's opinion of order, not a fault in the text.
- Only paragraphs of 3 or more sentences.
- The sections are ZP-01's, not the demo's heading sections, so the precision is the rule's on those sections
  and not the demo page's own.
- Part L adds mostly engineering paragraphs (about 983 against about 13 social-science and 10 computing left
  undrawn), so the per-kind readings of the two smaller kinds rest on few pairs.

Two notes from this run:

- The format check's synthetic sections are much shorter than real windows. Its pass says nothing about replies
  on long sections.
- On engineering the instrument check itself fails (+0.130), so nothing is read about the flag on that kind.

## Not in this record

The D-023 strong-model audit, including its blind third-judge sample of 40 targets, belongs to the coordinator.
The row's "after it" (reading (3) opens a row that takes the mark off the demo) is left to the planner. No row
is opened here.
