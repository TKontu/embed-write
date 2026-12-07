# MV-13: why MV-10 failed, a MiniMax probe, and the rerun design (R313/A101)

## Recommendation

**Do not start the MV-10 rerun yet.** Two things stand in the way, and neither is fixed by a larger cap:

1. **No call shape tested here makes MiniMax answer reliably.** The probe answered 25 of 40 attempts (62.5 %). The
   best arm answered 6 of 8 and the worst 4 of 8. Smaller calls, a doubled reply budget and one worker against
   four all leave a failure rate of roughly one call in three. So D-044 item 2 (a call shape at which MiniMax
   answers reliably) is **not met**. The one cause the evidence clearly shows is the reply budget: MiniMax's
   reasoning tokens count against `max_tokens`. The other cause, "request failed" after about 25 seconds, cannot
   be diagnosed, because the client throws away the provider's answer. The next step is a small diagnostic change
   to `experiments/trial_provider.py` (outside this lane, so it needs its own row). It would record the finish
   reason, the token counts and the provider's error code on a failed call too. Then one more counted probe. If
   MiniMax still cannot answer reliably after that, replacing it as reader a and re-reader is the operator's
   decision (D-019, D-044 item 4), not the planner's.
2. **The record's fresh-section rule can no longer meet its own floors.** With the 50 distinct sections of MV-10's
   draws excluded, 429 eligible sections remain, but they come from only **25 documents**. The 30-document floor
   cannot be met, so a new record has to change the floor or the eligibility rule (D-034).

Fix the display and the parser together, whatever happens to the reader: show items as `n.` (as MV-09 did) and let
the parser also accept `[n]`.

**Update 2026-12-07 (MV-14):** the second probe found a call shape that answers reliably (thinking disabled,
16 of 16); see section 8.

All labels and replies here are **LLM-built**. No expert judged anything. Figures are machine-computed from private
logs. The probe is a test of transport and reply shape only: no label was read for agreement.

## 1. What failed in MV-10: the run's logs (no provider call)

Source: the private `main.jsonl` and `dev.jsonl` of the run, analysed by `experiments/minimax_log_analysis.py`. It
pairs each `sent` line with its result line and re-renders every main-draw prompt with the harness's own
`section_prompt` at freeze 1 and freeze 2. The membership, inventory and zone freeze were all available, so nothing
was skipped.

**Failure share** (a failure is any attempt without a parsed reply):

| | MiniMax moves | MiniMax zones | DeepSeek moves | DeepSeek zones |
| --- | --- | --- | --- | --- |
| All attempts | 318 / 395 (80.5 %) | 37 / 88 (42.0 %) | 76 / 146 (52.1 %) | 6 / 46 (13.0 %) |
| Attempt 1 | 122 / 171 (71.3 %) | 19 / 58 (32.8 %) | 29 / 94 (30.9 %) | 4 / 41 (9.8 %) |
| Attempt 2 | 104 / 122 (85.2 %) | 11 / 19 (57.9 %) | 24 / 28 (85.7 %) | 1 / 4 |
| Attempt 3 | 92 / 102 (90.2 %) | 7 / 11 (63.6 %) | 23 / 24 (95.8 %) | 1 / 1 |

- **Kinds.** MiniMax: 184 "request failed", 150 "reply truncated or empty", 21 replies refused by the parser, and
  128 answered. DeepSeek: 76 refused (70 of them for `[n]:` numbering, see the run record), 6 "truncated or empty",
  and 110 answered.
- **Retries get worse, not better.** A job that failed once fails again more often than a first attempt does
  (MiniMax moves: 71 % on attempt 1, then 85 % and 90 %). The failures stick to the job, so retries are not
  independent draws. A retry allowance worked out from the first-attempt rate alone would be too small.
- **Items per call.** MiniMax moves calls with 5 sentences failed 250 of 317 times (78.9 %). Calls with 1
  sentence, which only happen at the tail end of a section, failed 32 of 33 times (23 of the 32 truncated or
  empty). Smaller calls were not better in the run. Zones calls failed 22 to 75 % of the time, with no trend by
  size.
- **Prompt length.** The MiniMax prompt quartiles were 6,057, 7,130 and 8,515 characters. The moves failure share
  by quartile was 75.5 %, 77.7 %, 85.1 % and 84.0 %: a little higher for longer prompts, not a step. Zones showed
  no trend (48 %, 25 %, 56 %, 30 %).
- **Time through the run.** In ten-minute bins, MiniMax failed 69.9 %, 69.3 %, 69.5 %, 80.5 %, 78.3 % and 75.0 %
  of attempts. That is a steady rate with a mild rise, not one bad hour at the provider. DeepSeek ranged from 23 %
  to 53 %, almost all of it parser refusals (6 of its 82 failures were truncated or empty).
- **Time per call** (seconds, from the log's whole-second timestamps). MiniMax: answered median 12.5 (max 53);
  refused median 19; "truncated or empty" median 36 (max 78; 107 of 150 have an end time); "request failed" median
  25 (max 41; 132 of 184 have an end time). For an error the end time is estimated as the job's next `sent` minus
  the harness backoff, so errors on a job's last attempt have none. DeepSeek answered in a median of 1 second.
  **The MiniMax "request failed" calls ended well before the 300-second timeout.** In the run they were not
  timeouts.
- **Development draw.** 14 of 14 MiniMax and 11 of 11 DeepSeek open-zone calls answered. The development draw made
  no moves calls, so it could not have shown either fault.

**What the client knows** (`experiments/trial_provider.py`, `cloud_model`):

- `"<provider> trial request failed: HTTP <code>"`: the server answered with an HTTP error status. A 401 or 403 is
  not retried. **No run attempt had this form**, so MiniMax never returned an HTTP error status.
- `"<provider> trial request failed"` with no code: any other exception during the call. That covers a socket
  timeout (here 300 s), a connection error or reset, a body that is not JSON, a JSON body without `choices[0]
  .message.content` (for example an error object sent with HTTP 200), or content that is not a string. The client
  drops the body on purpose (so no credential can leak), so the log cannot tell these apart.
- `"<provider> trial reply truncated or empty"`: `finish_reason == "length"`, or a reply that is empty once
  `<think>` blocks are stripped. The finish reason and token counts are kept only on success (`last_reply_meta`).
  On this failure they are lost.
- **Reasoning and the budget.** MiniMax is sent `reasoning_split: true`, so its reasoning arrives outside
  `content`, but the reasoning tokens count in `completion_tokens`. In the probe, answered replies of 39 to 59
  characters used up to 3,751 completion tokens at `max_tokens` 4096, and up to 7,145 at 8192. So the thinking can
  use up `max_tokens` and leave the reply truncated or empty. That fits the run's 150 truncated replies, which took
  longer than answered ones (median 36 s against 12.5 s). `trial_provider` documents no off switch for MiniMax's
  reasoning.

## 2. The MiniMax probe (40 of 40 attempts)

Script: `experiments/minimax_probe.py`, unwired by design and tested in `tests/test_minimax_probe.py`. It calls
MiniMax only, through `trial_provider.cloud_model`, and uses only sections of MV-10's development draw (already
spent). It uses the MV-10 moves prompt and inventory with items shown as `n.`. Each job gets one attempt and no
retry. A file-backed counter refuses attempt 41. Each arm takes the first chunk of each of the first 8 development
sections, so the arms see the same sections. Log: private
`output/moves/minimax-probe-r313/attempts.jsonl`, sha256
`ad4c095a74c8a9d3358d3dae39f3c83ff2a7b412751c8a2564e6d66e3af0e109`, 40 lines. Counter: 40 of 40.

Before their first call, arms D and E were chosen like this. D doubles `max_tokens` to 8192, because part 1 points
to the reasoning budget for the truncated replies. E was the reserve: the run's settings at the run's 4 workers, to
test whether concurrency added failures, after arm A with 1 worker still failed half its calls.

| Arm | Shape | Attempts | Answered (parsed) | Failure kinds | Median elapsed (s), all / answered |
| --- | --- | --- | --- | --- | --- |
| A | 5 sentences, 4096 tokens, 300 s, 1 worker (run settings) | 8 | 4 | 3 truncated or empty, 1 request failed | 28.4 / 26.7 |
| B | 2 sentences, otherwise A | 8 | 6 | 2 truncated or empty | 16.0 / 8.3 |
| C | 1 sentence, otherwise A | 8 | 5 | 3 request failed | 17.8 / 5.5 |
| D | 5 sentences, max_tokens 8192, 1 worker | 8 | 5 | 2 truncated or empty, 1 unparsed (4 lines for 5 items) | 23.9 / 10.8 |
| E | 5 sentences, run settings, 4 workers | 8 | 5 | 3 truncated or empty | 30.6 / 12.4 |
| **All** | | **40** | **25** | 10 truncated or empty, 4 request failed, 1 unparsed | |

- No authentication or quota error and no HTTP status error came up. Of the 4 "request failed", three ended after
  24 to 27 s and one after 316 s (the 300 s timeout).
- With 1 worker, arm A failed as often as arm E with 4 workers, so concurrency is not the main cause.
- Doubling the budget (D) did not remove truncation: the same two sections that truncated in A and B truncated in
  D. Reasoning can grow past 7,000 tokens on a 5-item call.
- Smaller calls (B, C) answer faster when they answer, but they still fail about 1 in 4 or 3 in 8 times. They also
  multiply the calls: a main draw at 2 sentences a call needs 395 moves jobs, against 171 at 5.
- All 26 replies (25 answered, 1 unparsed) numbered every line `n:`. With the `n.` display, no reply used
  brackets.

Eight calls per arm is small. Each arm's answered share is accurate only to within about ±30 points, so the arms do
not differ beyond noise. The safe reading is that no tested arm shows reliable answers.

## 3. The display and the parser

**Recommend:** show the items as `n.` (MV-09's display, which `render_dot` in the probe copies) **and** extend
`experiments/moves_inventory._LINE` so that a line may also open with `[n]`, for example
`^\s*\[?(\d+)\]?\s*[:.)\-]?\s*(.+?)\s*$`, with care so that a bare `[n] text` still counts as numbered. Doing both
removes the cause twice: the reader is no longer shown brackets, and a reply in brackets is no longer refused.

Tests that would pin it:

- `render_section` for moves contains `1. ` and no `[1]`.
- `parse_labels` accepts `1: x`, `1. x`, `[1]: x`, `[1] x` and `[1]. x`, and still returns None for a doubled,
  missing or unknown item.
- A round-trip test: a fake reader that echoes the displayed numbering in each form must parse for every task.

This is a harness change, so it belongs to the rerun's own record and freeze, not to this lane.

## 4. Can MiniMax stay as reader a and re-reader?

Not on the present evidence. At the probe's rate of about 60 % answered per attempt, and with failures sticking to
the job as in the run, a rerun with the same draw sizes at 5 sentences a call would need about this many MiniMax
calls:

- **First attempts:** 171 moves and 58 zones jobs on the main draw, plus 46 moves and 19 zones jobs on the re-read.
  That is 294 first attempts (the re-read alone 65).
- **Retry allowance:** at least 2 more attempts per job and plausibly all of them, so about 300 to 590 more
  attempts. If retries were independent, about 6 % of jobs would still end unanswered. At the run's job-bound
  retry rates it is near 40 % for moves, far above the 10 % limit.
- **Order:** the re-read's 65 first attempts go out before any retry of the main draw, so a retry budget cannot
  starve them. In MV-10 the re-read was refused at the cap.
- **Smoke step:** before the main draw, one counted real reply of each task (moves and zones) per reader must
  parse, about 4 to 12 attempts. The run stops if it does not.

That only works if the per-attempt rate is brought near the DeepSeek zones rate (90 % or more). The diagnostic
change to `trial_provider` and one more probe are needed to find out whether a shape gets there. The candidates to
probe next are a higher `max_tokens` still (16384), a reasoning control if MiniMax's API offers one (not known
from this repository), and logging of the provider error code.

## 5. If MiniMax cannot answer reliably: options, not a recommendation

D-019 names the trial models, so replacing a reader is a decision above this lane. The options and their costs:

- **Keep MiniMax, accept its rate, raise the cap.** About 900 or more attempts, with a high risk of more than 10 %
  unanswered. D-044 already gives the reason against this.
- **Use another cloud model as reader a and re-reader.** This needs an operator decision under D-019, a new
  provider entry in `trial_provider`, a new development probe and MV-09-style anchoring (MV-09's Km reference was
  measured between MiniMax and DeepSeek).
- **Use DeepSeek as reader a and re-reader, with a second DeepSeek-family or other reader.** A same-model re-read
  is cheap (DeepSeek answered in about 1 s, and 87 to 90 % of its zones attempts answered). Cross-model agreement
  would then need another second reader: the same D-019 decision.
- **Re-read with MiniMax only at its best shape, with the main readings done by others.** This still depends on
  MiniMax's rate for the re-read's steadiness reading.

## 6. Fresh sections

Recomputed with the harness's own `sections_of` and `eligible` (no call, `remaining()` in the analysis script).
MV-10's development, main and re-read draws list 60 sections, but the re-read is drawn from the main draw, so only
**50 distinct sections** are spent.

- Eligible before: 479. Left after excluding the 50: **429 sections in 25 documents**. 5 documents have one
  section left. 399 sections lie in the 8 documents with the most sections left.
- Per area (sections / documents): biology 1 / 1, computing 10 / 5, engineering 292 / 8, essays 1 / 1, physics
  3 / 1, social-science 12 / 7, top10 110 / 2.
- **Floors.** The 7-area floor can still be met in name, but biology, essays and physics have one document each.
  **The 30-document floor cannot be met (25 left)**, nor can the 38-section main floor if it is drawn spread across
  documents as before. A new record has to lower the document floor, widen eligibility (for example the 10 to
  40-sentence window, or MV-09-touched sections), or allow sections of MV-10's development draw. That is a design
  choice for the record (D-034).

## 7. The new record

It must restate:

- the fresh-section rule and floors that the remaining population can meet
- the display and the parser
- the readers and their settings (call shape, `max_tokens`, timeout, workers)
- the cap and plan: the smoke step, the re-read before retries, and a retry allowance based on job-bound rates
- the seeds and the draw
- the development draw, which must include moves calls so that it can show a parsing or transport fault

It may keep, unchanged and cited: the inventory (MV-09), the reading rule and thresholds (s6), the rivals, the
probe line, the repair rule, the only-headings check, MV-09's Km reference and the EP-52 refit. The zone file
frozen as `zones_freeze.json` may be kept as a frozen input if the planner chooses, since it was built from
development phrases only, or rebuilt in the new development stage.

## 8. Second probe (MV-14)

**Finding: a shape answers reliably: the run's settings with MiniMax thinking disabled (`thinking: {"type":
"disabled"}`), 16 of 16.** The criterion of D-045 (at least 15 of 16 attempts at a shape end in a parsed reply)
was fixed before the first call and is written in the script's docstring and the log header.

**What changed in the client.** `cloud_model` now keeps `last_failure_meta` after a failed call: the kind
(`http_status`, `timeout`, `connection`, `not_json`, `no_choices`, `invalid_content`, `length`, `empty`, `other`),
the HTTP status, the exception class name, the normalised finish reason, integer token counts (with
`reasoning_tokens`), the provider's error code and type and the body's key names only if they match a short safe
pattern, and character lengths. It never keeps a body, a provider message, headers, the prompt or the credential.
A keyword-only `extra_body`, off by default, carries a documented request field for the probe only. The
`_REASONING_OFF` defaults are unchanged.

**The documented control.** MiniMax's OpenAI-compatible API page
(https://platform.minimax.io/docs/api-reference/text-openai-api) documents `thinking` with `type` `disabled` or
`adaptive`. For MiniMax-M3, `disabled` skips thinking. The page also says thinking tokens count toward
`max_tokens`, and that a budget that is too small gives `finish_reason: "length"` with empty content. Its error
code page (https://platform.minimax.io/docs/api-reference/errorcode) was read for codes, but no provider error code
came up.

**Cause of each failure kind, as now observed:**

- **"Reply truncated or empty":** the reasoning used up the whole budget. Both cases in arm F had finish reason
  `length`, completion tokens 4,096 of 4,096, all of them reasoning tokens, about 20,700 reasoning characters and
  empty content.
- **"Request failed" after about 29 to 32 s (MV-13 saw about 25 s):** the same cause. Both cases in arm F had finish reason `length`,
  4,095 to 4,096 reasoning tokens of 4,096, and a message with **no `content` field at all**. The client read that
  as a malformed reply (`invalid_content`, `KeyError`) and reported a generic request failure. No HTTP error status,
  provider error code, timeout or connection error came up.
- MV-13's single 300 s timeout was not reproduced and is still unexplained.

**Per arm** (moves task, MV-10 moves prompt and inventory, items shown as `n.`, 5 sentences a call, 1 worker, one
attempt per job, no retry, development sections only):

| Arm | Shape | Attempts | Answered (parsed) | Failure kinds and meta | Median elapsed (s), all / answered |
| --- | --- | --- | --- | --- | --- |
| F | run settings (max_tokens 4096, timeout 300 s) | 8 | 4 | 2 truncated or empty (`length`, 4,096 reasoning of 4,096 tokens); 2 request failed (`invalid_content`: `length`, 4,095 to 4,096 reasoning tokens, no content field) | 27.6 / 22.5 |
| G | F + thinking disabled; first chunk of development sections 1 to 8 | 8 | 8 | none | 1.4 / 1.4 |
| G2 | the same shape; second chunk (sentences 6 to 10) of the same 8 sections | 8 | 8 | none | 1.1 / 1.1 |
| **All** | | **24 of 40** | **20** | | |

- G's shape: 16 of 16 answered, which meets the criterion. Only 10 development sections exist, so the extension
  used each section's second chunk instead of "the next 8 sections". The reason was logged before the extension's
  first call. The 16 attempts are therefore 8 sections read twice, not 16 different sections, so they are less
  independent than 16 separate sections would be. The 8 first-chunk calls alone were 8 of 8, on the sections where
  arm F answered 4 of 8.
- With thinking disabled, completion tokens were 20 to 212 on 15 of 16 calls. One call used 4,001 of 4,096 tokens
  for a 13,837-character reply that still parsed. A long reply can still come close to the budget at this shape.
- 16 attempts in reserve were not used.
- Log: private `output/moves/minimax-probe2-r313/attempts.jsonl`, sha256
  `9664476b4512b086429dae44db748b43d383628faa1e82d08e798294b261cb12`. It holds 27 lines: 3 arm headers and 24
  attempts. Counter: 24 of 40. The MV-13 folder was not touched.

**What follows.** A rerun at this shape (5 sentences a call, max_tokens 4096, thinking disabled, MiniMax as reader
a and re-reader) would need about this many MiniMax calls at section 4's draw sizes:

- **First attempts:** 171 moves and 58 zones jobs on the main draw, and 46 moves and 19 zones jobs on the re-read.
  That makes 294, with the re-read's 65 sent before any retry.
- **Smoke step:** one counted real reply of each task (moves and zones) per reader must parse, about 4 to 12
  attempts.
- **Retry allowance:** 0 failures in 16 gives an upper bound of about 19 % per attempt (rule of three, 3/16). So
  about 60 retries (20 % of 294) cover the bound, plus about 10 for retries of retries. Zones calls were not probed at this shape, so the smoke step must
  show them.

Under D-045 item 3, the rerun's harness change and its new review-gated record come next. Disabling thinking
changes the reader's settings (and possibly its labels against MV-09's anchoring), so the record must restate it.
This probe measured transport and reply shape only.

## Residuals

- Failure finish reasons and token counts are not observable through `cloud_model`, which keeps them only on
  success. The probe could not log them for failed calls, and that is the reason for the diagnostic change
  recommended above. (Resolved by MV-14's `last_failure_meta`, section 8.)
- Elapsed times in part 1 have whole-second resolution and are estimates for errors.
- Eight calls per arm: arm differences are within noise.
- MV-14: `trial_provider.py` is among the MV-10 freeze's code hashes, so since this change the MV-10 harness stages
  and the MV-13 probe refuse on their finished folders. Both runs are finished; the rerun's record freezes anew.
- MV-14: zones calls were not probed with thinking disabled. One reply came within 95 tokens of the budget. MV-13's
  one 300 s timeout is still unexplained. Whether disabled thinking changes label quality was not measured.

## 9. The rerun's harness and draft record (MV-15)

**Ready:** the harness change (in `experiments/moves_zones.py`, `moves_inventory.py` and `trial_provider.py`, tested
with fake readers only) and the draft record `experiments/preregistration/moves_zones_2.draft.json`. **Still owed:**
(1) the promotion review: the planner copies the draft to `moves_zones_2.json` in a record-only PR under strong-model
review (D-034), and (2) after that merge, the one rerun in its own lane. No provider call was made for MV-15. The
draft is unconfirmed (`confirmed_by` and `confirmed_at` empty), so no stage can run on it. Everything here is
LLM-built and machine-computed; no expert judged anything.

**How the harness picks the record.** By gate id: the stages run under `moves_zones_2` only (the `--gate` default),
in the folder `output/moves/zones2-r313`. Every calling or writing stage refuses the confirmed MV-10 record
(`moves_zones`) and any path through the folder `zones-r313` (tests). The read-only helpers keep their MV-10
defaults. No test reads the stored MV-10 logs. The one script that does, `experiments/minimax_log_analysis.py`, has
refused since PR #965, because `trial_provider.py` is among the MV-10 freeze's code hashes. It still refuses, and
now stops first at the harness hash. That is right for a finished run. The new record's freeze takes its own code
hashes.

### 9.1 Every difference between `moves_zones.json` and the draft

| Rule | MV-10 (`moves_zones.json`) | Draft (`moves_zones_2`) | Reason |
| --- | --- | --- | --- |
| Gate id, folder | `moves_zones`, `moves/zones-r313` | `moves_zones_2`, `moves/zones2-r313` | one run per record (D-034, D-044) |
| Eligibility | MV-09-free, 10 to 40 mapped sentences, 3 or more paragraphs | the same, and not one of the 50 distinct sections of MV-10's development, main and re-read draws | fresh sections (D-044); the window is kept so that the claim is about the same kind of section |
| Promoted counts | 479 sections, 38 documents | 429 sections, 25 documents (9.2) | re-derived from the private inputs |
| Development draw | 10 sections from 8 documents, drawn with seed 10101, for open zone labels | MV-10's 10 development sections again, for the smoke call and the development stage; no figure of the reading | keeps every fresh section for the main draw; the sections are already spent |
| Development barrier | development and main share no document | none: 5 main documents are development documents | excluding them leaves 20 documents, under the 23-document floor |
| Main draw | seed 10101; every remaining document 1 section, the rest weighted | seed 10201; the same rule on the fresh sections | new seed (D-045 item 3) |
| Floors | 30 documents, all 7 areas, 38 sections | 23 documents, every area with a fresh document (7), 38 sections | 25 documents remain; the floor the population can meet |
| Re-read | 10 main sections, seed 10102 | 10 main sections, seed 10202 | new seed |
| Bootstrap and fold seeds | 10103, 10104 | unchanged | written in `metric` and `readings.probe`, which are restated verbatim |
| MiniMax call | 4,096 tokens, 300 s, `reasoning_split` | the same plus `thinking: {"type": "disabled"}` through `extra_body`, every task | MV-14: 16 of 16 answered at this shape (D-045) |
| Display | items shown as `[n]` | items shown as `n.` (MV-09's display) | section 3: the cause of 70 DeepSeek refusals |
| Reply forms | `n: x`, `n. x`, `n) x`, `n - x` | the same, plus a line opening with `[n]` (`[n]: x`, `[n] x`, `[n]. x`) | section 3: removes the cause twice |
| Zone list | built in the run from development open phrases, then frozen | MV-10's frozen `zones_freeze.json` and its zone file, hash-pinned inputs; no open-zone stage | section 7 allows it: built from development phrases only |
| Smoke step | counted in the plan, not specified | one counted call of each task (moves, zones) per reader must parse within 3 attempts, else the run stops with a named reason | section 4; D-044 |
| Development stage | open-zone calls only | moves and zones calls to both readers, one attempt per job; main refuses unless every reader and task answered at least 90 % | section 7: development must be able to show a parsing or transport fault |
| Order under the cap | jobs ran with their retries | all main first attempts, then all re-read first attempts, then retries (main, then re-read) | D-044 item 3: in MV-10 the re-read was refused at the cap |
| Failure diagnostics | none in the log | a failed call's log line carries `last_failure_meta` | MV-14 |
| One run | a resumed stage skipped finished jobs | a second `main` on a folder that already holds main lines refuses; smoke and development run once | one run only |
| Calls | first attempts at most 500, cap 700 | first attempts at most 520, cap 750 (9.3) | recomputed for this draw |
| Inputs | MV-10's | MV-10's (re-hashed, unchanged) plus MV-10's `freeze.json`, `zones_freeze.json` and the tracked zone file | the spent sections, the development sections and the zone list |

Restated verbatim (a test pins it): `threshold`, `metric`, and the rules claim, unit, held-out, readings, rivals,
only-headings, definitions, repair, hand-offs and not-allowed. The readers' view (`what_readers_see`), the move
prompt rule (plus the display) and the wholeness descriptions are kept.

### 9.2 The re-derived population

Computed with the harness's own `sections_of`, `eligible` and `derive_counts_2` from the private membership, the
MV-09 freeze, the frame and MV-10's freeze. No call was made. It matches section 6.

- Eligible before the exclusion: 479. Distinct spent sections: 50, all eligible. Left: **429 sections in 25
  documents**. 5 documents have one section left, and 399 sections lie in the 8 documents with the most left.
- Sentences per section: quartiles 12 / 15 / 20, mean 17.2. Paragraphs per section: quartiles 4 / 7 / 9, mean 7.3.

| Area | Sections | Documents |
| --- | --- | --- |
| engineering | 292 | 8 |
| top10 | 110 | 2 |
| social-science | 12 | 7 |
| computing | 10 | 5 |
| physics | 3 | 1 |
| biology | 1 | 1 |
| essays | 1 | 1 |

Biology, essays and physics are left with a single document each. Of the 8 development documents, 5 still have
fresh sections.

**The dry check** (`freeze --counts-only --record-file` on the draft, against the private inputs, writing nothing):
every promoted count re-derived; main draw **40 sections from 25 documents in all 7 areas** (floors 38, 23, 7:
met), 733 sentences and 267 paragraphs. Re-read: 10 sections from 10 documents, 180 sentences and 61 paragraphs.
Development: 10 sections from 8 documents, 191 sentences and 53 paragraphs. 5 main documents are development
documents. Wholeness of the main draw: 30 sections with non-frame sentences, 20 with non-frame paragraphs, 1 with
child sections.

**What the lower document floor costs.** The 2,000 document resamples draw from 25 documents, not 30, so every
interval is wider. Three areas rest on one document each, so the area rival and the per-area shares there come from
one document. Engineering and top10 hold 402 of the 429 fresh sections, but the draw takes only 1 to 2 sections from
most documents, so the main draw is spread more evenly than the population.

### 9.3 The call plan and the cap

The freeze computes the planned first attempts from the frozen draw (dry check):

| Stage | MiniMax | DeepSeek |
| --- | --- | --- |
| Smoke (moves, zones) | 2 | 2 |
| Development moves / zones | 42 / 14 | 23 / 11 |
| Main moves / zones | 161 / 60 | 91 / 43 |
| Re-read (moves and zones) | 54 | 0 |
| **Total** | **333** | **170** |

Together that is 503 first attempts. MiniMax's main draw and re-read come to 275, against section 8's 294 at
MV-10's draw sizes. The cap: 503 first attempts, plus 8 smoke retries (at most 2 more for each of the 4 smoke jobs),
plus 101 retries (20 % of 503, which also covers retries of retries), plus at most 130 for the repair. That makes
742, rounded up to **750**. The freeze stops before any call if the planned first attempts exceed 520. Each stage
also checks that its jobs equal the frozen plan before its first call.

### 9.4 Open points for the review

1. **`hand_offs.sq01` names `output/moves/zones-r313/sequences.jsonl`.** It is restated verbatim, as the packet
   asks, but the harness writes the hand-off into its own folder (`zones2-r313`). The review should decide whether
   the promoted record may change that path.
2. **`not_allowed` says "a second run".** It is restated verbatim. Under D-044 the rerun is the first and only run
   of a new record. The review should confirm that reading.
3. **The development documents in the main draw.** The zone list was built from development phrases. 5 of the 25
   main documents gave development sections, so their main sections are labelled with a list that saw other
   sections of the same documents. Dropping that overlap would break the 23-document floor.
4. **Thinking off and the MV-09 anchoring.** MV-09's Km reference (0.652) and its inventory were built with MiniMax
   thinking on. Label quality with thinking off was not measured (MV-14 residual). In this run the reference is
   descriptive only: `moves_minus_mv09` is "described, not tested", and MV-09 draw 2's agreed sentences only add
   training rows to the embedding probe, which never changes the verdict. The inventory is the label set, so it
   enters every move label.
5. **Zones with thinking disabled are unprobed.** The smoke step and the development stage (90 % bar) are the first
   test.
6. **Development is first attempts only** (one attempt per job), so its figures are first-attempt shares, as the
   bar needs. The review may ask for retries there too, at about 18 more calls.
7. **The wholeness descriptions** in the record are MV-10's 479-section counts, kept as background. The freeze
   reports the drawn sections' own counts.
