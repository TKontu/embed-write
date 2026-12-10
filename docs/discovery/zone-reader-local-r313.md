# ZP-13: local zone reader, harness and preflight (R313/A180)

Row: ZP-13 of `docs/todo-09-corpus.md` (frozen criteria, D-034; D-058; D-019). Status: **partial**. No figures yet:
no model has been asked anything, no corpus text has left the machine.

## What was built

`experiments/zone_reader_local.py` (unwired by design; caller its own command line), tests
`tests/test_zone_reader_local.py` (31 tests, synthetic, a fake OpenAI-compatible endpoint on loopback, no corpus text).

- `preflight --base URL [--alias A]`: GET `/v1/models` and llama-swap's `/running` (at the endpoint root). A chat
  request is sent only when an alias is named, listed by `/v1/models` and reported `ready` by `/running`; then it is
  the one fixed synthetic prompt, and the answer time is recorded. With no alias, or an unreadable loaded state, it
  sends nothing and reports waiting.
- `freeze` (once): endpoint, host, port, timeout 300 s, `max_tokens` 4096, the preflight prompt, the module sha256,
  the model's alias, size, quantisation and card (the GPU rests on the operator's naming), ZP-01 input hashes.
- `label`: refuses without `freeze.json`, with a differing frozen setting or endpoint, or without the confirmed
  run record `experiments/preregistration/zone_reader_local.json` carrying `freeze.json`'s sha256 (and, on the
  gateway, the cited opt-in). Checks the alias is loaded before its first call. ZP-01's windows in ZP-01's order,
  chunks of 6, `zone_probe.window_prompt` unchanged, one request at a time, up to 3 attempts per job (a reply that
  does not parse after removing `<think>`, or is cut by length, is a failed attempt); a connection error, timeout,
  HTTP error status or redirect stops at once with no outcome. Continues from its log; never re-sends a job with
  an outcome.
- `read` (once, after every job has an outcome): kappa(L, M), kappa(L, D), kappa(M, D) and G with a 2,000-draw
  document resample (seed 91000003), the four readings in the row's order, the beside figures; `results.json`.
- Host rule: `network_guard.check_url` under `allow_remote(['192.168.0.94'])`, port 9292 for that host; the key
  (`LOCAL_LLM_API_KEY`) goes only to the gateway and is never logged; no proxy, no redirect.

The module's docstring lists eight points the row leaves open and how they are fixed.

## Preflight outcome (2026-12-09, against http://192.168.0.94:9292/v1)

Key: absent (no `LOCAL_LLM_API_KEY` in `.env`). `GET /v1/models`: HTTP 401. `GET /running`: HTTP 401. Loaded
state: unreadable. No alias named: **no chat request sent**. Outcome: waiting.

The calls wait on `local-reader-access`: the operator's key in `.env` and the alias named for this project. Then
`freeze`, the review-gated run record, a strong-model review of this module's PR, and only then `label`.

## Widened (D-062), step 1 (R313/A200, 2026-12-09)

Access came (D-062): key in `.env`, alias `c0.qwen4-35b-a3b` on card c0. No corpus text has been sent.

- Harness amendment (point 9 of the module docstring): a card rule. Only a `c0.` alias is ever requested; a `c2.`
  alias or a `split` variant is refused before any request. Besides "loaded", the alias is "card free" when
  `/v1/models` lists it and no `/running` entry (any state) is on c0 or has no card prefix; then it may be requested,
  which loads c0 only. Anything on c0 means waiting. Tests first (red 05817b0).
- Part C: `experiments/critic_dependence_local.py` re-runs EP-43's rule B with the local model as the only critic,
  reusing `epistemic_critic2` unchanged (`check_frozen`, `run_calls`, `replies`, `b_plan`, `part_b`, `reading_b`);
  the kill (`under 0.40` or fewer than 30 tested) comes first. One pass (`done.json`), continues from its logs, stops
  with no reply logged on a connection error, timeout or error status. Synthetic tests on a loopback fake.
- Preflight (fixed synthetic prompt only): `/running` showed only `c2.qwen3.8-27b-hq`; state "card free"; answered in
  40.8 s including the load. The gateway reports Q8_0 GGUF; its launch command offloads the expert weights of
  blocks 18 to 39 to CPU, which the review must weigh against D-019.
- Freezes: part Z `4ac09970…4a318` (1,033 jobs, 2,500 paragraphs), part C `eb21253f…cf48c`. Draft run record
  `experiments/preregistration/zone_reader_local.json` carries both, cites D-062 as the I9 opt-in, and is left
  unconfirmed (blank `confirmed_by`), so `label` and `run` refuse until the planner promotes it after review.

## Repair (A201), 2026-12-09

Review of PR #1166 (F1 to F6) and amendment D-063. No chat request was made and no corpus text was sent.

- F1: `read` now applies part Z's kill: kappa(L, agreed) under 0.40 (unrounded) puts "the local reader fails on
  zones" first in `reading`, before the row's own reading, which is still given; `results.json` carries `kill`
  (rule, kappa, outcome) and `row_reading`. A kappa that is not a number reads "not computable" and decides nothing.
- F2: `/running` is read (one `loaded()` call) before every chat request, in `label` and in part C's `run`; any
  other state stops the run as waiting with nothing logged for the job in flight. The GET-to-request race is a
  stated limit.
- F3: `check_alias` passes only an alias beginning exactly `c0.` without "split" (any case).
- F6: boundary tests for part C at 0.60, 0.30 and 0.15 (EP-43's `reading_b` unchanged; the float case 0.7 - 0.4
  stays NOT DECIDED, F4); mid-run occupancy tests in both modules.
- Body gains `presence_penalty` 0, frozen in both settings. The partial CPU offload is a stated fact and limit
  (record and both LIMITS_TEXT).
- Refrozen: part Z `e22dbad1…cd512` (1,033 jobs, 2,500 paragraphs), part C `551b293b…7c5`. Record still unconfirmed.

## Second repair (A202), 2026-12-09

Second review of PR #1166 (N1, N2) and amendment D-064. No chat request was made and no corpus text was sent.

- N1: part C drives EP-43's `run_calls` one job at a time in the frozen job order, so no job writes a `sent` line
  after a stop; at most the one job in flight keeps its line. `sent` = requests received + at most one per stop
  (stated in LIMITS_TEXT). A reached cap writes no `done.json`, returns `cap_reached` with the decision left to the
  planner, and `read` refuses.
- N2: tests in both modules put another model on c0 between a failed attempt and its retry; the retry is not sent.
  Part Z's test pins existing behaviour; `zone_reader_local.py` is unchanged.
- Tests: 5 added in part C, 1 in part Z (corrected by A205; review M1); 4 of the part C tests fail reliably at 865a36f, a fifth by timing.
- Refrozen: part C only, `63f4bf89…d92e`. Part Z `e22dbad1…cd512` byte-identical. Record still unconfirmed.

## Step 2: the run (A204, A205), 2026-12-09

**Part Z audited** (D-023, strong model, supervised round 4, PR #1174 issuecomment-7569322625): pass, quotable with its limits; drop the Q8_0 limit below. Part C read later (below), audited pass with limits.

**Deviation (D-066).** The operator switched ZP-13 to the alias `c0.qwen4-35b-a3b-iq4` on card c0 (IQ4, 4-bit; the
endpoint does not report the exact GGUF variant). The planner amended the run record (bf9d2dd), froze both parts again
(part Z `freeze.json` sha256 00d9f07a…31a8, part C 96fc675c…2dbc; the Q8 freezes are kept as `*.q8-superseded.*`)
and ran command 1 (part Z `label`) itself with its own driver. That record amendment did not get a strong-model
review before the run. No bar, threshold or module changed; the row's clause "a second model is a new row" is set aside on the operator's ruling (D-066). Card c2 was never requested.

### Part Z (zones): command 1 (planner), command 2 (A205)

- Reading, exactly as `results.json` gives it. Kill: "not killed" (κ(L, agreed) 0.7629, bar 0.40). Reading:
  "the local model agrees with each cloud reader about as well as they agree with each other".
- Figures, on the 2,333 of the 2,500 paragraphs that all three readers answered (65 documents). All labels are
  LLM-built, from the local model (L), MiniMax-M3 (M) and deepseek-v4-flash (D). No expert judged any zone.
  - κ(L, M) 0.5830, 95 % interval [0.5532, 0.6075]
  - κ(L, D) 0.6193, [0.5818, 0.6485]
  - κ(M, D) 0.5974, [0.5586, 0.6293]
  - G = min(κ(L, M), κ(L, D)) − κ(M, D) = −0.0144, interval [−0.0414, 0.0139]
  - Intervals come from 2,000 document resamples (seed 91000003); none was left out.
- Beside, deciding nothing:
  - Reference: on the agreed paragraphs, the zone where M and D coincide. The local model answered 1,577 of them; 45
    it did not answer are left out.
  - κ(L, agreed) 0.7629; share of equal labels 0.8110.
  - κ(L, agreed) per kind: biology 0.786, computing 0.709, engineering 0.782, essays 0.768, physics 0.625,
    social-science 0.760, top10 0.755.
  - The 7 by 7 table of counts, local against agreed, is in `results.json`.
  - Unanswered share 0.056 (bar 0.10).
- Calls and timing:
  - 1,151 calls (one attempt line per sent request), 118 retries, 75 replies cut by length.
  - 1,033 outcome lines for 1,033 jobs.
  - In the planner's run on the IQ4 alias: 0 stops after the switch. The status file shows 5 earlier stops on the
    superseded Q8 alias, whose log was set aside.
  - 0.931 s per paragraph, 2.022 s per call.
  - First call 2026-12-09T19:21:04Z, last call 19:59:54Z.
- Hybrid CPU/GPU serving: see the limits below.
- Limits, as `results.json` gives them:
  - decided on the paragraphs all three readers answered (the planner's choice)
  - agreement between LLM readers, not correctness: no expert judged any zone; agreed labels are where two cloud
    models coincide
  - "about as well" is a margin of 0.10 in kappa, the planner's
  - one model, one prompt written for the cloud readers, one pass, one corpus; another model may read otherwise
  - the cloud readers' labels are those of 2026-12-07 and are not re-read
  - the flag of ZP-05 to ZP-12 is not recomputed on the local labels here
  - few documents per kind; percentile intervals narrower than nominal
  - the gateway serves the alias as Q8_0 GGUF with the token embeddings and the expert weights of blocks 18 to 39 on
    CPU and the rest on card c0; the planner reads D-019 as met on the operator's naming of the alias (D-063, beside
    D-062); seconds per paragraph and per call describe this hybrid configuration, not a model wholly on a GPU
- For the audit: the last limit still says "Q8_0" although the run used the IQ4 alias (the module's fixed text was
  not changed with D-066). The serving layout of the IQ4 alias is not recorded here.
- sha256:
  - `results.json` 1fd7dc71f65fc48f67b8a844b71e2d08b327718ea772b94d5dd99235b37ae283
  - `label.jsonl` (664,952 bytes) 98d1676d0c01e7204fbf089aa361456414e034bdcd31ad0f4331c13f483c40fa

### Part C (critic dependence): command 3 (planner's resume driver), command 4

- Before: `run` was started 12 times from 21:22:57Z to 23:13:07Z on 12-09; each stopped within about 1 s with
  "stopped: alias unreadable; waiting", no chat request sent. After the gateway returned the
  planner resumed in A205's tab with `.lane/crun2.sh` (same 12-stop rule plus `read` on success): attempt 1 started
  2026-12-10T04:18:45Z, `run` exited 0 at 04:22:52Z, `read` exited 0 at 04:22:53Z.
- **Audited** (D-023, strong model, supervised round 1 of 12-10): pass with limits. Quote part C without the
  `results.json` serving limit (it wrongly says Q8_0 hybrid); the IQ4 alias's offload is not known.
- Reading, exactly as `results.json` gives it: **"NOT DECIDED"**. Kill not met (92 tested, at least 30; named 0.533,
  bar 0.40). Rule B wants named at least 0.60 and named − control at least 0.30 for "DEPENDS ON ITS GROUNDS", and
  fails it below 0.40 or a difference under 0.15; named 0.533 falls between.
- Figures (92 items from 32 documents, all LLM-built; no expert judged any item):
  - named (verdict turns to "grounds not given" with the named units removed) 0.5326, 95 % interval [0.4157, 0.6410]
  - control 0.1413, [0.0723, 0.2255]
  - difference 0.3913, [0.2529, 0.5111]
  - after named: 39 grounds given, 49 not given, 4 not a claim; after control: 77, 13, 2.
  - Of 151 "grounds given" items, 50 cite only themselves (0.331); 9 left out for too few other units; 0 unanswered.
- Beside, deciding nothing: local against deepseek on the 400 labels (37 documents): raw agreement 0.7475
  [0.6971, 0.7910], κ 0.6167 [0.5393, 0.6838]. Labels: 151 grounds given, 129 not given, 120 not a claim, 0 unparsed.
- Calls: 400 label and 184 intervention requests, 0 errors, 0 stops, not at the cap; 0.370 s per call (mean, incl. a 29.3 s first call, likely the load; typical ~0.3 s).
- Limits, as `results.json` gives them: LLM-on-LLM; dependence, not correctness; one model, EP-43's cloud prompt, one
  pass, one sample of 400; calls.sent counting (D-064). Its serving limit again says "Q8_0" although the alias is
  `c0.qwen4-35b-a3b-iq4` (same fixed-text defect as part Z; for the audit).
- Carried limits, for the audit: `reading_b` compares an unrounded difference with 0.30 (F4; here 0.391, not near a
  boundary); retry of failed jobs after a stop (F5) and cap_reached (M2) did not arise (0 failed, no stop, no cap).
- sha256: `results.json` f1894b8b70091b122a1faf3744bde287e7caf6f1422200205ea9efdbb8afb80f; `labels.jsonl` (244,832
  bytes) 7af7ea679483d67330b8e16566608aeae4470ee07c1ab637c242f0def2a77418; `intervene.jsonl` (116,422 bytes)
  6bfc2557e82981c4af3acf61a9d4d9411e4567d5a59b989a115575692a01157e; freeze 96fc675c…2dbc.
