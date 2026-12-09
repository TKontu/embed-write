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
- Tests: 6 added in part C, 1 in part Z; 4 of the part C tests fail reliably at 865a36f, a fifth by timing.
- Refrozen: part C only, `63f4bf89…d92e`. Part Z `e22dbad1…cd512` byte-identical. Record still unconfirmed.
