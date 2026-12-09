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
