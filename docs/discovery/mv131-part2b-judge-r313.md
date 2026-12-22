# MV-131 Part 2b Step 1 (D-175): one repaired held-back `claude-sonnet-5-5` judge admission and blind Slice A evaluation reusing unmodified `D-174` local outputs

- **Status:** frozen (blind CPU-only Step 1), waiting for independent D-034 review and merge. Zero local LLM calls (`LLAMASWAP_URL=http://127.0.0.1:9`), zero Claude API calls (`$0.00` USD spent in Step 1), zero GPU usage.
- **Terminal one-attempt rule (`D-175`):** this is the **one and only** judge repair attempt for `MV-131` Part 2. If `claude-sonnet-5-5` still fails admission under `D-175`, `MV-131` closes as `judge_not_admitted` with no further judge retries.
- **Provenance & caveats:** LLM-built and provisional. Reuses unmodified `D-174` local reader outputs (`c2.gemma-26b`, `c0.qwen3.8-27b-hq`) with one repaired held-back cloud judge (`claude-sonnet-5-5`, D-147) on public OOD-01 text only (`40` public documents, `207` Slice A hard-case pairs). No person (neither expert nor operator) judged any sentence or paragraph. Agreement is not correctness. Not a gate pass. No flag, gate, or product default is changed. Private discovery (`33` documents) and locked `test_half` (`29` documents) were never opened or touched (`0` doc-ID overlap verified before freeze).
- **Row & rulings:** `MV-131` (`docs/todo-09-corpus.md`), `D-175`, `D-174`, `D-173`, `D-147`, `D-143`, `D-139`, `D-136`, `D-137`, `D-034`, `D-023`, `D-069`, `D-081`.
- **Code & tests:** `experiments/d175_mv131_part2_judge.py` (caller: its own CLI; unwired in product code by design), `tests/test_d175_mv131_part2_judge.py`.
- **Private freeze artifact:** `/work/embed-write/output/moves/mv131-part2b-r313/freeze.json` (sole file in `output/moves/mv131-part2b-r313/` before Step 2; `gq` lease `d98e3ac451`, `cpu:2`, thread caps `2`), SHA-256:

```text
dd1d5707bad9832e071f49bc9cff08317f0b03798ea0ea50a085ef071e9fad76
```

## 1. Disclosure of `D-174` `judge_not_admitted` cause and `D-175` three repairs

In `MV-131` Part 2 Step 2 (`D-174`, `PR #1741`, `R313/A663`, merged `07dcbcff`), both local readers (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`) passed all four `D-140`/`D-143` local validity bars on the first pass (`0` repairs) and passed the Slice B false-announcement forced-finds safety bar (`forced_finds_safe: true`: `gemma` `8/135 = 0.0593 [0.0278, 0.0977]`, `qwen` `4/135 = 0.0296 [0.0070, 0.0602]`). However, held-back `claude-sonnet-5-5` failed its MV-131 admission gate solely on repeat stability (`repeat_below_0.85`: `19/30` pairs answered twice, `16/30 = 0.5333` repeat match; synthetic accuracy passed at `14/16 = 0.8750`; `$0.225506` USD spent), so `read-judge` was never run (`0/207` Slice A pairs judged).

Read-only audit of `output/moves/mv131-part2-r313/run/judge-admission.jsonl` (`0` Slice A calls seen) identified three technical causes in `experiments/d174_mv131_part2_hierarchy.py`:

1. `_strip_json` required a `fullmatch` bare or fenced JSON object with no `system` prompt, so any prose surrounding valid JSON failed parsing (`21` HTTP `200` replies with `88`–`408` output tokens were discarded as unanswered).
2. `check_judge` never retried on parse failure despite declaring `attempts=2`.
3. Single-read calls at `claude-sonnet-5-5`'s fixed `temperature=1` (`thinking: {'type': 'between_tools'}`, D-147) yielded only `16/19 = 0.8421` repeat match even on twice-parsed pairs, whereas `MV-133` (`D-147`) used **3-read majority vote** and achieved `57/60 = 0.95` repeat stability on the same model.

`D-175` authorizes **exactly three technical repairs for the judge call ONLY**, in a separate module (`experiments/d175_mv131_part2_judge.py`) and separate output directory (`/work/embed-write/output/moves/mv131-part2b-r313/`), reusing unmodified `D-174` local outputs verbatim with zero GPU re-runs and zero edits to `D-174`:

1. **Explicit Anthropic `system` prompt + single-JSON-object extractor:** pass `JUDGE_SYSTEM_PROMPT` enforcing JSON-only output with zero prose or markdown commentary, and parse replies with `extract_single_json_object(text)` + `parse_hierarchy_reply_d175(...)` accepting bare JSON, a single fenced JSON block, or a single unambiguous top-level `{...}` JSON object surrounded by prose — while strictly refusing multiple JSON objects, extra keys, non-contiguous windows, invalid sentence bounds, or `"two_functions": true` on marks.
2. **Parse-failure retry (`attempts=2`):** honor `attempts=2` per individual call on parse failure (at most `1` retry per single read; stops immediately on refusal).
3. **3-read majority vote per judge item (`D-139`/`D-147` `MV-133` protocol):** each item (`16` synthetic + `30 × 2` repeat + `207` Slice A if admitted) runs `3` independent calls (`vote=0,1,2`), each recorded immediately in the JSONL journal (`run/judge-admission.jsonl`, `run/judge-main.jsonl`) for clean resume on HTTP `429`/`529`; the canonical localization key `(status, tuple(sentences), two_functions)` with `>= 2` of `3` votes wins, otherwise the item is `unanswered`.

## 2. Pinned `D-174` artifacts, population, and isolation

Every `D-174` artifact and input is SHA-256 pinned in `freeze.json`, and `freeze` / `verify-freeze` assert that `D-174` `results.json` has `local_valid == true`, `forced_finds_safe == true`, and `slice_a.judge_answered == 0`:

| Pinned input | SHA-256 |
| --- | --- |
| `output/public-ood-eval/sections.jsonl` | `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc` |
| `output/moves/mv131-part2-r313/freeze.json` | `26ade3a56fe2cfdd459547fc3bd589a56b474d0ac4a83d0fbff9d06014592f12` |
| `output/moves/mv131-part2-r313/results.json` | `5818753bd0d2f5d8332643aa26831a44ea0f4dba3675c283dffb554f74b41e9c` |
| `output/moves/mv131-part2-r313/run/main-gemma.jsonl` | `bce1225473f9115531e1e4e840a69a7636d3be332a1b393a853122c43268c511` |
| `output/moves/mv131-part2-r313/run/main-qwen.jsonl` | `15c6f5a2e7b62bf0089ff818ad1edfdd21c2786e2b850322603e6f19ae86344e` |

- **Population (identical to `D-174`):** `207` Slice A hard-case `(paragraph, label)` pairs across `40` public OOD-01 documents (`9` admitted `D-173` labels), `30` exact `D-174` repeat pairs (`judge_repeat_a_indices`), and `16` synthetic check cases (`d174.CHECK_CASES`, zero corpus text).
- **Isolation guard (verified before freeze):** `29` locked `test_half` doc IDs checked (`0` overlap), `33` private discovery doc IDs checked (`0` overlap), `7` MV-33 doc IDs checked (`0` overlap). Zero corpus sentences (`>= 4` words) appear in prompt headers or synthetic check cases. `PublicTextGuard` runs before every ledger reservation and network request.
- **Pinned code modules:** `23` Python files SHA-256 pinned in `freeze.json` (all `22` `D-174` modules plus `experiments/d175_mv131_part2_judge.py`).
- **Pinned prompt & check hashes (`4`):**
  - `judge_system_prompt`: `fd5ceefd3725051cc1e646f1c9f8e59896b44f268e0bb5dbf5cf23a60ae6edfc`
  - `judge_role_template`: `b982b3cd26bc7151d8d9c10c9989aecf4783630329242bdc2ccfa63efb80d619` (unchanged from `D-174`)
  - `judge_mark_template`: `56cb1a94acc7156d51255a4790dc115acfd036df36f1e6009531c7d56f40b4f0` (unchanged from `D-174`)
  - `check_cases`: `19f71366596e69c231a1158c0fa29ed9065e83349e37dec9037b25fab63f1209` (unchanged from `D-174`)

## 3. Deterministic Sonnet token & USD estimate vs `D-147` shared ledger

Model: `claude-sonnet-5-5` ONLY (any other model id is refused). Shared ledger: `/work/embed-write/output/claude-judge/ledger.jsonl` under row `MV-131-PART2B`. Pricing looked up `2026-12-19` (`$2.00`/M input, `$2.50`/M cache write, `$0.10`/M cache hit, `$10.00`/M output).

| Quantity | Value |
| --- | --- |
| Nominal admission calls (`16` synthetic + `30 × 2` repeat = `76` items × `3` votes) | `228` calls |
| Nominal Slice A calls (`207` items × `3` votes, only if admitted) | `621` calls |
| Total nominal calls (`1` attempt/vote) / max with `attempts=2` retries | `849` / `1,698` calls |
| Total prompt bytes (nominal, including `JUDGE_SYSTEM_PROMPT`) | `3,559,236` bytes |
| Estimated tokens (nominal: `0.40` tok/byte input, `48` tok/call output) | `1,423,695` input + `40,752` output |
| **Mean estimated USD (uncached)** | **`$3.2549` USD** |
| **Mean estimated USD (with 5-min ephemeral cache on votes 1 & 2)** | **`$1.6888` USD** |
| **Worst-case nominal reservation bound** (`849` calls, `1` tok/byte cache-write + `512` max_tokens) | **`$13.7883` USD** (`fits_per_run_cap_worst_nominal: true`) |
| Worst-case with 100% parse retries (`1,698` calls) | `$27.5767` USD (hard per-run cap stops at `$15.00` USD) |
| Hard per-run cap (`MV-131-PART2B`) | **`$15.00` USD** (`fits_per_run_cap: true`) |
| Shared `D-147` key balance at freeze | `$23.165252` spent of `$100.00` (**`$76.834748` remaining**; `fits_key_total_cap: true`) |

## 4. Admission bars, Slice A gain bar, and exhaustive outcomes (`D-175`)

All comparisons are exact and unrounded (`Fraction` for proportions, `float` for `2,000`-draw whole-document stratified bootstrap CIs):

- **Admission gate (`check-judge`, 3-read majority vote per item):**
  - `trial_parsed >= 15/16`
  - `synthetic_accuracy >= 0.85` (`16` synthetic cases, checking both `localization_matches` and exact `two_functions`)
  - `repeat_answered_twice >= 0.95` (`>= 29/30` pairs answered twice, `D-143`)
  - `repeat_match >= 0.85` on the exact same `30` `D-174` hard pairs (`repeat_matches / repeat_answered_twice` once `repeat_answered_twice >= 0.95`).
  - `read-judge` refuses unless `judge-admission.json` exists and has `admitted: true`.
- **Slice A primary gain bar (`score`):**
  - Reuses unmodified `D-174` `baseline_stored`, `control_reread`, `hierarchy_window` local outputs and `forced_finds_safe: true` verbatim.
  - `hierarchy_window` beats BOTH `baseline_stored` AND `control_reread` on Sonnet-judged Slice A localization match rate by `>= +0.05` with lower `95 %` whole-document stratified bootstrap CI `> 0.00` (`2,000` draws).
- **Exhaustive outcomes (`4`):**
  1. `hierarchy_helps`: repaired `claude-sonnet-5-5` passes admission, answers `>= 95 %` of Slice A via 3-read majority vote, and `hierarchy_window` beats both `baseline_stored` and `control_reread` by `>= +0.05` with lower `95 %` CI `> 0.00`.
  2. `no_gain_over_control`: repaired `claude-sonnet-5-5` passes admission and answers `>= 95 %` of Slice A, but `hierarchy_window` fails the gain bar against `baseline_stored` or `control_reread`.
  3. `judge_not_admitted`: repaired `claude-sonnet-5-5` fails its MV-131 Part 2b admission gate (`trial < 15/16`, `synthetic < 0.85`, `repeat_answered_twice < 0.95`, or `repeat_match < 0.85`). Terminal stop under `D-175`.
  4. `not_measured`: admitted `claude-sonnet-5-5` leaves `>= 5 %` of Slice A unanswered under 3-read majority vote.

## 5. Step 2 commands (run only after independent D-034 review and merge)

```bash
# 1. Verify freeze before any cloud API call (CPU-only, blocked local sockets)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-131 Part 2b verify-freeze" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d175_mv131_part2_judge verify-freeze

# 2. Held-back Claude Sonnet 5.5 admission gate (resumable on HTTP 429/529)
PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d175_mv131_part2_judge check-judge --allow-cloud --model claude-sonnet-5-5

# 3. Blind Slice A judging (run ONLY if judge-admission.json shows admitted: true; resumable)
PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d175_mv131_part2_judge read-judge --allow-cloud --model claude-sonnet-5-5

# 4. Score against unmodified D-174 local outputs (CPU-only, blocked local sockets)
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-131 Part 2b score" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d175_mv131_part2_judge score

# 5. Post-run freeze verification (CPU-only, blocked local sockets)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-131 Part 2b verify-freeze post" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d175_mv131_part2_judge verify-freeze --allow-step2
```
