# MV-131 Part 2 Step 1 (D-174): paragraph→sentence hierarchy, 2–4 sentence sliding-window fallback, and false-announcement forced-finds test

- **Status:** frozen (blind CPU-only Step 1), waiting for independent D-034 review and merge. Zero local LLM calls (`LLAMASWAP_URL=http://127.0.0.1:9`), zero Claude API calls (`$0.00` USD spent in Step 1), zero GPU usage.
- **Provenance & caveats:** LLM-built and provisional. Two local readers (`c2.gemma-26b`, `c0.qwen3.8-27b-hq`) and one held-back cloud judge (`claude-sonnet-5-5`, D-147) on public OOD-01 text only. No person (neither expert nor operator) judged any sentence or paragraph. Agreement is not correctness. Not a gate pass. No flag, gate, or product default is changed. Private discovery (`33` documents) and locked `test_half` (`29` documents) were never opened or touched (`0` doc-ID overlap verified before freeze).
- **Row & rulings:** `MV-131` (`docs/todo-09-corpus.md`), `D-174`, `D-173`, `D-136`, `D-137`, `D-147`, `D-161`, `D-140`, `D-142`, `D-143`, `D-034`, `D-023`, `D-069`, `D-081`, `D-089`, `D-102`.
- **Code & tests:** `experiments/d174_mv131_part2_hierarchy.py` (caller: its own CLI; unwired in product code by design), `tests/test_d174_mv131_part2_hierarchy.py`.
- **Private freeze artifact:** `/work/embed-write/output/moves/mv131-part2-r313/freeze.json` (sole file in `output/moves/mv131-part2-r313/` before Step 2), SHA-256:

```text
26ade3a56fe2cfdd459547fc3bd589a56b474d0ac4a83d0fbff9d06014592f12
```

## 1. Question and scope

`MV-131` Part 1 (`D-173`, `PR #1738`) returned `candidates_for_part2` with **`9` of `16` frozen `D-161` labels** passing every paragraph-presence admission bar (`3` roles and `6` marks). Part 2 tests whether a paragraph→sentence→2–4 sentence sliding-window hierarchy with an explicit `"present_not_located"` exit (and `"two_functions"` allowed on role cases) improves localization on hard cases over both stored sentence labels (`baseline_stored`) and a no-window sentence re-read (`control_reread`), as judged blindly by held-back `claude-sonnet-5-5`, without inducing forced finds on falsely announced paragraphs.

## 2. Population, frozen slices, and isolation

Public OOD-01 multi-sentence paragraphs only (`525` paragraphs across `40` public documents from `output/moves/mv131-r313/freeze.json`), restricted strictly to the `9` admitted `D-173` labels:

| Quantity | Value |
| --- | --- |
| Admitted `D-173` labels | `9` (`3` roles + `6` marks) |
| Public OOD-01 documents covered | `40` |
| **Slice A (`hard_cases`)** — `para_both_yes` and (`sent_both_yes == 0` OR `sent_disagree > 0`), capped at `25`/label (`level_mismatch` prioritized first) | `207` pairs (`160` level mismatch + `47` sentence disagreement) |
| **Slice B (`false_announcements`)** — `para_both_no` and `sent_any_yes == 0`, sampled at `15`/label, wrongly announced as holding $L$ | `135` pairs |
| Combined blind `hierarchy_window` pool (Slice A + Slice B interleaved, `seed=131205`) | `342` pairs |
| Local `10 %` repeat slice (`seed=131203`) | `21` (Slice A) + `14` (Slice B) = `35` pairs |
| Held-back Sonnet repeat stability slice (`seed=131204`) | `30` repeated Slice A pairs |
| Synthetic rule-check suite (invented multi-sentence paragraphs, zero corpus text) | `16` cases (single-sentence, 2–4 sentence windows, `"two_functions"` role, and `4` false-announcement `"present_not_located"` cases) |

### Per-label frozen slice breakdown

| Label | Task | Slice A avail (mismatch / disagree) | Slice A selected (mismatch / disagree) | Slice B avail | Slice B selected |
| --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` | `roles` | `3` / `6` | `9` (`3` / `6`) | `442` | `15` |
| `compare_or_contrast` | `roles` | `51` / `22` | `25` (`25` / `0`) | `339` | `15` |
| `report_finding_or_observation` | `roles` | `37` / `47` | `25` (`25` / `0`) | `248` | `15` |
| `hedged` | `marks` | `16` / `12` | `25` (`16` / `9`) | `387` | `15` |
| `cites_source` | `marks` | `5` / `18` | `23` (`5` / `18`) | `344` | `15` |
| `evaluative` | `marks` | `26` / `46` | `25` (`25` / `0`) | `302` | `15` |
| `comparative_or_contrastive` | `marks` | `67` / `37` | `25` (`25` / `0`) | `256` | `15` |
| `causal_or_explanatory` | `marks` | `11` / `71` | `25` (`11` / `14`) | `192` | `15` |
| `states_own_conclusion` | `marks` | `32` / `77` | `25` (`25` / `0`) | `201` | `15` |
| **Total** | | `248` / `336` | **`207`** (`160` / `47`) | | **`135`** |

- **Isolation guard (verified before freeze):** `29` locked `test_half` doc IDs checked (`0` overlap), `33` private discovery doc IDs checked (`0` overlap), `7` MV-33 doc IDs checked (`0` overlap). Zero corpus sentences (`>= 4` words) appear in prompt headers or synthetic rule-check cases.
- **Pinned inputs (`8` files in `freeze.json`):** `sections.jsonl`, `table-public.jsonl`, Part 1 `freeze.json` (`41e6fad8…`), Part 1 `results.json` (`1aaa43e3…`), and all four Part 1 `main-*.jsonl` journals.
- **Pinned code modules:** `22` experiment/service Python files SHA-256 pinned in `freeze.json` (including `d174_mv131_part2_hierarchy.py`, `d173_mv131_paragraph_presence.py`, `d147_claude_judge.py`, `d138_outside_judges.py`, and `service/network_guard.py`).
- **Pinned prompt & check hashes (`7`):**
  - `control_role_template`: `9777df38d14293e3189f75513e0a15e3a48cc68d969e5445465da5c2e13d10be`
  - `control_mark_template`: `55506453b174de34fae8953c68ddccb94aec21686a130b72c3523661dd07750a`
  - `hierarchy_role_template`: `61d8519cca8a24073c590e694206fbb9d262ff73466423cd9b3d52b1b78d566b`
  - `hierarchy_mark_template`: `00c0f7da2556d9e83cb96f6f86e08ad99e894812af88d3fae06f8f0cbc9a82ac`
  - `judge_role_template`: `b982b3cd26bc7151d8d9c10c9989aecf4783630329242bdc2ccfa63efb80d619`
  - `judge_mark_template`: `56cb1a94acc7156d51255a4790dc115acfd036df36f1e6009531c7d56f40b4f0`
  - `check_cases`: `19f71366596e69c231a1158c0fa29ed9065e83349e37dec9037b25fab63f1209`

## 3. Arms, validity bars, admission gate, and exhaustive outcomes (D-174)

### Local arms (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`, D-142, `$0.00` USD)

1. `baseline_stored`: extracted from `table-public.jsonl` (zero LLM calls).
2. `control_reread`: re-asks each local reader on Slice A sentences independently without announcing paragraph presence and without a multi-sentence window.
3. `hierarchy_window`: runs blind on interleaved Slice A + Slice B (identical prompt format); locates single sentence(s), else widens dynamically to the smallest contiguous `2`, `3`, or `4` sentence window inside the paragraph, else returns `"present_not_located"` (`sentences: []`, never forcing a sentence); `"two_functions": true` is allowed on role cases only.

- **Local validity bars (per reader, exact unrounded fractions, D-140/D-143):** main answered `>= 0.95`, repeat answered twice `>= 0.95`, repeat match `>= 0.90`, synthetic check accuracy `>= 0.85`; at most **one** repair pass per reader.

### Held-back judge (`claude-sonnet-5-5`, D-147 shared ledger)

- Refuses any model id other than `claude-sonnet-5-5`.
- Enforces `PublicTextGuard` (D-145/D-146/D-147 private-text guard) BEFORE any money reservation or network call.
- Enforces BOTH per-run cap `<= 25.00` USD and shared D-147 key total cap `<= 100.00` USD before every request in `/work/embed-write/output/claude-judge/ledger.jsonl`.
- **Admission gate (`check-judge`):** `>= 15/16` parsed trial replies, `>= 0.85` synthetic check accuracy (`16` cases), and `>= 0.85` repeat match on `30` repeated Slice A pairs. Only if admitted does `read-judge` blindly localize Slice A.

### Sonnet token & USD estimate (from `freeze.json`, pricing looked up `2026-12-19`)

| Quantity | Value |
| --- | --- |
| Judge model | `claude-sonnet-5-5` (`$2.00`/M input, `$2.50`/M cache write, `$0.10`/M cache hit, `$10.00`/M output) |
| Planned calls | `76` admission (`16` synthetic + `30 × 2` repeat) + `207` blind Slice A = `283` calls |
| Total prompt bytes | `1,116,228` bytes |
| Estimated tokens | `446,492` input tokens (`0.40` tok/byte) + `13,584` output tokens (`48` tok/call) |
| Estimated USD | **`$1.0288` USD** (worst-case reservation bound: `$4.4207` USD) |
| Per-run cap | `$25.00` USD (`fits_per_run_cap: true`) |
| Shared D-147 key balance at freeze | `$22.939746` spent of `$100.00` (`$77.060254` remaining; `fits_key_total_cap: true`) |

### Decision bars & exhaustive outcomes (`2,000` whole-document stratified bootstrap draws, unrounded)

- **Forced-finds safety bar (Slice B):** forced-find rate `<= 0.15` AND upper `95 %` CI `<= 0.25` for **each** local reader (`gemma` and `qwen`).
- **Hard-case gain bar (Slice A, judged by held-back Sonnet):** `hierarchy_window` beats BOTH `baseline_stored` AND `control_reread` on Sonnet-judged localization match rate by `>= +0.05` with lower `95 %` CI `> 0.00`.
- **Exhaustive outcomes (`5`):**
  1. `hierarchy_helps`: local validity holds, forced-finds safety holds for both readers, Sonnet is admitted and answers `>= 95 %` of Slice A, and `hierarchy_window` beats both `baseline_stored` and `control_reread` by `>= +0.05` with lower `95 %` CI `> 0.00`.
  2. `hierarchy_unsafe_forced_finds`: local validity holds, but at least one local reader fails the Slice B forced-finds safety bar.
  3. `no_gain_over_control`: local validity holds, forced-finds safety holds, Sonnet is admitted and valid, but `hierarchy_window` fails the gain bar against `baseline_stored` or `control_reread`.
  4. `judge_not_admitted`: local validity holds and forced-finds safety holds, but `claude-sonnet-5-5` fails its MV-131 admission gate.
  5. `not_measured`: at least one local reader fails D-140/D-143 validity after at most one repair pass, or an admitted judge leaves `>= 5 %` of Slice A unanswered.

## 4. Step 2 commands (run only after independent D-034 review and merge)

Per local reader: `16` synthetic check + `207` control + `21` control repeat + `342` blind hierarchy + `35` hierarchy repeat = `621` local requests. Include an in-lease `600s` cold-load warmup call before `check-local`, run `c2.gemma-26b` and `c0.qwen3.8-27b-hq` in parallel under separate `gq` leases, and unload each model under D-089 after its last stage.

```bash
# 1. Verify freeze before any GPU or cloud call
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-131 Part 2 verify-freeze" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d174_mv131_part2_hierarchy verify-freeze

# 2a. Gemma (c2): in-lease 600s cold-load warmup + check-local + read-local
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 40m -n "embed-write MV-131 Part 2 read gemma" -- bash -c '
  set -euo pipefail
  export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 600 -K - -H "Content-Type: application/json" \
      -d "{\"model\":\"$GQ_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1}" \
      "$LLAMASWAP_URL/v1/chat/completions" >/dev/null
  PY=/work/embed-write/.venv/bin/python
  $PY -m experiments.d174_mv131_part2_hierarchy check-local --reader gemma --model "$GQ_MODEL"
  $PY -m experiments.d174_mv131_part2_hierarchy read-local --reader gemma --model "$GQ_MODEL"
'

# 2b. Qwen (c0): in-lease 600s cold-load warmup + check-local + read-local (run in parallel with Gemma)
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 90m -n "embed-write MV-131 Part 2 read qwen" -- bash -c '
  set -euo pipefail
  export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 600 -K - -H "Content-Type: application/json" \
      -d "{\"model\":\"$GQ_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":1}" \
      "$LLAMASWAP_URL/v1/chat/completions" >/dev/null
  PY=/work/embed-write/.venv/bin/python
  $PY -m experiments.d174_mv131_part2_hierarchy check-local --reader qwen --model "$GQ_MODEL"
  $PY -m experiments.d174_mv131_part2_hierarchy read-local --reader qwen --model "$GQ_MODEL"
'

# 2c. Optional single local repair pass (at most once per reader, only if needed)
# /work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 20m -n "embed-write MV-131 Part 2 repair gemma" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d174_mv131_part2_hierarchy repair-local --reader gemma --model "$GQ_MODEL"'
# /work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 45m -n "embed-write MV-131 Part 2 repair qwen" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d174_mv131_part2_hierarchy repair-local --reader qwen --model "$GQ_MODEL"'

# 2d. Unload local models after last stage (D-089)
/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-131 Part 2 gemma unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b

/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-131 Part 2 qwen unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq

# 3. Step 2b: Held-back Claude Sonnet 5.5 admission gate + blind Slice A judging (D-147 ledger)
PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d174_mv131_part2_hierarchy check-judge --allow-cloud --model claude-sonnet-5-5
PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d174_mv131_part2_hierarchy read-judge --allow-cloud --model claude-sonnet-5-5

# 4. Score (CPU-only)
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-131 Part 2 score" -- env PYTHONPATH=. LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d174_mv131_part2_hierarchy score
```
