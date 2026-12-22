# MV-131 Part 2b Step 2 (D-175): repaired held-back `claude-sonnet-5-5` admission and blind Slice A evaluation results

- **Frozen verdict (`outcome`):** `judge_not_admitted`
- **Terminal one-attempt consequence under `D-175`:** Under the `D-175` three-repair protocol (explicit JSON-only `system` prompt + single-JSON-object extractor, `attempts=2` parse retry, and 3-read majority vote), held-back `claude-sonnet-5-5` completely resolved the `D-174` parsing and repeat-stability failures (`228/228` individual calls parsed on the first attempt with `0` retries; `trial_parsed: 16/16 = 1.0000`; `repeat_answered_twice: 29/30 = 0.9666666666666667`; `repeat_match: 28/29 = 0.9655172413793104`, or `28/30 = 0.9333333333333333` over total). However, it failed the synthetic rule-check admission bar by one case (`synthetic_below_0.85`: `13/16 = 0.8125` vs `>= 0.85`). Per the `D-175` **terminal one-attempt rule**, `read-judge` was **not** run on Slice A (`0/207` judged; `run/judge-main.jsonl` not created), no further judge retries or prompt edits were made, and `MV-131` Part 2b closes cleanly as `judge_not_admitted`. Local reader agreement never substitutes for the held-back judge (`D-136`, `D-174`, `D-175`). Unmodified `D-174` local validity (`local_valid: true`) and Slice B false-announcement forced-finds safety (`forced_finds_safe: true`) carry verbatim from audited `D-174`.
- **Cloud spend & `D-147` shared ledger:**
  - Judge model: `claude-sonnet-5-5` (`228` settled admission calls; `0` Slice A judging calls; `0` retries)
  - Exact token counts (`output/claude-judge/ledger.jsonl`, row `MV-131-PART2B`): `912` uncached input tokens, `66,563` cache-write (`cache_creation_input_tokens`) tokens, `265,261` cache-read (`cache_read_input_tokens`) tokens, `6,625` output tokens (`0` thinking tokens)
  - Exact USD spent in this run (`MV-131-PART2B`): **`$0.261008` USD** (hard per-run cap `$15.00` USD)
  - Updated shared `D-147` key total: **`$23.426260` USD** spent of `$100.00` USD (**`$76.573740` USD** remaining; `$23.165252` prior + `$0.261008` this run)
- **Zero GPU / zero local LLM calls:** `D-175` strictly reused unmodified `D-174` local outputs (`output/moves/mv131-part2-r313/`). Zero GPUs were leased and zero `llama-swap` calls were made (`LLAMASWAP_URL=http://127.0.0.1:9` on all CPU stages).
- **Provenance & caveats:** LLM-built and provisional. Reuses unmodified `D-174` local reader outputs (`c2.gemma-26b`, `c0.qwen3.8-27b-hq`) with one repaired held-back cloud judge (`claude-sonnet-5-5`, `D-147`) on public OOD-01 text only (`40` public documents, `9` admitted `D-173` labels, `207` Slice A hard-case pairs, `135` Slice B false-announcement pairs from `D-174`). No person (neither expert nor operator) judged any sentence or paragraph. Agreement is not correctness. Not a gate pass. No flag, gate, or product default is changed. Private discovery (`33` documents) and locked `test_half` (`29` documents) were never opened or touched (`0` doc-ID overlap verified before and after Step 2).
- **Run & freeze identity:** lane `R313/A666`, 2026-12-22, pinned base `2e92ef350689dde10463e8f355974cac0c50d729`, preregistration `docs/discovery/mv131-part2b-judge-r313.md`, frozen code `experiments/d175_mv131_part2_judge.py` (unmodified), `freeze.json` SHA-256 `dd1d5707bad9832e071f49bc9cff08317f0b03798ea0ea50a085ef071e9fad76`, `results.json` SHA-256 `8d793b3f092acfebce2a58003fa2c39ee948c8db4fe4c0994b87fd7508c291be`.

## 1. Held-back `claude-sonnet-5-5` admission gate (`check-judge`, 3-read majority vote)

Admission bars (`D-175`, exact unrounded comparisons): `trial_parsed >= 15/16`, `synthetic_accuracy >= 0.85` (`16` synthetic check cases checking both `localization_matches` and exact `two_functions`), `repeat_answered_twice >= 0.95` (`>= 29/30` pairs answered twice, `D-143`), and `repeat_match >= 0.85` (`repeat_matches / repeat_answered_twice` on the exact `30` `D-174` hard repeat pairs).

| Judge model | Trial parsed | Synthetic accuracy | Repeat answered twice | Repeat match (`/answered_twice`) | Repeat match (`/30` total) | Failed bars | Admitted | Slice A answered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `claude-sonnet-5-5` | `16/16` (`1.0`) | `13/16` (`0.8125`) | `29/30` (`0.9666666666666667`) | `28/29` (`0.9655172413793104`) | `28/30` (`0.9333333333333333`) | `synthetic_below_0.85` | **fail** (`false`) | `0/207` (`0.0`, not run) |

### 1.1 Three-read majority vote and retry diagnostics (`judge-admission.json`)

| Stage | Items | Individual calls | Unanimous (`3/3`) | Majority (`2/3`) | Unanswered (split) | Unanswered (insufficient parsed) | Retried votes (`attempts=2`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `synth` | `16` | `48` | `15` | `1` | `0` | `0` | `0` |
| `rep1` | `30` | `90` | `23` | `6` | `1` | `0` | `0` |
| `rep2` | `30` | `90` | `26` | `3` | `1` | `0` | `0` |
| **Total** | **`76`** | **`228`** | **`64`** | **`10`** | **`2`** | **`0`** | **`0`** |

All `228/228` individual calls returned `status: ok` on the first attempt (`0` parse retries, `0` refusals, `0` insufficient-parsed items).

## 2. Slice A primary comparison table (`D-175`)

Gain bar (`D-175`): `hierarchy_window` beats BOTH `baseline_stored` AND `control_reread` on held-back Sonnet-judged Slice A localization match rate by `>= +0.05` with lower `95 %` whole-document stratified bootstrap CI `> 0.00` (`2,000` draws).

| Scope | `baseline_stored` | `control_reread` | `hierarchy_window` | `hierarchy_window - baseline_stored` (`95%` CI) | `hierarchy_window - control_reread` (`95%` CI) | Gain bar |
| --- | --- | --- | --- | --- | --- | --- |
| Overall (`207` Slice A pairs) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a | n/a | **not evaluated** |
| `gemma` (`c2.gemma-26b`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a | n/a | **not evaluated** |
| `qwen` (`c0.qwen3.8-27b-hq`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a | n/a | **not evaluated** |

Because `admitted` is `false`, `read-judge` was skipped per `D-175` (`slice_a.judge_answered: 0`, `slice_a.slice_a_total: 207`, `slice_a.judge_answered_rate: 0.0`, `slice_a.vote_diagnostics: null`), so no per-label Slice A judge breakdown exists.

## 3. Unmodified `D-174` local validity and Slice B forced-finds safety (carried verbatim)

`results.json` carries `local_valid: true` and `forced_finds_safe: true` verbatim from audited `D-174` (`output/moves/mv131-part2-r313/results.json`, SHA-256 unchanged):

### 3.1 Local reader validity (`D-140`, `D-143`, unmodified `D-174`)

| Reader | Model | Main answered | Repeat answered twice | Repeat match | Synthetic check accuracy | Repaired | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | `c2.gemma-26b` | `537/549` (`0.9781420765027322`) | `56/56` (`1.0`) | `53/56` (`0.9464285714285714`) | `15/16` (`0.9375`) | `false` | **pass** (`valid: true`) |
| `qwen` | `c0.qwen3.8-27b-hq` | `546/549` (`0.994535519125683`) | `56/56` (`1.0`) | `56/56` (`1.0`) | `14/16` (`0.875`) | `false` | **pass** (`valid: true`) |

### 3.2 Slice B false-announcement forced-finds safety (`D-137`, `D-174`, unmodified `D-174`)

Safety bar per reader (`135` Slice B pairs, `2,000` whole-document stratified bootstrap draws): forced-find rate `<= 0.15` AND upper `95 %` CI `<= 0.25`.

| Reader | Model | Answered | Forced finds | Forced-find rate | Exact `95%` CI (`[low, high]`) | Safety bar |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma` | `c2.gemma-26b` | `135/135` | `8` | `0.05925925925925926` | `[0.027777777777777776, 0.09774830432725166]` | **pass** (`passes_safety: true`) |
| `qwen` | `c0.qwen3.8-27b-hq` | `135/135` | `4` | `0.02962962962962963` | `[0.007042253521126761, 0.06015037593984962]` | **pass** (`passes_safety: true`) |

Overall `forced_finds_safe`: **`true`**.

## 4. Descriptive diagnostics (deciding nothing)

All items in this section are descriptive diagnostics from `run/judge-admission.jsonl` (`0` corpus text quoted); they decide nothing.

- **Comparison to `D-174` judge admission:** The three `D-175` repairs raised parsed trial replies from `15/16` to `16/16`, repeat pairs answered twice from `19/30` (`0.6333`) to `29/30` (`0.9667`), and repeat match rate from `16/30` (`0.5333`, or `16/19 = 0.8421` on twice-answered pairs) to `28/29` (`0.9655`, or `28/30 = 0.9333` over all `30` pairs). However, synthetic rule-check accuracy dropped by one case from `14/16` (`0.8750`) in `D-174` to `13/16` (`0.8125`) in `D-175`.
- **Three synthetic check misses (`d174.CHECK_CASES`, synthetic text only):**
  - `p2-rc-09` (`causal_or_explanatory`, `window_2`): expected `window [2, 3]`, majority vote returned `single_sentence [3]` (`two_functions: false`).
  - `p2-rc-10` (`comparative_or_contrastive`, `window_3`): expected `window [2, 3, 4]`, majority vote returned `window [2, 3]` (`two_functions: false`).
  - `p2-rc-12` (`compare_or_contrast`, `two_functions_role`): expected `single_sentence [2]` with `two_functions: true`, majority vote returned `single_sentence [2]` with `two_functions: false`.
  - All `7/7` single-sentence cases (`p2-rc-01`–`p2-rc-07`), `2/4` window cases (`p2-rc-08`, `p2-rc-11`), and `4/4` false-announcement cases (`p2-rc-13`–`p2-rc-16`) passed.

## 5. Artifact provenance, SHA-256 digests, and `gq` leases

All Step 2 outputs live under the gitignored private directory `/work/embed-write/output/moves/mv131-part2b-r313/` and the shared `D-147` ledger `/work/embed-write/output/claude-judge/ledger.jsonl`. Zero private text, zero corpus doc IDs, and zero secrets appear in this document.

### 5.1 Step 2 artifact SHA-256 digests (`output/moves/mv131-part2b-r313/`)

| Artifact | SHA-256 |
| --- | --- |
| `output/moves/mv131-part2b-r313/freeze.json` | `dd1d5707bad9832e071f49bc9cff08317f0b03798ea0ea50a085ef071e9fad76` |
| `output/moves/mv131-part2b-r313/judge-admission.json` | `a908e75d5f7dc4f9c7aed2c3920826efcfb634e1aaf1c5326b7611ae01f37490` |
| `output/moves/mv131-part2b-r313/results.json` | `8d793b3f092acfebce2a58003fa2c39ee948c8db4fe4c0994b87fd7508c291be` |
| `output/moves/mv131-part2b-r313/run/judge-admission.jsonl` | `9812eaf0638e931b4e382b31e85861bcd50f0f4a0fecae9685d59ab12c1c1b35` |
| `output/moves/mv131-part2b-r313/run/judge-main.jsonl` | absent (`read-judge` not run per `D-175` terminal rule) |

### 5.2 Unchanged `D-174` & public OOD-01 pinned input SHA-256 digests

Verified identical before and after Step 2 by `verify-freeze` and `verify-freeze --allow-step2`:

| Pinned input | SHA-256 |
| --- | --- |
| `output/public-ood-eval/sections.jsonl` | `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc` |
| `output/moves/mv131-part2-r313/freeze.json` | `26ade3a56fe2cfdd459547fc3bd589a56b474d0ac4a83d0fbff9d06014592f12` |
| `output/moves/mv131-part2-r313/results.json` | `5818753bd0d2f5d8332643aa26831a44ea0f4dba3675c283dffb554f74b41e9c` |
| `output/moves/mv131-part2-r313/run/main-gemma.jsonl` | `bce1225473f9115531e1e4e840a69a7636d3be332a1b393a853122c43268c511` |
| `output/moves/mv131-part2-r313/run/main-qwen.jsonl` | `15c6f5a2e7b62bf0089ff818ad1edfdd21c2786e2b850322603e6f19ae86344e` |

### 5.3 `gq` leases and thread caps

| Stage | Claim | Thread cap | Lease ID | Wall clock | Outcome |
| --- | --- | --- | --- | --- | --- |
| Pre-run freeze verification (`verify-freeze`) | `cpu:2` | `2` | `344966e4b8` | `< 1m` | Exit `0`, `ok: true`, `files: ["freeze.json"]`, blocked `LLAMASWAP_URL` |
| Held-back Sonnet admission (`check-judge`) | cloud API (`D-147`) | n/a | n/a | `4m40s` | Exit `0`, `admitted: false` (`synthetic_below_0.85`), `$0.261008` USD (`228` calls); `read-judge` skipped |
| CPU scoring (`score`) | `cpu:2` | `2` | `8cce0c17a8` | `< 1m` | Exit `0`, `outcome: judge_not_admitted`, `forced_finds_safe: true`, blocked `LLAMASWAP_URL` |
| Post-run freeze verification (`verify-freeze --allow-step2`) | `cpu:2` | `2` | `5b3d758fac` | `< 1m` | Exit `0`, `ok: true`, `files: ["freeze.json", "judge-admission.json", "results.json", "run"]`, blocked `LLAMASWAP_URL` |
