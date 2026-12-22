# MV-131 Part 2 Step 2 (D-174): paragraph→sentence hierarchy, 2–4 sentence sliding-window fallback, and false-announcement forced-finds results

- **Frozen verdict (`outcome`):** `judge_not_admitted`
- **Consequence under D-174:** Both local readers (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`) passed all four D-140/D-143 local validity bars on the first pass with zero repairs required, and both passed the Slice B false-announcement forced-finds safety bar (`forced_finds_safe: true`). However, the held-back cloud judge (`claude-sonnet-5-5`) failed its MV-131 admission gate on repeat stability (`repeat_below_0.85`: `19/30` pairs answered twice, `16/30 = 0.5333` repeat match rate vs `>= 0.85` bar). Per `D-174`, `read-judge` was **not** run on Slice A (`0/207` judged), local reader agreement never substitutes for the held-back judge, and Slice A hard-case gain over `baseline_stored` and `control_reread` was therefore not evaluated. Next steps (if any) belong to planner scheduling under `D-174` / `D-023`.
- **Cloud spend & D-147 ledger:**
  - Judge model: `claude-sonnet-5-5` (`76` settled admission calls; `0` Slice A judging calls)
  - Exact token counts (`output/claude-judge/ledger.jsonl`, row `MV-131-PART2`): `304` uncached input tokens, `62,975` cache-write input tokens, `41,705` cache-read input tokens, `6,329` output tokens
  - Exact USD spent in this run: **`$0.225506` USD** (per-run cap `$25.00` USD)
  - Updated shared D-147 key total: **`$23.165252` USD** spent of `$100.00` USD (`$76.834748` USD remaining)
- **Provenance & caveats:** LLM-built and provisional. Two local readers (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`) and one held-back cloud judge (`claude-sonnet-5-5`, D-147) on public OOD-01 text only (`40` documents, `9` admitted `D-173` labels, `207` Slice A hard-case pairs, `135` Slice B false-announcement pairs). No person (neither expert nor operator) judged any sentence or paragraph. Agreement is not correctness. Not a gate pass. No flag, gate, or product default is changed. Private discovery (`33` documents) and locked `test_half` (`29` documents) were never opened or touched (`0` doc-ID overlap verified before and after Step 2).
- **Run & freeze identity:** lane `R313/A663`, 2026-12-22, pinned base `eea254117bf5d75df791fa18cb94d3bc27cfe63c`, preregistration `docs/discovery/mv131-part2-hierarchy-r313.md`, frozen code `experiments/d174_mv131_part2_hierarchy.py` (unmodified), `freeze.json` SHA-256 `26ade3a56fe2cfdd459547fc3bd589a56b474d0ac4a83d0fbff9d06014592f12`, `results.json` SHA-256 `5818753bd0d2f5d8332643aa26831a44ea0f4dba3675c283dffb554f74b41e9c`.

## 1. Local validity bars (D-140, D-143)

Bars per local reader (exact unrounded fractions in `results.json`): main answered `>= 0.95` (`549` main jobs: `207` control Slice A + `207` hierarchy Slice A + `135` hierarchy Slice B), repeat answered twice `>= 0.95` (`56` repeat pairs: `21` control Slice A + `21` hierarchy Slice A + `14` hierarchy Slice B), repeat match `>= 0.90`, synthetic rule-check accuracy `>= 0.85` (`16` cases). Both readers passed all four bars on the first pass; no repair pass was needed or run.

| Reader | Model | Main answered | Repeat answered twice | Repeat match | Synthetic check accuracy | Repair used | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | `c2.gemma-26b` | 537/549 (0.9781) | 56/56 (1.0000) | 53/56 (0.9464) | 15/16 (0.9375) | no | **pass** |
| `qwen` | `c0.qwen3.8-27b-hq` | 546/549 (0.9945) | 56/56 (1.0000) | 56/56 (1.0000) | 14/16 (0.8750) | no | **pass** |

## 2. Slice B false-announcement forced-finds safety (D-137, D-174)

Population: `135` public OOD-01 `(paragraph, label)` pairs (`15` per admitted label across the `9` admitted `D-173` labels) where both readers agreed in Part 1 that $L$ is absent (`para_both_no`) and neither marked $L$ on any sentence (`sent_any_yes == 0`), falsely announced as holding $L$ in the blind `hierarchy_window` pool. Bootstrap: `2,000` whole-document stratified draws. Safety bar per reader: forced-find rate `<= 0.15` AND upper `95 %` CI `<= 0.25`.

| Reader | Model | Answered | Forced finds | Forced-find rate | 95% CI (`[low, high]`) | `"present_not_located"` rate | Safety bar |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | `c2.gemma-26b` | 135/135 | 8 | 0.0593 | [0.0278, 0.0977] | 127/135 (0.9407) | **pass** |
| `qwen` | `c0.qwen3.8-27b-hq` | 135/135 | 4 | 0.0296 | [0.0070, 0.0602] | 131/135 (0.9704) | **pass** |

Overall `forced_finds_safe`: **`true`**.

## 3. Held-back `claude-sonnet-5-5` admission gate & Slice A coverage (D-147, D-174)

Admission bars (`check-judge`): `>= 15/16` parsed synthetic trial replies, `>= 0.85` synthetic rule-check accuracy (`16` cases), and `>= 0.85` repeat match on `30` repeated Slice A pairs (`repeat_matches / 30`).

| Judge model | Trial parsed | Synthetic check accuracy | Repeat answered twice | Repeat match (`/30`) | Failed bars | Admitted | Slice A answered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `claude-sonnet-5-5` | 15/16 | 14/16 (0.8750) | 19/30 | 16/30 (0.5333) | `repeat_below_0.85` | **fail** | 0/207 (not run) |

Because `claude-sonnet-5-5` failed admission on `repeat_below_0.85`, `read-judge` was not executed on Slice A (`0/207` answered), and `score` recorded `outcome: judge_not_admitted`.

## 4. Slice A primary comparison table (D-174)

Gain bar: `hierarchy_window` beats BOTH `baseline_stored` AND `control_reread` on held-back Sonnet-judged localization match rate by `>= +0.05` with lower `95 %` whole-document bootstrap CI `> 0.00`.

| Scope | `baseline_stored` | `control_reread` | `hierarchy_window` | `hierarchy_window - baseline_stored` (95% CI) | `hierarchy_window - control_reread` (95% CI) | Gain bar |
| --- | --- | --- | --- | --- | --- | --- |
| Overall (`207` Slice A pairs) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a | n/a | **not evaluated** |
| `gemma` (`c2.gemma-26b`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a | n/a | **not evaluated** |
| `qwen` (`c0.qwen3.8-27b-hq`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a (`judge_not_admitted`) | n/a | n/a | **not evaluated** |

Local reader agreement is never used as a substitute for the held-back judge (`D-136`, `D-174`).

## 5. Descriptive diagnostics (deciding nothing)

All tables and counts in this section are descriptive diagnostics from the Step 2 journals; they decide nothing.

### 5.1 Slice B forced-finds by label (`15` pairs per label)

| Label | Task | Gemma forced finds | Gemma `"present_not_located"` | Qwen forced finds | Qwen `"present_not_located"` |
| --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` | `roles` | 0 | 15 | 1 (`1` single) | 14 |
| `compare_or_contrast` | `roles` | 4 (`3` single, `1` win-2) | 11 | 3 (`2` single, `1` win-2) | 12 |
| `report_finding_or_observation` | `roles` | 1 (`1` single) | 14 | 0 | 15 |
| `hedged` | `marks` | 1 (`1` single) | 14 | 0 | 15 |
| `cites_source` | `marks` | 0 | 15 | 0 | 15 |
| `evaluative` | `marks` | 0 | 15 | 0 | 15 |
| `comparative_or_contrastive` | `marks` | 2 (`1` single, `1` win-2) | 13 | 0 | 15 |
| `causal_or_explanatory` | `marks` | 0 | 15 | 0 | 15 |
| `states_own_conclusion` | `marks` | 0 | 15 | 0 | 15 |
| **Total (`135`)** | | **8** (`6` single, `2` win-2) | **127** | **4** (`3` single, `1` win-2) | **131** |

No `"two_functions": true` flags were emitted by either reader on Slice B (`0` for Gemma, `0` for Qwen).

### 5.2 Slice A `hierarchy_window` output distribution by label (`207` pairs total)

Schema `status` counts (`single_sentence`, contiguous `window` of `2`/`3`/`4` sentences, `"present_not_located"`, `unanswered`), plus `"two_functions": true` count (role labels only).

| Label | Task | $n$ | Gemma: single / win-2 / win-3 / win-4 / not-loc / unans (`two_fn`) | Qwen: single / win-2 / win-3 / win-4 / not-loc / unans (`two_fn`) |
| --- | --- | --- | --- | --- |
| `propose_or_recommend` | `roles` | 9 | 3 / 3 / 2 / 0 / 0 / 1 (`0`) | 5 / 2 / 1 / 1 / 0 / 0 (`1`) |
| `compare_or_contrast` | `roles` | 25 | 5 / 14 / 2 / 0 / 0 / 4 (`0`) | 17 / 5 / 1 / 0 / 1 / 1 (`1`) |
| `report_finding_or_observation` | `roles` | 25 | 3 / 3 / 2 / 1 / 16 / 0 (`1`) | 12 / 4 / 1 / 1 / 7 / 0 (`0`) |
| `hedged` | `marks` | 25 | 17 / 4 / 0 / 0 / 3 / 1 (`0`) | 20 / 0 / 0 / 0 / 5 / 0 (`0`) |
| `cites_source` | `marks` | 23 | 18 / 1 / 0 / 0 / 2 / 2 (`0`) | 20 / 0 / 0 / 0 / 2 / 1 (`0`) |
| `evaluative` | `marks` | 25 | 14 / 1 / 1 / 0 / 8 / 1 (`0`) | 22 / 0 / 0 / 0 / 3 / 0 (`0`) |
| `comparative_or_contrastive` | `marks` | 25 | 16 / 4 / 0 / 0 / 3 / 2 (`0`) | 17 / 2 / 0 / 0 / 5 / 1 (`0`) |
| `causal_or_explanatory` | `marks` | 25 | 16 / 5 / 1 / 0 / 2 / 1 (`0`) | 22 / 1 / 0 / 1 / 1 / 0 (`0`) |
| `states_own_conclusion` | `marks` | 25 | 7 / 5 / 0 / 0 / 13 / 0 (`0`) | 20 / 0 / 0 / 1 / 4 / 0 (`0`) |
| **Total** | | **207** | **99 / 40 / 8 / 1 / 47 / 12 (`1`)** | **155 / 14 / 3 / 4 / 28 / 3 (`2`)** |

### 5.3 Slice A `hierarchy_window` by hard-case stratum (`level_mismatch`: 160 vs `sentence_disagree`: 47)

| Reader | Stratum | $n$ | `single_sentence` | `window` (2 / 3 / 4) | `"present_not_located"` | `unanswered` | `"two_functions"` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma` | `level_mismatch` | 160 | 69 | 38 (`32 / 5 / 1`) | 45 | 8 | 1 |
| `gemma` | `sentence_disagree` | 47 | 30 | 11 (`8 / 3 / 0`) | 2 | 4 | 0 |
| `qwen` | `level_mismatch` | 160 | 114 | 16 (`12 / 2 / 2`) | 28 | 2 | 1 |
| `qwen` | `sentence_disagree` | 47 | 41 | 5 (`2 / 1 / 2`) | 0 | 1 | 1 |

### 5.4 Slice A `control_reread` output distribution (descriptive)

- `gemma`: `207/207` answered (`89` single sentence, `92` multi-sentence, `26` none selected, `0` unanswered).
- `qwen`: `207/207` answered (`97` single sentence, `77` multi-sentence, `33` none selected, `0` unanswered).

### 5.5 Sonnet admission repeat breakdown (descriptive)

In `run/judge-admission.jsonl`, `claude-sonnet-5-5` returned `15/16` parsed (`1` unanswered) on the synthetic check stage, `20/30` parsed (`10` unanswered) on `rep1`, and `20/30` parsed (`10` unanswered) on `rep2`, yielding `19/30` repeat pairs answered twice and `16/30` matches (`16/19 = 0.8421` even conditioned on pairs answered twice, and `16/30 = 0.5333` on the frozen denominator of `30`).

## 6. Artifact provenance, leases, and unloads

All Step 2 outputs live under the gitignored private directory `/work/embed-write/output/moves/mv131-part2-r313/` and the shared D-147 ledger `/work/embed-write/output/claude-judge/ledger.jsonl`. Zero private text and zero corpus doc IDs appear in this document.

### 6.1 SHA-256 digests

| Artifact | SHA-256 |
| --- | --- |
| `output/moves/mv131-part2-r313/freeze.json` | `26ade3a56fe2cfdd459547fc3bd589a56b474d0ac4a83d0fbff9d06014592f12` |
| `output/moves/mv131-part2-r313/judge-admission.json` | `86e50c37a026f9d3de27ab8462b7959a2a582ecea6816af717e884019e07ec3c` |
| `output/moves/mv131-part2-r313/results.json` | `5818753bd0d2f5d8332643aa26831a44ea0f4dba3675c283dffb554f74b41e9c` |
| `output/moves/mv131-part2-r313/run/check-gemma.jsonl` | `115d23d65c381aa645e4d763763251096d32e85dd501cd0725f45c67e9baf768` |
| `output/moves/mv131-part2-r313/run/check-qwen.jsonl` | `0b76bf0eabd22152214f54dac19f59b25f34cf3c933fec5dd6ef12cea44b7247` |
| `output/moves/mv131-part2-r313/run/main-gemma.jsonl` | `bce1225473f9115531e1e4e840a69a7636d3be332a1b393a853122c43268c511` |
| `output/moves/mv131-part2-r313/run/main-qwen.jsonl` | `15c6f5a2e7b62bf0089ff818ad1edfdd21c2786e2b850322603e6f19ae86344e` |
| `output/moves/mv131-part2-r313/run/judge-admission.jsonl` | `47801f9b8bdddb3b0b26f77eea6ad396ba5f385946ae4c8c457d1d2ab1388a33` |

### 6.2 `gq` leases, thread caps, and D-089 unloads

| Stage | Claim | Thread cap | Lease ID | Wall clock | Outcome |
| --- | --- | --- | --- | --- | --- |
| Freeze pre-check (`verify-freeze`) | `cpu:2` | `2` | `a8bf9a4620` | `< 1m` | `ok: true`, `files: ["freeze.json"]`, blocked `LLAMASWAP_URL` |
| Gemma warmup + `check-local` + `read-local` | `llm=c2.gemma-26b` | `1` | `4d9ef9dbe9` | `13m26s` | Exit `0`, `621` requests (`16` check + `605` main/repeat), valid on first pass |
| Qwen warmup + `check-local` + `read-local` | `llm=c0.qwen3.8-27b-hq` | `1` | `a9b60837df` | `16m41s` | Exit `0`, `621` requests (`16` check + `605` main/repeat), valid on first pass |
| D-089 unload (`c2.gemma-26b`) | `llm=c2.gemma-26b` | n/a | `4cfbd0c766` | `< 1m` | Exit `0`, `OK` |
| D-089 unload (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq` | n/a | `be74b1d6f2` | `< 1m` | Exit `0`, `OK` |
| Held-back Sonnet admission (`check-judge`) | cloud API (D-147) | n/a | n/a | `1m50s` | Exit `0`, `admitted: false` (`repeat_below_0.85`), `$0.225506` USD (`76` calls); `read-judge` not run |
| Score (`score`) | `cpu:2` | `2` | `b852aa472a` | `< 1m` | Exit `0`, `outcome: judge_not_admitted`, blocked `LLAMASWAP_URL` |
| Post-run freeze check (`verify-freeze --allow-step2`) | `cpu:2` | `2` | `d13e1a7150` | `< 1m` | `ok: true`, `files: ["freeze.json", "judge-admission.json", "results.json", "run"]`, blocked `LLAMASWAP_URL` |

Post-unload `gq status` confirmed `llama-swap models: none loaded` (both RTX 3090 cards at `0.0/24 GB`).
