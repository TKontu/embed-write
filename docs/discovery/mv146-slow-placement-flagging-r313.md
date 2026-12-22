# MV-146 step 1: Stage-1 slow-layer local-LLM cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD, pure CPU in Step 1 (zero LLM calls, zero GPU usage, blocked `LLAMASWAP_URL`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text: only their document IDs were compared (`0` overlap). Zero real-text placement scores or verdicts were computed in Step 1 (`step2_run: false`, `llm_calls_made: 0`).

- **Row, rulings, and lane:** `MV-146` (`docs/todo-09-corpus.md`), `D-180` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`; lane `R313/A680`, pinned base `f87889da918cb1b98711101218f6d0ae5966e493`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d180_mv146_slow_placement_flagging.py` (caller: its own CLI; unwired by design in product code), `tests/test_d180_mv146_slow_placement_flagging.py` (synthetic fixtures only, blocked `LLAMASWAP_URL`, mock local-LLM clients).
- **Private freeze:** `/work/embed-write/output/moves/mv146-r313/freeze.json`, SHA-256 `366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8` (strictly `1` file in `output/moves/mv146-r313/`, lease `4883411520`).

## 1. Motivation and scope

Audited `MV-145` (`PR #1756`, merge `67f1cca5`) established that even the best Stage-1 fast-layer combiner (`fast_oof_logistic`) reads `fast_insufficient_for_funnel` (Discovery CV `P@R50 = 0.2535`, `FF/doc@R50 = 11.0417`, `funnel@20% = 0.6492`; Public OOD-01 `P@R50 = 0.3745`, `FF/doc@R50 = 3.6750`, `funnel@20% = 0.5525`), directly triggering `G-05`'s slow-layer fallback (`docs/todo-01-experiments.md`: "If failed: from the slow layer only"; `architecture.md` §1 & §6).

`MV-146` evaluates the Stage-1 slow layer (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`, and their `two_reader_consensus`) on the exact `40` external Public OOD-01 documents (`181` `MV-142`–`MV-145` Part B teacher-agreed eligible multi-paragraph sections) using a blind paired perturbed-vs-clean benchmark (`181` perturbed + `181` clean = `362` main items) plus `16` code-authored synthetic controls and `30` deterministic repeat items (`408` total calls per reader).

## 2. Population, isolation, and exact structural counts (blind — zero LLM calls)

### Isolation (document IDs only)

| Check | Count |
| --- | ---: |
| Public OOD-01 documents (`arxiv` + `gutenberg`) | `40` |
| Locked `test_half` documents checked (`mv40/freeze.json`) | `29` |
| Private discovery documents checked (`mv134/table-discovery.jsonl`) | `24` |
| Private discovery superset checked (`mv40/freeze.json`) | `33` |
| `MV-33` documents checked (`mv33/freeze.json`) | `7` |
| `public_ood` ∩ `test_half` overlap | `0` |
| `public_ood` ∩ `discovery` (`24` and `33`) overlap | `0` |
| `public_ood` ∩ `mv33` overlap | `0` |

### Structural & benchmark counts

| Metric | Count |
| --- | ---: |
| Public OOD-01 documents (all `40` hold `>= 1` eligible section) | `40` |
| `MV-142`–`MV-145` Part B teacher-agreed eligible multi-paragraph sections | `181` |
| Part B eligible paragraphs / sentences | `506` / `1,657` |
| Full displayed natural paragraphs / sentences per arm (`181` sections) | `1,508` / `5,868` |
| Perturbed main items (`1` deterministic `MV-145` relocation per section) | `181` |
| Clean unperturbed control items (`0` relocations, identical numbering) | `181` |
| Total main items (blind deterministic shuffled order) | `362` |
| Deterministic repeat items (`15` perturbed + `15` clean) | `30` |
| Code-authored synthetic control sections (`8` clean + `8` perturbed, zero corpus text) | `16` |
| Total calls per local reader (`16 + 362 + 30`) | `408` |
| Perturbed insertion-slot buckets (`start` / `middle` / `end`) | `28` / `128` / `25` |

## 3. Frozen evaluation design

- **Planted relocation & blind numbering:** for each of the `181` eligible sections, take the exact `MV-145` deterministic source sentence and foreign target paragraph (`INTRUDER_SEED = 145201`), remove the sentence from its home paragraph, and insert it into the foreign target paragraph at a uniform seeded slot across `[0, ..., len(target_para)]` (`SLOT_SEED = 146001`, recording `slot_bucket` in `{"start", "middle", "end"}`). Paragraphs are numbered `P1..Pm` and sentences `S1..Sk` sequentially in reading order identically across perturbed and clean items; perturbed and clean items are interleaved in a blind deterministic order (`SHUFFLE_SEED = 146002`) and never paired in the same prompt.
- **Neutral prompt & strict JSON schema:** neutral prompt instructing that many or most sections have no misplaced sentence and to return `has_misplaced: false` unless a specific sentence clearly belongs in another paragraph of the same section. Strict JSON-only response: `{"has_misplaced": bool, "sentence_id": "S#"|null, "suggested_paragraph": "P#"|null, "confidence": "high"|"medium"|"low"}`. Parser refuses extra/missing keys, unknown IDs, inconsistent nulls, or `suggested_paragraph == current_paragraph`; at most `1` retry on parse failure (`attempts = 2`, `temperature = 0`, `max_tokens = 1024`).
- **Canonical card-pinned local readers:** `qwen` (`c0.qwen3.8-27b-hq` -> `qwen_reads.jsonl`) and `gemma` (`c2.gemma-26b` -> `gemma_reads.jsonl`), append-only resumable JSONL journals; both require `verify-freeze --allow-step2`, active `gq` lease, and exact card-pinned model ID match.
- **Per-reader validity bars (all `5` evaluated unrounded via exact `Fraction`):**
  1. `synthetic_parsed >= 15/16`
  2. `synthetic_accuracy >= 0.85` (clean -> `has_misplaced == false`; perturbed -> `has_misplaced == true` AND exact `planted_display_sid`)
  3. `main_parsed >= 0.95` (`>= 344/362`)
  4. `repeat_parsed >= 29/30` (both first and repeat parsed)
  5. `repeat_decision_agreement >= 0.85` (exact match on `(has_misplaced, sentence_id)` across repeats parsed twice)
- **Three primary arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs, deterministic seeds `146100`–`146102`):** `qwen_slow`, `gemma_slow`, and `two_reader_consensus` (flags iff both readers flag the exact same `sentence_id`).
- **Metrics per arm:** `R_exact = TP / 181`, `P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`, `FF_clean_per_doc = FP_clean / 40`, `FF_total_per_doc = (FP_clean + FP_wrong_sent_in_perturbed) / 40`.
- **Descriptive beside (deciding nothing):** `R_exact_and_home`, `slot_bucket` breakdown (`start` / `middle` / `end`), `qwen_high_confidence_only`, `gemma_high_confidence_only`, `two_reader_union`, and side-by-side comparison with pinned `MV-145` `fast_oof_logistic` on the same `40` docs.

## 4. Exhaustive frozen verdict rules (D-180 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
| --- | --- | --- | --- | --- |
| `reader_validity_verdict` | `both_readers_valid`: both `qwen` and `gemma` clear all `5` validity bars | `one_reader_valid`: exactly one reader clears all `5` validity bars | `neither_reader_valid`: neither reader clears all `5` bars | — |
| `slow_operational_bar_verdict` | `not_measured`: if `neither_reader_valid` (zero valid primary arms) | `slow_clears_g05_bar`: at least one valid primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0` | `slow_partial_signal`: does not clear `slow_clears_g05_bar`, AND at least one valid primary arm achieves `R_exact` CI lo `> 0.30` AND `P_op` CI lo `> 0.50` | `slow_insufficient_for_g05`: otherwise |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands (parallel `c0` and `c2` with D-089 unloads)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail

# 1. Verify blind freeze before any Step 2 LLM call
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-146 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d180_mv146_slow_placement_flagging verify-freeze --out /work/embed-write/output/moves/mv146-r313

# 2. Run c0 (qwen) and c2 (gemma) in parallel, each with mandatory D-089 unload on exit
(
  trap '/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-146 qwen unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c0.qwen3.8-27b-hq' EXIT
  /work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 45m -n "embed-write MV-146 Step 2 read-qwen" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d180_mv146_slow_placement_flagging read-qwen --out /work/embed-write/output/moves/mv146-r313 --model c0.qwen3.8-27b-hq
) &
PID_QWEN=$!

(
  trap '/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-146 gemma unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c2.gemma-26b' EXIT
  /work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 45m -n "embed-write MV-146 Step 2 read-gemma" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d180_mv146_slow_placement_flagging read-gemma --out /work/embed-write/output/moves/mv146-r313 --model c2.gemma-26b
) &
PID_GEMMA=$!

wait "$PID_QWEN"
wait "$PID_GEMMA"

# 3. Score on pure CPU and verify Step 2 directory hygiene
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-146 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d180_mv146_slow_placement_flagging score --out /work/embed-write/output/moves/mv146-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-146 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d180_mv146_slow_placement_flagging verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv146-r313
```

An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv146-r313/freeze.json`):** `366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8`
- **Manifest (`main_items` + `repeat_items`):** `ef8c5b6242e8e40dcfc4915cd399f1d992743afe08b885ea82685a32b617bee7`
- **Prompt template:** `5462f26351303c6d018bd55eab322211eeddd3ff5e0dfcd9d2ace471289b1ea1`
- **Synthetic cases (`16`):** `4a7eebbbcf21f46a96aa5e788b9ee71d2d5046b50f4bfcf71bdbe6dc845043d5`

- **Code closure (`12` files):**

```text
2a65ae0b2b9576023a334d661b1aea56669af5d89e44de783643138d02f18d0a  experiments/d112_placement_discovery.py
7e832f42053874d8eeb8f8df413012bf6c3e5675744b3f4a53cc33561b1c9709  experiments/d112_structure_discovery.py
fbcf37765be6ab132f71d6185570502ac1b46b0ede847edf5d69a05e72f570cb  experiments/d114_atomic_scheme.py
73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a  experiments/d119_mv122_production_checkpoint.py
a3381126cbf303403e9373e12ae3852cd32dd080ad8ae6659fdee6c72dec87be  experiments/d132_definition_round.py
dfe34d036ad268e8d48575cff7c9d53decc396a3c9bed91ca7d303650516418a  experiments/d173_mv131_paragraph_presence.py
cabc48213ea739802afed36213e7afa25ee9b51172d1977d466496be99f6c283  experiments/d176_mv142_d161_structure_placement.py
0054adf9b4f282b4670db49d6d13a0c5d4b71ef237c7b83995f4f2628a85acbb  experiments/d177_mv143_hybrid_placement.py
d4f523e0d48ca00f64f99913a2e646ac2e0b8cc5f76e48ea280caebfc41ac7d7  experiments/d178_mv144_centered_pca_placement.py
9054ff125b2fc1e03159fac84f165f0c44ee819b2b736916a6e0d50270e218c8  experiments/d179_mv145_operational_placement_flagging.py
fa092a2aae10196c9f8689579b5d38498f0331464bce5d6bf2c2d804a9b98562  experiments/d180_mv146_slow_placement_flagging.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`7` files):**

```text
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
a921b53a0eb85121ecf6880fe065126f86e0d6f6811d5e20e8018d77f2191e95  mv145/freeze.json
9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99  mv145/results.json
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 7. Limits and caveats

- **LLM-built and provisional:** both local slow-layer readers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`) and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public text only:** evaluated exclusively on external Public OOD-01 (`40` documents, `arxiv` and `gutenberg`). Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) are completely untouched (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record or in tracked code/tests.
- **Not a `G-05` pass:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; changes no flag, gate, or default.
