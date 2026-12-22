# MV-147 step 1: Stage-1 two-layer (`MV-145` fast-propose + local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD, zero retraining, pure CPU in Step 1 (zero LLM calls, zero GPU usage, blocked `LLAMASWAP_URL`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text: only their document IDs were compared (`0` overlap). Zero real-text fast-proposer hit/ceiling numbers, verifier responses, or verdicts were computed in Step 1 (`step2_run: false`, `llm_calls_made: 0`).

- **Row, rulings, and lane:** `MV-147` (`docs/todo-09-corpus.md`), `D-181` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`; lane `R313/A682`, pinned base `653fe6202b83b17339e69cede8b6688294cefcec`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d181_mv147_two_layer_placement_verify.py` (caller: its own CLI; unwired by design in product code), `tests/test_d181_mv147_two_layer_placement_verify.py` (synthetic fixtures only, blocked `LLAMASWAP_URL`, mock local-LLM clients).
- **Private freeze:** `/work/embed-write/output/moves/mv147-r313/freeze.json`, SHA-256 `450f163d110342160f02dcb9f3afda61653f4819e319cb2ec0fff560baecfe36` (strictly `1` file in `output/moves/mv147-r313/`, lease `7c8e51a41d`).

## 1. Motivation and scope

Neither standalone Stage-1 layer cleared `G-05`:

- Audited `MV-145` (`PR #1756`, merge `67f1cca5`) showed the fast layer alone (`fast_oof_logistic`, `5` fast features) reads `fast_insufficient_for_funnel` (Public OOD-01 `P@R50 = 0.3745`, `FF/doc@R50 = 3.6750`, `funnel@20% = 0.5525`).
- Audited `MV-146` (`PR #1759`, merge `310c5b16`) showed blind whole-section scanning by local slow-layer readers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`) reads `reader_validity_verdict = neither_reader_valid` and `slow_operational_bar_verdict = not_measured` (`qwen_slow`: `P_op = 1.0000`, `0` FP, but `R_exact = 0.1492`; `gemma_slow`: `P_op = 0.3187`, `R_exact = 0.1602`).

`MV-147` tests the exact **two-layer** design (`architecture.md` §1 & §6) on the exact `40` external Public OOD-01 documents and `181` perturbed + `181` clean multi-paragraph sections frozen in `MV-146` (`output/moves/mv146-r313/freeze.json`): the frozen `MV-145` `fast_oof_logistic_frozen_transfer_fit` proposes the deterministic top-2 candidate sentences per section (`362` perturbed candidates + `362` clean candidates = `724` main candidate items), and local `c0.qwen3.8-27b-hq` and `c2.gemma-26b` independently verify each highlighted candidate in its section context (`+ 30` deterministic repeat items `+ 16` code-authored synthetic controls `= 770` calls per reader).

## 2. Population, isolation, and exact structural counts (blind — zero LLM calls, zero ceiling peeking)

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
| `MV-142`–`MV-146` Part B teacher-agreed eligible multi-paragraph sections | `181` |
| Part B eligible paragraphs / sentences | `506` / `1,657` |
| Perturbed sections / clean sections (`MV-146` exact relocations & slots) | `181` / `181` |
| Perturbed-section top-2 fast candidates (`rank = 1, 2`) | `362` |
| Clean-section top-2 fast candidates (`rank = 1, 2`) | `362` |
| Total main candidate items (blind deterministic shuffled order) | `724` |
| Deterministic repeat items (`15` perturbed-section + `15` clean-section candidates) | `30` |
| Code-authored synthetic control sections (`8` clean-candidate + `8` misplaced-candidate, zero corpus text) | `16` |
| Total calls per local verifier (`16 + 724 + 30`) | `770` |
| Perturbed insertion-slot buckets (`start` / `middle` / `end`) | `28` / `128` / `25` |

## 3. Frozen evaluation design

- **Frozen fast-layer top-2 proposer (zero retraining, blind to perturbed/clean status):** loads `fast_oof_logistic_frozen_transfer_fit` (`mean`, `std`, L2 logistic weights `w` and intercept `b`) directly from `output/moves/mv145-r313/results.json` (`9b999b8b…`), computes the exact `MV-145` 5 fast features (`bge_centered_margin`, `bge_centered_own_sim`, `bge_centered_margin_sec_z`, `d161_margin`, `d161_own_sim`) on every Part B eligible sentence in each section (for perturbed sections: after applying the exact `MV-146` relocation so the relocated sentence sits in its foreign target paragraph; for clean sections: on the unperturbed section; if a 2-sentence source paragraph becomes a singleton after relocation, its LOO `own_sim` is `0.0`), standardizes and scores each sentence, ranks deterministically by `(-score, display_sent_idx)`, and selects `rank = 1` and `rank = 2`.
- **Focused blind candidate-verification prompt & strict 3-key JSON schema:** presents the full section (`P1..Pm`, `S1..Sk`) and highlights ONLY the single candidate sentence `candidate_display_sid` (currently in `candidate_current_pid`), in blind deterministic shuffled order (`SHUFFLE_SEED = 147002`), explicitly noting that many candidate sentences fit fine in their current paragraph and should return `"is_misplaced": false`. Strict JSON-only response: `{"is_misplaced": bool, "suggested_paragraph": "P#"|null, "confidence": "high"|"medium"|"low"}`. Parser refuses extra/missing keys, unknown `suggested_paragraph`, `is_misplaced == false` with non-null `suggested_paragraph`, `is_misplaced == true` with null `suggested_paragraph`, or `suggested_paragraph == candidate_current_pid`; at most `1` retry on parse failure (`attempts = 2`, `temperature = 0`, `max_tokens = 1024`).
- **Canonical card-pinned local verifiers:** `qwen` (`c0.qwen3.8-27b-hq` -> `qwen_reads.jsonl`) and `gemma` (`c2.gemma-26b` -> `gemma_reads.jsonl`), append-only resumable JSONL journals; both require `verify-freeze --allow-step2`, active `gq` lease, and exact card-pinned model ID match.
- **Per-verifier validity bars (all `5` evaluated unrounded via exact `Fraction`):**
  1. `synthetic_parsed >= 15/16`
  2. `synthetic_accuracy >= 0.85` (`>= 14/16`; clean synthetic -> `is_misplaced == false`; misplaced synthetic -> `is_misplaced == true` AND `suggested_paragraph == true_home_pid`)
  3. `main_parsed >= 0.95` (`>= 688/724`)
  4. `repeat_parsed >= 29/30` (both first and repeat parsed)
  5. `repeat_decision_agreement >= 0.85` (exact match on `is_misplaced` across repeats parsed twice)
- **Six primary arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs, deterministic seeds `147100`–`147105`):**
  - `qwen_top1`, `gemma_top1`, `consensus_top1`: rank-1 fast candidate per section only (`consensus_top1` flags iff both verifiers return `is_misplaced == true` on the rank-1 candidate).
  - `qwen_top2`, `gemma_top2`, `consensus_top2`: top-2 fast candidates per section; per verifier, if both `rank = 1` and `rank = 2` are flagged, pick the higher `confidence` (`high > medium > low`), tie-breaking to `rank = 1`, so each section emits at most `1` flagged `sentence_id`; `consensus_top2` flags a `sentence_id` iff both verifiers independently flag that exact same `sentence_id` among the top-2 candidates, tie-breaking to `rank = 1` if both agree on both.
- **Metrics per arm (exact `MV-146` definitions):** `TP`, `FP_clean`, `FP_wrong_sent_in_perturbed`, `R_exact = TP / 181`, `P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`, `FF_clean_per_doc = FP_clean / 40`, `FF_total_per_doc = (FP_clean + FP_wrong_sent_in_perturbed) / 40`.
- **Descriptive diagnostics (Step 2 `score` ONLY, deciding nothing):** `fast_proposer_ceiling` (`top1_recall_ceiling`, `top2_recall_ceiling`), `conditional_verifier_metrics` (per-verifier recall on proposed true intruders, clean-candidate and distractor false-flag rates, candidate-level precision), `high_confidence_only` per verifier (`top1` and `top2`), `union_top1`/`union_top2`, `R_exact_and_home`, and insertion-slot (`start` / `middle` / `end`) breakdown.

## 4. Exhaustive frozen verdict rules (D-181 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
| --- | --- | --- | --- | --- |
| `verifier_validity_verdict` | `both_verifiers_valid`: both `qwen` and `gemma` clear all `5` validity bars | `one_verifier_valid`: exactly one verifier clears all `5` validity bars | `neither_verifier_valid`: neither verifier clears all `5` bars | — |
| `two_layer_operational_bar_verdict` | `not_measured`: if `neither_verifier_valid` (zero valid primary arms) | `two_layer_clears_g05_bar`: at least one valid primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0` | `two_layer_partial_signal`: does not clear `two_layer_clears_g05_bar`, AND at least one valid primary arm achieves `R_exact` CI lo `> 0.30` AND `P_op` CI lo `> 0.50` | `two_layer_insufficient_for_g05`: otherwise |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands (parallel `c0` and `c2` with D-089 unloads)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail

# 1. Verify blind freeze before any Step 2 LLM call
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-147 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d181_mv147_two_layer_placement_verify verify-freeze --out /work/embed-write/output/moves/mv147-r313

# 2. Run c0 (qwen) and c2 (gemma) in parallel, each with mandatory D-089 unload on exit
(
  trap '/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-147 qwen unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c0.qwen3.8-27b-hq' EXIT
  /work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 45m -n "embed-write MV-147 Step 2 read-qwen" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d181_mv147_two_layer_placement_verify read-qwen --out /work/embed-write/output/moves/mv147-r313 --model c0.qwen3.8-27b-hq
) &
PID_QWEN=$!

(
  trap '/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-147 gemma unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c2.gemma-26b' EXIT
  /work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 45m -n "embed-write MV-147 Step 2 read-gemma" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d181_mv147_two_layer_placement_verify read-gemma --out /work/embed-write/output/moves/mv147-r313 --model c2.gemma-26b
) &
PID_GEMMA=$!

wait "$PID_QWEN"
wait "$PID_GEMMA"

# 3. Score on pure CPU and verify Step 2 directory hygiene
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-147 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d181_mv147_two_layer_placement_verify score --out /work/embed-write/output/moves/mv147-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-147 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d181_mv147_two_layer_placement_verify verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv147-r313
```

An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv147-r313/freeze.json`):** `450f163d110342160f02dcb9f3afda61653f4819e319cb2ec0fff560baecfe36`
- **Manifest (`main_items` + `repeat_items`):** `c7a7afaf1c5ad99c9d95b90849907717267b65349a4fed1dff11d7a6ab69e84c`
- **Prompt template:** `f3d160e1b58d77721c050d61a45d9d7d93f70df21ce059b3126572312bc894d4`
- **Synthetic cases (`16`):** `a8aa8479ad76c9bce9d94df906aee8683e7a49380823acfefc01f36f3b899293`

- **Code closure (`13` files):**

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
53fcbdc3ee507c3d69828279b0b3eb05af58586b81756a9f829f1f45c9b7ab97  experiments/d181_mv147_two_layer_placement_verify.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`10` files):**

```text
366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8  mv146/freeze.json
9b999b8b73a430f0e02ec897a972c2038e940c63d6ea4a93792d634e9f79fe99  mv145/results.json
9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc  ood01/sections.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  mv134/table-public.jsonl
50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320  mv141/predictions.npz
8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7  mv141/score_meta.json
a6e18bdb3230a59ec91e480b9297f93cc164aeaa8da4e7f38a110658e36a14c4  ood_rd04/ood_bge_vectors.npz
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 7. Limits and caveats

- **LLM-built and provisional:** both local slow-layer verifiers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`), the `MV-145` fast-layer logistic transfer fit, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public text only & zero retraining:** evaluated exclusively on external Public OOD-01 (`40` documents, `arxiv` and `gutenberg`) using the frozen `MV-145` transfer fit without retraining. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) are completely untouched (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record or in tracked code/tests.
- **Not a `G-05` pass:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; changes no flag, gate, or default.
