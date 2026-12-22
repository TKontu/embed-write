# MV-150 step 1: Stage-1 two-layer (`MV-148` top-4 fast-propose + listwise comparative local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183, D-184):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD, zero retraining, pure CPU in Step 1 (zero LLM calls, zero GPU usage, blocked `LLAMASWAP_URL`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text: only their document IDs were compared (`0` overlap). Zero `MV-150` fast-proposer hit/ceiling numbers, verifier responses, or verdicts were computed in Step 1 (`step2_run: false`, `llm_calls_made: 0`).

- **Row, rulings, and lane:** `MV-150` (`docs/todo-09-corpus.md`), `D-184` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`, `D-183`; lane `R313/A693`, pinned base `3d7d158d01e8ea2964151a77566ec1b91470873f`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d184_mv150_listwise_two_layer_verify.py` (caller: its own CLI; unwired by design in product code), `tests/test_d184_mv150_listwise_two_layer_verify.py` (synthetic fixtures only, blocked `LLAMASWAP_URL`, mock local-LLM clients).
- **Private freeze:** `/work/embed-write/output/moves/mv150-r313/freeze.json`, SHA-256 `7276873b6ff9223df81b9010ac9fa3b506aeb2962c66ab2388427573c1aba58f` (strictly `1` file in `output/moves/mv150-r313/`, lease `f70f453ede`).

## 1. Motivation and scope

Audited `MV-149` (`PR #1769`, merge `1e109ad7`) showed that evaluating each of `MV-148`'s top-4 fast-proposed candidates **in isolation** with a graded `0–10` rubric cleared all `5/5` validity bars for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b`, yet left `qwen` strictly bimodal (`R_exact = 50/181 = 0.2762`, `P_op = 0.8065`, `FF_clean/doc = 0.0750`) and required `1,494` calls/reader.

`MV-150` tests whether presenting all `4` pinned `MV-148` top-4 candidate sentence IDs **side-by-side in a single listwise comparative call per section** (while still permitting abstention on clean sections) recovers the missed recall at `~4x` lower call volume (`408` calls/reader) on the exact `40` external Public OOD-01 documents and `181` perturbed + `181` clean sections pinned in `output/moves/mv149-r313/freeze.json`. Under `D-184`, this serves as the terminal Stage-1 zero-shot local-LLM verifier architecture test on Public OOD-01.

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
| Perturbed sections / clean sections (grouped from `output/moves/mv149-r313/freeze.json`) | `181` / `181` |
| Total main section items (blind deterministic shuffled order, seed `150002`) | `362` |
| Listed shortlisted candidate sentence IDs per section (blind shuffled order, seed `150001`) | `4` |
| Deterministic repeat sections (`15` perturbed + `15` clean, seed `150003`) | `30` |
| Code-authored synthetic listwise controls (`8` clean + `8` misplaced, `4` candidates each, zero corpus text) | `16` |
| Total calls per local verifier (`16 + 362 + 30`) | `408` |
| Perturbed insertion-slot buckets (`start` / `middle` / `end`) | `28` / `128` / `25` |

## 3. Frozen evaluation design

- **Frozen fast shortlist (zero retraining, zero recomputation drift):** groups the `1,448` main candidate records in pinned `output/moves/mv149-r313/freeze.json` (`57e10de1…`) by `((doc_id, section), is_perturbed)` into `362` unique sections (`181` perturbed + `181` clean), asserts exact `4` distinct candidate sentence IDs and identical section display text (`P1..Pm`, `S1..Sk`) per section, sorts the `4` candidate IDs by sentence index before applying a deterministic seeded shuffle (`CANDIDATE_SHUFFLE_SEED = 150001`, 100% blind to `fast_rank`), and deterministically shuffles the `362` main sections (`SECTION_SHUFFLE_SEED = 150002`, blind to perturbed/clean status).
- **Neutral listwise comparative prompt & strict 5-key JSON schema:** shows the full section (`P1..Pm`, `S1..Sk`) and lists ONLY the `4` shortlisted candidate sentence IDs (`C1..C4`, each with its current paragraph `P#`), asking the verifier to compare the `4` candidates side-by-side against their current paragraphs and the other paragraphs of the section, and return strict JSON:
  `{"has_misplaced": bool, "misplaced_sentence_id": "S#"|null, "target_paragraph": "P#"|null, "confidence": "high"|"medium"|"low", "reason": "<short>"}`.
  Explicitly instructs that clean sections have NO misplaced sentence and should return `has_misplaced: false, misplaced_sentence_id: null, target_paragraph: null`. Strict parser rejects extra/missing keys, non-bool `has_misplaced`, invalid `confidence`, empty/oversized `reason`, unlisted `misplaced_sentence_id`, same-paragraph or out-of-section `target_paragraph`, or inconsistent nulls. Decoding: `temperature = 0`, `max_tokens = 1024`, `attempts = 2`, `timeout = 180.0 s`.
- **Canonical card-pinned local verifiers:** `qwen` (`c0.qwen3.8-27b-hq` -> `qwen_reads.jsonl`) and `gemma` (`c2.gemma-26b` -> `gemma_reads.jsonl`), append-only resumable JSONL journals; both require `verify-freeze --allow-step2`, active `gq` lease, and exact card-pinned model ID match.
- **Per-verifier validity bars (all `5` evaluated unrounded via exact `Fraction`):**
  1. `main_parse_rate >= 0.98` over the `362` main sections (`>= 355/362`)
  2. `synthetic_accuracy >= 0.85` over the `16` synthetic listwise items (`>= 14/16`; exact `(has_misplaced, misplaced_sentence_id)` + valid non-current `target_paragraph` on misplaced; `has_misplaced is False` with null IDs on clean)
  3. `repeat_answered_twice >= 0.90` (`>= 27/30` repeat pairs parsed twice)
  4. `repeat_decision_agreement >= 0.85` on exact `(has_misplaced, misplaced_sentence_id)` among answered-twice repeats
  5. `zero_unmapped_ids = 100%` (`0` unknown `item_id`s, unlisted `misplaced_sentence_id`s, or invalid/same-paragraph `target_paragraph` values)
- **Three primary operational arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs, deterministic seeds `150100`–`150102`):**
  - `qwen_listwise_top4` (seed `150100`)
  - `gemma_listwise_top4` (seed `150101`)
  - `consensus_listwise_top4` (seed `150102`; flags iff both valid readers return `has_misplaced: true` with the exact same `misplaced_sentence_id`)
  - Metrics per arm: `TP`, `FP_clean`, `FP_wrong_sent_in_perturbed`, `R_exact = TP / 181`, `P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`, `FF_clean_per_doc = FP_clean / 40`, `FF_total_per_doc`, `target_home_accuracy_given_tp`, `R_exact_and_home`, `slot_bucket` (`start` / `middle` / `end`) breakdown, and paired whole-document cluster bootstrap `Δ_R_exact` vs audited `MV-149` `qwen_top4_argmax_fixed_ge6` (`TP = 50 / 181 = 0.2762`, reconstructed per-doc from pinned `output/moves/mv149-r313/qwen_reads.jsonl` + `freeze.json` and asserted exact match to `mv149-r313/results.json`).
- **Descriptive beside (Step 2 `score` ONLY, deciding nothing, seed `150103`):** `qwen_listwise_top4_high_conf`, `gemma_listwise_top4_high_conf` (`high_confidence_only` per reader), `union_listwise_top4` (tie-break to `qwen`), `target_home_accuracy_given_tp` / `R_exact_and_home`, `slot_bucket` breakdown, `fast_proposer_ceiling` (`top4`), confidence distribution, and wall-clock speedup vs `MV-149`.

## 4. Exhaustive frozen verdict rules (D-184 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
| --- | --- | --- | --- | --- |
| `verifier_validity_verdict` | `both_verifiers_valid`: both `qwen` and `gemma` clear all `5` validity bars | `one_verifier_valid`: exactly one verifier clears all `5` validity bars | `neither_verifier_valid`: neither verifier clears all `5` bars | — |
| `listwise_two_layer_operational_verdict` | `not_measured`: if `neither_verifier_valid` (zero valid primary arms) | `listwise_two_layer_clears_g05_bar`: any valid primary arm clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0` | `listwise_two_layer_improves_over_mv149`: not `clears`, AND any valid primary arm has `P_op >= 0.70`, `FF_clean_per_doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-149` `qwen_top4_argmax_fixed_ge6` has CI lo `> 0.0` | `listwise_two_layer_insufficient_for_g05`: otherwise |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands (parallel `c0` and `c2` with D-089 unloads)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail

# 1. Verify blind freeze before any Step 2 LLM call
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-150 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d184_mv150_listwise_two_layer_verify verify-freeze --out /work/embed-write/output/moves/mv150-r313

# 2. Run c0 (qwen) and c2 (gemma) in parallel, each with mandatory D-089 unload on exit
(
  trap '/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-150 qwen unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c0.qwen3.8-27b-hq' EXIT
  /work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 45m -n "embed-write MV-150 Step 2 read-qwen" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d184_mv150_listwise_two_layer_verify read-qwen --out /work/embed-write/output/moves/mv150-r313 --model c0.qwen3.8-27b-hq
) &
PID_QWEN=$!

(
  trap '/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-150 gemma unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c2.gemma-26b' EXIT
  /work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 30m -n "embed-write MV-150 Step 2 read-gemma" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d184_mv150_listwise_two_layer_verify read-gemma --out /work/embed-write/output/moves/mv150-r313 --model c2.gemma-26b
) &
PID_GEMMA=$!

wait "$PID_QWEN"
wait "$PID_GEMMA"

# 3. Score on pure CPU and verify Step 2 directory hygiene
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-150 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d184_mv150_listwise_two_layer_verify score --out /work/embed-write/output/moves/mv150-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-150 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d184_mv150_listwise_two_layer_verify verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv150-r313
```

An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv150-r313/freeze.json`):** `7276873b6ff9223df81b9010ac9fa3b506aeb2962c66ab2388427573c1aba58f`
- **Manifest (`main_items` + `repeat_items`):** `10f4c3c8ba598d1731c0b92cfb42e2ae8328bcf9805313407d4411d5723fb960`
- **Prompt template:** `c4b496061411159635c36e333649e02dc5d26494e90f70a680fda1dad911fbbb`
- **Synthetic cases (`16`):** `147a0cc1a854e1a924212f0d9e1cb0f5ec57aa7ecce13a944a9eea9230b5c630`

- **Code closure (`17` files):**

```text
0df701003bd01c0d1619dd584e03a0097f5aec9c46fe5736f0393faaacd18ccf  experiments/d112_5x_g05_operational_discovery.py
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
772c446502aa4c5819ec7dd55d7dd0840c55a76827cac411912687a84e6c63e2  experiments/d182_mv148_local_coherence_proposer.py
48afd32dcf41b98af85f6c3d4aa454510d71da2e3b219a3c961f184282a8e9ac  experiments/d183_mv149_graded_two_layer_verify.py
52258f612ac960b7229f77178c6b727f88db393ebba8b35294c86d522da9b29b  experiments/d184_mv150_listwise_two_layer_verify.py
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`6` files):**

```text
57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7  mv149/freeze.json
6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc  mv149/results.json
2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b  mv149/qwen_reads.jsonl
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  mv134/table-discovery.jsonl
dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588  mv40/freeze.json
a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b  mv33/freeze.json
```

## 7. Limits and caveats

- **LLM-built and provisional:** both local slow-layer verifiers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`), the pinned `MV-148` fast-layer top-4 shortlist, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public text only & zero retraining:** evaluated exclusively on external Public OOD-01 (`40` documents, `arxiv` and `gutenberg`) reusing the pinned `MV-149` shortlist without retraining. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) are completely untouched (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record or in tracked code/tests.
- **Not a `G-05` pass:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; changes no flag, gate, or default.
