# MV-149 step 1: Stage-1 two-layer (`MV-148` top-4 fast-propose + graded `0–10` local-LLM slow-verify) cross-paragraph misplacement flagging and clean-section false-flag check on Public OOD-01, frozen blind

> **Disclaimer (D-034, D-023, D-039, D-050, D-069, D-081, D-089, D-102, D-161, D-176, D-179, D-180, D-181, D-182, D-183):** strictly **LLM-built and provisional**, Public OOD-01 text only, `$0.00` USD, zero retraining, pure CPU in Step 1 (zero LLM calls, zero GPU usage, blocked `LLAMASWAP_URL`). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) were never opened for text: only their document IDs were compared (`0` overlap). Zero `MV-149` fast-proposer hit/ceiling numbers, verifier responses, or verdicts were computed in Step 1 (`step2_run: false`, `llm_calls_made: 0`).

- **Row, rulings, and lane:** `MV-149` (`docs/todo-09-corpus.md`), `D-183` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-089`, `D-102`, `D-161`, `D-176`, `D-179`, `D-180`, `D-181`, `D-182`; lane `R313/A689`, pinned base `504ca9eb58d43ce20d78c3cecd06d3b3b516d4a7`, frozen on 2026-12-22 (UTC).
- **Code and tests:** `experiments/d183_mv149_graded_two_layer_verify.py` (caller: its own CLI; unwired by design in product code), `tests/test_d183_mv149_graded_two_layer_verify.py` (synthetic fixtures only, blocked `LLAMASWAP_URL`, mock local-LLM clients).
- **Private freeze:** `/work/embed-write/output/moves/mv149-r313/freeze.json`, SHA-256 `57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7` (strictly `1` file in `output/moves/mv149-r313/`, lease `336739aa3c`).

## 1. Motivation and scope

Prior audited rows isolated two multiplicative recall bottlenecks in the Stage-1 two-layer misplacement pipeline:

- Audited `MV-147` (`PR #1762`, merge `1d31d24a`) showed that focused single-candidate verification clears `5/5` validity bars at `100%` for both `c0.qwen3.8-27b-hq` and `c2.gemma-26b` and clears `G-05` precision (`qwen_top2` `P_op = 0.8077`) and clean-section false-flag (`FF_clean/doc = 0.0750`) bars, but remained below `G-05` recall (`R_exact = 42/181 = 0.2320`) under top-2 fast proposals and a binary prompt (`100%` `high` confidence).
- Audited `MV-148` (`PR #1765`, merge `0dff9f9e`) showed that adding `5` local-neighbor coherence features (`fast_local_coherence_logistic`, `10` fast features) improves Discovery CV `PR-AUC` (`partial_local_coherence_gain`), while expanding the proposal budget from top-2 to **top-4** targets the proposer recall bottleneck without neural retraining.

`MV-149` combines the frozen `MV-148` `fast_local_coherence_logistic` top-4 proposer (`k = min(4, n_eligible_sentences)`) with **graded `0–10` local-LLM slow verification** and **section-level `argmax` selection** on the exact `40` external Public OOD-01 documents and `181` perturbed + `181` clean multi-paragraph sections frozen in `MV-146` (`output/moves/mv146-r313/freeze.json`).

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
| `MV-142`–`MV-148` Part B teacher-agreed eligible multi-paragraph sections | `181` |
| Part B eligible paragraphs / sentences | `506` / `1,657` |
| Perturbed sections / clean sections (`MV-146` exact relocations & slots) | `181` / `181` |
| Sections with fewer than `4` eligible candidates | `0` |
| Perturbed-section top-4 fast candidates (`rank = 1..4`) | `724` |
| Clean-section top-4 fast candidates (`rank = 1..4`) | `724` |
| Total main candidate items (blind deterministic shuffled order, seed `149002`) | `1,448` |
| Deterministic repeat items (`15` perturbed-section + `15` clean-section candidates, seed `149003`) | `30` |
| Code-authored synthetic control sections (`8` clean-candidate + `8` misplaced-candidate, zero corpus text) | `16` |
| Total calls per local verifier (`16 + 1,448 + 30`) | `1,494` |
| Perturbed insertion-slot buckets (`start` / `middle` / `end`) | `28` / `128` / `25` |

## 3. Frozen evaluation design

- **Frozen fast-layer top-4 proposer (zero retraining, blind to perturbed/clean status):** loads `splits.public_ood.frozen_transfer_fits.fast_local_coherence_logistic` (`mean`, `std`, L2 logistic weights `w` and intercept `b` over `10` features) directly from pinned `output/moves/mv148-r313/results.json` (`be223d38…`), computes the exact `MV-148` `10` fast features (`5` `MV-145` centroid + `5` local-neighbor coherence in exact reading order) on every Part B eligible sentence in each section (perturbed: after applying the exact `MV-146` relocation; clean: unperturbed), ranks deterministically by `(-score, display_sent_idx)`, and selects top-`k` with `k = min(4, n_eligible_sentences)` (`fast_rank` in `1..k`).
- **Focused graded `0–10` blind candidate-verification prompt & strict 3-key JSON schema:** presents the full section (`P1..Pm`, `S1..Sk`) and highlights ONLY `candidate_display_sid` (currently in `candidate_current_pid`), in blind deterministic shuffled order (`SHUFFLE_SEED = 149002`), using the exact D-183 rubric (`0-2 = clearly fits its current paragraph`, `3-5 = somewhat awkward or ambiguous but acceptable`, `6-8 = likely belongs in another paragraph`, `9-10 = clearly misplaced intruder`; explicitly noting that many candidates fit fine and should score `0-5`). Strict JSON-only response: `{"misplacement_score": <int 0..10>, "target_paragraph": "P#"|null, "reason": "<short reason>"}`. Parser rejects bools/floats/strings/out-of-range scores, extra/missing keys, empty/oversized reasons, `score >= 6` without a valid non-current `P#`, and `score <= 5` with non-null `target_paragraph`; `temperature = 0`, `max_tokens = 1024`, `attempts = 2`, `timeout = 180.0 s`.
- **Canonical card-pinned local verifiers:** `qwen` (`c0.qwen3.8-27b-hq` -> `qwen_reads.jsonl`) and `gemma` (`c2.gemma-26b` -> `gemma_reads.jsonl`), append-only resumable JSONL journals; both require `verify-freeze --allow-step2`, active `gq` lease, and exact card-pinned model ID match.
- **Per-verifier validity bars (all `5` evaluated unrounded via exact `Fraction`):**
  1. `main_parse_rate >= 0.98` over the `1,448` main items (`>= 1,420/1,448`)
  2. `synthetic_accuracy >= 0.85` on the `16` synthetic items (`>= 14/16`; `score >= 6` + `target_paragraph == true_home_pid` for misplaced; `score <= 5` + `target_paragraph is None` for clean)
  3. `repeat_answered_twice >= 0.90` (`>= 27/30` repeat pairs parsed twice)
  4. `repeat_agreement`: binary agreement at `score >= 6` `>= 0.85` AND `|score_1 - score_2| <= 2` on `>= 0.85` of answered-twice repeats
  5. `zero_unmapped_ids = 100%` (`0` unknown `item_id`s or out-of-section `target_paragraph` values)
- **Six primary arms (`2,000`-draw whole-document cluster bootstrap over `40` Public OOD-01 docs, deterministic seeds `149100`–`149105`):**
  - Section-level `argmax` selection (`qwen_top4_argmax`, `gemma_top4_argmax`, `mean_top4_argmax` averaging both valid readers' `0..10` scores; pick single highest-scoring candidate per section, tie-breaking by ascending `fast_rank`, flag iff `score >= tau`), evaluated at:
    1. Preregistered fixed rubric cutoff **`score >= 6`** (`fixed_ge6`).
    2. Nested 5-fold doc-level OOF-calibrated **`tau_oof`** (`FOLD_SEED = 149004`, `tau in {0.0, 0.5, ..., 10.0}` on the 4 training folds maximizing `R_exact` subject to `P_op >= 0.70` and `FF_clean/doc <= 1.0`, falling back to highest `P_op` with `FF_clean/doc <= 1.0`, evaluated strictly out-of-fold).
  - Metrics per arm: `TP`, `FP_clean`, `FP_wrong_sent_in_perturbed`, `R_exact = TP / 181`, `P_op = TP / (TP + FP_clean + FP_wrong_sent_in_perturbed)`, `FF_clean_per_doc = FP_clean / 40`, `FF_total_per_doc`, threshold-free `PR-AUC` & `ROC-AUC`, and paired whole-document cluster bootstrap `Δ_R_exact` vs audited `MV-147` `qwen_top2` (reconstructed per-doc from pinned `output/moves/mv147-r313/qwen_reads.jsonl` + `mv147-r313/freeze.json`, verified against `mv147-r313/results.json`).
- **Descriptive beside (Step 2 `score` ONLY, deciding nothing):** fixed cutoffs `>= 5`, `>= 7`, `>= 8`; multi-flagging without section-argmax; `top2`/`top3` subsets of the same `top4` reads; score histograms (`0..10`) for true intruders vs perturbed negatives vs clean negatives; target-paragraph exact home accuracy; `slot_bucket` (`start` / `middle` / `end`) breakdown; `fast_proposer_ceiling` (`top1`–`top4`).

## 4. Exhaustive frozen verdict rules (D-183 verbatim)

Evaluated deterministically in strict order by `evaluate_verdicts` on unrounded figures (non-finite or missing values fail closed):

| Axis | Priority 1 | Priority 2 | Priority 3 | Priority 4 |
| --- | --- | --- | --- | --- |
| `verifier_validity_verdict` | `both_verifiers_valid`: both `qwen` and `gemma` clear all `5` validity bars | `one_verifier_valid`: exactly one verifier clears all `5` validity bars | `neither_verifier_valid`: neither verifier clears all `5` bars | — |
| `two_layer_graded_operational_verdict` | `not_measured`: if `neither_verifier_valid` (zero valid primary arms) | `graded_two_layer_clears_g05_bar`: any valid primary arm at `fixed_ge6` or `tau_oof` clears `P_op >= 0.70`, `R_exact >= 0.50`, AND `FF_clean_per_doc <= 1.0` | `graded_two_layer_improves_over_mv147`: not `clears`, AND any valid primary arm has `P_op >= 0.70`, `FF_clean_per_doc <= 1.0`, `R_exact >= 0.35`, AND paired `Δ_R_exact` over `MV-147` `qwen_top2` has CI lo `> 0.0` | `graded_two_layer_insufficient_for_g05`: otherwise |

No flag, gate, or default changes under any verdict.

## 5. Exact Step 2 commands (parallel `c0` and `c2` with D-089 unloads)

Run Step 2 **only** after independent D-034 blind-freeze audit and merge of Step 1, from a clean worktree at the merged head:

```sh
set -euo pipefail

# 1. Verify blind freeze before any Step 2 LLM call
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-149 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d183_mv149_graded_two_layer_verify verify-freeze --out /work/embed-write/output/moves/mv149-r313

# 2. Run c0 (qwen) and c2 (gemma) in parallel, each with mandatory D-089 unload on exit
(
  trap '/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-149 qwen unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c0.qwen3.8-27b-hq' EXIT
  /work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 90m -n "embed-write MV-149 Step 2 read-qwen" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d183_mv149_graded_two_layer_verify read-qwen --out /work/embed-write/output/moves/mv149-r313 --model c0.qwen3.8-27b-hq
) &
PID_QWEN=$!

(
  trap '/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-149 gemma unload" -- bash -c '\''n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"'\'' _ c2.gemma-26b' EXIT
  /work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 90m -n "embed-write MV-149 Step 2 read-gemma" -- env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d183_mv149_graded_two_layer_verify read-gemma --out /work/embed-write/output/moves/mv149-r313 --model c2.gemma-26b
) &
PID_GEMMA=$!

wait "$PID_QWEN"
wait "$PID_GEMMA"

# 3. Score on pure CPU and verify Step 2 directory hygiene
/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-149 Step 2 score" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d183_mv149_graded_two_layer_verify score --out /work/embed-write/output/moves/mv149-r313
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-149 verify-freeze step2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none /work/embed-write/.venv/bin/python -m experiments.d183_mv149_graded_two_layer_verify verify-freeze --allow-step2 --out /work/embed-write/output/moves/mv149-r313
```

An independent D-023 clean-room audit follows Step 2.

## 6. Frozen SHA-256 pins

- **Private freeze (`output/moves/mv149-r313/freeze.json`):** `57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7`
- **Manifest (`main_items` + `repeat_items`):** `f9fb6631dc12ad1d9ab6e94b6ff2943ff2b08149055b82886dcc8b7f3b153bf1`
- **Prompt template:** `6efbc5c217e2f5545895ca0898c09e26a051ba3f6f5ddd0c6e02efdf213c38b0`
- **Synthetic cases (`16`):** `a8aa8479ad76c9bce9d94df906aee8683e7a49380823acfefc01f36f3b899293`

- **Code closure (`16` files):**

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
8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d  experiments/move_tagger_multi.py
```

- **Pinned upstream inputs (`13` files):**

```text
366755801a5b0702b75b0e365b5ba727d9390ca96d3971cab46401e66a1392d8  mv146/freeze.json
be223d386e48438649b388c750c9d9b449f3bab0c5bcb44a3d65f93d0293e5b8  mv148/results.json
450f163d110342160f02dcb9f3afda61653f4819e319cb2ec0fff560baecfe36  mv147/freeze.json
959be74c19070a8cd2517a3e751d006c01a3d41d8a71c2b282cb4050e53651f0  mv147/qwen_reads.jsonl
9488c88e10ae74f8e4a740c692cca8ab320d43bf199fcdfed706f0a288c0bd28  mv147/results.json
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

- **LLM-built and provisional:** both local slow-layer verifiers (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`), the `MV-148` fast-layer logistic transfer fit, the `MV-141` `ModernBERT-large` student predictions, and the `MV-134` Part B eligibility filter are LLM-built. **No person judged a sentence.**
- **Public text only & zero retraining:** evaluated exclusively on external Public OOD-01 (`40` documents, `arxiv` and `gutenberg`) using the frozen `MV-148` transfer fit without retraining. Locked private `test_half` (`29` documents), private discovery (`24` / `33` documents), and `MV-33` (`7` documents) are completely untouched (`0` overlap). Zero corpus document IDs or corpus sentences appear in this record or in tracked code/tests.
- **Not a `G-05` pass:** planted single-sentence cross-paragraph relocations are synthetic perturbations rather than naturally occurring expert-marked misplacements; unwired by design in product code; changes no flag, gate, or default.
