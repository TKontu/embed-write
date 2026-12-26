# G-02.3 Live Local-LLM 3-Arm Steering Pilot (R313 / A789)

- **Round / Assignment:** R313 / A789 (`G-02-live-3arm-steering-pilot`)
- **Basis:** **LLM-built / public-OOD provisional** (`reference_provenance = "llm_built"`, `expert_count = 0`, `$0.00` USD, **not a `G-02` gate verdict**). Uses exclusively public open-license OOD-01 passages from read-only `/work/embed-write/output/distill-r313/{documents.jsonl,labels.jsonl,vectors.jsonl}` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`. Zero private corpus text, zero private annotations, zero `test_half`, zero edit logs.
- **Cost:** `$0.00` USD (strictly offline/local-only via LAN `llama-swap`, invariant `I9`).
- **Untracked artifact (gitignored, `0o600` atomic write, counts-only, zero raw text):**
  - `/work/embed-write/output/g02-3arm-pilot-r313/summary.json` (`33,253` bytes, mode `0600`)
  - `sha256`: `cac189f96598d870c8b1a3707ab93084f7fd171de20ecff50fd809f99a463032`

## 1. Architecture & Guardrails

`generation/live_g02_3arm_pilot.py` implements an offline, stdlib-top-level-only 3-arm `G-02.3` steering pilot connecting:

- **EX-01 / EX-02 / EX-03 (`analysis/exemplar_index.py`):** Fits a `128`-dim document-centered PCA projection (`fit_pca_projection(..., n_components=128, center_by_document=True)`, `D-193`) and builds `ExemplarIndex.from_passages(...)` strictly from the `31` PT-01 train-split public OOD-01 documents (`1,022` paragraph passages, `0` overlap with the `9` held-out documents).
- **GE-01..GE-06 (`generation/context.py`, `generation/exemplars.py`, `generation/llm_client.py`, `generation/propose.py`, `generation/run_record.py`):** Generates `n_candidates = 2` candidates per request through `GE-04` `LLMClient` wrapped by `LocalGatewayLLMClient` (loopback-only by default, explicit RFC1918 LAN opt-in, proxies disabled via `ProxyHandler({})`, redirects refused, 4 MiB cap, optional `Authorization: Bearer <LOCAL_LLM_API_KEY>`). Verifies `GE-06` run-record SHA-256 `run_id`, JSON round-trip, and `replay()` on every arm's output.
- **VF-01..VF-10 (`service/verify_panel.py`, `service/proposal_rerank.py`):** Attaches `VerificationPanel` (`VF-03` literal support/numbers, `VF-06` length delta, gated axes marked `status="not_available"` per `I6`) and runs `VF-09` `rerank_proposal(...)` with zero aggregate quality score (`I8` / `VF-10`).
- **Invariants (`I4`, `I6`, `I8`, `I9`, `D-197`):** Unwired by design in live server/editor UI; `analysis/signals.py` and default-OFF `I6` flags untouched (`i6_default_enabled_signals = 0`); zero top-level `numpy`/`onnxruntime`/`torch`/`transformers`/`scipy`/`sklearn` imports.

## 2. Dataset Split & Stratified Sampling (`0` Train/Held-Out Overlap)

- **PT-01 whole-document split (`held_out_fraction = 0.2`, `split_seed = 0`):**
  - Train documents: `31` (`1,022` indexed paragraph passages; `128`-dim document-centered PCA).
  - Held-out documents: `9` (`train_held_out_overlap = 0`).
  - Eligible held-out passages (buckets with `>= 3` distinct train documents): `249`.
- **Deterministic stratified held-out sample (`sample_seed = 42`, `count = 12`):**
  - `12` passages spanning all `9` held-out documents and all `7` eligible move labels:
    - `define_or_classify`: `3`
    - `describe_method_or_procedure`: `3`
    - `compare_or_contrast`: `2`
    - `explain_mechanism_or_cause`: `1`
    - `other`: `1`
    - `provide_background_or_context`: `1`
    - `report_finding_or_observation`: `1`
  - Section types: `body` (`7`), `methods` (`5`).
- **Input SHA-256 digests:**
  - `documents.jsonl`: `49b79c9e0522aa5eb01a4c0e5bbf2019c2da4ef9ab20ebe3846913f637611244`
  - `labels.jsonl`: `2b94cb4e3c09ce15721cf960c9a2c8dabfc32933a472d9999459bfeb0b423b94`
  - `vectors.jsonl`: `ae7a13b663a3c4b63b76a02efa0e6abc45ef2f935276c8b644e8734ab4e84381`
  - `public.jsonl`: `81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7`

## 3. Live Local-LLM Execution (`gq` D-069 / D-089 / D-196)

- **Lease ID:** `9036759b2c` (`llm=gemma-26b-gguf`, `$GQ_MODEL=gemma-26b-gguf`, duration `2m 19s`, pilot wall time `111.385 s`).
- **In-lease unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (via `/work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1` inside lease `9036759b2c`).
- **Sampling config:** `n_candidates = 2`, `seed = 42`, `temperature = 0.3`, `top_p = 0.9`, `max_tokens = 256`, near-duplicate `cutoff = 0.95`, Arm B/C `exemplar_limit = 3`, `max_per_document = 1`.

### 3-Arm Comparison (LLM-built / public-OOD provisional, `expert_count = 0`, `$0.00` USD)

| Metric | Arm A (`plain`) | Arm B (`exemplars`) | Arm C (`exemplars_critic`) |
| --- | ---: | ---: | ---: |
| Requests attempted / succeeded / failed | `12 / 12 / 0` | `12 / 12 / 0` | `12 / 12 / 0` |
| Generation success rate | `1.0000` (`100%`) | `1.0000` (`100%`) | `1.0000` (`100%`) |
| Latency — median (ms) | `4912.06` | `4421.41` | `4421.66` |
| Latency — p95 (ms) | `8748.25` | `4670.66` | `4670.83` |
| Latency — mean / max (ms) | `5246.82` / `13187.53` | `4029.45` / `4710.76` | `4029.98` / `4710.98` |
| Exemplars retrieved (total / mean) | `0` / `0.0` | `36` / `3.0` | `36` / `3.0` |
| Same-document exemplar leaks (`GE-02`/`EX-02`) | `0` | `0` | `0` |
| `max_per_document = 1` violations (`EX-03`) | `0` | `0` | `0` |
| Raw / dropped / kept candidates | `24 / 1 / 23` | `24 / 1 / 23` | `24 / 1 / 23` |
| Deduplication rate (`cutoff = 0.95`) | `0.0417` (`4.17%`) | `0.0417` (`4.17%`) | `0.0417` (`4.17%`) |
| `VF-03` literal support preserved (`preserved / checked`) | `4 / 23` (`17.39%`) | `3 / 23` (`13.04%`) | `3 / 23` (`13.04%`) |
| `VF-06` word delta (min / median / p95 / max) | `-5 / +98 / +173.2 / +179` | `-5 / +96 / +157.1 / +161` | `-5 / +96 / +157.1 / +161` |
| `VF-06` word ratio (min / median / p95 / max) | `0.91 / 2.15 / 8.50 / 9.69` | `0.91 / 2.14 / 8.27 / 9.75` | `0.91 / 2.14 / 8.27 / 9.75` |
| `VF-09` rerank top-1 shift rate | n/a | n/a | `0.0000` (`0 / 12`) |
| `VF-09` rerank overhead (median / p95 ms) | n/a | n/a | `0.1866` / `2.2584` |
| `GE-06` reproducibility verified | `true` | `true` | `true` |
| Gated axes (`VF-01/02/04/05`) all `not_available` (`I6`) | `true` | `true` | `true` |

### Observations

1. **Zero leaks & deterministic retrieval:** Every Arm B/C request retrieved `3` distinct train-split exemplars (`36 / 36` total) with `0` same-document leaks, `0` `max_per_document = 1` violations, and `0` train/held-out document overlap.
2. **Latency profile:** Arm A's max latency (`13,187.53 ms`) reflects the cold load of `c0.gemma-26b-gguf` on the first request; once warm, Arm B (`4,421.41 ms` median) ran slightly faster than Arm A (`4,912.06 ms` median), and Arm C's `VF-09` rerank added `< 0.2 ms` median (`2.44 ms` max) overhead.
3. **Length expansion & `VF-03` literal support under bare `GE-01` prompt:** Because `GE-04` `LLMClient` sends the canonical `GE-01` user prompt without an extra system-prompt constraint, `gemma-26b-gguf` expanded passages by a median of `+96` to `+98` words (`~2.14x` word ratio), causing `VF-03` literal token preservation to register `17.39%` (Arm A) and `13.04%` (Arm B/C). Arm B showed a slightly tighter upper tail on word expansion (`p95 = +157.1`, `max = +161` vs Arm A `p95 = +173.2`, `max = +179`). Tightening prompt constraints for length and literal token preservation is a concrete input for `G-02.3` prompt design.
4. **Strict `I6` gating in Arm C:** With `G-08`, `G-02`, `G-05`, and `G-06` default-OFF (`i6_default_enabled_signals = 0`), `VF-09` `rerank_proposal` ran with `gate_active = false`, `hidden_candidates_total = 0`, and `top_1_shift_rate = 0.0` (preserving candidate index order while verifying zero aggregate quality scores). Unit tests additionally verify `top_1_shift_rate = 1.0` when `Move preserved` critic entries are populated.

## 4. Verification

- **Offline TDD unit tests (`tests/test_live_g02_3arm_pilot.py`):** `8 / 8` passed (`0` skips; TDD red `ModuleNotFoundError` observed prior to implementation).
- **Signal gates (`python -m analysis.signal_gates`):** `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit `0`).
- **Level lint (`scripts/lint_levels.py`):** `0` violations (exit `0`).
- **No-aggregate lint (`scripts/lint_no_aggregate.py`):** `0` violations (exit `0`).
- **Full offline gate (`gq` `cpu:8` lease `9cce4f14d1`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`):** `Ran 9082 tests in 867.4 s, skipped=64: OK` (`485` files, child math threads `1`, peak child RSS `2092 MiB`).

## 5. Residuals

- **Public OOD / provisional only (`expert_count = 0`):** All figures are LLM-built provisional metrics on `12` public open-license OOD-01 passages (`$0.00` USD), not a `G-02` gate verdict and not evaluated on private corpus documents or expert annotations.
- **Unwired by design (`I4` / `I6`):** `generation/live_g02_3arm_pilot.py` is not wired into `service/live_analysis_server.py` or the editor UI; all gated verification axes (`VF-01`, `VF-02`, `VF-04`, `VF-05`) remain `status="not_available"` until their gates pass.
- **Dense candidate deduplication:** Near-duplicate removal used the stdlib-only `HashedVectorEmbedder` (`dim = 128`, `Level.BLOCK`, `cutoff = 0.95`) rather than an extra BGE-M3 embedding pass.
- **CPU thread cap note on GPU lease:** `gq` noted peak `9.6` threads during the brief `128`-dim NumPy PCA SVD setup inside the `llm=gemma-26b-gguf` lease; future runs invoking `fit_pca_projection` inside an LLM lease should cap `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2` or add `cpu:2`.
