# GE-03 / VF-01..VF-10 Live Local-LLM Proposal & Verification Pilot (R313 / A776)

- **Round / Assignment:** R313 / A776 (`GE-03-live-proposal-pilot`)
- **Basis:** **LLM-built / synthetic provisional** — `8` public open-license OOD passages (`arxiv_cs`, `arxiv_econ_soc`) from read-only `/work/embed-write/output/moves/mv136-r313/public.jsonl` paired with LLM-built provisional move labels from `/work/embed-write/output/distill-r313/{labels.jsonl,documents.jsonl}`; `expert_count = 0`, zero private corpus text, zero private annotations, zero `test_half`, zero edit logs, zero repo `.env` reads, not a `G-02`/`G-08` gate verdict.
- **Cost:** `$0.00` USD (strictly local offline compute via `llama-swap`, invariant `I9`).
- **Untracked artifacts (gitignored, `0o600` atomic writes):**
  - `/work/embed-write/output/ge03-live-proposal-r313/summary.json` (`sha256`: `b55d7ab3ff2227c3b8c0b1d375fc36bdf893b8ccce660887bc6ac47d624a5adb`)
  - `/work/embed-write/output/ge03-live-proposal-r313/run_records.jsonl` (`sha256`: `e3d90e04c4179ccc0aa9a101f8708aeddff30b985e9813b37623d9cfb3e76aff`, `8` canonical `GenerationRunRecord` entries)

## 1. Scope and Adapter Design

`generation/live_proposal_pilot.py` adds a stdlib-only, offline/local-only live proposal pilot (zero top-level `numpy`, `torch`, `transformers`, `onnxruntime`, `scipy`, or `sklearn` imports per `I9`) connecting:

- `generation/context.py` (`build_context`, `Section`, `Passage`, `GE-01`)
- `generation/exemplars.py` (`Exemplar`, `select_exemplars`, `render_prompt`, `GE-02`)
- `generation/candidates.py` (`vary_sampling`, `remove_near_duplicates`, `GE-03`)
- `generation/propose.py` (`propose`, `Proposal`, `GE-03`)
- `generation/run_record.py` (`GenerationRunRecord`, `SamplingParams`, `compute_run_id`, `to_json`, `from_json`, `replay`, `GE-06`)
- `service/verify_panel.py` (`build_panel`, `VerificationPanel`, `AXIS_ORDER`, `VF-01..VF-10`)
- `service/vectors.py` (`Level.BLOCK`, `LevelVector`, `cosine`, `I2`)

Key guardrails implemented:

- **Local-only URL guard (`LlamaSwapProposalClient`):** Strict loopback-only by default (`allow_lan=False`; accepts `localhost`, `127.0.0.1`, `::1`; rejects IPv4-mapped IPv6 `::ffff:127.0.0.1`, embedded credentials, query/fragment, and all non-loopback hosts). Explicit `allow_lan=True` opt-in allows RFC1918 local LAN addresses (e.g. `192.168.0.94:9292`) while continuing to refuse all public/remote internet hosts. Disables proxies (`ProxyHandler({})`), refuses HTTP redirects, caps responses at `4 MiB`, and executes deterministic retry-free completions.
- **Offline embedder (`HashedVectorEmbedder`):** Pure-stdlib SHA-256 feature-hashed unit vector adapter (`dim=128`, `Level.BLOCK`) supplying `propose(..., embed=...)` for `remove_near_duplicates` without external dependencies.
- **Unwired by design (`I5` / `I6`):** Not wired into `service/live_analysis_server.py` or the editor UI; nothing is applied to any document or logged as an edit; `G-02`/`G-08` remain default-OFF and gated verification axes (`Move preserved`, `Meaning preserved`, `Register fit`, `Grammar`) remain `status="not_available"`.
- **Zero aggregate score (`I8` / `VF-10`):** Enforced both at runtime (`_assert_no_i8_keys`) and statically via `scripts/lint_no_aggregate.py`.

## 2. Live Local-LLM Pilot Execution (`gq` D-069 / D-196 / D-089)

- **Exact command:**

```sh
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 15m -n "embed-write R313/A776 GE-03 live proposal pilot" -- bash -c '
  set -o pipefail
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m generation.live_proposal_pilot --model "$GQ_MODEL" --out /work/embed-write/output/ge03-live-proposal-r313
  rc=$?
  /work/embed-write/.venv/bin/python scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

- **`gq` lease ID:** `75b78ce9b2` (`llm=gemma-26b-gguf`, `43 s` wall duration, `1 m` of `15 m` estimated)
- **`$GQ_MODEL`:** `gemma-26b-gguf`
- **Model unload (`D-089` / `D-196`):** `unloaded: c0.gemma-26b-gguf` (executed inside lease `75b78ce9b2` via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`)
- **`summary.json` SHA-256:** `b55d7ab3ff2227c3b8c0b1d375fc36bdf893b8ccce660887bc6ac47d624a5adb`
- **`run_records.jsonl` SHA-256:** `e3d90e04c4179ccc0aa9a101f8708aeddff30b985e9813b37623d9cfb3e76aff`

### Aggregate Pilot Metrics (LLM-built / provisional, `expert_count = 0`, `$0.00` USD)

| Metric | Observed Value | Requirement / Invariant |
| --- | --- | --- |
| Requests attempted / succeeded / failed | `8` / `8` / `0` | Bounded public OOD pilot (`6`–`12` passages) |
| Distinct documents / section types / moves | `8` / `3` (`background`, `introduction`, `methods`) / `6` | Cross-document public OOD diversity |
| `same_document_exemplar_leaks` | `0` | `GE-02` (`0` same-document exemplars across all live prompts) |
| `reproducibility_verified` | `true` | `GE-06` (`run_id` SHA-256, JSON round-trip, `replay()` verified) |
| Raw candidates (`n = 3` per request) | `24` | `GE-03` (`vary_sampling` seeds `42, 43, 44`) |
| Near-duplicates dropped (`cutoff = 0.95`) | `5` | `GE-03` (`remove_near_duplicates`, `HashedVectorEmbedder` `dim=128`) |
| Kept candidates paneled | `19` | `VF-01..VF-10` (`VerificationPanel` attached to every kept candidate) |
| `Support preserved` (`VF-03`, literal) | `16 / 19` preserved (`84.2%`) | `deterministic-literal` token multiset diff |
| Gated axes (`VF-01/02/04/05`) | All `status="not_available"` | `I6` (`G-02`/`G-08` remain default-OFF) |
| `i8_zero_aggregate_verified` | `true` | `I8` / `VF-10` (zero aggregate quality/coherence/ranking score) |
| Request latency (`min` / `median` / `mean` / `max`) | `2283.21` / `3853.52` / `4886.01` / `13012.27 ms` | Max includes cold `c0.gemma-26b-gguf` load; `39.1056 s` total wall time |

### Per-Request Breakdown (counts-only, zero corpus quotes)

| Case ID | Section Type | Move (LLM-built) | Exemplars (Leaks) | Raw / Drop / Kept | Support Literal OK | Word Deltas (`VF-06`) | Latency (ms) | `run_id` (prefix) |
| --- | --- | --- | --- | --- | --- | --- | ---: | --- |
| `arxiv_cs__2612.24974__sec-1__p0000` | `introduction` | `explain_mechanism_or_cause` | `2` (`0`) | `3 / 0 / 3` | `0 / 3` | `[-20, -18, -19]` | `13012.27` | `ac644708777c` |
| `arxiv_cs__2612.25039__sec-1__p0001` | `introduction` | `provide_background_or_context` | `2` (`0`) | `3 / 0 / 3` | `3 / 3` | `[25, 20, 14]` | `6577.74` | `65e333476f95` |
| `arxiv_cs__2612.25083__sec-1__p0000` | `introduction` | `describe_method_or_procedure` | `2` (`0`) | `3 / 0 / 3` | `3 / 3` | `[-31, -28, -18]` | `4494.21` | `96feeb0087d2` |
| `arxiv_cs__2612.25133__sec-1__p0005` | `introduction` | `report_finding_or_observation` | `2` (`0`) | `3 / 0 / 3` | `3 / 3` | `[4, 0, -1]` | `2424.49` | `df675ac1c87b` |
| `arxiv_cs__2612.25141__sec-1__p0006` | `introduction` | `propose_or_recommend` | `1` (`0`) | `3 / 2 / 1` | `1 / 1` | `[5]` | `2283.21` | `81833e8d0a9f` |
| `arxiv_econ_soc__2612.19432__sec-2__p0000` | `background` | `provide_background_or_context` | `2` (`0`) | `3 / 1 / 2` | `2 / 2` | `[4, 6]` | `4269.27` | `1403380cd940` |
| `arxiv_econ_soc__2612.22043__sec-2__p0001` | `methods` | `define_or_classify` | `2` (`0`) | `3 / 1 / 2` | `2 / 2` | `[18, 16]` | `3437.76` | `e6dbd93e7bfd` |
| `arxiv_econ_soc__2612.22292__sec-2__p0000` | `methods` | `provide_background_or_context` | `2` (`0`) | `3 / 1 / 2` | `2 / 2` | `[-2, -1]` | `2589.15` | `e48815f1ed14` |

*(Observation: On `arxiv_cs__2612.24974__sec-1__p0000`, `VF-03` literal support check flagged `0/3` preserved because the rewrite compressed citation-heavy prose; all other `7` cases achieved `16/16` literal support preservation. This illustrates the complementary role of deterministic `VF-03` checks alongside future `VF-02`/`G-08` entailment checks.)*

## 3. Verification

- Offline TDD unit tests (`tests/test_live_proposal_pilot.py`): `9/9` passed (`0` skips; TDD red `ModuleNotFoundError` observed prior to implementation).
- Signal gates (`python -m analysis.signal_gates`): `6 kinds, 6 gates, 1 passed, 0 violation(s)` (exit 0).
- Level lint (`python scripts/lint_levels.py generation/live_proposal_pilot.py tests/test_live_proposal_pilot.py`): `0` violations (exit 0).
- No-aggregate lint (`python scripts/lint_no_aggregate.py generation/live_proposal_pilot.py`): `0` violations (exit 0).
- Full Python gate (`gq` lease `1199b49bf1`, `cpu:8`, `OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8`, `--jobs 8`): `Ran 9039 tests in 961.4 s, skipped=64: OK` (`479` files, child math threads `1`, peak child RSS `2108 MiB`).

## 4. Residuals

- **Public OOD / provisional only (`expert_count = 0`):** This pilot used `8` public open-license OOD passages with LLM-built provisional move labels (`$0.00` USD). No private corpus documents, private annotations, `test_half`, edit logs, or repo `.env` were read, and this is not a `G-02`/`G-08` gate verdict.
- **Unwired by design (`I5` / `I6`):** `generation/live_proposal_pilot.py` is not wired into `service/live_analysis_server.py` or the editor UI; `G-02`/`G-08` remain default-OFF and gated verification axes (`VF-01`, `VF-02`, `VF-04`, `VF-05`) remain `status="not_available"`.
- **Hashed-vector deduplication vs. dense BGE-M3:** Live candidate near-duplicate removal used the stdlib-only `HashedVectorEmbedder` (`dim=128`, `Level.BLOCK`, `cutoff=0.95`) to stay strictly stdlib-only at module top level without an extra GPU embedding lease; wiring dense BGE-M3 candidate deduplication remains a follow-up.
- **Large-scale latency untested:** The pilot bounded execution to `8` requests (`24` raw candidates) with a `4 MiB` response cap; multi-session concurrent proposal throughput remains untested.

---

## 5. R313 / A862: 3-Model RTX 3090 Full-Panel Verification & Critic-Rerank Replay (`GE-03` / `VF-01`..`VF-10` / `RG-01` / `RG-04`)

- **Round / Assignment:** R313 / A862 (`GE-03-vf07-full-panel-3model-replay`)
- **Basis & Provenance:** **LLM-built / public-OOD provisional** — replays the `8` saved `GenerationRunRecord` entries (`24` raw candidates from `R313/A776`, zero LLM re-generation) against a train-only `RG-01` profile fit on the `32` disjoint `distill-r313` train documents (`6,243` sentences, `zero_doc_leakage = true`); `expert_count = 0`, `$0.00` USD, strictly offline (`local_files_only = True`, `I9`), `G-02`/`G-06`/`G-08` remain default-OFF (`I6`), **not a gate verdict**.
- **Exact command (`gq` D-069 / D-081):**

```sh
/work/gpuqueue/bin/gq run -c gpu.3090:1 -c cpu:4 -e 5m -n "embed-write R313/A862 ge03 full-panel replay" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /opt/venv/bin/python3 -m generation.live_proposal_pilot --replay-full-panel \
    --run-records /work/embed-write/output/ge03-live-proposal-r313/run_records.jsonl \
    --distill-dir /work/embed-write/output/distill-r313 \
    --public-jsonl /work/embed-write/output/moves/mv136-r313/public.jsonl \
    --hf-model-dir /work/embed-write/output/hf-rhetorical-moves-v1 \
    --device cuda \
    --out /work/embed-write/output/ge03-live-proposal-r313/full-panel
```

- **`gq` lease ID:** `4b9d1d5a54` (`gpu.3090:1`, `cpu:4`, `CUDA_VISIBLE_DEVICES=0`, `NVIDIA GeForce RTX 3090`; `gq` reported `4.6 / 24 GB` GPU memory, `0.6` avg / `0.8` peak threads of `4` claimed, `2 m` of `5 m` estimated)
- **D-081 thread cap:** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
- **Untracked artifact (gitignored, `0o600` atomic write, zero raw prose/sentence/candidate text):**
  - `/work/embed-write/output/ge03-live-proposal-r313/full-panel/full_panel_replay_summary.json` (`sha256`: `5c9645d6424b81f8d085bc459bc77e7a548e4823f35a3840d0c7a5d7015eb8af`, `17,635` bytes, mode `0o600`)

### 5.1 Co-Resident 3-Model RTX 3090 Footprint & Latencies

All three models were held co-resident in RTX 3090 VRAM simultaneously (`co_resident_loaded_vram_mb = 3771.67 MB`, peak PyTorch allocated CUDA VRAM = `4011.66 MB`, total wall time = `80.0974 s`):

| Model / Stage | Precision | Load (s) | Infer / Fit (s) | Notes |
| --- | --- | ---: | ---: | --- |
| `BAAI/bge-m3` (`local_files_only=True`) | `bf16` | `7.7841` | `0.3069` | `32` pilot texts (`8` originals + `24` raw candidates) |
| `ModernBertFastPathScorer` (`hf-rhetorical-moves-v1`) | `bf16` SDPA | `3.3158` | `21.0624` | `6,243` train sentences + `16` pilot texts |
| `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`local_files_only=True`) | `fp16` | `3.0849` | `3.6778` | `16` bidirectional NLI calls (`8` kept candidates × `2`) |
| `RG-01` `block_l2` profile fit (`alpha=0.25`, `dim=1051`) | stdlib | — | `28.1726` | Single-pass stream over `distill-r313/vectors.jsonl` (`32` train docs, `zero_doc_leakage=true`) |

### 5.2 Dense `BAAI/bge-m3` vs `HashedVectorEmbedder` `GE-03` Deduplication (Closes `A776` Residual #3)

Pairwise candidate cosines across the `24` within-request pairs (`Level.BLOCK`):
- `HashedVectorEmbedder` (`dim=128`): `min = 0.8653`, `median = 0.9264`, `mean = 0.9266`, `max = 1.0000`
- Dense `BAAI/bge-m3` (`bf16`): `min = 0.9593`, `median = 0.9845`, `mean = 0.9837`, `max = 1.0000`

| Cutoff (`Level.BLOCK`) | `HashedVectorEmbedder` (Raw / Drop / Kept) | Dense `BAAI/bge-m3` (Raw / Drop / Kept) | Exact Per-Record Set Agreement |
| --- | --- | --- | --- |
| `0.95` | `24 / 5 / 19` | `24 / 16 / 8` | `1 / 8` records |
| `0.90` | `24 / 11 / 13` | `24 / 16 / 8` | `3 / 8` records |

*(Finding: Meaning-preserving rewrites from `gemma-26b-gguf` under `vary_sampling` have dense `BAAI/bge-m3` pairwise cosine `>= 0.9593` on every pair, so `cutoff = 0.95` and `0.90` collapse every request to `1` kept candidate. Production dense `GE-03` deduplication will need either a higher dense cutoff such as `0.985–0.995` or stronger decoding/instruction diversity.)*

### 5.3 Per-Axis `VF-01`..`VF-06` Results (`8` Dense-Kept Candidates, Provisional `require_gate=False`)

| Axis | Implementation | Observed Provisional Outcome |
| --- | --- | --- |
| `VF-01` Move preserved | `service/move_check.py` + `ModernBertFastPathScorer` | `3 / 8` (`37.5%`) preserved; confidence `min=0.4764 / median=0.7591 / mean=0.7107 / max=0.9618` |
| `VF-02` Meaning preserved | `service/meaning_check.py` + bidirectional DeBERTa NLI | `7 / 8` (`87.5%`) preserved, `0` contradicted; entailment `min=0.0022 / median=0.9590 / mean=0.8169 / max=0.9985` |
| `VF-03` Support preserved | `service/support_check.py` (literal diff) | `7 / 8` (`87.5%`) preserved |
| `VF-04` Register fit | `service/register_fit_check.py` (`RG-01` `block_l2` `alpha=0.25`) | `4 / 8` (`50.0%`) improved; `dist_before` mean `0.4405` vs `dist_after` mean `0.4512`, improvement mean `-0.0108` (`[-0.1419, +0.1153]`) |
| `VF-06` Length delta | `service/length_delta.py` | `word_delta`: `min=-31 / median=4.0 / mean=0.375 / max=25` |

*(Cross-axis observation: On `arxiv_cs__2612.24974__sec-1__p0000`, the single rewrite that failed `VF-03` literal support (`0/1`) also failed `VF-02` bidirectional entailment (`0.0022`), confirming strong agreement between literal support loss and NLI entailment failure on citation-compressed rewrites.)*

### 5.4 `VF-08` Filter Sweep & `VF-09` Critic Rerank

| Mode / Threshold | `gate_active` | Visible / Hidden (`Hidden Rate`) | Zero-Visible Proposals | `VF-09` `ordering_kind` | `VF-09` `top_1_shift_rate` |
| --- | --- | --- | ---: | --- | --- |
| Default-OFF (`require_gate=True`) | `false` | `8 / 0` (`0.0%`) | `0` | `"default"` | `0 / 8` (`0.0%`) |
| Provisional `0.50` | `true` | `7 / 1` (`12.5%`) | `1` | `"default"` | `0 / 7` (`0.0%`, `0` multi-cand) |
| Provisional `0.70` | `true` | `7 / 1` (`12.5%`) | `1` | `"default"` | `0 / 7` (`0.0%`, `0` multi-cand) |
| Provisional `0.85` | `true` | `5 / 3` (`37.5%`) | `3` | `"default"` | `0 / 5` (`0.0%`, `0` multi-cand) |

### 5.5 Invariants & Replay Residuals

- **Invariants verified:** `I2` (`CrossLevelError` raised on `level="block"` against `level="sentence"` profile), `I4` (signal contracts preserved), `I5` (`ordering_kind == "default"`, zero document edits), `I6` (`0` gated model calls, `0` active gated axes, `0` default hidden candidates, `0` default rerank shifts under `require_gate=True`), `I8`/`VF-10`/`D-197` (zero banned or aggregate keys), `I9` (zero top-level `torch`/`transformers`/`numpy`/`onnxruntime` imports, `local_files_only=True`, `$0.00` USD).
- **Replay residuals:**
  - **Public OOD / provisional only (`expert_count = 0`):** Not a `G-02`/`G-06`/`G-08` gate verdict; gates remain default-OFF.
  - **Dense `cutoff=0.95` collapses multi-candidate sets:** Because `BAAI/bge-m3` pairwise cosines across the `24` saved `gemma-26b-gguf` candidates were all `>= 0.9593`, only `1` candidate per request survived `cutoff=0.95`, leaving `0` multi-candidate proposals for live `VF-09` top-1 shift measurement (multi-candidate `VF-09` top-1 shifting is exercised in offline unit tests). Tuning dense dedup cutoffs (`0.985–0.995`) or increasing generation diversity remains a follow-up.

---

## 6. R313 / A866: RTX A2000 Dense `BAAI/bge-m3` Dedup Cutoff Calibration (`GE-03` / `VF-07` / `VF-09`)

- **Round / Assignment:** R313 / A866 (`GE-03-dense-dedup-cutoff-calibration`)
- **Basis & Provenance:** **LLM-built / public-OOD provisional** — single-pass 3-model scoring of all `24` raw candidates across the `8` saved `R313/A776` `GenerationRunRecord` entries (zero LLM re-generation) against a train-only `RG-01` `block_l2` (`alpha=0.25`) profile fit on the `32` disjoint `distill-r313` train documents (`6,243` sentences, `zero_doc_leakage = true`), followed by in-memory dense `BAAI/bge-m3` dedup cutoff calibration (`0.900..0.995`); **`expert_count = 0`, `$0.00` USD, strictly offline (`local_files_only = True`, `HF_HUB_OFFLINE = 1`, `I9`), `G-02`/`G-06`/`G-08` remain default-OFF (`I6`), not a gate verdict**.
- **PR #1955 Nit Closures:** Hoisted `_kept_indices` to module level in `generation/live_proposal_pilot.py`, guarded `first_c_idx` in `run_full_panel_replay` against an empty `dense_primary_kept_indices[0]` (raises clear `ValueError` if all records are empty), and recorded observed `filt.gate_active` instead of hardcoded `True` in `provisional_filter_sweep[t_key]`.
- **Exact command (`gq` D-069 / D-081 / D-209):**

```sh
/work/gpuqueue/bin/gq run -c gpu.a2000:6GB -c cpu:4 -e 10m -n "embed-write R313/A866 ge03 dense dedup calibration" -- bash -c 'OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1 /opt/venv/bin/python3 -m generation.live_proposal_pilot --calibrate-dedup-cutoffs --run-records /work/embed-write/output/ge03-live-proposal-r313/run_records.jsonl --out /work/embed-write/output/ge03-live-proposal-r313/dedup-calibration'
```

- **`gq` lease ID:** `a879362702` (`gpu.a2000:6GB`, `cpu:4`, `CUDA_VISIBLE_DEVICES=2`, `NVIDIA RTX A2000 12GB`; `gq` reported `4.4 of 6 GB` GPU memory, `1.0` avg / `1.3` peak threads of `4` claimed, `1 m` of `10 m` estimated)
- **D-081 thread cap:** `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`
- **Co-resident RTX A2000 footprint & timing:** `co_resident_loaded_vram_mb = 3771.67 MB`, `peak_vram_mb = 4011.66 MB` (`<= 6,000 MB`, `vram_within_6gb_budget = true`), total wall time `53.6462 s` (`bge_pilot_s = 0.3570 s`, `modernbert_total_s = 17.8486 s`, `profile_fit_s = 12.7909 s`, `vf_eval_all_s = 3.2970 s` across `48` bidirectional NLI calls for all `24` raw candidates, `cutoff_sweep_s = 0.3357 s`).
- **Untracked artifact (gitignored, `0o600` atomic write, zero raw prose/sentence/candidate text):**
  - `/work/embed-write/output/ge03-live-proposal-r313/dedup-calibration/dedup_cutoff_calibration_summary.json` (`sha256`: `49f8487b0232f9909cb03573e6745ba7f20bcb45056bf0760873d1f20a478b58`, `38,813` bytes, mode `0o600`)

### 6.1 Within-Request Dense `BAAI/bge-m3` Pairwise Cosine Distribution (`24` Pairs, `Level.BLOCK`)

- `min = 0.959328` | `p10 = 0.967753` | `p25 = 0.978564` | `median = 0.984548` | `mean = 0.983749` | `p75 = 0.990650` | `p90 = 0.999669` | `max = 1.000000`
- All-raw (`24` candidates) provisional panel baseline: `VF-01` move preserved `12 / 24` (`50.0%`), `VF-02` meaning preserved `20 / 24` (`83.3%`, `0` contradicted), `VF-03` literal support preserved `21 / 24` (`87.5%`), `VF-04` register fit improved `11 / 24` (`45.8%`).

### 6.2 Dense `BAAI/bge-m3` Cutoff Sweep (`0.900`..`0.995`) & `VF-09` Critic-Rerank Shifts

| Cutoff | Kept / Raw (`Retention`) | Multi-Cand Records | `VF-01` Move OK | `VF-02` Meaning OK | `VF-03` Support OK | `VF-04` Reg Impr | `VF-08` Prov `0.70` Vis / Hid | `VF-09` Prov `0.70` Overall Shift | `VF-09` Prov `0.70` Multi-Cand Shift |
| --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| `0.900` | `8 / 24` (`33.3%`) | `0 / 8` | `3 / 8` (`37.5%`) | `7 / 8` (`87.5%`) | `7 / 8` (`87.5%`) | `4 / 8` (`50.0%`) | `7 / 1` | `0 / 7` (`0.0%`) | `0 / 0` (`0.0%`) |
| `0.950` | `8 / 24` (`33.3%`) | `0 / 8` | `3 / 8` (`37.5%`) | `7 / 8` (`87.5%`) | `7 / 8` (`87.5%`) | `4 / 8` (`50.0%`) | `7 / 1` | `0 / 7` (`0.0%`) | `0 / 0` (`0.0%`) |
| `0.960` | `9 / 24` (`37.5%`) | `1 / 8` | `4 / 9` (`44.4%`) | `7 / 9` (`77.8%`) | `7 / 9` (`77.8%`) | `5 / 9` (`55.6%`) | `7 / 2` | `0 / 7` (`0.0%`) | `0 / 0` (`0.0%`) |
| `0.970` | `11 / 24` (`45.8%`) | `3 / 8` | `5 / 11` (`45.5%`) | `9 / 11` (`81.8%`) | `9 / 11` (`81.8%`) | `5 / 11` (`45.5%`) | `8 / 3` | `0 / 7` (`0.0%`) | `0 / 1` (`0.0%`) |
| `0.980` | `13 / 24` (`54.2%`) | `4 / 8` | `7 / 13` (`53.8%`) | `9 / 13` (`69.2%`) | `10 / 13` (`76.9%`) | `6 / 13` (`46.2%`) | `8 / 5` | `0 / 7` (`0.0%`) | `0 / 1` (`0.0%`) |
| `0.985` | `15 / 24` (`62.5%`) | `5 / 8` | `9 / 15` (`60.0%`) | `11 / 15` (`73.3%`) | `12 / 15` (`80.0%`) | `6 / 15` (`40.0%`) | `10 / 5` | `2 / 7` (`28.6%`) | `2 / 3` (`66.7%`) |
| `0.990` | `18 / 24` (`75.0%`) | `6 / 8` | `9 / 18` (`50.0%`) | `14 / 18` (`77.8%`) | `15 / 18` (`83.3%`) | `8 / 18` (`44.4%`) | `13 / 5` | `3 / 7` (`42.9%`) | `3 / 4` (`75.0%`) |
| `0.995` | `21 / 24` (`87.5%`) | `7 / 8` | `11 / 21` (`52.4%`) | `17 / 21` (`81.0%`) | `18 / 21` (`85.7%`) | `10 / 21` (`47.6%`) | `15 / 6` | `5 / 7` (`71.4%`) | `5 / 5` (`100.0%`) |

*(Note: Under default-OFF `I6` (`require_gate=True`) across all `8` cutoffs: `gate_active = false`, `0` gated model calls, `0` active gated axes, `0` default hidden candidates, `0` default rerank shifts, and `ordering_kind == "default"` everywhere.)*

### 6.3 `VF-09` Shift Analysis & Residuals

- **Relaxing dense `BAAI/bge-m3` cutoff into `0.985–0.995` unlocks live multi-candidate `VF-09` critic reranking:** Below `0.985`, `VF-08` provisional filtering (`0.70`) leaves at most `1` multi-candidate proposal (`0` shifts). At `0.985`, `3` post-filter proposals retain `>= 2` candidates and `VF-09` promotes a higher-fit candidate on `2 / 3` (`66.7%`, `2 / 7` overall); at `0.990`, `3 / 4` (`75.0%`, `3 / 7` overall); and at `0.995`, `5 / 5` (`100.0%`, `5 / 7` overall), while still dropping exact duplicates (e.g., `arxiv_cs__2612.25141__sec-1__p0006` at cosine `1.0000`).
- **Residuals:**
  - **Public OOD / provisional only (`expert_count = 0`, `N = 8` requests / `24` raw candidates):** LLM-built provisional evaluation (`$0.00` USD, offline `I9`, `G-02`/`G-06`/`G-08` default-OFF `I6`); not a gate verdict and not sufficient on its own to freeze a production default cutoff without broader corpus/expert validation.
  - **Unwired by design (`I5` / `I6`):** Proposal generation, filtering, and reranking remain unwired from `service/live_analysis_server.py` and the editor UI until `G-02`/`G-06`/`G-08` pass.
  - **Large-scale bound untested:** Train profile streaming (`vectors.jsonl`) avoids holding corpus vectors in memory, but `100k`-sentence corpus scale and concurrent multi-session throughput remain untested residuals.
