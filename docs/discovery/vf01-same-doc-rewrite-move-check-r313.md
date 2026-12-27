# VF-01 Same-Document Rewrite Move-Preservation Pilot (R313 / A805)

- **Round / Assignment:** R313 / A805 (`VF-01-same-doc-rewrite-move-check-pilot`)
- **Date (UTC):** 2026-12-26
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, not a `G-02` or `G-05` gate verdict)**.
- **Purpose:** Directly closes Residual #2 from `R313/A783` (`docs/discovery/vf01-live-move-check-pilot-r313.md`), which evaluated `service/move_check.py` on cross-document proxy pairs (`fast ONNX F1 = 0.4762`, `slow LLM F1 = 0.7692`, `layers_agree = 26.67%`). Here we evaluate `service/move_check.py` (`VF-01` / `LY-04` / `VF-07` / `VF-09`) on **30 same-document local-LLM rewrites** (`15` same-move rewrites + `15` shifted-move rewrites) generated from `15` held-out public OOD-01 sentences and embedded live on RTX 3090 `BAAI/bge-m3`.
- **Inputs (read-only public open-license OOD-01 data):**
  - `/work/embed-write/output/distill-r313/` (`40` public open-license OOD-01 documents; `9` held-out documents / `1,887` held-out sentences under `held_out_seed=0, held_out_fraction=0.2`; LLM-built provisional move labels from `mv135p-r313-bundle:0ac18493de05`).
  - Fast CPU ONNX model: `/work/embed-write/output/distill-r313/r313-mlp-candidate.onnx` (SHA-256: `a1d84197fe4b57b05b650d22b5b3753804e0f10c07b0bd809df5ea8f92d91fd7`, `CPUExecutionProvider`, `intra_op_num_threads=1`).
  - `/work/embed-write/output/moves/mv136-r313/public.jsonl` (public open-license OOD-01 sentence texts; zero private corpus text, zero `test_half`).
- **Output artifact (gitignored, counts-only, `0o600`, zero raw text):**
  - Path: `/work/embed-write/output/vf01-same-doc-rewrite-pilot-r313/summary.json`
  - SHA-256: `8e5d163a60efc26e656248bdd0cfedb16c71496c1100179626aff2f00f8d57e4`
  - Supporting gitignored `0o600` artifacts: `rewrites.jsonl` (SHA-256 `5591400ae4469dc5632561d89620400f142df555db71654de3ded65dbdf92848`), `rewrite_vectors.jsonl` (SHA-256 `356cefa400082c3fb15cf9950c315ff6139d17302b14721a1bfdb27877d28572`).

## Compute Leases & Exact Commands (D-069, D-089, D-196)

| Step | Subcommand | Claim | Lease ID | Model / Card | Duration | Unload / Peak VRAM |
| --- | --- | --- | --- | --- | ---: | --- |
| Step A | `generate` | `llm=gemma-26b-gguf` | `9d3013ebf7` | `$GQ_MODEL=gemma-26b-gguf` | `37s` | `unloaded: c0.gemma-26b-gguf` |
| Step B | `embed` | `gpu.3090:1` | `da729508bb` | `BAAI/bge-m3` (`bf16`, `1024`-dim, `NVIDIA GeForce RTX 3090`) | `25s` | `peak_vram_mb = 2243.72 MB` (`load_s = 7.0761`, `infer_s = 0.6961`) |
| Step C | `evaluate` | `llm=gemma-26b-gguf` | `ddfe1ad2ac` | `$GQ_MODEL=gemma-26b-gguf` | `27s` | `unloaded: c0.gemma-26b-gguf` |

Total cloud API cost: **`$0.00` USD**.

```sh
# Step A: generate 15 same-move + 15 shifted-move rewrites
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 12m -n "embed-write R313/A805 Step A generate same-doc rewrites" -- bash -c '
  echo "GQ_LEASE_ID=$GQ_LEASE_ID GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m service.live_move_rewrite_pilot generate \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/vf01-same-doc-rewrite-pilot-r313 \
    --lease-id "$GQ_LEASE_ID"; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'

# Step B: embed 15 originals + 30 rewrites live on RTX 3090 BAAI/bge-m3
/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 5m -n "embed-write R313/A805 Step B embed BAAI/bge-m3" -- \
  /opt/venv/bin/python3 -m service.live_move_rewrite_pilot embed \
    --out /work/embed-write/output/vf01-same-doc-rewrite-pilot-r313

# Step C: evaluate CPU ONNX fast + slow local LLM via service/move_check.py
/work/gpuqueue/bin/gq run -c llm=gemma-26b-gguf -e 10m -n "embed-write R313/A805 Step C evaluate same-doc rewrites" -- bash -c '
  echo "GQ_MODEL=$GQ_MODEL"
  /work/embed-write/.venv/bin/python -m service.live_move_rewrite_pilot evaluate \
    --model "$GQ_MODEL" \
    --out /work/embed-write/output/vf01-same-doc-rewrite-pilot-r313; rc=$?
  /work/embed-write/.venv/bin/python /work/embed-write/scripts/llm_unload.py "$GQ_MODEL" --own-leases 1
  exit $rc'
```

## Rewrite Overlap & Non-Verbatim Compliance (`30` pairs from `15` held-out sentences)

- **Originals:** `15` held-out public OOD-01 sentences across all `9` held-out documents, stratified across all `9` `D-161` moves (`1`–`2` per move: `compare_or_contrast: 2`, `define_or_classify: 2`, `describe_method_or_procedure: 2`, `explain_mechanism_or_cause: 2`, `other: 1`, `propose_or_recommend: 1`, `provide_background_or_context: 2`, `report_finding_or_observation: 2`, `state_limitation_or_caveat: 1`).
- **Non-verbatim guard (`normalized != original_normalized` and `token_jaccard < 0.90`):** `30 / 30` passed on the first attempt (`retries_used = 0`).

| Condition | Count | Jaccard Min | Jaccard Median | Jaccard p75 | Jaccard Max | Jaccard Mean | BGE-M3 Cosine Median | BGE-M3 Cosine Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `same_move` (`expected_preserved=True`) | 15 | `0.1026` | `0.3429` | `0.4510` | `0.5714` | `0.3368` | `0.8433` | `0.8549` |
| `shifted_move` (`expected_preserved=False`) | 15 | `0.0625` | `0.4118` | `0.4819` | `0.6905` | `0.3925` | `0.8398` | `0.8076` |
| All rewrites | 30 | `0.0625` | `0.3718` | `0.4618` | `0.6905` | `0.3646` | `0.8416` | `0.8312` |

Both conditions maintain high semantic similarity to the original sentence (`median BGE-M3 cosine = 0.8433` for `same_move` and `0.8398` for `shifted_move`), confirming that the shifted-move candidates are genuinely on-topic same-sentence rewrites rather than unrelated cross-document sentences.

## Two-Layer Move Preservation Results vs `R313/A783` Cross-Doc Proxy Baseline

All metrics below are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD, **not a `G-02` or `G-05` gate verdict**).

| Pilot / Layer | Pairs | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | Same-Move Preserved | Shifted/Cross Not-Preserved | Target/Ref Move Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A805 Same-Doc Rewrites — Fast ONNX (`r313-mlp-candidate.onnx`)** | 30 | 8 | 1 | 14 | 7 | `0.7333` | `0.8889` | `0.5333` | **`0.6667`** | `0.5333` (`8/15`) | `0.9333` (`14/15`) | `0.5667` (`17/30`) |
| **A805 Same-Doc Rewrites — Confirmed Slow LLM (`gemma-26b-gguf`)** | 30 | 11 | 2 | 13 | 4 | `0.8000` | `0.8462` | `0.7333` | **`0.7857`** | `0.7333` (`11/15`) | `0.8667` (`13/15`) | `0.7667` (`23/30`) |
| A783 Cross-Doc Proxy — Fast ONNX (`r313-mlp-candidate.onnx`) | 30 | 5 | 1 | 14 | 10 | `0.6333` | `0.8333` | `0.3333` | `0.4762` | `0.3333` (`5/15`) | `0.9333` (`14/15`) | `0.3333` (`10/30`) |
| A783 Cross-Doc Proxy — Confirmed Slow LLM (`gemma-26b-gguf`) | 30 | 10 | 1 | 14 | 5 | `0.8000` | `0.9091` | `0.6667` | `0.7692` | `0.6667` (`10/15`) | `0.9333` (`14/15`) | `0.5333` (`16/30`) |

### Key Findings (Side-by-Side Delta vs `R313/A783`)

- **Fast ONNX improves substantially on same-document rewrites (`+0.1905` F1):** Fast CPU ONNX rose from `0.4762` F1 (A783 cross-doc proxy) to `0.6667` F1 (A805 same-doc rewrites), with recall rising `+20.00 pp` (`33.33%` -> `53.33%`) and target move exact match rising `+23.33 pp` (`33.33%` -> `56.67%`). Critically, despite high lexical/embedding overlap (`median cosine = 0.8398`), fast ONNX still rejected `14 / 15` (`93.33%`) shifted-move rewrites (only `1` false positive).
- **Slow LLM remains the stronger confirmer (`0.7857` F1, `+0.1190` F1 over fast ONNX):** Confirmed slow `gemma-26b-gguf` achieved `0.7857` F1 (`+0.0165` over A783's `0.7692`), lifting recall by `+20.00 pp` over fast ONNX (`53.33%` -> `73.33%`) and reaching `76.67%` (`23 / 30`) exact target-move match.
- **Fast/slow agreement (`layers_agree`) rose `+16.67 pp`:** Agreement increased from `26.67%` (`8 / 30`) in A783's cross-doc proxy to **`43.33%` (`13 / 30`)** on same-document rewrites (`40.00%` on `same_move`, `46.67%` on `shifted_move`).
- **Reliability & latency:**
  - `30 / 30` pairs confirmed (`0` HTTP errors, `0` JSON parse errors, `0` provisional fallbacks).
  - Fast CPU ONNX (`CPUExecutionProvider`, `intra_op_num_threads=1`): median `0.3303 ms`, p95 `2.1682 ms`, mean `0.6405 ms` (min `0.3158 ms`, max `6.2265 ms`).
  - Slow local LLM (`gemma-26b-gguf` over RFC1918 `llama-swap`): median `424.22 ms`, p95 `507.84 ms`, mean `742.97 ms` (min `371.07 ms`, max `9,968.97 ms` including cold model load on request #1).

## `VF-07` Verification Panel & `VF-09` Default Lexicographic Rerank

Exercised `service.verify_panel.build_full_panel`, `service.proposal_filter.filter_candidates`, and `service.proposal_rerank.rerank_filtered` on a `4`-candidate group from the evaluated rewrites with the `2` not-preserved candidates placed first (indices `0, 1`) and the `2` preserved candidates placed last (indices `2, 3`):

- **`I6` gated panel check (`require_gate=True`):** `Move preserved` remained `status == "not_available"` on `4 / 4` candidates.
- **`VF-08` filter (`G-08` default-OFF):** `gate_active == False`, `hidden_count == 0`.
- **`VF-09` default rerank (`ordering_kind == "default"`, `criteria == ["move_preserved", "register_fit"]`, zero aggregate score per `I8`/`D-197`):**
  - Rank 1: candidate `3` (`move_preserved=True`, `move_confidence=1.0`, `layer="confirmed"`)
  - Rank 2: candidate `2` (`move_preserved=True`, `move_confidence=0.95`, `layer="confirmed"`)
  - Rank 3: candidate `1` (`move_preserved=False`, `move_confidence=1.0`, `layer="confirmed"`)
  - Rank 4: candidate `0` (`move_preserved=False`, `move_confidence=0.85`, `layer="confirmed"`)

## Invariant Checks (`I2`, `I4`, `I6`, `I8`, `I9`, `D-197`)

- **I2:** Fast ONNX inference passes `LevelVector(Level.SENTENCE, vec)` with `level="sentence"`; `scripts/lint_levels.py` clean.
- **I4 / LY-04:** Confirmed predictions superseded provisional on `30 / 30` pairs (`confirmed_supersedes_provisional_verified = true`) with zero confidence blending (`no_confidence_blending_verified = true`).
- **I5:** Reporting-only; all figures explicitly labeled **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD).
- **I6:** `move_axis_entry(..., require_gate=True)` returned `status="not_available"` on `30 / 30` pairs with `0` fast calls and `0` slow calls; `G-02`, `G-05`, and `G-08` remain default-OFF.
- **I8 / D-197:** Zero aggregate/combined/composite score fields in code or `summary.json`; `scripts/lint_no_aggregate.py` clean.
- **I9:** Zero top-level ML/numpy imports (`torch`, `transformers`, `onnxruntime`, `numpy` imported lazily only inside loaders); local loopback/RFC1918 transport with proxies disabled, redirects refused, and `4 MiB` bounded response size; public-only input and non-tracked output guards; `0o600` atomic counts-only `summary.json` with zero raw text.

## Residuals & Limits

1. **Not a `G-02` or `G-05` gate verdict:** All figures are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD) evaluated on `15` held-out public OOD-01 sentences (`30` rewrites) against `mv135p-r313-bundle` provisional labels. Gates `G-02` and `G-05` require expert-labeled evaluation on the private corpus.
2. **Same-model generator/reviewer coupling:** Both rewrite generation (Step A) and slow-layer move confirmation (Step C) used local `gemma-26b-gguf` (`$0.00` USD). While Step C classified each rewrite independently without seeing the original sentence or target move, cross-model slow review (e.g., an independent judge model or expert review) may yield different slow-layer recall and `layers_agree` rates.
3. **Small stratified sample (`n = 30` pairs):** Useful for closing Residual #2's directional question on high-overlap same-doc rewrites, but per-move confidence intervals remain wide (`1`–`2` originals per move).
4. **Cold-load tail latency:** Request #1 of each `llm=gemma-26b-gguf` lease absorbed model loading (`9.86 s` in Step A, `9.97 s` in Step C vs `424 ms` median steady-state in Step C).
5. **Unwired by design:** `service/live_move_rewrite_pilot.py` is an offline pilot CLI unwired from the live proposal UI until `UX-01`/`UX-02` and gates `G-02`/`G-05` pass.

---

# ModernBERT Fast-Path Upgrade & Context Ablation on Same-Document Rewrites (R313 / A852)

- **Round / Assignment:** R313 / A852 (`VF-01-modernbert-same-doc-rewrite-pilot`, `D-206`)
- **Date (UTC):** 2026-12-27
- **Basis:** **LLM-built / public-OOD provisional (`expert_count = 0`, `$0.00` USD, offline `I9`, `G-02`/`G-05` default-OFF `I6`, not a `G-02` or `G-05` gate verdict)**.
- **Purpose:** Following `D-206` (promotion of section-span `ModernBertFastPathScorer` over the demoted `DS-03` CPU ONNX MLP), evaluate `ModernBertFastPathScorer` (`/work/embed-write/output/hf-rhetorical-moves-v1/`, `bf16` SDPA, `model_version = hf:strict_5pct:d191=1:308dd93d6b7733ea`) on the **exact same `30` same-document rewrites** (`/work/embed-write/output/vf01-same-doc-rewrite-pilot-r313/rewrites.jsonl`, read-only) in two arms:
  1. **`modernbert_in_section` (primary):** substitutes each rewrite into its `original_node_id` slot inside its parent section from `/work/embed-write/output/moves/mv136-r313/public.jsonl` (`15` matched parent sections, median `40` sentences, range `14–61`).
  2. **`modernbert_standalone` (context ablation):** scores each rewrite as an isolated 1-sentence `SectionNode` to isolate the effect of parent-section context.
  3. **Paired slow confirmation:** runs `service/move_check.py` (`VF-01` + `LY-04` + `VF-07` + `VF-08` + `VF-09`) with **one** live `llm=gemma-26b-gguf` call per rewrite reused identically across both fast arms so `layers_agree` is strictly paired and unconfounded.
- **Output artifacts (gitignored, counts/predictions-only, `0o600`, zero raw text):**
  - Fast scores: `/work/embed-write/output/vf01-same-doc-rewrite-pilot-r313/modernbert/modernbert_fast_scores.json`
    - Mode: `0o600`, SHA-256: `e2c0680cea8cc6666f2e7a5bafe3a3c8061f438dfdb312252cb74054f6c079bc`
  - Evaluation summary: `/work/embed-write/output/vf01-same-doc-rewrite-pilot-r313/modernbert/summary.json`
    - Mode: `0o600`, SHA-256: `3ec3661cd21ab8dcc833d2c6979ae7dba3d698940a0ab90508fcb5af32c9feaa`

## Compute Leases, Thread Caps & Unload Outcomes (D-069, D-081, D-089, D-196)

| Step | Subcommand | Claim | Thread Cap (D-081) | Lease ID | Model / Card | Duration | Unload / Peak VRAM |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| Step A | `score-modernbert` | `gpu.3090:1` + `cpu:4` | `OPENBLAS/OMP/MKL=4` | `110b38da6e` | `ModernBertFastPathScorer` (`bf16` SDPA, `NVIDIA GeForce RTX 3090`, `CUDA_VISIBLE_DEVICES=0`) | `25s` | `peak_vram_mb = 850.71 MB` (`model_load_seconds = 3.1925 s`), zero LLM calls |
| Step B | `evaluate --fast-classifier modernbert-hf` | `llm=gemma-26b-gguf` | `OPENBLAS/OMP/MKL=4` | `85e2d2b80d` | `$GQ_MODEL=gemma-26b-gguf` | `27s` | `unloaded: c0.gemma-26b-gguf` (inside lease via `scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`) |

Total cloud API cost: **`$0.00` USD**.

## Comparison: `R313/A805` (`DS-03` CPU ONNX MLP) vs `R313/A852` (`ModernBertFastPathScorer` `in_section` vs `standalone`)

All metrics below are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD, **not a `G-02` or `G-05` gate verdict**) evaluated on the exact same `30` same-document rewrites (`15` same-move + `15` shifted-move).

| Arm / Layer | Pairs | TP | FP | TN | FN | Accuracy | Precision | Recall | F1 | Same-Move Preserved | Shifted Not-Preserved | Target Move Exact Match | `layers_agree` vs Slow LLM | Median Latency (ms) | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R313/A805` Fast ONNX (`r313-mlp-candidate.onnx`) | 30 | 8 | 1 | 14 | 7 | `0.7333` | `0.8889` | `0.5333` | `0.6667` | `0.5333` (`8/15`) | `0.9333` (`14/15`) | `0.5667` (`17/30`) | `0.4333` (`13/30`) | `0.33` | `2.17` |
| **`R313/A852` ModernBERT `in_section` (primary, `bf16` SDPA)** | 30 | 8 | 2 | 13 | 7 | `0.7000` | `0.8000` | `0.5333` | `0.6400` | `0.5333` (`8/15`) | `0.8667` (`13/15`) | `0.6333` (`19/30`) | **`0.7333` (`22/30`)** | `61.59` | `116.43` |
| **`R313/A852` ModernBERT `standalone` (context ablation, `bf16` SDPA)** | 30 | 9 | 2 | 13 | 6 | `0.7333` | `0.8182` | `0.6000` | **`0.6923`** | `0.6000` (`9/15`) | `0.8667` (`13/15`) | **`0.6667` (`20/30`)** | **`0.8333` (`25/30`)** | `34.81` | `74.36` |
| `R313/A852` Confirmed Slow LLM (`gemma-26b-gguf`, paired) | 30 | 11 | 2 | 13 | 4 | `0.8000` | `0.8462` | `0.7333` | `0.7857` | `0.7333` (`11/15`) | `0.8667` (`13/15`) | `0.7667` (`23/30`) | — | `378.75` | `439.74` |

### Key Findings (`R313/A852` vs `R313/A805`)

- **Dramatic `+30.00 pp` to `+40.00 pp` jump in fast/slow `layers_agree`:** Replacing the demoted `DS-03` CPU ONNX MLP (`43.33%`, `13/30`) with `ModernBertFastPathScorer` lifted fast/slow agreement to **`73.33%` (`22/30`)** in `in_section` mode (`66.67%` on `same_move`, `80.00%` on `shifted_move`) and **`83.33%` (`25/30`)** in `standalone` mode (`73.33%` on `same_move`, `93.33%` on `shifted_move`).
- **Higher exact target-move classification (`+6.67 pp` to `+10.00 pp`):** Exact 9-class target-move match rose from `56.67%` (`17/30`, ONNX) to `63.33%` (`19/30`, `in_section`) and `66.67%` (`20/30`, `standalone`).
- **Context ablation (`in_section` minus `standalone`):** On this `30`-pair rewrite set, `standalone` edged out `in_section` by `+0.0523` F1 (`0.6923` vs `0.6400`), `+0.0333` accuracy (`0.7333` vs `0.7000`), `+0.0667` recall (`9/15` vs `8/15`), `+0.0333` target exact match (`20/30` vs `19/30`), and `+10.00 pp` `layers_agree` (`83.33%` vs `73.33%`), with identical shifted-move rejection (`86.67%`, `13/15`). Two factors explain this:
  1. **Information-boundary match with slow LLM:** Both the rewrite generator and the slow LLM confirmer (`gemma-26b-gguf`) operate on the isolated single sentence without parent-section context, so `standalone` aligns with the slow reviewer's input boundary (`25/30` agreement).
  2. **Small sample size (`n = 30`):** The preservation difference between `in_section` (`TP=8, FN=7`) and `standalone` (`TP=9, FN=6`) is a single same-move sentence (`1/15 = 6.67 pp`), well within sampling noise.
- **Exact slow-LLM reproducibility:** The paired `gemma-26b-gguf` slow pass reproduced `R313/A805` identically (`TP=11, FP=2, TN=13, FN=4`, F1 `0.7857`, exact match `23/30`, `30/30` confirmed, `0` HTTP/parse errors, `0` provisional fallbacks).
- **`LY-04`, `I6`, `VF-07`/`VF-09`, and `I8`/`D-197` verification (both arms):**
  - `I6` default-OFF: `move_axis_entry(..., require_gate=True)` returned `status="not_available"` on `30/30` pairs with `0` fast calls and `0` slow calls across both arms (`G-02`, `G-05`, `G-08` remain default-OFF).
  - `LY-04` precedence: `confirmed_supersedes_provisional_verified = true` and `no_confidence_blending_verified = true` on `30/30` pairs in both arms.
  - `VF-07`/`VF-09` default lexicographic rerank: `ordering_kind = "default"`, `criteria = ["move_preserved", "register_fit"]`, `g08_gate_active = false`, `hidden_count = 0`, `preserved_ranked_before_not_preserved = true`, `i6_panel_move_axis_not_available = true`, zero aggregate score fields (`I8`/`D-197`, `VF-10` lint clean).
  - `I9` isolation: zero top-level `torch`, `transformers`, `numpy`, or `onnxruntime` imports in `service/live_move_rewrite_pilot.py`; all heavy ML imports remain strictly lazy inside live execution paths.
- **Latency & VRAM budget:** `ModernBertFastPathScorer` (`bf16` SDPA on RTX 3090) used `850.71 MB` peak VRAM (`3.19 s` cold load) with `61.59 ms` median (`116.43 ms` p95) for full-section scoring (`14–61` sentences) and `34.81 ms` median (`74.36 ms` p95) for standalone scoring — `6.1×` to `10.9×` faster than steady-state slow `gemma-26b-gguf` (`378.75 ms` median, `11,875.46 ms` cold load on request #1).

### Residuals & Limits (`R313/A852`)

1. **Provisional non-gate evidence:** All `R313/A852` figures are **LLM-built / public-OOD provisional** (`expert_count = 0`, `$0.00` USD) and do not constitute a `G-02` or `G-05` gate verdict.
2. **Sample size (`n = 30`):** The `in_section` vs `standalone` F1 difference (`-0.0523`, 1 pair) is not statistically decisive at `n = 30`; a larger rewrite benchmark (and expert-labeled private evaluation) is needed before deciding whether `VF-01` proposal checks should score candidates in parent-section context or standalone.
3. **Unwired by design:** `service/live_move_rewrite_pilot.py` remains an offline pilot CLI unwired from the live proposal UI until `UX-01`/`UX-02` and gates `G-02`/`G-05` pass.
