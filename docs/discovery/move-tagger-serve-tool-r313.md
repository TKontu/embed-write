# MV-60 · Multi-head encoder live-inference bundle, scoring/signal adapter, and hardware timing tool

**A tool and hardware timing measurement, not an accuracy or architecture decision (R313/A346, 2026-12-15; D-106, D-107, D-102).** No corpus text was read, no stored real labels were touched, no cloud request was made, and nothing is decided for MV-46 or Architecture section 5.5. Row MV-60 of `docs/todo-09-corpus.md`; module `experiments/move_tagger_serve.py`; tests `tests/test_move_tagger_serve.py`.

## The commands

```bash
cd <checkout>
# Gate Python (stdlib + numpy; no torch required) for export and to_signals:
PY_GATE="env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python"
# Training Python (PyTorch + transformers + safetensors) under a gq lease for score and bench:
PY_TRAIN="env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write-train/venv/bin/python"
BASE=/work/embed-write/output/moves/<folder>   # private, outside tracked files

$PY_GATE -m experiments.move_tagger_serve export \
  --run-dir $BASE/run --arm shared --fold 0 --out $BASE/bundle

/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e 15m -n "<row/lane> score" -- \
  $PY_TRAIN -m experiments.move_tagger_serve score \
  --bundle $BASE/bundle --sections $BASE/sections.jsonl --out $BASE/preds.jsonl --device cuda

/work/gpuqueue/bin/gq run -c gpu.3090:6GB -c cpu:2 -e 15m -n "<row/lane> bench" -- \
  $PY_TRAIN -m experiments.move_tagger_serve bench \
  --bundle $BASE/bundle --config $BASE/bench_config.json --out $BASE/bench-3090 --device cuda
```

- **`export`:** consumes a verified MV-58 (`experiments/move_tagger_multi.py`) run folder (`plan.json` + `fold-<k>/*.json` + `*.safetensors`), verifies `plan_sha256`, every model's `weights_sha256`, and HuggingFace `files_sha256` on disk when `encoder.kind == "hf"`. Refuses any non-finite model, any arm head with fewer than `K` non-stalled finite seeds, duplicate JSON keys, or output paths inside tracked repository directories. Copies the unique union of selected `.safetensors` files into `BUNDLE/models/` atomically and writes `BUNDLE/bundle.json` (`schema: "move-tagger-bundle/1"`) pinning `encoder`, `input`, `dropout`, `roles`, `active_heads`, `arm_heads`, `skip_marks`, `arm`, `fold`, `models`, `head_models` (preserving independent per-head `K`-seed selection), `code_sha256`, and `bundle_sha256` (canonical `_sha256_obj` over the manifest excluding `bundle_sha256`).
- **`score`:** verifies `bundle.json` (`bundle_sha256` + schema), every pinned `.safetensors` digest, and HF encoder file digests. Tokenizes each input section via `move_tagger_multi.tokenize_section` (handling multi-chunk sections exceeding `max_tokens` without dropping or misaligning any sentence). Streams one unique `.safetensors` model at a time via a lightweight `SimpleNamespace` plan shim + `move_tagger_multi.TorchEngine` (bounding VRAM to one model), averages probabilities per head in `arm_heads` over that head's `head_models[head]` seeds (restricting outputs strictly to `arm_heads` so `only:<h>` never exposes untrained weights from other heads; refusing non-finite values), and streams per-sentence JSONL atomically (`{doc, section, sentence, role: {label, confidence, probs} | null, marks: {m: {p, positive}}, n_chunks, n_models}` where `positive = bool(p > 0.5)` matching MV-58's `argmax` over `MARK_CLASSES = ("no", "yes")`).
- **`to_signals(predictions, *, method_ref, layer="provisional", computed_at, flags=None)`:** pure Python (works in gate `.venv` without PyTorch). Enforces invariant I6 via `analysis.signal_gates.default_flags()` (returns `[]` by default while `G-01`/`G-04` have not passed); when caller-supplied `flags["move"].enabled` is `True`, converts predictions with non-null `role` into I4-compliant `analysis.signals.Signal` objects (`node_id=f"{doc}:{section}:{sentence}"`, `level="sentence"`, `kind="move"`) and skips predictions where `role is None`. Unwired by design until MV-46 trains real weights and `G-01`/`G-04` pass.
- **`bench`:** consumes an explicit `bench_config.json` (zero hidden defaults; refuses missing, unknown, or duplicate keys and any `k > K`) and a pinned bundle, generates deterministic invented multi-sentence sections spanning each configured token-length bin (keeping paragraphs comfortably under `max_tokens` so bins exceeding `max_tokens` split across multiple chunks cleanly) plus a synthetic report, keeps up to `max(ensemble_sizes)` models warm in VRAM, synchronizes CUDA before and after each timed unit, and writes `bench_results.json` (`schema: "move-tagger-bench/1"`) with per-bin median/p95 (linear percentile), chunk counts, report median/p95, `S = max(bin p95s)`, `W = report p95`, reference comparisons, peak PyTorch VRAM (`max_memory_allocated`), device/card, precision, and `gq` lease ID.

## Unit tests (invented data, CPU)

- **Tests-first red commit:** `160442cebd22da9d996e20da49924cd46c17a8b7` (failed with `ImportError` before implementation; `/tmp/a346/tests-red.log`).
- **Green implementation commit:** `ba4cb06c78d0561f4b9ed809095a6cac5c3a37d9`.
- **Gate Python (`/work/embed-write/.venv/bin/python`, lease `7e8d07d0fb`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** 10 tests discovered, 7 passed, 3 skipped (`TorchServeTests` via `unittest.skipUnless(HAS_TORCH, ...)`), 0 failures, 0.625 s (`/tmp/a346/venv-tests.log`).
- **Training Python (`/work/embed-write-train/venv/bin/python`, lease `efc34e5e44`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** 10/10 passed, 0 skipped, 11.207 s (`/tmp/a346/torch-tests.log`).
- **Coverage:** `export` hash pinning, distinct per-head `head_models` preservation under single-head stall replacement, refusal of short/stalled/non-finite/corrupt checkpoints and tampered HF encoder files, tracked-repo output guard, duplicate JSON key refusal, `score` exact `K`-model ensemble parity against manual mean of MV-58 `TorchEngine.probabilities`, distinct per-head seed averaging with single-load verification, `only:<h>` head restriction, exact `p > 0.5` mark tie rule (`p == 0.5` → `positive=False`), multi-chunk (`> max_tokens`) scoring with 0 dropped/misaligned sentences and `n_chunks > 1`, non-finite refusal, `to_signals` I4/I6 gate enforcement, end-to-end **MV-57 → MV-58 → MV-60** integration (`closed_labelling` → `move_tagger_multi` → `move_tagger_serve`), and `bench` config validation, multi-chunk splitting, and determinism on `TinyEncoder`.

## Real-hardware GPU benchmarks (`ModernBERT-base`, invented data only)

**Basis:** timing only, zero accuracy claim, zero corpus text, zero stored labels.

- **Local weights:** `/work/embed-write-train/ModernBERT-base/8949b909ec900327062f0ebf497f51aef5e6f0c8` (all 5 files pinned by sha256; `local_files_only=True`, `use_kernels=False`, `attention="sdpa"`, `precision="bfloat16 autocast"`).
- **Multi-head bundle:** exported from a 1-epoch synthetic MV-58 `shared` fold-0 run with 6 role classes (`r1..r5`, `other`), 4 marks (`m1..m4`), `K = 3` base seeds (`60001..60003`) + 2 replacement seeds (`60004..60005`), `max_tokens = 2048`. Because `role` tripped the 1-epoch stall check on seed `60001` while `m1..m4` did not, `head_models` pins `role: [60002, 60003, 60004]` and `m1..m4: [60001, 60002, 60003]`, so the bundle holds `4` unique checkpoints (`unique_models_used = 2` at `k = 1`, `4` at `k = 3`). This directly exercises the real-world cost of MV-58's independent per-head stall replacement at inference time.
- **Schedule (`bench_config.json`):** `warmup_rounds = 2`, `timed_rounds = 15`, `ensemble_sizes = [1, 3]`, `length_bins_tokens = [250, 750, 1855, 3500]`, `report_sections = 29`, `report_sentences = 640` (`26,354` actual tokens, `29` chunks), `reference_section_s = 0.3`, `reference_report_s = 10.0`, `seed = 60001`.
- **Same pinned bundle & synthetic inputs on both cards:**
  - `bundle_sha256`: `bf9ec82dbbd20ee49e8bc64b61c86011fe4ae5f26c5569f00c62584365dd495f` (`bundle.json` file sha256 `fcd63aa7c5600d32e54ba4a84445950b3eb3351ec09a31ac3eac3d0bb6a16a4f`)
  - `bench_config.json` sha256: `e61968e908728e1cc31fbc5cf2fc3fdc4b1053ca8cd6d516e6ed0ce7df4ff99a`
  - `synthetic_sha256`: `5e162af44dd01824a59c60d7a564b35e1e1cca24eb132380321090ca9a801d07`

### Timings (`median / p95` in seconds, 15 timed rounds after 2 warmup rounds)

| Workload | Actual tokens / chunks | RTX 3090 `K = 1` (2 models) | RTX 3090 `K = 3` (4 models) | RTX A2000 `K = 1` (2 models) | RTX A2000 `K = 3` (4 models) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 250-token bin (8 sents) | 267 / 1 | 0.060 / 0.066 | 0.099 / 0.118 | 0.036 / 0.041 | 0.086 / 0.112 |
| 750-token bin (23 sents) | 775 / 1 | 0.058 / 0.095 | 0.099 / 0.132 | 0.065 / 0.067 | 0.129 / 0.134 |
| 1,855-token bin (56 sents) | 1,885 / 1 | 0.064 / 0.103 | 0.117 / 0.125 | 0.151 / 0.156 | 0.305 / 0.312 |
| 3,500-token bin (104 sents) | 3,519 / 2 | 0.119 / 0.201 | 0.224 / 0.233 | 0.281 / 0.283 | 0.568 / 0.580 |
| Report (29 secs, 640 sents) | 26,354 / 29 | 1.775 / 2.218 | 2.834 / 7.599 | 2.080 / 2.088 | 4.214 / 4.672 |
| **`S` = max bin p95 (ref ≤ 0.3 s)** | — | **0.201** (pass) | **0.233** (pass) | **0.283** (pass) | **0.580** (exceeds) |
| **`W` = report p95 (ref ≤ 10.0 s)** | — | **2.218** (pass) | **7.599** (pass) | **2.088** (pass) | **4.672** (pass) |

### Hardware, VRAM, leases, and private outputs

| Card | Lease (`gq` claim) | Peak PyTorch VRAM (`gq` GPU mem) | Box 1m/5m/15m loadavg at end | Private output (`bench_results.json` sha256) |
| --- | --- | ---: | ---: | --- |
| `NVIDIA GeForce RTX 3090` | `6ebb1f98f7` (`gpu.3090:6GB`, `cpu:2`) | 2,414.29 MB (2.7 / 6 GB) | 32.55 / 24.48 / 17.07 | `output/moves/mv60-r313-bench/bench-3090/bench_results.json` (`85af1a5356f2b862080cebfb8108c47e544c65a794e55caca3c176b5a013e394`) |
| `NVIDIA RTX A2000 12GB` | `1fe099780d` (`gpu.a2000:6GB`, `cpu:2`) | 2,414.29 MB (2.5 / 6 GB) | 20.98 / 28.32 / 32.88 | `output/moves/mv60-r313-bench/bench-a2000/bench_results.json` (`41ea203f53118a7750f2f3899810427c8e4ab7f2a8bfb110b8c96ec26ef03927`) |

### Operational notes for MV-46 and Architecture section 5.5

1. **Multi-chunk 3,500-token sections:** `tokenize_section` cleanly splits the `3,519`-token section into `2` chunks (`max_tokens = 2048`), roughly doubling section latency relative to the `1,885`-token single-chunk bin (`0.117 → 0.224 s` median on 3090 `K = 3`; `0.305 → 0.568 s` median on A2000 `K = 3`).
2. **Ensemble size `K` on RTX A2000 vs RTX 3090:** On RTX 3090, even a 4-model ensemble union (`K = 3` with per-head seed replacement) stays within both references (`S = 0.233 s ≤ 0.3 s`, `W = 7.599 s ≤ 10.0 s`, median `2.834 s`; the 3090 report p95 spike reflects high host CPU load `32.55` during a concurrent 8-job gate). On RTX A2000, `K = 1` (2 models) stays within both references (`S = 0.283 s`, `W = 2.088 s`), whereas `K = 3` (4 models) exceeds the `0.3 s` section reference at `1,855` tokens (`0.312 s`) and `3,500` tokens (`0.580 s`), while the 29-section report stays well under `10.0 s` (`4.672 s`).
3. **Per-head seed replacement and model union size:** When one head stalls and replaces a seed while other heads keep it, the exported bundle carries `> K` unique checkpoints (`4` for `K = 3`, `2,414.29 MB` peak PyTorch VRAM when all 4 are kept warm in VRAM). MV-46's freeze and section 5.5 should account for this when choosing `K` vs A2000 single-edit latency budgets.
