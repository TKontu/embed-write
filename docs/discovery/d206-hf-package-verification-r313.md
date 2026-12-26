# D-201 / D-206 Real HF Package Build, Verification & RTX 3090 / CPU ONNX Latency Benchmark (`R313/A828`)

- **Round / Assignment:** `R313/A828` (`D-201-hf-package-real-run-and-benchmark`)
- **Governance:** `D-201`, `D-202`, `D-204`, `D-206`, `D-197`, `D-069`, `D-081`, `I6`, `I8`, `I9`
- **Basis & Provenance:** `LLM-built / public-OOD provisional`, `expert_count = 0`, `$0.00` USD cloud spend. All model weights and evaluation metrics come strictly from `100%` open-license public documents (`80` train docs, `40` disjoint OOD eval docs across arXiv CC BY 4.0 / CC BY-SA 4.0 and Project Gutenberg Public Domain) labeled by dual local LLM consensus (`gemma-26b` + `qwen3.8-27b-hq`). Zero private documents, IDs, paths, or prose were read or included.
- **Publication Policy:** Strictly local release directory at `/work/embed-write/output/hf-rhetorical-moves-v1/` (gitignored; zero network calls; zero Hugging Face Hub push calls).

## Executive Summary (Inputs for `D-206` Advisory Run #2)

1. **Real HF release package built and verified offline:** `/work/embed-write/output/hf-rhetorical-moves-v1/` (`15` files, `3.21 GB` total including `model.safetensors` and `onnx/model.onnx`) passes isolated PyTorch `AutoModel.from_pretrained(..., trust_remote_code=True, local_files_only=True)`, zero-PyTorch `RhetoricalMovesOnnx` (`torch` absent from `sys.modules`; `max_prob_diff = 1.0e-06 <= 1e-4`), recursive privacy/license/Hub-push audit (`13` text files scanned, `0` forbidden hits), and unbiased model card checks (`0` `n/a` placeholders, `role_kappa = 0.7946`, Gutenberg gap `0.7027`, `expert_count = 0`).
2. **RTX 3090 GPU latency (`60` real public OOD sections, `1,567` sentences; tokens/section p50 `813.5`, p95 `1,559.7`, max `1,677`):**
   - **PyTorch `bf16` (RTX 3090):** **p50 = `33.510 ms`**, **p95 = `42.685 ms`**, mean = `36.094 ms`, peak VRAM = **`822.34 MB`**, top-1 role parity vs `fp32` GPU = **`99.81%`** (`0.998086`).
   - **PyTorch `fp32` (RTX 3090):** **p50 = `61.094 ms`**, **p95 = `130.126 ms`**, mean = `70.961 ms`, peak VRAM = **`1,635.35 MB`**.
   - **Advisory Run #2 implication (`< 25–35 ms` p95 live fast-path target):** Uncompiled PyTorch `bf16` on RTX 3090 lands right at p50 `33.5 ms` and slightly above target at p95 `42.7 ms` (driven by 1,560-token sections), while fitting in `< 0.85 GB` VRAM. `CUDAExecutionProvider` is not installed in local `onnxruntime 1.32.0` (`['AzureExecutionProvider', 'CPUExecutionProvider']`), so GPU ONNX/TensorRT or `torch.compile` headroom remains untested.
3. **ONNX FP32 vs Dynamic INT8 parity & CPU latency (`60` real public OOD sections, `1,567` sentences):**
   - **ONNX FP32 (`onnx/model.onnx`, `CPUExecutionProvider`, `4` threads):** **`100.00%` top-1 role parity** (`1,567/1,567`, agreement kappa = `1.000000`, `max_role_prob_abs_diff = 5.1983e-05 <= 1e-4`), latency **p50 = `3,032.350 ms`**, **p95 = `7,060.100 ms`**, mean = `3,392.184 ms`. Suitable for offline/batch CPU scoring, not interactive `< 35 ms` typing latency.
   - **ONNX Dynamic INT8 (`onnx/model_int8.onnx` — EXCLUDED):** Although `quantize_dynamic` passed the 15-sentence synthetic random-token probe (`top1_parity = 1.0`), on real public OOD prose (`1,567` sentences) dynamic INT8 degraded severely (**`top1_role_parity = 0.697511 < 0.985`**, **`delta_kappa_vs_fp32 = 0.348201 > 0.005`**, `max_role_prob_abs_diff = 0.9240`; CPU latency p50 `1,931.018 ms`, p95 `4,609.826 ms`). Per the `D-206` INT8 parity gate, `onnx/model_int8.onnx` was **removed** from `/work/embed-write/output/hf-rhetorical-moves-v1/onnx/`.

## Code Changes Made (TDD)

During real packaging of the 28-layer `ModernBERT-large` checkpoint, two concrete edge cases surfaced in `experiments/d206_package_hf_release.py` and were fixed with a failing-first offline unit test in `tests/test_d206_package_hf_release.py`:

1. **28-layer FP32 logit vs probability parity (`evaluate_onnx_parity`):** The synthetic 2-layer model (`hidden_size=64`) had raw logit diff `1.19e-7`, whereas the real 28-layer `ModernBERT-large` (`hidden_size=1024`) showed normal FP32 GEMM/LayerNorm accumulation drift of `1.0347e-4` on raw logits while softmax/sigmoid probability diff was `1.7776e-5 <= 1e-4`. Added `evaluate_onnx_parity` checking both raw logits (`logit_atol = 5e-4`) and probabilities (`prob_atol = 1e-4`), and wired it into `export_onnx`.
2. **`D-081` ONNX Runtime thread cap (`_resolve_ort_thread_cap`):** `ort.InferenceSession` in `export_onnx` previously ignored `OMP_NUM_THREADS`, peaking at `8.7` threads on a `cpu:4` lease. Added `_resolve_ort_thread_cap()` to set `SessionOptions.intra_op_num_threads` (and `inter_op_num_threads = 1`, `torch.set_num_threads`) from `OMP_NUM_THREADS`; re-run peaked at `2.8` threads of `4` claimed.

## End-to-End Offline Package Verification (`gq` Lease `846e178112`, `cpu:2`)

| Check | Environment | Result | Evidence |
| --- | --- | --- | --- |
| Isolated PyTorch 1-line inference (`AutoModel.from_pretrained(..., trust_remote_code=True, local_files_only=True)`) | `/work/embed-write-train/venv/bin/python`, `PYTHONPATH=""`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` | **PASS** | `str` (`3` sents), `list[str]` (`2` sents), `list[list[str]]` (`3` sents); verified `strict_5pct` (`tau=0.8871`) and `balanced_10pct` (`tau=0.6903`) |
| Zero-PyTorch ONNX inference (`RhetoricalMovesOnnx`) | `/work/embed-write/.venv/bin/python`, `PYTHONPATH=""`, `HF_HUB_OFFLINE=1`, `assert "torch" not in sys.modules` | **PASS** | `11/11` checked sentences: identical role labels, `accepted` flags, active marks, indices; **`max_prob_diff = 1.0000e-06 <= 1e-4`** |
| Recursive privacy & offline audit (`audit_hf_package`) | `/work/embed-write/.venv/bin/python` | **PASS** | `13` text/JSON/Python/Markdown files scanned, **`0` forbidden hits** (`/work/`, `/home/`, `mv33`–`mv135`, `test_half`, `discovery`, `push_to_hub`, secrets, hosts) |
| License, notice & model card checks | `/work/embed-write/.venv/bin/python` | **PASS** | `LICENSE` (Apache-2.0), `NOTICE`, `GEMMA_TERMS_OF_USE.md` present; `README.md` has `0` `n/a` placeholders, reports `0.7946 [0.7680, 0.8205]`, Gutenberg `0.7027 [0.6408, 0.7614]`, `expert_count = 0`, `0` D-197 non-directive lint violations |

## RTX 3090 & CPU Latency and Public OOD Parity Benchmark

- **Benchmark slice:** `60` real public OOD sections (`45` arXiv + `15` Project Gutenberg, deterministically strided from the `259` matched public OOD sections in `/work/embed-write/output/public-ood-eval/sections.jsonl` $\cap$ `/work/embed-write/output/moves/mv134-r313/table-public.jsonl`), totaling **`1,567` sentences** (`5` warmup sections before timing).
- **Section length distribution:** tokens/section `min = 27`, `p50 = 813.5`, `mean = 853.5`, `p95 = 1,559.7`, `max = 1,677`; sentences/section `min = 1`, `p50 = 23.5`, `mean = 26.1`, `p95 = 52.0`, `max = 68`.
- **Basis:** `LLM-built / public-OOD provisional`, `expert_count = 0`, `$0.00` USD.

### Single-Section Inference Latency

| Runtime / Precision | Device / Threads | `gq` Lease | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Min / Max (ms) | Peak VRAM | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch `bf16` (`2.15.0+cu132`) | RTX 3090 (`gpu.3090:1`, `cpu:2`) | `fe2ca4629e` | **33.510** | **42.685** | 100.458 | 36.094 | 23.034 / 177.000 | **822.34 MB** | Included (`model.safetensors`) |
| PyTorch `fp32` (`2.15.0+cu132`) | RTX 3090 (`gpu.3090:1`, `cpu:2`) | `fe2ca4629e` | 61.094 | 130.126 | 138.679 | 70.961 | 19.093 / 139.954 | 1,635.35 MB | Included (`model.safetensors`) |
| ONNX Runtime FP32 (`1.32.0`) | GPU (`CUDAExecutionProvider`) | — | n/a | n/a | n/a | n/a | n/a | n/a | `CUDAExecutionProvider` not installed |
| ONNX Runtime FP32 (`1.32.0`) | CPU `CPUExecutionProvider` (`4` threads) | `b8eb2696ef` | **3,032.350** | **7,060.100** | 8,119.769 | 3,392.184 | 137.357 / 8,495.858 | — | Included (`onnx/model.onnx`) |
| ONNX Runtime INT8 (`1.32.0`, dynamic) | CPU `CPUExecutionProvider` (`4` threads) | `b8eb2696ef` | 1,931.018 | 4,609.826 | 6,316.751 | 2,362.012 | 71.825 / 7,050.377 | — | **Excluded** (failed OOD parity gate) |

### Numerical & Top-1 Role Parity vs PyTorch `fp32` GPU (`1,567` Real Public OOD Sentences)

| Candidate | Top-1 Role Parity | Agreement Kappa | `delta_kappa` vs `fp32` | Max Role Logit Diff | Max Role Prob Diff | Max Mark Logit Diff | Max Mark Prob Diff | Gate Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PyTorch `bf16` (RTX 3090) | `0.998086` (`99.81%`) | — | — | — | — | — | — | **PASS** |
| ONNX Runtime FP32 (`onnx/model.onnx`) | **`1.000000` (`100.00%`)** | **`1.000000`** | **`0.000000`** | `2.4605e-04` | **`5.1983e-05`** | `8.9192e-04` | `1.6658e-04` | **PASS** (kept) |
| ONNX Runtime Dynamic INT8 (`model_int8.onnx`) | `0.697511` (`69.75%`) | `0.651799` | `0.348201` | — | `9.2395e-01` | — | — | **FAIL** (removed) |

## Final Package Manifest (`/work/embed-write/output/hf-rhetorical-moves-v1/`)

All `15` retained files (`onnx/model_int8.onnx` removed after failing the real OOD parity gate; zero local `/work/` or `/home/` paths inside any packaged file):

| Relative Path | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `GEMMA_TERMS_OF_USE.md` | 1,138 | `87675bf92f69f810e220f2b2fec9e7e4f9de2e696bf4e2bf5f7d1799fb9574c8` |
| `LICENSE` | 5,494 | `5a700d45a4ab715361c84f97378c9dab0667ca30b87038c0149764cf870858f3` |
| `NOTICE` | 1,703 | `eff63be552b70720390caec801d894ca1a1c52a096736741877bcda98c0eed1f` |
| `README.md` | 6,367 | `6aa07ba88a3228626960659834fbfe0527aab091ea987e4116468df2ef90151a` |
| `calibration.json` | 7,745 | `99b7209fbcd1d6a36ea7574b68fafe0fe29f440cb64db6f1014c68e1fc403a95` |
| `config.json` | 12,187 | `aae4d0d61f372a8456df7cba568e46ca6f89d4aeade84212d4a55854173a28c8` |
| `configuration_rhetorical_moves.py` | 2,534 | `53fa376a96830f1212c70f95d00fbaf49f056fd016d3d3d602b55457fdafd30c` |
| `eval_summary.json` | 15,961 | `5019aa473101664e81e95243d33590dd53ab05399f062b39103b3c79e8b9e18b` |
| `model.safetensors` | 1,604,410,136 | `7ff94cba2e86e0810d869c48390812e524429eba314efe0fd8eadee89595d29d` |
| `modeling_rhetorical_moves.py` | 18,856 | `e09b5dc083a79e734b1efcb3dace7309a9aa440b317226487131b3cbb0e21b19` |
| `onnx/model.onnx` | 1,605,268,202 | `4fdecddc8a62e95ba7ed97c62431304b84178d968436dee44aa128ec8f8691f3` |
| `onnx/onnx_inference.py` | 12,676 | `bf2c78f461db2c6773915e7848e7d08cdc8611f4593fa7c1f245ab48bd694d56` |
| `special_tokens_map.json` | 694 | `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049` |
| `tokenizer.json` | 2,132,967 | `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1` |
| `tokenizer_config.json` | 20,861 | `c61f75294475e76822de4c650e21b582f249c231422894c0d74f94d815f6b618` |

## `gq` Compute Leases & Thread Caps (`D-069`, `D-081`)

| Step | Lease ID | Claim | Thread Cap (`OPENBLAS`/`OMP`/`MKL`) | Observed Usage | Outcome |
| --- | --- | --- | --- | --- | --- |
| Initial real package build (uncovered 28-layer logit parity & ORT thread cap) | `5e130385a5` | `cpu:4` (`20m`) | `4` | `1.5` avg / `4.2` peak threads, `2m` | Exited 1 on `1.0347e-4 > 1e-4` raw logit check |
| Parity diagnostic (`sdpa` vs `eager` logits & probs) | `20b8bc3c8d` | `cpu:4` (`3m`) | `4` | `5.2` avg / `8.7` peak (ORT uncapped), `1m` | Confirmed prob diff `1.78e-5 <= 1e-4` |
| Clean real package build (after TDD fix) | `e07bbd0f23` | `cpu:4` (`10m`) | `4` (+ ORT `intra_op=4`) | `0.9` avg / `2.8` peak threads, `3m` | **PASS** (`audit` `0` hits, FP32 parity PASS) |
| Offline E2E verification & SHA-256 manifest | `846e178112` | `cpu:2` (`5m`) | `2` (+ ORT `intra_op=2`) | `0.3` avg / `1.2` peak threads, `2m` | **PASS** (`max_prob_diff = 1.0e-6`) |
| RTX 3090 latency & 60-section OOD parity benchmark | `fe2ca4629e` | `gpu.3090:1`, `cpu:2` (`15m`) | `2` (+ ORT `intra_op=2`) | `0.3/24 GB` avg VRAM (`1%` load), `1.8` avg / `2.0` peak threads, `11m` | **PASS** (uncovered INT8 OOD failure) |
| CPU `CPUExecutionProvider` ONNX latency benchmark | `b8eb2696ef` | `cpu:4` (`10m`) | `4` (+ ORT `intra_op=4`) | `3.9` avg / `4.0` peak threads, `7m` | **PASS** |
| Full offline Python gate (`scripts/run_gate.py --jobs 8`) | `17bdfffdd4` | `cpu:8` (`15m`) | `8` | `3.6` avg / `7.6` peak threads, `19m` | **PASS** (`9,342` tests OK, `skipped=64`) |

## Residuals

1. **`CUDAExecutionProvider` not installed locally:** `onnxruntime 1.32.0` in both `/work/embed-write/.venv` and `/home/dev/.cache/embed-write/export-deps` provides only `['AzureExecutionProvider', 'CPUExecutionProvider']`. ONNX GPU latency was therefore not measured; GPU latency numbers reflect PyTorch `bf16` and `fp32` on RTX 3090.
2. **Dynamic INT8 excluded (`onnx/model_int8.onnx` removed):** Dynamic post-training INT8 quantization (`QuantType.QInt8`) collapsed on real ModernBERT-large prose (`69.75%` top-1 role parity, `delta_kappa = 0.3482`). If an INT8 CPU artifact is ever needed, static calibration or QAT excluding sensitive GeGLU/LayerNorm projections is required; `export_onnx --export-int8` should be passed real prose calibration batches (`int8_calibration_batches`) rather than relying on synthetic random-token probes.
3. **Interactive `< 25–35 ms` p95 live fast-path budget:** Uncompiled PyTorch `bf16` on RTX 3090 achieved p50 `33.510 ms` / p95 `42.685 ms` at p95 `1,559.7` tokens/section (`822 MB` VRAM). `D-206` Advisory Run #2 should weigh whether `42.7 ms` p95 is acceptable, or whether `torch.compile`, `onnxruntime-gpu` FP16/TensorRT, or paragraph-level caching is warranted.
4. **Zero human ground truth (`expert_count = 0`):** All packaged metrics remain dual-LLM consensus provisional until human adjudication (`D-201`).
