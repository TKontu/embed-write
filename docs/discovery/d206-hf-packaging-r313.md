# D-201 / D-206 Self-Contained Hugging Face Package Builder, ONNX Exporter & Unbiased Model Card (`R313/A825`)

- **Assignment:** `R313/A825` (`D-201-hf-package-and-model-card`)
- **Spec:** `D-206` Advisory Run #1 §2 & §4 (`D-201`, `D-202`, `D-204`, `D-197`, `D-069`, `D-081`, `I6`, `I8`, `I9`)
- **Lane type:** Pure CPU / zero GPU (runs in parallel with `R313/A824` RTX 3090 training)
- **Publication policy:** Strictly local packaging under `/work/embed-write/output/hf-rhetorical-moves-v1/` (zero network calls, zero Hugging Face Hub push calls per `D-201` item 4).
- **Provenance disclosure:** `expert_count = 0` (dual local LLM consensus `gemma-26b` + `qwen3.8-27b-hq`, not human ground truth); 100% open-license public training (`80` docs) and disjoint evaluation (`40` docs).

## Implemented Artifacts

- [`experiments/d206_package_hf_release.py`](../../experiments/d206_package_hf_release.py): Standalone CLI (unwired by design in product code; lazy `torch`/`transformers`/`onnx`/`onnxruntime`/`safetensors`/`tokenizers`/`numpy` imports per `I9`).
  - Generates self-contained `configuration_rhetorical_moves.py` (`RhetoricalMovesConfig(ModernBertConfig)`, `9` roles with `other` at index `8`, `8` trained marks, `HybridSpanPool`, `head_hidden_size=1024`, `dropout=0.15`, `max_section_tokens=4096`, `calibration`, `auto_map`).
  - Generates self-contained `modeling_rhetorical_moves.py` (`ModernBertForRhetoricalMoves(ModernBertPreTrainedModel)` with vectorized `HybridSpanPool([mean_pool, attn_pool, sep_pool])`, decoupled `role_head` and `mark_head`, automatic `[SEP]` span inference when omitted, and 1-line `.predict(inputs, tokenizer=..., heading=None, operating_point="strict_5pct")` supporting `str`, `list[str]`, `list[list[str]]` with automatic paragraph-boundary chunking `> 4096` tokens).
  - Generates zero-PyTorch `onnx/onnx_inference.py` (`RhetoricalMovesOnnx(model_dir).predict(...)` using only `tokenizers`, `numpy`, and `onnxruntime` `CPUExecutionProvider`).
  - Exports `onnx/model.onnx` via `torch.onnx.export(..., opset_version=17, dynamo=False)` with dynamic batch/sequence/sentence axes, verifies `CPUExecutionProvider` parity (`max_abs_diff <= 1e-4`), and supports gated dynamic INT8 (`onnx/model_int8.onnx`, kept only if `top1_parity >= 0.985` and `delta_kappa <= 0.005`).
  - Generates `LICENSE` (Apache-2.0), `NOTICE` (Gemma + ModernBERT-large + Qwen + CC BY 4.0 / CC BY-SA 4.0 / Public Domain Gutenberg attributions), `GEMMA_TERMS_OF_USE.md`, sanitized `config.json`, `tokenizer.json`, `tokenizer_config.json` (`_name_or_path = "answerdotai/ModernBERT-large"`), `special_tokens_map.json`, `calibration.json`, `eval_summary.json` (zero doc IDs, zero local paths), and unbiased `README.md` model card (`license: other`, `license_name: gemma-terms-and-apache-2.0`, `license_link: NOTICE`, `expert_count = 0`, `epistemic_certainty` & `states_a_limitation` excluded in `v1`).
  - Normalizes both `A824`'s `d206-calibration-v1` (`t_role`, `t_marks`, `tau_5pct`, `tau_10pct`, `mark_taus`) and `d206-eval-summary-v1` (`single_model_ood`, `single_model_ood_bootstrap.ci95`, `isolation`, `ood_n_docs`, `ood_n_sentences`) schemas as well as canonical `d206-calibration/1` and `d206-eval-summary/1` schemas, so `README.md` renders every metric and 95% CI with zero `n/a` cells on populated fields.
  - Runs recursive `audit_hf_package(pkg_dir)` checking every text/JSON/Python/Markdown file for forbidden private/path/secret/Hub-push tokens (including hyphenated `mv-33`..`mv-135` variants; allowing only upstream English BPE vocabulary tokens in `tokenizer.json`'s `model.vocab`/`model.merges` while still scanning the full file for all path/host/secret/private-ID/push tokens).
- [`tests/test_d206_package_hf_release.py`](../../tests/test_d206_package_hf_release.py): 10 offline TDD unit tests running under `/work/embed-write/.venv/bin/python` (zero GPU/PyTorch required).

## Synthetic End-to-End Verification (`gq` Lease `4e886f9818`, `cpu:2`, 1m)

Verified on a tiny `ModernBertConfig` (`num_hidden_layers=2, hidden_size=64, intermediate_size=128, num_attention_heads=4, local_attention=32, global_attn_every_n_layers=2`) using `PYTHONPATH=/work/embed-write-worktrees/r313-a825:/home/dev/.cache/embed-write/export-deps /work/embed-write-train/venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`:

| Check | Result | Detail |
| --- | --- | --- |
| Dynamic-shape ONNX parity (`opset 17`, `CPUExecutionProvider`) | **PASS** | `max_abs_diff = 1.1921e-07 <= 1.0000e-04` across `(1, 18, 2)`, `(2, 44 > 32, 4)`, `(1, 56 > 32, 5)` |
| Dynamic INT8 gate (`onnx/model_int8.onnx`) | **PASS** | `top1_parity = 1.0000 >= 0.9850`, `delta_kappa = 0.0000 <= 0.0050` |
| Isolated `AutoModel.from_pretrained(..., trust_remote_code=True)` (`PYTHONPATH=""`, `HF_HUB_OFFLINE=1`) | **PASS** | Verified `.predict(...)` on `str`, `list[str]`, and `list[list[str]]` |
| Zero-PyTorch `RhetoricalMovesOnnx(tmp_dir).predict(...)` under `/work/embed-write/.venv/bin/python` | **PASS** | `torch` absent from `sys.modules`; exact role label & index match; `max_prob_diff = 1.0e-06` |
| Recursive privacy & offline audit (`audit_hf_package`) | **PASS** | `13` files scanned, `0` forbidden hits |
| Non-directive label lint (`D-197`, `I8`) | **PASS** | `54` labels checked, `0` violations |

## Ready-to-Run Real Packaging Command (Once `R313/A824` Finishes)

At verification time, `/work/embed-write/output/d206-public-modernbert-r313/best_model/model.safetensors` was not yet produced by `R313/A824`. Once `A824` completes, run this single CPU command under `gq` to package `/work/embed-write/output/hf-rhetorical-moves-v1/`:

```sh
/work/gpuqueue/bin/gq run -c cpu:4 -e 15m -n "embed-write D-201 package hf-rhetorical-moves-v1" -- bash -c '
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  PYTHONPATH=/home/dev/.cache/embed-write/export-deps \
  /work/embed-write-train/venv/bin/python experiments/d206_package_hf_release.py \
    --checkpoint-dir /work/embed-write/output/d206-public-modernbert-r313/best_model \
    --calibration /work/embed-write/output/d206-public-modernbert-r313/calibration.json \
    --eval-summary /work/embed-write/output/d206-public-modernbert-r313/eval_summary.json \
    --output-dir /work/embed-write/output/hf-rhetorical-moves-v1 \
    --export-int8
'
```
