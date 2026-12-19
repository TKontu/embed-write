# MV-122 · D-119 production `ModernBERT-large` checkpoint and calibrated serve bundle: Step 1 freeze

> **Disclaimer (D-034, D-110, D-112, D-115, D-119):** strictly **LLM-built / provisional**. It carries **zero expert or operator judgment**, is **not a gate pass**, is **not** MV-46's final operator-edited scheme, and **decides nothing for MV-33, MV-43, MV-44 or MV-46**. No model has been trained yet. The locked private `test_half` stays unread; evaluating on it is `MV-123` and needs the operator.

- **Row and lane:** MV-122 Step 1 of `docs/todo-09-corpus.md`, lane `R313/A563` (2026-12-18), on the Claude Code CLI (D-120).
- **Files:** `experiments/d119_mv122_production_checkpoint.py` (caller: its command line; unwired in product code until the gate passes), `tests/test_d119_mv122_production_checkpoint.py`, `experiments/preregistration/d119_mv122_production_checkpoint.json`, this note, and the private `/work/embed-write/output/moves/mv122-r313/freeze.json` (the only file in that folder).

## What Step 2 will build

1. **Schema, D-117 advisory Option (i):** the 8 D-112 v3 roles and 8 marks (MV-84's 7 passing marks and `epistemic_certainty`). `scope_or_limitation` is dropped and refused. The role head keeps the ninth output class `other` that it has always had.
2. **Training:** one checkpoint on all 24 non-MV-33 discovery documents, with MV-84's pinned recipe. Changes: the dropped head, mark loss weights of 1/8 so roles and marks keep equal shares, and one seed (`122001`), with two replacement seeds used only if a fit stalls or is non-finite.
3. **Calibration:** one temperature per head, a role accept/abstain cutoff and one threshold per mark, fitted on MV-84's out-of-fold predictions. Reported figures are nested: each fold is scored with values fitted on the other four.
4. **Serve bundle:** `model.safetensors`, `calibration.json`, `bundle_manifest.json` and the tokenizer and encoder config files. It loads without the Hugging Face cache and refuses any changed, missing or extra file.
5. **Bundle check:** compares the bundle, loaded twice from disk, with the trained model's in-memory predictions (`<= 1e-6`), and times pure inference per section on an RTX 3090 (p95 `<= 100 ms`, tokenization excluded) with `peak_vram_mb`.

## Points for the reviewer

- **`epistemic_certainty` is trained on the old `boosted` column.** The advisory defines it as a rename of that head (`legacy_alias: "boosted"`). Only MV-73's rows were read with the new definition; the MV-64, MV-67 and MV-78 rows used the older, looser one. MV-84 counted 53 agreed positives. MV-71 read MV-67's sentences again with the new definition, but the packet does not name it as an input, so it is not used.
- **MV-84's `boosted` head scored kappa `0.4589`, below the `0.60` bar** (LLM-built agreed labels, 24 documents). The head is in the schema by operator ruling, not because it passed.
- **MV-89's method is used, not its numbers.** MV-89 fitted only a role temperature, on MV-76. The per-mark values in the packet did not exist, so the same method is applied to MV-84's predictions, which are the recipe being trained. Mark thresholds use MV-79's selection rule.
- **The calibration is transferred.** It comes from fold models trained on about 80% of the documents, and the served model is trained on all of them, so no held-out data here can confirm it. The three seeds are pooled as single-model predictions because the bundle serves one model, not a seed average.
- **The `OOD-05` file format is an assumption.** `OOD-05` was not frozen when this was written. `--topup-dir` expects the row format in the preregistration record and a top-level `topup_dataset_sha256`, and refuses anything else. If `OOD-05` freezes another format, this reader needs a new freeze before the top-up can be used; the default discovery-only run is unaffected.

## Isolation

`train`, `calibrate`, `export-bundle` and `verify-bundle` each verify the freeze, then compare document ids with the 29 locked documents in MV-40's freeze and with MV-33's, before any sentence text is opened. Any overlap, or a count other than 24 discovery and 29 locked documents, is refused. Top-up rows must also come from `arxiv_cc_by` or `project_gutenberg` and name no private document. MV-33's freeze is outside the packet's Step 1 file list, so its digest is pinned as a constant and checked in Step 2.

## Step 1 blindness

`freeze` and `verify-freeze` hash the 18 pinned inputs and the code as raw bytes, following symlinks. They parse no upstream file, call no `np.load`, load no weights, and use no GPU or LLM (`$0.00`). A test replaces the private inputs with unparseable bytes and makes `np.load`, plan building and any other JSON read fail. `verify-freeze` also refuses `false` where a number belongs, and any extra file.

## Verdict rules

- `isolation_verdict`: isolated iff test_half_docs_overlap == 0, mv33_docs_overlap == 0, i9_violations == 0, discovery_docs == 24 and test_half_docs_checked == 29; else isolation_violated.
- `training_verdict`: trained_ok iff train_finite is true, stalled_heads == 0 and min_train_agreement >= 0.60 over all 9 heads; else training_failed.
- `calibration_verdict`: nested out-of-fold NLL (scaled - raw): calibration_improves iff role < 0 and the largest mark delta <= 0; calibration_neutral_or_mixed iff both are finite otherwise; else calibration_invalid.
- `serve_verdict`: serve_ready iff parity_max_abs_diff <= 1e-6 (bundle vs in-memory trained model), reload_max_abs_diff <= 1e-6, latency_p95_ms <= 100, peak_vram_mb is finite and > 0, and the card is an RTX 3090; else serve_not_ready.
- `production_bundle_verdict`: production_bundle_ready iff isolated, trained_ok, serve_ready and not calibration_invalid; else production_bundle_not_ready.
- `fail_closed`: a missing, null, boolean-for-number, non-finite or wrongly typed metric fails its verdict.

## Evidence

| Step | Commit | `gq` lease | Outcome |
| --- | --- | --- | --- |
| Failing tests first | `4d5b5f5fe6e9c743a920f1517d4474c61d94078b` | `9943fb4979` | intended `ImportError`: the module did not exist |
| Implementation | `aecd981d679de1c215941c0eec16f31ceecb9156` | `c82cfaef3f` | 13 tests passed, 0 skipped |
| `freeze` and `verify-freeze` | — | `c82cfaef3f` | `ok = true`, `files = ["freeze.json"]` |

The unit tests use a fake engine, because the gate's Python has no PyTorch. Separately, the real PyTorch path (train, calibrate, export, verify) ran once on CPU with a tiny random ModernBERT and synthetic text: the bundle loaded with the source model folder removed, at parity `0.0`. The stall rule was switched off for that run, since such a small model cannot pass it. The RTX 3090, the real weights and `bfloat16` are first exercised in Step 2.

## Pinned hashes (SHA-256)

- `freeze.json` (private): `a5d179efaaa61509304f712bd64ae58f3ab3ba85cc45f7f46edb86e14ac677e4`
- `experiments/preregistration/d119_mv122_production_checkpoint.json`: `42eea67180f6d4faa84e85cfdde24ebcbca71a977ad8ff9500b27796e7d7b3c1`
- Code:
  - `experiments/d112_confidence_triage_discovery.py`: `be46e04fbe48ed598bd40e128d92c72f1f9e39c3056f5d1df4337ebb82f6ef95`
  - `experiments/d112_mark_threshold_calibration.py`: `51b45637f76ac3e1026015a07541b25341a7e39b09e8f0ac1d1b091d7369e81d`
  - `experiments/move_tagger_multi.py`: `8bea7e8e447f0af19a6827b588df3b8e97e0d75dbaf39533961633227902e78d`
  - `experiments/move_tagger_serve.py`: `8ae7acc228761eedfb4f0cbd088e8ff3d4994c605544d55cd2515a4e75dde994`
  - `experiments/d119_mv122_production_checkpoint.py`: `73bbf9193e6c98fc33955fd7655b5f874762106a77327ae9c8e4c74a8d74891a`
- Inputs:
  - `mv84/plan.json`: `b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a`
  - `mv84/config.json`: `27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527`
  - `mv84/report_compat.json`: `35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48`
  - `mv84/slice_map.json`: `534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3`
  - `mv84/freeze.json`: `28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c`
  - `mv84/sections_compat.jsonl`: `276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1`
  - `mv84/table_compat.jsonl`: `cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566`
  - `mv84/predictions.json`: `4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0`
  - `mv84/predictions.npz`: `8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8`
  - `mv84/results.json`: `d6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45`
  - `mv89/freeze.json`: `69197fff22aff920880d84b4759deb00c88e9f0b4b2dc06002dfd5e7cca65502`
  - `mv89/results.json`: `dda8bfcead1e0ca1a4c40cb983efea2b4f5fa998fe693655c456dc0152ac7a1d`
  - `mv40/freeze.json`: `dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588`
  - `modernbert_large/config.json`: `55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca`
  - `modernbert_large/model.safetensors`: `44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f`
  - `modernbert_large/special_tokens_map.json`: `ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049`
  - `modernbert_large/tokenizer.json`: `9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1`
  - `modernbert_large/tokenizer_config.json`: `3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2`

## Step 2 commands

Only after this freeze passes independent D-034 review and merges to `main`.

```sh
set -e
# 1. Check the freeze
/work/gpuqueue/bin/gq run -c "cpu:2" -e 2m -n "embed-write MV-122 Step 2 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv122_production_checkpoint verify-freeze --out /work/embed-write/output/moves/mv122-r313 --record experiments/preregistration/d119_mv122_production_checkpoint.json
# 2. Train on the discovery documents only
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 75m -n "embed-write MV-122 Step 2 train" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv122_production_checkpoint train --out /work/embed-write/output/moves/mv122-r313 --record experiments/preregistration/d119_mv122_production_checkpoint.json
# 3. Fit the calibration
/work/gpuqueue/bin/gq run -c "cpu:2" -e 5m -n "embed-write MV-122 Step 2 calibrate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv122_production_checkpoint calibrate --out /work/embed-write/output/moves/mv122-r313 --record experiments/preregistration/d119_mv122_production_checkpoint.json
# 4. Write the serve bundle
/work/gpuqueue/bin/gq run -c "cpu:2" -e 5m -n "embed-write MV-122 Step 2 export-bundle" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_mv122_production_checkpoint export-bundle --out /work/embed-write/output/moves/mv122-r313 --record experiments/preregistration/d119_mv122_production_checkpoint.json
# 5. Check parity, latency and verdicts
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 10m -n "embed-write MV-122 Step 2 verify-bundle" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv122_production_checkpoint verify-bundle --out /work/embed-write/output/moves/mv122-r313 --record experiments/preregistration/d119_mv122_production_checkpoint.json
```

If `OOD-05` has passed its gate by then, use this for step 2 instead:

```sh
/work/gpuqueue/bin/gq run -c "gpu.3090:1 cpu:4" -e 90m -n "embed-write MV-122 Step 2 train" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO /work/embed-write-train/venv/bin/python -m experiments.d119_mv122_production_checkpoint train --topup-dir /work/embed-write/output/public-ood-topup --out /work/embed-write/output/moves/mv122-r313 --record experiments/preregistration/d119_mv122_production_checkpoint.json
```
