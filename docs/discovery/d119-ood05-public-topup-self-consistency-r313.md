# OOD-05 Step 1: D-119 blind freeze of the self-consistency-filtered public top-up set (R313/A562)

> **Provisional (D-110, D-115).** LLM-built / provisional (D-110, D-115, D-117, D-119). Labels come from one cloud judge agreeing with itself, which measures stability, not correctness. Public arXiv CC BY and Project Gutenberg text only; no private corpus text and no locked test_half document is read or sent (I9). Carries no expert or operator judgment, is NOT a gate pass, and decides nothing for MV-33, MV-43, MV-44 or MV-46.

- **Row:** `OOD-05` Step 1 (D-117 Track (b), D-119; D-034, D-069, D-081, D-094, I9). Base `68632e2b2b33574a10e2b7b0aa50808f869fe8a9`.
- **Module:** `experiments/d119_ood05_public_topup_self_consistency.py`. Caller: CLI, unwired by design. `MV-122` may read the dataset only when `topup_gate_verdict == "topup_gate_passed"` and its SHA-256 matches `results.json`.
- **Runner:** Claude Code CLI with Claude Opus 5.5 (D-120 replaces the `agy` clause of D-119).
- **Nothing has been labelled yet.** All yields below are thresholds or expectations, not results.

## Step 1 blindness

- `freeze` and `verify-freeze` hash raw bytes through `os.path.realpath`. A test replaces every pinned pool file with unparseable bytes, makes `np.load` and the HTTP call raise, and both commands still succeed.
- `0` DeepSeek API calls, `$0.00` USD, `0` GPU runs, `0` upstream JSON/JSONL/NPZ parses, `0` weight loads. The public pricing page was read once, without a key.
- `/work/embed-write/output/public-ood-topup/` holds `freeze.json` only. Freeze lease `573d85e406` (`cpu:2`, thread cap 2).

## What Step 2 will do

1. **Pool.** The `40` OOD-01 documents, checked for license, source host, path and SHA-256. Candidates come only from `CC BY 4.0` arXiv papers and Project Gutenberg works; the one `CC BY-SA 4.0` paper is left out because D-119 says CC BY.
2. **Candidates.** Sentences that OOD-01 evaluates on are excluded by position and by normalized text. Only stretch bounds are read from `eval_plan.json`; no local-teacher label is opened. A seeded draw (`119001`) fills these quotas, round-robin over domains, at most `15` per document and stratum:

| Kind | Stratum | Cues that must match | Quota |
| --- | --- | --- | ---: |
| role | `rare_compare` | compare | 250 |
| role | `rare_define` | define | 250 |
| role | `rare_propose` | propose | 120 |
| role | `rare_limitation` | limitation | 150 |
| role | `pair_background_method` | background, method | 150 |
| role | `pair_background_finding` | background, finding | 150 |
| role | `pair_explain_finding` | explain, finding | 150 |
| role | `unfiltered` | none | 130 |
| mark | `certainty_cue` | certainty | 200 |
| mark | `booster_cue` | booster | 150 |
| mark | `hard_negative_cue` | hard_negative | 150 |

3. **Two blinded reads per candidate.** Read 1 uses the OOD-02 role prompt verbatim. Read 2 keeps every definition byte for byte, but asks by elimination, lists the labels in reverse and reverses the targets within each section. The mark prompts ask `epistemic_certainty` (OOD-02 wording) and `boosted` (D-112 v3 threshold wording); `scope_or_limitation` is not asked.
4. **Filter.** A role is kept only when both reads give the same one and it is not `other`. Each mark is kept only when both reads agree. The second mark read was optional in the packet; it is applied to every mark candidate, so positives and negatives meet the same rule.

## Budget

- Hard run cap `$10.00`; spent before this run `$3.41`; cumulative ceiling `$48.00`. Worst case after the run: `$13.41`.
- `deepseek-v4-pro` peak rates `$1.32` input, `$3.96` output per 1M tokens, confirmed on the public pricing page on `2026-12-18`.
- `build-batches` scales the quotas down (`[1.0, 0.9, 0.8, 0.7, 0.6, 0.5]`) until its estimate, at peak rates without cache credit, is at most `$8.00`.
- Each request is reserved at its worst case in a write-ahead ledger before it is sent. A reservation that was never settled keeps counting, so a crash cannot reset the cap. The run also halts if a reply is billed above its reservation.

## Verdicts (fail-closed on missing, non-finite, wrongly typed or bool values)

- `run_integrity_verdict`: valid_run iff role and mark read coverage >= min_read_coverage, i9_violations == 0, eval_sentence_overlap == 0, spend <= run cap <= 10.00, smoke passed and the run was not halted by the budget; else invalid_run.
- `role_topup_verdict`: role_topup_sufficient iff acceptance >= min_role_acceptance, accepted >= min_role_accepted and heads with >= role_head_floor accepted labels >= min_role_heads_at_floor; else role_topup_insufficient.
- `mark_topup_verdict`: a head is ready iff agreement >= min_mark_agreement, positives >= mark_positive_floor and documents with a positive >= mark_positive_doc_floor; epistemic_certainty_ready | boosted_only_ready | rare_marks_masked. A head that is not ready is null in every dataset row.
- `topup_gate_verdict`: topup_gate_passed iff valid_run and role_topup_sufficient; else topup_gate_failed.
- `fail_closed`: None, NaN, infinity, wrong types and bool-for-number never pass; invalid_run sets the role and mark verdicts to blocked_by_invalid_run.

| Threshold | Value |
| --- | ---: |
| `min_read_coverage` | `0.95` |
| `min_role_acceptance` | `0.6` |
| `min_role_accepted` | `500` |
| `role_head_floor` | `40` |
| `min_role_heads_at_floor` | `6` |
| `min_mark_agreement` | `0.95` |
| `mark_positive_floor` | `30` |
| `mark_positive_doc_floor` | `10` |
| `smoke_min_role` | `0.75` |
| `smoke_min_mark` | `0.8` |

## Limits to know before Step 2

- **The gate can pass without rare marks.** It then delivers role labels only, and an under-filled mark head is null in every row. This is a likely outcome for `epistemic_certainty`: OOD-02 found `4` positives in `475` targeted sentences under the same strict wording.
- **OOD-01 stops being document-disjoint for a model trained on this set.** Its eval sentences are excluded, but its documents are not. The D-117 advisory asked for `120` fresh documents; the packet names the existing pool and has no fetch step. `MV-122` must not quote OOD-01 as document-disjoint if it ingests this set.
- **Agreement is not correctness.** Both reads come from one model, so a shared error passes the filter.
- **The set is cue-enriched.** Do not fit calibration or thresholds on it.
- The pool size was not counted in Step 1, so quotas may not fill; `build-batches` reports the counts before any spend.

## Pinned SHA-256

- `freeze.json`: `6a2c374b59344a8e1a548058baa81bcb28802022afe0e8da717e7350dedc1481`
- Preregistration record: `1f8f839094ffc1dc6d06909e68a46a6a533a43433a16d6bf8b7851139cdab97c`
- `public-ood-eval/manifest.json`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`
- `public-ood-eval/sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
- `public-ood-eval/eval_plan.json`: `b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d`
- `public-ood-eval/raw/` (40 files, tree digest): `fa8415bf1e62aa39f4dd40b4f1c0ae5e2a3ed78d0c4b21d4c8c6115b8f735730`
- `experiments/d119_ood05_public_topup_self_consistency.py`: `eb5e4222956b0f57f0ee37d39c5626f0c6acb78116d9284956e473517faaf684`
- `experiments/d117_ood02_deepseek_tiebreaker.py`: `d653843e1d4fc3fc7908a05e39c873bcfa2d2475f73f50131c70fb7b1758c012`
- `service/network_guard.py`: `f9e0031586e474adb009ec9b4641de92a7e09d9b0f8b77c336447f81331d14c3`
- `role_read_1`: `b223399177302215c3307b65dcc748fddabb5c675ebc89951c7a1f650766188a`
- `role_read_2`: `49b6011efb910445c40e10861b436fbc0e8886d06c493adccdd78c6c9e01dc55`
- `mark_read_1`: `2ad9df82b79a12e82c768103dc0b747b0eb357803f7ae6df466c691e0d6f66a6`
- `mark_read_2`: `8a268c7c7f70a94e25a2f1c828596cd206198f727827617470f399f78afeeaf6`

## Step 2 commands (only after Step 1 is reviewed and merged)

```sh
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-05 Step 2 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency verify-freeze --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-05 Step 2 build-batches" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency build-batches --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json
/work/gpuqueue/bin/gq run -c cpu:2 -e 2h -n "embed-write OOD-05 Step 2 adjudicate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency adjudicate --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json --allow-cloud
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-05 Step 2 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency evaluate --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json
```

`verify-freeze` accepts `freeze.json` alone, so it runs first and only once; the later stages re-verify the freeze themselves.
