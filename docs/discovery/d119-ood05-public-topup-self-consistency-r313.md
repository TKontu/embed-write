# OOD-05 Step 1: D-119 blind freeze of the self-consistency-filtered public top-up set (R313/A562)

> **Provisional (D-110, D-115).** LLM-built / provisional (D-110, D-115, D-117, D-119). Labels come from one cloud judge agreeing with itself, which measures stability, not correctness. Public arXiv CC BY and Project Gutenberg text only; no private corpus text and no locked test_half document is read or sent (I9). Carries no expert or operator judgment, is NOT a gate pass, and decides nothing for MV-33, MV-43, MV-44 or MV-46.

- **Row:** `OOD-05` Step 1 (D-117 Track (b), D-119; D-034, D-069, D-081, D-094, I9). Base `68632e2b2b33574a10e2b7b0aa50808f869fe8a9`.
- **Module:** `experiments/d119_ood05_public_topup_self_consistency.py`. Caller: CLI, unwired by design. `MV-122`'s `load_topup` reads the dataset only when `topup_gate_verdict == "topup_gate_passed"` and its SHA-256 matches `results.json`. MV-122 Step 2 itself runs without this set (D-123 item 4); a checkpoint that includes it needs its own freeze.
- **Version:** `d119-ood05-public-topup-self-consistency-v2` (Planner Amendment 1; v1 is superseded).
- **Runner:** Claude Code CLI with Claude Opus 5.5 (D-120 replaces the `agy` clause of D-119).
- **Nothing has been labelled yet.** All yields below are thresholds or expectations, not results.

## Planner Amendment 1 (pre-run)

Fixed by the planner in supervised round 257 (delegated, D-031; D-123 item 5; the pre-run amendment of MV-119 is the precedent).

**What was known when it was fixed.** Only input-side counts: the dry run in the D-034 audit of PR #1640, which this lane recomputed without printing or storing text. No judge has replied to anything, and spend is still `$3.41`.

| Input-side count | Value |
| --- | ---: |
| Eligible sentences | 9,279 |
| Role candidates (planned 1,350) | 837 |
| Mark candidates (planned 500) | 353 |
| Requests | 1,016 |
| Estimate at peak rates | $5.50 |
| Quota scale used | 1.0 |
| Certainty-cue candidates (planned 200) | 55 |
| Documents with a certainty-cue candidate | 11 |

Four role strata stay under their quota: `rare_define` 86 of 250, `pair_background_method` 34 of 150, `pair_background_finding` 34 of 150, `pair_explain_finding` 33 of 150. The other four fill.

**Why.** The floor of 500 accepted roles assumed 1,350 candidates. With 837 it would need 59.7 % of them kept, so the gate would probably fail for a reason that says nothing about label quality, after the money is spent. MV-122's reader also refused this module's output at seven points.

**What changed.**

- **Role count floors follow the pool.** With `n` role candidates and `ratio = min(1, n / 1350)`, the accepted floor is `max(250, ceil(500 * ratio))` and the per-head floor is `max(20, ceil(40 * ratio))`. At `n = 837` they are `310` and `25`. A missing, zero, non-integer or bool `n` fails the gate. `results.json` shows `n` with the planned and effective values.
- **The dataset has one row per section.** `topup_dataset.jsonl` uses the row format MV-122 froze: whole sections from the pinned pool with their accepted labels. `sentence` is the 0-based index over the section's frames, and `area` is the pool's domain.
- **`boosted` stays in the audit trail.** It is not a head of MV-122's schema, so it never appears in the dataset. The per-sentence rows move to `topup_sentences.jsonl`, whose SHA-256 is also in `results.json`.
- **Two values move up.** `results.json` carries `topup_gate_verdict` and `i9_violations` at top level, equal to the nested ones.
- **Source needs licence and host together.** A document gets `arxiv_cc_by` or `project_gutenberg` only when both name the same source; otherwise its candidates count as I9 violations.

**What did not change.** `min_role_heads_at_floor` 6, role acceptance 0.60, read coverage 0.95, the mark and smoke floors, the integrity rules, the budget, prompts, seeds, quotas, strata and cue patterns.

**What to expect from the marks.** `epistemic_certainty` will probably be masked: its floor is 30 positives in 10 documents, and the pool has 55 certainty-cue candidates in 11 documents. Marks do not enter the gate, so the role labels can still pass. The mark reads then still show how often the judge agrees with itself on both heads, and how many agreed positives public prose yields.

**Superseded freeze.** v1: `freeze.json` `6a2c374b59344a8e1a548058baa81bcb28802022afe0e8da717e7350dedc1481`, record `1f8f839094ffc1dc6d06909e68a46a6a533a43433a16d6bf8b7851139cdab97c`. Before the re-freeze the output directory held `freeze.json` and nothing else. The two other pinned code files are the same on `main` as in v1.

## Step 1 blindness

- `freeze` and `verify-freeze` hash raw bytes through `os.path.realpath`. A test replaces every pinned pool file with unparseable bytes, makes `np.load` and the HTTP call raise, and both commands still succeed.
- The counts above come from a separate CPU dry run for the amendment, not from `freeze`. It parsed the public pool and wrote nothing.
- `0` DeepSeek API calls, `$0.00` USD, `0` GPU runs, `0` upstream JSON/JSONL/NPZ parses by `freeze` and `verify-freeze`, `0` weight loads. The public pricing page was read once, without a key.
- `/work/embed-write/output/public-ood-topup/` holds `freeze.json` only. Freeze lease `31ac0659ac` (`cpu:2`, thread cap 2).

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
- `role_topup_verdict`: role_topup_sufficient iff acceptance >= min_role_acceptance, accepted >= min_role_accepted_effective and heads with >= role_head_floor_effective accepted labels >= min_role_heads_at_floor; else role_topup_insufficient.
- `role_floors`: n = counts.candidates.role of batches_manifest.json, P = planned_role_candidates, ratio = min(1, n / P); min_role_accepted_effective = max(250, ceil(500 * ratio)); role_head_floor_effective = max(20, ceil(40 * ratio)); a missing, zero, non-integer or bool n fails closed.
- `mark_topup_verdict`: a head is ready iff agreement >= min_mark_agreement, positives >= mark_positive_floor and documents with a positive >= mark_positive_doc_floor; epistemic_certainty_ready | boosted_only_ready | rare_marks_masked. A head that is not ready is left out of every dataset row and null in the audit file.
- `topup_gate_verdict`: topup_gate_passed iff valid_run and role_topup_sufficient; else topup_gate_failed.
- `fail_closed`: None, NaN, infinity, wrong types and bool-for-number never pass; invalid_run sets the role and mark verdicts to blocked_by_invalid_run.

| Threshold | Value |
| --- | ---: |
| `min_read_coverage` | `0.95` |
| `min_role_acceptance` | `0.6` |
| `planned_role_candidates` | `1350` |
| `min_role_accepted` (planned) | `500` |
| `min_role_accepted_lower_bound` | `250` |
| `role_head_floor` (planned) | `40` |
| `role_head_floor_lower_bound` | `20` |
| `min_role_heads_at_floor` | `6` |
| `min_mark_agreement` | `0.95` |
| `mark_positive_floor` | `30` |
| `mark_positive_doc_floor` | `10` |
| `smoke_min_role` | `0.75` |
| `smoke_min_mark` | `0.8` |

## Limits to know before Step 2

- **The gate can pass without rare marks.** It then delivers role labels only, and an under-filled mark head is left out of every row. This is a likely outcome for `epistemic_certainty`: OOD-02 found `4` positives in `475` targeted sentences under the same strict wording.
- **OOD-01 stops being document-disjoint for a model trained on this set.** Its eval sentences never carry a label here, but section rows hold whole sections, so eval sentences can stand in them as unlabelled context. Its documents are not excluded. `results.json` reports both. The D-117 advisory asked for `120` fresh documents; the packet names the existing pool and has no fetch step. `MV-122` must not quote OOD-01 as document-disjoint if it ingests this set.
- **Agreement is not correctness.** Both reads come from one model, so a shared error passes the filter.
- **The set is cue-enriched.** Do not fit calibration or thresholds on it.
- **Some quotas do not fill** (see Planner Amendment 1). `build-batches` reports the counts again before any spend.

## Residuals from the D-034 audit

The audit of v1 listed nine minor findings. Finding 5 is settled by the amendment for the role floors; its mark part stays as described there. The others are not fixed:

1. The `$48.00` ceiling uses the frozen constant `3.41`, not a value read at run time.
2. A run halted by an over-billed reply and then resumed can evaluate as `valid_run`; spend stays within the cap.
3. A reply without usage data halts the run, which errs on the high side.
4. The cap is fixed at `$10.00`, not 1.5 times the estimate.
5. Candidate counts below plan (see above).
6. A corrupt ledger or `freeze.json` raises a traceback instead of a "refused" message.
7. The smoke test does not test `boosted`.
8. The acceptance rate counts agreed `other`, and 6 of 8 heads at floor are enough.
9. The pricing source string names an endpoint that needs a key.

## Pinned SHA-256

- `freeze.json`: `e33ee78b68294fbda7cd9257dc54a04834a9d2d93cb43be02443d723bf9624e9`
- Preregistration record: `fbb3769eca0c82396cc3cd951fa46b4a75e94c806eccdf686a473d2e6248ad56`
- `public-ood-eval/manifest.json`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`
- `public-ood-eval/sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
- `public-ood-eval/eval_plan.json`: `b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d`
- `public-ood-eval/raw/` (40 files, tree digest): `fa8415bf1e62aa39f4dd40b4f1c0ae5e2a3ed78d0c4b21d4c8c6115b8f735730`
- `experiments/d119_ood05_public_topup_self_consistency.py`: `29a61a4eeb75d26466b1ead755aeb6f9cca2914eafe3a2f0e0c11940af3ff96b`
- `experiments/d117_ood02_deepseek_tiebreaker.py`: `d653843e1d4fc3fc7908a05e39c873bcfa2d2475f73f50131c70fb7b1758c012`
- `service/network_guard.py`: `f9e0031586e474adb009ec9b4641de92a7e09d9b0f8b77c336447f81331d14c3`
- `role_read_1`: `b223399177302215c3307b65dcc748fddabb5c675ebc89951c7a1f650766188a`
- `role_read_2`: `49b6011efb910445c40e10861b436fbc0e8886d06c493adccdd78c6c9e01dc55`
- `mark_read_1`: `2ad9df82b79a12e82c768103dc0b747b0eb357803f7ae6df466c691e0d6f66a6`
- `mark_read_2`: `8a268c7c7f70a94e25a2f1c828596cd206198f727827617470f399f78afeeaf6`

## Step 2 commands (only after the repaired Step 1 is reviewed and merged)

```sh
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-05 Step 2 verify-freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency verify-freeze --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-05 Step 2 build-batches" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency build-batches --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json
/work/gpuqueue/bin/gq run -c cpu:2 -e 2h -n "embed-write OOD-05 Step 2 adjudicate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency adjudicate --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json --allow-cloud
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-05 Step 2 evaluate" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /work/embed-write/.venv/bin/python -m experiments.d119_ood05_public_topup_self_consistency evaluate --out /work/embed-write/output/public-ood-topup --record experiments/preregistration/d119_ood05_public_topup_self_consistency.json
```

`verify-freeze` accepts `freeze.json` alone, so it runs first and only once; the later stages re-verify the freeze themselves.
