# OOD-02 Step 1 Freeze: D-117 Track 1 Blinded Cloud DeepSeek 3rd-Judge Tie-Breaker on Public OOD-01 Disagreements (R313)

- **Row / Decision:** `OOD-02` Step 1 (`D-117`, `D-034`, `D-094`, `D-069`, `D-081`, `D-110`, Invariant `I9`).
- **Status:** Step 1 D-034 blind freeze complete. **ZERO** live DeepSeek chat API calls (`requests_sent = 0`), **`$0.00` USD** spent in Step 1, **ZERO** reads of private corpus files (`/work/embed-write/input/`, `/work/embed-write/output/moves/`, `/work/embed-write/output/epistemic-dims/`, `/work/embed-write/output/epistemic-corpus-v3/`), and **ZERO** parsing of `OOD-01` `table_compat.jsonl`, `labels_A.jsonl`, `labels_B.jsonl`, or `results.json` during freeze.
- **Authority & Basis Disclaimer (`D-117`, `D-110`, `I9`):** Strictly LLM-built / provisional blinded cloud 3rd-judge tie-breaker specification on verified public `OOD-01` documents (`40` open-license `arXiv` + US public-domain `Project Gutenberg` works under `/work/embed-write/output/public-ood-eval/`). Carries zero expert/operator judgment, is NOT a gate pass, is NOT the `MV-46` final operator-edited scheme, and decides nothing for `MV-33`, `MV-43`, `MV-44`, or `MV-46`. Zero private corpus text, document IDs, section IDs, or headings appear anywhere in this freeze.
- **Specification Source:** Verbatim implementation of [d117-carbon-rubric-advisory-r313.md](d117-carbon-rubric-advisory-r313.md) §§1–3.
- **Module & Preregistration:**
  - Module: `experiments/d117_ood02_deepseek_tiebreaker.py` (CLI: `freeze`, `verify-freeze`, `build-batches`, `adjudicate`, `evaluate`; caller: CLI, unwired by design).
  - Offline test suite: `tests/test_d117_ood02_deepseek_tiebreaker.py` (`100%` offline, loopback HTTP server only).
  - Tracked preregistration record: `experiments/preregistration/d117_ood02_deepseek_tiebreaker.json`.
  - Private single-file freeze output: `/work/embed-write/output/public-ood-tiebreaker/freeze.json` (`1` file only).
- **Freeze Provenance (`D-069`, `D-081`):**
  - `freeze_sha256`: `0e3e70f995f1a6b6b9d5d42aa49f3eb5874f5e6182aaa8e77c2fd02165b2953b`
  - `gq` lease ID: `4b9e4bef97` (`cpu:2`, math threads capped at `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`)
  - `verify-freeze`: `ok=true` (`n_documents=40`, `i9_violations=0`)

---

## 1. D-094 Live-Verified Pricing & Hard USD Cap Table

- **Live verification date:** `2026-12-17`
- **Live sources verified (zero chat spend):**
  - `GET https://api.deepseek.com/models` -> active models confirmed: `["deepseek-flash", "deepseek-v4-pro"]`
  - `https://api-docs.deepseek.com/quick_start/pricing` -> live per-1M-token rates confirmed matching `d117-carbon-rubric-advisory-r313.md` to the exact cent.
- **Prior cumulative project DeepSeek spend:** `$1.54` USD (`MV-40`, `MV-56`, `MV-42`).
- **Cumulative hard ceiling:** `$48.00` USD (`$50.00` cap minus `$2.00` D-094 safety buffer).
- **Pre-request circuit breaker:** Before every HTTP request, `BudgetTracker` checks `cumulative_spent_usd + worst_case_next_request_usd <= run_cap_usd` (`1.5×` frozen estimate) AND `1.54 + projected <= 48.00`, counting all failed/retried attempts and falling back to conservative `0.60 tokens/byte` whenever a response lacks `usage`.

| Model (`version`) | Peak In (Miss) / 1M | Peak In (Hit) / 1M | Peak Out / 1M | Off-Peak In (Miss) / 1M | Off-Peak Out / 1M | Expected Batches | Track 1 Est. Tok (In / Out) | Track 1 Est. USD | Hard `1.5×` Run Cap | Max Cumulative (`$1.54` + Cap) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepseek-v4-pro` (`DeepSeek-V4-Pro-0813`, primary) | `$1.32` | `$0.044` | `$3.96` | `$0.66` | `$1.98` | `656` | `2.00M / 0.20M` | `$4.00` | **`$6.00`** | **`$7.54 / $48.00`** |
| `deepseek-flash` (`DeepSeek-V4.1-Flash-1214`, fallback) | `$0.30` | `$0.006` | `$1.20` | `$0.15` | `$0.60` | `656` | `2.00M / 0.20M` | `$1.00` | **`$1.50`** | **`$3.04 / $48.00`** |

---

## 2. Pinned Upstream `OOD-01` Raw-Byte SHA-256 Digests

Hashed as raw bytes only during `freeze` / `verify-freeze` (never parsed in Step 1):

- `manifest.json`: `8ba3d8df5679f3a59114bfca875e1e2a3c04f0bc579879ce0fadec8d2378ca61`
- `sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`
- `labels_A.jsonl`: `9f03d5483097bb3dae5e7b006d9ea3cd493c84a9838067b0a9597d9710dc26cf`
- `labels_B.jsonl`: `51f767ae8c46716be663e762181a10f901d5ff82fd2355bcc909b3d8a1634430`
- `table_compat.jsonl`: `8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9`
- `results.json`: `6211f5785c8ed02ef97be050d1bdd73a3eb81d508cdf9dd7fa4bac90f8c39927`

License inventory verified in `manifest.json` (`40` public documents, `0` `I9` violations):
- `CC BY 4.0`: `29`
- `CC BY-SA 4.0`: `1`
- `Public Domain (Project Gutenberg)`: `10`

---

## 3. Pre-Registered Target Slices, Seeds, & 4-Axis Verdicts (`D-034`)

- **Seeds:** `DRAW_SEED = 117001`, `BATCH_SHUFFLE_SEED = 117002`, `RELABEL_SEED = 117003`, `BOOT_SEED = 117100` (`2,000`-draw whole-document cluster bootstrap over `40` `OOD-01` documents, linear percentiles).
- **Target slices (built in Step 2 `build-batches`):**
  - **Roles (`1,500` sentences):** All `1,151` `OOD-01` complete-teacher role disagreements + `349` stratified dual-teacher agreed-role calibration controls across all 8 roles & 8 domains, deterministically interleaved in section-grouped batches of `<= 8` targets.
  - **Marks (`500` targeted sentences, deduplicated across slices for API dispatch while preserving exact slice tags):**
    - `scope_or_limitation` (`300`): all `166` disagreements (`140` Gemma-only + `26` Qwen-only) + all `72` `both_yes` + `62` stratified `both_no` (`42` with role `state_limitation_or_caveat` + `20` random).
    - `epistemic_certainty` (`200`): all `50` `boosted` disagreements (`45` Gemma-only + `5` Qwen-only) + all `22` `both_yes` + `128` stratified `both_no` hard negatives (`64` `evaluative=yes`, `32` lexical traps `must|clearly|prove|strictly|certainly`, `32` plain declaratives).
  - **`10%` Intra-Judge Relabel Self-Check (`197` sentences on `OOD-01`):** `150` Roles (`10%` of `1,500`) + `47` Marks (`10%` of `476` deduplicated unique mark targets; capped at `50` when `>= 500`) in freshly shuffled batches (`RELABEL_SEED = 117003`), yielding `656` total section-grouped batches (`300` role + `198` mark + `113` relabel-role + `45` relabel-mark).
- **Four exhaustive, mutually exclusive verdicts (`evaluate_verdicts`, fail-closed on `None`/`NaN`/`inf`/`bool`):**
  1. `run_integrity_verdict`: `valid_run` iff `adjudication_coverage >= 0.98`, `relabel_role_exact >= 0.88`, `relabel_mark_exact >= 0.95`, `actual_spend_usd <= run_cap_usd`, and `i9_violations == 0`; else `invalid_run` (all 3 downstream verdicts = `blocked_by_invalid_run`).
  2. `scope_or_limitation_disposition_verdict`: `keep_scope_or_limitation` | `replace_with_atomic_flags_limitation` | `drop_mark_keep_role_and_slow_layer`.
  3. `epistemic_certainty_calibration_verdict`: `ready_for_track2_topup` | `needs_threshold_tightening`.
  4. `role_tiebreaker_diagnosis_verdict`: `confirms_gemma_bg_and_explain_overreach` | `symmetric_or_three_way_ambiguity` | `destabilizes_core_roles_abort`.

---

## 4. Step 2 Execution Commands (Run Only After Step 1 Review & Merge)

```sh
# 1. Verify freeze + build deterministic blinded batches (pure CPU, $0.00 USD)
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write OOD-02 Step 2 build-batches" -- \
  env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /work/embed-write/.venv/bin/python -m experiments.d117_ood02_deepseek_tiebreaker build-batches

# 2. Run resumable cloud DeepSeek adjudication (smoke first -> roles -> marks -> 10% relabel; hard $6.00 USD cap)
/work/gpuqueue/bin/gq run -c cpu:2 -e 45m -n "embed-write OOD-02 Step 2 adjudicate" -- \
  env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /work/embed-write/.venv/bin/python -m experiments.d117_ood02_deepseek_tiebreaker adjudicate --model deepseek-v4-pro

# 3. Run offline evaluation + 2000-draw whole-document cluster bootstrap + 4-axis verdicts
/work/gpuqueue/bin/gq run -c cpu:4 -e 10m -n "embed-write OOD-02 Step 2 evaluate" -- \
  env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d117_ood02_deepseek_tiebreaker evaluate
```
