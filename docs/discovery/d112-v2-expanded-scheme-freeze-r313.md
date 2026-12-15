# MV-64 Step 1 (D-112 v2) · Tightened 9-Role + 9-Mark Scheme & Multi-Document Freeze

**Status:** MV-64 Step 1 frozen under D-034 (R313/A359, 2026-12-15; `0` model requests sent, `0.00` USD cloud spend). Awaiting independent strong-model review and merge before any Step 2 model request.
**Basis & authority:** **LLM-built candidate scheme under D-112 & D-110; NOT MV-44's operator-edited scheme; zero expert/operator judgment; decides nothing for MV-33, MV-43, or MV-44.** Not a reading attempt of D-078.
**Privacy:** Strictly aggregate counts, SHA-256 hashes, and public synthetic scheme definitions. **Zero private corpus text, zero document IDs or titles, and zero secrets appear in this note or in `experiments/preregistration/d112_v2_expanded_scheme.json`.**

---

## 1. Exact scheme changes from MV-63 (v1 → v2)

MV-63 Part B (audited, PR #1437) reduced `outside` (`other`) from `43.5 %`–`56.1 %` (MV-42) to `1.47 %`, repaired `boosted` to `kappa = 0.7096`, and passed `7/10` roles and `6/9` marks at `kappa >= 0.60`, leaving three specific audited residuals that MV-64 v2 directly resolves:

### 1.1 Tightened 9-role scheme (dropped 1 ultra-rare role + Own-Work Decision Rule)

- **Dropped:** `state_assumption_or_premise` (`0.38 %` prevalence, `kappa = 0.3319` in MV-63). Explicit framing/background premises now route into `provide_background_or_context`, and governing causal/physical conditions route into `explain_mechanism_or_cause`.
- **Retained 9 practical Stage 1 roles** (decision-procedure order 1..9, each with strengthened operational definition, contrastive boundaries against close neighbors, `3` synthetic positive examples, and `2` synthetic near-miss counterexamples under `doc = "synthetic-d112-v2"`):
  1. `propose_or_recommend` (MV-63 `kappa = 0.7926`)
  2. `state_limitation_or_caveat` (MV-63 `kappa = 0.6160`)
  3. `refute_or_reject` (MV-63 `kappa = 0.6030`)
  4. `compare_or_contrast` (MV-63 `kappa = 0.6811`)
  5. `define_or_classify` (MV-63 `kappa = 0.6764`)
  6. `describe_method_or_procedure` (MV-63 `kappa = 0.5805`, borderline)
  7. `report_finding_or_observation` (MV-63 `kappa = 0.6453`)
  8. `explain_mechanism_or_cause` (MV-63 `kappa = 0.6736`)
  9. `provide_background_or_context` (MV-63 `kappa = 0.4165`, drove 88 top disagreements vs roles 6 & 7)
- **Own-Work vs Prior/General-Knowledge Decision Rule** (encoded in both role definitions/boundaries and `build_role_prompt`):
  - **(a)** Statements describing what *this* report, study, audit, or author measured, observed, inspected, calculated, or recorded belong to `report_finding_or_observation` (NOT `provide_background_or_context`), even when stating baseline facts or descriptive counts of the investigated case.
  - **(b)** Statements describing how *this* report, study, or author collected data, ran tests, configured instruments, selected samples, or applied criteria belong to `describe_method_or_procedure` (NOT `provide_background_or_context` or `report_finding_or_observation`).
  - **(c)** `provide_background_or_context` is strictly reserved for prior literature, standing regulations/standards, general domain background, historical context established *outside* the present investigation/analysis, document signposting, or explicit framing/background premises.

### 1.2 Tightened 9-mark scheme (Positive-Threshold Calibration on the 3 sub-0.60 marks)

All **9 practical Stage 1 marks** are retained (`3` synthetic positive + `2` synthetic near-miss examples each). The 6 passing marks from MV-63 (`boosted` `0.7096`, `cites_source` `0.6041`, `quantified` `0.9017`, `evaluative` `0.6886`, `causal_or_explanatory` `0.7279`, `signposting_or_metadiscourse` `0.8870`) preserve their operational definitions and boundaries. The 3 sub-`0.60` marks where Reader A systematically over-flagged relative to Reader B add explicit **Positive-Threshold Calibration & Strict Exclusion Rules** plus sharper near-miss counterexamples in both `scheme.json` and `build_mark_prompt`:

| Mark | MV-63 `kappa` | Target | v2 Positive-Threshold Calibration & Strict Exclusion |
| --- | --- | --- | --- |
| `hedged` | `0.5877` | `>= 0.60` | Require an explicit epistemic/uncertainty/possibility marker (`may`, `might`, `could`, `likely`, `appears`, `suggests`, `approximately`, `tentatively`, `uncertain`) modifying a claim; exclude plain past-tense empirical reporting, polite recommendations, or domain conditions without epistemic uncertainty. |
| `scope_or_limitation` | `0.5618` | `>= 0.60` | Require an explicit qualifier bounding applicability, coverage, data gap, or methodological constraint (`only`, `limited to`, `excludes`, `cannot determine`, `does not cover`, `within this sample`); exclude ordinary experimental parameter descriptions or general background conditions. |
| `comparative_or_contrastive` | `0.4843` | `>= 0.60` | Require an explicit comparison or contrast between two named entities, conditions, periods, groups, or baselines (`higher than`, `compared with`, `whereas`, `in contrast to`, `differs from`, `unlike`, `exceeds`); exclude standalone measurements, single-entity trends without a second comparator, or simple lists. |

---

## 2. Multi-document, multi-area disjoint discovery slice

MV-63 Part B's 4-document slice produced discrete, coarse whole-document 95 % bootstrap CIs. MV-64 draws deterministically via round-robin across **all 24 eligible non-MV-33 discovery documents spanning 7 corpus areas** (`target_sentences = 1,200`, `min_documents = 20`), prioritizing completely unread post-MV-56 stretches first per document and then MV-40/MV-56 open-only discovery stretches (which were only ever open-described in MV-40/MV-56 and NEVER closed-labelled).

### 2.1 Frozen population & transparent source breakdown

| Slice / pool | Stretches | Sentences | Documents | Sections | Areas |
| --- | --- | --- | --- | --- | --- |
| Eligible pool: unread post-MV-56 | `697` | `8,291` | `4` | `648` | — |
| Eligible pool: MV-40/MV-56 open-only | `252` | `3,895` | `24` | `173` | — |
| Eligible pool: combined | `949` | `12,186` | `24` | `813` | `7` |
| **Selected: unread post-MV-56** | **`15`** | **`203`** | **`4`** | **`15`** | — |
| **Selected: MV-40/MV-56 open-only** | **`61`** | **`1,017`** | **`20`** | **`46`** | — |
| **Frozen MV-64 `main` total** | **`76`** | **`1,220`** | **`24`** | **`61`** | **`7`** |
| Frozen MV-64 `top-up` | `0` | `0` | `0` | `0` | `0` |

### 2.2 Strict zero-overlap exclusion verification

| Excluded source | Granularity | Excluded count | Overlap with MV-64 |
| --- | --- | --- | --- |
| MV-33 (`mv33-r313/freeze.json`) | Document | `7` docs | **`0`** |
| MV-40 test half (includes MV-42; `mv40-r313/freeze.json`) | Document | `29` docs | **`0`** |
| MV-42 (`mv42-r313/freeze.json`) | Document | `0` extra beyond test half | **`0`** |
| MV-43 (`mv43-r313/freeze.json`) | Document | `3` docs | **`0`** |
| MV-51 (`mv51-r313/freeze.json`) | Section | `812` sections | **`0`** |
| MV-37 (`mv37-r313/freeze.json`) | Section | `181` sections | **`0`** |
| MV-61 (`mv61-r313/sections.jsonl`) | Stretch | `101` stretches | **`0`** |
| MV-63 (`mv63-r313/sections.jsonl`) | Stretch | `69` stretches | **`0`** |

---

## 3. Dual-card local config, gates, and Step 2 contract (`0.00` USD)

- **Readers:** `A = c0.gemma-26b` (`card: c0`, `provider: local`) and `B = c2.qwen3.8-27b-hq` (`card: c2`, `provider: local`), `base_url = price = cap_usd = null`, `roles_a_request = 10`, `marks_a_request = 10`.
- **Planned first requests (per reader):** `1,510` label + `160` relabel = **`1,670` total** (`3,340` combined across A and B; `0` sent in Step 1).
- **Frozen bars & bootstrap:** `role_kappa >= 0.60`, `mark_kappa >= 0.60`, `outside <= 0.25`, `relabel >= 0.85` (`share = 0.10`, seed `64002`), whole-document 95 % bootstrap (`1,000` resamples, seed `64001`, across `24` documents), `5` document-held-out folds (seed `64004`), `40`-item audit sample (seed `64005`).
- **Explicit Step 2 contract fixing MV-63 audit findings F1 & F2:**
  - **F1 (partial-parse handling):** Chunks with any unanswered/`None` sentence after parsing MUST remain `status="partial"` (eligible for retry up to `MAX_PARSE_ATTEMPTS`) and are NEVER silently promoted to `status="ok"` in journals or collapsed into full-error-only counts in prose.
  - **F2 (direct guard unit tests):** Unit tests for non-local provider, non-local endpoint URL, and invalid model alias MUST invoke `check_dual_local_config` and endpoint guards directly (bypassing freeze-hash mismatch) and assert the specific guard refusal message (already verified in `tests/test_d112_v2_scheme.py`).

---

## 4. Freeze execution & SHA-256 manifest

- **Green code commit:** `84780115364f60d1c5bc1e594ed8bd8b6939f610`
- **Freeze command:** `/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write R313/A359 MV-64 freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.d112_v2_scheme freeze --out /work/embed-write/output/moves/mv64-r313`
- **Freeze lease:** `aedb7796ae` (`cpu:4`, threads `4`, `exit 0`, `0` model requests, `0.00` USD)

### 4.1 Frozen private artifacts (`/work/embed-write/output/moves/mv64-r313/`) & tracked preregistration

| Artifact | SHA-256 |
| --- | --- |
| `output/moves/mv64-r313/scheme.json` (private) | `d6c87535fc55a4a0c3641babbdbbf3edb3cb00db5924827463edc1703c9a3e07` |
| `output/moves/mv64-r313/config.json` (private) | `7b2420a4f1f5edf417857654aaaa9147bfac0c079a2c6cd61052c74c6ee78d10` |
| `output/moves/mv64-r313/sections.jsonl` (private) | `9bb3c16a9c6592052521d9147a77468887e340f6f44d51c7097742564c621c69` |
| `output/moves/mv64-r313/run/plan.json` (private) | `b95248265d6a4025ae5d4b8d081ad7be11db4bbecb97ee2842bf262debb8671d` |
| `output/moves/mv64-r313/freeze.json` (private) | `8a479d74cbb81744a8bb4ba105efcd765ae67e2d88c369fad9187474c1b47b82` |
| `experiments/preregistration/d112_v2_expanded_scheme.json` (tracked) | `0426cf94d6d77fa15bd2cd898cd5f0614b6bdb4771dcd2e03af54d0f9a71284b` |

### 4.2 Pinned upstream inputs & code SHA-256s

| File | SHA-256 |
| --- | --- |
| `mv40-r313/freeze.json` | `dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588` |
| `mv56-r313/freeze.json` | `282b098eebb987a62d3ca216f1bb26d0ad3d7716e702a990e76ddc8522741c63` |
| `mv33-r313/freeze.json` | `a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b` |
| `mv42-r313/freeze.json` | `2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92` |
| `mv43-r313/freeze.json` | `0889e6a5b60c35e0d04c6152d8f13d6670286feb160df050f52d5aed1f2b67d7` |
| `mv51-r313/freeze.json` | `ddfb82c7a765c1d73c200b820a0658df1f0eb492f41f20233eb0a4feb714bddd` |
| `mv37-r313/freeze.json` | `f888cc808ab1acbfbeee71c78509c550f5afafb42e029cb4d46798f99932f1c3` |
| `mv61-r313/sections.jsonl` | `424e400c62e79ab4c9e7faf9b152aa8b596912ee5343d38a40703cd8e1b97f12` |
| `mv63-r313/sections.jsonl` | `7b2810a6a41308ea64b2db05070e8662a95ccbc38688291c2beeadd81c4081d6` |
| `experiments/d112_v2_scheme.py` | `f7a358550f0391440e59ff7442d7f13167cfad2b4df985015bb5983a7bf22b00` |
| `experiments/closed_labelling.py` | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/card_rule.py` | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |

---

## 5. Planned Step 2 commands (after independent D-034 review & merge; `0.00` USD)

Reader A (`c0`) and Reader B (`c2`) run in parallel on separate RTX 3090s, followed by D-089 unloads, `report`, and D-023 clean-room audit:

```sh
# Parallel on c0 (Reader A) and c2 (Reader B) — 0.00 USD cloud spend:
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 60m -n "embed-write MV-64 label A" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v2_runner label A --out /work/embed-write/output/moves/mv64-r313

/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 90m -n "embed-write MV-64 label B" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v2_runner label B --out /work/embed-write/output/moves/mv64-r313

# After both finish + D-089 unloads on c0 and c2:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-64 report" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v2_runner report --out /work/embed-write/output/moves/mv64-r313
```
