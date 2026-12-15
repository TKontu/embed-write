# MV-67 Step 1 (D-112 v3) · Tightened 8-Role + 9-Mark Scheme & Multi-Document Freeze

**Status:** MV-67 Step 1 frozen under D-034 (R313/A387, 2026-12-15; `0` model requests sent, `0.00` USD cloud spend). Awaiting independent strong-model review and merge before any Step 2 model request.
**Basis & authority:** **LLM-built candidate scheme under D-112 & addendum and D-110; NOT MV-44's operator-edited scheme; zero expert/operator judgment; decides nothing for MV-33, MV-43, or MV-44.** Not a reading attempt of D-078.
**Privacy:** Strictly aggregate counts, SHA-256 hashes, and public synthetic scheme definitions. **Zero private corpus text, zero document IDs or titles, zero section headings, and zero secrets appear in this note or in `experiments/preregistration/d112_v3_expanded_scheme.json`.**

---

## 1. Exact scheme changes from MV-64 (v2 → v3)

MV-64 Step 2 (audited, PR #1456, merge `bc7d377`) kept `outside` (`other`) at `3.24 %` (`[1.69 %, 5.17 %]`) across 24 documents / 7 areas and passed `7/9` marks (with calibrated `hedged` at `0.7042` and `comparative_or_contrastive` at `0.6280`) and `4/9` roles, leaving specific audited residuals that MV-67 v3 directly resolves:

### 1.1 Tightened 8-role scheme (collapsed 1 ultra-rare role + 3 explicit decision rules)

- **Dropped / collapsed:** `refute_or_reject` (`1.31 %` mean share, `kappa = 0.3668` in MV-64). Contrasting or challenging an alternative view or prior claim now routes into `compare_or_contrast`, and noting a failure, breakdown, or invalidity routes into `state_limitation_or_caveat`.
- **Retained 8 practical Stage 1 roles** (decision-procedure order 1..8, each with strengthened operational definition, contrastive boundaries against close neighbors, `3` synthetic positive examples, and `2`–`3` synthetic near-miss counterexamples under `doc = "synthetic-d112-v3"`):
  1. `propose_or_recommend` (MV-64 `kappa = 0.6596`, PASS)
  2. `state_limitation_or_caveat` (MV-64 `kappa = 0.2874`; absorbed breakdown/invalidity cases from `refute_or_reject` + **Limitation-Priority Rule**; `3` near-misses)
  3. `compare_or_contrast` (MV-64 `kappa = 0.7067`, PASS; absorbed challenging/contrasting prior claims from `refute_or_reject`)
  4. `define_or_classify` (MV-64 `kappa = 0.5672`, borderline; tightened boundary against `explain_mechanism_or_cause`; `3` near-misses)
  5. `describe_method_or_procedure` (MV-64 `kappa = 0.6173`, PASS)
  6. `report_finding_or_observation` (MV-64 `kappa = 0.6232`, PASS)
  7. `explain_mechanism_or_cause` (MV-64 `kappa = 0.5308`; tightened by **Background-Exclusion & Causal-Link Rule**; `3` near-misses)
  8. `provide_background_or_context` (MV-64 `kappa = 0.4874`, asymmetric `A=31.91 %` vs `B=15.75 %`; tightened by **Own-Work**, **Limitation-Priority**, and **Background-Exclusion** rules; `3` near-misses)
- **Three explicit cross-role decision rules** (encoded in both role definitions/boundaries and `build_role_prompt`):
  - **Own-Work vs Prior/General-Knowledge Rule** (retained from v2): (a) own measurements/observations/counts of the investigated case → `report_finding_or_observation`; (b) own data collection/test setup/procedure → `describe_method_or_procedure`; (c) external prior literature, regulations/standards, general domain background, or signposting → `provide_background_or_context`.
  - **Limitation-Priority Rule** (new in v3, targeting MV-64's `22` `state_limitation_or_caveat` vs `explain_mechanism_or_cause` and `20` vs `provide_background_or_context` confusions): any sentence whose primary rhetorical purpose is to state a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction MUST be labelled `state_limitation_or_caveat` even if it mentions a cause, mechanism, or background factor.
  - **Background-Exclusion & Causal-Link Rule** (new in v3, targeting MV-64's top 3 confusion pairs): (a) `provide_background_or_context` is strictly for external prior literature, historical/regulatory setting, or scene-setting outside the present investigation — NEVER for explaining how the investigated system behaves or reporting facts of the investigated case; (b) `explain_mechanism_or_cause` requires an explicit causal or mechanistic link (why or how X produces, drives, or governs Y), NOT mere empirical description (`report_finding_or_observation`) and NOT a formal term/metric definition or taxonomic classification (`define_or_classify`).

### 1.2 Tightened 9-mark scheme (Positive-Threshold Calibration on the 2 remaining sub-0.60 marks)

All **9 practical Stage 1 marks** are retained (`3` synthetic positive examples + `2`–`3` synthetic near-miss examples each). The **7 passing marks from MV-64** (`hedged` `0.7042`, `cites_source` `0.6029`, `quantified` `0.7662`, `evaluative` `0.6303`, `comparative_or_contrastive` `0.6280`, `causal_or_explanatory` `0.6805`, `signposting_or_metadiscourse` `0.6190`) are preserved **verbatim** from MV-64 v2. The **2 remaining sub-`0.60` marks** where Reader A over-flagged relative to Reader B (`2.63x` and `2.04x`) add explicit **Positive-Threshold Calibration & Strict Exclusion Rules** plus `3` sharper near-miss counterexamples in both `scheme.json` and `build_mark_prompt`:

| Mark | MV-64 `kappa` | Target | v3 Positive-Threshold Calibration & Strict Exclusion |
| --- | --- | --- | --- |
| `boosted` | `0.5079` (`A=3.45 %` vs `B=1.31 %`) | `>= 0.60` | Mark `yes` ONLY when an explicit lexical certainty or emphatic epistemic booster appears (`clearly`, `undoubtedly`, `conclusively`, `definitely`, `must`, `strongly confirms`, `unmistakably`). Strictly EXCLUDE plain declarative assertions, ordinary strong adjectives (`major`, `large`, `significant`), value judgments (`effective`, `critical`), and mere factual certainty without an explicit epistemic booster — when in doubt, mark `NO`. |
| `scope_or_limitation` | `0.5207` (`A=7.87 %` vs `B=3.85 %`) | `>= 0.60` | Mark `yes` ONLY when an explicit boundary, caveat, or applicability restriction restricts the validity or coverage of a claim/model/study (`only applies to`, `limited to`, `does not cover`, `caveat`, `cannot be generalized`, `excluding`, `within the range of`). Strictly EXCLUDE ordinary technical parameters, routine method/setup descriptions, and general conditionals that do not restrict the validity/scope of a claim — when in doubt, mark `NO`. |

---

## 2. Multi-document, multi-area disjoint discovery slice

After excluding all 9 prior slices (including MV-64's `76` stretches), the remaining eligible non-MV-33 discovery pool in `mv40/mv56` spans **`14` distinct documents across `5` corpus areas**. Under the R313/A387 planner decision lowering `MIN_DOCUMENTS = 14` (preserving strict `0`-overlap against all 9 prior slices inside the `mv40/mv56` discovery pool), MV-67 draws deterministically via round-robin across **all `14` eligible non-MV-33 discovery documents spanning `5` corpus areas** (`target_sentences = 1,200`, `min_documents = 14`), prioritizing completely unread post-MV-56 stretches first per document and then MV-40/MV-56 open-only discovery stretches (which were only ever open-described in MV-40/MV-56 and NEVER closed-labelled).

### 2.1 Frozen population & transparent source breakdown

| Slice / pool | Stretches | Sentences | Documents | Sections | Areas |
| --- | --- | --- | --- | --- | --- |
| Eligible pool: unread post-MV-56 | `682` | `8,088` | `4` | `633` | — |
| Eligible pool: MV-40/MV-56 open-only | `191` | `2,878` | `14` | `144` | — |
| Eligible pool: combined | `873` | `10,966` | `14` | `769` | `5` |
| **Selected: unread post-MV-56** | **`23`** | **`326`** | **`4`** | **`23`** | — |
| **Selected: MV-40/MV-56 open-only** | **`52`** | **`886`** | **`10`** | **`39`** | — |
| **Frozen MV-67 `main` total** | **`75`** | **`1,212`** | **`14`** | **`62`** | **`5`** |
| Frozen MV-67 `top-up` | `0` | `0` | `0` | `0` | `0` |

### 2.2 Strict zero-overlap exclusion verification (all 9 prior slices incl. MV-64)

| Excluded source | Granularity | Excluded count | Overlap with MV-67 |
| --- | --- | --- | --- |
| MV-33 (`mv33-r313/freeze.json`) | Document | `7` docs | **`0`** |
| MV-40 test half (includes MV-42; `mv40-r313/freeze.json`) | Document | `29` docs | **`0`** |
| MV-42 (`mv42-r313/freeze.json`) | Document | `0` extra beyond test half | **`0`** |
| MV-43 (`mv43-r313/freeze.json`) | Document | `3` docs | **`0`** |
| MV-51 (`mv51-r313/freeze.json`) | Section | `812` sections | **`0`** |
| MV-37 (`mv37-r313/freeze.json`) | Section | `181` sections | **`0`** |
| MV-61 (`mv61-r313/sections.jsonl`) | Stretch | `101` stretches | **`0`** |
| MV-63 (`mv63-r313/sections.jsonl`) | Stretch | `69` stretches | **`0`** |
| MV-64 (`mv64-r313/sections.jsonl`) | Stretch | `76` stretches | **`0`** |

---

## 3. Dual-card local config, gates, and Step 2 execution contract (`0.00` USD)

- **Readers:** `A = c0.gemma-26b` (`card: c0`, `provider: local`) and `B = c2.qwen3.8-27b-hq` (`card: c2`, `provider: local`), `base_url = price = cap_usd = null`, `roles_a_request = 10`, `marks_a_request = 10`.
- **Planned first requests (per reader):** `1,480` label + `150` relabel = **`1,630` total** (`3,260` combined across A and B; `0` sent in Step 1).
- **Frozen bars & bootstrap:** `role_kappa >= 0.60`, `mark_kappa >= 0.60`, `outside <= 0.25`, `relabel >= 0.85` (`share = 0.10`, seed `67002`), whole-document 95 % bootstrap (**`2,000` resamples**, seed **`67001`**, across `14` documents), `5` document-held-out folds (seed `67004`), `40`-item audit sample (seed `67005`).
- **Explicit Step 2 contract (F1, F2, and `gq` lease recording):**
  - **F1 (partial-parse handling):** Chunks with any unanswered/`None` sentence after parsing MUST remain `status="partial"` (eligible for retry up to `MAX_PARSE_ATTEMPTS`) and are NEVER silently promoted to `status="ok"` in journals or collapsed into full-error-only counts in prose.
  - **F2 (direct guard unit tests):** Unit tests for non-local provider, non-local endpoint URL, and invalid model alias MUST invoke `check_dual_local_config` and endpoint guards directly (bypassing freeze-hash mismatch) and assert the specific guard refusal message (already verified in `tests/test_d112_v3_scheme.py`).
  - **`GQ_LEASE_ID` / `GQ_LEASE` recording:** Step 2 runner MUST read both `GQ_LEASE_ID` and `GQ_LEASE` environment variables (`os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")`) when recording the active gpuqueue lease id in journal headers and run summaries, so lease ids are never logged as `null`.

---

## 4. Freeze execution & SHA-256 manifest

- **Green code commit:** `b97c1e5b745c566cb69826f866de8bc62f961130`
- **Freeze command:** `/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write R313/A387 freeze" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d112_v3_scheme freeze --moves-dir /work/embed-write/output/moves --out /work/embed-write/output/moves/mv67-r313 --prereg experiments/preregistration/d112_v3_expanded_scheme.json`
- **Freeze lease:** `4db7d76c78` (`cpu:2`, threads `2`, `exit 0`, `0` model requests, `0.00` USD)

### 4.1 Frozen private artifacts (`/work/embed-write/output/moves/mv67-r313/`) & tracked preregistration

| Artifact | SHA-256 |
| --- | --- |
| `output/moves/mv67-r313/scheme.json` (private) | `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` |
| `output/moves/mv67-r313/config.json` (private) | `61f72d0911b95083eab7845a4038448409e42ef0782720dcdf34ff26a5abf0d3` |
| `output/moves/mv67-r313/sections.jsonl` (private) | `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2` |
| `output/moves/mv67-r313/run/plan.json` (private) | `f44620d859894728e99608b8cfec7a03efdf5a7906f716be558dbff5f679612e` |
| `output/moves/mv67-r313/freeze.json` (private) | `7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a` |
| `experiments/preregistration/d112_v3_expanded_scheme.json` (tracked) | `8623d3a65d4ef0ba3a9cd227532192f36761abf2b9ef3254d8a5c5e017af68b2` |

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
| `mv64-r313/sections.jsonl` | `9bb3c16a9c6592052521d9147a77468887e340f6f44d51c7097742564c621c69` |
| `experiments/d112_v3_scheme.py` | `e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019` |
| `experiments/closed_labelling.py` | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/card_rule.py` | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |

---

## 5. Planned Step 2 commands (after independent D-034 review & merge; `0.00` USD)

Reader A (`c0`) and Reader B (`c2`) run in parallel on separate RTX 3090s, followed by D-089 unloads, `report` (`2,000` whole-document bootstrap resamples, seed `67001`), and D-023 clean-room audit:

```sh
# Parallel on c0 (Reader A) and c2 (Reader B) — 0.00 USD cloud spend:
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 60m -n "embed-write MV-67 label A" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_runner label A --out /work/embed-write/output/moves/mv67-r313

/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 90m -n "embed-write MV-67 label B" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_runner label B --out /work/embed-write/output/moves/mv67-r313

# After both finish + D-089 unloads on c0 and c2:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-67 report" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_v3_runner report --out /work/embed-write/output/moves/mv67-r313
```
