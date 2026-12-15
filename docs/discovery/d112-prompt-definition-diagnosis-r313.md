# MV-63 Part A (D-112) · MV-42 failure-mode diagnosis & strengthened expanded role + mark design

**Status:** MV-63 Part A complete (R313/A350, 2026-12-15; **zero model requests sent**, `0.00` USD cloud spend).
**Basis:** LLM-built diagnostic over audited MV-42 journals (`MiniMax-M3` vs `deepseek-flash`, 29 test-half documents / 1,496 answered set-1 sentences, 22 documents / 1,001 answered set-2 sentences; D-023 audit `passes with notes`, PR #1416) and LLM-built candidate expanded Stage 1 scheme frozen under D-034 for D-112 Part B testing (**NOT** MV-44's operator-edited scheme; no person confirmed it).
**Privacy & blindness:** All MV-42 candidates are cited strictly by opaque slot (`role-1`–`role-14`, `mark-1`–`mark-5`, `other`) and areas by opaque number (`area-1`–`area-7`). Zero private corpus text, document IDs, titles, or MV-42 candidate names appear in this report or in `experiments/preregistration/d112_expanded_scheme.json`.

## 1. MV-42 failure-mode diagnosis (`experiments/d112_diagnosis.py`)

Run once at clean commit `5f946b70b49ab44e41e53cfad649e370e5982a05` under `gq cpu:4` (`lease 6c0aff6c8b`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, `model_requests_sent = 0`). Verified pinned MV-42 input hashes before reading:

- `output/moves/mv42-r313/list.json`: `86b2cc08313d73f6c6fe23c77c18837975d3d060cc971abefbc408af86b0c99f`
- `output/moves/mv42-r313/freeze.json`: `2648cf1ca7919e86d5b9011dbf86cfff70d62f6b75c227604262a59ed580dc92`
- `output/moves/mv42-r313/revisions.json`: `f1e6d7df26fe54fa3571d05bfd41b45816c8d9bb69cb9d60a2ca6544c25ac986`
- `output/moves/mv42-r313/results.json`: `70d6a89ee8fca2e4fb73af06d0ad4555268af20f2fe0425957b3d882128855f8`
- `output/moves/mv42-r313/requests-M.jsonl`: `362583ee27cac29d54502d937e7a4eb3c5d607b4758efcc9c3396dbfc4767633`
- `output/moves/mv42-r313/requests-D.jsonl`: `735a7d2d51fc9a078d115e60a0ced0f18d1868c6d0e266213c4636e5668c502d`
- Private diagnostic output `output/moves/mv63-r313/diagnosis.json`: `b6b89b4a71b89a84c5b3d6e15b82a967ed3edfe8ccb630af43d5b04c0325eb3a`

### 1.1 Key empirical findings (confirming D-112's root-cause hypothesis)

1. **Zero format/transport loss (`prompt_or_format_loss = 0/10` failures):** `requests-D.jsonl` had `0` retries and `0` unanswered sentences across 1,167 requests; `requests-M.jsonl` had `4` retries and only `5` unanswered sentences (`0.33 %` on `set1:roles`, `0` on `set2:roles` and all marks). MV-42 did **not** fail due to parsing or truncated outputs.
2. **MV-42's role prompts had `examples: false` and no contrastive boundary rules:** every single dropped role except `role-2` (`kappa = 0.6740`, dropped solely for `mean_share = 0.0274 < 0.03`) suffered from `boundary_confusion` and/or `asymmetric_threshold` + `ambiguous_definition` that one wording-only revision could not resolve (8 of 9 revised candidates stayed below `kappa = 0.60` on set 2; 5 of 9 actually **dropped** in kappa after revision!).
3. **The `43.5 %`–`56.1 %` `outside` gap is predominantly recoverable, NOT an unclassifiable void:** on set 2 (`n = 1,001` answered by both readers, evaluated against the 5 passing roles `role-3`, `role-7`, `role-9`, `role-11`, `role-13`):
   - **Both readers assigned a passing role:** `399 / 1,001` (`39.86 %`).
   - **Symmetric `outside` (neither reader assigned a passing role):** `395 / 1,001` (`39.46 %`), decomposing into:
     - **`both_dropped_role`:** `294 / 1,001` (`29.37 %`, **`74.4 %` of symmetric `outside`!**) — both readers recognized a real sentence role, but it landed in one of the 9 dropped slots.
     - **`one_other_one_dropped`:** `53 / 1,001` (`5.29 %`).
     - **`both_other` (genuine coverage residual):** only **`48 / 1,001` (`4.80 %`)**!
   - **Asymmetric `outside` (one reader assigned a passing role, the other did not):** `207 / 1,001` (`20.68 %`), heavily skewed `4.2 : 1` (`167` `M=passing, D=outside` [`77` `D=other`, `90` `D=dropped`] vs `40` `M=outside, D=passing` [`7` `M=other`, `33` `M=dropped`]).
   - **Area-numbered stability (set 2, opaque areas):** `symmetric_outside` spans `33.99 %` (`area-3`, `n = 203`) to `47.06 %` (`area-6`, `n = 153`), with D's `outside` share consistently exceeding M's across all 6 represented areas (`area-1`: `0.6356` vs `0.4407`; `area-2`: `0.6067` vs `0.4101`; `area-3`: `0.4680` vs `0.3645`; `area-5`: `0.6204` vs `0.4444`; `area-6`: `0.5359` vs `0.5294`; `area-7`: `0.5602` vs `0.4440`).
4. **Top cross-reader role confusion pairs (opaque slots):**
   - **Catch-all boundary magnet (`role-13`):** on set 2 (`n = 1,001`), `role-13` (the broad final role in MV-42's ask order) was involved in 7 of the top 10 off-diagonal confusion pairs: `other <-> role-13` (`63`; `59` `M=role-13 / D=other` vs `4` reverse — pure asymmetric `other` default!), `role-11 <-> role-13` (`22`), `role-4 <-> role-13` (`21`), `role-5 <-> role-13` (`19`), `role-10 <-> role-13` (`15`), `role-12 <-> role-13` (`15`), `role-9 <-> role-13` (`11`).
   - **Large dropped hub (`role-12`, `mean_share = 0.1104`, `kappa = 0.5505`):** on set 1 (`n = 1,496`), `role-12` was confused with `role-13` (`35`, `35/0` directional!), `other` (`21`, `21/0` directional!), `role-11` (`20`), `role-6` (`18`), `role-8` (`15`); on set 2 it remained confused with `role-13` (`15`), `role-6` (`13`), `other` (`10`, `10/0` directional), and `role-1` (`10`).
5. **`mark-2` (`boosted`) failure diagnosis:**
   - On set 1 (`1,447` compared): `M` positive `52` (`3.59 %`), `D` positive `60` (`4.15 %`), `both_yes = 26`, `m_yes_d_no = 26`, `m_no_d_yes = 34`, `unsure = {M: 53, D: 2}`, `kappa = 0.4428`.
   - After set-1 revision, on set 2 (`974` compared): `M` positive **more than doubled** to `88` (`9.03 %`) while `D` stayed flat at `38` (`3.90 %`, ratio `M/D = 2.32x`), giving `both_yes = 25`, `m_yes_d_no = 63`, `m_no_d_yes = 13`, and `kappa` **fell** by `-0.0808` (`0.4428 -> 0.3621`).
   - **Overlap with `mark-5` (`evaluative`) on set 1:** `40.38 %` of M's `mark-2` positives (`21/52`) and `38.10 %` of D's `mark-2` positives (`24/63`) co-occurred with `mark-5` (`evaluative`), compared to only `3.85 %`–`15.38 %` with `mark-1`/`mark-3`/`mark-4`. Without an explicit contrastive rule separating *epistemic certainty* (`boosted`) from *value/quality judgment* (`evaluative`), the two readers drifted to incompatible thresholds.

### 1.2 Per-slot failure-mode classification (all 19 MV-42 candidates)

| Slot | Outcome | Set-1 `kappa` (`M / D` share) | Set-2 `kappa` (`M / D` share) | Revision `Δkappa` | Primary & secondary failure modes |
| --- | --- | --- | --- | --- | --- |
| `role-1` | dropped | 0.5228 (`0.0267 / 0.0428`) | 0.5491 (`0.0240 / 0.0470`) | `+0.0263` | `asymmetric_threshold`, `boundary_confusion`, `ambiguous_definition` |
| `role-2` | dropped | 0.6740 (`0.0287 / 0.0261`) | — | — | `low_prevalence`, `boundary_confusion` |
| `role-3` | passed | 0.7411 (`0.0588 / 0.0475`) | 0.6850 (`0.0539 / 0.0320`) | `-0.0561` | none |
| `role-4` | dropped | 0.5438 (`0.0628 / 0.0521`) | 0.5377 (`0.0669 / 0.0599`) | `-0.0061` | `boundary_confusion`, `ambiguous_definition` |
| `role-5` | dropped | 0.4728 (`0.0274 / 0.0434`) | 0.4682 (`0.0460 / 0.0859`) | `-0.0047` | `asymmetric_threshold`, `boundary_confusion`, `ambiguous_definition` |
| `role-6` | dropped | 0.4525 (`0.0388 / 0.0321`) | 0.4157 (`0.0110 / 0.0220`) | `-0.0368` | `low_prevalence`, `asymmetric_threshold`, `boundary_confusion`, `ambiguous_definition` |
| `role-7` | passed | 0.6411 (`0.0401 / 0.0414`) | 0.6266 (`0.0230 / 0.0180`) | `-0.0145` | none |
| `role-8` | dropped | 0.5207 (`0.0481 / 0.0501`) | 0.5650 (`0.0470 / 0.0420`) | `+0.0443` | `boundary_confusion`, `ambiguous_definition` |
| `role-9` | passed | 0.6932 (`0.0421 / 0.0468`) | 0.6870 (`0.0480 / 0.0599`) | `-0.0061` | none |
| `role-10` | dropped | 0.5672 (`0.0461 / 0.0802`) | 0.5067 (`0.0330 / 0.0579`) | `-0.0605` | `asymmetric_threshold`, `boundary_confusion`, `ambiguous_definition` |
| `role-11` | passed (rev) | 0.4776 (`0.0709 / 0.0501`) | 0.6052 (`0.0719 / 0.0519`) | `+0.1276` | none |
| `role-12` | dropped | 0.5133 (`0.1678 / 0.0782`) | 0.5505 (`0.1369 / 0.0839`) | `+0.0372` | `asymmetric_threshold`, `boundary_confusion`, `ambiguous_definition` |
| `role-13` | passed | 0.6707 (`0.2413 / 0.2674`) | 0.5926 (`0.3686 / 0.2767`) | `-0.0782` | none |
| `role-14` | dropped | 0.2435 (`0.0154 / 0.0060`) | — | — | `low_prevalence`, `asymmetric_threshold`, `boundary_confusion` |
| `mark-1` | passed | 0.7188 (`0.1466 / 0.1399`) | — | — | none |
| `mark-2` | dropped | 0.4428 (`0.0359 / 0.0420`) | 0.3621 (`0.0902 / 0.0382`) | `-0.0808` | `asymmetric_threshold`, `ambiguous_definition` |
| `mark-3` | passed | 0.6240 (`0.0970 / 0.1067`) | — | — | none |
| `mark-4` | passed | 0.7096 (`0.1615 / 0.1043`) | — | — | none |
| `mark-5` | passed | 0.6122 (`0.1654 / 0.2240`) | — | — | none |

---

## 2. Strengthened expanded Stage 1 scheme design (`experiments/d112_expanded_scheme.py`)

This is an **LLM-built candidate scheme** for D-112 Part B testing (**not** MV-44's operator-edited scheme). It passes `experiments.closed_labelling.check_scheme` untouched while adding structured `contrastive_boundaries`, `near_misses`, and dedicated prompt builders (`build_role_prompt`, `build_mark_prompt`).

### 2.1 How each design change addresses a diagnosed MV-42 failure mode

1. **Eliminating the `other` default bias (`other <-> role-13` 63x, `other <-> role-12` 10x):** explicit anti-default-`other` instruction restricting `other` strictly to non-prose fragments/captions/formulas, paired with an explicit 10th role (`provide_background_or_context`) for domain framing and signposting.
2. **Breaking up the broad catch-all magnet (`role-13` / `role-12` hub):** split broad descriptive/explanatory functions into four sharply bounded roles with explicit contrastive decision rules (`describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`), preventing one giant catch-all from absorbing neighboring roles.
3. **Recovering the `29.4 %` `both_dropped_role` coverage gap:** retained all 5 passing role functions and repaired/consolidated the high-value dropped functions into 10 mutually exclusive writer-facing roles, ordered from most structurally specific to broadest:
   1. `propose_or_recommend`
   2. `state_limitation_or_caveat`
   3. `refute_or_reject`
   4. `compare_or_contrast`
   5. `define_or_classify`
   6. `state_assumption_or_premise`
   7. `describe_method_or_procedure`
   8. `report_finding_or_observation`
   9. `explain_mechanism_or_cause`
   10. `provide_background_or_context`
4. **Repairing `boosted` (`mark-2`) and expanding to 9 sharp writer-facing marks (D-112 addendum):** retained the 4 passing marks (`hedged`, `cites_source`, `quantified`, `evaluative`), repaired `boosted` with a strict contrastive boundary rule separating *epistemic certainty* (`clearly`, `proves`, `demonstrates`, `conclusively`) from *value/quality judgment* (`evaluative`: `effective`, `superior`, `poor`, `critical`), and added 4 high-value Stage 1 marks: `comparative_or_contrastive`, `scope_or_limitation`, `causal_or_explanatory`, `signposting_or_metadiscourse`.
5. **Worked synthetic examples & explicit near-misses in every prompt:** every one of the 10 roles and 9 marks includes **3 worked synthetic positive examples** (`doc: "synthetic-d112"`, zero private corpus text) and **2 explicit near-miss (`no`) examples** naming the exact neighbor category so both readers anchor on identical decision boundaries.

---

## 3. Part B preregistration & execution summary (D-034, D-102, D-069, D-089)

Frozen once at clean commit `5f946b70b49ab44e41e53cfad649e370e5982a05` under `gq cpu:4` (`lease 6c0aff6c8b`, `model_requests_sent = 0`, `0` journal files created). Tracked record: `experiments/preregistration/d112_expanded_scheme.json`.

### 3.1 Disjoint evaluation slice & exclusion proof

- **Source pool:** MV-56's unread discovery remainder after MV-56's stop (`870` stretches, `10,648` sentences).
- **Eligible after exclusions:** `867` stretches, `10,599` sentences (`9` documents, `780` sections).
- **Tail-half reverse round-robin draw (`target_sentences = 800`):** restricts to `eligible[433:]` (leaving `5,869` front sentences completely untouched; earliest selected index `437`, `5,936` front sentences untouched — verified `0` stretch overlap with MV-61's front-of-remainder slice) and draws round-robin across documents from the tail backwards:
  - **Selected `main` population:** `69` sections, `69` stretches, **`801` sentences**, **`4` documents**, **`2` areas** (`top-up = 0`).
  - **Hard exclusion counts:** `mv33_docs_overlap = 0` (`7` excluded), `test_half_docs_overlap = 0` (`29` excluded, covering all MV-42 docs), `mv43_docs_overlap = 0` (`3` excluded), `mv40_mv56_stretches_overlap = 0`, `mv51_mv37_sections_overlap = 0`.

### 3.2 Dual-card local readers, reliability bars, and `first_requests`

- **Reader A (`c0`):** `c0.gemma-26b` (`provider: "local"`, `base_url: null`, `price: null`, `cap_usd: null`, `0.00` USD cloud spend) — `first_requests`: `label = 1,060`, `relabel = 110`, `total = 1,170`.
- **Reader B (`c2`):** `c2.qwen3.8-27b-hq` (`provider: "local"`, `base_url: null`, `price: null`, `cap_usd: null`, `0.00` USD cloud spend) — `first_requests`: `label = 1,060`, `relabel = 110`, `total = 1,170`.
- **Frozen bars:** per-role & per-mark Cohen's `kappa >= 0.60`, whole-document 95 % bootstrap CIs (`1,000` resamples, seed `63001`), target `outside <= 0.25`, `soft.most_without <= 0.05`, `relabel` `10 %` (`>= 0.85`, seed `63002`), `examples` (`>= 10`, `>= 2` docs, `>= 2` areas, seed `63003`), `folds` (`4`, seed `63004`), `audit` (`40`, seed `63005`).

### 3.3 Pinned hashes (Part A freeze)

- `experiments/preregistration/d112_expanded_scheme.json`: `95442d58dc8e36a828a1514cd60a8c18b458daa4df1c0c587e07629b33f4a124`
- `output/moves/mv63-r313/scheme.json`: `643efefafed614e8099483204fa78917c3f493d4e500c54325c4bc19286310e8`
- `output/moves/mv63-r313/config.json`: `ce227807471eef05a6dd1ea5873c5d171455610839cd580a36c6f9624137d140`
- `output/moves/mv63-r313/sections.jsonl`: `7b2810a6a41308ea64b2db05070e8662a95ccbc38688291c2beeadd81c4081d6`
- `output/moves/mv63-r313/run/plan.json`: `dcd6c0ef67d2487fc1a99d7468100dd0534d41f959c57d26521d0bd2b36dfdcf`
- `output/moves/mv63-r313/freeze.json`: `280ad29ca0bdb24c6eabd81b67e0ed82fc7987867fc9d6a4e46b8b8e3fb25917`

### 3.4 Part B execution commands (after D-034 merge of this PR to `origin/main`)

Readers A (`c0.gemma-26b`) and B (`c2.qwen3.8-27b-hq`) run on independent 3090 cards in parallel under `gq` leases (D-102, D-069), followed by D-089 model unloads and CPU scoring:

```sh
# Reader A on c0 (c0.gemma-26b; 1,170 first requests)
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 90m -n "embed-write MV-63 Part B Reader A c0.gemma-26b" -- \
  env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d112_part_b label A --out /work/embed-write/output/moves/mv63-r313/run

# D-089 unload c0.gemma-26b when Reader A finishes
/work/gpuqueue/bin/gq run -c llm=c0.gemma-26b -e 1m -n "embed-write MV-63 Part B unload c0.gemma-26b" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.gemma-26b

# Reader B on c2 (c2.qwen3.8-27b-hq; 1,170 first requests; may run in parallel with Reader A)
/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 90m -n "embed-write MV-63 Part B Reader B c2.qwen3.8-27b-hq" -- \
  env PYTHONPATH=. /work/embed-write/.venv/bin/python -m experiments.d112_part_b label B --out /work/embed-write/output/moves/mv63-r313/run

# D-089 unload c2.qwen3.8-27b-hq when Reader B finishes
/work/gpuqueue/bin/gq run -c llm=c2.qwen3.8-27b-hq -e 1m -n "embed-write MV-63 Part B unload c2.qwen3.8-27b-hq" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.qwen3.8-27b-hq

# Score Part B (CPU only, whole-document 95% bootstrap CIs, seed 63001)
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-63 Part B report" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d112_part_b report --out /work/embed-write/output/moves/mv63-r313/run
```
