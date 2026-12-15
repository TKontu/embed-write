# MV-71 Step 1 (D-114) · Atomic Roles & Marks Taxonomy, Deterministic MV-67 v3 Rollup & Freeze

**Status:** MV-71 Step 1 frozen under D-034 (R313/A407, 2026-12-15; `0` model requests sent, `0` fits run, `$0.00` USD cloud spend; keystone taxonomy design executed on `gemini-4-carbon-high` per explicit operator authorization under D-114). Awaiting independent strong-model D-034 review and merge before any Step 2 model call.
**Basis & authority:** **LLM-built candidate atomic taxonomy under D-114 and D-110; NOT MV-44's or MV-46's final operator-edited scheme; zero expert/operator annotation judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.** Baseline figures quoted below come from D-023-audited MV-67 Step 2 (`PR #1472`, merge `036f090`: LLM-built dual-3090 reading across `c0.gemma-26b` and `c2.qwen3.8-27b-hq` on `14` disjoint non-MV-33 discovery documents / `5` areas / `62` sections / `75` stretches / `1,212` sentences, `2,000` whole-document bootstrap draws, seed `67001`). Not a reading attempt of D-078.
**Privacy:** Strictly aggregate counts, SHA-256 digests, and 100% synthetic/invented definitions and examples. **Zero private corpus text, zero document IDs or titles, zero section headings, and zero corpus 6-grams appear in this note or in `experiments/preregistration/d114_atomic_scheme.json`.**

---

## 1. Controlled hypothesis & semantic evaluation of every MV-67 v3 label (D-114)

**Operator hypothesis (D-114):** Compound `X_or_Y` labels that jam two distinct rhetorical or epistemic concepts into one bucket (such as `define_or_classify` and `propose_or_recommend`) and vague, directionless marks (such as `boosted`, which fails to state which dimension or direction is strengthened) blur boundaries and depress inter-reader reliability. Replacing jammed two-concept labels with separate unambiguous atomic categories — while collapsing `X_or_Y` to one descriptive label **only** when the two halves are true synonyms for one single concept — and making vague marks explicit and direction-specific is hypothesized to improve inter-reader precision and coverage even with more total categories.

### 1.1 Semantic audit of all 8 MV-67 v3 roles (`8` compound roles → `12` atomic roles, `0` `_or_`)

| # | MV-67 v3 Role | MV-67 `kappa` (share) | D-114 Semantic Verdict | Atomic Target(s) | Semantic & Empirical Rationale |
| --- | --- | --- | --- | --- | --- |
| 1 | `propose_or_recommend` | `0.7439` (`4.39 %`) | **SPLIT** (2 distinct speech acts) | `recommend`, `propose` | **Not synonyms:** `recommend` issues deontic prescriptive guidance urging a concrete operational action, policy, or engineering choice (`should`, `ought to`, `we recommend`), whereas `propose` performs an epistemic/exploratory act putting forward a hypothesis, theoretical model, candidate design, or future-test direction without an action mandate. In MV-67, Reader A missed `22` of Reader B's positives (`2` `A_only` vs `24` `B_only`), routing non-prescriptive proposals into background. |
| 2 | `state_limitation_or_caveat` | `0.6178` (`6.22 %`) | **SPLIT** (defect vs applicability bound) | `state_limitation`, `state_caveat` | **Not synonyms:** `state_limitation` asserts an internal defect, methodological shortcoming, missing/corrupted data, error source, or model/system breakdown, whereas `state_caveat` states an applicability domain boundary, valid parameter regime, or explicit scope exclusion on an otherwise sound estimate or model. Disambiguated deterministically by the **Defect-First Rule** (any asserted flaw, gap, or failure routes to `state_limitation`). |
| 3 | `compare_or_contrast` | `0.6710` (`5.18 %`) | **SINGLE SYNONYM** (1 relational act) | `compare` | Idiomatic English doublet for **one single relational move**: placing two or more explicitly named comparators (entities, cohorts, baselines, or prior claims) side by side on a shared dimension to state their relative magnitude, similarity, or divergence. Quantitative comparisons (`34 % lower than`) simultaneously compare and differentiate on one scale. |
| 4 | `define_or_classify` | `0.5401` (`5.18 %`, **fail**) | **SPLIT** (intension vs extension) | `define`, `classify` | **Mandatory D-114 split** of an MV-67 sub-`0.60` failure (`A = 3.07 %` vs `B = 7.30 %`): `define` specifies the intensional meaning, equivalence, or formula of a single term, symbol, or metric ($X \equiv_{\text{def}} Y$), whereas `classify` partitions an extensional domain into discrete named types/tiers or assigns taxonomic class membership ($S = C_1 \sqcup \dots \sqcup C_k$). |
| 5 | `describe_method_or_procedure` | `0.6523` (`6.76 %`) | **SINGLE SYNONYM** (1 investigative act) | `describe_method` | True register synonyms (`method` in analytical/modeling prose, `procedure` in experimental/field prose) denoting **one identical rhetorical move**: recounting concrete investigative actions carried out to collect, configure, filter, or analyze study evidence. |
| 6 | `report_finding_or_observation` | `0.6450` (`32.13 %`) | **SINGLE SYNONYM** (1 empirical act) | `report_finding` | True lexical synonyms for **one identical empirical move**: reporting measurements, counts, statistical outcomes, or recorded states of the investigated case in THIS study/audit. Also removes MV-67's stray `(or cited empirical work)` parenthetical that contradicted `OWN_WORK_RULE` and drove `88` confusions against background. |
| 7 | `explain_mechanism_or_cause` | `0.6412` (`12.23 %`) | **SINGLE SYNONYM** (1 generative link) | `explain_cause` | Single generative-explanation concept: asserting *why* or *how* factor/process $X$ produces, drives, or governs outcome/behavior $Y$. In single-sentence technical prose, mechanistic explanations are causal chains (`backpressure rises because soot narrows channels`). |
| 8 | `provide_background_or_context` | `0.5089` (`24.09 %`, **fail**) | **SPLIT** (internal text vs external world) | `orient_document`, `provide_background` | **Lowest-agreement role in MV-67** (`A = 31.43 %` vs `B = 16.75 %`, `200` `A_only` vs `23` `B_only`) because MV-67 explicitly jammed internal document navigation/topic framing (`Section 3 outlines...`) together with external domain/regulatory/prior-literature background under a vague `_or_context` catch-all. Splitting internal document roadmaps (`orient_document`) from external world/literature premises (`provide_background`) eliminates the catch-all sponge. |

### 1.2 Semantic audit of all 9 MV-67 v3 marks (`9` marks → `10` atomic marks, `0` `_or_`)

| # | MV-67 v3 Mark | MV-67 `kappa` (share) | D-114 Semantic Verdict | Atomic Target(s) | Semantic & Empirical Rationale |
| --- | --- | --- | --- | --- | --- |
| 1 | `hedged` | `0.7514` (`10.17 %`) | **PRESERVE ATOMIC** | `hedged` | Already a single, unambiguous atomic epistemic mark (explicit lexical uncertainty, tentativeness, or possibility softening truth commitment). |
| 2 | `boosted` | `0.5803` (`2.12 %`, **fail**) | **REPLACE VAGUE** | `epistemic_certainty` | **Mandatory D-114 replacement:** `boosted` fails to name which axis or direction is strengthened (truth conviction vs magnitude vs praise vs obligation), and MV-67's cue list included bare `"must"`, leaking deontic engineering/statutory mandates into epistemic conviction (`A = 2.83 %` vs `B = 1.40 %`). Replaced by `epistemic_certainty` with strict exclusions against deontic `"must"`/`"shall"`, quantitative magnitude adverbs, `evaluative` praise, and `hedged` claims. |
| 3 | `cites_source` | `0.6936` (`13.41 %`) | **PRESERVE ATOMIC** | `cites_source` | Already a single, self-describing atomic mark (explicit citation or named attribution to an external source/standard outside the current document). |
| 4 | `quantified` | `0.8008` (`15.97 %`) | **PRESERVE ATOMIC** | `quantified` | Already a single, unambiguous atomic mark (substantive numeric measurement, count, percentage, ratio, or statistical value; highest MV-67 mark `kappa`). |
| 5 | `evaluative` | `0.6255` (`21.05 %`) | **PRESERVE ATOMIC** *(+ calibrated)* | `evaluative` | Single atomic concept (normative merit, quality, adequacy, or importance judgment), strengthened with explicit Positive-Threshold Calibration excluding neutral physical descriptors (`high-pressure`) and formal `p`-value significance phrases. |
| 6 | `comparative_or_contrastive` | `0.6312` (`7.43 %`) | **SINGLE SYNONYM** | `comparative` | Grammatical doublet for one single relational feature: explicit comparison or contrast juxtaposing at least two named comparators on a shared dimension. |
| 7 | `scope_or_limitation` | `0.3981` (`2.24 %`, **fail**) | **SPLIT** (domain bound vs internal flaw) | `scope_bounded`, `flags_limitation` | **Worst-performing mark in MV-67** (`A = 3.49 %` [42] vs `B = 0.99 %` [12], `3.53x` rate mismatch) because two distinct concepts were jammed together while the calibration cue list named only scope phrases (`only applies to`, `within the range of`): `scope_bounded` marks domain/regime applicability bounds or exclusions, whereas `flags_limitation` marks methodological flaws, missing data, error sources, or model breakdowns. Because marks are independent binary heads, sentences asserting both simply take `yes` on both and roll up cleanly via Kleene logical `OR`. |
| 8 | `causal_or_explanatory` | `0.7222` (`22.14 %`) | **SINGLE SYNONYM** | `causal` | Single semantic relation (explicit cause-effect, mechanism, or reason-consequence link); removing `_or_explanatory` prevents drift toward non-causal definitions or restatements. |
| 9 | `signposting_or_metadiscourse` | `0.7776` (`7.01 %`) | **SINGLE SYNONYM** | `signposting` | MV-67's definition strictly targeted internal document signposting (`Section 3`, `Table 2`, roadmap pointers), whereas `metadiscourse` in applied linguistics is an umbrella term overlapping hedges, certainty markers, and evaluations. Renamed to `signposting` with explicit calibration excluding bare `"we"` in experimental actions. |

---

## 2. Singular synthetic examples & contrastive boundaries (D-113 / D-114)

All examples below (`doc = "synthetic-d114-v1"`) are 100 % invented technical-prose sentences verified at `0` 6-gram hits against both `mv67-r313/sections.jsonl` (`54,430` 6-grams) and the full `800,755`-6-gram repository output corpus, ready for direct inclusion in the D-113 `embed-write-log` report.

### 2.1 Atomic roles (`1`..`12` decision order + `other`)

| Order | Atomic Role | MV-67 v3 Parent | Key Contrastive Boundary | Singular Synthetic Example |
| --- | --- | --- | --- | --- |
| 1 | `recommend` | `propose_or_recommend` | vs `propose`: urges a concrete action/policy (`should`, `we recommend`) rather than offering a hypothesis or candidate concept | *"Substation crews should recalibrate optical current transducers every six months to prevent zero-point offset."* |
| 2 | `propose` | `propose_or_recommend` | vs `recommend`: puts forward a hypothesis, candidate design, or exploratory test direction without a prescriptive mandate | *"We hypothesize that cyclic pore-pressure buildup within the clay seam triggers the delayed slope creep."* |
| 3 | `state_limitation` | `state_limitation_or_caveat` | **Defect-First** vs `state_caveat` & `explain_cause`: asserts an internal flaw, data gap/corruption, bias, or breakdown | *"A primary limitation of this cohort audit is the absence of baseline spirometry prior to occupational exposure."* |
| 4 | `state_caveat` | `state_limitation_or_caveat` | vs `state_limitation` & `describe_method`: bounds valid regime/applicability or excludes out-of-scope items with no flaw/failure | *"This empirical Nusselt correlation holds strictly within laminar duct regimes below a Reynolds number of 2,100."* |
| 5 | `compare` | `compare_or_contrast` | vs `report_finding`: juxtaposes two or more explicitly named comparators side by side | *"Median packet jitter under the token-bucket scheduler was 34% lower than under round-robin queuing."* |
| 6 | `define` | `define_or_classify` | vs `classify` & `explain_cause`: states intensional meaning or formula of a single term, symbol, or metric | *"Specific hydraulic capacity is defined as steady volumetric discharge divided by static drawdown head."* |
| 7 | `classify` | `define_or_classify` | vs `define` & `report_finding`: partitions a domain into discrete named types/tiers or assigns taxonomic class membership | *"Grid voltage disturbances are categorized into three duration tiers: sub-cycle transients, short sags, and sustained outages."* |
| 8 | `describe_method` | `describe_method_or_procedure` | **Own-Work** vs `report_finding` & `provide_background`: investigative setup, sampling, or modeling actions executed | *"Core plugs were vacuum-saturated in synthetic brine for 36 hours prior to acoustic velocity measurement."* |
| 9 | `report_finding` | `report_finding_or_observation` | **Own-Work** vs `provide_background` & `explain_cause`: empirical measurements, counts, or recorded case observations | *"Across all 36 instrumented spans, peak mid-span deflection reached 14.8 mm under full axle load."* |
| 10 | `explain_cause` | `explain_mechanism_or_cause` | **Causal-Link** vs `report_finding` & `state_limitation`: explicit generative link showing how/why $X$ produces or governs $Y$ | *"Exhaust backpressure rises sharply at high load because soot accumulation narrows the catalytic monolith channels."* |
| 11 | `orient_document` | `provide_background_or_context` | vs `provide_background` & `report_finding`: purely internal document roadmap or overarching topic framing | *"Section 3 details the finite-volume mesh topology, followed by sensitivity benchmarks in Section 4."* |
| 12 | `provide_background` | `provide_background_or_context` | vs `orient_document`, `report_finding` & `explain_cause`: strictly external prior literature, regulations, or domain facts outside this study | *"District cogeneration plants supply nearly two-thirds of municipal space heating across Nordic metropolitan areas."* |

### 2.2 Atomic marks (`1`..`10` independent binary heads)

| # | Atomic Mark | MV-67 v3 Parent | Key Contrastive Boundary | Singular Synthetic Example |
| --- | --- | --- | --- | --- |
| 1 | `hedged` | `hedged` | vs `epistemic_certainty` & `scope_bounded`: lexical epistemic uncertainty/tentativeness (`may`, `likely`, `suggests`) | *"Subsurface brine migration may partly account for the conductivity anomaly recorded along Line 4."* |
| 2 | `epistemic_certainty` | `boosted` | vs `evaluative`, `hedged`, and deontic `"must"`: explicit truth-conviction amplification (`conclusively`, `unmistakably`, `beyond doubt`) | *"Cross-laboratory replication conclusively demonstrates that trace chloride initiates intergranular cracking."* |
| 3 | `cites_source` | `cites_source` | vs `signposting`: attributes externally to named authors, standards, or reference brackets | *"Dispersion coefficients were initialized using the shear-flow formulation of Korhonen et al. (2020)."* |
| 4 | `quantified` | `quantified` | vs `cites_source` & `signposting`: substantive measurement, count, percentage, or statistic (ignoring years/labels) | *"Mean permeate flux declined by 16.2% over 96 hours of continuous brackish-water filtration."* |
| 5 | `evaluative` | `evaluative` | vs `epistemic_certainty` & neutral technical descriptors: normative merit, adequacy, or importance judgment | *"Passive thermosiphon cooling offers a robust and maintenance-friendly solution for remote relay shelters."* |
| 6 | `comparative` | `comparative_or_contrastive` | vs `causal` & single-entity trends: explicit juxtaposition of at least two named comparators | *"Silicon-carbide switches incurred 38% lower switching loss than silicon IGBTs at 40 kHz."* |
| 7 | `scope_bounded` | `scope_or_limitation` | vs `flags_limitation` & experimental settings: explicit applicability domain, valid regime, or scope exclusion | *"This empirical drag formula is valid strictly within subsonic Mach regimes below M = 0.6."* |
| 8 | `flags_limitation` | `scope_or_limitation` | vs `scope_bounded` & preprocessing steps: explicit methodological flaw, missing data, error source, or breakdown | *"A key methodological limitation is the lack of blinded radiological adjudication across follow-up scans."* |
| 9 | `causal` | `causal_or_explanatory` | vs correlation & temporal sequence: explicit cause-effect or reason-consequence link | *"Membrane selectivity declined because free chlorine oxidized the polyamide active layer."* |
| 10 | `signposting` | `signposting_or_metadiscourse` | vs `cites_source` & `"we measured"`: explicit internal pointer to sections, tables, figures, or roadmap | *"Section 4 derives the coupled thermo-mechanical boundary conditions used in the solver."* |

---

## 3. Controlled population, deterministic rollup & paired cluster bootstrap

- **Exact identical population as MV-67 v3:** Reuses `mv67-r313/sections.jsonl` verified by exact SHA-256 (`4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2`): **`14` documents**, **`5` corpus areas**, **`62` sections**, **`75` stretches**, **`1,212` main sentences** (`0` top-up, **`0` overlap with MV-33's `7` documents** and `0` overlap with all 9 prior slices MV-33, MV-40 test half, MV-42, MV-43, MV-51, MV-37, MV-61, MV-63, and MV-64).
- **Exact identical local-3090 readers & decoding (`$0.00` cloud spend):**
  - Reader `A`: `c0.qwen3.8-27b-hq` (`card: c0`, `provider: local`, `temperature = 0`, `presence_penalty = 0`, `max_tokens = 4096`, `roles_a_request = 10`, `marks_a_request = 10`).
  - Reader `B`: `c2.gemma-26b` (`card: c2`, `provider: local`, `temperature = 0`, `presence_penalty = 0`, `max_tokens = 4096`, `roles_a_request = 10`, `marks_a_request = 10`).
  - Planned requests per reader: `1,628` `label` (`148` chunks × `11` tasks) + `165` `relabel` (`15` chunks × `11` tasks, `share = 0.10`, `seed = 67002`) = **`1,793` total requests per reader** (`3,586` combined; `0` sent in Step 1).
- **Deterministic many-to-one parent rollup (`rollup_map.json`):**
  - **Roles:** Surjective partition mapping `{recommend, propose} -> propose_or_recommend`, `{state_limitation, state_caveat} -> state_limitation_or_caveat`, `compare -> compare_or_contrast`, `{define, classify} -> define_or_classify`, `describe_method -> describe_method_or_procedure`, `report_finding -> report_finding_or_observation`, `explain_cause -> explain_mechanism_or_cause`, `{orient_document, provide_background} -> provide_background_or_context`, `other -> other`, and `None -> None`.
  - **Marks:** Surjective mapping with `epistemic_certainty -> boosted`, `{scope_bounded, flags_limitation} -> scope_or_limitation`, `comparative -> comparative_or_contrastive`, `causal -> causal_or_explanatory`, `signposting -> signposting_or_metadiscourse`, and 1-to-1 identity on `hedged`, `cites_source`, `quantified`, `evaluative`. Multi-child marks combine per reader via **Kleene three-valued logical `OR` preserving F1 `None`**: `yes` if any child is `yes`; `no` if all children are `no`; `None` if no child is `yes` and any child is `None`; otherwise `unsure`.
- **Three Step 2 metrics & paired bootstrap (`2,000` whole-document draws, `seed = 67001`, `95 %` CI):**
  1. **Atomic reliability:** overall 12-role + `other` multi-class Cohen's `kappa`, per-atomic-role `kappa` (`12` roles), and per-atomic-mark `kappa` (`10` marks).
  2. **Coverage (`outside` rate):** `other` share per reader and mean `outside` share vs. MV-67 v3 (`3.81 %`), with paired whole-document 95 % CI on `outside_MV71 - outside_MV67`.
  3. **Rolled-up parent reliability:** rolled-up overall 8-role + `other` multi-class `kappa`, per-parent-role `kappa` (`8` roles), and per-parent-mark `kappa` (`9` marks), with **paired 14-document cluster bootstrap 95 % CIs** on $\Delta\kappa = \kappa_{\text{MV-71, rolled-up}} - \kappa_{\text{MV-67, v3}}$ evaluated on the exact same `1,212` aligned `(doc, section, sentence)` rows and identical document weight vectors $w^{(b)}$ (`b = 1..2000`, `seed = 67001`), plus model-family-aligned (`qwen3.8-27b-hq`, `gemma-26b`) within-reader consistency.

---

## 4. Pre-registered falsifiable verdict criteria (D-034)

Evaluated mechanically by `experiments.d114_atomic_scheme.evaluate_verdict` before any Step 2 call against the audited MV-67 v3 baseline (`overall_role_kappa = 0.6126`, `outside_mean_share = 0.0381`, `6/8` roles `>= 0.60`, `7/9` marks `>= 0.60`, mean mark `kappa = 0.6645`):

0. **Run-integrity preconditions (otherwise `invalid_run`):** `n_both_roles / 1,212 >= 0.95` (`>= 1,152` answered by both readers, Gate 4 `soft.most_without <= 0.05`) AND both readers pass `relabel` self-agreement (`micro_share >= 0.85`).
1. **`supports atomic hypothesis`** — requires **all four** conditions `V1`–`V4`:
   - **`V1` (Coverage preserved or improved):** MV-71 `outside` mean share `<= 0.0581` (at most `+2.00` pp above MV-67's `3.81 %`) and both readers `<= 0.25`.
   - **`V2` (Rolled-up parent role reliability improves):** Rolled-up overall parent role `kappa >= 0.6326` (`+0.0200` over MV-67's `0.6126`), **OR** (rolled-up overall parent role `kappa >= 0.6126` **AND** rolled-up parent roles passing `kappa >= 0.60` rises from `6/8` to `>= 7/8`).
   - **`V3` (Atomic role resolution stays reliable):** Overall 12-role atomic multi-class `kappa >= 0.6000` **AND** `>= 9 / 12` (`>= 75 %`) atomic roles achieve `kappa >= 0.60`.
   - **`V4` (Marks improve via vague/compound fixes):** Rolled-up parent marks passing `kappa >= 0.60` rises from `7/9` to `>= 8/9`, **OR** (rolled-up mean mark `kappa` rises by `>= +0.0200` with `>= 7/9` parent marks `>= 0.60` and `>= 8/10` atomic marks `>= 0.60`).
2. **`does not support atomic hypothesis`** — triggered if **any** failure condition `F1`–`F4` holds:
   - **`F1` (Rolled-up role degradation):** Rolled-up overall parent role `kappa < 0.6026` (`delta < -0.0100` vs MV-67) **AND** rolled-up parent roles passing `>= 0.60` is `<= 6/8`.
   - **`F2` (Atomic granularity collapse):** Overall 12-role atomic multi-class `kappa < 0.5500` **OR** fewer than `4 / 8` split child roles (`recommend`, `propose`, `state_limitation`, `state_caveat`, `define`, `classify`, `orient_document`, `provide_background`) achieve `kappa >= 0.5500`.
   - **`F3` (Coverage breakdown):** MV-71 `outside` mean share exceeds `0.0881` (`> +5.00` pp above MV-67's `3.81 %`).
   - **`F4` (No advance on any front):** Neither rolled-up overall role `kappa` (`delta <= 0`), nor parent roles passing `0.60` (`<= 6/8`), nor parent marks passing `0.60` (`<= 7/9`), nor atomic overall role `kappa` (`<= 0.6126`) improves over MV-67 v3.
3. **`mixed / trade-off`** — all remaining valid outcomes where neither `supports atomic hypothesis` nor `does not support atomic hypothesis` triggers.

---

## 5. Step 1 freeze execution, SHA-256 manifest & Step 2 commands

- **TDD provenance:** Red tests committed at `f1b6f91a9d7be210b2d50abbc25747968edb9c0b` (`gq` lease `85e0e1b3d5`, `cpu:2`, threads `2`, intended `ImportError`); green implementation + `8/8` offline unit tests passed at `5b4c77e8c68d4fd8d65f31bd03289860310e687b` (`gq` lease `5488bb7ee8`, `cpu:2`, threads `2`, `0` skips, `OK`).
- **Freeze execution:** `gq` lease **`47f136ec2f`** (`cpu:4`, `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, exit `0`, `0` model requests, `0` fits, `$0.00` USD; zero `run/` directory, zero `labels-*.jsonl`, zero `requests-*.jsonl`).

### 5.1 SHA-256 manifest

| Artifact | Scope | SHA-256 |
| --- | --- | --- |
| `output/moves/mv71-r313/scheme.json` | Private freeze | `4eb977a0b66464533a98186caafdc122474f34f9f8ef5ebec58562f9ee7e9d0a` |
| `output/moves/mv71-r313/rollup_map.json` | Private freeze | `e4c97fd3f305b510350624daa6cb2688f8a6b0eff785b8a485f464a490f90372` |
| `output/moves/mv71-r313/sections.jsonl` | Private freeze (exact MV-67 match) | `4123c97cc9c167ff5301155ec5bf79a823b44fc73178e83ca236b7b8846138b2` |
| `output/moves/mv71-r313/freeze.json` | Private freeze | `9cc0825e96b32946a652a0b3d101e92db026885ea7fb207131b5d26b335b52ab` |
| `experiments/preregistration/d114_atomic_scheme.json` | Tracked preregistration | `212b65eb00c9d09735de616432eb6be3f8f20f1c31f2239f3dc28ba1a353b409` |
| `experiments/d114_atomic_scheme.py` | Tracked code | `fbcf37765be6ab132f71d6185570502ac1b46b0ede847edf5d69a05e72f570cb` |
| `experiments/d112_v3_scheme.py` | Pinned upstream code | `e6c4453f85734c30d4fe565d7faaeb774a790ca68511bb2e66315c5910119019` |
| `experiments/closed_labelling.py` | Pinned upstream code | `3bd0ead13a3733f9bc5eae93677cd843a5e4a3ff776d1bb63dbeec07b87698ca` |
| `experiments/card_rule.py` | Pinned upstream code | `737bc7e3bfdbef22e860d725431f0936964752eaf4a762612420ebdbec9410df` |
| `output/moves/mv67-r313/scheme.json` | Pinned MV-67 upstream | `516c97ed6f1c31aa4cdb023a7e0efaa25899ca29aa6649d23848532d3cbfe55b` |
| `output/moves/mv67-r313/freeze.json` | Pinned MV-67 upstream | `7544f63a4fafd0ee9e8636fc44dd48c80288fc083c31b56d098af6e1da3faa9a` |
| `output/moves/mv67-r313/run/report.json` | Pinned MV-67 upstream | `916646d7c8d0ec4606b1fae9c6fb464ecf5a246b0b3557ba9bec8c8329081000` |
| `output/moves/mv67-r313/run/table.jsonl` | Pinned MV-67 upstream | `dea9631c5559f90007ca6459fe2bd221c0a0c732cb944ddd081586ea47ce1023` |
| `output/moves/mv33-r313/freeze.json` | Pinned MV-33 exclusion | `a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b` |

### 5.2 Planned Step 2 CLI commands (after independent D-034 review & merge; `$0.00` USD)

```sh
# Parallel local 3090 readers on c0 (qwen3.8-27b-hq) and c2 (gemma-26b):
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 90m -n "embed-write MV-71 label A" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme label A \
  --out /work/embed-write/output/moves/mv71-r313 --prereg experiments/preregistration/d114_atomic_scheme.json

/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 60m -n "embed-write MV-71 label B" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme label B \
  --out /work/embed-write/output/moves/mv71-r313 --prereg experiments/preregistration/d114_atomic_scheme.json

# D-089 conditional model unloads on c0 and c2 after each reader finishes:
/work/gpuqueue/bin/gq run -c llm=c0.qwen3.8-27b-hq -e 1m -n "embed-write MV-71 unload c0" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c0.qwen3.8-27b-hq

/work/gpuqueue/bin/gq run -c llm=c2.gemma-26b -e 1m -n "embed-write MV-71 unload c2" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ c2.gemma-26b

# Atomic report + deterministic rolled-up paired bootstrap comparison vs MV-67 v3:
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-71 read" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme read \
  --out /work/embed-write/output/moves/mv71-r313 --prereg experiments/preregistration/d114_atomic_scheme.json

/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-71 compare" -- \
  env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /work/embed-write/.venv/bin/python -m experiments.d114_atomic_scheme compare \
  --out /work/embed-write/output/moves/mv71-r313 --mv67-dir /work/embed-write/output/moves/mv67-r313 \
  --prereg experiments/preregistration/d114_atomic_scheme.json
```
