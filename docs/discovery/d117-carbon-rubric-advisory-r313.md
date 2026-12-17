# D-117 Surgical Rubric & Blinded DeepSeek Adjudication Advisory (R313)

- **Keystone justification:** Taxonomy, boundary-definition, and blinded 3rd-judge prompt-specification bottleneck under [decisions.md](docs/decisions.md) (`D-117`) before committing cloud DeepSeek API budget (`$50.00` USD cap; `$48.00` USD ceiling after `$2.00` D-094 safety buffer) and 15-checkpoint `ModernBERT-large` distillation retraining.
- **Authority & basis:** **Advisory-only LLM-built specification (`D-117`, `D-110`, `D-100`, `D-034`, Invariant `I9`).** Carries zero expert/operator judgment, modifies zero repository files, and decides nothing for `MV-33`, `MV-43`, `MV-44`, or `MV-46`. All empirical counts are cited from tracked public records ([d112_v3_scheme.py](experiments/d112_v3_scheme.py), [d114_atomic_scheme.py](experiments/d114_atomic_scheme.py), [d112-v3-expanded-scheme-results-r313.md](docs/discovery/d112-v3-expanded-scheme-results-r313.md), [d114-atomic-scheme-results-r313.md](docs/discovery/d114-atomic-scheme-results-r313.md), [d116-public-ood-eval-results-r313.md](docs/discovery/d116-public-ood-eval-results-r313.md)).
- **Privacy (Invariant `I9`):** Zero private corpus text, document IDs, section IDs, or headings appear in this document. Every illustrative positive and near-miss example is 100% synthetic.
- **Stability lock (untouched inventory):**
  - **7 passing marks preserved verbatim** (`hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse` — `0.76–0.93` CV κ in `MV-84`; `0.78–0.90` OOD κ in `OOD-01`). Note: `MV-71` proved that tightening `evaluative` degraded κ significantly by `-0.0716` (`0.6255 -> 0.5539`), so `evaluative` and the other 6 passing marks in [d112_v3_scheme.py](experiments/d112_v3_scheme.py) MUST NOT be edited.
  - **8-role inventory names and Roles 1–4 preserved intact** (`propose_or_recommend`, `state_limitation_or_caveat`, `compare_or_contrast`, `define_or_classify`, `describe_method_or_procedure`, `report_finding_or_observation`, `explain_mechanism_or_cause`, `provide_background_or_context`, plus `other`). `MV-71` proved that splitting `state_limitation_or_caveat` collapsed `state_caveat` (`κ = -0.0032`, parent delta `-0.2064`) and splitting `define_or_classify` / `propose_or_recommend` degraded parent κ (`-0.0218` / `-0.1077`).

---

## 1. Surgical Diagnosis & Boundary Specifications (3 Targets Only)

### 1(a) `scope_or_limitation` — Root-Cause Diagnosis, Decisive Recommendation, and Falsifiable `OOD-02` Test

#### Root-Cause Diagnosis (Why Gemma Fires 2–5× More Than Qwen)
Cross-referencing [d112_v3_scheme.py](experiments/d112_v3_scheme.py) against [d112-v3-expanded-scheme-results-r313.md](docs/discovery/d112-v3-expanded-scheme-results-r313.md), [d114-atomic-scheme-results-r313.md](docs/discovery/d114-atomic-scheme-results-r313.md), and [d116-public-ood-eval-results-r313.md](docs/discovery/d116-public-ood-eval-results-r313.md) exposes an **exact role-vs-mark inversion** between `gemma-26b` and `qwen3.8-27b-hq`:

1. **Cue-List Literalism vs. Label-Name Generalization (`d112_v3` defect):**
   - On the **role** `state_limitation_or_caveat`, Qwen actually fires **more often** than Gemma in both `MV-67` (`7.79%` vs `4.64%`, `κ = 0.6178`) and `OOD-01` (`337` vs `207` sentences, `10.14%` vs `6.23%`).
   - Yet on the **mark** `scope_or_limitation` over the exact same sentences, Qwen collapses to `0.99%` (`12` sents in `MV-67`) and `2.95%` (`98` sents in `OOD-01`), whereas Gemma fires `3.5×–5.4×` higher on disagreements (`31 vs 1` in `MV-67`; `140 vs 26` in `OOD-01`, `κ = 0.4420`).
   - **Why:** In [d112_v3_scheme.py](experiments/d112_v3_scheme.py), the mark is named `scope_or_limitation`, **but every single phrase in its `definition`, `test`, `threshold_calibration`, and `examples` is a lexical scope-bounding trigger** (`"only applies to"`, `"limited to"`, `"does not cover"`, `"caveat"`, `"cannot be generalized"`, `"excluding"`, `"within the range of"`), completely omitting methodological flaws, missing data, confounders, measurement errors, and breakdowns. Qwen obeys the `STRICT POSITIVE THRESHOLD` cue list literally (marking `no` on ~85% of true defect limitations lacking those 7 phrases), while Gemma generalizes from the word `limitation` in the mark's name **and** over-triggers on ordinary mathematical/technical domain qualifiers (`"only"`, `"within"`, `"restricted to"`, `"for finite N"`, `"under laminar flow"`).
2. **Irreducible Sentence-Level Ambiguity of Pure Scope Bounds (`MV-71` proof):**
   - When [d114_atomic_scheme.py](experiments/d114_atomic_scheme.py) separated `scope_bounded` from `flags_limitation`, Qwen's `flags_limitation` rate jumped `7.5×` (`0.99% -> 7.43%`, matching Qwen's `7.79%` role rate), **but both atomic marks still failed `κ >= 0.60`**:
     - `scope_bounded`: `κ = 0.4434` (`both_yes = 19`, `Qwen_only = 2`, `Gemma_only = 43` — **21.5:1 disagreement asymmetry**). Combined with `state_caveat` collapsing to `κ = -0.0032` (`0 both_yes`, `49 vs 2`), this proves that distinguishing *"neutral theorem/model domain assumption or experimental condition"* from *"cautionary claim-scope bound"* in a single sentence without cross-paragraph argument context is fundamentally unstable across model families.
     - `flags_limitation`: `κ = 0.5756` (`both_yes = 77`, `Qwen_only = 13`, `Gemma_only = 83`), failing `0.60` because Gemma flags *external prior-work critiques* (*"existing solvers suffer from drift"*), *mitigated/solved problems* (*"clipping prevents divergence"*), and *domain error/loss/noise variables* (*"minimizing L2 approximation error"*).
3. **Private-Label Incompatibility Under Invariant `I9`:**
   - The `6,037` private discovery sentences powering `MV-84` cannot be sent to DeepSeek (`I9`), and their existing Mark-7 labels (`191 both_yes`, `104 A_only`, `220 B_only`) were collected under v3's scope-only cue list (where Qwen marked `no` on ~87% of pure defect limitations). Replacing Mark 7 with `flags_limitation` would either poison training with incompatible v3 private labels or discard all `6,037` private Mark-7 labels.

#### Decisive Recommendation
**Choose Option (i): DROP `scope_or_limitation` from the Stage 1 fast-layer marks** (yielding an **8-role + 8-mark** fast-layer Stage 1 architecture: the 7 passing marks + `epistemic_certainty`), while **keeping `state_limitation_or_caveat` intact in the 8-role fast-layer head** (`κ = 0.6178`) and routing cross-sentence claim-scope / over-generalization checks to the slow layer.

- Directly enforces `D-093 C(3)` ([decisions.md](docs/decisions.md)): after failing `κ >= 0.60` across five runs and two definition revisions (`MV-63` `0.5618`, `MV-64` `0.5207`, `MV-67` `0.3981`, `MV-71` `0.4434`/`0.5756`/rolled-up `0.5433`, `OOD-01` teacher `0.4420` / student `0.4216`, `PR-AUC = 0.5366`), the mark is dropped cleanly (`D-093 A`: *"Each head is scored against its own bar and can be added, retrained or dropped without redoing the rest"*).
- Eliminates noisy fast-layer suppression under `G-04` / `LY-07` while preserving primary sentence-level limitation/caveat detection via the passing `state_limitation_or_caveat` role head.

#### Falsifiable `OOD-02` DeepSeek 3rd-Judge Tie-Breaker Test (`300` `OOD-01` Public Sentences)
To validate Option (i) falsifiably (rather than by fiat), `OOD-02` Track 1 adjudicates a `300`-sentence `OOD-01` slice — **all `166` `scope_or_limitation` disagreements (`140` Gemma-only + `26` Qwen-only) + all `72` `both_yes` + `62` stratified `both_no` controls (`42` where either local teacher assigned role `state_limitation_or_caveat` + `20` random `both_no`)** — using **two independent orthogonal boolean sub-tags** (`flags_limitation` and `scope_bounded`, with deterministic rollup `scope_or_limitation_or = flags_limitation or scope_bounded`):

1. **Option (iii) (`keep_scope_or_limitation`) overrides Option (i) ONLY IF all three hold:**
   - `max(κ(DS_or, Gemma), κ(DS_or, Qwen)) >= 0.65` on the reconstructed `OOD-01` population (inverse-probability weighted across the 4 sampling strata over `n = 3,321` decisive sentences);
   - Among Gemma's `140` `Gemma_only` positives, DeepSeek confirms `>= 55%` as true `DS_or = yes` (falsifying the over-trigger diagnosis);
   - Non-redundant cross-role coverage `P(adjudicated_role != "state_limitation_or_caveat" | DS_or = "yes") >= 0.35`.
2. **Option (ii) (`replace_with_atomic_flags_limitation`, dropping `scope_bounded`) overrides Option (i) ONLY IF Option (iii) fails AND all three hold:**
   - `DS_scope_bounded` confirms high false-positive noise (`P(DS_or = "no" | Gemma_only) >= 0.45`);
   - Tightened `DS_flags_limitation` (excluding external prior-work critiques, solved problems, and neutral error/noise terms; see Track 1 Mark Prompt below) achieves `>= 0.85` intra-DeepSeek relabel κ AND `P(DS_flags_limitation = "yes" | role_A_or_B == "state_limitation_or_caveat" and mark_both_no) >= 0.40` (confirming Qwen's v3 scope-cue suppression);
   - Non-redundant cross-role signal `P(adjudicated_role != "state_limitation_or_caveat" | DS_flags_limitation = "yes") >= 0.35` (justifying a public-only head pass).
3. **Option (i) (`drop_mark_keep_role_and_slow_layer` — PRIMARY EXPECTED VERDICT) is confirmed IF neither (1) nor (2) holds.** Track 2 immediately allocates `$0.00` to Mark 7 and concentrates 100% of mark top-up capacity on `epistemic_certainty`.

---

### 1(b) `boosted` -> `epistemic_certainty` — Locked Definition, Hard Exclusions, and 5+5 Synthetic Tests

#### Root-Cause Summary
In `OOD-01`, `MV-84` achieved **`ROC-AUC = 0.9925`** on `boosted` (ranking true epistemic boosters in the top 1%) while thresholded `κ_050` fell to **`0.2181`** (`PR-AUC = 0.3502`) and teacher κ fell to **`0.4618`** (`22 both_yes`, `45 Gemma_only`, `5 Qwen_only`). Two defects drove this:
1. **Training positive starvation (`53` agreed positives in `5,940` `MV-84` sentences = `0.89%`, ~42 per training fold) + noisy disagreement boundaries (`90` disagreed sentences).**
2. **Four lexical leaks in [d112_v3_scheme.py](experiments/d112_v3_scheme.py) on STEM + essay OOD text:** (i) bare `"must"` in v3's cue list and positive example 3 leaked deontic obligation (fixing `"must"` in `MV-71` `epistemic_certainty` lifted teacher κ from `0.5803 -> 0.6928` and eliminated the 2× rate gap to `0.83% vs 1.08%`); (ii) manner/visual `"clearly"` (*"Figure 2 clearly shows..."*, *"define clearly"*); (iii) routine `arXiv` mathematical deduction terms (*"We prove Theorem 1"*, *"strictly convex"*, *"positive definite"*); and (iv) `Project Gutenberg` concessive essay pivots (*"It is certainly true that X, yet Y"*, *"Of course, X; however, Y"*).

#### Locked `epistemic_certainty` Rubric Specification (Backward-Compatible Head Index 2, `legacy_alias: "boosted"`)

- **Identifier:** `epistemic_certainty` (`legacy_alias: "boosted"` preserved in model bundle metadata so `MV-84`/`MV-90`/`MV-91`/`analysis.signals` head indices stay 1:1 compatible).
- **Operational Definition:**
  > Contains an explicit lexical amplifier of **authorial truth-conviction or conclusive evidential certainty** (`"conclusively"`, `"undoubtedly"`, `"unmistakably"`, `"indisputably"`, `"irrefutably"`, `"beyond doubt"`, `"without doubt"`, `"definitively"`, `"strongly confirms"`, or epistemic-evidential `"clearly demonstrates / establishes / confirms / proves"`) that raises commitment to a proposition's truth strictly above a plain unhedged declarative assertion.
- **One-Line Binary Test:**
  > Does the sentence use an explicit lexical epistemic-certainty booster to amplify the **author's own truth-commitment** to an asserted claim — excluding deontic `"must"/"shall"`, evaluative merit/importance adjectives, quantitative magnitude words, visual/manner `"clearly"`, routine mathematical theorem-proof statements, and concessive pivots?
- **Six Hard Exclusion Rules (ALL six force `epistemic_certainty = "no"`):**
  1. **Deontic, Statutory, or Mathematical Constraint Modals (`no`):** Bare `"must"`, `"shall"`, `"have to"`, `"is required to"`, `"need to"` expressing operational rules, norms, or formal mathematical constraints (*"The estimator must satisfy moment condition (3)"*).
  2. **Evaluative Merit, Adequacy, or Importance (`no` -> `evaluative`):** Value/importance predicates such as `"highly effective"`, `"crucial"`, `"critical"`, `"essential"`, `"vital"`, `"compelling"`, `"superior"`, `"robust"`, `"remarkable"`, `"striking"`. (Co-occurrence requires *both* an explicit truth-certainty amplifier AND a value judgment.)
  3. **Quantitative Magnitude & Formal Statistical Significance (`no`):** Degree/size intensifiers (`"sharply"`, `"dramatically"`, `"substantially"`, `"markedly"`, `"overwhelming majority"`, `"major"`) and formal hypothesis-test terms (`"statistically significant"`, `"p < 0.001"`, `"strictly positive"`, `"positive definite"`, `"strictly monotone"`).
  4. **Plain Unhedged Declaratives & Routine Mathematical Deduction (`no`):** Bare factual assertions (*"Latency dropped by 34%"*) and standard formal proof/derivation verbs without an emphatic booster (*"Theorem 2 proves that the map is contractive"*, *"Lemma 1 establishes existence"* -> `no`; `"conclusively proves"` -> `yes`).
  5. **Expositional / Perceptual Manner `"clearly"` or `"clear"` (`no`):** `"clearly"` modifying visual legibility, writing clarity, or definition (*"The boundary is clearly visible in Figure 4"*, *"To state the axiom clearly..."*). Mark `yes` for `"clearly"` ONLY when it functions as a sentential epistemic disjunct (*"Clearly, linear scaling fails here"*) or modifies an evidential demonstration verb (*"clearly demonstrates / confirms / establishes that..."*).
  6. **Concessive Discourse Pivots, Negated Certainty & Third-Party Attribution (`no`):** Formulaic concessions preceding a contrast (*"Certainly / Of course / To be sure / No doubt X, but / yet / however Y"*), negated boosters (*"does not conclusively show"*, *"far from clear"*), or certainty attributed solely to an external party the author is describing rather than endorsing (*"Proponents dogmatically insist that..."*).

#### Synthetic Calibration Test Suite for `epistemic_certainty` (5 Positives + 5 Hard Near-Miss Negatives)

**5 Synthetic Positive Test Cases (`epistemic_certainty = "yes"`):**
1. `"Independent multi-site replication conclusively demonstrates that trace sulfur poisoning causes the early catalyst deactivation."`
   - *Why `yes`:* Explicit evidential truth-certainty booster (`"conclusively demonstrates"`) on the author's causal claim (`evaluative = no`).
2. `"These mass-balance residuals unmistakably confirm that subsurface leakage occurs along the northern fault boundary."`
   - *Why `yes`:* Explicit epistemic-evidential booster (`"unmistakably confirm"`) amplifying truth commitment above a plain report.
3. `"Beyond doubt, the archival tax rolls establish that smallholder tenure declined before the tariff reform took effect."`
   - *Why `yes`:* Non-STEM treatise/historical prose using `"Beyond doubt"` to amplify authorial truth certainty on the main claim (no concessive `"but"` pivot).
4. `"The zero-noise extrapolation trials clearly establish that phase decoherence—not gate calibration drift—governs the error floor."`
   - *Why `yes`:* `"clearly"` directly amplifies an evidential demonstration verb (`"clearly establish that..."`), not visual plot legibility.
5. `"Taken together, the three ablation suites irrefutably rule out the linear-mixing hypothesis while providing a robust diagnostic baseline."`
   - *Why `yes`:* Legitimate co-occurrence (`epistemic_certainty = yes` via `"irrefutably"` + `evaluative = yes` via `"robust"`).

**5 Synthetic Hard Near-Miss Negative Test Cases (`epistemic_certainty = "no"`):**
1. `"To preserve asymptotic consistency, the regularization weight must decay strictly faster than the inverse square root of sample size."`
   - *Why `no` (Exclusions 1 & 3):* Mathematical constraint `"must"` + technical qualifier `"strictly faster"` in STEM prose; zero epistemic booster.
2. `"Adaptive block-sparse attention provides a highly effective and compelling architecture for long-horizon sequence modeling."`
   - *Why `no` (Exclusion 2):* Pure merit/desirability praise (`"highly effective"`, `"compelling"` -> `evaluative = yes`, `epistemic_certainty = no`).
3. `"Theorem 4 proves that the projected subgradient iterates converge to a unique saddle point on any compact convex domain."`
   - *Why `no` (Exclusions 3 & 4):* Routine `arXiv` deductive theorem statement (`"Theorem 4 proves..."`) with plain mathematical qualifiers; no emphatic epistemic booster.
4. `"The lamellar twin boundaries are clearly resolved in the dark-field micrograph of Figure 3, where dislocation density drops sharply."`
   - *Why `no` (Exclusions 3 & 5):* Perceptual visual legibility (`"clearly resolved in ... Figure 3"`) + quantitative magnitude adverb (`"sharply"`).
5. `"It is certainly true that mercantile guilds stabilized urban grain reserves in mild winters, yet their monopoly tariffs worsened famine mortality during multi-year droughts."`
   - *Why `no` (Exclusion 6):* Classic essay/treatise concessive setup (`"It is certainly true that ..., yet ..."`) conceding a subordinate premise before pivoting to an unboosted declarative main claim.

---

### 1(c) Top 3 Role Confusion Pairs — Root-Cause Diagnosis & Surgical Tie-Breaker Rules (Zero Role Renaming)

#### Root-Cause Diagnosis of Gemma's `provide_background_or_context` (`814 vs 397`) and `explain_mechanism_or_cause` (`513 vs 406`) Over-Assignment on `OOD-01`
Inspecting [d112_v3_scheme.py](experiments/d112_v3_scheme.py) and [d112_v3_scheme.py](experiments/d112_v3_scheme.py) reveals four specific prompt defects that turn `provide_background_or_context` and `explain_mechanism_or_cause` into sponges for Gemma on `arXiv` STEM and `Gutenberg` prose:

1. **Pair 2 (`describe_method_or_procedure <-> provide_background_or_context`: `126` Gemma=bg/Qwen=method vs `5` Gemma=method/Qwen=bg on `OOD-01` — 25:1 one-way collapse!):**
   - All three positive examples for `describe_method_or_procedure` in [d112_v3_scheme.py](experiments/d112_v3_scheme.py) use **past-tense physical/agentive verbs** (`"was oven-dried"`, `"We trained"`, `"Inspectors audited"`). In `arXiv` papers (`75%` of `OOD-01`), authors present **their own model architecture, objective function, estimator specification, algorithmic update step, or adopted cited procedure in timeless present tense** (*"The encoder projects tokens into..."*, *"Following Smith (2020), features are standardized..."*). Seeing present tense or a citation without past-tense `"We <verb>-ed"`, Gemma dumps `126` own-method sentences into `provide_background_or_context`.
   - Meanwhile, line 408's parenthetical `"(or a cited study's protocol)"` contradicts line 423's `OWN-WORK RULE`, leaving external literature-review method summaries ambiguous.
2. **Pair 1 (`provide_background_or_context <-> report_finding_or_observation`: `92` Gemma=bg/Qwen=find vs `17` Gemma=find/Qwen=bg on `OOD-01`; `350` disagreements in `MV-84`):**
   - **Direct self-contradiction in v3:** Line 474 defines `report_finding_or_observation` as including `"(or cited empirical work)"`, directly contradicting Line 490 (`"Reserve provide_background_or_context strictly for external prior literature"`).
   - **Signposted-finding sponge:** Because v3 puts `"document signposting"` inside `provide_background_or_context` without MV-71's substantive-override rule ([d114_atomic_scheme.py](experiments/d114_atomic_scheme.py)), Gemma routes finding sentences starting with `"Table 2 shows that..."` or `"In Figure 4, error drops..."` into `provide_background_or_context`.
   - **Non-lab prose & formal-result blindness:** Line 479 asks what was `"measured, observed, inspected, recorded, or estimated empirically"`. In `arXiv` theory papers (*"Theorem 2 yields an $O(\sqrt{T})$ regret bound"*) and `Gutenberg` essays/audits (*"Parish ledgers from the 1842 census show 310 landless cottagers"*), Gemma sees no lab sensor verb and defaults to `provide_background_or_context`.
3. **Pair 3 (`explain_mechanism_or_cause <-> report_finding_or_observation`: `74` Gemma=explain/Qwen=find vs `22` Gemma=find/Qwen=explain on `OOD-01`; `162` disagreements in `MV-84`):**
   - Gemma treats **transitive treatment-outcome verbs** (*"Increasing batch size reduced runtime by 38%"*, *"Adding dropout lowered perplexity to 14.2"*) and **inferential verbs** (*"This spectrum indicates that the film is crystalline"*, patterned on Example 2 at line 606 `"This pattern indicates that..."`) as `explain_mechanism_or_cause`, even when the sentence merely reports an **empirical dose-response / ablation outcome (*what* changed)** with zero mediating mechanism explaining ***how/why*** X produced Y.

#### Surgical Decision Rules (Drop-In Addenda for Roles 5, 6, 7, 8 — Zero Changes to Roles 1–4)

1. **Pair 1 Tie-Breaker (`report_finding_or_observation` vs `provide_background_or_context` — The Present-Work Evidence & Signpost-Override Rule):**
   - **Delete `"(or cited empirical work)"` from `report_finding_or_observation`:** Empirical findings from *external* prior studies cited as literature background (*"Lee et al. (2021) reported a 14% drop"*) belong strictly to `provide_background_or_context` (unless explicitly juxtaposed against the present work's result -> `compare_or_contrast`).
   - **Present-work empirical, analytical, and archival results -> `report_finding_or_observation`:** Any empirical measurement, ablation result, statistical estimate, formal/theoretical result derived in this work (*"Proposition 3 establishes an $O(1/k)$ convergence rate"*), or direct observational/archival fact established about this work's focal subject belongs to `report_finding_or_observation`, even in third-person prose without `"we/our"`.
   - **Signpost-Override Rule:** A figure/table/section pointer (*"As shown in Table 3, latency fell 18%"*, *"Figure 2 reveals a bimodal peak"*) is **`report_finding_or_observation`** (with `signposting_or_metadiscourse = yes`) whenever it states an actual result/pattern; use `provide_background_or_context` ONLY for **content-free navigation** announcing *what topic* a section/table covers without stating the result (*"Table 3 summarizes latency across workloads"*).
2. **Pair 2 Tie-Breaker (`describe_method_or_procedure` vs `provide_background_or_context` — The Present-Work Formulation & Adopted-Protocol Rule):**
   - **Delete `"(or a cited study's protocol)"` for external-only studies:** Summarizing how an *external* author ran *their* past study solely as related-work review (*"Kim (2019) surveyed 80 farms via mail questionnaires"*, not executed here) -> `provide_background_or_context`.
   - **Timeless present-tense model/algorithm/analytical formulation & adopted cited tools -> `describe_method_or_procedure`:** Any sentence specifying the architecture, loss/objective equation, estimator, proof strategy, simulation setup, corpus preprocessing, or cited protocol **used/adopted in the present work** (*"At each step, the solver projects gradients onto the simplex"*, *"Following Kim (2019), raw counts are log-transformed before fitting"*) belongs to `describe_method_or_procedure`, regardless of present vs. past tense.
3. **Pair 3 Tie-Breaker (`explain_mechanism_or_cause` vs `report_finding_or_observation` — The Mediating-Mechanism vs. Input-Output Observation Rule):**
   - **Direct treatment-outcome / ablation / covariate shift -> `report_finding_or_observation`:** Reporting *what* happened to an observed metric when an input, hyperparameter, condition, or covariate changed (*"Doubling buffer size reduced packet drops by 41%"*, *"Higher salinity was associated with lower germination"*, *"These peaks indicate that the alloy retained an austenitic phase"*) is `report_finding_or_observation` — transitive change verbs (`increased`, `reduced`, `improved`, `yielded`) or inferential verbs (`indicates that <state>`) alone do NOT make a sentence causal explanation.
   - **Explicit mediating mechanism or `why/how` reason -> `explain_mechanism_or_cause`:** Reserve `explain_mechanism_or_cause` strictly for sentences that explain **WHY an outcome occurs or THROUGH WHAT mediating physical, algorithmic, institutional, or structural process X generates Y** (e.g., *"Doubling buffer size reduced packet drops **because** burst arrivals are absorbed before tail eviction triggers"*, or general mechanistic laws explaining how internal components interact to produce system behavior).

#### 9 Synthetic Tie-Breaker Edge Cases (3 Per Pair)

**Pair 1 (`provide_background_or_context` vs `report_finding_or_observation`):**
1. `"As shown in Figure 4, test perplexity plateaus once the context window exceeds 4,096 tokens."`
   - **Winner:** `report_finding_or_observation` (Signpost-Override Rule: states the actual observed empirical trend, not content-free navigation; `signposting_or_metadiscourse = yes`).
2. `"Earlier longitudinal audits by Mercer and Sato (2020) recorded a 22% attrition rate among rural clinics."`
   - **Winner:** `provide_background_or_context` (External prior-literature finding with no side-by-side comparison to present-work data; removes v3's `"(or cited empirical work)"` leak).
3. `"Proposition 2 establishes that the regularized estimator achieves minimax squared error of order n^{-2/3} over Sobolev balls."`
   - **Winner:** `report_finding_or_observation` (Present-work derived analytical/theoretical result established by this paper, not external background).

**Pair 2 (`describe_method_or_procedure` vs `provide_background_or_context`):**
1. `"The encoder maps each input patch to a 512-dimensional vector via three depthwise-separable convolutional blocks."`
   - **Winner:** `describe_method_or_procedure` (Timeless present-tense specification of the present work's own model architecture, not external domain background).
2. `"Following the variance-stabilizing protocol of Anscombe (1948), raw photon counts are square-root transformed prior to ridge regression."`
   - **Winner:** `describe_method_or_procedure` (External method citation is *adopted and executed* inside the present work's pipeline; `cites_source = yes`).
3. `"In their 2017 benchmark, Delacroix et al. collected tri-axial vibration traces from fourteen wind-tunnel airfoils at Mach 0.4."`
   - **Winner:** `provide_background_or_context` (Recounts how external authors conducted a prior study as literature context, not an action or dataset transformation performed by the present work).

**Pair 3 (`explain_mechanism_or_cause` vs `report_finding_or_observation`):**
1. `"Increasing annealing temperature from 450 C to 600 C reduced sheet resistivity by 31% across all twelve wafers."`
   - **Winner:** `report_finding_or_observation` (Direct experimental input-output measurement reporting *what* changed under a treatment, with zero mediating mechanism stated).
2. `"Sheet resistivity drops above 550 C because grain-boundary coalescence eliminates carrier-scattering traps along the film interface."`
   - **Winner:** `explain_mechanism_or_cause` (Explicitly states the mediating physical mechanism—grain-boundary coalescence eliminating traps—explaining *why* resistivity drops).
3. `"The absence of a secondary endothermic peak at 320 C indicates that residual solvent fully evaporated during vacuum drying."`
   - **Winner:** `report_finding_or_observation` (Inferential observation of sample state from a measurement without asserting a generative cause-effect mechanism).

---

## 2. Ready-to-Freeze DeepSeek 3rd-Judge Adjudication Specs & Budget (`D-117` / `I9`)

### API & Blinding Contract (Both Tracks)

1. **Strict Zero-Label Blinding (Zero Teacher Bias):**
   - Outbound DeepSeek prompts MUST NEVER contain `"gemma"`, `"qwen"`, `"Reader A"`, `"Reader B"`, `"disagreement"`, or either local teacher's candidate labels `{label_A, label_B}`. Presenting only `{label_A, label_B}` leaks the unordered teacher pair and blocks 3-way ambiguity detection (`D-100` item 2). Instead, DeepSeek judges against the full inventory blindly, while disagreement sentences are deterministically interleaved with stratified agreed-label calibration controls in section-grouped batches of `<= 8` target sentences.
2. **DeepSeek Request Configuration & D-094 Price Verification:**
   - Recommended model: **`deepseek-v4-pro`** (high-precision flagship judge) with **`deepseek-flash`** (proven in `MV-40`/`MV-42`) as pre-registered smoke fallback; both run with **`temperature = 0`**, **`response_format = {"type": "json_object"}`**, and **`extra_body = {"thinking": {"type": "disabled"}}`** (eliminating uncontrolled reasoning-token spend while requiring explicit enum `evidence_cue` / `exclusion_applied` fields in JSON).
   - *Mandatory D-094 rule:* The Step 1 freeze lane MUST read the live provider pricing page (`https://api-docs.deepseek.com/quick_start/pricing`) on freeze day, record the exact date and per-token rates in `freeze.json`, and enforce a hard pre-request circuit breaker at `1.5×` the frozen USD estimate.

```python
DEEPSEEK_API_BASE_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_PRIMARY_MODEL = "deepseek-v4-pro"
DEEPSEEK_FALLBACK_MODEL = "deepseek-flash"
DEEPSEEK_TEMPERATURE = 0.0
DEEPSEEK_RESPONSE_FORMAT = {"type": "json_object"}
DEEPSEEK_EXTRA_BODY = {"thinking": {"type": "disabled"}}
MAX_TARGETS_PER_REQUEST = 8
MAX_OUTPUT_TOKENS = 1200
```

---

### Track 1 (`OOD-02`): 3rd-Judge Tie-Breaker on `OOD-01` Public Sentences

#### Recommended Track 1 Scope (`2,000` Sentence-Judgments Total — Full Role Disagreements, Not Just `336`)
- **Roles (`1,500` sentences across ~190 section-grouped batches):** Adjudicate **ALL `1,151` `OOD-01` role disagreements** (covering all `336` top-3 confusion pairs *plus* the remaining `815` off-diagonal disagreements) **+ `349` stratified dual-teacher agreed-role calibration controls** (`~43` per role across all 8 domains).
  - *Why all `1,151` instead of only `336`:* Even at worst-case Peak 0%-cache-hit `deepseek-v4-pro` rates, expanding from `336` to `1,500` sentences adds only **`+$0.95` USD** (`$0.39 -> $1.34` USD; `$0.10 -> $0.34` USD on `deepseek-flash`), while unlocking (1) the complete unbiased 8×8 confusion matrix across all 8 roles and all 8 OOD strata (`stem_arxiv` vs `gutenberg_prose`), (2) direct spillover checks proving our Roles 5–8 boundary refinements do not destabilize Roles 1–4, and (3) exact 2-of-3 consensus OOD evaluation of `MV-84` across all `3,322` complete sentences.
- **Marks (`500` unique/targeted sentences across ~85 section-grouped batches, scored in one combined 3-boolean mark pass):**
  - `scope_or_limitation` test slice (`300` sentences): all `166` disagreements (`140` Gemma-only, `26` Qwen-only) + all `72` `both_yes` + `62` stratified `both_no` controls (`42` where either local teacher assigned role `state_limitation_or_caveat` + `20` random `both_no`).
  - `epistemic_certainty` test slice (`200` sentences): all `50` `boosted` disagreements (`45` Gemma-only, `5` Qwen-only) + all `22` `both_yes` (auditing how many v3 `both_yes` were deontic `"must"` leaks) + `128` stratified `both_no` hard-negative controls (`64` `evaluative=yes`, `32` lexical traps containing `"must"/"clearly"/"prove"/"strictly"/"certainly"`, `32` plain declaratives).

#### Verbatim Track 1 & Track 2 Role Adjudication Prompt (System + User JSON Template)

```text
SYSTEM PROMPT (ROLE ADJUDICATION — STRICT JSON):
You are an expert rhetorical discourse adjudicator labelling single sentences from public academic papers and non-fiction prose in strict JSON format.
Assign each target sentence in `targets` (using `section_context` only to resolve pronouns, tense, and what belongs to the present work vs. external prior work) to EXACTLY ONE `primary_role` from this 9-label enum:
1. "propose_or_recommend": Explicitly prescribes, advises, or proposes a concrete action, policy, design choice, parameter setting, or direction for future work ("should", "ought to", "we recommend", "future studies should test").
2. "state_limitation_or_caveat": LIMITATION-PRIORITY RULE (overrides roles 5-8): Primary rhetorical purpose is to state a constraint, methodological weakness, missing data, unmeasured confounder, failure mode, model breakdown, or applicability caveat/scope restriction of the analysis, system, or claim — even if a cause or background factor is mentioned.
3. "compare_or_contrast": Primary purpose is placing two or more explicitly named methods, groups, conditions, time periods, baselines, or prior claims side by side in similarity, relative magnitude, or contradiction.
4. "define_or_classify": Formally defines what a term, symbol, variable, or metric means ("is defined as", "denotes", "refers to") OR partitions a domain into named taxonomic categories/tiers — without asserting a causal mechanism.
5. "describe_method_or_procedure": Describes concrete investigative actions, experimental/audit setup, sampling, filtering, OR timeless present-tense model architecture, loss/objective equations, estimator specifications, algorithmic steps, or adopted cited protocols ("Following X (2020), features are normalized...") EXECUTED OR FORMULATED IN THE PRESENT WORK. (External prior-study protocols recounted solely as literature review without execution in the present work -> "provide_background_or_context".)
6. "report_finding_or_observation": Reports empirical measurements, ablation/treatment outcomes, statistical estimates, derived analytical/theoretical results (theorems, bounds, propositions established in the present work), or direct archival/case observations OF THE PRESENT WORK.
   - SIGNPOST-OVERRIDE RULE: If a sentence cites a figure/table/section while stating an actual outcome ("As shown in Table 2, error fell 14%"), choose "report_finding_or_observation" (NOT "provide_background_or_context").
   - EXTERNAL-LITERATURE EXCLUSION: Empirical findings of external cited authors ("Lee et al. (2021) found a 14% drop") without side-by-side comparison to present results belong to "provide_background_or_context" (NOT "report_finding_or_observation").
   - INPUT-OUTPUT vs MECHANISM RULE: Reporting THAT a measured outcome changed when an input/parameter/covariate varied ("Increasing batch size reduced runtime by 38%", "This peak indicates the film is crystalline") without explaining the mediating mechanism belongs to "report_finding_or_observation" (NOT "explain_mechanism_or_cause").
7. "explain_mechanism_or_cause": Explicitly explains WHY an outcome occurs or HOW a mediating physical, algorithmic, institutional, or structural process/force X generates or governs Y ("...because grain-boundary coalescence eliminates traps"). Requires an explicit generative/mediating causal link, NOT a bare treatment-outcome measurement and NOT a study limitation.
8. "provide_background_or_context": Apply ONLY after checking roles 1-7. Strictly reserved for: (a) external prior-literature findings or external prior-study methods not executed here, (b) standing regulations/standards, historical backdrop, or general world knowledge established OUTSIDE the present investigation, or (c) content-free document signposting announcing what topic a section/table covers without stating a substantive result, method step, or mechanism ("Section 4 examines latency").
9. "other": ONLY for non-prose fragments, bare headings, standalone captions, or raw equations performing none of roles 1-8. Never use "other" for a coherent prose sentence.

Output ONLY a valid json object matching this exact schema (no markdown fences, no extra keys):
{
  "decisions": [
    {
      "sent_id": "<exact sent_id from input>",
      "boundary_rule_applied": "limitation_priority" | "own_present_method" | "external_lit_to_bg" | "signpost_override_finding" | "content_free_signpost_bg" | "input_output_finding" | "mediating_mechanism" | "core_role_1_3_4" | "non_prose_other",
      "primary_role": "<one of the 9 enum strings>",
      "secondary_plausible_role": "<one of the 9 enum strings or null>",
      "ambiguous_boundary": true | false
    }
  ]
}
```

```json
{
  "doc_domain": "stem_arxiv",
  "section_context": "[s0] Prior graph coarsening heuristics by Ren et al. (2021) reduced memory footprint by 40% on citation benchmarks. [s1] Following Ren et al. (2021), node degrees are log-scaled before computing spectral affinity weights. [s2] Increasing the coarsening ratio from 0.2 to 0.5 lowered peak GPU memory by 36% across all five datasets. [s3] Memory drops sub-linearly because dense hub neighborhoods resist edge contraction during the second pass.",
  "targets": [
    {"sent_id": "s0", "text": "Prior graph coarsening heuristics by Ren et al. (2021) reduced memory footprint by 40% on citation benchmarks."},
    {"sent_id": "s1", "text": "Following Ren et al. (2021), node degrees are log-scaled before computing spectral affinity weights."},
    {"sent_id": "s2", "text": "Increasing the coarsening ratio from 0.2 to 0.5 lowered peak GPU memory by 36% across all five datasets."},
    {"sent_id": "s3", "text": "Memory drops sub-linearly because dense hub neighborhoods resist edge contraction during the second pass."}
  ]
}
```

#### Verbatim Track 1 Targeted Mark Adjudication Prompt (System + Strict JSON Schema)
*(Note: In Track 2, if Option (i) is confirmed in Track 1, remove `flags_limitation`, `scope_bounded`, and `lim_rule` from this schema so Track 2 scores only `epistemic_certainty` alongside the Role pass.)*

```text
SYSTEM PROMPT (TARGETED MARK ADJUDICATION — STRICT JSON):
You are an expert epistemic and discourse adjudicator evaluating sentences from public academic papers and non-fiction prose in strict json format.
For each target sentence in `targets` (using `section_context` only to resolve coreference and authorial stance), evaluate THREE independent binary ("yes" | "no") fields. When in doubt on any field, mark "no".

FIELD 1 — `epistemic_certainty`:
Mark "yes" ONLY when the sentence contains an explicit lexical amplifier of the AUTHOR'S OWN truth-conviction or conclusive evidential certainty ("conclusively", "undoubtedly", "unmistakably", "indisputably", "irrefutably", "beyond doubt", "without doubt", "definitively", "strongly confirms", or evidential "clearly demonstrates/establishes/confirms/proves") raising truth-commitment strictly above a plain unhedged declarative.
HARD EXCLUSIONS (ALL force `epistemic_certainty`: "no"):
- `deontic_or_constraint_must`: Any bare "must", "shall", "is required to", or mathematical constraint ("the weights must sum to 1").
- `evaluative_merit_or_importance`: Quality/value/importance words ("highly effective", "crucial", "critical", "essential", "compelling", "robust", "superior", "remarkable").
- `magnitude_or_stat_sig`: Quantitative degree adverbs ("sharply", "dramatically", "substantially", "markedly") or statistical/mathematical terms ("statistically significant", "p < 0.001", "strictly convex", "positive definite").
- `plain_declarative_or_routine_proof`: Unhedged factual assertions ("output rose 18%") or routine theorem/proof verbs without an emphatic booster ("Theorem 3 proves that...").
- `visual_or_manner_clearly`: "clearly" modifying visual legibility or exposition ("clearly visible in Figure 2", "defined clearly").
- `concessive_negated_or_attributed`: Concessive pivots ("Certainly/Of course X, yet/but/however Y"), negated boosters ("does not conclusively prove"), or third-party attributed certainty not endorsed by the author.

FIELD 2 — `flags_limitation` (diagnostic sub-tag 1 for `scope_or_limitation`):
Mark "yes" ONLY when the sentence explicitly flags an unresolved methodological weakness, missing/corrupted data, unmeasured confounder, bias/error source limiting validity, or failure/breakdown OF THE PRESENT WORK'S CLAIM, METHOD, DATASET, OR ANALYZED SYSTEM.
HARD EXCLUSIONS (force `flags_limitation`: "no"):
- Critiques of external prior literature/baselines used solely to motivate the paper ("Existing heuristics suffer from high variance").
- Solved/prevented problems ("Gradient clipping prevents divergence").
- Neutral domain error/loss/noise variables or failure-rate measurements ("We minimize L2 error", "Outage rates fell 12%").
- Defect-free domain/parameter specifications or cost exclusions.

FIELD 3 — `scope_bounded` (diagnostic sub-tag 2 for `scope_or_limitation`):
Mark "yes" ONLY when the sentence explicitly restricts or bounds the validity/generalizability domain or excluded coverage of a claim, estimate, or model ("applies only to", "cannot be generalized beyond", "excludes decommissioning costs", "valid strictly within Re < 2,000").
HARD EXCLUSIONS (force `scope_bounded`: "no"):
- Routine experimental/simulation setup parameters ("annealed at 500 C for 4 h", "5-fold CV").
- Formal theorem assumptions or ordinary domain definitions that do not warn against extrapolation ("Let X be a compact metric space").
- Normal operational/control conditionals ("when voltage drops below 0.9 pu, the relay trips") or epistemic hedges ("may", "might").

Output ONLY a valid json object matching this exact schema (no markdown fences, no extra keys):
{
  "decisions": [
    {
      "sent_id": "<exact sent_id from input>",
      "epistemic_certainty": "yes" | "no",
      "ec_rule": "explicit_epistemic_booster" | "deontic_or_constraint_must" | "evaluative_merit_or_importance" | "magnitude_or_stat_sig" | "plain_declarative_or_routine_proof" | "visual_or_manner_clearly" | "concessive_negated_or_attributed",
      "flags_limitation": "yes" | "no",
      "scope_bounded": "yes" | "no",
      "lim_rule": "own_defect_or_breakdown" | "explicit_claim_scope_bound" | "both_defect_and_scope" | "prior_work_critique_excluded" | "solved_or_neutral_error_var_excluded" | "routine_param_or_assumption_excluded" | "none"
    }
  ]
}
```

---

### Track 2 (`OOD-03`): Public Ambiguous & Rare-Term Training Top-Up Dataset Design

#### 1. Zero-Overlap Public Corpus Specification (`120` Disjoint Open-License Documents)
- **Strict Benchmark Isolation:** Fetch `120` fresh public documents (`90` permissive `arXiv CC-BY 4.0` papers — `15` each across `arxiv_cs`, `arxiv_physics`, `arxiv_eess`, `arxiv_qbio`, `arxiv_stat`, `arxiv_econ_soc` — plus `30` US public-domain `Project Gutenberg` non-fiction works — `15` `gutenberg_essays_humanities` + `15` `gutenberg_social_treatises`) stored under gitignored `/work/embed-write/output/public-topup-train/` with a full license, URL, and SHA-256 `manifest.json`.
- Enforce **0.00% overlap** against `OOD-01`'s 40 eval documents (`/work/embed-write/output/public-ood-eval/manifest.json`) by arXiv ID, Gutenberg ebook ID, file SHA-256, and normalized 13-gram check, and **zero access** to private `input/` or `output/moves/` (`I9`).

#### 2. Fast Local Candidate Harvesting (`$0.00` Cloud Spend -> `6,000` High-Signal Sentences)
Score all `~75,000` body sentences across the `120` public documents locally in one GPU pass (`5×` `MV-84` 15-checkpoint ensemble + `BAAI/bge-m3` embeddings + regex cue scanner under `gq` lease `gpu.3090:8GB cpu:2`, `< 8 min`), then deterministically sample **`6,000` target sentences** across 4 balanced strata:
1. **Stratum `T2-A` — Rare-Positive `epistemic_certainty` Harvesting (`1,200` sentences, cap `<= 15`/doc):** Sentences with `p_mv84(boosted) >= 0.08` (exploiting `MV-84`'s `0.9925` ROC-AUC!) OR matching non-`"must"` lexical certainty triggers (`conclusively`, `undoubtedly`, `unmistakably`, `beyond doubt`, `without doubt`, `indisputably`, `irrefutably`, `definitively`, `strongly confirm*`, `clearly (demonstrat|establish|confirm|prov)*`). Expected yield: **`300–450` clean `epistemic_certainty = yes` positives** (`6×–8×` `MV-84`'s current `53` agreed positives).
2. **Stratum `T2-B` — Matched 5-Class Hard Negatives for `epistemic_certainty` (`1,200` sentences, cap `<= 15`/doc):**
   - `300` deontic/constraint `"must"` / `"shall"` / `"required to"` sentences;
   - `300` high-confidence `evaluative` sentences (`p_mv84(evaluative) >= 0.65`, e.g., `"crucial"`, `"highly effective"`, `"compelling"`);
   - `250` quantitative magnitude / statistical-significance sentences (`"sharply"`, `"dramatically"`, `"statistically significant"`, `"strictly convex"`);
   - `200` visual/manner `"clearly"` (`"Figure X clearly..."`) + routine `arXiv` theorem-proof statements (`"Theorem X proves..."`);
   - `150` `Project Gutenberg` concessive pivots (`"certainly/of course/no doubt ... yet/but/however"`).
3. **Stratum `T2-C` — Top-3 Role Confusion Margin-Uncertainty Harvesting (`2,400` sentences: `800` per pair, `65%` `stem_arxiv` / `35%` `gutenberg_prose`, cap `<= 25`/doc):** Sentences whose top-2 `MV-84` predicted roles are `{provide_background_or_context, report_finding_or_observation}`, `{describe_method_or_procedure, provide_background_or_context}`, or `{explain_mechanism_or_cause, report_finding_or_observation}` with margin `|p_(1) - p_(2)| <= 0.35` (breaking ties toward sentences where `BGE-M3` cosine similarity to the two role centroids differs by `<= 0.05`). Intentionally up-weights `gutenberg_prose` (`35%` vs `OOD-01`'s `25%`) to close the `+0.1008` STEM-over-prose gap ([d116-public-ood-eval-results-r313.md](docs/discovery/d116-public-ood-eval-results-r313.md)).
4. **Stratum `T2-D` — Unfiltered Natural-Prior Contiguous Stretches (`1,200` sentences: `150` stretches × `8` sentences across all 8 strata):** Sampled uniformly with zero lexical or uncertainty filtering to preserve natural class priors, all 8 roles' natural co-occurrence transitions, and an unbiased public OOF calibration slice.

#### 3. Quality Gates & Non-Destabilizing `ModernBERT-large` Retraining Protocol
- **Pre-Training Quality Gates (`Q1`–`Q3`):**
  - **`Q1` (`10%` Intra-Judge Relabel Gate):** Re-adjudicate `600` stratified Track 2 sentences in freshly shuffled batches; require `role` exact match `>= 0.88` (`κ >= 0.85`) and `epistemic_certainty` exact match `>= 0.95` (`κ >= 0.80`). Mask (`-100`) any inconsistent sentence.
  - **`Q2` (Positive Floor & Diversity Gate, `D-093 C(7)`):** Require `>= 150` dual-pass-verified `epistemic_certainty = "yes"` positives across `>= 30` public documents and `>= 6/8` domain strata, plus `>= 150` adjudicated sentences for every one of the 8 roles across (`MV-84` + Track 2).
  - **`Q3` (`100`-Sentence Audit Gate, `D-093 C(9)`):** Stratified `100`-sentence error-note audit checking exclusion-rule adherence (`<= 5%` rule-contradiction rate, e.g., `ec_rule != "explicit_epistemic_booster"` paired with `epistemic_certainty == "yes"` MUST be `0%`, enforced mechanically by parser!).
- **Masked Multi-Head Training Integration (Protecting the 7 Passing Marks):**
  - Train `ModernBERT-large` (`5` document-grouped folds × `3` seeds) on full sections from (`MV-84` private `6,037` sentences + Track 2 public `6,000` sentences):
  - **7 passing marks (`hedged`, `cites_source`, `quantified`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `signposting_or_metadiscourse`):** Loss is **masked (`ignore_index = -100`) on all `6,000` Track 2 public rows** so their gradients come 100% from the audited `MV-84` private labels with zero label shift.
  - **`epistemic_certainty` head (Mark #2):** Trained on `MV-84` agreed labels (with any private `both_yes` sentence containing bare `"must"/"shall"` without another certainty cue deterministically masked to `-100`) + all `6,000` DeepSeek-adjudicated Track 2 sentences. Fit post-hoc OOF temperature + decision threshold `t_ec` **exclusively on natural-prior OOF slices** (`MV-84` OOF + `T2-D` OOF, NEVER on positive-enriched `T2-A`/`T2-B`) so predicted probabilities reflect the true `~1%` base rate!
  - **8-role head:** Trained on `MV-84` agreed-role labels + `6,000` DeepSeek-adjudicated Track 2 role labels (`ambiguous_boundary == true` down-weighted to `0.5` or soft-labelled `[0.75, 0.25]` over `[primary_role, secondary_plausible_role]` per `D-093 C(4)`).

#### 4. Conservative Token & USD Budget Breakdown (Inside `$48.00` USD Ceiling)
Pricing benchmarked at **worst-case Peak 2× rates with 0% prefix-cache hits** (`deepseek-v4-pro`: `$1.32 / 1M` input, `$3.96 / 1M` output; `deepseek-flash`: `$0.30 / 1M` input, `$1.20 / 1M` output; live provider rates MUST be re-read on freeze day per `D-094`). Prior cumulative project DeepSeek spend = **`$1.54` USD**; available cumulative budget below the `$48.00` USD (`$50.00 - $2.00` buffer) ceiling = **`$46.46` USD**:

| Phase / Pass | Items (Batches) | Conservative Input Tok | Conservative Output Tok | `deepseek-v4-pro` Est. (`1.5×` Cap) | `deepseek-flash` Est. (`1.5×` Cap) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Prior Cumulative Spend** (`MV-40`, `MV-56`, `MV-42`) | — | — | — | `$1.54` (`$1.54`) | `$1.54` (`$1.54`) |
| **Track 1 (`OOD-02`) Smoke + Roles** (`1,151` disag. + `349` ctrl) | `1,516` (`192`) | `0.730M` | `0.100M` | `$1.36` (**`$2.04`**) | `$0.34` (**`$0.51`**) |
| **Track 1 (`OOD-02`) Marks** (`300` scope/lim + `200` ep. cert.) | `500` (`85`) | `0.210M` | `0.040M` | `$0.44` (**`$0.66`**) | `$0.11` (**`$0.17`**) |
| **Track 1 (`OOD-02`) `10%` Relabel Self-Check** | `200` (`30`) | `0.105M` | `0.015M` | `$0.20` (**`$0.30`**) | `$0.05` (**`$0.08`**) |
| **Track 2 (`OOD-03`) Public Roles** (`6,000` harvested sents) | `6,000` (`750`) | `2.850M` | `0.390M` | `$5.31` (**`$7.97`**) | `$1.33` (**`$2.00`**) |
| **Track 2 (`OOD-03`) Public Marks** (`6,000` sents + `10%` relabel) | `6,600` (`825`) | `1.980M` | `0.365M` | `$4.06` (**`$6.09`**) | `$1.04` (**`$1.56`**) |
| **Track 2 `10%` Role Relabel** (`600` sents) | `600` (`75`) | `0.285M` | `0.039M` | `$0.53` (**`$0.80`**) | `$0.13` (**`$0.20`**) |
| **NEW `D-117` TOTAL (Tracks 1 + 2)** | **`15,416` (`1,957`)** | **`6.160M`** | **`0.949M`** | **`$11.90` (`$17.86` cap)** | **`$3.00` (`$4.52` cap)** |
| **CUMULATIVE TOTAL (`$1.54` + New `1.5×` Caps)** | — | — | — | **`$19.40` / `$48.00`** | **`$6.06` / `$48.00`** |

Even under the flagship `deepseek-v4-pro` model at **2× Peak pricing, 0% prefix-cache hit assumption, and full `1.5×` D-094 hard caps**, cumulative worst-case exposure is **`$19.40` USD** (`$28.60` USD below the `$48.00` USD ceiling; expected actual off-peak cached spend is **`~$4.20` USD** on `deepseek-v4-pro` or **`~$1.15` USD** on `deepseek-flash`).

---

## 3. Explicit Verification Checklist for Default-Model Implementation Lanes

### 3.1 Mechanical Unit & Premise Tests Required in `OOD-02` Step 1 Freeze

1. **Invariant `I9` & Public-Provenance Guard (`test_i9_public_provenance_guard`):**
   - Refuse fail-closed (`SystemExit` / `ValueError`) if any input path resolves (via `Path.resolve()`) inside `/work/embed-write/input`, `/work/embed-write/output/moves`, or outside the pinned SHA-256 `manifest.json` of `/work/embed-write/output/public-ood-eval/` (Track 1) or `/work/embed-write/output/public-topup-train/` (Track 2).
   - Verify every document entry in `manifest.json` carries `license in {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "PUBLIC-DOMAIN-GUTENBERG"}`, non-empty `source_url`, and matching file `sha256`.
   - For Track 2, mechanically assert `0` shared `doc_id`, `0` shared `source_url` / arXiv base ID / Gutenberg ID, `0` shared file `sha256`, and `0` shared normalized 13-grams against `OOD-01` `sections.jsonl`.
2. **Strict Teacher-Blinding & Anti-Leakage Check (`test_strict_teacher_blinding`):**
   - Scan every serialized `(system_prompt, user_prompt)` payload before dispatch and assert regex non-match (`re.IGNORECASE`) against `\b(gemma|qwen|reader_[ab]|labels_[ab]|teacher_[ab]|c0\.|c2\.)\b` and assert that the target dict passes ONLY `{"sent_id", "text"}` (zero teacher label fields).
   - Assert deterministic seeded batch shuffling interleaves agreed-control sentences and disagreement sentences within section context.
3. **JSON Schema & Rule-Consistency Parser (`test_rule_consistency_parser`):**
   - Enforce `F1` strict chunk accounting (`ok` / `partial` / `error`; chunks with missing `sent_id` or schema violations stay `partial` up to `MAX_PARSE_ATTEMPTS = 3` and NEVER promote silently to `ok`).
   - Enforce cross-field logical consistency: if `epistemic_certainty == "yes"` while `ec_rule != "explicit_epistemic_booster"` (e.g., model wrote `"yes"` alongside `"evaluative_merit_or_importance"`), reject the item as a parse error eligible for retry rather than accepting contradictory labels!
4. **D-094 Spend-Cap Circuit Breaker & Token Accounting (`test_d094_budget_circuit_breaker`):**
   - Before every HTTP request, compute `projected_cost_usd = cumulative_spent_usd + worst_case_next_request_usd` (counting failed/retried attempts and falling back to conservative `0.60 tokens/byte` whenever a response lacks `usage`). Refuse to send and halt cleanly if `projected_cost_usd > run_cap_usd` (`1.5 * frozen_estimate_usd`) OR if `prior_project_spend_usd + projected_cost_usd > 48.00`.
5. **Pinned `OOD-01` Upstream Digest Check & `gq` Lease Recording (`D-069`, `D-081`):**
   - Verify exact SHA-256 parity against `OOD-01` Step 1b/2b artifacts (`sections.jsonl`: `9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc`, `labels_A.jsonl`: `9f03d5483097bb3dae5e7b006d9ea3cd493c84a9838067b0a9597d9710dc26cf`, `labels_B.jsonl`: `51f767ae8c46716be663e762181a10f901d5ff82fd2355bcc909b3d891634430`, `table_compat.jsonl`: `8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9` — verify exact bytes on disk at freeze time).
   - Record active `gq` lease ID via `os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")` and cap math threads (`OPENBLAS_NUM_THREADS=N OMP_NUM_THREADS=N MKL_NUM_THREADS=N`) matching `cpu:N`.

---

### 3.2 Falsifiable `D-034` Pre-Registered Verdicts for `OOD-02` Step 1 Freeze

`OOD-02` Step 1 (`experiments/preregistration/d117_ood02_deepseek_tiebreaker.json`) MUST encode four exhaustive, mutually exclusive verdict axes with zero fallthroughs (`2,000`-draw whole-document cluster bootstrap over the `40` `OOD-01` documents, `BOOTSTRAP_SEED = 117100`):

1. **`run_integrity_verdict`:**
   - **`valid_run`:** `adjudication_coverage >= 0.98` on all frozen target slices AND `relabel_role_exact >= 0.88` AND `relabel_mark_exact >= 0.95` AND `actual_spend_usd <= run_cap_usd` AND `i9_violations == 0`.
   - **`invalid_run`:** Otherwise (all downstream substantive verdicts report `"blocked_by_invalid_run"`).
2. **`scope_or_limitation_disposition_verdict` (settles Target 1a falsifiably):**
   - **`keep_scope_or_limitation` (Option iii):** `max(kappa_ipw(DS_or, Gemma), kappa_ipw(DS_or, Qwen)) >= 0.65` AND `P(DS_or == "yes" | Gemma_only) >= 0.55` AND `P(DS_role != "state_limitation_or_caveat" | DS_or == "yes") >= 0.35`.
   - **`replace_with_atomic_flags_limitation` (Option ii):** Option (iii) false AND `P(DS_or == "no" | Gemma_only) >= 0.45` AND `relabel_kappa(DS_flags_limitation) >= 0.85` AND `P(DS_flags_limitation == "yes" | role_A_or_B == "state_limitation_or_caveat" and mark_both_no) >= 0.40` AND `P(DS_role != "state_limitation_or_caveat" | DS_flags_limitation == "yes") >= 0.35`.
   - **`drop_mark_keep_role_and_slow_layer` (Option i — primary recommendation):** Neither Option (iii) nor Option (ii) triggers.
3. **`epistemic_certainty_calibration_verdict` (validates Target 1b before Track 2 spend):**
   - **`ready_for_track2_topup`:** `relabel_kappa(DS_epistemic_certainty) >= 0.80` AND `P(DS_epistemic_certainty == "no" | Gemma_only_boosted) >= 0.50` (confirming removal of Gemma's v3 `"must"`/manner/evaluative false positives) AND `P(DS_epistemic_certainty == "no" | hard_neg_controls_128) >= 0.92`.
   - **`needs_threshold_tightening`:** Otherwise (blocks Track 2 mark spend until inspected).
4. **`role_tiebreaker_diagnosis_verdict` (validates Target 1c across all `1,151` disagreements + `349` controls):**
   - **`confirms_gemma_bg_and_explain_overreach`:** On the `349` agreed-role controls, `kappa(DS_role, agreed_local_role) >= 0.80` (confirming zero destabilization of agreed core roles, including `>= 0.80` agreement on Roles 1–4), AND across the Top 3 confusion pairs (`336` sentences), DeepSeek sides with Qwen's `describe_method_or_procedure` / `report_finding_or_observation` over Gemma's `provide_background_or_context` / `explain_mechanism_or_cause` on `>= 60%` of the asymmetric `Gemma={bg,explain}` cases while keeping 3-way split rate (`DS_role not in {role_A, role_B}`) `<= 0.25`.
   - **`symmetric_or_three_way_ambiguity`:** Control stability `kappa(DS_role, agreed_local_role) >= 0.80` holds, but neither teacher wins `>= 60%` on the Top 3 asymmetric slices or 3-way splits exceed `0.25` (triggers soft-label `[0.75, 0.25]` distillation weighting in Track 2).
   - **`destabilizes_core_roles_abort`:** `kappa(DS_role, agreed_local_role) < 0.80` on the `349` agreed-role controls (halts Track 2 role labelling before spend).
