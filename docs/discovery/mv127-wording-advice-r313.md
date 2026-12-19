# Advice on the final wording of the labelling scheme (MV-127 Step 0)

> **Changed after receipt (D-134, 2026-12-19; lane R313/A587, Amendment 1), in five places, each marked "D-134":** this note, the note on the seven marks in section D, and three rows of table J. The advice was written before D-134 and calls the seven marks "strong". That word came from the trained model's agreement with agreed labels (`0.76` to `0.93`), not from reader against reader. Everything else is as received.

Advisory only. LLM-built (Claude Opus 5.5), no person's judgment. No model run, no GPU, nothing of `test_half` touched, no private text read. The freeze decides.

**What I read beyond the records.** I counted the stored public labels of OOD-01 (`output/public-ood-eval/table_compat.jsonl`) and read about 190 short public sentences on which the two readers disagree. None is quoted. **So all 40 OOD-01 documents count as used for the wording and must not be test sentences.** Figures marked (own count) come from that table; they are exploratory and unaudited.

**Short answers**

| Question | Advice |
| --- | --- |
| Contradictions | Remove both. Use section B. |
| `define_or_classify` | Stays, two sentences added. |
| `epistemic_certainty` | Goes as a trained mark. A fixed word list does the job. |
| Signposting as a ninth role | No. Keep it in background, with a pointer rule. "Background + signposting mark" already gives the same label. |
| Most likely result | Overall passes; background improves but stays weak (below 0.60). |

---

## A. Diagnosis

**Wording.** (1) Cited results and cited methods have two homes. (2) All three method examples are past-tense actions, so present-tense descriptions of a work's own model look like background. (3) Two things have no home at all: a claim the author argues for, and a fault found in the thing studied. (4) A general need ("X requires Y") is not placed. The cited-work clause is only part of the problem: where Gemma says background and Qwen says finding, both readers mark a citation in only 16 % of the public cases, and 66 % are essay prose (own count).

**Reader's habit.** Gemma uses background as its default: 25.2 % against Qwen's 12.8 % in MV-78, 24.5 % against 12.0 % on public text. Nearly all background disagreements run this way, whatever the other role is. Wording can shrink this, not remove it.

**Sentences that do two things.** Comparison and result, result and cause, limit and cause. These disagreements run both ways (limitation/finding 36 to 39 in MV-78). A rule can only pick a side. OOD-05's judge flagged 459 of 639 kept labels as borderline, and one strong judge agreed with itself on only 80.7 % of roles in OOD-02. So a ceiling well below 1 is real. Some public sentences are also damaged by stripped formulas.

About half of all role disagreement involves background (313 of 646 in MV-78; 499 of 1,151 on public text). The other half does not.

### Check of the known facts

| Fact | Verdict |
| --- | --- |
| 1. Both contradictions | Correct (`experiments/d112_v3_scheme.py`). |
| 2. 1(c) rules reached only the cloud prompt and OOD-05 | Correct. But the discovery rows do not share one wording either: v2 for 20.2 %, v3 for 59.9 %, v4 for 19.9 % (D-126). |
| 3. Agreement figures | Correct. **"The largest confusions all involve background" is too strong.** The largest does. In MV-78 the second is limitation/finding (75), the fourth finding/explain (49), the sixth compare/finding (36). |
| 3. `define_or_classify` is weak | Only partly. 0.540 (MV-67) and 0.588 (MV-78), but **0.643 in MV-73 with the same wording** and 0.614 on public text (own count). It is borderline, not failing. |
| 4. MV-71 | Correct. It changed everything at once, so its background gain cannot be credited to the split or to the removed clause. |
| 5. `epistemic_certainty` | Correct for training rows. MV-71 also read MV-67's 1,212 sentences with the new wording (0.693), but MV-122 did not use them. Three wordings exist: `boosted`, MV-71/MV-73's, and D-117's stricter one. |
| The cloud judge shows who is right | **No.** OOD-02 was an `invalid_run`. For what it is worth, under the 1(c) rules it sided with **Gemma** on background/finding (56 of 92) and with Qwen on background/method (65 of 126). |
| "Signposting split: background rose both times" | Arithmetic correct, conclusion not. MV-71: +0.094, paired. MV-73: 0.5525 against 0.5089, +0.044, but on **other sentences**. MV-78 read the **present** wording on fresh text at 0.5759, which is higher than MV-73's split. So MV-73 is no evidence for the split. |
| "The must/shall mask was not applied" | Correct. `docs/discovery/d119-mv122-production-checkpoint-results-r313.md` says so in words; neither `experiments/d119_mv122_production_checkpoint.py` nor MV-84's `experiments/d112_pooled_5x_large_rehearsal.py` has such a mask. |

---
## B. Candidate wording

Paste field by field into the role dictionaries of `build_v3_scheme()`. The three long rule blocks of v3 are replaced by the three rules below. Each pair rule stands once, under the role where it is needed most.

### How to label

Read the sentence in its section. Ask the eight questions in order. Take the FIRST role whose question is answered yes.

1. **Limits first.** A sentence that mainly states a limit is a limitation, even if it also names a cause, a result or a background fact.
2. **Whose work.** Results, comparisons and methods of this work are roles 3, 5 and 6. Those of earlier studies, when only retold, are background. For advice, limits, definitions and explanations it does not matter whose they are.
3. **Pointers.** "Table 2 shows", "in Section 4" or "Figure 3" never decides the role. Label what the sentence says besides the pointer. If it only says what a part of the document covers, it is background.

### 1. propose_or_recommend

- **Definition:** Recommends an action, policy, design choice, parameter setting, operational change, or direction for future work.
- **Question:** Does the sentence explicitly advise, urge, or propose an action, decision, design change, or future study rather than merely describing what happened or why? (If it only diagnoses a limitation without prescribing an action, use state_limitation_or_caveat.)
- **Rules:**
  - against state_limitation_or_caveat: Choose propose_or_recommend only when an explicit action or future step is advised; a bare statement of weakness or constraint belongs to state_limitation_or_caveat.
  - against explain_mechanism_or_cause: Choose propose_or_recommend for normative guidance ("should", "we recommend", "ought to"); choose explain_mechanism_or_cause for descriptive causal mechanisms or implications.
  - against provide_background_or_context: An actionable recommendation issued by this report belongs to propose_or_recommend, NOT provide_background_or_context. This includes saying that people need to do something. A duty set by a law, standard or other body is background.
  - against describe_method_or_procedure: "We propose" a method that this work itself builds or tests is describe_method_or_procedure.
- **Examples:**
  - Operators should calibrate the pressure sensor every 500 operating hours to prevent baseline drift.
  - Future studies ought to test this sampling protocol across multi-year drought cycles.
  - We recommend adopting a two-stage filtration barrier for facilities exceeding 10,000 liters per day.
- **Near misses:**
  - Sensor drift remains an unresolved source of measurement error after 500 hours. [States a weakness without advising an action -> state_limitation_or_caveat.]
  - Regular calibration reduces baseline drift by removing accumulated thermal offset. [Explains why calibration works rather than recommending it -> explain_mechanism_or_cause.]
  - Under the dam safety act, owners must file an inspection report every two years. [A duty set by a law -> provide_background_or_context.]

### 2. state_limitation_or_caveat

- **Definition:** States a constraint, caveat, boundary condition, missing data, methodological weakness, breakdown/invalidity, or scope restriction of an analysis, method, model, tool, or claim — even if it mentions a cause or background factor.
- **Question:** Is the primary rhetorical purpose of the sentence to state a constraint, caveat, boundary condition, missing data, methodological weakness, breakdown/invalidity, or scope restriction of an analysis, method, model, tool, or claim? (If YES -> ALWAYS state_limitation_or_caveat, even if it mentions a cause or background factor.)
- **Rules:**
  - against explain_mechanism_or_cause: When a sentence explains why a method failed, cannot generalize, breaks down, or has a caveat/data gap, its primary rhetorical purpose is flagging a limitation -> state_limitation_or_caveat, NOT explain_mechanism_or_cause.
  - against report_finding_or_observation: If the sentence primarily warns that a result cannot be generalized, has missing data, or failed to converge due to sample/design limits, choose state_limitation_or_caveat. A fault, shortfall or poor result found in the thing studied is report_finding_or_observation.
  - against provide_background_or_context: A weakness of an earlier study or method is also state_limitation_or_caveat.
  - against compare_or_contrast: Choose state_limitation_or_caveat when noting a breakdown, invalidity, or scope restriction; choose compare_or_contrast when explicitly contrasting or challenging an alternative view or prior claim side by side.
- **Examples:**
  - Because the survey covered only coastal municipalities, the estimates cannot be generalized to inland regions.
  - A key limitation of this trial is the absence of a blinded control group during the second quarter.
  - The linear approximation breaks down above 400 K because non-linear creep invalidates the elastic assumption.
- **Near misses:**
  - We restricted the training set to weekday readings before fitting the baseline model. [Describes a deliberate procedural step without flagging a weakness or caveat -> describe_method_or_procedure.]
  - Elevated ambient humidity accelerates oxidation along the copper windings. [Pure causal mechanism with no caveat, breakdown, or scope restriction -> explain_mechanism_or_cause.]
  - Three of the nine relief valves failed to open at their rated pressure. [A fault found in the thing studied -> report_finding_or_observation.]

### 3. compare_or_contrast

- **Definition:** Explicitly compares, contrasts, or challenges two or more methods, groups, conditions, baselines, alternative views, or prior claims/findings.
- **Question:** Is the primary function of the sentence to place two or more named entities, conditions, time periods, alternative views, or prior claims/studies side by side in similarity, difference, or contradiction? (If it reports a single condition's outcome without an explicit comparator, use report_finding_or_observation.)
- **Rules:**
  - against report_finding_or_observation: Choose compare_or_contrast whenever the sentence's main point is an explicit comparison, contrast, or challenge between two or more named groups, baselines, views, or prior studies; choose report_finding_or_observation for a standalone measurement or trend of one group. Telling what happened to one outcome when a setting, dose or time changed is report_finding_or_observation.
  - against provide_background_or_context: Setting earlier studies or views against each other, or against this work, is compare_or_contrast. Retelling a comparison made inside one earlier study is background.
  - against describe_method_or_procedure: "We compared A with B", without the outcome, is describe_method_or_procedure.
- **Examples:**
  - In contrast to the passive membrane, the active-pump configuration sustained stable flux for 72 hours.
  - Mean recovery times were 18% shorter in the rural cohort than in the urban cohort.
  - Contrary to earlier claims that sulfur deposition was negligible, our spectral measurements diverge sharply from the 2018 baseline.
- **Near misses:**
  - The active-pump configuration sustained a flux of 14.2 L/m2/h over 72 hours. [Standalone measurement with no comparator -> report_finding_or_observation.]
  - The sample size was too small to detect subtle seasonal effects. [States a study limitation rather than comparing two views or groups -> state_limitation_or_caveat.]
  - Raising the inflow to 4 L/min cut the settling time by 31%. [One outcome under a changed setting -> report_finding_or_observation.]

### 4. define_or_classify

- **Definition:** Formally defines a technical term, concept, variable, or metric, or classifies items into named categories, types, or taxonomic tiers — without asserting a causal mechanism.
- **Question:** Does the sentence formally specify what a term/metric means, how a variable is defined, or which named classes/types a phenomenon is divided into? (If it explains why or how one factor causes/produces another, use explain_mechanism_or_cause; if it describes procedural steps taken in the study, use describe_method_or_procedure.)
- **Rules:**
  - against explain_mechanism_or_cause: Choose define_or_classify ONLY for formal definitions ("is defined as", "refers to", "denotes") or taxonomy/category membership ("falls into three classes", "is classified as"). Choose explain_mechanism_or_cause whenever the sentence explains how/why a component works or what causal effect it produces.
  - against describe_method_or_procedure: Choose define_or_classify when stating what a term/metric means or listing taxonomy classes; choose describe_method_or_procedure when describing how data were gathered or processed. Saying what a name or symbol stands for is define_or_classify, also when this work invented it.
  - against provide_background_or_context: Choose define_or_classify for explicit definitions ("is defined as", "refers to", "falls into three classes"); choose provide_background_or_context for general domain framing. A definition taken from an earlier source is still define_or_classify.
  - against report_finding_or_observation: Counting how many cases fell into a class is report_finding_or_observation.
- **Examples:**
  - Effective thermal resistance is defined as the temperature drop across the wall divided by steady-state heat flux.
  - We classify fault events into three categories: transient spikes, sustained brownouts, and complete outages.
  - In this report, "near-miss" refers to any unplanned valve closure that halts flow without triggering an alarm.
- **Near misses:**
  - Increasing wall thickness raises thermal resistance by lengthening the conductive heat-transfer path. [Explains a causal mechanism (why resistance increases) rather than defining a term -> explain_mechanism_or_cause.]
  - We measured wall temperature every 10 seconds using four Type-K thermocouples. [Describes measurement procedure rather than defining a term -> describe_method_or_procedure.]
  - Thermal resistance has been studied extensively in cold-climate building envelopes. [General background context, not a definition -> provide_background_or_context.]

### 5. describe_method_or_procedure

- **Definition:** Describes how THIS report, study, or author collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests, including the design, equations and assumptions of its own model.
- **Question:** Does the sentence describe a concrete step, tool, instrument configuration, sample selection, criterion, experimental setup, model design, assumption, or analytical procedure carried out in this investigation? (If it reports the empirical outcome of that procedure, use report_finding_or_observation.)
- **Rules:**
  - against provide_background_or_context: Any sentence describing how THIS study/report collected data, ran tests, configured instruments, or applied criteria belongs to describe_method_or_procedure, NEVER provide_background_or_context. The present tense does not change this. A cited protocol that this work follows is describe_method_or_procedure; how an earlier study did its own work is background.
  - against report_finding_or_observation: Choose describe_method_or_procedure for what was done (inputs, apparatus, model setup, sample criteria); choose report_finding_or_observation for what was observed or obtained as an output.
  - against explain_mechanism_or_cause: A step of this work given with its reason is still describe_method_or_procedure.
- **Examples:**
  - Each core sample was oven-dried at 105 C for 24 hours before weighing on an analytical balance.
  - The controller reads the tank level once a minute and opens the inlet valve when the level falls below 40%.
  - Following Arden (2016), wind speeds are corrected to a height of 10 m before averaging.
- **Near misses:**
  - Mean dry mass decreased by 6.4% after 24 hours of oven drying. [Reports an observed result -> report_finding_or_observation.]
  - Section 3 outlines the structure of the evaluation chapters. [Pure structural signposting -> provide_background_or_context.]
  - Okafor et al. (2018) interviewed 45 plant operators by telephone. [How an earlier study did its work -> provide_background_or_context.]

### 6. report_finding_or_observation

- **Definition:** Reports what THIS report, study, or author measured, observed, inspected, recorded, estimated, proved, or concluded — including baseline facts and current case measurements of the investigated subject.
- **Question:** Does the sentence report what was measured, observed, inspected, recorded, estimated, proved, or concluded in this investigation (including baseline facts of the investigated case)? (If it compares two named conditions as its main point, use compare_or_contrast; if it gives an explicit causal/mechanistic link for *why*, use explain_mechanism_or_cause.)
- **Rules:**
  - against provide_background_or_context: Statements describing what THIS report/study/author measured, observed, inspected, or recorded belong to report_finding_or_observation, even when stating baseline facts or descriptive counts of the investigated case. A claim this work argues for is report_finding_or_observation; a fact it takes as known, or a result of an earlier study, is background.
  - against explain_mechanism_or_cause: Choose report_finding_or_observation when stating *what* happened, was measured, or was observed without an explicit causal link; choose explain_mechanism_or_cause ONLY when stating an explicit causal or mechanistic link (why/how X produces Y). "Increased", "reduced" or "indicates that" alone is not such a link.
- **Examples:**
  - Across all 42 test rigs, median bearing temperature stabilized at 68.4 C within two hours.
  - Field inspection recorded three corroded flange bolts on the intake manifold of Unit 2.
  - As Figure 6 shows, seepage levels off once the reservoir is less than 30% full.
- **Near misses:**
  - Bearing temperature stabilized because oil viscosity dropped into the laminar regime. [Explicit causal mechanism explaining why -> explain_mechanism_or_cause.]
  - National grid standards require annual thermal inspection of high-voltage flanges. [Standing external regulation outside this study -> provide_background_or_context.]
  - Petrov (2015) measured a 9% loss of strength in similar beams. [Result of an earlier study -> provide_background_or_context.]

### 7. explain_mechanism_or_cause

- **Definition:** Explicitly explains why or how a phenomenon, system behavior, or result occurs via a stated causal or mechanistic link (how/why X produces, drives, or governs Y) — never a bare finding, taxonomic definition, or study limitation.
- **Question:** Does the sentence state an explicit causal or mechanistic link explaining *why* or *how* X produces, drives, or governs Y? (If it merely reports an observation without a causal link -> report_finding_or_observation.)
- **Rules:**
  - against report_finding_or_observation: That a measured outcome changed when an input changed is a finding. Why it changed, or through what process, is explain_mechanism_or_cause.
  - against provide_background_or_context: Explaining how the investigated system behaves or why an outcome occurs belongs to explain_mechanism_or_cause, NEVER provide_background_or_context. This holds for general and cited mechanisms too.
- **Examples:**
  - The sharp pressure drop occurs because dissolved gas nucleates into bubbles as flow accelerates through the nozzle.
  - Filter cake builds up on the screen, which narrows the pores and so raises the pressure needed to push water through.
  - Under incompressible flow conditions, narrowing the channel increases velocity and lowers static wall pressure.
- **Near misses:**
  - Raising the nozzle pressure to 3 bar increased the flow by 18%. [An outcome under a changed input, with no reason given -> report_finding_or_observation.]
  - Because sensor logs were truncated during storms, the model cannot estimate peak surge loads. [Primary purpose is a data-gap limitation -> state_limitation_or_caveat.]
  - Cavitation number is defined as the ratio of local pressure margin to dynamic pressure. [Formal metric definition without a causal link -> define_or_classify.]

### 8. provide_background_or_context

- **Definition:** Strictly reserved for what comes from OUTSIDE this work — earlier studies, historical or regulatory setting, facts this work takes as known — and for sentences that only say what this document, or a part of it, covers or aims at.
- **Question:** (Ask ONLY after checking roles 1-7.) Does the sentence only retell earlier studies, give historical/regulatory setting or a fact taken as known, or say what this document covers or aims at?
- **Rules:**
  - against other: Any coherent prose sentence introducing a topic, citing standing standards, stating framing premises, or signposting sections belongs to provide_background_or_context, NOT other.
  - against roles 1-7: Background is not a default. Before choosing it, name the outside source or known fact, or the part of the document announced.
- **Examples:**
  - Urban district heating networks supply over half of residential space heating in northern Europe.
  - In this section, we review prior sensor-placement heuristics before introducing our optimization model.
  - Earlier surveys by Lindqvist (2014) found leaks in one of every six rural networks.
- **Near misses:**
  - Our audit recorded 14 unplanned transformer trips across the four monitored substations in 2023. [Own-work observation of the investigated case -> report_finding_or_observation.]
  - Thermal expansion widens the rotor clearance and lowers compressor efficiency at high load. [Explains how the investigated system behaves -> explain_mechanism_or_cause.]
  - Because archive records omit rural feeders, this study cannot evaluate off-grid outages. [States a data-gap limitation -> state_limitation_or_caveat.]

### other

ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of roles 1-8. Do NOT default to other for a normal prose sentence. A sentence that leads into a formula, list or table is labelled by what it does.

### Order

1 propose, 2 limitation, 3 compare, 4 define, 5 method, 6 finding, 7 explain, 8 background, then other. This is v3's order, unchanged. Background stays last on purpose.

### Pair table (all 28)

"Order" means: both questions could be answered yes and the earlier role wins.

| Pair | Can overlap? | What decides |
| --- | --- | --- |
| propose / limitation | yes | An action is advised: propose. Only a weakness: limitation. |
| propose / compare | yes | Order: advice to use A rather than B is propose. |
| propose / define | hardly | Giving a name its meaning is define; advising an action is propose. |
| propose / method | yes | "We propose" a method this work builds or tests: method. Advice to others or for later: propose. |
| propose / finding | yes | Order: a conclusion that something should be done is propose. |
| propose / explain | yes | "Should" is propose; why it works is explain. |
| propose / background | yes | This document urges it: propose. A law or standard demands it: background. |
| limitation / compare | yes | Breakdown or scope limit: limitation. Two things side by side: compare. |
| limitation / define | hardly | Order. |
| limitation / method | yes | A weakness is stated: limitation. A choice is only described: method. |
| limitation / finding | yes | It limits a method, tool or claim: limitation. A fault found in the thing studied: finding. |
| limitation / explain | yes | Limits first, also when the cause is named. |
| limitation / background | yes | Limits first, also for earlier work. |
| compare / define | hardly | Order. |
| compare / method | yes | "We compared A with B" without the outcome: method. |
| compare / finding | yes | Two named things side by side: compare. One outcome under a changed setting: finding. |
| compare / explain | yes | Order: a comparison with its reason is compare. |
| compare / background | yes | The author sets the things side by side: compare. Retold from one earlier study: background. |
| define / method | yes | What a name means: define. What was done: method. |
| define / finding | yes | What the classes are: define. How many fell into each: finding. |
| define / explain | yes | Meaning: define. How it works or what it causes: explain. |
| define / background | yes | Explicit definition, from any source: define. General description: background. |
| method / finding | yes | Input and steps: method. Output: finding. |
| method / explain | yes | Reason given for a step of this work: method. |
| method / background | yes | Used in this work, in any tense: method. Only how others worked: background. |
| finding / explain | yes | That it changed: finding. Why or through what: explain. |
| finding / background | yes | This work measured, proved or argues it: finding. Taken as known or retold: background. A pointer does not matter. |
| explain / background | yes | A causal link is stated, from any source: explain. |

### Changes against v3, each with its reason

| # | Change | Reason |
| --- | --- | --- |
| 1 | "(or cited empirical work)" and "(or a cited study's protocol)" deleted | The contradiction; D-117 1(c). |
| 2 | Three rule blocks replaced by three short rules; repeated exclusions cut from questions and pair rules | The same rule stood up to four times. Nothing with its own content was cut except the items below. |
| 3 | Pointer rule; one finding example starts with a figure | 1(c), signpost override. Made general: it holds for every role. |
| 4 | Method covers own model design, equations and assumptions, in any tense, and followed protocols; two past-tense examples replaced | 1(c), pair 2. All three old examples were past tense. |
| 5 | Finding covers "estimated, proved, or concluded"; "a claim this work argues for" | 1(c) (derived results). The second part is mine: argued claims had no home. |
| 6 | Outcome under a changed input is a finding; explain needs why or how | 1(c), pair 3. The old example "This pattern indicates that..." is replaced; the advisory names it as a cause of confusion. |
| 7 | Retold comparison inside one earlier study is background | Follows 1(c). Setting two earlier studies against each other stays compare. |
| 8 | Limitation: "system" becomes "model, tool"; "failure mode" deleted; a fault found in the thing studied is a finding | **Mine, not in 1(c).** Second-largest confusion in MV-78, and it runs both ways, so the wording is unclear. |
| 9 | Limitation of earlier work; explanation and definition from any source | v3 was silent. "Whose work" now matters only for roles 3, 5 and 6. |
| 10 | Propose: a need stated by this document; a duty set by law is background; "we propose" our own method is method | v3 was silent. In MV-78, 38 to 0 one way. |
| 11 | Background: what it contains is named, aims of the document included; "not a default" | Closes the catch-all. Aim sentences had no named home. |
| 12 | Near misses: one swapped in each of roles 2 and 7, one added in each of roles 1, 3, 5 and 6 | Each shows a new rule. |
| 13 | "other": a sentence leading into a formula is not "other" | Gemma used "other" for 56 such definition and method sentences on public text (own count). |

The 1(c) advisory wanted roles 1 to 4 untouched. I depart from that in changes 7 to 10, by single sentences. Arm M in section E shows whether this hurts.

The nine edge cases of D-117 1(c) are **not** used as examples here, on purpose. They serve as a test that the readers follow the rules (section E).

### Signposting: three options

| Option | What it adds beyond the mark `signposting_or_metadiscourse` | Cost |
| --- | --- | --- |
| Ninth role `orient_document` | Only "and the sentence says nothing else". The mark also fires on "Table 2 shows that X fell". | A ninth class for readers, model, page and product. Every detector built on 8 roles changes. Same re-read as any role change. |
| Send it to another named role | Nothing. No other role fits, and "other" is kept for non-prose. | Spoils the role it is sent to. |
| **Keep it in background, with the pointer rule (recommended)** | Nothing new is needed: **role = background AND mark = yes** is the orient label. | None beyond the role re-read. |

Evidence. `orient_document` read 0.653 (MV-71) and 0.684 (MV-73). The derived label reads **0.704** on public text with the present wording (own count). And the split does not cure background: the rest, without signposting, read 0.556 (MV-71), 0.480 (MV-73) and 0.438 (own count). The split moves the easy part out and leaves the hard part. The product can show "orients the reader" from the derived label without a ninth role. The freeze should report the derived label in both arms. Reverse this if the derived label falls below 0.60.

---

## C. One plain sentence for each role

| Role | For a reader who has never seen the scheme |
| --- | --- |
| `propose_or_recommend` | Says what someone should do, choose or study next. |
| `state_limitation_or_caveat` | Says where a method, tool, model or claim stops being valid, complete or reliable. |
| `compare_or_contrast` | Sets two or more named things side by side to show how they agree or differ. |
| `define_or_classify` | Says what a term or symbol means, or which named kinds something is divided into. |
| `describe_method_or_procedure` | Says how this work was done: its data, steps, tools, model design and assumptions. |
| `report_finding_or_observation` | Says what this work measured, observed, proved or concluded. |
| `explain_mechanism_or_cause` | Says why something happens, or through what process. |
| `provide_background_or_context` | Gives what was known before or outside this work, or announces what a part of the document covers. |

---

## D. The two doubtful labels

### define_or_classify: stay, with two sentences added

- It is not a bad label. Same wording: 0.540, 0.588, 0.643, and 0.614 on public text.
- The disagreement is one-way. Gemma calls Qwen's definitions background (23 to 0 in MV-78, 50 to 7 on public text). The definition itself is clear; the default to background is the problem.
- Splitting it failed: `define` 0.557, `classify` 0.327 (MV-71).
- Writers need it: an undefined term is a real fault in a report.
- **If it goes:** its sentences go to background, by mapping, with no new reading. On public text the merged label would read 0.543 and all roles 0.601 (own count). So merging buys nothing, which is one more reason to keep it.
- **What reverses this:** kappa under 0.50 on the fresh sentences of the last wording round.

### epistemic_certainty: go as a trained mark; keep the idea as a word list

- **Agreement on private text looks fine but rests on almost nothing.** 0.693 (MV-71) on 8 agreed cases, interval 0.40 to 0.93. 0.713 (MV-73) on 5 agreed cases, interval 0.40 to 1.00. The public 0.46 belongs to the old wording and says nothing about the new one.
- **Too rare to train.** 13 agreed cases in about 2,400 sentences is 0.5 %. A full re-read of 6,037 rows would give about 33 positives. MV-122 had 53, and that head scored about 0.46 in-domain and 0.22 on public text (with the old labels).
- **The strict wording is not stable.** Two framings to one judge gave 15 and 49 yes; kappa 0.43 (OOD-05). 4 yes in 475 (OOD-02).
- **It is a word test by definition** ("an explicit word or phrase"). A list does that exactly, can be explained to a writer, and needs no training.

**The list rule.** Yes if the sentence holds one of: conclusively, undoubtedly, unmistakably, indisputably, irrefutably, definitively, beyond doubt, without doubt, strongly confirm(s), clearly + (show, demonstrate, establish, confirm, prove). No if "not", "cannot" or "far from" stands in the three words before it. **Bare "must" and "shall" are not on the list.** It is a flag outside the scheme, not a label.

**If the operator keeps the mark**, use this one wording for every row:

- *Definition:* Contains an explicit word or phrase that raises the author's own certainty about a claim above a plain statement ("clearly shows", "conclusively", "undoubtedly", "unmistakably", "definitely", "beyond doubt", "strongly confirms").
- *Question:* Does the sentence contain such a word or phrase about the truth of a claim?
- *No:* A bare "must" or "shall" is ALWAYS no, whatever it means: a duty, a requirement, a mathematical condition or an inference ("the leak must have started earlier"). Also no: size words ("sharply"), value words ("highly effective"), "clearly visible", a plain proof, a denied booster ("does not conclusively show"), "of course ..., but", and certainty that belongs to someone else. When in doubt, no.

Then all 6,037 training rows are read again for this mark, MV-73's included, because this text differs from theirs. Masking the must/shall cases alone would not be enough: it repairs agreed yes rows only, not the rest of the old wording.

**What reverses "go".** On the cue sentences of section E: the two readers agree at 0.60 or more (lower end at least 0.50) with at least 30 agreed yes, **and** the list rule agrees with their shared answer at less than 0.80. Only then does a model add something that the list does not.

### Note on the seven marks

**D-134:** five stay word for word. `cites_source` and `comparative_or_contrastive` are read with their present wording and one candidate beside it; the present wording is the default.

As received: they stay word for word. But `hedged` and `evaluative` name `boosted` and `scope_or_limitation` in their text, which are no longer labels. Leave the reader prompts as they are: each mark is asked alone, so it does no harm. On the operator's page, add one line: "boosted = older name for strong-certainty wording; not a label."

Also, they are not equally firm. Between the two readers `cites_source` read 0.520 and `comparative_or_contrastive` 0.592 in MV-78, and the page should not call all seven equally firm. (D-134: the received text said that the ruling fixes them and changed nothing; the two now have a candidate.)

---

## E. The test

### Three arms, roles only

| Arm | Wording |
| --- | --- |
| **P** | Present v3, byte for byte |
| **M** | v3 with the two contradicting clauses deleted, nothing else |
| **C** | Section B |

Verdict: C against P. M is the safety net. MV-71 changed everything at once and nobody could tell what hurt. M also guarantees that a consistent wording exists at the end.

### Sentences

| Stratum | Round 1 | Round 2 (fresh) |
| --- | --- | --- |
| New public documents, none of OOD-01's 40; its mix (30 arXiv under CC BY or CC BY-SA, 10 Gutenberg) | 40 documents, 60 sentences each: 2,400 | 40 other documents: 2,400 |
| Private discovery sections no closed slice has read | up to 110 a document, at most 9 documents: about 900 | about 900 other sentences |
| Certainty cues (only for `epistemic_certainty`) | all list hits in the new public documents, up to 300, plus 300 others | none |

- Fetch 80 public documents once, with OOD-01's fetch code. Split 40/40 by seed before anyone reads them. The fetch and licence check are real work for the lane.
- Private text is enough in sentences but not in documents. MV-78's freeze note counted 8,553 unread sentences and used 2,404, which leaves about 6,149; four documents hold most of them. I found no later labelled slice, but the freeze must check this by code. Rounds 1 and 2 would share private documents, not sentences.
- Gutenberg essays are far from technical reports. Report arXiv, Gutenberg and private separately as well as pooled.

### Fairness

Same sentences, same stretches, same chunks of at most 10, same two readers, same cards, temperature 0, same token limits. Each request stands alone. For each chunk, the order of the three arms is drawn by seed, balanced over the six orders. A sentence counts only if both readers answered it in all arms; at least 95 % must. Read 10 % twice in each arm.

Machine time is small. MV-78 averaged 1.7 s a job for Qwen and 0.5 s for Gemma. One round is about 1,700 role jobs a reader (about 1,100 for the three arms with repeats, about 600 for CSAbstruct). Role prompts are the longest, so expect one to a few hours for Qwen, less for Gemma.

### Measures

- Overall kappa; for each role kappa, share by reader, and counts for both / only Gemma / only Qwen.
- The difference C minus P on the same sentences.
- Intervals: 2,000 draws of whole documents within each source, both arms on the same draw.
- Confusion pairs, both directions, for each 1,000 sentences: background against each of the other seven; limitation/finding; explain/finding; compare/finding; define/method.
- The derived orient label (section B).

### Guard against agreement bought by collapse

The guard trips if, under C, any of these holds:

- a role other than background falls below half of its mean share under P;
- any role is above 45 % for either reader, or "other" above 5 % on average;
- the spread of roles (exp of the entropy of the shares) falls by more than 10 % for either reader.

### Guard against both readers being wrong together

1. **Human labels that already exist: CSAbstruct** (`docs/discovery/public-roles-r313.md`; files in `output/public/csabstruct/`). Computer-science abstracts, each sentence labelled by crowd workers. Use the `dev` split: 295 abstracts, 2,026 sentences. An earlier test of a linear probe used it; no language-model reading of it is on record. Both readers read it in arms P and C, with the whole abstract as context. Map background to background, method to method, and finding, compare or explain to result. Score the 1,715 sentences whose human label is background, method or result; any other role counts as a miss. Report objective and other separately. **The guard trips if either reader's share of human-matching answers falls by more than 0.03, or if the interval of its change lies wholly below 0.**
2. **Rule check:** D-117's nine synthetic edge cases plus three new synthetic sentences for each of the 25 pairs that can overlap, written by a model that is neither reader. Each reader must get 85 % right. This comes first and costs minutes.

**What they cannot show.** CSAbstruct has abstracts, not reports; five coarse labels without published definitions; crowd workers who agreed 75 % of the time; and the readers may have seen it in training. It says nothing about propose, limitation, define, or explain against finding. The rule check shows that a rule is followed, not that it is right. Only a person can show that, and the 15-minute page is a touchpoint, not proof.

---

## F. The pass bar

**Overall: C passes if all four hold.**

| # | Bar |
| --- | --- |
| O1 | Overall role kappa under C at least **0.60**, pooled |
| O2 | Lower end of the interval of C minus P above **-0.02** |
| O3 | No guard of section E trips |
| O4 | Valid run: 95 % answered, each reader repeats itself on at least 90 % of roles |

C does not have to beat P clearly. It repairs a contradiction, so "not worse" is the right test.

**For each label:**

| State | Rule |
| --- | --- |
| Pass | kappa at least 0.60 and lower end at least 0.50 |
| Weak | kappa at least 0.50, but not a pass |
| Fail | kappa below 0.50 |

**When an interval straddles a bar:** the point value decides the state, the interval decides the words. An interval that crosses 0.60 is reported as "about 0.60, not certain". No re-run to escape a straddle.

**How likely.** I simulated the bars on OOD-01's stored public counts (49 documents, 67 sentences each, 30 % of sentences with one answer redrawn). The unknown is how much of Gemma's one-way background excess the wording repairs.

| Repaired share | Overall kappa | O1 and O2 met | Background | Background passes | Define passes | Finding passes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 % | 0.598 | 0.32 | 0.51 | 0.00 | 0.63 | 0.39 |
| 15 % | 0.622 | 0.95 | 0.56 | 0.06 | 0.85 | 0.63 |
| 25 % | 0.639 | 1.00 | 0.60 | 0.45 | 0.93 | 0.78 |
| 40 % | 0.660 | 1.00 | 0.65 | 0.97 | 0.97 | 0.85 |

The simulation leaves out that a rewording can do harm, as MV-71 did. My own judgment, allowing for that: **overall about 3 in 4; background pass about 1 in 4; define about 2 in 3; finding about 1 in 2.** The half-width of the overall difference would be about 0.02. Differences smaller than that cannot be seen.

---

## G. Stopping rule

**Round 1** reads P, M and C. **Round 2** runs only if one of these holds: C misses the overall bar; a label fails; a role falls by more than 0.05 against P with its whole interval below 0; or background or define is weak and one confusion pair holds at least a quarter of its disagreements. Expect round 2 to be needed.

**Round 2** may change only the sentences tied to the named pair. A role that fell goes back to its arm M text. The new wording, C2, is read on the fresh sentences with P and with the best wording of round 1 (C if it passed overall, else M).

**Which wording is frozen:**

| Outcome | Frozen |
| --- | --- |
| Round 1: C passes and nothing triggers round 2 | C |
| Round 2: C2 passes overall, is not worse than the best of round 1 (lower end above -0.02), and is higher on the label it was made for | C2 |
| Round 2: C2 does not, and C passed in round 1 | C |
| Neither C nor C2 ever passed overall | M |
| Run invalid | Repair the run and repeat it on the same sentences; that is not a wording round |

P is never frozen: it contradicts itself. There is no third round without the operator.

**A label that is not a pass on the last sentences read:**

| Label | Weak (0.50 to 0.60) | Fail (below 0.50) |
| --- | --- | --- |
| `define_or_classify` | kept, shown as weak | merged into background, by mapping |
| `compare_or_contrast` | kept, shown as weak | merged into finding; the mark `comparative_or_contrastive` still shows it |
| `explain_mechanism_or_cause` | kept, shown as weak | merged into finding; the mark `causal_or_explanatory` still shows it |
| `state_limitation_or_caveat`, `propose_or_recommend`, `describe_method_or_procedure`, `report_finding_or_observation` | kept, shown as weak | kept, shown as weak; the product raises no flag from it alone |
| `provide_background_or_context` | kept, shown as weak | the same; it is the remainder and cannot be dropped |
| `epistemic_certainty` | dropped as a mark, word list used, unless all three conditions of section D hold | the same |

Merges are done on stored answers, so they need no third reading. Then the 15-minute page is built, and the scheme is frozen by decision.

---

## H. What has to be read and trained again

| Change | Read again | Train again | Keep |
| --- | --- | --- | --- |
| **Any role wording (C, C2 or M)** | Roles of **all** 6,037 discovery rows. The readers see one prompt with all roles, so one changed sentence can move any answer. Also OOD-01's 3,360 evaluation sentences. | MV-84's fold models (they carry the calibration), then the MV-122 checkpoint and its calibration | The labels of the seven marks |
| A merge by mapping | Nothing more | The role head, with the same run | Everything else |
| `epistemic_certainty` dropped | Nothing | Leave the head out at the next training. Until then, hide its output. | The other heads |
| `epistemic_certainty` kept | This mark on all 6,037 rows | Its head | |
| Seven marks | Nothing in principle. **One check:** MV-73's 1,201 rows read `quantified` with MV-71's wording (`docs/discovery/d112-v4-hybrid-scheme-r313.md`). Compare all seven prompts byte for byte and re-read what differs. | With the same run | |

- **This mends an older fault too.** The discovery roles were read under three wordings (D-126). One re-read gives one wording.
- **OOD-05 top-up.** Its 639 labels came from a cloud judge under a third wording. They match 1(c), but not section B in full (limitation, propose and argued claims differ). Do not mix them in. Read its 837 candidates again with both local readers under the final wording and keep what they agree on. The text is public and it costs nothing. The limits stay: cue-enriched, and OOD-01 sections are exposed as context.
- **MV-126** answers for the old labels only (D-132). Do not carry its verdict over.
- **MV-123's** reference must be built with the final wording (D-132 already holds it).
- **Detectors built on MV-84's roles** (placement, missing move) describe the old labels. Keep their records; re-run only what the product will use.
- Machine time for the role re-read: at MV-78's average job speed about 25 minutes for Qwen. Role prompts are longer than average, so it may take a few times that.

---

## I. The three weakest points

1. **The two readers share my wording's blind spots.** If a rule is plain but wrong for writers, both follow it and kappa rises. CSAbstruct covers three of the eight roles, on abstracts. For the rest there is no check without a person.
2. **"Argued for" against "taken as known" needs judgment.** It is the biggest gap in v3, and my rule for it is the least mechanical one in section B. In essay prose it may not help at all. Likewise, the same fact written as "A was lower than B" and as "lowering A cut B" gets two roles.
3. **Changes 8 to 10 touch roles that were passing.** The evidence for them is counts and public examples, not a test. MV-71 and MV-73 both show that a sensible rewording can lose agreement on fresh text (`compare`: 0.763, then 0.524). Arm M limits the damage but cannot say which single sentence caused it.

---

## J. Every proposal of D-114 and D-117 about roles and marks

Short paths: **[71]** `docs/discovery/d114-atomic-scheme-results-r313.md`; **[71s]** `experiments/d114_atomic_scheme.py`; **[73]** `docs/discovery/d112-v4-hybrid-scheme-r313.md`; **[78]** `docs/discovery/d112-v3-scale-batch-results-r313.md`; **[117]** `docs/discovery/d117-carbon-rubric-advisory-r313.md`; **[O2]** `docs/discovery/d117-ood02-deepseek-tiebreaker-results-r313.md`; **[O2p]** `experiments/d117_ood02_deepseek_tiebreaker.py`; **[O5]** `docs/discovery/d119-ood05-public-topup-self-consistency-results-r313.md`; **[122]** `docs/discovery/d119-mv122-production-checkpoint-results-r313.md`.

"Applied in MV-73's rows" means 1,201 of the 6,037 training rows, rolled up to v3 names.

### D-114: roles ([71s])

| Proposal | Status | Where and figure |
| --- | --- | --- |
| Split propose into `recommend` + `propose` | tested, rejected | [71]: parent 0.744 to 0.636; `recommend` 0.530 |
| Split limitation into `state_limitation` + `state_caveat`, defect first | tested, rejected | [71]: `state_caveat` -0.003; parent -0.206 |
| Rename and tighten `compare` | tested, rejected | [71] 0.763, but [73] 0.524 on fresh text. Applied in MV-73's rows |
| Split `define` + `classify` | tested, rejected | [71]: 0.557 and 0.327; parent -0.022 |
| `describe_method` (rename, own work only) | tested, rejected as reworded | [71]: -0.064. Dropping the cited-protocol clause: **open, adopt** (change 1) |
| `report_finding` (rename, cited-work clause removed) | tested, rejected as reworded | [71]: -0.042, interval crosses 0. Removing the clause: **open, adopt** (change 1) |
| `explain_cause` (rename) | tested, rejected | [71]: -0.051 |
| Split off `orient_document` | tested; scheme rejected, split itself undecided | [71] 0.653, [73] 0.684. Applied in MV-73's rows. **Open: do not adopt**, use the derived label (section B) |
| `provide_background` as the rest | tested, weak | [71] 0.556, [73] 0.480 |
| Pointer rule: a table cited with a result is a finding | tested inside the split only | [71s], [73]. **Open, adopt** (change 3) |

### D-114: marks ([71s])

| Proposal | Status | Where and figure |
| --- | --- | --- |
| `boosted` becomes `epistemic_certainty`, without "must" | name applied, wording only in MV-73's rows | [71] 0.693, [73] 0.713; [122]: 80.1 % of rows carry the old wording. **Open: drop the mark** (section D) |
| Split `scope_bounded` + `flags_limitation` | tested, rejected | [71] 0.443 and 0.576; [73] 0.272 and 0.597. The parent mark is dropped ([122]) |
| Tighter `evaluative` | tested, rejected | [71]: -0.072, interval below 0 |
| New `hedged` text | tested, rejected | [71]: -0.058, interval below 0 |
| New `quantified` text | applied in MV-73's rows only | [71] +0.046, [73] 0.867; but the v3 text read 0.868 in [78]. Not needed |
| New `cites_source` text | tested, no gain; **D-134: another candidate is open** | [71]: -0.019 |
| Rename `comparative`, `causal`, `signposting` | tested, no clear difference | [71]: -0.011, +0.016, +0.013. Not adopted. **D-134:** another candidate for `comparative_or_contrastive` is open; the other two keep the v3 text |

### D-117 ([117])

| Proposal | Status | Where and figure |
| --- | --- | --- |
| 1(a) Drop `scope_or_limitation` | applied | [122] (8 marks). The check in [O2] was blocked (`invalid_run`) |
| 1(a) Alternative: replace it with `flags_limitation` | undecided in [O2], not taken | [71] 0.576, [73] 0.597 |
| 1(b) Name `epistemic_certainty` | applied | [122] |
| 1(b) Stricter definition with six exclusions | cloud prompts only | [O2p]; [O2] 4 yes in 475; [O5] masked, kappa 0.432. Never read by the local readers. **Open: do not adopt as a mark** |
| 1(b) Mask agreed yes rows that rest on bare "must" or "shall" | **not applied** | [122] says so. **Open:** falls away if the mark goes; replaced by a full re-read if it stays |
| 1(c) Delete both contradicting clauses | cloud prompts only | [O2p], [O5]. **Open, adopt** (change 1) |
| 1(c) Pair 1: own results, theorems, pointer override | cloud prompts only | [O2p], [O5]. **Open, adopt** (changes 3, 5) |
| 1(c) Pair 2: present tense, own model, adopted protocol | cloud prompts only | [O2p], [O5]. **Open, adopt** (change 4) |
| 1(c) Pair 3: input-output against mechanism | cloud prompts only | [O2p], [O5]. **Open, adopt** (change 6) |
| Nine synthetic edge cases | used as the cloud smoke test | [O2p]; 9 of 9 right in [O2]. **Open, adopt** as the rule check |
| Keep the role names and roles 1 to 4 intact | applied so far | v3 text still in use. **Open:** names kept; single sentences added (changes 7 to 10) |
| Keep the seven marks word for word | applied, except in MV-73's rows; **D-134: holds for five, two have a candidate** | [73]; section H names the check |
| Half weight or soft labels for borderline sentences | not applied as far as I found | 459 of 639 flagged in [O5]. **Open:** not part of the wording; leave it for the training row |
| 120 fresh public documents for the top-up | not applied | `docs/discovery/d119-ood05-public-topup-self-consistency-r313.md`: the OOD-01 pool was used instead |
| No mark loss for the seven marks on public rows | applied in effect | [O5]: the set holds no mark label |
