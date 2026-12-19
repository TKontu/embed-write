# MV-127 Step 1: the definition round, frozen before any reading

- **Status:** frozen, waiting for its D-034 audit. No reader model was asked, no GPU was used, nothing was trained, `$0.00`.
- **What it is:** everything Step 2 needs: three wordings of the eight roles, the sentences, the guards, the bars and the one rule that says which wording is frozen. LLM-built and provisional. No expert and no operator judged a label or a sentence.
- **Frozen three times, each time before any reading.** The first freeze is commit `3edc286b`. Planner Amendment 1 (D-134) added one candidate wording for two marks, `cites_source` and `comparative_or_contrastive`: their prompts, a check, a rule and the jobs. Planner Amendment 2 (D-140, after the D-034 audit) changed no prompt and no sentence. It gives an invalid reading an end (section 9), adds a bar on the nine 1(c) cases for C, and closes the audit's smaller findings. Nothing was drawn again: all eight private files are byte-identical to the earlier freezes, and `freeze` refuses otherwise.
- **Row, rulings:** MV-127; D-132, D-133, D-134, D-140, D-034. **Code:** `experiments/d132_definition_round.py` (caller: its own command line; not wired into the product by design). **Tests:** `tests/test_d132_definition_round.py`. **Record:** `experiments/preregistration/d132_definition_round.json`, sha256 `c1a63c2930742fe3afa0a8d969a8b8034071a212e56b80bd6e73548bb7e82f66`. **Advice:** `docs/discovery/mv127-wording-advice-r313.md`.
- `test_half` was not opened. The guard compares document ids only: 29 locked documents checked, 0 in the sample.

## 1. What was measured differently from the packet and the advice

1. **Unread private text is much smaller than stated.** The advice expects about 900 sentences a round from at most 9 documents. MV-78's own exclusions leave 4,620 sentences in 3 documents once whole sections are counted, and other stored files name more of those sections (they were read in the zone rows or stand in another slice). What nothing stored has read: **3,173 sentences in 313 sections of 3 documents** (1,691, 1,449, 33). With at most 110 sentences a document, a round gets about 229. So the private figure of Step 2 rests on 3 documents and its interval is close to worthless. It is reported, and no bar for the roles uses it alone. The rule for the two mark candidates does use its point (D-134, section 6).
2. **MV-73 read four marks with another prompt, not one.** See section 6.
3. **Section B of the advice contradicts itself in places.** 17 corrections, each with its reason, in section 3.
4. **The seven marks are not all strong** (D-134). See section 6.

## 2. The three arms

| Arm | Wording |
| --- | --- |
| **P** | the present v3 wording, byte for byte (a test compares the whole prompt) |
| **M** | v3 without the two contradicting clauses, with the three tie-breakers of D-117 section 1(c), nothing else |
| **C** | section B of the advice, with the corrections below |

Eight roles, same names, same order, in every arm. `orient` is a derived label (background and `signposting_or_metadiscourse` = yes), reported for every arm.

### P to M

```diff
--- P
+++ M
@@ -10,2 +10,2 @@
-- describe_method_or_procedure: Describes how THIS report, study, or author (or a cited study's protocol) collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests — never general domain background.
-- report_finding_or_observation: Reports what THIS report, study, or author (or cited empirical work) measured, observed, inspected, recorded, or estimated — including baseline facts and current case measurements of the investigated subject.
+- describe_method_or_procedure: Describes how THIS report, study, or author collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests — never general domain background.
+- report_finding_or_observation: Reports what THIS report, study, or author measured, observed, inspected, recorded, or estimated — including baseline facts and current case measurements of the investigated subject.
@@ -33 +33 @@
-5. Does the sentence describe a concrete step, tool, instrument configuration, sample selection, criterion, experimental setup, or analytical procedure carried out in this investigation (or a cited study's protocol)? (Own-work procedure -> ALWAYS describe_method_or_procedure, NOT provide_background_or_context; if it reports the empirical outcome of that procedure, use report_finding_or_observation.) Then describe_method_or_procedure.
+5. Does the sentence describe a concrete step, tool, instrument configuration, sample selection, criterion, experimental setup, or analytical procedure carried out in this investigation? (Own-work procedure -> ALWAYS describe_method_or_procedure, NOT provide_background_or_context; if it reports the empirical outcome of that procedure, use report_finding_or_observation.) Then describe_method_or_procedure.
@@ -54,0 +55 @@
+- describe_method_or_procedure vs provide_background_or_context: PRESENT-WORK FORMULATION & ADOPTED-PROTOCOL RULE: Summarizing how an external author ran their past study solely as related-work review belongs to provide_background_or_context. Any sentence specifying the architecture, loss/objective equation, estimator, proof strategy, simulation setup, corpus preprocessing, or cited protocol used/adopted in the present work belongs to describe_method_or_procedure, regardless of present vs. past tense.
@@ -58,0 +60 @@
+- report_finding_or_observation vs provide_background_or_context: PRESENT-WORK EVIDENCE & SIGNPOST-OVERRIDE RULE: Empirical findings of external prior studies cited as literature background belong strictly to provide_background_or_context (unless explicitly juxtaposed against the present work's result -> compare_or_contrast). Any empirical measurement, ablation result, statistical estimate, formal/theoretical result derived in this work, or direct observational/archival fact established about this work's focal subject belongs to report_finding_or_observation, even in third-person prose without "we/our". A figure/table/section pointer is report_finding_or_observation whenever it states an actual result or pattern; use provide_background_or_context ONLY for content-free navigation announcing what topic a section or table covers without stating the result.
@@ -62,0 +65 @@
+- explain_mechanism_or_cause vs report_finding_or_observation: MEDIATING-MECHANISM VS. INPUT-OUTPUT OBSERVATION RULE: Reporting what happened to an observed metric when an input, hyperparameter, condition, or covariate changed is report_finding_or_observation; transitive change verbs ("increased", "reduced", "improved", "yielded") or inferential verbs ("indicates that <state>") alone do NOT make a sentence a causal explanation. Reserve explain_mechanism_or_cause strictly for sentences that explain WHY an outcome occurs or THROUGH WHAT mediating physical, algorithmic, institutional, or structural process X generates Y, or for general mechanistic laws explaining how internal components interact to produce system behavior.
```

### P to C

```diff
--- P
+++ C
@@ -7 +7 @@
-- state_limitation_or_caveat: States a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of an analysis, system, method, or claim — even if it mentions a cause or background factor.
+- state_limitation_or_caveat: States a constraint, caveat, boundary condition, missing data, methodological weakness, breakdown/invalidity, or scope restriction of an analysis, method, model, tool, or claim — even if it mentions a cause or background factor.
@@ -10,2 +10,2 @@
-- describe_method_or_procedure: Describes how THIS report, study, or author (or a cited study's protocol) collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests — never general domain background.
-- report_finding_or_observation: Reports what THIS report, study, or author (or cited empirical work) measured, observed, inspected, recorded, or estimated — including baseline facts and current case measurements of the investigated subject.
+- describe_method_or_procedure: Describes how THIS report, study, or author collected data, sampled, filtered, modeled, configured instruments, applied criteria, or ran tests, including the design, equations and assumptions of its own model.
+- report_finding_or_observation: Reports what THIS report, study, or author measured, observed, inspected, recorded, estimated, proved, or concluded — including baseline facts and current case measurements of the investigated subject.
@@ -13,2 +13,2 @@
-- provide_background_or_context: Strictly reserved for external prior literature, historical or regulatory setting, pure scene-setting BEFORE/OUTSIDE the present investigation, or document signposting — never own findings, own methods, system mechanisms, or limitations.
-- other: ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of roles 1-8. Do NOT default to other for a normal prose sentence: pick the closest of roles 1-8 using the Limitation-Priority, Own-Work, Background-Exclusion & Causal-Link, and contrastive boundary rules below.
+- provide_background_or_context: Strictly reserved for what comes from OUTSIDE this work — earlier studies, historical or regulatory setting, facts this work takes as known — and for sentences that only say what this document, or a part of it, covers or aims at.
+- other: ONLY for non-prose fragments, bare headings, captions, or formulas that perform none of roles 1-8. Do NOT default to other for a normal prose sentence: if no question is answered yes, take the role whose question comes closest. A sentence that leads into a formula, list or table is labelled by what it does.
@@ -16,2 +16,5 @@
-Limitation-Priority Rule (CRITICAL — apply BEFORE roles 7 or 8):
-Any sentence whose primary rhetorical purpose is to state a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of the analysis, system, or claim MUST be labelled state_limitation_or_caveat even if it mentions a cause, mechanism, or background factor. Do NOT route caveats or weaknesses into explain_mechanism_or_cause or provide_background_or_context.
+How to label:
+Read the sentence in its section. Ask the eight questions in order. Take the FIRST role whose question is answered yes. Where a boundary rule below names the case, that rule decides, also against the order.
+1. Limits before causes, results and background. A sentence that mainly states a limit is state_limitation_or_caveat, even if it also names a cause, a result or a background fact. If it also advises an action, it is propose_or_recommend.
+2. Whose work. Advice, results, comparisons and methods of this work are propose_or_recommend, report_finding_or_observation, compare_or_contrast and describe_method_or_procedure. Those of earlier studies, when only retold, are provide_background_or_context. For limits, definitions and explanations it does not matter whose they are.
+3. Pointers. "Table 2 shows", "in Section 4" or "Figure 3" never decides the role. Label what the sentence says besides the pointer. If it only says what a part of the document covers, it is provide_background_or_context.
@@ -19,4 +22,10 @@
-Own-Work vs Prior/General-Knowledge Decision Rule (CRITICAL — apply before picking roles 5, 6, or 8):
-(a) Own findings/observations -> report_finding_or_observation: Any statement describing what THIS report, study, audit, or author measured, observed, inspected, calculated, or recorded belongs to report_finding_or_observation (NOT provide_background_or_context), even when stating baseline facts, current system conditions, or descriptive counts of the investigated case.
-(b) Own methods/procedures -> describe_method_or_procedure: Any statement describing how THIS report, study, or author collected data, ran tests, configured instruments, selected samples, or applied criteria belongs to describe_method_or_procedure (NOT provide_background_or_context or report_finding_or_observation).
-(c) Prior/general knowledge -> provide_background_or_context: Strictly reserved for prior literature, standing regulations or standards, general domain background, historical context established OUTSIDE the present investigation/analysis, document signposting, or explicit framing/background premises.
+Questions (ask in order 1..8):
+1. Does the sentence explicitly advise, urge, or propose an action, decision, design change, or future study rather than merely describing what happened or why? (If it only diagnoses a limitation without prescribing an action, use state_limitation_or_caveat. Introducing a method that this work itself builds, also with "we propose", is describe_method_or_procedure.) Then propose_or_recommend.
+2. Is the primary rhetorical purpose of the sentence to state a constraint, caveat, boundary condition, missing data, methodological weakness, breakdown/invalidity, or scope restriction of an analysis, method, model, tool, or claim? (If YES -> ALWAYS state_limitation_or_caveat, even if it mentions a cause or background factor. A fault or poor result that was measured is report_finding_or_observation.) Then state_limitation_or_caveat.
+3. Is the primary function of the sentence to place two or more named entities, conditions, time periods, alternative views, or prior claims/studies side by side in similarity, difference, or contradiction? (If it reports a single condition's outcome without an explicit comparator, or how one outcome changed, use report_finding_or_observation. If it only says that a comparison was made, use describe_method_or_procedure.) Then compare_or_contrast.
+4. Does the sentence formally specify what a term/metric means, how a variable is defined, or which named classes/types a phenomenon is divided into? (If it explains why or how one factor causes/produces another, use explain_mechanism_or_cause; if it describes procedural steps taken in the study, use describe_method_or_procedure.) Then define_or_classify.
+5. Does the sentence describe a concrete step, tool, instrument configuration, sample selection, criterion, experimental setup, model design, assumption, or analytical procedure carried out in this investigation? (If it reports the empirical outcome of that procedure, use report_finding_or_observation.) Then describe_method_or_procedure.
+6. Does the sentence report what was measured, observed, inspected, recorded, estimated, proved, or concluded in this investigation (including baseline facts of the investigated case)? (If it compares two named conditions as its main point, use compare_or_contrast; if it gives an explicit causal/mechanistic link for *why*, use explain_mechanism_or_cause.) Then report_finding_or_observation.
+7. Does the sentence state an explicit causal or mechanistic link explaining *why* or *how* X produces, drives, or governs Y? (If it merely reports an observation without a causal link -> report_finding_or_observation.) Then explain_mechanism_or_cause.
+8. (Ask ONLY after checking roles 1-7.) Does the sentence only retell earlier studies, give historical/regulatory setting or a fact taken as known, or say what this document covers or aims at? Then provide_background_or_context.
+9. Otherwise: other.
@@ -24,16 +33 @@
-Background-Exclusion & Causal-Link Rule (CRITICAL — separates roles 4, 6, 7, and 8):
-(a) Background-Exclusion: provide_background_or_context is strictly for external prior literature, historical/regulatory setting, or pure scene-setting BEFORE/OUTSIDE the present investigation — NEVER for explaining how the investigated system behaves (explain_mechanism_or_cause) or reporting facts/measurements of the investigated case (report_finding_or_observation).
-(b) Causal-Link: explain_mechanism_or_cause requires an explicit causal or mechanistic link (why or how X produces, drives, or governs Y), NOT mere description of an empirical finding (report_finding_or_observation) and NOT a formal term/metric definition or taxonomic classification (define_or_classify).
-
-Decision procedure (ask in order 1..N; take the FIRST role whose binary test is answered yes):
-1. Does the sentence explicitly advise, urge, or propose an action, decision, design change, or future study rather than merely describing what happened or why? (If it only diagnoses a limitation without prescribing an action, use state_limitation_or_caveat.) Then propose_or_recommend.
-2. LIMITATION-PRIORITY TEST: Is the primary rhetorical purpose of the sentence to state a constraint, caveat, boundary condition, missing data, methodological weakness, failure mode, breakdown/invalidity, or scope restriction of the analysis, system, or claim? (If YES -> ALWAYS state_limitation_or_caveat, even if it mentions a cause or background factor; do NOT route into explain_mechanism_or_cause or provide_background_or_context.) Then state_limitation_or_caveat.
-3. Is the primary function of the sentence to place two or more named entities, conditions, time periods, alternative views, or prior claims/studies side by side in similarity, difference, or contradiction? (If it reports a single condition's outcome without an explicit comparator, use report_finding_or_observation; if it states a failure mode or invalidity of a model/method without a side-by-side comparator, use state_limitation_or_caveat.) Then compare_or_contrast.
-4. Does the sentence formally specify what a term/metric means, how a variable is defined, or which named classes/types a phenomenon is divided into? (If it explains why or how one factor causes/produces another, use explain_mechanism_or_cause; if it describes procedural steps taken in the study, use describe_method_or_procedure.) Then define_or_classify.
-5. Does the sentence describe a concrete step, tool, instrument configuration, sample selection, criterion, experimental setup, or analytical procedure carried out in this investigation (or a cited study's protocol)? (Own-work procedure -> ALWAYS describe_method_or_procedure, NOT provide_background_or_context; if it reports the empirical outcome of that procedure, use report_finding_or_observation.) Then describe_method_or_procedure.
-6. Does the sentence report what was measured, observed, inspected, recorded, or estimated empirically in this investigation (including baseline facts of the investigated case)? (Own-work observation -> ALWAYS report_finding_or_observation, NOT provide_background_or_context; if it compares two named conditions as its main point, use compare_or_contrast; if it gives an explicit causal/mechanistic link for *why*, use explain_mechanism_or_cause.) Then report_finding_or_observation.
-7. CAUSAL-LINK TEST: Does the sentence state an explicit causal or mechanistic link explaining *why* or *how* X produces, drives, or governs Y in the investigated system or phenomenon? (If it states a caveat/failure/limitation -> state_limitation_or_caveat; if it merely reports an observation without a causal link -> report_finding_or_observation; if it formally defines a term or class -> define_or_classify.) Then explain_mechanism_or_cause.
-8. BACKGROUND-EXCLUSION TEST (ask ONLY after checking roles 1-7): Does the sentence strictly provide external prior literature, historical/regulatory setting, pure scene-setting BEFORE/OUTSIDE the present investigation, or document signposting? (NEVER use for limitations -> state_limitation_or_caveat; NEVER use for system mechanisms -> explain_mechanism_or_cause; NEVER use for THIS study's measurements -> report_finding_or_observation or methods -> describe_method_or_procedure.) Then provide_background_or_context.
-9. Otherwise: other. IMPORTANT: Do NOT default to other for ordinary prose sentences; use provide_background_or_context for external background/signposting and other ONLY for non-prose fragments or genuinely unclassifiable items.
-
-Contrastive boundary rules for close pairs:
+Boundary rules for close pairs:
@@ -42,11 +36,14 @@
-- propose_or_recommend vs provide_background_or_context: An actionable recommendation issued by this report belongs to propose_or_recommend, NOT provide_background_or_context.
-- state_limitation_or_caveat vs explain_mechanism_or_cause: LIMITATION-PRIORITY RULE: When a sentence explains why a method failed, cannot generalize, breaks down, or has a caveat/data gap, its primary rhetorical purpose is flagging a limitation -> state_limitation_or_caveat, NOT explain_mechanism_or_cause.
-- state_limitation_or_caveat vs provide_background_or_context: LIMITATION-PRIORITY RULE: A caveat, boundary condition, data gap, or weakness restricting the validity or scope of the analysis/system/claim belongs to state_limitation_or_caveat, NEVER provide_background_or_context.
-- state_limitation_or_caveat vs compare_or_contrast: Choose state_limitation_or_caveat when noting a failure mode, breakdown, invalidity, or scope restriction; choose compare_or_contrast when explicitly contrasting or challenging an alternative view or prior claim side by side.
-- state_limitation_or_caveat vs report_finding_or_observation: If the sentence primarily warns that a result cannot be generalized, has missing data, or failed to converge due to sample/design limits, choose state_limitation_or_caveat.
-- compare_or_contrast vs report_finding_or_observation: Choose compare_or_contrast whenever the sentence's main point is an explicit comparison, contrast, or challenge between two or more named groups, baselines, views, or prior studies; choose report_finding_or_observation for a standalone measurement or trend of one group.
-- compare_or_contrast vs state_limitation_or_caveat: Choose compare_or_contrast when contrasting or challenging an alternative view or prior claim against current evidence; choose state_limitation_or_caveat when flagging a breakdown, failure mode, or scope restriction.
-- define_or_classify vs explain_mechanism_or_cause: STRICT BOUNDARY: Choose define_or_classify ONLY for formal definitions ("is defined as", "refers to", "denotes") or taxonomy/category membership ("falls into three classes", "is classified as"). Choose explain_mechanism_or_cause whenever the sentence explains how/why a component works or what causal effect it produces.
-- define_or_classify vs describe_method_or_procedure: Choose define_or_classify when stating what a term/metric means or listing taxonomy classes; choose describe_method_or_procedure when describing how data were gathered or processed.
-- define_or_classify vs provide_background_or_context: Choose define_or_classify for explicit definitions ("is defined as", "refers to", "falls into three classes"); choose provide_background_or_context for general domain framing.
-- describe_method_or_procedure vs provide_background_or_context: OWN-WORK RULE: Any sentence describing how THIS study/report collected data, ran tests, configured instruments, or applied criteria belongs to describe_method_or_procedure, NEVER provide_background_or_context. Reserve provide_background_or_context strictly for external prior literature, standing regulations, or general domain framing.
+- propose_or_recommend vs provide_background_or_context: An actionable recommendation issued by this report belongs to propose_or_recommend, NOT provide_background_or_context. Saying that people need to do something is also propose_or_recommend. A duty set by a law, standard or other body is provide_background_or_context. That one thing needs another in order to work advises nobody and is not propose_or_recommend.
+- propose_or_recommend vs describe_method_or_procedure: "We propose" a method that this work itself builds or tests is describe_method_or_procedure.
+- state_limitation_or_caveat vs explain_mechanism_or_cause: When a sentence explains why a method failed, cannot generalize, breaks down, or has a caveat/data gap, its primary rhetorical purpose is flagging a limitation -> state_limitation_or_caveat, NOT explain_mechanism_or_cause.
+- state_limitation_or_caveat vs report_finding_or_observation: If the sentence primarily warns that a result cannot be generalized, has missing data, or failed to converge due to sample/design limits, choose state_limitation_or_caveat. A fault, shortfall or poor result that was measured or observed is report_finding_or_observation, also when the thing studied is a tool or a model. That a method, model, tool or claim does not hold, cannot be used or cannot be generalized is state_limitation_or_caveat.
+- state_limitation_or_caveat vs provide_background_or_context: A weakness of an earlier study or method is also state_limitation_or_caveat.
+- state_limitation_or_caveat vs compare_or_contrast: Choose state_limitation_or_caveat when noting a breakdown, invalidity, or scope restriction; choose compare_or_contrast when explicitly contrasting or challenging an alternative view or prior claim side by side.
+- compare_or_contrast vs report_finding_or_observation: Choose compare_or_contrast whenever the sentence's main point is an explicit comparison, contrast, or challenge between two or more named groups, baselines, views, or prior studies; choose report_finding_or_observation for a standalone measurement or trend of one group. Two named groups, settings or periods set against each other ("than", "unlike", "whereas") are compare_or_contrast. Telling how one outcome changed when a setting, dose or time changed ("rose from", "cut", "after") is report_finding_or_observation.
+- compare_or_contrast vs provide_background_or_context: Setting earlier studies or views against each other, or against this work, is compare_or_contrast. Retelling a comparison made inside one earlier study is provide_background_or_context.
+- compare_or_contrast vs describe_method_or_procedure: "We compared A with B", without the outcome, is describe_method_or_procedure.
+- define_or_classify vs explain_mechanism_or_cause: Choose define_or_classify ONLY for formal definitions ("is defined as", "refers to", "denotes") or taxonomy/category membership ("falls into three classes", "is classified as"). Choose explain_mechanism_or_cause whenever the sentence explains how/why a component works or what causal effect it produces.
+- define_or_classify vs describe_method_or_procedure: Choose define_or_classify when stating what a term/metric means or listing taxonomy classes; choose describe_method_or_procedure when describing how data were gathered or processed. Saying what a name or symbol stands for is define_or_classify, also when this work invented it. An equation or assumption of this work's own model that does not say what a name or symbol stands for is describe_method_or_procedure.
+- define_or_classify vs provide_background_or_context: Choose define_or_classify for explicit definitions ("is defined as", "refers to", "falls into three classes"); choose provide_background_or_context for general domain framing. A definition taken from an earlier source is still define_or_classify.
+- define_or_classify vs report_finding_or_observation: Counting how many cases fell into a class is report_finding_or_observation.
+- describe_method_or_procedure vs provide_background_or_context: Any sentence describing how THIS study/report collected data, ran tests, configured instruments, or applied criteria belongs to describe_method_or_procedure, NEVER provide_background_or_context. The present tense does not change this. A cited protocol that this work follows is describe_method_or_procedure; how an earlier study did its own work is provide_background_or_context. Naming the method, model or data that this work builds or uses is describe_method_or_procedure; naming only its topic, aim or question is provide_background_or_context.
@@ -54,13 +51,5 @@
-- describe_method_or_procedure vs define_or_classify: Choose describe_method_or_procedure for operational actions performed; choose define_or_classify when formally defining a term or taxonomy.
-- report_finding_or_observation vs provide_background_or_context: OWN-WORK & BACKGROUND-EXCLUSION RULE: Statements describing what THIS report/study/author measured, observed, inspected, or recorded belong to report_finding_or_observation, even when stating baseline facts or descriptive counts of the investigated case. Reserve provide_background_or_context strictly for external prior literature, standing regulations/standards, or scene-setting OUTSIDE the present investigation.
-- report_finding_or_observation vs explain_mechanism_or_cause: CAUSAL-LINK RULE: Choose report_finding_or_observation when stating *what* happened, was measured, or was observed without an explicit causal link; choose explain_mechanism_or_cause ONLY when stating an explicit causal or mechanistic link (why/how X produces Y).
-- report_finding_or_observation vs describe_method_or_procedure: Choose report_finding_or_observation for observed outputs/outcomes and recorded case states; choose describe_method_or_procedure for protocol setup.
-- report_finding_or_observation vs compare_or_contrast: Choose report_finding_or_observation for a single group/system measurement or overall pattern; choose compare_or_contrast when contrasting two or more named conditions or baselines.
-- explain_mechanism_or_cause vs report_finding_or_observation: CAUSAL-LINK RULE: Choose explain_mechanism_or_cause ONLY when an explicit causal or mechanistic link (why/how X produces Y) is stated; mere description of an empirical finding or trend belongs to report_finding_or_observation.
-- explain_mechanism_or_cause vs state_limitation_or_caveat: LIMITATION-PRIORITY RULE: If the sentence's primary purpose is to flag a constraint, caveat, failure mode, or scope restriction (even while naming its cause), choose state_limitation_or_caveat, NOT explain_mechanism_or_cause.
-- explain_mechanism_or_cause vs define_or_classify: Choose explain_mechanism_or_cause for causal/mechanistic relationships (how/why X affects Y); choose define_or_classify for formal definitions or taxonomic categories.
-- explain_mechanism_or_cause vs provide_background_or_context: BACKGROUND-EXCLUSION RULE: Explaining how the investigated system behaves or why an outcome occurs belongs to explain_mechanism_or_cause, NEVER provide_background_or_context.
-- provide_background_or_context vs report_finding_or_observation: STRICT EXCLUSION: Do NOT place this study's own measurements, observations, inspections, or case baseline facts in provide_background_or_context; they belong to report_finding_or_observation.
-- provide_background_or_context vs describe_method_or_procedure: STRICT EXCLUSION: Do NOT place this study's own data collection, testing, instrument configuration, or analytical steps in provide_background_or_context; they belong to describe_method_or_procedure.
-- provide_background_or_context vs explain_mechanism_or_cause: BACKGROUND-EXCLUSION RULE: Strictly reserve provide_background_or_context for external prior literature, historical/regulatory setting, or pure scene-setting OUTSIDE the investigation — NEVER for explaining how the investigated system behaves (explain_mechanism_or_cause).
-- provide_background_or_context vs state_limitation_or_caveat: LIMITATION-PRIORITY RULE: Never place caveats, constraints, data gaps, or methodological weaknesses in provide_background_or_context; they belong to state_limitation_or_caveat.
+- describe_method_or_procedure vs explain_mechanism_or_cause: A step of this work given with its reason is still describe_method_or_procedure. What this work's own model, device or algorithm does, step by step, is describe_method_or_procedure; why it has an effect, or through what process an outcome arises, is explain_mechanism_or_cause.
+- report_finding_or_observation vs provide_background_or_context: Statements describing what THIS report/study/author measured, observed, inspected, or recorded belong to report_finding_or_observation, even when stating baseline facts or descriptive counts of the investigated case. A claim this work argues for is report_finding_or_observation; a fact it takes as known, or a result of an earlier study, is provide_background_or_context.
+- report_finding_or_observation vs explain_mechanism_or_cause: Choose report_finding_or_observation when stating *what* happened, was measured, or was observed without an explicit causal link; choose explain_mechanism_or_cause ONLY when stating an explicit causal or mechanistic link (why/how X produces Y). "Increased", "reduced" or "indicates that" alone is not such a link.
+- explain_mechanism_or_cause vs report_finding_or_observation: That a measured outcome changed when an input changed is report_finding_or_observation. Why it changed, or through what process, is explain_mechanism_or_cause. A general law of how X acts on Y, not tied to one measurement, is also explain_mechanism_or_cause.
+- explain_mechanism_or_cause vs provide_background_or_context: Explaining how the investigated system behaves or why an outcome occurs belongs to explain_mechanism_or_cause, NEVER provide_background_or_context. This holds for general and cited mechanisms too.
@@ -67,0 +57 @@
+- provide_background_or_context vs roles 1-7: Background is not a default. Choose it only if there is an outside source or known fact, or a part of the document that is announced.
@@ -83,2 +73,2 @@
-- describe_method_or_procedure: We trained a five-fold cross-validated gradient-boosted tree using weather and traffic covariates.
-- describe_method_or_procedure: Inspectors audited all twelve substation logs using the standardized checklist in Appendix A.
+- describe_method_or_procedure: The controller reads the tank level once a minute and opens the inlet valve when the level falls below 40%.
+- describe_method_or_procedure: Following Arden (2016), wind speeds are corrected to a height of 10 m before averaging.
@@ -87 +77 @@
-- report_finding_or_observation: Only 12% of surveyed operators reported using automated backup alerts in daily operations.
+- report_finding_or_observation: As Figure 6 shows, seepage levels off once the reservoir is less than 30% full.
@@ -89 +79 @@
-- explain_mechanism_or_cause: This pattern indicates that storage bottlenecks, rather than CPU throughput, drive tail latency at high concurrency.
+- explain_mechanism_or_cause: Filter cake builds up on the screen, which narrows the pores and so raises the pressure needed to push water through.
@@ -93 +83 @@
-- provide_background_or_context: Under the 2024 regional grid code, transmission operators must publish annual reliability disclosures.
+- provide_background_or_context: Earlier surveys by Lindqvist (2014) found leaks in one of every six rural networks.
@@ -97,0 +88 @@
+- NOT propose_or_recommend: Under the dam safety act, owners must file an inspection report every two years. [A duty set by a law -> provide_background_or_context.]
@@ -100 +91 @@
-- NOT state_limitation_or_caveat: Contrary to earlier models that predicted flat demand, our 2024 audit showed steeper winter peaks than the 2019 baseline. [Contrasts/challenges a prior claim against current results -> compare_or_contrast.]
+- NOT state_limitation_or_caveat: Three of the nine relief valves failed to open at their rated pressure. [A fault found in the thing studied -> report_finding_or_observation.]
@@ -102,0 +94 @@
+- NOT compare_or_contrast: Raising the inflow to 4 L/min cut the settling time by 31%. [One outcome under a changed setting -> report_finding_or_observation.]
@@ -107,0 +100 @@
+- NOT describe_method_or_procedure: Okafor et al. (2018) interviewed 45 plant operators by telephone. [How an earlier study did its work -> provide_background_or_context.]
@@ -110 +103,2 @@
-- NOT explain_mechanism_or_cause: Pressure dropped by 34 kPa across the nozzle throat. [Reports the measurement without a causal link -> report_finding_or_observation.]
+- NOT report_finding_or_observation: Petrov (2015) measured a 9% loss of strength in similar beams. [Result of an earlier study -> provide_background_or_context.]
+- NOT explain_mechanism_or_cause: Raising the nozzle pressure to 3 bar increased the flow by 18%. [An outcome under a changed input, with no reason given -> report_finding_or_observation.]
```

## 3. Corrections to section B of the advice

| Where | Advice | Frozen | Reason |
| --- | --- | --- | --- |
| 1. How to label, lead | (nothing) | Where a boundary rule below names the case, that rule decides, also against the order. | Seven pair rules send a sentence to a LATER role than the first yes ("we propose" an own method, "we compared A with B", a measured fault, a changed setting, counted classes, a duty set by law, a retold comparison). Without this line the order and those rules contradict each other. |
| 2. How to label, rule 1 | Limits first. | Limits before causes, results and background. A sentence that mainly states a limit is state_limitation_or_caveat, even if it also names a cause, a result or a background fact. If it also advises an action, it is propose_or_recommend. | "Limits first" contradicts the order (propose is asked first) and the pair table (advised action wins). |
| 3. How to label, rule 2 | For advice, limits, definitions and explanations it does not matter whose they are. | For limits, definitions and explanations it does not matter whose they are. | Role 1 and the pair table say that only advice issued by this document is propose. Retold advice was claimed by both roles; it is now background, like every other retold act. |
| 4. 1 propose, question | (no exception named) | Introducing a method that this work itself builds, also with "we propose", is describe_method_or_procedure. | The question asks for "propose", so "we propose a new estimator" was answered yes at the first question although the pair rule wants method. |
| 5. 1 propose, against background | This includes saying that people need to do something. | Saying that people need to do something is also propose_or_recommend. | "This" stood behind "NOT provide_background_or_context" and could be read either way. |
| 6. 1 propose, against background | (nothing) | That one thing needs another in order to work advises nobody and is not propose_or_recommend. | Section A (4) of the advice names the general need "X requires Y" as unplaced; section B placed only needs of people. |
| 7. 2 limitation, question and against finding | A fault, shortfall or poor result found in the thing studied is report_finding_or_observation. | A fault, shortfall or poor result that was measured or observed is report_finding_or_observation, also when the thing studied is a tool or a model. That a method, model, tool or claim does not hold, cannot be used or cannot be generalized is state_limitation_or_caveat. | In a paper that studies a model or a tool, a weakness of it was claimed by both roles: it limits a "model, tool" and it is a fault "in the thing studied". The test is now what is said (a measured outcome, or that something does not hold), not what the thing is. |
| 8. 3 compare, against finding | Telling what happened to one outcome when a setting, dose or time changed is report_finding_or_observation. | Two named groups, settings or periods set against each other ("than", "unlike", "whereas") are compare_or_contrast. Telling how one outcome changed when a setting, dose or time changed ("rose from", "cut", "after") is report_finding_or_observation. | The question of role 3 names "conditions, time periods", so "higher in 2020 than in 2010" was claimed by both. The form of the sentence now decides. |
| 9. 3 compare, question | (no exception named) | If it only says that a comparison was made, use describe_method_or_procedure. | Compare is asked before method, so "we compared A with B" was answered yes too early. |
| 10. 4 define, against method | (nothing) | An equation or assumption of this work's own model that does not say what a name or symbol stands for is describe_method_or_procedure. | Role 5 takes in "equations and assumptions", role 4 "how a variable is defined". Both claimed an equation. |
| 11. 5 method, against explain | (nothing) | What this work's own model, device or algorithm does, step by step, is describe_method_or_procedure; why it has an effect, or through what process an outcome arises, is explain_mechanism_or_cause. | The example of the tank controller is method, but "how a component works" (role 4) and "how X governs Y" (role 7) claimed it for explain. |
| 12. 5 method, against background | (nothing) | Naming the method, model or data that this work builds or uses is describe_method_or_procedure; naming only its topic, aim or question is provide_background_or_context. | "This paper presents a method for X" both describes own work and says what the document covers. |
| 13. 7 explain, against finding | (nothing) | A general law of how X acts on Y, not tied to one measurement, is also explain_mechanism_or_cause. | Three kept examples ("narrowing the channel increases velocity", "humidity accelerates oxidation", "thermal expansion widens the clearance") give no why and contradicted the rule that an outcome under a changed input is a finding. |
| 14. 8 background, against roles 1-7 | Before choosing it, name the outside source or known fact, or the part of the document announced. | Choose it only if there is an outside source or known fact, or a part of the document that is announced. | "Name" asks for text in the reply, which must hold one role a line. |
| 15. other | Do NOT default to other for a normal prose sentence. | if no question is answered yes, take the role whose question comes closest. | "Not a default" for background and "not other" for prose left a sentence with eight answers of no without a role. v3 had this way out. |
| 16. 3 compare, question | If it reports a single condition's outcome without an explicit comparator, use report_finding_or_observation. | If it reports a single condition's outcome without an explicit comparator, or how one outcome changed, use report_finding_or_observation. | The question now says what correction 8 says. Listed late, after the audit. |
| 17. all boundary rules | short role names: background, finding and the like | each name in full | The reply must hold the full name. Listed late, after the audit. |

Corrections 16 and 17 stood in C from the first freeze and were missing from this list. The text of C has not changed.

## 4. Which role wins for each pair

| Pair | Can overlap | What decides |
| --- | --- | --- |
| propose / limitation | yes | An action is advised: propose, also when a weakness is named. Only a weakness: limitation. |
| propose / compare | yes | Order: advice to use A rather than B is propose. |
| propose / define | hardly | Giving a name its meaning is define; advising an action is propose. |
| propose / describe | yes | "We propose" a method this work builds or tests: method. Advice to others or for later: propose. |
| propose / report | yes | Order: a conclusion that something should be done is propose. |
| propose / explain | yes | "Should" is propose, also with its reason; why it works is explain. |
| propose / provide | yes | This document urges it: propose. A law or standard demands it, or an earlier study advised it: background. |
| limitation / compare | yes | Breakdown or scope limit: limitation. Two things side by side: compare. |
| limitation / define | hardly | Order. |
| limitation / describe | yes | A weakness is stated: limitation. A choice is only described: method. |
| limitation / report | yes | Something does not hold or cannot be used: limitation. A measured fault or poor result, whatever is studied: finding. |
| limitation / explain | yes | Limits first, also when the cause is named. |
| limitation / provide | yes | Limits first, also for earlier work. |
| compare / define | hardly | Order. |
| compare / describe | yes | "We compared A with B" without the outcome: method. |
| compare / report | yes | Two named things set against each other: compare. One outcome that changed: finding. |
| compare / explain | yes | Order: a comparison with its reason is compare. |
| compare / provide | yes | The author sets the things side by side: compare. Retold from one earlier study: background. |
| define / describe | yes | What a name or symbol means: define. What was done, or an equation that gives no name its meaning: method. |
| define / report | yes | What the classes are: define. How many fell into each: finding. |
| define / explain | yes | Meaning: define. How it works or what it causes: explain. |
| define / provide | yes | Explicit definition, from any source: define. General description: background. |
| describe / report | yes | Input and steps: method. Output: finding. |
| describe / explain | yes | A step of this work, also with its reason, or what its own device does: method. Why or through what an outcome arises: explain. |
| describe / provide | yes | Used in this work, in any tense: method. Only how others worked, or only topic and aim: background. |
| report / explain | yes | That it changed: finding. Why or through what, or a general law: explain. |
| report / provide | yes | This work measured, proved or argues it: finding. Taken as known or retold: background. A pointer does not matter. |
| explain / provide | yes | A causal link is stated, from any source: explain. |

**Rule check.** 84 invented sentences, each with one right role: D-117's nine edge cases and three for each of the 25 pairs that can overlap. They were written before any reading and stand in no prompt (a test checks it). Each reader must get 85 % right; a missing answer is wrong. C and C2 are judged on all of them **and** on the nine edge cases taken alone, at least 85 %, so 8 of 9 (D-140: without this C could pass with all nine wrong). M is judged on the nine edge cases only, because the other sentences follow rules that only C states. The nine-case share is reported for every wording and reader. The check shows that a rule is followed, not that it is right.

**Two sentences are debatable** (audit). "The stone houses stay cooler than the timber ones because ..." and "Whereas sandy fields drain in a day, clay fields stay wet for a week, since ..." both compare and explain. Only the order of the questions makes them `compare_or_contrast`. They stay as they are. All 84 sentences count alike, and C may get 12 wrong.

## 5. One plain sentence for each role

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

## 6. The marks

**The seven marks are not equally firm.** The figures `0.76` to `0.93` that made them look strong are the trained model against labels on which both readers already agreed. They are not reader against reader. Reader against reader (Cohen's kappa, two local models, present wording; no person judged a label):

| Mark | MV-67 | MV-73 | MV-78 | OOD-01 (public) | In this round |
| --- | --- | --- | --- | --- | --- |
| `hedged` | 0.751 | 0.694 | 0.794 | 0.742 | not read |
| `quantified` | 0.801 | 0.867 | 0.868 | 0.852 | not read |
| `evaluative` | 0.626 | 0.596 | 0.648 | 0.597 | not read |
| `causal_or_explanatory` | 0.722 | 0.696 | 0.714 | 0.644 | not read |
| `signposting_or_metadiscourse` | 0.778 | 0.755 | 0.768 | 0.790 | P, for `orient` |
| `cites_source` | 0.694 | 0.617 | 0.520 | 0.887 | **P and N** |
| `comparative_or_contrastive` | 0.631 | 0.475 | 0.592 | 0.598 | **P and N** |

`evaluative` read 0.626, 0.648 and 0.597 on public text. Its wording stays: tightening it cost `-0.072` in MV-71. MV-73 read four of the marks with a prompt that differs (table below), so its column is not quite the present wording for them.

**The present wording (P) of all seven is v3's text, byte for byte** (sha256 `fcfb819944f56d8a972e34e34d0b670be69629fd91a1b017d1327d532290a9f3`, compared by a test). Five of them have no candidate.

### The two candidates (D-134)

N is P plus one rule, in the question and in the no text, and two near misses that show it. A test proves that nothing else differs. The lines of the prompt that change:

```diff
--- cites_source P
+++ cites_source N
@@ -3 +3 @@
-Question: Does the sentence explicitly cite or attribute information to an external publication, author, standard, or named prior study?
+Question: Does the sentence explicitly cite or attribute information to an external publication, author, standard, or named prior study? Answer yes only if this sentence itself names the source as the origin of what it states.
@@ -5 +5 @@
-no: Do NOT mark yes for internal self-references ("Table 2", "Section 4", "our previous experiment") or unnamed vague phrases ("some people say").
+no: Do NOT mark yes for internal self-references ("Table 2", "Section 4", "our previous experiment") or unnamed vague phrases ("some people say"). Also do NOT mark yes for a name that is only the subject of the sentence, or for a fact whose source is not named in this sentence.
@@ -16,0 +17,2 @@
+- Harwell Pumps has run the station on the east bank since 2009. [The company is only the subject; nothing is stated on its word -> no.]
+- Cast iron mains of this age have usually lost a third of their wall. [A fact without its source -> no.]
```

```diff
--- comparative_or_contrastive P
+++ comparative_or_contrastive N
@@ -3 +3 @@
-Question: Does the sentence explicitly compare or contrast at least TWO named entities, conditions, periods, groups, or baselines using explicit comparative/contrastive language ("higher than", "compared with", "whereas", "in contrast to", "differs from", "unlike", "exceeds")?
+Question: Does the sentence explicitly compare or contrast at least TWO named entities, conditions, periods, groups, or baselines using explicit comparative/contrastive language ("higher than", "compared with", "whereas", "in contrast to", "differs from", "unlike", "exceeds")? Both sides must stand in this sentence.
@@ -5 +5 @@
-no: Do NOT mark yes for standalone measurements, single-entity trends over time without two explicitly named comparators ("temperature rose during the test"), simple lists or enumerations ("the rig includes a pump, valve, and sensor"), or bare superlatives without an explicit comparison set.
+no: Do NOT mark yes for standalone measurements, single-entity trends over time without two explicitly named comparators ("temperature rose during the test"), simple lists or enumerations ("the rig includes a pump, valve, and sensor"), or bare superlatives without an explicit comparison set. Also do NOT mark yes if only one side stands in this sentence, or for "however", "but", or "although" alone.
@@ -19,0 +20,2 @@
+- The new strainer, however, clogs less often. [The other side is not in this sentence, and "however" alone is not enough -> no.]
+- The gasket is old but still seals well. ["But" without two sides that are compared -> no.]
```

- **What is read:** round 1's own sentences and chunks, public and private, by both readers, in P and N. The order of P and N is drawn by seed, half of the chunks each way for each mark. The same tenth of the chunks as for the roles is read twice.
- **Check:** 16 invented sentences for each mark, half yes and half no. The no half shows the causes D-134 names: a fact without its source, a name that is only the subject, "however" without two sides, "but" or "although" without two sides, one side is not in the sentence. None stands in a prompt (a test checks it). Both wordings are judged at 85 % for each reader, so two errors in sixteen pass and three fail.
- **N replaces P only if all of this holds** (`decide_mark`, one pure function, a test for each branch; anything missing or undefined ends in P):

| Condition | Bar |
| --- | --- |
| Kappa under N, pooled | at least 0.60, lower end at least 0.50 |
| N minus P, pooled | lower end above 0 |
| N minus P, private sentences | above 0 (the point, not the interval) |
| N minus P, public sentences | lower end above -0.02 |
| Agreed yes under N, pooled | at least 0.75 of those under P |
| The mark's check under N | both readers at least 85 % right |
| Valid reading of this mark | at least 95 % of sentences answered by both readers in P and N; each reader repeats at least 90 %. If not, P stays as not measured and no agreement figure is stored for the mark |

- **Two readings of mine; the audit accepted both.** D-134 does not name the last row; it is the packet's O4 applied to the marks, and it can only keep P. The check under P is reported but cannot block N, because P does not state the rule that is checked.
- **Otherwise P stays** word for word, and the result states its kappa and whether it passes, is weak or fails. The two marks are decided apart. There is no second round: round 2 reads no mark candidate.
- **Reported beside, deciding nothing:** for each mark and wording the counts both / only Gemma / only Qwen, with pooled, public and private apart, and the stored figures above.
- **If N wins for a mark,** that mark is read again on all training and evaluation rows, with the role re-read, after the operator has seen the wording.
- **Weakest point:** the private part is 229 sentences in 3 documents. At MV-78's rates that is about 20 agreed yes for `cites_source` and 9 for `comparative_or_contrastive`, so a few sentences decide the private condition.

**Which prompts read the 6,037 training rows.** Compared as finished prompts, by code:

| Slice | Rows | Marks whose prompt differs from v3 |
| --- | ---: | --- |
| MV-64 | 1,220 | none |
| MV-67 | 1,212 | none |
| MV-73 | 1,201 | `quantified` (definition, question, no-text and examples); `hedged`, `cites_source` and `evaluative` (only the names of other marks they refer to) |
| MV-78 | 2,404 | none |

**`epistemic_certainty`** becomes a fixed word list: conclusively, undoubtedly, unmistakably, indisputably, irrefutably, definitively, beyond or without doubt, strongly confirm, and clearly with show, demonstrate, establish, confirm or prove, in their inflected forms. No hit if "not", "cannot", "far from" or a verb in "n't" stands in the three words before ("n't" and the inflected forms are added to the advice's list). Bare "must" and "shall" are never hits. It stays a trained mark only if, on the cue sentences, all three hold: kappa at least 0.60 with its lower end at least 0.50; at least 30 agreed yes; the list agrees with the readers' shared answer on less than 0.80 of them. The one wording it would then have is `CERTAINTY_MARK` in the code.

## 7. The sentences

Documents / sentences:

|  | arXiv | Gutenberg | Private | Sentences |
| --- | --- | --- | --- | --- |
| round 1 | 30 / 1800 | 10 / 600 | 3 / 229 | 2629 |
| round 2 | 30 / 1800 | 10 / 600 | 3 / 230 | 2630 |

- **Public text:** 80 new documents, 58 CC BY 4.0, 2 CC BY-SA 4.0, 20 Public Domain (Project Gutenberg); ten in each of OOD-01's eight strata. None is one of OOD-01's 40. Split 40/40 by seed before anything was drawn. 12 sections were left out because one of their sentences repeats earlier text or stands in both halves, 3 because the prompt would be too long. 0 documents give fewer than 60 sentences.
- **Private text:** discovery sections that no stored file names as read. 0 drawn stretches were left out for repeated text or length. A section is used in one round only; the two rounds share documents.
- **CSAbstruct `dev`:** 295 abstracts, 2,026 sentences. Its `abstract_id` is the same for all, so abstracts are counted by their place in the file.
- **Certainty cues:** 43 hits of the word list (all there are, up to 300) and 300 other sentences, one a request. None is a sentence of round 2. OOD-01's 40 documents held 22 hits, so 30 agreed yes are hard to reach. The third condition is harder still: 300 of the 343 sentences hold no cue, so the list agrees with the readers on nearly all of them. Agreement below 0.80 needs 69 mismatches in 343, which is all 43 hits and 26 others. It is therefore very unlikely that `epistemic_certainty` stays a trained mark.
- **Overlap, by normalized sentence text:** round 1 and earlier 0, round 2 and earlier 0, round 1 and round 2 0, cues and earlier 0, cues and round 2 0. Earlier text is every sentence of OOD-01 and every labelled sentence of the seven closed slices.
- **Nobody read the fetched or drawn sentences.** They were checked by counts and code only.

## 8. Bars and guards

| | Bar for a wording |
| --- | --- |
| O1 | kappa over all roles at least 0.60, all sources together |
| O2 | lower end of (wording minus P) above -0.02 |
| O3 | no guard trips |
| O4 | valid run: at least 95 % of sentences answered by both readers in every arm, on the sample and on CSAbstruct; each reader repeats at least 90 % of its roles |

- **Collapse:** a role other than background below half of its share under P; any role above 45 % for a reader; `other` above 5 % on average; the spread of roles (exp of the entropy) down by more than 10 % for a reader.
- **Both wrong together:** on CSAbstruct a reader matches the crowd labels less by more than 0.03, or the interval of the change lies below 0; or the rule check fails (for C and C2 also on the nine cases alone).
- **A label:** pass at 0.60 with lower end 0.50; weak from 0.50; otherwise fail.
- **Intervals:** 2,000 draws of whole documents inside each source, the same draws for every arm.
- **A request that does not parse** after its three attempts is asked again in two halves, and a half that fails sentence by sentence, with the same section and wording. Only the sentences that still fail are unanswered. A request of one sentence gets its three attempts. The score gives the number of requests split for each wording and reader, and the agreement without their sentences; both decide nothing.
- **Limit of the collapse guard** (the audit's simulated answers, no real reading). When both readers moved 45 % of their disagreements into background, kappa rose from 0.63 to 0.79 and no collapse guard tripped. Only CSAbstruct and the rule check stand against that. The score therefore reports for each wording how many of P's disagreements became agreed background. This decides nothing.

## 9. Which wording is frozen

`decide` in the code is one pure function; a test covers each branch.

| Result | Frozen |
| --- | --- |
| Round 1 invalid to the end | M, not measured; both marks keep P, `epistemic_certainty` becomes the word list, no label is merged, no round 2 |
| Round 1: C passes, is not worse than M (lower end of C minus M above -0.02), nothing starts round 2 | C |
| Round 1: M passes, C passed but is worse than M, nothing starts round 2 | M |
| Round 1: otherwise | round 2 |
| Round 2: C2 passes, is not worse than the best of round 1, and is higher on the label it was made for | C2 |
| Round 2 invalid to the end | the best of round 1, with its label outcomes from round 1; round 2 is not measured |
| Round 2: otherwise | the best of round 1: C or M if it passed, else M, with weak labels shown as weak |

- **Round 2 starts** if C misses a bar, a label fails, a role falls by more than 0.05 against P with its interval below 0, or define or background is weak and one pair holds a quarter of its disagreements. If C passes but loses to a passing M, these questions are asked of M, and M can be frozen at once.
- **Gap closed:** the advice's table has no row for a C2 that passes but is not better when nothing passed before. Here that ends in M.
- **Round 2** changes only text of the named pair, through `amend`, with its own record and its own D-034 audit. There is no third round.
- **A label that fails:** define goes into background, compare and explain into finding, by mapping on stored answers. The others stay, shown as weak.

### How a run can be invalid, and where it ends (D-140)

| What happens | What the commands do | Where it ends |
| --- | --- | --- |
| A request does not parse | halves, then single sentences, inside `read` | what still fails is unanswered |
| Fewer than 95 % answered, on the sample or on CSAbstruct | no second reading: it would fail in the same way | not measured |
| A reader repeats less than 90 % of its roles | `score` names it; `repair` reads all role requests of the round once more, both passes and all wordings, into new files; only these count | valid, then the table above; or not measured |
| Both at once | too few answers wins: no repair | not measured |
| Still invalid after the repair | `repair` refuses a second time | not measured |
| One of the two marks is invalid in a valid round | nothing is read again | that mark keeps P, not measured |
| The gateway gives no reply, or names another model | `read` stops; nothing is stored for the request it was in | no result; the same command resumes |
| A kill, also in the middle of a line | the cut line is dropped and its request asked again; `score` refuses until the reading is finished | no result; the same command resumes |

- **"Not measured"** means that this round gives no agreement figure for the wording. The page for the operator must say so and show the earlier figures as those of another wording, before the scheme is frozen (D-132 item 3, D-140 item 5).
- **An invalid score has its own name:** `invalid-round-N.json`, or `invalid-round-N-after-repair.json`. File and screen hold the answered and the repeated shares, the cause and the end, and nothing about agreement: the score stops before it computes any. A valid score is `results-round-N.json`. No file has to be moved by hand.
- **`repair`** refuses unless the last score names this reader, and once it has finished. A repair that was stopped can be resumed. At most one for each reader and round.
- **Returned model.** 23,170 stored replies of MV-63 to MV-78 show what the gateway names: for Gemma the alias that was asked, for Qwen on either card `qwen3.8-27b`. Exactly that is accepted.
- **No reply at all.** If three attempts get none, one fixed line without any project text asks whether the gateway is alive. If it is, the request counts as not parsed; if not, the reading stops.

## 10. Step 2

Nothing in the code changes between this freeze and Step 2. The two mark candidates and their check are part of `read --round 1` and `score --round 1`; they add 1,908 short jobs for each reader. Jobs for each reader in round 1: 5,190; in round 2: 2,181. At MV-78's mean seconds a job this is about 185 minutes for Qwen and 80 for Gemma in round 1, 92 and 46 in round 2. The fixed text of a prompt is 23,856 bytes in P, 25,873 in M and 21,972 in C, so times will differ a little; the leases ask for 30 % more and ten minutes.

**What the fallback and a repair add.** In MV-78, with an older wording, 12 of 354 role requests of Qwen and 5 of 354 of Gemma did not parse. At those shares about 85 requests of Qwen and 38 of Gemma are split in round 1. That adds about 8 and 2 minutes if the halves parse, and at most about 140 and 32 if nothing does. The leases cover the first case; in the second, revise the lease. One repair reading of round 1 takes about 116 minutes for Qwen and 62 for Gemma; of round 2, 81 and 43. The real shares for M, C and N are unknown.

**Order.** `read` for both readers, then `score`. The status it prints says what comes next: `repair_round_N` means `repair` for each reader it names, then the same `score` again; `round_2` means `amend`, its D-034 audit, then the round 2 commands; `frozen` and `not_measured` are ends. Then unload. One step is done by hand: for `round_2` somebody writes the new text of the named pair into `amendment.json`.

```bash
# verify
/work/gpuqueue/bin/gq run -c cpu:1 -e 2m -n "embed-write MV-127 verify" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round verify-freeze
# read_gemma_round_1
/work/gpuqueue/bin/gq run -c llm=gemma-26b -e 114m -n "embed-write MV-127 read gemma round 1" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round read --reader gemma --round 1 --model "$GQ_MODEL"'
# read_qwen_round_1
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 250m -n "embed-write MV-127 read qwen round 1" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round read --reader qwen --round 1 --model "$GQ_MODEL"'
# score_round_1
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-127 score 1" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round score --round 1
# repair_gemma_round_1: only if score_round_1 says repair_round_1 and names gemma; then score_round_1 again
/work/gpuqueue/bin/gq run -c llm=gemma-26b -e 90m -n "embed-write MV-127 repair gemma round 1" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round repair --reader gemma --round 1 --model "$GQ_MODEL"'
# repair_qwen_round_1: only if score_round_1 says repair_round_1 and names qwen; then score_round_1 again
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 160m -n "embed-write MV-127 repair qwen round 1" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round repair --reader qwen --round 1 --model "$GQ_MODEL"'
# amend: only if score_round_1 says round_2; the file is written by hand, and its D-034 audit comes before round 2 is read
/work/gpuqueue/bin/gq run -c cpu:1 -e 2m -n "embed-write MV-127 amend" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round amend --amendment /work/embed-write/output/moves/mv127-r313/amendment.json
# read_gemma_round_2
/work/gpuqueue/bin/gq run -c llm=gemma-26b -e 69m -n "embed-write MV-127 read gemma round 2" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round read --reader gemma --round 2 --model "$GQ_MODEL"'
# read_qwen_round_2
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 129m -n "embed-write MV-127 read qwen round 2" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round read --reader qwen --round 2 --model "$GQ_MODEL"'
# score_round_2
/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-127 score 2" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round score --round 2
# repair_gemma_round_2: only if score_round_2 says repair_round_2 and names gemma; then score_round_2 again
/work/gpuqueue/bin/gq run -c llm=gemma-26b -e 65m -n "embed-write MV-127 repair gemma round 2" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round repair --reader gemma --round 2 --model "$GQ_MODEL"'
# repair_qwen_round_2: only if score_round_2 says repair_round_2 and names qwen; then score_round_2 again
/work/gpuqueue/bin/gq run -c llm=qwen3.8-27b-hq -e 115m -n "embed-write MV-127 repair qwen round 2" -- bash -c 'PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /work/embed-write/.venv/bin/python -m experiments.d132_definition_round repair --reader qwen --round 2 --model "$GQ_MODEL"'
# unload_gemma
M=$(/work/embed-write/.venv/bin/python -m experiments.d132_definition_round used-model --reader gemma); /work/gpuqueue/bin/gq run -c llm=$M -e 1m -n "embed-write MV-127 unload gemma" -- bash -c 'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?gemma-26b( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$M"
# unload_qwen
M=$(/work/embed-write/.venv/bin/python -m experiments.d132_definition_round used-model --reader qwen); /work/gpuqueue/bin/gq run -c llm=$M -e 1m -n "embed-write MV-127 unload qwen" -- bash -c 'n=$(/work/gpuqueue/bin/gq status | grep -cE "llm=(c[0-9]+[.])?qwen3[.]8-27b-hq( |$)"); [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }; . /work/gpuqueue/.env; printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" | curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ "$M"
```

If a command stops, run the same one again: it resumes. Between the rounds, `amend` freezes C2; the round 2 commands refuse until then. Unload only where no other lease uses the model (D-089); the command checks that.

## 11. Every proposal of D-114 and D-117 on roles and marks

Each status was checked against its source, not copied from the advice. [71] `d114-atomic-scheme-results-r313.md`, [73] `d112-v4-hybrid-scheme-r313.md`, [78] `d112-v3-scale-batch-results-r313.md`, [122] `d119-mv122-production-checkpoint-results-r313.md`, [O2] `d117-ood02-deepseek-tiebreaker-results-r313.md`, [O5] `d119-ood05-public-topup-self-consistency-results-r313.md`, [O5f] `d119-ood05-public-topup-self-consistency-r313.md`. Figures are Cohen's kappa between two models, or its change.

| From | Proposal | Status | Where and figure |
| --- | --- | --- | --- |
| D-114 | Split propose into `recommend` and `propose` | tested, rejected | [71]: parent 0.744 to 0.636 |
| D-114 | Split limitation into `state_limitation` and `state_caveat` | tested, rejected | [71]: `state_caveat` -0.003, parent -0.206 |
| D-114 | Rename and tighten `compare` | tested, rejected | [71] 0.763, but 0.524 on fresh text in [73]; stands in MV-73's 1,201 rows |
| D-114 | Split `define` and `classify` | tested, rejected | [71]: 0.557 and 0.327 |
| D-114 | `describe_method`, own work only | reworded form tested, rejected | [71]: -0.064. The clause on a cited study's protocol is deleted in M and C |
| D-114 | `report_finding` without cited work | reworded form tested, rejected | [71]: -0.042. The clause is deleted in M and C |
| D-114 | `explain_cause` | tested, rejected | [71]: -0.051 |
| D-114 | Split off `orient_document` | tested; scheme rejected, split undecided | [71] 0.653, [73] 0.684. Not adopted (D-133); reported as a derived label |
| D-114 | `provide_background` as the rest | tested, weak | [71] 0.556, [73] 0.480 |
| D-114 | Pointer rule: a table cited with a result is a finding | open, adopted in M and C | before only inside the split of [71], [73] |
| D-114 | `boosted` becomes `epistemic_certainty`, without "must" | name applied; wording only in MV-73's rows | [122]: 80.1 % of the rows carry the old wording. Now: word list unless three conditions hold |
| D-114 | Split `scope_bounded` and `flags_limitation` | tested, rejected | [71] 0.443 and 0.576, [73] 0.272 and 0.597; parent mark dropped in [122] |
| D-114 | Tighter `evaluative` | tested, rejected; the present wording stays | [71]: -0.072; but MV-73's prompt differs in cross-reference names |
| D-114 | New `hedged` text | tested, rejected | [71]: -0.058; MV-73's prompt differs in cross-reference names |
| D-114 | New `quantified` text | stands in MV-73's rows only | [71] 0.846, [73] 0.867, and the v3 text 0.868 in [78]. Not needed |
| D-114 | New `cites_source` text | tested, no gain | [71]: -0.019. Another candidate, N, is open (D-134, section 6) |
| D-114 | Rename `comparative`, `causal`, `signposting` | tested, no clear difference | [71]: -0.011, +0.016, +0.013. Another candidate for `comparative_or_contrastive`, N, is open (D-134, section 6); the other two keep the v3 text |
| D-117 1(a) | Drop `scope_or_limitation` | applied | [122]; the check in [O2] was an `invalid_run` |
| D-117 1(a) | Or replace it with `flags_limitation` | not taken | [71] 0.576, [73] 0.597 |
| D-117 1(b) | Name `epistemic_certainty` | applied | [122] |
| D-117 1(b) | Stricter definition, six exclusions | cloud prompts only, not adopted | [O2]: 4 yes in 475. [O5]: kappa 0.432, masked |
| D-117 1(b) | Mask agreed yes rows that rest on bare "must" or "shall" | not applied | [122] says so. Falls away with the mark; a full re-read replaces it if the mark stays |
| D-117 1(c) | Delete both contradicting clauses | open, adopted in M and C | before only in the cloud prompts of OOD-02 and OOD-05 |
| D-117 1(c) | Pair 1, 2 and 3 tie-breakers | open, adopted in M (close to the original) and C (shorter) | before only in the cloud prompts of OOD-02 and OOD-05 |
| D-117 1(c) | Nine synthetic edge cases | open, adopted as the rule check | before only the smoke test of [O2] |
| D-117 | Keep the role names; leave roles 1 to 4 alone | names kept; C adds sentences to roles 1 to 4 | M leaves roles 1 to 4 byte for byte |
| D-117 | Keep the seven marks word for word | holds for five; two have a candidate beside the present wording (D-134); in MV-73 four marks differ | section 6. The advisory's reason, "strong" marks, rests on the trained model against agreed labels |
| D-117 | Half weight or soft labels for borderline sentences | open | proposed for a training set of 6,000 cloud labels; MV-122's code has no such weight. A matter for the training row |
| D-117 | 120 fresh public documents for the top-up | not applied | [O5f]: the pool of OOD-01 was used |
| D-117 | No mark loss on public rows | applied in effect | [O5]: the set holds no usable mark label |

## 12. What this cannot show

1. Two models can agree and both be wrong. CSAbstruct covers three of the eight roles, on abstracts only, with crowd labels, and the readers may have seen it in training. For the rest only a person can tell.
2. "This work argues it" against "taken as known" needs judgment; C's rule for it is the least mechanical one.
3. C changes many sentences at once. If it loses, the result cannot say which sentence did it.
4. The private part is 3 documents.
5. The rule-check sentences and the wording of C were written by the same model family, so a blind spot can be in both. The same holds for the two mark candidates and their check.
6. N was written from word counts on the readers' one-sided answers, not from judged sentences. If N wins, the two readers agree more; that does not show that the new labels are right.

## 13. Evidence

| Check | Result | Lease |
| --- | --- | --- |
| First freeze: premises: mark prompts, private text | sections 1 and 6 | `b34fddcd90`, `d06dd76b56`, `ad7b7ee820`, `cd16659038` |
| First freeze: tests before the code commit `38c18dc5` | 68 OK, 0 skipped | `8f05ca81d0` |
| First freeze: one public fetch, after that commit | 80 documents; generic client name, 3 s pauses, only OOD-01's hosts | `e23682126c` |
| First freeze: freeze, second freeze, `verify-freeze` | 7 files byte-identical; ok | `161cc2485b` |
| First freeze: dry run of Step 2 on the frozen files with a fake reader and the network blocked: all 5,463 jobs of both rounds for both readers, `score`, `amend` | runs to the end; largest prompt 45,499 bytes. The fake gave too many lines for short chunks, which the parser refused, so this run ended as an invalid run; a second one with complete answers is reported in the pull request | `127a5b5561` |
| Amendment 1: new tests at commit `cfc76896`, without the code | 24 of 89 fail, as intended; job lists of the first freeze taken | `f7d54765cf` |
| Amendment 1: job lists of all seven earlier stages, before and after the code | identical | `f7d54765cf`, `b842894d35` |
| Amendment 1: tests before the code commit `19b75b6e` | 88 of 89 OK; the one left needs the new freeze | `43cb29ef4a` |
| Amendment 1: freeze, second freeze, `verify-freeze` | 9 files byte-identical; ok; the six files of the first freeze unchanged | `270889502d` |
| Amendment 1: tests at the final head, full gate and a new dry run of Step 2 | in the pull request | there |
| Amendment 2: new tests at commit `b71da752`, without the code | 5 failures and 34 errors in 115 tests, as intended | `a935b511b3` |
| Amendment 2: what the gateway returned in all stored journals; failure kinds of MV-78 | section 9; section 10 | `06ad4818e3`, `baacf29e49` |
| Amendment 2: job lists of all nine stages, before and after the code | identical | `b04665f197` |
| Amendment 2: tests before the code commit `f0d60bac` | 114 of 115 OK; the one left needs the new freeze | `1fd70eaa34` |
| Amendment 2: freeze, second freeze, `verify-freeze` | 9 files byte-identical; ok; the eight private files of the earlier freezes unchanged | `384eac3589` |
| Amendment 2: tests on the new freeze | 115 of 115 OK | `c6b295e424` |
| Amendment 2: at the final head: tests, full gate, and a dry run of Step 2 by its own commands with fake readers and the network blocked (a chunk that never parses, a kill in the middle of a line, too few answers, a reader that does not repeat, a repair that helps and one that does not) | in the pull request | there |

Files of the freeze (sha256), in `output/moves/mv127-r313/`:

```text
6b25cf4bb5379b1144a1e65a9394dbedc8bbb78c2afd1ff149ca12a9e5016749  arms.json
ab13a302eee397b91fe5e4888224dcc2038e8a5ba361823fcefce0f9f652bc2c  rulecheck.jsonl
fd8ec030797e5066cb75b1811cd9b27211bc5ec1970a1e7f4d17b4eb57fdff84  round-1.jsonl
4936697fe20ef3ba7535324cc88d1654e00f52a75997cd570c83a7944e6e9e27  round-2.jsonl
f98e5197fe7a6de2f5b9397d39ec9bd2a72f1e898db5d750be1215ccec79b579  csabstruct.jsonl
fc3af6d63bf4872046e197c9b51b86339aa7481d2c918fea4644d77cb95b801c  cues.jsonl
b3270bf5d2d98c36a0a6333730fa1be0c5276f5a22a9f6950345e9c29cf734f5  marks.json
272bf95dd70f72bf4c37481af8d32bf357efe147974ea0cb22d001c4bdd40ea1  markcheck.jsonl
6f7b9b43cc35cacc61f431e9481eacb254426433d7a48f66c391c0d8fd33a7af  public-mv127/manifest.json
5964ea1f8cedc596fe09f47ac0bd610e39979a32f813c22f91749eeb329450a3  public-mv127/sections.jsonl
```
