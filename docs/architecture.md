# Architecture — Semantic Text Workbench

**Status:** design, pre-implementation · revision 3, updated for D-026 (2026-12-02)
**Companion docs:** `todo.md` (master tracker), `todo-*.md` (per subsystem)

---

## 0. What changed in revision 2

Revision 1 was built around topic colorization of a single document. Revision 2 introduced **two conceptual layers** (D-024, D-025 in `decisions.md`): a universal epistemic layer first, then a publication-category style layer. The editor applies them and collects expert corrections.

| Area | Revision 1 | Revision 2 |
|---|---|---|
| Goal | Visualize topical structure, propose edits | Stage 1: help experts identify epistemic acts and unsupported claims; category style later. Stage 2: automatic drafts, expert reviews |
| Core model | Embedding geometry of one document | Universal epistemic classes across the corpus; category patterns later |
| Color encodes | Position in a continuous topic space | Which move a passage performs (fixed legend) |
| Analysis | Embeddings only | Fast/slow execution: embeddings first, LLM in parallel |
| Fatal gate | "Do colors reveal anything?" | "Are epistemic classes reliable across the corpus?" and "Can output be steered using them?" |
| Execution | Sized for a small team | Two tracks: agent-executable engineering, human-gated research |
| Dropped | — | Word-level attribution, continuous colour projection as the centrepiece |
| Added | — | Reference corpus, move classifier, edit log, source grounding, generation pipeline |

### What changed in revision 3

D-026 replaces the epistemic class design above; the revision 2 table is history.
Nothing here reports a measurement or a gate result.

| Area | Revision 2 | Revision 3 |
|---|---|---|
| Representation | Hard classes | Graded dimensions; classes are optional regions kept only if the data shows them |
| Ground truth | Expert labels | Two independent measurements that must agree; no human ground truth |
| Unit | Sentence assumed | Clause, sentence, 2- and 3-sentence windows compared empirically |
| G-01 | Reliability of classes against the expert | Stable, consistent measurability across the corpus |
| Expert's role in this layer | Labelling | Sanity-check a few extreme examples per dimension; D-023 still governs what is shown |

---

## 1. Goal

**Stage 1 — assisted writing.** An expert writes a report in a WYSIWYG Markdown editor. Overlays first show where each passage sits on the epistemic dimensions and flag gaps such as a claim with no reasoning behind it. Expected sequences and off-register passages belong to the later publication-category style layer. Rewrites are proposed on request.

**Stage 2 — automatic writing.** Given source material (measurements, findings, observations), the system drafts the report in the genre's patterns. The expert reviews it in the same editor, with the same overlays pointing at the weak spots.

Stage 1 is a goal in itself and also the data source for stage 2: every expert correction of a machine draft is a training pair.

---

## 2. Core concepts

D-026 defines the epistemic layer as graded dimensions per unit, measured across
**all 65 documents**, regardless of genre. The starting dimensions are **attributed vs own**;
**inferred vs observed or recorded**; **general vs particular**; **prescriptive vs descriptive**;
and **hedged vs asserted**. Classes are optional regions in this space, kept only if the data
shows them, rather than forced single-class choices.

Two independent measurements must agree:

- Transparent linguistic markers: reporting verbs and citations, deontic modals, hedges,
  tense and specificity, causal connectives.
- Concept directions in local BGE-M3 embedding space, built from model-written contrast pairs
  with the same content at both poles, not human-labelled; every unit is projected onto them.

The structure check removes topic directions, then tests whether natural clusters remain on
these dimensions across the whole corpus. The unit is chosen empirically by comparing clauses,
sentences and windows of 2 or 3 sentences, keeping the most stable and coherent scores.
Validation uses no human ground truth: stability across models and seeds; agreement between
markers and directions; downstream usefulness in predicting document position and helping the
G-02 critic flag a claim without support. The operator only sanity-checks a few extreme examples
per dimension. D-023's iterate-and-audit bar applies to results shown to the operator.

D-025's two-layer order remains: establish epistemic reliability through G-01 first, then take
up publication-category structure, typical sequences and style (later gate G-12). G-02 uses the
epistemic dimensions first and adds category style when available. What the expert writes and
its reference corpus remain open; neither blocks the epistemic layer.

| Term | Meaning |
|---|---|
| **Genre** | A publication category whose structure, typical sequences and style form the later layer |
| **Move** | A unit's position on the graded epistemic dimensions (D-026), across the whole corpus and independent of genre; a class only if the data supports that region |
| **Pattern model** | Universal epistemic dimension scorers first; later category structure, typical sequences, exemplars and register profile |
| **Fast layer** | Linguistic markers and embedding direction projections for epistemic dimensions. Milliseconds, runs on every edit |
| **Slow layer** | An LLM reviewing a section. Seconds, runs in parallel; its role for epistemic dimensions is open (D-026 does not specify) |
| **Source item** | A piece of input material (a measurement, a finding, a photo note) that report text can be traced to |
| **Edit log** | Stored pairs of machine text before and expert text after |

---

## 3. Design invariants

| # | Invariant | Enforced by |
|---|---|---|
| I1 | Markdown is the only source of truth for the document. The editor never shows raw syntax; shortcuts inject it | Round-trip test suite |
| I2 | No embedding comparison across granularity levels. One exception (D-028): a concept direction learned from sentences may score windows of 2 or 3 sentences | Level-tagged vector types + lint rule |
| I3 | The colour legend is fixed per genre. A move's colour never changes; application to graded epistemic dimensions is open (D-026 does not specify) | Legend stored with the pattern model, not computed |
| I4 | Every signal carries confidence, a method reference and its layer (provisional or confirmed) | Required fields on the `Signal` type |
| I5 | No edit is applied without a user action on a visible diff. Automatic drafts are never marked final without expert review | No auto-apply code path; draft status field |
| I6 | A capability whose gate has not passed stays behind a flag | CI check against the gate registry |
| I7 | Every expert change to machine-generated text is logged, locally | Edit-log hook on accept, reject and manual edit |
| I8 | Pattern fit is never presented as correctness | Naming rules + method text on every signal |
| I9 | Reports and corpus stay on the machine by default. Remote models are opt-in per session | Network guard in the analysis service |

---

## 4. System overview

```
┌────────────────────────────────────────────────────────────────┐
│  OFFLINE (epistemic first; category style later)                │
│  Whole corpus ─► markers + BGE-M3 directions ─► Pattern model │
│  (65 documents)   agreement + stability + structure check      │
│                   operator sanity check of extremes           │
└───────────────────────────────┬────────────────────────────────┘
                                │ pattern model, exemplars, legend
┌───────────────────────────────▼────────────────────────────────┐
│  CLIENT                                                        │
│  Editor (Milkdown / ProseMirror) ◄── overlays (decorations)    │
│        │ transactions                    ▲ signals             │
│  Document model: markdown ⇄ doc · node IDs · hashes · dirty set│
└────────┬───────────────────────────────────────────────────────┘
         │ dirty nodes
┌────────▼───────────────────────────────────────────────────────┐
│  ANALYSIS SERVICE (local)                                      │
│                                                                │
│  FAST LAYER (every edit)        SLOW LAYER (in parallel)       │
│  markers + projections         LLM section review             │
│  dimensions · sequence         epistemic role open (D-026)    │
│  · register · support           · entailment checks            │
│        │   provisional                 │   confirmed           │
│        └──────────────┬────────────────┘                       │
│                       ▼                                        │
│              signals ─► client                                │
│                                                                │
│  GENERATION                                                    │
│  exemplar retrieval ─► LLM candidates ─► critic ─► panel/diff  │
└────────┬───────────────────────────────────────────────────────┘
         │ accept / reject / manual edit
┌────────▼───────────────────────────────────────────────────────┐
│  EDIT LOG (local) ─► training pairs ─► fine-tuning (stage 2)   │
└────────────────────────────────────────────────────────────────┘
```

The slow layer's role for epistemic dimensions is open (D-026 does not specify); the
confirmed output path does not prescribe epistemic confirmation. Epistemic colour and legend
representation are also open (D-026 does not specify), as detailed in section 5.7.

---

## 5. Subsystems

### 5.1 Reference corpus and source grounding

The universal epistemic layer is defined and measured across the whole corpus of 65 documents (D-026). It does not wait for a genre split. Selection of good reference writing for a publication category belongs to the later style layer; the expert's writing target and reference corpus remain open.

- **Ingestion** converts reports to Markdown with the same document model the editor uses.
- **Epistemic dimensions** follow D-026: graded scores from linguistic markers and concept directions, with optional class regions only if the data shows them.
- **Measurement evidence** for G-01 is stability, marker/direction agreement and downstream usefulness without human ground truth, plus a structure check after topic removal. The operator sanity-checks extremes; results shown must meet D-023. Product use remains gated by G-01.
- **Source items** are stored as first-class objects. Text spans link to the items they rest on.

→ `todo-09-corpus.md`

### 5.2 Document model

Unchanged in substance from revision 1: Markdown ⇄ ProseMirror with idempotent round-trip, persistent node IDs in a sidecar file, hierarchy derived from Markdown structure (section → block → sentence), content hashes and dirty sets. New: the sidecar also binds a document to a genre and stores span-to-source links.

→ `todo-03-document-model.md`

### 5.3 Embedding service

Local service with a content-hash cache. The unit is chosen by the D-026 comparison of clauses, sentences and 2- or 3-sentence windows; the sentence remains the working default until then. D-026 uses BGE-M3 for concept directions. G-03 retains its model and chunking comparison on move classification and exemplar retrieval; how its classification task applies to graded dimensions is open (D-026 does not specify). Per-level whitening is one arm of that gate and ships only if it wins.

→ `todo-02-embedding.md`

### 5.4 Pattern model

The epistemic dimension scorers are first. Category-specific structure, typical sequences and style follow only after G-01 establishes reliability (D-025; queued G-12):

1. **Epistemic dimension scorers.** A transparent marker scorer and projection onto BGE-M3 concept directions built from model-written contrast pairs. Their measurements must agree. A supervised head trained on labels is not part of D-026; whether a classifier head is trained later is open (D-026 does not specify).
2. **Sequence model (later category layer).** Typical sequences and structure per publication category. Starts simple (transition statistics) so its judgments are explainable.
3. **Exemplar index.** Retrieve by epistemic dimensions first; the matching rule is open (D-026 does not specify); category style adds category-specific matching later.
4. **Register profile (later category layer).** What the category sounds like, measured with style embeddings against the corpus and against default LLM output.

→ `todo-04-analysis.md`

### 5.5 Fast/slow analysis

These are execution layers, distinct from D-025's epistemic and category-style layers. Epistemic
dimensions use markers and projections in the fast layer; their slow-layer role is open
(D-026 does not specify). Category style is not a prerequisite.

| | Fast layer | Slow layer |
|---|---|---|
| Method | Markers + direction projections (epistemic dimensions) | LLM with section context; epistemic role open (D-026 does not specify) |
| Latency | Milliseconds | Seconds |
| Trigger | Every edit, changed units (sentence working default) | In parallel, edited section + uncertain units; epistemic routing open (D-026 does not specify) |
| Output status | Provisional | Confirmed |
| Cached by | Content hash | Content hash + context hash |

Rules:

- **Division of labour.** The fast layer computes epistemic dimensions and similarity. The slow layer owns judgments and explanations for other signals; its role for dimensions is open (D-026 does not specify). The slow layer mostly adds flags to a stable picture.
- **Triage.** Only uncertain units and edited sections go to the slow layer; whether and how epistemic scores trigger it is open (D-026 does not specify).
- **Staleness.** A slow result for text that has since changed is discarded.
- **Distillation.** Training a supervised epistemic head on labels is not part of D-026. Whether one is trained later is open (D-026 does not specify).
- **Visibility policy** is set by the measured disagreement rate (gate G-04): low disagreement shows provisional results immediately; high disagreement hides them until confirmed. What disagreement means for graded epistemic scores is open (D-026 does not specify).

→ `todo-04-analysis.md`

### 5.6 Signals

| Signal | Fast layer | Slow layer | Gate |
|---|---|---|---|
| **Epistemic dimensions** | Linguistic markers + concept-direction projections | open (D-026 does not specify) | G-01, G-04 |
| **Sequence fit (later category layer)** | Sequence model over move labels | LLM review of section structure | G-05 |
| **Register fit (later category layer)** | Style distance to the genre profile | LLM names the off-register feature | G-06 |
| **Support** | Retrieve candidate evidence for a conclusion | Entailment check | G-07 |
| **Redundancy** | Within-level similarity, across sections | LLM separates repetition from intentional recap | G-04 |
| **Topic** (optional overlay) | Within-level clusters | — | G-11 |

None of these is a quality score. Each is named for what it measures.

### 5.7 Frontend overlays

Colour is the expert's main channel.

- **Epistemic dimensions to colour:** open (D-026 does not specify). How I3's fixed per-genre legend applies to graded dimensions is also open (D-026 does not specify).
- **Second channel = fit.** Underline or saturation marks off-register, unsupported or out-of-place passages.
- **Provisional vs confirmed.** Fast-layer results render lighter or outlined; confirmed results render solid.
- **Granularity toggle.** Section: margin ribbon showing the move sequence, with markers for missing or misplaced moves. Paragraph and sentence: epistemic tint mapping is open (D-026 does not specify).
- **Inspector.** Hovering any mark explains what it means, how confident the system is and which layer produced it.
- **Off** is a first-class state.

→ `todo-05-visualization.md`

### 5.8 Editor

WYSIWYG Markdown on **Milkdown** (MIT, built on ProseMirror), with overlays as ProseMirror decorations. Formatting shortcuts inject Markdown; the author's stylistic conventions are preserved on save. No analysis feature can block typing.

→ `todo-06-editor.md`

### 5.9 Proposals and verification

**Generate.** For a selected passage: retrieve exemplars by epistemic dimensions from the corpus (matching rule open (D-026 does not specify)), give them to the LLM with the passage and its section context, produce several candidates.

**Verify.** A panel of separate checks, never one score:

| Axis | Method |
|---|---|
| Move preserved | Epistemic dimensions; preservation criterion and slow-layer role open (D-026 does not specify) |
| Meaning preserved | Bidirectional entailment |
| Support preserved | Numbers, units and source links unchanged or still entailed |
| Register fit | Distance to the genre profile, before and after |
| Grammar | Grammar-correction model |
| Length delta | Reported, not judged |

A candidate that changes meaning is filtered (and countable, and viewable on request). Everything else is shown with its panel. The expert decides.

An LLM is not used as the final judge of a candidate's quality: position, verbosity and self-preference biases are well documented.

→ `todo-07-proposals.md`

### 5.10 Edit log

Every accept, reject and manual correction of machine text is stored locally as a pair with context: genre, section, move, the candidate, the final text, and the panel values. This is the dataset for fine-tuning and for measuring the remaining gap between LLM default style and the genre.

→ `todo-07-proposals.md`

### 5.11 Automatic drafting (stage 2)

```
source items ─► plan (move sequence from the pattern model)
             ─► per move: retrieve exemplars + relevant source items
             ─► generate candidates
             ─► critic: move · register · support against sources · numbers
             ─► assemble draft
             ─► expert review in the editor, overlays on weak spots
             ─► corrections ─► edit log
```

Category-pattern planning and register matching above belong to the later style layer, after
epistemic reliability; they are not prerequisites for initial G-02 epistemic steering.

A generated sentence that cannot be traced to a source item is flagged, never silently kept. Fine-tuning on the edit log starts once enough pairs exist (gate G-10).

→ `todo-07-proposals.md`

### 5.12 Evaluation

Two tiers. **Own corpus:** for the epistemic layer, D-026 validation (stability, marker/direction agreement and downstream usefulness), a structure check and the operator's sanity check of extremes, without human ground truth. Support links and blind preference judgments remain evidence for the later gates, unchanged. **Public benchmarks:** used only to check that components work at all.

→ `todo-08-evaluation.md`

---

## 6. Gates

Thresholds are proposals. Confirm or change each one before its run; after that it is fixed.

| ID | Question | Proposed threshold | If it fails |
|---|---|---|---|
| **G-01** | Are the epistemic dimensions measurable stably and consistently across the corpus? | to be proposed from the first pilot and confirmed by the operator before the gate run (D-026 gives none) | stop and rethink the premise |
| **G-02** | Do exemplars + critic steer output using epistemic dimensions first (including flagging a claim without support), category style later? | Expert prefers steered over baseline in ≥ 70 % of blind pairs | Fine-tuning becomes the only route; stage 1 continues as data collection |
| G-03 | Which embedding model and chunking strategy? | Beats baseline on move classification and exemplar retrieval | Use the best general-purpose model |
| G-04 | Is the fast layer close enough to the slow layer? | Disagreement ≤ 10 %: show provisional. Above 30 %: hide until confirmed | Slow layer only for that signal |
| G-05 | Does the sequence model find missing and misplaced moves? | Precision ≥ 0.7 at recall ≥ 0.5 on perturbed reports; ≤ 1 false flag per good report | Sequence fit from the slow layer only |
| G-06 | Does register fit separate genre text from default LLM text? | AUC ≥ 0.8 on content-controlled pairs | Register from the slow layer only |
| G-07 | Does support mapping find the evidence for a conclusion? | Recall@5 ≥ 0.8; unsupported-conclusion precision ≥ 0.6 | Manual linking only |
| G-08 | Does meaning-preservation checking agree with the expert? | Agreement ≥ 0.6; silent filter at ≥ 0.95 precision | Show every candidate, filter nothing |
| G-09 | Is the overlay legible and learnable? | Legend recall ≥ 90 % after one session; no significant reading penalty; colour-blind safe | Margin-only rendering |
| G-10 | Does fine-tuning on the edit log beat exemplars + critic? | Expert prefers it in blind pairs; no verbatim corpus leakage | Stay with exemplars + critic |
| G-11 | (Optional) Does a topic overlay add anything? | ≥ 3 findings the expert did not already know | Leave the overlay out |
| G-12 (queued) | Can publication-category structure, typical sequences and style be identified reliably for style matching? | Expert to define | Expert to decide; does not replace G-01 |

G-01 and G-02 are fatal gates. Neither needs an editor. G-12 depends on G-01 passing;
category sequence/register work (G-05/G-06) belongs to that later layer. Its detailed
relationship to G-12 remains to be specified when category work is taken up.

For graded epistemic scores, what G-04's "disagreement" means is open (D-026 does not specify);
the existing policy above does not define a graded-score metric.

**Open after D-026** — each is open (D-026 does not specify):

- Numerical thresholds for G-01; propose from the first pilot and confirm before the gate run.
- Mapping graded dimensions to colour and applying I3's fixed legend.
- Whether a classifier head is trained later.
- The slow layer's role for epistemic dimensions, including routing and confirmation.
- What G-04 disagreement means for graded scores.
- Dimension-based exemplar matching and the move-preservation criterion.
- How G-03's existing classification task applies to graded dimensions.

→ `todo-01-experiments.md`

---

## 7. Execution model

Two tracks run in parallel.

- **Track E — engineering.** No research risk, mechanical acceptance checks, suited to agent execution: document model, editor, embedding service, cache, corpus ingestion, annotation tooling, harness.
- **Track R — research.** Gated on expert judgment: epistemic thresholds and sanity checks; later corpus selection, annotation, blind comparisons and gate verdicts.

Every task in the todo files is marked:

| Marker | Meaning |
|---|---|
| `[A]` | Agent-executable. Has a stated mechanical check |
| `[H]` | Human-gated. Needs the expert's judgment |
| `[A→H]` | Agent prepares, human decides |

Expert attention remains scarce, but expert labelling is no longer the critical path for the epistemic layer (D-026). `[H]` items remain for thresholds, sanity checks and later gates.

---

## 8. Technology stack

| Layer | Choice | Reason |
|---|---|---|
| Editor | Milkdown (ProseMirror) | Open source, WYSIWYG Markdown, decorations |
| Markdown | remark / mdast | Real AST, round-trip control |
| Sentence splitting | PySBD or spaCy | Regex splitting breaks on abbreviations and decimals |
| Embeddings | BGE-M3 for D-026 concept directions; G-03 model comparison retained, its application to graded dimensions open (D-026 does not specify) | Local, long context |
| Epistemic scorers | Linguistic markers + BGE-M3 concept-direction projections | D-026 measurement; a later classifier head is open (D-026 does not specify) |
| Sequence model | Transition statistics first | Explainable flags |
| Register | Style embeddings (LUAR, StyleDistance) + corpus-vs-LLM classifier | Measures the taste gap directly |
| Entailment | Local NLI model | Support and meaning checks |
| LLM | Any local model behind an OpenAI-compatible endpoint | Local by default (I9) |
| Fine-tuning | LoRA adapters | Small data, cheap to retrain |
| Storage | LMDB for vectors, SQLite for labels and edit log | Embedded, no server |
| App shell | Tauri or Electron | Local files and models |

---

## 9. Phasing

| Phase | Track R (human-gated) | Track E (agents) | Exit criterion |
|---|---|---|---|
| **0** | Corpus-wide dimension measurements, unit comparison, structure check, validation and sanity check of extremes; **G-01**, epistemic **G-02** | Harness, corpus ingestion, annotation tool, document model, embedding service | Both fatal gates pass, or stop |
| **1** | G-03; later category work: G-12, G-05, G-06 | Epistemic dimension scorers and exemplars first; category sequence/register later | Epistemic dimensions meet D-026 validation; numerical thresholds open (D-026 does not specify) |
| **2** | G-09 | Editor, overlays, legend | Expert can read a report's structure from the overlay |
| **3** | G-04 | Two-layer live analysis; epistemic slow-layer role open (D-026 does not specify) | Live overlay is stable and trusted |
| **4** | G-07, G-08 | Proposals, verification panel, edit log | Stage 1 complete: assisted writing in daily use |
| **5** | Blind review of drafts | Source grounding, automatic drafting, review flow | Expert accepts drafts with bounded corrections |
| **6** | G-10 | Fine-tuning pipeline from the edit log | Fine-tuned model beats exemplars + critic, or is dropped |
| **7** | — | Hardening, packaging | — |

---

## 10. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Epistemic dimensions cannot be measured stably and consistently across the corpus | **fatal** | G-01 first; D-026 validation without human ground truth |
| Markers and directions may agree because they share surface cues rather than measure the same thing | high | D-026 stability across models and seeds, topic-removal structure check and downstream usefulness checks |
| Scores validated without human ground truth may be stable yet not mean what their names say | high | Operator sanity check of extremes, downstream checks and D-023 audits |
| Publication categories lack reliable style patterns | high | Later G-12; no genre split prerequisite for G-01 |
| Steering does not improve epistemic use; later, category style | high | G-02 epistemic first, category style when available; fine-tuning as fallback |
| Corpus too small or unevenly good | high | Expert selection; split by document; report sample sizes with every result |
| Model-written contrast pairs may encode the wrong distinction and propagate it through direction scores | high | Marker/direction agreement, stability and downstream checks; operator sanity check of extremes and D-023 audits; no supervised epistemic head on labels in D-026 |
| Pattern fit mistaken for correctness | high | I8; support checks as a separate signal |
| Layers disagree visibly and erode trust | medium | Provisional vs confirmed rendering; G-04 visibility policy |
| Output becomes formulaic beyond what the genre requires | medium | Register target is the corpus, not a template; expert review of drafts |
| Confidential reports leave the machine | medium | I9 |

---

## 11. Non-goals

- Collaborative editing, cloud sync, accounts
- A general writing assistant for arbitrary prose
- Word-level attribution
- Any claim that the tool measures writing quality or factual correctness
- Retrieval across a note vault
