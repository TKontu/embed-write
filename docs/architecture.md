# Architecture — Semantic Text Workbench

**Status:** design, pre-implementation · revision 4, aligned with D-039 and D-040 throughout (2026-12-06, rows AR-01 to AR-03; revision 3: D-026)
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

### What changed in revision 4

D-039 (operator) and D-040 refocus the work; where revision 3 differs, it is history. Revision 4 aligns sections 2, 5.4, 5.6, 5.7 and the gate rows G-01, G-05, G-12 (row AR-01), then sections 1, 4, 5.1, 5.5 and the G-02 row (row AR-02); in sections 5.9 onward, 7 and 9 (row AR-03), D-039 still outranks this document.
Nothing here reports a measurement or a gate result.

| Area | Revision 3 | Revision 4 |
|---|---|---|
| Primary target | Graded epistemic dimensions; the grounds critic in practice | Moves (the role of a sentence, paragraph and section), then structure, then placement |
| Move | A position on the epistemic dimensions | An abstract, cross-genre role discovered across the corpus: "why does this sentence exist" |
| Epistemic dimensions | The layer itself | Features of moves, and a rival in the recovery test |
| Sequences | Deferred to the later category layer | Structure of moves inside paragraphs and sections is primary; category style stays later |
| Grounds flag | Via the G-02 critic | Kept; resumes after the primary focus works |

---

## 1. Goal

**Stage 1 — assisted writing.** An expert writes a report in a WYSIWYG Markdown editor. Overlays first show the move each sentence, paragraph and section performs (why it exists), how moves follow and mix inside paragraphs and sections against the patterns found across the corpus, and sentences that would fit better in another paragraph (D-039). The epistemic dimensions are features of moves. The flag for a claim with no stated grounds is kept and resumes after moves, structure and placement work. Off-register passages and category-specific sequences belong to the later publication-category style layer. Rewrites are proposed on request.

**Stage 2 — automatic writing.** Given source material (measurements, findings, observations), the system drafts the report in the genre's patterns. The expert reviews it in the same editor, with the same overlays pointing at the weak spots.

Stage 1 is a goal in itself and also the data source for stage 2: every expert correction of a machine draft is a training pair.

---

## 2. Core concepts

D-039 sets the primary target as **moves**, in three steps, made to work reliably in this order:

1. **Role.** Each sentence (and paragraph, section) is assigned to abstract, cross-genre move
   categories discovered across **all 65 documents**: "why does this sentence exist" (for example
   topic description, theoretical background, detailed problem statement).
2. **Structure.** How moves sequence and mix inside paragraphs and sections, and which patterns a
   kind of document follows. Good writing blends roles, so the model describes patterns, never a
   rule of one role per paragraph.
3. **Placement.** Whether a sentence sits in the right paragraph, or would fit better in another.

The same machinery must carry other kinds of writing later; the first target is the report corpus.

D-040 fixes the method. The inventory is discovered first (at most eight moves and `other`; a move is
a role, not an epistemic class, a topic or a section heading; boundaries get a decision procedure),
from two sources compared with each other: label-free clusters of sentence vectors with the
document's mean removed, and LLM readers' free answers to "why does this sentence exist" (row
MV-09). A move counts as **recovered reliably** when, on fresh sentences from held-out documents,
two independent instruments give the same move: LLM readers given the inventory, and a probe on the
stored embeddings trained on their agreed labels, which must beat every rival (position, heading,
document, subject area, length and the epistemic probe scores), per move and overall and on each
reader alone, in one review-gated run (D-034; rows MV-10 and its run). Measured, not human-labelled
(D-026); D-023's quality bar applies to results shown to the operator.

The **epistemic dimensions** of D-026 (attributed vs own, inferred vs observed, general vs
particular, prescriptive vs descriptive, hedged vs asserted; the probe for four of them passed EP-52,
LLM-built labels, not a gate result) are kept as **features** of moves, not the product, and serve as a rival in the recovery test.
Their measurement rules (markers and concept directions that must agree) stand as written in D-026.

The **grounds flag** ("this claim has no stated grounds") is kept as a planned feature and resumes
after the primary focus works; until then no new critic or G-02 lane. Publication-category style and
register stay a later layer (G-12).

| Term | Meaning |
|---|---|
| **Genre** | A publication category; its register and category-specific style form the later layer (G-12) |
| **Move** | An abstract, cross-genre role of a sentence, paragraph or section, discovered across the corpus (D-039, D-040): why the unit exists |
| **Pattern model** | Move assignment first, then move structure and placement; epistemic dimension scorers as features; later exemplars by category and register profile |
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
│  OFFLINE (moves first; category style later)                   │
│  Whole corpus ─► move inventory + readers + embedding probe    │
│  (65 documents)   ─► Pattern model: moves, structure, placement│
│                   epistemic dimensions as features of moves    │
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
│  markers + projections          LLM section review             │
│  features · similarity          move roles open (D-040)        │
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

Which instrument of the recovery test (the LLM readers or the embedding probe) serves the fast
layer and which the slow layer is open (D-040 does not specify), except that the probe gives no move label in the product (D-085). The grounds flag resumes after the primary focus works;
no new critic work until then (D-039). Colour and legend are detailed in section 5.7.

---

## 5. Subsystems

### 5.1 Reference corpus and source grounding

Moves are discovered and measured across the whole corpus of 65 documents (D-039, D-040); they do not wait for a genre split. Selection of good reference writing for a publication category belongs to the later style layer; the expert's writing target and reference corpus remain open.

- **Ingestion** converts reports to Markdown with the same document model the editor uses.
- **Membership.** Nearly every sentence carries its document, section and source paragraph (rows MV-08, MV-11; see row MV-11 for the measured share), so moves can be read per paragraph and section.
- **Moves** are an abstract, cross-genre inventory found by clustering and LLM readers (MV-09, a kill test) and shown recovered reliably only by the review-gated MV-10 run (D-040): LLM readers and an embedding probe give the same move on fresh sentences from held-out documents, and the probe beats every rival. LLM-built, measured, not human-labelled (D-026).
- **Epistemic dimensions** follow D-026 and serve as features of moves: graded scores from linguistic markers and concept directions. Optional class regions are kept only if the data shows them. Their measurement evidence for G-01 is stability, marker/direction agreement and downstream usefulness without human ground truth, plus a structure check after topic removal. The operator sanity-checks extremes; results shown must meet D-023. Product use remains gated by G-01.
- **Source items** are stored as first-class objects. Text spans link to the items they rest on.

→ `todo-09-corpus.md`

### 5.2 Document model

Unchanged in substance from revision 1: Markdown ⇄ ProseMirror with idempotent round-trip, persistent node IDs in a sidecar file, hierarchy derived from Markdown structure (section → block → sentence), content hashes and dirty sets. New: the sidecar also binds a document to a genre and stores span-to-source links.

→ `todo-03-document-model.md`

### 5.3 Embedding service

Local service with a content-hash cache. The unit is chosen by the D-026 comparison of clauses, sentences and 2- or 3-sentence windows; the sentence remains the working default until then. D-026 uses BGE-M3 for concept directions. G-03 retains its model and chunking comparison on move classification and exemplar retrieval; how its classification task applies to graded dimensions is open (D-026 does not specify). Per-level whitening is one arm of that gate and ships only if it wins.

→ `todo-02-embedding.md`

### 5.4 Pattern model

Built in D-039's order; each part is made to work before the next is relied on:

1. **Move assignment.** LLM readers given the inventory and a probe on the stored sentence embeddings trained on their agreed labels (D-040). These are the two instruments of the recovery test; their roles in the fast and slow layers are open (D-040 does not specify), except that the probe gives no move label in the product (D-085). Rows MV-08 and MV-11 give each sentence its paragraph and section; how a paragraph or section gets a move is open.
2. **Epistemic dimension scorers (features).** The marker scorer and the BGE-M3 concept-direction projections of D-026 stay as D-026 defines them; the four EP-52 probe scores serve as features of moves and as a rival in the recovery test (D-040).
3. **Structure model.** Typical sequences and mixtures of moves inside paragraphs and sections and per kind of document. Starts simple (transition statistics, `analysis/transitions.py`, and the detectors) so its judgments are explainable; patterns, not one role per paragraph. Its rows are written when MV-08 and MV-09 are merged; the work follows the MV-10 run (D-040).
4. **Placement.** Whether a sentence fits its paragraph better than another, first tested by perturbation (a sentence moved to another paragraph of the same document) against a rival that uses topical similarity alone.
5. **Exemplar index and register profile (later).** The matching rule is open (D-040 does not specify); category-specific matching and the register profile belong to the later category layer (G-12).

→ `todo-04-analysis.md`, `todo-09-corpus.md` (MV rows)

### 5.5 Fast/slow analysis

These are execution layers, distinct from D-025's epistemic and category-style layers. Moves,
structure and placement come first (D-039); the epistemic dimensions are features computed in the
fast layer from markers and projections. Which move instrument runs in which layer is open
(D-040 does not specify). Category style is not a prerequisite.

| | Fast layer | Slow layer |
|---|---|---|
| Method | Markers + direction projections (features); move instrument open (D-040 does not specify) | LLM with section context; move role open (D-040 does not specify) |
| Latency | Milliseconds | Seconds |
| Trigger | Every edit, changed units (sentence working default) | In parallel, edited section + uncertain units; routing open (D-040 does not specify) |
| Output status | Provisional | Confirmed |
| Cached by | Content hash | Content hash + context hash |

Rules:

- **Division of labour.** The fast layer computes features and similarity; whether it also gives a provisional move is open (D-040 does not specify). The slow layer owns judgments and explanations; whether it confirms moves is open (D-040 does not specify). The slow layer mostly adds flags to a stable picture.
- **Triage.** Only uncertain units and edited sections go to the slow layer; what makes a unit uncertain is open (D-040 does not specify).
- **Staleness.** A slow result for text that has since changed is discarded.
- **Distillation.** The linear embedding probe of D-040 (trained on the readers' agreed move labels) does not serve as a distilled head and gives no move label in the product (D-085, after MV-31); it may serve as a warning on the reader's label if MV-34 reads for it (D-086). A fine-tuned encoder that reads the whole section is tested by row MV-36 (D-088); the hardware does not limit the choice (D-087). Where the product gives move notes on the user's own machine (I9), the reader is a local language model, if MV-32 does not read against it; in the fast or the slow layer is open.
- **Visibility policy** is set by the measured disagreement rate (gate G-04): low disagreement shows provisional results immediately; high disagreement hides them until confirmed. What disagreement means for moves (D-040 does not specify) and for graded epistemic scores (D-026 does not specify) is open.

→ `todo-04-analysis.md`

### 5.6 Signals

| Signal | Fast layer | Slow layer | Gate |
|---|---|---|---|
| **Move** | open (not the embedding probe, D-085) | open (the LLM readers are the other instrument) | recovery test MV-10 (not a gate), G-04 |
| **Structure fit** | Structure model over move labels | LLM review of section structure | G-05 |
| **Placement** | Fit of a sentence to its paragraph against the others | open (D-040 does not specify; rows written when MV-08 and MV-09 are merged, the work follows the MV-10 run) | none yet |
| **Epistemic dimensions** (features of moves) | Linguistic markers + concept-direction projections | open (D-026 does not specify) | G-01, G-04 |
| **Register fit (later category layer)** | Style distance to the genre profile | LLM names the off-register feature | G-06 |
| **Support** (grounds flag; resumes after the primary focus, D-039) | Retrieve candidate evidence for a conclusion | Entailment check | G-07 |
| **Redundancy** | Within-level similarity, across sections | LLM separates repetition from intentional recap | G-04 |
| **Topic** (optional overlay) | Within-level clusters | — | G-11 |

None of these is a quality score. Each is named for what it measures.

### 5.7 Frontend overlays

Colour is the expert's main channel.

- **Colour = move.** Each move of the inventory has a fixed colour (I3). Colour per move follows I3 and the original plan; D-039 and D-040 do not state it, so it is provisional. How epistemic features are shown is open.
- **Second channel = fit.** Underline or saturation marks out-of-place sentences (placement) and breaks in move structure; off-register and unsupported passages follow with their later layers.
- **Provisional vs confirmed.** Fast-layer results render lighter or outlined; confirmed results render solid.
- **Granularity toggle.** Section: margin ribbon showing the move sequence, with markers for missing or misplaced moves. Paragraph and sentence: move tint; a paragraph shows its mixture of moves, not one role.
- **Inspector.** Hovering any mark explains what it means, how confident the system is and which layer produced it.
- **Off** is a first-class state.

→ `todo-05-visualization.md`

### 5.8 Editor

WYSIWYG Markdown on **Milkdown** (MIT, built on ProseMirror), with overlays as ProseMirror decorations. Formatting shortcuts inject Markdown; the author's stylistic conventions are preserved on save. No analysis feature can block typing.

→ `todo-06-editor.md`

### 5.9 Proposals and verification

**Generate.** For a selected passage: retrieve exemplars by move from the corpus, with the epistemic dimensions as features (matching rule open; D-040 does not specify), give them to the LLM with the passage and its section context, produce several candidates.

**Verify.** A panel of separate checks, never one score:

| Axis | Method |
|---|---|
| Move preserved | The move (D-039) is unchanged; how that is measured and the slow-layer role are open |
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

The move plan comes from the structure model, after moves are recovered reliably (D-039, D-040).
Category register matching belongs to the later style layer. The critic's grounds check resumes
after the primary focus works (D-039).

A generated sentence that cannot be traced to a source item is flagged, never silently kept. Fine-tuning on the edit log starts once enough pairs exist (gate G-10).

→ `todo-07-proposals.md`

### 5.12 Evaluation

Two tiers. **Own corpus:** for moves, the review-gated MV-10 recovery run (D-040: LLM readers and an embedding probe give the same move on fresh sentences from held-out documents, and the probe beats every rival); for the epistemic dimensions as features, D-026 validation (stability, marker/direction agreement, downstream usefulness and a structure check) with the operator's sanity check of extremes. Both without human ground truth. Support links and blind preference judgments remain evidence for the later gates, unchanged. **Public benchmarks:** used only to check that components work at all.

→ `todo-08-evaluation.md`

---

## 6. Gates

Thresholds are proposals. Confirm or change each one before its run; after that it is fixed.

| ID | Question | Proposed threshold | If it fails |
|---|---|---|---|
| **G-01** | Are the epistemic dimensions measurable stably and consistently across the corpus? (Since D-039 they are features of moves; whether moves are recovered reliably is the MV-10 run, D-040) | to be proposed from the first pilot and confirmed by the operator before the gate run (D-026 gives none) | stop and rethink the premise |
| **G-02** | Do exemplars + critic steer output using epistemic dimensions first (including flagging a claim without support), category style later? (Kept, resumes after moves, structure and placement work; no new critic or G-02 lane until then, D-039) | Expert prefers steered over baseline in ≥ 70 % of blind pairs | Fine-tuning becomes the only route; stage 1 continues as data collection |
| G-03 | Which embedding model and chunking strategy? | Beats baseline on move classification and exemplar retrieval | Use the best general-purpose model |
| G-04 | Is the fast layer close enough to the slow layer? | Disagreement ≤ 10 %: show provisional. Above 30 %: hide until confirmed | Slow layer only for that signal |
| G-05 | Does the structure model find missing and misplaced moves? (Primary since D-039, after the MV-10 run; no longer deferred to the category layer) | High-precision, low-recall advisory flags: precision ≥ 0.80, ≤ 0.50 false flags per unperturbed document, conservative recall ~0.14–0.28 (re-scoped by operator ruling D-190 Option C1 from P ≥ 0.70 @ R ≥ 0.50, ≤ 1 FF/doc) | Structure fit from the slow layer only |
| G-06 | Does register fit separate genre text from default LLM text? | AUC ≥ 0.8 on content-controlled pairs | Register from the slow layer only |
| G-07 | Does support mapping find the evidence for a conclusion? | Recall@5 ≥ 0.8; unsupported-conclusion precision ≥ 0.6 | Manual linking only |
| G-08 | Does meaning-preservation checking agree with the expert? | Agreement ≥ 0.6; silent filter at ≥ 0.95 precision | Show every candidate, filter nothing |
| G-09 | Is the overlay legible and learnable? | Legend recall ≥ 90 % after one session; no significant reading penalty; colour-blind safe | Margin-only rendering |
| G-10 | Does fine-tuning on the edit log beat exemplars + critic? | Expert prefers it in blind pairs; no verbatim corpus leakage | Stay with exemplars + critic |
| G-11 | (Optional) Does a topic overlay add anything? | ≥ 3 findings the expert did not already know | Leave the overlay out |
| G-12 (queued) | Can publication-category style and register be identified reliably for style matching? (Move structure is primary, G-05; D-039) | Expert to define | Expert to decide; does not replace G-01 |

G-01 and G-02 are fatal gates as written; since D-039 the decisive early test is the MV-10 recovery run, and G-02 waits behind the primary focus. Neither needs an editor. G-12 depends on G-01 passing. Thresholds are unchanged by D-039.
G-02's critic work (the grounds flag) is paused until the primary focus works (D-039). Move
structure (G-05) follows the MV-10 recovery run; category register (G-06) belongs to the later
layer with G-12, whose detailed relationship remains to be specified when category work is taken up.

For graded epistemic scores, what G-04's "disagreement" means is open (D-026 does not specify);
the existing policy above does not define a graded-score metric.

**Open after D-026** — each is open (D-026 does not specify):

- Numerical thresholds for G-01; propose from the first pilot and confirm before the gate run.
- Mapping graded dimensions to colour and applying I3's fixed legend.
- Whether a classifier head is trained later.
- The slow layer's role for epistemic dimensions, including routing and confirmation.
- What G-04 disagreement means for graded scores.
- Exemplar matching (by move, dimensions as features) and the move-preservation criterion.
- How G-03's existing classification task applies to graded dimensions.

→ `todo-01-experiments.md`

---

## 7. Execution model

Two tracks run in parallel.

- **Track E — engineering.** No research risk, mechanical acceptance checks, suited to agent execution: document model, editor, embedding service, cache, corpus ingestion, annotation tooling, harness.
- **Track R — research.** Gated on review or expert judgment: the review-gated move recovery run (D-040), thresholds and sanity checks; later corpus selection, blind comparisons and gate verdicts.

Every task in the todo files is marked:

| Marker | Meaning |
|---|---|
| `[A]` | Agent-executable. Has a stated mechanical check |
| `[H]` | Human-gated. Needs the expert's judgment |
| `[A→H]` | Agent prepares, human decides |

Expert attention remains scarce; expert labelling is not on the critical path: moves are measured, not human-labelled (D-026, D-039). `[H]` items remain for thresholds, sanity checks and later gates.

---

## 8. Technology stack

| Layer | Choice | Reason |
|---|---|---|
| Editor | Milkdown (ProseMirror) | Open source, WYSIWYG Markdown, decorations |
| Markdown | remark / mdast | Real AST, round-trip control |
| Sentence splitting | PySBD or spaCy | Regex splitting breaks on abbreviations and decimals |
| Embeddings | BGE-M3 for D-026 concept directions; G-03 model comparison retained, its application to graded dimensions open (D-026 does not specify) | Local, long context |
| Move instruments | LLM readers + an embedding probe on full vectors | Agreement between them is the recovery test (D-040) |
| Epistemic scorers (move features) | Linguistic markers + BGE-M3 concept-direction projections | D-026 measurement; a later classifier head is open (D-026 does not specify) |
| Sequence model | Transition statistics first | Explainable flags |
| Register | Style embeddings (LUAR, StyleDistance) + corpus-vs-LLM classifier | Measures the taste gap directly |
| Entailment | Local NLI model | Support and meaning checks |
| LLM | Any local model behind an OpenAI-compatible endpoint | Local by default (I9) |
| Fine-tuning | LoRA adapters | Small data, cheap to retrain |
| Storage | LMDB for vectors, SQLite for labels and edit log | Embedded, no server |
| App shell | Tauri or Electron | Local files and models |

---

## 9. Phasing

| Phase | Track R (review- or human-gated) | Track E (agents) | Exit criterion |
|---|---|---|---|
| **0** | Move inventory kill test (MV-09) and the review-gated recovery run (MV-10, D-040); G-01 for the dimensions as features; G-02 kept, resumes after the primary focus (D-039) | Harness, corpus ingestion, membership (MV-08, MV-11), document model, embedding service | MV-10 recovery run read (D-040's first decisive test); G-01 as written |
| **1** | G-03, then G-05 (D-039); later G-12, G-06 | Moves, then structure and placement (D-039); category register later | Structure model finds missing and misplaced moves (G-05) |
| **2** | G-09 | Editor, overlays, legend | Expert can read a report's structure from the overlay |
| **3** | G-04 | Two-layer live analysis; layer roles of the move instruments open (D-040 does not specify) | Live overlay is stable and trusted |
| **4** | G-07, G-08 | Proposals, verification panel, edit log | Stage 1 complete: assisted writing in daily use |
| **5** | Blind review of drafts | Source grounding, automatic drafting, review flow | Expert accepts drafts with bounded corrections |
| **6** | G-10 | Fine-tuning pipeline from the edit log | Fine-tuned model beats exemplars + critic, or is dropped |
| **7** | — | Hardening, packaging | — |

---

## 10. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Moves cannot be recovered reliably across the corpus | high | MV-09 kill test, then the review-gated MV-10 run, the first decisive test (D-040) |
| Epistemic dimensions (move features) cannot be measured stably and consistently across the corpus | **fatal** | G-01 as written; D-026 validation without human ground truth |
| Markers and directions may agree because they share surface cues rather than measure the same thing | high | D-026 stability across models and seeds, topic-removal structure check and downstream usefulness checks |
| Scores validated without human ground truth may be stable yet not mean what their names say | high | Operator sanity check of extremes, downstream checks and D-023 audits |
| Publication categories lack reliable style patterns | high | Later G-12; no genre split prerequisite for G-01 |
| Steering does not improve writing | high | G-02, resumed after moves, structure and placement (D-039); fine-tuning as fallback |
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
