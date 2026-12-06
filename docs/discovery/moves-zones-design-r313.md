# MV-10: moves and zones on contiguous whole sections, design note (R313/A94)

Row MV-10 (`docs/todo-09-corpus.md`), re-scoped by D-043 item 3. Basis: D-043, D-040 item 1, D-039,
D-034, D-029 (one repair at most), D-023 (quality bar). Inputs: the MV-09 record
(`docs/discovery/moves-inventory-r313.md`) and the PL-01 record (`docs/discovery/placement-recovery-r313.md`).

Revised after the strong-model review of e3aa847 (PR #958 comment 7463645977).

This is a design. It makes no measurement. The lane made no provider call and ran no model. The counts
below come from stored private files (MV-11 membership, MV-09 freeze, the EP-45/EP-48/EP-52 samples) and are
counts only. The run itself draws from the MV-12 rebuilt membership (section 2.1), which is not merged yet. Everything a model will produce in the run is LLM-built. No expert judges anything here, and
no figure here is gate evidence.

## 1. The claim

On contiguous whole sections, two LLM readers (the MV-09 pair) agree:

- on a **zone** for each paragraph, beyond every rival. A zone is the role of the paragraph: "why does this
  paragraph exist". A zone may coincide with a section heading (D-043 item 1);
- on a **move** for each sentence, from the frozen MV-09 inventory, beyond every rival. A move is the role
  of a sentence and is not a section heading.

"Beyond every rival" means the readers' agreement is not explained by position, heading, document, subject
area, length or the four EP-52 scores (section 5). Agreement between two LLM readers is not recovery by the
embeddings. The embedding probe's agreement with the readers is read second (section 4.3). It is reported,
and it does not decide the claim.

What a pass would let us say: whole sections read by two LLM readers give move sequences and zone sequences
that are steady enough to feed SQ-01 (sequence regularity) and the OP-01 page. A pass would not say that an
expert would agree.

## 2. The population

### 2.1 Eligibility (counted from stored files)

- **Unit:** a section of the MV-12 rebuilt membership (its path and sha256 are entered at promotion; MV-12 is
  not merged yet), keyed by `(doc_id, section_key)`. A section is the text under one heading, excluding child
  sections. Its paragraphs are source paragraphs. Sections are sorted by `doc_id`, then `section_key`. Only
  mapped frame sentences count towards the size limits (the unmapped ones, 184 on the MV-11 file, are left
  out, as in MV-11 and PL-01; their count is restated at promotion).
- **Disjoint from MV-09:** the section holds no sentence of MV-09's draws 1, 2 or 3 (`output/moves/inventory-r313/freeze.json`,
  `draws`). Disjointness is at the section level. It cannot be at the document level: MV-09's three draws
  together touch all 65 documents.
- **Size limits:** 10 to 40 mapped sentences and at least 3 paragraphs. Fewer than 3 paragraphs gives no zone
  sequence, and fewer than 10 sentences gives no move sequence worth reading. More than 40 sentences makes a
  call too long for MiniMax, which failed at long batches under D-041 and D-042.
- **Design-time counts** (from the MV-11 file `output/moves/paragraphs-r313/membership.jsonl`, sha256
  `fdcb9589…0702`): of 3,021 sections, 2,109 hold no MV-09 draw sentence. Of these, **479 sections in 38
  documents** across all 7 subject areas meet the size limits. Sentences per eligible section: quartiles
  12 / 15 / 21, mean 17.5. Paragraphs: quartiles 4 / 6 / 9, mean 7.2. Eligible documents per area:
  engineering 9, social-science 9, computing 7, biology 4, top10 4, physics 3, essays 2. Of the 38 documents,
  11 have exactly one eligible section, and 8 documents hold 414 of the 479. The review found the same
  3,021 / 2,109 / 479 / 38 on the unmerged MV-12 rebuild, with no old section split across new keys.
- **Counts at promotion:** the counts are re-derived from the merged MV-12 membership at promotion and written
  into the confirmed record. Freeze 1 stops the run if its own counts differ from the promoted counts.
- **Not every eligible section is whole in the frame** (counts on the unmerged rebuild): 264 of the 479 have
  gaps in paragraph index, 291 have a paragraph with source sentences missing from the frame (7 % of
  sentences missing on average), and 11 are parents of subsections. Sections that are strictly whole number
  101 in 17 documents, too few for the 30-document floor, so there is no such filter. Section 3.1 fixes what
  the readers see instead.

### 2.2 "Held out from any probe training"

No document is held out from every probe that exists. The EP-45, EP-48 and EP-52 samples touch 64, 65 and 65
documents. "Held out" is therefore fixed as follows, with no other reading:

- The **MV-10 move and zone probes** (section 4.3) are new. They are trained only inside the run, with whole
  documents held out per fold. A test sentence's document is never in its probe's training fold.
- The **EP-52 scores** are a rival (section 5), not the instrument. Their probes were trained on sentences
  from these same documents. That can only make the rival stronger, so the test is conservative. This is
  stated as a residual.

### 2.3 The draws (seeded, stratified by subject area)

Seed `10101` for every random choice in the draws, used through one `numpy.random.default_rng(10101)` in the
order below. Documents and sections are sorted by `doc_id`, then `section_key`, before each choice. A uniform
choice is `rng.choice` without replacement. A weighted choice is `rng.choice(p=…, replace=False)` with the
weights normalised to sum to 1.

1. **Development draw (zone consolidation only): 10 sections from 8 documents.** Its documents come from the
   areas with at least 4 eligible documents. Those areas are ordered by their count of eligible documents,
   largest first, ties by area name. The first three give 2 documents each and every other one gives 1, drawn
   uniformly within the area, areas taken in that order. At the design-time counts that is engineering 2,
   social-science 2, computing 2, biology 1, top10 1. In each development document, one eligible section is
   drawn uniformly. Then 2 of the development documents are drawn, weighted by their count of eligible
   sections and limited to those with 2 or more, and each gives a second section, drawn uniformly from its
   remaining eligible sections.
2. **Main draw: 40 sections from the remaining documents.** Every remaining eligible document gives one
   section, drawn uniformly. At the design-time counts that is 30 documents: engineering 7, social-science 7,
   computing 5, biology 3, top10 3, physics 3, essays 2, so all 7 areas are in the main draw. Then 40 minus
   the number of main documents (10 at the design-time counts) further documents are drawn, weighted by their
   count of eligible sections and limited to those with 2 or more, and each gives one more section, drawn
   uniformly from its remaining eligible sections.
3. The development and main draws share **no document**. That is the leakage barrier (section 3.2).

**Conditions, checked at freeze 1 before any call:** the eligibility counts equal the promoted counts
(section 2.1); the main draw has at least 30 documents, all 7 areas and at least 38 sections; the development
draw has 10 sections. If any fails, no call is made and the lane stops and reports. It does not redraw, and
the planner decides.

**Expected size of the main draw:** about 740 sentences and about 250 paragraphs (213 to 290 in the review's
simulation of this draw). The extra sections come mostly from the few documents that hold many eligible
sections, so the draw does not follow the eligible means of section 2.1. Development draw: roughly a quarter
of that, about 185 sentences and 62 paragraphs. These are expectations; the frozen draw states its own counts.

## 3. The instruments

### 3.1 Readers and moves

- The two MV-09 readers: MiniMax-M3 and deepseek-v4-flash through `trial_provider`, with the settings MV-09
  used last (D-041 timeout 300 s and reply budget 4,096 tokens for MiniMax). Batching is new because the unit
  is now a section: a call holds one section. MiniMax reads at most 5 sentences or 6 paragraphs to a call
  (D-042), and DeepSeek at most 10 sentences or 12 paragraphs. A section longer than that is split into
  consecutive chunks. Each chunk carries the whole section as context, with the sentences to be labelled
  numbered. The limits count labelled sentences and zoned paragraphs.
- **What the readers see:** the section's full source text in reading order, with its heading and paragraph
  breaks. Frame sentences are numbered and labelled. Source sentences that are not in the frame are shown as
  context and get no label. Every source paragraph with at least one frame sentence gets a zone; a paragraph
  with none is context. Child sections are not shown. Freeze 1 reports how many drawn sections have non-frame
  sentences, non-frame paragraphs or child sections, and `sequences.jsonl` marks the gaps (section 8).
- **Moves:** the frozen inventory (`inventory.json`, sha256 `fb29e6fbc6a4b997ebb8f36ff2a5cc232d735b147fe3a4585a01ba377355f4ca`),
  eight moves and `other`, with its decision procedure, and MV-09's part-3 label prompt. One change is made,
  and it is frozen and stated: the context is now the full section in reading order with paragraph breaks
  and the heading (as fixed above), not the heading plus the sentence before and after. No other wording
  changes.
- Order: within a call, sentences keep their reading order. A move is a role inside a sequence, and the
  reading order is the point of whole sections.

### 3.2 Zones: elicitation, consolidation, freeze

1. **Open labels on the development draw only.** Each reader gets each development section with its heading
   and numbered paragraphs. For each paragraph it says in at most 12 words why the paragraph exists.
2. **Consolidation by the run lane** (an executor model, LLM-built, as in MV-09 part 2). From both readers'
   phrases on the development draw alone, the lane writes **at most 6 zones plus `other`**. Each zone has a
   name, a one-sentence definition, a "not" line, and an ordered decision procedure for the hard boundaries.
   A zone may coincide with a section heading. A zone may not be a sentence move renamed: if a zone's
   definition matches one move's definition, the lane merges or rewrites it, and the zone file says which.
   No corpus text, heading or document name goes into the zone file: zone names and definitions use generic
   role words only, never a heading copied verbatim. It is model-written and may be tracked.
3. **Freeze.** The zone file and its sha256 are written to `zones_freeze.json` before any main-draw call. The
   zone-assignment prompt is fixed with it: the same per-section format, one zone per paragraph from the list.
4. **Leakage barrier.** Consolidation sees only development-draw phrases. The development and main draws share
   no document. The lane makes no main-draw call before the zone freeze, and no main-draw output is read
   before the agreement reading. The zone list is never revised after the freeze, except by the one
   rule-based repair in section 6.4.

### 3.3 Re-read control

MiniMax reads 10 main-draw sections twice, in separate sessions: about 185 sentences and 62 paragraphs, with
moves and zones. The 10 are drawn uniformly with `numpy.random.default_rng(10102)` from the main sections,
sorted as in section 2.3. The re-read kappas are read against the cross-model kappas on the same items, as in
MV-09. With 10 sections the re-read interval is wide, so "unsteady" (section 6.1) fires only on a gross
failure. It is a floor check, not a measure of steadiness.

## 4. The readings

All intervals are 95 % percentile intervals from 2,000 document resamples (seed `10103`). Documents are
resampled with replacement, and all their sections come along. Probe predictions, rival predictions and
oracles are computed once on the main draw and are not refit inside a resample: a resample redraws documents
with their items and their stored predictions. Every difference between two kappas is taken within each
resample.

### 4.1 Zone agreement (primary, kill)

Cohen's kappa between the two readers' zones over main-draw paragraphs that both answered: overall, and one
zone against the rest. Also each reader's share per zone. **Kill: overall zone kappa under 0.40.** The kill
is on the point estimate (D-043 item 3). The interval is reported, and a kill whose interval reaches 0.40 is
labelled so.

Reported beside it and not deciding: the same kappa on paragraphs of 2 or more frame sentences. One-sentence
paragraphs are 43 % of eligible paragraphs, and there a zone is close to a move.

### 4.2 Move agreement on whole sections

Cohen's kappa between the readers' moves over main-draw sentences that both answered: overall and per move.
It is read against MV-09's 0.652 [0.612, 0.695] on scattered sentences. The difference is reported with
its interval: the main draw is resampled by document, and MV-09's interval is taken from its own record.
Because the two populations differ, the difference is described, not tested.

### 4.3 The embedding probe (second, reported)

- **Vectors:** the stored version-3 BGE-M3 sentence vectors (`vectors-sentence.npy`, sha256 `5e94f8d6…794d`).
  For a sentence, the vector minus its document mean (PL-01's best arm). For a paragraph, the mean of its
  sentences' centred vectors.
- **Labels:** agreed labels only (both readers give the same move or zone). The move probe also gets MV-09
  draw 2's 416 agreed sentences as extra training rows. They come from other sections of the same
  documents, and they are excluded from any fold whose test set contains their document.
- **Model:** multinomial logistic regression (numpy, L2 0.01, 400 steps, as in PL-01), untuned.
- **Hold-out:** 5 folds split by document over the main-draw documents. The documents are sorted by `doc_id`,
  shuffled with `numpy.random.default_rng(10104)` and dealt round-robin into the 5 folds. Each item is scored
  by the fold that did not train on its document.
- **Reading:** Cohen's kappa of the probe against the agreed label (and against each reader alone). Also the
  paired difference between the probe's kappa and the best rival's kappa (section 5.2), with its interval.
  "Above chance" means the low end of the probe kappa's interval is above 0.

## 5. The rivals

### 5.1 Rival variables

| Rival | Sentences (moves) | Paragraphs (zones) |
| --- | --- | --- |
| position (one rival; both variables enter jointly) | ordinal in the section, as a fifth (5 bins); the document position `pos` in 10 bins | paragraph index in the section, as a third (first, middle, last); the document position in 10 bins |
| heading | the section, by its MV-12 `section_key` (shared heading) | the section, by its MV-12 `section_key` (shared heading) |
| document | `doc_id` | `doc_id` |
| subject area | `area` (7) | `area` (7) |
| length | characters, in quintiles over the main draw | sentences in the paragraph: 1, 2, 3–4, 5 or more |
| EP-52 scores | each of the four probe scores, in quintiles | the paragraph mean of each score, in quintiles |

### 5.2 Statistics (chance-corrected)

Two statistics are used. Both correct for chance, which addresses MV-09's caveat that raw NMI is not
chance-corrected and cannot be compared across rivals with different numbers of levels.

1. **Adjusted mutual information (AMI)** between the agreed label and each rival variable, with the expected
   mutual information under the permutation model subtracted. AMI is 0 at chance whatever the number of
   levels, so document (30 levels), heading (40) and area (7) can be compared. This is the descriptive
   reading.
2. **Rival kappa**: how well a rival predicts the agreed label, read as Cohen's kappa so it can be set beside
   the reader and probe kappas.
   - position, area, length, EP scores: a multinomial logistic regression on the rival's bins (the two
     position variables together form one rival, and so do the four EP scores), with the same document folds
     as the probe;
   - document: the leave-one-out majority label of the item's own document, that is the most frequent agreed
     label among the document's other items;
   - heading: the same, within the item's own section. Every paragraph of a section shares its heading, so a
     heading rule can do no better than predict one label per section.
   - Ties and single items: when the other items of the unit tie, or the unit has no other agreed item, the
     prediction is the most frequent agreed label among all other main-draw items, ties going to the label
     that comes first in the frozen list.
   - The leave-one-out majority decides. It is not an upper bound: in a section split 4 to 3 it mispredicts
     the majority items. The in-sample majority (the unit's most frequent agreed label, the item included) is
     the upper bound on any rule of that rival. Its kappa is reported beside the leave-one-out kappa for
     heading and for document, and it does not decide.

**Item sets.** Rival and probe kappas are computed on agreed items (both readers gave the same label). Kz and
Km are computed on items both readers answered. A difference between a reader kappa and a rival kappa is
therefore a difference across these two item sets. It is taken within each resample, and the record says so.

"Beyond a rival" for the probe means: the probe's kappa minus that rival's kappa is positive, and its interval
excludes 0. For the readers it means the reader-agreement kappa is above the rival kappa with the interval of
the difference excluding 0. The readers are not given the rival as the only cue, so this asks whether the
labels carry more than the rival does.

### 5.3 "Zones are only headings"

The heading rival matters most for zones, because a zone may coincide with a heading. The reading is **"zones
are only headings"** when either of these holds:

- (a) in fewer than 25 % of main-draw sections do the agreed zones take 2 or more values (counting sections with
  at least 2 agreed paragraphs; if no section has 2 agreed paragraphs, (a) holds); or
- (b) the heading rival's leave-one-out kappa against the agreed zones is at least Kz minus 0.05, on point
  estimates.

When neither holds but the interval of the difference between Kz and the heading kappa includes 0, the zones
are not "only headings". The heading is then a rival not beaten, and the reading is at most WEAK, named
"heading not excluded" (section 6.2).

In plain terms, a zone that is constant within a section adds nothing to the heading. "Only headings" is not a
failure of the reader instrument. It is a failure of the zone claim as a level of its own (section 6).

## 6. Thresholds and the reading rule

### 6.1 Definitions

- Kz, Km: overall zone and move kappa between the readers, with intervals [lo, hi]. Thresholds on Kz and Km
  are on point estimates unless `lo` is named.
- **Unanswered:** if after 3 attempts either reader leaves more than 10 % of main-draw paragraphs or sentences
  unanswered, the reading is "instrument unsteady" (nothing below is read as a pass or a fail). A malformed
  reply or a label that is not in the frozen list is a failed attempt.
- **Unsteady**, for zones and for moves separately: the high end of the MiniMax re-read kappa's interval is
  below the cross-model kappa on the same re-read items; or the re-read is not readable, meaning fewer than
  half of the re-read items of that level were answered in both MiniMax readings.
- A kappa that cannot be computed (one reader uses one label only) counts as 0.

### 6.2 The rule, read in this order

The first step that matches is the verdict. Steps 2 and 3 are checked together.

1. **Instrument unsteady** if the unanswered condition holds, or if the zones are unsteady. No verdict follows.
2. **FAIL (zones killed)** if Kz < 0.40. The move reading is still reported.
3. **FAIL (zones are only headings)** if section 5.3 holds, whatever Kz is. When steps 2 and 3 both hold, the
   verdict is FAIL and both are named.
4. **PASS** if Kz ≥ 0.60 with lo ≥ 0.40, and Km ≥ 0.55 with lo ≥ 0.40, and the reader zone kappa and the reader
   move kappa are each beyond every rival in section 5.2, and the moves are not unsteady.
5. **WEAK** otherwise. That covers Kz between 0.40 and 0.60, or a lo under 0.40, or Km under 0.55, or one or more
   rivals not beaten (the heading among them: "heading not excluded"), or unsteady moves. The weak parts are
   named. If Km < 0.40, the line reads "WEAK: moves do not hold on whole sections".

Every combination falls under exactly one verdict: unsteady, FAIL, PASS or WEAK. Unsteady moves never give
"instrument unsteady" by themselves: they are named beside a FAIL and they turn a PASS into WEAK. This rule is
applied to the first reading, and that verdict stands (section 6.4). The probe line (section 4.3) is reported
beside the verdict as "probe recovers zones / moves" (beyond every rival), "probe partial" (above chance but
not beyond every rival) or "probe does not recover". It does not change the verdict.

### 6.3 What kills the claim

- Zone kappa under 0.40, or zones that are only headings: the zone level is dropped from SQ-01 and OP-01, and
  SQ-01 runs on moves alone.
- Instrument unsteady: no verdict. A new decision is needed before any rerun, which must be on fresh sections.
- Move kappa under 0.40 on whole sections: moves are reported as not steady in context, and SQ-01 needs a new
  decision.

### 6.4 One repair (D-029), by rule

The first reading decides the verdict, and it alone decides FAIL and instrument unsteady. A repair cannot
undo either: a changed zone list needs fresh sections (D-034).

- **Trigger:** the first reading is neither FAIL nor instrument unsteady, and a zone other than `other` has a
  one-against-rest kappa under 0.30, or a share under 3 % with both readers.
- **The repair is then mandatory, once, and has no free choice.** A zone with a share under 3 % with both
  readers is folded into `other`. Any other zone with kappa under 0.30 is merged into the zone it is most
  confused with: the zone, `other` excluded, with the most main-draw paragraphs where one reader gave the one
  and the other reader the other, ties going to the zone that comes first in the frozen list. The merged zone
  keeps the name of the zone with the larger share and carries both definitions. All triggered zones are
  handled in one step, low-share zones first, then the others in list order.
- The list is refrozen (`zones_freeze-2.json`) and both readers re-assign zones on the main draw. MiniMax's
  re-read zones are redone with the new list. The move labels are kept.
- **Reading:** both readings are reported. The second is labelled "after repair, same sections". It cannot
  raise the verdict and reads at most WEAK, since its list was changed after main-draw output was seen. The
  first reading's verdict is the verdict.
- The moves get no repair: the inventory is frozen by MV-09.

## 7. Provider-call cap

Arithmetic at the expected sizes (section 2.3). A section's sentences or paragraphs are split into chunks, so
the last chunk of each section is part-filled; that is counted in the figures below.

| Part | MiniMax | DeepSeek |
| --- | --- | --- |
| dev open zone labels (62 paragraphs; 6 / 12 per call, 10 sections) | 15 | 10 |
| main moves (740 sentences; 5 / 10 per call, 40 sections) | 170 | 95 |
| main zones (250 paragraphs; 6 / 12 per call) | 60 | 40 |
| re-read, 10 sections (185 sentences, 62 paragraphs) | 57 | 0 |
| smoke and probe | 5 | 5 |
| **subtotal** | **307** | **150** |

That is about 457 planned first attempts. Retries at MV-09's MiniMax failure rate (about 1 in 6, three
attempts) add about 70. The one zone repair adds at most 130: main zones again (100), MiniMax's re-read zones
again (about 17) and their retries. 457 + 70 + 130 = 657. **Cap: 700 calls in all**, smoke and repair
included.

- Every attempt counts towards the cap, failed attempts included.
- Freeze 1 computes the planned first attempts from the frozen draw. Over 500 before repair (500 + 70 + 130 =
  700) means the lane stops before any call.
- Reaching the cap stops the run, and what is unanswered counts under section 6.1.
- A cap reached during the repair leaves the first reading standing, and the repair is reported as not
  completed.

Bounds: under 2 hours, peak memory under 1 GB, with vectors memory-mapped and read for drawn rows only.

## 8. What the run hands on

- **To SQ-01:** private `output/moves/zones-r313/sequences.jsonl` with its sha256. There is one line per main-draw
  section: `doc_key` (sha256 of `doc_id`), `section_key` (sha256 of `doc_id` and the MV-12 `section_key`; the
  plain keys are kept in a private map), `area`, `paragraph_sizes` (frame sentences per zoned paragraph, in
  order), `gaps` (per paragraph, the count of non-frame source sentences; the count of non-frame paragraphs;
  whether the section has child sections), and for `minimax`, `deepseek` and `agreed`: `moves` (one label per
  frame sentence in reading order) and `zones` (one per zoned paragraph). For a reader, `null` means
  unanswered. For `agreed`, `null` means a reader did not answer and `"disagree"` means the readers differ.
  Zones are those of the first reading; if a repair ran, `zones_repaired` carries the second in the same form.
  Zone file sha256 and inventory sha256 are in the header line. SQ-01 holds out by `doc_key`. About 40
  sections give only about 200 zone transitions, so SQ-01 may apply the frozen instrument to more sections
  under its own row; this run does not.
- **To OP-01:** the frozen instrument: the zone file (tracked, model-written), the move and zone-assignment prompts, the inventory hash
  and the reader settings. Also the per-zone and per-move kappas, so the page can mark weak labels. OP-01
  applies the instrument to its one real report. The run does not choose that report.

## 9. Residuals

- Section-level, not document-level, disjointness from MV-09: the readers have seen other sentences of the
  main-draw documents in MV-09. The documents are not new to the readers.
- The EP-52 probes were trained on sentences from these documents, which may favour that rival.
- The run draws from the MV-12 rebuilt membership, which is not merged. The counts in this note are
  design-time counts; the promoted counts bind.
- At the design-time counts the 30 main documents are all the eligible documents left after the development
  draw. The 30-document floor is met with no margin, and the essays area holds 2 documents.
- The development draw holds no physics or essays document, so the zones are consolidated without those areas.
- The sections are not all whole in the frame (section 2.1): 264 of 479 eligible sections have paragraph-index
  gaps, 291 have source sentences missing from the frame, and 11 are parents of subsections (counts on the
  unmerged rebuild). Readers see the full source text; labels exist for frame sentences only, so a sequence
  can have gaps, and they are marked.
- The heading and document rivals are decided on the leave-one-out majority, which understates what a heading
  rule can reach. The in-sample majority, the upper bound, is reported beside it and does not decide.
- Reader kappas (both-answered items) and rival kappas (agreed items) are on different item sets.
- The context change for moves (whole section instead of neighbours) means Km is not a replication of MV-09's
  0.652.
- Precision is modest. On about 250 paragraphs clustered in 30 documents the interval of Kz is expected to be
  roughly ±0.10 (not computed from data). The kill is on the point estimate, so a true zone kappa of 0.45 is
  killed about one time in five.
- The re-read control on 10 sections catches only a gross failure.
- The repair picks the zone to merge from main-draw confusions by a fixed rule. Its reading is on the same
  sections and is capped at WEAK.
- The consolidation is done by an executor model, so the zones are LLM-built, like MV-09's inventory.

## 10. Preregistration draft

DRAFT. A strong-model review gates it before the run (D-034). The planner promotes it unchanged, or as fixed
by that review, to `experiments/preregistration/moves_zones.json` in a PR that changes nothing else. No human
signature. The run lane freezes and runs exactly this:

1. **Inputs, hash-checked before anything else:** `output/epistemic-corpus-v3/frame.jsonl` (sha256 `cf603797…a9ab`),
   `vectors-sentence.npy` (`5e94f8d6…794d`), the MV-12 rebuilt membership (path and sha256 entered at
   promotion, with the promoted eligibility counts), `output/moves/inventory-r313/freeze.json` (draws 1 to 3)
   and `inventory.json` (`fb29e6fb…f4ca`), the EP-52 probe scores. Any mismatch stops the run.
2. **Freeze 1** (`freeze.json`, before the first call): eligibility as in 2.1 and the conditions of 2.3 (stop,
   with no call, if the counts differ from the promoted counts or a floor fails: at least 30 main documents,
   all 7 areas, at least 38 main sections, 10 development sections); the development and main draws as in 2.3
   (seed 10101), the re-read draw (seed 10102), the bootstrap seed (10103), the fold seed (10104) and the fold
   assignment; reader settings and batch sizes (3.1); the texts or sha256s of the three prompts (move,
   open-zone, and zone-assignment with a slot for the zone list); the counts of drawn sections with non-frame
   sentences, non-frame paragraphs or child sections; the planned first attempts (stop if over 500); the
   thresholds and rules in sections 5.3 and 6; the cap of 700; and the code sha256s.
3. **Development calls:** open zone labels for the 10 development sections, from both readers.
4. **Freeze 2** (`zones_freeze.json`, before any main-draw call): the zone file (at most 6 zones plus `other`,
   with definitions, "not" lines and a decision procedure, in generic role words) and the zone-assignment
   prompt with the list filled in.
5. **Main calls:** moves and zones for the main sections, from both readers. MiniMax re-reads the 10
   re-read sections in a separate session.
6. **Reading, once:** sections 4 and 5, then the rule in section 6.2, applied in its order; that verdict
   stands. If the trigger of 6.4 holds, the one rule-based repair is run, refrozen as `zones_freeze-2.json`
   before its calls, and its reading is reported as "after repair, same sections", at most WEAK.
7. **Outputs, private:** `output/moves/zones-r313/` holds the freezes, the replies, `results.json` and
   `sequences.jsonl`. The record goes in `docs/discovery/moves-zones-run-r313.md`, with counts, figures and the
   zone file only, and no corpus text, heading or document name. The strong-model audit is D-023.
8. **Not allowed:** a second run, a change to any threshold, rule or draw after freeze 1, a zone change after
   freeze 2 except the one rule-based repair, a redraw when a condition fails, or a main-draw output read
   before the reading. A deviation the draft does not allow
   is reported, not repaired.
