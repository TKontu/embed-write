# MV-10: moves and zones on contiguous whole sections, design note (R313/A94)

Row MV-10 (`docs/todo-09-corpus.md`), re-scoped by D-043 item 3. Basis: D-043, D-040 item 1, D-039,
D-034, D-029 (one repair at most), D-023 (quality bar). Inputs: the MV-09 record
(`docs/discovery/moves-inventory-r313.md`) and the PL-01 record (`docs/discovery/placement-recovery-r313.md`).

This is a design. It makes no measurement. The lane made no provider call and ran no model. The counts
below come from stored private files (MV-11 membership, MV-09 freeze, the EP-45/EP-48/EP-52 samples) and are
counts only. Everything a model will produce in the run is LLM-built. No expert judges anything here, and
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

- **Unit:** a section of MV-11 (`output/moves/paragraphs-r313/membership.jsonl`, sha256 `fdcb9589…0702`), keyed
  by `(doc_id, section)`. Its paragraphs are MV-11 source paragraphs. Only mapped frame sentences count
  (the 184 unmapped ones are left out, as in MV-11 and PL-01).
- **Disjoint from MV-09:** the section holds no sentence of MV-09's draws 1, 2 or 3 (`output/moves/inventory-r313/freeze.json`,
  `draws`). Disjointness is at the section level. It cannot be at the document level: MV-09's three draws
  together touch all 65 documents.
- **Size limits:** 10 to 40 mapped sentences and at least 3 paragraphs. Fewer than 3 paragraphs gives no zone
  sequence, and fewer than 10 sentences gives no move sequence worth reading. More than 40 sentences makes a
  call too long for MiniMax, which failed at long batches under D-041 and D-042.
- **Counts:** of 3,021 MV-11 sections, 2,109 hold no MV-09 draw sentence. Of these, **479 sections in 38
  documents** across all 7 subject areas meet the size limits. Sentences per eligible section: quartiles
  12 / 15 / 21, mean 17.5. Paragraphs: quartiles 4 / 6 / 9, mean 7.2. Eligible documents per area:
  engineering 9, social-science 9, computing 7, biology 4, top10 4, physics 3, essays 2.

### 2.2 "Held out from any probe training"

No document is held out from every probe that exists. The EP-45, EP-48 and EP-52 samples touch 64, 65 and 65
documents. "Held out" is therefore fixed as follows, with no other reading:

- The **MV-10 move and zone probes** (section 4.3) are new. They are trained only inside the run, with whole
  documents held out per fold. A test sentence's document is never in its probe's training fold.
- The **EP-52 scores** are a rival (section 5), not the instrument. Their probes were trained on sentences
  from these same documents. That can only make the rival stronger, so the test is conservative. This is
  stated as a residual.

### 2.3 The draws (seeded, stratified by subject area)

Seed `10101` for every random choice, used through `numpy.random.default_rng(10101)` in the order below.
Documents and sections are sorted by `doc_id`, then `section`, before each choice.

1. **Development draw (zone consolidation only): 10 sections from 8 documents.** Its documents come from the
   areas with at least 4 eligible documents: engineering 2, social-science 2, computing 2, biology 1, top10 1.
   In each of those 8 documents, one eligible section is drawn uniformly. Then 2 of the 8 documents are drawn,
   weighted by their count of eligible sections and limited to those with 2 or more, and each gives a
   second section.
2. **Main draw: 40 sections from the remaining 30 documents.** Every remaining eligible document gives one
   section, drawn uniformly. That is engineering 7, social-science 7, computing 5, biology 3, top10 3,
   physics 3, essays 2, so all 7 areas are in the main draw. Then 10 of the 30 documents are drawn, weighted
   by their count of eligible sections and limited to those with 2 or more, and each gives one more section
   (not one already drawn).
3. The development and main draws share **no document**. That is the leakage barrier (section 3.2).

If the eligibility count at freeze differs from 479 sections in 38 documents, the inputs differ. The lane
stops and reports. It does not redraw.

**Expected size of the main draw:** about 700 sentences (40 × 17.5) and about 290 paragraphs (40 × 7.2).
Development draw: about 175 sentences and 72 paragraphs. These are expectations from the eligible means;
the frozen draw states its own counts.

## 3. The instruments

### 3.1 Readers and moves

- The two MV-09 readers: MiniMax-M3 and deepseek-v4-flash through `trial_provider`, with the settings MV-09
  used last (D-041 timeout 300 s and reply budget 4,096 tokens for MiniMax). Batching is new because the unit
  is now a section: a call holds one section. MiniMax reads at most 5 sentences or 6 paragraphs to a call
  (D-042), and DeepSeek at most 10 sentences or 12 paragraphs. A section longer than that is split into
  consecutive chunks. Each chunk carries the whole section as context, with the sentences to be labelled
  numbered.
- **Moves:** the frozen inventory (`inventory.json`, sha256 `fb29e6fbc6a4b997ebb8f36ff2a5cc232d735b147fe3a4585a01ba377355f4ca`),
  eight moves and `other`, with its decision procedure, and MV-09's part-3 label prompt. One change is made,
  and it is frozen and stated: the context is now the full section in reading order with paragraph breaks
  and the heading, not the heading plus the sentence before and after. No other wording changes.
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
   No corpus text, heading or document name goes into the zone file. It is model-written and may be tracked.
3. **Freeze.** The zone file and its sha256 are written to `zones_freeze.json` before any main-draw call. The
   zone-assignment prompt is fixed with it: the same per-section format, one zone per paragraph from the list.
4. **Leakage barrier.** Consolidation sees only development-draw phrases. The development and main draws share
   no document. The lane makes no main-draw call before the zone freeze, and no main-draw output is read
   before the agreement reading. The zone list is never revised after the freeze, except by the one repair
   in section 6.4.

### 3.3 Re-read control

MiniMax reads 10 main-draw sections twice, in separate sessions: about 175 sentences and 72 paragraphs, with
moves and zones. The 10 are drawn with seed `10102` from the 40 main sections. The re-read kappas are read
against the cross-model kappas on the same items, as in MV-09.

## 4. The readings

All intervals are 95 % percentile intervals from 2,000 document resamples (seed `10103`). Documents are
resampled with replacement, and all their sections come along.

### 4.1 Zone agreement (primary, kill)

Cohen's kappa between the two readers' zones over main-draw paragraphs that both answered: overall, and one
zone against the rest. Also each reader's share per zone. **Kill: overall zone kappa under 0.40.**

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
- **Hold-out:** 5 folds split by document over the 30 main-draw documents. Each item is scored by the fold
  that did not train on its document.
- **Reading:** Cohen's kappa of the probe against the agreed label (and against each reader alone). Also the
  paired difference between the probe's kappa and the best rival's kappa (section 5.2), with its interval.

## 5. The rivals

### 5.1 Rival variables

| Rival | Sentences (moves) | Paragraphs (zones) |
| --- | --- | --- |
| position | ordinal in the section, as a fifth (5 bins); the document position `pos` in 10 bins | paragraph index in the section, as a third (first, middle, last); the document position in 10 bins |
| heading | the section (shared heading) | the section (shared heading) |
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
2. **Rival kappa**: the best a rival can do as a predictor of the agreed label, read as Cohen's kappa so it
   can be set beside the reader and probe kappas.
   - position, area, length, EP scores: a multinomial logistic regression on the rival's bins (the four EP
     scores together form one rival), with the same document folds as the probe;
   - document: the leave-one-out majority label of the item's own document. This uses an oracle, so it is an
     upper bound;
   - heading: the leave-one-out majority label of the item's own section. Every paragraph of a section shares
     its heading, so no function of the heading can predict better than that section's majority. This oracle
     is an upper bound on any heading rule.

"Beyond a rival" for the probe means: the probe's kappa minus that rival's kappa is positive, and its interval
excludes 0. For the readers it means the reader-agreement kappa is above the rival kappa with the interval of
the difference excluding 0. The readers are not given the rival as the only cue, so this asks whether the
labels carry more than the rival does.

### 5.3 "Zones are only headings"

The heading rival matters most for zones, because a zone may coincide with a heading. The reading is **"zones
are only headings"** when either of these holds:

- (a) in fewer than 25 % of main-draw sections do the agreed zones take 2 or more values (counting sections with
  at least 2 agreed paragraphs); or
- (b) the heading oracle's kappa against the agreed zones is at least the reader zone kappa minus 0.05, or the
  interval of the difference between them includes 0.

In plain terms, a zone that is constant within a section adds nothing to the heading. "Only headings" is not a
failure of the reader instrument. It is a failure of the zone claim as a level of its own (section 6).

## 6. Thresholds and the reading rule

### 6.1 Definitions

- Kz, Km: overall zone and move kappa between the readers, with intervals [lo, hi].
- **Unanswered:** if after 3 attempts either reader leaves more than 10 % of main-draw paragraphs or sentences
  unanswered, the reading is "instrument unsteady" (nothing below is read as a pass or a fail).
- **Unsteady:** the high end of the MiniMax re-read kappa's interval is below the cross-model kappa on the same
  re-read items, for zones or for moves.
- A kappa that cannot be computed (one reader uses one label only) counts as 0.

### 6.2 The rule, read in this order

1. **Instrument unsteady** if the unanswered condition holds, or if the zones are unsteady. It is read beside
   any other outcome if only the moves are unsteady.
2. **FAIL (zones killed)** if Kz < 0.40. The move reading is still reported.
3. **FAIL (zones are only headings)** if section 5.3 holds, whatever Kz is.
4. **PASS** if Kz ≥ 0.60 with lo ≥ 0.40, and Km ≥ 0.55 with lo ≥ 0.40, and the reader zone kappa and the reader
   move kappa are each beyond every rival in section 5.2.
5. **WEAK** otherwise. That covers Kz between 0.40 and 0.60, or a lo under 0.40, or Km under 0.55, or one or more
   rivals not beaten. The weak parts are named. If Km < 0.40, the line reads "WEAK: moves do not hold on whole
   sections".

Every combination falls under exactly one of 1 to 5. Steps 2 and 3 can both hold, and then both are named.
The probe line (section 4.3) is reported beside the verdict as "probe recovers zones / moves", "probe
partial" (above chance but not beyond every rival) or "probe does not recover". It does not change the verdict.

### 6.3 What kills the claim

- Zone kappa under 0.40, or zones that are only headings: the zone level is dropped from SQ-01 and OP-01, and
  SQ-01 runs on moves alone.
- Instrument unsteady: no verdict. A new decision is needed before any rerun, which must be on fresh sections.
- Move kappa under 0.40 on whole sections: moves are reported as not steady in context, and SQ-01 needs a new
  decision.

### 6.4 One repair (D-029)

This applies when a zone has kappa under 0.30, or a share under 3 % with both readers (`other` excluded). The
lane may merge or drop that zone **once**, using the development draw's phrases only. It refreezes the list
and re-assigns zones on the main draw, with the same move labels kept. Both readings are reported, and the
second one is final. The moves get no repair: the inventory is frozen by MV-09.

## 7. Provider-call cap

Arithmetic at the expected sizes. Splitting each section into chunks adds about 0.5 calls per section per
reader for rounding.

| Part | MiniMax | DeepSeek |
| --- | --- | --- |
| dev open zone labels (72 paragraphs; 6 / 12 per call, 10 sections) | 15 | 10 |
| main moves (700 sentences; 5 / 10 per call, 40 sections) | 160 | 90 |
| main zones (290 paragraphs; 6 / 12 per call) | 65 | 45 |
| re-read, 10 sections (175 sentences, 72 paragraphs) | 50 | 0 |
| smoke and probe | 5 | 5 |
| **subtotal** | **295** | **150** |

That is about 445 calls. Retries at MV-09's MiniMax failure rate (about 1 in 6, three attempts) add about 60.
One zone repair adds at most 110. **Cap: 700 calls in all**, smoke and repair included. Reaching the cap
stops the run, and what is unanswered counts under section 6.1. Bounds: under 2 hours, peak memory under
1 GB, with vectors memory-mapped and read for drawn rows only.

## 8. What the run hands on

- **To SQ-01:** private `output/moves/zones-r313/sequences.jsonl` with its sha256. There is one line per main-draw
  section: `section_key` (sha256 of `doc_id` and the section index; the plain key is kept in a private map),
  `area`, `paragraph_sizes` (sentences per paragraph, in order), and for `minimax`, `deepseek` and `agreed`:
  `moves` (one label per sentence in reading order, `null` where unanswered or disagreeing) and `zones` (one per
  paragraph, the same convention). Zone file sha256 and inventory sha256 are in the header line. This is the
  sequence input SQ-01 needs. SQ-01 holds out by document, so `section_key` is carried with a document hash.
- **To OP-01:** the frozen instrument: the zone file (tracked, model-written), the two prompts, the inventory hash
  and the reader settings. Also the per-zone and per-move kappas, so the page can mark weak labels. OP-01
  applies the instrument to its one real report. The run does not choose that report.

## 9. Residuals

- Section-level, not document-level, disjointness from MV-09: the readers have seen other sentences of these
  30 documents in MV-09. The documents are not new to the readers.
- The EP-52 probes were trained on sentences from these documents, which may favour that rival.
- The 30 main documents are all the eligible documents left after the development draw. The 30-document
  floor is met with no margin, and the essays area holds 2 documents.
- The heading oracle and the document oracle are upper bounds. They make "beyond the rival" harder, not easier.
- The context change for moves (whole section instead of neighbours) means Km is not a replication of MV-09's
  0.652.
- The expected interval width on about 290 paragraphs is roughly ±0.07 for Kz. It is not computed from data.
- The consolidation is done by an executor model, so the zones are LLM-built, like MV-09's inventory.

## 10. Preregistration draft

DRAFT. A strong-model review gates it before the run (D-034). The planner promotes it unchanged, or as fixed
by that review, to `experiments/preregistration/moves_zones.json` in a PR that changes nothing else. No human
signature. The run lane freezes and runs exactly this:

1. **Inputs, hash-checked before anything else:** `output/epistemic-corpus-v3/frame.jsonl` (sha256 `cf603797…a9ab`),
   `vectors-sentence.npy` (`5e94f8d6…794d`), `output/moves/paragraphs-r313/membership.jsonl` (`fdcb9589…0702`),
   `output/moves/inventory-r313/freeze.json` (draws 1 to 3) and `inventory.json` (`fb29e6fb…f4ca`), the EP-52
   probe scores. Any mismatch stops the run.
2. **Freeze 1** (`freeze.json`, before the first call): eligibility as in 2.1 (stop if not 479 sections in 38
   documents), the development and main draws as in 2.3 (seed 10101), the re-read draw (seed 10102), the
   bootstrap seed (10103), reader settings and batch sizes (3.1), the move prompt, the open-zone prompt, the
   thresholds in section 6, the cap of 700, and the code sha256s.
3. **Development calls:** open zone labels for the 10 development sections, from both readers.
4. **Freeze 2** (`zones_freeze.json`, before any main-draw call): the zone file (at most 6 zones plus `other`,
   with definitions, "not" lines and a decision procedure) and the zone-assignment prompt.
5. **Main calls:** moves and zones for the 40 main sections, from both readers. MiniMax re-reads the 10
   re-read sections in a separate session.
6. **Reading, once:** sections 4 and 5, then the rule in section 6.2, applied in its order. At most one zone
   repair (6.4), refrozen as `zones_freeze-2.json` before its calls.
7. **Outputs, private:** `output/moves/zones-r313/` holds the freezes, the replies, `results.json` and
   `sequences.jsonl`. The record goes in `docs/discovery/moves-zones-run-r313.md`, with counts, figures and the
   zone file only, and no corpus text, heading or document name. The strong-model audit is D-023.
8. **Not allowed:** a second run, a change to any threshold or draw after freeze 1, a zone change after freeze 2
   except the one repair, or a main-draw output read before the reading. A deviation the draft does not allow
   is reported, not repaired.
