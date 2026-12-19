# G-02 on the epistemic layer: a proposal for the operator (EP-44, R313/A74, 2026-12-06)

**LLM-built proposal; nothing here is decided, run or preregistered.** Written by an executor lane (Claude,
R313/A74) at base `3dc0cf6`. Every count below names the command that produced it (section 9). The counts are
read-only, on the private version-3 corpus, and are counts only: no sentence, heading, title or document name of
the corpus appears here. Nobody judged anything. "Expert" below always means the expert's own future judgment;
nothing in this record is one.

## Words used here

- **Arm A, B, C**: the three ways the chain writes a section from neutral notes (G-02.3). A: plain instruction.
  B: plus exemplars from other documents. C: B plus a critic that picks among several drafts.
- **Grounds critic**: a model that reads a text claim by claim and marks each claim "grounds given" or "grounds
  not given" within reach (the EP-05 pilot's label, `docs/discovery/epistemic-critic-pilot-r313.md`).
- **The two critics**: MiniMax-M3 and deepseek-v4-flash, the D-019 trial models used in EP-05.
- **Pair, item**: one blind comparison of two texts of the same section; an item is a pair or a repeat of one.
- **Test half, training half**: the documents the chain's own split (`split_documents`, fraction 0.5, seed 0)
  puts on each side. Sections to rewrite come from the test half; exemplars only from the training half.
- **Passage**: a run of consecutive version-3 frame sentences under one heading, 120 to 300 words.

## Premises, checked first

1. **True.** Section selection needs typed sections from a genre file. `g02_notes._choose` skips every section
   whose heading the genre file does not map (`unknown`). On the version-3 corpus with the placeholder genre file
   the chain's own count reads: 32 test and 33 training documents, 2,213 held-out sections, **0 typed, 0
   selectable** of 30 requested, exit 1 (command C1). This is the R279 stop, now on all 65 documents.
2. **Partly true.** The corpus is at `/work/embed-write/output/epistemic-corpus-v3/` with 65 converted
   documents in 7 areas; the document list is the `documents` map of its `stats.json` (65 entries) (C2).
   **No stored train/test split of these documents exists**, tracked or private: the version-3 build writes
   none, and the stored manifests under `output/` (`r195-intake`, `intake-r210`, the `sitting-*` folders) belong
   to earlier, genre-scoped inputs. The G-02 tools compute the split on the fly from the document ids, a
   fraction and a seed (`experiments/splits.py`); it is reproducible but not recorded anywhere until a
   preregistration fixes the fraction and seed. With 0.5 and seed 0 it gives 32 test and 33 training documents.
3. **True.** `experiments/gates/g02.py` reports, per comparison (`A_vs_C`, `A_vs_B`, `C_vs_original`), the
   win rate of the steered arm with ties at half credit and a seeded bootstrap 95 % interval, over first
   presentations; repeats feed one self-consistency figure. Only `A_vs_C` carries a hint against a threshold
   (`c_over_a`, proposed 0.70); no gate status is emitted.

## Where G-02 stands

G-01 has a first reading (D-030, two provisional detectors). G-02, the other fatal gate, has no run. The built
chain (notes, pool, generate, session, blind page, draft) works end to end on synthetic data and, with a
stand-in genre file, on 22 real documents (R280: 7 sections). Two things block an epistemic run:

- **Selection** depends on genre section types, and genre work is parked (D-025). On version 3 it selects 0.
- **Arm C's critic** today is a generic 0 to 10 score for "genre, structure and section type"
  (`g02_generate.model_critic`). It does not look at claims or grounds, so arm C is not "steered by the
  epistemic layer". The architecture's question is: "Do exemplars + critic steer output using epistemic
  dimensions first (including flagging a claim without support)?"

## 1. What "steered using the epistemic layer first" means in a run that can be built now

**Arms.**

| Option | Arms | Cost | What it can show |
|---|---|---|---|
| 1a | A plain; B exemplars; C exemplars + grounds critic picks the draft with the fewest claims without grounds | one code row (critic as arm C's scorer) | whether exemplars help, and whether the critic adds to them |
| 1b | as 1a, but C also revises once: the critic's flagged claims go back to the model with "give the grounds the notes hold, or soften the claim" | 1a + one prompt; about 15 % more calls (section 5) | a stronger steer; harder to say what helped |
| 1c | A and C only | cheapest sitting | only the gate question, nothing on exemplars |

**Recommended: 1a.** It keeps the three arms the chain, the gate code and G-02.3's check already name, and
only replaces what arm C's critic scores. 1b may follow if 1a is inconclusive. *The loop may settle (D-031).*

**The critic.** Options: (i) the two critics of EP-05, one call per draft that lists its claims and marks each;
(ii) one critic only; (iii) the local generator model judging itself. EP-05 measured the two critics on 400
claim units of the corpus: raw agreement 0.608 (0.557 to 0.660), kappa 0.345 (0.278 to 0.415); one marks
"grounds not given" 192 times, the other 80 (LLM-built, document bootstrap; that record). EP-43 is running a
second agreement test. The proposal holds for both outcomes:

- **If EP-43 finds the critics agree** (its own frozen rule): arm C ranks drafts by the sum of both critics'
  counts of claims without grounds, and the second reading (section 4) counts a claim only where both agree.
- **If they do not agree:** arm C can still use them. Steering needs a signal that pushes drafts towards stated
  grounds, not a correct label: the expert's blind preference judges the result, not the critic. What changes:
  the second reading of section 4 is then not reportable as a measurement (it would be one model's opinion), and
  the record must say that arm C was steered by a critic whose two models disagree as much as EP-05/EP-43 show.

**Recommended: (i), sum of both critics' counts, whatever EP-43 reads.** (iii) is excluded by the
architecture's own warning about self-preference (section 5.9). *The loop may settle (D-031).*

**The two G-01 detectors** (general, attribution frame; provisional under D-030; on EP-05's label neither score
helped, "not decided" on 10 of 10 and 9 of 10 seed pairs). Options: (a) no part in steering; report their
marked shares in each arm's output, descriptive only; (b) retrieve exemplars by detector profile instead of word
overlap; (c) give the critic the detector marks as hints. (b) and (c) build a gate result on a provisional
detector that has shown no help on the very label the critic uses; a fail would then not say which part failed.
**Recommended: (a).** *The loop may settle (D-031).*

## 2. Selecting sections and exemplars without a genre file

Counts from the version-3 converted documents, test/training halves by the chain's split (0.5, seed 0). All
LLM-built code, no reader (commands C3 and C4).

**How the documents are built.** Every one of the 3,252 headings in the corpus is a level-1 heading (`# `):
the converters flatten levels, so **heading level cannot select anything**. Headings per document: median 9,
range 0 to 1,144; 1 document has none, 16 have 1 to 3, 31 have 4 to 20, 17 have more than 20; the 3 documents
with the most headings hold 1,850 of the 3,252. A "section" is therefore very uneven: some documents are one
long section, a few are hundreds of fragments. Of the 52,480 sentences the chain's reader finds, 40,791 are in
the version-3 frame (the frame drops references, tables, captions and debris).

| Rule (one heading's text is one section) | Test half: sections | test docs with any | per test doc median / max | Training half: sections (docs) |
|---|---:|---:|---|---:|
| R0: 40 words or more (the chain's `--min-words`) | 1,941 | 32 of 32 | 12 / 982 | 982 (32) |
| R1: 40 to 600 words, 80 % or more of its sentences in the frame, heading not a reference/appendix/notes name | 705 | 30 | 4 / 206 | 601 (22) |
| R2: as R1, 80 to 600 words | 570 | 30 | 4 / 159 | 535 (21) |
| R4: as R1, 150 to 600 words | 386 | 28 | 3 / 101 | 403 (21) |

Median length of an R2 test section: 214 words. All 7 areas have R2 test sections.

| Rule (passages, not headings) | Test half: passages | test docs with any | per test doc median / max | Training half |
|---|---:|---:|---|---:|
| P: consecutive frame sentences under one heading, 120 to 300 words | 3,212 | 32 of 32 | 44 / 638 | 2,848 (33 docs) |

**Options.**

| Option | Rule | Gives 30 sections? | Cost | Risk |
|---|---|---|---|---|
| 2a | R2, **one section per test document**, seeded draw; exemplars from R2 training sections | exactly 30 (30 test documents have one) | small change to `g02_notes`/`g02_pool`: a `--select` mode that ignores section types, with a per-document cap | 2 test documents give nothing; no spare |
| 2b | P, one passage per test document, seeded; exemplars from training passages | 32 | as 2a plus the passage cutter | a passage may start mid-argument; its "section context" is thin |
| 2c | R2 with up to 2 per document | 60 possible | as 2a | pairs from one document are not independent; the exact binomial figures in section 3 overstate certainty |
| 2d | wait for a genre file | n/a | none now | parked (D-025); blocks G-02 indefinitely |

**Recommended: 2a**, with 2b as the declared fallback if fewer than 30 test documents pass R2 at freeze time
(for example because notes extraction fails on one). One section per document keeps the pairs independent, which
the power figures assume. The cap matters: without it one test document alone holds up to 159 R2 sections.
The heading-name filter in R1/R2 uses generic words only (references, bibliography, acknowledgements, notes,
appendix, sources); it reads no corpus text into the record.

**Code.** A small tracked change is needed, as a follow-up row, not here: a selection mode in `g02_notes` (and
the same rule in `g02_pool` for exemplars) that needs no genre file, plus `section_type` set to a neutral value
in the prompts. *The loop may settle (D-031).*

## 3. Who judges, and how many pairs

**The judgment is the expert's** (G-02.4 is `[H]`). It cannot be delegated: D-031 names "the operator's own
judgement as an expert reader" among the things that stay with the operator, and the architecture (5.9) rules
out an LLM as the final judge of quality.

**Stand-in rehearsal.** Yes, a stand-in reader may precede the expert, **as a rehearsal only**: the two trial
models judge the same blind pairs through the same page code, to prove the chain, the session and the draft on
real text and to see whether arm C differs from A at all. **A stand-in cannot give the gate's verdict**, its
figures are never written to `experiments/results/G-02.md`, and they are labelled LLM-built. To avoid tuning the
arms to an LLM judge, the rehearsal uses training-half sections (never the gate's 30) and runs after the prompts
are frozen. *The loop may settle (D-031).*

**What the sitting costs.** No record measures the expert's time per pair. Planner estimate, unmeasured: about 2
minutes per pair (two texts of about 200 to 300 words; R2 median 214). The session adds repeats at 10 %
(`g02_session --repeat-fraction`, default 0.1).

| Option | Comparisons judged | Items at 30 sections | Expert time (estimate) |
|---|---|---:|---|
| 3a | A_vs_C, A_vs_B, C_vs_original (the chain today) | 90 + 9 repeats = 99 | about 3 h 20 min, in 2 or 3 sittings |
| 3b | A_vs_C and A_vs_B | 60 + 6 = 66 | about 2 h 10 min, in 2 sittings |
| 3c | A_vs_C only | 30 + 3 = 33 | about 1 h 5 min, one sitting |

`C_vs_original` asks whether the steered text beats the author's own; it is informative but not the gate, and
the original is not written from the same notes, so the expert can often tell it apart.
**Recommended: 3b.** It keeps the one comparison that says whether the critic, not just the exemplars, did the
work. Dropping `C_vs_original` needs a session option (part of the selection row). *Operator* (it is the
expert's time).

**Power** (exact binomial, independent pairs, no ties; computed in this lane, command C5; the G-02.1 figures of
R283 are reproduced). "Pass" means at least 70 % of pairs prefer C.

| Pairs | Pass needs | True 0.50 passes | True 0.60 | True 0.70 | True 0.80 |
|---:|---:|---:|---:|---:|---:|
| 30 | 21 | 2.1 % | 17.6 % | 58.9 % | 93.9 % |
| 45 | 32 | 0.3 % | 8.4 % | 50.9 % | 94.8 % |
| 60 | 42 | 0.1 % | 7.2 % | 56.3 % | 97.8 % |

More pairs do not make a true 0.70 pass more often: with the point rule it is a coin toss at the line by
construction. More pairs make a pass at 0.60 rarer and a pass at 0.80 surer. What makes the reading more
decisive is a **reading rule with a band** (the shape the operator brief recommended for G-01): pass if the rate
is at least 0.70; fail only if the upper end of the 95 % interval is under 0.70 (Clopper-Pearson); otherwise
"inconclusive, judge more pairs" on fresh sections (C5):

| Pairs | True 0.50: pass / fail / inconclusive | True 0.60 | True 0.70 | True 0.80 |
|---:|---|---|---|---|
| 30 (fail at 15 or fewer) | 2 % / 57 % / 41 % | 18 % / 18 % / 65 % | 59 % / 2 % / 39 % | 94 % / 0 % / 6 % |
| 60 (fail at 34 or fewer) | 0 % / 88 % / 12 % | 7 % / 34 % / 58 % | 56 % / 2 % / 42 % | 98 % / 0 % / 2 % |

With the band a true 0.70 is wrongly failed 2 % of the time instead of 41 %. Ties and real dependence make every
figure here less reliable than shown. Ways to make the sitting cheaper: 3c; shorter sections (R2 caps at 600
words); one-key choices (already in the blind page). Ways to make it more decisive: the band; a second batch of
30 only when the first reads inconclusive (2b/2c give the sections).

## 4. A second, cheaper reading beside preference

The goal sentence asks for flagging "a claim with no reasoning behind it". Preference does not show that.
Options:

| Option | Reading | Cost | Could show | Could not show |
|---|---|---|---|---|
| 4a | Share of claims the critics mark "grounds not given" in arm A's and arm C's final texts, same 30 sections | 60 texts x 2 critics = 120 calls | that C carries fewer ungrounded claims than A, by the critics' reading | that the claims are really grounded: the same critics chose C's drafts, so 4a is partly circular |
| 4b | Planted removals: in training-half originals, delete the sentences carrying a citation or reporting-verb marker (word list 6) next to a claim; does the critic now flag that claim? | about 100 calls | whether the critic finds a removal of grounds the corpus's own marks point to | anything about arms or preference; marks are a stand-in for grounds (EP-16 to EP-20) |
| 4c | Nothing beside preference | none | n/a | n/a |

**Recommended: 4a reported in the preregistration as a secondary figure, never a gate condition, with its
circularity stated; 4b as a rehearsal check of the critic, outside the preregistration.** If EP-43 finds the
critics do not agree, 4a counts only claims both mark and is labelled "one critic's view" where they differ;
the record says so. 4a's reading is LLM-built and never an expert figure. *The loop may settle (D-031).*

## 5. Which model generates

Options (D-019, I9): (5a) a local model on a free GPU card on loopback (I9 unchanged; needs a free card outside
another project's window, checked before loading); (5b) one of the two trial models (corpus text goes to the
provider; D-019 allows that "for trial runs"); (5c) the LAN gateway (needs an operator API key; a code row).

The gate's generations are not a trial in D-019's sense: they produce a fatal gate's evidence. Whether corpus
notes may go to a cloud provider for the gate is outward-facing, so it is the operator's. A generator that is
also one of the critics would grade its own drafts in arm C; with 5b the generator should be the other model.

**Calls of one full run at 30 sections** (counted from `g02_generate`'s arms; k = 4 drafts in arm C, the default):

| Step | Calls |
|---|---:|
| Notes (G-02.2), one per section | 30 |
| Arm A, one per section | 30 |
| Arm B, one per section | 30 |
| Arm C drafts, 4 per section | 120 |
| Grounds critic on each draft, 2 critics | 240 |
| Reading 4a, A and C finals, 2 critics | 120 |
| **Total** | **570** (generator 240, critics 330) |

1b adds 30 revisions and 60 critic calls (660). The rehearsal (section 3) adds the same again on training
sections plus 2 x 66 stand-in judgments. The critics are cloud trial models in every option, as in EP-05 (828
calls there). **Recommended: 5a if a card is free when the run is frozen, else 5b with deepseek-v4-flash as
generator and both critics kept** (no recommendation can make the operator's permission unnecessary). *Operator.*

## 6. The preregistration (D-034)

A review-gated record, merged before the run; the merge commit precedes the result commit. It would fix:

- gate `g02`, metric "share of first-presentation A_vs_C pairs where C is preferred, ties half", threshold,
  the reading rule (band or not) and what "inconclusive" triggers;
- corpus: version-3 converted documents (the `stats.json` hash), the split fraction and seed, the selection rule
  (2a or 2b) with its word bounds, frame share, name filter, per-document cap, draw seed and the fallback;
- arms, prompts (`PROMPT_VERSION` and hashes), k drafts, temperature, exemplar count and retriever, pool rule;
- generator model and serving; critic models, critic prompt hash, how two critics combine;
- comparisons judged, repeat fraction, bootstrap resamples and seed, completeness rule;
- the secondary reading 4a and its definition, marked "reported, not a condition";
- that the G-01 detectors play no part (1(a)), and what is reported about them.

**G-02.1 threshold.** Options: keep 0.70 (the architecture's value, and D-009's re-evaluation trigger, "G-02
preference < 70 % reopens the target"); lower it to 0.60; keep 0.70 and add the band. Lowering it changes the
trigger the operator set in D-009. **Recommended: keep 0.70 and add the band of section 3** (basis: the C5
figures; a true 0.70 is failed 2 % instead of 41 % of the time, and a true 0.50 still passes only 2 %). The band
needs a small change to `g02.py` (today it gives one hint, meets or misses). *Operator* (G-02.1 is `[H]`).

## 7. Order of work

Each row is one lane with its own check; the planner assigns them.

| # | Row | Check | Waits for |
|---|---|---|---|
| W1 | Selection without a genre file: `g02_notes`/`g02_pool` `--select` mode (rule 2a, cap per document, passage fallback); `g02_session` option to drop `C_vs_original` | tests first; `--count-only` on version 3 reads 30 selectable; strong-model review (D-014) | Q2, Q3 |
| W2 | Grounds critic as arm C's scorer (two models, summed counts), plus reading 4a as a tool | synthetic tests; one smoke call per model on a synthetic sentence; review | Q1 |
| W3 | Reading rule with the band in `gates/g02.py` and `g02_draft` | tests at the band's edges; Fable review (gate code) | Q6 |
| W4 | Rehearsal on training-half sections: full chain, stand-in judges, 4b | counts-only record, LLM-built, never gate evidence; D-023 audit | W1, W2, Q5 |
| W5 | Preregistration record, promoted by the planner (D-034) | Fable review item by item; merged before W6 | W1 to W4 |
| W6 | Notes and generation on the gate's 30 sections; expert's leak check of 10 notes (G-02.2 `[A→H]`) | `summarize` complete; leak sample answered | W5 |
| W7 | The expert's blind sitting (G-02.4) | session complete | W6 |
| W8 | Draft, then verdict (G-02.5) | `g02_draft`; result file merged by the operator (D-010) | W7 |

**What the operator is asked to do, and when** (planner estimates, unmeasured):

- now: answer section 8, about 10 minutes ("as recommended" is one word);
- after W6: check 10 notes for leaked phrasing, about 10 minutes;
- W7: the sitting, about 2 h 10 min in two sittings under 3b (1 h 5 min under 3c; 3 h 20 min under 3a);
- W8: read the draft and merge the result file, about 15 minutes.

## 8. Questions

Each has a recommendation; "as recommended" answers all of them.

1. **Arms.** A, B, C with C ranking 4 drafts by the grounds critic (1a). **Recommended: 1a.** The loop may settle
   (D-031).
2. **Critic.** Both EP-05 critics, counts summed, whatever EP-43 reads; if they do not agree, steering still
   uses them and reading 4a is labelled as one critic's view where they differ. **Recommended: as stated.** The
   loop may settle (D-031).
3. **G-01 detectors.** No part in steering; their shares reported per arm, descriptive only (1(a)).
   **Recommended: as stated.** The loop may settle (D-031).
4. **Selection.** One section per test document, 80 to 600 words, 80 % in the frame, no reference-like heading
   (2a, 30 sections), passages (2b) as fallback; the code is row W1. **Recommended: 2a.** The loop may settle
   (D-031).
5. **Stand-in rehearsal.** The two trial models judge training-half pairs after the prompts are frozen,
   LLM-built, never the verdict. **Recommended: yes.** The loop may settle (D-031).
6. **Threshold and reading rule (G-02.1).** Keep 0.70; pass at 0.70 or more, fail only when the interval's upper
   end is under 0.70, else inconclusive and 30 more pairs on fresh sections. **Recommended: as stated.**
   Operator.
7. **What the expert judges.** A_vs_C and A_vs_B, 66 items, about 2 h 10 min (3b). **Recommended: 3b.**
   Operator.
8. **Second reading.** 4a in the preregistration as a reported figure, not a condition; 4b as rehearsal only.
   **Recommended: as stated.** The loop may settle (D-031).
9. **Generator.** A local GPU model if a card is free at freeze; otherwise may the gate's notes go to a D-019
   trial model (deepseek-v4-flash as generator)? **Recommended: yes to the fallback**, so that a busy card does not
   hold the gate, and the critics already use the same providers (whether a card is free is not checked here). Operator (outward-facing).
10. **Order.** W1 to W8 as in section 7, W1 and W2 in parallel. **Recommended: as stated.** The loop may settle
    (D-031).

## What this does not show

- That the grounds critic is correct: EP-05 measured two models against each other, not against grounds.
- That 2 minutes per pair is the expert's pace; no sitting has measured it.
- That steering works: no arm has been generated on real text by a real model.
- That the section rule picks good sections: no reader looked at a selected section; the counts are mechanical.
- Anything about category style (parked) or the editor (paused).

## 9. Commands

All from this worktree, read-only on `/work/embed-write/output/epistemic-corpus-v3/`, 2026-12-06. C3 and C4 are
lane scratch scripts kept outside every checkout (`/tmp/a74/scripts/`); their rules are stated in full here so
they can be rebuilt. They print integer counts only.

- **C1** `python -m experiments.g02_notes --corpus <v3>/converted --genre examples/demo/genre.json --split-seed 0
  --test-fraction 0.5 --count-only` (exit 1, no stderr).
- **C2** count of `*.md` under `<v3>/converted` (65) and of the `documents` keys in `<v3>/stats.json` (65); area =
  first path part (7).
- **C3** `python -I count_sections.py <repo> <v3>` (28 s): streams each document once; sections from
  `annotation_sample._sections(text, {})` (the chain's reader, no genre); words = whitespace tokens of the
  section's paragraphs; frame share = sentences of `document_sentences` whose `sentence_id` is in
  `<v3>/frame.jsonl`; heading level from the ATX marker; name filter = normalized heading starting with
  references, bibliography, acknowledg, notes, appendix, literature cited, footnotes, works cited, further
  reading or sources; split `split_documents(ids, 0.5, 0)`. Sections before the first heading are not counted
  under R0 to R4.
- **C4** `python -I count_passages.py <repo> <v3>` (under 1 s): headings per document = lines starting `# `;
  passages = consecutive `frame.jsonl` rows with the same document and heading, cut when 120 words are reached,
  kept if 120 to 300 words.
- **C5** exact binomial and Clopper-Pearson by bisection in plain Python (`math.comb`), no library; pass at
  `ceil(0.7 n)` wins; fail where the two-sided 95 % upper end is under 0.70.
