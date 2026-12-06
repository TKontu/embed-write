# EP-49 G-02 spike 2 (R313/A82): instrument controls, then revise from the critic's flags

**LLM-built, no expert judgment. Not gate evidence; nothing here is shown to the operator.** Every role is an LLM
(D-019 cloud trial models). The method and this record were made by an LLM executor; the kills and thresholds are
the row's (EP-49, D-036 item 2; draw re-planned by D-037). Counts only: no corpus sentence, heading, title or
document name, and no note or draft text, appears here.

## Reading

**KILLED by kill 1 (reader not usable, kill 2 not read).**

- **Kill 1 fired.** Revising draft B once from the critic's flags barely changed the critic's share of claims read
  "grounds not given": mean share in B (fresh read after R existed) **0.686**, in R **0.672**, a drop of **0.013**
  against the required 0.15. The main reason is plain in the counts: in **13 of the 19** sections that had flagged
  sentences, the reviser returned draft B word for word (R equal to B in 14 of 20 sections, one of them because no
  sentence was flagged and no call was made). The revise mechanism as written did not, for the most part, revise.
- **Control 1: the reader is not usable.** Over 40 blind reads of the authors' own section (H) against draft B the
  reader chose H **22** times and B 18, none unanswered; USABLE needed at least 26. By order: H shown first, H 13,
  B 7; B shown first, H 9, B 11. So this LLM reader does not reliably prefer the authors' text over a generated
  draft on "which better gives grounds"; it cannot judge G-02 on this evidence.
- **Reads R against B (not read):** R 11, B 1, ties 28 (R equal to B word for word, counted as a tie and against R),
  none unanswered. Kill 2 would have fired (11 ≤ 22) were it read.
- **Control 2 (decides nothing):** mean share "grounds not given" H **0.596**, B (first read) **0.666**; H minus B
  **−0.070**, section-bootstrap 95 % interval **[−0.171, 0.033]** (2,000 resamples, seed 7309). The critic leans
  towards reading the authors' text as better grounded, but the interval includes zero at 20 sections.

## Basis of every figure

- **Sections.** Version-3 corpus (`output/epistemic-corpus-v3`, 65 documents). A section is consecutive sentence
  units with the same document and heading. Training half: `split_documents(converted ids, 0.5, seed 0)`, 32
  documents held out. Eligible: 120 to 600 words, at least 8 units, not one of EP-47's 10 sections (EP-47's
  documents allowed, D-037). Exactly 20 training-half documents had an eligible section, so every one was drawn;
  seed 7309 chose the section within each document. Words per section 137 to 571, units 8 to 32. **10 of the 20
  documents are EP-47's documents (different sections).**
- **Exemplars.** 3 per section by `g02_generate.lexical_retriever` from 971 training-half sections of at least 40
  words, never the target's document (checked in code).
- **Arms.** H: the section's own sentence units joined by single spaces, no heading or origin marker. B: notes by
  `g02_notes`, one draft of `g02_generate`'s arm-B prompt at temperature 0, as in EP-47. R: one revise call per
  section at temperature 0 with the frozen revise prompt (notes, draft B, B's sentences read "grounds not given" on
  B's first read; no H, no exemplars, no critic prompt).
- **Critic score.** As EP-47: each sentence asked of a single LLM critic with EP-43 prompt version 2 in its draft
  neighbourhood; share = claims labelled "grounds not given" over claims. Sentence reads: H 314, B first 293, B fresh
  293, R 291; none unanswered after retries. Flagged sentences per section on B's first read: 0 to 18, total 132.
- **Blind reads.** MiniMax-M3, EP-47's reader prompt word for word, reply budget 4,096, `blind_pair.make_pair`
  positions, both orders per section; 80 reads, 52 decided (28 ties R = B). First-shown text chosen in 23 of 52.
- **Beside, deciding nothing.** Mean claims per draft: H 10.7, B 9.45 (first read) / 9.6 (fresh), R 9.5. Numerals
  in R absent from both the notes and B: **0**.

## Roles

| Role | Model | Note |
| --- | --- | --- |
| Generator, note writer, reviser | deepseek-v4-flash | no local OpenAI-compatible endpoint answered (ports 8000, 8080, 11434, 1234, 5000); none started |
| Critic | deepseek-v4-flash | a single LLM critic, prompt version 2, hash `5a48839b…371714` checked in code, temperature 0, never summed or combined with another |
| Blind reader | MiniMax-M3 | EP-47's prompt, reply budget 4,096 |

**Limit of kill 1: the reviser and the critic are the same model.**

## Freeze and commands

- Freeze `freeze.json` sha256 `46b7344131b6400cded581b8a766075797150085fa2fcef5e51141602a7021a5`, written
  2026-12-06T10:40:19Z before the first call on corpus text. Revise prompt sha256 `f3b1581f…5e361a02`; reader prompt
  sha256 `e0d161e5…e41235`; script sha256 at freeze `02e3873e…19fb6`. Results sha256 `2dda944c…5f833b`.
- Private folder `/work/embed-write/output/epistemic-critic/g02-spike-2b-r313/` (A81's folder untouched).
- Commands (from the worktree, `nice -n 15`, `OMP_NUM_THREADS=2`, keys from `/work/embed-write/.env`):
  `python -m experiments.g02_spike2 smoke --out OUT`; `... freeze --out OUT --corpus /work/embed-write/output/epistemic-corpus-v3 --ep47 /work/embed-write/output/epistemic-critic/g02-spike-r313`;
  `... run --out OUT`. One run, 9.2 minutes, peak memory 55.9 MB (freeze 73.5 MB).

## Calls

1,311 of the 2,500 cap: smoke 2 (premise 4: both models answered), run 1,309 sent (notes 20, generator 21, critic
1,194, reviser 19, reader 55). Errors retried: generator 1 (empty/truncated reply), critic 3 and reader 3 (request
failed); nothing ended unanswered.

## Premises

1. True with one copy: draw, notes, arm-B prompt, critic score and call counting are importable from
   `g02_spike`; the blind read lives only inside `g02_spike.run`, so its few lines are copied into the script.
2. True: EP-47's 10 section ids read from its `sections.jsonl`.
3. True as re-planned (D-037): exactly 20 training-half documents have an eligible section EP-47 did not use.
4. True: one synthetic smoke call each to deepseek-v4-flash and MiniMax-M3.

## What it does not show

- 20 sections; 40 reads per comparison cannot separate nearby preference rates.
- An LLM reader and an LLM critic, no expert. The reader may recognise the authors' text by style, so control 1 is
  necessary, not sufficient; here it was not even met.
- Reviser and critic are one model. Kill 1 fired mostly because the reviser returned B unchanged in 13 of 19 calls;
  this spike does not show whether a reviser that actually rewrites would lower the share. The prompt was not
  changed after the freeze (no tuning).
- 10 of the 20 documents recur from EP-47 (different sections).
- Not gate evidence.

## Deviations

None after the freeze. Before it, D-037 changed the draw from "none of EP-47's documents" to "none of EP-47's
sections" (A81 found only 10 eligible documents otherwise).
