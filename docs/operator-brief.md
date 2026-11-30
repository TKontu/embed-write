# Operator brief: the decisions the loop is waiting for (R283, 2026-11-30)

**What this is:** one recommended answer per open item, so the operator can reply "yes" or adjust.
Recommendations are the planner's (LLM-built). Evidence is counts only; no corpus text, heading,
document id, file or area name appears. Items marked `[H]` stay the expert's: a recommendation here
is a proposal to confirm, never a confirmation. No recommendation below has been acted on; the
only action taken is the dashboard clean-up in the last table row.

State on main `68fd57e`: no gate has run, `experiments/results/` holds no G-file, and the last
round (R282) left no work that needs neither the expert nor a model.

## Reply sheet

| # | Item | Recommended answer | Reply |
| --- | --- | --- | --- |
| 1 | `local-llm` | Serve one model on CPU on this container's loopback now; move to the LAN gateway when the priority window ends | yes / name the model / gateway instead |
| 2 | G-01.1, G-02.1 thresholds `[H]` | Keep the proposed values (G-01: 0.60, 0.70, `other` 0.15; G-02: 0.70); add an "inconclusive" band and 100 repeats; more blind pairs if a genre can supply them | expert confirms or changes |
| 3 | MV-01 seed list `[H]` | Start from the 7-move draft below, for the first genre only | expert edits |
| 4 | `genre-target-areas` | Close it: all 7 areas stay in, area is metadata (D-018) | yes |
| 5 | Standing of the 65 publications (new) | Say whether they are the reference corpus or a stand-in | corpus / stand-in |
| 6 | "3 stub sources" | Nothing owed; the entry is stale | none |

## 1. `local-llm`

**Recommended answer:** yes to a CPU-only server on this container's loopback, started by the loop,
serving a GGUF build of a model the gateway already serves. The operator names the model, or
accepts the loop's pick of the 27B text model. When the priority window ends, move the gate runs
to the gateway.

**Evidence (planner probes, 2026-11-30 02:30 UTC, read-only):**

- The gateway at `192.168.0.94:9292` (llama-swap, OpenAI-compatible) answers, and refuses without
  an API key. The loop has no key, so it could not list what is served or loaded. From the
  iknosreview documents on this host, its aliases are per card (`c0.`, `c2.`) and include a 4B
  Qwen, a 26B Gemma and a 27B Qwen in text-only and higher-quality variants. Not verified live.
- Our tools cannot use the gateway today: `experiments/prelabel.py` and
  `experiments/g02_generate.py` accept loopback endpoints only (invariant I9,
  `service/network_guard.py`) and send no API key.
- This container has 20 CPU cores and 161 GB of free memory. No llama.cpp or Ollama binary is
  installed. It also sees five GPUs; four were in use and one 12 GB card showed 1 MiB used. The
  loop did not touch any of them and does not know which cards the window covers.
- The workload is small: 300 short labelling calls for G-01, and about 90 generations plus
  critic calls for G-02 at 30 sections.

**Options:**

| Option | What the operator gives | Code change | Depends on the window | Time to first real run |
| --- | --- | --- | --- | --- |
| A. CPU, loopback (recommended now) | "yes", optionally a model name or a path to weights | none | no | one round to install and run. Planner estimate, not measured: a 27B model at 4-bit labels 300 sentences in 3 to 5 hours on 20 cores and generates the G-02 texts overnight; a 4B model does both in about an hour |
| B. LAN gateway | endpoint, model alias, an API key in the gitignored `.env`, and the end of the window | one lane: a named-host opt-in in the two tools (D-016 set that precedent for MinerU) and an API-key header, which has no precedent here; gate-adjacent, strong-model review | yes | one round for the code, then minutes per run |
| C. The idle 12 GB card | which card is outside the window | none if served on loopback | operator's call | minutes per run with a 4B to 12B model |

**Trade-off:** A is slow and uses a one-time download of roughly 17 GB (estimate for a 27B model at 4-bit), but it needs no key, no code
and no GPU, and it respects I9 as written. B is fast and uses the model the operator already
trusts, but adds a remote path to tools that are loopback-only by design, and it waits for the
window. A small model (4B) is quick on any option but is a weak model side for G-01: a fail could
mean "model too small" instead of "moves not recoverable" (`docs/methods/g01-feasibility-r283.md`).

**Unblocks:** G-01.4 pre-labels on the real sample, cluster names for the expert's MV-03, the
G-02 notes, generation and critic (G-02.2, G-02.3), and the first run of all of them on a real
model. It does not unblock a gate result: that still needs items 2, 3 and the expert's labels.

## 2. G-01.1 and G-02.1 thresholds `[H]`

**Recommended answer for the expert to confirm or change:**

- G-01: expert against model kappa at least **0.60**; expert against self at least **0.70**;
  `other` at most **0.15** (the proposed values, unchanged).
- Add a reading rule: **pass** only if the point value meets the threshold and the document-level
  interval does not fall below 0.50; **fail** only if the interval's upper end is below the
  threshold; otherwise **inconclusive, label more**. Today todo-01 says inconclusive counts as
  failed, which would turn a coin toss into a stop.
- Repeat pass of **100** sentences instead of 30.
- G-02: steered preferred over baseline in at least **0.70** of blind pairs (unchanged). More
  than 30 pairs would help, but pairs are one per section and the one real selection so far found
  7 selectable sections of 30 (R280, one stand-in candidate of 22 documents, automatic count), so
  60 is out of reach on this corpus.

**Evidence** (synthetic simulation and exact binomial, `docs/methods/g01-feasibility-r283.md`):

- 300 sentences decide G-01 only when the true kappa is below about 0.50 or above about 0.70.
- With 30 repeats a consistent expert (true 0.80) fails the self-agreement line about one time in
  eight; with 100 repeats, 2 % of the time.
- The gate's interval resamples sentences and covers the true value 71 to 85 % of the time when
  agreement varies by document, not 95 %.
- At 30 blind pairs a true 0.70 preference passes 59 % of the time and a true 0.60 passes 18 %
  (exact binomial, independent pairs, no ties; ties and several sections from one report make the
  real figure less reliable than this).

**Trade-off:** about 70 more sentence judgments for the expert (planner estimate: under an
hour), against verdicts that a re-run would not overturn. The repeat
pass must come at least a week after the first, so the earliest G-01 verdict is a week after the
expert starts.

**Unblocks:** run-sheet step 0.2 (`python -m experiments.preregistration confirm ...`), without
which no gate tool runs. If the expert accepts the document-level interval, the loop builds it in
the gate code first (one lane, strong-model review).

## 3. MV-01 seed list `[H]`

**Recommended answer for the expert to edit:** seed the first genre with seven moves and `other`.
The draft is LLM-built from the architecture's own examples (section 2) and general knowledge of
expository writing. It was not derived from the corpus, which the planner has not read.

| Move | One-line definition |
| --- | --- |
| context | What is already known or assumed, and why the topic matters |
| question | The problem, gap or aim this text takes on |
| method | How the work was done: procedure, materials, reasoning set-up |
| observation | What was measured, seen or derived, stated without interpretation |
| interpretation | What an observation means; explanation, comparison, mechanism |
| claim | A conclusion the author stands behind |
| limitation | A caveat, objection or boundary on a claim |
| `other` | Anything else (citations, navigation, acknowledgements) |

**Evidence:** the feasibility note shows that a move expected in under about 10 % of sentences
cannot be judged at 300 sentences (synthetic arithmetic, assumed recall 0.7). Seven moves can all
clear 10 %; ten cannot. How often each move really occurs is unknown until labels exist, and
`question`, `claim` and `limitation` may well fall under 10 %. Candidate 3 of the genre sheet is
the only one where about half the documents carry method, result and conclusion headings
(21 documents, keyword match on headings by a planner script, automatic), which this list mirrors.

**Trade-off:** a generic list is quick to correct and likely to give respectable agreement, but
the more generic the moves, the less a G-01 pass says about a specific genre. The expert should
replace generic moves with ones peculiar to the kind of writing wherever they can.

**Unblocks:** run-sheet step 0.1 (the genre file), then the sample, pre-labels and annotation.
The loop can write this draft into a private genre-file scaffold on a "yes", for the expert to
edit in place; it cannot finalise it (MV-03).

## 4. `genre-target-areas`

**Recommended answer:** close it. All seven areas stay in the corpus; area is recorded as
metadata and is never the genre key.

**Evidence:** D-018 already rules that a genre is a kind of writing. Discovery clusters cut across
areas (NMI of sentence cluster against area 0.082 to 0.089; sampled sentences of the 65
documents, automatic k-means over LLM-built embeddings, R261 and R275 records). At k = 3 each
candidate spans 6 or 7 of the 7 areas and no area supplies more than 8 of a candidate's documents
(65 documents, automatic grouping of R276, counted by a planner script).

**Trade-off:** none found. Dropping an area would only shrink candidates that are already at the
20-document minimum (22, 22, 21).

**Unblocks:** nothing by itself; it removes a question from the dashboard that D-018 answered.

## 5. Standing of the 65 publications (new, raised by the feasibility note)

**Recommended answer:** state which of these holds.

- **Reference corpus:** the expert will write this kind of text with the tool, and the 65 are the
  "good reports" of CO-02. Then G-01 and G-02 on a confirmed kind are the real gates.
- **Stand-in:** they exercise the pipeline until the expert's own reports arrive. Then a run on
  them is a rehearsal with real judgment. Its verdict is not the fatal gate, and the expert's
  hours are better spent on a small first sitting (one candidate, 100 sentences) than on a full
  300 plus 100.

**Evidence:** CO-01, CO-02 and CO-03 are `[H]` and unchecked in todo-09; no decision records who
judged these documents good, or for what writing task. All figures here are automatic counts,
not expert judgment: the three k = 3 candidates separate by word count (rank eta squared 0.69
over 65 documents, planner script, `docs/discovery/genre-name-suggestions-r283.md`) more than by
any heading role (0.19 at most); headings shared by two or more documents are 438 of 4030 heading
occurrences (R274 inventory); and the G-02 selection found 7 selectable sections of the 30 the
gate wants on one stand-in candidate of 22 documents (R280).

**Trade-off:** calling it the reference corpus keeps the plan as it is and risks a fatal-gate
verdict on a mixed set. Calling it a stand-in saves expert hours now and means the real gates
wait for other documents.

**Unblocks:** how much expert time to ask for, and whether a G-01 result may be written to
`experiments/results/`.

## 6. "3 stub sources"

**Recommended answer:** nothing is owed. The dashboard item `corpus-stub-sources` is already
closed; only the wording in `docs/todo.md` ("Still owed ... the 3 stub sources") and in earlier
handoffs is stale.

**Evidence:** the operator replaced the three one-page stubs with full documents of 12, 14 and 60
pages (R258/A2, `docs/intake/readers-canon-replacements-r258.md`), and the R261 intake converted
65 of 65 documents through MinerU with none failed.

**Still open from it:** the 60-page replacement is a scan without a text layer; an OCR spot-check
of it is owed to the expert (CO-05), not to the operator.

## Other open dashboard items

| Item | Recommended answer | Why |
| --- | --- | --- |
| `genre-naming` (expert) | Use the suggested names in `docs/discovery/genre-name-suggestions-r283.md`; start with candidate 3 only | It is the only candidate with a section skeleton; one genre is enough for a first G-01 |
| `AN-02-sample-cap` | Cap of 20 sentences per document | 300 sentences then need at least 15 documents; the feasibility note asks for at least 12, better 15 to 20 |
| `corpus-size` | Close as overtaken | It was written for 2 texts; 65 arrived. What remains of it is item 5 |
| `AN-03-prelabels` | No pre-labels in the first pass | The tools already exclude non-blind labels from kappa; showing the model's label would anchor the expert |
| `input-causeries` | Not a gate corpus (5 texts); keep as demo material, agents read counts only | Too few documents for any gate |
| `ST-01` | Same as item 2 | Duplicate |
| `no-advance-breaker` | Not urgent; a time floor is still the operator's call | A wait on a running lane still starts a diagnosing round, which costs minutes and has found no fault each time |
| `opencode-auth` | Low priority | Codex returns 2026-11-30 08:24 UTC; Claude lanes cover the gap (D-008) |
| Merge and permission notes from 2026-11-23 to 26 (PRs #6 to #9, #134, #246, #255, #359; lane launch; D-008 permission; D-011 record) | Closed on the dashboard by the planner this round (the dashboard log is outside git) | All eight PRs read MERGED on GitHub; Claude lanes launched in R272 to R282 (`docs/todo.md`); D-011 is in `docs/decisions.md` |
