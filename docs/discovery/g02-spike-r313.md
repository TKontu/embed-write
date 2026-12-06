# EP-47 G-02 spike (R313/A77): arm B against arm C, choice by a single LLM critic

**LLM-built, no expert judgment. Not gate evidence; nothing here is shown to the operator.** The generator, the
note writer, the critic and the blind reader are all LLMs (D-019 cloud trial models). The method and this record
were made by an LLM executor; the kill rules were set by the planner (delegated, D-031). Counts only: no corpus
sentence, heading, title or document name, and no draft text, appears here.

## Result

**KILLED by kill 2: the reader did not prefer arm C.** Over the 20 blind reads (10 sections, both orders) the reader
chose C 9 times and B 11 times, no ties, none unanswered: preference for C **0.45** (9 of 20 decided). The kill line
is 0.55 or less. Read plainly: picking one of four drafts by a single LLM critic's "grounds not given" share made
no difference a second LLM reader could see. 20 reads cannot separate 0.55 from 0.70, so this is a cheap negative
signal, not a measurement of the effect; under D-035 item 2 a kill means no preregistration and no expert sitting
follow from this spike.

**Kill 1 did not fire: the critic's ranking was steadier than its own re-read.** The candidate chosen on the
first read was chosen again on the re-read in **8 of 10** sections (kill below 7). Mean absolute score difference
between a candidate's two reads **0.037**, against a mean first-read spread among a section's candidates of
**0.133** (kill if the difference is at least the spread). So the critic is consistent with itself; what it picks
just did not read as better grounded to the reader.

## Basis of every figure

- **Sections.** Version-3 corpus (`output/epistemic-corpus-v3`, 65 documents). A section is a run of consecutive
  sentence units with the same document and heading. Training half: the G-02 run sheet's split,
  `split_documents(converted ids, 0.5, seed 0)`: 33 training, 32 held-out documents. 459 training-half sections had
  120 to 600 words and at least 8 units; seed 7308 drew 10, at most one per document (words per section 186 to 534,
  units 9 to 23). No section types or genre files were used.
- **Exemplars for arm B and C.** 3 per section by `g02_generate.lexical_retriever` from 971 training-half sections
  of at least 40 words, never from the target's document (checked in code).
- **Drafts.** Notes by `g02_notes`'s prompt. Arm B: one draft of `g02_generate`'s arm-B prompt at temperature 0.
  Arm C: 4 candidates of the same prompt with the module's candidate marker at its default temperature 0.7.
- **Critic score.** Each draft split into sentences (`service.segment`); each sentence asked of the critic with the
  frozen EP-43 prompt version 2 in its draft neighbourhood (up to 3 sentences either side, marked); score = share of
  claims labelled "grounds not given"; not-a-claim sentences leave the share; lower is better, ties to the earlier
  candidate. Built by: a single LLM critic. 546 sentence reads per pass over the 40 candidates, every one answered.
- **Claims per draft (reported beside, decides nothing).** Mean 10.3 claims for the chosen candidate against 10.55
  over all candidates: the choice did not visibly favour drafts that make fewer claims. Mean first-read score over
  all candidates is high (most claims in these drafts were labelled "grounds not given"); in one section all four
  candidates scored 1.0 and the tie went to the first.
- **Re-read.** Every candidate scored again in fresh calls with the same prompt. 519 of 546 sentence labels were
  the same; 504 of 546 raw replies were identical text. Each re-read is a separate HTTP request; the provider gives
  no cache flag in the reply, so whether identical replies were cached or simply deterministic at temperature 0 is
  not known. The prompt was not changed.
- **Reader preference.** MiniMax-M3 saw the notes and drafts B and C blind (`blind_pair.make_pair` positions, each
  section in both orders) and answered which text better gives the grounds for its claims. Order B-first: C 5, B 5;
  order C-first: C 4, B 6. By position: first text 9, second 11. No chosen candidate equalled B.

## Roles

| Role | Model | Note |
| --- | --- | --- |
| Generator, note writer | deepseek-v4-flash | no local OpenAI-compatible endpoint answered on this host; none was started |
| Critic | deepseek-v4-flash | a single LLM critic (EP-43, D-035 item 1), prompt version 2, hash `5a48839b…371714` checked in code, temperature 0, never summed or combined with another |
| Blind reader | MiniMax-M3 | outside the generator's family (D-031) |

**Limit: the generator and the critic are the same model** (deepseek-v4-flash).

## Reader failures (before the freeze; synthetic text only)

EP-43 logged MiniMax-M3 failing about 4 in 10 attempts. 40 calls on a reader-shaped synthetic prompt (notes and two
drafts, about 1,400 prompt tokens), 4 workers, in four settings of 10 (reply budget 1,024 or 4,096 tokens, timeout
120 s or 300 s): **0 of 40 failed** in every setting; no rate-limit header or HTTP status appeared; replies took 1.0
to 3.8 s; reasoning used 3 to 254 completion tokens. So for this task it is not rate limiting at 4 workers, not
the timeout and not the reply budget. In EP-43's log, by contrast, answered MiniMax-M3 critic replies used up to
the full 1,024 tokens (median 365), so the "truncated or empty" class there fits the reply budget on the longer
rubric task; the cause of EP-43's generic "request failed" class was not reproduced and stays unknown. An optional
`max_tokens` argument was added to `trial_provider.cloud_model` (default unchanged, 1,024; one test) and the reader
used 4,096 as a margin. In the run the reader answered 20 of 20 on the first attempt, so no stop was needed.

## Freeze and commands

One freeze, before the first call on corpus text: 2026-12-06T07:52:40+00:00, SHA-256 of `freeze.json`
`fe5b01d6fc0521a851676622353b3369465a2cd7cce2812c06087ac996031272`, script of commit `5d9e8f9` (file hash
`dd8013df…` in the freeze, checked by `run`). It holds the roles, the critic prompt hash, the generation settings,
the section rule with the drawn sections' hash, the exemplar pool's hash, the score, the re-read, both kill rules
word for word, the reader prompt and its hash, the cap and the workers. No second freeze; one run.

All from the branch checkout, `nice -n 15`, 2 threads, 4 call workers, UTC 2026-12-06. `OUT` is
`/work/embed-write/output/epistemic-critic/g02-spike-r313/` (private).

| Step | Command (`python -m experiments.g02_spike_probe` / `experiments.g02_spike …`) | Time |
| --- | --- | --- |
| reader diagnosis | `g02_spike_probe --out OUT/probe` (synthetic) | ended 07:48:45 |
| premise 3 | `g02_spike smoke --out OUT` (synthetic; both answered) | ended 07:51:32 |
| freeze | `g02_spike freeze --out OUT --corpus output/epistemic-corpus-v3` | 07:52:40 |
| run | `g02_spike run --out OUT` | 07:52:44 to 07:58:22 |

Peak memory: freeze 72 MB (frame streamed; held the 971 pool sections and the drawn 10), run 58 MB.

## Calls

1,214 of the 2,500 cap: probe 40, smoke 2, run 1,172 (notes 10, generation 50, critic 1,092, reader 20). No failed
attempt in the run; every critic sentence read and every reader read answered on the first attempt.

## Premises

1. `g02_generate` gives arms B and C with an injected model and critic, `g02_notes` gives neutral notes: **true.**
   The spike calls the module's own prompt builder, exemplar rule, retriever and arm-C choice (`_choose`, fed the
   negated share) rather than `iter_generate`, because `iter_generate` always also writes arm A, which this row
   does not use.
2. Version-3 sections and the held-out half: **partly false.** Sections come from the version-3 units and frame as
   stated, but `heldout.json` holds citation-mark counts, not a list of held-out documents. The held-out half used
   is the G-02 run sheet's document split (`--split-seed 0 --test-fraction 0.5`, `docs/expert-run-sheet.md`); it
   does not break the objective.
3. Both trial models answer a synthetic smoke call: **true.**

## What this does not show

- Ten sections and 20 reads: too few to estimate the effect; the result is a kill signal, not a size.
- An LLM reader, no expert: the reader's sense of "gives the grounds" may differ from the expert's.
- The critic and the generator are the same model; arm C's choice is a single LLM critic's, not the product critic.
- Arm B is not scored by the critic, so nothing says whether C beats B on the critic's own measure.
- Not gate evidence; nothing here changes a gate, a threshold or D-029 outcomes.

## Deviations and residuals

- **One extra small module.** The reader diagnosis lives in `experiments/g02_spike_probe.py` (run once before the
  freeze, synthetic only, 40 calls), not inside `g02_spike.py`; `g02_spike probe` calls it.
- **Notes prompt section type empty.** "No use of section types": the notes prompt got an empty section type and
  the generation prompt the module's default "unknown".
- One-shot code (D-035 item 5): no hardening; `run` refuses a second run and any change of code or sections after
  the freeze.
- No figure was computed before the freeze; nothing was changed after the run.
- Connection: `experiments/g02_spike.py` and `experiments/g02_spike_probe.py` are unwired by design, called by
  their own command lines; row EP-47. `trial_provider.cloud_model(max_tokens=…)`: production caller `g02_spike`.
- Default-model review owed after this PR.
