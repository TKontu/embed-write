# Unit levels: a choice for the operator

R313/A25, EP-12 (unit level tags). **Proposed, not decided.** LLM-built proposal; no expert ruling.
Code references below are pinned to start commit `b9304b8b437bfd091a3bc7d2c1def74e17303112`.
Only tracked records and code were inspected. No experiment or private-data check was run.

## The question

May a direction learned from contrasting sentences also score a clause (part of a sentence) or a
window (two or three adjacent sentences; "window2" and "window3" below)? Architecture rule I2 forbids
comparing embeddings of different text sizes (`docs/architecture.md:93`). Your ruling D-026 asks to
score every unit on the same directions and compare the units (`docs/decisions.md`). Without a ruling,
later code can silently mix sizes. This is a policy gap, not evidence that published numbers are wrong.
- **Choice A, strict:** each size gets its own directions, so new contrast pairs and a new run.
- **Choice B, one exception:** sentence directions may score all sizes; nothing is computed again,
  but a score of one size is not proven to mean the same as that score of another.

## What happens now

- `service/vectors.py:14–17,46–71`: the only levels are sentence, block and section.
  Typed equality, dot product and cosine reject different levels. The embedding wrapper checks
  the returned tag (`service/embedder.py:58–67`). EM-03 (level-safe vectors) records that its lint
  cannot detect arithmetic on raw values (`docs/todo-02-embedding.md:53–54`).
- `experiments/epistemic_units.py:154–171`: clauses are slices, sentences are frame texts,
  windows join two or three adjacent sentences under one heading. Their rows retain type and members.
  `experiments/epistemic_corpus.py:101–108,134–150`: every kind uses `Level.SENTENCE`, then
  discards the tag and stores float32 numbers. Pair poles use that same function and level
  (`experiments/epistemic_dims.py:289–296`). Pair text is a role, not a checked granularity.
- `service/candidates.py:130–159`: the real ONNX backend tokenizes, pools and normalizes without
  using level; level only labels the result. Thus changing only the tag cannot change its numbers
  (code inference, not a new model run). The hash test stub **does** hash the level
  (`service/embedder.py:93–108`); this conclusion cannot be generalized to all backends.
- `experiments/epistemic_corpus.py:68–72,139–154`: unit metadata records counts and unit/frame/code
  hashes. Each `vectors-<type>.npy` holds a numeric matrix; its JSON records model, unit-file hash,
  completed rows and seconds. Type is in the filename and unit rows, not a checked vector level.
  Reuse JSON adds model-file/source-freeze/source-vector hashes, copy/embed/repeat counts and final
  vector hash (`experiments/epistemic_reuse.py:54–73,126–167`). It still has no level field.
  Pair JSON holds model and ordered text hashes, no level (`experiments/epistemic_dims.py:293–296`).
- `service/vector_store.py:29–50,102–110,169–182`: the separate service LMDB cache already puts
  model/version, level, content hash and dimensions in its key; stored headers also carry level.
  The experiment files above do not use that cache (`experiments/epistemic_corpus.py:134–154`).
- `experiments/epistemic_dims.py:322–324` subtracts low-pole vectors from high-pole vectors.
  `experiments/epistemic_directions.py:16–21` averages those differences and normalizes the direction.
  `experiments/epistemic_dims.py:421–431` multiplies any named unit matrix by direction rows:
  no level check, vector mean subtraction, whitening or additional normalization there.
  The current unit comparison applies the same directions to sentences and windows
  (`experiments/epistemic_dims.py:818–830`); the generic projector also accepts clause files.
  Clauses were not embedded in version 2 after the failed splitter read, per
  `docs/discovery/epistemic-reembed-v2-r313.md`, “Result” and “Clause unit”.
- `experiments/epistemic_dims.py:835–839` centres and scales **scores separately per unit type**
  before comparing window scores to member-sentence scores (`:781–789`). This is not vector whitening
  or proof of a shared score calibration. The separate component diagnostic centres vectors
  (`:434–445`) and removes score associations (`:745–755`), not the headline projection.
- `experiments/epistemic_anchor.py:243–261` builds pair directions and projects sentence arrays
  without centring; its position display standardizes scores (`:346`). Support uses those directions
  and that projector (`experiments/epistemic_support.py:405–406,462–470`); its probe separately fits
  centred components and training-set scaling (`:126–133`). These are different operations.
- `experiments/epistemic_reuse.py:80–98` indexes the first old row by SHA-256 of exact UTF-8 text
  across **all** types; new repetitions are indexed within the current type. No type enters the key.
  Model files, dimensions and source completeness are checked separately (`:54–73`).

## A — enforce separate levels throughout

Add CLAUSE, WINDOW2 and WINDOW3, retaining SENTENCE, BLOCK and SECTION. Store level and schema
version beside every vector matrix, including pair poles. Validate them at load and projection.
Pair poles must have a declared, checked unit kind; build a direction for each target level from
pairs of that level. Do not merely relabel sentence pairs as windows. Until suitable pairs exist,
that level's projection is unavailable. This makes A a method change, not just a metadata repair.
It protects comparisons and reuse against accidental type mixing. It does not repair bad splits,
confounded pairs, length effects or prove that separately learned scales are comparable.

Reuse key: `(encoding identity, level, SHA256(exact UTF-8 text))`.
Encoding identity (what fixes the numbers a text gets) includes model-file hashes, tokenizer/prefix/pooling/normalization settings and
output dimensions/dtype. Retain source hashes and verify exact text on a hash hit.
Historical BGE-M3 arrays can be labelled in **new copies**, with provenance, without recomputation
when encoding identity is established. Do not call a historical cross-type copy a new same-level hit.
New cross-level hits are refused; missing same-level vectors and new pair texts must be embedded.
A level-sensitive backend needs recomputation. Cost: larger implementation, new pairs and validation;
no timing estimate was measured. Existing figures remain historical, not evidence for the new method.

Change after approval, with tests: `service/vectors.py`, `scripts/lint_levels.py` (fixed list, `:17`);
`experiments/epistemic_{corpus,reuse,units,pairs,directions,dims,anchor,support,structure}.py`.
Extend or confirm unchanged: `service/dirty.py:18–22,86` (parent table, one bucket per level),
`analysis/aggregate.py:19`, `experiments/arms/whitening.py:131–184` (saved per-level transform), other
`Level` callers, service-cache round trips. The planner updates architecture, decisions and backlog.

Draft decision A: “I2 covers epistemic direction projections. Clause, sentence, window2 and window3
are distinct levels. Persist and check levels in arrays, pair sources, directions and reuse keys.
Build each direction from pairs at its target level; reject a mismatched projection or reuse.
Compare validation statistics by unit type, without asserting a common calibrated score scale.
Preserve old runs at their original commits; introduce this method only through new freezes.”

## B — allow a narrowly named projection operation

Record that one frozen concept direction is a measurement axis, not another corpus unit.
Permit its scalar projection for clauses, sentences, window2 and window3 in the same encoding space.
Keep unit kind and pair provenance in metadata and reports; no new service Level enum is required.
Use an explicit projection interface, not a general bypass of typed dot or cosine checks.
Forbid cross-level unit-to-unit similarity, retrieval, clustering, vector averaging and shared fitted
whitening. No mixed-level transform fitting. Comparing scalar validation results is allowed;
claiming equal calibration across types requires separate evidence. New models or transforms need
an explicit compatible-space identity and validation before reuse or projection.
This protects I2's ordinary comparisons while allowing the D-026 experiment. It does not remove
length/segmentation effects or prove the direction measures the same thing at each size.

Reuse key: `(encoding identity, SHA256(exact UTF-8 text))`, intentionally without unit kind,
only for this level-independent encoding path. Identity is as in A; verify exact text on a hit.
Record source and target kinds for copied rows. A backend or preprocessing that depends on kind
must include kind in the identity and cannot use this exception. No vectors need recomputing for
metadata alone; label new copies and verify hashes. Cost: smaller metadata/interface/test change,
plus an explicit policy exception. No experiment cost estimate was measured.
Files: experiment corpus, reuse, directions, dims, anchor, support and structure modules, with tests;
planner's architecture, decision and backlog records. Keep service comparison guards intact.

Draft decision B: “For D-026 only, I2 does not prohibit scalar projection onto a frozen concept
direction in the same recorded encoding space. Preserve unit kind and pair-source provenance.
Exact-text reuse may cross unit kinds only when encoding is independent of kind. This exception
does not permit cross-level unit similarity, retrieval, clustering, vector averaging or shared
fitted transforms. Scalar scores are not automatically calibrated across kinds. Preserve old
freezes and figures; record this contract in new freezes before using revised readers.”

## Evidence, recommendation and safe follow-up

For **both** options, the stream audit's published cross-type reuse counts are **2 sentences,
118 window2 and 181 window3 rows; no number changes**, as recorded in `docs/todo-01-experiments.md:74`
(EP-12, stream audit 2 finding 6). These are the audit's counts, not a new measurement or the total
reuse counts. The earlier stream finding is in `docs/discovery/epistemic-dims-audit-log.md:154–155`.
A would exclude such hits prospectively; B retains them under the stated identity check.

**Recommendation: B, proposed, not decided.** It preserves the same-axis comparison requested by
D-026 and matches the real backend's tag-independent calculation. A offers stronger separation
but needs different pair sets and changes the scientific comparison. The operator chooses.

For either choice, first let the planner coordinate with EP-17 (pair repair), EP-20 (anchor repair),
EP-21 (quotation/length checks), and EP-22 (frame repair). Do not modify their running inputs.
Existing freezes check code and metadata (`experiments/epistemic_dims.py:210–270`;
`experiments/epistemic_support.py:421–431,537–541`), so never patch a frozen folder in place.

- **A, step 1:** record the ruling; implement tags, same-level reuse and fail-closed readers in an
  isolated revision. Check synthetic cross-level comparisons/reuse fail, all levels round-trip,
  same-level reuse succeeds, and legacy fixtures require an explicit legacy reader.
  **Step 2:** after shared-module lanes finish, label new artifact copies, build missing per-level
  pairs, and freeze a new run. Check old file hashes unchanged, copied numeric arrays identical,
  every direction matches its target level, and the gate passes. Publish new figures separately.
- **B, step 1:** record the ruling; add the projection contract, provenance and encoding identity.
  Check cross-kind identical text reuses only under equal identity, incompatible identities fail,
  projections equal the old formula, and ordinary cross-level similarity still fails.
  **Step 2:** after shared-module lanes finish, copy and label artifacts and create new freezes.
  Check old hashes unchanged and copied arrays and projection scores identical; run the gate.
  Keep published figures and original freezes intact. No ruling here selects a unit or judges G-01.
