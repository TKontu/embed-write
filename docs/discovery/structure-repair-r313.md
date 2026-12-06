# MV-12: structural layer repair before zones (R313/A95)

Source: the loop manager's read-only stream audit of 2026-12-06 (private `output/audit_20261206-3/report.md`).
Machine-computed counts over the private version-3 frame (40,791 sentences, 65 documents); no expert judgment, no
provider call, no corpus text, heading or document name.

## What changed

1. **Heading levels.** `annotation_sample._sections` takes an optional `outline` dict and fills it with the level
   and text of every heading it already parses (no second parser). `experiments/membership.section_outline` turns it
   into `section_level` (Markdown depth, 0 before the first heading) and a path of enclosing section indices
   (`cleaned_section_path` in MV-08's file, `source_section_path` in MV-11's). `section_type` stays `unknown`: the
   frame has no genre heading map (multi-subject corpus), so no section types are derived.
2. **One section key.** Both files carry `section_key` = `<doc_id>#` + 16 hex of sha256 over the section's own
   normalised heading text and its occurrence number among the document's headings (`experiments/membership.py`).
   The bare indices are renamed `cleaned_section_index` (MV-08) and `source_section_index` (MV-11); no field named
   `section` remains. A path-based key was tried first and rejected: the cleaning rewrites every heading to level 1,
   so paths would not join.
3. **Unmapped counted.** `membership.read_membership` yields mapped rows and counts left-out rows by reason
   (`paragraph:<reason>`, `section`); `placement_recovery` uses it and writes the counts to
   `population.membership` of its results.
4. **Two paragraph sizes.** `paragraph_size` is renamed `paragraph_size_frame` (same meaning: frame sentences of the
   paragraph); `paragraph_size_source` counts all source sentences of the paragraph.
5. **Rebuilt** into new directories; the old files are untouched.

## Counts before and after

| | MV-08 (cleaned) | MV-11 (raw source) |
|---|---|---|
| sections (65 at level 0) per level, after | 1: 3,252 | 1: 180; 2: 3,850 |
| sentences per level, after | 0: 271; 1: 40,520 | 0: 268; 1: 2,784; 2: 37,555; unmapped 184 |
| sections holding frame sentences, before / after | 3,021 / 3,021 | 3,021 / 3,021 |
| unmapped by reason | none | `not_found` 184 |
| paragraphs whose two sizes differ | 2,810 of 33,102 (all source > frame) | 4,405 of 15,433 (source > frame 4,028; source < frame 377) |

Before: sections were flat (no level). The cleaned documents carry only level-1 headings, so nesting comes from
MV-11's file only.

Join across the two files: 40,607 sentences are mapped in both. Before, their bare section indices differed for
31,315 (the audit's figure, reproduced); the indices still differ for 31,315 but no longer share a name. After,
`section_key` joins for 40,037 of 40,607 (98.6 %); the 570 that do not all lie in 3 documents, none before the first
heading (a heading whose text or occurrence differs between the cleaned and the raw document).

`paragraph` and the frame-sentence size are unchanged for every row of both files (checked row by row against the
old files).

## PL-01 re-run

`python -m experiments.placement_recovery run` on the rebuilt MV-11 file: every reading, interval, difference and
the companion are identical to PL-01's results (only input and code hashes, times and the new
`population.membership` block differ). Reading: placement signal, centred arm (a) interior top-1 67.3 %
[65.7, 68.7]. The population is the same (28,379 sentences, 6,138 paragraphs); 184 unmapped rows are now reported.

## Files (private)

- `output/moves/frame-r313-v2/membership.jsonl` sha256 88d5ff2857b22fda66365d954dae9765e2f43c4c87b67198a2d9d99673579caf
- `output/moves/paragraphs-r313-v2/membership.jsonl` sha256 defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01
- `output/moves/pl01-r313-v2/results.json` sha256 03d2fdb92e076c0401c550da296865f22561c86306d95c46794ac788f55f7484

## Residuals

- Not in scope: one-sentence paragraph split errors, sentences split by display equations (131 of the 184
  unmapped), MV-09 findings (audit items 4, 5, 9).
- 570 sentences in 3 documents whose section key does not join (heading changed by the cleaning); not repaired.
- 377 MV-11 paragraphs where `paragraph_size_source` < `paragraph_size_frame` (the segmenter on raw, unnormalised
  paragraph text finds fewer sentences, or a sentence crossing a break counted in its first paragraph).
- `section_type` stays `unknown` (no heading map for this corpus).
