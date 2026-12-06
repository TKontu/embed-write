# EP-46 flag-usefulness page (R313/A78)

**LLM-built, no expert judgment.** The flags come from a single LLM critic (deepseek-v4-flash, D-019 trial model,
the frozen EP-43 prompt version 2, hash `5a48839b…371714`, temperature 0; label derived by
`experiments.epistemic_critic2`). The page, its code and this record were made by an LLM executor. The operator's
marks are the result; none exist yet and none were made here. Counts only: no corpus sentence, heading, title or
document name appears here.

## What was built

- `service/review_flags.py` with commands `freeze`, `label`, `build`, `summary` (caller: its own command line);
  page asset `service/review_pages_assets/flags.{html,js}`; reuses `review_pages._register` and the review
  server's per-page answer store. Tests: `tests/test_review_flags.py` (synthetic only).
- Freeze file `freeze.json` (private folder), sha256
  `595641778034b116eddb45e02eacdd17126fd87e9a8fa15a27ca81ae86851c14`, written before any critic call on corpus text.

## Document choice and labels

- Split: `experiments.g02_notes.split_documents(ids, 0.5, 0)` on the sorted relative paths of `converted/**/*.md`;
  the split id equals the frame's `doc_id` (both are that relative path); all 65 map. 33 training, 32 held out.
- Training documents with at least 150 units: 21; 14 of them are EP-43 pilot or fresh-sample documents and are
  ordered last. The first document of the seeded order (seed 7307) qualified: 235 units, 235 calls (cap 1,200),
  no errors. Labels: grounds_given 88, grounds_not_given 84, not_a_claim 63, unanswered 0.
- Items: a seeded 20 of the 84 flags and a seeded 10 of the 88 controls, shuffled once; page data hash
  `384ac230…49ef0d`. The key (`key-flags-r313.json`) stays in the private folder.
- Peak memory of the label run: 40 MiB (frame streamed, one document held). Smoke call before: 1.

## How to build and summarise

```
python -m service.review_flags build   --out OUT --corpus V3 --root SERVED_ROOT   # planner, after the D-023 audit
python -m service.review_flags summary --out OUT --answers SERVED_ROOT/answers.json
```

Summary: precision = useful flags / answered flags (unsure counts as not useful, reported separately); control
rate = useful controls / answered controls; lift = precision - control rate. KILL if precision < 0.5 or lift < 0.2,
else KEEP; "not decided" under 16 answered flags or 8 answered controls. Prints counts and figures only.

## Seen

Built once into the private folder's own root (not the served root) and opened in headless Chromium through a
loopback review server: 30 items, each with its passage and boxed marked sentence; word-list highlights in 18 of
the 30 (32 hits; 12 passages have no word-list hit); one identical wording on every item; one answer saved, status
"Saved", and survived a reload ("Saved answers restored", 1 of 30). No page errors. That test answer was then deleted.

## What it does not show

- Nothing about usefulness until the operator marks the page; this is one document of one area.
- A single LLM critic; the two EP-43 critics are never combined. Controls are claims the critic did not flag, not
  random sentences.
- The page is not served: a strong-model audit and the loop manager's check come first (D-023).
