# MV-59 · Gate (5) gold-slice page builder and D-100 person-touchpoint reader, tried on invented data

**A tool, not a Gate (5) reading (R313/A345, 2026-12-15; D-100, D-079, D-080, D-106, D-107).** No corpus text was read, no stored real-label output was touched, no cloud request was made, and nothing is decided for MV-44. Row MV-59 of `docs/todo-09-corpus.md`; module `experiments/closed_labelling_gold.py`; tests `tests/test_closed_labelling_gold.py`.

## The commands

```bash
cd <checkout>
PY="env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /work/embed-write/.venv/bin/python"
OUT=/work/embed-write/output/moves/<folder>   # private, outside tracked files
ROOT=/work/embed-write/output/moves/<preview-root>  # private review root

# 1. Strictly blind build (never opens table.jsonl, report.json, or reader journals):
$PY -m experiments.closed_labelling_gold build \
  --scheme $IN/scheme.json --sections $IN/sections.jsonl --config $IN/config.json \
  --out $OUT --root $ROOT

# 2. Counts-only progress check (never prints notes or corpus text):
$PY -m experiments.closed_labelling_gold summary --out $OUT --answers $ROOT/answers.json

# 3. D-100 Gate (5) touchpoint reading (stops no labelling and drops nothing by itself):
$PY -m experiments.closed_labelling_gold read \
  --out $OUT --table $IN/table.jsonl --report $IN/report.json --answers $ROOT/answers.json

# 4. Optional D-100 soft-vote blend for MV-58 (forces counts=false on gold rows, tags blended heads in top_up):
$PY -m experiments.closed_labelling_gold blend \
  --out $OUT --table $IN/table.jsonl --report $IN/report.json \
  --answers $ROOT/answers.json --out-table $OUT/blended_table.jsonl
```

- `build` hashes `scheme.json`, `sections.jsonl`, `config.json`, the module code (`closed_labelling_gold.py`, `moves_inventory.py`), `/work/reviewserver/templates/doc-review/index.html` (pinned `TEMPLATE_SHA = 4ae06ca19afceb65d6568fd083bf71e2f6020dab6d96ac06582bdcad6c9ba0a6`), the rendered page, and `gold_key.json` into `gold_plan.json`. Refuses writing `OUT` or `ROOT` inside tracked repo directories, refuses any section from `not_shown` or from `scheme.json` prompt examples (`roles`/`marks` `examples`), refuses duplicate JSON keys or overlapping stretches, and embeds zero model answers.
- `summary` verifies `gold_plan.json` and `gold_key.json` hashes and `doc_id == "<page_id>:<page_sha256>"` (supporting both server `answers.json` and direct `doc-review-answers/1` exports) and outputs counts and timestamps only.
- `read` holds an exclusive lock on `$OUT`, verifies every pinned input and code hash, validates `table.jsonl` (streamed) and `report.json` against MV-57's exact schema, records `table_sha256`, `report_sha256`, and `answers_sha256`, and computes D-100's Gate (5) touchpoint reading per task:
  - Under `min_answered` valid answers (excluding `mark_options.unsure` for marks): reading is `"not enough marks"`.
  - Otherwise, for each reader `A`, `B`, and `A_and_B_agreed`, computes raw agreement `S(X)` and Cohen's kappa (`experiments.moves_inventory.kappa`) with whole-document 95% linear percentile bootstrap CIs (`np.random.default_rng(bootstrap_seed)`), reported alongside `A_vs_B` agreement on the same answered slice and `published_kappa_range`.
  - Classifies each reader against `person_certainty`: `"within the person's noise"` when `ci_hi >= person_certainty` (appending `"and more agreement than a marker right <pct>% allows: certainty may be too low for these marks, or errors are shared"` when `ci_lo > person_certainty`), `"further from the person than that noise explains"` when `ci_hi < person_certainty`, or `"cannot tell"` when non-finite. Task-level `reading` mirrors `readers['A_and_B_agreed']['reading']` (or `"not enough marks"` when `valid_answered < min_answered`).
  - Computes per-category whole-document bootstrap CIs by resampling the full set of unique documents in `ab_paired` (dropping zero-weight draws, matching `moves_inventory.agreement`). Populates `flagged_categories` for Gate (3)'s one definition revision by the exact rule: for `role`, any named role (`cat != "other"`) with `(n_ab_agreed > 0 and agreement_on_ab_ci[1] < person_certainty)` or `(n_ab_agreed == 0 and n_person > 0 and agreement_on_person_ci[1] < person_certainty)`; for a mark task, the mark name itself when `readers['A_and_B_agreed']['raw_agreement_ci'][1] < person_certainty`. Emits public counts in `gold_results.json` plus private sentence keys in `disagreements.json` where the person differs from both A and B (split into `ab_agree` vs `ab_disagree`).
- `blend` holds an exclusive lock on `$OUT`, refuses writing `--out-table` inside tracked repo directories, streams `table.jsonl` atomically to `--out-table`, forces `counts = false` on every gold-slice row, blends valid person answers at weight `soft_vote_weight` with reader votes (weight `1.0` per valid reader vote, or pure person vote if neither reader answered; skipping `mark_options.unsure` and unanswered items), adds each blended head (`"role"` and/or mark name) to `top_up` without duplicates, and writes `blend_manifest.json`.

## Input, config, and output schemas

### `config.json` (zero hidden defaults)

- Required keys: `page_id`, `title`, `subtitle`, `meta`, `tasks` (non-empty unique list of `"role"` and/or named marks from `scheme.json`), `min_answered` (positive int), `person_certainty` (float in `(0, 1)`), `published_kappa_range` (`[lo, hi]` in `[0, 1]`), `bootstrap_draws` (positive int), `bootstrap_seed` (int >= 0), `soft_vote_weight` (float > 0), `not_shown` (list of excluded doc IDs, may be empty).
- Conditional keys: `none_option` (required non-empty string disjoint from scheme roles and `"other"` when `"role"` is in `tasks`), `mark_options` (`{yes, no, unsure}` of three unique non-empty strings, required when any mark is in `tasks`).
- Missing, unknown, malformed, or duplicate JSON keys are refused.

### Outputs (private `$OUT` and `$ROOT`)

- `$ROOT/pages/<page_id>.html` and `$ROOT/pages.json`: `doc-review/1` page on the pinned template (running text in reading order, exact UTF-16 sentence highlights via `service.review_moves.sentence_spans`, right-margin `question` bubbles with `option_hints` from `scheme.json`, definitions appendix at the foot, <= 4 MiB).
- `$OUT/gold_plan.json` and `$OUT/gold_key.json`: pinned hashes, counts, task list, and private annotation-to-sentence mapping.
- `$OUT/gold_results.json` (counts and D-100 readings only; zero corpus text or doc IDs) and `$OUT/disagreements.json` (private sentence keys split by `ab_agree` vs `ab_disagree`).
- `$OUT/blended_table.jsonl` (at `--out-table`) and `$OUT/blend_manifest.json`.

## Verification on invented data

### Unit tests & end-to-end MV-57 → MV-59 → MV-58 integration (CPU, `.venv`)

- **Tests-first red commit:** `936ae7a4596b46b9c922f236a73762094ba76a7a` (failed with `ImportError` before implementation; `/tmp/a345/tests-red.log`).
- **Green implementation commit:** `29832ecd6978c96efe3abbe11103c0d1812f153e`.
- **Unit test run (`/work/embed-write/.venv/bin/python`, lease `8695c7bd38`, `cpu:2`, `OPENBLAS/OMP/MKL_NUM_THREADS=2`):** `Ran 17 tests in 3.046s`, `0` skipped, `OK` (`/tmp/a345/unit-tests-2.log`; repair tests-first red run lease `c96edd278a`, `/tmp/a345/tests-red-2.log`). Covers `build` blindness, `not_shown` and prompt-example section refusal, `TEMPLATE_SHA` mismatch refusal, tracked-repo output guard (including re-running `blend` on an existing file inside a gitignored directory of a git repo), duplicate-key / missing / unknown config refusal, stripped `none_option` disjointness, `mark_options` validation without mark tasks and omission of mark fallback hints on role-only builds, `option_hints` and definitions appendix, multi-stretch deduplication and overlap refusal, `summary` counts-only (no note leakage) plus refusal of wrong direct export schema and falsy non-dict server-map entries, `read` and `blend` missing-table `SystemExit` refusal, `read` hash-mismatch refusal, under-`min_answered`, D-100 classifications (within noise with and without upper-check note, further from person, cannot tell), whole-document bootstrap determinism (including per-category resampling over the full `ab_paired` document universe dropping zero-weight draws), per-category flagging, `mark_options.unsure` exclusion, `disagreements.json` split, `blend` math (2 readers / 1 reader / 0 readers / `unsure` skipped / `counts=false` / `top_up` deduplication), CLI `main()`, and full **MV-57 → MV-59 → MV-58** integration (`closed_labelling` → `closed_labelling_gold` → `move_tagger_multi` with `FakeEngine`, verifying `top_up_in_train = true` trains blended heads while excluding gold rows from `eval_mask` and held-out kappa, and `top_up_in_train = false` keeps gold rows out of both train and eval).

### Real headless Chromium verification on invented data (D-079, D-080)

- **Page:** 2 invented documents, 3 invented sections, 15 invented sentences, 3 invented roles + `none of these`, 2 invented marks (`hedged`, `contrast`) with `{Yes, No, Unsure}`, `45` annotations, `16` blocks, `78,042` bytes. Built onto private `/work/embed-write/output/moves/mv59-r313-smoke/preview-root/`, served on a temporary loopback `service.review_server` instance stopped cleanly by PID afterwards (`returncode: 0`).
- **Lease & browser:** `gq` lease `eedc899898` (`cpu:4`, `OPENBLAS/OMP/MKL_NUM_THREADS=4`), `/usr/bin/node` + `/home/dev/.cache/ms-playwright/chromium-1194/chrome-linux/chrome` (`Chrome/141.0.7390.37`), exit 0 (`/tmp/a345/browser-smoke-2.log`).
- **Viewport metrics (`look.json`):**

| Viewport | Exact anchors | Paper exact | Overlaps | On paper | Sideways scroll | Click open | `option_hints` | Help popover + Esc | Save/reload |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1440×900` | `45/45` | `true` | `0` | `0` | `0` | `true` | `4/4` aria + `.oh` | open (`4` terms) & Esc closed | `45/45` restored |
| `1000×800` | `45/45` | `true` | `0` | `0` | `0` | `true` | `4/4` aria + `.oh` | open (`4` terms) & Esc closed | — |
| `390×844` | `45/45` | `true` | `0` | `0` | `0` | `true` | `4/4` aria + `.oh` | bottom sheet | — |

- **Errors:** `0` console errors, `0` page errors (external `cdn.jsdelivr.net` font requests blocked offline as intended).
- **Post-browser pipeline check on saved `answers.json`:** `summary` (`45/45` answered), `read` (`role`: `"further from the person than that noise explains"`, `hedged`: `"within the person's noise"`, `contrast`: `"not enough marks"` due to 15 `Unsure`), and `blend` (`15/15` gold rows forced `counts = false`, `role` blended `15`, `hedged` blended `15`, `contrast` skipped `15` unsure) all exited `0`.
- **Private outputs & hashes (`/work/embed-write/output/moves/mv59-r313-smoke/`):**
  - `out/gold_plan.json` sha256: `1d819b110dddd1ae352aa95836f48fc33d90d214cec722468102c65925a7a03e`
  - `out/gold_key.json` sha256: `0dfe9f0646475d8546c84d497fabcd2a9757e1864ddf3b56789e24df905ac9d5`
  - `out/gold_results.json` sha256: `fdb09ecd45cd9c2bc9eab46b72e489ef4572fe9464f19e0aaa5feb77e35a0766`
  - `out/disagreements.json` sha256: `181d6cff2b0ebc08c88a52623c35e81b536b6d1f48564dc69079b9860e273f00`
  - `out/blend_manifest.json` sha256: `7014542f76fc4b58fc5c3ce52a58781f4c11c405a9e9cd41128194186cfd4757`
  - `out/blended_table.jsonl` sha256: `3ff0ec64c365a13e9281cb2b2be6617ed6c558f6a3593bdd7f058c66e627801f`
  - `preview-root/pages/mv59-r313-smoke.html` sha256: `2513402acac48e8c21aadc2aad44d3a02fde0a40a7d18a02d997738eaf86ac60`
  - `look/look.json` sha256: `bbabbb69221fcd8b552a0987be9dfc03c6d15b7a57ee6f780d461a082ed4e005`
  - Screenshots (`/work/embed-write/output/moves/mv59-r313-smoke/look/shots/`): `1440-top.png`, `1440-selected.png`, `1440-help-popover.png`, `1440-definitions.png`, `1000-top.png`, `1000-selected.png`, `390-top.png`, `390-sheet.png`.

## What MV-44's freeze still has to decide

1. **Slice size & section draw:** how many sections/sentences enter the Gate (5) blind slice, how they are drawn, and which document IDs go into `not_shown`.
2. **Asked tasks:** whether the person marks `"role"` only or `"role"` plus specific marks from the final MV-43 scheme, and the exact wording of `none_option` and `mark_options`.
3. **Touchpoint parameters:** `min_answered`, `person_certainty` (D-100's ~0.60 cut), `published_kappa_range`, `bootstrap_draws`, and `bootstrap_seed`.
4. **Whether `blend` is enabled:** whether MV-44 uses D-100's optional soft-vote blend (and at what `soft_vote_weight`, e.g. `0.6`) to feed blended gold rows into MV-58 via `top_up_in_train = true` with `counts = false`.
5. **Gate (3) revision rule:** how flagged categories from `gold_results.json` and private `disagreements.json` inform Gate (3)'s single permitted definition revision.
