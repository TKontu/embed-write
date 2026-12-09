# DE-19: the demo marks a paragraph out of the usual zone order (R313/A190)

Base main fe8faa6. Claude lane (Codex limit, D-008). Seen by the executing agent, not the expert. No corpus
text here; counts and paragraph indices only.

## Premises (checked before code)

1. A forward-order function exists and imports: `experiments.zone_flag.rank_backward(z, i)` (ZP-05's
   rank-backward steps into and out of position i; `other` kept, never ranked or bridged). True.
2. The demo loads sidecars by the report's name (`/api/support/<name>`, `/api/register/<name>`,
   `/api/placement/<name>`, DE-07 to DE-18). True.
3. Stored zones reachable on this host: the demo report's DE-12 sidecar
   (`output/demo-r313-de18/report.characterisation.json`) holds a zone per paragraph, 90 of them ZP-01's
   agreed zones (two LLM readers) and 1,365 the arm-D probe's guesses. True for the agreed zones.

## The rule (no re-implementation in JS)

`experiments/demo_order.py` builds `<report>.order.json` from a zones file
`{kind, report_sha256?, sections: [[{paragraph, zone}, ...]]}`. A paragraph is flagged when the step into it,
from the paragraph before it in its section, goes back in the order frame → grounding → method → findings →
reasoning → verdict: `zone_flag.rank_backward(z[:i+1], i) > 0`. `against` lists the earlier zones of the
section that rank above it (each pair checked with the same function). `paragraph` is the index among the
report's top-level paragraphs, the numbering `editor/demo/order.js` draws on. The page draws only what the
sidecar says (one margin mark per flagged paragraph, a click opens one sentence), for engineering and
social-science only; any other kind, or no sidecar, shows no mark and one line: "Order not shown for this kind
of report."

Note for the reader: ZP-05's main figures (the ones on the page) are for its first-order model score; the
mark uses ZP-05's rank-backward step, whose beside figure in ZP-05's record is close to it (rank-only AUC
0.5819 engineering, 0.6610 social-science; `docs/discovery/zone-flag-r313.md`, "Beside, deciding nothing").
The page quotes only the main figures, as the packet requires.

## The strength line (verbatim, from `editor/demo/order.js`)

Engineering: "How strong this mark is: weak for engineering reports. In a test on paragraphs moved by
machine, the measure behind it told a moved paragraph from one in place only a little better than chance (AUC
0.57, interval 0.53 to 0.60). The zones are LLM-built and agreed by two readers; no expert has judged them.
Later tests found it uses the direction of the order, not only which zones sit side by side (less settled for
engineering); it says nothing about a missing paragraph. A hint, not a verdict."

Social-science: the same with "moderate for social-science reports", "moderately well (AUC 0.68, interval
0.61 to 0.74)" and without "(less settled for engineering)".

Sources (ZP-05's figures, `docs/todo-09-corpus.md` ZP-05 done line): engineering "AUC 0.5700, 97.5 % 0.5303 to
0.6032"; social-science "AUC 0.6762, 0.6069 to 0.7437"; "LLM-built zones agreed by two readers, no expert
judgment". Later caveats, one clause each:
- ZP-12 done line: "the flag's AUC in engineering is above direction-scrambled order" and the same for
  social-science → "uses the direction of the order, not only which zones sit side by side".
- ZP-11 done line: engineering "power 0.810, within 0.06 of 0.8: not settled" → "(less settled for
  engineering)".
- ZP-09 done line: "finds a removed paragraph in 0 of 6 kinds (none)" → "it says nothing about a missing
  paragraph".
- ZP-08 and ZP-10 are not quoted separately: ZP-10's "above shuffled order" in both kinds is covered by
  ZP-12's stronger reading; ZP-08's "above independent zones" adds nothing a reader of the mark needs.

## Real-report run

Adapter (private, `output/demo-r313-de19/adapt.mjs`, not committed): the agreed zones of the DE-12 sidecar
only (probe guesses left out: they failed ZP-01's pass bar), sections bounded by the report's headings,
paragraph index from `docmodel.parseMarkdown`. 89 agreed paragraphs placed (1 did not start a top-level
paragraph and was left out), 28 sections, kind engineering; 9 flagged. Page `demo-placement-r313-de19` built
with `build-static.js --order`, `pages.json` backed up to `pages.json.bak-20261209-de19`.

`smoke:served` (`http://172.19.0.3:8742/p/demo-placement-r313-de19`): 8 PASS, 0 FAIL in light and dark at
1280x900 and 1366x768, plain and `--block 228`; 4 PASS more with `--block 228 --open-order` (orderMarks 1,
orderOpen true in each). Captures in `output/demo-r313-de19/` (private). The lane looked at
`block-228-light-1366x768.png` (a small underlined "out of the usual order" at the paragraph's right edge, a
thin rule beside it, no fill; the strength line in the side panel under the suggestions) and
`block-228-open-dark-1366x768.png` (the note opened below the mark, five short lines, readable on the dark
background; the paragraph's zone band and highlights unchanged).

## Residuals

- The legend's zone line (DE-12) still says "No claim about order or structure."; with the mark on the page
  that sentence reads oddly. Not changed (out of this row's files' purpose); the planner's call.
- The adapter that turns the DE-12 sidecar into the builder's input is not committed; sections there are the
  report's heading sections, not ZP-01's drawn sections.
- The mark's rule is the rank step, the page's figures are the model score's (see the note above).
- The mark floats in the text column's right edge, not in a separate margin; a long note pushes the text over
  while open.

## 2026-12-09: DE-20 (R313/A191)

- The zone legend's source line ends "Order: see the margin marks and their strength line." when order
  marks are drawn; without them it still ends "No claim about order or structure." (byte-identical output).
- `demo_order.py` requires `report_sha256` (64 hex) and always writes it; `build-static.js --order` (exit 2)
  and the report-mode `/api/order/` (409) refuse an order sidecar whose sha is absent or not the report's,
  through DE-07's `matchingPlacement`. The sample route stays exempt, as the other sample sidecars are; the
  bundled sample's zones and order files now carry the sample text's sha anyway.
- The adapter is committed as `editor/demo/order-adapt.js` (JS: the paragraph numbering is docmodel's).
  Rerun on the DE-18 report copy: 90 agreed read, 89 placed, 1 not placeable (not a top-level paragraph),
  28 sections; the rebuilt sidecar's paragraphs equal DE-19's (9 flagged). Page `demo-placement-r313-de20`.
- The order panel says how many marks could not be placed (none on the real report).
- Residual: sections are the report's headings, not ZP-01's drawn sections; using those would need a stored
  per-report section split keyed to the same paragraph numbering and a choice of which split the page shows.

## 2026-12-09: DE-21 (R313/A192)

- The mark is ZP-05's rank-backward step; the strength line now names that step's own figure (rank-only AUC
  0.5819 engineering, 0.6610 social-science, rounded; `docs/discovery/zone-flag-r313.md`, "Beside, deciding
  nothing"), says no interval was computed for it (none is in the record), and keeps the model score with its
  interval as the fuller measure's (main table: 0.5700, 0.5303 – 0.6032; 0.6762, 0.6069 – 0.7437). Verbatim:
  - engineering: "How strong this mark is: weak for engineering reports. In a test on paragraphs moved by machine, the measure behind it told a moved paragraph from one in place only a little better than chance (AUC 0.57, interval 0.53 to 0.60, for the fuller measure). The mark uses its simpler rank step, which on its own scored AUC 0.58; no interval was computed for it. The zones are LLM-built and agreed by two readers; no expert has judged them. Later tests found it uses the direction of the order, not only which zones sit side by side (less settled for engineering); it says nothing about a missing paragraph. A hint, not a verdict."
  - social-science: "How strong this mark is: moderate for social-science reports. In a test on paragraphs moved by machine, the measure behind it told a moved paragraph from one in place moderately well (AUC 0.68, interval 0.61 to 0.74, for the fuller measure). The mark uses its simpler rank step, which on its own scored AUC 0.66; no interval was computed for it. The zones are LLM-built and agreed by two readers; no expert has judged them. Later tests found it uses the direction of the order, not only which zones sit side by side; it says nothing about a missing paragraph. A hint, not a verdict."
- The zone legend's order sentence shows only when at least one mark is placed in the text shown
  (`orderPlacement`, `editor/demo/order.js`, called by `app.js`); a sidecar that draws none leaves the legend
  as without a sidecar. Page `demo-placement-r313-de21`.
