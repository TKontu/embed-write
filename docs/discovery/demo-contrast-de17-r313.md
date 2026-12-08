# DE-17: light and dark palettes for the demo page, contrast computed (R313/A148)

Assignment R313/A148, item DE-17 (D-050, the one editor lane). Base: main at 8920202. Page:
`demo-placement-r313-de17` (same inputs as DE-16, copied unchanged; sha256 equal). Colours and counts only.

## Source of truth

`editor/src/palette.js`: `PALETTE.light` / `PALETTE.dark` and `paletteCss()`, which the page injects as
`<style id="palette-css">` (custom properties). demo.css (placement rules) and characterisation.js name only
the properties (`ZONE_COLOURS` is now `var(--zone-<z>)`, `DIM_COLOURS` `var(--hl-<d>)`); legend swatches use
the same properties as the marks. `editor/test/palette-contrast.test.js` reads `PALETTE` and computes the
WCAG 2 ratios; it also checks that no hex colour is left in characterisation.js or in demo.css's placement
rules, that the seven zone colours are distinct per theme, and that `paletteCss()` carries every value.
Theme: `prefers-color-scheme` by default; `?theme=dark` / `?theme=light` forces one (combines with
`?noscroll=1`). The other demo pages keep the system colours (`body.placement-page` only on a placement page).

Alpha fills are composited over the theme's background. The probe band's "effective colour" is the zone
colour at the probe alpha (0.8) over the background (the stripes' gaps are not counted). The
**Withdrawn rule (A148-r1).** The first head tested text over a stack of all four fills (≥ 4.5), as the
packet asked. The page never stacks them: each dimension is its own inline decoration on the same range,
ProseMirror puts all the classes on one element, and the four rules `.ep-hl.ep-<d>` have equal specificity,
so the last matching one wins (hedged, else prescriptive, else attribution, else general). A suggestion on
another range nests and composites its fill over one highlight fill; on the same range the highlight's fill
wins. The real worst case under body text is one highlight fill plus the suggestion's fill.
`editor/test/demo-highlight-structure.test.js` pins this in jsdom: a sentence over the threshold on all four
dimensions is one element with all four classes, nothing nested; the stylesheet's only fill rules on
`.ep-hl` are the four two-class selectors in the order general, attribution, prescriptive, hedged. jsdom
cannot paint, so "one fill shows" is asserted through the DOM and the rule list, not on pixels. The
four-stack cap is what kept the dark fills faint (1.36 to 1.45:1); the rule is withdrawn for this page and
replaced by: text over each fill and over each fill with the suggestion's fill ≥ 4.5 (both themes); dark only,
each fill ≥ 2.0:1 against the background and text ≥ 7:1 over each fill and fill + suggestion. Light keeps
its 1.3:1 floor and its values. (A separate older defect, found in review: a sentence with several
dimensions shows only one of them; it goes to the backlog as its own row and is not changed here.)

## Before (today's colours, Canvas taken as #ffffff / #121212, CanvasText #000 / #fff)

Pairs failing on the old values, light 13, dark 12:

| theme | pair | ratio | min |
| --- | --- | ---: | ---: |
| light | highlight general_particular against background | 1.17 | 1.3 |
| light | highlight attribution_frame against background | 1.17 | 1.3 |
| light | highlight prescriptive_descriptive against background | 1.22 | 1.3 |
| light | highlight hedged_asserted against background | 1.26 | 1.3 |
| light | zone frame band (agreed, solid) | 2.25 | 3 |
| light | zone frame band (probe, at alpha 0.45) | 1.44 | 3 |
| light | zone grounding band (agreed, solid) | 2.31 | 3 |
| light | zone grounding band (probe, at alpha 0.45) | 1.44 | 3 |
| light | zone method band (probe, at alpha 0.45) | 1.72 | 3 |
| light | zone findings band (agreed, solid) | 1.32 | 3 |
| light | zone findings band (probe, at alpha 0.45) | 1.14 | 3 |
| light | zone reasoning band (probe, at alpha 0.45) | 1.97 | 3 |
| light | zone verdict band (probe, at alpha 0.45) | 1.59 | 3 |
| dark | highlight hedged_asserted against background | 1.28 | 1.3 |
| dark | zone frame band (probe, at alpha 0.45) | 2.59 | 3 |
| dark | zone grounding band (probe, at alpha 0.45) | 2.56 | 3 |
| dark | zone method band (probe, at alpha 0.45) | 2.01 | 3 |
| dark | zone reasoning band (probe, at alpha 0.45) | 1.63 | 3 |
| dark | zone verdict band (probe, at alpha 0.45) | 2.17 | 3 |
| dark | zone other band (agreed, solid) | 1.12 | 3 |
| dark | zone other band (probe, at alpha 0.45) | 1.06 | 3 |
| dark | bannerText on bannerBg | 1.07 | 4.5 |
| dark | panelMuted on panelBg | 2.51 | 4.5 |
| dark | panelText on currentBg | 1.07 | 4.5 |
| dark | legendMuted on legendBg | 1.92 | 4.5 |

## After: lowest ratio per class

| class | light | dark |
| --- | ---: | ---: |
| text over highlight / highlight + suggestion fill (≥ 4.5; dark ≥ 7) | 11.05 (suggestion fill on prescriptive) | 7.05 (suggestion fill on prescriptive) |
| highlight against background (≥ 1.3; dark ≥ 2.0) | 1.38 (attribution) | 2.07 (attribution) |
| bands and outlines (≥ 3) | 3.13 (grounding, probe) | 3.30 (suggestion outline over general) |
| banner, panel and legend text (≥ 4.5) | 6.97 (muted on current entry) | 7.10 (muted on current entry) |

## Palette and every computed ratio


Values: background #ffffff, text #1b1b1b; zones frame #b36200, grounding #1f7fbf, method #00805c, findings #857600, reasoning #003f80, verdict #b0457f, other #5c5c5c; probe alpha 0.8; highlights general_particular #56b4e966, attribution_frame #e69f0066, prescriptive_descriptive #cc79a75c, hedged_asserted #009e734d; hedged underline #00805c; suggestion #c24e00 (fill #d55e0014); other outline #9a5a00; banner #1b1b1b on #fbf7ee (edge #8a6d3b); panel #1b1b1b/#555555 on #ffffff; current entry #fbf7ee (edge #8a6d3b); legends #1b1b1b/#4a4a4a on #ffffff, source swatch #555555.

| class | pair | foreground | background | ratio | min |
| --- | --- | --- | --- | ---: | ---: |
| text_over_highlight | text over highlight general_particular | #1b1b1b | #bbe1f6 | 12.49 | 4.5 |
| text_over_highlight | text over suggestion fill on highlight general_particular | #1b1b1b | #bdd7e3 | 11.46 | 4.5 |
| text_over_highlight | text over highlight attribution_frame | #1b1b1b | #f5d999 | 12.49 | 4.5 |
| text_over_highlight | text over suggestion fill on highlight attribution_frame | #1b1b1b | #f2cf8d | 11.57 | 4.5 |
| text_over_highlight | text over highlight prescriptive_descriptive | #1b1b1b | #edcfdf | 11.93 | 4.5 |
| text_over_highlight | text over suggestion fill on highlight prescriptive_descriptive | #1b1b1b | #ebc6ce | 11.05 | 4.5 |
| text_over_highlight | text over highlight hedged_asserted | #1b1b1b | #b2e2d5 | 12.06 | 4.5 |
| text_over_highlight | text over suggestion fill on highlight hedged_asserted | #1b1b1b | #b5d7c4 | 11.09 | 4.5 |
| text_over_highlight | text over suggestion fill | #1b1b1b | #fcf2eb | 15.64 | 4.5 |
| highlight_vs_background | highlight general_particular against background | #bbe1f6 | #ffffff | 1.38 | 1.3 |
| highlight_vs_background | highlight attribution_frame against background | #f5d999 | #ffffff | 1.38 | 1.3 |
| highlight_vs_background | highlight prescriptive_descriptive against background | #edcfdf | #ffffff | 1.44 | 1.3 |
| highlight_vs_background | highlight hedged_asserted against background | #b2e2d5 | #ffffff | 1.43 | 1.3 |
| bands_outlines | zone frame band (agreed, solid) | #b36200 | #ffffff | 4.50 | 3 |
| bands_outlines | zone frame band (probe, at alpha 0.8) | #c28133 | #ffffff | 3.23 | 3 |
| bands_outlines | zone grounding band (agreed, solid) | #1f7fbf | #ffffff | 4.33 | 3 |
| bands_outlines | zone grounding band (probe, at alpha 0.8) | #4c99cc | #ffffff | 3.13 | 3 |
| bands_outlines | zone method band (agreed, solid) | #00805c | #ffffff | 4.95 | 3 |
| bands_outlines | zone method band (probe, at alpha 0.8) | #33997d | #ffffff | 3.49 | 3 |
| bands_outlines | zone findings band (agreed, solid) | #857600 | #ffffff | 4.58 | 3 |
| bands_outlines | zone findings band (probe, at alpha 0.8) | #9d9133 | #ffffff | 3.20 | 3 |
| bands_outlines | zone reasoning band (agreed, solid) | #003f80 | #ffffff | 10.38 | 3 |
| bands_outlines | zone reasoning band (probe, at alpha 0.8) | #336599 | #ffffff | 6.03 | 3 |
| bands_outlines | zone verdict band (agreed, solid) | #b0457f | #ffffff | 5.25 | 3 |
| bands_outlines | zone verdict band (probe, at alpha 0.8) | #c06a99 | #ffffff | 3.64 | 3 |
| bands_outlines | zone other band (agreed, solid) | #5c5c5c | #ffffff | 6.69 | 3 |
| bands_outlines | zone other band (probe, at alpha 0.8) | #7d7d7d | #ffffff | 4.14 | 3 |
| bands_outlines | suggestion outline, underline and mark | #c24e00 | #ffffff | 4.79 | 3 |
| bands_outlines | suggestion outline over highlight general_particular | #c24e00 | #bbe1f6 | 3.47 | 3 |
| bands_outlines | suggestion outline over highlight attribution_frame | #c24e00 | #f5d999 | 3.47 | 3 |
| bands_outlines | suggestion outline over highlight prescriptive_descriptive | #c24e00 | #edcfdf | 3.32 | 3 |
| bands_outlines | suggestion outline over highlight hedged_asserted | #c24e00 | #b2e2d5 | 3.35 | 3 |
| bands_outlines | hedged underline | #00805c | #ffffff | 4.95 | 3 |
| bands_outlines | other-paragraph outline | #9a5a00 | #ffffff | 5.47 | 3 |
| ui_text | bannerText on bannerBg | #1b1b1b | #fbf7ee | 16.11 | 4.5 |
| ui_text | panelText on panelBg | #1b1b1b | #ffffff | 17.22 | 4.5 |
| ui_text | panelMuted on panelBg | #555555 | #ffffff | 7.46 | 4.5 |
| ui_text | panelText on currentBg | #1b1b1b | #fbf7ee | 16.11 | 4.5 |
| ui_text | panelMuted on currentBg | #555555 | #fbf7ee | 6.97 | 4.5 |
| ui_text | legendText on legendBg | #1b1b1b | #ffffff | 17.22 | 4.5 |
| ui_text | legendMuted on legendBg | #4a4a4a | #ffffff | 8.86 | 4.5 |


Values: background #121418, text #f2f2f2; zones frame #f0a830, grounding #6cc4f5, method #2fc79a, findings #f4e85a, reasoning #5b9dff, verdict #e48cc0, other #b8b8b8; probe alpha 0.8; highlights general_particular #7cc8f554, attribution_frame #f5c04a4d, prescriptive_descriptive #ea94c85c, hedged_asserted #3fd3a654 (A148-r1; were alpha 0x2c); hedged underline #2fc79a; suggestion #ff7a2e (fill #ff7a2e14); other outline #f0a830; banner #ececec on #2a2418 (edge #c9a46a); panel #ececec/#b0b0b0 on #121418; current entry #2a2418 (edge #c9a46a); legends #ececec/#bdbdbd on #121418, source swatch #b8b8b8.

| class | pair | foreground | background | ratio | min |
| --- | --- | --- | --- | ---: | ---: |
| text_over_highlight | text over highlight general_particular | #f2f2f2 | #354f61 | 7.66 | 7 |
| text_over_highlight | text over suggestion fill on highlight general_particular | #f2f2f2 | #45535d | 7.12 | 7 |
| text_over_highlight | text over highlight attribution_frame | #f2f2f2 | #574827 | 7.96 | 7 |
| text_over_highlight | text over suggestion fill on highlight attribution_frame | #f2f2f2 | #644c28 | 7.22 | 7 |
| text_over_highlight | text over highlight prescriptive_descriptive | #f2f2f2 | #604257 | 7.75 | 7 |
| text_over_highlight | text over suggestion fill on highlight prescriptive_descriptive | #f2f2f2 | #6c4754 | 7.05 | 7 |
| text_over_highlight | text over highlight hedged_asserted | #f2f2f2 | #215347 | 7.85 | 7 |
| text_over_highlight | text over suggestion fill on highlight hedged_asserted | #f2f2f2 | #325645 | 7.35 | 7 |
| text_over_highlight | text over suggestion fill | #f2f2f2 | #251c1a | 14.91 | 4.5 |
| highlight_vs_background | highlight general_particular against background | #354f61 | #121418 | 2.15 | 2 |
| highlight_vs_background | highlight attribution_frame against background | #574827 | #121418 | 2.07 | 2 |
| highlight_vs_background | highlight prescriptive_descriptive against background | #604257 | #121418 | 2.12 | 2 |
| highlight_vs_background | highlight hedged_asserted against background | #215347 | #121418 | 2.10 | 2 |
| bands_outlines | zone frame band (agreed, solid) | #f0a830 | #121418 | 9.09 | 3 |
| bands_outlines | zone frame band (probe, at alpha 0.8) | #c48a2b | #121418 | 6.17 | 3 |
| bands_outlines | zone grounding band (agreed, solid) | #6cc4f5 | #121418 | 9.53 | 3 |
| bands_outlines | zone grounding band (probe, at alpha 0.8) | #5aa1c9 | #121418 | 6.46 | 3 |
| bands_outlines | zone method band (agreed, solid) | #2fc79a | #121418 | 8.57 | 3 |
| bands_outlines | zone method band (probe, at alpha 0.8) | #29a380 | #121418 | 5.85 | 3 |
| bands_outlines | zone findings band (agreed, solid) | #f4e85a | #121418 | 14.52 | 3 |
| bands_outlines | zone findings band (probe, at alpha 0.8) | #c7be4d | #121418 | 9.54 | 3 |
| bands_outlines | zone reasoning band (agreed, solid) | #5b9dff | #121418 | 6.77 | 3 |
| bands_outlines | zone reasoning band (probe, at alpha 0.8) | #4c82d1 | #121418 | 4.74 | 3 |
| bands_outlines | zone verdict band (agreed, solid) | #e48cc0 | #121418 | 7.74 | 3 |
| bands_outlines | zone verdict band (probe, at alpha 0.8) | #ba749e | #121418 | 5.34 | 3 |
| bands_outlines | zone other band (agreed, solid) | #b8b8b8 | #121418 | 9.29 | 3 |
| bands_outlines | zone other band (probe, at alpha 0.8) | #979798 | #121418 | 6.33 | 3 |
| bands_outlines | suggestion outline, underline and mark | #ff7a2e | #121418 | 7.09 | 3 |
| bands_outlines | suggestion outline over highlight general_particular | #ff7a2e | #354f61 | 3.30 | 3 |
| bands_outlines | suggestion outline over highlight attribution_frame | #ff7a2e | #574827 | 3.43 | 3 |
| bands_outlines | suggestion outline over highlight prescriptive_descriptive | #ff7a2e | #604257 | 3.34 | 3 |
| bands_outlines | suggestion outline over highlight hedged_asserted | #ff7a2e | #215347 | 3.38 | 3 |
| bands_outlines | hedged underline | #2fc79a | #121418 | 8.57 | 3 |
| bands_outlines | other-paragraph outline | #f0a830 | #121418 | 9.09 | 3 |
| ui_text | bannerText on bannerBg | #ececec | #2a2418 | 13.03 | 4.5 |
| ui_text | panelText on panelBg | #ececec | #121418 | 15.61 | 4.5 |
| ui_text | panelMuted on panelBg | #b0b0b0 | #121418 | 8.50 | 4.5 |
| ui_text | panelText on currentBg | #ececec | #2a2418 | 13.03 | 4.5 |
| ui_text | panelMuted on currentBg | #b0b0b0 | #2a2418 | 7.10 | 4.5 |
| ui_text | legendText on legendBg | #ececec | #121418 | 15.61 | 4.5 |
| ui_text | legendMuted on legendBg | #bdbdbd | #121418 | 9.81 | 4.5 |

## What the light theme tints

The highlight tints the whole sentence span, as before, with stronger fills (alpha 0x4d to 0x66 instead of
0x33). No paragraph tint beside the band: on the captures the stronger sentence fills plus the band already
mark the paragraph, and a second tint under them would blur which sentence carries which dimension.

## Captures (/work/embed-write/output/demo-r313-de17/)

`smoke:served --scheme light|dark`, each PASS at 1280x900 and 1366x768 (8 PASS, 0 FAIL in served-check.log; rerun at A148-r1, 8 PASS);
`--block 67` (1 band, 3 highlight spans of 3 different dimensions); plain Chromium CLI with `?noscroll=1&theme=…`.

| file | bytes |
| --- | ---: |
| block-67-dark-1280x900.png | 332479 |
| block-67-dark-1366x768.png | 289189 |
| block-67-light-1280x900.png | 322945 |
| block-67-light-1366x768.png | 281203 |
| first-screen-dark-1280x900.png | 332049 |
| first-screen-dark-1366x768.png | 282295 |
| first-screen-light-1280x900.png | 290319 |
| first-screen-light-1366x768.png | 250589 |
| plain-noscroll-dark-1366x768.png | 178941 |
| plain-noscroll-light-1366x768.png | 153689 |

Seen (by the executing agent, not the expert):

- **Light**: white page, near-black text; highlight fills read clearly as pale sky, sand, pink and green
  sentence bands; zone bands are darker solid or striped bars in the margin, all visible; the suggestion's
  dark vermilion outline and dotted underline stand out over a highlighted sentence, the ◆ is clear;
  banner and current entry are cream with dark text. Weak: the general (sky) and prescriptive (pink) fills
  are close in lightness, told apart by hue only.
- **Dark** (A148-r1 captures; the first head's dark fills were faint, 1.36 to 1.45:1): near-black page,
  light text; the highlight fills are now plain at a glance as muted blue, sand, plum-pink and teal sentence
  bands (2.07 to 2.15:1 against the page), the hues told apart easily (on block 67 the pink and blue spans
  sit side by side); the text on them reads easily (7.05:1 or more); the suggestion's orange outline, dotted
  underline and ◆ stand out over a sand highlight; zone bands, legends, banner and panel as before. Weak:
  the window is narrow (fill ≥ 2.0 and text ≥ 7 over fill + suggestion), so each hue sits near both limits
  with a per-hue alpha (0x4d to 0x5c); the legend swatches follow the same values.
- Light captures are byte-identical to the first head's (no light value changed).

## Counts (unchanged)

Measured two ways. (a) The page's `resolveCharacterisation` on the de17 document and sidecar in jsdom:
1,455 bands, 3,473 sentence spans placed, of which 1,745 ranges are highlighted (at least one dimension over
its threshold), dropped 0 and 0 (DE-16: the same; A148-r1 changes colours only, the drawn set is unchanged).
(b) The rendered DOM of both served pages (de16 and de17, `?noscroll=1`, headless Chromium): 1,455
`.zone-band`, 1,749 `.ep-hl` elements carrying 2,251 dimension classes, on each.

## Repair A148-r1 (page and server)

The static page was rebuilt under the same name `demo-placement-r313-de17` and copied over
/work/embed-write/output/review-server/pages/demo-placement-r313-de17.html (the served copy; the served
bytes were checked equal to the build). pages.json was not changed (the entry from the first head stands),
so no new backup was made. The review server was not stopped or restarted.
