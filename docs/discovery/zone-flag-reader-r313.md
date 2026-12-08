# ZP-06: the zone flag on one reader's zones (R313, A158)

Row ZP-06 in `docs/todo-09-corpus.md` (D-034, D-056); module `experiments/zone_flag_reader.py`, reusing
`experiments.zone_flag`'s functions unchanged. Counts and figures only; no corpus text. LLM-built labels, one reader
each; no expert judgment. Machine-computed figures; one draw; no provider call.

- Private output: `output/moves/zp06-r313/` (`power.json` sha256 be8aaed103e86b56d9daddab70c68ba0fe74c4defbab63a9f8e23805270ce346,
  `results.json` sha256 **e8899c1b7263f4183dd0e91fa3ebc310f9c8712bc67e4b7888e93396bfb4a30e**).
- Run: `power` once (wall time 19.7 s: 4 cells × 400 sets × 300 resamples), then `read` once, at module head
  84bb002 on base 4cb447a. ZP-05's rebuild held first (1,622 agreed labels, 330 sections, engineering 395,
  social-science 262). Reader labels: MiniMax-M3 2,462, deepseek-v4-flash 2,468 (all kinds, before the kind filter).
- ZP-05's corrected `results.json` was checked against sha256 720ee498…0a26bc89 before being quoted.

## Readings (97.5 % interval decides; 95 % beside)

| Cell | Reader, kind | AUC | 97.5 % | 95 % | Power | Indep. rate | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MiniMax-M3, engineering | 0.610 | 0.581–0.635 | 0.585–0.632 | 1.00 | 0.050 | the flag finds moved paragraphs weakly in engineering with MiniMax-M3's zones; the interval includes 0.60 |
| 1 | MiniMax-M3, social-science | 0.707 | 0.677–0.746 | 0.681–0.741 | 1.00 | 0.040 | the flag finds moved paragraphs in social-science with MiniMax-M3's zones |
| 10 | deepseek-v4-flash, engineering | 0.619 | 0.591–0.660 | 0.594–0.654 | 1.00 | 0.045 | the flag finds moved paragraphs weakly in engineering with deepseek-v4-flash's zones; the interval includes 0.60 |
| 11 | deepseek-v4-flash, social-science | 0.682 | 0.641–0.757 | 0.645–0.744 | 1.00 | 0.050 | the flag finds moved paragraphs in social-science with deepseek-v4-flash's zones |

No independent-zones rate is over 0.05, so no cell carries the caveat. Power is indicative only and overstated.
No resample was left out.

## Summaries

- engineering: **holds with one reader's zones in engineering**
- social-science: **holds with one reader's zones in social-science**

## Beside, deciding nothing

| Cell | Docs | Sections ≥2 | ≥3 | Paragraphs | Natives | Plants | Invisible | Agreed share of natives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 9 | 192 | 98 | 641 | 453 | 453 | 148 | 0.698 |
| 1 | 12 | 84 | 73 | 422 | 400 | 400 | 67 | 0.675 |
| 10 | 9 | 194 | 100 | 647 | 459 | 459 | 145 | 0.693 |
| 11 | 12 | 82 | 72 | 422 | 402 | 402 | 79 | 0.672 |

| Cell | Visible-only AUC | Invisible share | Rank-only | Persistence-only | Permuted | Flagged plants at 5 / 10 / 20 % (natives realised) |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.735 | 0.327 | 0.628 | 0.558 | 0.498 | 0.148 / 0.232 / 0.371 (0.051 / 0.102 / 0.201) |
| 1 | 0.762 | 0.168 | 0.676 | 0.577 | 0.520 | 0.280 / 0.388 / 0.508 (0.050 / 0.095 / 0.200) |
| 10 | 0.725 | 0.316 | 0.623 | 0.528 | 0.510 | 0.163 / 0.237 / 0.410 (0.050 / 0.100 / 0.200) |
| 11 | 0.737 | 0.197 | 0.654 | 0.539 | 0.500 | 0.189 / 0.264 / 0.423 (0.052 / 0.100 / 0.199) |

ZP-05 (agreed labels, corrected run), quoted: engineering 0.570 (97.5 % 0.530–0.603; 95 % 0.537–0.600);
social-science 0.676 (97.5 % 0.607–0.744; 95 % 0.614–0.735). Cell minus ZP-05, a point only, on different
paragraphs (no interval, no reading): cell 0 +0.040, cell 1 +0.031, cell 10 +0.049, cell 11 +0.006.

## Limits

- A first-order model also scores a broken run of one zone, so the main figure is order and persistence together;
  the persistence-only figure beside it is to be read with it.
- One reader's zones have no check here, so a native may carry a wrong zone, and the figure says whether moves stand
  out from that reader's own order, not whether its zones are right.
- The two kinds were chosen for having shown order on these same documents, so the figure is optimistic even held
  out by document.
- Machine-moved paragraphs are not real misplacements; a move stays inside its section.
- Only drawn paragraphs the reader zoned, so sequences are broken.
- A moved paragraph also changes its old neighbours' steps, which the natives do not show.
- Few documents (9 and 12), percentile intervals narrower than nominal.
- The two readers are the trial readers on the documents their agreement was measured on, and each reader's model is
  fitted on its own zones.
- The two readers' cells share documents and are not independent.
- The per-cell readings and the summary "holds with one of the two readers" get two chances per kind at 97.5 %,
  with no correction for the two readers (the planner's bar).
- The bars were set with ZP-05's figures in view (engineering 0.57, social-science 0.68 on agreed labels, the
  corrected run).
- LLM-built labels, one reader each; no expert judgment; one draw.

A strong-model audit recomputes the readings before they are reported (D-023).
