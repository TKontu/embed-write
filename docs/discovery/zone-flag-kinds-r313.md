# ZP-07: the zone flag on the four other kinds (R313, A160)

Row ZP-07 in `docs/todo-09-corpus.md` (D-034, D-056); module `experiments/zone_flag_kinds.py`, reusing
`experiments.zone_flag`'s functions unchanged. Counts and figures only; no corpus text. LLM-built labels agreed by two
readers; no expert judgment. Machine-computed figures; one draw; no provider call.

- Private output: `output/moves/zp07-r313/` (`power.json` sha256 9dbf4223f5d8c0ba4c007cb89cdddfb78ed62315df050283e3dfab27faf4d547,
  `results.json` sha256 **01df6ece1737b075ad3f073382f5570bd6677ee92531c64701d3a01a5c588ed2**).
- Run: `power` once (6.7 s: 4 kinds × 400 sets × 300 resamples), then `read` once, at module head ce006f6 on base
  1fa8648. ZP-05's rebuild held first (1,622 agreed labels, 330 sections, engineering 395, social-science 262), then
  ZP-03's four paragraph counts (biology 53, computing 239, physics 112, top10 189). Text order by section index (D-057).
- ZP-05's corrected `results.json` was checked against sha256 720ee498…0a26bc89 before being quoted.

## Readings (98.75 % interval decides; 97.5 % and 95 % beside)

| Kind (index) | AUC | 98.75 % | 97.5 % | 95 % | Power | Indep. rate | Reading |
| --- | --- | --- | --- | --- | --- | --- | --- |
| biology (2) | 0.677 | 0.619–1.000 | 0.619–0.866 | 0.620–0.824 | 0.645 | **0.115** | the flag finds moved paragraphs in biology (caveat: the independent-zones false-positive rate of the procedure is over 0.05) |
| computing (3) | 0.624 | 0.562–0.694 | 0.570–0.684 | 0.578–0.675 | 1.000 | 0.025 | the flag finds moved paragraphs weakly in computing; the interval includes 0.60 |
| physics (4) | 0.611 | 0.540–0.751 | 0.547–0.737 | 0.557–0.715 | 0.725 | **0.090** | the flag finds moved paragraphs weakly in physics; the interval includes 0.60 (caveat: the independent-zones false-positive rate of the procedure is over 0.05) |
| top10 (5) | 0.577 | 0.482–0.632 | 0.501–0.622 | 0.513–0.614 | 0.780 | **0.055** | cannot tell at this size in top10 (caveat: the independent-zones false-positive rate of the procedure is over 0.05) |

Three kinds carry the caveat: their independent-zones rate is over 0.05, so the procedure there calls zones with no
order "over 0.5" more often than the bar allows. Power decides at 97.5 %, not 98.75 %, and is fitted on the same
sections: overstated, indicative only. No resample was left out.

## Summary

**the flag carries to kinds with no shown order (caveat: biology) (caveat: physics) (caveat: top10)**

Three kinds (biology, computing, physics) read "finds" or "finds weakly"; two of the three carry the caveat, and
only computing reads so without one.

## Beside, deciding nothing

| Kind | Docs | With natives | Sections ≥2 | ≥3 | Paragraphs | Natives | Plants | Invisible | Fold sizes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| biology | 6 | 4 | 16 | 9 | 53 | 39 | 39 | 3 | 2, 1, 1, 1, 1 |
| computing | 12 | 12 | 54 | 30 | 239 | 191 | 191 | 38 | 3, 3, 2, 2, 2 |
| physics | 8 | 7 | 25 | 20 | 112 | 102 | 102 | 18 | 2, 2, 2, 1, 1 |
| top10 | 8 | 6 | 41 | 27 | 189 | 161 | 161 | 41 | 2, 2, 2, 1, 1 |

| Kind | Visible-only AUC | Invisible share | Rank-only | Persistence-only | Permuted | Flagged plants at 5 / 10 / 20 % (natives realised) |
| --- | --- | --- | --- | --- | --- | --- |
| biology | 0.667 | 0.077 | 0.683 | 0.486 | 0.509 | 0.179 / 0.256 / 0.256 (0.026 / 0.103 / 0.128) |
| computing | 0.671 | 0.199 | 0.632 | 0.524 | 0.504 | 0.115 / 0.209 / 0.372 (0.052 / 0.099 / 0.194) |
| physics | 0.630 | 0.176 | 0.584 | 0.509 | 0.573 | 0.108 / 0.206 / 0.275 (0.059 / 0.108 / 0.206) |
| top10 | 0.585 | 0.255 | 0.593 | 0.526 | 0.468 | 0.124 / 0.143 / 0.273 (0.050 / 0.093 / 0.193) |

Biology's resamples draw from 4 documents with natives, so its 98.75 % upper end is the extreme resample (1.000).

ZP-03's power of part O (quoted from `docs/discovery/zone-role-r313.md`): biology 0.21, computing 0.75, physics 0.15,
top10 0.18. ZP-05 (agreed labels, corrected run), quoted: engineering 0.570 (97.5 % 0.530–0.603; 95 % 0.537–0.600);
social-science 0.676 (97.5 % 0.607–0.744; 95 % 0.614–0.735).

## Limits

- A first-order model also scores a broken run of one zone, so the main figure is order and persistence together;
  the persistence-only figure beside it is to be read with it.
- A ceiling: the zones are the agreed labels of two LLM readers, which no single reader of new text will match.
- These four kinds showed no order in ZP-03, at low power, so a reading here is not evidence of order or its absence.
- Machine-moved paragraphs are not real misplacements; a move stays inside its section.
- Only agreed paragraphs, so sequences are broken.
- A moved paragraph also changes its old neighbours' steps, which the natives do not show.
- Few documents per kind (6 to 12), so percentile intervals are narrower than nominal and a kind may read "cannot tell".
  Documents with scored paragraphs are fewer still: biology 4, computing 12, physics 7, top10 6 (audit note, part 133).
- Power decided at 97.5 % and fitted on the same sections, overstated.
- The bars were set with ZP-05's and ZP-06's figures in view.
- LLM-built labels agreed by two readers, no expert judgment, one draw.

Points fixed by the module beyond the row (deciding nothing): "fewer than 5 documents" counts documents with a
section of 2 or more (biology has 6 such, 4 with natives); the row's seed scheme makes the power seeds of physics
and top10 equal the independent-zones seeds of biology and computing, and the power seeds of biology and computing equal
ZP-05's independent-zones seeds of its cells 0 and 1 (different procedures and data; same-type seeds never meet).

A strong-model audit recomputes the readings before they are reported (D-023).

## Audit note (D-023, part 133; added after the merge, no figure of the run changed)

The strong-model audit recomputed all 128 figures from the row's text with difference 0.0 and the readings and
summary word for word. Its minors, stated here so the summary is not quoted bare:

- Only computing reads "finds weakly" without the caveat. Biology's "finds" rests on 4 documents and 39 scored
  paragraphs; every possible resample of those documents has an AUC over 0.60, so its interval cannot go under the
  bar and is not a measure of uncertainty. It is indicative only.
- Physics' AUC with zones permuted is 0.573 beside 0.611, where about 0.5 is expected.
- Three bars sit inside the noise of 200 sets: top10's power 0.78 against 0.8, top10's rate 0.055 (11 of 200) and
  computing's rate 0.025 (0.04 to 0.07 with other seeds, not the row's). The summary depends on none of them.
- The row's statement that no power seed meets an earlier independent-zones seed is false (the planner's text); the
  lane implemented the formula as frozen. The streams feed different procedures on different kinds; no bias.
- Physics' 95 % lower end was printed 0.558; `results.json` has 0.5575, corrected above to 0.557.
