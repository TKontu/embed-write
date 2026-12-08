# ZP-08: the zone flag against independent zones (R313, A162)

Row ZP-08 in `docs/todo-09-corpus.md` (D-034, D-056); module `experiments/zone_flag_null.py`, reusing
`experiments.zone_flag`'s and `zone_flag_kinds`' functions unchanged. Counts and figures only; no corpus text.
LLM-built labels agreed by two readers; no expert judgment. Machine-computed figures; one draw; no provider call.

- Private output: `output/moves/zp08-r313/` (`power.json` sha256 **aa9cad8a8cc05cb7d96a418714e65d956c2abdcbc296c46ce5414429bdb7c88d**,
  `results.json` sha256 **b2c7902298da56b3b243c40ae63651202a7a3b2628570c2a5feaee698da22a39**; `results.json` records
  `power.json`'s sha256).
- Run: `power` once (54.9 s: 6 kinds × 2,000 null sets + 200 power sets), then `read` once, at module head fed616b on
  base b0fa344. ZP-05's rebuild held (1,622 agreed labels, 330 sections, engineering 395, social-science 262), then
  ZP-07's four counts (biology 53, computing 239, physics 112, top10 189); all sections kept. Text order by section
  index (D-057). ZP-05's corrected `results.json` (sha256 720ee498…0a26bc89) and ZP-07's `results.json`
  (sha256 01df6ece…a5c588ed2) checked; every recomputed observed AUC equalled the stored point to 1e-9.
- Seeds: null 31,000,003 + 100,000·c + s (s < 2,000), power 32,000,003 + 100,000·c + s (s < 200); none meets a seed
  of ZP-05, ZP-06 or ZP-07 (all under 20,500,000; tested).

## Readings (p ≤ 0.05/6 = 0.00833 decides; power bar 0.8)

| Kind (index) | Observed AUC | p | Power | Reading |
| --- | --- | --- | --- | --- |
| engineering (0) | 0.5700 | 0.00100 (2/2,001) | 0.995 | the flag's AUC in engineering is above independent zones |
| social-science (1) | 0.6762 | 0.00050 (1/2,001) | 1.000 | the flag's AUC in social-science is above independent zones |
| biology (2) | 0.6765 | 0.02349 (47/2,001) | 0.310 | cannot tell at this size in biology |
| computing (3) | 0.6242 | 0.00050 (1/2,001) | 1.000 | the flag's AUC in computing is above independent zones |
| physics (4) | 0.6105 | 0.01699 (34/2,001) | 0.500 | cannot tell at this size in physics |
| top10 (5) | 0.5766 | 0.02449 (49/2,001) | 0.525 | cannot tell at this size in top10 |

No null mean lies outside 0.48 to 0.52 and no power lies within 0.06 of 0.8, so neither limit is stated with a
reading. Social-science and computing are at the smallest p the null allows (1/2,001).

## Summary

**above independent zones in 3 of 6 kinds (engineering, social-science, computing); cannot tell: (biology, physics, top10)**

## Beside, deciding nothing

| Kind | Null mean | Null sd | q0.95 | q0.99 | q(1−0.05/6) | p ≤ 0.05 | Stored reading (source) | Stored indep. rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.4983 | 0.0190 | 0.5311 | 0.5458 | 0.5466 | yes | finds weakly; interval includes 0.60 (ZP-05) | 0.050 |
| social-science | 0.4979 | 0.0334 | 0.5537 | 0.5798 | 0.5812 | yes | finds (ZP-05) | 0.040 |
| biology | 0.4996 | 0.0896 | 0.6453 | 0.7048 | 0.7103 | yes | finds, with caveat (ZP-07) | 0.115 |
| computing | 0.4970 | 0.0283 | 0.5438 | 0.5652 | 0.5659 | yes | finds weakly; interval includes 0.60 (ZP-07) | 0.025 |
| physics | 0.4968 | 0.0489 | 0.5790 | 0.6263 | 0.6276 | yes | finds weakly; interval includes 0.60, with caveat (ZP-07) | 0.090 |
| top10 | 0.4989 | 0.0387 | 0.5658 | 0.5908 | 0.5945 | yes | cannot tell, with caveat (ZP-07) | 0.055 |

Counts (`kind_figures`): documents 9, 11, 6, 12, 8, 8; paragraphs 395, 262, 53, 239, 112, 189; natives = plants
261, 236, 39, 191, 102, 161 (engineering to top10). Full counts in `results.json`.

## Limits

- The null keeps each kind's section sizes and zone frequencies and removes all dependence between neighbours, so
  "above" means the model uses some sequential dependence, not the order ZP-04 described.
- The null is independent zones at the kind's pooled frequencies, not zones shuffled within each real section, so a
  kind whose sections differ in composition may read "above" for that reason and not for order; the false-positive
  rate holds by construction for this null only.
- The null's mean is reported beside (all six within 0.48 to 0.52).
- Machine-moved paragraphs, not real misplacements. Six tests at 0.05/6. p cannot be under 1/2,001.
- Power is overstated (the model is fitted on the same sections) and estimated from 200 sets; none within 0.06 of 0.8.
- The bars were set with the observed AUCs in view.
- LLM-built labels agreed by two readers; no expert judgment; one draw. A D-023 strong-model audit recomputes the
  readings before they are reported.

## Audit note (D-023, planner, part 135)

A strong-model audit wrote its own implementation from the rows' text and reproduced all 156 figures (26 per kind,
with the 2,000 null AUCs, 200 power AUCs and 200 power p of each kind element by element) with difference 0.0, and
the readings and summary word for word: pass, 0 material, 7 minor. To be said with the readings:

- "Cannot tell" is not "no dependence": all three kinds have p under 0.05 uncorrected. ZP-07's "finds" for biology
  and "finds weakly" for physics are not confirmed by this test and stay indicative.
- The power figures are strongly overstated and depend on the generating model: with data drawn from independent
  zones the same device still shows 0.09 to 0.33. They only choose between "cannot tell" and "not above"; they are
  not detection probabilities, and no reading here leans on them.
- Beside, the audit's own, not under frozen criteria: the observed AUC rests on one plant draw; over 200 redraws the
  reading is "above" in 0.92 (engineering), 1.0 (social-science), 0.54 (biology), 0.995 (computing), 0.075 (physics)
  and 0.06 (top10) of them. With zones shuffled within each real section, or within each document, in place of
  independent zones, the same six readings result, so the three "above" readings are not owed to sections differing
  in composition. A 20,000-draw null puts no reading within Monte Carlo reach of the bar.
- Corrected above: ZP-07's sha256 was abbreviated with a wrong ending.
