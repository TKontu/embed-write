# ZP-09: does the zone model find a removed paragraph (R313, A164)

Row ZP-09 in `docs/todo-09-corpus.md` (D-034, D-056); module `experiments/zone_gap.py`, reusing
`experiments.zone_flag`'s, `zone_flag_kinds`' and `zone_flag_null`'s functions unchanged. Counts and figures only; no
corpus text. LLM-built labels agreed by two readers; no expert judgment. Machine-computed figures; no provider call.

- Private output: `output/moves/zp09-r313/` (`power.json` sha256 **739fcde4cc683c97b75971ae3367f1c92966d98d04391b28ffbd74427dd9a468**,
  `results.json` sha256 **68008dd3aaf3bc3041ab049164def64610212f2fca349d4db9b59482f72584a6**; `results.json` records
  `power.json`'s sha256).
- Run: `power` once (522 s: per kind the observed AUC, 2,000 null sets, 200 power sets × 399 own shuffles), then `read`
  once, at module head e46538d on base 23a35a6. `zone_flag_null._real_data` held (ZP-05's hash checks, ZP-07's
  counts; 330 sections, all kept). Text order by section index (D-057). `read` recomputed every observed AUC equal to
  `power.json`'s to 1e-9; ZP-08's `results.json` (sha256
  b2c7902298da56b3b243c40ae63651202a7a3b2628570c2a5feaee698da22a39) checked.
- Seeds: null 41,000,003 + 100,000·c + s (s < 2,000), power 42,000,003 + 100,000·c + s (s < 200), shuffle
  43,000,003 + 100,000·c + 400·s + t (t < 399); none meets a seed of ZP-05 to ZP-08 (tested).

## Readings (p ≤ 0.05/6 = 0.00833 decides; power bar 0.8)

| Kind (index) | Observed AUC | p | Power | Reading |
| --- | --- | --- | --- | --- |
| engineering (0) | 0.5426 | 0.03748 (75/2,001) | 0.720 | cannot tell at this size in engineering |
| social-science (1) | 0.5116 | 0.31184 (624/2,001) | 0.525 | cannot tell at this size in social-science |
| biology (2) | 0.6421 | 0.05447 (109/2,001) | 0.105 | cannot tell at this size in biology |
| computing (3) | 0.4972 | 0.42679 (854/2,001) | 0.390 | cannot tell at this size in computing |
| physics (4) | 0.5435 | 0.20290 (406/2,001) | 0.040 | cannot tell at this size in physics |
| top10 (5) | 0.5515 | 0.05147 (103/2,001) | 0.240 | cannot tell at this size in top10 |

No null mean lies outside 0.48 to 0.52 (0.4919 to 0.4973) and no power lies within 0.06 of 0.8 (the nearest is
engineering, 0.720), so neither limit is stated with a reading. No power figure is a detection probability.

## Summary

**finds a removed paragraph in 0 of 6 kinds (none); cannot tell: (engineering, social-science, biology, computing, physics, top10)**

## Beside, deciding nothing

| Kind | Null mean | Null sd | q0.95 | q0.99 | q(1−0.05/6) | p ≤ 0.05 | ZP-08 reading | ZP-08 p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.4966 | 0.0257 | 0.5384 | 0.5552 | 0.5570 | yes | above independent zones | 0.00100 |
| social-science | 0.4966 | 0.0306 | 0.5475 | 0.5661 | 0.5689 | no | above independent zones | 0.00050 |
| biology | 0.4959 | 0.0908 | 0.6452 | 0.7048 | 0.7138 | no | cannot tell at this size | 0.02349 |
| computing | 0.4919 | 0.0318 | 0.5425 | 0.5679 | 0.5694 | no | above independent zones | 0.00050 |
| physics | 0.4973 | 0.0544 | 0.5873 | 0.6280 | 0.6296 | no | cannot tell at this size | 0.01699 |
| top10 | 0.4965 | 0.0325 | 0.5517 | 0.5740 | 0.5764 | no | cannot tell at this size | 0.02449 |

| Kind | Sections (3+) | Documents | Natives | Plants | Same-zone plants | AUC without them | q (natives, 0.95) | Plants > q | Natives > q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 60 | 8 | 201 | 141 | 56 | 0.6869 | 0.7452 | 0.1064 | 0.0448 |
| social-science | 47 | 10 | 189 | 142 | 30 | 0.5785 | 1.2329 | 0.0563 | 0.0529 |
| biology | 9 | 4 | 30 | 21 | 4 | 0.5892 | 2.5599 | 0.0952 | 0.0667 |
| computing | 30 | 12 | 161 | 131 | 32 | 0.5528 | 1.2655 | 0.0229 | 0.0497 |
| physics | 20 | 7 | 82 | 62 | 5 | 0.5420 | 0.8310 | 0.1290 | 0.0610 |
| top10 | 27 | 6 | 134 | 107 | 22 | 0.5866 | 1.5105 | 0.0280 | 0.0224 |

ZP-08's readings are quoted in short; the full text is in `results.json`.

## Limits

- Machine-removed paragraphs, not real omissions, and a real section may itself lack a paragraph among its natives.
- Only inner paragraphs are removed, so a missing opening or closing paragraph is not tested.
- The score sees only the two zones around the place and one unseen paragraph.
- The null keeps every section's own zones and size and removes only their order within the section, so "finds"
  would mean the model uses the order of zones within sections, in any form, not the order ZP-04 described. In a null
  set the fold models are fitted on shuffled sections.
- The null's mean is reported beside (all six within 0.48 to 0.52).
- Six tests at 0.05/6. p cannot be under 1/2,001.
- Power is overstated (the model is fitted on the same sections; ZP-08's audit found a device of this kind reading
  0.09 to 0.33 on data with no dependence), is of a 399-shuffle test and is estimated from 200 sets; none is within
  0.06 of 0.8; no power figure is a detection probability.
- A significant AUC may still be too low for a usable flag (the AUC and the two shares are beside).
- A section's plants and natives share neighbours and are not independent, which the shuffle test allows for.
- The bars were set with ZP-05's to ZP-08's figures in view.
- LLM-built labels agreed by two readers; no expert judgment; one corpus. A D-023 strong-model audit recomputes the
  readings before they are reported.
