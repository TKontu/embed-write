# ZP-04: zone order characterised, no new calls (R313/A152)

Row ZP-04 of `docs/todo-09-corpus.md` (D-055). No provider call, no reader, no new label, nothing opened. Zones are
LLM-built (ZP-03's agreed labels); every figure is machine-computed; no expert judgment. Counts and figures only.

- Harness commit `6e59744` (`experiments/zone_order.py`, tests green), run unchanged; base `aeca4f3`.
- Commands, once each, in order: `power` (2.4 s), `read`, 2026-12-08.
- Private output `output/moves/zp04-r313/`: `results.json` sha256
  `cc2d7ff7095558c91c7e80cdea9acffb950d24ba7c850331520e49384c262f6f`; `power.json`.
- Rebuilt by `zone_role.build_sections` from the inputs record `zone_context` hash-checks: 1,622 agreed labels, 330
  sections, engineering 395 and social-science 262 paragraphs; the rebuilt sequence file equals ZP-03's
  `part_o_sequences.json` (`f00d794d…59be68`); ZP-03's `count.json` (`bd07f751…19e5a1`) hash-checked.
- Same documents as ZP-03 and chosen for having shown order there: every interval is optimistic (winner's curse).

## Counts

| kind | documents | sections | paragraphs | `other` removed | merged ranked steps |
| --- | --- | --- | --- | --- | --- |
| engineering | 9 | 127 | 395 | 0 | 132 |
| social-science | 11 | 60 | 262 | 1 | 122 |
| biology | 6 | 16 | 53 | 0 | 31 |
| computing | 12 | 54 | 239 | 2 | 116 |
| physics | 8 | 25 | 112 | 0 | 67 |
| top10 | 8 | 41 | 189 | 1 | 88 |

Tau sections (used / fewer than 3 ranked items / no rank-untied pair), unmerged; merged: engineering 43/67/17;
28/99/0. social-science 43/13/4; 33/27/0. biology 9/7/0; 8/8/0. computing 27/24/3; 23/31/0. physics 19/5/1; 15/10/0.
top10 26/14/1; 19/22/0. No section fell under 3 ranked items by the removal of `other` alone.

## Power (`power`, before `read` existed)

200 sets per kind from the kind's merged first-order model, 500 resamples each, 97.5 %: **engineering 0.985,
social-science 0.995**. Indicative only (fitted on the same sections, so overstated).

## Readings (97.5 % deciding, 95 % beside; 2,000 document resamples per kind)

| kind | forward share | tau-b unmerged | tau-b merged | gain unmerged (log2) | gain merged (log2) | reading |
| --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.7121 [0.6349, 0.7865] (0.6420, 0.7765) | 0.2879 [0.1605, 0.5235] (0.1704, 0.5033) | 0.3323 [0.1746, 0.5560] (0.1968, 0.5405) | 0.3239 [0.0926, 0.6974] (0.1036, 0.6416) | 0.3167 [0.2302, 0.3804] (0.2417, 0.3727) | **order runs forward within engineering** |
| social-science | 0.7459 [0.6634, 0.8305] (0.6744, 0.8209) | 0.4628 [0.3208, 0.6603] (0.3410, 0.6303) | 0.5843 [0.4797, 0.6988] (0.4975, 0.6760) | 0.2504 [0.0574, 0.4531] (0.0717, 0.4246) | 0.3957 [0.1858, 0.5433] (0.2162, 0.5298) | **order runs forward within social-science** |

The forward share is the same merged and unmerged (checked on every kind). Gains decide nothing.

**Beside, no reading** (95 %):

| kind | forward share | tau-b unmerged | tau-b merged | gain unmerged | gain merged |
| --- | --- | --- | --- | --- | --- |
| biology | 0.7419 (0.5789, 0.9048) | 0.6262 (0.2845, 0.8021) | 0.6049 (0.1304, 0.8100) | 0.0787 (−0.2483, 0.5407) | 0.4017 (0.1460, 0.6212) |
| computing | 0.7414 (0.6710, 0.8252) | 0.3457 (0.2843, 0.4992) | 0.3820 (0.3113, 0.5312) | 0.1127 (−0.0232, 0.2482) | 0.3507 (0.1965, 0.4776) |
| physics | 0.6716 (0.5932, 0.7200) | 0.3657 (0.2170, 0.5520) | 0.2651 (0.1136, 0.4583) | 0.0095 (−0.1009, 0.1694) | 0.2812 (0.1504, 0.4813) |
| top10 | 0.6477 (0.5600, 0.7188) | 0.1656 (−0.0326, 0.3809) | 0.1446 (−0.1301, 0.4091) | −0.0250 (−0.1260, 0.0964) | 0.1799 (0.0395, 0.2525) |

The 7×7 transition counts and row shares, unmerged and merged, per kind, are in `results.json` (`kinds.*.transitions`).

## Pattern (merged, counts only)

**engineering**, 28 paths of 3 or more items: findings → grounding → findings 3; grounding → reasoning → verdict 2;
grounding → findings → grounding 2; frame → reasoning → grounding → reasoning 1; grounding → findings → verdict 1.
Steps with row share ≥ 0.3: frame → grounding 4/11, frame → reasoning 5/11, grounding → findings 28/43, method →
findings 6/7, findings → reasoning 26/44, reasoning → findings 9/23, reasoning → verdict 7/23, verdict → grounding
2/4, verdict → findings 2/4.

**social-science**, 33 paths: frame → grounding → reasoning 3; frame → findings → reasoning → verdict 2; frame →
reasoning → frame 1; reasoning → grounding → verdict 1; frame → reasoning → findings → reasoning → verdict 1. Steps
with row share ≥ 0.3: frame → reasoning 12/33, grounding → findings 7/20, grounding → reasoning 8/20, method →
findings 7/12, findings → reasoning 20/29, reasoning → findings 9/27, verdict → reasoning 1/2, verdict → other 1/2.

## Out-of-order flag, a draft

Held-out merged model (`other` kept), per tested step; flagged (of them rank-backward; to or from `other`):

| kind | tested | p < 0.05 | p < 0.10 | p < 0.20 |
| --- | --- | --- | --- | --- |
| engineering | 132 | 3 (3; 0) | 13 (7; 0) | 30 (9; 0) |
| social-science | 123 | 6 (1; 0) | 20 (12; 0) | 36 (22; 1) |

Draft wording, record only, not built into the editor: "This paragraph reads as <zone> after <zone>; that order is
uncommon in <kind> papers here (machine-read zones; no person has judged them; a draft, its false-flag rate
unknown)." With add-0.5 smoothing p is a rate under the model, not a judged rarity; its false-flag rate is not
known; it asserts nothing for kinds with no reading.

## Limits

ZP-03's hold (LLM-built agreed labels, broken sequences, few documents, percentile intervals narrower than nominal,
one draw), plus the selection above (winner's curse); power fitted on the same sections; no expert judgment. A
strong-model audit recomputes the readings before they are reported (D-023).

## Points the row leaves silent, fixed before any figure

One `default_rng(20261208)` created afresh per kind for its 2,000 × n index matrix (documents in id order); one
`default_rng(20261209)` per kind for power's zones and resamples in turn; `essays` gets no figures; pattern from whole
sections. The test "planted persistence with independent run order" is built with a run order whose forward share is
exactly 0.5 and long runs placed so unmerged tau is over 0: under a truly random run order the expected unmerged tau
is 0 by symmetry, so that reading needs run lengths tied to rank.
