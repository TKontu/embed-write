# ZP-10: the out-of-order flag against within-section shuffles (R313/A165)

Row ZP-10 in `docs/todo-09-corpus.md` (frozen, D-034, D-056). Module `experiments/zone_flag_shuffle.py`
(unwired by design); `power` then `read`, each run once into the private `output/moves/zp10-r313/`; no
provider call. Counts and figures only; no corpus text.

LLM-built labels agreed by two readers; no expert judgment. One corpus. Not yet audited (D-023): the
coordinator's strong-model audit recomputes the readings before they are reported.

## Inputs and files

- ZP-08 `results.json` sha256 b2c7902298da56b3b243c40ae63651202a7a3b2628570c2a5feaee698da22a39 (checked by both commands).
- ZP-09 `results.json` sha256 68008dd3aaf3bc3041ab049164def64610212f2fca349d4db9b59482f72584a6 (pinned by the lane,
  stored in `power.json`, checked again by `read`).
- `power.json` sha256 2ca695459662b9f648cebefc443e2dffae1e1f86685f04cfee74695b646bc360 (1,153.7 s).
- `results.json` sha256 2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d.
- Every observed AUC equalled ZP-08's stored `observed_auc` to 1e-9 (in `power` and in `read`) and `power.json`'s.
- Seeds 51,000,003 to 53,580,001; none meets an earlier row's (tested).

## Readings (deciding level p ≤ 0.05/6; p from 2,000 within-section shuffles)

| Kind | Observed AUC | p | Power | Reading |
| --- | --- | --- | --- | --- |
| engineering | 0.5700 | 1/2,001 (0.0005) | 0.995 | the flag's AUC in engineering is above shuffled order |
| social-science | 0.6762 | 1/2,001 (0.0005) | 1.000 | the flag's AUC in social-science is above shuffled order |
| biology | 0.6765 | 63/2,001 (0.0315) | 0.255 | cannot tell at this size in biology |
| computing | 0.6242 | 1/2,001 (0.0005) | 0.980 | the flag's AUC in computing is above shuffled order |
| physics | 0.6105 | 37/2,001 (0.0185) | 0.495 | cannot tell at this size in physics |
| top10 | 0.5766 | 40/2,001 (0.0200) | 0.555 | cannot tell at this size in top10 |

**Summary:** `above shuffled order in 3 of 6 kinds (engineering, social-science, computing); cannot tell: (biology, physics, top10)`

No power figure is a detection probability. No kind's null mean lies outside 0.48 to 0.52 and no power lies
within 0.06 of 0.8, so no per-kind limit note was triggered.

## Beside, deciding nothing

| Kind | Null mean | Null sd | q0.95 | q0.99 | q(1−0.05/6) | p ≤ 0.05 | ZP-08 reading, p | ZP-09 reading, p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.4997 | 0.0196 | 0.5315 | 0.5428 | 0.5442 | yes | above independent zones, 0.0010 | cannot tell, 0.0375 |
| social-science | 0.4985 | 0.0311 | 0.5514 | 0.5706 | 0.5728 | yes | above independent zones, 0.0005 | cannot tell, 0.3118 |
| biology | 0.4975 | 0.0923 | 0.6588 | 0.7239 | 0.7275 | yes | cannot tell, 0.0235 | cannot tell, 0.0545 |
| computing | 0.4994 | 0.0274 | 0.5465 | 0.5646 | 0.5663 | yes | above independent zones, 0.0005 | cannot tell, 0.4268 |
| physics | 0.4978 | 0.0518 | 0.5825 | 0.6248 | 0.6264 | yes | cannot tell, 0.0170 | cannot tell, 0.2029 |
| top10 | 0.4997 | 0.0354 | 0.5592 | 0.5851 | 0.5917 | yes | cannot tell, 0.0245 | cannot tell, 0.0515 |

## Limits (as the row states them)

- Machine-moved paragraphs, not real misplacements.
- The null keeps every section's own zones and size and removes only their order within it, so "above" means
  the flag uses order within sections in some form, not the order ZP-04 described.
- In a null set the fold models are fitted on shuffled sections.
- A null mean over 0.52 or under 0.48 is stated with the reading (none occurred).
- Six tests at 0.05/6; p cannot be under 1/2,001 (three kinds sit at that floor).
- Power is overstated (model fitted on the same sections; ZP-09's audit passed such a device at 0.055 to 0.485
  with no order), of a 399-shuffle test, from 200 sets; a power within 0.06 of 0.8 would be stated as not settled
  (none occurred); no power figure is a detection probability.
- One plant draw per set, as ZP-08.
- The bars were set with ZP-08's audit's beside figures in view.
- LLM-built labels agreed by two readers, no expert judgment, one corpus.
