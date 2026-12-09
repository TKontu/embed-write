# ZP-12: the out-of-order flag against direction-scrambled order (R313/A176)

Row ZP-12 in `docs/todo-09-corpus.md` (frozen, D-034, D-056). Module `experiments/zone_flag_direction.py`
(unwired by design); `power` then `read`, each run once into the private `output/moves/zp12-r313/`; no
provider call. Interpreter `/work/embed-write/.venv/bin/python`, `--root /work/embed-write/output`. Counts and
figures only; no corpus text.

LLM-built labels agreed by two readers; no expert judgment. One corpus. Not yet audited (D-023): the
coordinator's strong-model audit recomputes the readings before they are reported.

## Inputs and files

- ZP-10 `results.json` sha256 2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d and ZP-11
  `results.json` sha256 06a45a9157a92d6d80682081c21246e2d4ed002b9f2326e77667fe8156e81182 (pinned by the lane,
  checked by `power`, stored in `power.json`, checked again by `read`).
- `power.json` sha256 fdab9b61960518562c7b7dee727a84dd16c0800fd6b34653ec46589a1848a4d4 (1,104.7 s).
- `results.json` sha256 7075f9e3e893ec1b43cb2859606e9dcba4be8a3d31e43577a263bc83138abaee.
- Every observed AUC equalled ZP-10's stored `observed_auc` to 1e-9 (in `power` and in `read`) and `power.json`'s.
- Seeds 71,000,003 to 73,580,001; none meets an earlier row's (tested against the earlier modules' constants).

## Readings (deciding level p ≤ 0.05/6 ≈ 0.00833; p from 2,000 flipped sets)

| Kind | Observed AUC | p | Power | Reading |
| --- | --- | --- | --- | --- |
| engineering | 0.5700 | 10/2,001 (0.0050) | 0.570 | the flag's AUC in engineering is above direction-scrambled order |
| social-science | 0.6762 | 1/2,001 (0.0005) | 0.935 | the flag's AUC in social-science is above direction-scrambled order |
| biology | 0.6765 | 427/2,001 (0.2134) | 0.090 | cannot tell at this size in biology |
| computing | 0.6242 | 1/2,001 (0.0005) | 0.835 | the flag's AUC in computing is above direction-scrambled order |
| physics | 0.6105 | 22/2,001 (0.0110) | 0.350 | cannot tell at this size in physics |
| top10 | 0.5766 | 246/2,001 (0.1229) | 0.175 | cannot tell at this size in top10 |

**Summary:** `above direction-scrambled order in 3 of 6 kinds (engineering, social-science, computing); cannot tell: (biology, physics, top10)`

Stated with the readings:
- computing: power 0.835 is within 0.06 of 0.8: not settled (it does not decide this reading, which rests on p).
- biology: reads differently from ZP-11 (above run-shuffled order there, p 0.0080, power 0.250); here p 0.2134,
  power 0.090; read with the weight the row gives it (ZP-11's p lay just under 0.05/6).
- physics and top10 read "cannot tell" with power 0.350 and 0.175, under the row's device; biology's 0.090 and
  engineering's 0.570 are also under 0.8. No power figure is a detection probability.

## Beside, deciding nothing

| Kind | Null mean | Null sd | q0.95 | q0.99 | q(1−0.05/6) | p ≤ 0.05 | Distinct nulls | Sections ≥2 | Same both ways | ZP-10 p | ZP-11 p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.5341 | 0.0131 | 0.5565 | 0.5666 | 0.5675 | yes | 1,726 | 127 | 0.386 | 0.0005 | 0.0015 |
| social-science | 0.5883 | 0.0250 | 0.6306 | 0.6476 | 0.6490 | yes | 1,801 | 60 | 0.150 | 0.0005 | 0.0010 |
| biology | 0.6209 | 0.0660 | 0.7278 | 0.7656 | 0.7693 | no | 758 | 16 | 0.062 | 0.0315 | 0.0080 |
| computing | 0.5315 | 0.0218 | 0.5672 | 0.5845 | 0.5855 | yes | 1,701 | 54 | 0.167 | 0.0005 | 0.0005 |
| physics | 0.5207 | 0.0371 | 0.5824 | 0.6109 | 0.6126 | yes | 1,438 | 25 | 0.160 | 0.0185 | 0.0110 |
| top10 | 0.5408 | 0.0315 | 0.5911 | 0.6089 | 0.6116 | no | 1,696 | 41 | 0.171 | 0.0200 | 0.0635 |

ZP-10's and ZP-11's stored readings per kind are in `results.json` (`zp10_reading`, `zp11_reading`). Sections are
the kind's sections as `zone_flag_null._prep` keeps them (2 or more paragraphs), the sections the null flips.

## Limits (the row's, stated with the readings)

- machine-moved paragraphs, not real misplacements.
- the null keeps every section's runs, their zones and lengths and every pair of neighbouring paragraphs, and removes only the direction, section by section; so "above" means the flag uses direction in some form, which includes which zone opens and which closes a section, and is still not a test of ZP-04's six-step order as such.
- "not above" or "cannot tell" does not say the order has no direction, only that this flag on moved paragraphs does not show its use at this size.
- a section that reads the same both ways gives the null no freedom, and a kind with n free sections has at most 2^n null configurations, so a kind with few sections has a coarse null (the distinct-value count is reported beside).
- in a null set the fold models are fitted on flipped sections, so the null is on average what a model of neighbourhood without direction reaches.
- a single null set keeps a chance imbalance of direction, and the unflipped and the fully reversed configurations each occur with probability 2^-n, so with n free sections p cannot be expected much under 2^-n.
- the null's mean is expected above 0.5; it is reported beside and is no warning.
- a moved paragraph is drawn after the flip by the same generator, so plants differ between the observed run and each null set, as in ZP-10 and ZP-11.
- a kind whose reading here differs from ZP-11's is stated as such, and biology's ZP-11 reading rested on p 0.0080 against 0.00833 with power 0.250, so biology is read here with that weight whatever it shows.
- six tests at 0.05/6.
- p cannot be under 1/2,001.
- power is overstated (model fitted on the same sections; ZP-09's audit passed such a device at 0.055 to 0.485 with no order), of a 399-flip test, from 200 sets, so a power within 0.06 of 0.8 is stated as not settled and no power figure is a detection probability.
- power is against the model fitted on the kind's own sections, so a kind whose sections carry little direction has low power by construction and reads "cannot tell", which then says nothing about size.
- one plant draw per set, as ZP-08.
- the bars were set with ZP-10's and ZP-11's figures in view.
- LLM-built labels agreed by two readers, no expert judgment, one corpus.
