# ZP-11: the out-of-order flag against run-shuffled order (R313/A171)

Row ZP-11 in `docs/todo-09-corpus.md` (frozen, D-034, D-056). Module `experiments/zone_flag_runs.py`
(unwired by design); `power` then `read`, each run once into the private `output/moves/zp11-r313/`; no
provider call. Counts and figures only; no corpus text.

LLM-built labels agreed by two readers; no expert judgment. One corpus. Not yet audited (D-023): the
coordinator's strong-model audit recomputes the readings before they are reported.

## Inputs and files

- ZP-10 `results.json` sha256 2fd55e36a0d1a0414d044445782d25423d2fe2ec0846a9051a0f2c62607b505d (pinned by the lane,
  checked by `power`, stored in `power.json`, checked again by `read`).
- `power.json` sha256 1f62dc5bcc7fbbe2b970bbb82c41b2f874b90bd38057adab69765440cc7b665b (1,085.1 s).
- `results.json` sha256 06a45a9157a92d6d80682081c21246e2d4ed002b9f2326e77667fe8156e81182.
- Every observed AUC equalled ZP-10's stored `observed_auc` to 1e-9 (in `power` and in `read`) and `power.json`'s.
- Seeds 61,000,003 to 63,580,001; none meets an earlier row's (tested). No section needed more than 100,000 draws.

## Readings (deciding level p ≤ 0.05/6 ≈ 0.00833; p from 2,000 run shuffles)

| Kind | Observed AUC | p | Power | Reading |
| --- | --- | --- | --- | --- |
| engineering | 0.5700 | 3/2,001 (0.0015) | 0.810 | the flag's AUC in engineering is above run-shuffled order |
| social-science | 0.6762 | 2/2,001 (0.0010) | 0.990 | the flag's AUC in social-science is above run-shuffled order |
| biology | 0.6765 | 16/2,001 (0.0080) | 0.250 | the flag's AUC in biology is above run-shuffled order |
| computing | 0.6242 | 1/2,001 (0.0005) | 0.890 | the flag's AUC in computing is above run-shuffled order |
| physics | 0.6105 | 22/2,001 (0.0110) | 0.430 | cannot tell at this size in physics |
| top10 | 0.5766 | 127/2,001 (0.0635) | 0.255 | cannot tell at this size in top10 |

**Summary:** `above run-shuffled order in 4 of 6 kinds (engineering, social-science, biology, computing); cannot tell: (physics, top10)`

Stated with the readings:
- engineering: power 0.810 is within 0.06 of 0.8: not settled (it does not decide this reading, which rests on p).
- biology: not above shuffled order in ZP-10 (cannot tell, p 0.0315), reads above here; its p 0.0080 lies just
  under 0.05/6 (0.00833).

No power figure is a detection probability.

## Beside, deciding nothing

| Kind | Null mean | Null sd | q0.95 | q0.99 | q(1−0.05/6) | p ≤ 0.05 | Mean runs (≥3 par.) | One-run share (≥3 par.) | ZP-10 reading, p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering | 0.5203 | 0.0155 | 0.5455 | 0.5579 | 0.5590 | yes | 2.53 | 0.283 | above shuffled order, 0.0005 |
| social-science | 0.5758 | 0.0233 | 0.6147 | 0.6300 | 0.6304 | yes | 3.43 | 0.085 | above shuffled order, 0.0005 |
| biology | 0.4807 | 0.0804 | 0.6170 | 0.6654 | 0.6679 | yes | 3.67 | 0.000 | cannot tell, 0.0315 |
| computing | 0.5306 | 0.0225 | 0.5684 | 0.5860 | 0.5875 | yes | 4.23 | 0.100 | above shuffled order, 0.0005 |
| physics | 0.4978 | 0.0484 | 0.5817 | 0.6108 | 0.6155 | yes | 4.15 | 0.050 | cannot tell, 0.0185 |
| top10 | 0.5241 | 0.0339 | 0.5813 | 0.6011 | 0.6029 | no | 3.93 | 0.037 | cannot tell, 0.0200 |

## Limits (as the row states them)

- Machine-moved paragraphs, not real misplacements.
- The null keeps every section's runs, their zones and lengths, and removes only their order, so "above" means the
  flag uses order between runs in some form, still not necessarily the order ZP-04 described.
- A section of one run, or with only one order in which no two runs of one zone meet, gives the null no freedom, so a
  kind with many such sections has a null close to its observed AUC.
- The null draws uniformly among the orders of a section's runs in which no two runs of one zone meet, so every null
  section has exactly the real runs.
- This is the exact persistence-only null only when a step to a different zone does not depend on the zone left, so
  "above" may also reflect zone frequencies at run starts.
- A kind not above shuffled order in ZP-10 that reads above here is stated as such (biology).
- In a null set the fold models are fitted on run-shuffled sections.
- The null keeps persistence, so its mean is expected above 0.5; it is reported beside and is no warning.
- Six tests at 0.05/6; p cannot be under 1/2,001.
- Power is overstated (model fitted on the same sections; ZP-09's audit passed such a device at 0.055 to 0.485 with
  no order), of a 399-shuffle test, from 200 sets; a power within 0.06 of 0.8 is stated as not settled (engineering);
  no power figure is a detection probability.
- One plant draw per set, as ZP-08.
- The bars were set with ZP-10's figures in view.
- LLM-built labels agreed by two readers, no expert judgment, one corpus.
