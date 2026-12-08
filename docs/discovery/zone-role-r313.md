# ZP-03: option A, first test, no new calls (R313/A149)

Row ZP-03 of `docs/todo-09-corpus.md` (D-054). No provider call, no reader, no new label. Zones are LLM-built
(ZP-01's labels, agreed by two readers); every figure is machine-computed; no expert judgment. Counts and figures
only.

- Harness commit: `7ccb68c9db1c4c6bb790cc779a675a6651dde15c` (`experiments/zone_role.py`, tests green), run unchanged.
- Commands, once each, in order: `count` (49 s), `power` (57 s), `read` (about 6 minutes), 2026-12-08.
- Private output `output/moves/zp03-r313/`: `results.json` sha256
  `ed25e07e53598e97da24aeaa58f0677dd41c431bb5241c30f01a907022551bfb`; `count.json` sha256 `bd07f751…19e5a1`
  (as `power.json` records it); `part_o_sequences.json` (`f00d794d…59be68`); `part_p_items.npz`.
- Inputs hash-checked as record `zone_context` and PL-13 pin them (ZP-01's freeze, labelling, first, rest and results;
  PL-06's membership `fdcb9589…990702`; PL-06's results `4b40571b…5d8c6d`).

## Counts (`count`)

1,622 agreed labels rebuilt. Every population sentence has the same paragraph number in PL-06's membership file and
in ZP-01's v2 file.

**Part O.** 330 sections hold 2 or more agreed paragraphs; 507 hold fewer and are left out.

| kind | documents | sections | paragraphs | neighbouring pairs | also neighbours in the text |
| --- | --- | --- | --- | --- | --- |
| biology | 6 | 16 | 53 | 37 | 25 (0.676) |
| computing | 12 | 54 | 239 | 185 | 95 (0.514) |
| engineering | 9 | 127 | 395 | 268 | 167 (0.623) |
| essays (not read) | 4 | 7 | 41 | 34 | 17 (0.500) |
| physics | 8 | 25 | 112 | 87 | 55 (0.632) |
| social-science | 11 | 60 | 262 | 202 | 115 (0.569) |
| top10 | 8 | 41 | 189 | 148 | 93 (0.628) |

Six kinds are read (k = 6). Deciding level 100·(1 − 0.05/6) = 99.1667 %.

**Part P.** 6,007 matched plants (1 host skipped). Kept: 629 plants and 7,869 natives in 54 receiving documents.
Left out for want of labels: 5,378 plants and 19,838 natives. Above the floor (500 plants, 20 documents).

## Power (`power`, before `read` existed)

200 simulated sets per kind at 99.1667 %, with 500 resamples and 100 permutations each. Power is the share with no
kill. It is indicative only: fitting on the same sections overstates it, and the smoothing understates it.

| biology | computing | engineering | physics | social-science | top10 |
| --- | --- | --- | --- | --- | --- |
| 0.21 | 0.75 | 0.93 | 0.15 | 0.965 | 0.18 |

## Part O: zone order within a kind

Gains in log2 per paragraph: (a) transition minus unigram; (b) true order minus permuted. Intervals come from 2,000
resamples of the kind's documents.

| kind | gain (a) [99.1667 %] (95 %) | gain (b) [99.1667 %] (95 %) | power | reading |
| --- | --- | --- | --- | --- |
| biology | 0.0787 [−0.3351, 0.7812] (−0.2483, 0.5407) | 0.4375 [0.1950, 0.8376] (0.2195, 0.6908) | 0.21 | cannot tell at this size within biology |
| computing | 0.1127 [−0.0754, 0.3062] (−0.0263, 0.2453) | 0.3566 [0.1983, 0.5362] (0.2392, 0.4891) | 0.75 | cannot tell at this size within computing |
| engineering | 0.3239 [0.0772, 0.7220] (0.1029, 0.6451) | 0.1450 [0.1079, 0.1823] (0.1186, 0.1749) | 0.93 | zone order is regular within engineering |
| physics | 0.0095 [−0.1545, 0.2306] (−0.1015, 0.1654) | 0.2605 [0.0746, 0.4484] (0.1336, 0.4048) | 0.15 | cannot tell at this size within physics |
| social-science | 0.2504 [0.0241, 0.4754] (0.0780, 0.4279) | 0.5007 [0.3642, 0.6810] (0.4048, 0.6229) | 0.965 | zone order is regular within social-science |
| top10 | −0.0250 [−0.1824, 0.1400] (−0.1227, 0.0867) | 0.1097 [−0.0363, 0.1689] (0.0151, 0.1616) | 0.18 | cannot tell at this size within top10 |

**Reading of part O: order shown in 2 of 6 kinds read** (engineering and social-science regular; the other four
cannot tell at this size). No interval lies wholly under 0.

**Beside, deciding nothing** (gain (a), gain (b), each with its 95 % interval):

| kind | cut at text gaps (pieces/documents) | merged runs | after the first paragraph | same-zone share of pairs |
| --- | --- | --- | --- | --- |
| biology | 9/4: −0.1687 (−0.4507, 0.7022); 0.1936 (0.0841, 0.4406) | 0.4017 (0.1292, 0.6212); 0.6852 (0.4853, 0.8500) | −0.0223 (−0.1240, 0.1537); 0.3838 (0.1343, 0.7240) | 0.1622 |
| computing | 58/11: −0.0258 (−0.1734, 0.1433); 0.1376 (0.0405, 0.2674) | 0.3507 (0.2058, 0.4803); 0.7678 (0.5534, 0.9347) | 0.0436 (−0.0520, 0.1514); 0.2104 (0.1011, 0.3554) | 0.3622 |
| engineering | 117/8: 0.3677 (0.1261, 0.7294); 0.1880 (0.1510, 0.2341) | 0.3167 (0.2417, 0.3741); 0.3937 (0.2956, 0.4827) | 0.4369 (0.1457, 0.8722); 0.1797 (0.1080, 0.2706) | 0.5075 |
| physics | 27/7: −0.0113 (−0.2223, 0.2093); 0.2311 (0.0671, 0.3708) | 0.2812 (0.1504, 0.4823); 0.5919 (0.4108, 0.7902) | −0.1199 (−0.2073, 0.0286); 0.0216 (−0.0573, 0.1474) | 0.2299 |
| social-science | 66/11: 0.0971 (−0.0410, 0.2494); 0.1863 (0.1268, 0.2481) | 0.3957 (0.2221, 0.5290); 0.7614 (0.5964, 0.9027) | 0.1621 (−0.1041, 0.4054); 0.3795 (0.2631, 0.5024) | 0.3911 |
| top10 | 48/8: −0.0070 (−0.0953, 0.1762); 0.1072 (0.0122, 0.2025) | 0.1799 (0.0390, 0.2508); 0.4883 (0.2794, 0.6710) | −0.0514 (−0.2408, 0.1465); 0.1524 (0.0515, 0.2591) | 0.3986 |

All kinds pooled (SQ-01's form, 95 %): gain (a) 0.2532 (0.1860, 0.3263), gain (b) 0.3065 (0.2497, 0.3734); after
the first paragraph 0.2482 (0.1386, 0.3647) and 0.2751 (0.2180, 0.3405); same-zone share 0.3996. Pooled per half
of ZP-01: half 0 0.2314 (0.1264, 0.3424) and 0.3260 (0.2456, 0.4267); half 1 0.2771 (0.1898, 0.3504) and 0.2852
(0.2087, 0.3808). Per-kind halves are in `results.json` (`part_o.beside.per_half`).

## Part P: placement, the ceiling of role

Re-derived PL-06 on the full population: centred matched W AUC 0.7363, 6,007 plants with 1 host skipped, 1,979
naming hits (all equal). Sentence AUCs on the kept population (629 plants, 7,869 natives), 2,000 resamples of the
65 documents:

- AUC(W) 0.7433 [0.7208, 0.7693]
- AUC(W+Z), held out by document, 0.8682 [0.8442, 0.8963]
- paired difference **+0.1249 [+0.1061, +0.1453]**; no kill ((a): low end above 0; (b): point not under 0.01)

**Reading of part P: at the ceiling, matched plants cross zones often enough that a perfect reader of zones would
add to W (room only)**, labelled machine-planted calibration; real misplacements not measured; LLM-built zones,
agreed by two readers, given to sentences by their paragraph; a ceiling, not a method. A reading other than (a)
shows room, not that any reader of sentences reaches it.

**Beside, deciding nothing:**

- Share of kept plants whose two zones differ: 0.5231 (329 of 629). AUC(W) among them 0.7559 [0.7270, 0.7855];
  among the other 300, 0.7294 [0.6975, 0.7614].
- Zones permuted among the labelled paragraphs of each document (`default_rng(20261215)`): share differing 0.7027;
  W+Z minus W +0.1785 [+0.1538, +0.2045]. Larger than with the true zones.
- Z alone: 0.7615 [0.7291, 0.7983].
- AUC(W) kept 0.7433 against full population 0.7363 [0.7220, 0.7568].
- PL-05's far plants: 545 of 6,007 kept, share differing 0.7211; W 0.8939, W+Z 0.9680, difference +0.0741
  [+0.0587, +0.0910].
- PL-02's near plants: 838 of 6,008 kept, share differing 0.5692; W 0.7570, W+Z 0.8797, difference +0.1227
  [+0.1024, +0.1465].
- Without the ceiling (arm B probe on the sentence's own vector, fitted on the other half): probe score alone 0.5488
  [0.5213, 0.5773]; W+probe 0.7418; difference −0.0015 [−0.0047, +0.0022].
- By eligibility of the host: every kept host is eligible, so the figures equal the main ones (+0.1249).

## Limits stated with the readings

As the row words them: the labels are LLM-built, agreed by two readers, with Kz 0.5836 on the 2,441 paragraphs both
answered, and only the agreed paragraphs are used, which favours the clear cases and breaks the sequences. ZP-01
drew whole sections under a per-document cap, outside the sections MV-10 and MV-16 spent, from paragraphs of 3 or
more frame sentences that pass D-047's filter, so neither part reads whole documents. Percentile intervals over few
documents are narrower than nominal, and with many kinds read and 500 resamples the power step's interval ends are
nearly the extreme resamples. The power is that of the kind's own fitted order, so a kill with a power of 0.8 or
more is rare by construction and a kill will mostly read "cannot tell at this size". A regular reading in part O may
be persistence only (neighbouring paragraphs of a section sharing a zone, each reader having zoned them in one
call), and the merged-runs figure beside shows what is left. Part P's plants are machine-made copies and its Z is an
oracle of where the sentence came from wherever the zones differ. Part P's difference is, to the fit's precision,
the share of kept plants whose two zones differ times what W misses among them, and any labelling of paragraphs
that differs between home and host gives it, so no reading but (a) is specific to role, and the permuted figure
beside shows how much of it any partition gives. One draw; no expert judgment anywhere.

**What follows:** nothing is opened by this row. Its readings go to the operator's choice (`D-052-item-4-choice`)
as added evidence. The D-023 strong-model audit is still owed (the planner's).

## Residuals

- `zone_sequences.figures` resamples with `default_rng(20261207)` whatever `seed` it is given. In the power step the
  per-set procedure seed therefore varies the permutations only; the resample index is the same for every simulated
  set. The module was reused unchanged, as the row requires.
- In the permuted figure, a document with no labelled paragraph draws no permutation. The merged-runs figure keeps
  sections that merge to one step. Per-kind halves split the kind's held-out sums without refitting. All three were
  fixed in the harness before the run and decide nothing.
