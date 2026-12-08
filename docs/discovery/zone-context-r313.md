# ZP-02 part 2: the context run (R313/A142)

Counts and figures only. No corpus text. Labels are LLM-built; no expert claim.

- Row: ZP-02 in `docs/todo-09-corpus.md`. Record: `experiments/preregistration/zone_context.json`.
- Harness: `experiments/zone_context.py` at main f1d8c6f3e44dd6437cb37ae816ec0804b191926e (PR #1043).
- Commands: the record's two `part_2_commands`, run as written from the A142 worktree. CPU, OMP 2 threads, nice 15.

## Reading

**context adds nothing to the probe** (killed in both halves; pass met in neither half).

Label: LLM-built labels, agreed by two readers; no expert judgment; one draw; test halves already read by ZP-01.

## Void freeze and the new freeze

- Void: `output/moves/zp02-r313/freeze.json` from R313/A140 at 4eb5e2c, sha256
  `be88b9919efacd4f28dc4a7d2c568493bcf03a3de9ce2e3642bb7baf436a8194`. PR #1043 changed the harness hash, so this freeze
  is void. It was moved aside with `mv -n` to `freeze.void-20261208.json` and kept; it was not deleted. The folder held
  nothing else.
- New `freeze.json` sha256 `4be4430a6f2aa9628173a07e86d3f0a499ee77ebb6a308370893538b524a302c`. Its counts equal the
  record's:

  | count | value |
  | --- | --- |
  | sentences embedded alone | 12,339 |
  | context passes (whole section / window) | 881 (831 / 50) |
  | sentences whose S1 token ids differ from S0 | 8 |
  | agreed paragraphs (half 0 / half 1) | 1,622 (844 / 778) |
  | documents / sections | 64 / 833 |
  | agreed paragraphs with exactly n reply lines / other | 1,024 / 598 |

## Run

- `results.json` sha256 `4ec7aad66e61b242b7585de29d62f06f0b06acea64a942d12b80b363c2fd8cf1`.
- `features.npz` sha256 `12f80d0216ca0561829a6778f00bb1ffeaf51dad7549c356cc0cf7c37da63581`.
- `features.json` sha256 `4da03351a35b82fe5e07e69609dcd5abb191c61f9a9e1737a0906a1c5e0e45ce`.
- `features_reused`: false.
- Peak memory: 13,953,984 kB (about 13.95 GB; the record estimated about 12.2 GB).
- Time: 14,774 s (about 4.1 h; the record estimated 3 to 4 h).
- Re-derivation: ZP-01 arms A, B and D were recomputed in both directions. Every difference is 0.0 at the stop's
  precision (bound 0.0001).

## Figures (test kappa, 95 % interval over 2,000 resamples of the test half's documents)

| arm | half 1 is test (n 778, 31 docs) | half 0 is test (n 844, 33 docs) |
| --- | --- | --- |
| A | 0.1348 [0.0897, 0.1778] | 0.1316 [0.0683, 0.1792] |
| B | 0.2367 [0.1730, 0.2893] | 0.2359 [0.1594, 0.3018] |
| C (ZP-01) | 0.1870 | 0.1737 |
| D | 0.2670 [0.2086, 0.3065] | 0.2481 [0.1711, 0.3145] |
| S0 | 0.2225 [0.1588, 0.2840] | 0.2044 [0.1396, 0.2636] |
| S1 | 0.1654 [0.1123, 0.2191] | 0.1255 [0.0732, 0.1759] |
| S1 + epistemic profile | 0.2418 [0.1837, 0.2984] | 0.2309 [0.1798, 0.2711] |

Arm C is quoted from ZP-01 as point estimates, as the row gives them; this run does not recompute it.

**Kill test: S1 minus S0, paired.** The kill fires when the point estimate is under 0.05 or the interval's low end is 0
or less.

| half read as test | point | 95 % interval | killed |
| --- | --- | --- | --- |
| half 1 | -0.0571 | [-0.1281, 0.0087] | yes |
| half 0 | -0.0789 | [-0.1485, -0.0133] | yes |

**The pass:** S1 0.40 or more and 0.10 or more above A. It is not met in either half.

### Beside the reading, deciding nothing

| paired difference | half 1 is test | half 0 is test |
| --- | --- | --- |
| S0 − B | -0.0142 [-0.0576, 0.0274] | -0.0315 [-0.0708, 0.0102] |
| S1 − B | -0.0713 [-0.1290, -0.0132] | -0.1103 [-0.1699, -0.0426] |
| S1 − D | -0.1015 [-0.1454, -0.0465] | -0.1226 [-0.1788, -0.0534] |
| (S1 + profile) − S1 | 0.0764 [0.0399, 0.1164] | 0.1054 [0.0604, 0.1508] |

**5-fold by document over all 1,622 agreed:** S0 0.2169, S1 0.1548.

**S1 − S0 by group (point and interval):**

| group | half 1 is test | half 0 is test |
| --- | --- | --- |
| exact lines (481 / 543) | -0.0927 [-0.1770, -0.0149] | -0.0762 [-0.1497, -0.0118] |
| not exact (297 / 301) | 0.0013 [-0.1132, 0.0914] | -0.0872 [-0.1804, 0.0099] |
| windowed (13 / 17) | 0.1342 [0.0, 0.1342] | -0.0292 [-0.0292, 0.0] |
| whole section (765 / 827) | -0.0608 [-0.1336, 0.0051] | -0.0830 [-0.1523, -0.0178] |

The windowed groups hold 13 and 17 paragraphs, too few to read.

**Engineering against the rest (kappa):**

| arm | half 1 is test: eng 289 / others 489 | half 0 is test: eng 282 / others 562 |
| --- | --- | --- |
| S0 | 0.1507 / 0.2562 | 0.2263 / 0.1828 |
| S1 | 0.1303 / 0.1804 | 0.1612 / 0.0958 |

## Limits (as the row states them)

- ZP-01's five arms already read both test halves, and the 0.05 bar was set with those figures in view.
- The labels and their noise are ZP-01's: a third of the accepted replies carry more lines than asked.
- Token-mean pooling is not the pooling BGE-M3 was trained for. That is why S0, not B, is the comparison.
- One model, one context rule and an untuned linear probe.
- A gain would not have shown order or structure, nor that an expert would give these zones.

## Run notes

- `read` was launched three times; only one ran at a time, and the third completed:
  1. The first launch was wrapped in `/usr/bin/time`, which is absent on this host. It exited 127 before Python
     started.
  2. The second ran the command as written. It passed re-derivation and was stopped by hand at pass 4/881, about
     900 s in, because its parent shell had a 2-hour limit. It stored no features.
  3. The third ran the same command detached (`setsid nohup`) and completed.
- Logs are under `output/moves/zp02-r313-logs/`.
