# ZP-15: the instrument's ceiling on ZP-14's stored judgments (R313/A199)

**Reading, pooled: ZP-14 rules out a flag worth a third of the ceiling.** c's pooled interval (recomputed here) is
[0.126, 0.343]; its lower end is at least 0.10. No resample was left out (0 of 2,000), which is not more than 10 %.
r's upper end is 0.286, under 1/3. So rule (1) does not hold and rule (2) does.

**Per kind (indicative only):**

- engineering: **ceiling too low to read** (c's lower end 0.047, under 0.10).
- social-science: **ceiling too low to read** (c's lower end 0.0999, under 0.10).
- computing: **ZP-14 cannot rule that out** (c's lower end 0.125; r's upper end 0.489, not under 1/3).

The pooled reading is the reading. **This is a post-hoc bound, not a test:** the planner set every bar with
ZP-14's figures in view (row ZP-15).

Row ZP-15 in `docs/todo-09-corpus.md` (D-060) fixed the criteria. `experiments/zone_flag_ceiling.py` computed
every figure. Its command `read` ran once, from this worktree at test commit `d60fe74` with the module file uncommitted; that file is committed unchanged as `f4dd7155fc8a0e84714317e09ea7e3e643f16de3`. A second run was refused. No call was made
and no new label was made. The private output is `output/moves/zp15-r313/results.json` (sha256
`e685cee016aa56369b1aa65e4836041bc3a6887fb2ab87f0aa2275aab890f83b`).

## Inputs and checks

| ZP-14 file | sha256 | check |
| --- | --- | --- |
| `results.json` | `50a659dc93246fe5f43a958aa92358bc93a87344ab66fb47e068a1e9b00a9cd9` | equals the hash quoted in ZP-14's record |
| `freeze.json` | `17c01ff36951d76a3d765e80673ead46f12c6d3078d8f0a4cefc872ed01a9d85` | equals the hash quoted in ZP-14's record |
| `judge_plan.json` | `f2f6f0694301364aa2cb07ab8b5e5ef6b53911854fc645a4dc596f0e4b819ae3` | equals the hash quoted in ZP-14's record |
| `judge/first.jsonl` | `b305c96d902e2f4223d3b959a392b2b4cc40cc415f21feae733ea6662dfa9432` | no quoted hash; recorded here, covered by the recomputation |

How the answers were recomputed:

1. Each of the 940 stored replies was taken from the attempt its outcome closed on.
2. Each reply was re-parsed with `zone_flag_real.parse_answer`, unchanged.
3. The would-move rule is `zone_flag_real.would_move`: both judges answer `earlier` or `later`.
4. ZP-14's figures were then recomputed with `zone_flag_real.figures`, which includes its bootstrap. This covers
   pooled and per kind, plus the readings.

The recomputed figures equal ZP-14's `results.json` to 1e-9.

## Figures

- c = moved − unmoved, over the positive-control pairs.
- d = flagged − control, over the flag pairs.
- r = d / c.

The intervals are 95 % percentile intervals. They come from 2,000 joint resamples of documents with
`default_rng(20261221)`. The draw runs over the sorted union of the documents in either pair set. Each pair set has
24 documents pooled, and their union has 30. A resample is left out of r's interval when either set has no pair or
when c ≤ 0.

c's interval is taken over every draw in which the positive-control set has a pair, including draws where c ≤ 0.
The row says "recomputed from the same draws" and does not say whether left-out draws count. This record includes
them, because dropping c ≤ 0 draws would raise the lower end. In this run the interval over the kept draws only is
the same to 3 decimals in every row below.

| | flag pairs | positive pairs | documents (union) | c | c 95 % | d | d 95 % | r | r 95 % | left out | reading |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **pooled** | 126 | 109 | 30 | +0.220 | [0.126, 0.343] | +0.016 | [−0.035, 0.067] | 0.072 | [−0.192, 0.286] | 0 | **ZP-14 rules out a flag worth a third of the ceiling** |
| engineering | 63 | 54 | 7 | +0.130 | [0.047, 0.273] | +0.032 | [−0.053, 0.105] | 0.245 | [−0.553, 0.578] | 0 | ceiling too low to read |
| social-science | 32 | 30 | 11 | +0.333 | [0.0999, 0.517] | 0.000 | [−0.100, 0.100] | 0.000 | [−0.484, 0.417] | 3 | ceiling too low to read |
| computing | 31 | 25 | 12 | +0.280 | [0.125, 0.524] | 0.000 | [−0.083, 0.143] | 0.000 | [−0.460, 0.489] | 3 | ZP-14 cannot rule that out |

## Beside, deciding nothing

**Either-judge rule.** Under this rule a target would move if either judge answers `earlier` or `later`. Pooled:

- c = +0.339 [0.266, 0.427]
- d = +0.063 [−0.045, 0.188]
- r = 0.187 [−0.133, 0.558]
- 0 resamples left out

Under this rule r's upper end is over 1/3.

**Each judge alone.** The figures below are the share of items each judge answered `earlier` or `later`, pooled.

| judge | flagged (126) | control (126) | moved (109) | unmoved (109) |
| --- | --- | --- | --- | --- |
| MiniMax-M3 | 0.071 | 0.087 | 0.294 | 0.083 |
| deepseek-v4-flash | 0.722 | 0.627 | 0.936 | 0.587 |

**`cannot tell` and unparsed replies, per role.** The table gives the share of items.

| judge | flagged | control | moved | unmoved |
| --- | --- | --- | --- | --- |
| MiniMax-M3: `cannot tell` | 0 | 0 | 0.009 | 0 |
| deepseek-v4-flash: `cannot tell` | 0 | 0.016 | 0.009 | 0 |
| either judge: unparsed or missing | 0 | 0 | 0 | 0 |

**Smallest d that ZP-14's 126 flag pairs could have shown with an interval wholly over 0.** The figure is
+0.04 when the criterion is that at least half the simulations show it. It is +0.05 at 80 %. The simulated
shares are:

| d | share of simulations with lower end over 0 |
| --- | --- |
| 0.00 | 0.00 |
| 0.03 | 0.48 |
| 0.05 | 0.81 |
| 0.07 | 0.955 |
| 0.10 | 1.00 |

Method:

1. Each flagged outcome is set to its own control's observed outcome. That gives d = 0 at the observed base
   (0.048) and the observed pairing and judge noise.
2. Each flagged outcome that is 0 is then set to 1 with probability δ / (1 − base), so the expected d is δ.
3. ZP-14's interval is applied: documents resampled with their pairs, `default_rng(20261219)`, with the same
   2,000 draws in every simulation.
4. There are 200 simulations per δ, on a grid from 0 to 0.50 in steps of 0.01.
5. `default_rng(20261222)` is started once and used across the grid in order.

## Limits stated with the reading (row ZP-15)

- Post hoc: the bars were set with the figures in view.
- The ceiling is the judges' sensitivity to machine moves. That may differ from their sensitivity to a real
  misplacement.
- Stand-in judges, LLM-built, no expert.
- Few documents (24 per pair set, 30 in the union), so the percentile intervals are narrower than nominal.

Notes from this run:

- The pooled margin is small. r's upper end is 0.286 against the bar of 0.333.
- The either-judge rule, beside, puts r's upper end at 0.558.
- Added after the D-023 audit (strong model, its own script; the reading stands, every pooled figure equal, reading (2)
  in 300 of 300 other seeds): social-science's indicative reading turns on the choice for c's interval. Its lower end
  is 0.09992 over all draws where c is defined and 0.1000 over kept draws only, on either side of the 0.10 bar.
- Added after the same audit: the pooled reading rests on the joint resample the row froze. Two variants that are not
  the row's method, as sensitivity only: drawing each set's documents separately puts r's upper end at 0.318 to 0.374
  over 100 seeds (mostly over 1/3); on the 18 documents in both sets alone, c's lower end is 0.078 (reading (1)).
- The two judges behave very differently. deepseek-v4-flash answers "move" on most items, unmoved ones included.
  MiniMax-M3 rarely does. So the both-judges rule is close to MiniMax's own rule.

## Not in this record

The D-023 strong-model audit, which recomputes the reading, belongs to the coordinator. The "after it" belongs to
the planner and the loop manager. Under it, reading (2) keeps order analysis stopped (D-060 item 2), and the
per-kind "ceiling too low to read" is reported, not raised. The row is not ticked here.
