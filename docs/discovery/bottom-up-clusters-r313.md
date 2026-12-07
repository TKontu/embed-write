# BU-01: bottom-up clusters against position (R313/A110)

**Reading: no line-up shown on any target.** Label: *machine-built clusters, one split, no one has read the
clusters.*

Row BU-01 in `docs/todo-09-corpus.md`. Its criteria were frozen there before the run. No provider call was made and
no network was used. All figures are machine-computed by `experiments/bottom_up_clusters.py`. The vectors are the
stored version-3 BGE-M3 sentence vectors. No expert judged anything, and no LLM built anything here.

- Run at commit d78b1079a3e67d192432c3645662bf96d2e68508, into the private folder `output/moves/bu01-r313`.
- `results.json` sha256 `6e7bea740653fb20b1774c5ee4bcfa9019e43bc1ced68fff6223d9bb7f1b5d92`.
- `nearest.private.json` is private and is not copied here.
- Wall time 277 s; peak memory 760 MB.

## Population and split

The population is the frame sentences MV-12 maps to a paragraph with `paragraph_size_frame` >= 3. The run
re-derived the counts and they match the row: 28,379 sentences in 6,138 paragraphs across 65 documents. 799
sections hold 3 or more population paragraphs, 4,580 paragraphs between them.

Documents were split by area, alternating in ascending document id:

| | documents | sentences | paragraphs |
| --- | --- | --- | --- |
| Fit half | 34 | 9,577 | 2,045 |
| Read half | 31 | 18,802 | 4,093 |

Read-half units each target can use:

| T1 | T2 | P1 | P2 |
| --- | --- | --- | --- |
| 18,802 | 16,998 | 2,976 | 4,093 |

No unit was dropped for lack of a neighbour under `local`, `document` or raw. The paragraph-level confined variant
dropped the paragraphs that are alone in their section: 187 in the fit half and 597 in the read half. None of those
paragraphs is a P1 unit.

## How each figure is computed

- **Metric:** the share of the target's entropy that the cluster explains, minus the mean of that share over
  1,000 within-unit shuffles of the target.
- **Population:** read-half units only.
- **Rival:** the same figure with the unit's length in words in place of the cluster, cut into 8 equal-count bins
  set on the fit half.
- **Intervals:** percentile intervals from 2,000 resamples of the read-half documents. The 98.75 % interval
  decides; the 95 % interval is shown beside it.
- **Kill:** a target is killed if any of these holds:
  - the deciding interval of the cluster figure includes 0;
  - the cluster figure is under 0.01;
  - the deciding interval of the difference (cluster minus rival) includes 0 or lies below 0.

## Deciding configuration (`local`, k = 8)

| Target | cluster [98.75 %] (95 %) | rival | difference [98.75 %] (95 %) | kill |
| --- | --- | --- | --- | --- |
| T1 | 0.0064 [0.0037, 0.0096] (0.0043, 0.0090) | 0.0006 | 0.0057 [0.0023, 0.0096] (0.0032, 0.0087) | figure under 0.01 |
| T2 | 0.0013 [−0.0001, 0.0032] (0.0001, 0.0027) | 0.0000 | 0.0013 [−0.0003, 0.0034] (0.0000, 0.0029) | all three |
| P1 | 0.0049 [−0.0016, 0.0180] (−0.0005, 0.0137) | 0.0003 | 0.0046 [−0.0056, 0.0182] (−0.0025, 0.0149) | all three |
| P2 | 0.0011 [−0.0032, 0.0028] (−0.0021, 0.0025) | 0.0047 | −0.0036 [−0.0175, 0.0006] (−0.0138, 0.0000) | all three |

**T1** is the one case near the line. Its interval excludes 0 and it beats the length rival, but the figure is
under the 0.01 floor the planner set before the run. So T1 reads "no line-up shown".

**Boundary check:** the row's synthetic case has a new topic at every boundary and no position signal. The check
holds for `local`: the deciding intervals include 0, T1 [−0.0025, 0.0084] and P1 [−0.068, 0.085]. So T1 and P1
are read from `local`, and a pass would have needed the confined variant to reproduce it. No `local` pass arose,
so the confined variant changed no reading.

## Beside, deciding nothing

Cluster figure with its 98.75 % interval. **pass** marks a configuration with no kill.

| Configuration | T1 | T2 | P1 | P2 |
| --- | --- | --- | --- | --- |
| `local`, k = 16 | 0.0099 [0.0060, 0.0130] | 0.0024 [0.0003, 0.0045] | 0.0058 [−0.0019, 0.0127] | 0.0011 [−0.0055, 0.0064] |
| `document`, k = 8 | 0.0067 [0.0043, 0.0093] | 0.0021 [0.0006, 0.0053] | 0.0044 [−0.0008, 0.0125] | **0.0533 [0.0257, 0.0950], pass** |
| `document`, k = 16 | 0.0090 [0.0060, 0.0124] | 0.0034 [0.0018, 0.0071] | 0.0093 [0.0011, 0.0202] | **0.0546 [0.0168, 0.1068], pass** |
| raw, k = 8 | 0.0029 [0.0004, 0.0052] | 0.0014 [0.0006, 0.0031] | 0.0001 [−0.0042, 0.0073] | 0.0292 [0.0073, 0.0649] |
| raw, k = 16 | 0.0039 [0.0016, 0.0070] | 0.0021 [0.0009, 0.0048] | −0.0014 [−0.0071, 0.0074] | **0.0313 [0.0108, 0.0739], pass** |
| confined, k = 8 | 0.0055 [0.0025, 0.0090] | — | 0.0056 [−0.0016, 0.0120] | — |
| confined, k = 16 | **0.0111 [0.0068, 0.0150], pass** | — | 0.0089 [−0.0019, 0.0193] | — |

- **P2 under `document` and raw.** The third of the document a paragraph falls in shows up, beating the rival:
  `document`, k = 8, difference 0.0486 [0.0209, 0.0912]. Under `local` it vanishes. The row names the reason this
  can happen: the shuffles do not remove slow drift of topic inside a document, so a removal that leaves drift in
  place can pass P2 on drift. These configurations decide nothing.
- **T1 at k = 16 (confined).** It clears the floor: 0.0111, difference 0.0105 [0.0060, 0.0136]. But k = 16 decides
  nothing.

## Limits

- One split and one seed.
- k = 8 and the 0.01 floor were set by the planner before the run.
- Position only. There is no section type: the mixed corpus has none.
- Length is the only rival.
- No one has read the clusters. The nearest ids are stored privately for a later, audited read.
- No LLM was used, but the vectors are BGE-M3.
- `local` removal treats a paragraph's edge sentences differently (see the boundary check above).
- The shuffles leave slow drift of topic inside a section or document, so T2 and P2 can pass on drift.

## Deviations and choices

There were no deviations: one run, no code change after it. The file's docstring lists the choices made where the
row is silent, fixed before the run:

- `document` removes the mean of all population units in the document, the unit itself included.
- All variants are scaled to unit length, and the k-means is spherical.
- Length-bin edges are `inverted_cdf` quantiles, and a length equal to an edge goes to the lower bin.
- Shuffles are drawn per target in the order T1, T2, P1, P2 from one generator, before any unit is dropped.
- The boundary check is a fixed synthetic case: 24 documents, 32 dimensions, run inside the same command.
