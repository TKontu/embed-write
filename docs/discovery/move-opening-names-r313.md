# SQ-07 · Which moves open sections more or less often than their later paragraphs?

R313/A272, 2026-12-13. **Status:** audited; the D-023 strong-model audit passes with notes, 0 material (PR #1308, issuecomment-7669839972; LLM-built audit, no person judged a label). Its notes are at the end.

**Reading (5)**

> cannot tell at this size
>
> on labels of two language models, 123 sections of 32 documents, no expert or operator judgment; the readers saw the heading and where the section starts

Both readers answered every opening and every later start. For *orient*, M's F was 0.0997741644, just below the frozen 0.10 floor. D's F was 0.1166311782 and its upper interval end was 0.2011103607, outside the strict 0.20 equivalence bound. For *describe*, M cleared the 0.10 floor with a positive lower bound, while D’s F was 0.04099. No move met the joint rule in either direction. The row prescribes no further opening row from this reading.

## Main figure

M is MiniMax-M3 and D is deepseek-v4-flash. Each labelled the same 123 openings and 506 later paragraph starts under the existing inventory. A section contributes its opening indicator minus the share of its answered later starts bearing the move. F weights each retained section equally. Intervals below are linear 95% percentiles of 2,000 document resamples with their sections, fresh seed 20261219 per reader and one matrix across the eight moves. The decision used unrounded figures.

| Move | M | D |
| --- | ---: | ---: |
| apparatus | -0.01558 [-0.03728, 0.00504] | -0.00759 [-0.03023, 0.01345] |
| orient | 0.09977 [0.02632, 0.19157] | 0.11663 [0.04062, 0.20111] |
| describe | 0.11928 [0.02497, 0.19549] | 0.04099 [-0.05730, 0.12240] |
| explain | -0.06753 [-0.11557, -0.02109] | -0.05119 [-0.07924, -0.02128] |
| report | -0.03587 [-0.09562, 0.02997] | -0.00385 [-0.07353, 0.06731] |
| support | -0.02408 [-0.04350, -0.00775] | -0.03009 [-0.04454, -0.01652] |
| qualify | -0.02470 [-0.04434, -0.00694] | -0.02795 [-0.05331, -0.00419] |
| conclude | -0.05564 [-0.09210, -0.01692] | -0.05321 [-0.09784, -0.00426] |

## Population

The first source paragraph must begin with a frame sentence, and at least one later paragraph must also qualify. In MV-28 a qualifying paragraph must have at least two frame sentences. The two draws share no section. None overlaps MV-20’s draw, SQ-06’s draw or SQ-06’s neighbours.

| Source | Drawn sections | First paragraph fails | No qualifying later start | Kept sections | Documents kept | Later starts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MV-27 | 76 | 9 | 1 | 66 | 21 | 309 |
| MV-28 | 88 | 30 | 1 | 57 | 31 | 197 |

Together these are 32 distinct documents. Per reader, 0/123 openings and 0/506 later starts were unanswered and 0 sections were left out for missing labels. The six required private input digests matched their source records. Every frozen job had one outcome.

## Beside the reading, deciding nothing

### MV-27 and MV-28 separately

**MV-27, arm O.** Both readers retained 66 sections from 21 documents with 309 later starts. Each answered every position.

| Move | M | D |
| --- | ---: | ---: |
| apparatus | -0.01591 [-0.04427, 0.01789] | -0.00606 [-0.04463, 0.03705] |
| orient | 0.06221 [-0.01021, 0.15948] | 0.11382 [0.02410, 0.21815] |
| describe | 0.15516 [0.04341, 0.26088] | 0.03591 [-0.08154, 0.14223] |
| explain | -0.07845 [-0.15450, 0.00723] | -0.06618 [-0.12049, -0.01498] |
| report | 0.00844 [-0.10278, 0.12605] | 0.06115 [-0.04676, 0.17451] |
| support | -0.02670 [-0.05504, -0.00251] | -0.03663 [-0.05473, -0.01658] |
| qualify | -0.02483 [-0.04153, -0.01128] | -0.01319 [-0.04239, 0.01861] |
| conclude | -0.09183 [-0.14934, -0.04371] | -0.08882 [-0.15618, -0.03426] |

**MV-28, arm S.** Both readers retained 57 sections from 31 documents with 197 later starts. Each answered every position.

| Move | M | D |
| --- | ---: | ---: |
| apparatus | -0.01520 [-0.04586, 0.00000] | -0.00936 [-0.02500, 0.00000] |
| orient | 0.14327 [0.02365, 0.27572] | 0.11988 [0.01452, 0.23336] |
| describe | 0.07774 [-0.10396, 0.23715] | 0.04687 [-0.11389, 0.20206] |
| explain | -0.05489 [-0.10318, -0.00913] | -0.03383 [-0.07554, 0.02161] |
| report | -0.08718 [-0.17203, 0.00814] | -0.07911 [-0.19500, 0.03152] |
| support | -0.02105 [-0.05198, 0.00000] | -0.02251 [-0.04942, -0.00370] |
| qualify | -0.02456 [-0.06642, 0.02446] | -0.04503 [-0.08306, -0.00503] |
| conclude | -0.01374 [-0.05381, 0.03890] | -0.01199 [-0.07143, 0.06453] |

### SQ-06 with the opening seen and hidden

All 65 drawn sections had a qualifying later paragraph. Each display has the same 65 openings and 350 later starts from 31 documents. L is the local Qwen reader (c0.qwen4-35b-a3b-iq4) and D is deepseek-v4-flash. Each answered every position, so both readers retained all sections in both displays. The hidden display places the opening in running text and omits the heading. In one of the 65 sections the neighbour’s final paragraph repeated the heading, as the SQ-06 audit records. All 65 sections enter this descriptive figure. The neighbour’s lead sentences are excluded.

**Seen**

| Move | L | D |
| --- | ---: | ---: |
| apparatus | -0.03061 [-0.07377, 0.01666] | 0.00492 [-0.05274, 0.07467] |
| orient | 0.31132 [0.17756, 0.43868] | 0.07660 [-0.03735, 0.20171] |
| describe | 0.02906 [-0.12430, 0.18963] | 0.09314 [-0.05408, 0.22763] |
| explain | -0.03706 [-0.06557, -0.01344] | -0.08057 [-0.13404, -0.04031] |
| report | -0.07576 [-0.13734, -0.00588] | 0.02182 [-0.09004, 0.14381] |
| support | -0.03698 [-0.07859, 0.01175] | -0.01575 [-0.04870, 0.02297] |
| qualify | -0.02024 [-0.05103, 0.02108] | -0.02460 [-0.04053, -0.01101] |
| conclude | -0.12819 [-0.21523, -0.02960] | -0.06480 [-0.14125, 0.02843] |

**Hidden**

| Move | L | D |
| --- | ---: | ---: |
| apparatus | -0.02655 [-0.08274, 0.03517] | -0.04100 [-0.09649, 0.01496] |
| orient | 0.21464 [0.07309, 0.36172] | 0.09151 [-0.02052, 0.21956] |
| describe | 0.05808 [-0.09541, 0.21027] | 0.21848 [0.06232, 0.35995] |
| explain | -0.03747 [-0.06999, -0.01173] | -0.07977 [-0.13271, -0.03864] |
| report | -0.07851 [-0.14724, 0.00240] | -0.05005 [-0.14712, 0.04882] |
| support | -0.06578 [-0.10066, -0.03316] | -0.05236 [-0.08064, -0.02690] |
| qualify | 0.01434 [-0.03209, 0.06780] | -0.02332 [-0.05720, 0.02065] |
| conclude | -0.06722 [-0.15062, 0.02658] | -0.06334 [-0.13425, 0.01868] |

The main rule named zero moves. Consequently there are zero named-move sign comparisons in either SQ-06 display and zero named-move figures with a document left out.

### Shares at the opening and later starts

Each cell is the share among all answered positions of that kind for that reader. Denominators are 123 openings and 506 later starts. Both readers’ shares include *other*. The main F above averages within-section contrasts.

| Move | M opening | M later | D opening | D later |
| --- | ---: | ---: | ---: | ---: |
| apparatus | 0.00813 | 0.02174 | 0.01626 | 0.02372 |
| orient | 0.21951 | 0.11660 | 0.25203 | 0.14229 |
| describe | 0.43902 | 0.31225 | 0.40650 | 0.37154 |
| explain | 0.02439 | 0.09289 | 0.01626 | 0.06522 |
| report | 0.26829 | 0.31028 | 0.23577 | 0.23320 |
| support | 0.00000 | 0.01976 | 0.00000 | 0.02964 |
| qualify | 0.00813 | 0.03557 | 0.01626 | 0.04348 |
| conclude | 0.02439 | 0.08300 | 0.04065 | 0.09091 |
| other | 0.00813 | 0.00791 | 0.01626 | 0.00000 |

M and D gave the same move to 100 of 123 jointly answered openings (raw agreement 0.81301).

## Limits

No person judged a label. The move names are the readers’ own, and L, D and M differ on orient versus describe. The deciding readers saw each heading and start, so an opening name may partly reflect expectation. The SQ-06 display comparison can weaken that explanation but cannot remove it.

In MV-27 the opening always stood first in its list. Only 52 of 309 later starts for M and 23 of 309 for D stood first, so list position may contribute to F. In MV-28 each asked paragraph was its own request and every start stood first. Only paragraphs with at least two frame sentences were asked there. Both sources cover frame sentences only.

Document kinds are pooled across 32 documents. Other sections of some documents had been read before. The test tries eight moves with no multiplicity correction beyond requiring both readers and the 0.10 floor. A difference would describe a habit of this corpus. It would establish no rule of good writing.

## Run provenance

The executor committed the reader and tests before examining any stored MV-27 or MV-28 labels by position. The single read ran at the clean commit below under the four-CPU lease with OpenBLAS, OpenMP and MKL capped at four threads. NumPy was 2.5.5. The module’s command line is its caller. The run made zero model requests.

```
read_commit=e9be9c7d6191810bbd7d26e4ab1e0b3b92c2d3e3
lease=cf963f9b0e
module_sha256=979c41f13bddbf5a47fb5be73be26f5bda379ee0f7be56de98791d7eca49fb4e
private_results=/work/embed-write/output/moves/sq07-r313/results.json
results_sha256=c77cdd12ced2b54494eb8d5b1904f9b17b72f627e30d4f6021da7bf6962dfa80
```

## Notes from the audit

Post hoc and deciding nothing; the reading and every figure above stand as read.

- For *orient* both readers' intervals lie above zero; M's point figure (2209/22140 = 0.09977) is 0.0002 under the floor that was frozen before the read. The floor is not moved.
- The reading is close to others. With one document left out, M's *orient* figure is at or above 0.10 in 17 of 32 cases (0.086 to 0.114), D's in all 32. D's *orient* upper end (0.2011) is the only interval end outside the bar of reading (4); over 200 other seeds it is below 0.20 in 70 %. Readings (4) and (5) have the same consequence.
- The share table's pooled differences for *orient* (0.103 for M, 0.110 for D) pass 0.10 but are not the frozen figure, which weighs each section equally.
- The pooled figure mixes two ways of asking. M's *orient* figure is 0.062 on MV-27's sections and 0.143 on MV-28's (D 0.114 and 0.120), so it is lower where a place at the head of the list should favour the opening.
