# ZP-01 part 1: counts (R313/A132)

Counts only, machine-computed by `experiments/zone_probe.py` at commit a4ab5d0 (`count` and
`freeze --counts-only` on the draft record `experiments/preregistration/zone_probe.draft.json`). No provider call,
no label, nothing written under the output folder. No expert or LLM judgment enters these figures. Parts 2 and 3
add their figures here after the record is promoted (D-034).

## Population

Source paragraphs of the MV-12 membership with 3 or more frame sentences that pass D-047's filter, outside the
90 sections MV-10 and MV-16 spent.

| Step | Paragraphs |
| --- | ---: |
| mapped paragraphs | 15,433 |
| under 3 frame sentences | 9,295 |
| in spent sections (3 or more sentences) | 280 |
| failing D-047's filter | 1,702 |
| **population** | **4,156** |

They lie in 1,464 sections of 65 documents. By kind: engineering 1,849, top10 994, social-science 496, computing 447,
physics 199, biology 102, essays 69. Uncapped, the three largest documents hold 35.4 % of the population; the
largest holds 733 paragraphs.

## Draw, cap and halves

- Per-document cap **125**: the smallest cap (in steps of 5) at which the seeded draw reaches the 2,500 target
  (cap 100 draws 2,327; cap 120 draws 2,497).
- Drawn: 2,500 paragraphs in 837 whole sections from 65 documents. The largest document gives 5.0 % and the
  three largest 15.0 %; 7 documents are at the cap. No section is larger than the cap.
- Halves (documents dealt before the draw): 33 and 32 documents; 1,246 and 1,254 drawn paragraphs.
- Drawn by kind (half 0 / half 1): engineering 412 / 454, social-science 237 / 246, computing 223 / 214,
  top10 186 / 173, physics 101 / 84, biology 52 / 49, essays 35 / 34.
- Expected agreed labels: about 1,569 (2,500 × 0.913 both answered × 0.6875 raw agreement, both from MV-16).
  That is a thin margin over the kill's 1,500.

## Window and calls

- Sections over the 40-frame-sentence window: 174 of the population's 1,464, and 122 of the 837 drawn. Drawn
  sections are shown in 1,006 windows that hold a drawn paragraph.
- Planned first attempts: 2,041 (MiniMax 1,033, DeepSeek 1,006, smoke 2). Call cap 2,453 (adds 20 % retries and
  4 smoke retries).
