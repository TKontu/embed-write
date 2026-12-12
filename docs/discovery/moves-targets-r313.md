# MV-20 target display, step 1

R313/A223 froze 40 sections from 40 documents, containing 926 sentences. The eligible pool contained 918 sections from 48 documents and 18,127 sentences after removing all MV-10 and MV-16 development, main and re-read sections. Seed 10301 selects documents and then one section from each. MiniMax re-reads the first ten. The private directory contains the freeze alone.

## Planned requests

| Reader and display | Main jobs | Re-read jobs | Smoke jobs | First attempts | Cap including retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| MiniMax and DeepSeek, target list | 200 + 113 | 57 | 1 + 1 | 372 | 600 shared |
| Local reader, target list | 200 | 0 | 1 | 201 | 450 |
| Local reader, inline control | 200 | 0 | 0 | 200 | 450 |

The caps leave room for 228, 249 and 250 additional sends, respectively. A cap with pending work pauses the run for a planner decision. Smoke also has its own ceiling of six cloud requests and two local requests.

## Frozen reading

Each pair uses its own jointly answered sentences, with 2,000 document resamples for all positions, positions 0–4 and positions 5 onward. L–M and L–D decide. Both readers must leave at most 0.10 unanswered to be steady. An early-minus-late kappa of at most 0.10 counts as located. The ordered readings are:

1. No steady pair gives “the readers do not answer steadily.”
2. If no steady pair clears the agreement bar and none is located, “the display still loses targets.”
3. A steady pair with all-position kappa ≥ 0.55 and lower interval end ≥ 0.40 gives “sentence moves hold in section context.” The higher holding pair goes to MV-16’s heading, document and EP-52 comparison. A surviving rival sends the choice to the operator. Beating all three leads to MV-22.
4. If every steady pair has kappa < 0.40, “sentence moves do not hold in section context.” This triggers the pivot to paragraph zones as description.
5. The remaining cases give “cannot tell at this size” and lead to MV-21.

Undefined kappas meet no bar. Readings 1 and 2 can use the single instrument repair on fresh sections. D-078 limits the work to two reading attempts and one instrument repair in total. The confirmed record carries the full pivot conditions and limits. LLM-built agreement measures steadiness. No expert or operator has judged a move in this experiment.

## Executor choices fixed before labels

- The new context uses the normalized source paragraphs, including context-only paragraphs and their breaks. A frame sentence spanning a paragraph boundary appears in full in the target list. The old control uses MV-18’s renderer unchanged. Prompt digests concatenate UTF-8 prompts in arm order with an eight-byte big-endian byte length before each.
- Smoke uses the first chunk of the first MV-16 development section for L, M and D, in that order. Each must return a complete parse before a main pass can start. Smoke debits the new-display local and shared cloud caps. Only transport or parsing faults can justify a new reviewed smoke freeze.
- A single process holds the output-directory lock. Within the cloud pass, M precedes D and then the M re-read. Jobs follow draw and chunk order. Each journaled send counts toward its cap, including an interrupted send. A restart resumes the same job and parsing attempt when the journal has no reply for that send. Three malformed or length-cut replies mark the whole chunk unanswered.
- The MV-19 client checks the card before each local chat. An unreadable card check stops before a chat is counted. A chat transport failure counts one send and pauses the stage as waiting.
- A cloud transport loss retries the same job after 2 seconds, then 4 seconds. A third consecutive loss in the same start pauses the stage as waiting and names the failure kind, HTTP status and provider code. An HTTP 200 body without choices carries a provider error such as a rate limit or quota, not a reply, and counts as a transport loss. Receiving a reply resets the backoff. HTTP 401 or 403 stops immediately as `refused: credential`.
- An exact tie between holding pairs selects L–M. All undefeated rivals are named. The rival comparison applies MV-16’s fold rule and seed to the 40 new documents and uses MV-16’s bootstrap seed and paired difference rule. Its probe is unused.
- Each descriptive interval uses the same fresh pair-and-scope seed as the main figures. The control **drop** uses paired resamples of the union of documents with jointly answered control and DeepSeek labels, omitting a resample if either position kappa is undefined. Intervals include both endpoints. An undefined point or interval end is stored as JSON null.
- Chunk indices are zero-based for each member of each pair. Per-move kappas use one move against the rest. Shares use each reader’s own answered sentences. The duplicate-text count includes every frame occurrence with another identical normalized frame text in that section. The MV-09 exclusion removes individual sentences from all three original draws.

## Freeze evidence

The confirmed record holds the full input, module and per-arm prompt digests. The module is called only by its analysis CLI. Source text stays in the drawn and smoke views. The reused population loader streams the frame and retains corpus-wide membership identifiers and sizes. Peak memory during the future reading remains unmeasured.

```
freeze_sha256=5337840e007c52b1db9287726f12a4eb3d7b3363d87ac2df03be8ae714098b83
module_sha256=7cec8a46a2200417bfaf30fd824ff29fee052485e2223facf4f54f577ba402f7
```

Each of the two replacement freezes matches the one before it in every field except the module hash. The targeted suite passed 44 tests on invented data and fakes, comprising 27 MV-20 tests, 13 MV-18 reader tests and 4 MV-19 reader tests.

The only real-data stage exercised was the offline freeze. Smoke, cloud, local, control and read await independent strong-model review and merge under D-014, D-019 option B and D-034. D-023 requires a further strong-model audit before reporting the reading.

## The run (step 2)

R313/A224 ran the frozen passes and the reading on 2026-12-12. **Audited (D-023, an LLM auditor on the strong model): pass with notes, 0 material; the notes are at the end of this section.** Basis: LLM-on-LLM agreement on 926 sentences of 40 sections from 40 documents. No expert and no operator judged anything. L is the local reader `c0.qwen4-35b-a3b-iq4`, M is MiniMax-M3 read with thinking off, D is `deepseek-v4-flash`. Figures are rounded to three places; the reading comes from the unrounded ones.

**The reading, verbatim from `results.json`** (the module itself prints only `reading` and `consequence`)

```
reading=sentence moves hold in section context
holding_pair=LD
consequence=MV-22
next_step=MV-22
```

Unanswered share of the 926 sentences: L 0.001, M 0.000, D 0.000.

| Pair | Positions | κ | 95% interval | Resamples left out | Sentences | Documents |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| L, M | all | 0.583 | [0.543, 0.622] | 0 | 925 | 40 |
| L, M | 0 to 4 | 0.553 | [0.451, 0.650] | 0 | 200 | 40 |
| L, M | 5 and later | 0.590 | [0.550, 0.628] | 0 | 725 | 40 |
| L, D | all | 0.653 | [0.613, 0.688] | 0 | 925 | 40 |
| L, D | 0 to 4 | 0.636 | [0.546, 0.719] | 0 | 200 | 40 |
| L, D | 5 and later | 0.656 | [0.614, 0.693] | 0 | 725 | 40 |
| M, D | all | 0.680 | [0.640, 0.717] | 0 | 926 | 40 |
| M, D | 0 to 4 | 0.645 | [0.537, 0.743] | 0 | 200 | 40 |
| M, D | 5 and later | 0.688 | [0.651, 0.725] | 0 | 726 | 40 |

Both deciding pairs are steady. Both are located: κ at positions 0 to 4 minus κ at 5 and later is -0.037 for (L, M) and -0.020 for (L, D), against a bar of at most 0.10. Both meet the bar of reading (3), and the module takes the pair with the higher κ, (L, D), to the rival comparison.

**Rival comparison.** It uses the 658 sentences on which L and D agree. "Beaten" means the reader κ minus the rival κ is above 0 with its interval's lower end above 0.

| Rival | Rival κ | Reader minus rival | 95% interval | Beaten |
| --- | ---: | ---: | --- | --- |
| heading | 0.193 | 0.460 | [0.375, 0.561] | yes |
| document | 0.193 | 0.460 | [0.375, 0.561] | yes |
| EP-52 | 0.177 | 0.475 | [0.410, 0.546] | yes |

All 926 sentences had EP-52 scores. The draw holds one section per document, so the heading and document rivals are the same predictor here and count as one comparison, not two.

**Beside, deciding nothing**

- Control arm (L with the old display) against D: κ 0.559 [0.467, 0.650] on 200 sentences at positions 0 to 4, and 0.287 [0.213, 0.358] on 688 at 5 and later. The drop is 0.272 [0.159, 0.392] with 0 resamples left out; the row expected about 0.18. The interval excludes 0, so the row's sentence that the review's finding did not replicate does not apply.
- M against its re-read: κ 0.764 [0.683, 0.832] on 257 sentences from 10 documents.
- By chunk index, range of κ over chunks with at least 10 documents (a filter the row does not name; it leaves out chunk index 7: 9 sentences, κ 0.429 for (L, M) and 0.446 for (L, D); 10 sentences, κ 0.718 for (M, D) by M's chunks): (L, M) by L's chunks 0.486 to 0.698; (L, M) by M's chunks 0.486 to 0.698; (L, D) by L's chunks 0.551 to 0.832; (L, D) by D's chunks 0.564 to 0.758; (M, D) by M's chunks 0.545 to 0.764; (M, D) by D's chunks 0.571 to 0.761.
- Without the sentences MV-09 drew, all positions: (L, M) 0.586 [0.545, 0.629] on 856; (L, D) 0.652 [0.612, 0.688] on 856; (M, D) 0.682 [0.638, 0.723] on 857 sentences.
- Sentences whose text occurs more than once in their section: 0.

κ per move is that move against the rest. Shares are of each reader's answered sentences.

| Move | κ L, M | κ L, D | κ M, D | Share L | Share M | Share D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| apparatus | 0.835 | 0.733 | 0.798 | 0.040 | 0.042 | 0.036 |
| orient | 0.636 | 0.630 | 0.752 | 0.106 | 0.069 | 0.077 |
| describe | 0.611 | 0.661 | 0.670 | 0.262 | 0.255 | 0.314 |
| explain | 0.483 | 0.609 | 0.629 | 0.071 | 0.136 | 0.113 |
| report | 0.564 | 0.694 | 0.686 | 0.182 | 0.269 | 0.199 |
| support | 0.497 | 0.639 | 0.674 | 0.098 | 0.049 | 0.064 |
| qualify | 0.593 | 0.584 | 0.678 | 0.067 | 0.042 | 0.064 |
| conclude | 0.596 | 0.671 | 0.703 | 0.172 | 0.125 | 0.129 |
| other | 0.140 | -0.003 | 0.111 | 0.002 | 0.013 | 0.005 |

**Requests.** No cap was reached and no pass stopped as waiting. The cloud arms used 372 of 600, the local arm 203 of 450 with its smoke request, and the control 218 of 450.

| Arm | Requests | Attempts | Failed jobs | Length cuts |
| --- | ---: | ---: | ---: | ---: |
| smoke L | 1 | 1 | 0 | 0 |
| smoke M | 1 | 1 | 0 | 0 |
| smoke D | 1 | 1 | 0 | 0 |
| M | 200 | 200 | 0 | 0 |
| D | 113 | 113 | 0 | 0 |
| M re-read | 57 | 57 | 0 | 0 |
| L | 202 | 202 | 1 | 0 |
| control | 218 | 218 | 9 | 6 |

**Starts** (UTC, 2026-12-12). Each pass completed on its first start.

| Stage | Invoked | Lease granted | Ended | Lease | Exit |
| --- | --- | --- | --- | --- | ---: |
| smoke | 07:37:16 | 07:56:16 | 07:56:32 | `c95c2449d3` | 0 |
| cloud | 07:56:38 | none needed | 08:05:46 | none | 0 |
| local | 08:05:49 | 08:05:50 | 08:08:22 | `660dd51804` | 0 |
| control | 08:08:28 | 08:08:29 | 08:39:43 | `94215dd533` | 0 |
| read, start 1 | 08:39:51 | 09:03:12 | 12:37:27 | `bee953ff5e` | stopped by the lane |
| read, start 2 | 12:37:32 | held | 12:45:04 | `bee953ff5e` | 0 |

**`read` was started twice and gave one result.** Start 1 set no thread cap and ran 20 OpenBLAS threads on a loaded machine for 3 h 57 min. The lane took a `cpu:8` lease 20 minutes in, granted 23 minutes in, and lowered the process's priority. Timed on random data, one probe fit of the same width took 37 to 140 s without a cap and 0.3 to 1.1 s with 4 threads (on more rows), against about 1,840 fits in the EP-52 rival. The lane then stopped start 1 (exit 241; its log holds one memory figure). It had written no result and printed no figure; the lane had inferred from the running code path that the rival comparison, which only reading (3) reaches, was under way. Start 2 ran the same frozen command on the same freeze and request log with `OPENBLAS_NUM_THREADS=4` (the `OMP` and `MKL` variables were not set; D-081's rule would set all three to the lease's 8. The numpy used links OpenBLAS only, so 4 was the effective cap). D-081, merged while start 1 ran, leaves stopping it to the loop manager or the operator. The lane's checkout predated D-081 and it stopped the process without asking. A thread count can change the last bits of a float; no deciding figure lies that near a bar.

Peak resident memory of `read` start 2 was 298,868 KiB (about 292 MiB).

SHA-256 digests of the private files follow.

```
freeze.json=5337840e007c52b1db9287726f12a4eb3d7b3363d87ac2df03be8ae714098b83
requests.jsonl=42fa5df01ae0d324daaaa38e047abc658c3fb182362b6d9490a0291210df6550
results.json=4fa49d881bf389af5e950d92ed1fdb2add3e70c82740c7095e8c8b97c11c2e5d
```

**Consequence from the frozen row**

> (3) the rival comparison as MV-16's record computes it (`moves_zones.rival_kappas`, the same "not beaten" rule; no call) on the labels agreed by L and the holding cloud reader (the pair with the higher kappa if both hold): if heading, document or EP-52 is not beaten, the record reads "steady, but says no more than <rival>", MV-22 is not run and the choice goes to the operator, otherwise MV-22

**Limits from the frozen row**

> LLM-on-LLM, no expert and no operator judged anything; a pass shows steadiness, not validity; one draw of 40 sections, one per document; two deciding pairs give a positive reading two chances; bars are MV-18's, kept with the post hoc figures in view; MV-09 read some of these sentences in isolation and one of its draws served to write the inventory; MiniMax is read with thinking off; "located" sees a drop after position 4 of any cause and cannot see a target lost evenly over positions.

**What the audit adds** (PR #1225, issuecomment-7652130902; LLM auditor, no expert or operator judgment)

721 stored values were recomputed from the raw log by an implementation written from the row, with 0 mismatches; the EP-52 rival was re-run on the frozen code, not written again. The reading stands. Its limits:

- **It does not show that section context is used or helps.** MV-09 read isolated sentences with the same inventory at κ(M, D) 0.652 [0.612, 0.695]; here κ(M, D) is 0.680. On different sentences (590 there, 926 here), agreement with the target list is at about the level of isolated reading; the two figures are not a paired test.
- Agreement is moderate: the two readers of a pair give the same move on 65 % (L, M), 71 % (L, D) and 74 % (M, D) of sentences. κ is under 0.40 in 6 of 40 documents for (L, M) and in 4 of 40 for (L, D).
- (L, M) clears the 0.55 bar narrowly, its interval holds 0.55; (L, D) clears it with the whole interval, so the reading does not rest on the second chance.
- The rivals show that the labels are more than a section's majority move or four epistemic scores. That is not a test of whether they are right.
- The control compares the old-display L with the new-display D, not the old-display pair of MV-19.
- Some context paragraphs carry a number of the source's own; the audit found agreement not lower there.
- The first `read` ran without a thread cap throughout, and without a granted lease for its first 23 minutes: the packet said `read` needs no lease and named no cap. There is no sign that a figure was seen before the restart, and the restart cannot change the reading.
