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
- A single process holds the output-directory lock. Within the cloud pass, M precedes D and then the M re-read. Jobs follow draw and chunk order, with immediate retries. Each cloud send consumes an attempt. A local transport loss consumes a request, and only a received reply consumes one of the three parsing attempts, as in MV-19. An interrupted final cloud send with no recorded outcome pauses for the planner. A malformed or length-cut chunk gets all missing labels after its final attempt.
- An exact tie between holding pairs selects L–M. All undefeated rivals are named. The MV-16 comparison retains its original document folds, bootstrap seed and difference rule. Its probe is unused.
- Each descriptive interval uses the same fresh pair-and-scope seed as the main figures. The control **drop** uses paired resamples of the union of documents with jointly answered control and DeepSeek labels, omitting a resample if either position kappa is undefined. Intervals include both endpoints. An undefined point or interval end is stored as JSON null.
- Chunk indices are zero-based for each member of each pair. Per-move kappas use one move against the rest. Shares use each reader’s own answered sentences. The duplicate-text count includes every frame occurrence with another identical normalized frame text in that section. The MV-09 exclusion removes individual sentences from all three original draws.

## Freeze evidence

The confirmed record holds the full input, module and per-arm prompt digests. The module is called only by its analysis CLI. Source text stays in the drawn and smoke views. The reused population loader streams the frame and retains corpus-wide membership identifiers and sizes. Peak memory during the future reading remains unmeasured.

```
freeze_sha256=3c049aac634e9ad970059652a85d83dec58f334a8986ba36066b69f3c9e0170a
module_sha256=c4339c274984e5844bef93c9295e021df9b38cb3ef497f608051226afe8fa027
```

The only real-data stage exercised was the offline freeze. The smoke, four passes and analysis await independent strong-model review and merge under D-014, D-019 option B and D-034. D-023 requires a further strong-model audit before reporting the reading.
