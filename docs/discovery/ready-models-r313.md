# Ready public models against stored labels: what is frozen (R313, MV-48, step 1)

2026-12-14. LLM-built, unreviewed. No prediction on our sentences exists yet, so there is no figure here.
The planner does not open this page before MV-42 is frozen, nor does any session that runs or judges MV-41
before its seal, nor the session that draws up MV-42's baselines.

## What will be tested

One ready hedge detector, on 600 stored sentences, against two language models' answers to "Is the statement of
the sentence hedged?". No tagger of sentence roles is tested: the study
([prior-schemes-r313.md](../research/prior-schemes-r313.md), section 5) finds no licence stated for any of them.

## The model

[jeniakim/hedgehog](https://huggingface.co/jeniakim/hedgehog), revision `d3a64a1c24dc`. Licence: MIT,
as its card states; its training data, the Szeged Uncertainty Corpus, is CC BY-SA. It gives each word one of five
classes. No threshold is published, so a word has the class with the highest output.

The files were fetched once, without anything of ours being sent, and are pinned by sha256 in the record. None of
the publisher's code is run; its library was read to build the input the same way. On a card the model gives back
the published example, and on all 600 sentences the word pieces equal those of the `transformers` library.

Left out:

| Model | Why |
| --- | --- |
| gubartz/cls_scibert_pubmed_rct | tagger of roles; the study finds no licence stated |
| typeof/distilbert_base_uncased_csabstruct | tagger of roles; the study finds no licence stated |
| titipata/detecting-scientific-claim | has a tagger of roles; the study finds no licence stated |
| ChrisLiewJY/BERTweet-Hedge | MIT, but the row takes one hedge detector and this one was made for social media |

## The labels

EP-45's question *hedged*. Its freeze names both readers: M (MiniMax-M3) and D (deepseek-v4-flash).

| Count | Sentences |
| --- | --- |
| All | 600, from 60 documents |
| With / without a word of our hedge word list | 300 / 300 |
| Both readers answered yes or no (the sentences scored) | 590, from 60 documents |
| Cut at the publisher's 128 word pieces | 4 (82 of 16,410 words not read) |

EP-48 and EP-52 asked the same question, but only of sentences without a listed hedge word.

## The crosswalk

A sentence counts as hedged if any word has a class marked *hedged* below.

| Class | Published meaning | Stands for | Reason |
| --- | --- | --- | --- |
| C | certain: not a cue of uncertainty | none | the card gives it to every word that is no cue |
| D | doxastic: the proposition expresses beliefs and hypotheses | hedged | a statement given as a belief or a hypothesis limits the writer's commitment, which our definition counts as hedged |
| E | epistemic: possible, but its truth cannot be decided at the moment | hedged | the writer signals uncertainty; the published example word is one of our definition's own |
| I | investigation: its truth is in the process of being determined | none | "examined" asserts plainly that something was looked into; the writer signals no uncertainty |
| N | condition: true or false depending on another proposition | none | a conditional is asserted plainly; it says on what something depends, not that the writer is unsure |

Our definition: "yes: the writer signals uncertainty or limits their commitment (perhaps, may, seems, likely, suggests). no: it is asserted plainly, without such a signal, or there is no statement."

## What to keep in mind when reading the result

- Half the sentences were drawn because they hold a listed hedge word. The kappas that decide are not corpus rates;
  the same figures weighted back to the corpus are given beside them and decide nothing.
- The labels are two language models' and no person's.
- The lane had seen published counts of yes and no for this question, in
  [probe-gate-design-r313.md](probe-gate-design-r313.md), before it froze the crosswalk. It had seen no prediction.

## How to run step 2

After the record is merged, from a checkout of that main:

```sh
git fetch origin
/work/gpuqueue/bin/gq run -c gpu.3090#0 -e 5m -n "embed-write MV-48 predict" -- env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write-train/venv/bin/python -m experiments.ready_models predict
/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-48 read" -- env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 /work/embed-write/.venv/bin/python -m experiments.ready_models read
```

`predict` prints counts only. `read` runs once and writes `output/moves/mv48-r313/results.json` (private). The D-023
audit comes before its reading is reported.
