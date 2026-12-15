# Ready public models against stored labels (R313, MV-48)

2026-12-14. LLM-built. Step 1 froze the test (PR #1370, reviewed and merged before any prediction); step 2 ran it.
**Audited (D-023, issuecomment-7693116394 on PR #1372, LLM-built): 45 stored values recomputed, 0 differ.** Its notes
are under "What to keep in mind when reading the result".
The planner does not open this page before MV-42 is frozen, nor does any session that runs or judges MV-41
before its seal, nor the session that draws up MV-42's baselines.

## Result (step 2, audited)

Label *hedged*, reading (1), word for word: **"already does well on the old label"**, "against labels of two language
models under the old scheme; no expert or operator judgment".

Cohen's kappa, yes or no, on the 590 sentences from 60 documents that both readers answered. The reference is stored
labels of two language models. Intervals are 95 %, drawn by whole documents (2,000 draws, none left out).

| Pair | Kappa that decides | Interval | Weighted to the corpus, decides nothing | Interval |
| --- | --- | --- | --- | --- |
| Model with M | 0.829 | 0.766 to 0.888 | 0.677 | 0.555 to 0.803 |
| Model with D | 0.817 | 0.764 to 0.869 | 0.767 | 0.659 to 0.865 |
| M with D | 0.844 | 0.783 to 0.892 | 0.705 | 0.589 to 0.809 |

How the bars were met: the model's kappa must be at least 0.60 with each reader, and at least kappa(M, D) minus 0.05,
which is 0.794. Both kappas are above both bars. The lower one is 0.023 above the second bar.

Half of the sentences were drawn for holding a word of the project's hedge word list, so the deciding kappas are not
corpus rates. Weighted back to the corpus all three kappas are lower and their intervals wider.

| Sentences: the model's answer, then the reader's | M | D |
| --- | --- | --- |
| yes, yes | 300 | 278 |
| yes, no | 13 | 35 |
| no, yes | 37 | 19 |
| no, no | 240 | 258 |

The row asks for recall, precision and one kappa over all labels only for a tagger of roles. None was tested.

This replaces and skips nothing: MV-42's own baselines decide under the new scheme.

## What ran

From main at `1ee2d5a`, module and freeze as the record names them. Each stage ran once.

| Stage | Lease | Claim | Exit code | Printed counts |
| --- | --- | --- | --- | --- |
| `predict` | 9770a2216c | `gpu.3090#0`, `cpu:4` | 0 | 600 sentences, 16,328 words read, 0 sentences without a class |
| `read` | 2ca51757f4 | `cpu:4` | 0 | the figures above |

Math threads were capped at 4 in both. The words read are the 16,410 of the sentences less the 82 cut. No request went
to a language model. The private files are in `output/moves/mv48-r313/`:

- `freeze.json`, sha256 `019cd1dcc1b3e3b7e0e4a7e7a129af747637f511dc85ca10c96e87ee48c71486`
- `predictions.json`, sha256 `db5c59f34f7c29b154d34182fbe392421e218e4ef4a1bbde81d6a6ec437ef951`
- `results.json`, sha256 `082c3477fc0d40482b994b514ed96b37e9594edb6dd35538f319228dbe71fe59`

## What was tested

One ready hedge detector, on 600 stored sentences, against two language models' answers to "Is the statement of
the sentence hedged?". No tagger of sentence roles was tested: the study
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
- The labels are two language models' and no person's. They were made under the old scheme, and the question is whether
  a sentence is hedged in EP-45's wording, not in a later scheme's.
- The crosswalk is narrower than the model's card and the study, which call all four cue classes hedges. Here only D and
  E stand for *hedged*; I and N stand for none. This was the lane's choice in step 1, before any model output on our
  sentences, and no other crosswalk was tried.
- From the audit: with all four cue classes counted as hedged, as the card reads them, the second bar fails (kappa
  0.792 with M, 0.749 with D) and the label would read (3). The reading holds for the frozen crosswalk only.
- From the audit: holding a listed hedge word alone has kappa 0.81 with each reader on these sentences, so "does well"
  is no evidence that the model beats the project's own word list.
- From the audit: both bars hold in 78 % of the 2,000 draws. The reading is right by the rule and not a firm one.
- The model was trained partly on a corpus whose cue words overlap with such word lists.
- The lane had seen published counts of yes and no for this question, in
  [probe-gate-design-r313.md](probe-gate-design-r313.md), before it froze the crosswalk. It had seen no prediction.
