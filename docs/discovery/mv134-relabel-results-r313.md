# MV-134 Step 2: both readers read the roles in wording M and `states_own_conclusion`; every label is measured and the new label table stands

- **Outcome, from the stored result:** `status: done`. Both labels are **measured** in both parts. No repair was due, so each `read` and the `score` ran once.
- **The roles hardly change where both readings have one role:** of the 3,736 private sentences with an agreed role before and after, 45 have another role now (1.2 %). On arXiv it is 6 of 1,584, on Gutenberg 0 of 467.
- **What moves is which sentences have one label:** 429 private sentences gain an agreed role and 366 lose theirs. The private table now has 4,165 sentences with one role, 1,815 with a split target and 57 with none; before it was 4,102, 1,838 and 97. In all, the role target of 1,061 of the 6,037 private sentences changed (17.6 %), and of 469 of the 3,360 public ones (14.0 %).
- **The main weakness is the mark's width.** On private text Gemma says yes on 36 % of the sentences, Qwen on 26 %. Of the 868 private sentences where they differ, 748 are a yes from Gemma alone. All 868 enter training as half yes, half no, and count in no evaluation. So MV-135's figures for this mark on private text will come only from the 5,131 sentences on which the two agree.
- **Who judged what:** LLM-built and provisional, two local readers. No person judged a label. Agreement is not correctness. Not a gate pass. It decides nothing about a wording.
- **What follows:** the planner's D-023 audit; then, once a decision says how MV-136 ended (D-162), MV-135 trains on `table-discovery.jsonl`. `table-public.jsonl` is for evaluation only, never training.
- **Run:** lane R313/A628, 2026-12-20, base `2771fd715c30a564069b402866c62021bc88c416`, `$0.00` USD, `test_half` not opened.
- **Frozen by:** `docs/discovery/mv134-relabel-r313.md` and `experiments/preregistration/d159_relabel.json`, sha256 `7eb5d402ecfe87c5762384932754fa9ca30c2d261e7016cb9d9675901b5a60b5`. No frozen file or command was changed. The freeze document says that two marks are open with the operator; D-161 has closed both since: `epistemic_certainty` stays as a fixed word list, `scope_or_limitation` stays out.

**Scopes in every table:** `private` is the discovery part (24 documents). `public` is OOD-01's part (40 documents), which is `arxiv` (30) and `gutenberg` (10) together, as the frozen score gives it. Private and public are never pooled.

## 1. The reading against its bars

Bars for each reader, part and label: answered at least 0.95, answered twice at least 0.95, same answer at least 0.90.

### T1 Reading against the bars

| Part | Label | Reader | Sentences | Answered | Answered share | Read twice | Answered twice | Share answered twice | Same | Same share | End |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| discovery | role | gemma | 6037 | 6016 | 0.9965 | 590 | 590 | 1.0000 | 578 | 0.9797 | measured |
| discovery | role | qwen | 6037 | 5985 | 0.9914 | 590 | 590 | 1.0000 | 581 | 0.9847 | measured |
| discovery | `states_own_conclusion` | gemma | 6037 | 5999 | 0.9937 | 590 | 585 | 0.9915 | 580 | 0.9915 | measured |
| discovery | `states_own_conclusion` | qwen | 6037 | 6032 | 0.9992 | 590 | 588 | 0.9966 | 588 | 1.0000 | measured |
| public | role | gemma | 3360 | 3360 | 1.0000 | 353 | 353 | 1.0000 | 348 | 0.9858 | measured |
| public | role | qwen | 3360 | 3355 | 0.9985 | 353 | 353 | 1.0000 | 353 | 1.0000 | measured |
| public | `states_own_conclusion` | gemma | 3360 | 3352 | 0.9976 | 353 | 351 | 0.9943 | 348 | 0.9915 | measured |
| public | `states_own_conclusion` | qwen | 3360 | 3360 | 1.0000 | 353 | 353 | 1.0000 | 353 | 1.0000 | measured |

- **The lowest of each:** answered 0.9914 (Qwen, private roles), answered twice 0.9915 (Gemma, the private mark), same answer 0.9797 (Gemma, private roles).
- **The long sections were no problem.** The freeze named a risk: 573 private sentences stand in role requests above 48,000 bytes. Both readers answered all of them, none in parts.
- **No answer, in the first pass:** Gemma left 21 private roles open, Qwen 52 private and 5 public ones. "Unsure" came only for the mark: Gemma 38 private and 8 public, Qwen 5 private.

## 2. Agreement of the two readers, no bar

Intervals: whole documents drawn again inside each source, 2,000 draws.

### T2 Agreement

| Scope | Label | Sentences | Kappa | 95 % interval | Draws without a kappa |
| --- | --- | --- | --- | --- | --- |
| private | role | 5980 | 0.6278 | 0.5868 to 0.6567 | 0 |
| public | role | 3355 | 0.6279 | 0.5978 to 0.6573 | 0 |
| arxiv | role | 2519 | 0.6534 | 0.6241 to 0.6840 | 0 |
| gutenberg | role | 836 | 0.5280 | 0.4352 to 0.6095 | 0 |
| private | `states_own_conclusion` | 5999 | 0.6653 | 0.6203 to 0.6959 | 0 |
| public | `states_own_conclusion` | 3352 | 0.6784 | 0.6467 to 0.7124 | 0 |
| arxiv | `states_own_conclusion` | 2517 | 0.5940 | 0.5517 to 0.6394 | 0 |
| gutenberg | `states_own_conclusion` | 835 | 0.6614 | 0.5835 to 0.7222 | 0 |

- **The mark agrees least on arXiv,** 0.594; that was its weak spot in MV-128 too. The public figure is higher than both of its sources, partly because the books have far more yes than the papers; read the two sources.
- **The books agree less on the roles** (0.528), from 10 documents.

### T3 Agreement for each role against the rest

| Role | Scope | Kappa | 95 % interval | Draws without a kappa |
| --- | --- | --- | --- | --- |
| `other` | private | 0.5961 | 0.4561 to 0.7337 | 0 |
| `other` | public | 0.4418 | 0.2564 to 0.6188 | 0 |
| `other` | arxiv | 0.3566 | 0.0991 to 0.6062 | 0 |
| `other` | gutenberg | 0.6092 | 0.3874 to 0.8016 | 0 |
| `propose_or_recommend` | private | 0.7447 | 0.6851 to 0.7772 | 0 |
| `propose_or_recommend` | public | 0.6489 | 0.5606 to 0.7286 | 0 |
| `propose_or_recommend` | arxiv | 0.6588 | 0.5566 to 0.7489 | 0 |
| `propose_or_recommend` | gutenberg | 0.6256 | 0.4363 to 0.7798 | 0 |
| `state_limitation_or_caveat` | private | 0.6218 | 0.5622 to 0.6608 | 0 |
| `state_limitation_or_caveat` | public | 0.6456 | 0.5875 to 0.6993 | 0 |
| `state_limitation_or_caveat` | arxiv | 0.6542 | 0.5822 to 0.7218 | 0 |
| `state_limitation_or_caveat` | gutenberg | 0.6216 | 0.5072 to 0.7117 | 0 |
| `compare_or_contrast` | private | 0.6059 | 0.5501 to 0.6610 | 0 |
| `compare_or_contrast` | public | 0.6355 | 0.5700 to 0.6943 | 0 |
| `compare_or_contrast` | arxiv | 0.6594 | 0.5910 to 0.7264 | 0 |
| `compare_or_contrast` | gutenberg | 0.5849 | 0.4491 to 0.6947 | 0 |
| `define_or_classify` | private | 0.5975 | 0.5562 to 0.6428 | 0 |
| `define_or_classify` | public | 0.6442 | 0.5871 to 0.7054 | 0 |
| `define_or_classify` | arxiv | 0.6620 | 0.5994 to 0.7232 | 0 |
| `define_or_classify` | gutenberg | 0.4378 | 0.1622 to 0.6588 | 0 |
| `describe_method_or_procedure` | private | 0.6589 | 0.6079 to 0.7010 | 0 |
| `describe_method_or_procedure` | public | 0.6927 | 0.6567 to 0.7291 | 0 |
| `describe_method_or_procedure` | arxiv | 0.6856 | 0.6469 to 0.7240 | 0 |
| `describe_method_or_procedure` | gutenberg | 0.3890 | 0.1708 to 0.5939 | 0 |
| `report_finding_or_observation` | private | 0.6577 | 0.5795 to 0.7127 | 0 |
| `report_finding_or_observation` | public | 0.6240 | 0.5688 to 0.6736 | 0 |
| `report_finding_or_observation` | arxiv | 0.6680 | 0.5961 to 0.7320 | 0 |
| `report_finding_or_observation` | gutenberg | 0.5192 | 0.4312 to 0.5961 | 0 |
| `explain_mechanism_or_cause` | private | 0.6461 | 0.5846 to 0.6936 | 0 |
| `explain_mechanism_or_cause` | public | 0.6464 | 0.5919 to 0.6960 | 0 |
| `explain_mechanism_or_cause` | arxiv | 0.6373 | 0.5678 to 0.6980 | 0 |
| `explain_mechanism_or_cause` | gutenberg | 0.6461 | 0.5554 to 0.7345 | 0 |
| `provide_background_or_context` | private | 0.5507 | 0.4890 to 0.5977 | 0 |
| `provide_background_or_context` | public | 0.5529 | 0.5044 to 0.6039 | 0 |
| `provide_background_or_context` | arxiv | 0.6345 | 0.5867 to 0.6807 | 0 |
| `provide_background_or_context` | gutenberg | 0.3373 | 0.2098 to 0.4734 | 0 |

- **Weakest on private text:** `provide_background_or_context` (0.551). On Gutenberg it is 0.337, the lowest of all. Several roles are rare there, so those intervals are wide.

## 3. Targets: one label, split or none

The mark has no line before: it was never read on these sentences as a whole.

### T4 Targets

| Scope | Label | Sentences | One label | Share | Split | Share | None | Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| private | role, before | 6037 | 4102 | 0.6795 | 1838 | 0.3045 | 97 | 0.0161 |
| private | role, after | 6037 | 4165 | 0.6899 | 1815 | 0.3006 | 57 | 0.0094 |
| private | `states_own_conclusion` | 6037 | 5131 | 0.8499 | 868 | 0.1438 | 38 | 0.0063 |
| public | role, before | 3360 | 2171 | 0.6461 | 1151 | 0.3426 | 38 | 0.0113 |
| public | role, after | 3360 | 2283 | 0.6795 | 1072 | 0.3190 | 5 | 0.0015 |
| public | `states_own_conclusion` | 3360 | 2869 | 0.8539 | 483 | 0.1437 | 8 | 0.0024 |
| arxiv | role, before | 2520 | 1672 | 0.6635 | 820 | 0.3254 | 28 | 0.0111 |
| arxiv | role, after | 2520 | 1776 | 0.7048 | 743 | 0.2948 | 1 | 0.0004 |
| arxiv | `states_own_conclusion` | 2520 | 2161 | 0.8575 | 356 | 0.1413 | 3 | 0.0012 |
| gutenberg | role, before | 840 | 499 | 0.5940 | 331 | 0.3940 | 10 | 0.0119 |
| gutenberg | role, after | 840 | 507 | 0.6036 | 329 | 0.3917 | 4 | 0.0048 |
| gutenberg | `states_own_conclusion` | 840 | 708 | 0.8429 | 127 | 0.1512 | 5 | 0.0060 |

### T8 Target before against target after

| Scope | Before | After: one label | After: split | After: none |
| --- | --- | --- | --- | --- |
| private | one label | 3736 | 365 | 1 |
| private | split | 401 | 1435 | 2 |
| private | none | 28 | 15 | 54 |
| public | one label | 2051 | 120 | 0 |
| public | split | 214 | 937 | 0 |
| public | none | 18 | 15 | 5 |
| arxiv | one label | 1584 | 88 | 0 |
| arxiv | split | 178 | 642 | 0 |
| arxiv | none | 14 | 13 | 1 |
| gutenberg | one label | 467 | 32 | 0 |
| gutenberg | split | 36 | 295 | 0 |
| gutenberg | none | 4 | 2 | 4 |

- **The small net gain hides a larger exchange:** 401 private sentences go from split to one label, 365 from one label to split. Of the 1,435 that are split before and after, 204 are now split between another pair of roles (public: 96 of 937).

## 4. Stored roles against new ones

Gained: no agreed role before and one now. Lost: the other way round.

### T5 Stored roles against new ones

| Scope | Sentences | Agreed before and after | Same | Changed | Changed share | Gained | Lost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| private | 6037 | 3736 | 3691 | 45 | 0.0120 | 429 | 366 |
| public | 3360 | 2051 | 2045 | 6 | 0.0029 | 232 | 120 |
| arxiv | 2520 | 1584 | 1578 | 6 | 0.0038 | 192 | 88 |
| gutenberg | 840 | 467 | 467 | 0 | 0.0000 | 40 | 32 |

### T6 Each role before and after

| Role | Scope | Agreed before | Agreed after | Gained | Lost |
| --- | --- | --- | --- | --- | --- |
| `other` | private | 108 | 102 | 7 | 13 |
| `other` | public | 34 | 28 | 1 | 7 |
| `other` | arxiv | 19 | 15 | 1 | 5 |
| `other` | gutenberg | 15 | 13 | 0 | 2 |
| `propose_or_recommend` | private | 303 | 301 | 19 | 20 |
| `propose_or_recommend` | public | 94 | 88 | 3 | 9 |
| `propose_or_recommend` | arxiv | 67 | 62 | 2 | 7 |
| `propose_or_recommend` | gutenberg | 27 | 26 | 1 | 2 |
| `state_limitation_or_caveat` | private | 279 | 313 | 46 | 21 |
| `state_limitation_or_caveat` | public | 184 | 182 | 11 | 13 |
| `state_limitation_or_caveat` | arxiv | 133 | 135 | 10 | 8 |
| `state_limitation_or_caveat` | gutenberg | 51 | 47 | 1 | 5 |
| `compare_or_contrast` | private | 147 | 161 | 24 | 12 |
| `compare_or_contrast` | public | 172 | 175 | 11 | 8 |
| `compare_or_contrast` | arxiv | 113 | 116 | 8 | 5 |
| `compare_or_contrast` | gutenberg | 59 | 59 | 3 | 3 |
| `define_or_classify` | private | 159 | 161 | 16 | 15 |
| `define_or_classify` | public | 187 | 194 | 17 | 10 |
| `define_or_classify` | arxiv | 175 | 182 | 17 | 10 |
| `define_or_classify` | gutenberg | 12 | 12 | 0 | 0 |
| `describe_method_or_procedure` | private | 302 | 311 | 39 | 30 |
| `describe_method_or_procedure` | public | 402 | 446 | 59 | 13 |
| `describe_method_or_procedure` | arxiv | 395 | 439 | 57 | 11 |
| `describe_method_or_procedure` | gutenberg | 7 | 7 | 2 | 2 |
| `report_finding_or_observation` | private | 1500 | 1463 | 90 | 128 |
| `report_finding_or_observation` | public | 434 | 452 | 50 | 28 |
| `report_finding_or_observation` | arxiv | 291 | 312 | 41 | 16 |
| `report_finding_or_observation` | gutenberg | 143 | 140 | 9 | 12 |
| `explain_mechanism_or_cause` | private | 514 | 443 | 29 | 81 |
| `explain_mechanism_or_cause` | public | 308 | 318 | 23 | 13 |
| `explain_mechanism_or_cause` | arxiv | 185 | 188 | 13 | 10 |
| `explain_mechanism_or_cause` | gutenberg | 123 | 130 | 10 | 3 |
| `provide_background_or_context` | private | 790 | 910 | 159 | 46 |
| `provide_background_or_context` | public | 356 | 400 | 57 | 19 |
| `provide_background_or_context` | arxiv | 294 | 327 | 43 | 16 |
| `provide_background_or_context` | gutenberg | 62 | 73 | 14 | 3 |

- **Largest shifts on private text:** `provide_background_or_context` rises from 790 to 910, `explain_mechanism_or_cause` falls from 514 to 443.

Every change between two different agreed roles:

### T7 Which agreed role changed into which

| From | To | private | public | arxiv | gutenberg |
| --- | --- | --- | --- | --- | --- |
| `explain_mechanism_or_cause` | `report_finding_or_observation` | 12 | 0 | 0 | 0 |
| `report_finding_or_observation` | `provide_background_or_context` | 7 | 4 | 4 | 0 |
| `explain_mechanism_or_cause` | `state_limitation_or_caveat` | 6 | 0 | 0 | 0 |
| `provide_background_or_context` | `explain_mechanism_or_cause` | 4 | 0 | 0 | 0 |
| `report_finding_or_observation` | `compare_or_contrast` | 4 | 0 | 0 | 0 |
| `describe_method_or_procedure` | `provide_background_or_context` | 1 | 2 | 2 | 0 |
| `explain_mechanism_or_cause` | `provide_background_or_context` | 3 | 0 | 0 | 0 |
| `compare_or_contrast` | `report_finding_or_observation` | 2 | 0 | 0 | 0 |
| `report_finding_or_observation` | `state_limitation_or_caveat` | 2 | 0 | 0 | 0 |
| `explain_mechanism_or_cause` | `define_or_classify` | 1 | 0 | 0 | 0 |
| `explain_mechanism_or_cause` | `describe_method_or_procedure` | 1 | 0 | 0 | 0 |
| `propose_or_recommend` | `provide_background_or_context` | 1 | 0 | 0 | 0 |
| `provide_background_or_context` | `state_limitation_or_caveat` | 1 | 0 | 0 | 0 |

- 23 of the 45 private changes leave `explain_mechanism_or_cause`, the largest single one to `report_finding_or_observation` (12).

## 5. The mark `states_own_conclusion`

### T9 The mark for each reader

| Scope | Reader | Answered | Yes | Share of yes |
| --- | --- | --- | --- | --- |
| private | gemma | 5999 | 2166 | 0.3611 |
| private | qwen | 6032 | 1550 | 0.2570 |
| public | gemma | 3352 | 1289 | 0.3845 |
| public | qwen | 3360 | 925 | 0.2753 |
| arxiv | gemma | 2517 | 697 | 0.2769 |
| arxiv | qwen | 2520 | 403 | 0.1599 |
| gutenberg | gemma | 835 | 592 | 0.7090 |
| gutenberg | qwen | 840 | 522 | 0.6214 |

### T10 How the two readers fall together

| Scope | Both yes | Only Gemma yes | Only Qwen yes | Both no |
| --- | --- | --- | --- | --- |
| private | 1418 | 748 | 120 | 3713 |
| public | 864 | 425 | 58 | 2005 |
| arxiv | 372 | 325 | 31 | 1789 |
| gutenberg | 492 | 100 | 27 | 216 |

Over the sentences where both readers agree on the mark. "Share of the yes" is the part of all agreed yes that falls on this role.

### T11 The agreed yes over the agreed roles

| Agreed role | Scope | Sentences | Agreed yes | Share of the role | Share of the yes |
| --- | --- | --- | --- | --- | --- |
| `other` | private | 95 | 1 | 0.0105 | 0.0007 |
| `other` | public | 28 | 1 | 0.0357 | 0.0012 |
| `other` | arxiv | 15 | 0 | 0.0000 | 0.0000 |
| `other` | gutenberg | 13 | 1 | 0.0769 | 0.0020 |
| `propose_or_recommend` | private | 270 | 46 | 0.1704 | 0.0324 |
| `propose_or_recommend` | public | 77 | 24 | 0.3117 | 0.0278 |
| `propose_or_recommend` | arxiv | 53 | 10 | 0.1887 | 0.0269 |
| `propose_or_recommend` | gutenberg | 24 | 14 | 0.5833 | 0.0285 |
| `state_limitation_or_caveat` | private | 246 | 156 | 0.6341 | 0.1100 |
| `state_limitation_or_caveat` | public | 138 | 82 | 0.5942 | 0.0949 |
| `state_limitation_or_caveat` | arxiv | 95 | 45 | 0.4737 | 0.1210 |
| `state_limitation_or_caveat` | gutenberg | 43 | 37 | 0.8605 | 0.0752 |
| `compare_or_contrast` | private | 133 | 87 | 0.6541 | 0.0614 |
| `compare_or_contrast` | public | 128 | 67 | 0.5234 | 0.0775 |
| `compare_or_contrast` | arxiv | 80 | 30 | 0.3750 | 0.0806 |
| `compare_or_contrast` | gutenberg | 48 | 37 | 0.7708 | 0.0752 |
| `define_or_classify` | private | 139 | 17 | 0.1223 | 0.0120 |
| `define_or_classify` | public | 183 | 10 | 0.0546 | 0.0116 |
| `define_or_classify` | arxiv | 171 | 3 | 0.0175 | 0.0081 |
| `define_or_classify` | gutenberg | 12 | 7 | 0.5833 | 0.0142 |
| `describe_method_or_procedure` | private | 292 | 6 | 0.0205 | 0.0042 |
| `describe_method_or_procedure` | public | 436 | 4 | 0.0092 | 0.0046 |
| `describe_method_or_procedure` | arxiv | 431 | 4 | 0.0093 | 0.0108 |
| `describe_method_or_procedure` | gutenberg | 5 | 0 | 0.0000 | 0.0000 |
| `report_finding_or_observation` | private | 1244 | 228 | 0.1833 | 0.1608 |
| `report_finding_or_observation` | public | 345 | 114 | 0.3304 | 0.1319 |
| `report_finding_or_observation` | arxiv | 238 | 52 | 0.2185 | 0.1398 |
| `report_finding_or_observation` | gutenberg | 107 | 62 | 0.5794 | 0.1260 |
| `explain_mechanism_or_cause` | private | 346 | 269 | 0.7775 | 0.1897 |
| `explain_mechanism_or_cause` | public | 266 | 222 | 0.8346 | 0.2569 |
| `explain_mechanism_or_cause` | arxiv | 141 | 102 | 0.7234 | 0.2742 |
| `explain_mechanism_or_cause` | gutenberg | 125 | 120 | 0.9600 | 0.2439 |
| `provide_background_or_context` | private | 794 | 92 | 0.1159 | 0.0649 |
| `provide_background_or_context` | public | 375 | 31 | 0.0827 | 0.0359 |
| `provide_background_or_context` | arxiv | 314 | 13 | 0.0414 | 0.0349 |
| `provide_background_or_context` | gutenberg | 61 | 18 | 0.2951 | 0.0366 |
| no agreed role | private | 1572 | 516 | 0.3282 | 0.3639 |
| no agreed role | public | 893 | 309 | 0.3460 | 0.3576 |
| no agreed role | arxiv | 623 | 113 | 0.1814 | 0.3038 |
| no agreed role | gutenberg | 270 | 196 | 0.7259 | 0.3984 |

- **The mark is most frequent in `explain_mechanism_or_cause`:** 78 % of those private sentences carry it, 72 % on arXiv and 96 % on Gutenberg.
- **It divides `report_finding_or_observation`:** 18 % of those private sentences carry it.
- 36 % of the private agreed yes fall on sentences without an agreed role.

## 6. The tables

| File | Rows | Use | sha256 |
| --- | --- | --- | --- |
| `table-discovery.jsonl` | 6,037 | MV-135, training and evaluation | `1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e` |
| `table-public.jsonl` | 3,360 | evaluation only, never training | `665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7` |

**The seven kept marks are unchanged, shown twice:**

1. `score` read the written rows back and compared their keys and kept marks with the digests of the freeze; it refuses on any difference, and it ended with exit 0.
2. The comparing script of section 9 went through both files row by row against the stored tables, by document, section and sentence: 65,779 cells, 0 differences in either answer, or in the target where the stored table has one.

All private files of the run (sha256), in `output/moves/mv134-r313/`:

```text
c8a1c9d156ba704c8255ac58723005a48e5d8837573217843c8882750726f3d8  results.json
1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e  table-discovery.jsonl
665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7  table-public.jsonl
ce884ecb1bf93256bd8e36a7c82f1ecc4328fe8a4b27a8334c53dadc42fe543b  run/discovery-mark-gemma.jsonl
5be3f7db494b8c1ddde809aecf87f37d417f610ed0c19594eb090d5a9fa94b30  run/discovery-mark-qwen.jsonl
652f9b92de83776e9cd7a2e6097017577f3bf30ea699a11193ea211348f16445  run/discovery-role-gemma.jsonl
109ff88af2accb37a0886f5f2991fe8a0863abc43005cdfe2d3675ae621a482f  run/discovery-role-qwen.jsonl
ab6297dbc2953afd294417085a19cb5be29c0fb007f70a7a9062b3022d1dc479  run/public-mark-gemma.jsonl
10907ee40a6c7e4b50fc64175926492631b5555d6d02a27abf5e274f185b979c  run/public-mark-qwen.jsonl
cc76fd512df224c9d6e19c826eadb8a0de01d2eab31c718b81ef24caec5896d3  run/public-role-gemma.jsonl
ffdcd69f1254122883f60ff3c03f5ce8b9345a4b2be803573181ba4bf437392f  run/public-role-qwen.jsonl
```

## 7. The run

### T12 Requests

| Journal | Requests of the list | Requests sent | More than the list | Asked in parts | Not answered | Model minutes |
| --- | --- | --- | --- | --- | --- | --- |
| `discovery-mark-gemma` | 844 | 848 | 4 | 1 | 0 | 6.0 |
| `discovery-mark-qwen` | 844 | 844 | 0 | 0 | 0 | 24.3 |
| `discovery-role-gemma` | 844 | 926 | 82 | 3 | 1 | 22.0 |
| `discovery-role-qwen` | 844 | 1093 | 249 | 15 | 3 | 49.8 |
| `public-mark-gemma` | 550 | 550 | 0 | 0 | 0 | 3.4 |
| `public-mark-qwen` | 550 | 550 | 0 | 0 | 0 | 14.1 |
| `public-role-gemma` | 550 | 554 | 4 | 1 | 0 | 9.0 |
| `public-role-qwen` | 550 | 576 | 26 | 4 | 1 | 23.0 |

- **Order:** `ready` (exit 0), `verify-freeze` (ok), `ready` again, then both `read` commands submitted together; `score` after both had ended with exit 0.
- **Requests:** Gemma 2,878 for a list of 2,788, Qwen 3,063 for the same list. The rest are second and third attempts and halves, for 6 requests of Gemma and 23 of Qwen whose reply did not parse at first. "Not answered" is a request of one sentence that never parsed.
- **Stops:** none. Each journal has one header, one model id and one lease id.
- **Minutes under the lease, loading included:** Gemma 47 (08:20 to 09:08 UTC), Qwen 117 (08:20 to 10:17 UTC). Model time: 40 and 111 minutes, against 26 and 105 estimated. Both leases were revised once the speed was known.
- **Leases:** `verify-freeze` `2217c9f7a9`, Gemma `43874f5c9e`, Qwen `6dd654c664`, `score` `04bdff66b7`.
- **Unload (D-089):** neither model was unloaded by this lane, and neither is loaded any more.
  - Gemma: the frozen command (`d6f8bed286`) ended with exit 0 and printed "left loaded: 2 leases", because lane A633 had taken the same model.
  - Qwen: the frozen command waited in the queue (`7cbc8ba960`) behind another project's job on both cards, which had already replaced the model. It was withdrawn, because nothing was left to unload.

## 8. What is shown and what is not

**Shown:** what two local readers answered under the frozen wording, how often each repeats itself, how often they agree, and how far the new agreed roles differ from the stored ones on the same sentences.

**Not shown:**

1. **That a label is right.** The labels are LLM-built by two local readers. Agreement is not correctness: both can share one wrong reading. No person judged a label.
2. **Why a role changed.** A change mixes wording, card and chance. The stored roles were read under three older wordings, partly on the other card. The repeat shares say how much is chance within one reader, no more.
3. **That the new labels are better than the stored ones,** or that a model learns more from them. MV-135 trains on the table; nothing was trained here.
4. **Anything about a wording.** There is no bar on agreement, and no figure here reopens one (D-159 item 3).
5. **How private text in general is read.** The private part is 24 documents.

## 9. Evidence

- **Before the readings:** the four minor findings of the review of PR #1700, in a commit of their own. The new test passes on the real code and fails on a copy with the fault the review describes (`5b782f107d`, `efcfe41104`).
- **Numbers:** a script that shares no code with the module or with the script that wrote the tables recounts every table from the journals and the label tables, and compares every number in the text but the 12 that the D-023 audit added in lines 5, 6 and 136; the audit counted those from the label tables. Kappas are computed again; intervals and draw counts are compared with `results.json`.
- **At the final head:** tests, comparing script, gates, scans and the full gate are in the pull request.
