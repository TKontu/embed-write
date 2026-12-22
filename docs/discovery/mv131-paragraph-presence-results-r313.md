# MV-131 Part 1 Step 2 (D-173): paragraph-presence readings, agreement, and base-rate admission on the 16 frozen D-161 labels across public OOD-01 paragraphs

- **Frozen verdict (`outcome`):** `candidates_for_part2`
- **Admitted labels (`9` of `16`: `3` roles + `6` marks):**
  - Roles (`3` of `8`): `propose_or_recommend`, `compare_or_contrast`, `report_finding_or_observation`
  - Marks (`6` of `8`): `hedged`, `cites_source`, `evaluative`, `comparative_or_contrastive`, `causal_or_explanatory`, `states_own_conclusion`
- **Consequence under D-173:** Both tasks (`roles` and `marks`) passed all four validity bars on the first pass with zero repairs required, and `9` labels passed all five D-173 admission criteria (`kappa_para >= 0.60`, `ci_low >= 0.50`, `kappa_para > kappa_sent` strictly, and `mean_yes_rate in [0.05, 0.85]`). Under `D-173`, `MV-131` Part 2 (hierarchy / sliding-window evaluation) is eligible to run on these `9` admitted candidate labels only, subject to planner scheduling and D-023 audit. The `7` non-admitted labels (`5` roles, `2` marks) do not advance to Part 2.
- **Provenance & caveats:** LLM-built and provisional. Two local readers (`c2.gemma-26b` and `c0.qwen3.8-27b-hq`) on public OOD-01 text only (`40` documents, `525` multi-sentence paragraphs, `2,082` paired sentences). No person (neither expert nor operator) judged any sentence or paragraph. Agreement is not correctness. Not a gate pass. No flag, gate, or product default is changed. Private discovery (`33` documents) and locked `test_half` (`29` documents) were never opened or touched (`0` doc-ID overlap verified before and after Step 2).
- **Cloud spend:** `$0.00` USD (local llama-swap readers only).
- **Run & freeze identity:** lane `R313/A660`, 2026-12-22, pinned base `1e3802ce84813bb553c7330d938a5ff5ffebe94f`, preregistration `docs/discovery/mv131-paragraph-presence-r313.md`, frozen code `experiments/d173_mv131_paragraph_presence.py` (unmodified), `freeze.json` SHA-256 `41e6fad8f9e16bea05c8004d36403a080ff2b6c358f8e9fdf00bfc12f82e691a`, `results.json` SHA-256 `1aaa43e3adad36f44fc6956d820dc8b1efdd77afb2d32e51768215f4f43e58e4`.

## 1. Validity bars (D-140, D-143)

Bars per `(reader, task)`: main answered `>= 0.95` (`525` paragraphs), repeat answered twice `>= 0.95` (`53` paragraphs), label-level repeat match `>= 0.90` (`53 * 8 = 424` label pairs), synthetic rule-check accuracy `>= 0.85` (`16 * 8 = 128` binary decisions). All four `(reader, task)` pairs passed on the first pass; no repair pass was needed or run.

| Task | Reader | Main answered | Repeat answered twice | Label-level repeat match | Synthetic rule-check accuracy | Repair used | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `roles` | `gemma` (`c2.gemma-26b`) | 525/525 (1.0000) | 53/53 (1.0000) | 421/424 (0.9929) | 125/128 (0.9766) | no | pass |
| `roles` | `qwen` (`c0.qwen3.8-27b-hq`) | 525/525 (1.0000) | 53/53 (1.0000) | 424/424 (1.0000) | 128/128 (1.0000) | no | pass |
| `marks` | `gemma` (`c2.gemma-26b`) | 525/525 (1.0000) | 53/53 (1.0000) | 422/424 (0.9953) | 121/128 (0.9453) | no | pass |
| `marks` | `qwen` (`c0.qwen3.8-27b-hq`) | 525/525 (1.0000) | 53/53 (1.0000) | 424/424 (1.0000) | 123/128 (0.9609) | no | pass |

## 2. Primary admission table — all 16 frozen D-161 labels

Population: `525` eligible public OOD-01 multi-sentence paragraphs (`n_paragraphs_both_answered = 525` for every label) and their `2,082` paired sentences in `output/moves/mv134-r313/table-public.jsonl`. Bootstrap: `2,000` whole-document stratified draws (`seed=131002`, `0` draws without a defined kappa for every label). Admission is evaluated on exact unrounded values in `results.json`.

| Label | Task | $\kappa_{\text{para}}(L)$ | 95% CI (`[low, high]`) | Paired $\kappa_{\text{sent}}(L)$ | $\Delta = \kappa_{\text{para}} - \kappa_{\text{sent}}$ | Mean yes-rate | Gemma yes-rate | Qwen yes-rate | Agreed-yes rate | Implied $\kappa_{\text{implied}}(L)$ | Admission verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` | `roles` | 0.7100 | [0.5896, 0.8091] | 0.6970 | +0.0131 | 0.0705 | 0.0571 | 0.0838 | 0.0514 | 0.7307 | **PASS** |
| `state_limitation_or_caveat` | `roles` | 0.6572 | [0.5791, 0.7260] | 0.6878 | -0.0306 | 0.2095 | 0.1771 | 0.2419 | 0.1524 | 0.6584 | FAIL (`kappa_para_not_above_kappa_sent`) |
| `compare_or_contrast` | `roles` | 0.7617 | [0.7143, 0.8090] | 0.7056 | +0.0561 | 0.2933 | 0.2705 | 0.3162 | 0.2438 | 0.7851 | **PASS** |
| `define_or_classify` | `roles` | 0.4977 | [0.4247, 0.5708] | 0.6583 | -0.1606 | 0.2162 | 0.1333 | 0.2990 | 0.1276 | 0.6920 | FAIL (`kappa_para_below_0.60`, `ci_low_below_0.50`, `kappa_para_not_above_kappa_sent`) |
| `describe_method_or_procedure` | `roles` | 0.6274 | [0.5562, 0.6908] | 0.7082 | -0.0807 | 0.4133 | 0.3238 | 0.5029 | 0.3200 | 0.6815 | FAIL (`kappa_para_not_above_kappa_sent`) |
| `report_finding_or_observation` | `roles` | 0.6935 | [0.6369, 0.7518] | 0.6666 | +0.0270 | 0.3476 | 0.3562 | 0.3390 | 0.2781 | 0.6874 | **PASS** |
| `explain_mechanism_or_cause` | `roles` | 0.6073 | [0.5187, 0.6825] | 0.6940 | -0.0867 | 0.2648 | 0.2000 | 0.3295 | 0.1867 | 0.7032 | FAIL (`kappa_para_not_above_kappa_sent`) |
| `provide_background_or_context` | `roles` | 0.4783 | [0.4097, 0.5473] | 0.6497 | -0.1714 | 0.5276 | 0.6590 | 0.3962 | 0.3886 | 0.6305 | FAIL (`kappa_para_below_0.60`, `ci_low_below_0.50`, `kappa_para_not_above_kappa_sent`) |
| `hedged` | `marks` | 0.8790 | [0.8259, 0.9270] | 0.7765 | +0.1025 | 0.2086 | 0.2210 | 0.1962 | 0.1886 | 0.8083 | **PASS** |
| `cites_source` | `marks` | 0.9643 | [0.9397, 0.9837] | 0.9017 | +0.0626 | 0.3086 | 0.3143 | 0.3029 | 0.3010 | 0.9074 | **PASS** |
| `quantified` | `marks` | 0.8199 | [0.7311, 0.8843] | 0.8516 | -0.0317 | 0.2238 | 0.1962 | 0.2514 | 0.1924 | 0.8462 | FAIL (`kappa_para_not_above_kappa_sent`) |
| `evaluative` | `marks` | 0.8273 | [0.7539, 0.8833] | 0.5861 | +0.2412 | 0.2724 | 0.2895 | 0.2552 | 0.2381 | 0.5832 | **PASS** |
| `comparative_or_contrastive` | `marks` | 0.6906 | [0.6234, 0.7553] | 0.5860 | +0.1046 | 0.3990 | 0.4571 | 0.3410 | 0.3238 | 0.5881 | **PASS** |
| `causal_or_explanatory` | `marks` | 0.7130 | [0.6467, 0.7789] | 0.5922 | +0.1207 | 0.3324 | 0.3124 | 0.3524 | 0.2686 | 0.5723 | **PASS** |
| `signposting_or_metadiscourse` | `marks` | 0.8056 | [0.7354, 0.8666] | 0.8156 | -0.0100 | 0.4286 | 0.4210 | 0.4362 | 0.3810 | 0.8006 | FAIL (`kappa_para_not_above_kappa_sent`) |
| `states_own_conclusion` | `marks` | 0.6627 | [0.5709, 0.7521] | 0.6243 | +0.0384 | 0.4181 | 0.3695 | 0.4667 | 0.3352 | 0.6656 | **PASS** |

- Every label had mean reader paragraph yes-rate inside `[0.05, 0.85]` (`0.0705` to `0.5276`), so no label failed on base rate.
- Five non-admitted labels (`state_limitation_or_caveat`, `describe_method_or_procedure`, `explain_mechanism_or_cause`, `quantified`, `signposting_or_metadiscourse`) cleared both $\kappa_{\text{para}} \ge 0.60$ and `ci_low >= 0.50` but failed only `kappa_para_not_above_kappa_sent`.
- Two non-admitted roles (`define_or_classify`, `provide_background_or_context`) failed all three kappa criteria (`kappa_para_below_0.60`, `ci_low_below_0.50`, `kappa_para_not_above_kappa_sent`), driven in part by wide reader base-rate gaps (`0.1333` vs `0.2990` and `0.6590` vs `0.3962`).
- Among admitted labels, the largest gains over sentence-level agreement were on marks: `evaluative` (`+0.2412`), `causal_or_explanatory` (`+0.1207`), `comparative_or_contrastive` (`+0.1046`), and `hedged` (`+0.1025`).

## 3. Descriptive diagnostics (deciding nothing)

All tables in this section are descriptive diagnostics reported beside the primary admission table per `D-173`; they decide nothing.

### 3.1 By source (`arxiv`: 464 paragraphs vs `gutenberg`: 61 paragraphs)

| Label | `arxiv` $\kappa_{\text{para}}$ | `arxiv` $\kappa_{\text{sent}}$ | `arxiv` mean yes | `gutenberg` $\kappa_{\text{para}}$ | `gutenberg` $\kappa_{\text{sent}}$ | `gutenberg` mean yes |
| --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 0.7395 | 0.7175 | 0.0711 | 0.4741 | 0.6007 | 0.0656 |
| `state_limitation_or_caveat` | 0.6773 | 0.7000 | 0.2220 | 0.3695 | 0.6170 | 0.1148 |
| `compare_or_contrast` | 0.7813 | 0.6956 | 0.2694 | 0.6159 | 0.7387 | 0.4754 |
| `define_or_classify` | 0.5142 | 0.6681 | 0.2295 | 0.2259 | 0.4293 | 0.1148 |
| `describe_method_or_procedure` | 0.5924 | 0.6992 | 0.4655 | 1.0000 | 0.3965 | 0.0164 |
| `report_finding_or_observation` | 0.7225 | 0.6761 | 0.3545 | 0.4547 | 0.6111 | 0.2951 |
| `explain_mechanism_or_cause` | 0.6224 | 0.6726 | 0.2565 | 0.5086 | 0.7625 | 0.3279 |
| `provide_background_or_context` | 0.4874 | 0.6791 | 0.4946 | 0.1878 | 0.4811 | 0.7787 |
| `hedged` | 0.8466 | 0.7758 | 0.1584 | 0.9323 | 0.7573 | 0.5902 |
| `cites_source` | 0.9753 | 0.9221 | 0.3222 | 0.8491 | 0.7166 | 0.2049 |
| `quantified` | 0.8026 | 0.8535 | 0.2338 | 1.0000 | 0.8306 | 0.1475 |
| `evaluative` | 0.8006 | 0.5438 | 0.2123 | 0.7924 | 0.5375 | 0.7295 |
| `comparative_or_contrastive` | 0.6922 | 0.6286 | 0.3772 | 0.6410 | 0.3784 | 0.5656 |
| `causal_or_explanatory` | 0.7104 | 0.5889 | 0.3244 | 0.7255 | 0.6079 | 0.3934 |
| `signposting_or_metadiscourse` | 0.7962 | 0.8217 | 0.4601 | 0.8393 | 0.6444 | 0.1885 |
| `states_own_conclusion` | 0.6457 | 0.5796 | 0.3653 | 0.4544 | 0.5960 | 0.8197 |

### 3.2 By paragraph-length stratum (`2–3` sentences: 264 paragraphs vs `4+` sentences: 261 paragraphs)

| Label | `2–3` $\kappa_{\text{para}}$ | `2–3` $\kappa_{\text{sent}}$ | `2–3` mean yes | `4+` $\kappa_{\text{para}}$ | `4+` $\kappa_{\text{sent}}$ | `4+` mean yes |
| --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 0.7072 | 0.7180 | 0.0473 | 0.7078 | 0.6889 | 0.0939 |
| `state_limitation_or_caveat` | 0.7231 | 0.6040 | 0.1250 | 0.6011 | 0.7190 | 0.2950 |
| `compare_or_contrast` | 0.6588 | 0.7570 | 0.1345 | 0.7614 | 0.6900 | 0.4540 |
| `define_or_classify` | 0.4286 | 0.6397 | 0.2159 | 0.5709 | 0.6677 | 0.2165 |
| `describe_method_or_procedure` | 0.5258 | 0.6602 | 0.3958 | 0.7315 | 0.7319 | 0.4310 |
| `report_finding_or_observation` | 0.6751 | 0.6713 | 0.2367 | 0.6765 | 0.6644 | 0.4598 |
| `explain_mechanism_or_cause` | 0.5531 | 0.6126 | 0.1648 | 0.6069 | 0.7250 | 0.3659 |
| `provide_background_or_context` | 0.3754 | 0.6491 | 0.4508 | 0.5702 | 0.6491 | 0.6054 |
| `hedged` | 0.8988 | 0.7069 | 0.1288 | 0.8604 | 0.7993 | 0.2893 |
| `cites_source` | 0.9767 | 0.8986 | 0.2045 | 0.9526 | 0.9016 | 0.4138 |
| `quantified` | 0.7428 | 0.8536 | 0.1458 | 0.8554 | 0.8506 | 0.3027 |
| `evaluative` | 0.7974 | 0.6616 | 0.1686 | 0.8292 | 0.5601 | 0.3774 |
| `comparative_or_contrastive` | 0.6408 | 0.5168 | 0.2273 | 0.6521 | 0.6026 | 0.5728 |
| `causal_or_explanatory` | 0.6551 | 0.5174 | 0.1894 | 0.7013 | 0.6181 | 0.4770 |
| `signposting_or_metadiscourse` | 0.7845 | 0.7858 | 0.3845 | 0.8233 | 0.8300 | 0.4732 |
| `states_own_conclusion` | 0.6266 | 0.6420 | 0.2765 | 0.6372 | 0.6122 | 0.5613 |

### 3.3 Per-reader paragraph-vs-sentence mismatch rates

Each reader's direct paragraph-presence judgment is compared against the implied paragraph-presence (OR over that reader's stored sentence labels in `table-public.jsonl`).

| Label | Gemma $n$ | Gemma mismatch | Gemma `para_yes_sent_no` | Gemma `para_no_sent_yes` | Qwen $n$ | Qwen mismatch | Qwen `para_yes_sent_no` | Qwen `para_no_sent_yes` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `propose_or_recommend` | 525 | 0.0552 | 0.0076 | 0.0476 | 524 | 0.0782 | 0.0095 | 0.0687 |
| `state_limitation_or_caveat` | 525 | 0.1067 | 0.0438 | 0.0629 | 524 | 0.1298 | 0.0534 | 0.0763 |
| `compare_or_contrast` | 525 | 0.1029 | 0.0781 | 0.0248 | 524 | 0.1336 | 0.1260 | 0.0076 |
| `define_or_classify` | 525 | 0.1295 | 0.0248 | 0.1048 | 524 | 0.1107 | 0.0725 | 0.0382 |
| `describe_method_or_procedure` | 525 | 0.1733 | 0.0362 | 0.1371 | 524 | 0.1794 | 0.0992 | 0.0802 |
| `report_finding_or_observation` | 525 | 0.2000 | 0.1086 | 0.0914 | 524 | 0.1546 | 0.0611 | 0.0935 |
| `explain_mechanism_or_cause` | 525 | 0.1733 | 0.0210 | 0.1524 | 524 | 0.1431 | 0.0992 | 0.0439 |
| `provide_background_or_context` | 525 | 0.2838 | 0.2419 | 0.0419 | 524 | 0.1698 | 0.1240 | 0.0458 |
| `hedged` | 521 | 0.0557 | 0.0250 | 0.0307 | 522 | 0.0479 | 0.0345 | 0.0134 |
| `cites_source` | 524 | 0.0324 | 0.0057 | 0.0267 | 522 | 0.0153 | 0.0077 | 0.0077 |
| `quantified` | 518 | 0.1081 | 0.0174 | 0.0907 | 522 | 0.0670 | 0.0517 | 0.0153 |
| `evaluative` | 522 | 0.1284 | 0.0057 | 0.1226 | 522 | 0.0881 | 0.0517 | 0.0364 |
| `comparative_or_contrastive` | 523 | 0.1530 | 0.1090 | 0.0440 | 522 | 0.1264 | 0.1207 | 0.0057 |
| `causal_or_explanatory` | 520 | 0.3000 | 0.0019 | 0.2981 | 522 | 0.1552 | 0.0402 | 0.1149 |
| `signposting_or_metadiscourse` | 524 | 0.1355 | 0.0210 | 0.1145 | 522 | 0.1130 | 0.0345 | 0.0785 |
| `states_own_conclusion` | 522 | 0.2337 | 0.0249 | 0.2088 | 525 | 0.1810 | 0.1200 | 0.0610 |

## 4. Artifact provenance, leases, and unloads

All Step 2 outputs live under the gitignored private directory `/work/embed-write/output/moves/mv131-r313/`. Zero private text and zero corpus doc IDs appear in this document.

### 4.1 SHA-256 digests

| Artifact | SHA-256 |
| --- | --- |
| `output/moves/mv131-r313/freeze.json` | `41e6fad8f9e16bea05c8004d36403a080ff2b6c358f8e9fdf00bfc12f82e691a` |
| `output/moves/mv131-r313/results.json` | `1aaa43e3adad36f44fc6956d820dc8b1efdd77afb2d32e51768215f4f43e58e4` |
| `output/moves/mv131-r313/run/check-roles-gemma.jsonl` | `a459c8b50cf18e7c2a4102efe9207d6c3f71e16dd8b5e8f878c3a3b7ca2cec3c` |
| `output/moves/mv131-r313/run/check-roles-qwen.jsonl` | `643d52c402bd2f21092389b0fb686fcfc315240486452561cb8beb9e2263a351` |
| `output/moves/mv131-r313/run/check-marks-gemma.jsonl` | `7b943b011a9b36a87edbf38a19d004e92026f756f82dd8f991a9221375d0d5a2` |
| `output/moves/mv131-r313/run/check-marks-qwen.jsonl` | `beb05ff55849654ffcd82164482c2fa9c43f19a215526bc6a2ba7beb0a35d6ef` |
| `output/moves/mv131-r313/run/main-roles-gemma.jsonl` | `ded1569bdefd94e4f3bf7abcb9bd4820e1396d32f2cab338b8170c6c2a0d22e5` |
| `output/moves/mv131-r313/run/main-roles-qwen.jsonl` | `4763d0cc0c42fd8943c402b71208a61463bce5da4017bd6be12d3eb702a28ab2` |
| `output/moves/mv131-r313/run/main-marks-gemma.jsonl` | `ecd1eb223086517d5588b7d6cbb97777b2f9395a38fef80ec65fec4284a3fa53` |
| `output/moves/mv131-r313/run/main-marks-qwen.jsonl` | `880802aef5eb251db4b751387e13b8b64c4799f90fc168a73b3e9ea4fe6f103a` |

### 4.2 `gq` leases, thread caps, and D-089 unloads

| Stage | Claim | Thread cap | Lease ID | Wall clock | Outcome |
| --- | --- | --- | --- | --- | --- |
| Freeze pre-check (`verify-freeze`) | `cpu:2` | `2` | `60aefa4bbb` | `< 1m` | `ok: true`, `files: ["freeze.json"]`, blocked `LLAMASWAP_URL` |
| Gemma initial attempt (`check roles`) | `llm=c2.gemma-26b` | `1` | `c497bd997d` | `3m02s` | Failed (`_TransientError: timeout` during cold model load `~364 s`; `0` records written) |
| Qwen initial attempt (`check roles`) | `llm=c0.qwen3.8-27b-hq` | `1` | `dc5367dac7` | `3m02s` | Failed (`_TransientError: timeout` during cold model load `~170 s`; `0` records written) |
| Gemma warmup + `check`/`read` (`roles`, `marks`) | `llm=c2.gemma-26b` | `1` | `05d91a4f28` | `26m52s` | Exit `0`, `1,188` requests (`16+578+16+578`) |
| Qwen warmup + `check`/`read` (`roles`, `marks`) | `llm=c0.qwen3.8-27b-hq` | `1` | `767726fb3b` | `51m51s` | Exit `0`, `1,188` requests (`16+578+16+578`) |
| Score (`score`) | `cpu:2` | `2` | `f5200a7303` | `< 1m` | Exit `0`, `outcome: candidates_for_part2`, `9` passing labels, blocked `LLAMASWAP_URL` |
| D-089 unload (`c2.gemma-26b`) | `llm=c2.gemma-26b` | n/a | `658925775f` | `< 1m` | Exit `0`, `OK` |
| D-089 unload (`c0.qwen3.8-27b-hq`) | `llm=c0.qwen3.8-27b-hq` | n/a | `e1a35b5117` | `< 1m` | Exit `0`, `OK` |
| Post-run freeze check (`verify-freeze --allow-step2`) | `cpu:2` | `2` | `7002d1fcc9` | `< 1m` | `ok: true`, `files: ["freeze.json", "results.json", "run"]`, blocked `LLAMASWAP_URL` |

Post-unload `gq status` confirmed `llama-swap models: none loaded` (both RTX 3090 cards at `0.0/24 GB`).
