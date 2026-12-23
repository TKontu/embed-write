# Gate G-05 Readiness Brief (`[A→H]`) — Stage-1 Evidence Synthesis (`MV-142`–`MV-153`, `D-176`–`D-187`)

> **Status & Disclaimer (`[A→H]`, `D-161`, `D-176`–`D-187`):** Prepared by an agent for the operator's `[H]` decision; **this brief decides no `[H]` item and changes no flag, gate, or default.** Every figure below is strictly **LLM-built / self-supervised and provisional**, drawn solely from D-023-audited tracked records (`docs/discovery/mv142-*` through `mv153-*`, `docs/todo-09-corpus.md`, `docs/decisions.md`). **No person judged a sentence.** Nothing in this line is a **`G-05` pass**. Locked private **`test_half` (`29` documents)** and **`MV-33` (`7` documents)** remain completely untouched (`0` overlap across all runs). Total cloud spend across `MV-142`–`MV-153`: **`$0.00` USD**. Zero corpus document IDs or corpus text appear in this document.

---

## Executive Summary

Across twelve consecutive D-023-audited Stage-1 experiments on the frozen **`D-161`** move-and-mark scheme (`MV-142`–`MV-153`, `D-176`–`D-187`), both halves of **Gate `G-05` (Sequence fit)** — **single-sentence cross-paragraph misplacement** (`MV-142`–`MV-152`) and **section-level missing-move detection** (`MV-153`) — have been tested on Discovery 5-fold CV (`24` docs) and zero-shot on Public OOD-01 (`40` docs: `30` arXiv + `10` Gutenberg) against `docs/todo-01-experiments.md`'s proposed operational bar (**`Precision >= 0.70` at `Recall >= 0.50`**, and **`<= 1.0` false flag per unperturbed document**):

1. **Both halves show real structural signal, and both clear the precision and false-flag bars at conservative thresholds**, proving the frozen `D-161` scheme carries genuine cross-domain rhetorical structure beyond topic:
   - **Best operational misplacement arm (`MV-149`, `qwen_top4_argmax_fixed_ge6`):** `P_op = 0.8065 [0.6956, 0.9104]`, `FF_clean/doc = 0.0750 [0.0000, 0.1500]`, **`R_exact = 0.2762 [0.2043, 0.3543]`** (`50/181`, `PR-AUC = 0.6149`, `ROC-AUC = 0.7891`).
   - **Missing-move detection (`MV-153`, Public OOD-01 zero-shot `all_student_eligible` `soft` at Discovery-frozen `tau_oof`):** `P_op = 0.8929–0.9000`, `FF_clean/doc = 0.4250–0.4500`, **`R_op = 0.1339–0.1393`**; on size-bias-free Task B presence ranking, `D-161` moves + marks strongly beat document-centered `BGE-M3` topic (**`Δ_presence_macro_auc = +0.1240 [+0.0806, +0.1682]`** for `d161_move_plus_marks - bge_topic`; **`+0.1147 [+0.0758, +0.1542]`** for `hybrid_oof - bge_topic`).
2. **Neither half reaches `G-05`'s `Recall >= 0.50` operational bar under `FF_clean/doc <= 1.0`:**
   - Single-sentence cross-paragraph placement iteration is **closed** per `D-186`'s binding terminal pivot rule after eight consecutive audited operational runs (`MV-145`–`MV-152`) across fast linear features, local-neighbor coherence, blind slow LLMs, two-layer binary/graded/listwise local-LLM verifiers, and both single-paragraph and comparative `D-161`-initialized `ModernBERT-large` cross-encoders.
   - Missing-move detection (`MV-153`) returned `missing_move_insufficient_for_g05` (best `R_op = 0.1393` at `tau_oof`; forcing `R = 0.50` pushes `FF/doc@R50` to `1.7000–3.1750 > 1.0`).
3. **Readiness conclusion:** On current Stage-1 evidence, **Gate `G-05` is not ready to pass its proposed `P >= 0.70 @ R >= 0.50, FF/doc <= 1.0` bar** as a fast-layer or two-layer synthetic perturbation detector, and spending locked private `test_half` (`29` docs) on `G-05` under the current bar would not be expected to pass. Concrete `[H]` decision options for the operator are framed in Section 4.

---

## 1. Single-Sentence Cross-Paragraph Placement (Closed per `D-186`)

### 1.1 Audited Stage-1 Evidence Table (`MV-142`–`MV-152`, `D-176`–`D-186`)

All runs below are D-023 clean-room audited, `$0.00` USD cloud spend, zero overlap with `test_half` (`29` docs) and `MV-33` (`7` docs), evaluated on Discovery 5-fold CV (`24` docs) and/or Public OOD-01 (`40` docs, `181` perturbed + `181` clean multi-paragraph sections).

| Row (Decision) | Paradigm & Scope | Frozen Audited Verdict(s) | Key Audited Public OOD-01 / Discovery Figures |
| --- | --- | --- | --- |
| **MV-142** (`D-176`) | Role-only move structure, sequence, and paragraph placement (`D-161` `MV-135`/`MV-141`) | `placement_holds_and_transfers`; `student_preserves_structure`; `stickiness_or_position_only` | Disc CV student soft `home_pair_acc = 0.6273`, `intruder_auc = 0.6036`; OOD-01 `0.6102` / `0.6367`; transition `r = 0.9571`/`0.9407`, positional `r = 0.9894`/`0.9542` |
| **MV-143** (`D-177`) | Hybrid `BGE-M3` + `D-161` 9-head role-and-mark ranking | `no_clear_mark_gain`; `no_gain_over_bge`; `bge_holds_and_transfers` | `bge_only` OOD-01 `home_pair_acc = 0.5883`, `intruder_auc = 0.6724` (descriptive `bge_centered` `0.7007` / `0.7063`); Disc CV `bge_only` `0.7715` / `0.7433` |
| **MV-144** (`D-178`) | Document-centered `BGE-M3`, `128`-dim PCA non-inferiority, centered hybrid | `centering_improves_placement`; `pca128_inconclusive`; `partial_hybrid_gain` | `bge_centered - bge_only`: Disc CV `+0.0573` `home_pair_acc`, OOD-01 `+0.1124` `home_pair_acc` / `+0.0468` `intruder_auc`; `pca128` inconclusive vs `-0.015` margin |
| **MV-145** (`D-179`) | Fast operational flagging (`5`-feature OOF logistic over `bge_centered` + `D-161`) & top-20% funnel | `centering_improves_flagging`; `fast_oof_improves_flagging`; **`fast_insufficient_for_funnel`** | `fast_oof_logistic`: Disc CV `PR-AUC 0.2654`, `P@R50 0.2535`, `FF/doc@R50 11.0417`, `funnel@20% 0.6492`; OOD-01 `PR-AUC 0.3825`, `P@R50 0.3745`, `FF/doc@R50 3.6750`, `funnel@20% 0.5525` |
| **MV-146** (`D-180`) | Blind whole-section slow-layer local LLM (`c0.qwen3.8-27b-hq`, `c2.gemma-26b`, OOD-01 only) | **`neither_reader_valid`**; **`not_measured`** | Failed synthetic accuracy (`qwen 11/16 = 0.6875`, `gemma 13/16 = 0.8125 < 0.85`). Observed invalid: `qwen` `P_op = 1.0000`, `FF = 0.0000`, `R_exact = 0.1492`; `gemma` `P_op = 0.3187`, `R_exact = 0.1602`, `FF = 0.7750` |
| **MV-147** (`D-181`) | Two-layer (`MV-145` top-2 fast propose + binary local-LLM slow verify, OOD-01) | **`both_verifiers_valid`** (`5/5` at `100%`); **`two_layer_insufficient_for_g05`** | `qwen_top2`: `P_op = 0.8077 [0.7000, 0.9216]`, `FF_clean/doc = 0.0750`, `R_exact = 0.2320 [0.1667, 0.2971]` (`42/181`); `gemma_top2`: `P_op = 0.5063`, `R_exact = 0.2210`; top-2 proposer ceiling `99/181 = 0.5470` |
| **MV-148** (`D-182`) | Fast local-neighbor coherence + paragraph centroid (`10`-feature OOF logistic) & top-1..4 proposer ceiling | `partial_local_coherence_gain`; **`proposer_still_insufficient`** | Disc CV `Δ_PR_AUC = +0.0767`; OOD-01 `Δ_PR_AUC = -0.0119`, `P@R50 = 0.3463`, `FF/doc@R50 = 3.3500`, `top2 = 0.5359`; descriptive **`top4` ceiling `147/181 = 0.8122 [0.7421, 0.8785]`** |
| **MV-149** (`D-183`) | Two-layer (`MV-148` top-4 fast propose + graded `0–10` local-LLM slow verify, OOD-01) | **`both_verifiers_valid`**; **`graded_two_layer_insufficient_for_g05`** | **Best operational placement arm (`qwen_top4_argmax_fixed_ge6`):** `TP = 50`, `FP_clean = 3`, `FP_wrong = 9`, **`R_exact = 0.2762 [0.2043, 0.3543]`**, **`P_op = 0.8065 [0.6956, 0.9104]`**, **`FF_clean/doc = 0.0750 [0.0000, 0.1500]`**, `PR-AUC = 0.6149`, `ROC-AUC = 0.7891` (`~107.8 s/doc`) |
| **MV-150** (`D-184`) | Two-layer (`MV-148` top-4 fast propose + listwise comparative local-LLM slow verify, OOD-01) | **`neither_verifier_valid`**; **`not_measured`** | Both failed `main_parse_rate >= 0.98` (`qwen 347/362 = 0.9586`, `gemma 328/362 = 0.9061`). Descriptively worse than `MV-149`: `qwen` `R_exact = 0.1934` (`Δ_R_exact = -0.0829` vs `MV-149`). Closed zero-shot `26B–27B` local-LLM verifier line |
| **MV-151** (`D-185`) | Self-supervised fine-tuned single-paragraph `ModernBERT-large` cross-encoder (`5`-fold Disc -> OOD-01) | **`xenc_insufficient_for_g05`** | Disc OOF fallback `tau_oof = 1.0` (`oof_p_op = 0.5000`, `PR-AUC = 0.1765`). OOD-01: `0` flagged (`R_exact = 0.0000`, `P_op = null`, `Δ_R_exact = -0.2762` vs `MV-149`); full-section `PR-AUC = 0.1052`, `ROC-AUC = 0.7504` |
| **MV-152** (`D-186`) | Comparative two-paragraph `D-161`-init `ModernBERT-large` cross-encoder + `MV-148` top-4 fast fusion (terminal run) | **`comp_xenc_insufficient_close_synthetic_placement`** | OOD-01 standalone `TP = 5, FP_clean = 7, FP_wrong = 8`, `R_exact = 0.0276`, `P_op = 0.2500`, `FF_clean/doc = 0.1750`, top-4 `PR-AUC = 0.3482`; 3-feature hybrid `0` flagged (`R_exact = 0.0000`, `Δ_PR_AUC = +0.0339` vs `MV-148`, `46.06×` faster than `MV-149`) |

### 1.2 Why Synthetic Single-Sentence Placement Fell Short and Why `D-186` Closed It

1. **Severe base-rate and within-section calibration barrier:** In realistic multi-paragraph sections, a single relocated sentence is `1` positive among `~16–50` sentences per section (and `0` positives in clean sections). Fast linear features (`MV-145`, `MV-148`) rank well enough to put the true intruder in the top `4` candidates `81.22%` of the time (`147/181`), but cannot separate perturbed from clean sections at `R = 0.50` (`P@R50 = 0.3463–0.3745`, `FF/doc@R50 = 3.35–3.68`).
2. **Zero-shot `26B–27B` local-LLM verifiers are strictly precision-biased and bimodal (`MV-146`, `MV-147`, `MV-149`, `MV-150`):** When given a focused candidate (`MV-147`, `MV-149`), `c0.qwen3.8-27b-hq` passes all `5/5` validity bars and achieves strong precision (`0.8065–0.8077`) with near-zero false flags (`0.0750/doc`), but scores `90` of `147` shortlisted true intruders as `0/10` ("fits fine"), capping exact recall at **`0.2762`** (`~108 s/doc`). Many synthetically relocated sentences within the same topically coherent section remain locally plausible to a reader; listwise side-by-side comparison (`MV-150`) degraded parse validity and recall further.
3. **Small-corpus self-supervised cross-encoders cannot generalize operational thresholds across domains (`MV-151`, `MV-152`):** Even after fixing `MV-151`'s three structural defects in `MV-152` (comparative `[TARGET]/[OWN]/[ALT]` input, fold-matched `D-161` `ModernBERT-large` initialization, multi-epoch hard-negative + margin loss, and `MV-148` top-4 fusion), Discovery-OOF calibration (`24` docs) failed to transfer an operational threshold to Public OOD-01 (`0` flagged for the hybrid, `R_exact = 0.0276` / `P_op = 0.2500` standalone), despite a modest ranking lift (`Δ_PR_AUC = +0.0339` over `MV-148`) and `46.06×` speedup over `MV-149`.
4. **Why `D-186` closed the line:** After eight consecutive audited operational experiments spanning every viable fast, slow, two-layer, and fine-tuned cross-encoder architecture on the available `24` Discovery + `40` Public OOD-01 documents, further synthetic single-sentence placement iteration had clear diminishing returns. `D-186` imposed a binding terminal pivot rule: close synthetic single-sentence placement after `MV-152`, run `MV-153` (missing-move detection), and present this `[A→H]` Gate-Readiness Brief.

---

## 2. Missing-Move Detection (`MV-153`, `D-187`, `PR #1784`)

`MV-153` tested the remaining half of `G-05` on the frozen `D-161` `9`-role + `8`-mark scheme (`8` substantive roles excluding `other`, `8` trained marks) using pure-CPU L2-logistic models on Discovery 5-fold CV (`24` docs, `295` eligible sections, `1,115` pos / `1,245` neg) transferred zero-shot at Discovery-OOF-frozen `tau_oof` to Public OOD-01 (`40` docs, `249` eligible sections, `1,120` pos / `872` neg). Independent D-023 clean-room audit passed `ready` (`0/0/0`, `8,711/8,711` JSON leaves bitwise identical, `264/264` markdown checks exact, `$0.00` USD).

### 2.1 Audited Exhaustive Verdicts (Public OOD-01 Zero-Shot, `all_student_eligible` / `soft`)

| Axis | Frozen Audited Verdict | Audited Public OOD-01 `all_student_eligible` `soft` Figures (95% whole-doc bootstrap CI) |
| --- | --- | --- |
| `missing_move_g05_operational_verdict` | **`missing_move_insufficient_for_g05`** | All three `D-161` arms clear `P_op >= 0.70` and `FF_clean/doc <= 1.0`, but none reaches `R_op >= 0.50` (or `>= 0.25`):<br>• `d161_move_cooc`: `P_op = 0.9000 [0.8452, 0.9484]`, `R_op = 0.1366 [0.1162, 0.1592]`, `FF_clean/doc = 0.4250 [0.2000, 0.6750]`<br>• `d161_move_plus_marks`: `P_op = 0.8966 [0.8296, 0.9526]`, **`R_op = 0.1393 [0.1150, 0.1650]`**, `FF_clean/doc = 0.4500 [0.1750, 0.8000]`<br>• `hybrid_oof`: `P_op = 0.8929 [0.8486, 0.9371]`, `R_op = 0.1339 [0.1115, 0.1570]`, `FF_clean/doc = 0.4500 [0.2500, 0.7000]` |
| `missing_move_beyond_topic_verdict` | **`d161_moves_add_beyond_topic`** | Size-bias-free Task B paired `Δ_presence_macro_auc` over document-centered `bge_topic` (`0.5044`):<br>• `d161_move_plus_marks - bge_topic`: **`+0.1240 [+0.0806, +0.1682]`** (`0.6284` vs `0.5044`)<br>• `hybrid_oof - bge_topic`: **`+0.1147 [+0.0758, +0.1542]`** (`0.6192` vs `0.5044`)<br>• Marks over moves (`d161_move_plus_marks - d161_move_cooc`): **`+0.0257 [+0.0066, +0.0478]`** (`0.6284` vs `0.6027`) |

### 2.2 Operational Tradeoff & Secondary Surfaces

| Model (`all_student_eligible` / `soft`, Public OOD-01) | `P_op` @ `tau_oof` | `R_op` @ `tau_oof` | `FF_clean/doc` @ `tau_oof` | `P@R50` | `FF/doc@R50` | Task B `presence_macro_auc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `length_base_rate` | `0.9200` | `0.0205` | `0.0500` | `0.8397` | `2.0000` | `0.4615` |
| `bge_topic` | `0.9348` | `0.0384` | `0.0750` | `0.8414` | `1.9750` | `0.5044` |
| `d161_move_cooc` | `0.9000` | `0.1366` | `0.4250` | `0.8047` | `2.7000` | `0.6027` |
| `d161_move_plus_marks` | `0.8966` | `0.1393` | `0.4500` | `0.7890` | `3.1750` | `0.6284` |
| `hybrid_oof` | `0.8929` | `0.1339` | `0.4500` | `0.8462` | `1.7000` | `0.6192` |

- **Why recall stays below `0.50` under `FF/doc <= 1.0`:** Even though `hybrid_oof` achieves `PR-AUC = 0.7759` and `P@R50 = 0.8462` on Public OOD-01, forcing `50%` recall raises false flags on clean sections to **`1.7000–3.1750` per document** (above the `1.0` bar). On Discovery 5-fold CV, `max R@1FF/doc` is `0.2278–0.2592` (`P_op = 0.9137–0.9233`), and zero-shot threshold transfer to Public OOD-01 shifts the operating point conservatively (`R_op = 0.1339–0.1393`, `FF_clean/doc = 0.4250–0.4500`).
- **Consistency across secondary surfaces:** The beyond-topic gain holds on `all_student_eligible` `hard` (`+0.1177 [+0.0716, +0.1640]` for `d161_move_plus_marks - bge_topic`), `teacher_eligible` `teacher` (`+0.0711 [+0.0276, +0.1125]`), `teacher_eligible` `student_soft` (`+0.0987 [+0.0603, +0.1350]`), and `teacher_eligible` `student_hard` (`+0.0895 [+0.0477, +0.1268]`), confirming the structural signal is robust to hard/soft discretization and teacher vs. student surfaces.

---

## 3. Explicit Basis, Isolation, and Caveats

- **Strictly LLM-built / self-supervised and provisional:** Reference move labels come from two local language models agreeing (`MV-134`), student 9-head role+mark predictions come from `MV-135` 5-fold OOF and the `MV-141`-cleared production serve bundle, and `BGE-M3` embeddings come from `MV-92` and `public-ood-rd04`. Perturbations are synthetic single-sentence relocations (`MV-142`–`MV-152`) and synthetic single-role deletions (`MV-153`). **No person judged a sentence or flag.**
- **Not a `G-05` pass:** None of `MV-142`–`MV-153` is a gate run; `G-05` remains open (`☐`), and no product flag, gate, or default has changed. All experiment modules are unwired by design.
- **Locked private splits completely untouched:** Private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened (`0` overlap verified across every freeze and audit).
- **Zero cloud spend:** All twelve audited runs (`MV-142`–`MV-153`) ran offline on local CPU / local RTX 3090 GPUs (`$0.00` USD).

---

## 4. Concrete `[H]` Decision Options for the Operator

The agent prepares this synthesis and does not select among the options below. The operator may choose one option, combine compatible options (e.g., **A + B** or **B + D**), or specify another direction:

- **Option A — Keep `G-05` paused (do not spend `test_half` on `G-05`) while `MV-154` completes:**
  Hold all `G-05` modeling and gate execution while active row `MV-154` (`D-188`/`D-189`, refined 3-gate `states_a_limitation` definition on `40` disjoint held-out public docs) finishes its blind freeze, local-LLM evaluation, and conditional operator review page. Preserves `test_half` (`29` docs) intact with zero sunk cost.
- **Option B — Authorize `MV-123` Step 2 (`test_half` one-shot for `G-01`/`G-04` first) independently of `G-05`:**
  Decouple `G-05` from the core move/mark fast-layer gates (`G-01`/`G-04`). Once `MV-123` Step 1 is rebuilt and D-034-audited on the frozen `D-161` scheme (`MV-135`/`MV-141` serve bundle), authorize the one-shot locked `test_half` evaluation for `G-01`/`G-04` without waiting on `G-05`.
- **Option C — Re-scope `G-05`'s operational bar or deliverable:**
  Replace the current synthetic single-sentence/role-deletion bar (`P >= 0.70 @ R >= 0.50, FF/doc <= 1.0`) with a bar matched to observed capability — for example:
  1. **High-precision, low-recall advisory flags** (e.g., `P >= 0.80`, `FF/doc <= 0.50`, accepting `R ~ 0.14–0.28` for the clearest misplaced sentences or missing moves — already cleared on Public OOD-01 by `MV-149` at `P = 0.8065, FF = 0.0750, R = 0.2762` and `MV-153` at `P = 0.8966, FF = 0.4500, R = 0.1393`), or
  2. **Non-flagging paragraph/section-level structure summaries** (e.g., showing detected move composition and expected-role profiles rather than binary "misplaced/missing" alarms).
  Requires an explicit operator decision recorded in `docs/decisions.md` before any gate runner or architecture change.
- **Option D — Defer `G-05` until expert-annotated real-draft flags (`G-05.3`) define the target:**
  Pause synthetic perturbation benchmarks (`G-05.1`/`G-05.2`) until real drafts are inspected under `G-05.3` ("Review 20 flags raised on real drafts") so the target reflects actual human-judged sequence defects rather than synthetic single-sentence swaps or whole-role deletions.

---

## 5. Provenance Index (Tracked Records Only)

- **Decisions:** `docs/decisions.md` — `D-161` (frozen scheme), `D-176` (`MV-142`), `D-177` (`MV-143`), `D-178` (`MV-144`), `D-179` (`MV-145`), `D-180` (`MV-146`), `D-181` (`MV-147`), `D-182` (`MV-148`), `D-183` (`MV-149`), `D-184` (`MV-150`), `D-185` (`MV-151`), `D-186` (`MV-152` & terminal placement closure), `D-187` (`MV-153`), `D-188`–`D-189` (`MV-154`).
- **Audited results records:** `docs/discovery/mv142-d161-structure-placement-results-r313.md`, `mv143-hybrid-placement-results-r313.md`, `mv144-centered-pca-placement-results-r313.md`, `mv145-operational-placement-flagging-results-r313.md`, `mv146-slow-placement-flagging-results-r313.md`, `mv147-two-layer-placement-verify-results-r313.md`, `mv148-local-coherence-proposer-results-r313.md`, `mv149-graded-two-layer-verify-results-r313.md`, `mv150-listwise-two-layer-verify-results-r313.md`, `mv151-xenc-placement-results-r313.md`, `mv152-comp-xenc-placement-results-r313.md`, `mv153-d161-missing-move-results-r313.md`.
- **Backlog & gate definitions:** `docs/todo-01-experiments.md` (`G-05`), `docs/todo-09-corpus.md` (`MV-123`, `MV-142`–`MV-154`).
