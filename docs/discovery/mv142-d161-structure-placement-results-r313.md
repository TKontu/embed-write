# MV-142 step 2: Stage-1 move structure, sequence, and paragraph-placement results on the frozen D-161 scheme

> **Disclaimer (D-034, D-023, D-039, D-161, D-171, D-176):** strictly **LLM-built and provisional**, pure CPU only, `$0.00` USD, zero GPU/LLM/network calls. Both discovery (`MV-134` `table-discovery.jsonl`) and public OOD-01 (`MV-134` `table-public.jsonl`) reference roles are two local language models agreeing, and student predictions come from `MV-135` OOF (discovery) and the `MV-141`-cleared `MV-135` production serve bundle (public OOD-01). **No person judged a sentence**, this is **not a `G-05` pass**, it is **unwired by design**, and it changes no flag, gate, or default. Locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened: only their document IDs were compared (`0` overlap). Zero corpus document IDs or corpus text appear in this record. **Unaudited** until the independent D-023 clean-room audit completes.

- **Row, rulings, and lane:** `MV-142` (`docs/todo-09-corpus.md`), `D-176` (`docs/decisions.md`), under `D-034`, `D-023`, `D-039`, `D-050`, `D-069`, `D-081`, `D-102`, `D-161`, `D-171`; lane `R313/A669`, pinned base `62a71eecea0997ac62c5a115add0c3ac78da3119`, executed on 2026-12-22 (UTC).
- **Frozen preregistration (Step 1, unchanged):** `docs/discovery/mv142-d161-structure-placement-r313.md` (`PR #1745`, merge `d45bc4b4`), frozen module `experiments/d176_mv142_d161_structure_placement.py` (SHA-256 `cabc48213ea739802afed36213e7afa25ee9b51172d1977d466496be99f6c283`; zero code, test, or freeze mutations).
- **Population and isolation (verified by `verify-freeze` and `verify-freeze --allow-step2`, both `ok: true`):**
  - Discovery CV: `24` private discovery documents, `327` sections, `6,037` evaluated sentences (`4,165` teacher agreed roles).
  - Public OOD-01: `40` public OOD-01 documents, `259` sections, `3,360` evaluated sentences (`2,283` teacher agreed roles).
  - Isolation: `discovery_public_overlap = 0`, `test_half_docs_checked = 29` (`test_half_overlap = 0`), `mv33_docs_checked = 7` (`mv33_overlap = 0`).
- **Smoothing & bootstrap:** Laplace `alpha = 1.0`, `2,000` whole-document cluster bootstrap draws (linear 2.5%–97.5% quantiles), deterministic seeds `142100`–`142803` (`2,000/2,000` finite draws on every metric).
- **Compute, leases, and thread caps (`D-069`, `D-081`, `D-089`):** pure CPU (`$0.00` USD), `LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none`, thread caps `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2`, no GPU or llama-swap model loaded (`D-089` unload N/A):
  - `verify-freeze` (pre-run): lease `d27dfec30c` (`cpu:2`, `-e 5m`, `ok: true`).
  - `run` (Step 2 evaluation): lease `0b62943623` (`cpu:2`, `-e 15m`, exit `0`, 11 s).
  - `verify-freeze --allow-step2` (post-run): lease `f0a7b1669f` (`cpu:2`, `-e 5m`, `ok: true`).

## 1. Frozen verdicts and deterministic threshold checks (D-176 verbatim)

- **`structure_verdict`:** **`stickiness_or_position_only`**
- **`placement_verdict`:** **`placement_holds_and_transfers`**
- **`student_structure_transfer`:** **`student_preserves_structure`**
- **No flag, gate, or default changes under any verdict.**

Evaluated deterministically in strict priority order by `evaluate_verdicts` from unrounded figures in `output/moves/mv142-r313/results.json`:

| Axis | Check | Frozen rule | Observed (4 dec) | Observed (unrounded) | Status |
| --- | --- | --- | ---: | ---: | --- |
| `structure_verdict` | Discovery CV teacher `Δ_nonself` CI lo | `> 0.0` | `0.0014` | `0.0013916616047371343` | **Pass** (`> 0.0`) |
| `structure_verdict` | Public OOD-01 teacher `Δ_nonself` CI lo | `> 0.0` | `0.0294` | `0.02941616479322051` | **Pass** (`> 0.0`) |
| `structure_verdict` | Discovery CV teacher `Δ_pos` CI lo | `> 0.0` | `-0.0103` | `-0.01025282537079135` | **Fail** (`<= 0.0`) |
| `structure_verdict` | Public OOD-01 teacher `Δ_pos` CI lo | `> 0.0` | `-0.0053` | `-0.005334435395564919` | **Fail** (`<= 0.0`) |
| `structure_verdict` | Priority 2: `Δ_bigram` CI lo (Discovery / Public) | `> 0.0` on `>= 1` split | `0.3666` / `0.2914` | `0.3665761881362765` / `0.2914045794073504` | **Triggers `stickiness_or_position_only`** |
| `placement_verdict` | Discovery CV teacher `home_pair_acc` CI lo | `> 0.55` | `0.6356` | `0.6356496912398252` | **Pass** (`> 0.55`) |
| `placement_verdict` | Discovery CV teacher `intruder_auc` CI lo | `> 0.55` | `0.5832` | `0.583185434609681` | **Pass** (`> 0.55`) |
| `placement_verdict` | Discovery CV student soft `home_pair_acc` CI lo | `> 0.55` | `0.5916` | `0.5916406668047572` | **Pass** (`> 0.55`) |
| `placement_verdict` | Discovery CV student soft `intruder_auc` CI lo | `> 0.55` | `0.5610` | `0.5609841582736991` | **Pass** (`> 0.55`) |
| `placement_verdict` | Public OOD-01 teacher `home_pair_acc` CI lo | `> 0.55` | `0.6090` | `0.6090280771933186` | **Pass** (`> 0.55`) |
| `placement_verdict` | Public OOD-01 teacher `intruder_auc` CI lo | `> 0.55` | `0.5938` | `0.5938351402649398` | **Pass** (`> 0.55`) |
| `placement_verdict` | Public OOD-01 student soft `home_pair_acc` CI lo | `> 0.55` | `0.5760` | `0.5759528870722639` | **Pass** (`> 0.55`) |
| `placement_verdict` | Public OOD-01 student soft `intruder_auc` CI lo | `> 0.55` | `0.5862` | `0.5862063179856859` | **Pass** (`> 0.55`) |
| `student_structure_transfer` | Discovery CV transition log-lift `Pearson r` | `>= 0.85` | `0.9571` | `0.9571063341385277` | **Pass** (`>= 0.85`) |
| `student_structure_transfer` | Discovery CV positional `Pearson r` | `>= 0.90` | `0.9894` | `0.9893828870918464` | **Pass** (`>= 0.90`) |
| `student_structure_transfer` | Public OOD-01 transition log-lift `Pearson r` | `>= 0.85` | `0.9407` | `0.9406840986779138` | **Pass** (`>= 0.85`) |
| `student_structure_transfer` | Public OOD-01 positional `Pearson r` | `>= 0.90` | `0.9542` | `0.9541686797114889` | **Pass** (`>= 0.90`) |

**Key reading of `structure_verdict = stickiness_or_position_only`:** On both splits, teacher non-self transition lift `Δ_nonself` is strictly positive above zero (`+0.0366` `[+0.0014, +0.0685]` on Discovery CV; `+0.0636` `[+0.0294, +0.0996]` on Public OOD-01), driven by within-paragraph non-self transitions (`+0.0694` and `+0.1025`, while cross-paragraph `Δ_nonself` is `-0.0265` and `-0.0341`). However, Priority 1 (`order_beyond_stickiness_holds`) also requires within-section positional lift `Δ_pos` lower 95% CI `> 0.0` on both splits, and `Δ_pos` 95% CIs cross zero on both Discovery CV (`+0.0072` `[-0.0103, +0.0212]`) and Public OOD-01 (`+0.0052` `[-0.0053, +0.0156]`), triggering Priority 2 (`stickiness_or_position_only`).

## 2. Part A — Move structure, sequence, and student transfer

### Discovery 5-fold CV — Part A (`discovery_cv`)

Teacher agreed-role counts: `docs = 24`, `valid_sentences = 4,165`, `valid_pos_sentences = 4,165`, `valid_pairs = 3,004` (`valid_self_pairs = 1,713`, `valid_nonself_pairs = 1,291`, `within_para = 850`, `cross_para = 441`).

#### Teacher sequence and positional lifts

| Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | ---: | --- | ---: | ---: | ---: |
| `Δ_bigram` (overall) | `0.4256` | `[0.3666, 0.5020]` | `3,004` | `24` | `2000` |
| `Δ_bigram` (within-paragraph) | `0.4967` | `[0.4439, 0.5783]` | `2,191` | `24` | `2000` |
| `Δ_bigram` (cross-paragraph) | `0.2342` | `[0.0309, 0.4220]` | `813` | `24` | `2000` |
| `Δ_nonself` (overall) | `0.0366` | `[0.0014, 0.0685]` | `1,291` | `24` | `2000` |
| `Δ_nonself` (within-paragraph) | `0.0694` | `[0.0318, 0.1014]` | `850` | `24` | `2000` |
| `Δ_nonself` (cross-paragraph) | `-0.0265` | `[-0.0699, 0.0157]` | `441` | `24` | `2000` |
| `Δ_pos` (within-section thirds) | `0.0072` | `[-0.0103, 0.0212]` | `4,165` | `24` | `2000` |
| `Δ_pos_para` (paragraph position) | `0.0177` | `[-0.0007, 0.0313]` | `4,165` | `24` | `2000` |
| `self_transition_rate` (unigram expected `0.2025`) | `0.5702` | `[0.5160, 0.6083]` | `3,004` | `24` | `2000` |

#### Planted 1-pair different-role swap (AUC / accuracy)

| Arm | Scorer | Estimate (4 dec) | 95% CI (4 dec) | `n` sections | Docs | Draws |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Teacher | Combined | `0.7117` | `[0.6649, 0.7725]` | `248` | `24` | `2000` |
| Teacher | Bigram only | `0.6653` | `[0.6198, 0.7324]` | `248` | `24` | `2000` |
| Teacher | Position only | `0.6028` | `[0.5427, 0.6431]` | `248` | `24` | `2000` |
| Student on teacher pairs | Combined | `0.6431` | `[0.6000, 0.6982]` | `248` | `24` | `2000` |
| Student on teacher pairs | Bigram only | `0.6331` | `[0.5934, 0.6798]` | `248` | `24` | `2000` |
| Student on teacher pairs | Position only | `0.5847` | `[0.5400, 0.6185]` | `248` | `24` | `2000` |
| Student on own pairs | Combined | `0.6131` | `[0.5579, 0.6816]` | `314` | `24` | `2000` |
| Student on own pairs | Bigram only | `0.6194` | `[0.5650, 0.6727]` | `314` | `24` | `2000` |
| Student on own pairs | Position only | `0.5939` | `[0.5432, 0.6490]` | `314` | `24` | `2000` |

#### Teacher-vs-student structure transfer

| Transfer profile | Pearson `r` (4 dec) | Pearson `r` (unrounded) | Spearman `ρ` (4 dec) | Spearman `ρ` (unrounded) | Cells / filter |
| --- | ---: | ---: | ---: | ---: | --- |
| Empirical log-lift transition matrix | `0.9571` | `0.9571063341385277` | `0.8742` | `0.8741858445505862` | `48` cells (`min_teacher_count >= 10`) |
| Within-section `9×3` positional profile | `0.9894` | `0.9893828870918464` | `0.9815` | `0.9815295489107744` | `27` cells |

#### Student sequences scored by teacher model

Counts: `docs = 24`, `valid_sentences = 6,037`, `valid_pos_sentences = 6,037`, `valid_pairs = 5,699` (`self = 2,616`, `nonself = 3,083`, `within_para = 2,063`, `cross_para = 1,020`).

| Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | ---: | --- | ---: | ---: | ---: |
| `Δ_bigram` (overall) | `0.1699` | `[0.1260, 0.2232]` | `5,699` | `24` | `2000` |
| `Δ_bigram` (within-paragraph) | `0.2208` | `[0.1778, 0.2692]` | `4,008` | `24` | `2000` |
| `Δ_bigram` (cross-paragraph) | `0.0493` | `[-0.0670, 0.1459]` | `1,691` | `24` | `2000` |
| `Δ_nonself` (overall) | `-0.0162` | `[-0.0371, 0.0040]` | `3,083` | `24` | `2000` |
| `Δ_nonself` (within-paragraph) | `0.0073` | `[-0.0211, 0.0346]` | `2,063` | `24` | `2000` |
| `Δ_nonself` (cross-paragraph) | `-0.0638` | `[-0.0958, -0.0363]` | `1,020` | `24` | `2000` |
| `Δ_pos` (within-section thirds) | `0.0066` | `[-0.0038, 0.0149]` | `6,037` | `24` | `2000` |
| `Δ_pos_para` (paragraph position) | `0.0090` | `[-0.0076, 0.0249]` | `6,037` | `24` | `2000` |
| `self_transition_rate` (unigram expected `0.2199`) | `0.4590` | `[0.4138, 0.4907]` | `5,699` | `24` | `2000` |

#### Student sequences scored by student model (diagnostic)

Counts: `docs = 24`, `valid_sentences = 6,037`, `valid_pos_sentences = 6,037`, `valid_pairs = 5,699` (`self = 2,616`, `nonself = 3,083`, `within_para = 2,063`, `cross_para = 1,020`).

| Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | ---: | --- | ---: | ---: | ---: |
| `Δ_bigram` (overall) | `0.2045` | `[0.1733, 0.2355]` | `5,699` | `24` | `2000` |
| `Δ_bigram` (within-paragraph) | `0.2346` | `[0.2063, 0.2681]` | `4,008` | `24` | `2000` |
| `Δ_bigram` (cross-paragraph) | `0.1332` | `[0.0460, 0.2071]` | `1,691` | `24` | `2000` |
| `Δ_nonself` (overall) | `0.0270` | `[0.0130, 0.0459]` | `3,083` | `24` | `2000` |
| `Δ_nonself` (within-paragraph) | `0.0409` | `[0.0206, 0.0658]` | `2,063` | `24` | `2000` |
| `Δ_nonself` (cross-paragraph) | `-0.0012` | `[-0.0183, 0.0186]` | `1,020` | `24` | `2000` |
| `Δ_pos` (within-section thirds) | `0.0098` | `[0.0034, 0.0154]` | `6,037` | `24` | `2000` |
| `Δ_pos_para` (paragraph position) | `0.0128` | `[-0.0004, 0.0263]` | `6,037` | `24` | `2000` |
| `self_transition_rate` (unigram expected `0.2199`) | `0.4590` | `[0.4138, 0.4907]` | `5,699` | `24` | `2000` |

### Public OOD-01 — Part A (`public_ood`)

Teacher agreed-role counts: `docs = 40`, `valid_sentences = 2,283`, `valid_pos_sentences = 2,279`, `valid_pairs = 1,538` (`valid_self_pairs = 693`, `valid_nonself_pairs = 845`, `within_para = 604`, `cross_para = 241`).

#### Teacher sequence and positional lifts

| Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | ---: | --- | ---: | ---: | ---: |
| `Δ_bigram` (overall) | `0.3528` | `[0.2914, 0.4146]` | `1,538` | `40` | `2000` |
| `Δ_bigram` (within-paragraph) | `0.4245` | `[0.3568, 0.4917]` | `1,180` | `40` | `2000` |
| `Δ_bigram` (cross-paragraph) | `0.1164` | `[-0.0434, 0.2843]` | `358` | `40` | `2000` |
| `Δ_nonself` (overall) | `0.0636` | `[0.0294, 0.0996]` | `845` | `40` | `2000` |
| `Δ_nonself` (within-paragraph) | `0.1025` | `[0.0652, 0.1412]` | `604` | `40` | `2000` |
| `Δ_nonself` (cross-paragraph) | `-0.0341` | `[-0.0966, 0.0305]` | `241` | `40` | `2000` |
| `Δ_pos` (within-section thirds) | `0.0052` | `[-0.0053, 0.0156]` | `2,279` | `40` | `2000` |
| `Δ_pos_para` (paragraph position) | `0.0185` | `[0.0040, 0.0326]` | `2,279` | `40` | `2000` |
| `self_transition_rate` (unigram expected `0.1486`) | `0.4506` | `[0.4181, 0.4840]` | `1,538` | `40` | `2000` |

#### Planted 1-pair different-role swap (AUC / accuracy)

| Arm | Scorer | Estimate (4 dec) | 95% CI (4 dec) | `n` sections | Docs | Draws |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Teacher | Combined | `0.7026` | `[0.6447, 0.7593]` | `232` | `40` | `2000` |
| Teacher | Bigram only | `0.6897` | `[0.6316, 0.7438]` | `232` | `40` | `2000` |
| Teacher | Position only | `0.5733` | `[0.5333, 0.6150]` | `232` | `40` | `2000` |
| Student on teacher pairs | Combined | `0.6638` | `[0.5945, 0.7346]` | `232` | `40` | `2000` |
| Student on teacher pairs | Bigram only | `0.6616` | `[0.5936, 0.7288]` | `232` | `40` | `2000` |
| Student on teacher pairs | Position only | `0.5431` | `[0.5023, 0.5833]` | `232` | `40` | `2000` |
| Student on own pairs | Combined | `0.6653` | `[0.6115, 0.7165]` | `251` | `40` | `2000` |
| Student on own pairs | Bigram only | `0.6594` | `[0.6034, 0.7118]` | `251` | `40` | `2000` |
| Student on own pairs | Position only | `0.5199` | `[0.4782, 0.5632]` | `251` | `40` | `2000` |

#### Teacher-vs-student structure transfer

| Transfer profile | Pearson `r` (4 dec) | Pearson `r` (unrounded) | Spearman `ρ` (4 dec) | Spearman `ρ` (unrounded) | Cells / filter |
| --- | ---: | ---: | ---: | ---: | --- |
| Empirical log-lift transition matrix | `0.9407` | `0.9406840986779138` | `0.9222` | `0.922210517786241` | `42` cells (`min_teacher_count >= 10`) |
| Within-section `9×3` positional profile | `0.9542` | `0.9541686797114889` | `0.9628` | `0.9627594627594628` | `27` cells |

#### Student sequences scored by teacher model

Counts: `docs = 40`, `valid_sentences = 3,360`, `valid_pos_sentences = 3,353`, `valid_pairs = 3,101` (`self = 1,077`, `nonself = 2,024`, `within_para = 1,486`, `cross_para = 538`).

| Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | ---: | --- | ---: | ---: | ---: |
| `Δ_bigram` (overall) | `0.0952` | `[0.0571, 0.1350]` | `3,101` | `40` | `2000` |
| `Δ_bigram` (within-paragraph) | `0.1359` | `[0.0857, 0.1880]` | `2,346` | `40` | `2000` |
| `Δ_bigram` (cross-paragraph) | `-0.0312` | `[-0.1079, 0.0392]` | `755` | `40` | `2000` |
| `Δ_nonself` (overall) | `0.0031` | `[-0.0213, 0.0264]` | `2,024` | `40` | `2000` |
| `Δ_nonself` (within-paragraph) | `0.0245` | `[-0.0042, 0.0522]` | `1,486` | `40` | `2000` |
| `Δ_nonself` (cross-paragraph) | `-0.0560` | `[-0.0885, -0.0237]` | `538` | `40` | `2000` |
| `Δ_pos` (within-section thirds) | `0.0004` | `[-0.0076, 0.0084]` | `3,353` | `40` | `2000` |
| `Δ_pos_para` (paragraph position) | `0.0149` | `[0.0034, 0.0262]` | `3,353` | `40` | `2000` |
| `self_transition_rate` (unigram expected `0.1675`) | `0.3473` | `[0.3261, 0.3678]` | `3,101` | `40` | `2000` |

#### Student sequences scored by student model (diagnostic)

Counts: `docs = 40`, `valid_sentences = 3,360`, `valid_pos_sentences = 3,353`, `valid_pairs = 3,101` (`self = 1,077`, `nonself = 2,024`, `within_para = 1,486`, `cross_para = 538`).

| Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | ---: | --- | ---: | ---: | ---: |
| `Δ_bigram` (overall) | `0.1964` | `[0.1624, 0.2315]` | `3,101` | `40` | `2000` |
| `Δ_bigram` (within-paragraph) | `0.2161` | `[0.1759, 0.2582]` | `2,346` | `40` | `2000` |
| `Δ_bigram` (cross-paragraph) | `0.1352` | `[0.0768, 0.1900]` | `755` | `40` | `2000` |
| `Δ_nonself` (overall) | `0.0729` | `[0.0572, 0.0892]` | `2,024` | `40` | `2000` |
| `Δ_nonself` (within-paragraph) | `0.0821` | `[0.0615, 0.1026]` | `1,486` | `40` | `2000` |
| `Δ_nonself` (cross-paragraph) | `0.0475` | `[0.0238, 0.0718]` | `538` | `40` | `2000` |
| `Δ_pos` (within-section thirds) | `0.0010` | `[-0.0063, 0.0085]` | `3,353` | `40` | `2000` |
| `Δ_pos_para` (paragraph position) | `0.0157` | `[0.0061, 0.0253]` | `3,353` | `40` | `2000` |
| `self_transition_rate` (unigram expected `0.1675`) | `0.3473` | `[0.3261, 0.3678]` | `3,101` | `40` | `2000` |


## 3. Part B — Paragraph move cohesion and planted cross-paragraph misplacement

### Discovery 5-fold CV — Part B (`discovery_cv`)

#### Eligible multi-paragraph counts

| Arm | Docs | Eligible sections | Eligible paragraphs | Eligible sentences |
| --- | ---: | ---: | ---: | ---: |
| Teacher (agreed) | `24` | `191` | `897` | `3,157` |
| Student soft (primary) | `24` | `191` | `897` | `3,157` |
| Student hard (`argmax`) | `24` | `191` | `897` | `3,157` |
| Student soft (all eligible, diagnostic) | `24` | `246` | `1,241` | `4,962` |

#### Paragraph role cohesion

| Arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Teacher (agreed) | `Δ_cohesion_cosine` | `0.2437` | `[0.1989, 0.2894]` | `3,157` | `24` | `2000` |
| Teacher (agreed) | `Δ_cohesion_js` | `0.2366` | `[0.1912, 0.2825]` | `3,157` | `24` | `2000` |
| Teacher (agreed) | `Δ_same_para` | `0.2136` | `[0.1651, 0.2684]` | `5,358` | `24` | `2000` |
| Teacher (agreed) | `Δ_para_ll` | `-0.1087` | `[-0.1754, -0.0039]` | `3,157` | `24` | `2000` |
| Teacher (agreed) | `cosine_same` | `0.5955` | `[0.5391, 0.6378]` | `3,157` | `24` | `2000` |
| Teacher (agreed) | `cosine_other` | `0.3518` | `[0.2944, 0.4161]` | `22,008` | `24` | `2000` |
| Teacher (agreed) | `js_same` | `0.5821` | `[0.5224, 0.6263]` | `3,157` | `24` | `2000` |
| Teacher (agreed) | `js_other` | `0.3455` | `[0.2885, 0.4107]` | `22,008` | `24` | `2000` |
| Teacher (agreed) | `rate_same` | `0.4895` | `[0.4171, 0.5596]` | `5,358` | `24` | `2000` |
| Teacher (agreed) | `rate_cross` | `0.2760` | `[0.2200, 0.3485]` | `41,292` | `24` | `2000` |
| Student soft (primary) | `Δ_cohesion_cosine` | `0.1584` | `[0.1181, 0.1976]` | `3,157` | `24` | `2000` |
| Student soft (primary) | `Δ_cohesion_js` | `0.1374` | `[0.1069, 0.1679]` | `3,157` | `24` | `2000` |
| Student soft (primary) | `Δ_same_para` | `0.1416` | `[0.0920, 0.1860]` | `5,358` | `24` | `2000` |
| Student soft (primary) | `Δ_para_ll` | `-0.2015` | `[-0.2498, -0.1300]` | `3,157` | `24` | `2000` |
| Student soft (primary) | `cosine_same` | `0.6633` | `[0.6177, 0.6971]` | `3,157` | `24` | `2000` |
| Student soft (primary) | `cosine_other` | `0.5048` | `[0.4463, 0.5638]` | `22,008` | `24` | `2000` |
| Student soft (primary) | `js_same` | `0.6824` | `[0.6456, 0.7115]` | `3,157` | `24` | `2000` |
| Student soft (primary) | `js_other` | `0.5450` | `[0.4980, 0.5917]` | `22,008` | `24` | `2000` |
| Student soft (primary) | `rate_same` | `0.4563` | `[0.3888, 0.5219]` | `5,358` | `24` | `2000` |
| Student soft (primary) | `rate_cross` | `0.3148` | `[0.2465, 0.3920]` | `41,292` | `24` | `2000` |
| Student hard (`argmax`) | `Δ_cohesion_cosine` | `0.1691` | `[0.1213, 0.2121]` | `3,157` | `24` | `2000` |
| Student hard (`argmax`) | `Δ_cohesion_js` | `0.1629` | `[0.1161, 0.2051]` | `3,157` | `24` | `2000` |
| Student hard (`argmax`) | `Δ_same_para` | `0.1416` | `[0.0920, 0.1860]` | `5,358` | `24` | `2000` |
| Student hard (`argmax`) | `Δ_para_ll` | `-0.2015` | `[-0.2498, -0.1300]` | `3,157` | `24` | `2000` |
| Student hard (`argmax`) | `cosine_same` | `0.5705` | `[0.5111, 0.6125]` | `3,157` | `24` | `2000` |
| Student hard (`argmax`) | `cosine_other` | `0.4014` | `[0.3343, 0.4742]` | `22,008` | `24` | `2000` |
| Student hard (`argmax`) | `js_same` | `0.5555` | `[0.4947, 0.5998]` | `3,157` | `24` | `2000` |
| Student hard (`argmax`) | `js_other` | `0.3926` | `[0.3266, 0.4645]` | `22,008` | `24` | `2000` |
| Student hard (`argmax`) | `rate_same` | `0.4563` | `[0.3888, 0.5219]` | `5,358` | `24` | `2000` |
| Student hard (`argmax`) | `rate_cross` | `0.3148` | `[0.2465, 0.3920]` | `41,292` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_cohesion_cosine` | `0.1522` | `[0.1221, 0.1754]` | `4,962` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_cohesion_js` | `0.1306` | `[0.1074, 0.1502]` | `4,962` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_same_para` | `0.1263` | `[0.0903, 0.1531]` | `10,544` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_para_ll` | `-0.1694` | `[-0.2082, -0.1140]` | `4,962` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `cosine_same` | `0.6570` | `[0.6181, 0.6908]` | `4,962` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `cosine_other` | `0.5048` | `[0.4588, 0.5562]` | `41,646` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `js_same` | `0.6805` | `[0.6497, 0.7096]` | `4,962` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `js_other` | `0.5499` | `[0.5136, 0.5906]` | `41,646` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `rate_same` | `0.4197` | `[0.3604, 0.4622]` | `10,544` | `24` | `2000` |
| Student soft (all eligible, diagnostic) | `rate_cross` | `0.2934` | `[0.2307, 0.3630]` | `94,029` | `24` | `2000` |

#### Home-paragraph ranking and planted cross-paragraph intruder recovery (`role_loo`)

| Arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws | Chance top-1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Teacher (agreed) | `home_pair_acc` | `0.6705` | `[0.6356, 0.7008]` | `22,008` | `24` | `2000` | `0.5000` |
| Teacher (agreed) | `home_top1_acc` | `0.3156` | `[0.2574, 0.3564]` | `3,157` | `24` | `2000` | `0.2080` |
| Teacher (agreed) | `intruder_auc` | `0.6066` | `[0.5832, 0.6471]` | `191` | `24` | `2000` | `0.5000` |
| Teacher (agreed) | `intruder_top1` | `0.3756` | `[0.3477, 0.4230]` | `191` | `24` | `2000` | `0.2449` |
| Student soft (primary) | `home_pair_acc` | `0.6273` | `[0.5916, 0.6582]` | `22,008` | `24` | `2000` | `0.5000` |
| Student soft (primary) | `home_top1_acc` | `0.2791` | `[0.2241, 0.3184]` | `3,157` | `24` | `2000` | `0.2080` |
| Student soft (primary) | `intruder_auc` | `0.6036` | `[0.5610, 0.6401]` | `191` | `24` | `2000` | `0.5000` |
| Student soft (primary) | `intruder_top1` | `0.4136` | `[0.3485, 0.4645]` | `191` | `24` | `2000` | `0.2559` |
| Student hard (`argmax`) | `home_pair_acc` | `0.6215` | `[0.5955, 0.6463]` | `22,008` | `24` | `2000` | `0.5000` |
| Student hard (`argmax`) | `home_top1_acc` | `0.2813` | `[0.2183, 0.3274]` | `3,157` | `24` | `2000` | `0.2080` |
| Student hard (`argmax`) | `intruder_auc` | `0.5828` | `[0.5425, 0.6147]` | `191` | `24` | `2000` | `0.5000` |
| Student hard (`argmax`) | `intruder_top1` | `0.3566` | `[0.3043, 0.4110]` | `191` | `24` | `2000` | `0.2559` |
| Student soft (all eligible, diagnostic) | `home_pair_acc` | `0.6374` | `[0.6208, 0.6518]` | `41,646` | `24` | `2000` | `0.5000` |
| Student soft (all eligible, diagnostic) | `home_top1_acc` | `0.2749` | `[0.2109, 0.3230]` | `4,962` | `24` | `2000` | `0.1886` |
| Student soft (all eligible, diagnostic) | `intruder_auc` | `0.6288` | `[0.5732, 0.6659]` | `246` | `24` | `2000` | `0.5000` |
| Student soft (all eligible, diagnostic) | `intruder_top1` | `0.4106` | `[0.3495, 0.4504]` | `246` | `24` | `2000` | `0.2326` |
| Paired contrast (`soft - hard`) | `soft_minus_hard_home_pair_acc` | `0.0058` | `[-0.0101, 0.0243]` | `22,008` | `24` | `2000` | `0.0000` |

### Public OOD-01 — Part B (`public_ood`)

#### Eligible multi-paragraph counts

| Arm | Docs | Eligible sections | Eligible paragraphs | Eligible sentences |
| --- | ---: | ---: | ---: | ---: |
| Teacher (agreed) | `40` | `181` | `506` | `1,657` |
| Student soft (primary) | `40` | `181` | `506` | `1,657` |
| Student hard (`argmax`) | `40` | `181` | `506` | `1,657` |
| Student soft (all eligible, diagnostic) | `40` | `220` | `718` | `2,821` |

#### Paragraph role cohesion

| Arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| Teacher (agreed) | `Δ_cohesion_cosine` | `0.1982` | `[0.1552, 0.2360]` | `1,657` | `40` | `2000` |
| Teacher (agreed) | `Δ_cohesion_js` | `0.1929` | `[0.1505, 0.2296]` | `1,657` | `40` | `2000` |
| Teacher (agreed) | `Δ_same_para` | `0.1820` | `[0.1388, 0.2242]` | `2,511` | `40` | `2000` |
| Teacher (agreed) | `Δ_para_ll` | `-0.0632` | `[-0.0980, -0.0306]` | `1,657` | `40` | `2000` |
| Teacher (agreed) | `cosine_same` | `0.5097` | `[0.4782, 0.5402]` | `1,657` | `40` | `2000` |
| Teacher (agreed) | `cosine_other` | `0.3115` | `[0.2799, 0.3468]` | `3,381` | `40` | `2000` |
| Teacher (agreed) | `js_same` | `0.4961` | `[0.4646, 0.5277]` | `1,657` | `40` | `2000` |
| Teacher (agreed) | `js_other` | `0.3032` | `[0.2731, 0.3371]` | `3,381` | `40` | `2000` |
| Teacher (agreed) | `rate_same` | `0.4217` | `[0.3804, 0.4665]` | `2,511` | `40` | `2000` |
| Teacher (agreed) | `rate_cross` | `0.2397` | `[0.2118, 0.2719]` | `5,373` | `40` | `2000` |
| Student soft (primary) | `Δ_cohesion_cosine` | `0.1407` | `[0.1043, 0.1757]` | `1,657` | `40` | `2000` |
| Student soft (primary) | `Δ_cohesion_js` | `0.1330` | `[0.1008, 0.1643]` | `1,657` | `40` | `2000` |
| Student soft (primary) | `Δ_same_para` | `0.1331` | `[0.0943, 0.1753]` | `2,511` | `40` | `2000` |
| Student soft (primary) | `Δ_para_ll` | `-0.0862` | `[-0.1167, -0.0565]` | `1,657` | `40` | `2000` |
| Student soft (primary) | `cosine_same` | `0.5261` | `[0.4988, 0.5519]` | `1,657` | `40` | `2000` |
| Student soft (primary) | `cosine_other` | `0.3855` | `[0.3574, 0.4129]` | `3,381` | `40` | `2000` |
| Student soft (primary) | `js_same` | `0.5541` | `[0.5298, 0.5776]` | `1,657` | `40` | `2000` |
| Student soft (primary) | `js_other` | `0.4211` | `[0.3974, 0.4457]` | `3,381` | `40` | `2000` |
| Student soft (primary) | `rate_same` | `0.3680` | `[0.3310, 0.4103]` | `2,511` | `40` | `2000` |
| Student soft (primary) | `rate_cross` | `0.2349` | `[0.2102, 0.2602]` | `5,373` | `40` | `2000` |
| Student hard (`argmax`) | `Δ_cohesion_cosine` | `0.1260` | `[0.0858, 0.1639]` | `1,657` | `40` | `2000` |
| Student hard (`argmax`) | `Δ_cohesion_js` | `0.1221` | `[0.0825, 0.1604]` | `1,657` | `40` | `2000` |
| Student hard (`argmax`) | `Δ_same_para` | `0.1331` | `[0.0943, 0.1753]` | `2,511` | `40` | `2000` |
| Student hard (`argmax`) | `Δ_para_ll` | `-0.0862` | `[-0.1167, -0.0565]` | `1,657` | `40` | `2000` |
| Student hard (`argmax`) | `cosine_same` | `0.4418` | `[0.4073, 0.4746]` | `1,657` | `40` | `2000` |
| Student hard (`argmax`) | `cosine_other` | `0.3157` | `[0.2874, 0.3447]` | `3,381` | `40` | `2000` |
| Student hard (`argmax`) | `js_same` | `0.4278` | `[0.3933, 0.4614]` | `1,657` | `40` | `2000` |
| Student hard (`argmax`) | `js_other` | `0.3057` | `[0.2796, 0.3327]` | `3,381` | `40` | `2000` |
| Student hard (`argmax`) | `rate_same` | `0.3680` | `[0.3310, 0.4103]` | `2,511` | `40` | `2000` |
| Student hard (`argmax`) | `rate_cross` | `0.2349` | `[0.2102, 0.2602]` | `5,373` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_cohesion_cosine` | `0.1356` | `[0.1121, 0.1583]` | `2,821` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_cohesion_js` | `0.1230` | `[0.1011, 0.1445]` | `2,821` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_same_para` | `0.1025` | `[0.0778, 0.1294]` | `5,613` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `Δ_para_ll` | `-0.0831` | `[-0.1091, -0.0591]` | `2,821` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `cosine_same` | `0.5393` | `[0.5210, 0.5571]` | `2,821` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `cosine_other` | `0.4037` | `[0.3872, 0.4227]` | `7,137` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `js_same` | `0.5726` | `[0.5562, 0.5885]` | `2,821` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `js_other` | `0.4496` | `[0.4339, 0.4665]` | `7,137` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `rate_same` | `0.3242` | `[0.2990, 0.3508]` | `5,613` | `40` | `2000` |
| Student soft (all eligible, diagnostic) | `rate_cross` | `0.2218` | `[0.2083, 0.2361]` | `12,852` | `40` | `2000` |

#### Home-paragraph ranking and planted cross-paragraph intruder recovery (`role_loo`)

| Arm | Metric | Estimate (4 dec) | 95% CI (4 dec) | `n` | Docs | Draws | Chance top-1 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Teacher (agreed) | `home_pair_acc` | `0.6387` | `[0.6090, 0.6683]` | `3,381` | `40` | `2000` | `0.5000` |
| Teacher (agreed) | `home_top1_acc` | `0.5122` | `[0.4660, 0.5575]` | `1,657` | `40` | `2000` | `0.3692` |
| Teacher (agreed) | `intruder_auc` | `0.6264` | `[0.5938, 0.6575]` | `181` | `40` | `2000` | `0.5000` |
| Teacher (agreed) | `intruder_top1` | `0.3960` | `[0.3489, 0.4426]` | `181` | `40` | `2000` | `0.2537` |
| Student soft (primary) | `home_pair_acc` | `0.6102` | `[0.5760, 0.6406]` | `3,381` | `40` | `2000` | `0.5000` |
| Student soft (primary) | `home_top1_acc` | `0.4683` | `[0.4251, 0.5103]` | `1,657` | `40` | `2000` | `0.3692` |
| Student soft (primary) | `intruder_auc` | `0.6367` | `[0.5862, 0.6875]` | `181` | `40` | `2000` | `0.5000` |
| Student soft (primary) | `intruder_top1` | `0.4144` | `[0.3503, 0.4815]` | `181` | `40` | `2000` | `0.2507` |
| Student hard (`argmax`) | `home_pair_acc` | `0.6026` | `[0.5655, 0.6390]` | `3,381` | `40` | `2000` | `0.5000` |
| Student hard (`argmax`) | `home_top1_acc` | `0.4718` | `[0.4232, 0.5197]` | `1,657` | `40` | `2000` | `0.3692` |
| Student hard (`argmax`) | `intruder_auc` | `0.5672` | `[0.5328, 0.6041]` | `181` | `40` | `2000` | `0.5000` |
| Student hard (`argmax`) | `intruder_top1` | `0.3367` | `[0.2850, 0.3906]` | `181` | `40` | `2000` | `0.2507` |
| Student soft (all eligible, diagnostic) | `home_pair_acc` | `0.6087` | `[0.5839, 0.6320]` | `7,137` | `40` | `2000` | `0.5000` |
| Student soft (all eligible, diagnostic) | `home_top1_acc` | `0.4428` | `[0.4007, 0.4813]` | `2,821` | `40` | `2000` | `0.3315` |
| Student soft (all eligible, diagnostic) | `intruder_auc` | `0.6101` | `[0.5632, 0.6587]` | `220` | `40` | `2000` | `0.5000` |
| Student soft (all eligible, diagnostic) | `intruder_top1` | `0.3545` | `[0.2965, 0.4155]` | `220` | `40` | `2000` | `0.2195` |
| Paired contrast (`soft - hard`) | `soft_minus_hard_home_pair_acc` | `0.0075` | `[-0.0141, 0.0296]` | `3,381` | `40` | `2000` | `0.0000` |


## 4. Private Step 2 artifact digests

All private artifacts live under `/work/embed-write/output/moves/mv142-r313/` (`2` files total; `freeze.json` unchanged from Step 1):

```text
a7b6c48e6013e0352b958f44520d25e62327ebfd633a1b68c164af4ad00549ec  output/moves/mv142-r313/freeze.json
3805a541347d8dd9d4a4087d23c7675698a6451e02ef1892386ca769c220fe51  output/moves/mv142-r313/results.json
```

## 5. Limits, caveats, and next step

- **LLM-built and provisional:** both discovery and public OOD-01 reference roles (`MV-134`) are two local language models agreeing, and student predictions come from `MV-135` OOF and the `MV-141`-cleared `MV-135` production serve bundle. **No person judged a sentence.**
- **Not a `G-05` pass:** unwired by design in product code; changes no flag, gate, or default.
- **`test_half` untouched:** locked private `test_half` (`29` documents) and `MV-33` (`7` documents) were never opened; only their document IDs were compared (`0` overlap). Zero corpus document IDs appear in this record.
- **Role-only placement:** Part B evaluates role-only paragraph cohesion and planted cross-paragraph misplacement (`MV-85` role-only protocol); marks and lexical/embedding signals are out of scope here.
- **Unaudited:** independent D-023 clean-room audit is required before any downstream row relies on these results.
