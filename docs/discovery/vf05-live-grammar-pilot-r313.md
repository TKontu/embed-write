# VF-05 Live Public-OOD Grammar-Correction Pilot (R313/A780)

> **Epistemic basis (I4 / I6):** All figures in this note are **LLM-built / public-OOD synthetic perturbation provisional (`expert_count = 0`, `$0.00` USD, not a `G-02` gate verdict)**. Zero private corpus text and zero `test_half` rows were touched. `experiments/results/G-02.md` remains absent and `VF-05` stays default-OFF (`require_gate=True`).

## 1. Scope & Provenance

- **Assignment:** `R313/A780` (`VF-05-live-grammar-pilot`)
- **Modules exercised end-to-end:**
  - `service/grammar_check.py` (`VF-05`: `check_grammar`, `derive_edits`, `grammar_axis_entry`)
  - `service/support_check.py` (`VF-03`: `extract_support`, `support_diff`)
  - `service/length_delta.py` (`VF-06`: `count_words`, `length_delta`)
  - `service/verify_panel.py` (`VF-07`: `build_full_panel(..., grammar_kwargs=...)`)
  - `generation/llm_client.py` (`GE-04`: `LLMClient` bounded local-only transport)
  - `service/live_grammar_pilot.py` (offline CLI pilot, unwired in live UI by design until `G-02` passes)
- **Population:** `80` controlled items derived from `40` distinct public open-license OOD-01 documents (`1` sentence per document, `10`–`35` words, seed `313780`) streamed read-only from `/work/embed-write/output/distill-r313/documents.jsonl` and `/work/embed-write/output/moves/mv136-r313/public.jsonl`.
  - `40` `clean_original` unmodified sentences (measures false-positive / over-editing rate).
  - `40` `perturbed_grammar` sentences stratified evenly (`10` each) across `4` deterministic single-defect categories (`duplicated_word`, `article_a_an`, `subject_verb_or_aux`, `missing_terminal_punct`).
  - `38 / 40` sampled documents (`76 / 80` items) contain literal `VF-03` support tokens (numbers, units, percentages, links, or citation keys).
- **Compute & Lease (`D-069` / `D-089` / `D-196`):**
  - **Lease ID:** `ad3816dae6` (`claim: llm=gemma-26b-gguf`, `GQ_MODEL=gemma-26b-gguf`, local `llama-swap` gateway `192.168.0.94`, temperature `0.0`, seed `0`, offline `$0.00` USD).
  - **Unload outcome (inside lease):** `unloaded: c0.gemma-26b-gguf` via `python3 scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`.
  - **Artifact:** `/work/embed-write/output/vf05-grammar-pilot-r313/summary.json` (`0o600`, counts-only, zero raw text)
  - **Artifact SHA-256:** `705d320e4c14615e549dea6af10a2ba69c26f323ceb389eabc37c1eca929d952`

## 2. Detection & Restoration Metrics (LLM-built / Public-OOD Synthetic Provisional)

Reference: deterministic single-defect synthetic perturbations vs. unmodified public OOD-01 originals (`n = 80`: `40` perturbed, `40` clean; `expert_count = 0`).

| Metric | Value | Counts / Basis |
| --- | --- | --- |
| True Positives (`TP`) | `34` | Perturbed sentences where `not result.clean` |
| False Positives (`FP`) | `8` | Clean sentences edited (`over-editing`) |
| True Negatives (`TN`) | `32` | Clean sentences left unchanged |
| False Negatives (`FN`) | `6` | Perturbed sentences left unchanged |
| Detection Precision | `0.8095` | `34 / (34 + 8)` |
| Detection Recall | `0.8500` | `34 / (34 + 6)` |
| Detection F1 | `0.8293` | Harmonic mean of precision and recall |
| False-Positive (Over-Editing) Rate | `0.2000` | `8 / 40` on `clean_original` |
| Exact Restoration Rate | `0.7500` | `30 / 40` (`corrected == reference_clean_text`) |
| Edit-Span Overlap Rate | `0.8000` | `32 / 40` (`GrammarEdit` overlaps injected span) |

### Per-Defect-Category Breakdown (`n = 10` per category)

| Defect Category | `n` | Detected | Recall | Exact Restored | Exact Restoration Rate | Span Overlap | Span Overlap Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `duplicated_word` | `10` | `10` | `1.0000` | `9` | `0.9000` | `10` | `1.0000` |
| `missing_terminal_punct` | `10` | `10` | `1.0000` | `10` | `1.0000` | `10` | `1.0000` |
| `subject_verb_or_aux` | `10` | `9` | `0.9000` | `7` | `0.7000` | `8` | `0.8000` |
| `article_a_an` | `10` | `5` | `0.5000` | `4` | `0.4000` | `4` | `0.4000` |

## 3. Orthogonal Verification Axes (`VF-03`, `VF-06`, `VF-07` — Never Combined, I8)

### `VF-03` Literal Support Preservation (`support_diff(reference_clean_text, corrected)`)

- **All items (`n = 80`):** `80 / 80` preserved (`1.0000`), `0` items with missing support tokens, `0` items with added support tokens.
- **Items with literal support tokens (`n = 76`):** `76 / 76` preserved (`1.0000`). Grammar correction by `gemma-26b-gguf` did not corrupt any literal number, unit, percentage, link, or citation key in this pilot.

### `VF-06` Length Delta (`length_delta(input_text, corrected)`)

| Subset | Metric | Count | Min | Median | P95 | Max | Zero-Delta Count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `clean_original` | `word_delta` | `40` | `-1` | `0.0` | `0.0` | `1` | `37` |
| `clean_original` | `char_delta` | `40` | `-5` | `0.0` | `1.0` | `3` | `32` |
| `perturbed_grammar` | `word_delta` | `40` | `-1` | `0.0` | `0.0` | `1` | `27` |
| `perturbed_grammar` | `char_delta` | `40` | `-17` | `-0.5` | `1.0` | `6` | `6` |

### `VF-05` + `VF-07` `I6` Gate Enforcement (`build_full_panel(..., grammar_kwargs=...)`)

- **Default (`require_gate=True`, `experiments/results/G-02.md` absent):**
  - `Grammar` entry status: `not_available`
  - `Grammar` entry value: `None`
  - Underlying `corrector_fn` invocations: `0`
- **Explicit in-memory bypass (`require_gate=False`):**
  - `Grammar` entry status: `ok`, confidence: `model-correction`, note confirms `I5` reporting-only semantics (`never auto-applied`).
  - `Support preserved` and `Length delta` axes both `ok`; all `6` §5.9 axes emitted side-by-side without aggregation (`I8`).

## 4. Runtime & Error Telemetry

- **Total calls:** `80` (`0` transport errors, `3` JSON parse errors -> `0.0375` error rate; parse errors fell back cleanly to returning the input unchanged).
- **Total wall time:** `87.40 s` (includes initial cold model load on call 1).
- **Per-sentence latency (ms):** min `317.93`, median `541.88`, p95 `919.59`, max `41388.72` (cold load).

## 5. Observations & Residuals

1. **Over-editing risk (`FP rate = 0.2000` on `clean_original`) confirms `I5` and `G-02`:** Even with a conservative prompt at `temperature=0.0`, `gemma-26b-gguf` proposed minor stylistic/punctuation edits on `8 / 40` unmodified public OOD-01 sentences. Auto-applying grammar edits without expert review would introduce unwanted churn.
2. **Category asymmetry:** `duplicated_word` (`1.0000` recall) and `missing_terminal_punct` (`1.0000` recall / `1.0000` exact restoration) were caught reliably, `subject_verb_or_aux` reached `0.9000` recall, while `article_a_an` reached only `0.5000` recall (`0.4000` exact restoration). Future `G-02` evaluation should compare specialized GEC models or prompt/decoding adjustments against expert-judged passages.
3. **Provisional basis only:** Synthetic single-defect perturbations on public OOD-01 text cannot substitute for expert-judged `G-02` evaluation on the private corpus (`expert_count = 0`).
4. **JSON formatting failures (`3 / 80`):** `3.75%` of replies failed strict `{"corrected": "..."}` JSON parsing; schema-constrained decoding (`response_format`) is a straightforward follow-up if `G-02` proceeds with an LLM corrector.

---

## 6. Calibrated Prompt Comparison (`R313/A799`)

> **Epistemic basis (I4 / I6):** All figures in this section are **LLM-built / public-OOD synthetic perturbation provisional (`expert_count = 0`, `$0.00` USD, not a `G-02` gate verdict)**. Evaluated on the exact same deterministic `80`-item public open-license OOD-01 set (`40` clean + `40` single-defect perturbed across `40` docs, seed `313780`) as `R313/A780`. Zero private corpus text and zero `test_half` rows were touched. `experiments/results/G-02.md` remains absent and `VF-05` stays default-OFF (`require_gate=True`).

### Scope, Lease & Artifact Provenance

- **Assignment:** `R313/A799` (`VF-05-grammar-prompt-calibration`)
- **Changes evaluated:** `--prompt-mode calibrated` (strict minimal-edit 4-defect prompt with explicit verbatim preservation and single-line JSON instruction) plus bounded strict JSON extraction and single-attempt malformed-JSON retry in `service/live_grammar_pilot.py` (`baseline` remains default for 100% backward compatibility).
- **Compute & Lease (`D-069` / `D-089` / `D-196`):**
  - **Lease ID:** `2ca1d0e0a8` (`claim: llm=gemma-26b-gguf`, `GQ_MODEL=gemma-26b-gguf`, local `llama-swap` gateway `192.168.0.94`, temperature `0.0`, seed `0`, offline `$0.00` USD).
  - **Unload outcome (inside lease):** `unloaded: c0.gemma-26b-gguf` via `python3 scripts/llm_unload.py "$GQ_MODEL" --own-leases 1`.
  - **Artifact:** `/work/embed-write/output/vf05-grammar-pilot-r313/calibrated_summary.json` (`0o600`, counts-only, zero raw text, embeds paired `baseline_comparison`).
  - **Artifact SHA-256:** `076a92e0f1e037064fc9d6b08e1c469e8ef7cc73cb0a591ffdc46d9d5c5414cc`

### Paired Baseline (`R313/A780`) vs. Calibrated (`R313/A799`) Metrics (`n = 80`)

| Metric | Baseline (`A780`) | Calibrated (`A799`) | Delta (`Cal - Base`) |
| --- | --- | --- | --- |
| True Positives (`TP`) | `34` | `33` | `-1` |
| False Positives (`FP`) | `8` | `1` | `-7` |
| True Negatives (`TN`) | `32` | `39` | `+7` |
| False Negatives (`FN`) | `6` | `7` | `+1` |
| Detection Precision | `0.8095` | `0.9706` | `+0.1611` |
| Detection Recall | `0.8500` | `0.8250` | `-0.0250` |
| Detection F1 | `0.8293` | `0.8919` | `+0.0626` |
| Clean False-Positive Rate | `0.2000` (`8/40`) | `0.0250` (`1/40`) | `-0.1750` |
| Exact Restoration Rate | `0.7500` (`30/40`) | `0.7500` (`30/40`) | `0.0000` |
| Edit-Span Overlap Rate | `0.8000` (`32/40`) | `0.8000` (`32/40`) | `0.0000` |
| JSON Parse Errors | `3 / 80` (`3.75%`) | `0 / 80` (`0.00%`) | `-3` (`0` retries needed) |
| `VF-03` Support Preserved (all / with tokens) | `1.0000` (`80/80`, `76/76`) | `1.0000` (`80/80`, `76/76`) | `0.0000` |
| `I6` `G-02` Default-OFF (`require_gate=True`) | `true` (`0` calls) | `true` (`0` calls) | unchanged |
| Latency Median / P95 (ms) | `541.88` / `919.59` | `517.45` / `703.78` | `-24.43` / `-215.81` |

### Per-Defect-Category Comparison (`n = 10` per category)

| Defect Category | Baseline Recall | Calibrated Recall | Delta Recall | Baseline Exact | Calibrated Exact | Delta Exact |
| --- | --- | --- | --- | --- | --- | --- |
| `duplicated_word` | `1.0000` (`10/10`) | `1.0000` (`10/10`) | `0.0000` | `0.9000` | `0.9000` | `0.0000` |
| `missing_terminal_punct` | `1.0000` (`10/10`) | `1.0000` (`10/10`) | `0.0000` | `1.0000` | `1.0000` | `0.0000` |
| `article_a_an` | `0.5000` (`5/10`) | `0.6000` (`6/10`) | `+0.1000` | `0.4000` | `0.6000` | `+0.2000` |
| `subject_verb_or_aux` | `0.9000` (`9/10`) | `0.7000` (`7/10`) | `-0.2000` | `0.7000` | `0.5000` | `-0.2000` |

### Calibrated Findings & Remaining Residuals

1. **Over-editing reduced by 87.5% (`FP 8/40 -> 1/40`, precision `0.8095 -> 0.9706`, F1 `0.8293 -> 0.8919`):** The calibrated minimal-edit prompt cut clean-sentence false positives from `0.2000` to `0.0250` while keeping exact restoration (`0.7500`), span overlap (`0.8000`), and `VF-03` literal support preservation (`1.0000`) intact.
2. **JSON formatting errors eliminated (`3/80 -> 0/80`):** All `80/80` replies parsed cleanly on the first attempt (`json_retries = 0`, `parse_errors = 0`, `transport_errors = 0`). The bounded single-attempt retry path remains tested offline for resilience.
3. **Remaining category recall tradeoff (`article_a_an` `0.6000`, `subject_verb_or_aux` `0.7000`):** `article_a_an` improved (`+0.1000` recall, `+0.2000` exact restoration and span overlap), while `subject_verb_or_aux` dipped (`0.9000 -> 0.7000`) under stricter minimal-edit framing. (An earlier stricter-first-rule draft in lease `76c261971c` achieved `0/40` FP and `0.8000` `article_a_an` recall, but dropped `subject_verb_or_aux` to `0.2000` and F1 to `0.8060`; the balanced checklist ordering recovers F1 to `0.8919`.) Further gains on `article_a_an` and `subject_verb_or_aux` likely require a dedicated GEC model or grammar-constrained evaluation under `G-02` on expert-judged passages (`expert_count = 0` remains provisional).
