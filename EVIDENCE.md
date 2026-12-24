# Evidence

> **[A→H] Notice:** Generated mechanically from `experiments/results/G-*.md` by `python3 -m service.evidence_doc`. Expert review and confirmation of `EVIDENCE.md` is required before any gated feature ships. Each gate and feature is reported separately with zero aggregate or combined quality scores (invariant I8). A feature that cannot be described here with its gate, numbers/basis, and known limits does not ship (invariant I6).

- **Status:** 0 shipped feature(s), 1/12 gate(s) passed, 0 violation(s).
- **Note:** [A→H] Generated from experiments/results/G-*.md; expert review and confirmation of EVIDENCE.md is required before any gated feature ships. Invariant I6 enforced (features default off until every bound gate reads passed); zero aggregate scores (I8).

## Shipped Features

0 gated features are currently shipped (1/12 gates read `passed`).

## Feature Gate Matrix

| Feature | Source | Gate(s) | Gate status | Enabled | Shipped | Known limits |
| --- | --- | --- | --- | --- | --- | --- |
| `move` | `signal_flags` | G-01, G-04 | not passed | no | no | G-01: LLM-built, no expert judgment: the marker words, the contrast pairs, the stand-in reads and every figure were made by language models and code; no person labelled a sentence.; D-032 caution on the general T3 pass: the pass is a lift of 0.367 over controls on 30 against 30 (95 % interval abo... |
| `redundancy` | `signal_flags` | G-04 | not passed | no | no | none recorded |
| `register_fit` | `signal_flags` | G-06 | not passed | no | no | none recorded |
| `sequence_fit` | `signal_flags` | G-05 | not passed | no | no | none recorded |
| `support` | `signal_flags` | G-07 | not passed | no | no | none recorded |
| `topic` | `signal_flags` | G-11 | not passed | no | no | none recorded |

## Gate Evidence Summary

| Gate | Result file | Passed | Verdict | Numbers / basis | Known limits |
| --- | --- | --- | --- | --- | --- |
| G-01 | `experiments/results/G-01.md` | no | **provisionally passed**, read by `experiments.gates.g01.gate_reading` (D-030 item 12) from the figures above; LLM-built, no expert judgment. A reading, not a registry status: the planner and the oper | attribution_frame (level: score at or above the median of the document's reference sentences; outcome: provisional detector (T3 or T4 not met)); **T1: pass**; T1 separation: 0.759 (95% CI [0.738, 0.7733]), n=3296. Population: sentence list version 3, 40766 kept sentences; 3296 marked sentences at... | LLM-built, no expert judgment: the marker words, the contrast pairs, the stand-in reads and every figure were made by language models and code; no person labelled a sentence.; D-032 caution on the general T3 pass: the pass is a lift of 0.367 over controls on 30 against 30 (95 % interval about 0.1... |
| G-02 | missing | no | - | none recorded | none recorded |
| G-03 | `experiments/results/G-03.md` | yes | passed (operator ruling D-193, 2026-12-24) — all alternative candidates and arms are eliminated, 128-dim PCA retains role quality (loss under 0.03 on BM-08 and MV-137), and warm RTX 3090 embed latency | Public abstracts (`BM-06`–`BM-09`, n=3375 sentences in 521 abstracts): `BAAI/bge-m3` baseline achieves Task 1 macro-F1 `0.5794` (`0.6329` with position/length) and Task 2 P@5 `0.4744`. `Qwen3-Embedding-0.6B` delta: Task 1 `-0.0172` (95% CI [-0.0362, 0.0026]), Task 2 `-0.0304` (95% CI [-0.0408, -0... | none recorded |
| G-04 | missing | no | - | none recorded | none recorded |
| G-05 | missing | no | - | none recorded | none recorded |
| G-06 | missing | no | - | none recorded | none recorded |
| G-07 | missing | no | - | none recorded | none recorded |
| G-08 | missing | no | - | none recorded | none recorded |
| G-09 | missing | no | - | none recorded | none recorded |
| G-10 | missing | no | - | none recorded | none recorded |
| G-11 | missing | no | - | none recorded | none recorded |
| G-12 | missing | no | - | none recorded | none recorded |
