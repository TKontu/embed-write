"""D-192 Priority 1 (LY-01): Same-Section Natural Continuation vs Abstractive Paraphrase NLI Contrast.

Offline, local-only validation pilot directly closing Residual #2 from R313/A796:
evaluates ``analysis.fluff_pacing.detect_fluff`` (``contextual_restatement``)
with live RTX 3090 batched ``DeBERTa-v3-large-mnli-fever-anli-ling-wanli`` NLI
comparing local-LLM abstractive paraphrases against:

  - **Contrast A (paired next sentence):** the actual natural sentence
    immediately following ``anchor_node_id`` in the same public OOD-01 section
    (falling back cleanly and counting any section where ``anchor_node_id`` is
    the final sentence).
  - **Contrast B (full-section natural pool):** all natural non-initial
    sentences across those 40 public OOD-01 sections evaluated through
    ``detect_fluff`` (``context_window=3``), giving exact operating-point FP
    rates at every threshold ``0.50``--``0.95`` beside paraphrase recall.

Subcommand (under a clean ``gq`` ``gpu.3090:1`` lease per D-069)::

    /opt/venv/bin/python3 -m analysis.live_fluff_same_section_pilot run \\
      --out /work/embed-write/output/d192-fluff-same-section-pilot-r313

Invariants enforced:
  - I4: ``DiagnosticSignal`` carries ``confidence``, ``method_ref``, ``layer``.
  - I6: ``DEFAULT_FLUFF_FLAG`` remains default-OFF; ``analysis.signals`` is
    never mutated.
  - I8 & D-197: zero I8 banned words and zero D-197 directive terms in any
    emitted label, reason, message, or counts-only ``summary.json``.
  - I9: zero top-level ``torch``, ``transformers``, ``onnxruntime``, or
    ``numpy`` imports; lazy GPU NLI loader enforces ``local_files_only=True``
    and fails fast if ``id2label`` lacks ``"entail"``; refuses private/corpus/
    ``test_half`` inputs and tracked-repo outputs; streams ``public.jsonl``
    line-by-line keeping only the target sections in memory.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from analysis.fluff_pacing import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_ENTAILMENT_THRESHOLD,
    DEFAULT_MAX_CONCRETE_DENSITY,
    FluffCandidate,
    SentenceInfo,
    detect_fluff,
)
from analysis.live_fluff_paraphrase_pilot import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LOW_JACCARD_CUTOFF,
    DEFAULT_MAX_JACCARD,
    DEFAULT_NLI_MODEL_ID,
    DEFAULT_PUBLIC_JSONL,
    DEFAULT_SWEEP_THRESHOLDS,
    PublicSection,
    _RecordingBatchNli,
    _check_invariants_on_candidates,
    _current_peak_vram_mb,
    _has_forbidden_token,
    _normalize_section_type,
    _normalize_sentence,
    _preceding_context,
    _split_sentences,
    _utc_now_iso,
    binary_classification_metrics,
    check_paraphrase_lexical_distance,
    make_live_deberta_nli_fn,
    mann_whitney_auroc,
    summarize_distribution,
    summarize_jaccard_distribution,
    validate_output_path,
    validate_public_input_path,
    write_json_atomic,
)

DEFAULT_CANDIDATES_JSONL = Path(
    "/work/embed-write/output/d192-fluff-paraphrase-pilot-r313/candidates.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(
    "/work/embed-write/output/d192-fluff-same-section-pilot-r313"
)
DEFAULT_PREFIX_SENTENCES = 12


@dataclass(frozen=True)
class ExtractedSameSectionItem:
    """Matched candidate record paired with its full public OOD-01 section."""

    index: int
    doc_id: str
    section_id: str
    section_type: str
    anchor_node_id: str
    anchor_index: int | None
    token_jaccard: float
    paraphrase_sentence: SentenceInfo
    context_sentences: tuple[SentenceInfo, ...]
    full_section: PublicSection
    paired_next_sentence: SentenceInfo | None
    paired_next_index: int | None


@dataclass(frozen=True)
class SameSectionExtractionResult:
    """Deterministic extraction summary over matched public OOD-01 sections."""

    items: tuple[ExtractedSameSectionItem, ...]
    n_matched_sections: int
    n_paired_next: int
    n_anchor_final_sentence: int
    n_missing_anchor: int
    n_full_section_sentences: int
    n_full_section_non_initial: int


def load_accepted_candidates(
    candidates_path: str | Path = DEFAULT_CANDIDATES_JSONL,
    *,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
) -> tuple[list[dict[str, Any]], str, dict[str, int]]:
    """Load accepted non-verbatim abstractive paraphrase candidates from JSONL."""
    resolved = validate_public_input_path(candidates_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Candidates JSONL not found: {resolved}")

    hasher = hashlib.sha256()
    accepted: list[dict[str, Any]] = []
    n_total = 0
    n_rejected = 0
    n_verbatim = 0

    with resolved.open("rb") as fh:
        for raw_bytes in fh:
            hasher.update(raw_bytes)
            line = raw_bytes.decode("utf-8").strip()
            if not line:
                continue
            n_total += 1
            rec = json.loads(line)
            ok, reason, jacc = check_paraphrase_lexical_distance(
                str(rec.get("anchor_text") or ""),
                str(rec.get("paraphrase_text") or ""),
                max_jaccard=max_jaccard,
            )
            if reason == "verbatim_copy":
                n_verbatim += 1
            if rec.get("accepted") and ok:
                enriched = dict(rec)
                enriched["_computed_token_jaccard"] = jacc
                accepted.append(enriched)
            else:
                n_rejected += 1

    if not accepted:
        raise ValueError(
            "No accepted non-verbatim abstractive paraphrase candidates found"
        )

    counts = {
        "n_total_candidates": n_total,
        "n_accepted_candidates": len(accepted),
        "n_rejected_candidates": n_rejected,
        "n_verbatim_candidates": n_verbatim,
    }
    return accepted, hasher.hexdigest(), counts


def stream_target_public_sections(
    public_jsonl: str | Path,
    target_keys: set[tuple[str, str]],
) -> tuple[dict[tuple[str, str], PublicSection], str]:
    """Stream public.jsonl line-by-line keeping only target (doc_id, section_id) sections."""
    resolved_pub = validate_public_input_path(public_jsonl)
    if not resolved_pub.is_file():
        raise FileNotFoundError(f"Public OOD JSONL not found: {resolved_pub}")

    pub_hasher = hashlib.sha256()
    sections_by_key: dict[tuple[str, str], PublicSection] = {}

    with resolved_pub.open("rb") as pfh:
        for line_no, raw_bytes in enumerate(pfh, start=1):
            pub_hasher.update(raw_bytes)
            line = raw_bytes.decode("utf-8").strip()
            if not line:
                continue
            rec = json.loads(line)
            use_val = str(rec.get("use") or "").lower()
            for tok in ("test_half", "private", "corpus"):
                if tok in use_val:
                    raise ValueError(
                        f"Refused record with forbidden use={rec.get('use')!r} at line {line_no}"
                    )
            doc_id = str(rec["doc"])
            bad_doc_tok = _has_forbidden_token(doc_id)
            if bad_doc_tok is not None:
                raise ValueError(
                    f"Refused record with forbidden doc token {bad_doc_tok!r} at line {line_no}"
                )
            sec_raw = str(rec["section"])
            sec_id = f"{doc_id}::{sec_raw}"
            key = (doc_id, sec_id)
            if key not in target_keys:
                continue

            area = str(rec.get("area") or "unknown")
            source = str(rec.get("source") or "unknown")
            sec_type = _normalize_section_type(str(rec.get("heading") or ""))

            sent_infos: list[SentenceInfo] = []
            for p_idx, para in enumerate(rec.get("paragraphs") or []):
                if isinstance(para, dict):
                    frame = para.get("frame")
                    if isinstance(frame, list) and frame:
                        raw_sents = [str(s) for s in frame]
                    elif para.get("text"):
                        raw_sents = _split_sentences(str(para["text"]))
                    else:
                        raw_sents = []
                elif isinstance(para, str):
                    raw_sents = _split_sentences(para)
                else:
                    raw_sents = []

                for s_idx, raw_sent in enumerate(raw_sents):
                    text = _normalize_sentence(raw_sent)
                    if not text:
                        continue
                    nid = f"{doc_id}__{sec_raw}__p{p_idx:04d}__s{s_idx:04d}"
                    sent_infos.append(
                        SentenceInfo(
                            node_id=nid,
                            section_id=sec_id,
                            section_type=sec_type,
                            text=text,
                            role="provide_background_or_context",
                            marks=(),
                        )
                    )

            if sent_infos:
                sections_by_key[key] = PublicSection(
                    doc_id=doc_id,
                    section_id=sec_id,
                    section_type=sec_type,
                    area=area,
                    source=source,
                    sentences=tuple(sent_infos),
                )

    return sections_by_key, pub_hasher.hexdigest()


def extract_same_section_continuations(
    candidates: Sequence[Mapping[str, Any]],
    sections_by_key: Mapping[tuple[str, str], PublicSection],
) -> SameSectionExtractionResult:
    """Deterministically match candidates by (doc_id, section_id, anchor_node_id)."""
    items: list[ExtractedSameSectionItem] = []
    n_paired_next = 0
    n_anchor_final = 0
    n_missing_anchor = 0
    n_full_sents = 0
    n_full_non_initial = 0

    for rec in candidates:
        doc_id = str(rec["doc_id"])
        section_id = str(rec["section_id"])
        key = (doc_id, section_id)
        if key not in sections_by_key:
            raise ValueError(
                f"Target section {key!r} from candidates.jsonl not found in public.jsonl"
            )
        full_sec = sections_by_key[key]
        n_full_sents += len(full_sec.sentences)
        n_full_non_initial += max(0, len(full_sec.sentences) - 1)

        anchor_nid = str(rec["anchor_node_id"])
        anchor_idx: int | None = None
        for idx, sent in enumerate(full_sec.sentences):
            if sent.node_id == anchor_nid:
                anchor_idx = idx
                break

        paired_next: SentenceInfo | None = None
        paired_next_idx: int | None = None
        if anchor_idx is None:
            n_missing_anchor += 1
        elif anchor_idx + 1 < len(full_sec.sentences):
            paired_next_idx = anchor_idx + 1
            paired_next = full_sec.sentences[paired_next_idx]
            n_paired_next += 1
        else:
            n_anchor_final += 1

        ctx_sents = tuple(
            SentenceInfo(
                node_id=str(s["node_id"]),
                section_id=str(s["section_id"]),
                section_type=str(s["section_type"]),
                text=str(s["text"]),
                role=str(s["role"]),
                marks=(),
            )
            for s in rec["context_sentences"]
        )
        para_sent = SentenceInfo(
            node_id=str(rec["paraphrase_node_id"]),
            section_id=section_id,
            section_type=str(rec["section_type"]),
            text=str(rec["paraphrase_text"]),
            role="provide_background_or_context",
            marks=(),
        )

        items.append(
            ExtractedSameSectionItem(
                index=int(rec.get("index", len(items))),
                doc_id=doc_id,
                section_id=section_id,
                section_type=str(rec["section_type"]),
                anchor_node_id=anchor_nid,
                anchor_index=anchor_idx,
                token_jaccard=float(
                    rec.get("_computed_token_jaccard", rec.get("token_jaccard", 0.0))
                ),
                paraphrase_sentence=para_sent,
                context_sentences=ctx_sents,
                full_section=full_sec,
                paired_next_sentence=paired_next,
                paired_next_index=paired_next_idx,
            )
        )

    return SameSectionExtractionResult(
        items=tuple(items),
        n_matched_sections=len(items),
        n_paired_next=n_paired_next,
        n_anchor_final_sentence=n_anchor_final,
        n_missing_anchor=n_missing_anchor,
        n_full_section_sentences=n_full_sents,
        n_full_section_non_initial=n_full_non_initial,
    )


def _metrics_with_fp_rate(
    positive_preds: Sequence[bool],
    negative_preds: Sequence[bool],
) -> dict[str, float | int]:
    base = binary_classification_metrics(positive_preds, negative_preds)
    n_neg = int(base["fp"]) + int(base["tn"])
    fp_rate = round(int(base["fp"]) / n_neg, 6) if n_neg > 0 else 0.0
    return {**base, "fp_rate": fp_rate}


def same_section_threshold_sweep(
    paraphrase_probs: Sequence[float],
    negative_probs: Sequence[float],
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep entailment threshold with TP/FP/TN/FN, precision, recall, F1, specificity, balanced_accuracy, fp_rate."""
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        fthr = float(thr)
        metrics = _metrics_with_fp_rate(
            [float(p) >= fthr for p in paraphrase_probs],
            [float(p) >= fthr for p in negative_probs],
        )
        rows.append({"threshold": round(fthr, 4), **metrics})
    return rows


def run_same_section_contrast_pilot(
    *,
    candidates_path: str | Path = DEFAULT_CANDIDATES_JSONL,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    max_concrete_density: float = DEFAULT_MAX_CONCRETE_DENSITY,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    low_jaccard_cutoff: float = DEFAULT_LOW_JACCARD_CUTOFF,
    lease_id: str | None = None,
    nli_fn: Callable[[str, str], float] | None = None,
    nli_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Contrast A (paired next sentence) and Contrast B (full-section natural pool) via detect_fluff."""
    resolved_out_dir = validate_output_path(out_dir)
    t_total = time.perf_counter()

    accepted_candidates, candidates_sha256, cand_counts = load_accepted_candidates(
        candidates_path, max_jaccard=max_jaccard
    )
    target_keys = {
        (str(rec["doc_id"]), str(rec["section_id"])) for rec in accepted_candidates
    }
    sections_by_key, public_sha256 = stream_target_public_sections(
        public_jsonl, target_keys
    )
    extraction = extract_same_section_continuations(
        accepted_candidates, sections_by_key
    )

    if nli_fn is None:
        nli_fn, loaded_meta = make_live_deberta_nli_fn(
            model_id=model_id, batch_size=batch_size
        )
        runtime_meta = dict(loaded_meta)
    else:
        runtime_meta = dict(nli_meta or {"model_id": model_id, "device": "injected"})

    recorder = _RecordingBatchNli(nli_fn)

    para_probs: list[float] = []
    para_flagged: list[bool] = []
    para_jaccards: list[float] = []
    para_has_paired: list[bool] = []

    paired_next_probs: list[float] = []
    paired_next_flagged: list[bool] = []

    full_pool_probs: list[float] = []
    full_pool_flagged: list[bool] = []
    prefix12_probs: list[float] = []
    prefix12_flagged: list[bool] = []

    section_lat_ms: list[float] = []
    all_candidates: list[FluffCandidate] = []

    for item in extraction.items:
        # 1) Evaluate abstractive paraphrase appended to its context sentences (matches R313/A796)
        para_seq = item.context_sentences + (item.paraphrase_sentence,)
        t0 = time.perf_counter()
        p_cands = detect_fluff(
            para_seq,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        section_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        all_candidates.extend(p_cands)

        p_idx = len(para_seq) - 1
        p_ctx = _preceding_context(para_seq, p_idx, context_window)
        p_prob = recorder.pair_probs[(p_ctx, para_seq[p_idx].text)]
        para_probs.append(p_prob)
        para_jaccards.append(item.token_jaccard)
        para_has_paired.append(item.paired_next_sentence is not None)
        para_flagged.append(
            any(
                c.node_id == item.paraphrase_sentence.node_id
                and "contextual_restatement" in c.reasons
                for c in p_cands
            )
        )

        # 2) Evaluate full natural section through detect_fluff (yields both Contrast B and Contrast A)
        full_sents = item.full_section.sentences
        t1 = time.perf_counter()
        nat_cands = detect_fluff(
            full_sents,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        section_lat_ms.append((time.perf_counter() - t1) * 1000.0)
        all_candidates.extend(nat_cands)

        flagged_restatement_ids = {
            c.node_id for c in nat_cands if "contextual_restatement" in c.reasons
        }

        for s_idx in range(1, len(full_sents)):
            sent = full_sents[s_idx]
            ctx = _preceding_context(full_sents, s_idx, context_window)
            prob = recorder.pair_probs[(ctx, sent.text)]
            is_flagged = sent.node_id in flagged_restatement_ids

            full_pool_probs.append(prob)
            full_pool_flagged.append(is_flagged)

            if s_idx < DEFAULT_PREFIX_SENTENCES:
                prefix12_probs.append(prob)
                prefix12_flagged.append(is_flagged)

            if item.paired_next_index is not None and s_idx == item.paired_next_index:
                paired_next_probs.append(prob)
                paired_next_flagged.append(is_flagged)

    low_indices = [i for i, j in enumerate(para_jaccards) if j < low_jaccard_cutoff]
    low_para_probs = [para_probs[i] for i in low_indices]
    low_para_flagged = [para_flagged[i] for i in low_indices]
    low_recall = (
        round(sum(1 for f in low_para_flagged if f) / len(low_para_flagged), 6)
        if low_para_flagged
        else None
    )

    paired_only_para_probs = [
        prob for prob, has_next in zip(para_probs, para_has_paired) if has_next
    ]
    low_paired_para_probs = [
        para_probs[i] for i in low_indices if para_has_paired[i]
    ]

    # Contrast A: abstractive paraphrases vs paired same-section natural next sentences
    contrast_a: dict[str, Any] = {
        "n_paraphrase": len(para_probs),
        "n_natural_paired_next": len(paired_next_probs),
        "n_anchor_final_sentence": extraction.n_anchor_final_sentence,
        "auroc": mann_whitney_auroc(para_probs, paired_next_probs),
        "auroc_strictly_paired": mann_whitney_auroc(
            paired_only_para_probs, paired_next_probs
        ),
        "default_threshold": entailment_threshold,
        "default_threshold_metrics": _metrics_with_fp_rate(
            para_flagged, paired_next_flagged
        ),
        "paraphrase_entailment_distribution": summarize_distribution(para_probs),
        "natural_paired_next_entailment_distribution": summarize_distribution(
            paired_next_probs
        ),
        "low_jaccard_subgroup_lt_0_35": {
            "jaccard_cutoff": low_jaccard_cutoff,
            "n_paraphrase": len(low_para_probs),
            "n_natural_paired_next": len(paired_next_probs),
            "auroc": mann_whitney_auroc(low_para_probs, paired_next_probs),
            "auroc_strictly_paired": mann_whitney_auroc(
                low_paired_para_probs, paired_next_probs
            ),
            "recall_at_default_threshold": low_recall,
            "paraphrase_entailment_distribution": summarize_distribution(low_para_probs),
            "threshold_sweep": same_section_threshold_sweep(
                low_para_probs, paired_next_probs
            )
            if low_para_probs and paired_next_probs
            else [],
        },
        "threshold_sweep": same_section_threshold_sweep(para_probs, paired_next_probs)
        if paired_next_probs
        else [],
    }

    # Contrast B: abstractive paraphrases vs full-section natural continuation pool
    prefix12_fp = sum(1 for f in prefix12_flagged if f)
    prefix12_fp_rate = (
        round(prefix12_fp / len(prefix12_flagged), 6) if prefix12_flagged else 0.0
    )
    contrast_b: dict[str, Any] = {
        "n_paraphrase": len(para_probs),
        "n_natural_pool": len(full_pool_probs),
        "auroc": mann_whitney_auroc(para_probs, full_pool_probs),
        "default_threshold": entailment_threshold,
        "default_threshold_metrics": _metrics_with_fp_rate(
            para_flagged, full_pool_flagged
        ),
        "paraphrase_entailment_distribution": summarize_distribution(para_probs),
        "natural_pool_entailment_distribution": summarize_distribution(full_pool_probs),
        "first_12_sentences_subset": {
            "max_sentences": DEFAULT_PREFIX_SENTENCES,
            "n_natural_pairs": len(prefix12_probs),
            "fp_at_default_threshold": prefix12_fp,
            "fp_rate_at_default_threshold": prefix12_fp_rate,
            "entailment_distribution": summarize_distribution(prefix12_probs),
        },
        "low_jaccard_subgroup_lt_0_35": {
            "jaccard_cutoff": low_jaccard_cutoff,
            "n_paraphrase": len(low_para_probs),
            "n_natural_pool": len(full_pool_probs),
            "auroc": mann_whitney_auroc(low_para_probs, full_pool_probs),
            "recall_at_default_threshold": low_recall,
            "paraphrase_entailment_distribution": summarize_distribution(low_para_probs),
            "threshold_sweep": same_section_threshold_sweep(
                low_para_probs, full_pool_probs
            )
            if low_para_probs and full_pool_probs
            else [],
        },
        "threshold_sweep": same_section_threshold_sweep(para_probs, full_pool_probs)
        if full_pool_probs
        else [],
    }

    invariants = _check_invariants_on_candidates(all_candidates)
    peak_vram_mb = _current_peak_vram_mb()
    total_s = round(time.perf_counter() - t_total, 4)

    summary_payload: dict[str, Any] = {
        "schema": "d192-p1-contextual-restatement-same-section/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD synthetic-perturbation provisional "
            "(expert_count=0, $0.00 USD, not a gate verdict)"
        ),
        "expert_count": 0,
        "api_spend_usd": 0.0,
        "is_gate_verdict": False,
        "provisional": True,
        "gq_lease_id": lease_id or os.environ.get("GQ_LEASE_ID") or None,
        "inputs": {
            "candidates_jsonl": str(Path(candidates_path)),
            "candidates_sha256": candidates_sha256,
            "public_jsonl": str(Path(public_jsonl)),
            "public_sha256": public_sha256,
        },
        "extraction": {
            **cand_counts,
            "n_matched_sections": extraction.n_matched_sections,
            "n_paired_next": extraction.n_paired_next,
            "n_anchor_final_sentence": extraction.n_anchor_final_sentence,
            "n_missing_anchor": extraction.n_missing_anchor,
            "n_full_section_sentences": extraction.n_full_section_sentences,
            "n_full_section_non_initial": extraction.n_full_section_non_initial,
            "paraphrase_token_jaccard_distribution": summarize_jaccard_distribution(
                para_jaccards, low_cutoff=low_jaccard_cutoff
            ),
        },
        "runtime": {
            "nli_model": runtime_meta,
            "peak_vram_mb": peak_vram_mb,
            "total_nli_pairs": recorder.total_pairs,
            "total_nli_batches": recorder.total_batches,
            "total_elapsed_s": total_s,
            "batch_latency_ms": summarize_distribution(recorder.batch_latencies_ms),
            "section_latency_ms": summarize_distribution(section_lat_ms),
            "parameters": {
                "entailment_threshold": entailment_threshold,
                "max_concrete_density": max_concrete_density,
                "context_window": context_window,
                "max_jaccard": max_jaccard,
                "low_jaccard_cutoff": low_jaccard_cutoff,
            },
        },
        "contrast_a_paired_next": contrast_a,
        "contrast_b_full_section_pool": contrast_b,
        "invariants": invariants,
    }

    summary_path = resolved_out_dir / "summary.json"
    output_sha256 = write_json_atomic(summary_path, summary_payload)
    result = dict(summary_payload)
    result["output_path"] = str(summary_path)
    result["output_sha256"] = output_sha256
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "D-192 P1 same-section natural continuation vs abstractive paraphrase NLI contrast pilot."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run",
        help="Run detect_fluff with batched GPU DeBERTa-NLI on Contrast A (paired next) and Contrast B (full-section pool).",
    )
    run_p.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES_JSONL)
    run_p.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    run_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    run_p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    run_p.add_argument("--model-id", type=str, default=DEFAULT_NLI_MODEL_ID)
    run_p.add_argument(
        "--entailment-threshold", type=float, default=DEFAULT_ENTAILMENT_THRESHOLD
    )
    run_p.add_argument("--max-jaccard", type=float, default=DEFAULT_MAX_JACCARD)
    run_p.add_argument("--lease-id", type=str, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_same_section_contrast_pilot(
            candidates_path=args.candidates,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            batch_size=args.batch_size,
            model_id=args.model_id,
            entailment_threshold=args.entailment_threshold,
            max_jaccard=args.max_jaccard,
            lease_id=args.lease_id,
        )
        print(
            json.dumps(
                {
                    "output_path": result["output_path"],
                    "output_sha256": result["output_sha256"],
                    "gq_lease_id": result["gq_lease_id"],
                    "contrast_a_auroc": result["contrast_a_paired_next"]["auroc"],
                    "contrast_a_low_jaccard_auroc": result["contrast_a_paired_next"][
                        "low_jaccard_subgroup_lt_0_35"
                    ]["auroc"],
                    "contrast_b_auroc": result["contrast_b_full_section_pool"]["auroc"],
                    "contrast_b_low_jaccard_auroc": result[
                        "contrast_b_full_section_pool"
                    ]["low_jaccard_subgroup_lt_0_35"]["auroc"],
                    "peak_vram_mb": result["runtime"]["peak_vram_mb"],
                    "total_elapsed_s": result["runtime"]["total_elapsed_s"],
                    "invariants": result["invariants"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
