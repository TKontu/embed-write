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
    METADISCOURSE_ROLES,
    SUBSTANTIVE_MARKS,
    FluffCandidate,
    SentenceInfo,
    count_concrete_entities,
    detect_fluff,
    match_framing_phrases,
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
DEFAULT_ABLATION_OUTPUT_DIR = Path(
    "/work/embed-write/output/d192-fluff-modernbert-ablation-r313"
)
DEFAULT_HF_MODEL_DIR = Path(
    "/work/embed-write/output/hf-rhetorical-moves-v1"
)
DEFAULT_PREFIX_SENTENCES = 12
ABLATION_THRESHOLDS: tuple[float, ...] = (0.85, 0.90)

RoleMarkScorer = Callable[
    [str, Sequence[str]], Sequence[tuple[str, tuple[str, ...]]]
]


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


class _CachedBatchNli:
    """Replay precomputed (premise, hypothesis) -> entailment_prob without re-running NLI."""

    def __init__(self, pair_probs: Mapping[tuple[str, str], float]) -> None:
        self._pair_probs = pair_probs

    def __call__(self, premise: str, hypothesis: str) -> float:
        return float(self._pair_probs[(premise, hypothesis)])

    def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [float(self._pair_probs[(p, h)]) for p, h in pairs]


def make_modernbert_role_mark_scorer(
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    *,
    device: str = "cuda",
) -> tuple[RoleMarkScorer, dict[str, Any]]:
    """Lazy-import ModernBertFastPathScorer + torch inside the body (I9 zero top-level ML)."""
    import torch  # noqa: PLC0415
    from analysis.modernbert_fast_path import (  # noqa: PLC0415
        ModernBertFastPathScorer,
        SectionNode,
    )

    resolved_dir = Path(hf_model_dir).expanduser().resolve()
    if not resolved_dir.is_dir():
        raise FileNotFoundError(f"ModernBERT HF model directory not found: {resolved_dir}")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for ModernBertFastPathScorer but not available")

    tagger = ModernBertFastPathScorer(
        model_dir=resolved_dir,
        device=device,
        operating_point="strict_5pct",
        apply_d191_overrides=True,
        warmup_passes=1,
    )

    def _tag_section(
        section_id: str, texts: Sequence[str]
    ) -> list[tuple[str, tuple[str, ...]]]:
        nodes = tuple(
            SectionNode(node_id=f"{section_id}__s{idx:04d}", text=text)
            for idx, text in enumerate(texts)
        )
        preds = tagger.score_section(section_id, nodes, live=False)
        out: list[tuple[str, tuple[str, ...]]] = []
        for node in nodes:
            pred = preds.get(node.node_id)
            if pred is None:
                out.append(("other", ()))
                continue
            active_marks = tuple(
                m for m, minfo in pred.marks.items() if minfo.get("positive")
            )
            if "signposting_or_metadiscourse" in active_marks and not (
                set(active_marks) & SUBSTANTIVE_MARKS
            ):
                role = "signposting_or_metadiscourse"
            else:
                role = pred.role_label
            out.append((role, active_marks))
        return out

    meta: dict[str, Any] = {
        "model_dir": str(resolved_dir),
        "layout": tagger.metadata.layout,
        "device": tagger.device,
        "precision": tagger.precision,
        "operating_point": tagger.operating_point,
        "apply_d191_overrides": tagger.apply_d191_overrides,
        "model_version": tagger.model_version,
        "load_s": tagger.model_load_seconds,
    }
    return _tag_section, meta


def _contrast_metrics_block(
    pos_probs: Sequence[float],
    neg_probs: Sequence[float],
    pos_flags: Sequence[bool],
    neg_flags: Sequence[bool],
    *,
    low_pos_probs: Sequence[float],
    low_pos_flags: Sequence[bool],
) -> dict[str, Any]:
    base = _metrics_with_fp_rate(pos_flags, neg_flags)
    low_recall = (
        round(sum(1 for f in low_pos_flags if f) / len(low_pos_flags), 6)
        if low_pos_flags
        else None
    )
    return {
        **base,
        "auroc": mann_whitney_auroc(pos_probs, neg_probs),
        "low_jaccard_auroc": mann_whitney_auroc(low_pos_probs, neg_probs)
        if low_pos_probs and neg_probs
        else None,
        "low_jaccard_recall": low_recall,
    }


def _diff_metric_dicts(
    mb_dict: Mapping[str, Any], no_dict: Mapping[str, Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, mb_val in mb_dict.items():
        if key not in no_dict:
            continue
        no_val = no_dict[key]
        if isinstance(mb_val, bool) or isinstance(no_val, bool):
            continue
        if isinstance(mb_val, int) and isinstance(no_val, int):
            out[key] = mb_val - no_val
        elif isinstance(mb_val, (int, float)) and isinstance(no_val, (int, float)):
            out[key] = round(float(mb_val) - float(no_val), 6)
    return out


def _would_fire_structurally_without_marks(
    sent: SentenceInfo, *, max_concrete_density: float
) -> tuple[bool, str | None]:
    if sent.role not in METADISCOURSE_ROLES:
        return False, None
    n_qty, n_terms = count_concrete_entities(sent.text)
    denom = max(sent.word_count or 0, 1)
    concrete_density = (n_qty + n_terms) / denom
    if n_qty != 0 or concrete_density > max_concrete_density:
        return False, None
    matched = match_framing_phrases(sent.text)
    if matched:
        return True, "framing_metadiscourse"
    if sent.role == "signposting_or_metadiscourse":
        return True, "low_concrete_density"
    return False, None


def _count_structural_subkinds(
    candidates: Sequence[FluffCandidate], target_ids: set[str]
) -> dict[str, int]:
    framing = 0
    low_density = 0
    for c in candidates:
        if c.node_id not in target_ids:
            continue
        if "framing_phrase" in c.reasons:
            framing += 1
        elif "low_contextual_density" in c.reasons:
            low_density += 1
    return {
        "framing_metadiscourse": framing,
        "low_concrete_density": low_density,
    }


def _empty_mark_counts() -> dict[str, int]:
    return {m: 0 for m in sorted(SUBSTANTIVE_MARKS)}


def run_modernbert_marks_ablation(
    *,
    candidates_path: str | Path = DEFAULT_CANDIDATES_JSONL,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    out_dir: str | Path = DEFAULT_ABLATION_OUTPUT_DIR,
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    thresholds: Sequence[float] = ABLATION_THRESHOLDS,
    max_concrete_density: float = DEFAULT_MAX_CONCRETE_DENSITY,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    low_jaccard_cutoff: float = DEFAULT_LOW_JACCARD_CUTOFF,
    lease_id: str | None = None,
    nli_fn: Callable[[str, str], float] | None = None,
    nli_meta: Mapping[str, Any] | None = None,
    role_mark_scorer: RoleMarkScorer | None = None,
    role_mark_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run paired baseline (role='other', marks=()) vs ModernBertFastPathScorer ablation."""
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

    if role_mark_scorer is None:
        role_mark_scorer, loaded_rm_meta = make_modernbert_role_mark_scorer(
            hf_model_dir=hf_model_dir, device=device
        )
        rm_meta = dict(loaded_rm_meta)
    else:
        rm_meta = dict(
            role_mark_meta or {"model_dir": str(hf_model_dir), "device": "injected"}
        )

    if nli_fn is None:
        nli_fn, loaded_nli_meta = make_live_deberta_nli_fn(
            model_id=model_id, batch_size=batch_size
        )
        runtime_nli_meta = dict(loaded_nli_meta)
    else:
        runtime_nli_meta = dict(
            nli_meta or {"model_id": model_id, "device": "injected"}
        )

    # 1) Tag each section once with role_mark_scorer and build paired arm sequences.
    rm_lat_ms: list[float] = []
    arm_no_items: list[tuple[tuple[SentenceInfo, ...], tuple[SentenceInfo, ...]]] = []
    arm_mb_items: list[tuple[tuple[SentenceInfo, ...], tuple[SentenceInfo, ...]]] = []

    mark_prevalence: dict[str, dict[str, int]] = {
        "paraphrase": {**_empty_mark_counts(), "any_substantive_mark": 0},
        "natural_paired_next": {**_empty_mark_counts(), "any_substantive_mark": 0},
        "natural_pool": {**_empty_mark_counts(), "any_substantive_mark": 0},
    }
    role_distribution: dict[str, dict[str, int]] = {
        "paraphrase": {},
        "natural_pool": {},
    }

    unique_nli_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _collect_nli_pairs(seq: Sequence[SentenceInfo]) -> None:
        for idx in range(1, len(seq)):
            ctx = _preceding_context(seq, idx, context_window)
            pair = (ctx, seq[idx].text)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_nli_pairs.append(pair)

    for item in extraction.items:
        para_base = item.context_sentences + (item.paraphrase_sentence,)
        nat_base = item.full_section.sentences

        t_rm0 = time.perf_counter()
        para_rm = list(
            role_mark_scorer(f"{item.section_id}__para", [s.text for s in para_base])
        )
        nat_rm = list(
            role_mark_scorer(item.section_id, [s.text for s in nat_base])
        )
        rm_lat_ms.append((time.perf_counter() - t_rm0) * 1000.0)

        if len(para_rm) != len(para_base):
            raise ValueError(
                f"role_mark_scorer returned {len(para_rm)} tags for {len(para_base)} paraphrase-context sentences"
            )
        if len(nat_rm) != len(nat_base):
            raise ValueError(
                f"role_mark_scorer returned {len(nat_rm)} tags for {len(nat_base)} natural sentences"
            )

        para_no = tuple(
            SentenceInfo(
                node_id=s.node_id,
                section_id=s.section_id,
                section_type=s.section_type,
                text=s.text,
                role="other",
                marks=(),
            )
            for s in para_base
        )
        nat_no = tuple(
            SentenceInfo(
                node_id=s.node_id,
                section_id=s.section_id,
                section_type=s.section_type,
                text=s.text,
                role="other",
                marks=(),
            )
            for s in nat_base
        )
        para_mb = tuple(
            SentenceInfo(
                node_id=s.node_id,
                section_id=s.section_id,
                section_type=s.section_type,
                text=s.text,
                role=str(role_lbl),
                marks=tuple(str(m) for m in marks),
            )
            for s, (role_lbl, marks) in zip(para_base, para_rm, strict=True)
        )
        nat_mb = tuple(
            SentenceInfo(
                node_id=s.node_id,
                section_id=s.section_id,
                section_type=s.section_type,
                text=s.text,
                role=str(role_lbl),
                marks=tuple(str(m) for m in marks),
            )
            for s, (role_lbl, marks) in zip(nat_base, nat_rm, strict=True)
        )

        arm_no_items.append((para_no, nat_no))
        arm_mb_items.append((para_mb, nat_mb))

        _collect_nli_pairs(para_no)
        _collect_nli_pairs(nat_no)

        # Record mark prevalence and role distributions for arm_modernbert_marks
        p_sent = para_mb[-1]
        role_distribution["paraphrase"][p_sent.role] = (
            role_distribution["paraphrase"].get(p_sent.role, 0) + 1
        )
        p_sub = set(p_sent.marks) & SUBSTANTIVE_MARKS
        if p_sub:
            mark_prevalence["paraphrase"]["any_substantive_mark"] += 1
            for m in p_sub:
                mark_prevalence["paraphrase"][m] += 1

        for s_idx in range(1, len(nat_mb)):
            ns = nat_mb[s_idx]
            role_distribution["natural_pool"][ns.role] = (
                role_distribution["natural_pool"].get(ns.role, 0) + 1
            )
            n_sub = set(ns.marks) & SUBSTANTIVE_MARKS
            if n_sub:
                mark_prevalence["natural_pool"]["any_substantive_mark"] += 1
                for m in n_sub:
                    mark_prevalence["natural_pool"][m] += 1
            if item.paired_next_index is not None and s_idx == item.paired_next_index:
                if n_sub:
                    mark_prevalence["natural_paired_next"]["any_substantive_mark"] += 1
                    for m in n_sub:
                        mark_prevalence["natural_paired_next"][m] += 1

    # 2) Compute NLI entailment ONCE for all unique pairs; reuse identically across arms/thresholds.
    recorder = _RecordingBatchNli(nli_fn)
    if unique_nli_pairs:
        recorder.score_batch(unique_nli_pairs)
    cached_nli = _CachedBatchNli(recorder.pair_probs)

    para_jaccards = [item.token_jaccard for item in extraction.items]
    low_indices = [i for i, j in enumerate(para_jaccards) if j < low_jaccard_cutoff]

    all_emitted_candidates: list[FluffCandidate] = []
    thr_list = [round(float(t), 4) for t in thresholds]

    def _evaluate_arm(
        arm_items: Sequence[tuple[tuple[SentenceInfo, ...], tuple[SentenceInfo, ...]]],
        *,
        include_substantive_marks_restatement_gate: bool,
    ) -> dict[str, Any]:
        structural_counts: dict[str, dict[str, int]] = {
            "paraphrase": {"framing_metadiscourse": 0, "low_concrete_density": 0},
            "natural_paired_next": {"framing_metadiscourse": 0, "low_concrete_density": 0},
            "natural_non_initial": {"framing_metadiscourse": 0, "low_concrete_density": 0},
            "natural_full_section": {"framing_metadiscourse": 0, "low_concrete_density": 0},
        }
        structural_suppression: dict[str, dict[str, int]] = {
            "paraphrase": {**_empty_mark_counts(), "n_sentences_suppressed": 0},
            "natural_paired_next": {**_empty_mark_counts(), "n_sentences_suppressed": 0},
            "natural_full_section": {**_empty_mark_counts(), "n_sentences_suppressed": 0},
        }

        # Structural suppression counts (threshold-independent)
        for item, (para_seq, nat_seq) in zip(extraction.items, arm_items, strict=True):
            p_sent = para_seq[-1]
            would_p, _ = _would_fire_structurally_without_marks(
                p_sent, max_concrete_density=max_concrete_density
            )
            p_sub = set(p_sent.marks) & SUBSTANTIVE_MARKS
            if would_p and p_sub:
                structural_suppression["paraphrase"]["n_sentences_suppressed"] += 1
                for m in p_sub:
                    structural_suppression["paraphrase"][m] += 1

            for s_idx, ns in enumerate(nat_seq):
                would_n, _ = _would_fire_structurally_without_marks(
                    ns, max_concrete_density=max_concrete_density
                )
                n_sub = set(ns.marks) & SUBSTANTIVE_MARKS
                if would_n and n_sub:
                    structural_suppression["natural_full_section"][
                        "n_sentences_suppressed"
                    ] += 1
                    for m in n_sub:
                        structural_suppression["natural_full_section"][m] += 1
                    if item.paired_next_index is not None and s_idx == item.paired_next_index:
                        structural_suppression["natural_paired_next"][
                            "n_sentences_suppressed"
                        ] += 1
                        for m in n_sub:
                            structural_suppression["natural_paired_next"][m] += 1

        thresholds_out: dict[str, Any] = {}
        cf_out: dict[str, Any] = {}
        structural_recorded = False

        for thr in thr_list:
            thr_key = f"{thr:.2f}"
            para_probs: list[float] = []
            para_restatement_flags: list[bool] = []
            para_any_flags: list[bool] = []
            para_cf_probs: list[float] = []
            para_cf_flags: list[bool] = []

            paired_probs: list[float] = []
            paired_restatement_flags: list[bool] = []
            paired_any_flags: list[bool] = []
            paired_cf_probs: list[float] = []
            paired_cf_flags: list[bool] = []

            pool_probs: list[float] = []
            pool_restatement_flags: list[bool] = []
            pool_any_flags: list[bool] = []
            pool_cf_probs: list[float] = []
            pool_cf_flags: list[bool] = []

            per_mark_restatement: dict[str, dict[str, int]] = {
                "paraphrase": _empty_mark_counts(),
                "natural_paired_next": _empty_mark_counts(),
                "natural_pool": _empty_mark_counts(),
            }
            per_mark_totals = {
                "n_paraphrase_protected": 0,
                "n_natural_paired_next_protected": 0,
                "n_natural_pool_protected": 0,
            }

            for item, (para_seq, nat_seq) in zip(extraction.items, arm_items, strict=True):
                p_cands = detect_fluff(
                    para_seq,
                    entailment_fn=cached_nli,
                    entailment_threshold=thr,
                    max_concrete_density=max_concrete_density,
                    context_window=context_window,
                )
                nat_cands = detect_fluff(
                    nat_seq,
                    entailment_fn=cached_nli,
                    entailment_threshold=thr,
                    max_concrete_density=max_concrete_density,
                    context_window=context_window,
                )
                all_emitted_candidates.extend(p_cands)
                all_emitted_candidates.extend(nat_cands)

                p_sent = para_seq[-1]
                p_ctx = _preceding_context(para_seq, len(para_seq) - 1, context_window)
                p_prob = float(recorder.pair_probs[(p_ctx, p_sent.text)])
                p_rest = any(
                    c.node_id == p_sent.node_id and "contextual_restatement" in c.reasons
                    for c in p_cands
                )
                p_any = any(c.node_id == p_sent.node_id for c in p_cands)
                p_sub = set(p_sent.marks) & SUBSTANTIVE_MARKS

                para_probs.append(p_prob)
                para_restatement_flags.append(p_rest)
                para_any_flags.append(p_any)
                para_cf_probs.append(0.0 if p_sub else p_prob)
                para_cf_flags.append(bool(p_rest and not p_sub))
                if p_rest and p_sub:
                    per_mark_totals["n_paraphrase_protected"] += 1
                    for m in p_sub:
                        per_mark_restatement["paraphrase"][m] += 1

                if not structural_recorded:
                    p_sc = _count_structural_subkinds(p_cands, {p_sent.node_id})
                    structural_counts["paraphrase"]["framing_metadiscourse"] += p_sc[
                        "framing_metadiscourse"
                    ]
                    structural_counts["paraphrase"]["low_concrete_density"] += p_sc[
                        "low_concrete_density"
                    ]

                    all_nat_ids = {s.node_id for s in nat_seq}
                    non_init_ids = {s.node_id for s in nat_seq[1:]}
                    paired_ids = (
                        {nat_seq[item.paired_next_index].node_id}
                        if item.paired_next_index is not None
                        else set()
                    )
                    for bucket, id_set in (
                        ("natural_full_section", all_nat_ids),
                        ("natural_non_initial", non_init_ids),
                        ("natural_paired_next", paired_ids),
                    ):
                        sc = _count_structural_subkinds(nat_cands, id_set)
                        structural_counts[bucket]["framing_metadiscourse"] += sc[
                            "framing_metadiscourse"
                        ]
                        structural_counts[bucket]["low_concrete_density"] += sc[
                            "low_concrete_density"
                        ]

                nat_rest_ids = {
                    c.node_id for c in nat_cands if "contextual_restatement" in c.reasons
                }
                nat_any_ids = {c.node_id for c in nat_cands}

                for s_idx in range(1, len(nat_seq)):
                    ns = nat_seq[s_idx]
                    ctx = _preceding_context(nat_seq, s_idx, context_window)
                    prob = float(recorder.pair_probs[(ctx, ns.text)])
                    is_rest = ns.node_id in nat_rest_ids
                    is_any = ns.node_id in nat_any_ids
                    n_sub = set(ns.marks) & SUBSTANTIVE_MARKS

                    pool_probs.append(prob)
                    pool_restatement_flags.append(is_rest)
                    pool_any_flags.append(is_any)
                    pool_cf_probs.append(0.0 if n_sub else prob)
                    pool_cf_flags.append(bool(is_rest and not n_sub))

                    if is_rest and n_sub:
                        per_mark_totals["n_natural_pool_protected"] += 1
                        for m in n_sub:
                            per_mark_restatement["natural_pool"][m] += 1

                    if item.paired_next_index is not None and s_idx == item.paired_next_index:
                        paired_probs.append(prob)
                        paired_restatement_flags.append(is_rest)
                        paired_any_flags.append(is_any)
                        paired_cf_probs.append(0.0 if n_sub else prob)
                        paired_cf_flags.append(bool(is_rest and not n_sub))
                        if is_rest and n_sub:
                            per_mark_totals["n_natural_paired_next_protected"] += 1
                            for m in n_sub:
                                per_mark_restatement["natural_paired_next"][m] += 1

            structural_recorded = True

            low_para_probs = [para_probs[i] for i in low_indices]
            low_para_rest_flags = [para_restatement_flags[i] for i in low_indices]

            thresholds_out[thr_key] = {
                "threshold": thr,
                "contrast_a": _contrast_metrics_block(
                    para_probs,
                    paired_probs,
                    para_restatement_flags,
                    paired_restatement_flags,
                    low_pos_probs=low_para_probs,
                    low_pos_flags=low_para_rest_flags,
                ),
                "contrast_b": _contrast_metrics_block(
                    para_probs,
                    pool_probs,
                    para_restatement_flags,
                    pool_restatement_flags,
                    low_pos_probs=low_para_probs,
                    low_pos_flags=low_para_rest_flags,
                ),
                "any_observation": {
                    "contrast_a": _metrics_with_fp_rate(para_any_flags, paired_any_flags),
                    "contrast_b": _metrics_with_fp_rate(para_any_flags, pool_any_flags),
                },
            }

            if include_substantive_marks_restatement_gate:
                low_cf_probs = [para_cf_probs[i] for i in low_indices]
                low_cf_flags = [para_cf_flags[i] for i in low_indices]
                cf_out[thr_key] = {
                    "threshold": thr,
                    "contrast_a": _contrast_metrics_block(
                        para_cf_probs,
                        paired_cf_probs,
                        para_cf_flags,
                        paired_cf_flags,
                        low_pos_probs=low_cf_probs,
                        low_pos_flags=low_cf_flags,
                    ),
                    "contrast_b": _contrast_metrics_block(
                        para_cf_probs,
                        pool_cf_probs,
                        para_cf_flags,
                        pool_cf_flags,
                        low_pos_probs=low_cf_probs,
                        low_pos_flags=low_cf_flags,
                    ),
                    "per_mark_suppression": {
                        **per_mark_restatement,
                        "totals": per_mark_totals,
                    },
                }

        arm_payload: dict[str, Any] = {
            "thresholds": thresholds_out,
            "structural": {
                **structural_counts,
                "suppression_by_mark": structural_suppression,
            },
        }
        if include_substantive_marks_restatement_gate:
            arm_payload["substantive_marks_restatement_gated"] = cf_out
            arm_payload["mark_prevalence"] = mark_prevalence
            arm_payload["role_distribution"] = {
                k: dict(sorted(v.items())) for k, v in role_distribution.items()
            }
        return arm_payload

    arm_no_marks = _evaluate_arm(
        arm_no_items, include_substantive_marks_restatement_gate=False
    )
    arm_modernbert_marks = _evaluate_arm(
        arm_mb_items, include_substantive_marks_restatement_gate=True
    )

    paired_delta: dict[str, Any] = {
        "detect_fluff_contextual_restatement": {},
        "detect_fluff_any_observation": {},
        "substantive_marks_restatement_gated": {},
        "structural": {},
    }
    for thr in thr_list:
        tk = f"{thr:.2f}"
        paired_delta["detect_fluff_contextual_restatement"][tk] = {
            "contrast_a": _diff_metric_dicts(
                arm_modernbert_marks["thresholds"][tk]["contrast_a"],
                arm_no_marks["thresholds"][tk]["contrast_a"],
            ),
            "contrast_b": _diff_metric_dicts(
                arm_modernbert_marks["thresholds"][tk]["contrast_b"],
                arm_no_marks["thresholds"][tk]["contrast_b"],
            ),
        }
        paired_delta["detect_fluff_any_observation"][tk] = {
            "contrast_a": _diff_metric_dicts(
                arm_modernbert_marks["thresholds"][tk]["any_observation"]["contrast_a"],
                arm_no_marks["thresholds"][tk]["any_observation"]["contrast_a"],
            ),
            "contrast_b": _diff_metric_dicts(
                arm_modernbert_marks["thresholds"][tk]["any_observation"]["contrast_b"],
                arm_no_marks["thresholds"][tk]["any_observation"]["contrast_b"],
            ),
        }
        paired_delta["substantive_marks_restatement_gated"][tk] = {
            "contrast_a": _diff_metric_dicts(
                arm_modernbert_marks["substantive_marks_restatement_gated"][tk][
                    "contrast_a"
                ],
                arm_no_marks["thresholds"][tk]["contrast_a"],
            ),
            "contrast_b": _diff_metric_dicts(
                arm_modernbert_marks["substantive_marks_restatement_gated"][tk][
                    "contrast_b"
                ],
                arm_no_marks["thresholds"][tk]["contrast_b"],
            ),
        }
    for bucket in (
        "paraphrase",
        "natural_paired_next",
        "natural_non_initial",
        "natural_full_section",
    ):
        paired_delta["structural"][bucket] = _diff_metric_dicts(
            arm_modernbert_marks["structural"][bucket],
            arm_no_marks["structural"][bucket],
        )

    invariants = _check_invariants_on_candidates(all_emitted_candidates)
    peak_vram_mb = _current_peak_vram_mb()
    total_s = round(time.perf_counter() - t_total, 4)

    summary_payload: dict[str, Any] = {
        "schema": "d192-p1-modernbert-marks-ablation/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD synthetic-perturbation provisional "
            "(expert_count=0, $0.00 USD, offline I9, not a gate verdict)"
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
            "modernbert_model": rm_meta,
            "nli_model": runtime_nli_meta,
            "peak_vram_mb": peak_vram_mb,
            "total_nli_pairs": recorder.total_pairs,
            "total_nli_batches": recorder.total_batches,
            "total_elapsed_s": total_s,
            "modernbert_section_latency_ms": summarize_distribution(rm_lat_ms),
            "nli_batch_latency_ms": summarize_distribution(recorder.batch_latencies_ms),
            "parameters": {
                "thresholds": thr_list,
                "max_concrete_density": max_concrete_density,
                "context_window": context_window,
                "max_jaccard": max_jaccard,
                "low_jaccard_cutoff": low_jaccard_cutoff,
            },
        },
        "arm_no_marks": arm_no_marks,
        "arm_modernbert_marks": arm_modernbert_marks,
        "paired_delta": paired_delta,
        "invariants": invariants,
    }

    summary_path = resolved_out_dir / "summary.json"
    output_sha256 = write_json_atomic(summary_path, summary_payload)
    result = dict(summary_payload)
    result["output_path"] = str(summary_path)
    result["output_sha256"] = output_sha256
    return result


def _add_common_cli_args(
    p: argparse.ArgumentParser,
    *,
    default_out: Path | None,
) -> None:
    p.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES_JSONL)
    p.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--model-id", type=str, default=DEFAULT_NLI_MODEL_ID)
    p.add_argument(
        "--entailment-threshold", type=float, default=DEFAULT_ENTAILMENT_THRESHOLD
    )
    p.add_argument("--max-jaccard", type=float, default=DEFAULT_MAX_JACCARD)
    p.add_argument("--lease-id", type=str, default=None)
    p.add_argument(
        "--ablate-modernbert-marks",
        action="store_true",
        default=False,
        help="Run opt-in paired baseline vs ModernBertFastPathScorer (role_label, active_marks) ablation.",
    )
    p.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local HF directory for ModernBertFastPathScorer (used with --ablate-modernbert-marks).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=("cuda", "cpu"),
        help="Execution device for ModernBertFastPathScorer (default: cuda).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "D-192 P1 same-section natural continuation vs abstractive paraphrase NLI contrast pilot."
        )
    )
    _add_common_cli_args(parser, default_out=None)
    sub = parser.add_subparsers(dest="command", required=False)

    run_p = sub.add_parser(
        "run",
        help="Run detect_fluff with batched GPU DeBERTa-NLI on Contrast A (paired next) and Contrast B (full-section pool).",
    )
    _add_common_cli_args(run_p, default_out=DEFAULT_OUTPUT_DIR)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.ablate_modernbert_marks:
        resolved_out = args.out_dir or args.out or DEFAULT_ABLATION_OUTPUT_DIR
        result = run_modernbert_marks_ablation(
            candidates_path=args.candidates,
            public_jsonl=args.public_jsonl,
            out_dir=resolved_out,
            hf_model_dir=args.hf_model_dir,
            device=args.device,
            batch_size=args.batch_size,
            model_id=args.model_id,
            max_jaccard=args.max_jaccard,
            lease_id=args.lease_id,
        )
        print(
            json.dumps(
                {
                    "output_path": result["output_path"],
                    "output_sha256": result["output_sha256"],
                    "gq_lease_id": result["gq_lease_id"],
                    "arm_no_marks_085_b": result["arm_no_marks"]["thresholds"]["0.85"][
                        "contrast_b"
                    ],
                    "arm_no_marks_090_b": result["arm_no_marks"]["thresholds"]["0.90"][
                        "contrast_b"
                    ],
                    "arm_mb_cf_085_b": result["arm_modernbert_marks"][
                        "substantive_marks_restatement_gated"
                    ]["0.85"]["contrast_b"],
                    "arm_mb_cf_090_b": result["arm_modernbert_marks"][
                        "substantive_marks_restatement_gated"
                    ]["0.90"]["contrast_b"],
                    "structural_no_marks": result["arm_no_marks"]["structural"][
                        "natural_full_section"
                    ],
                    "structural_modernbert": result["arm_modernbert_marks"][
                        "structural"
                    ]["natural_full_section"],
                    "peak_vram_mb": result["runtime"]["peak_vram_mb"],
                    "total_elapsed_s": result["runtime"]["total_elapsed_s"],
                    "invariants": result["invariants"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "run":
        resolved_out = args.out_dir or args.out or DEFAULT_OUTPUT_DIR
        result = run_same_section_contrast_pilot(
            candidates_path=args.candidates,
            public_jsonl=args.public_jsonl,
            out_dir=resolved_out,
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
    parser.error("specify 'run' subcommand or --ablate-modernbert-marks")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
