"""D-192 Priority 3: offline public-OOD source-coverage GPU validation benchmark.

Evaluates ``analysis.source_coverage.check_source_coverage`` on public open-license
OOD-01 documents using a controlled deterministic perturbation protocol:
  1. ``present_intact``: sampled target-section sentences checked against the intact doc.
  2. ``omitted_section_drop``: same target sentences checked with target section removed.
  3. ``omitted_cross_doc``: sentences sampled from a different public OOD-01 doc checked
     against the intact doc (strict negative control).

Both ``retrieval_only`` (``layer="provisional"``) and ``retrieval_plus_nli``
(``layer="confirmed"``) modes are evaluated at ``level="sentence"`` (invariant I2).

Invariants:
  - I2 (same-level only): all ``SourceFact`` and ``DraftUnit`` objects use ``level="sentence"``.
  - I4/I6: unwired in the live editor and ``service/live_analysis_server.py`` by design;
    ``DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"`` remains OFF.
  - I8 + D-197: counts-only metrics, zero raw document/sentence text in output JSON,
    zero aggregate quality/coherence/coverage scores.
  - I9 (offline, zero top-level ML imports): top-level imports are restricted to Python
    stdlib and local ``analysis.*`` modules. ``torch``, ``transformers``,
    ``service.live_analysis_server.make_bge_m3_embedder``, and
    ``service.review_consistency._build_deberta_nli_fn`` are lazily imported inside
    GPU helper functions with ``local_files_only=True``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any

from analysis.entailment import EntailmentResult
from analysis.fast_path import DirtyNode
from analysis.source_coverage import (
    DEFAULT_SOURCE_COVERAGE_ENABLED,
    DEFAULT_SOURCE_COVERAGE_FLAG,
    DraftUnit,
    OBSERVATION_ADDRESSED,
    OBSERVATION_UNADDRESSED,
    SourceFact,
    check_source_coverage,
)

DEFAULT_INPUT_PATH = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUTPUT_PATH = Path(
    "/work/embed-write/output/d192-source-coverage-r313/validation_summary.json"
)
DEFAULT_SEED = 192301
DEFAULT_FACTS_PER_DOC = 4
DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.55
DEFAULT_PARTIAL_SIMILARITY_THRESHOLD = 0.35
DEFAULT_ENTAILMENT_THRESHOLD = 0.60
DEFAULT_PARTIAL_ENTAILMENT_THRESHOLD = 0.35
DEFAULT_SWEEP_THRESHOLDS: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)

BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEBERTA_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

_FORBIDDEN_INPUT_TOKENS = ("test_half", "private")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _repo_roots() -> tuple[Path, ...]:
    roots: list[Path] = [Path(__file__).resolve().parent.parent]
    primary = Path("/work/embed-write").resolve()
    if primary not in roots:
        roots.append(primary)
    return tuple(roots)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_input_path(path: str | Path) -> Path:
    """Validate that input path does not reference ``test_half`` or ``private`` data."""
    raw_str = str(path).lower()
    p = Path(path)
    resolved = p.resolve(strict=False)
    resolved_str = str(resolved).lower()
    for token in _FORBIDDEN_INPUT_TOKENS:
        if token in raw_str or token in resolved_str:
            raise ValueError(
                f"Refused input path containing forbidden token {token!r}: {path}"
            )
    return resolved


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside ``output/`` (temp dirs allowed)."""
    p = Path(path)
    resolved = p.resolve(strict=False)

    roots = (repo_root.resolve(strict=False),) if repo_root is not None else _repo_roots()
    for root in roots:
        if _is_relative_to(resolved, root):
            allowed_output = (root / "output").resolve(strict=False)
            if not _is_relative_to(resolved, allowed_output):
                raise ValueError(
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return its SHA-256 digest."""
    out_path = validate_output_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digest


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def _split_sentences(text: str) -> list[str]:
    cleaned = _normalize_sentence(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def load_public_documents(
    input_path: str | Path,
) -> tuple[dict[str, list[tuple[str, list[str]]]], str]:
    """Load public OOD-01 documents grouped by doc -> [(section_id, sentences), ...]."""
    resolved = validate_input_path(input_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {resolved}")

    raw_bytes = resolved.read_bytes()
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    docs_sections: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        use_val = str(rec.get("use") or "").lower()
        for token in _FORBIDDEN_INPUT_TOKENS:
            if token in use_val:
                raise ValueError(
                    f"Refused record with forbidden use={rec.get('use')!r} at line {line_no}"
                )
        doc_id = str(rec["doc"])
        section_id = str(rec["section"])
        sents: list[str] = []
        for para in rec.get("paragraphs") or []:
            if isinstance(para, dict):
                frame = para.get("frame")
                if isinstance(frame, list) and frame:
                    for raw_sent in frame:
                        s = _normalize_sentence(str(raw_sent))
                        if s:
                            sents.append(s)
                elif para.get("text"):
                    sents.extend(_split_sentences(str(para["text"])))
            elif isinstance(para, str):
                sents.extend(_split_sentences(para))
        if sents:
            docs_sections[doc_id].append((section_id, sents))

    return dict(docs_sections), input_sha256


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize_distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    """Return counts-only distribution summary (mean, median, p10, p90, min, max)."""
    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    svals = sorted(float(v) for v in values)
    return {
        "count": n,
        "mean": round(math.fsum(svals) / n, 6),
        "median": round(_percentile(svals, 0.50), 6),
        "p10": round(_percentile(svals, 0.10), 6),
        "p90": round(_percentile(svals, 0.90), 6),
        "min": round(svals[0], 6),
        "max": round(svals[-1], 6),
    }


def mann_whitney_auroc(
    positives: Sequence[float],
    negatives: Sequence[float],
) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC (P(pos > neg) + 0.5 * P(pos == neg))."""
    n_pos = len(positives)
    n_neg = len(negatives)
    if n_pos == 0 or n_neg == 0:
        return None

    combined: list[tuple[float, int]] = [(float(v), 1) for v in positives] + [
        (float(v), 0) for v in negatives
    ]
    combined.sort(key=lambda item: item[0])

    rank_sum_pos = 0.0
    idx = 0
    total = len(combined)
    while idx < total:
        end = idx + 1
        val = combined[idx][0]
        while end < total and combined[end][0] == val:
            end += 1
        # 1-indexed midrank for ties across [idx, end)
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_group = sum(label for _, label in combined[idx:end])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 6)


def binary_omission_metrics(
    present_predicted_omitted: Sequence[bool],
    omitted_predicted_omitted: Sequence[bool],
) -> dict[str, float | int]:
    """Compute precision, recall, F1, specificity, and balanced accuracy for omission."""
    tp = sum(1 for flag in omitted_predicted_omitted if flag)
    fn = len(omitted_predicted_omitted) - tp
    fp = sum(1 for flag in present_predicted_omitted if flag)
    tn = len(present_predicted_omitted) - fp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "specificity": round(specificity, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
    }


def threshold_sweep(
    present_values: Sequence[float],
    omitted_values: Sequence[float],
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep omission threshold (predicted omitted iff value < threshold)."""
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        fthr = float(thr)
        metrics = binary_omission_metrics(
            [float(v) < fthr for v in present_values],
            [float(v) < fthr for v in omitted_values],
        )
        rows.append({"threshold": round(fthr, 4), **metrics})
    return rows


def _make_live_bge_m3_embedder(
    model_id: str = BGE_M3_MODEL_ID,
    *,
    batch_size: int = 64,
) -> tuple[Callable[[Sequence[str]], list[list[float]]], dict[str, Any]]:
    """Lazily load local-only BGE-M3 CLS+L2 bf16 embedder (invariant I9)."""
    import torch  # noqa: PLC0415
    from service.live_analysis_server import make_bge_m3_embedder  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    node_embed_fn = make_bge_m3_embedder(
        model_id=model_id,
        device=device,
        batch_size=batch_size,
        local_files_only=True,
    )

    def _embed_texts(texts: Sequence[str]) -> list[list[float]]:
        nodes = tuple(
            DirtyNode(node_id=f"s{idx}", text=text, level="sentence")
            for idx, text in enumerate(texts)
        )
        return node_embed_fn(nodes)

    meta: dict[str, Any] = {
        "model_id": model_id,
        "device": getattr(node_embed_fn, "device_name", device),
        "torch_device": device,
        "load_s": getattr(node_embed_fn, "load_s", None),
        "peak_vram_fn": getattr(node_embed_fn, "peak_vram_mb", None),
        "node_embed_fn": node_embed_fn,
    }
    return _embed_texts, meta


def _make_live_deberta_nli_fn(
    model_id: str = DEBERTA_NLI_MODEL_ID,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Lazily load local-only DeBERTa-NLI fp16 scorer (invariant I9)."""
    from service.review_consistency import _build_deberta_nli_fn  # noqa: PLC0415

    scorer, stats = _build_deberta_nli_fn(model_id=model_id)
    return scorer, stats


def _current_peak_vram_mb() -> float | None:
    """Query CUDA peak memory allocated if torch was lazily imported and CUDA is active."""
    import sys  # noqa: PLC0415

    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return None
    return round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2), 2)


def run_validation(
    *,
    input_path: str | Path = DEFAULT_INPUT_PATH,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
    facts_per_doc: int = DEFAULT_FACTS_PER_DOC,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    partial_similarity_threshold: float = DEFAULT_PARTIAL_SIMILARITY_THRESHOLD,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    partial_entailment_threshold: float = DEFAULT_PARTIAL_ENTAILMENT_THRESHOLD,
    sweep_thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    nli_fn: Callable[[str, str], EntailmentResult | float] | None = None,
) -> dict[str, Any]:
    """Run controlled public-OOD source-coverage validation and return counts-only metrics."""
    if out_path is not None:
        validate_output_path(out_path)

    docs_sections, input_sha256 = load_public_documents(input_path)

    eligible_docs: dict[str, list[tuple[str, list[str]]]] = {}
    for doc_id in sorted(docs_sections):
        sections = [(sec_id, sents) for sec_id, sents in docs_sections[doc_id] if sents]
        if len(sections) >= 2 and any(len(sents) >= 2 for _, sents in sections):
            eligible_docs[doc_id] = sections

    eligible_doc_ids = sorted(eligible_docs)
    if len(eligible_doc_ids) < 2:
        raise ValueError(
            f"Need at least 2 eligible multi-section documents, found {len(eligible_doc_ids)}"
        )

    rng = random.Random(seed)

    # Pre-flatten all sentences per eligible doc for deterministic cross-doc sampling.
    doc_all_sents: dict[str, list[tuple[str, int, str]]] = {}
    total_draft_sentences = 0
    for doc_id in eligible_doc_ids:
        flat: list[tuple[str, int, str]] = []
        for sec_id, sents in eligible_docs[doc_id]:
            for s_idx, text in enumerate(sents):
                flat.append((sec_id, s_idx, text))
        doc_all_sents[doc_id] = flat
        total_draft_sentences += len(flat)

    # Deterministic per-doc target-section and cross-doc fact sampling.
    doc_plans: list[dict[str, Any]] = []
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def _register_text(text: str) -> None:
        if text not in text_to_idx:
            text_to_idx[text] = len(unique_texts)
            unique_texts.append(text)

    for doc_id in eligible_doc_ids:
        for _sec_id, _s_idx, text in doc_all_sents[doc_id]:
            _register_text(text)

        candidate_secs = [
            (sec_id, sents) for sec_id, sents in eligible_docs[doc_id] if len(sents) >= 2
        ]
        target_sec_id, target_sec_sents = rng.choice(candidate_secs)
        k_target = min(facts_per_doc, len(target_sec_sents))
        target_indices = sorted(rng.sample(range(len(target_sec_sents)), k_target))
        target_facts_raw = [
            (f"{doc_id}::target::{target_sec_id}:s{i}", target_sec_sents[i])
            for i in target_indices
        ]

        other_doc_id = rng.choice([d for d in eligible_doc_ids if d != doc_id])
        other_flat = doc_all_sents[other_doc_id]
        k_cross = min(facts_per_doc, len(other_flat))
        cross_indices = sorted(rng.sample(range(len(other_flat)), k_cross))
        cross_facts_raw = [
            (
                f"{doc_id}::cross::{other_doc_id}:{other_flat[i][0]}:s{other_flat[i][1]}",
                other_flat[i][2],
            )
            for i in cross_indices
        ]

        doc_plans.append(
            {
                "doc_id": doc_id,
                "target_sec_id": target_sec_id,
                "target_facts_raw": target_facts_raw,
                "cross_facts_raw": cross_facts_raw,
            }
        )

    # Step 1: Embed all unique sentences once.
    embed_device = "injected"
    embed_model_name = "injected"
    embed_meta: dict[str, Any] = {}
    if embed_fn is None:
        live_embed_fn, embed_meta = _make_live_bge_m3_embedder(BGE_M3_MODEL_ID)
        embed_device = str(embed_meta.get("device", "unknown"))
        embed_model_name = BGE_M3_MODEL_ID
    else:
        live_embed_fn = embed_fn

    t_embed0 = time.perf_counter()
    embedded_vectors = live_embed_fn(unique_texts)
    embed_seconds = time.perf_counter() - t_embed0
    if len(embedded_vectors) != len(unique_texts):
        raise ValueError(
            f"embed_fn returned {len(embedded_vectors)} vectors for {len(unique_texts)} texts"
        )
    vec_by_text: dict[str, tuple[float, ...]] = {
        text: tuple(float(x) for x in vec)
        for text, vec in zip(unique_texts, embedded_vectors)
    }

    # Release embedder reference before loading DeBERTa on GPU to avoid unnecessary VRAM overlap.
    peak_vram_embed = _current_peak_vram_mb()
    if embed_fn is None:
        embed_meta.clear()
        del live_embed_fn

    # Step 2: Prepare NLI scorer.
    nli_model_name = "injected"
    if nli_fn is None:
        raw_nli_fn, _nli_stats = _make_live_deberta_nli_fn(DEBERTA_NLI_MODEL_ID)
        nli_model_name = DEBERTA_NLI_MODEL_ID
    else:
        raw_nli_fn = nli_fn

    nli_calls = 0
    nli_seconds = 0.0

    def _timed_nli_fn(premise: str, hypothesis: str) -> EntailmentResult | float:
        nonlocal nli_calls, nli_seconds
        t0 = time.perf_counter()
        res = raw_nli_fn(premise, hypothesis)
        nli_seconds += time.perf_counter() - t0
        nli_calls += 1
        return res

    # Step 3: Evaluate all 3 conditions across both modes (same-level sentence only, I2).
    modes = ("retrieval_only", "retrieval_plus_nli")
    conditions = ("present_intact", "omitted_section_drop", "omitted_cross_doc")

    records: dict[str, dict[str, list[dict[str, Any]]]] = {
        mode: {cond: [] for cond in conditions} for mode in modes
    }
    meta_by_mode_cond: dict[str, dict[str, dict[str, Any]]] = {
        mode: {} for mode in modes
    }

    retrieval_seconds = 0.0

    for plan in doc_plans:
        doc_id = plan["doc_id"]
        target_sec_id = plan["target_sec_id"]

        intact_units: list[DraftUnit] = []
        dropped_units: list[DraftUnit] = []
        for sec_id, s_idx, text in doc_all_sents[doc_id]:
            unit = DraftUnit(
                node_id=f"{doc_id}::{sec_id}:s{s_idx}",
                section_id=sec_id,
                text=text,
                vector=vec_by_text[text],
                level="sentence",
            )
            intact_units.append(unit)
            if sec_id != target_sec_id:
                dropped_units.append(unit)

        target_facts = [
            SourceFact(
                fact_id=fid,
                text=text,
                vector=vec_by_text[text],
                level="sentence",
                category="target_section",
                source_ref=doc_id,
            )
            for fid, text in plan["target_facts_raw"]
        ]
        cross_facts = [
            SourceFact(
                fact_id=fid,
                text=text,
                vector=vec_by_text[text],
                level="sentence",
                category="cross_doc",
                source_ref=doc_id,
            )
            for fid, text in plan["cross_facts_raw"]
        ]

        condition_inputs = (
            ("present_intact", target_facts, intact_units),
            ("omitted_section_drop", target_facts, dropped_units),
            ("omitted_cross_doc", cross_facts, intact_units),
        )

        for cond_name, facts_list, units_list in condition_inputs:
            # Mode 1: retrieval_only (provisional)
            t_r0 = time.perf_counter()
            rep_ret = check_source_coverage(
                facts_list,
                units_list,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                partial_similarity_threshold=partial_similarity_threshold,
                entailment_fn=None,
            )
            retrieval_seconds += time.perf_counter() - t_r0
            meta_by_mode_cond["retrieval_only"][cond_name] = {
                "layer": rep_ret.layer,
                "method_ref": rep_ret.method_ref,
            }
            for item in rep_ret.items:
                records["retrieval_only"][cond_name].append(
                    {
                        "observation": item.observation,
                        "best_similarity": item.best_similarity,
                        "best_entailment": item.best_entailment,
                    }
                )

            # Mode 2: retrieval_plus_nli (confirmed)
            rep_nli = check_source_coverage(
                facts_list,
                units_list,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                partial_similarity_threshold=partial_similarity_threshold,
                entailment_fn=_timed_nli_fn,
                entailment_threshold=entailment_threshold,
                partial_entailment_threshold=partial_entailment_threshold,
            )
            meta_by_mode_cond["retrieval_plus_nli"][cond_name] = {
                "layer": rep_nli.layer,
                "method_ref": rep_nli.method_ref,
            }
            for item in rep_nli.items:
                records["retrieval_plus_nli"][cond_name].append(
                    {
                        "observation": item.observation,
                        "best_similarity": item.best_similarity,
                        "best_entailment": item.best_entailment,
                    }
                )

    peak_vram_after = _current_peak_vram_mb()
    vram_candidates = [v for v in (peak_vram_embed, peak_vram_after) if v is not None]
    peak_vram_mb = max(vram_candidates) if vram_candidates else None

    # Step 4: Aggregate counts-only metrics (zero raw text).
    conditions_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        conditions_summary[mode] = {}
        for cond in conditions:
            recs = records[mode][cond]
            sims = [float(r["best_similarity"]) for r in recs]
            ents = [
                float(r["best_entailment"])
                for r in recs
                if r["best_entailment"] is not None
            ]
            conditions_summary[mode][cond] = {
                "layer": meta_by_mode_cond[mode][cond]["layer"],
                "method_ref": meta_by_mode_cond[mode][cond]["method_ref"],
                "total_facts": len(recs),
                "addressed_count": sum(
                    1 for r in recs if r["observation"] == OBSERVATION_ADDRESSED
                ),
                "partial_count": sum(
                    1
                    for r in recs
                    if r["observation"] not in (OBSERVATION_ADDRESSED, OBSERVATION_UNADDRESSED)
                ),
                "unaddressed_count": sum(
                    1 for r in recs if r["observation"] == OBSERVATION_UNADDRESSED
                ),
                "best_similarity": summarize_distribution(sims),
                "best_entailment": summarize_distribution(ents) if ents else None,
            }

    separation_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        separation_summary[mode] = {}
        pres_recs = records[mode]["present_intact"]
        pres_sims = [float(r["best_similarity"]) for r in pres_recs]
        pres_ents = [
            float(r["best_entailment"])
            for r in pres_recs
            if r["best_entailment"] is not None
        ]
        for pair_name, om_cond in (
            ("present_vs_cross_doc", "omitted_cross_doc"),
            ("present_vs_section_drop", "omitted_section_drop"),
        ):
            om_recs = records[mode][om_cond]
            om_sims = [float(r["best_similarity"]) for r in om_recs]
            om_ents = [
                float(r["best_entailment"])
                for r in om_recs
                if r["best_entailment"] is not None
            ]
            separation_summary[mode][pair_name] = {
                "auroc_similarity": mann_whitney_auroc(pres_sims, om_sims),
                "auroc_entailment": (
                    mann_whitney_auroc(pres_ents, om_ents)
                    if pres_ents and om_ents
                    else None
                ),
                "strict_unaddressed": binary_omission_metrics(
                    [r["observation"] == OBSERVATION_UNADDRESSED for r in pres_recs],
                    [r["observation"] == OBSERVATION_UNADDRESSED for r in om_recs],
                ),
                "non_addressed": binary_omission_metrics(
                    [r["observation"] != OBSERVATION_ADDRESSED for r in pres_recs],
                    [r["observation"] != OBSERVATION_ADDRESSED for r in om_recs],
                ),
            }

    # Threshold sensitivity sweep directly from recorded floats (no extra GPU calls).
    pres_sims_all = [float(r["best_similarity"]) for r in records["retrieval_only"]["present_intact"]]
    cross_sims_all = [float(r["best_similarity"]) for r in records["retrieval_only"]["omitted_cross_doc"]]
    drop_sims_all = [float(r["best_similarity"]) for r in records["retrieval_only"]["omitted_section_drop"]]

    pres_ents_all = [
        float(r["best_entailment"])
        for r in records["retrieval_plus_nli"]["present_intact"]
        if r["best_entailment"] is not None
    ]
    cross_ents_all = [
        float(r["best_entailment"])
        for r in records["retrieval_plus_nli"]["omitted_cross_doc"]
        if r["best_entailment"] is not None
    ]
    drop_ents_all = [
        float(r["best_entailment"])
        for r in records["retrieval_plus_nli"]["omitted_section_drop"]
        if r["best_entailment"] is not None
    ]

    sweep_summary = {
        "similarity": {
            "present_vs_cross_doc": threshold_sweep(
                pres_sims_all, cross_sims_all, sweep_thresholds
            ),
            "present_vs_section_drop": threshold_sweep(
                pres_sims_all, drop_sims_all, sweep_thresholds
            ),
        },
        "entailment": {
            "present_vs_cross_doc": threshold_sweep(
                pres_ents_all, cross_ents_all, sweep_thresholds
            ),
            "present_vs_section_drop": threshold_sweep(
                pres_ents_all, drop_ents_all, sweep_thresholds
            ),
        },
    }

    summary: dict[str, Any] = {
        "basis": "public_ood_synthetic_perturbation_provisional",
        "expert_count": 0,
        "flag_name": DEFAULT_SOURCE_COVERAGE_FLAG,
        "flag_default_enabled": DEFAULT_SOURCE_COVERAGE_ENABLED,
        "config": {
            "seed": seed,
            "facts_per_doc": facts_per_doc,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "partial_similarity_threshold": partial_similarity_threshold,
            "entailment_threshold": entailment_threshold,
            "partial_entailment_threshold": partial_entailment_threshold,
            "sweep_thresholds": [float(t) for t in sweep_thresholds],
        },
        "runtime": {
            "docs_evaluated": len(eligible_doc_ids),
            "total_draft_sentences": total_draft_sentences,
            "unique_sentences_embedded": len(unique_texts),
            "total_facts_per_condition": len(records["retrieval_only"]["present_intact"]),
            "embed_seconds": round(embed_seconds, 4),
            "retrieval_seconds": round(retrieval_seconds, 4),
            "nli_seconds": round(nli_seconds, 4),
            "nli_calls": nli_calls,
            "peak_vram_mb": peak_vram_mb,
            "device": embed_device,
            "embed_model": embed_model_name,
            "nli_model": nli_model_name,
            "input_sha256": input_sha256,
        },
        "conditions": conditions_summary,
        "separation": separation_summary,
        "threshold_sweep": sweep_summary,
    }

    if out_path is not None:
        write_json_atomic(out_path, summary)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="D-192 Priority 3 offline public-OOD source-coverage GPU validation"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to public OOD-01 JSONL (must not contain test_half or private)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output path for counts-only validation summary JSON (must be under output/ or temp dir)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--facts-per-doc", type=int, default=DEFAULT_FACTS_PER_DOC)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD
    )
    parser.add_argument(
        "--partial-similarity-threshold",
        type=float,
        default=DEFAULT_PARTIAL_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--entailment-threshold", type=float, default=DEFAULT_ENTAILMENT_THRESHOLD
    )
    parser.add_argument(
        "--partial-entailment-threshold",
        type=float,
        default=DEFAULT_PARTIAL_ENTAILMENT_THRESHOLD,
    )
    args = parser.parse_args(argv)

    summary = run_validation(
        input_path=args.input,
        out_path=args.out,
        seed=args.seed,
        facts_per_doc=args.facts_per_doc,
        top_k=args.top_k,
        similarity_threshold=args.similarity_threshold,
        partial_similarity_threshold=args.partial_similarity_threshold,
        entailment_threshold=args.entailment_threshold,
        partial_entailment_threshold=args.partial_entailment_threshold,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
