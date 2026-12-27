"""LY-02..LY-08 + DS-01 live two-layer public-OOD pilot (R313/A802).

Standalone, stdlib + ONNX-CPU + local-LLM pilot exercising the real two-layer
stack over 12 stratified held-out public open-license OOD-01 sections from
``/work/embed-write/output/distill-r313/``:

- Fast layer: ``analysis.onnx_export.OnnxClassifier`` (``r313-mlp-candidate.onnx``
  on ``CPUExecutionProvider``)
- Triage (``LY-03``): ``analysis.triage.TriageSession`` cutoff sweep across
  ``tau in {0.50, 0.7302, 0.85, 1.00}``
- Slow layer (``LY-02``): ``analysis.slow_path.SlowPath`` +
  ``analysis.live_slow_review.make_local_llm_slow_review_fn`` /
  ``LocalGatewayClient`` (local ``llama-swap`` ``llm=gemma-26b-gguf``)
- Reconciliation (``LY-04``/``LY-11``): ``analysis.reconcile_layers.LayerReconciler``
- Staleness (``LY-05``): ``analysis.staleness.StalenessGuard`` (via ``SlowPath``)
- Cache (``LY-06``): ``analysis.slow_cache.SlowLayerCache`` (via ``SlowPath``)
- Disagreement (``LY-08``): ``analysis.disagreement_monitor.DisagreementMonitor``
- Candidate store (``DS-01``): ``analysis.label_store.CandidateLabelStore``

Unwired in ``service/live_analysis_server.py`` and the Tauri desktop app shell
by design until ``G-01`` passes (invariant ``I6``) and ``AP-01`` lands.

Invariants upheld:
- I2: sentence-level ``move`` signals and sentence-level embeddings only.
- I4: every emitted ``Signal`` carries finite ``confidence`` in ``[0, 1]``,
  non-empty ``method_ref``, explicit ``layer``, and ISO-8601 UTC ``computed_at``.
- I6: ``default_flags()`` keeps ``move`` gated OFF by default (0 default-visible
  move signals verified).
- I8 / D-197: strictly non-directive prompts and counts-only JSON output with
  zero raw passage text, zero secrets, and zero banned words.
- I9: zero top-level ``torch``/``transformers``/``requests``/``httpx`` imports;
  loopback/RFC1918 LAN local-only gateway, proxy-free, redirect-free, `$0.00` USD.
- Scale: streams ``documents.jsonl``, ``public.jsonl``, and ``vectors.jsonl``,
  retaining only vectors for the 12 selected held-out sections in memory
  (O(selected_sentences * dim)).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import threading
import time
from typing import Any

from analysis.disagreement_monitor import DisagreementMonitor, observe_before_reconcile
from analysis.fast_path import DirtyNode, FastPath
from analysis.label_store import CandidateLabelStore
from analysis.live_slow_review import (
    D161_ROLES,
    DEFAULT_GATEWAY_URL,
    DEFAULT_TIMEOUT_S,
    DEFAULT_TRIAGE_CUTOFF,
    LocalGatewayClient,
    make_local_llm_slow_review_fn,
    validate_gateway_url,
    validate_output_path,
)
from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import default_flags
from analysis.signals import BANNED_WORDS, Signal, lint_non_directive_label
from analysis.slow_path import SlowPath
from analysis.triage import Sentence, TriageSession
from analysis.training_set import _held_out

DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "corpus",
    "private",
    "test_half",
    "mv33",
    "mv-33",
    "annotations",
    "edit_log",
    ".env",
)
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_ONNX_FILENAME = "r313-mlp-candidate.onnx"
VALID_FAST_CLASSIFIERS: tuple[str, ...] = ("onnx", "modernbert-hf")
VALID_DEVICES: tuple[str, ...] = ("cuda", "cpu")
DEFAULT_TRIAGE_SWEEP_CUTOFFS: tuple[float, ...] = (0.50, 0.7302, 0.85, 1.00)
MODERNBERT_TRIAGE_SWEEP_CUTOFFS: tuple[float, ...] = (0.50, 0.6903, 0.7302, 0.85, 0.8871, 1.00)
MODERNBERT_TAU_5PCT: float = 0.8871
_FORBIDDEN_FAST_SCORE_PROSE_KEYS: frozenset[str] = frozenset(
    {"text", "sentence", "sentences", "passage", "content", "prompt", "raw_text"}
)
DEFAULT_N_SECTIONS = 12
DEFAULT_MIN_SENTENCES = 4
DEFAULT_MAX_SENTENCES = 10
DEFAULT_SLICE_CAP = 8
PROVISIONAL_BASIS = (
    "LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, not a gate verdict)"
)


@dataclass(frozen=True)
class SelectedSentence:
    """One selected held-out public OOD-01 sentence."""

    node_id: str
    document_id: str
    section_id: str
    paragraph_index: int
    sentence_index: int
    text: str


@dataclass(frozen=True)
class SelectedSection:
    """One selected held-out public OOD-01 section with aligned sentence vectors."""

    document_id: str
    section_id: str
    full_section_id: str
    sentences: tuple[SelectedSentence, ...]
    vectors: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class HeldOutSelection:
    """Deterministic held-out public OOD-01 selection result."""

    sections: tuple[SelectedSection, ...]
    total_documents: int
    train_documents: int
    held_out_documents: int
    train_doc_overlap: int
    represented_held_out_documents: int
    skipped_by_prompt_lint: int = 0


def _has_forbidden_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_distill_dir(distill_dir: str | Path) -> Path:
    """Validate that distill_dir is a safe public output directory without private tokens."""
    resolved = Path(distill_dir).resolve(strict=False)
    bad = _has_forbidden_token(resolved)
    if bad is not None:
        raise ValueError(
            f"Refused distill_dir containing forbidden private token {bad!r}: {resolved}"
        )
    parts_low = [p.lower() for p in resolved.parts]
    if "output" not in parts_low:
        raise ValueError(f"Refused distill_dir outside an output/ directory: {resolved}")
    if not resolved.is_dir():
        raise ValueError(f"distill_dir does not exist: {resolved}")
    return resolved


def validate_pilot_output_dir(out_dir: str | Path) -> Path:
    """Validate that out_dir is outside tracked repository paths and has no private tokens."""
    resolved = validate_output_path(out_dir)
    bad = _has_forbidden_token(resolved)
    if bad is not None:
        raise ValueError(
            f"Refused output path containing forbidden private token {bad!r}: {resolved}"
        )
    return resolved


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _latency_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min_ms": None,
            "median_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    floats = [float(v) for v in values]
    return {
        "count": len(floats),
        "min_ms": round(min(floats), 4),
        "median_ms": round(float(statistics.median(floats)), 4),
        "mean_ms": round(float(statistics.fmean(floats)), 4),
        "p95_ms": round(float(_percentile(floats, 95.0) or 0.0), 4),
        "max_ms": round(max(floats), 4),
    }


def _check_summary_i8_d197(obj: Any) -> bool:
    """Verify no banned I8 words appear in keys or string values of the summary."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(w in str(k).lower() for w in BANNED_WORDS):
                return False
            if not _check_summary_i8_d197(v):
                return False
        return True
    if isinstance(obj, list):
        return all(_check_summary_i8_d197(item) for item in obj)
    if isinstance(obj, str):
        low = obj.lower()
        return not any(w in low for w in BANNED_WORDS)
    return True


def _write_bytes_atomic_0600(path: Path, data: bytes) -> str:
    """Atomically write bytes with 0o600 permissions, fsync + os.replace, return SHA-256."""
    out_path = validate_pilot_output_dir(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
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


def _stream_held_out_node_map(
    documents_jsonl: Path,
    *,
    seed: int = 0,
    held_out_fraction: float = 0.2,
) -> tuple[dict[str, str], set[str], set[str]]:
    """Stream documents.jsonl and partition by PT-01 split hash with zero train overlap."""
    train_docs: set[str] = set()
    held_out_docs: set[str] = set()
    held_out_node_to_doc: dict[str, str] = {}

    with documents_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"{documents_jsonl}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(rec, dict):
                raise ValueError(f"{documents_jsonl}: line {lineno}: expected JSON object")
            node_id = rec.get("node_id")
            doc_id = rec.get("document_id")
            if not isinstance(node_id, str) or not node_id:
                raise ValueError(f"{documents_jsonl}: line {lineno}: invalid node_id")
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError(f"{documents_jsonl}: line {lineno}: invalid document_id")
            if _held_out(doc_id, seed, held_out_fraction):
                held_out_docs.add(doc_id)
                held_out_node_to_doc[node_id] = doc_id
            else:
                train_docs.add(doc_id)

    return held_out_node_to_doc, train_docs, held_out_docs


def _stream_selected_vectors(
    vectors_jsonl: Path,
    needed_node_ids: set[str],
) -> dict[str, tuple[float, ...]]:
    """Stream vectors.jsonl and keep ONLY vectors for the selected held-out node_ids."""
    found: dict[str, tuple[float, ...]] = {}
    with vectors_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if len(found) == len(needed_node_ids):
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"{vectors_jsonl}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(rec, dict):
                continue
            node_id = rec.get("node_id")
            if node_id not in needed_node_ids:
                continue
            vec = rec.get("vector")
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"{vectors_jsonl}: line {lineno}: invalid vector for {node_id!r}")
            found[node_id] = tuple(float(x) for x in vec)
    return found


def select_held_out_sections(
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    n_sections: int = DEFAULT_N_SECTIONS,
    min_sentences: int = DEFAULT_MIN_SENTENCES,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    seed: int = 0,
    held_out_fraction: float = 0.2,
) -> HeldOutSelection:
    """Deterministically select stratified held-out public OOD-01 sections (zero train overlap)."""
    if isinstance(n_sections, bool) or not isinstance(n_sections, int) or n_sections < 1:
        raise ValueError("n_sections must be a positive int")
    if isinstance(min_sentences, bool) or not isinstance(min_sentences, int) or min_sentences < 1:
        raise ValueError("min_sentences must be a positive int")
    if isinstance(max_sentences, bool) or not isinstance(max_sentences, int) or max_sentences < min_sentences:
        raise ValueError("max_sentences must be an int >= min_sentences")

    from analysis.live_distill import load_public_sentences, validate_public_input_path

    resolved_distill = validate_distill_dir(distill_dir)
    resolved_public = validate_public_input_path(public_jsonl)
    documents_path = resolved_distill / "documents.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    if not documents_path.is_file():
        raise ValueError(f"Missing documents.jsonl in {resolved_distill}")
    if not vectors_path.is_file():
        raise ValueError(f"Missing vectors.jsonl in {resolved_distill}")

    held_node_to_doc, train_docs, held_out_docs = _stream_held_out_node_map(
        documents_path,
        seed=seed,
        held_out_fraction=held_out_fraction,
    )
    if not held_out_docs:
        raise ValueError("No held-out documents found under PT-01 split hash")

    # Load public sentences and keep only those in held-out documents.
    pub_sents, _meta = load_public_sentences(resolved_public)
    by_doc_sec: dict[tuple[str, str], list[SelectedSentence]] = defaultdict(list)
    for sent in pub_sents:
        doc_id = held_node_to_doc.get(sent.node_id)
        if doc_id is None:
            continue
        by_doc_sec[(doc_id, sent.section_id)].append(
            SelectedSentence(
                node_id=sent.node_id,
                document_id=doc_id,
                section_id=sent.section_id,
                paragraph_index=sent.paragraph_index,
                sentence_index=sent.sentence_index,
                text=sent.text,
            )
        )

    # Group eligible sections (>= min_sentences) per held-out document.
    # Prefer sections whose natural length is already within [min_sentences, max_sentences].
    # Filter out sections rejected by live_slow_review.render_slow_review_prompt's
    # lint_non_directive_label check (recorded as skipped_by_prompt_lint residual).
    slice_cap = min(max_sentences, max(min_sentences, DEFAULT_SLICE_CAP))
    skipped_by_prompt_lint = 0
    candidates_by_doc: dict[str, list[tuple[str, list[SelectedSentence]]]] = {}
    for doc_id in sorted(held_out_docs):
        doc_secs: list[tuple[str, list[SelectedSentence]]] = []
        for (d_id, sec_id), sents in by_doc_sec.items():
            if d_id != doc_id:
                continue
            if len(sents) < min_sentences:
                continue
            ordered = sorted(sents, key=lambda s: (s.paragraph_index, s.sentence_index, s.node_id))
            preview = ordered[:slice_cap] if len(ordered) > max_sentences else ordered
            try:
                lint_non_directive_label(" ".join(s.text for s in preview))
            except ValueError:
                skipped_by_prompt_lint += 1
                continue
            doc_secs.append((sec_id, ordered))
        doc_secs.sort(
            key=lambda item: (
                0 if min_sentences <= len(item[1]) <= max_sentences else 1,
                len(item[1]),
                item[0],
            )
        )
        if doc_secs:
            candidates_by_doc[doc_id] = doc_secs

    # Round-robin across sorted held-out documents for domain/document stratification.
    chosen_raw: list[tuple[str, str, tuple[SelectedSentence, ...]]] = []
    doc_order = sorted(candidates_by_doc)
    offsets = {doc_id: 0 for doc_id in doc_order}

    while len(chosen_raw) < n_sections:
        progressed = False
        for doc_id in doc_order:
            if len(chosen_raw) >= n_sections:
                break
            idx = offsets[doc_id]
            pool = candidates_by_doc[doc_id]
            if idx >= len(pool):
                continue
            sec_id, ordered = pool[idx]
            offsets[doc_id] = idx + 1
            if len(ordered) > max_sentences:
                selected_sents = tuple(ordered[:slice_cap])
            else:
                selected_sents = tuple(ordered)
            chosen_raw.append((doc_id, sec_id, selected_sents))
            progressed = True
        if not progressed:
            break

    if len(chosen_raw) < n_sections:
        raise ValueError(
            f"Requested {n_sections} held-out sections, but only {len(chosen_raw)} eligible sections exist"
        )

    needed_ids = {s.node_id for _, _, sents in chosen_raw for s in sents}
    vectors_by_id = _stream_selected_vectors(vectors_path, needed_ids)
    missing = needed_ids - set(vectors_by_id)
    if missing:
        raise ValueError(f"Missing {len(missing)} vectors in {vectors_path}")

    sections: list[SelectedSection] = []
    for doc_id, sec_id, sents in chosen_raw:
        full_sec_id = f"{doc_id}__{sec_id}"
        vecs = tuple(vectors_by_id[s.node_id] for s in sents)
        sections.append(
            SelectedSection(
                document_id=doc_id,
                section_id=sec_id,
                full_section_id=full_sec_id,
                sentences=sents,
                vectors=vecs,
            )
        )

    selected_doc_set = {s.document_id for s in sections}
    overlap = len(selected_doc_set & train_docs)
    if overlap != 0:
        raise ValueError(f"Detected {overlap} overlapping train documents in held-out selection")

    return HeldOutSelection(
        sections=tuple(sections),
        total_documents=len(train_docs | held_out_docs),
        train_documents=len(train_docs),
        held_out_documents=len(held_out_docs),
        train_doc_overlap=overlap,
        represented_held_out_documents=len(selected_doc_set),
        skipped_by_prompt_lint=skipped_by_prompt_lint,
    )


class _MonitoringReconciler(LayerReconciler):
    """LayerReconciler recording LY-08 provisional-vs-confirmed comparisons on offer."""

    def __init__(self, monitor: DisagreementMonitor) -> None:
        super().__init__()
        self._monitor = monitor

    def offer(self, signal: Signal, content_hash: str) -> str:
        if isinstance(signal, Signal) and signal.layer == "confirmed":
            observe_before_reconcile(self, signal, content_hash, self._monitor)
        return super().offer(signal, content_hash)


def _load_default_onnx_classifier(onnx_path: Path) -> Any:
    """Lazily import and load OnnxClassifier on CPUExecutionProvider (I9)."""
    from analysis.onnx_export import OnnxClassifier

    return OnnxClassifier.load(onnx_path, intra_op_num_threads=1)


def _load_modernbert_fast_scorer(hf_model_dir: Path, *, device: str = "cuda") -> Any:
    """Lazily import and load ModernBertFastPathScorer (I9)."""
    if device not in VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {VALID_DEVICES}")
    from analysis.modernbert_fast_path import ModernBertFastPathScorer

    return ModernBertFastPathScorer(
        hf_model_dir,
        device=device,
        operating_point="strict_5pct",
        apply_d191_overrides=True,
    )


def _check_no_prose_keys(obj: Any) -> bool:
    """Ensure no prose-carrying key names appear anywhere in a fast-scores payload."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in _FORBIDDEN_FAST_SCORE_PROSE_KEYS:
                return False
            if not _check_no_prose_keys(v):
                return False
        return True
    if isinstance(obj, list):
        return all(_check_no_prose_keys(item) for item in obj)
    return True


def _cuda_reset_peak_memory(device: str) -> None:
    if device != "cuda":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _cuda_sync_if_needed(device: str) -> None:
    if device != "cuda":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _cuda_peak_vram_mib(device: str) -> float | None:
    if device != "cuda":
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 4)


def _score_sections_fast(
    selection: HeldOutSelection,
    *,
    distill_dir: Path,
    fast_classifier: str = "onnx",
    classifier: Any | None = None,
    onnx_path: str | Path | None = None,
    fast_section_scorer: Any | None = None,
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
) -> dict[str, Any]:
    """Score selected held-out sections using either legacy ONNX MLP or ModernBERT HF."""
    if fast_classifier not in VALID_FAST_CLASSIFIERS:
        raise ValueError(
            f"Unsupported fast_classifier {fast_classifier!r}; expected one of {VALID_FAST_CLASSIFIERS}"
        )
    if device not in VALID_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {VALID_DEVICES}")

    fast_section_latencies_ms: list[float] = []
    fast_per_sentence_latencies_ms: list[float] = []
    fast_signals_by_section: dict[str, tuple[Signal, ...]] = {}
    fast_role_counts: Counter[str] = Counter()
    fast_i4_valid = True
    peak_cuda_vram_mib: float | None = None
    role_accept_tau: float | None = None
    model_load_seconds: float | None = None
    fast_device = "cpu"
    fast_precision = "fp32"

    if fast_classifier == "onnx":
        if classifier is None:
            resolved_onnx = (
                Path(onnx_path)
                if onnx_path is not None
                else (distill_dir / DEFAULT_ONNX_FILENAME)
            )
            if not resolved_onnx.is_file():
                raise ValueError(f"ONNX classifier not found: {resolved_onnx}")
            classifier = _load_default_onnx_classifier(resolved_onnx)
            fast_model_name = resolved_onnx.name
        else:
            fast_model_name = getattr(classifier, "kind", "injected")

        labels = tuple(classifier.labels)
        fast_method_ref = f"fast_onnx:{fast_model_name}"

        for sec in selection.sections:
            t0 = time.perf_counter()
            probs_batch = classifier.predict_proba(sec.vectors, level="sentence")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            fast_section_latencies_ms.append(elapsed_ms)
            if sec.sentences:
                fast_per_sentence_latencies_ms.append(elapsed_ms / len(sec.sentences))

            now_iso = datetime.now(tz=timezone.utc).isoformat()
            sec_sigs: list[Signal] = []
            for sent, probs in zip(sec.sentences, probs_batch):
                best_idx = max(range(len(probs)), key=probs.__getitem__)
                role = str(labels[best_idx])
                conf = float(probs[best_idx])
                if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
                    fast_i4_valid = False
                fast_role_counts[role] += 1
                sec_sigs.append(
                    Signal(
                        node_id=sent.node_id,
                        level="sentence",
                        kind="move",
                        value=role,
                        confidence=conf,
                        method_ref=fast_method_ref,
                        layer="provisional",
                        computed_at=now_iso,
                    )
                )
            fast_signals_by_section[sec.full_section_id] = tuple(sec_sigs)
    else:
        from analysis.modernbert_fast_path import SectionNode

        if fast_section_scorer is None:
            resolved_hf = Path(hf_model_dir).expanduser().resolve()
            if not resolved_hf.is_dir():
                raise ValueError(f"HF model directory not found: {resolved_hf}")
            scorer = _load_modernbert_fast_scorer(resolved_hf, device=device)
        else:
            scorer = fast_section_scorer

        fast_model_name = str(getattr(scorer, "model_version", "modernbert-hf"))
        fast_method_ref = f"fast_modernbert_hf:{fast_model_name}"
        fast_device = str(getattr(scorer, "device", device))
        fast_precision = str(getattr(scorer, "precision", "bf16" if fast_device == "cuda" else "fp32"))
        raw_tau = getattr(scorer, "role_accept_tau", None)
        role_accept_tau = float(raw_tau) if raw_tau is not None else MODERNBERT_TAU_5PCT
        raw_load_s = getattr(scorer, "model_load_seconds", None)
        model_load_seconds = float(raw_load_s) if raw_load_s is not None else None

        _cuda_reset_peak_memory(fast_device)
        for sec in selection.sections:
            sec_nodes = tuple(
                SectionNode(
                    node_id=s.node_id,
                    text=s.text,
                    content_hash=_sha256_text(s.text),
                    paragraph_id=f"{sec.full_section_id}__p{s.paragraph_index:04d}",
                    level="sentence",
                )
                for s in sec.sentences
            )
            t0 = time.perf_counter()
            preds = scorer.score_section(
                sec.full_section_id,
                sec_nodes,
                section_heading=sec.section_id,
                live=False,
            )
            _cuda_sync_if_needed(fast_device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            fast_section_latencies_ms.append(elapsed_ms)
            if sec.sentences:
                fast_per_sentence_latencies_ms.append(elapsed_ms / len(sec.sentences))

            now_iso = datetime.now(tz=timezone.utc).isoformat()
            sec_sigs = []
            for sent in sec.sentences:
                if sent.node_id not in preds:
                    raise ValueError(
                        f"Fast section scorer missing prediction for node_id {sent.node_id!r}"
                    )
                pred = preds[sent.node_id]
                role = str(pred.role_label)
                conf = float(pred.role_confidence)
                if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
                    fast_i4_valid = False
                fast_role_counts[role] += 1
                sec_sigs.append(
                    Signal(
                        node_id=sent.node_id,
                        level="sentence",
                        kind="move",
                        value=role,
                        confidence=conf,
                        method_ref=fast_method_ref,
                        layer="provisional",
                        computed_at=now_iso,
                    )
                )
            fast_signals_by_section[sec.full_section_id] = tuple(sec_sigs)
        peak_cuda_vram_mib = _cuda_peak_vram_mib(fast_device)

    return {
        "fast_classifier": fast_classifier,
        "fast_model_name": fast_model_name,
        "fast_method_ref": fast_method_ref,
        "fast_device": fast_device,
        "fast_precision": fast_precision,
        "role_accept_tau": role_accept_tau,
        "model_load_seconds": model_load_seconds,
        "peak_cuda_vram_mib": peak_cuda_vram_mib,
        "fast_section_latencies_ms": fast_section_latencies_ms,
        "fast_per_sentence_latencies_ms": fast_per_sentence_latencies_ms,
        "fast_signals_by_section": fast_signals_by_section,
        "fast_role_counts": fast_role_counts,
        "fast_i4_valid": fast_i4_valid,
    }


def collect_fast_scores(
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    save_fast_scores: str | Path,
    fast_classifier: str = "modernbert-hf",
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    classifier: Any | None = None,
    onnx_path: str | Path | None = None,
    fast_section_scorer: Any | None = None,
    n_sections: int = DEFAULT_N_SECTIONS,
    min_sentences: int = DEFAULT_MIN_SENTENCES,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    seed: int = 0,
    held_out_fraction: float = 0.2,
) -> dict[str, Any]:
    """Step A: score held-out public OOD-01 sections and persist counts/labels/confidences-only 0o600 JSON."""
    resolved_distill = validate_distill_dir(distill_dir)
    save_path = validate_pilot_output_dir(save_fast_scores)

    selection = select_held_out_sections(
        distill_dir=resolved_distill,
        public_jsonl=public_jsonl,
        n_sections=n_sections,
        min_sentences=min_sentences,
        max_sentences=max_sentences,
        seed=seed,
        held_out_fraction=held_out_fraction,
    )
    fast_res = _score_sections_fast(
        selection,
        distill_dir=resolved_distill,
        fast_classifier=fast_classifier,
        classifier=classifier,
        onnx_path=onnx_path,
        fast_section_scorer=fast_section_scorer,
        hf_model_dir=hf_model_dir,
        device=device,
    )

    sections_payload: list[dict[str, Any]] = []
    for sec, lat_ms in zip(selection.sections, fast_res["fast_section_latencies_ms"], strict=True):
        sigs = fast_res["fast_signals_by_section"][sec.full_section_id]
        sections_payload.append(
            {
                "document_id": sec.document_id,
                "section_id": sec.section_id,
                "full_section_id": sec.full_section_id,
                "latency_ms": round(float(lat_ms), 4),
                "signals": [
                    {
                        "node_id": sig.node_id,
                        "value": str(sig.value),
                        "confidence": round(float(sig.confidence), 6),
                        "method_ref": sig.method_ref,
                        "computed_at": sig.computed_at,
                    }
                    for sig in sigs
                ],
            }
        )

    total_selected_sentences = sum(len(sec.sentences) for sec in selection.sections)
    payload: dict[str, Any] = {
        "schema": "ly02-live-two-layer-fast-signals/1",
        "computed_at": datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "basis": PROVISIONAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "not_a_gate_verdict": True,
        "fast_classifier": fast_res["fast_classifier"],
        "fast_model_name": fast_res["fast_model_name"],
        "fast_method_ref": fast_res["fast_method_ref"],
        "fast_device": fast_res["fast_device"],
        "fast_precision": fast_res["fast_precision"],
        "role_accept_tau": fast_res["role_accept_tau"],
        "model_load_seconds": fast_res["model_load_seconds"],
        "peak_cuda_vram_mib": fast_res["peak_cuda_vram_mib"],
        "selection": {
            "total_documents": selection.total_documents,
            "train_documents": selection.train_documents,
            "held_out_documents": selection.held_out_documents,
            "represented_held_out_documents": selection.represented_held_out_documents,
            "skipped_by_prompt_lint": selection.skipped_by_prompt_lint,
            "train_doc_overlap": selection.train_doc_overlap,
            "selected_sections": len(selection.sections),
            "selected_sentences": total_selected_sentences,
            "sentences_per_section": [len(sec.sentences) for sec in selection.sections],
            "seed": seed,
            "held_out_fraction": held_out_fraction,
        },
        "fast_latency_ms": {
            **_latency_stats(fast_res["fast_section_latencies_ms"]),
            "per_sentence_median_ms": _latency_stats(fast_res["fast_per_sentence_latencies_ms"])[
                "median_ms"
            ],
            "per_sentence_p95_ms": _latency_stats(fast_res["fast_per_sentence_latencies_ms"])[
                "p95_ms"
            ],
            "i4_fields_valid": fast_res["fast_i4_valid"],
            "role_distribution": dict(sorted(fast_res["fast_role_counts"].items())),
            "peak_cuda_vram_mib": fast_res["peak_cuda_vram_mib"],
        },
        "sections": sections_payload,
        "i4_fields_valid": fast_res["fast_i4_valid"],
        "i8_d197_clean": True,
    }
    if not _check_no_prose_keys(payload):
        raise ValueError("Fast-scores payload failed zero-prose key check")
    payload["i8_d197_clean"] = _check_summary_i8_d197(payload)
    if not payload["i8_d197_clean"]:
        raise ValueError("Fast-scores payload failed I8/D-197 hygiene check")

    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    digest = _write_bytes_atomic_0600(save_path, encoded)
    payload["fast_signals_sha256"] = digest
    return payload


def load_fast_scores(
    fast_scores_json: str | Path,
    selection: HeldOutSelection,
) -> dict[str, Any]:
    """Load and strictly validate saved Step-A fast scores against the held-out selection."""
    path = Path(fast_scores_json).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"fast_scores_json does not exist: {path}")
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"Invalid JSON in fast_scores_json {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("fast_scores_json must be a JSON object")
    if not _check_no_prose_keys(data):
        raise ValueError("Refused fast_scores_json containing forbidden prose fields")
    if not _check_summary_i8_d197(data):
        raise ValueError("Refused fast_scores_json failing I8/D-197 hygiene check")

    raw_sections = data.get("sections")
    if not isinstance(raw_sections, list) or len(raw_sections) != len(selection.sections):
        raise ValueError(
            f"fast_scores_json section count mismatch: expected {len(selection.sections)}, "
            f"got {len(raw_sections) if isinstance(raw_sections, list) else type(raw_sections).__name__}"
        )

    fast_section_latencies_ms: list[float] = []
    fast_per_sentence_latencies_ms: list[float] = []
    fast_signals_by_section: dict[str, tuple[Signal, ...]] = {}
    fast_role_counts: Counter[str] = Counter()
    fast_i4_valid = True

    for expected_sec, rec_sec in zip(selection.sections, raw_sections, strict=True):
        if not isinstance(rec_sec, dict):
            raise ValueError("fast_scores_json section entry must be a JSON object")
        got_full_id = rec_sec.get("full_section_id")
        if got_full_id != expected_sec.full_section_id:
            raise ValueError(
                f"fast_scores_json section_id mismatch: expected {expected_sec.full_section_id!r}, "
                f"got {got_full_id!r}"
            )
        lat_val = rec_sec.get("latency_ms", 0.0)
        if isinstance(lat_val, bool) or not isinstance(lat_val, (int, float)) or not math.isfinite(lat_val) or lat_val < 0.0:
            raise ValueError(f"Invalid latency_ms in fast_scores_json for {got_full_id!r}")
        lat_ms = float(lat_val)
        fast_section_latencies_ms.append(lat_ms)
        if expected_sec.sentences:
            fast_per_sentence_latencies_ms.append(lat_ms / len(expected_sec.sentences))

        raw_sigs = rec_sec.get("signals")
        if not isinstance(raw_sigs, list) or len(raw_sigs) != len(expected_sec.sentences):
            raise ValueError(
                f"fast_scores_json signal count mismatch in {got_full_id!r}: "
                f"expected {len(expected_sec.sentences)}, got {len(raw_sigs) if isinstance(raw_sigs, list) else 'invalid'}"
            )
        sec_sigs: list[Signal] = []
        for expected_sent, rec_sig in zip(expected_sec.sentences, raw_sigs, strict=True):
            if not isinstance(rec_sig, dict):
                raise ValueError(f"Invalid signal entry in {got_full_id!r}")
            nid = rec_sig.get("node_id")
            if nid != expected_sent.node_id:
                raise ValueError(
                    f"fast_scores_json node_id mismatch in {got_full_id!r}: "
                    f"expected {expected_sent.node_id!r}, got {nid!r}"
                )
            role = rec_sig.get("value")
            if not isinstance(role, str) or not role.strip():
                raise ValueError(f"Invalid role value for {nid!r}")
            conf = rec_sig.get("confidence")
            if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(conf) or not (0.0 <= float(conf) <= 1.0):
                raise ValueError(f"Invalid confidence {conf!r} for {nid!r}")
            method_ref = rec_sig.get("method_ref")
            if not isinstance(method_ref, str) or not method_ref.strip():
                raise ValueError(f"Invalid method_ref for {nid!r}")
            computed_at = rec_sig.get("computed_at") or datetime.now(tz=timezone.utc).isoformat()
            if not isinstance(computed_at, str) or not computed_at.strip():
                raise ValueError(f"Invalid computed_at for {nid!r}")
            fast_role_counts[role] += 1
            sec_sigs.append(
                Signal(
                    node_id=nid,
                    level="sentence",
                    kind="move",
                    value=role,
                    confidence=float(conf),
                    method_ref=method_ref,
                    layer="provisional",
                    computed_at=computed_at,
                )
            )
        fast_signals_by_section[expected_sec.full_section_id] = tuple(sec_sigs)

    raw_tau = data.get("role_accept_tau")
    role_accept_tau = float(raw_tau) if raw_tau is not None else MODERNBERT_TAU_5PCT
    raw_vram = data.get("peak_cuda_vram_mib")
    peak_cuda_vram_mib = float(raw_vram) if raw_vram is not None else None
    raw_load_s = data.get("model_load_seconds")
    model_load_seconds = float(raw_load_s) if raw_load_s is not None else None

    return {
        "fast_classifier": str(data.get("fast_classifier", "modernbert-hf")),
        "fast_model_name": str(data.get("fast_model_name", "modernbert-hf")),
        "fast_method_ref": str(data.get("fast_method_ref", "fast_modernbert_hf")),
        "fast_device": str(data.get("fast_device", "cuda")),
        "fast_precision": str(data.get("fast_precision", "bf16")),
        "role_accept_tau": role_accept_tau,
        "model_load_seconds": model_load_seconds,
        "peak_cuda_vram_mib": peak_cuda_vram_mib,
        "fast_section_latencies_ms": fast_section_latencies_ms,
        "fast_per_sentence_latencies_ms": fast_per_sentence_latencies_ms,
        "fast_signals_by_section": fast_signals_by_section,
        "fast_role_counts": fast_role_counts,
        "fast_i4_valid": fast_i4_valid,
        "fast_signals_sha256": digest,
    }


def _run_triage_cutoff_sweep(
    sections: Sequence[SelectedSection],
    fast_signals_by_section: Mapping[str, tuple[Signal, ...]],
    cutoffs: Sequence[float],
) -> list[dict[str, Any]]:
    """Measure LY-03 TriageSession call reduction across confidence cutoffs."""
    total_sentences = sum(len(sec.sentences) for sec in sections)
    total_sections = len(sections)
    rows: list[dict[str, Any]] = []

    def _noop_review(_text: str, _ctx: Mapping[str, Any]) -> tuple[Signal, ...]:
        return ()

    for tau in cutoffs:
        dry_slow = SlowPath(_noop_review, max_workers=1, max_pending=256, cache_entries=256)
        try:
            # 1) Sentence-only triage (edited_section_id=None): measures uncertain-sentence calls.
            sent_session = TriageSession(
                dry_slow,
                session_id=f"sweep-sent-{tau:.4f}",
                cutoff=float(tau),
            )
            # 2) Edited-section + uncertain-sentence triage.
            full_session = TriageSession(
                dry_slow,
                session_id=f"sweep-full-{tau:.4f}",
                cutoff=float(tau),
            )
            futures = []
            for sec in sections:
                fast_sigs = fast_signals_by_section[sec.full_section_id]
                triage_sents = tuple(
                    Sentence(
                        node_id=s.node_id,
                        text=s.text,
                        confidence=sig.confidence,
                    )
                    for s, sig in zip(sec.sentences, fast_sigs)
                )
                sec_text = " ".join(s.text for s in sec.sentences)
                ctx = {"section_id": sec.full_section_id, "tau": float(tau)}
                futures.extend(
                    sent_session.submit_section(
                        sec.full_section_id,
                        sec_text,
                        triage_sents,
                        edited_section_id=None,
                        context=ctx,
                    ).values()
                )
                futures.extend(
                    full_session.submit_section(
                        sec.full_section_id,
                        sec_text,
                        triage_sents,
                        edited_section_id=sec.full_section_id,
                        context=ctx,
                    ).values()
                )
            for fut in futures:
                fut.result(timeout=10.0)
        finally:
            dry_slow.shutdown(wait=True)

        triaged_sentences = sent_session.call_count
        skipped_sentences = total_sentences - triaged_sentences
        reduction_rate = (
            round(skipped_sentences / total_sentences, 6) if total_sentences > 0 else 0.0
        )
        rows.append(
            {
                "tau": float(tau),
                "total_sentences": total_sentences,
                "triaged_sentences": triaged_sentences,
                "skipped_sentences": skipped_sentences,
                "sentence_call_reduction_rate": reduction_rate,
                "edited_section_plus_sentence_calls": full_session.call_count,
                "unfiltered_section_plus_sentence_calls": total_sections + total_sentences,
            }
        )
    return rows


def _verify_i6_default_flags_off(
    section: SelectedSection,
    provisional_signals: tuple[Signal, ...],
) -> tuple[bool, int]:
    """Verify I6: default_flags() keeps move OFF and FastPath emits 0 default-visible moves."""
    defaults = default_flags()
    move_flag_off = not defaults["move"].enabled

    reconciler = LayerReconciler()
    nodes = tuple(
        DirtyNode(
            node_id=s.node_id,
            text=s.text,
            level="sentence",
            section_id=section.full_section_id,
            content_hash=_sha256_text(s.text),
        )
        for s in section.sentences
    )

    def _embed(dirty_nodes: tuple[DirtyNode, ...]) -> dict[str, list[float]]:
        return {n.node_id: [0.0] for n in dirty_nodes}

    def _classify(dirty_nodes: tuple[DirtyNode, ...], _embeds: Any) -> tuple[Signal, ...]:
        return provisional_signals

    fp = FastPath(_embed, _classify, reconciler=reconciler, flags=defaults)
    res = fp.on_dirty(nodes)
    visible_moves = sum(1 for sig in res.visible if sig.kind == "move")
    return move_flag_off, visible_moves


def run_live_two_layer_ood_pilot(
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    complete_fn: Callable[[str], str],
    model_version: str,
    out_dir: str | Path,
    classifier: Any | None = None,
    onnx_path: str | Path | None = None,
    fast_classifier: str = "onnx",
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    fast_section_scorer: Any | None = None,
    fast_scores_json: str | Path | None = None,
    n_sections: int = DEFAULT_N_SECTIONS,
    min_sentences: int = DEFAULT_MIN_SENTENCES,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    triage_cutoffs: Sequence[float] | None = None,
    triage_cutoff: float = DEFAULT_TRIAGE_CUTOFF,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    future_timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Run the live two-layer public-OOD pilot and write atomic 0o600 summary.json."""
    if not callable(complete_fn):
        raise TypeError("complete_fn must be callable")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if fast_classifier not in VALID_FAST_CLASSIFIERS:
        raise ValueError(
            f"Unsupported fast_classifier {fast_classifier!r}; expected one of {VALID_FAST_CLASSIFIERS}"
        )

    resolved_distill = validate_distill_dir(distill_dir)
    out_path = validate_pilot_output_dir(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_path = validate_pilot_output_dir(out_path / "summary.json")
    candidates_path = validate_pilot_output_dir(out_path / "candidates.jsonl")
    if candidates_path.exists():
        candidates_path.unlink()

    selection = select_held_out_sections(
        distill_dir=resolved_distill,
        public_jsonl=public_jsonl,
        n_sections=n_sections,
        min_sentences=min_sentences,
        max_sentences=max_sentences,
        seed=seed,
        held_out_fraction=held_out_fraction,
    )

    # 1. Fast pass: load saved Step-A fast signals OR run fast classifier live.
    if fast_scores_json is not None:
        fast_res = load_fast_scores(fast_scores_json, selection)
        fast_signals_source = "fast_signals_json"
        fast_signals_sha256: str | None = fast_res["fast_signals_sha256"]
        effective_fast_classifier = fast_res["fast_classifier"]
    else:
        fast_res = _score_sections_fast(
            selection,
            distill_dir=resolved_distill,
            fast_classifier=fast_classifier,
            classifier=classifier,
            onnx_path=onnx_path,
            fast_section_scorer=fast_section_scorer,
            hf_model_dir=hf_model_dir,
            device=device,
        )
        fast_signals_source = "live"
        fast_signals_sha256 = None
        effective_fast_classifier = fast_classifier

    fast_section_latencies_ms = fast_res["fast_section_latencies_ms"]
    fast_per_sentence_latencies_ms = fast_res["fast_per_sentence_latencies_ms"]
    fast_signals_by_section = fast_res["fast_signals_by_section"]
    fast_role_counts = fast_res["fast_role_counts"]
    fast_i4_valid = fast_res["fast_i4_valid"]
    fast_model_name = fast_res["fast_model_name"]
    onnx_model_name = fast_model_name

    # 2. I6 verification: default_flags() keeps move OFF and 0 default-visible moves.
    i6_move_off, i6_visible_moves = _verify_i6_default_flags_off(
        selection.sections[0],
        fast_signals_by_section[selection.sections[0].full_section_id],
    )

    # 3. LY-03 TriageSession cutoff sweep (always include custom triage_cutoff).
    custom_cutoff = float(triage_cutoff)
    if not math.isfinite(custom_cutoff) or not (0.0 <= custom_cutoff <= 1.0):
        raise ValueError("triage_cutoff must be a finite float in [0.0, 1.0]")
    if triage_cutoffs is None:
        use_modernbert_sweep = (
            effective_fast_classifier == "modernbert-hf" or fast_scores_json is not None
        )
        base_cutoffs = (
            MODERNBERT_TRIAGE_SWEEP_CUTOFFS
            if use_modernbert_sweep
            else DEFAULT_TRIAGE_SWEEP_CUTOFFS
        )
    else:
        base_cutoffs = tuple(float(c) for c in triage_cutoffs)
    effective_cutoffs = [float(c) for c in base_cutoffs]
    if not any(math.isclose(c, custom_cutoff, rel_tol=0.0, abs_tol=1e-9) for c in effective_cutoffs):
        effective_cutoffs = sorted((*effective_cutoffs, custom_cutoff))
    triage_sweep = _run_triage_cutoff_sweep(
        selection.sections,
        fast_signals_by_section,
        effective_cutoffs,
    )

    # 4. Live SlowPath (LY-02) + LayerReconciler (LY-04/LY-11) + LY-06 + LY-05 + LY-08 + DS-01.
    monitor = DisagreementMonitor(window_size=500)
    reconciler = _MonitoringReconciler(monitor)
    label_store = CandidateLabelStore(candidates_path)

    llm_lock = threading.Lock()
    llm_call_count = 0
    stale_gate_armed = threading.Event()
    stale_in_flight = threading.Event()
    stale_edit_done = threading.Event()

    def _instrumented_complete(prompt: str) -> str:
        nonlocal llm_call_count
        if stale_gate_armed.is_set():
            stale_in_flight.set()
            stale_edit_done.wait(timeout=15.0)
        raw = complete_fn(prompt)
        with llm_lock:
            llm_call_count += 1
        return raw

    review_fn = make_local_llm_slow_review_fn(
        _instrumented_complete,
        model_version=model_version,
    )
    slow_path = SlowPath(
        review_fn,
        max_workers=1,
        max_pending=max(16, len(selection.sections) + 4),
        cache_entries=max(64, len(selection.sections) * 2),
        reconciler=reconciler,
        label_store=label_store,
        model_version=model_version,
    )

    submit_latencies_ms: list[float] = []
    slow_section_latencies_ms: list[float] = []
    accepted_sections: list[tuple[SelectedSection, str, dict[str, Any], dict[str, str]]] = []
    parse_error_count = 0
    slow_role_counts: Counter[str] = Counter()
    confirmed_replaced_all = True
    slow_i4_valid = True

    try:
        for sec in selection.sections:
            # Offer fast ONNX provisional signals into the shared reconciler under each
            # sentence's own content hash (LY-11 / D-154).
            node_hashes = {s.node_id: _sha256_text(s.text) for s in sec.sentences}
            for sig in fast_signals_by_section[sec.full_section_id]:
                reconciler.offer(sig, node_hashes[sig.node_id])

            sec_text = " ".join(s.text for s in sec.sentences)
            sec_ctx = {
                "section_id": sec.full_section_id,
                "sentences": [{"node_id": s.node_id, "text": s.text} for s in sec.sentences],
                "model_version": model_version,
            }

            t_sub0 = time.perf_counter()
            fut = slow_path.submit(
                sec.full_section_id,
                sec_text,
                sec_ctx,
                node_hashes=node_hashes,
            )
            submit_ms = (time.perf_counter() - t_sub0) * 1000.0
            submit_latencies_ms.append(submit_ms)

            t_wait0 = time.perf_counter()
            try:
                status = fut.result(timeout=future_timeout_s)
            except ValueError:
                parse_error_count += 1
                confirmed_replaced_all = False
                continue
            wait_ms = (time.perf_counter() - t_wait0) * 1000.0
            slow_section_latencies_ms.append(wait_ms)

            if status == "accepted":
                accepted_sections.append((sec, sec_text, sec_ctx, node_hashes))
                for s in sec.sentences:
                    cur = reconciler.current(s.node_id, "sentence", "move")
                    if cur is None or cur.layer != "confirmed" or cur.method_ref != f"slow_llm:{model_version}":
                        confirmed_replaced_all = False
                    else:
                        slow_role_counts[str(cur.value)] += 1
                        if (
                            isinstance(cur.confidence, bool)
                            or not isinstance(cur.confidence, (int, float))
                            or not math.isfinite(cur.confidence)
                            or not (0.0 <= cur.confidence <= 1.0)
                            or not cur.computed_at
                        ):
                            slow_i4_valid = False
            else:
                confirmed_replaced_all = False

        # 5. LY-06: Warm re-submission of all accepted sections -> 100% cache hit, 0 extra LLM calls.
        with llm_lock:
            calls_before_cache = llm_call_count
        cache_hits = 0
        for sec, sec_text, sec_ctx, node_hashes in accepted_sections:
            cfut = slow_path.submit(
                sec.full_section_id,
                sec_text,
                sec_ctx,
                node_hashes=node_hashes,
            )
            cstatus = cfut.result(timeout=30.0)
            if cstatus == "cached":
                cache_hits += 1
        with llm_lock:
            cached_extra_llm_calls = llm_call_count - calls_before_cache

        resubmitted_count = len(accepted_sections)
        cache_hit_rate = (
            round(cache_hits / resubmitted_count, 6) if resubmitted_count > 0 else 0.0
        )

        # 6. LY-05: Edit-during-inflight staleness discard check on section 0.
        stale_sec = selection.sections[0]
        stale_sec_id = f"{stale_sec.full_section_id}__stale_probe"
        stale_sents_v1 = [
            {"node_id": f"{s.node_id}__v1", "text": s.text}
            for s in stale_sec.sentences[:4]
        ]
        stale_text_v1 = " ".join(item["text"] for item in stale_sents_v1)
        stale_hashes_v1 = {item["node_id"]: _sha256_text(item["text"]) for item in stale_sents_v1}
        stale_ctx_v1 = {
            "section_id": stale_sec_id,
            "sentences": stale_sents_v1,
            "model_version": model_version,
        }

        stale_sents_v2 = [
            {
                "node_id": item["node_id"],
                "text": (item["text"] + " Updated during edit." if idx == 0 else item["text"]),
            }
            for idx, item in enumerate(stale_sents_v1)
        ]
        stale_text_v2 = " ".join(item["text"] for item in stale_sents_v2)
        stale_ctx_v2 = {
            "section_id": stale_sec_id,
            "sentences": stale_sents_v2,
            "model_version": model_version,
        }

        stale_gate_armed.set()
        stale_fut = slow_path.submit(
            stale_sec_id,
            stale_text_v1,
            stale_ctx_v1,
            node_hashes=stale_hashes_v1,
        )
        in_flight_observed = stale_in_flight.wait(timeout=30.0)
        slow_path.note_edit(stale_sec_id, stale_text_v2, stale_ctx_v2)
        stale_edit_done.set()
        stale_gate_armed.clear()
        try:
            stale_status = stale_fut.result(timeout=future_timeout_s)
        except ValueError:
            # Even if the discarded LLM response failed parsing, StalenessGuard still
            # evaluates accept(ticket) before returning; report cleanly without raw text.
            stale_status = "error"
        stale_discard_count = slow_path.discard_count

        # 7. LY-08: DisagreementMonitor snapshot + tau_5pct-abstained secondary metric.
        disagreement_payload = monitor.debug_payload()
        move_stats = disagreement_payload["kinds"].get("move", {})
        disagreement_comparisons = int(move_stats.get("total", 0))
        disagreement_count = int(move_stats.get("disagreements", 0))
        disagreement_rate = move_stats.get("rate")

        tau_5pct = (
            float(fast_res["role_accept_tau"])
            if fast_res.get("role_accept_tau") is not None
            else MODERNBERT_TAU_5PCT
        )
        accepted_comparisons = 0
        accepted_disagreements = 0
        abstained_sentences = 0
        for sec, _sec_text, _sec_ctx, _node_hashes in accepted_sections:
            fast_by_node = {sig.node_id: sig for sig in fast_signals_by_section[sec.full_section_id]}
            for s in sec.sentences:
                fast_sig = fast_by_node.get(s.node_id)
                slow_sig = reconciler.current(s.node_id, "sentence", "move")
                if fast_sig is None or slow_sig is None or slow_sig.layer != "confirmed":
                    continue
                if fast_sig.confidence >= tau_5pct:
                    accepted_comparisons += 1
                    if str(fast_sig.value) != str(slow_sig.value):
                        accepted_disagreements += 1
                else:
                    abstained_sentences += 1
        total_abstained_eval = accepted_comparisons + abstained_sentences
        tau_5pct_abstained = {
            "tau_5pct": round(tau_5pct, 6),
            "accepted_comparisons": accepted_comparisons,
            "abstained_sentences": abstained_sentences,
            "accepted_disagreements": accepted_disagreements,
            "accepted_disagreement_rate": (
                round(accepted_disagreements / accepted_comparisons, 6)
                if accepted_comparisons > 0
                else None
            ),
            "coverage": (
                round(accepted_comparisons / total_abstained_eval, 6)
                if total_abstained_eval > 0
                else 0.0
            ),
        }

        # 8. DS-01: CandidateLabelStore readback.
        stored_records = list(label_store.iter_candidates())
        stored_candidates = len(stored_records)
        candidates_model_version_match = bool(stored_records) and all(
            rec.get("model_version") == model_version and rec.get("source") == "slow_layer"
            for rec in stored_records
        )

        with llm_lock:
            total_llm_calls = llm_call_count
    finally:
        slow_path.shutdown(wait=True)

    # Separate overall slow latencies vs warm slow latencies (excluding cold-load item 0).
    overall_slow_stats = _latency_stats(slow_section_latencies_ms)
    warm_slow_latencies = slow_section_latencies_ms[1:] if len(slow_section_latencies_ms) > 1 else []
    warm_slow_stats = _latency_stats(warm_slow_latencies)
    cold_first_ms = round(slow_section_latencies_ms[0], 4) if slow_section_latencies_ms else None

    total_selected_sentences = sum(len(sec.sentences) for sec in selection.sections)
    fast_latency_block: dict[str, Any] = {
        **_latency_stats(fast_section_latencies_ms),
        "per_sentence_median_ms": _latency_stats(fast_per_sentence_latencies_ms)["median_ms"],
        "per_sentence_p95_ms": _latency_stats(fast_per_sentence_latencies_ms)["p95_ms"],
        "i4_fields_valid": fast_i4_valid,
        "role_distribution": dict(sorted(fast_role_counts.items())),
        "device": fast_res["fast_device"],
        "precision": fast_res["fast_precision"],
        "model_load_seconds": fast_res["model_load_seconds"],
        "role_accept_tau": fast_res["role_accept_tau"],
        "peak_cuda_vram_mib": fast_res["peak_cuda_vram_mib"],
    }
    summary: dict[str, Any] = {
        "schema": "ly02-live-two-layer-ood-pilot/1",
        "computed_at": datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "basis": PROVISIONAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "not_a_gate_verdict": True,
        "model_version": model_version,
        "fast_classifier": effective_fast_classifier,
        "fast_model": fast_model_name,
        "fast_signals_source": fast_signals_source,
        "fast_signals_sha256": fast_signals_sha256,
        "onnx_model": onnx_model_name,
        "triage_default_cutoff": float(triage_cutoff),
        "i6_default_move_flag_off": i6_move_off,
        "i6_default_visible_move_signals": i6_visible_moves,
        "selection": {
            "total_documents": selection.total_documents,
            "train_documents": selection.train_documents,
            "held_out_documents": selection.held_out_documents,
            "represented_held_out_documents": selection.represented_held_out_documents,
            "skipped_by_prompt_lint": selection.skipped_by_prompt_lint,
            "train_doc_overlap": selection.train_doc_overlap,
            "selected_sections": len(selection.sections),
            "selected_sentences": total_selected_sentences,
            "sentences_per_section": [len(sec.sentences) for sec in selection.sections],
            "seed": seed,
            "held_out_fraction": held_out_fraction,
        },
        "fast_onnx_latency_ms": {
            **_latency_stats(fast_section_latencies_ms),
            "per_sentence_median_ms": _latency_stats(fast_per_sentence_latencies_ms)["median_ms"],
            "per_sentence_p95_ms": _latency_stats(fast_per_sentence_latencies_ms)["p95_ms"],
            "i4_fields_valid": fast_i4_valid,
            "role_distribution": dict(sorted(fast_role_counts.items())),
        },
        "fast_latency_ms": fast_latency_block,
        "slow_submit_latency_ms": _latency_stats(submit_latencies_ms),
        "triage_cutoff_sweep": triage_sweep,
        "slow_llm": {
            "submitted_sections": len(selection.sections),
            "accepted_sections": len(accepted_sections),
            "parse_error_count": parse_error_count,
            "total_llm_calls": total_llm_calls,
            "confirmed_replaced_provisional": confirmed_replaced_all and len(accepted_sections) > 0,
            "i4_fields_valid": slow_i4_valid and len(accepted_sections) > 0,
            "role_distribution": dict(sorted(slow_role_counts.items())),
            "latency_ms": {
                "cold_first_ms": cold_first_ms,
                "overall_median_ms": overall_slow_stats["median_ms"],
                "overall_p95_ms": overall_slow_stats["p95_ms"],
                "overall_mean_ms": overall_slow_stats["mean_ms"],
                "overall_max_ms": overall_slow_stats["max_ms"],
                "warm_count": warm_slow_stats["count"],
                "warm_median_ms": warm_slow_stats["median_ms"],
                "warm_p95_ms": warm_slow_stats["p95_ms"],
                "warm_mean_ms": warm_slow_stats["mean_ms"],
                "warm_max_ms": warm_slow_stats["max_ms"],
            },
        },
        "ly06_cache": {
            "resubmitted_sections": resubmitted_count,
            "cache_hits": cache_hits,
            "cache_hit_rate": cache_hit_rate,
            "extra_llm_calls": cached_extra_llm_calls,
        },
        "ly05_staleness": {
            "in_flight_observed": in_flight_observed,
            "stale_status": stale_status,
            "stale_discard_count": stale_discard_count,
        },
        "ly08_disagreement": {
            "comparisons": disagreement_comparisons,
            "disagreements": disagreement_count,
            "rate": round(float(disagreement_rate), 6) if disagreement_rate is not None else None,
            "tau_5pct_abstained": tau_5pct_abstained,
            "debug_payload": disagreement_payload,
        },
        "ds01_candidate_store": {
            "stored_candidates": stored_candidates,
            "model_version_match": candidates_model_version_match,
        },
        "i8_d197_clean": True,
    }
    summary["i8_d197_clean"] = _check_summary_i8_d197(summary)
    if not summary["i8_d197_clean"]:
        raise ValueError("Summary failed I8/D-197 hygiene check")

    encoded = (
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    summary_sha256 = _write_bytes_atomic_0600(summary_path, encoded)
    summary["summary_sha256"] = summary_sha256
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Preserve 100% backward compatibility with legacy `run` subcommand invocation.
    if raw_argv and raw_argv[0] == "run":
        raw_argv = raw_argv[1:]

    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_two_layer_ood_pilot",
        description="Run the offline/local-only LY-02..LY-08 live two-layer public-OOD pilot.",
    )
    parser.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help=f"Read-only distill directory (default: {DEFAULT_DISTILL_DIR}).",
    )
    parser.add_argument(
        "--public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_JSONL,
        help=f"Read-only public OOD JSONL (default: {DEFAULT_PUBLIC_JSONL}).",
    )
    parser.add_argument(
        "--fast-classifier",
        choices=VALID_FAST_CLASSIFIERS,
        default="onnx",
        help="Fast-layer classifier backend: legacy 'onnx' (default) or 'modernbert-hf'.",
    )
    parser.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help=f"Local HuggingFace ModernBERT model directory (default: {DEFAULT_HF_MODEL_DIR}).",
    )
    parser.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default="cuda",
        help="Device for ModernBERT fast-path scoring ('cuda' or 'cpu', default: cuda).",
    )
    parser.add_argument(
        "--collect-fast-only",
        action="store_true",
        help="Step A: score held-out sections with fast classifier, save 0o600 JSON, and exit with zero LLM calls.",
    )
    parser.add_argument(
        "--save-fast-scores",
        type=Path,
        default=None,
        help="Output JSON path for Step A fast scores (required with --collect-fast-only).",
    )
    parser.add_argument(
        "--fast-scores-json",
        type=Path,
        default=None,
        help="Step B: load precomputed Step A fast scores JSON (mutually exclusive with --collect-fast-only).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local llama-swap model id (use $GQ_MODEL inside a gq lease; required unless --collect-fast-only).",
    )
    parser.add_argument(
        "--out",
        "--out-dir",
        dest="out",
        type=Path,
        default=None,
        help="Output directory for untracked summary.json and candidates.jsonl.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_GATEWAY_URL,
        help=f"Local/LAN llama-swap gateway base URL (default: {DEFAULT_GATEWAY_URL}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--n-sections",
        type=int,
        default=DEFAULT_N_SECTIONS,
        help=f"Number of stratified held-out sections (default: {DEFAULT_N_SECTIONS}).",
    )
    parser.add_argument(
        "--min-sentences",
        type=int,
        default=DEFAULT_MIN_SENTENCES,
        help=f"Minimum sentences per section (default: {DEFAULT_MIN_SENTENCES}).",
    )
    parser.add_argument(
        "--max-sentences",
        type=int,
        default=DEFAULT_MAX_SENTENCES,
        help=f"Maximum sentences per section (default: {DEFAULT_MAX_SENTENCES}).",
    )
    parser.add_argument(
        "--triage-cutoff",
        type=float,
        default=DEFAULT_TRIAGE_CUTOFF,
        help=f"Default triage confidence cutoff (default: {DEFAULT_TRIAGE_CUTOFF}).",
    )
    args = parser.parse_args(raw_argv)

    if args.collect_fast_only and args.fast_scores_json is not None:
        parser.error("--collect-fast-only and --fast-scores-json are mutually exclusive")

    if args.collect_fast_only:
        save_path = args.save_fast_scores
        if save_path is None:
            if args.out is not None:
                save_path = args.out / "fast_scores.json"
            else:
                parser.error("--collect-fast-only requires --save-fast-scores (or --out-dir)")
        payload = collect_fast_scores(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            save_fast_scores=save_path,
            fast_classifier=args.fast_classifier,
            hf_model_dir=args.hf_model_dir,
            device=args.device,
            n_sections=args.n_sections,
            min_sentences=args.min_sentences,
            max_sentences=args.max_sentences,
        )
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if not args.model:
        parser.error("--model is required unless --collect-fast-only is set")
    if args.out is None:
        parser.error("--out / --out-dir is required")

    validate_gateway_url(args.base_url)
    client = LocalGatewayClient(
        model=args.model,
        base_url=args.base_url,
        timeout_s=args.timeout,
    )
    summary = run_live_two_layer_ood_pilot(
        distill_dir=args.distill_dir,
        public_jsonl=args.public_jsonl,
        complete_fn=client,
        model_version=args.model,
        out_dir=args.out,
        fast_classifier=args.fast_classifier,
        hf_model_dir=args.hf_model_dir,
        device=args.device,
        fast_scores_json=args.fast_scores_json,
        n_sections=args.n_sections,
        min_sentences=args.min_sentences,
        max_sentences=args.max_sentences,
        triage_cutoff=args.triage_cutoff,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
