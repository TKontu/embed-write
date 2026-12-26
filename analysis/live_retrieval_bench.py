"""EX-03 / MT-03 live RTX 3090 exemplar retrieval diversity & recall@k benchmark.

Evaluates ``ExemplarIndex`` (``EX-01`` / ``EX-02`` / ``EX-03``) and global
unbucketed nearest-neighbour retrieval (``MT-03``: ``recall_at_k``,
``same_move_rate``) on public open-license OOD-01 documents from
``output/distill-r313/`` across 6 ``(dim, max_per_document)`` configurations:
- ``1024``-dim full ``BAAI/bge-m3`` vs ``128``-dim document-centered PCA
  (``G-03`` / ``D-193``)
- ``max_per_document in (None, 2, 1)`` (``EX-03``)

Invariants upheld:
- ``D-170`` / attribution: strictly ``reference_provenance = "llm_built"``,
  ``expert_count = 0``, ``$0.00`` USD, not a gate verdict.
- ``I2``: sentence-level embeddings only (``level = "sentence"``).
- ``I6``: no signal flag or gate is changed or enabled; unwired by design in
  ``generation/propose.py`` until G-04/editor wiring.
- ``I8``: zero aggregate keys containing banned words in any output payload.
- ``I9``: strictly offline (``local_files_only=True``), zero paid APIs, zero
  top-level ``numpy`` / ``torch`` / ``transformers`` imports.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import time
import tracemalloc
from typing import Any

from analysis.exemplar_index import (
    CrossLevelError,
    DEFAULT_PCA_DIMS,
    ExemplarIndex,
    IndexedPassage,
    PcaProjection,
    fit_pca_projection,
)
from analysis.label_store import CandidateLabelStore
from analysis.live_exemplar_index import normalize_section_type
from analysis.signals import BANNED_WORDS
from analysis.training_set import build_training_set, load_document_map
from experiments.metrics.retrieval import mean_recall_at_k, mean_same_move_rate

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ex03-retrieval-bench-r313")
DEFAULT_SCALE_OUT_PATH = Path(
    "/work/embed-write/output/ex03-retrieval-scale-bench-r313/summary.json"
)
DEFAULT_SCALE_PASSAGE_COUNTS: tuple[int, ...] = (10_000, 50_000, 100_000)
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_MAX_PER_DOCUMENT_GRID: tuple[int | None, ...] = (None, 2, 1)

ALLOWED_LABEL_SOURCES: tuple[str, ...] = ("llm_consensus", "slow_layer")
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
FORBIDDEN_USE_VALUES: frozenset[str] = frozenset(
    {"test_half", "private", "locked", "corpus"}
)
FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset(
    {"private", "corpus", "expert", "human"}
)
BENCH_BASIS = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a gate verdict)"
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

QueryEmbedder = Callable[
    [Sequence[str]], tuple[list[list[float]], dict[str, Any]]
]


@dataclass(frozen=True)
class _HeldOutQuery:
    node_id: str
    document_id: str
    genre: str
    section_type: str
    move: str
    text: str
    cached_vector: tuple[float, ...]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse any input path outside an output/ directory or containing private markers."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused public input path {path}: contains forbidden private token {bad_tok!r}"
        )
    parent_parts_lower = [p.lower() for p in resolved.parent.parts]
    if "output" not in parent_parts_lower:
        raise ValueError(
            f"refused public input path {path}: input must reside under an output/ directory"
        )
    if not resolved.is_file():
        raise ValueError(f"public input file does not exist: {resolved}")
    return resolved


def validate_safe_out_dir(out_dir: Path | str) -> Path:
    """Refuse writes into tracked repository paths outside output/ or private paths."""
    resolved = Path(out_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused output path {out_dir}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"refused: output path {out_dir} lies inside tracked repository {root} "
                    "outside output/"
                )
    return resolved


def _resolve_summary_path(out_path: Path | str) -> Path:
    """Resolve either a target .json file path or output directory safely."""
    candidate = Path(out_path)
    if candidate.suffix.lower() == ".json":
        resolved_file = candidate.resolve()
        bad_tok = _has_forbidden_path_token(resolved_file)
        if bad_tok is not None:
            raise ValueError(
                f"refused output path {out_path}: contains forbidden private token {bad_tok!r}"
            )
        safe_parent = validate_safe_out_dir(resolved_file.parent)
        return safe_parent / resolved_file.name
    safe_dir = validate_safe_out_dir(candidate)
    return safe_dir / "summary.json"


def _read_proc_status_mb() -> dict[str, float]:
    """Read Linux /proc/self/status VmRSS and VmHWM in MiB (0.0 if unavailable)."""
    rss_mb = 0.0
    hwm_mb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            with status_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            rss_mb = float(parts[1]) / 1024.0
                    elif line.startswith("VmHWM:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            hwm_mb = float(parts[1]) / 1024.0
        except OSError:
            pass
    return {"vmrss_mb": round(rss_mb, 3), "vmhwm_mb": round(hwm_mb, 3)}


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            for tok in BANNED_WORDS:
                if tok in low:
                    raise ValueError(
                        f"I8 violation: forbidden token {tok!r} in output key "
                        f"{prefix}{key_str!r}"
                    )
            _assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_no_i8_keys(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".ex03_bench_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _load_public_metadata_and_heldout_texts(
    public_jsonl: Path,
    held_out_ids: set[str],
) -> tuple[dict[tuple[str, str], tuple[str, str]], dict[str, str], dict[str, str]]:
    """Stream public.jsonl metadata and retain raw text ONLY for held-out query IDs."""
    resolved = validate_public_input_path(public_jsonl)
    section_meta: dict[tuple[str, str], tuple[str, str]] = {}
    doc_genre: dict[str, str] = {}
    held_out_texts: dict[str, str] = {}
    seen_node_ids: set[str] = set()

    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"{resolved}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{resolved}: line {lineno}: expected JSON object")

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing or empty 'doc'")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden marker {tok!r} in doc"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing or empty 'use'")
            if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'use' value {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip() or "public"
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'source' value {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            section_type = normalize_section_type(row.get("heading"))
            section_meta[(doc_id, section_id)] = (src_val, section_type)
            doc_genre[doc_id] = src_val

            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{resolved}: line {lineno}: 'paragraphs' must be a list")

            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{resolved}: line {lineno}: paragraph {p_idx} must be a JSON object"
                    )
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        raise ValueError(
                            f"{resolved}: line {lineno}: paragraph {p_idx} 'text' must be str"
                        )
                    para_sents = _segment_sentences_deterministic(raw_text)

                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    if node_id in held_out_ids:
                        held_out_texts[node_id] = sent_text

    if not section_meta:
        raise ValueError(f"{resolved}: no public section records found")
    return section_meta, doc_genre, held_out_texts


def _stream_vectors_for_nodes(
    vectors_path: Path,
    needed_ids: set[str],
) -> tuple[dict[str, tuple[float, ...]], int]:
    """Stream vectors.jsonl, retaining only vectors for ``needed_ids``."""
    resolved = validate_public_input_path(vectors_path)
    vectors: dict[str, tuple[float, ...]] = {}
    dim: int | None = None
    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{resolved}: line {lineno}: malformed JSON: {exc}"
                ) from None
            if not isinstance(rec, dict):
                raise ValueError(f"{resolved}: line {lineno}: expected JSON object")
            node_id = rec.get("node_id")
            if not isinstance(node_id, str) or node_id not in needed_ids:
                continue
            raw_vec = rec.get("vector")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError(
                    f"{resolved}: line {lineno}: vector for {node_id!r} must be a non-empty list"
                )
            if dim is None:
                dim = len(raw_vec)
            elif len(raw_vec) != dim:
                raise ValueError(
                    f"{resolved}: line {lineno}: vector dim {len(raw_vec)} != expected {dim}"
                )
            vectors[node_id] = tuple(float(x) for x in raw_vec)

    if dim is None or not vectors:
        raise ValueError(f"{resolved}: no matching vectors loaded")
    missing = needed_ids - vectors.keys()
    if missing:
        sample_missing = sorted(missing)[:3]
        raise ValueError(
            f"{resolved}: missing {len(missing)} vectors (e.g. {sample_missing})"
        )
    return vectors, dim


def _extract_section_id(node_id: str, document_id: str) -> str:
    prefix = f"{document_id}__"
    if node_id.startswith(prefix):
        rest = node_id[len(prefix) :]
        if "__" in rest:
            return rest.split("__", 1)[0]
        return rest
    return "unknown"


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _summarize_latency(samples_ms: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(x) for x in samples_ms)
    return {
        "min_ms": round(ordered[0], 4) if ordered else 0.0,
        "median_ms": round(_percentile(ordered, 50.0), 4),
        "p95_ms": round(_percentile(ordered, 95.0), 4),
        "mean_ms": round(statistics.fmean(ordered), 4) if ordered else 0.0,
        "max_ms": round(ordered[-1], 4) if ordered else 0.0,
    }


def _cosine_vectors(a: Sequence[float], b: Sequence[float]) -> float:
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    val = dot / (na * nb)
    if val > 1.0:
        return 1.0
    if val < -1.0:
        return -1.0
    return val


def _compute_doc_means_by_doc(
    rows: Sequence[tuple[str, tuple[float, ...]]], dim: int
) -> dict[str, tuple[float, ...]]:
    """Compute per-document mean vectors (lazy numpy with pure-stdlib fallback)."""
    by_doc: dict[str, list[tuple[float, ...]]] = {}
    for doc_id, vec in rows:
        by_doc.setdefault(doc_id, []).append(vec)
    try:
        import numpy as np
    except ImportError:
        np = None

    means: dict[str, tuple[float, ...]] = {}
    if np is not None:
        for doc_id, vecs in by_doc.items():
            arr = np.asarray(vecs, dtype=np.float64)
            mean_arr = arr.mean(axis=0)
            if mean_arr.shape != (dim,):
                raise ValueError(f"unexpected mean shape {mean_arr.shape} for {doc_id}")
            means[doc_id] = tuple(float(v) for v in mean_arr)
        return means

    for doc_id, vecs in by_doc.items():
        n = len(vecs)
        means[doc_id] = tuple(math.fsum(v[j] for v in vecs) / n for j in range(dim))
    return means


def embed_queries_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    max_length: int = 512,
    warmup: int = 2,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import RTX 3090 BGE-M3 offline per-query CLS+L2 embedder (local_files_only=True)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")
    if not texts:
        raise ValueError("texts must be non-empty")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for embed_queries_bge_m3_cuda")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model = model.to(device)
    model.eval()
    t_load = time.perf_counter() - t0

    use_bf16 = precision == "bf16"
    warmup_count = min(max(0, warmup), len(texts))
    with torch.inference_mode():
        for w_idx in range(warmup_count):
            encoded = tokenizer(
                [texts[w_idx]],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                outputs = model(**encoded)
            _ = F.normalize(outputs.last_hidden_state[:, 0].float(), p=2, dim=-1)
        torch.cuda.synchronize(device)

        vectors: list[list[float]] = []
        per_query_latency_ms: list[float] = []
        t_infer_start = time.perf_counter()
        for text in texts:
            torch.cuda.synchronize(device)
            tq0 = time.perf_counter()
            encoded = tokenizer(
                [text],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                outputs = model(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0].float()
            norm_emb = F.normalize(cls_emb, p=2, dim=-1)
            vec = norm_emb[0].cpu().tolist()
            torch.cuda.synchronize(device)
            per_query_latency_ms.append((time.perf_counter() - tq0) * 1000.0)
            vectors.append(vec)
        t_infer = time.perf_counter() - t_infer_start

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)

    del model, tokenizer
    torch.cuda.empty_cache()

    dim = len(vectors[0]) if vectors else 0
    return vectors, {
        "model_id": model_id,
        "dim": dim,
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "load_s": round(t_load, 4),
        "infer_s": round(t_infer, 4),
        "peak_vram_mb": peak_vram_mb,
        "warmup_queries": warmup_count,
        "per_query_latency_ms": per_query_latency_ms,
    }


class _GlobalRetriever:
    """Global unbucketed exact cosine retriever over train passages for MT-03."""

    def __init__(
        self,
        passages: Sequence[IndexedPassage],
        *,
        projection: PcaProjection | None = None,
    ) -> None:
        self._passages = list(passages)
        self._projection = projection
        self._np: Any = None
        self._mat: Any = None
        self._unit_rows: list[tuple[float, ...]] = []

        try:
            import numpy as np
        except ImportError:
            np = None
        self._np = np

        if not self._passages:
            return

        if np is not None:
            mat = np.asarray([p.vector for p in self._passages], dtype=np.float64)
            if projection is not None:
                if projection.center_by_document:
                    by_doc: dict[str, list[int]] = {}
                    for idx, p in enumerate(self._passages):
                        by_doc.setdefault(p.document_id, []).append(idx)
                    for indices in by_doc.values():
                        mat[indices] -= mat[indices].mean(axis=0)
                mean_arr = np.asarray(projection.mean, dtype=np.float64)
                comps_arr = np.asarray(projection.components, dtype=np.float64)
                projected = (mat - mean_arr) @ comps_arr.T
                norms = np.linalg.norm(projected, axis=1, keepdims=True)
                self._mat = projected / norms
            else:
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                self._mat = mat / norms
        else:
            doc_means: dict[str, tuple[float, ...]] = {}
            if projection is not None and projection.center_by_document:
                doc_means = _compute_doc_means_by_doc(
                    [(p.document_id, p.vector) for p in self._passages],
                    projection.input_dim,
                )
            for p in self._passages:
                if projection is not None:
                    unit = projection.project(
                        p.vector,
                        level=p.level,
                        document_mean=doc_means.get(p.document_id),
                    )
                else:
                    norm = math.sqrt(math.fsum(x * x for x in p.vector))
                    unit = tuple(x / norm for x in p.vector)
                self._unit_rows.append(unit)

    def retrieve(
        self,
        *,
        query_vector: Sequence[float],
        current_document_id: str,
        limit: int,
        max_per_document: int | None,
        query_document_mean: Sequence[float] | None = None,
    ) -> list[tuple[float, IndexedPassage]]:
        if not self._passages or limit <= 0:
            return []

        if self._projection is not None:
            q_unit = self._projection.project(
                query_vector,
                level="sentence",
                document_mean=query_document_mean,
            )
        else:
            norm = math.sqrt(math.fsum(x * x for x in query_vector))
            q_unit = tuple(x / norm for x in query_vector)

        candidates: list[tuple[float, IndexedPassage]] = []
        used_subset = False
        if self._np is not None and self._mat is not None:
            sims = self._mat @ self._np.asarray(q_unit, dtype=self._np.float64)
            self._np.clip(sims, -1.0, 1.0, out=sims)
            n_total = len(self._passages)
            k_part = min(n_total, max(256, limit * 32))
            if n_total > 512 and k_part < n_total:
                part_idx = self._np.argpartition(-sims, k_part - 1)[:k_part]
                cutoff = float(sims[part_idx].min())
                cand_idx = self._np.flatnonzero(sims >= cutoff)
                if len(cand_idx) < n_total // 2:
                    used_subset = True
                    for idx in cand_idx.tolist():
                        passage = self._passages[idx]
                        if passage.document_id == current_document_id:
                            continue
                        candidates.append((float(sims[idx]), passage))
                else:
                    for passage, sim in zip(self._passages, sims.tolist()):
                        if passage.document_id == current_document_id:
                            continue
                        candidates.append((float(sim), passage))
            else:
                for passage, sim in zip(self._passages, sims.tolist()):
                    if passage.document_id == current_document_id:
                        continue
                    candidates.append((float(sim), passage))
        else:
            for passage, unit in zip(self._passages, self._unit_rows):
                if passage.document_id == current_document_id:
                    continue
                sim = math.fsum(q * u for q, u in zip(q_unit, unit))
                if sim > 1.0:
                    sim = 1.0
                elif sim < -1.0:
                    sim = -1.0
                candidates.append((sim, passage))

        def _select_top(items: list[tuple[float, IndexedPassage]]) -> list[tuple[float, IndexedPassage]]:
            items.sort(key=lambda item: (-item[0], item[1].id))
            chosen: list[tuple[float, IndexedPassage]] = []
            per_doc: dict[str, int] = {}
            for sim, passage in items:
                if max_per_document is not None:
                    cnt = per_doc.get(passage.document_id, 0)
                    if cnt >= max_per_document:
                        continue
                    per_doc[passage.document_id] = cnt + 1
                chosen.append((sim, passage))
                if len(chosen) == limit:
                    break
            return chosen

        selected = _select_top(candidates)
        if used_subset and len(selected) < limit and self._np is not None and self._mat is not None:
            full_candidates = [
                (float(sim), passage)
                for passage, sim in zip(self._passages, sims.tolist())
                if passage.document_id != current_document_id
            ]
            selected = _select_top(full_candidates)
        return selected


def _config_label(arm_prefix: str, max_per_document: int | None) -> str:
    if max_per_document is None:
        return f"{arm_prefix}_uncapped"
    return f"{arm_prefix}_cap{max_per_document}"


def run_bench(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    n_queries: int | None = 100,
    full_heldout: bool = False,
    pca_dims: int = DEFAULT_PCA_DIMS,
    bucket_limit: int = 5,
    global_k_values: tuple[int, ...] = (5, 10),
    max_per_document_grid: Sequence[int | None] = DEFAULT_MAX_PER_DOCUMENT_GRID,
    held_out_fraction: float = 0.2,
    seed: int = 0,
    embedder: QueryEmbedder | None = None,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    write_summary: bool = True,
) -> dict[str, Any]:
    """Run the EX-03 diversity & MT-03 retrieval benchmark across 6 configs."""
    use_full_heldout = bool(full_heldout) or (n_queries is None)
    if not use_full_heldout and (type(n_queries) is not int or n_queries < 1):
        raise ValueError("n_queries must be a positive integer or None")
    if type(pca_dims) is not int or pca_dims < 1:
        raise ValueError("pca_dims must be a positive integer")
    if type(bucket_limit) is not int or bucket_limit < 1:
        raise ValueError("bucket_limit must be a positive integer")
    if not global_k_values or any(type(k) is not int or k < 1 for k in global_k_values):
        raise ValueError("global_k_values must contain positive integers")
    for cap in max_per_document_grid:
        if cap is not None and (type(cap) is not int or cap < 1):
            raise ValueError(f"invalid max_per_document value: {cap!r}")

    distill_root = Path(distill_dir)
    labels_path = validate_public_input_path(distill_root / "labels.jsonl")
    documents_path = validate_public_input_path(distill_root / "documents.jsonl")
    vectors_path = validate_public_input_path(distill_root / "vectors.jsonl")
    public_path = validate_public_input_path(public_jsonl)
    summary_path = _resolve_summary_path(out_dir) if write_summary else None

    t_total_start = time.perf_counter()

    # 1. Load document map & LLM-built candidate labels (refuse 'expert')
    document_of = load_document_map(documents_path)
    candidates = list(CandidateLabelStore(labels_path).iter_candidates())
    if not candidates:
        raise ValueError(f"{labels_path}: no candidate labels found")

    expert_count = 0
    for cand in candidates:
        src = cand.get("source")
        if src == "expert":
            expert_count += 1
        if src not in ALLOWED_LABEL_SOURCES:
            raise ValueError(
                f"{labels_path}: forbidden label source {src!r}; "
                f"only {ALLOWED_LABEL_SOURCES} permitted for LLM-built public run"
            )

    adapted_candidates = [
        {
            "node_id": cand["node_id"],
            "label": cand["label"],
            "source": "slow_layer" if cand["source"] == "llm_consensus" else cand["source"],
            **({"model_version": cand["model_version"]} if "model_version" in cand else {}),
            **({"timestamp": cand["timestamp"]} if "timestamp" in cand else {}),
        }
        for cand in candidates
    ]

    split = build_training_set(
        adapted_candidates,
        document_of,
        held_out_fraction=held_out_fraction,
        seed=seed,
    )
    train_rows = split["train"]
    held_out_rows = split["held_out"]

    train_doc_ids = {row[1] for row in train_rows}
    held_out_doc_ids = {row[1] for row in held_out_rows}
    if not train_doc_ids.isdisjoint(held_out_doc_ids):
        raise RuntimeError("split document leakage detected between train and held_out")

    train_ids = {row[0] for row in train_rows}
    held_out_ids = {row[0] for row in held_out_rows}

    # 2. Stream public.jsonl metadata and held-out sentence texts only
    section_meta, doc_genre, held_out_texts = _load_public_metadata_and_heldout_texts(
        public_path, held_out_ids
    )

    # 3. Stream cached vectors for train + held-out nodes
    vectors_by_id, input_dim = _stream_vectors_for_nodes(
        vectors_path, train_ids | held_out_ids
    )

    # 4. Build train-only IndexedPassage list (sentence level, zero raw text)
    train_passages: list[IndexedPassage] = []
    train_buckets: set[tuple[str, str, str]] = set()
    train_ids_by_move: dict[str, set[str]] = {}
    for node_id, doc_id, move_label, _source in train_rows:
        sec_id = _extract_section_id(node_id, doc_id)
        if (doc_id, sec_id) in section_meta:
            genre, section_type = section_meta[(doc_id, sec_id)]
        else:
            genre = doc_genre.get(doc_id, "public")
            section_type = "body"
        passage = IndexedPassage(
            id=node_id,
            document_id=doc_id,
            genre=genre,
            section_type=section_type,
            move=move_label,
            level="sentence",
            text="",
            vector=vectors_by_id[node_id],
        )
        train_passages.append(passage)
        train_buckets.add((genre, section_type, move_label))
        train_ids_by_move.setdefault(move_label, set()).add(node_id)

    # 5. Build held-out candidate pool & deterministic seed-pinned query selection
    held_out_doc_means = _compute_doc_means_by_doc(
        [(doc_id, vectors_by_id[node_id]) for node_id, doc_id, _m, _s in held_out_rows],
        input_dim,
    )
    train_doc_means = _compute_doc_means_by_doc(
        [(p.document_id, p.vector) for p in train_passages],
        input_dim,
    )

    bucket_eligible: list[_HeldOutQuery] = []
    fallback_eligible: list[_HeldOutQuery] = []
    for node_id, doc_id, move_label, _source in held_out_rows:
        sent_text = held_out_texts.get(node_id)
        if not sent_text:
            continue
        sec_id = _extract_section_id(node_id, doc_id)
        if (doc_id, sec_id) in section_meta:
            genre, section_type = section_meta[(doc_id, sec_id)]
        else:
            genre = doc_genre.get(doc_id, "public")
            section_type = "body"
        q_item = _HeldOutQuery(
            node_id=node_id,
            document_id=doc_id,
            genre=genre,
            section_type=section_type,
            move=move_label,
            text=sent_text,
            cached_vector=vectors_by_id[node_id],
        )
        if (genre, section_type, move_label) in train_buckets:
            bucket_eligible.append(q_item)
        else:
            fallback_eligible.append(q_item)

    bucket_eligible.sort(
        key=lambda q: hashlib.sha256(f"{seed}:{q.node_id}".encode("utf-8")).hexdigest()
    )
    fallback_eligible.sort(
        key=lambda q: hashlib.sha256(f"{seed}:{q.node_id}".encode("utf-8")).hexdigest()
    )
    all_eligible = bucket_eligible + fallback_eligible
    selected_queries = (
        all_eligible if use_full_heldout else all_eligible[:n_queries]
    )
    if not selected_queries:
        raise ValueError("no held-out query sentences available")

    # 6. Live-embed the selected held-out query sentences
    query_texts = [q.text for q in selected_queries]
    if embedder is not None:
        live_vectors, embed_meta = embedder(query_texts)
    else:
        live_vectors, embed_meta = embed_queries_bge_m3_cuda(
            query_texts,
            model_id=model_id,
            precision=precision,
        )
    if len(live_vectors) != len(selected_queries):
        raise RuntimeError(
            f"embedder returned {len(live_vectors)} vectors for {len(selected_queries)} queries"
        )
    per_query_embed_ms = [float(x) for x in embed_meta.get("per_query_latency_ms", [])]
    if len(per_query_embed_ms) != len(selected_queries):
        per_query_embed_ms = [0.0 for _ in selected_queries]

    live_vs_cached_cosines = [
        _cosine_vectors(live_vec, q.cached_vector)
        for live_vec, q in zip(live_vectors, selected_queries)
    ]

    # 7. Fit 128-dim document-centered PCA on train_passages ONLY and build both indexes
    t_pca_fit = time.perf_counter()
    projection = fit_pca_projection(
        train_passages,
        n_components=pca_dims,
        center_by_document=True,
    )
    pca_fit_seconds = time.perf_counter() - t_pca_fit

    t_full_build = time.perf_counter()
    full_index = ExemplarIndex.from_passages(train_passages, projection=None)
    full_index_build_seconds = time.perf_counter() - t_full_build

    t_pca_build = time.perf_counter()
    pca_index = ExemplarIndex.from_passages(train_passages, projection=projection)
    pca_index_build_seconds = time.perf_counter() - t_pca_build

    full_global = _GlobalRetriever(train_passages, projection=None)
    pca_global = _GlobalRetriever(train_passages, projection=projection)

    # 8. Explicit EX-02 train self-exclusion sanity check
    train_probe_sample = sorted(
        train_passages,
        key=lambda p: hashlib.sha256(f"ex02:{seed}:{p.id}".encode("utf-8")).hexdigest(),
    )[: min(25, len(train_passages))]
    train_self_leaks = 0
    for tp in train_probe_sample:
        res_full = full_index.retrieve(
            genre=tp.genre,
            section_type=tp.section_type,
            move=tp.move,
            query_vector=tp.vector,
            query_level="sentence",
            current_document_id=tp.document_id,
            limit=bucket_limit,
            max_per_document=None,
        )
        res_pca = pca_index.retrieve(
            genre=tp.genre,
            section_type=tp.section_type,
            move=tp.move,
            query_vector=tp.vector,
            query_level="sentence",
            current_document_id=tp.document_id,
            limit=bucket_limit,
            max_per_document=None,
            query_document_mean=train_doc_means[tp.document_id],
        )
        for ex in (*res_full, *res_pca):
            if ex.passage.document_id == tp.document_id:
                train_self_leaks += 1
    if train_self_leaks != 0:
        raise RuntimeError(
            f"EX-02 train self-exclusion failed: {train_self_leaks} same-document leaks"
        )

    # 9. Evaluate all 6 (dim, max_per_document) configurations
    max_global_k = max(global_k_values)
    arms: list[tuple[str, int, ExemplarIndex, _GlobalRetriever, bool]] = [
        (f"full_{input_dim}", input_dim, full_index, full_global, False),
        (f"pca_{pca_dims}", pca_dims, pca_index, pca_global, True),
    ]

    configurations: dict[str, dict[str, Any]] = {}
    bucket_hit_ids_by_config: dict[str, list[list[str]]] = {}

    for arm_prefix, arm_dim, b_index, g_retriever, is_pca in arms:
        for cap in max_per_document_grid:
            cfg_name = _config_label(arm_prefix, cap)

            # Bucketed EX-01/EX-02/EX-03 metrics
            b_lat_ms: list[float] = []
            b_e2e_ms: list[float] = []
            b_same_doc_leaks = 0
            b_div_violations = 0
            b_unique_ratios: list[float] = []
            b_unique_counts: list[int] = []
            b_max_per_doc_list: list[int] = []
            b_result_counts: list[int] = []
            b_dup_queries = 0
            b_top1_sims: list[float] = []
            b_topk_sims: list[float] = []
            b_hit_ids: list[list[str]] = []

            # Global MT-03 metrics
            g_lat_ms: list[float] = []
            g_same_doc_leaks = 0
            g_div_violations = 0
            g_recall_pairs: list[tuple[list[str], set[str]]] = []
            g_move_pairs: list[tuple[str, list[str]]] = []
            g_unique_ratios_5: list[float] = []
            g_max_per_doc_5: list[int] = []
            g_hit_at_5 = 0
            g_hit_at_10 = 0

            for q_idx, query in enumerate(selected_queries):
                live_vec = live_vectors[q_idx]
                q_doc_mean = held_out_doc_means[query.document_id] if is_pca else None

                t0 = time.perf_counter()
                b_res = b_index.retrieve(
                    genre=query.genre,
                    section_type=query.section_type,
                    move=query.move,
                    query_vector=live_vec,
                    query_level="sentence",
                    current_document_id=query.document_id,
                    limit=bucket_limit,
                    max_per_document=cap,
                    query_document_mean=q_doc_mean,
                )
                b_ms = (time.perf_counter() - t0) * 1000.0
                b_lat_ms.append(b_ms)
                b_e2e_ms.append(per_query_embed_ms[q_idx] + b_ms)

                b_doc_counts: Counter[str] = Counter()
                for ex in b_res:
                    if (
                        ex.passage.document_id == query.document_id
                        or ex.passage.document_id not in train_doc_ids
                    ):
                        b_same_doc_leaks += 1
                    b_doc_counts[ex.passage.document_id] += 1
                if cap is not None and any(c > cap for c in b_doc_counts.values()):
                    b_div_violations += 1

                b_hit_ids.append([ex.passage.id for ex in b_res])
                b_result_counts.append(len(b_res))
                if b_res:
                    unique_n = len(b_doc_counts)
                    max_hits = max(b_doc_counts.values())
                    b_unique_ratios.append(unique_n / len(b_res))
                    b_unique_counts.append(unique_n)
                    b_max_per_doc_list.append(max_hits)
                    if max_hits > 1:
                        b_dup_queries += 1
                    b_top1_sims.append(b_res[0].similarity)
                    b_topk_sims.append(
                        statistics.fmean(ex.similarity for ex in b_res)
                    )

                # Global unbucketed retrieval (MT-03)
                tg0 = time.perf_counter()
                g_res = g_retriever.retrieve(
                    query_vector=live_vec,
                    current_document_id=query.document_id,
                    limit=max_global_k,
                    max_per_document=cap,
                    query_document_mean=q_doc_mean,
                )
                g_lat_ms.append((time.perf_counter() - tg0) * 1000.0)

                g_doc_counts_all: Counter[str] = Counter()
                for _sim, passage in g_res:
                    if (
                        passage.document_id == query.document_id
                        or passage.document_id not in train_doc_ids
                    ):
                        g_same_doc_leaks += 1
                    g_doc_counts_all[passage.document_id] += 1
                if cap is not None and any(c > cap for c in g_doc_counts_all.values()):
                    g_div_violations += 1

                g_top5 = g_res[:5]
                if g_top5:
                    g_doc_counts_5 = Counter(p.document_id for _s, p in g_top5)
                    g_unique_ratios_5.append(len(g_doc_counts_5) / len(g_top5))
                    g_max_per_doc_5.append(max(g_doc_counts_5.values()))

                ranked_ids = [p.id for _s, p in g_res]
                neighbour_moves = [p.move for _s, p in g_res]
                relevant_ids = train_ids_by_move.get(query.move, set())
                g_recall_pairs.append((ranked_ids, relevant_ids))
                g_move_pairs.append((query.move, neighbour_moves))

                if any(m == query.move for m in neighbour_moves[:5]):
                    g_hit_at_5 += 1
                if any(m == query.move for m in neighbour_moves[:10]):
                    g_hit_at_10 += 1

            if b_same_doc_leaks != 0 or g_same_doc_leaks != 0:
                raise RuntimeError(
                    f"EX-02 leak in {cfg_name}: bucketed={b_same_doc_leaks}, global={g_same_doc_leaks}"
                )
            if b_div_violations != 0 or g_div_violations != 0:
                raise RuntimeError(
                    f"EX-03 cap violation in {cfg_name}: bucketed={b_div_violations}, global={g_div_violations}"
                )

            smr_5 = mean_same_move_rate(g_move_pairs, 5)
            smr_10 = mean_same_move_rate(g_move_pairs, 10)
            rec_5 = mean_recall_at_k(g_recall_pairs, 5)
            rec_10 = mean_recall_at_k(g_recall_pairs, 10)

            non_empty_b = len(b_unique_ratios)
            bucket_hit_ids_by_config[cfg_name] = b_hit_ids
            configurations[cfg_name] = {
                "arm": arm_prefix,
                "dimension": arm_dim,
                "is_pca": is_pca,
                "max_per_document": cap,
                "bucketed": {
                    "limit": bucket_limit,
                    "queries_evaluated": len(selected_queries),
                    "non_empty_queries": non_empty_b,
                    "mean_results_returned": round(statistics.fmean(b_result_counts), 4)
                    if b_result_counts
                    else 0.0,
                    "same_document_leaks": b_same_doc_leaks,
                    "diversity_violations": b_div_violations,
                    "unique_doc_ratio": round(statistics.fmean(b_unique_ratios), 4)
                    if b_unique_ratios
                    else 0.0,
                    "mean_unique_docs": round(statistics.fmean(b_unique_counts), 4)
                    if b_unique_counts
                    else 0.0,
                    "max_hits_per_doc_mean": round(statistics.fmean(b_max_per_doc_list), 4)
                    if b_max_per_doc_list
                    else 0.0,
                    "max_hits_per_doc_max": max(b_max_per_doc_list)
                    if b_max_per_doc_list
                    else 0,
                    "queries_with_duplicate_doc": b_dup_queries,
                    "duplicate_doc_rate": round(b_dup_queries / non_empty_b, 4)
                    if non_empty_b
                    else 0.0,
                    "mean_top1_similarity": round(statistics.fmean(b_top1_sims), 4)
                    if b_top1_sims
                    else 0.0,
                    "mean_topk_similarity": round(statistics.fmean(b_topk_sims), 4)
                    if b_topk_sims
                    else 0.0,
                    "retrieval_latency_ms": _summarize_latency(b_lat_ms),
                    "end_to_end_latency_ms": _summarize_latency(b_e2e_ms),
                },
                "global_mt03": {
                    "queries_evaluated": len(selected_queries),
                    "same_document_leaks": g_same_doc_leaks,
                    "diversity_violations": g_div_violations,
                    "same_move_rate_at_5": round(float(smr_5["rate"]), 4),
                    "same_move_rate_at_10": round(float(smr_10["rate"]), 4),
                    "recall_at_5": round(float(rec_5["recall_at_k"]), 6),
                    "recall_at_5_n": int(rec_5["n"]),
                    "recall_at_5_skipped": int(rec_5["skipped"]),
                    "recall_at_10": round(float(rec_10["recall_at_k"]), 6),
                    "recall_at_10_n": int(rec_10["n"]),
                    "recall_at_10_skipped": int(rec_10["skipped"]),
                    "hit_at_5_rate": round(g_hit_at_5 / len(selected_queries), 4),
                    "hit_at_10_rate": round(g_hit_at_10 / len(selected_queries), 4),
                    "unique_doc_ratio_at_5": round(statistics.fmean(g_unique_ratios_5), 4)
                    if g_unique_ratios_5
                    else 0.0,
                    "max_hits_per_doc_mean_at_5": round(
                        statistics.fmean(g_max_per_doc_5), 4
                    )
                    if g_max_per_doc_5
                    else 0.0,
                    "max_hits_per_doc_max_at_5": max(g_max_per_doc_5)
                    if g_max_per_doc_5
                    else 0,
                    "retrieval_latency_ms": _summarize_latency(g_lat_ms),
                },
            }

    # 10. Compute PCA vs Full bucketed overlap@k per cap
    pca_vs_full_overlap: dict[str, dict[str, float | int]] = {}
    for cap in max_per_document_grid:
        full_key = _config_label(f"full_{input_dim}", cap)
        pca_key = _config_label(f"pca_{pca_dims}", cap)
        overlaps: list[float] = []
        top1_agree = 0
        for f_ids, p_ids in zip(
            bucket_hit_ids_by_config[full_key], bucket_hit_ids_by_config[pca_key]
        ):
            if not f_ids:
                continue
            overlaps.append(len(set(f_ids) & set(p_ids)) / len(f_ids))
            if p_ids and p_ids[0] == f_ids[0]:
                top1_agree += 1
        cap_label = "uncapped" if cap is None else f"cap{cap}"
        pca_vs_full_overlap[cap_label] = {
            "non_empty_queries": len(overlaps),
            "mean_overlap_at_k": round(statistics.fmean(overlaps), 4) if overlaps else 0.0,
            "top1_agreement_rate": round(top1_agree / len(overlaps), 4) if overlaps else 0.0,
        }

    total_wall_seconds = time.perf_counter() - t_total_start
    embed_meta_clean = {
        k: v for k, v in embed_meta.items() if k != "per_query_latency_ms"
    }
    embed_meta_clean["query_latency_ms"] = _summarize_latency(per_query_embed_ms)
    embed_meta_clean["live_vs_cached_cosine_min"] = round(min(live_vs_cached_cosines), 6)
    embed_meta_clean["live_vs_cached_cosine_median"] = round(
        _percentile(sorted(live_vs_cached_cosines), 50.0), 6
    )

    summary: dict[str, Any] = {
        "schema": "ex03-live-retrieval-bench/1",
        "basis": BENCH_BASIS,
        "reference_provenance": "llm_built",
        "expert_count": expert_count,
        "monetary_cost_usd": 0.0,
        "level": "sentence",
        "signal_flags_changed": False,
        "unwired_by_design": True,
        "zero_doc_leakage": True,
        "scale_bound_100k_tested": False,
        "computed_at": _utc_now_iso(),
        "total_wall_seconds": round(total_wall_seconds, 4),
        "inputs": {
            "labels_jsonl": {
                "path": str(labels_path),
                "bytes": labels_path.stat().st_size,
                "sha256": _sha256_file(labels_path),
            },
            "documents_jsonl": {
                "path": str(documents_path),
                "bytes": documents_path.stat().st_size,
                "sha256": _sha256_file(documents_path),
            },
            "vectors_jsonl": {
                "path": str(vectors_path),
                "bytes": vectors_path.stat().st_size,
                "sha256": _sha256_file(vectors_path),
            },
            "public_jsonl": {
                "path": str(public_path),
                "bytes": public_path.stat().st_size,
                "sha256": _sha256_file(public_path),
            },
        },
        "dataset": {
            "pt01_seed": seed,
            "pt01_held_out_fraction": held_out_fraction,
            "train_documents": len(train_doc_ids),
            "train_passages": len(train_passages),
            "held_out_documents": len(held_out_doc_ids),
            "held_out_passages": len(held_out_rows),
            "bucket_eligible_held_out": len(bucket_eligible),
            "full_heldout": use_full_heldout,
            "queries_requested": len(all_eligible) if use_full_heldout else n_queries,
            "queries_evaluated": len(selected_queries),
            "train_buckets": len(full_index.buckets()),
        },
        "embedding": embed_meta_clean,
        "index_build": {
            "input_dim": input_dim,
            "pca_dims": pca_dims,
            "center_by_document": True,
            "pca_fit_seconds": round(pca_fit_seconds, 4),
            "full_index_build_seconds": round(full_index_build_seconds, 4),
            "pca_index_build_seconds": round(pca_index_build_seconds, 4),
        },
        "ex02_train_self_exclusion": {
            "queries_checked": len(train_probe_sample),
            "same_document_leaks": train_self_leaks,
        },
        "configurations": configurations,
        "pca_vs_full_overlap": pca_vs_full_overlap,
    }

    if write_summary and summary_path is not None:
        _write_json_atomic(summary_path, summary)
    return summary


def _iter_synthetic_passages(
    *,
    n_passages: int,
    dim: int,
    n_docs: int,
    n_moves: int,
    seed: int,
    batch_size: int,
) -> Iterator[IndexedPassage]:
    """Stream deterministic unit-norm synthetic sentence passages in bounded batches."""
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        rng_np = np.random.default_rng(seed)
        produced = 0
        while produced < n_passages:
            take = min(batch_size, n_passages - produced)
            mat = rng_np.standard_normal((take, dim), dtype=np.float64)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            mat /= norms
            rows = mat.tolist()
            del mat, norms
            for offset, row in enumerate(rows):
                idx = produced + offset
                yield IndexedPassage(
                    id=f"synth_p_{idx:07d}",
                    document_id=f"synth_doc_{idx % n_docs:03d}",
                    genre="synthetic",
                    section_type="body",
                    move=f"move_{idx % n_moves}",
                    level="sentence",
                    text="",
                    vector=tuple(row),
                )
            produced += take
        return

    rng_py = random.Random(seed)
    for idx in range(n_passages):
        raw = [rng_py.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(math.fsum(x * x for x in raw)) or 1.0
        yield IndexedPassage(
            id=f"synth_p_{idx:07d}",
            document_id=f"synth_doc_{idx % n_docs:03d}",
            genre="synthetic",
            section_type="body",
            move=f"move_{idx % n_moves}",
            level="sentence",
            text="",
            vector=tuple(x / norm for x in raw),
        )


def _make_synthetic_queries(
    *,
    n_queries: int,
    dim: int,
    seed: int,
) -> list[tuple[float, ...]]:
    """Generate deterministic unit-norm synthetic query vectors."""
    try:
        import numpy as np
    except ImportError:
        np = None

    if np is not None:
        rng_np = np.random.default_rng(seed)
        mat = rng_np.standard_normal((n_queries, dim), dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        mat /= norms
        return [tuple(row) for row in mat.tolist()]

    rng_py = random.Random(seed)
    out: list[tuple[float, ...]] = []
    for _ in range(n_queries):
        raw = [rng_py.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(math.fsum(x * x for x in raw)) or 1.0
        out.append(tuple(x / norm for x in raw))
    return out


def run_synthetic_scale_bench(
    *,
    passage_counts: Sequence[int] = DEFAULT_SCALE_PASSAGE_COUNTS,
    full_dim: int = 1024,
    pca_dim: int = DEFAULT_PCA_DIMS,
    n_docs: int = 100,
    n_moves: int = 9,
    n_queries: int = 50,
    limit: int = 5,
    max_per_document: int | None = 1,
    batch_size: int = 2048,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark streaming ExemplarIndex build, RAM/RSS, and retrieval latency at scale.

    Measures ``pca_<pca_dim>`` and ``full_<full_dim>`` across ``passage_counts``
    (default 10k, 50k, 100k) with ``tracemalloc`` + ``/proc/self/status``
    ``VmHWM``/``VmRSS``, verifying ``I2`` ``CrossLevelError``, ``EX-02``
    same-document exclusion, and ``EX-03`` diversity caps at every scale cell.
    """
    counts = tuple(int(c) for c in passage_counts)
    if not counts or any(c < 1 for c in counts):
        raise ValueError("passage_counts must contain positive integers")
    if type(full_dim) is not int or full_dim < 1:
        raise ValueError("full_dim must be a positive integer")
    if type(pca_dim) is not int or pca_dim < 1:
        raise ValueError("pca_dim must be a positive integer")
    if type(n_docs) is not int or n_docs < 2:
        raise ValueError("n_docs must be >= 2")
    if type(n_moves) is not int or n_moves < 1:
        raise ValueError("n_moves must be a positive integer")
    if type(n_queries) is not int or n_queries < 1:
        raise ValueError("n_queries must be a positive integer")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    if max_per_document is not None and (
        type(max_per_document) is not int or max_per_document < 1
    ):
        raise ValueError("max_per_document must be a positive integer or None")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")

    started_tm = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tm = True

    arms: tuple[tuple[str, int, bool], ...] = (
        (f"pca_{pca_dim}", pca_dim, True),
        (f"full_{full_dim}", full_dim, False),
    )

    cells: dict[str, dict[str, Any]] = {}
    try:
        for arm_name, dim, is_pca in arms:
            query_vecs = _make_synthetic_queries(
                n_queries=n_queries,
                dim=dim,
                seed=seed + dim + 10007,
            )
            for n_passages in sorted(counts):
                cell_key = f"{arm_name}_{n_passages}"
                gc.collect()
                proc_before = _read_proc_status_mb()
                tracemalloc.reset_peak()

                t_build_start = time.perf_counter()
                index = ExemplarIndex(projection=None)
                for passage in _iter_synthetic_passages(
                    n_passages=n_passages,
                    dim=dim,
                    n_docs=n_docs,
                    n_moves=n_moves,
                    seed=seed + dim,
                    batch_size=batch_size,
                ):
                    index.add(passage)
                build_seconds = time.perf_counter() - t_build_start

                if len(index) != n_passages or index.dimension != dim:
                    raise RuntimeError(
                        f"unexpected index state in {cell_key}: "
                        f"len={len(index)}, dim={index.dimension}"
                    )

                # Verify I2 CrossLevelError on populated index
                i2_rejected = False
                try:
                    index.retrieve(
                        genre="synthetic",
                        section_type="body",
                        move="move_0",
                        query_vector=query_vecs[0],
                        query_level="paragraph",
                        current_document_id="synth_doc_000",
                        limit=limit,
                        max_per_document=max_per_document,
                    )
                except CrossLevelError:
                    i2_rejected = True
                if not i2_rejected:
                    raise RuntimeError(
                        f"I2 violation: CrossLevelError not raised in {cell_key}"
                    )

                # Warm up each bucket matrix once and record cold first-query latency
                cold_first_ms = 0.0
                for m_idx in range(n_moves):
                    tw0 = time.perf_counter()
                    _ = index.retrieve(
                        genre="synthetic",
                        section_type="body",
                        move=f"move_{m_idx}",
                        query_vector=query_vecs[m_idx % len(query_vecs)],
                        query_level="sentence",
                        current_document_id=f"synth_doc_{m_idx % n_docs:03d}",
                        limit=limit,
                        max_per_document=max_per_document,
                    )
                    w_ms = (time.perf_counter() - tw0) * 1000.0
                    if m_idx == 0:
                        cold_first_ms = w_ms

                # Measure steady-state single-query retrieval latency + invariants
                lat_ms: list[float] = []
                top1_sims: list[float] = []
                same_doc_leaks = 0
                div_violations = 0
                for q_idx, q_vec in enumerate(query_vecs):
                    move_name = f"move_{q_idx % n_moves}"
                    cur_doc = f"synth_doc_{q_idx % n_docs:03d}"
                    tq0 = time.perf_counter()
                    res = index.retrieve(
                        genre="synthetic",
                        section_type="body",
                        move=move_name,
                        query_vector=q_vec,
                        query_level="sentence",
                        current_document_id=cur_doc,
                        limit=limit,
                        max_per_document=max_per_document,
                    )
                    lat_ms.append((time.perf_counter() - tq0) * 1000.0)

                    doc_counts: Counter[str] = Counter()
                    for ex in res:
                        if ex.passage.document_id == cur_doc:
                            same_doc_leaks += 1
                        doc_counts[ex.passage.document_id] += 1
                    if max_per_document is not None and any(
                        c > max_per_document for c in doc_counts.values()
                    ):
                        div_violations += 1
                    if res:
                        top1_sims.append(res[0].similarity)

                if same_doc_leaks != 0:
                    raise RuntimeError(
                        f"EX-02 leak in {cell_key}: {same_doc_leaks}"
                    )
                if div_violations != 0:
                    raise RuntimeError(
                        f"EX-03 cap violation in {cell_key}: {div_violations}"
                    )

                tm_current_bytes, tm_peak_bytes = tracemalloc.get_traced_memory()
                proc_after = _read_proc_status_mb()

                cells[cell_key] = {
                    "arm": arm_name,
                    "dimension": dim,
                    "is_pca": is_pca,
                    "n_passages": n_passages,
                    "n_docs": n_docs,
                    "n_moves": n_moves,
                    "n_buckets": len(index.buckets()),
                    "n_queries": n_queries,
                    "limit": limit,
                    "max_per_document": max_per_document,
                    "batch_size": batch_size,
                    "build_seconds": round(build_seconds, 4),
                    "passages_per_second": round(
                        n_passages / build_seconds, 2
                    )
                    if build_seconds > 0.0
                    else 0.0,
                    "cold_first_query_ms": round(cold_first_ms, 4),
                    "retrieval_latency_ms": _summarize_latency(lat_ms),
                    "mean_top1_similarity": round(statistics.fmean(top1_sims), 6)
                    if top1_sims
                    else 0.0,
                    "same_document_leaks": same_doc_leaks,
                    "diversity_violations": div_violations,
                    "i2_cross_level_rejected": i2_rejected,
                    "memory": {
                        "tracemalloc_current_mb": round(
                            tm_current_bytes / (1024.0 ** 2), 3
                        ),
                        "tracemalloc_peak_mb": round(
                            tm_peak_bytes / (1024.0 ** 2), 3
                        ),
                        "vmrss_before_mb": proc_before["vmrss_mb"],
                        "vmrss_after_mb": proc_after["vmrss_mb"],
                        "vmrss_delta_mb": round(
                            proc_after["vmrss_mb"] - proc_before["vmrss_mb"], 3
                        ),
                        "vmhwm_mb": proc_after["vmhwm_mb"],
                    },
                }

                del index
                gc.collect()
    finally:
        if started_tm:
            tracemalloc.stop()

    return {
        "seed": seed,
        "passage_counts": list(sorted(counts)),
        "full_dim": full_dim,
        "pca_dim": pca_dim,
        "n_docs": n_docs,
        "n_moves": n_moves,
        "n_queries": n_queries,
        "limit": limit,
        "max_per_document": max_per_document,
        "batch_size": batch_size,
        "scale_bound_100k_tested": 100_000 in counts,
        "cells": cells,
    }


def run_scale_bench(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    out_path: Path | str = DEFAULT_SCALE_OUT_PATH,
    pca_dims: int = DEFAULT_PCA_DIMS,
    bucket_limit: int = 5,
    global_k_values: tuple[int, ...] = (5, 10),
    max_per_document_grid: Sequence[int | None] = DEFAULT_MAX_PER_DOCUMENT_GRID,
    held_out_fraction: float = 0.2,
    seed: int = 0,
    embedder: QueryEmbedder | None = None,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    passage_counts: Sequence[int] = DEFAULT_SCALE_PASSAGE_COUNTS,
    scale_full_dim: int = 1024,
    scale_pca_dim: int = DEFAULT_PCA_DIMS,
    scale_n_docs: int = 100,
    scale_n_moves: int = 9,
    scale_n_queries: int = 50,
    scale_max_per_document: int | None = 1,
    scale_batch_size: int = 2048,
) -> dict[str, Any]:
    """Run full held-out PT-01 live retrieval + streaming 100k synthetic scale bench."""
    summary_path = _resolve_summary_path(out_path)
    t_total_start = time.perf_counter()

    full_heldout = run_bench(
        distill_dir=distill_dir,
        public_jsonl=public_jsonl,
        out_dir=summary_path.parent,
        n_queries=None,
        full_heldout=True,
        pca_dims=pca_dims,
        bucket_limit=bucket_limit,
        global_k_values=global_k_values,
        max_per_document_grid=max_per_document_grid,
        held_out_fraction=held_out_fraction,
        seed=seed,
        embedder=embedder,
        model_id=model_id,
        precision=precision,
        write_summary=False,
    )

    synthetic_scale = run_synthetic_scale_bench(
        passage_counts=passage_counts,
        full_dim=scale_full_dim,
        pca_dim=scale_pca_dim,
        n_docs=scale_n_docs,
        n_moves=scale_n_moves,
        n_queries=scale_n_queries,
        limit=bucket_limit,
        max_per_document=scale_max_per_document,
        batch_size=scale_batch_size,
        seed=seed,
    )

    total_wall_seconds = time.perf_counter() - t_total_start
    combined: dict[str, Any] = {
        "schema": "ex03-live-retrieval-scale-bench/1",
        "basis": (
            "LLM-built / public-OOD & synthetic scale provisional "
            "(expert_count = 0, $0.00 USD, not a gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": int(full_heldout["expert_count"]),
        "monetary_cost_usd": 0.0,
        "level": "sentence",
        "signal_flags_changed": False,
        "unwired_by_design": True,
        "zero_doc_leakage": bool(full_heldout["zero_doc_leakage"]),
        "scale_bound_100k_tested": bool(synthetic_scale["scale_bound_100k_tested"]),
        "computed_at": _utc_now_iso(),
        "total_wall_seconds": round(total_wall_seconds, 4),
        "full_heldout": full_heldout,
        "synthetic_scale": synthetic_scale,
    }
    _write_json_atomic(summary_path, combined)
    return combined


def _parse_passage_counts(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("passage-counts must be a non-empty comma-separated list")
    return tuple(int(p) for p in parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_retrieval_bench",
        description=(
            "Live RTX 3090 EX-03 diversity & MT-03 recall@k / same_move_rate "
            "exemplar retrieval benchmark on public open-license OOD-01 docs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run the 6-configuration live retrieval benchmark.")
    run_p.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    run_p.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    run_p.add_argument("--out", "--out-dir", dest="out_dir", default=str(DEFAULT_OUT_DIR))
    run_p.add_argument("--n-queries", type=int, default=100)
    run_p.add_argument(
        "--full-heldout",
        action="store_true",
        help="Evaluate all held-out PT-01 sentences instead of --n-queries.",
    )
    run_p.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    run_p.add_argument("--bucket-limit", type=int, default=5)
    run_p.add_argument("--held-out-fraction", type=float, default=0.2)
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument("--model-id", default=DEFAULT_BGE_M3_MODEL_ID)
    run_p.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))

    scale_p = sub.add_parser(
        "scale-bench",
        help="Run full held-out PT-01 live retrieval + 100k-passage streaming scale benchmark.",
    )
    scale_p.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    scale_p.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    scale_p.add_argument(
        "--out",
        "--out-dir",
        dest="out_path",
        default=str(DEFAULT_SCALE_OUT_PATH),
    )
    scale_p.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    scale_p.add_argument("--bucket-limit", type=int, default=5)
    scale_p.add_argument("--held-out-fraction", type=float, default=0.2)
    scale_p.add_argument("--seed", type=int, default=0)
    scale_p.add_argument("--model-id", default=DEFAULT_BGE_M3_MODEL_ID)
    scale_p.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    scale_p.add_argument("--passage-counts", default="10000,50000,100000")
    scale_p.add_argument("--scale-n-docs", type=int, default=100)
    scale_p.add_argument("--scale-n-moves", type=int, default=9)
    scale_p.add_argument("--scale-n-queries", type=int, default=50)
    scale_p.add_argument("--scale-max-per-doc", type=int, default=1)
    scale_p.add_argument("--scale-batch-size", type=int, default=2048)

    args = parser.parse_args(argv)
    if args.command == "run":
        summary = run_bench(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out_dir,
            n_queries=args.n_queries,
            full_heldout=args.full_heldout,
            pca_dims=args.pca_dims,
            bucket_limit=args.bucket_limit,
            held_out_fraction=args.held_out_fraction,
            seed=args.seed,
            model_id=args.model_id,
            precision=args.precision,
        )
        out_path = _resolve_summary_path(args.out_dir)
        json.dump(
            {
                "summary_path": str(out_path),
                "summary_sha256": _sha256_file(out_path),
                "train_documents": summary["dataset"]["train_documents"],
                "queries_evaluated": summary["dataset"]["queries_evaluated"],
                "peak_vram_mb": summary["embedding"].get("peak_vram_mb"),
                "query_embed_latency_ms": summary["embedding"].get("query_latency_ms"),
                "configurations": {
                    name: {
                        "unique_doc_ratio": cfg["bucketed"]["unique_doc_ratio"],
                        "max_hits_per_doc_max": cfg["bucketed"]["max_hits_per_doc_max"],
                        "same_move_rate_at_5": cfg["global_mt03"]["same_move_rate_at_5"],
                        "recall_at_5": cfg["global_mt03"]["recall_at_5"],
                        "recall_at_10": cfg["global_mt03"]["recall_at_10"],
                    }
                    for name, cfg in summary["configurations"].items()
                },
            },
            sys.stdout,
            sort_keys=True,
            indent=2,
        )
        sys.stdout.write("\n")
        return 0

    if args.command == "scale-bench":
        counts = _parse_passage_counts(args.passage_counts)
        combined = run_scale_bench(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_path=args.out_path,
            pca_dims=args.pca_dims,
            bucket_limit=args.bucket_limit,
            held_out_fraction=args.held_out_fraction,
            seed=args.seed,
            model_id=args.model_id,
            precision=args.precision,
            passage_counts=counts,
            scale_pca_dim=args.pca_dims,
            scale_n_docs=args.scale_n_docs,
            scale_n_moves=args.scale_n_moves,
            scale_n_queries=args.scale_n_queries,
            scale_max_per_document=args.scale_max_per_doc,
            scale_batch_size=args.scale_batch_size,
        )
        out_path = _resolve_summary_path(args.out_path)
        fh = combined["full_heldout"]
        sc = combined["synthetic_scale"]
        json.dump(
            {
                "summary_path": str(out_path),
                "summary_sha256": _sha256_file(out_path),
                "total_wall_seconds": combined["total_wall_seconds"],
                "full_heldout_queries": fh["dataset"]["queries_evaluated"],
                "peak_vram_mb": fh["embedding"].get("peak_vram_mb"),
                "scale_bound_100k_tested": sc["scale_bound_100k_tested"],
                "scale_cells": {
                    k: {
                        "build_seconds": v["build_seconds"],
                        "tracemalloc_peak_mb": v["memory"]["tracemalloc_peak_mb"],
                        "vmhwm_mb": v["memory"]["vmhwm_mb"],
                        "retr_median_ms": v["retrieval_latency_ms"]["median_ms"],
                        "retr_p95_ms": v["retrieval_latency_ms"]["p95_ms"],
                    }
                    for k, v in sc["cells"].items()
                },
            },
            sys.stdout,
            sort_keys=True,
            indent=2,
        )
        sys.stdout.write("\n")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
