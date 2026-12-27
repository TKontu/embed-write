"""EX-01 / EX-02 live 128-dim document-centered PCA exemplar index builder & benchmark.

Builds and benchmarks the real-embedding ``ExemplarIndex`` (``analysis/exemplar_index.py``)
using G-03's adopted ``128``-dim document-centered PCA (``D-193``, ``DEFAULT_PCA_DIMS = 128``)
over public open-license ``output/distill-r313/`` artifacts (``BAAI/bge-m3`` ``1024``-dim
sentence embeddings + ``mv135p-r313/bundle`` LLM-built provisional move labels).

Invariants upheld:
- D-170 / attribution: strictly ``reference_provenance = "llm_built"``, ``expert_count = 0``;
  ``"expert"`` label sources are refused.
- I2: sentence-level embeddings only (``level = "sentence"``).
- I6: no signal flag or gate is changed or enabled; unwired in ``generation/propose.py``
  by design.
- I8: zero aggregate quality/coherence/score keys in any output payload.
- I9: strictly offline, Gate Python compatible (stdlib + NumPy only, zero ``torch`` import).

Connections / scale:
- CLI entrypoint ``python3 -m analysis.live_exemplar_index``; unwired in
  ``generation/propose.py`` by design until G-04/editor wiring.
- Streams JSONL inputs and never persists raw sentence text; holds indexed passages and
  vectors in memory during build/benchmark (100k-passage memory bound remains untested).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from analysis.exemplar_index import (
    CrossLevelError,
    DEFAULT_PCA_DIMS,
    ExemplarIndex,
    IndexedPassage,
    fit_pca_projection,
)
from analysis.label_store import CandidateLabelStore
from analysis.signal_gates import default_flags
from analysis.training_set import build_training_set, load_document_map

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ex01-r313")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_MODERNBERT_OUT_DIR = Path("/work/embed-write/output/ex01-exemplar-index-r313/modernbert")
DEFAULT_ONNX_FILENAME = "r313-mlp-candidate.onnx"
DEFAULT_CAUTIOUS_TAU = 0.7302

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
FORBIDDEN_I8_KEY_TOKENS: tuple[str, ...] = (
    "quality",
    "score",
    "coherence",
    "correct",
)
FORBIDDEN_PROSE_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "raw_text",
        "sentence_text",
        "paragraph_text",
        "excerpt",
        "prose",
        "heading",
        "paragraphs",
    }
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_LEADING_NUM_RE = re.compile(
    r"^\s*(?:(?:section|chapter|part)\s+)?(?:[0-9]+(?:\.[0-9]+)*|[ivxlcdm]+)(?:[\s.:)\-]+|$)",
    re.IGNORECASE,
)

_SECTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abstract", ("abstract", "summary")),
    ("introduction", ("introduction", "intro", "overview", "motivation")),
    (
        "background",
        ("related work", "background", "literature", "prior work", "preliminar"),
    ),
    (
        "methods",
        (
            "method",
            "approach",
            "model",
            "algorithm",
            "formulation",
            "setup",
            "design",
            "framework",
            "architecture",
            "theory",
            "analysis",
            "proof",
            "identifiability",
        ),
    ),
    (
        "results",
        (
            "result",
            "experiment",
            "evaluation",
            "empirical",
            "finding",
            "benchmark",
            "ablation",
        ),
    ),
    ("discussion", ("discussion", "implication", "limitation", "future work")),
    ("conclusion", ("conclusion", "concluding", "closing")),
    ("appendix", ("appendix", "supplement")),
)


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


def normalize_section_type(heading: str | None) -> str:
    """Deterministically normalize a raw section heading into a canonical section type."""
    if not isinstance(heading, str):
        return "body"
    cleaned = " ".join(heading.strip().lower().split())
    if not cleaned:
        return "body"
    stripped = _LEADING_NUM_RE.sub("", cleaned).strip()
    candidate = stripped or cleaned
    for canonical, keywords in _SECTION_RULES:
        for kw in keywords:
            if kw in candidate:
                return canonical
    return "body"


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            for tok in FORBIDDEN_I8_KEY_TOKENS:
                if tok in low:
                    raise ValueError(
                        f"I8 violation: forbidden token {tok!r} in output key {prefix}{key_str!r}"
                    )
            _assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _assert_no_prose_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            if key_str.lower() in FORBIDDEN_PROSE_KEYS:
                raise ValueError(
                    f"prose leak violation: forbidden key {prefix}{key_str!r}"
                )
            _assert_no_prose_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_prose_keys(item, prefix=f"{prefix}[{idx}].")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_no_i8_keys(payload)
    _assert_no_prose_keys(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".live_ex01_", suffix=".tmp"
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


def _load_public_section_metadata(
    public_jsonl: Path,
) -> tuple[dict[tuple[str, str], tuple[str, str]], dict[str, str]]:
    """Stream public.jsonl metadata only (zero raw text retained).

    Returns:
      - section_meta: ``(doc_id, section_id) -> (genre, section_type)``
      - doc_genre: ``doc_id -> genre``
    """
    resolved = validate_public_input_path(public_jsonl)
    section_meta: dict[tuple[str, str], tuple[str, str]] = {}
    doc_genre: dict[str, str] = {}
    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{resolved}: line {lineno}: invalid JSON: {exc}"
                ) from None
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

    if not section_meta:
        raise ValueError(f"{resolved}: no public section records found")
    return section_meta, doc_genre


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
            vec_tuple = tuple(float(x) for x in raw_vec)
            vectors[node_id] = vec_tuple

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


def _compute_doc_means(
    passages: Sequence[IndexedPassage], dim: int
) -> dict[str, tuple[float, ...]]:
    import numpy as np

    by_doc: dict[str, list[tuple[float, ...]]] = {}
    for p in passages:
        by_doc.setdefault(p.document_id, []).append(p.vector)
    doc_means: dict[str, tuple[float, ...]] = {}
    for doc_id, vecs in by_doc.items():
        arr = np.asarray(vecs, dtype=np.float64)
        mean_arr = arr.mean(axis=0)
        if mean_arr.shape != (dim,):
            raise ValueError(f"unexpected mean shape {mean_arr.shape} for {doc_id}")
        doc_means[doc_id] = tuple(float(v) for v in mean_arr)
    return doc_means


def build_and_benchmark_exemplar_index(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    n_components: int = DEFAULT_PCA_DIMS,
    n_queries: int = 200,
    limit: int = 5,
    max_per_document: int = 2,
    held_out_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Build 128-dim PCA and 1024-dim full ExemplarIndex instances and benchmark EX-02.

    Streams ``distill_dir/{labels.jsonl, documents.jsonl, vectors.jsonl}`` and
    ``public_jsonl`` with strict public-only guards, fits document-centered PCA via
    ``analysis.exemplar_index.fit_pca_projection``, verifies 0 same-document leaks and
    0 ``max_per_document`` diversity violations on held-out PT-01 queries, measures
    latency and ``overlap@k`` between PCA and full retrieval, and writes atomic
    counts-only ``ex01_summary.json`` into ``out_dir``.
    """
    if type(n_components) is not int or n_components < 1:
        raise ValueError("n_components must be a positive integer")
    if type(n_queries) is not int or n_queries < 1:
        raise ValueError("n_queries must be a positive integer")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    if type(max_per_document) is not int or max_per_document < 1:
        raise ValueError("max_per_document must be a positive integer")

    distill_root = Path(distill_dir)
    labels_path = validate_public_input_path(distill_root / "labels.jsonl")
    documents_path = validate_public_input_path(distill_root / "documents.jsonl")
    vectors_path = validate_public_input_path(distill_root / "vectors.jsonl")
    public_path = validate_public_input_path(public_jsonl)
    safe_out_dir = validate_safe_out_dir(out_dir)

    t_total_start = time.perf_counter()

    # 1. Stream public section metadata (no raw sentence text stored)
    section_meta, doc_genre = _load_public_section_metadata(public_path)

    # 2. Load document map and resolve labels via PT-01 whole-document split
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
    all_rows = split["train"] + split["held_out"]
    held_out_ids = {row[0] for row in split["held_out"]}

    # 3. Stream vectors for resolved nodes
    needed_ids = {row[0] for row in all_rows}
    vectors_by_id, input_dim = _stream_vectors_for_nodes(vectors_path, needed_ids)

    # 4. Construct sentence-level IndexedPassage objects (empty text, zero raw text)
    passages: list[IndexedPassage] = []
    genre_counts: Counter[str] = Counter()
    section_type_counts: Counter[str] = Counter()
    move_counts: Counter[str] = Counter()
    bucket_docs: dict[tuple[str, str, str], set[str]] = {}

    for node_id, doc_id, move_label, _source in all_rows:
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
        passages.append(passage)
        genre_counts[genre] += 1
        section_type_counts[section_type] += 1
        move_counts[move_label] += 1
        bucket_docs.setdefault((genre, section_type, move_label), set()).add(doc_id)

    # 5. Fit 128-dim document-centered PCA (D-193)
    t_pca_start = time.perf_counter()
    projection = fit_pca_projection(
        passages,
        n_components=n_components,
        center_by_document=True,
    )
    pca_fit_seconds = time.perf_counter() - t_pca_start

    # 6. Build 128-dim PCA ExemplarIndex and 1024-dim full comparison ExemplarIndex
    doc_means = _compute_doc_means(passages, input_dim)

    t_pca_build = time.perf_counter()
    pca_index = ExemplarIndex.from_passages(passages, projection=projection)
    pca_index_build_seconds = time.perf_counter() - t_pca_build

    t_full_build = time.perf_counter()
    full_index = ExemplarIndex.from_passages(passages, projection=None)
    full_index_build_seconds = time.perf_counter() - t_full_build

    # 7. Select deterministic held-out queries from PT-01 held-out documents
    held_out_passages = [p for p in passages if p.id in held_out_ids]
    eligible_queries = [
        p
        for p in held_out_passages
        if len(bucket_docs[(p.genre, p.section_type, p.move)]) >= 2
    ]
    eligible_queries.sort(
        key=lambda p: hashlib.sha256(f"{seed}:{p.id}".encode("utf-8")).hexdigest()
    )
    selected_queries = eligible_queries[:n_queries]
    if not selected_queries:
        raise ValueError(
            "no eligible held-out queries with at least one cross-document bucket neighbour"
        )

    # 8. Benchmark EX-02 retrieval on PCA vs full index
    pca_latencies_ms: list[float] = []
    full_latencies_ms: list[float] = []
    overlaps: list[float] = []
    top1_agreements = 0
    non_empty_queries = 0
    same_document_leaks = 0
    diversity_violations = 0

    for query in selected_queries:
        q_doc_mean = doc_means[query.document_id]

        t0 = time.perf_counter()
        pca_res = pca_index.retrieve(
            genre=query.genre,
            section_type=query.section_type,
            move=query.move,
            query_vector=query.vector,
            query_level="sentence",
            current_document_id=query.document_id,
            limit=limit,
            max_per_document=max_per_document,
            query_document_mean=q_doc_mean,
        )
        pca_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        full_res = full_index.retrieve(
            genre=query.genre,
            section_type=query.section_type,
            move=query.move,
            query_vector=query.vector,
            query_level="sentence",
            current_document_id=query.document_id,
            limit=limit,
            max_per_document=max_per_document,
        )
        full_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        for res in (pca_res, full_res):
            doc_counter: Counter[str] = Counter()
            for ex in res:
                if ex.passage.document_id == query.document_id:
                    same_document_leaks += 1
                doc_counter[ex.passage.document_id] += 1
            if any(c > max_per_document for c in doc_counter.values()):
                diversity_violations += 1

        pca_ids = [ex.passage.id for ex in pca_res]
        full_ids = [ex.passage.id for ex in full_res]
        if full_ids:
            non_empty_queries += 1
            overlap = len(set(pca_ids) & set(full_ids)) / len(full_ids)
            overlaps.append(overlap)
            if pca_ids and pca_ids[0] == full_ids[0]:
                top1_agreements += 1

    if same_document_leaks != 0:
        raise RuntimeError(
            f"EX-02 invariant failure: observed {same_document_leaks} same-document leaks"
        )
    if diversity_violations != 0:
        raise RuntimeError(
            f"EX-03 invariant failure: observed {diversity_violations} diversity violations"
        )

    # 9. Bucket statistics (counts-only)
    buckets = pca_index.buckets()
    bucket_sizes = [pca_index.count(g, s, m) for g, s, m in buckets]
    bucket_sizes_sorted = sorted(bucket_sizes)
    multi_doc_buckets = sum(
        1 for key in buckets if len(bucket_docs[key]) >= 2
    )
    top_buckets = [
        {
            "genre": g,
            "section_type": s,
            "move": m,
            "passages": pca_index.count(g, s, m),
            "documents": len(bucket_docs[(g, s, m)]),
        }
        for g, s, m in sorted(
            buckets, key=lambda k: (-pca_index.count(*k), k)
        )[:15]
    ]

    n_passages = len(passages)
    total_wall_seconds = time.perf_counter() - t_total_start

    summary: dict[str, Any] = {
        "basis": (
            "LLM-built (provisional; BGE-M3 + mv135p-r313/bundle on public "
            "open-license OOD docs, no expert judgment)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": expert_count,
        "level": "sentence",
        "signal_flags_changed": False,
        "unwired_by_design": True,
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
            "passages": n_passages,
            "documents": len(doc_means),
            "pt01_seed": seed,
            "pt01_held_out_fraction": held_out_fraction,
            "train_documents": split["counts"]["train"]["documents"],
            "train_passages": split["counts"]["train"]["examples"],
            "held_out_documents": split["counts"]["held_out"]["documents"],
            "held_out_passages": split["counts"]["held_out"]["examples"],
            "genre_counts": dict(sorted(genre_counts.items())),
            "section_type_counts": dict(sorted(section_type_counts.items())),
            "move_counts": dict(sorted(move_counts.items())),
        },
        "pca": {
            "input_dim": input_dim,
            "output_dim": n_components,
            "center_by_document": True,
            "compression_ratio": round(input_dim / n_components, 4),
            "fit_seconds": round(pca_fit_seconds, 4),
            "pca_index_build_seconds": round(pca_index_build_seconds, 4),
            "full_index_build_seconds": round(full_index_build_seconds, 4),
            "float32_bytes_per_vector_full": input_dim * 4,
            "float32_bytes_per_vector_pca": n_components * 4,
            "float64_bytes_per_vector_full": input_dim * 8,
            "float64_bytes_per_vector_pca": n_components * 8,
            "total_float32_bytes_full": n_passages * input_dim * 4,
            "total_float32_bytes_pca": n_passages * n_components * 4,
            "total_float64_bytes_full": n_passages * input_dim * 8,
            "total_float64_bytes_pca": n_passages * n_components * 8,
        },
        "index_buckets": {
            "total_buckets": len(buckets),
            "multi_document_buckets": multi_doc_buckets,
            "bucket_size_min": bucket_sizes_sorted[0] if bucket_sizes_sorted else 0,
            "bucket_size_median": round(
                _percentile([float(x) for x in bucket_sizes_sorted], 50.0), 2
            ),
            "bucket_size_max": bucket_sizes_sorted[-1] if bucket_sizes_sorted else 0,
            "top_buckets": top_buckets,
        },
        "benchmark": {
            "held_out_eligible_queries": len(eligible_queries),
            "queries_requested": n_queries,
            "queries_evaluated": len(selected_queries),
            "limit": limit,
            "max_per_document": max_per_document,
            "same_document_leaks": same_document_leaks,
            "diversity_violations": diversity_violations,
            "latency_ms": {
                "pca": _summarize_latency(pca_latencies_ms),
                "full": _summarize_latency(full_latencies_ms),
            },
            "overlap_at_k": {
                "k": limit,
                "non_empty_queries": non_empty_queries,
                "mean": round(statistics.fmean(overlaps), 4) if overlaps else 0.0,
                "median": round(_percentile(sorted(overlaps), 50.0), 4)
                if overlaps
                else 0.0,
                "top1_agreement_rate": round(
                    top1_agreements / non_empty_queries, 4
                )
                if non_empty_queries
                else 0.0,
            },
        },
    }

    summary_path = safe_out_dir / "ex01_summary.json"
    _write_json_atomic(summary_path, summary)
    return summary


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _load_modernbert_fast_scorer(
    model_dir: Path,
    *,
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
) -> Any:
    """Lazily import and load ModernBertFastPathScorer (strict I9 isolation)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"
    from analysis.modernbert_fast_path import ModernBertFastPathScorer

    return ModernBertFastPathScorer(
        model_dir,
        device=device,
        precision=precision,
        operating_point=operating_point,
        apply_d191_overrides=True,
    )


def _cuda_reset_peak_memory(device: str) -> None:
    if device != "cuda":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def _cuda_peak_vram_mib(device: str) -> float | None:
    if device != "cuda":
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 4)


def _cuda_device_name(device: str) -> str | None:
    if device != "cuda":
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    return str(torch.cuda.get_device_name(0))


def score_modernbert_public_ood(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    out_dir: Path | str = DEFAULT_MODERNBERT_OUT_DIR,
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
    scorer: Any | None = None,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Stream public OOD-01 JSONL and classify all sentences with ModernBertFastPathScorer.

    Writes atomic ``0o600`` predictions-only ``modernbert_predictions.json`` into ``out_dir``
    with deterministic ``node_id`` ordering and zero raw sentence text.
    """
    resolved_public = validate_public_input_path(public_jsonl)
    safe_out_dir = validate_safe_out_dir(out_dir)
    resolved_lease = (
        gq_lease_id
        if gq_lease_id is not None
        else (os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"))
    )

    from analysis.modernbert_fast_path import SectionNode

    t_total_start = time.perf_counter()
    active_scorer = scorer
    if active_scorer is None:
        active_scorer = _load_modernbert_fast_scorer(
            Path(model_dir),
            device=device,
            precision=precision,
            operating_point=operating_point,
        )
        _cuda_reset_peak_memory(device)

    predictions: dict[str, dict[str, Any]] = {}
    seen_node_ids: set[str] = set()
    docs_seen: set[str] = set()
    section_latencies_ms: list[float] = []
    n_sections = 0
    n_sentences = 0

    t_infer_start = time.perf_counter()
    with resolved_public.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{resolved_public}: line {lineno}: invalid JSON: {exc}"
                ) from None
            if not isinstance(row, dict):
                raise ValueError(f"{resolved_public}: line {lineno}: expected JSON object")

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{resolved_public}: line {lineno}: missing or empty 'doc'")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved_public}: line {lineno}: forbidden marker {tok!r} in doc"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(f"{resolved_public}: line {lineno}: missing or empty 'use'")
            if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved_public}: line {lineno}: forbidden 'use' value {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip() or "public"
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved_public}: line {lineno}: forbidden 'source' value {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            heading = str(row.get("heading") or "")
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(
                    f"{resolved_public}: line {lineno}: 'paragraphs' must be a list"
                )

            sec_nodes: list[SectionNode] = []
            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{resolved_public}: line {lineno}: paragraph {p_idx} must be an object"
                    )
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        raise ValueError(
                            f"{resolved_public}: line {lineno}: paragraph {p_idx} 'text' must be str"
                        )
                    para_sents = _segment_sentences_deterministic(raw_text)

                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    sec_nodes.append(
                        SectionNode(
                            node_id=node_id,
                            text=sent_text,
                            paragraph_id=f"p{p_idx:04d}",
                            level="sentence",
                        )
                    )

            if not sec_nodes:
                continue

            docs_seen.add(doc_id)
            n_sections += 1
            t_sec = time.perf_counter()
            sec_preds = active_scorer.score_section(
                f"{doc_id}__{section_id}__r{lineno}",
                sec_nodes,
                section_heading=heading,
                live=False,
            )
            section_latencies_ms.append((time.perf_counter() - t_sec) * 1000.0)

            for node in sec_nodes:
                pred = sec_preds.get(node.node_id)
                if pred is None:
                    raise RuntimeError(
                        f"ModernBertFastPathScorer did not return prediction for {node.node_id!r}"
                    )
                active_marks = sorted(
                    str(mark)
                    for mark, info in pred.marks.items()
                    if isinstance(info, Mapping) and bool(info.get("active"))
                )
                predictions[node.node_id] = {
                    "role_label": str(pred.role_label),
                    "role_confidence": round(float(pred.role_confidence), 6),
                    "active_marks": active_marks,
                }
                n_sentences += 1

    if n_sentences == 0:
        raise ValueError(f"{resolved_public}: no sentences found to classify")

    peak_vram_mib = _cuda_peak_vram_mib(device) if scorer is None else None
    cuda_device = _cuda_device_name(device) if scorer is None else None
    inference_wall_seconds = time.perf_counter() - t_infer_start
    total_wall_seconds = time.perf_counter() - t_total_start

    s_per_1k = (
        (inference_wall_seconds / (n_sentences / 1000.0))
        if n_sentences > 0
        else 0.0
    )
    sents_per_sec = (
        (n_sentences / inference_wall_seconds)
        if inference_wall_seconds > 0.0
        else 0.0
    )

    sorted_predictions = {nid: predictions[nid] for nid in sorted(predictions.keys())}

    payload: dict[str, Any] = {
        "basis": (
            "LLM-built / public-OOD provisional (ModernBertFastPathScorer bf16 SDPA "
            "on public open-license OOD-01 docs; expert_count=0; zero raw text)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "level": "sentence",
        "signal_flags_changed": False,
        "unwired_by_design": True,
        "computed_at": _utc_now_iso(),
        "gq_lease_id": resolved_lease,
        "input_path": str(resolved_public),
        "input_bytes": resolved_public.stat().st_size,
        "input_sha256": _sha256_file(resolved_public),
        "model_dir": str(Path(model_dir).resolve()) if scorer is None else "injected_mock",
        "model_version": str(getattr(active_scorer, "model_version", "unknown")),
        "operating_point": str(getattr(active_scorer, "operating_point", operating_point)),
        "device": str(getattr(active_scorer, "device", device)),
        "cuda_device_name": cuda_device,
        "precision": str(getattr(active_scorer, "precision", precision or "unknown")),
        "model_load_seconds": round(float(getattr(active_scorer, "model_load_seconds", 0.0)), 4),
        "inference_wall_seconds": round(inference_wall_seconds, 4),
        "total_wall_seconds": round(total_wall_seconds, 4),
        "peak_vram_mib": peak_vram_mib,
        "documents": len(docs_seen),
        "sections": n_sections,
        "sentences": n_sentences,
        "throughput_s_per_1k_sentences": round(s_per_1k, 4),
        "sentences_per_second": round(sents_per_sec, 2),
        "section_latency_ms": _summarize_latency(section_latencies_ms),
        "predictions": sorted_predictions,
    }

    out_path = safe_out_dir / "modernbert_predictions.json"
    _write_json_atomic(out_path, payload)
    return payload


def _predict_onnx_labels(
    onnx_path: Path,
    node_ids: Sequence[str],
    vectors: Sequence[tuple[float, ...]],
) -> dict[str, str]:
    """Lazily import OnnxClassifier (CPUExecutionProvider) and predict sentence moves (I9)."""
    from analysis.onnx_export import OnnxClassifier

    clf = OnnxClassifier.load(onnx_path, intra_op_num_threads=1)
    preds = clf.predict(vectors, level="sentence")
    if len(preds) != len(node_ids):
        raise RuntimeError(
            f"ONNX prediction count {len(preds)} != node count {len(node_ids)}"
        )
    return {nid: str(lbl) for nid, lbl in zip(node_ids, preds)}


def _evaluate_ablation_arm(
    *,
    arm_name: str,
    train_passages: Sequence[IndexedPassage],
    held_out_queries: Sequence[IndexedPassage],
    projection: Any,
    doc_means: Mapping[str, tuple[float, ...]],
    teacher_label_by_id: Mapping[str, str],
    limit: int,
    max_per_document: int,
    total_train_candidates: int,
) -> dict[str, Any]:
    t_build = time.perf_counter()
    index = ExemplarIndex.from_passages(train_passages, projection=projection)
    index_build_seconds = time.perf_counter() - t_build

    indexed_docs = {p.document_id for p in train_passages}
    unique_moves = {p.move for p in train_passages}
    train_matches = sum(
        1 for p in train_passages if p.move == teacher_label_by_id[p.id]
    )

    latencies_ms: list[float] = []
    queries_with_at_least_1 = 0
    queries_with_full_k = 0
    total_exemplars_returned = 0
    teacher_move_matches = 0
    per_query_precisions: list[float] = []
    same_document_leaks = 0
    max_per_document_violations = 0

    for query in held_out_queries:
        q_doc_mean = doc_means[query.document_id]
        t0 = time.perf_counter()
        results = index.retrieve(
            genre=query.genre,
            section_type=query.section_type,
            move=query.move,
            query_vector=query.vector,
            query_level="sentence",
            current_document_id=query.document_id,
            limit=limit,
            max_per_document=max_per_document,
            query_document_mean=q_doc_mean,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        doc_counter: Counter[str] = Counter()
        q_matches = 0
        for ex in results:
            if ex.passage.document_id == query.document_id:
                same_document_leaks += 1
            doc_counter[ex.passage.document_id] += 1
            if teacher_label_by_id[ex.passage.id] == query.move:
                q_matches += 1
        if any(c > max_per_document for c in doc_counter.values()):
            max_per_document_violations += 1

        n_ret = len(results)
        if n_ret >= 1:
            queries_with_at_least_1 += 1
            per_query_precisions.append(q_matches / n_ret)
        if n_ret == limit:
            queries_with_full_k += 1
        total_exemplars_returned += n_ret
        teacher_move_matches += q_matches

    if same_document_leaks != 0:
        raise RuntimeError(
            f"{arm_name}: observed {same_document_leaks} same-document leaks"
        )
    if max_per_document_violations != 0:
        raise RuntimeError(
            f"{arm_name}: observed {max_per_document_violations} max_per_document violations"
        )

    n_queries = len(held_out_queries)
    micro_precision = (
        (teacher_move_matches / total_exemplars_returned)
        if total_exemplars_returned > 0
        else 0.0
    )
    macro_precision = (
        statistics.fmean(per_query_precisions) if per_query_precisions else 0.0
    )

    arm_summary: dict[str, Any] = {
        "indexed_passages": len(train_passages),
        "indexed_fraction_of_train": round(
            len(train_passages) / total_train_candidates, 6
        )
        if total_train_candidates > 0
        else 0.0,
        "indexed_documents": len(indexed_docs),
        "unique_moves_indexed": len(unique_moves),
        "total_buckets": len(index.buckets()),
        "index_build_seconds": round(index_build_seconds, 4),
        "train_label_agreement_with_teacher": round(
            train_matches / len(train_passages), 6
        )
        if train_passages
        else 0.0,
        "queries_evaluated": n_queries,
        "queries_with_at_least_1": queries_with_at_least_1,
        "queries_with_full_k": queries_with_full_k,
        "hit_rate_at_least_1": round(queries_with_at_least_1 / n_queries, 6)
        if n_queries > 0
        else 0.0,
        "hit_rate_full_k": round(queries_with_full_k / n_queries, 6)
        if n_queries > 0
        else 0.0,
        "total_exemplars_returned": total_exemplars_returned,
        "teacher_move_matches": teacher_move_matches,
        "top3_teacher_move_precision": round(micro_precision, 6),
        "macro_query_top3_precision": round(macro_precision, 6),
        "same_document_leaks": same_document_leaks,
        "max_per_document_violations": max_per_document_violations,
        "latency_ms": _summarize_latency(latencies_ms),
    }
    return arm_summary


def ablate_modernbert_exemplar_index(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    predictions_path: Path | str | None = None,
    onnx_path: Path | str | None = None,
    out_dir: Path | str = DEFAULT_MODERNBERT_OUT_DIR,
    n_components: int = DEFAULT_PCA_DIMS,
    limit: int = 3,
    max_per_document: int = 1,
    tau: float = DEFAULT_CAUTIOUS_TAU,
    held_out_fraction: float = 0.2,
    seed: int = 0,
    onnx_predictor: Callable[[list[str], list[tuple[float, ...]]], Mapping[str, str]] | None = None,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Compare 4 paired EX-01/EX-02 ExemplarIndex arms on identical held-out OOD-01 queries.

    Arms:
      1. ``arm_teacher_labels``: distill-r313 LLM teacher labels (upper-bound reference)
      2. ``arm_onnx_fast_labels``: DS-03 CPU ONNX MLP predicted move labels
      3. ``arm_modernbert_fast_labels``: ModernBertFastPathScorer unfiltered move labels
      4. ``arm_modernbert_cautious_tau``: ModernBertFastPathScorer filtered at G-04 tau=0.7302
    """
    if type(n_components) is not int or n_components < 1:
        raise ValueError("n_components must be a positive integer")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    if type(max_per_document) is not int or max_per_document < 1:
        raise ValueError("max_per_document must be a positive integer")
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not (0.0 <= float(tau) <= 1.0):
        raise ValueError(f"tau must be in [0.0, 1.0], got {tau!r}")

    distill_root = Path(distill_dir)
    safe_out_dir = validate_safe_out_dir(out_dir)
    labels_path = validate_public_input_path(distill_root / "labels.jsonl")
    documents_path = validate_public_input_path(distill_root / "documents.jsonl")
    vectors_path = validate_public_input_path(distill_root / "vectors.jsonl")
    public_path = validate_public_input_path(public_jsonl)
    resolved_preds_path = validate_public_input_path(
        predictions_path
        if predictions_path is not None
        else (safe_out_dir / "modernbert_predictions.json")
    )
    resolved_onnx_path: Path | None = None
    if onnx_predictor is None:
        resolved_onnx_path = validate_public_input_path(
            onnx_path if onnx_path is not None else (distill_root / DEFAULT_ONNX_FILENAME)
        )

    resolved_lease = (
        gq_lease_id
        if gq_lease_id is not None
        else (os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"))
    )

    t_total_start = time.perf_counter()

    # 1. Stream public metadata (zero raw sentence text retained)
    section_meta, doc_genre = _load_public_section_metadata(public_path)

    # 2. Load document map & teacher labels (D-170: refuse expert)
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
    train_docs = {row[1] for row in train_rows}
    held_out_docs = {row[1] for row in held_out_rows}
    doc_overlap = train_docs & held_out_docs
    if doc_overlap:
        raise ValueError(
            f"PT-01 split leak: {len(doc_overlap)} documents overlap between train and held_out"
        )

    all_rows = train_rows + held_out_rows
    all_node_ids = [row[0] for row in all_rows]
    all_node_id_set = set(all_node_ids)
    teacher_label_by_id = {row[0]: row[2] for row in all_rows}

    # 3. Load ModernBERT predictions and verify exact ID alignment
    mb_payload = json.loads(resolved_preds_path.read_text(encoding="utf-8"))
    if not isinstance(mb_payload, dict) or not isinstance(mb_payload.get("predictions"), dict):
        raise ValueError(
            f"{resolved_preds_path}: expected JSON object with 'predictions' mapping"
        )
    mb_preds: dict[str, Any] = mb_payload["predictions"]
    mb_id_set = set(mb_preds.keys())
    if mb_id_set != all_node_id_set:
        missing_in_mb = sorted(all_node_id_set - mb_id_set)[:3]
        extra_in_mb = sorted(mb_id_set - all_node_id_set)[:3]
        raise ValueError(
            f"ID alignment mismatch between distill-r313 ({len(all_node_id_set)}) and "
            f"modernbert_predictions.json ({len(mb_id_set)}): "
            f"missing={missing_in_mb}, extra={extra_in_mb}"
        )

    # 4. Stream vectors for all resolved nodes
    vectors_by_id, input_dim = _stream_vectors_for_nodes(vectors_path, all_node_id_set)

    # 5. Predict DS-03 ONNX MLP labels for train nodes
    train_node_ids = [row[0] for row in train_rows]
    train_vectors = [vectors_by_id[nid] for nid in train_node_ids]
    if onnx_predictor is not None:
        onnx_pred_by_id = dict(onnx_predictor(train_node_ids, train_vectors))
    else:
        assert resolved_onnx_path is not None
        onnx_pred_by_id = _predict_onnx_labels(
            resolved_onnx_path, train_node_ids, train_vectors
        )
    if set(onnx_pred_by_id.keys()) < set(train_node_ids):
        raise ValueError("ONNX predictor did not return labels for all train nodes")

    # 6. Build sentence-level passages (zero raw text) and fit SINGLE train-only PCA
    def _make_passage(node_id: str, doc_id: str, move_label: str) -> IndexedPassage:
        sec_id = _extract_section_id(node_id, doc_id)
        if (doc_id, sec_id) in section_meta:
            genre, section_type = section_meta[(doc_id, sec_id)]
        else:
            genre = doc_genre.get(doc_id, "public")
            section_type = "body"
        return IndexedPassage(
            id=node_id,
            document_id=doc_id,
            genre=genre,
            section_type=section_type,
            move=move_label,
            level="sentence",
            text="",
            vector=vectors_by_id[node_id],
        )

    train_teacher_passages = [
        _make_passage(nid, did, lbl) for nid, did, lbl, _ in train_rows
    ]
    held_out_queries = [
        _make_passage(nid, did, lbl) for nid, did, lbl, _ in held_out_rows
    ]

    t_pca_start = time.perf_counter()
    projection = fit_pca_projection(
        train_teacher_passages,
        n_components=n_components,
        center_by_document=True,
    )
    pca_fit_seconds = time.perf_counter() - t_pca_start

    doc_means = _compute_doc_means(train_teacher_passages + held_out_queries, input_dim)

    # 7. Verify I2 (CrossLevelError) and I6 (default_flags unchanged / move OFF)
    i2_verified = False
    probe_index = ExemplarIndex.from_passages(
        train_teacher_passages[:1], projection=projection
    )
    probe_q = held_out_queries[0]
    try:
        probe_index.retrieve(
            genre=probe_q.genre,
            section_type=probe_q.section_type,
            move=probe_q.move,
            query_vector=probe_q.vector,
            query_level="paragraph",
            current_document_id=probe_q.document_id,
            limit=1,
            query_document_mean=doc_means[probe_q.document_id],
        )
    except CrossLevelError:
        i2_verified = True
    if not i2_verified:
        raise RuntimeError("I2 invariant failure: CrossLevelError was not raised")

    flags = default_flags()
    i6_all_off = all(not f.enabled for f in flags.values())
    i6_move_off = ("move" in flags) and (not flags["move"].enabled)
    if not (i6_all_off and i6_move_off):
        raise RuntimeError("I6 invariant failure: default signal flags must all be OFF")

    # 8. Build passage lists for the 4 paired arms (train-only)
    train_onnx_passages = [
        _make_passage(nid, did, str(onnx_pred_by_id[nid]))
        for nid, did, _lbl, _ in train_rows
    ]
    train_mb_fast_passages = [
        _make_passage(nid, did, str(mb_preds[nid]["role_label"]))
        for nid, did, _lbl, _ in train_rows
    ]
    train_mb_cautious_passages = [
        _make_passage(nid, did, str(mb_preds[nid]["role_label"]))
        for nid, did, _lbl, _ in train_rows
        if float(mb_preds[nid]["role_confidence"]) >= float(tau)
    ]

    arm_specs = (
        ("arm_teacher_labels", train_teacher_passages),
        ("arm_onnx_fast_labels", train_onnx_passages),
        ("arm_modernbert_fast_labels", train_mb_fast_passages),
        ("arm_modernbert_cautious_tau", train_mb_cautious_passages),
    )

    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, arm_passages in arm_specs:
        arms_out[arm_name] = _evaluate_ablation_arm(
            arm_name=arm_name,
            train_passages=arm_passages,
            held_out_queries=held_out_queries,
            projection=projection,
            doc_means=doc_means,
            teacher_label_by_id=teacher_label_by_id,
            limit=limit,
            max_per_document=max_per_document,
            total_train_candidates=len(train_rows),
        )
    arms_out["arm_modernbert_cautious_tau"]["cautious_filtered_out"] = (
        len(train_rows) - len(train_mb_cautious_passages)
    )
    arms_out["arm_modernbert_cautious_tau"]["cautious_tau"] = float(tau)

    p_onnx = arms_out["arm_onnx_fast_labels"]["top3_teacher_move_precision"]
    p_mb_fast = arms_out["arm_modernbert_fast_labels"]["top3_teacher_move_precision"]
    p_mb_caut = arms_out["arm_modernbert_cautious_tau"]["top3_teacher_move_precision"]
    h3_onnx = arms_out["arm_onnx_fast_labels"]["hit_rate_full_k"]
    h3_mb_fast = arms_out["arm_modernbert_fast_labels"]["hit_rate_full_k"]
    h3_mb_caut = arms_out["arm_modernbert_cautious_tau"]["hit_rate_full_k"]
    h1_onnx = arms_out["arm_onnx_fast_labels"]["hit_rate_at_least_1"]
    h1_mb_fast = arms_out["arm_modernbert_fast_labels"]["hit_rate_at_least_1"]
    h1_mb_caut = arms_out["arm_modernbert_cautious_tau"]["hit_rate_at_least_1"]

    total_wall_seconds = time.perf_counter() - t_total_start

    inputs_meta: dict[str, Any] = {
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
        "modernbert_predictions_json": {
            "path": str(resolved_preds_path),
            "bytes": resolved_preds_path.stat().st_size,
            "sha256": _sha256_file(resolved_preds_path),
        },
    }
    if resolved_onnx_path is not None:
        inputs_meta["onnx_model"] = {
            "path": str(resolved_onnx_path),
            "bytes": resolved_onnx_path.stat().st_size,
            "sha256": _sha256_file(resolved_onnx_path),
        }

    summary: dict[str, Any] = {
        "basis": (
            "LLM-built / public-OOD provisional (4-arm EX-01/EX-02 ModernBERT vs "
            "DS-03 ONNX MLP exemplar-index ablation on public open-license OOD-01; "
            "expert_count=0; $0.00 USD; offline I9; not a gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": expert_count,
        "level": "sentence",
        "signal_flags_changed": False,
        "unwired_by_design": True,
        "scale_bound_100k_tested": False,
        "computed_at": _utc_now_iso(),
        "gq_lease_id": resolved_lease,
        "total_wall_seconds": round(total_wall_seconds, 4),
        "tau": float(tau),
        "limit": limit,
        "max_per_document": max_per_document,
        "inputs": inputs_meta,
        "dataset": {
            "passages": len(all_rows),
            "documents": len(doc_means),
            "pt01_seed": seed,
            "pt01_held_out_fraction": held_out_fraction,
            "train_documents": len(train_docs),
            "train_passages": len(train_rows),
            "held_out_documents": len(held_out_docs),
            "held_out_passages": len(held_out_rows),
            "train_held_out_doc_overlap": len(doc_overlap),
            "id_alignment_exact": True,
        },
        "pca": {
            "fit_split": "train_only",
            "input_dim": input_dim,
            "output_dim": n_components,
            "center_by_document": True,
            "fit_seconds": round(pca_fit_seconds, 4),
        },
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i6_move_default_off": i6_move_off,
            "i6_all_flags_default_off": i6_all_off,
            "i8_no_aggregate_keys_verified": True,
        },
        "arms": arms_out,
        "comparisons": {
            "modernbert_fast_vs_onnx_precision_delta": round(p_mb_fast - p_onnx, 6),
            "modernbert_cautious_vs_fast_precision_delta": round(p_mb_caut - p_mb_fast, 6),
            "modernbert_cautious_vs_onnx_precision_delta": round(p_mb_caut - p_onnx, 6),
            "modernbert_fast_vs_onnx_hit_at_3_delta": round(h3_mb_fast - h3_onnx, 6),
            "modernbert_cautious_vs_fast_hit_at_3_delta": round(h3_mb_caut - h3_mb_fast, 6),
            "modernbert_fast_vs_onnx_hit_at_1_delta": round(h1_mb_fast - h1_onnx, 6),
            "modernbert_cautious_vs_fast_hit_at_1_delta": round(h1_mb_caut - h1_mb_fast, 6),
        },
    }

    out_path = safe_out_dir / "ablation_summary.json"
    _write_json_atomic(out_path, summary)
    return summary


def _main_score_modernbert(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_exemplar_index score-modernbert",
        description=(
            "Score all public OOD-01 sentences with ModernBertFastPathScorer "
            "and write atomic 0o600 predictions-only modernbert_predictions.json."
        ),
    )
    parser.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    parser.add_argument("--model-dir", default=str(DEFAULT_HF_MODEL_DIR))
    parser.add_argument("--out", "--out-dir", dest="out_dir", default=str(DEFAULT_MODERNBERT_OUT_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default=None)
    parser.add_argument("--operating-point", default="strict_5pct")
    parser.add_argument("--gq-lease-id", default=None)
    args = parser.parse_args(argv)

    payload = score_modernbert_public_ood(
        public_jsonl=args.public_jsonl,
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        device=args.device,
        precision=args.precision,
        operating_point=args.operating_point,
        gq_lease_id=args.gq_lease_id,
    )
    json.dump(
        {
            "out_predictions": str(Path(args.out_dir).resolve() / "modernbert_predictions.json"),
            "documents": payload["documents"],
            "sections": payload["sections"],
            "sentences": payload["sentences"],
            "device": payload["device"],
            "precision": payload["precision"],
            "peak_vram_mib": payload["peak_vram_mib"],
            "inference_wall_seconds": payload["inference_wall_seconds"],
            "throughput_s_per_1k_sentences": payload["throughput_s_per_1k_sentences"],
            "section_latency_ms": payload["section_latency_ms"],
        },
        sys.stdout,
        sort_keys=True,
        indent=2,
    )
    sys.stdout.write("\n")
    return 0


def _main_ablate_modernbert(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_exemplar_index ablate-modernbert",
        description=(
            "Run 4-arm EX-01/EX-02 ModernBERT vs DS-03 ONNX MLP exemplar-index "
            "ablation on public OOD-01 and write atomic 0o600 ablation_summary.json."
        ),
    )
    parser.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    parser.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    parser.add_argument("--predictions", default=None)
    parser.add_argument("--onnx-path", default=None)
    parser.add_argument("--out", "--out-dir", dest="out_dir", default=str(DEFAULT_MODERNBERT_OUT_DIR))
    parser.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--max-per-document", type=int, default=1)
    parser.add_argument("--tau", type=float, default=DEFAULT_CAUTIOUS_TAU)
    parser.add_argument("--held-out-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gq-lease-id", default=None)
    args = parser.parse_args(argv)

    summary = ablate_modernbert_exemplar_index(
        distill_dir=args.distill_dir,
        public_jsonl=args.public_jsonl,
        predictions_path=args.predictions,
        onnx_path=args.onnx_path,
        out_dir=args.out_dir,
        n_components=args.pca_dims,
        limit=args.limit,
        max_per_document=args.max_per_document,
        tau=args.tau,
        held_out_fraction=args.held_out_fraction,
        seed=args.seed,
        gq_lease_id=args.gq_lease_id,
    )
    json.dump(
        {
            "out_summary": str(Path(args.out_dir).resolve() / "ablation_summary.json"),
            "dataset": summary["dataset"],
            "pca": summary["pca"],
            "invariants": summary["invariants"],
            "arms": summary["arms"],
            "comparisons": summary["comparisons"],
        },
        sys.stdout,
        sort_keys=True,
        indent=2,
    )
    sys.stdout.write("\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list and argv_list[0] == "score-modernbert":
        return _main_score_modernbert(argv_list[1:])
    if argv_list and argv_list[0] == "ablate-modernbert":
        return _main_ablate_modernbert(argv_list[1:])

    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_exemplar_index",
        description=(
            "Build and benchmark EX-01/EX-02 128-dim document-centered PCA "
            "ExemplarIndex on public open-license distill-r313 artifacts."
        ),
    )
    parser.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    parser.add_argument("--public-jsonl", default=str(DEFAULT_PUBLIC_JSONL))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    parser.add_argument("--n-queries", type=int, default=200)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-per-document", type=int, default=2)
    parser.add_argument("--held-out-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv_list)

    summary = build_and_benchmark_exemplar_index(
        distill_dir=args.distill_dir,
        public_jsonl=args.public_jsonl,
        out_dir=args.out_dir,
        n_components=args.pca_dims,
        n_queries=args.n_queries,
        limit=args.limit,
        max_per_document=args.max_per_document,
        held_out_fraction=args.held_out_fraction,
        seed=args.seed,
    )
    json.dump(
        {
            "out_summary": str(Path(args.out_dir).resolve() / "ex01_summary.json"),
            "passages": summary["dataset"]["passages"],
            "pca_output_dim": summary["pca"]["output_dim"],
            "pca_fit_seconds": summary["pca"]["fit_seconds"],
            "total_buckets": summary["index_buckets"]["total_buckets"],
            "queries_evaluated": summary["benchmark"]["queries_evaluated"],
            "same_document_leaks": summary["benchmark"]["same_document_leaks"],
            "diversity_violations": summary["benchmark"]["diversity_violations"],
            "latency_ms": summary["benchmark"]["latency_ms"],
            "overlap_at_k": summary["benchmark"]["overlap_at_k"],
        },
        sys.stdout,
        sort_keys=True,
        indent=2,
    )
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
