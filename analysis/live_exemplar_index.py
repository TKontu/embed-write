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
from typing import Any, Mapping, Sequence

from analysis.exemplar_index import (
    DEFAULT_PCA_DIMS,
    ExemplarIndex,
    IndexedPassage,
    fit_pca_projection,
)
from analysis.label_store import CandidateLabelStore
from analysis.training_set import build_training_set, load_document_map

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ex01-r313")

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


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_no_i8_keys(payload)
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
    pca_index = ExemplarIndex(projection=projection)
    for passage in passages:
        pca_index.add(passage, document_mean=doc_means[passage.document_id])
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


def main(argv: Sequence[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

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
