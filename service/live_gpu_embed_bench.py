"""EM-05 live RTX 3090 BGE-M3 determinism & CA-05/SV-02 cold/warm LMDB scale benchmark.

Measures on public open-license OOD-01 sentences only (zero private corpus text,
zero paid APIs, $0.00 USD, expert_count = 0, provisional — not a gate verdict):

1. EM-05 real GPU determinism check (`BAAI/bge-m3` on RTX 3090, `bf16` and `fp32`):
   - 64 deterministically sampled public OOD-01 sentences.
   - Repeated forward pass (`run1` vs `run2`), reversed input order (`forward` vs
     `reversed`), and singleton vs batched (`batch_size=1` vs `batch_size=32`).
   - Exact bit-identity via `service.determinism.check_determinism` plus max/mean
     absolute element drift and cosine drift (`service.vectors.cosine`, I2).

2. CA-05 / SV-02 real GPU cold vs warm LMDB `VectorStore` scale benchmark:
   - Streams all 7,581 public OOD-01 sentences (40 documents) in bounded batches
     (`batch_size=64`) through `BAAI/bge-m3` (`bf16` on RTX 3090) and stores every
     `LevelVector(Level.SENTENCE, ...)` in a temporary LMDB `VectorStore`
     (deleted immediately after measuring disk bytes and warm reads).
   - Measures model cold-load time, GPU cold embed time, LMDB write time, peak GPU
     VRAM, LMDB on-disk/logical bytes, and warm LMDB read latency across all 7,581
     sentences with 100% cache hit and 0 corruption verification (CA-04).

Invariants upheld:
- I2: sentence-level `LevelVector(Level.SENTENCE, ...)` and `service.vectors.cosine` only.
- I6: touches no signal flags or gates.
- I8 / D-197: zero aggregate quality/coherence scores; counts and latencies only.
- I9: strictly offline (`local_files_only=True`, zero network calls, zero top-level
  `torch`/`transformers`/`numpy`/`lmdb` imports so Gate Python stays pure-stdlib at import).

Connections / scale:
- CLI benchmark runner (unwired from the live editor shell by design); exercises
  `service.determinism.check_determinism`, `service.embedder.embed`,
  `service.vectors.LevelVector`, and `service.vector_store.VectorStore`.
- Streams cold embedding and LMDB writes in bounded `batch_size` chunks; temporary
  LMDB store is always removed in a `finally` block.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any

from service.determinism import DeterminismError, check_determinism
from service.embedder import Embedder, embed
from service.vectors import Level, LevelVector, cosine

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_DOCUMENTS_JSONL = Path("/work/embed-write/output/distill-r313/documents.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/em05-gpu-embed-bench-r313")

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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class SentenceRecord:
    """One public open-license sentence for offline benchmarking."""

    node_id: str
    document_id: str
    text: str
    word_count: int


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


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


def write_summary_json(path: Path | str, payload: Mapping[str, Any]) -> str:
    """Atomically write counts-only JSON with 0o600 permissions; return SHA-256 hex."""
    target = Path(path)
    validate_safe_out_dir(target.parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=".em05_bench_", suffix=".tmp"
    )
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return hashlib.sha256(encoded).hexdigest()


def _segment_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def load_public_ood_sentences(
    public_jsonl: Path | str,
    *,
    documents_jsonl: Path | str | None = None,
) -> tuple[list[SentenceRecord], dict[str, Any]]:
    """Stream public open-license OOD-01 JSONL into deterministic SentenceRecords."""
    resolved = validate_public_input_path(public_jsonl)
    records: list[SentenceRecord] = []
    seen_node_ids: set[str] = set()
    docs_seen: set[str] = set()
    total_words = 0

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

            if "paragraphs" in row:
                doc_id = row.get("doc")
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError(f"{resolved}: line {lineno}: missing 'doc' metadata")
                doc_low = doc_id.lower()
                for tok in FORBIDDEN_PATH_TOKENS:
                    if tok in doc_low:
                        raise ValueError(
                            f"{resolved}: line {lineno}: forbidden marker {tok!r} in doc"
                        )
                use_val = row.get("use")
                if not isinstance(use_val, str) or not use_val.strip():
                    raise ValueError(f"{resolved}: line {lineno}: missing 'use' metadata")
                if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden 'use' value {use_val!r}"
                    )
                src_val = str(row.get("source", "public")).strip()
                if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden 'source' value {src_val!r}"
                    )
                section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
                paragraphs = row.get("paragraphs")
                if not isinstance(paragraphs, list):
                    raise ValueError(f"{resolved}: line {lineno}: 'paragraphs' must be a list")
                docs_seen.add(doc_id)
                for p_idx, para in enumerate(paragraphs):
                    if not isinstance(para, dict):
                        raise ValueError(
                            f"{resolved}: line {lineno}: paragraph {p_idx} must be a dict"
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
                        para_sents = _segment_sentences(raw_text)
                    for s_idx, sent_text in enumerate(para_sents):
                        node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                        if node_id in seen_node_ids:
                            node_id = f"{node_id}__r{lineno}"
                        seen_node_ids.add(node_id)
                        wc = len(sent_text.split())
                        total_words += wc
                        records.append(
                            SentenceRecord(
                                node_id=node_id,
                                document_id=doc_id,
                                text=sent_text,
                                word_count=wc,
                            )
                        )
            elif "text" in row:
                doc_id = str(row.get("document_id") or row.get("doc") or "").strip()
                node_id = str(row.get("node_id") or f"row_{lineno}").strip()
                sent_text = row.get("text")
                if not doc_id or not isinstance(sent_text, str) or not sent_text.strip():
                    raise ValueError(
                        f"{resolved}: line {lineno}: missing document_id or non-empty text"
                    )
                for tok in FORBIDDEN_PATH_TOKENS:
                    if tok in doc_id.lower():
                        raise ValueError(
                            f"{resolved}: line {lineno}: forbidden marker {tok!r} in doc"
                        )
                docs_seen.add(doc_id)
                seen_node_ids.add(node_id)
                cleaned = sent_text.strip()
                wc = len(cleaned.split())
                total_words += wc
                records.append(
                    SentenceRecord(
                        node_id=node_id,
                        document_id=doc_id,
                        text=cleaned,
                        word_count=wc,
                    )
                )
            else:
                raise ValueError(
                    f"{resolved}: line {lineno}: expected 'paragraphs' or 'text' field"
                )

    docs_jsonl_matched: bool | None = None
    docs_jsonl_sha256: str | None = None
    if documents_jsonl is not None:
        docs_path = validate_public_input_path(documents_jsonl)
        docs_jsonl_sha256 = _sha256_file(docs_path)
        expected_pairs: set[tuple[str, str]] = set()
        with docs_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                expected_pairs.add((str(obj["document_id"]), str(obj["node_id"])))
        actual_pairs = {(r.document_id, r.node_id) for r in records}
        docs_jsonl_matched = actual_pairs == expected_pairs

    stats: dict[str, Any] = {
        "total_sentences": len(records),
        "total_documents": len(docs_seen),
        "total_words": total_words,
        "public_jsonl_sha256": _sha256_file(resolved),
        "documents_jsonl_matched": docs_jsonl_matched,
        "documents_jsonl_sha256": docs_jsonl_sha256,
    }
    return records, stats


def sample_determinism_sentences(
    records: Sequence[SentenceRecord],
    sample_size: int = 64,
) -> list[SentenceRecord]:
    """Deterministically select sample_size sentences spread evenly across records."""
    if isinstance(sample_size, bool) or not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError(f"sample_size must be a positive int, got {sample_size!r}")
    if not records:
        raise ValueError("records must be non-empty")
    n = len(records)
    if n <= sample_size:
        return list(records)
    return [records[(i * n) // sample_size] for i in range(sample_size)]


def _compare_vector_lists(
    baseline: Sequence[LevelVector],
    candidate: Sequence[LevelVector],
) -> dict[str, Any]:
    if len(baseline) != len(candidate):
        raise ValueError(
            f"vector list length mismatch: {len(baseline)} vs {len(candidate)}"
        )
    mismatched = 0
    max_abs_drift = 0.0
    sum_abs_drift = 0.0
    total_elements = 0
    max_cos_drift = 0.0
    sum_cos_drift = 0.0

    for expected, actual in zip(baseline, candidate, strict=True):
        if expected.level is not actual.level:
            raise ValueError(f"level mismatch: {expected.level} vs {actual.level}")
        if len(expected.values) != len(actual.values):
            raise ValueError("dimension mismatch")
        if expected.values == actual.values:
            total_elements += len(expected.values)
            cos_drift = 0.0
        else:
            mismatched += 1
            for a, b in zip(expected.values, actual.values, strict=True):
                d = abs(a - b)
                if d > max_abs_drift:
                    max_abs_drift = d
                sum_abs_drift += d
                total_elements += 1
            cos_sim = cosine(expected, actual)
            cos_drift = abs(1.0 - cos_sim)
        if cos_drift > max_cos_drift:
            max_cos_drift = cos_drift
        sum_cos_drift += cos_drift

    n = len(baseline)
    mean_abs_drift = (sum_abs_drift / total_elements) if total_elements else 0.0
    mean_cos_drift = (sum_cos_drift / n) if n else 0.0

    return {
        "exact_bit_identical": mismatched == 0,
        "exact_mismatched_sentences": mismatched,
        "total_sentences": n,
        "max_abs_element_drift": max_abs_drift,
        "mean_abs_element_drift": mean_abs_drift,
        "max_cosine_drift": max_cos_drift,
        "mean_cosine_drift": mean_cos_drift,
        "within_1e_5": (max_abs_drift <= 1e-5) and (max_cos_drift <= 1e-5),
        "within_1e_4": (max_abs_drift <= 1e-4) and (max_cos_drift <= 1e-4),
        "within_1e_3": (max_abs_drift <= 1e-3) and (max_cos_drift <= 1e-3),
    }


def run_determinism_suite(
    embedder: Embedder,
    texts: Sequence[str],
    *,
    level: Level = Level.SENTENCE,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run EM-05 exact check_determinism plus pairwise drift measurements."""
    text_list = list(texts)
    if not text_list:
        raise ValueError("texts must be non-empty")
    if not isinstance(level, Level):
        raise TypeError("level must be a Level")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")

    t0 = time.perf_counter()
    exact_passed = True
    exact_error: str | None = None
    try:
        check_determinism(embedder, text_list, level, runs=2, batch_size=batch_size)
    except DeterminismError as exc:
        exact_passed = False
        exact_error = str(exc)

    baseline = embed(embedder, text_list, level, batch_size=batch_size)
    repeated = embed(embedder, text_list, level, batch_size=batch_size)
    reversed_vecs = embed(embedder, text_list[::-1], level, batch_size=batch_size)
    reversed_vecs.reverse()
    singleton = embed(embedder, text_list, level, batch_size=1)

    if hasattr(embedder, "synchronize") and callable(embedder.synchronize):
        embedder.synchronize()
    elapsed_s = round(time.perf_counter() - t0, 4)

    comparisons = {
        "run1_vs_run2": _compare_vector_lists(baseline, repeated),
        "forward_vs_reversed": _compare_vector_lists(baseline, reversed_vecs),
        "batch1_vs_batchN": _compare_vector_lists(baseline, singleton),
    }

    worst_abs = max(c["max_abs_element_drift"] for c in comparisons.values())
    worst_cos = max(c["max_cosine_drift"] for c in comparisons.values())

    return {
        "model_id": embedder.model_id,
        "model_version": embedder.model_version,
        "dims": embedder.dims,
        "level": level.value,
        "sample_size": len(text_list),
        "batch_size": batch_size,
        "exact_bit_identity_passed": exact_passed,
        "exact_error": exact_error,
        "all_exact_bit_identical": all(c["exact_bit_identical"] for c in comparisons.values()),
        "worst_max_abs_element_drift": worst_abs,
        "worst_max_cosine_drift": worst_cos,
        "all_within_1e_5": all(c["within_1e_5"] for c in comparisons.values()),
        "all_within_1e_4": all(c["within_1e_4"] for c in comparisons.values()),
        "all_within_1e_3": all(c["within_1e_3"] for c in comparisons.values()),
        "comparisons": comparisons,
        "elapsed_s": elapsed_s,
    }


def _import_vector_store_symbols() -> tuple[Any, Any, Any, Any]:
    """Lazy-import service.vector_store, appending project .venv site-packages if needed."""
    try:
        import lmdb  # noqa: F401
    except ImportError:
        py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        candidates = (
            MAIN_REPO_ROOT / ".venv" / "lib" / py_ver / "site-packages",
            REPO_ROOT / ".venv" / "lib" / py_ver / "site-packages",
        )
        for site_dir in candidates:
            if site_dir.is_dir() and str(site_dir) not in sys.path:
                sys.path.append(str(site_dir))
                break
    from service.vector_store import (
        AppendOnlyError,
        CorruptEntryError,
        VectorKey,
        VectorStore,
    )

    return VectorStore, VectorKey, AppendOnlyError, CorruptEntryError


def _directory_size_bytes(path: Path) -> tuple[int, int]:
    """Return (logical st_size sum, allocated st_blocks*512 sum) for all files in path."""
    st_size_total = 0
    st_alloc_total = 0
    for item in path.rglob("*"):
        if item.is_file():
            st = item.stat()
            st_size_total += st.st_size
            st_alloc_total += st.st_blocks * 512
    return st_size_total, st_alloc_total


def run_lmdb_scale_benchmark(
    embedder: Embedder,
    records: Sequence[SentenceRecord],
    *,
    batch_size: int = 64,
    put_mode: str = "single",
    temp_parent: Path | str | None = None,
    map_size: int = 1024 * 1024 * 1024,
) -> dict[str, Any]:
    """Stream all sentences through embedder into a temp LMDB VectorStore, then benchmark warm reads."""
    if not records:
        raise ValueError("records must be non-empty")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    if put_mode not in ("single", "batch"):
        raise ValueError(f"put_mode must be 'single' or 'batch', got {put_mode!r}")

    VectorStore, VectorKey, AppendOnlyError, CorruptEntryError = _import_vector_store_symbols()

    if temp_parent is not None:
        parent_path = Path(temp_parent)
        parent_path.mkdir(parents=True, exist_ok=True)
        lmdb_dir = Path(tempfile.mkdtemp(prefix="em05_lmdb_", dir=str(parent_path)))
    else:
        lmdb_dir = Path(tempfile.mkdtemp(prefix="em05_lmdb_"))

    sync_fn = getattr(embedder, "synchronize", None)
    peak_vram_fn = getattr(embedder, "peak_vram_mib", None)

    total_sentences = len(records)
    total_documents = len({r.document_id for r in records})
    total_words = sum(r.word_count for r in records)
    keys_in_order: list[Any] = []
    seen_hashes: set[str] = set()
    duplicate_content_hashes = 0
    duplicate_append_only_drifts = 0
    cold_embed_sentences = 0
    cold_cache_hits_skipped = 0

    cold_embed_s = 0.0
    lmdb_precheck_s = 0.0
    lmdb_write_s = 0.0
    warm_read_s = 0.0
    warm_hits = 0
    warm_misses = 0
    corrupt_errors = 0
    lmdb_disk_bytes = 0
    lmdb_allocated_bytes = 0
    lmdb_logical_bytes = 0
    unique_lmdb_keys = 0
    peak_vram_mib: float | None = None

    try:
        with VectorStore(lmdb_dir, map_size=map_size) as store:
            # Cold pass: stream bounded batches through GPU embedder and write to LMDB.
            for start in range(0, total_sentences, batch_size):
                batch_records = records[start : start + batch_size]

                if put_mode == "single":
                    batch_texts = [r.text for r in batch_records]

                    if callable(sync_fn):
                        sync_fn()
                    t_emb0 = time.perf_counter()
                    vectors = embed(embedder, batch_texts, Level.SENTENCE, batch_size=batch_size)
                    if callable(sync_fn):
                        sync_fn()
                    cold_embed_s += time.perf_counter() - t_emb0
                    cold_embed_sentences += len(batch_records)

                    t_wr0 = time.perf_counter()
                    for rec, vec in zip(batch_records, vectors, strict=True):
                        chash = _content_hash(rec.text)
                        key = VectorKey(
                            model_id=embedder.model_id,
                            model_version=embedder.model_version,
                            level=Level.SENTENCE,
                            content_hash=chash,
                            dims=embedder.dims,
                        )
                        keys_in_order.append(key)
                        if chash in seen_hashes:
                            duplicate_content_hashes += 1
                            try:
                                store.put(key, vec)
                            except AppendOnlyError:
                                # Tiny GPU bf16 batch-context drift on an identical sentence text;
                                # keep the first stored vector (append-only invariant CA-01).
                                duplicate_append_only_drifts += 1
                        else:
                            store.put(key, vec)
                            seen_hashes.add(chash)
                    lmdb_write_s += time.perf_counter() - t_wr0
                    del vectors
                else:
                    # Batch mode: deduplicate in-batch keys, pre-check store with get_many,
                    # embed only cache misses on GPU, and persist via put_many(skip_existing=True).
                    batch_unique: list[tuple[Any, str]] = []
                    batch_seen_keys: set[Any] = set()
                    for rec in batch_records:
                        chash = _content_hash(rec.text)
                        key = VectorKey(
                            model_id=embedder.model_id,
                            model_version=embedder.model_version,
                            level=Level.SENTENCE,
                            content_hash=chash,
                            dims=embedder.dims,
                        )
                        keys_in_order.append(key)
                        if chash in seen_hashes:
                            duplicate_content_hashes += 1
                        else:
                            seen_hashes.add(chash)
                        if key not in batch_seen_keys:
                            batch_seen_keys.add(key)
                            batch_unique.append((key, rec.text))

                    t_pre0 = time.perf_counter()
                    existing = store.get_many([k for k, _ in batch_unique])
                    lmdb_precheck_s += time.perf_counter() - t_pre0

                    misses = [(k, txt) for k, txt in batch_unique if k not in existing]
                    cold_cache_hits_skipped += len(batch_records) - len(misses)
                    if misses:
                        if callable(sync_fn):
                            sync_fn()
                        t_emb0 = time.perf_counter()
                        miss_vectors = embed(
                            embedder,
                            [txt for _, txt in misses],
                            Level.SENTENCE,
                            batch_size=batch_size,
                        )
                        if callable(sync_fn):
                            sync_fn()
                        cold_embed_s += time.perf_counter() - t_emb0
                        cold_embed_sentences += len(misses)

                        t_wr0 = time.perf_counter()
                        store.put_many(
                            [
                                (k, vec)
                                for (k, _), vec in zip(misses, miss_vectors, strict=True)
                            ],
                            skip_existing=True,
                        )
                        lmdb_write_s += time.perf_counter() - t_wr0
                        del miss_vectors

            if callable(peak_vram_fn):
                peak_vram_mib = peak_vram_fn()

            unique_lmdb_keys = len(store)
            lmdb_logical_bytes = store.size_bytes()
            lmdb_disk_bytes, lmdb_allocated_bytes = _directory_size_bytes(lmdb_dir)

            # Warm read pass across all sentences.
            t_rd0 = time.perf_counter()
            if put_mode == "single":
                for key in keys_in_order:
                    try:
                        loaded = store.get(key)
                    except CorruptEntryError:
                        corrupt_errors += 1
                        continue
                    if loaded is None:
                        warm_misses += 1
                    else:
                        if loaded.level is not Level.SENTENCE or len(loaded.values) != embedder.dims:
                            corrupt_errors += 1
                        else:
                            warm_hits += 1
            else:
                for start in range(0, total_sentences, batch_size):
                    chunk_keys = keys_in_order[start : start + batch_size]
                    try:
                        loaded_map = store.get_many(chunk_keys)
                    except CorruptEntryError:
                        corrupt_errors += len(chunk_keys)
                        continue
                    for key in chunk_keys:
                        loaded = loaded_map.get(key)
                        if loaded is None:
                            warm_misses += 1
                        elif (
                            loaded.level is not Level.SENTENCE
                            or len(loaded.values) != embedder.dims
                        ):
                            corrupt_errors += 1
                        else:
                            warm_hits += 1
            warm_read_s = time.perf_counter() - t_rd0
    finally:
        shutil.rmtree(lmdb_dir, ignore_errors=True)

    temp_lmdb_deleted = not lmdb_dir.exists()
    scale_1k = total_sentences / 1000.0 if total_sentences > 0 else 1.0
    cold_embed_s_per_1k = cold_embed_s / scale_1k
    lmdb_write_s_per_1k = lmdb_write_s / scale_1k
    warm_read_s_per_1k = warm_read_s / scale_1k
    warm_read_ms_per_doc = (warm_read_s * 1000.0) / total_documents if total_documents > 0 else 0.0
    speedup = (cold_embed_s / warm_read_s) if warm_read_s > 0.0 else None

    return {
        "model_id": embedder.model_id,
        "model_version": embedder.model_version,
        "dims": embedder.dims,
        "level": Level.SENTENCE.value,
        "batch_size": batch_size,
        "put_mode": put_mode,
        "total_sentences": total_sentences,
        "total_documents": total_documents,
        "total_words": total_words,
        "unique_lmdb_keys": unique_lmdb_keys,
        "duplicate_content_hashes": duplicate_content_hashes,
        "duplicate_append_only_drifts": duplicate_append_only_drifts,
        "cold_embed_sentences": cold_embed_sentences,
        "cold_cache_hits_skipped": cold_cache_hits_skipped,
        "model_load_s": getattr(embedder, "load_s", None),
        "cold_embed_s": round(cold_embed_s, 4),
        "cold_embed_s_per_1k_sents": round(cold_embed_s_per_1k, 4),
        "lmdb_precheck_s": round(lmdb_precheck_s, 4),
        "lmdb_write_s": round(lmdb_write_s, 4),
        "lmdb_write_s_per_1k_sents": round(lmdb_write_s_per_1k, 4),
        "peak_vram_mib": peak_vram_mib,
        "lmdb_disk_bytes": lmdb_disk_bytes,
        "lmdb_allocated_bytes": lmdb_allocated_bytes,
        "lmdb_logical_bytes": lmdb_logical_bytes,
        "warm_read_s": round(warm_read_s, 4),
        "warm_read_ms_per_doc": round(warm_read_ms_per_doc, 4),
        "warm_read_s_per_1k_sents": round(warm_read_s_per_1k, 4),
        "warm_hits": warm_hits,
        "warm_misses": warm_misses,
        "warm_hit_rate": round(warm_hits / total_sentences, 6) if total_sentences else 0.0,
        "corrupt_errors": corrupt_errors,
        "speedup_cold_embed_over_warm_read": round(speedup, 2) if speedup is not None else None,
        "temp_lmdb_deleted": temp_lmdb_deleted,
    }


def _resolve_local_hf_snapshot(model_id: str) -> tuple[str, str]:
    """Resolve local HF snapshot directory and revision without network access (I9)."""
    direct = Path(model_id)
    if direct.is_dir():
        return str(direct), direct.name
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    snaps_dir = hf_home / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if snaps_dir.is_dir():
        for snap in sorted(snaps_dir.iterdir()):
            if snap.is_dir() and (snap / "config.json").is_file():
                return str(snap), snap.name
    raise FileNotFoundError(
        f"Offline HF snapshot for {model_id!r} not found under {snaps_dir}"
    )


class BgeM3GpuEmbedder:
    """Offline RTX 3090 BAAI/bge-m3 embedder implementing service.embedder.Embedder."""

    def __init__(
        self,
        model_id: str = DEFAULT_BGE_M3_MODEL_ID,
        *,
        precision: str = "bf16",
        max_length: int = 512,
        local_files_only: bool = True,
    ) -> None:
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', got {precision!r}")
        if local_files_only is not True:
            raise ValueError("local_files_only must be True to enforce offline invariant I9")

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["USE_HUB_KERNELS"] = "NO"

        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU requested for BgeM3GpuEmbedder, but CUDA is unavailable")

        self._torch = torch
        self._F = F
        self._device = torch.device("cuda")
        self.device_name = torch.cuda.get_device_name(self._device)
        self.precision = precision
        self.max_length = max_length
        self.model_id = model_id

        # Disable TF32 for true fp32 comparison; record flag explicitly.
        if precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            self.allow_tf32 = False
        else:
            self.allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)

        snapshot_path, snapshot_rev = _resolve_local_hf_snapshot(model_id)
        self.snapshot_rev = snapshot_rev
        self.model_version = f"{snapshot_rev[:12]}-{precision}"

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self._device)

        t0 = time.perf_counter()
        self._tokenizer = AutoTokenizer.from_pretrained(snapshot_path, local_files_only=True)
        self._model = AutoModel.from_pretrained(snapshot_path, local_files_only=True)
        self._model = self._model.to(self._device)
        self._model.eval()
        torch.cuda.synchronize(self._device)
        self.load_s = round(time.perf_counter() - t0, 4)
        self.dims = int(self._model.config.hidden_size)

    def synchronize(self) -> None:
        self._torch.cuda.synchronize(self._device)

    def peak_vram_mib(self) -> float:
        return round(
            float(self._torch.cuda.max_memory_allocated(self._device)) / (1024.0 ** 2), 2
        )

    def embed(self, texts: Sequence[str], level: Level) -> list[LevelVector]:
        if not isinstance(level, Level):
            raise TypeError("level must be a Level")
        if not texts:
            return []
        torch = self._torch
        F = self._F
        use_bf16 = self.precision == "bf16"
        with torch.inference_mode():
            encoded = self._tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._device, non_blocking=use_bf16) for k, v in encoded.items()}
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                outputs = self._model(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0].float()
            norm_emb = F.normalize(cls_emb, p=2, dim=-1)
            rows = norm_emb.cpu().tolist()
        return [LevelVector(level, tuple(float(x) for x in row)) for row in rows]

    def close(self) -> None:
        del self._model
        del self._tokenizer
        gc.collect()
        self._torch.cuda.empty_cache()


def run_live_gpu_benchmark(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    documents_jsonl: Path | str | None = DEFAULT_DOCUMENTS_JSONL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    determinism_sample_size: int = 64,
    determinism_batch_size: int = 32,
    scale_batch_size: int = 64,
    put_mode: str = "single",
) -> tuple[Path, str, dict[str, Any]]:
    """Run live RTX 3090 EM-05 (fp32 + bf16) and CA-05/SV-02 (bf16 LMDB) benchmarks."""
    if put_mode not in ("single", "batch"):
        raise ValueError(f"put_mode must be 'single' or 'batch', got {put_mode!r}")
    safe_out = validate_safe_out_dir(out_dir)
    records, corpus_stats = load_public_ood_sentences(
        public_jsonl, documents_jsonl=documents_jsonl
    )
    sampled = sample_determinism_sentences(records, sample_size=determinism_sample_size)
    sample_texts = [r.text for r in sampled]
    sample_docs = len({r.document_id for r in sampled})

    t_total0 = time.perf_counter()

    # 1a. EM-05 Determinism in fp32 (true IEEE fp32, TF32 disabled).
    fp32_embedder = BgeM3GpuEmbedder(model_id=model_id, precision="fp32", local_files_only=True)
    try:
        fp32_det = run_determinism_suite(
            fp32_embedder,
            sample_texts,
            level=Level.SENTENCE,
            batch_size=determinism_batch_size,
        )
        fp32_det["precision"] = "fp32"
        fp32_det["allow_tf32"] = fp32_embedder.allow_tf32
        fp32_det["device_name"] = fp32_embedder.device_name
        fp32_det["load_s"] = fp32_embedder.load_s
        fp32_det["peak_vram_mib"] = fp32_embedder.peak_vram_mib()
        fp32_det["snapshot_rev"] = fp32_embedder.snapshot_rev
        fp32_det["sample_documents"] = sample_docs
    finally:
        fp32_embedder.close()

    # 1b. EM-05 Determinism in bf16 + 2. CA-05/SV-02 Full 7,581-sentence LMDB Scale Benchmark.
    bf16_embedder = BgeM3GpuEmbedder(model_id=model_id, precision="bf16", local_files_only=True)
    try:
        bf16_det = run_determinism_suite(
            bf16_embedder,
            sample_texts,
            level=Level.SENTENCE,
            batch_size=determinism_batch_size,
        )
        bf16_det["precision"] = "bf16"
        bf16_det["allow_tf32"] = bf16_embedder.allow_tf32
        bf16_det["device_name"] = bf16_embedder.device_name
        bf16_det["load_s"] = bf16_embedder.load_s
        bf16_det["peak_vram_mib"] = bf16_embedder.peak_vram_mib()
        bf16_det["snapshot_rev"] = bf16_embedder.snapshot_rev
        bf16_det["sample_documents"] = sample_docs

        # Reset peak memory stats before full scale pass so peak VRAM reflects scale run.
        bf16_embedder._torch.cuda.reset_peak_memory_stats(bf16_embedder._device)
        lmdb_bench = run_lmdb_scale_benchmark(
            bf16_embedder,
            records,
            batch_size=scale_batch_size,
            put_mode=put_mode,
        )
        lmdb_bench["precision"] = "bf16"
        lmdb_bench["device_name"] = bf16_embedder.device_name
        lmdb_bench["snapshot_rev"] = bf16_embedder.snapshot_rev
    finally:
        bf16_embedder.close()

    total_s = round(time.perf_counter() - t_total0, 4)

    payload: dict[str, Any] = {
        "schema": "em05-live-gpu-embed-bench/1",
        "computed_at": _utc_now_iso(),
        "basis": "public-OOD provisional (expert_count = 0, $0.00 USD, not a gate verdict)",
        "expert_count": 0,
        "cost_usd": 0.0,
        "gate_verdict": False,
        "offline": True,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "corpus_stats": corpus_stats,
        "em05_determinism": {
            "sample_size": determinism_sample_size,
            "sample_documents": sample_docs,
            "batch_size": determinism_batch_size,
            "fp32": fp32_det,
            "bf16": bf16_det,
        },
        "ca05_lmdb_scale": lmdb_bench,
        "total_s": total_s,
    }

    summary_path = safe_out / "summary.json"
    sha256 = write_summary_json(summary_path, payload)
    return summary_path, sha256, payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="EM-05 live RTX 3090 BGE-M3 determinism & CA-05/SV-02 LMDB scale benchmark"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Execute live GPU determinism and LMDB scale benchmark")
    run_p.add_argument(
        "--public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_JSONL,
        help="Read-only public open-license OOD-01 JSONL input",
    )
    run_p.add_argument(
        "--documents-jsonl",
        type=Path,
        default=DEFAULT_DOCUMENTS_JSONL,
        help="Optional distill documents.jsonl to verify 100% (document_id, node_id) match",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory under output/ for counts-only summary.json",
    )
    run_p.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_BGE_M3_MODEL_ID,
        help="Offline HuggingFace embedding model ID",
    )
    run_p.add_argument("--sample-size", type=int, default=64)
    run_p.add_argument("--det-batch-size", type=int, default=32)
    run_p.add_argument("--scale-batch-size", type=int, default=64)
    run_p.add_argument(
        "--put-mode",
        choices=("single", "batch"),
        default="single",
        help="LMDB persistence mode: 'single' (per-sentence put) or 'batch' (get_many + put_many)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        docs_arg = args.documents_jsonl if args.documents_jsonl.is_file() else None
        summary_path, sha256, payload = run_live_gpu_benchmark(
            public_jsonl=args.public_jsonl,
            documents_jsonl=docs_arg,
            out_dir=args.out,
            model_id=args.model_id,
            determinism_sample_size=args.sample_size,
            determinism_batch_size=args.det_batch_size,
            scale_batch_size=args.scale_batch_size,
            put_mode=args.put_mode,
        )
        print(
            json.dumps(
                {
                    "summary_path": str(summary_path),
                    "sha256": sha256,
                    "put_mode": payload["ca05_lmdb_scale"]["put_mode"],
                    "total_sentences": payload["ca05_lmdb_scale"]["total_sentences"],
                    "lmdb_write_s": payload["ca05_lmdb_scale"]["lmdb_write_s"],
                    "duplicate_append_only_drifts": payload["ca05_lmdb_scale"][
                        "duplicate_append_only_drifts"
                    ],
                    "fp32_exact": payload["em05_determinism"]["fp32"]["exact_bit_identity_passed"],
                    "bf16_exact": payload["em05_determinism"]["bf16"]["exact_bit_identity_passed"],
                    "warm_hits": payload["ca05_lmdb_scale"]["warm_hits"],
                    "warm_misses": payload["ca05_lmdb_scale"]["warm_misses"],
                    "corrupt_errors": payload["ca05_lmdb_scale"]["corrupt_errors"],
                    "total_s": payload["total_s"],
                },
                sort_keys=True,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
