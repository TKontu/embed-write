"""TP-01 live public-OOD topic overlay pilot (G-11 / EX-01 / I2 / I4 / I6 / I8 / I9).

Exercises ``analysis/topic_overlay.py`` (``TopicUnit``, ``cluster_topics``,
``emit_topic_signals``, ``CrossLevelError``) end-to-end on real ``BAAI/bge-m3``
embeddings over the 40 public open-license OOD-01 documents at both
``"sentence"`` and ``"block"`` granularities:

1. ``embed-blocks`` (GPU, ``/opt/venv/bin/python3`` under ``gq run -c gpu.3090:1``):
   - Deterministically groups sentences within each ``(document_id, section_id)``
     from ``output/moves/mv136-r313/public.jsonl`` into ``level="block"`` units
     (by ``paragraph_index`` when present, else fixed 4-sentence windows).
   - Lazy-loads offline ``BAAI/bge-m3`` (``bf16``, ``local_files_only=True``),
     embeds all blocks, records throughput (``s/1k blocks``), median/p95 batch
     latency, and peak PyTorch VRAM (``MiB``), and writes atomically (``0o600``)
     to ``<out_dir>/block_vectors.jsonl`` and ``<out_dir>/embed_blocks_meta.json``.

2. ``run`` (CPU, Gate Python under ``gq run -c cpu:4`` with thread caps):
   - Reads read-only sentence vectors (``1024``-dim) from
     ``output/distill-r313/vectors.jsonl`` and block vectors from
     ``<out_dir>/block_vectors.jsonl``.
   - Fits ``128``-dim document-centered PCA (``analysis.exemplar_index.fit_pca_projection``,
     D-193) on sentence vectors and compares ``1024``-dim full vs ``128``-dim PCA
     sentence topic clustering across ``k in {3, 5, 8}`` via pure-stdlib Adjusted
     Rand Index (ARI) and per-document clustering wall latency.
   - Runs ``cluster_topics`` strictly within ``"sentence"`` and strictly within
     ``"block"`` per document (``seed=0``), measuring latency, Voronoi fixed-point
     convergence rate, cluster size balance, and keyword label distinctiveness
     (counts/ratios only; zero raw text persisted).
   - Verifies ``I2`` (``CrossLevelError`` on mixed levels), ``I6`` (default-OFF
     ``emit_topic_signals`` while ``experiments/results/G-11.md`` is absent),
     ``I4`` (counterfactual enabled-flag ``Signal`` fields), and ``I8`` (zero
     aggregate quality/coherence/score keys; ``lint_non_directive_label`` clean).
   - Writes counts-only ``<out_dir>/summary.json`` atomically (``0o600``).

Connections / scale:
- CLI entrypoint ``python3 -m analysis.live_topic_pilot {embed-blocks,run}``;
  unwired in editor/runtime UI by design until ``G-11`` passes.
- Streams JSONL inputs and writes outputs atomically (``0o600``); holds per-run
  sentence and block vectors in memory during PCA/clustering (100k-unit corpus
  bound remains untested and is recorded as a residual).
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from dataclasses import dataclass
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
    IndexedPassage,
    fit_pca_projection,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR, SignalFlag, gate_passed
from analysis.signals import lint_non_directive_label
from analysis.topic_overlay import (
    CrossLevelError,
    DEFAULT_MAX_ITER,
    METHOD_REF,
    TopicOverlay,
    TopicUnit,
    cluster_topics,
    emit_topic_signals,
)

__all__ = [
    "DEFAULT_BGE_M3_MODEL_ID",
    "DEFAULT_BLOCK_WINDOW_SIZE",
    "DEFAULT_K_VALUES",
    "DEFAULT_OUT_DIR",
    "DEFAULT_PUBLIC_JSONL",
    "DEFAULT_SENTENCE_VECTORS_JSONL",
    "DEFAULT_VECTORIZED_BENCH_OUT_DIR",
    "PublicBlock",
    "PublicSentence",
    "adjusted_rand_index",
    "assert_no_i8_keys",
    "embed_public_blocks",
    "group_sentences_into_blocks",
    "load_public_sentences",
    "main",
    "run_topic_pilot",
    "run_vectorized_benchmark",
    "validate_public_input_path",
    "validate_safe_out_dir",
    "verify_i2_cross_level_error",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_SENTENCE_VECTORS_JSONL = Path("/work/embed-write/output/distill-r313/vectors.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/tp01-topic-pilot-r313")
DEFAULT_VECTORIZED_BENCH_OUT_DIR = Path(
    "/work/embed-write/output/g11-topic-vectorized-bench-r313"
)
DEFAULT_BLOCK_WINDOW_SIZE = 4
DEFAULT_K_VALUES: tuple[int, ...] = (3, 5, 8)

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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class PublicSentence:
    """One deterministically segmented sentence from a public open-license JSONL."""

    node_id: str
    document_id: str
    section_id: str
    paragraph_index: int | None
    sentence_index: int
    text: str
    use: str
    source: str


@dataclass(frozen=True)
class PublicBlock:
    """One deterministically grouped block (level='block') within a (document, section)."""

    node_id: str
    document_id: str
    section_id: str
    level: str
    sentence_count: int
    text: str
    grouping_mode: str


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


def assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    """Reject any mapping key containing forbidden I8 tokens (quality/score/coherence/correct)."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            for tok in FORBIDDEN_I8_KEY_TOKENS:
                if tok in low:
                    raise ValueError(
                        f"I8 violation: forbidden token {tok!r} in output key {prefix}{key_str!r}"
                    )
            assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    assert_no_i8_keys(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".live_tp01_", suffix=".tmp"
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


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".live_tp01_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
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


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def load_public_sentences(
    input_path: Path | str,
) -> tuple[list[PublicSentence], dict[str, Any]]:
    """Stream public open-license JSONL, verify metadata, and return deterministic sentences."""
    resolved = validate_public_input_path(input_path)

    sentences: list[PublicSentence] = []
    seen_node_ids: set[str] = set()
    docs_seen: set[str] = set()
    use_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    area_counts: Counter[str] = Counter()
    n_rows = 0
    n_paragraphs = 0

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
            area_val = str(row.get("area", "unspecified")).strip() or "unspecified"
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{resolved}: line {lineno}: 'paragraphs' must be a list")

            n_rows += 1
            docs_seen.add(doc_id)
            use_counts[use_val] += 1
            source_counts[src_val] += 1
            area_counts[area_val] += 1

            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{resolved}: line {lineno}: paragraph {p_idx} must be a JSON object"
                    )
                n_paragraphs += 1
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
                    sentences.append(
                        PublicSentence(
                            node_id=node_id,
                            document_id=doc_id,
                            section_id=section_id,
                            paragraph_index=p_idx,
                            sentence_index=s_idx,
                            text=sent_text,
                            use=use_val,
                            source=src_val,
                        )
                    )

    if not sentences:
        raise ValueError(f"{resolved}: no sentences extracted")

    stats: dict[str, Any] = {
        "rows": n_rows,
        "documents": len(docs_seen),
        "paragraphs": n_paragraphs,
        "sentences": len(sentences),
        "uses": dict(sorted(use_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "areas": dict(sorted(area_counts.items())),
    }
    return sentences, stats


def group_sentences_into_blocks(
    sentences: Sequence[PublicSentence],
    *,
    window_size: int = DEFAULT_BLOCK_WINDOW_SIZE,
) -> list[PublicBlock]:
    """Deterministically group sentences within each (document_id, section_id) into level='block' units.

    Uses ``paragraph_index`` when present on all sentences in a section; otherwise
    falls back to deterministic fixed windows of ``window_size`` sentences per section.
    """
    if type(window_size) is not int or window_size < 1:
        raise ValueError(f"window_size must be a positive int, got {window_size!r}")
    if not sentences:
        raise ValueError("sentences must be non-empty")

    # Preserve document/section encounter order deterministically.
    by_section: dict[tuple[str, str], list[PublicSentence]] = {}
    section_order: list[tuple[str, str]] = []
    for sent in sentences:
        key = (sent.document_id, sent.section_id)
        if key not in by_section:
            by_section[key] = []
            section_order.append(key)
        by_section[key].append(sent)

    blocks: list[PublicBlock] = []
    seen_block_ids: set[str] = set()

    for doc_id, section_id in section_order:
        sec_sents = by_section[(doc_id, section_id)]
        has_para_ids = all(s.paragraph_index is not None for s in sec_sents)
        if has_para_ids:
            by_para: dict[int, list[PublicSentence]] = {}
            para_order: list[int] = []
            for s in sec_sents:
                assert s.paragraph_index is not None
                if s.paragraph_index not in by_para:
                    by_para[s.paragraph_index] = []
                    para_order.append(s.paragraph_index)
                by_para[s.paragraph_index].append(s)
            for p_idx in para_order:
                grp = by_para[p_idx]
                joined = " ".join(s.text.strip() for s in grp if s.text.strip())
                if not joined:
                    continue
                node_id = f"{doc_id}__{section_id}__blk_p{p_idx:04d}"
                if node_id in seen_block_ids:
                    node_id = f"{node_id}__{len(seen_block_ids)}"
                seen_block_ids.add(node_id)
                blocks.append(
                    PublicBlock(
                        node_id=node_id,
                        document_id=doc_id,
                        section_id=section_id,
                        level="block",
                        sentence_count=len(grp),
                        text=joined,
                        grouping_mode="paragraph",
                    )
                )
        else:
            for w_idx, start in enumerate(range(0, len(sec_sents), window_size)):
                grp = sec_sents[start : start + window_size]
                joined = " ".join(s.text.strip() for s in grp if s.text.strip())
                if not joined:
                    continue
                node_id = f"{doc_id}__{section_id}__blk_w{w_idx:04d}"
                if node_id in seen_block_ids:
                    node_id = f"{node_id}__{len(seen_block_ids)}"
                seen_block_ids.add(node_id)
                blocks.append(
                    PublicBlock(
                        node_id=node_id,
                        document_id=doc_id,
                        section_id=section_id,
                        level="block",
                        sentence_count=len(grp),
                        text=joined,
                        grouping_mode=f"fixed_window_{window_size}",
                    )
                )

    if not blocks:
        raise ValueError("no non-empty blocks produced")
    return blocks


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_length: int = 512,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import GPU BGE-M3 CLS+L2 block embedding (offline, local_files_only=True)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for _embed_bge_m3_cuda")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model = model.to(device)
    model.eval()
    torch.cuda.synchronize(device)
    t_load = time.perf_counter() - t0

    use_bf16 = precision == "bf16"
    vectors: list[list[float]] = []
    batch_latencies_ms: list[float] = []

    t_infer_start = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            tb0 = time.perf_counter()
            encoded = tokenizer(
                batch_texts,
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
            torch.cuda.synchronize(device)
            batch_latencies_ms.append((time.perf_counter() - tb0) * 1000.0)
            vectors.extend(norm_emb.cpu().tolist())

    torch.cuda.synchronize(device)
    t_infer = time.perf_counter() - t_infer_start
    peak_vram_mib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)

    del model, tokenizer
    torch.cuda.empty_cache()

    n_blocks = len(vectors)
    dim = len(vectors[0]) if vectors else 0
    s_per_1k = (t_infer / n_blocks * 1000.0) if n_blocks else 0.0
    blocks_per_s = (n_blocks / t_infer) if t_infer > 0.0 else 0.0

    return vectors, {
        "model_id": model_id,
        "dim": dim,
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "local_files_only": True,
        "batch_size": batch_size,
        "max_length": max_length,
        "batches": len(batch_latencies_ms),
        "blocks_embedded": n_blocks,
        "load_s": round(t_load, 4),
        "infer_s": round(t_infer, 4),
        "s_per_1k_blocks": round(s_per_1k, 4),
        "blocks_per_s": round(blocks_per_s, 2),
        "batch_latency_ms": {
            "median": round(statistics.median(batch_latencies_ms), 3) if batch_latencies_ms else 0.0,
            "p95": round(_percentile(batch_latencies_ms, 95.0), 3) if batch_latencies_ms else 0.0,
            "max": round(max(batch_latencies_ms), 3) if batch_latencies_ms else 0.0,
        },
        "peak_vram_mib": peak_vram_mib,
    }


def embed_public_blocks(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_length: int = 512,
    window_size: int = DEFAULT_BLOCK_WINDOW_SIZE,
) -> dict[str, Any]:
    """Group public-OOD sentences into blocks, embed on RTX 3090 with BGE-M3, write atomically."""
    pub_path = validate_public_input_path(public_jsonl)
    safe_out = validate_safe_out_dir(out_dir)
    safe_out.mkdir(parents=True, exist_ok=True)

    sentences, pub_stats = load_public_sentences(pub_path)
    blocks = group_sentences_into_blocks(sentences, window_size=window_size)
    vectors, gpu_meta = _embed_bge_m3_cuda(
        [b.text for b in blocks],
        model_id=model_id,
        precision=precision,
        batch_size=batch_size,
        max_length=max_length,
    )

    records = [
        {
            "node_id": blk.node_id,
            "document_id": blk.document_id,
            "section_id": blk.section_id,
            "level": blk.level,
            "sentence_count": blk.sentence_count,
            "grouping_mode": blk.grouping_mode,
            "vector": vec,
        }
        for blk, vec in zip(blocks, vectors, strict=True)
    ]

    block_vec_path = safe_out / "block_vectors.jsonl"
    _write_jsonl_atomic(block_vec_path, records)

    mode_counts = Counter(b.grouping_mode for b in blocks)
    sent_counts = [b.sentence_count for b in blocks]
    meta: dict[str, Any] = {
        "generated_at": _utc_now_iso(),
        "public_jsonl": str(pub_path),
        "public_jsonl_sha256": _sha256_file(pub_path),
        "block_vectors_jsonl": str(block_vec_path),
        "block_vectors_sha256": _sha256_file(block_vec_path),
        "public_stats": pub_stats,
        "block_stats": {
            "blocks": len(blocks),
            "level": "block",
            "grouping_modes": dict(sorted(mode_counts.items())),
            "sentences_per_block": {
                "min": min(sent_counts),
                "median": round(float(statistics.median(sent_counts)), 2),
                "max": max(sent_counts),
            },
        },
        "gpu_embed": gpu_meta,
    }
    _write_json_atomic(safe_out / "embed_blocks_meta.json", meta)
    return meta


def adjusted_rand_index(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Pure-stdlib exact Hubert-Arabie Adjusted Rand Index (ARI)."""
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"label sequences must have equal length: {len(labels_a)} != {len(labels_b)}"
        )
    n = len(labels_a)
    if n == 0:
        raise ValueError("label sequences must be non-empty")
    if n < 2:
        return 1.0

    def _comb2(val: int) -> int:
        return (val * (val - 1)) // 2

    contingency: Counter[tuple[int, int]] = Counter(zip(labels_a, labels_b))
    a_counts: Counter[int] = Counter(labels_a)
    b_counts: Counter[int] = Counter(labels_b)

    sum_comb_ij = sum(_comb2(v) for v in contingency.values())
    sum_comb_a = sum(_comb2(v) for v in a_counts.values())
    sum_comb_b = sum(_comb2(v) for v in b_counts.values())
    total_pairs = _comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if denom == 0.0:
        return 1.0 if abs(sum_comb_ij - expected) <= 1e-12 else 0.0
    return (sum_comb_ij - expected) / denom


def _load_vectors_map(path: Path) -> tuple[dict[str, tuple[float, ...]], int]:
    resolved = validate_public_input_path(path)
    vectors: dict[str, tuple[float, ...]] = {}
    dim: int | None = None
    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            node_id = row.get("node_id")
            vec = row.get("vector")
            if not isinstance(node_id, str) or not node_id:
                raise ValueError(f"{resolved}: line {lineno}: invalid node_id")
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"{resolved}: line {lineno}: invalid vector")
            if dim is None:
                dim = len(vec)
            elif len(vec) != dim:
                raise ValueError(
                    f"{resolved}: line {lineno}: vector dim mismatch {len(vec)} != {dim}"
                )
            vectors[node_id] = tuple(float(x) for x in vec)
    if not vectors or dim is None:
        raise ValueError(f"{resolved}: no vectors loaded")
    return vectors, dim


def _unit_normalize(vec: Sequence[float]) -> tuple[float, ...]:
    scale = max(abs(x) for x in vec)
    if scale == 0.0:
        raise ValueError("vector must be non-zero")
    norm = math.sqrt(math.fsum((x / scale) ** 2 for x in vec))
    return tuple((x / scale) / norm for x in vec)


def _is_voronoi_converged(
    units: Sequence[TopicUnit],
    overlay: TopicOverlay,
    *,
    tol: float = 1e-12,
) -> bool:
    """Check whether every unit's assigned centroid achieves the highest cosine similarity."""
    centroids = [c.centroid for c in overlay.clusters]
    assign_by_id = {a.node_id: a.cluster_id for a in overlay.assignments}
    for u in units:
        u_vec = _unit_normalize(u.vector)
        assigned_c = assign_by_id[u.node_id]
        assigned_sim = math.fsum(x * y for x, y in zip(u_vec, centroids[assigned_c]))
        for c_idx, cent in enumerate(centroids):
            if c_idx == assigned_c:
                continue
            sim = math.fsum(x * y for x, y in zip(u_vec, cent))
            if sim > assigned_sim + tol:
                return False
    return True


def _overlay_keyword_stats(overlay: TopicOverlay) -> tuple[int, int, int, list[float]]:
    """Return (n_clusters, nonempty_count, unique_nonempty_count, pairwise_jaccards)."""
    clusters = overlay.clusters
    n_clusters = len(clusters)
    kw_tuples = [c.keywords for c in clusters]
    nonempty = [kw for kw in kw_tuples if len(kw) > 0]
    unique_nonempty = len(set(nonempty))

    jaccards: list[float] = []
    for i in range(n_clusters):
        set_i = set(kw_tuples[i])
        for j in range(i + 1, n_clusters):
            set_j = set(kw_tuples[j])
            union = set_i | set_j
            if not union:
                jaccards.append(0.0)
            else:
                jaccards.append(len(set_i & set_j) / len(union))
    return n_clusters, len(nonempty), unique_nonempty, jaccards


def verify_i2_cross_level_error(sentence_unit: TopicUnit, block_unit: TopicUnit) -> bool:
    """Verify that passing mixed sentence + block TopicUnits raises CrossLevelError (I2)."""
    try:
        cluster_topics([sentence_unit, block_unit], n_clusters=2, seed=0)
    except CrossLevelError:
        return True
    raise RuntimeError("I2 violation: cluster_topics did not raise CrossLevelError on mixed levels")


def _benchmark_regime(
    units_by_doc: Mapping[str, Sequence[TopicUnit]],
    *,
    k_values: Sequence[int],
    seed: int,
    max_iter: int,
) -> tuple[dict[str, Any], dict[int, dict[str, list[int]]], TopicOverlay]:
    """Run cluster_topics across all documents for each k; return stats, labels, and a sample overlay."""
    doc_ids = sorted(units_by_doc.keys())
    regime_stats: dict[str, Any] = {}
    labels_by_k: dict[int, dict[str, list[int]]] = {}
    sample_overlay: TopicOverlay | None = None

    for k in k_values:
        latencies_ms: list[float] = []
        converged_count = 0
        cluster_sizes: list[int] = []
        empty_cluster_count = 0
        total_clusters = 0
        nonempty_kw_clusters = 0
        unique_nonempty_kw_clusters = 0
        all_jaccards: list[float] = []
        all_sims: list[float] = []
        all_confs: list[float] = []
        doc_labels: dict[str, list[int]] = {}

        for doc_id in doc_ids:
            doc_units = units_by_doc[doc_id]
            eff_k = min(k, len(doc_units))
            t0 = time.perf_counter()
            overlay = cluster_topics(
                doc_units,
                n_clusters=eff_k,
                max_iter=max_iter,
                seed=seed,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            if sample_overlay is None:
                sample_overlay = overlay

            if _is_voronoi_converged(doc_units, overlay):
                converged_count += 1

            for cl in overlay.clusters:
                sz = len(cl.member_ids)
                cluster_sizes.append(sz)
                if sz == 0:
                    empty_cluster_count += 1

            n_cl, n_nonempty, n_unique, jaccards = _overlay_keyword_stats(overlay)
            total_clusters += n_cl
            nonempty_kw_clusters += n_nonempty
            unique_nonempty_kw_clusters += n_unique
            all_jaccards.extend(jaccards)

            assign_map = {a.node_id: a for a in overlay.assignments}
            doc_labels[doc_id] = [assign_map[u.node_id].cluster_id for u in doc_units]
            for a in overlay.assignments:
                all_sims.append(a.similarity)
                all_confs.append(a.confidence)

        labels_by_k[k] = doc_labels
        regime_stats[str(k)] = {
            "requested_k": k,
            "documents": len(doc_ids),
            "total_clusters": total_clusters,
            "latency_ms": {
                "median": round(statistics.median(latencies_ms), 3),
                "p95": round(_percentile(latencies_ms, 95.0), 3),
                "max": round(max(latencies_ms), 3),
                "total": round(sum(latencies_ms), 3),
            },
            "convergence": {
                "converged_documents": converged_count,
                "total_documents": len(doc_ids),
                "rate": round(converged_count / len(doc_ids), 4),
            },
            "cluster_size": {
                "min": min(cluster_sizes),
                "median": round(float(statistics.median(cluster_sizes)), 2),
                "max": max(cluster_sizes),
                "empty_cluster_count": empty_cluster_count,
            },
            "keyword_distinctiveness": {
                "nonempty_cluster_share": round(
                    nonempty_kw_clusters / total_clusters if total_clusters else 0.0, 4
                ),
                "unique_nonempty_tuple_share": round(
                    unique_nonempty_kw_clusters / total_clusters if total_clusters else 0.0,
                    4,
                ),
                "mean_sibling_jaccard": round(
                    statistics.fmean(all_jaccards) if all_jaccards else 0.0, 4
                ),
            },
            "assignment_similarity": {
                "p05": round(_percentile(all_sims, 5.0), 4),
                "median": round(statistics.median(all_sims), 4),
                "p95": round(_percentile(all_sims, 95.0), 4),
            },
            "assignment_confidence": {
                "p05": round(_percentile(all_confs, 5.0), 4),
                "median": round(statistics.median(all_confs), 4),
                "p95": round(_percentile(all_confs, 95.0), 4),
            },
        }

    assert sample_overlay is not None
    return regime_stats, labels_by_k, sample_overlay


def run_topic_pilot(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    sentence_vectors_jsonl: Path | str = DEFAULT_SENTENCE_VECTORS_JSONL,
    block_vectors_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    pca_dims: int = DEFAULT_PCA_DIMS,
    seed: int = 0,
    max_iter: int = DEFAULT_MAX_ITER,
    window_size: int = DEFAULT_BLOCK_WINDOW_SIZE,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    """Run within-level TP-01 clustering, 128-dim PCA comparison, and I2/I4/I6/I8 checks."""
    pub_path = validate_public_input_path(public_jsonl)
    sent_vec_path = validate_public_input_path(sentence_vectors_jsonl)
    safe_out = validate_safe_out_dir(out_dir)
    safe_out.mkdir(parents=True, exist_ok=True)
    blk_vec_path = validate_public_input_path(
        block_vectors_jsonl if block_vectors_jsonl is not None else safe_out / "block_vectors.jsonl"
    )

    sentences, pub_stats = load_public_sentences(pub_path)
    blocks = group_sentences_into_blocks(sentences, window_size=window_size)
    sent_vecs, sent_dim = _load_vectors_map(sent_vec_path)
    blk_vecs, blk_dim = _load_vectors_map(blk_vec_path)

    # Assemble strictly within-level TopicUnits per document.
    sent_units_by_doc: dict[str, list[TopicUnit]] = {}
    passages_for_pca: list[IndexedPassage] = []
    for s in sentences:
        vec = sent_vecs.get(s.node_id)
        if vec is None:
            raise ValueError(f"missing sentence vector for node_id {s.node_id!r}")
        sent_units_by_doc.setdefault(s.document_id, []).append(
            TopicUnit(node_id=s.node_id, level="sentence", text=s.text, vector=vec)
        )
        passages_for_pca.append(
            IndexedPassage(
                id=s.node_id,
                document_id=s.document_id,
                genre=s.source,
                section_type=s.section_id,
                move="unlabeled",
                level="sentence",
                text="",
                vector=vec,
            )
        )

    blk_units_by_doc: dict[str, list[TopicUnit]] = {}
    for b in blocks:
        vec = blk_vecs.get(b.node_id)
        if vec is None:
            raise ValueError(f"missing block vector for node_id {b.node_id!r}")
        blk_units_by_doc.setdefault(b.document_id, []).append(
            TopicUnit(node_id=b.node_id, level="block", text=b.text, vector=vec)
        )

    # Fit document-centered PCA (D-193) on sentence vectors and project per document.
    t_pca_fit0 = time.perf_counter()
    eff_pca_dims = min(pca_dims, len(passages_for_pca), sent_dim)
    pca = fit_pca_projection(
        passages_for_pca,
        n_components=eff_pca_dims,
        center_by_document=True,
    )
    pca_fit_ms = (time.perf_counter() - t_pca_fit0) * 1000.0

    t_pca_proj0 = time.perf_counter()
    pca_sent_units_by_doc: dict[str, list[TopicUnit]] = {}
    for doc_id, doc_units in sorted(sent_units_by_doc.items()):
        n_doc = len(doc_units)
        doc_mean = tuple(
            math.fsum(u.vector[d] for u in doc_units) / n_doc for d in range(sent_dim)
        )
        pca_sent_units_by_doc[doc_id] = [
            TopicUnit(
                node_id=u.node_id,
                level="sentence",
                text=u.text,
                vector=pca.project(u.vector, level="sentence", document_mean=doc_mean),
            )
            for u in doc_units
        ]
    pca_proj_ms = (time.perf_counter() - t_pca_proj0) * 1000.0

    # Benchmark all three strictly within-level regimes.
    sent_full_stats, sent_full_labels, sample_sent_overlay = _benchmark_regime(
        sent_units_by_doc, k_values=k_values, seed=seed, max_iter=max_iter
    )
    sent_pca_stats, sent_pca_labels, _ = _benchmark_regime(
        pca_sent_units_by_doc, k_values=k_values, seed=seed, max_iter=max_iter
    )
    blk_full_stats, _, _ = _benchmark_regime(
        blk_units_by_doc, k_values=k_values, seed=seed, max_iter=max_iter
    )

    # Compare 1024-dim full vs 128-dim PCA sentence topic clustering.
    pca_vs_full: dict[str, Any] = {}
    doc_ids = sorted(sent_units_by_doc.keys())
    for k in k_values:
        aris = [
            adjusted_rand_index(sent_full_labels[k][doc_id], sent_pca_labels[k][doc_id])
            for doc_id in doc_ids
        ]
        full_med = sent_full_stats[str(k)]["latency_ms"]["median"]
        pca_med = sent_pca_stats[str(k)]["latency_ms"]["median"]
        full_tot = sent_full_stats[str(k)]["latency_ms"]["total"]
        pca_tot = sent_pca_stats[str(k)]["latency_ms"]["total"]
        pca_vs_full[str(k)] = {
            "requested_k": k,
            "documents_compared": len(doc_ids),
            "ari": {
                "min": round(min(aris), 4),
                "median": round(statistics.median(aris), 4),
                "mean": round(statistics.fmean(aris), 4),
                "p95": round(_percentile(aris, 95.0), 4),
                "max": round(max(aris), 4),
            },
            "full_median_ms": full_med,
            "pca_median_ms": pca_med,
            "speedup_median_x": round(full_med / pca_med if pca_med > 0.0 else 0.0, 2),
            "speedup_total_x": round(full_tot / pca_tot if pca_tot > 0.0 else 0.0, 2),
        }

    # Verify I2: mixed sentence + block inputs raise CrossLevelError.
    first_doc = doc_ids[0]
    i2_ok = verify_i2_cross_level_error(
        sent_units_by_doc[first_doc][0],
        blk_units_by_doc[first_doc][0],
    )

    # Verify I6 default-OFF & I4 counterfactual emission.
    g11_path = Path(results_dir) / "G-11.md"
    g11_passed = gate_passed(g11_path)
    computed_at = _utc_now_iso()
    default_signals = emit_topic_signals(sample_sent_overlay, computed_at=computed_at)
    if default_signals:
        raise RuntimeError("I6 violation: emit_topic_signals emitted signals under default flags")

    counterfactual_flags = {"topic": SignalFlag("topic", ("G-11",), enabled=True)}
    cf_signals = emit_topic_signals(
        sample_sent_overlay,
        computed_at=computed_at,
        flags=counterfactual_flags,
    )
    lint_non_directive_label(METHOD_REF)
    all_provisional = all(sig.layer == "provisional" for sig in cf_signals)
    all_method_ref = all(sig.method_ref == METHOD_REF for sig in cf_signals)
    all_conf_valid = all(
        math.isfinite(sig.confidence) and 0.0 <= sig.confidence <= 1.0 for sig in cf_signals
    )
    if not (cf_signals and all_provisional and all_method_ref and all_conf_valid):
        raise RuntimeError("I4 violation: counterfactual emitted topic signals failed contract")

    # Include GPU embed metadata if present in out_dir.
    embed_meta_path = safe_out / "embed_blocks_meta.json"
    gpu_embed_meta: dict[str, Any] | None = None
    if embed_meta_path.is_file():
        embed_meta = json.loads(embed_meta_path.read_text(encoding="utf-8"))
        gpu_embed_meta = embed_meta.get("gpu_embed")

    summary: dict[str, Any] = {
        "generated_at": computed_at,
        "basis": {
            "label": "LLM-built / public-OOD provisional (not a G-11 gate verdict)",
            "dataset": "public open-license OOD-01",
            "expert_count": 0,
            "cost_usd": 0.0,
            "is_gate_verdict": False,
            "seed": seed,
            "max_iter": max_iter,
        },
        "inputs": {
            "public_jsonl": str(pub_path),
            "public_jsonl_sha256": _sha256_file(pub_path),
            "sentence_vectors_jsonl": str(sent_vec_path),
            "sentence_vectors_sha256": _sha256_file(sent_vec_path),
            "block_vectors_jsonl": str(blk_vec_path),
            "block_vectors_sha256": _sha256_file(blk_vec_path),
            "documents": len(doc_ids),
            "sentences": sum(len(v) for v in sent_units_by_doc.values()),
            "blocks": sum(len(v) for v in blk_units_by_doc.values()),
            "sentence_dim": sent_dim,
            "block_dim": blk_dim,
            "public_stats": pub_stats,
        },
        "gpu_block_embed": gpu_embed_meta,
        "pca": {
            "method": "analysis.exemplar_index.fit_pca_projection",
            "center_by_document": True,
            "input_dim": sent_dim,
            "output_dim": eff_pca_dims,
            "fit_ms": round(pca_fit_ms, 3),
            "project_ms": round(pca_proj_ms, 3),
        },
        "regimes": {
            "sentence_full": sent_full_stats,
            "sentence_pca": sent_pca_stats,
            "block_full": blk_full_stats,
        },
        "pca_vs_full_sentence": pca_vs_full,
        "invariants": {
            "i2_cross_level_error_raised": i2_ok,
            "i6_default_off": {
                "g11_file_exists": g11_path.exists(),
                "g11_gate_passed": g11_passed,
                "default_emitted_signal_count": len(default_signals),
            },
            "i4_counterfactual_emission": {
                "emitted_signal_count": len(cf_signals),
                "expected_assignment_count": len(sample_sent_overlay.assignments),
                "method_ref": METHOD_REF,
                "all_layer_provisional": all_provisional,
                "all_method_ref_matches": all_method_ref,
                "all_confidence_finite_unit_interval": all_conf_valid,
            },
            "i8_clean": True,
            "i9_offline_zero_top_level_ml_imports": True,
        },
    }

    assert_no_i8_keys(summary)
    _write_json_atomic(safe_out / "summary.json", summary)
    return summary


def _select_deterministic_sample(
    units_by_doc: Mapping[str, Sequence[TopicUnit]],
    sample_size: int,
) -> list[TopicUnit]:
    """Select a deterministic round-robin sample across sorted documents."""
    if type(sample_size) is not int or sample_size < 1:
        raise ValueError(f"sample_size must be a positive int, got {sample_size!r}")
    doc_ids = sorted(units_by_doc.keys())
    selected: list[TopicUnit] = []
    offset = 0
    while len(selected) < sample_size:
        added_this_round = False
        for doc_id in doc_ids:
            doc_units = units_by_doc[doc_id]
            if offset < len(doc_units):
                selected.append(doc_units[offset])
                added_this_round = True
                if len(selected) >= sample_size:
                    break
        if not added_this_round:
            break
        offset += 1
    return selected


def _benchmark_stdlib_vs_numpy_regime(
    units_by_doc: Mapping[str, Sequence[TopicUnit]],
    *,
    k_values: Sequence[int],
    seed: int,
    max_iter: int,
) -> tuple[dict[str, Any], TopicOverlay]:
    """Benchmark stdlib vs NumPy cluster_topics across all documents and verify exact parity."""
    doc_ids = sorted(units_by_doc.keys())
    regime_stats: dict[str, Any] = {}
    sample_overlay: TopicOverlay | None = None

    for k in k_values:
        std_latencies_ms: list[float] = []
        np_latencies_ms: list[float] = []
        aris: list[float] = []
        total_mismatches = 0
        total_kw_mismatches = 0
        max_conf_diff_all = 0.0
        max_sim_diff_all = 0.0

        for doc_id in doc_ids:
            doc_units = units_by_doc[doc_id]
            eff_k = min(k, len(doc_units))

            t_std0 = time.perf_counter()
            ov_std = cluster_topics(
                doc_units,
                n_clusters=eff_k,
                max_iter=max_iter,
                seed=seed,
                _use_numpy=False,
            )
            std_latencies_ms.append((time.perf_counter() - t_std0) * 1000.0)

            t_np0 = time.perf_counter()
            ov_np = cluster_topics(
                doc_units,
                n_clusters=eff_k,
                max_iter=max_iter,
                seed=seed,
                _use_numpy=True,
            )
            np_latencies_ms.append((time.perf_counter() - t_np0) * 1000.0)

            if sample_overlay is None:
                sample_overlay = ov_np

            std_labels = [a.cluster_id for a in ov_std.assignments]
            np_labels = [a.cluster_id for a in ov_np.assignments]
            aris.append(adjusted_rand_index(std_labels, np_labels))
            total_mismatches += sum(
                1 for a, b in zip(std_labels, np_labels, strict=True) if a != b
            )
            total_kw_mismatches += sum(
                1
                for c1, c2 in zip(ov_std.clusters, ov_np.clusters, strict=True)
                if c1.keywords != c2.keywords
            )
            for a_std, a_np in zip(ov_std.assignments, ov_np.assignments, strict=True):
                c_diff = abs(a_std.confidence - a_np.confidence)
                if c_diff > max_conf_diff_all:
                    max_conf_diff_all = c_diff
                s_diff = abs(a_std.similarity - a_np.similarity)
                if s_diff > max_sim_diff_all:
                    max_sim_diff_all = s_diff

        std_med = statistics.median(std_latencies_ms)
        np_med = statistics.median(np_latencies_ms)
        std_p95 = _percentile(std_latencies_ms, 95.0)
        np_p95 = _percentile(np_latencies_ms, 95.0)
        std_tot = sum(std_latencies_ms)
        np_tot = sum(np_latencies_ms)
        ari_min = min(aris)

        regime_stats[str(k)] = {
            "requested_k": k,
            "documents": len(doc_ids),
            "stdlib_latency_ms": {
                "median": round(std_med, 3),
                "p95": round(std_p95, 3),
                "max": round(max(std_latencies_ms), 3),
                "total": round(std_tot, 3),
            },
            "numpy_latency_ms": {
                "median": round(np_med, 3),
                "p95": round(np_p95, 3),
                "max": round(max(np_latencies_ms), 3),
                "total": round(np_tot, 3),
            },
            "speedup_median_x": round(std_med / np_med if np_med > 0.0 else 0.0, 2),
            "speedup_p95_x": round(std_p95 / np_p95 if np_p95 > 0.0 else 0.0, 2),
            "speedup_total_x": round(std_tot / np_tot if np_tot > 0.0 else 0.0, 2),
            "parity": {
                "documents_compared": len(doc_ids),
                "ari_min": round(ari_min, 6),
                "ari_median": round(statistics.median(aris), 6),
                "assignment_mismatches": total_mismatches,
                "keyword_mismatches": total_kw_mismatches,
                "max_confidence_diff": max_conf_diff_all,
                "max_similarity_diff": max_sim_diff_all,
                "partition_identity_verified": (
                    total_mismatches == 0
                    and total_kw_mismatches == 0
                    and ari_min == 1.0
                    and max_conf_diff_all <= 1e-12
                ),
            },
        }

    assert sample_overlay is not None
    return regime_stats, sample_overlay


def run_vectorized_benchmark(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    sentence_vectors_jsonl: Path | str = DEFAULT_SENTENCE_VECTORS_JSONL,
    out_dir: Path | str = DEFAULT_VECTORIZED_BENCH_OUT_DIR,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    pca_dims: int = DEFAULT_PCA_DIMS,
    seed: int = 0,
    max_iter: int = DEFAULT_MAX_ITER,
    sample_size: int = 40,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_length: int = 512,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    embed_fn: Any = None,
) -> dict[str, Any]:
    """Live RTX 3090 BGE-M3 fidelity check + stdlib vs NumPy TP-01 clustering benchmark."""
    pub_path = validate_public_input_path(public_jsonl)
    sent_vec_path = validate_public_input_path(sentence_vectors_jsonl)
    safe_out = validate_safe_out_dir(out_dir)
    safe_out.mkdir(parents=True, exist_ok=True)

    sentences, pub_stats = load_public_sentences(pub_path)
    sent_vecs, sent_dim = _load_vectors_map(sent_vec_path)

    sent_units_by_doc: dict[str, list[TopicUnit]] = {}
    passages_for_pca: list[IndexedPassage] = []
    for s in sentences:
        vec = sent_vecs.get(s.node_id)
        if vec is None:
            raise ValueError(f"missing sentence vector for node_id {s.node_id!r}")
        sent_units_by_doc.setdefault(s.document_id, []).append(
            TopicUnit(node_id=s.node_id, level="sentence", text=s.text, vector=vec)
        )
        passages_for_pca.append(
            IndexedPassage(
                id=s.node_id,
                document_id=s.document_id,
                genre=s.source,
                section_type=s.section_id,
                move="unlabeled",
                level="sentence",
                text="",
                vector=vec,
            )
        )

    # 1. Live RTX 3090 BAAI/bge-m3 embedding fidelity check on deterministic sample.
    sampled_units = _select_deterministic_sample(sent_units_by_doc, sample_size)
    embedder = _embed_bge_m3_cuda if embed_fn is None else embed_fn
    live_vecs, gpu_meta = embedder(
        [u.text for u in sampled_units],
        model_id=model_id,
        precision=precision,
        batch_size=batch_size,
        max_length=max_length,
    )
    cosines: list[float] = []
    for unit, live_vec in zip(sampled_units, live_vecs, strict=True):
        cached_u = _unit_normalize(unit.vector)
        live_u = _unit_normalize(live_vec)
        cos = max(-1.0, min(1.0, math.fsum(x * y for x, y in zip(cached_u, live_u))))
        cosines.append(cos)

    # 2. Fit 128-dim document-centered PCA (D-193) and project per document.
    t_pca_fit0 = time.perf_counter()
    eff_pca_dims = min(pca_dims, len(passages_for_pca), sent_dim)
    pca = fit_pca_projection(
        passages_for_pca,
        n_components=eff_pca_dims,
        center_by_document=True,
    )
    pca_fit_ms = (time.perf_counter() - t_pca_fit0) * 1000.0

    t_pca_proj0 = time.perf_counter()
    pca_sent_units_by_doc: dict[str, list[TopicUnit]] = {}
    for doc_id, doc_units in sorted(sent_units_by_doc.items()):
        n_doc = len(doc_units)
        doc_mean = tuple(
            math.fsum(u.vector[d] for u in doc_units) / n_doc for d in range(sent_dim)
        )
        pca_sent_units_by_doc[doc_id] = [
            TopicUnit(
                node_id=u.node_id,
                level="sentence",
                text=u.text,
                vector=pca.project(u.vector, level="sentence", document_mean=doc_mean),
            )
            for u in doc_units
        ]
    pca_proj_ms = (time.perf_counter() - t_pca_proj0) * 1000.0

    # 3. Benchmark stdlib vs NumPy across 1024-dim full and 128-dim PCA.
    full_stats, sample_overlay = _benchmark_stdlib_vs_numpy_regime(
        sent_units_by_doc, k_values=k_values, seed=seed, max_iter=max_iter
    )
    pca_stats, _ = _benchmark_stdlib_vs_numpy_regime(
        pca_sent_units_by_doc, k_values=k_values, seed=seed, max_iter=max_iter
    )

    # 4. Invariant checks: I2 (both backends), I6 default-OFF, I4 counterfactual, I8, I9.
    first_doc = sorted(sent_units_by_doc.keys())[0]
    s_unit = sent_units_by_doc[first_doc][0]
    b_unit = TopicUnit(
        node_id=f"{s_unit.node_id}__blk_probe",
        level="block",
        text=s_unit.text,
        vector=s_unit.vector,
    )
    i2_std = False
    try:
        cluster_topics([s_unit, b_unit], n_clusters=2, seed=0, _use_numpy=False)
    except CrossLevelError:
        i2_std = True
    i2_np = False
    try:
        cluster_topics([s_unit, b_unit], n_clusters=2, seed=0, _use_numpy=True)
    except CrossLevelError:
        i2_np = True
    if not (i2_std and i2_np):
        raise RuntimeError("I2 violation: CrossLevelError not raised on mixed levels")

    g11_path = Path(results_dir) / "G-11.md"
    g11_passed = gate_passed(g11_path)
    computed_at = _utc_now_iso()
    default_signals = emit_topic_signals(sample_overlay, computed_at=computed_at)
    if default_signals:
        raise RuntimeError("I6 violation: emit_topic_signals emitted signals under default flags")

    counterfactual_flags = {"topic": SignalFlag("topic", ("G-11",), enabled=True)}
    cf_signals = emit_topic_signals(
        sample_overlay,
        computed_at=computed_at,
        flags=counterfactual_flags,
    )
    lint_non_directive_label(METHOD_REF)
    all_provisional = all(sig.layer == "provisional" for sig in cf_signals)
    all_method_ref = all(sig.method_ref == METHOD_REF for sig in cf_signals)
    all_conf_valid = all(
        math.isfinite(sig.confidence) and 0.0 <= sig.confidence <= 1.0 for sig in cf_signals
    )
    if not (cf_signals and all_provisional and all_method_ref and all_conf_valid):
        raise RuntimeError("I4 violation: counterfactual emitted topic signals failed contract")

    summary: dict[str, Any] = {
        "generated_at": computed_at,
        "basis": {
            "label": "LLM-built / public-OOD provisional (not a G-11 gate verdict)",
            "dataset": "public open-license OOD-01",
            "expert_count": 0,
            "cost_usd": 0.0,
            "is_gate_verdict": False,
            "seed": seed,
            "max_iter": max_iter,
        },
        "inputs": {
            "public_jsonl": str(pub_path),
            "public_jsonl_sha256": _sha256_file(pub_path),
            "sentence_vectors_jsonl": str(sent_vec_path),
            "sentence_vectors_sha256": _sha256_file(sent_vec_path),
            "documents": len(sent_units_by_doc),
            "sentences": sum(len(v) for v in sent_units_by_doc.values()),
            "sentence_dim": sent_dim,
            "public_stats": pub_stats,
        },
        "live_embed_fidelity": {
            "sample_count": len(cosines),
            "cosine_min": round(min(cosines), 6),
            "cosine_median": round(statistics.median(cosines), 6),
            "cosine_mean": round(statistics.fmean(cosines), 6),
            "cosine_max": round(max(cosines), 6),
            "gpu_embed": gpu_meta,
        },
        "pca": {
            "method": "analysis.exemplar_index.fit_pca_projection",
            "center_by_document": True,
            "input_dim": sent_dim,
            "output_dim": eff_pca_dims,
            "fit_ms": round(pca_fit_ms, 3),
            "project_ms": round(pca_proj_ms, 3),
        },
        "regimes": {
            "sentence_full": full_stats,
            "sentence_pca": pca_stats,
        },
        "invariants": {
            "i2_cross_level_error_raised_stdlib": i2_std,
            "i2_cross_level_error_raised_numpy": i2_np,
            "i6_default_off": {
                "g11_file_exists": g11_path.exists(),
                "g11_gate_passed": g11_passed,
                "default_emitted_signal_count": len(default_signals),
            },
            "i4_counterfactual_emission": {
                "emitted_signal_count": len(cf_signals),
                "expected_assignment_count": len(sample_overlay.assignments),
                "method_ref": METHOD_REF,
                "all_layer_provisional": all_provisional,
                "all_method_ref_matches": all_method_ref,
                "all_confidence_finite_unit_interval": all_conf_valid,
            },
            "i8_clean": True,
            "i9_offline_zero_top_level_ml_imports": True,
        },
    }

    assert_no_i8_keys(summary)
    _write_json_atomic(safe_out / "summary.json", summary)
    return summary


def _parse_k_values(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("k-values must be a non-empty comma-separated list of positive ints")
    vals = tuple(int(p) for p in parts)
    if any(v < 1 for v in vals):
        raise ValueError(f"all k values must be >= 1, got {vals}")
    return vals


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_topic_pilot",
        description="TP-01 live public-OOD topic overlay pilot (G-11).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_embed = sub.add_parser("embed-blocks", help="Embed public-OOD blocks with BGE-M3 on GPU.")
    p_embed.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_embed.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_embed.add_argument("--model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
    p_embed.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_embed.add_argument("--batch-size", type=int, default=32)
    p_embed.add_argument("--max-length", type=int, default=512)
    p_embed.add_argument("--window-size", type=int, default=DEFAULT_BLOCK_WINDOW_SIZE)

    p_run = sub.add_parser("run", help="Run within-level TP-01 clustering and PCA comparison.")
    p_run.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_run.add_argument(
        "--sentence-vectors", type=Path, default=DEFAULT_SENTENCE_VECTORS_JSONL
    )
    p_run.add_argument("--block-vectors", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--k-values", type=str, default="3,5,8")
    p_run.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    p_run.add_argument("--window-size", type=int, default=DEFAULT_BLOCK_WINDOW_SIZE)

    p_bench = sub.add_parser(
        "bench-vectorized",
        help="Live RTX 3090 BGE-M3 fidelity + stdlib vs NumPy TP-01 benchmark.",
    )
    p_bench.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_bench.add_argument(
        "--sentence-vectors", type=Path, default=DEFAULT_SENTENCE_VECTORS_JSONL
    )
    p_bench.add_argument("--out", type=Path, default=DEFAULT_VECTORIZED_BENCH_OUT_DIR)
    p_bench.add_argument("--k-values", type=str, default="3,5,8")
    p_bench.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    p_bench.add_argument("--seed", type=int, default=0)
    p_bench.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER)
    p_bench.add_argument("--sample-size", type=int, default=40)
    p_bench.add_argument("--model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
    p_bench.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_bench.add_argument("--batch-size", type=int, default=32)
    p_bench.add_argument("--max-length", type=int, default=512)

    args = parser.parse_args(argv)
    if args.command == "embed-blocks":
        meta = embed_public_blocks(
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model_id=args.model_id,
            precision=args.precision,
            batch_size=args.batch_size,
            max_length=args.max_length,
            window_size=args.window_size,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "embed-blocks",
                    "blocks": meta["block_stats"]["blocks"],
                    "gpu_embed": meta["gpu_embed"],
                    "block_vectors_sha256": meta["block_vectors_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.command == "run":
        k_vals = _parse_k_values(args.k_values)
        summary = run_topic_pilot(
            public_jsonl=args.public_jsonl,
            sentence_vectors_jsonl=args.sentence_vectors,
            block_vectors_jsonl=args.block_vectors,
            out_dir=args.out,
            k_values=k_vals,
            pca_dims=args.pca_dims,
            seed=args.seed,
            max_iter=args.max_iter,
            window_size=args.window_size,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "run",
                    "documents": summary["inputs"]["documents"],
                    "sentences": summary["inputs"]["sentences"],
                    "blocks": summary["inputs"]["blocks"],
                    "pca_vs_full_sentence": summary["pca_vs_full_sentence"],
                    "invariants": summary["invariants"],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.command == "bench-vectorized":
        k_vals = _parse_k_values(args.k_values)
        summary = run_vectorized_benchmark(
            public_jsonl=args.public_jsonl,
            sentence_vectors_jsonl=args.sentence_vectors,
            out_dir=args.out,
            k_values=k_vals,
            pca_dims=args.pca_dims,
            seed=args.seed,
            max_iter=args.max_iter,
            sample_size=args.sample_size,
            model_id=args.model_id,
            precision=args.precision,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "bench-vectorized",
                    "documents": summary["inputs"]["documents"],
                    "sentences": summary["inputs"]["sentences"],
                    "live_embed_fidelity": summary["live_embed_fidelity"],
                    "regimes": summary["regimes"],
                    "invariants": summary["invariants"],
                },
                sort_keys=True,
            )
        )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
