"""DS-03 / DS-04 live RTX 3090 corpus distillation runner (PT-01..PT-05, D-170, D-191).

Exercises the full offline distillation pipeline end-to-end on real ``BAAI/bge-m3``
sentence embeddings (G-03 passed default) and real ``mv135p-r313/bundle`` serve-bundle
predictions (G-04 passed default, D-191 Option A) over public open-license papers:

1. ``prepare`` (GPU, ``TRAIN_PYTHON`` under a ``gq`` lease):
   - Reads public open-license sections from ``output/moves/mv136-r313/public.jsonl``
     (refuses paths outside ``output/`` or containing private corpus markers; verifies
     ``doc`` and ``use`` metadata).
   - Segments sentences deterministically, embeds them with ``BAAI/bge-m3`` (1024-dim,
     ``bf16`` on CUDA, ``local_files_only=True``), and classifies them with
     ``mv135p-r313/bundle`` (``ModernBERT-large`` ``bf16`` on CUDA, ``T = 1.7188``,
     ``tau = 0.7302``).
   - Emits DS-01 ``CandidateLabelStore`` JSONL records (strictly ``"llm_consensus"`` or
     ``"slow_layer"`` provenance per D-170 — NEVER ``"expert"``), ``documents.jsonl``,
     ``vectors.jsonl``, and counts-only ``prepare_summary.json`` into ``output/distill-r313/``.

2. ``run`` (CPU, Gate Python under a ``gq`` lease):
   - Drives ``analysis.distill_scheduler.run_distillation_cycle`` for two real cycles:
     (a) ``logreg`` bootstrap (``baseline_model=None``, ``calibrate_temperature=True``,
         ``export_onnx_on_adopt=True``), and
     (b) ``mlp`` candidate evaluated against the adopted ``logreg`` ONNX baseline via
         DS-03 ``evaluate_retrain`` (D-170 provenance) + DS-04 ``DriftReport``.
   - Computes calibration ECE before/after ``TemperatureScaling`` on held-out sentences
     and benchmarks the exported PT-05 ``OnnxClassifier`` (``CPUExecutionProvider``,
     ``intra_op_num_threads=1``) on real 1024-dim ``BAAI/bge-m3`` vectors (< 5.0 ms/sent).
   - Writes atomic counts-only ``distill_summary.json`` into ``out_dir`` (refuses tracked
     repository paths outside ``output/``).

Invariants upheld:
- D-170: strictly ``"llm_built"`` provenance; ``"expert"`` source is forbidden in ``prepare``.
- I2: sentence-level embeddings only.
- I6: no signal flag or gate is changed or enabled.
- I8: no aggregate quality/coherence score in any output payload.
- I9: strictly offline (``local_files_only=True``, ``HF_HUB_OFFLINE=1``); lazy GPU imports
  so Gate Python imports cleanly without ``torch``/``transformers``/``safetensors``.

Connections / scale:
- CLI entrypoint for live distillation runs; unwired in the editor shell by design.
- Streams JSONL inputs and writes outputs atomically; ``run`` holds split vectors in memory
  (100k-sentence bound untested).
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
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from analysis.bundle_fast_path import (
    BundleMetadata,
    calibrate_role_logits,
    load_bundle_metadata,
)
from analysis.calibration import ece as compute_ece
from analysis.classifier_head import load_vectors
from analysis.disagreement_monitor import DisagreementMonitor
from analysis.label_store import CandidateLabelStore
from analysis.retrain_gate import (
    DEFAULT_REFERENCE_SOURCES,
    build_drift_report,
)
from analysis.signals import Signal
from analysis.training_set import build_training_set, load_document_map

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_BUNDLE_DIR = Path("/work/embed-write/output/moves/mv135p-r313/bundle")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/distill-r313")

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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PROB_EPS = 1e-12


@dataclass(frozen=True)
class PublicSentence:
    """One deterministically segmented sentence from a public open-license JSONL."""

    node_id: str
    document_id: str
    section_id: str
    paragraph_index: int
    sentence_index: int
    text: str
    use: str
    source: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".live_distill_", suffix=".tmp")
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


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".live_distill_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_label_source(source: str) -> str:
    """Enforce D-170 provenance: allow only 'llm_consensus' or 'slow_layer', never 'expert'."""
    if not isinstance(source, str) or source not in ALLOWED_LABEL_SOURCES:
        raise ValueError(
            f"invalid label_source {source!r}: D-170 allows only {ALLOWED_LABEL_SOURCES} "
            "(never 'expert')"
        )
    return source


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse any input path outside an output/ directory or containing private corpus markers."""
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
    """Refuse writes into tracked repository paths outside output/ or private corpus paths."""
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


def segment_sentences_deterministic(text: str) -> list[str]:
    """Deterministically segment paragraph text when pre-framed sentences are absent."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts


def load_public_sentences(
    input_path: Path | str,
    *,
    max_sentences: int | None = None,
) -> tuple[list[PublicSentence], dict[str, Any]]:
    """Stream public open-license JSONL, verify metadata, and return deterministic sentences."""
    resolved = validate_public_input_path(input_path)
    if max_sentences is not None and (
        isinstance(max_sentences, bool) or not isinstance(max_sentences, int) or max_sentences < 1
    ):
        raise ValueError(f"max_sentences must be a positive int or None, got {max_sentences!r}")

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
                raise ValueError(f"{resolved}: line {lineno}: missing or empty 'doc' metadata")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden private marker {tok!r} in doc metadata"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing or empty 'use' metadata")
            if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'use' metadata value {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'source' metadata value {src_val!r}"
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
                    para_sents = segment_sentences_deterministic(raw_text)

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
                    if max_sentences is not None and len(sentences) >= max_sentences:
                        break
                if max_sentences is not None and len(sentences) >= max_sentences:
                    break
            if max_sentences is not None and len(sentences) >= max_sentences:
                break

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


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import GPU BGE-M3 CLS+L2 sentence embedding (offline, local_files_only=True)."""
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
    t_load = time.perf_counter() - t0

    use_bf16 = precision == "bf16"
    vectors: list[list[float]] = []
    t_infer_start = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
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
            vectors.extend(norm_emb.cpu().tolist())

    torch.cuda.synchronize(device)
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
        "batch_size": batch_size,
    }


def _classify_bundle_cuda(
    sentences: Sequence[PublicSentence],
    metadata: BundleMetadata,
    *,
    precision: str = "bf16",
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import GPU ModernBERT-large serve-bundle role classification (offline)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import tokenizers
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for _classify_bundle_cuda")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    bdir = metadata.bundle_dir
    attention = str(metadata.encoder.get("attention", "sdpa"))
    max_tokens = int(metadata.input_config.get("max_tokens", 2048))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(bdir, local_files_only=True)
    encoder = AutoModel.from_config(config, dtype=torch.float32, attn_implementation=attention)
    head_classes: dict[str, int] = {
        "role": len(metadata.role_classes),
        **{m: 2 for m in metadata.marks},
    }

    class _MultiHeadTagger(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(metadata.dropout)
            self.heads = torch.nn.ModuleDict(
                {
                    h: torch.nn.Linear(encoder.config.hidden_size, n_cls)
                    for h, n_cls in head_classes.items()
                }
            )

        def forward(
            self, ids: torch.Tensor, marks: torch.Tensor, use_bf16: bool
        ) -> dict[str, torch.Tensor]:
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                states = self.encoder(input_ids=ids[None]).last_hidden_state[0]
            pooled = self.drop(states[marks].float())
            return {h: layer(pooled) for h, layer in self.heads.items()}

    net = _MultiHeadTagger()
    weights_path = bdir / "model.safetensors"
    if not weights_path.is_file():
        raise ValueError(f"missing model.safetensors in {bdir}")
    state = load_file(str(weights_path), device="cpu")
    net.load_state_dict(state, strict=True)
    del state

    net = net.to(device)
    net.eval()
    tok = tokenizers.Tokenizer.from_file(str(bdir / "tokenizer.json"))
    cls_id = int(getattr(config, "cls_token_id", 50281))
    sep_id = int(getattr(config, "sep_token_id", 50282))
    t_load = time.perf_counter() - t0

    # Group consecutive sentences by (document_id, section_id, paragraph_index)
    groups: list[list[int]] = []
    last_key: tuple[str, str, int] | None = None
    for idx, sent in enumerate(sentences):
        key = (sent.document_id, sent.section_id, sent.paragraph_index)
        if key != last_key:
            groups.append([idx])
            last_key = key
        else:
            groups[-1].append(idx)

    role_logits_out: list[list[float]] = [[] for _ in range(len(sentences))]
    use_bf16 = precision == "bf16"
    max_sent_tokens = max(1, max_tokens - 2)
    n_windows = 0

    t_infer_start = time.perf_counter()
    with torch.inference_mode():
        for grp in groups:
            ids_list: list[int] = [cls_id]
            marks_list: list[int] = []
            win_indices: list[int] = []

            def _flush() -> None:
                nonlocal n_windows
                if not win_indices:
                    return
                ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
                marks_t = torch.tensor(marks_list, dtype=torch.long, device=device)
                out_map = net(ids_t, marks_t, use_bf16)
                logits_cpu = out_map["role"].detach().cpu().tolist()
                for s_i, row_logits in zip(win_indices, logits_cpu, strict=True):
                    role_logits_out[s_i] = [float(v) for v in row_logits]
                n_windows += 1

            for s_i in grp:
                s_ids = tok.encode(sentences[s_i].text, add_special_tokens=False).ids
                if len(s_ids) > max_sent_tokens:
                    s_ids = s_ids[:max_sent_tokens]
                if win_indices and len(ids_list) + len(s_ids) + 1 > max_tokens:
                    _flush()
                    ids_list = [cls_id]
                    marks_list = []
                    win_indices = []
                ids_list.extend(s_ids)
                ids_list.append(sep_id)
                marks_list.append(len(ids_list) - 1)
                win_indices.append(s_i)
            _flush()

    torch.cuda.synchronize(device)
    t_infer = time.perf_counter() - t_infer_start
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)

    del net, encoder, tok
    torch.cuda.empty_cache()

    return role_logits_out, {
        "bundle_sha256": metadata.bundle_sha256,
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "windows": n_windows,
        "load_s": round(t_load, 4),
        "infer_s": round(t_infer, 4),
        "peak_vram_mb": peak_vram_mb,
    }


def _thread_caps_env() -> dict[str, str | None]:
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def prepare_dataset(
    *,
    input_path: Path | str = DEFAULT_PUBLIC_JSONL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
    embed_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    label_source: str = "llm_consensus",
    precision: str = "bf16",
    embed_batch_size: int = 64,
    max_sentences: int | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    score_fn: Callable[[list[str]], Any] | None = None,
    bundle_metadata: BundleMetadata | None = None,
) -> dict[str, Any]:
    """Prepare DS-01 labels, documents map, and BGE-M3 vectors from public open-license JSONL."""
    validated_source = validate_label_source(label_source)
    safe_out = validate_safe_out_dir(out_dir)
    sentences, input_stats = load_public_sentences(input_path, max_sentences=max_sentences)
    metadata = bundle_metadata if bundle_metadata is not None else load_bundle_metadata(bundle_dir)

    t_total_start = time.perf_counter()
    texts = [s.text for s in sentences]

    if embed_fn is not None:
        t0 = time.perf_counter()
        vectors = [[float(x) for x in v] for v in embed_fn(texts)]
        embed_info: dict[str, Any] = {
            "model_id": embed_model_id,
            "dim": len(vectors[0]) if vectors else 0,
            "precision": "injected",
            "device": "cpu",
            "card": "injected",
            "load_s": 0.0,
            "infer_s": round(time.perf_counter() - t0, 4),
            "peak_vram_mb": 0.0,
        }
    else:
        vectors, embed_info = _embed_bge_m3_cuda(
            texts,
            model_id=embed_model_id,
            precision=precision,
            batch_size=embed_batch_size,
        )

    if len(vectors) != len(sentences):
        raise ValueError(
            f"embedding count {len(vectors)} != sentence count {len(sentences)}"
        )

    if score_fn is not None:
        t0 = time.perf_counter()
        raw_out = score_fn(texts)
        if not isinstance(raw_out, Mapping) or "role" not in raw_out:
            raise ValueError("injected score_fn must return a mapping with 'role' logits")
        role_logits = [[float(v) for v in row] for row in raw_out["role"]]
        bundle_info: dict[str, Any] = {
            "bundle_sha256": metadata.bundle_sha256,
            "precision": "injected",
            "device": "cpu",
            "card": "injected",
            "windows": 1,
            "load_s": 0.0,
            "infer_s": round(time.perf_counter() - t0, 4),
            "peak_vram_mb": 0.0,
        }
    else:
        role_logits, bundle_info = _classify_bundle_cuda(
            sentences,
            metadata,
            precision=precision,
        )

    if len(role_logits) != len(sentences):
        raise ValueError(
            f"role logits count {len(role_logits)} != sentence count {len(sentences)}"
        )

    role_temp = float(metadata.temperatures["role"])
    role_tau = metadata.role_accept_tau
    model_version = f"mv135p-r313-bundle:{metadata.bundle_sha256[:12]}"
    base_ts = float(int(time.time()))

    label_records: list[dict[str, Any]] = []
    doc_records: list[dict[str, Any]] = []
    vec_records: list[dict[str, Any]] = []
    label_counts: Counter[str] = Counter()
    accepted_count = 0

    for idx, (sent, vec, logits) in enumerate(zip(sentences, vectors, role_logits, strict=True)):
        _, best_idx, _, accepted = calibrate_role_logits(
            logits,
            temperature=role_temp,
            tau=role_tau,
        )
        role_label = metadata.role_classes[best_idx]
        label_counts[role_label] += 1
        if accepted:
            accepted_count += 1
        label_records.append(
            {
                "node_id": sent.node_id,
                "label": role_label,
                "source": validated_source,
                "model_version": model_version,
                "timestamp": base_ts + idx * 0.001,
            }
        )
        doc_records.append(
            {
                "node_id": sent.node_id,
                "document_id": sent.document_id,
            }
        )
        vec_records.append(
            {
                "node_id": sent.node_id,
                "vector": vec,
            }
        )

    safe_out.mkdir(parents=True, exist_ok=True)
    labels_path = safe_out / "labels.jsonl"
    docs_path = safe_out / "documents.jsonl"
    vecs_path = safe_out / "vectors.jsonl"
    summary_path = safe_out / "prepare_summary.json"

    _write_jsonl_atomic(labels_path, label_records)
    _write_jsonl_atomic(docs_path, doc_records)
    _write_jsonl_atomic(vecs_path, vec_records)

    total_s = round(time.perf_counter() - t_total_start, 4)
    peak_vram_mb = max(float(embed_info["peak_vram_mb"]), float(bundle_info["peak_vram_mb"]))

    summary: dict[str, Any] = {
        "schema": "ds03-live-distill-prepare/1",
        "basis": (
            "LLM-built (serve-bundle / BGE-M3 on public open-license OOD docs, "
            "provisional, no expert judgment)"
        ),
        "reference_provenance": "llm_built",
        "label_source": validated_source,
        "model_version": model_version,
        "role_temperature": role_temp,
        "role_accept_tau": role_tau,
        "d191_overrides_applied": dict(metadata.applied_overrides),
        "embedding": embed_info,
        "bundle": bundle_info,
        "peak_vram_mb": peak_vram_mb,
        "total_s": total_s,
        "counts": {
            **input_stats,
            "accepted_at_tau": accepted_count,
            "accepted_rate": round(accepted_count / len(sentences), 6),
            "label_distribution": dict(sorted(label_counts.items())),
        },
        "artifacts": {
            "labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
            },
            "documents_jsonl": {
                "path": str(docs_path),
                "sha256": _sha256_file(docs_path),
                "bytes": docs_path.stat().st_size,
            },
            "vectors_jsonl": {
                "path": str(vecs_path),
                "sha256": _sha256_file(vecs_path),
                "bytes": vecs_path.stat().st_size,
            },
        },
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "thread_caps": _thread_caps_env(),
        "offline": True,
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(summary_path, summary)
    return summary


def _softmax_list(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(v - m) for v in logits]
    total = sum(exps)
    return [v / total for v in exps]


def _extract_onnx_calibration_ece(
    onnx_path: Path,
    clf: Any,
    held_out_rows: Sequence[tuple[str, str, str, str]],
    vectors: Mapping[str, Sequence[float]],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE before and after TemperatureScaling from an exported ONNX classifier.

    Because ``export_onnx`` bakes ``Div(logits, T)`` into the graph and records ``T`` in
    ONNX ``metadata_props["calibrator"]``, uncalibrated probabilities are recovered
    exactly via ``softmax(T * log(p_cal))`` without retraining.
    """
    meta = clf._session.get_modelmeta().custom_metadata_map  # noqa: SLF001
    temperature = 1.0
    if "calibrator" in meta:
        cal_data = json.loads(meta["calibrator"])
        if cal_data.get("method") == "temperature":
            temperature = float(cal_data["temperature"])

    label_to_idx = {label: i for i, label in enumerate(clf.labels)}
    eval_rows = [r for r in held_out_rows if r[2] in label_to_idx]
    if not eval_rows:
        return {
            "onnx_path": str(onnx_path),
            "temperature": temperature,
            "bins": bins,
            "evaluated_examples": 0,
            "ece_before": 0.0,
            "ece_after": 0.0,
        }

    eval_vecs = [vectors[r[0]] for r in eval_rows]
    targets = [label_to_idx[r[2]] for r in eval_rows]
    cal_probs = clf.predict_proba(eval_vecs, level="sentence")
    raw_probs = [
        _softmax_list([temperature * math.log(max(p, _PROB_EPS)) for p in row])
        for row in cal_probs
    ]
    return {
        "onnx_path": str(onnx_path),
        "temperature": round(temperature, 6),
        "bins": bins,
        "evaluated_examples": len(eval_rows),
        "ece_before": round(float(compute_ece(raw_probs, targets, bins=bins)), 6),
        "ece_after": round(float(compute_ece(cal_probs, targets, bins=bins)), 6),
    }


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
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def benchmark_onnx_on_real_vectors(
    clf: Any,
    real_vectors: Sequence[Sequence[float]],
    *,
    n_sentences: int = 200,
    warmup: int = 20,
    threshold_ms: float = 5.0,
) -> dict[str, Any]:
    """Benchmark single-sentence ONNX CPU inference latency on real BGE-M3 vectors."""
    if not real_vectors:
        raise ValueError("real_vectors must not be empty")
    if isinstance(n_sentences, bool) or not isinstance(n_sentences, int) or n_sentences < 1:
        raise ValueError(f"n_sentences must be >= 1, got {n_sentences!r}")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup!r}")

    n_avail = len(real_vectors)
    for i in range(warmup):
        clf.predict_one(real_vectors[i % n_avail], level="sentence")

    latencies_ms: list[float] = []
    for i in range(n_sentences):
        vec = real_vectors[(warmup + i) % n_avail]
        t0 = time.perf_counter()
        clf.predict_one(vec, level="sentence")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    median_ms = _percentile(latencies_ms, 50.0)
    p95_ms = _percentile(latencies_ms, 95.0)
    mean_ms = sum(latencies_ms) / len(latencies_ms)
    max_ms = latencies_ms[-1]
    min_ms = latencies_ms[0]
    thresh = float(threshold_ms)
    passed = (median_ms < thresh) and (p95_ms < thresh)

    return {
        "kind": clf.kind,
        "dim": clf.dim,
        "num_labels": len(clf.labels),
        "n_sentences": n_sentences,
        "warmup": warmup,
        "provider": "CPUExecutionProvider",
        "intra_op_num_threads": 1,
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "min_ms": round(min_ms, 4),
        "max_ms": round(max_ms, 4),
        "threshold_ms": thresh,
        "passed": passed,
    }


def _populate_disagreement_monitor(
    clf: Any,
    held_out_rows: Sequence[tuple[str, str, str, str]],
    vectors: Mapping[str, Sequence[float]],
    *,
    method_ref: str,
) -> DisagreementMonitor:
    monitor = DisagreementMonitor(window_size=max(200, len(held_out_rows)))
    computed_at = _utc_now_iso()
    vecs = [vectors[r[0]] for r in held_out_rows]
    preds = clf.predict(vecs, level="sentence")
    for (node_id, _doc_id, ref_label, _src), pred_label in zip(
        held_out_rows, preds, strict=True
    ):
        prov = Signal(
            node_id=node_id,
            level="sentence",
            kind="move",
            value=pred_label,
            confidence=0.8,
            method_ref=method_ref,
            layer="provisional",
            computed_at=computed_at,
        )
        conf = Signal(
            node_id=node_id,
            level="sentence",
            kind="move",
            value=ref_label,
            confidence=1.0,
            method_ref="mv135p-r313-bundle-reference",
            layer="confirmed",
            computed_at=computed_at,
        )
        monitor.observe(prov, conf, content_hash=f"h:{node_id}")
    return monitor


def run_live_distillation(
    *,
    data_dir: Path | str = DEFAULT_OUT_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    run_prefix: str = "r313",
    seed: int = 0,
    held_out_fraction: float = 0.2,
    min_reference_samples: int = 20,
    max_f1_drop: float = 0.0,
    logreg_epochs: int = 20,
    mlp_epochs: int = 15,
    hidden_size: int = 16,
    lr: float = 0.5,
    l2: float = 1e-4,
    batch_size: int = 32,
    bench_sentences: int = 200,
    bench_warmup: int = 20,
    threshold_ms: float = 5.0,
    reference_sources: Sequence[str] = DEFAULT_REFERENCE_SOURCES,
) -> dict[str, Any]:
    """Run two-cycle CPU distillation (logreg bootstrap + mlp candidate) and ONNX benchmark."""
    from analysis.distill_scheduler import DistillConfig, run_distillation_cycle
    from analysis.onnx_export import OnnxClassifier

    safe_out = validate_safe_out_dir(out_dir)
    src_dir = Path(data_dir).resolve()
    labels_path = src_dir / "labels.jsonl"
    docs_path = src_dir / "documents.jsonl"
    vecs_path = src_dir / "vectors.jsonl"
    for req in (labels_path, docs_path, vecs_path):
        if not req.is_file():
            raise ValueError(f"missing prepared distillation input: {req}")

    t_total_start = time.perf_counter()
    document_of = load_document_map(str(docs_path))
    label_store = CandidateLabelStore(str(labels_path))
    wanted = set(document_of.keys())
    vectors = load_vectors(str(vecs_path), wanted)

    # Reconstruct the deterministic held-out rows for calibration ECE, ONNX bench, and drift
    raw_candidates = list(label_store.iter_candidates())
    adapted = [
        {
            "node_id": rec["node_id"],
            "label": rec["label"],
            "source": "slow_layer" if rec["source"] == "llm_consensus" else rec["source"],
            **({"model_version": rec["model_version"]} if "model_version" in rec else {}),
            **({"timestamp": rec["timestamp"]} if "timestamp" in rec else {}),
        }
        for rec in raw_candidates
    ]
    split = build_training_set(
        adapted,
        document_of,
        held_out_fraction=held_out_fraction,
        seed=seed,
    )
    held_out_rows = split["held_out"]

    # Cycle 1: logreg bootstrap (baseline_model=None)
    lr_config = DistillConfig(
        retrain_id=f"{run_prefix}-logreg-bootstrap",
        model_type="logreg",
        seed=seed,
        held_out_fraction=held_out_fraction,
        min_reference_samples=min_reference_samples,
        max_f1_drop=max_f1_drop,
        calibrate_temperature=True,
        export_onnx_on_adopt=True,
        epochs=logreg_epochs,
        lr=lr,
        l2=l2,
    )
    t_lr_start = time.perf_counter()
    lr_record = run_distillation_cycle(
        config=lr_config,
        document_of=document_of,
        vectors=vectors,
        label_store=label_store,
        baseline_model=None,
        out_dir=safe_out,
        reference_sources=reference_sources,
        batch_size=batch_size,
    )
    t_lr_s = round(time.perf_counter() - t_lr_start, 4)

    if not lr_record.adopted or lr_record.onnx_path is None:
        raise RuntimeError(
            f"logreg bootstrap cycle did not adopt/export ONNX: {lr_record.reason}"
        )

    logreg_onnx_path = Path(lr_record.onnx_path)
    logreg_clf = OnnxClassifier.load(logreg_onnx_path, intra_op_num_threads=1)
    lr_calibration = _extract_onnx_calibration_ece(
        logreg_onnx_path,
        logreg_clf,
        held_out_rows,
        vectors,
    )
    real_bench_vecs = [vectors[r[0]] for r in held_out_rows]
    lr_bench = benchmark_onnx_on_real_vectors(
        logreg_clf,
        real_bench_vecs,
        n_sentences=bench_sentences,
        warmup=bench_warmup,
        threshold_ms=threshold_ms,
    )

    before_monitor = _populate_disagreement_monitor(
        logreg_clf,
        held_out_rows,
        vectors,
        method_ref=lr_config.retrain_id,
    )

    # Cycle 2: mlp candidate evaluated against adopted logreg ONNX baseline
    mlp_config = DistillConfig(
        retrain_id=f"{run_prefix}-mlp-candidate",
        model_type="mlp",
        seed=seed,
        held_out_fraction=held_out_fraction,
        min_reference_samples=min_reference_samples,
        max_f1_drop=max_f1_drop,
        calibrate_temperature=True,
        export_onnx_on_adopt=True,
        hidden_size=hidden_size,
        epochs=mlp_epochs,
        lr=lr,
        l2=l2,
    )
    t_mlp_start = time.perf_counter()
    mlp_record = run_distillation_cycle(
        config=mlp_config,
        document_of=document_of,
        vectors=vectors,
        label_store=label_store,
        baseline_model=logreg_clf,
        out_dir=safe_out,
        before_monitor=before_monitor,
        reference_sources=reference_sources,
        batch_size=batch_size,
    )
    t_mlp_s = round(time.perf_counter() - t_mlp_start, 4)

    mlp_calibration: dict[str, Any] | None = None
    onnx_benchmarks: dict[str, Any] = {"logreg": lr_bench}
    if mlp_record.adopted and mlp_record.onnx_path is not None:
        mlp_onnx_path = Path(mlp_record.onnx_path)
        mlp_clf = OnnxClassifier.load(mlp_onnx_path, intra_op_num_threads=1)
        mlp_calibration = _extract_onnx_calibration_ece(
            mlp_onnx_path,
            mlp_clf,
            held_out_rows,
            vectors,
        )
        onnx_benchmarks["mlp"] = benchmark_onnx_on_real_vectors(
            mlp_clf,
            real_bench_vecs,
            n_sentences=bench_sentences,
            warmup=bench_warmup,
            threshold_ms=threshold_ms,
        )
        active_clf = mlp_clf
        active_id = mlp_config.retrain_id
    else:
        active_clf = logreg_clf
        active_id = lr_config.retrain_id

    after_monitor = _populate_disagreement_monitor(
        active_clf,
        held_out_rows,
        vectors,
        method_ref=active_id,
    )
    post_drift = build_drift_report(
        mlp_config.retrain_id,
        mlp_record.adopted,
        before_monitor.snapshot(),
        after_monitor.snapshot(),
    ).to_payload()

    total_s = round(time.perf_counter() - t_total_start, 4)
    summary: dict[str, Any] = {
        "schema": "ds03-live-distill-run/1",
        "basis": (
            "LLM-built (serve-bundle / BGE-M3 on public open-license OOD docs, "
            "provisional, no expert judgment)"
        ),
        "config": {
            "run_prefix": run_prefix,
            "seed": seed,
            "held_out_fraction": held_out_fraction,
            "min_reference_samples": min_reference_samples,
            "max_f1_drop": max_f1_drop,
            "logreg_epochs": logreg_epochs,
            "mlp_epochs": mlp_epochs,
            "hidden_size": hidden_size,
            "lr": lr,
            "l2": l2,
            "batch_size": batch_size,
            "reference_sources": list(reference_sources),
        },
        "cycles": {
            "logreg_bootstrap": {
                "duration_s": t_lr_s,
                "record": lr_record.to_payload(),
                "calibration": lr_calibration,
            },
            "mlp_candidate": {
                "duration_s": t_mlp_s,
                "record": mlp_record.to_payload(),
                "calibration": mlp_calibration,
                "drift_report": post_drift,
            },
        },
        "active_model_after_cycles": active_id,
        "onnx_benchmark": onnx_benchmarks,
        "total_s": total_s,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "thread_caps": _thread_caps_env(),
        "offline": True,
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "distill_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m analysis.live_distill")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser(
        "prepare",
        help="Embed public open-license sentences with BGE-M3 and classify with mv135p bundle",
    )
    p_prep.add_argument("--input", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_prep.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_DIR)
    p_prep.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_prep.add_argument("--embed-model", default=DEFAULT_BGE_M3_MODEL_ID)
    p_prep.add_argument("--label-source", default="llm_consensus")
    p_prep.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p_prep.add_argument("--embed-batch-size", type=int, default=64)
    p_prep.add_argument("--max-sentences", type=int, default=None)

    p_run = sub.add_parser(
        "run",
        help="Run CPU distillation cycles (logreg bootstrap + mlp candidate) and ONNX benchmark",
    )
    p_run.add_argument("--data-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--run-prefix", default="r313")
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--held-out", type=float, default=0.2)
    p_run.add_argument("--min-reference-samples", type=int, default=20)
    p_run.add_argument("--max-f1-drop", type=float, default=0.0)
    p_run.add_argument("--logreg-epochs", type=int, default=20)
    p_run.add_argument("--mlp-epochs", type=int, default=15)
    p_run.add_argument("--hidden-size", type=int, default=16)
    p_run.add_argument("--lr", type=float, default=0.5)
    p_run.add_argument("--l2", type=float, default=1e-4)
    p_run.add_argument("--batch-size", type=int, default=32)
    p_run.add_argument("--bench-sentences", type=int, default=200)
    p_run.add_argument("--bench-warmup", type=int, default=20)
    p_run.add_argument("--threshold-ms", type=float, default=5.0)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_dataset(
                input_path=args.input,
                out_dir=args.out,
                bundle_dir=args.bundle,
                embed_model_id=args.embed_model,
                label_source=args.label_source,
                precision=args.precision,
                embed_batch_size=args.embed_batch_size,
                max_sentences=args.max_sentences,
            )
        elif args.command == "run":
            result = run_live_distillation(
                data_dir=args.data_dir,
                out_dir=args.out,
                run_prefix=args.run_prefix,
                seed=args.seed,
                held_out_fraction=args.held_out,
                min_reference_samples=args.min_reference_samples,
                max_f1_drop=args.max_f1_drop,
                logreg_epochs=args.logreg_epochs,
                mlp_epochs=args.mlp_epochs,
                hidden_size=args.hidden_size,
                lr=args.lr,
                l2=args.l2,
                batch_size=args.batch_size,
                bench_sentences=args.bench_sentences,
                bench_warmup=args.bench_warmup,
                threshold_ms=args.threshold_ms,
            )
        else:
            return 2
    except (ValueError, TypeError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    json.dump(result, sys.stdout, sort_keys=True, indent=2, allow_nan=False)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
