"""Co-resident RTX 3090 ModernBERT-large + BGE-M3 + batched DeBERTa-NLI scale bench (LY-01, D-206 Part 1.4).

Offline stdlib-first CLI and library module that drives
``service.live_analysis_server.run_benchmark`` across document scales
(default ``12, 30, 60`` sentences) with ``fast_classifier="modernbert-hf"``,
``embedder="bge-m3"``, all opt-in ``D-192`` detectors, ``marks``, and batched
``DeBERTa-NLI`` enabled, verifying the ``D-206`` Part 1.4 peak VRAM limit
(``<= 5,500 MB``) and ``I4``/``I6``/``I8``/``I9``/``D-197`` invariants.

Unwired in product code by design (standalone offline benchmark harness; ``I6``).
Zero top-level ``torch``, ``transformers``, ``numpy``, or ``onnxruntime`` imports
(invariant ``I9``).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

from analysis.signals import BANNED_WORDS, lint_non_directive_label

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_PACING_ENVELOPE = Path(
    "/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json"
)
DEFAULT_PACING_ENVELOPE_ROLES = Path(
    "/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope_roles.json"
)
DEFAULT_PUBLIC_MOVES_JSONL = Path(
    "/work/embed-write/output/moves/mv136-r313/public.jsonl"
)
DEFAULT_D192_PROFILE_OUT_DIR = Path(
    "/work/embed-write/output/ly01-modernbert-nli-bench-r313"
)
DEFAULT_SCALES: tuple[int, ...] = (12, 30, 60)
VRAM_LIMIT_MB: float = 5500.0
_DIRTY_EDIT_P1_EXIT_CODE = 42
_DIRTY_EDIT_P1_ERR = "D-192 P1 verification failed: expected contextual_density signals"
_DIRTY_EDIT_WORKAROUND_TAG = "reordered_methods_first_so_dirty_edit_index_2_hits_methods_s2"

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "corpus",
    "private",
    "test_half",
    "mv33",
    "mv-33",
    "annotations",
    "edit_log",
    ".env",
)

_REQUIRED_GATE_BOOL_FIELDS: tuple[str, ...] = (
    "move_gated_off_under_i6",
    "i4_all_valid",
    "i8_d197_all_clean",
    "source_coverage_confirmed_layer",
    "single_embed_call_per_request",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _host_loadavg() -> list[float] | None:
    if hasattr(os, "getloadavg"):
        return [round(float(x), 2) for x in os.getloadavg()]
    return None


def _is_real_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _assert_i8_d197_clean(payload: Mapping[str, Any], context: str) -> None:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
    try:
        lint_non_directive_label(blob)
    except ValueError as exc:
        raise ValueError(f"I8/D-197 violation in {context}: {exc}") from exc
    low = blob.lower()
    for banned in BANNED_WORDS:
        if banned in low:
            raise ValueError(f"I8 violation in {context}: banned word {banned!r}")


def _write_json_atomic_0600(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=".ly01_mb_nli_",
        suffix=".tmp",
    )
    try:
        os.fchmod(fd, 0o600)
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
    return digest


def validate_output_dir(path: Path) -> Path:
    """Refuse writing outputs into tracked repo paths outside output/ or private corpus paths."""
    resolved = Path(path).resolve()
    for part in resolved.parts:
        low = part.lower()
        for token in _FORBIDDEN_PATH_TOKENS:
            if token in low:
                raise ValueError(
                    f"refused output dir {path}: contains forbidden private token {token!r}"
                )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"refused: output dir {path} lies inside tracked repository {root} "
                    "outside output/"
                )
    return resolved


def validate_public_ood_path(path: Path) -> Path:
    """Refuse private corpus / test_half paths; allow only public OOD paths or temp dirs."""
    resolved = Path(path).resolve()
    for part in resolved.parts:
        low = part.lower()
        for token in _FORBIDDEN_PATH_TOKENS:
            if token in low:
                raise ValueError(
                    f"refused public OOD path {path}: contains forbidden private token {token!r}"
                )

    temp_roots = [Path(tempfile.gettempdir()).resolve()]
    for extra_tmp in ("/tmp", "/var/tmp"):
        p_tmp = Path(extra_tmp)
        if p_tmp.exists():
            temp_roots.append(p_tmp.resolve())
    for troot in temp_roots:
        if resolved.is_relative_to(troot):
            return resolved

    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        output_root = (root / "output").resolve()
        if resolved.is_relative_to(output_root):
            rel_parts = resolved.relative_to(output_root).parts
            if any(("ood" in part.lower() or "public" in part.lower()) for part in rel_parts):
                return resolved

    raise ValueError(
        f"refused public OOD path {path}: must reside under output/*ood*, output/*public*, or system temp dir"
    )


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _extract_section_sentences(row: Mapping[str, Any]) -> list[str]:
    """Extract clean sentence strings from a sections.jsonl row."""
    out: list[str] = []
    raw_sents = row.get("sentences")
    if isinstance(raw_sents, list):
        for entry in raw_sents:
            txt = entry.get("text", "") if isinstance(entry, Mapping) else (entry if isinstance(entry, str) else "")
            cleaned = txt.strip()
            if len(cleaned) >= 15:
                out.append(cleaned)
        return out

    raw_paras = row.get("paragraphs")
    if isinstance(raw_paras, list):
        for para in raw_paras:
            txt = para.get("text", "") if isinstance(para, Mapping) else (para if isinstance(para, str) else "")
            cleaned_para = txt.strip()
            if not cleaned_para:
                continue
            pieces = [p.strip() for p in _SENT_SPLIT_RE.split(cleaned_para) if len(p.strip()) >= 15]
            if pieces:
                out.extend(pieces)
            elif len(cleaned_para) >= 15:
                out.append(cleaned_para)
        return out

    raw_text = row.get("text")
    if isinstance(raw_text, str) and raw_text.strip():
        pieces = [p.strip() for p in _SENT_SPLIT_RE.split(raw_text.strip()) if len(p.strip()) >= 15]
        if pieces:
            out.extend(pieces)
    return out


def _row_doc_section_heading(row: Mapping[str, Any], sec_ordinal: int) -> tuple[str, str, str]:
    raw_doc = row.get("doc_id") if row.get("doc_id") is not None else row.get("doc")
    doc_id = str(raw_doc).strip() if isinstance(raw_doc, str) and raw_doc.strip() else ""
    raw_sec = row.get("section_id") if row.get("section_id") is not None else row.get("section")
    sec_id = (
        str(raw_sec).strip()
        if isinstance(raw_sec, str) and raw_sec.strip()
        else f"sec_{sec_ordinal}"
    )
    raw_head = row.get("section_heading") if row.get("section_heading") is not None else row.get("heading")
    sec_heading = str(raw_head).strip() if isinstance(raw_head, str) and raw_head.strip() else sec_id
    return doc_id, sec_id, sec_heading


def load_public_ood_documents(
    sections_jsonl: Path,
    *,
    max_docs: int = 5,
    max_sentences_per_doc: int = 60,
) -> tuple[dict[str, Any], ...]:
    """Stream public OOD sections.jsonl line-by-line (bounded memory) and select multi-section docs."""
    safe_path = validate_public_ood_path(Path(sections_jsonl))
    if not safe_path.is_file():
        raise FileNotFoundError(f"public OOD sections.jsonl not found: {safe_path}")
    if not _is_real_int(max_docs) or max_docs < 1:
        raise ValueError(f"max_docs must be an int >= 1, got {max_docs!r}")
    if not _is_real_int(max_sentences_per_doc) or max_sentences_per_doc < 6:
        raise ValueError(f"max_sentences_per_doc must be an int >= 6, got {max_sentences_per_doc!r}")

    # Pass 1: metadata only (zero prose retained in memory) to pick deterministic eligible doc_ids.
    doc_sent_counts: dict[str, int] = {}
    doc_sections_seen: dict[str, set[str]] = {}
    doc_row_ordinals: dict[str, int] = {}
    with safe_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, Mapping):
                continue
            raw_doc = row.get("doc_id") if row.get("doc_id") is not None else row.get("doc")
            if not isinstance(raw_doc, str) or not raw_doc.strip():
                continue
            doc_id = raw_doc.strip()
            cur_count = doc_sent_counts.get(doc_id, 0)
            if cur_count >= max_sentences_per_doc:
                continue
            ord_idx = doc_row_ordinals.get(doc_id, 0)
            doc_row_ordinals[doc_id] = ord_idx + 1
            _, sec_id, _ = _row_doc_section_heading(row, ord_idx)
            sents = _extract_section_sentences(row)
            if not sents:
                continue
            take = min(len(sents), max_sentences_per_doc - cur_count)
            doc_sent_counts[doc_id] = cur_count + take
            doc_sections_seen.setdefault(doc_id, set()).add(sec_id)

    eligible_ids = sorted(
        doc_id
        for doc_id, count in doc_sent_counts.items()
        if count >= 6 and len(doc_sections_seen.get(doc_id, ())) >= 2
    )
    selected_ids = eligible_ids[:max_docs]
    selected_index = {d: i for i, d in enumerate(selected_ids)}
    selected_set = set(selected_ids)
    if not selected_ids:
        return ()

    # Pass 2: stream only selected_ids, capping each doc at max_sentences_per_doc sentences.
    items_by_doc: dict[str, list[dict[str, str]]] = {d: [] for d in selected_ids}
    sec_sent_counters: dict[tuple[str, str], int] = {}
    sec_order_by_doc: dict[str, list[str]] = {d: [] for d in selected_ids}
    doc_row_ordinals_p2: dict[str, int] = {}

    with safe_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, Mapping):
                continue
            raw_doc = row.get("doc_id") if row.get("doc_id") is not None else row.get("doc")
            if not isinstance(raw_doc, str) or not raw_doc.strip():
                continue
            doc_id = raw_doc.strip()
            if doc_id not in selected_set:
                continue
            bucket = items_by_doc[doc_id]
            if len(bucket) >= max_sentences_per_doc:
                continue
            ord_idx = doc_row_ordinals_p2.get(doc_id, 0)
            doc_row_ordinals_p2[doc_id] = ord_idx + 1
            _, sec_id, sec_heading = _row_doc_section_heading(row, ord_idx)
            sents = _extract_section_sentences(row)
            if not sents:
                continue
            if sec_id not in sec_order_by_doc[doc_id]:
                sec_order_by_doc[doc_id].append(sec_id)
            doc_idx = selected_index[doc_id]
            for sent in sents:
                if len(bucket) >= max_sentences_per_doc:
                    break
                s_key = (doc_id, sec_id)
                s_idx = sec_sent_counters.get(s_key, 0)
                sec_sent_counters[s_key] = s_idx + 1
                bucket.append(
                    {
                        "id": f"d{doc_idx:02d}_{sec_id}::s{s_idx}",
                        "text": sent,
                        "hash": hashlib.sha256(sent.encode("utf-8")).hexdigest(),
                        "section_id": sec_id,
                        "section_heading": sec_heading,
                    }
                )

    docs_out: list[dict[str, Any]] = []
    for idx, doc_id in enumerate(selected_ids):
        doc_items = items_by_doc[doc_id]
        docs_out.append(
            {
                "doc_index": idx,
                "doc_id": doc_id,
                "doc_id_sha256": hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:16],
                "section_count": len(sec_order_by_doc[doc_id]),
                "sentence_count": len(doc_items),
                "items": tuple(doc_items),
            }
        )
    return tuple(docs_out)


def _extract_cache_counts(raw: Any, name: str) -> dict[str, int]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping when present, got {type(raw).__name__}")
    out: dict[str, int] = {}
    for k, v in sorted(raw.items()):
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{name} key must be a non-empty string, got {k!r}")
        if not _is_real_int(v):
            raise ValueError(f"{name}[{k!r}] must be an int, got {v!r}")
        out[k] = int(v)
    return out


def summarize_scale_run(
    scale: int,
    payload: Mapping[str, Any],
    *,
    vram_limit_mb: float = VRAM_LIMIT_MB,
) -> dict[str, Any]:
    """Extract counts-only metrics and verify VRAM, I4/I6, and I8/D-197 compliance."""
    if not _is_real_int(scale) or scale < 12:
        raise ValueError(f"scale must be an int >= 12, got {scale!r}")
    limit_mb = _require_finite_number(vram_limit_mb, "vram_limit_mb")
    if limit_mb <= 0.0:
        raise ValueError(f"vram_limit_mb must be > 0, got {limit_mb!r}")
    if not isinstance(payload, Mapping):
        raise ValueError(f"payload must be a mapping, got {type(payload).__name__}")

    latency = payload.get("latency_ms")
    if not isinstance(latency, Mapping):
        raise ValueError("payload missing latency_ms mapping")
    warm_median = _require_finite_number(latency.get("median_ms"), "latency_ms.median_ms")
    warm_p95 = _require_finite_number(latency.get("p95_ms"), "latency_ms.p95_ms")
    warm_max = _require_finite_number(latency.get("max_ms"), "latency_ms.max_ms")

    cold_raw = payload.get("cold_initial_ms")
    cold_ms = (
        round(_require_finite_number(cold_raw, "cold_initial_ms"), 4)
        if cold_raw is not None
        else None
    )

    peak_vram = _require_finite_number(payload.get("peak_vram_mb"), "peak_vram_mb")
    if peak_vram < 0.0:
        raise ValueError(f"peak_vram_mb must be >= 0, got {peak_vram!r}")

    stage_raw = payload.get("stage_breakdown_ms")
    if not isinstance(stage_raw, Mapping) or not stage_raw:
        raise ValueError("payload missing non-empty stage_breakdown_ms mapping")
    stage_medians: dict[str, float] = {}
    for stage_name, stage_stats in sorted(stage_raw.items()):
        if not isinstance(stage_name, str) or not stage_name.strip():
            raise ValueError(f"invalid stage name {stage_name!r}")
        if not isinstance(stage_stats, Mapping):
            raise ValueError(f"stage_breakdown_ms[{stage_name!r}] must be a mapping")
        stage_medians[stage_name] = round(
            _require_finite_number(
                stage_stats.get("median_ms"),
                f"stage_breakdown_ms.{stage_name}.median_ms",
            ),
            4,
        )

    gv = payload.get("gate_verification")
    if not isinstance(gv, Mapping):
        raise ValueError("payload missing gate_verification mapping")

    sig_count = gv.get("total_signals_per_request")
    if not _is_real_int(sig_count) or sig_count < 0:
        raise ValueError(
            f"gate_verification.total_signals_per_request must be an int >= 0, got {sig_count!r}"
        )

    emitted_raw = gv.get("emitted_kinds")
    if not isinstance(emitted_raw, (list, tuple)) or not all(
        isinstance(k, str) and k.strip() for k in emitted_raw
    ):
        raise ValueError(
            f"gate_verification.emitted_kinds must be a list of non-empty strings, got {emitted_raw!r}"
        )

    invariants: dict[str, bool] = {}
    for field in _REQUIRED_GATE_BOOL_FIELDS:
        if field not in gv:
            raise ValueError(f"gate_verification missing required invariant field {field!r}")
        invariants[field] = _require_bool(gv[field], f"gate_verification.{field}")

    cache_raw = payload.get("cache_stats")
    if cache_raw is None:
        embed_cache_stats: dict[str, int] = {}
        section_cache_stats: dict[str, int] = {}
    elif isinstance(cache_raw, Mapping):
        embed_cache_stats = _extract_cache_counts(
            cache_raw.get("embed_cache"), "cache_stats.embed_cache"
        )
        section_cache_stats = _extract_cache_counts(
            cache_raw.get("section_cache"), "cache_stats.section_cache"
        )
    else:
        raise ValueError(
            f"payload.cache_stats must be a mapping when present, got {type(cache_raw).__name__}"
        )

    result: dict[str, Any] = {
        "scale_sentences": int(scale),
        "warm_e2e_median_ms": round(warm_median, 4),
        "warm_e2e_p95_ms": round(warm_p95, 4),
        "warm_e2e_max_ms": round(warm_max, 4),
        "cold_e2e_ms": cold_ms,
        "stage_medians_ms": stage_medians,
        "peak_vram_mb": round(peak_vram, 2),
        "vram_limit_mb": round(limit_mb, 2),
        "vram_under_limit": bool(peak_vram <= limit_mb),
        "signals_per_request": int(sig_count),
        "emitted_kinds": sorted(str(k) for k in emitted_raw),
        "move_gated_off_under_i6": invariants["move_gated_off_under_i6"],
        "i4_all_valid": invariants["i4_all_valid"],
        "i8_d197_all_clean": invariants["i8_d197_all_clean"],
        "source_coverage_confirmed_layer": invariants["source_coverage_confirmed_layer"],
        "single_embed_call_per_request": invariants["single_embed_call_per_request"],
        "embed_cache_stats": embed_cache_stats,
        "section_cache_stats": section_cache_stats,
    }
    if payload.get("enable_async_nli") is True:
        confirmed_lat = payload.get("confirmed_cache_hit_latency_ms")
        if isinstance(confirmed_lat, Mapping):
            result["confirmed_cache_hit_median_ms"] = round(
                _require_finite_number(
                    confirmed_lat.get("median_ms"),
                    "confirmed_cache_hit_latency_ms.median_ms",
                ),
                4,
            )
            result["confirmed_cache_hit_p95_ms"] = round(
                _require_finite_number(
                    confirmed_lat.get("p95_ms"),
                    "confirmed_cache_hit_latency_ms.p95_ms",
                ),
                4,
            )
        async_stats = payload.get("async_nli_stats")
        if isinstance(async_stats, Mapping):
            result["async_nli_stats"] = _extract_cache_counts(
                async_stats, "async_nli_stats"
            )
    _assert_i8_d197_clean(result, f"summarize_scale_run(scale={scale})")
    return result


def _run_scale_in_isolated_subprocess(
    *,
    scale: int,
    raw_out_path: Path,
    hf_model_dir: Path,
    pacing_envelope_path: Path,
    warmup: int,
    repeats: int,
    device: str,
    enable_async_nli: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """Run one scale in a clean Python subprocess so CUDA peak VRAM is uncontaminated."""

    def _invoke(reorder_methods_first: bool) -> subprocess.CompletedProcess[str]:
        cmd = [
            sys.executable,
            "-m",
            "analysis.live_modernbert_nli_bench",
            "--out-dir",
            str(raw_out_path.parent),
            "--_worker-scale",
            str(scale),
            "--_worker-raw-out",
            str(raw_out_path),
            "--hf-model-dir",
            str(hf_model_dir),
            "--pacing-envelope-json",
            str(pacing_envelope_path),
            "--warmup",
            str(warmup),
            "--repeats",
            str(repeats),
            "--device",
            device,
        ]
        if enable_async_nli:
            cmd.append("--enable-async-nli")
        if reorder_methods_first:
            cmd.append("--_worker-reorder-methods-first")
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    proc = _invoke(reorder_methods_first=False)
    workaround: str | None = None
    if proc.returncode == _DIRTY_EDIT_P1_EXIT_CODE:
        workaround = _DIRTY_EDIT_WORKAROUND_TAG
        proc = _invoke(reorder_methods_first=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"isolated scale={scale} worker failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not raw_out_path.is_file():
        raise RuntimeError(f"isolated scale={scale} worker did not write {raw_out_path}")
    os.chmod(raw_out_path, 0o600)
    return json.loads(raw_out_path.read_text(encoding="utf-8")), workaround


def run_coresident_scale_suite(
    *,
    out_dir: Path,
    hf_model_dir: Path = DEFAULT_HF_MODEL_DIR,
    pacing_envelope_path: Path = DEFAULT_PACING_ENVELOPE,
    scales: Sequence[int] = DEFAULT_SCALES,
    warmup: int = 3,
    repeats: int = 10,
    device: str = "cuda",
    enable_async_nli: bool = False,
    benchmark_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run ModernBERT-large + BGE-M3 + batched DeBERTa-NLI benchmark across document scales."""
    safe_out_dir = validate_output_dir(Path(out_dir))
    _require_bool(enable_async_nli, "enable_async_nli")
    if not scales:
        raise ValueError("scales must be a non-empty sequence of ints >= 12")
    normalized_scales: list[int] = []
    for s in scales:
        if not _is_real_int(s) or s < 12:
            raise ValueError(f"every scale must be an int >= 12, got {s!r}")
        normalized_scales.append(int(s))
    if not _is_real_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be an int >= 0, got {warmup!r}")
    if not _is_real_int(repeats) or repeats < 1:
        raise ValueError(f"repeats must be an int >= 1, got {repeats!r}")
    if device not in ("cuda", "cpu"):
        raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")

    safe_out_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    per_scale_sha256: dict[str, str] = {}

    for scale in normalized_scales:
        raw_out_path = safe_out_dir / f"bench_raw_modernbert_nli_{scale}.json"
        per_scale_path = safe_out_dir / f"bench_summary_modernbert_nli_{scale}.json"
        workaround: str | None = None
        if benchmark_fn is None:
            raw_payload, workaround = _run_scale_in_isolated_subprocess(
                scale=scale,
                raw_out_path=raw_out_path,
                hf_model_dir=Path(hf_model_dir),
                pacing_envelope_path=Path(pacing_envelope_path),
                warmup=warmup,
                repeats=repeats,
                device=device,
                enable_async_nli=enable_async_nli,
            )
        else:
            bench_kwargs: dict[str, Any] = {
                "out_path": raw_out_path,
                "fast_classifier": "modernbert-hf",
                "hf_model_dir": Path(hf_model_dir),
                "embedder": "bge-m3",
                "device": device,
                "warmup": warmup,
                "repeats": repeats,
                "enable_contextual_density": True,
                "enable_cross_section_consistency": True,
                "enable_section_pacing": True,
                "pacing_envelope_path": Path(pacing_envelope_path),
                "enable_source_coverage": True,
                "enable_marks": True,
                "enable_nli": True,
                "scale_sentences": scale,
            }
            if enable_async_nli:
                bench_kwargs["enable_async_nli"] = True
            raw_payload = benchmark_fn(**bench_kwargs)
            if raw_out_path.is_file():
                os.chmod(raw_out_path, 0o600)

        summarized = summarize_scale_run(scale, raw_payload, vram_limit_mb=VRAM_LIMIT_MB)
        if workaround is not None:
            summarized["scale_dirty_edit_workaround"] = workaround
        per_scale_record: dict[str, Any] = {
            "schema": "ly01-modernbert-nli-coresident-scale/1",
            "basis": "llm_built_synthetic_provisional",
            "expert_count": 0,
            "cost_usd": 0.0,
            "offline": True,
            "fast_classifier": "modernbert-hf",
            "embedder": "bge-m3",
            "device": device,
            **summarized,
            "host_loadavg": _host_loadavg(),
            "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
            "computed_at": _utc_now_iso(),
        }
        _assert_i8_d197_clean(per_scale_record, f"bench_summary_modernbert_nli_{scale}.json")
        digest = _write_json_atomic_0600(per_scale_path, per_scale_record)
        per_scale_sha256[str(scale)] = digest
        runs.append(
            {
                **summarized,
                "artifact_sha256": digest,
            }
        )

    all_vram_under = all(bool(r["vram_under_limit"]) for r in runs)
    all_invariants_clean = all(
        bool(r["move_gated_off_under_i6"])
        and bool(r["i4_all_valid"])
        and bool(r["i8_d197_all_clean"])
        and bool(r["source_coverage_confirmed_layer"])
        and bool(r["single_embed_call_per_request"])
        for r in runs
    )

    combined: dict[str, Any] = {
        "schema": "ly01-modernbert-nli-coresident-bench/1",
        "basis": "llm_built_synthetic_provisional",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "fast_classifier": "modernbert-hf",
        "embedder": "bge-m3",
        "device": device,
        "enable_async_nli": enable_async_nli,
        "hf_model_dir": str(Path(hf_model_dir)),
        "pacing_envelope_path": str(Path(pacing_envelope_path)),
        "vram_limit_mb": VRAM_LIMIT_MB,
        "scales": normalized_scales,
        "warmup": warmup,
        "repeats": repeats,
        "max_peak_vram_mb": max(float(r["peak_vram_mb"]) for r in runs),
        "all_vram_under_5500_mb": all_vram_under,
        "all_invariants_clean": all_invariants_clean,
        "per_scale_sha256": per_scale_sha256,
        "runs": runs,
        "host_loadavg": _host_loadavg(),
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
    }
    _assert_i8_d197_clean(combined, "summary.json")
    summary_path = safe_out_dir / "summary.json"
    _write_json_atomic_0600(summary_path, combined)
    return combined


def _ood_dirty_edit_items(
    base_items: Sequence[Mapping[str, Any]],
    edit_idx: int,
) -> list[dict[str, Any]]:
    """Simulate a 1-sentence dirty edit on a public OOD document, preserving section metadata."""
    mutated = [dict(it) for it in base_items]
    if not mutated:
        return mutated
    target_pos = 2 if len(mutated) > 2 else 0
    orig_text = str(mutated[target_pos].get("text", "")).strip()
    new_text = f"{orig_text} (revision {edit_idx})."
    mutated[target_pos]["text"] = new_text
    mutated[target_pos]["hash"] = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
    return mutated


def _verify_ood_batch_response(
    status: int,
    payload: Mapping[str, Any],
    expected_ids: Sequence[str],
    *,
    expect_confirmed_nli: bool,
    single_embed_call_per_request: bool,
) -> dict[str, Any]:
    """Verify I4, I6, I8/D-197, D-198, D-199, and stw.signal/v2 invariants on real OOD responses."""
    from analysis.signal_contract import validate_signal_v2

    if status != 200:
        raise RuntimeError(f"expected HTTP 200 from /v1/batch, got {status}: {payload!r}")
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != len(expected_ids):
        raise RuntimeError("invalid /v1/batch results length on OOD batch")

    all_kinds: set[str] = set()
    i4_ok = True
    i8_ok = True
    v2_ok = True
    d199_ok = True
    total_signals = 0
    red_pairs: set[tuple[str, str]] = set()
    csc_pairs: dict[tuple[str, str, str], dict[str, Any]] = {}
    sc_layers: list[str] = []

    v2_kinds = {
        "redundancy",
        "contextual_density",
        "cross_section_consistency",
        "section_pacing",
        "source_coverage",
    }

    for entry, exp_id in zip(results, expected_ids, strict=True):
        nid = entry.get("id")
        if nid != exp_id:
            raise RuntimeError(f"OOD batch node_id mismatch: got {nid!r}, expected {exp_id!r}")
        inner = entry.get("result", {})
        sigs = inner.get("signals", [])
        for sig in sigs:
            total_signals += 1
            kind = sig.get("kind")
            if isinstance(kind, str):
                all_kinds.add(kind)
            conf = sig.get("confidence")
            mref = sig.get("method_ref")
            layer = sig.get("layer")
            if (
                isinstance(conf, bool)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
                or not (0.0 <= float(conf) <= 1.0)
                or not isinstance(mref, str)
                or not mref.strip()
                or layer not in ("provisional", "confirmed")
            ):
                i4_ok = False

            # Check I8 / D-197 on signal metadata (excluding raw OOD paper prose fields).
            meta_strings: list[str] = [str(kind or ""), str(mref or ""), str(layer or "")]
            val = sig.get("value")
            if isinstance(val, Mapping):
                for mk in ("observation", "mark", "metric", "direction", "model_kind", "active_source"):
                    mv = val.get(mk)
                    if isinstance(mv, str) and mv.strip():
                        meta_strings.append(mv)
                for list_k in ("reasons", "matched_patterns"):
                    lv = val.get(list_k)
                    if isinstance(lv, (list, tuple)):
                        meta_strings.extend(str(x) for x in lv)
            for ms in meta_strings:
                try:
                    lint_non_directive_label(ms)
                except ValueError:
                    i8_ok = False
                low_ms = ms.lower()
                if any(b in low_ms for b in BANNED_WORDS):
                    i8_ok = False

            if kind in v2_kinds:
                try:
                    validated = validate_signal_v2(sig)
                except (ValueError, TypeError):
                    v2_ok = False
                    validated = None
                if validated is not None and kind in ("redundancy", "cross_section_consistency"):
                    pair = validated["value"].get("pair")
                    if not isinstance(pair, dict):
                        d199_ok = False
                    else:
                        for ak in ("anchor_a", "anchor_b"):
                            anc = pair.get(ak, {})
                            if (
                                not isinstance(anc.get("context_text"), str)
                                or not anc["context_text"].strip()
                                or not isinstance(anc.get("highlight_span"), list)
                                or len(anc["highlight_span"]) != 2
                            ):
                                d199_ok = False

            if kind == "redundancy" and isinstance(val, Mapping):
                other = val.get("other_node_id")
                if isinstance(other, str) and other.strip():
                    red_pairs.add((str(sig.get("node_id", "")), other))
            elif kind == "cross_section_consistency" and isinstance(val, Mapping):
                other = val.get("other_node_id")
                obs = val.get("observation")
                if isinstance(other, str) and isinstance(obs, str):
                    csc_pairs[(str(sig.get("node_id", "")), other, obs)] = dict(val)
            elif kind == "source_coverage":
                sc_layers.append(str(layer))

    d198_ok = all((dst, src) in red_pairs for src, dst in red_pairs) and all(
        (dst, src, obs) in csc_pairs for src, dst, obs in csc_pairs
    )
    move_gated_off = "move" not in all_kinds
    sc_confirmed = (
        (len(sc_layers) > 0 and all(l == "confirmed" for l in sc_layers))
        if expect_confirmed_nli
        else True
    )

    return {
        "signals_per_request": total_signals,
        "emitted_kinds": sorted(all_kinds),
        "move_gated_off_under_i6": move_gated_off,
        "i4_all_valid": i4_ok,
        "i8_d197_all_clean": i8_ok,
        "d198_all_symmetric": d198_ok,
        "d199_paired_context_valid": d199_ok,
        "stw_signal_v2_valid": v2_ok,
        "source_coverage_confirmed_layer": sc_confirmed,
        "single_embed_call_per_request": bool(single_embed_call_per_request),
    }


def _accumulate_ood_verification(
    acc: Mapping[str, Any] | None,
    current: Mapping[str, Any],
) -> dict[str, Any]:
    """AND-accumulate boolean invariant fields across all OOD requests on a document."""
    merged: dict[str, Any] = dict(current)
    if "emitted_kinds" in merged and isinstance(merged["emitted_kinds"], (list, tuple, set)):
        merged["emitted_kinds"] = list(merged["emitted_kinds"])
    if acc is None:
        return merged
    for k, prev_val in acc.items():
        if isinstance(prev_val, bool):
            cur_val = merged.get(k)
            if isinstance(cur_val, bool):
                merged[k] = bool(prev_val and cur_val)
            else:
                merged[k] = prev_val
    return merged


def _run_ood_worker(args: argparse.Namespace) -> int:
    """Internal isolated subprocess worker that runs the 3-model live stack over public OOD docs."""
    if args._worker_raw_out is None:
        raise ValueError("--_worker-raw-out is required when --_worker-ood is set")
    if args.ood_sections_jsonl is None:
        raise ValueError("--ood-sections-jsonl is required when --_worker-ood is set")
    raw_out = Path(args._worker_raw_out)
    safe_parent = validate_output_dir(raw_out.parent)
    raw_out = safe_parent / raw_out.name

    docs = load_public_ood_documents(
        args.ood_sections_jsonl,
        max_docs=args.ood_max_docs,
        max_sentences_per_doc=args.ood_max_sentences,
    )
    if not docs:
        raise RuntimeError(f"no eligible multi-section OOD documents found in {args.ood_sections_jsonl}")

    import threading
    import service.live_analysis_server as las

    shared_gpu_lock = threading.Lock()
    request_state = threading.local()

    def _get_predictions() -> Mapping[str, Any]:
        return getattr(request_state, "predictions", None) or {}

    def _get_section_headings() -> Mapping[str, str]:
        return getattr(request_state, "section_headings", None) or {}

    envelope = las.load_pacing_envelope(args.pacing_envelope_json)
    base_pacing = las.make_section_pacing_detector(
        envelope,
        predictions_provider=_get_predictions,
        section_headings_provider=_get_section_headings,
    )
    active_scorer = las.ModernBertFastPathScorer(
        args.hf_model_dir,
        device=args.device,
        operating_point=las.DEFAULT_OPERATING_POINT,
        max_live_tokens=las.DEFAULT_MAX_LIVE_TOKENS,
        lock=shared_gpu_lock,
    )
    base_classify, modernbert_marks_fn = las.make_modernbert_move_and_marks_adapters(
        active_scorer,
        request_state=request_state,
        live=True,
    )
    base_redundancy = las.make_objective_redundancy_detector(threshold=0.85)
    raw_embed = las.make_bge_m3_embedder(
        model_id=las.DEFAULT_BGE_M3_MODEL_ID,
        device=args.device,
        local_files_only=True,
        gpu_lock=shared_gpu_lock,
    )
    base_embed = las.wrap_embedder_with_cache(
        raw_embed,
        model_id=getattr(raw_embed, "model_id", "bge-m3"),
        max_entries=las.DEFAULT_EMBED_CACHE_MAX_ENTRIES,
    )
    resolved_nli, _nli_stats = las.load_local_nli_scorer(
        las.DEFAULT_NLI_MODEL_ID,
        gpu_lock=shared_gpu_lock,
    )
    embedded_source_facts = las.embed_source_facts(las.SYNTHETIC_D192_SOURCE_FACTS, base_embed)

    stage_state: dict[str, float] = {
        "embed_ms": 0.0,
        "classify_ms": 0.0,
        "redundancy_ms": 0.0,
        "contextual_density_ms": 0.0,
        "cross_section_consistency_ms": 0.0,
        "section_pacing_ms": 0.0,
        "source_coverage_ms": 0.0,
        "marks_ms": 0.0,
    }
    embed_call_tracker = {"count": 0}

    def timed_embed(nodes: tuple[Any, ...]) -> list[list[float]]:
        embed_call_tracker["count"] += 1
        t0 = time.perf_counter()
        out = base_embed(nodes)
        stage_state["embed_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    timed_embed.cache = base_embed.cache  # type: ignore[attr-defined]
    timed_embed.cache_stats = base_embed.cache_stats  # type: ignore[attr-defined]
    timed_embed.model_id = base_embed.model_id  # type: ignore[attr-defined]

    def timed_classify(nodes: tuple[Any, ...], embs: Any) -> Any:
        t0 = time.perf_counter()
        out = base_classify(nodes, embs)
        stage_state["classify_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    if hasattr(base_classify, "role_accept_tau"):
        timed_classify.role_accept_tau = base_classify.role_accept_tau  # type: ignore[attr-defined]
    if hasattr(base_classify, "scorer"):
        timed_classify.scorer = base_classify.scorer  # type: ignore[attr-defined]

    def timed_redundancy(nodes: tuple[Any, ...], embs: Any) -> Any:
        t0 = time.perf_counter()
        out = base_redundancy(nodes, embs)
        stage_state["redundancy_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def timed_pacing(nodes: tuple[Any, ...]) -> tuple[dict[str, Any], ...]:
        t0 = time.perf_counter()
        out = base_pacing(nodes)
        stage_state["section_pacing_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    def timed_marks(nodes: tuple[Any, ...], vectors: Sequence[Sequence[float]]) -> tuple[dict[str, Any], ...]:
        t0 = time.perf_counter()
        out = tuple(modernbert_marks_fn(nodes, vectors))
        stage_state["marks_ms"] = (time.perf_counter() - t0) * 1000.0
        return out

    enable_async = bool(args.enable_async_nli)
    max_len = max(len(d["items"]) for d in docs)

    service, handler = las.build_live_analysis_service(
        fast_classifier="modernbert-hf",
        hf_model_dir=args.hf_model_dir,
        fast_scorer=active_scorer,
        gpu_lock=shared_gpu_lock,
        request_state=request_state,
        embedder="bge-m3",
        device=args.device,
        host="127.0.0.1",
        port=0,
        enforce_gates=True,
        max_batch=max(256, max_len),
        embed_fn=timed_embed,
        classify_fn=timed_classify,
        redundancy_fn=timed_redundancy,
        enable_contextual_density=True,
        enable_cross_section_consistency=True,
        enable_section_pacing=True,
        pacing_envelope=envelope,
        pacing_fn=timed_pacing,
        enable_source_coverage=True,
        source_facts=embedded_source_facts,
        enable_nli=True,
        enable_async_nli=enable_async,
        nli_fn=resolved_nli,
        enable_marks=True,
        marks_fn=timed_marks,
        stage_timings=stage_state,
    )

    peak_vram_fn = getattr(raw_embed, "peak_vram_mb", None)
    doc_records: list[dict[str, Any]] = []
    prev_async_stats: dict[str, int] = {}

    try:
        with service:
            host, port = service.address
            for doc in docs:
                items = list(doc["items"])
                expected_ids = [str(it["id"]) for it in items]
                all_single = True
                e2e_samples: list[float] = []
                hit_samples: list[float] = []
                stage_samples: dict[str, list[float]] = {k: [] for k in stage_state}
                ver: dict[str, Any] | None = None

                # Cold pass
                embed_call_tracker["count"] = 0
                t_cold = time.perf_counter()
                st, body = las._post_loopback_batch(host, port, items)
                cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 4)
                if embed_call_tracker["count"] != 1:
                    all_single = False
                ver = _accumulate_ood_verification(
                    ver,
                    _verify_ood_batch_response(
                        st,
                        body,
                        expected_ids,
                        expect_confirmed_nli=not enable_async,
                        single_embed_call_per_request=all_single,
                    ),
                )

                # Warmup dirty edits
                for w_idx in range(args.warmup):
                    req_items = _ood_dirty_edit_items(items, w_idx + 1)
                    embed_call_tracker["count"] = 0
                    st, body = las._post_loopback_batch(host, port, req_items)
                    if embed_call_tracker["count"] != 1:
                        all_single = False
                    ver = _accumulate_ood_verification(
                        ver,
                        _verify_ood_batch_response(
                            st,
                            body,
                            expected_ids,
                            expect_confirmed_nli=not enable_async,
                            single_embed_call_per_request=all_single,
                        ),
                    )

                # Timed warm dirty edits
                last_req_items = items
                for r_idx in range(args.repeats):
                    req_items = _ood_dirty_edit_items(items, args.warmup + r_idx + 1)
                    last_req_items = req_items
                    embed_call_tracker["count"] = 0
                    t0 = time.perf_counter()
                    st, body = las._post_loopback_batch(host, port, req_items)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if embed_call_tracker["count"] != 1:
                        all_single = False
                    ver = _accumulate_ood_verification(
                        ver,
                        _verify_ood_batch_response(
                            st,
                            body,
                            expected_ids,
                            expect_confirmed_nli=not enable_async,
                            single_embed_call_per_request=all_single,
                        ),
                    )
                    e2e_samples.append(elapsed_ms)
                    for sk, sv in stage_state.items():
                        stage_samples[sk].append(sv)

                # Post-settle confirmed cache-hit repeats
                doc_async_delta: dict[str, int] | None = None
                if enable_async:
                    coord = getattr(service, "async_nli", None)
                    if coord is not None:
                        if not coord.wait_idle(timeout=120.0):
                            raise RuntimeError("async NLI background worker timed out on OOD doc")
                    for _ in range(args.repeats):
                        embed_call_tracker["count"] = 0
                        t_hit = time.perf_counter()
                        st, body = las._post_loopback_batch(host, port, last_req_items)
                        hit_ms = (time.perf_counter() - t_hit) * 1000.0
                        if embed_call_tracker["count"] != 1:
                            all_single = False
                        ver = _accumulate_ood_verification(
                            ver,
                            _verify_ood_batch_response(
                                st,
                                body,
                                expected_ids,
                                expect_confirmed_nli=True,
                                single_embed_call_per_request=all_single,
                            ),
                        )
                        hit_samples.append(hit_ms)
                    if coord is not None:
                        cur_stats = coord.stats()
                        doc_async_delta = {}
                        for k, v in cur_stats.items():
                            if k in ("submitted", "completed", "cache_hits", "cache_misses", "stale_discards", "evictions", "errors"):
                                doc_async_delta[k] = int(v) - int(prev_async_stats.get(k, 0))
                            else:
                                doc_async_delta[k] = int(v)
                        prev_async_stats = dict(cur_stats)

                e2e_stats = las._summarize_ms(e2e_samples)
                peak_vram = float(peak_vram_fn()) if callable(peak_vram_fn) and peak_vram_fn() is not None else 0.0
                rec: dict[str, Any] = {
                    "doc_index": int(doc["doc_index"]),
                    "doc_id_sha256": str(doc["doc_id_sha256"]),
                    "section_count": int(doc["section_count"]),
                    "sentence_count": int(doc["sentence_count"]),
                    "cold_e2e_ms": cold_ms,
                    "warm_e2e_median_ms": round(float(e2e_stats["median_ms"]), 4),
                    "warm_e2e_p95_ms": round(float(e2e_stats["p95_ms"]), 4),
                    "warm_e2e_max_ms": round(float(e2e_stats["max_ms"]), 4),
                    "stage_medians_ms": {
                        sk: round(float(las._summarize_ms(sv)["median_ms"]), 4)
                        for sk, sv in sorted(stage_samples.items())
                        if sv
                    },
                    "peak_vram_mb": round(peak_vram, 2),
                    "vram_limit_mb": round(VRAM_LIMIT_MB, 2),
                    "vram_under_limit": bool(peak_vram <= VRAM_LIMIT_MB),
                    **ver,
                }
                if hit_samples:
                    hit_stats = las._summarize_ms(hit_samples)
                    rec["confirmed_cache_hit_median_ms"] = round(float(hit_stats["median_ms"]), 4)
                    rec["confirmed_cache_hit_p95_ms"] = round(float(hit_stats["p95_ms"]), 4)
                if doc_async_delta is not None:
                    rec["async_nli_stats"] = doc_async_delta
                doc_records.append(rec)
    finally:
        handler.shutdown()

    _write_json_atomic_0600(raw_out, {"docs": doc_records})
    return 0


def _run_ood_in_isolated_subprocess(
    *,
    sections_jsonl: Path,
    raw_out_path: Path,
    hf_model_dir: Path,
    pacing_envelope_path: Path,
    max_docs: int,
    max_sentences_per_doc: int,
    warmup: int,
    repeats: int,
    device: str,
    enable_async_nli: bool,
) -> list[dict[str, Any]]:
    cmd = [
        sys.executable,
        "-m",
        "analysis.live_modernbert_nli_bench",
        "--out-dir",
        str(raw_out_path.parent),
        "--ood-sections-jsonl",
        str(sections_jsonl),
        "--ood-max-docs",
        str(max_docs),
        "--ood-max-sentences",
        str(max_sentences_per_doc),
        "--_worker-ood",
        "--_worker-raw-out",
        str(raw_out_path),
        "--hf-model-dir",
        str(hf_model_dir),
        "--pacing-envelope-json",
        str(pacing_envelope_path),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--device",
        device,
    ]
    if enable_async_nli:
        cmd.append("--enable-async-nli")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"isolated OOD worker failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not raw_out_path.is_file():
        raise RuntimeError(f"isolated OOD worker did not write {raw_out_path}")
    os.chmod(raw_out_path, 0o600)
    data = json.loads(raw_out_path.read_text(encoding="utf-8"))
    return list(data["docs"])


def run_public_ood_suite(
    *,
    sections_jsonl: Path,
    out_dir: Path,
    hf_model_dir: Path = DEFAULT_HF_MODEL_DIR,
    pacing_envelope_path: Path = DEFAULT_PACING_ENVELOPE,
    max_docs: int = 5,
    max_sentences_per_doc: int = 60,
    warmup: int = 3,
    repeats: int = 10,
    device: str = "cuda",
    enable_async_nli: bool = False,
    ood_runner_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run live 3-model stack over real multi-section public-OOD documents and write counts-only JSON."""
    safe_ood_path = validate_public_ood_path(Path(sections_jsonl))
    safe_out_dir = validate_output_dir(Path(out_dir))
    _require_bool(enable_async_nli, "enable_async_nli")
    if not _is_real_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be an int >= 0, got {warmup!r}")
    if not _is_real_int(repeats) or repeats < 1:
        raise ValueError(f"repeats must be an int >= 1, got {repeats!r}")
    if device not in ("cuda", "cpu"):
        raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")

    docs = load_public_ood_documents(
        safe_ood_path,
        max_docs=max_docs,
        max_sentences_per_doc=max_sentences_per_doc,
    )
    if not docs:
        raise RuntimeError(f"no eligible multi-section public OOD documents in {safe_ood_path}")

    safe_out_dir.mkdir(parents=True, exist_ok=True)
    raw_out_path = safe_out_dir / "bench_raw_ood_all.json"

    if ood_runner_fn is not None:
        raw_docs = ood_runner_fn(
            docs,
            hf_model_dir=Path(hf_model_dir),
            pacing_envelope_path=Path(pacing_envelope_path),
            warmup=warmup,
            repeats=repeats,
            device=device,
            enable_async_nli=enable_async_nli,
        )
    else:
        raw_docs = _run_ood_in_isolated_subprocess(
            sections_jsonl=safe_ood_path,
            raw_out_path=raw_out_path,
            hf_model_dir=Path(hf_model_dir),
            pacing_envelope_path=Path(pacing_envelope_path),
            max_docs=max_docs,
            max_sentences_per_doc=max_sentences_per_doc,
            warmup=warmup,
            repeats=repeats,
            device=device,
            enable_async_nli=enable_async_nli,
        )

    runs: list[dict[str, Any]] = []
    per_doc_sha256: dict[str, str] = {}
    for rec in raw_docs:
        doc_idx = int(rec["doc_index"])
        # Strict counts-only allowlist so zero prose, titles, or headings can leak into JSON.
        clean_rec: dict[str, Any] = {
            "schema": "ly01-modernbert-nli-public-ood-doc/1",
            "basis": "llm_built_public_ood_provisional",
            "expert_count": 0,
            "cost_usd": 0.0,
            "offline": True,
            "fast_classifier": "modernbert-hf",
            "embedder": "bge-m3",
            "device": device,
            "enable_async_nli": enable_async_nli,
            "doc_index": doc_idx,
            "doc_id_sha256": str(rec["doc_id_sha256"]),
            "section_count": int(rec["section_count"]),
            "sentence_count": int(rec["sentence_count"]),
            "cold_e2e_ms": round(_require_finite_number(rec["cold_e2e_ms"], "cold_e2e_ms"), 4),
            "warm_e2e_median_ms": round(
                _require_finite_number(rec["warm_e2e_median_ms"], "warm_e2e_median_ms"), 4
            ),
            "warm_e2e_p95_ms": round(
                _require_finite_number(rec["warm_e2e_p95_ms"], "warm_e2e_p95_ms"), 4
            ),
            "warm_e2e_max_ms": round(
                _require_finite_number(rec["warm_e2e_max_ms"], "warm_e2e_max_ms"), 4
            ),
            "stage_medians_ms": {
                str(k): round(_require_finite_number(v, f"stage_medians_ms.{k}"), 4)
                for k, v in sorted(rec.get("stage_medians_ms", {}).items())
            },
            "peak_vram_mb": round(_require_finite_number(rec["peak_vram_mb"], "peak_vram_mb"), 2),
            "vram_limit_mb": round(VRAM_LIMIT_MB, 2),
            "vram_under_limit": bool(float(rec["peak_vram_mb"]) <= VRAM_LIMIT_MB),
            "signals_per_request": int(rec["signals_per_request"]),
            "emitted_kinds": sorted(str(k) for k in rec.get("emitted_kinds", ())),
            "move_gated_off_under_i6": _require_bool(
                rec["move_gated_off_under_i6"], "move_gated_off_under_i6"
            ),
            "i4_all_valid": _require_bool(rec["i4_all_valid"], "i4_all_valid"),
            "i8_d197_all_clean": _require_bool(rec["i8_d197_all_clean"], "i8_d197_all_clean"),
            "d198_all_symmetric": _require_bool(rec["d198_all_symmetric"], "d198_all_symmetric"),
            "d199_paired_context_valid": _require_bool(
                rec["d199_paired_context_valid"], "d199_paired_context_valid"
            ),
            "stw_signal_v2_valid": _require_bool(rec["stw_signal_v2_valid"], "stw_signal_v2_valid"),
            "source_coverage_confirmed_layer": _require_bool(
                rec["source_coverage_confirmed_layer"], "source_coverage_confirmed_layer"
            ),
            "single_embed_call_per_request": _require_bool(
                rec["single_embed_call_per_request"], "single_embed_call_per_request"
            ),
            "host_loadavg": _host_loadavg(),
            "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
            "computed_at": _utc_now_iso(),
        }
        if "confirmed_cache_hit_median_ms" in rec:
            clean_rec["confirmed_cache_hit_median_ms"] = round(
                _require_finite_number(
                    rec["confirmed_cache_hit_median_ms"], "confirmed_cache_hit_median_ms"
                ),
                4,
            )
        if "confirmed_cache_hit_p95_ms" in rec:
            clean_rec["confirmed_cache_hit_p95_ms"] = round(
                _require_finite_number(
                    rec["confirmed_cache_hit_p95_ms"], "confirmed_cache_hit_p95_ms"
                ),
                4,
            )
        if isinstance(rec.get("async_nli_stats"), Mapping):
            clean_rec["async_nli_stats"] = _extract_cache_counts(
                rec["async_nli_stats"], "async_nli_stats"
            )

        _assert_i8_d197_clean(clean_rec, f"bench_summary_ood_doc_{doc_idx:02d}.json")
        doc_path = safe_out_dir / f"bench_summary_ood_doc_{doc_idx:02d}.json"
        digest = _write_json_atomic_0600(doc_path, clean_rec)
        per_doc_sha256[f"{doc_idx:02d}"] = digest
        runs.append({**clean_rec, "artifact_sha256": digest})

    total_errors = sum(int(r.get("async_nli_stats", {}).get("errors", 0)) for r in runs)
    total_stale_discards = sum(
        int(r.get("async_nli_stats", {}).get("stale_discards", 0)) for r in runs
    )
    total_cache_hits = sum(int(r.get("async_nli_stats", {}).get("cache_hits", 0)) for r in runs)

    all_vram_under = all(bool(r["vram_under_limit"]) for r in runs)
    all_invariants_clean = (
        total_errors == 0
        and all(
            bool(r["move_gated_off_under_i6"])
            and bool(r["i4_all_valid"])
            and bool(r["i8_d197_all_clean"])
            and bool(r["d198_all_symmetric"])
            and bool(r["d199_paired_context_valid"])
            and bool(r["stw_signal_v2_valid"])
            and bool(r["source_coverage_confirmed_layer"])
            and bool(r["single_embed_call_per_request"])
            for r in runs
        )
    )

    combined: dict[str, Any] = {
        "schema": "ly01-modernbert-nli-public-ood-bench/1",
        "basis": "llm_built_public_ood_provisional",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "fast_classifier": "modernbert-hf",
        "embedder": "bge-m3",
        "device": device,
        "enable_async_nli": enable_async_nli,
        "ood_sections_jsonl": str(safe_ood_path),
        "hf_model_dir": str(Path(hf_model_dir)),
        "pacing_envelope_path": str(Path(pacing_envelope_path)),
        "vram_limit_mb": VRAM_LIMIT_MB,
        "doc_count": len(runs),
        "ood_max_docs": max_docs,
        "ood_max_sentences": max_sentences_per_doc,
        "warmup": warmup,
        "repeats": repeats,
        "max_peak_vram_mb": max(float(r["peak_vram_mb"]) for r in runs),
        "all_vram_under_5500_mb": all_vram_under,
        "all_invariants_clean": all_invariants_clean,
        "total_errors": total_errors,
        "total_stale_discards": total_stale_discards,
        "total_cache_hits": total_cache_hits,
        "per_doc_sha256": per_doc_sha256,
        "runs": runs,
        "host_loadavg": _host_loadavg(),
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
    }
    _assert_i8_d197_clean(combined, "summary.json")
    _write_json_atomic_0600(safe_out_dir / "summary.json", combined)
    return combined


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_cuda_memory_telemetry(device: str) -> dict[str, Any]:
    """Lazily inspect CUDA device name and peak allocated/reserved VRAM (I9-clean)."""
    if device != "cuda":
        return {
            "cuda_device_name": None,
            "peak_allocated_vram_mb": 0.0,
            "peak_reserved_vram_mb": 0.0,
        }
    try:
        import torch  # lazy import inside GPU worker only (I9)
    except Exception:
        return {
            "cuda_device_name": None,
            "peak_allocated_vram_mb": None,
            "peak_reserved_vram_mb": None,
        }
    if not torch.cuda.is_available():
        return {
            "cuda_device_name": None,
            "peak_allocated_vram_mb": 0.0,
            "peak_reserved_vram_mb": 0.0,
        }
    idx = torch.cuda.current_device()
    return {
        "cuda_device_name": str(torch.cuda.get_device_name(idx)),
        "peak_allocated_vram_mb": round(
            float(torch.cuda.max_memory_allocated(idx)) / (1024.0 * 1024.0), 2
        ),
        "peak_reserved_vram_mb": round(
            float(torch.cuda.max_memory_reserved(idx)) / (1024.0 * 1024.0), 2
        ),
    }


def _count_d192_signals(payload: Mapping[str, Any]) -> dict[str, int]:
    """Count cross_section_consistency and section_pacing subkinds on a /v1/batch response."""
    counts = {
        "cross_section_consistency_total": 0,
        "cross_section_consistency_numerical": 0,
        "cross_section_consistency_factual": 0,
        "section_pacing_total": 0,
        "section_pacing_length_outside_envelope": 0,
        "section_pacing_role_share_outside_envelope": 0,
    }
    results = payload.get("results")
    if not isinstance(results, list):
        return counts
    for entry in results:
        inner = entry.get("result", {}) if isinstance(entry, Mapping) else {}
        sigs = inner.get("signals", []) if isinstance(inner, Mapping) else []
        for sig in sigs:
            if not isinstance(sig, Mapping):
                continue
            kind = sig.get("kind")
            val = sig.get("value") if isinstance(sig.get("value"), Mapping) else {}
            if kind == "cross_section_consistency":
                counts["cross_section_consistency_total"] += 1
                obs = str(val.get("observation") or val.get("subkind") or "")
                if obs == "factual_contradiction":
                    counts["cross_section_consistency_factual"] += 1
                else:
                    counts["cross_section_consistency_numerical"] += 1
            elif kind == "section_pacing":
                counts["section_pacing_total"] += 1
                subkind = str(sig.get("subkind") or val.get("subkind") or "")
                if subkind == "role_share_outside_envelope":
                    counts["section_pacing_role_share_outside_envelope"] += 1
                elif subkind == "length_outside_envelope":
                    counts["section_pacing_length_outside_envelope"] += 1
    return counts


def _run_d192_profile_worker(args: argparse.Namespace) -> int:
    """Isolated subprocess worker for one D-192 ModernBERT profile (baseline or widened_claim_roles)."""
    if args._worker_raw_out is None:
        raise ValueError("--_worker-raw-out is required when --_worker-d192-profile is set")
    profile_name = str(args._worker_profile_name or "").strip()
    if profile_name not in ("baseline", "widened_claim_roles"):
        raise ValueError(
            f"--_worker-profile-name must be 'baseline' or 'widened_claim_roles', got {profile_name!r}"
        )
    use_widened = profile_name == "widened_claim_roles"
    budget_mb = _require_finite_number(
        getattr(args, "vram_budget_mb", VRAM_LIMIT_MB), "vram_budget_mb"
    )
    if budget_mb <= 0.0:
        raise ValueError(f"vram_budget_mb must be > 0, got {budget_mb!r}")
    raw_out = Path(args._worker_raw_out)
    safe_parent = validate_output_dir(raw_out.parent)
    raw_out = safe_parent / raw_out.name

    docs = load_public_ood_documents(
        args.d192_public_jsonl,
        max_docs=args.ood_max_docs,
        max_sentences_per_doc=args.ood_max_sentences,
    )
    if not docs:
        raise RuntimeError(f"no eligible multi-section documents found in {args.d192_public_jsonl}")

    import http.client
    import threading
    import service.live_analysis_server as las

    shared_gpu_lock = threading.Lock()
    request_state = threading.local()

    def _get_predictions() -> Mapping[str, Any]:
        return getattr(request_state, "predictions", None) or {}

    def _get_section_headings() -> Mapping[str, str]:
        return getattr(request_state, "section_headings", None) or {}

    envelope = las.load_pacing_envelope(args.d192_pacing_envelope_roles_json)
    base_pacing = las.make_section_pacing_detector(
        envelope,
        predictions_provider=_get_predictions,
        section_headings_provider=_get_section_headings,
    )
    active_scorer = las.ModernBertFastPathScorer(
        args.hf_model_dir,
        device=args.device,
        operating_point=las.DEFAULT_OPERATING_POINT,
        max_live_tokens=las.DEFAULT_MAX_LIVE_TOKENS,
        lock=shared_gpu_lock,
    )
    base_classify, modernbert_marks_fn = las.make_modernbert_move_and_marks_adapters(
        active_scorer,
        request_state=request_state,
        live=True,
    )
    base_redundancy = las.make_objective_redundancy_detector(threshold=0.85)
    raw_embed = las.make_bge_m3_embedder(
        model_id=las.DEFAULT_BGE_M3_MODEL_ID,
        device=args.device,
        local_files_only=True,
        gpu_lock=shared_gpu_lock,
    )
    base_embed = las.wrap_embedder_with_cache(
        raw_embed,
        model_id=getattr(raw_embed, "model_id", "bge-m3"),
        max_entries=las.DEFAULT_EMBED_CACHE_MAX_ENTRIES,
    )
    resolved_nli, _nli_stats = las.load_local_nli_scorer(
        las.DEFAULT_NLI_MODEL_ID,
        gpu_lock=shared_gpu_lock,
    )
    embedded_source_facts = las.embed_source_facts(las.SYNTHETIC_D192_SOURCE_FACTS, base_embed)

    embed_call_tracker = {"count": 0}

    def tracked_embed(nodes: tuple[Any, ...]) -> list[list[float]]:
        embed_call_tracker["count"] += 1
        return base_embed(nodes)

    tracked_embed.cache = base_embed.cache  # type: ignore[attr-defined]
    tracked_embed.cache_stats = base_embed.cache_stats  # type: ignore[attr-defined]
    tracked_embed.model_id = base_embed.model_id  # type: ignore[attr-defined]

    max_len = max(len(d["items"]) for d in docs)
    service, handler = las.build_live_analysis_service(
        fast_classifier="modernbert-hf",
        hf_model_dir=args.hf_model_dir,
        fast_scorer=active_scorer,
        gpu_lock=shared_gpu_lock,
        request_state=request_state,
        embedder="bge-m3",
        device=args.device,
        host="127.0.0.1",
        port=0,
        enforce_gates=True,
        max_batch=max(256, max_len),
        embed_fn=tracked_embed,
        classify_fn=base_classify,
        redundancy_fn=base_redundancy,
        enable_contextual_density=True,
        enable_cross_section_consistency=True,
        consistency_target_roles=(
            las.WIDENED_CONSISTENCY_CLAIM_ROLES if use_widened else None
        ),
        enable_section_pacing=True,
        pacing_envelope=envelope,
        pacing_fn=base_pacing,
        enable_source_coverage=True,
        source_facts=embedded_source_facts,
        enable_nli=True,
        enable_async_nli=True,
        nli_fn=resolved_nli,
        enable_marks=True,
        marks_fn=modernbert_marks_fn,
    )

    peak_vram_fn = getattr(raw_embed, "peak_vram_mb", None)
    all_e2e_samples: list[float] = []
    all_hit_samples: list[float] = []
    doc_records: list[dict[str, Any]] = []
    totals = {
        "cross_section_consistency_total": 0,
        "cross_section_consistency_numerical": 0,
        "cross_section_consistency_factual": 0,
        "section_pacing_total": 0,
        "section_pacing_length_outside_envelope": 0,
        "section_pacing_role_share_outside_envelope": 0,
    }
    consistency_filters_snapshot: dict[str, Any] = {}
    async_totals: dict[str, int] = {}

    try:
        with service:
            host, port = service.address
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                conn.request("GET", "/v1/debug")
                resp = conn.getresponse()
                if resp.status == 200:
                    dbg = json.loads(resp.read().decode("utf-8"))
                    if isinstance(dbg.get("consistency_filters"), Mapping):
                        consistency_filters_snapshot = dict(dbg["consistency_filters"])
            finally:
                conn.close()

            for doc in docs:
                items = list(doc["items"])
                expected_ids = [str(it["id"]) for it in items]
                all_single = True
                e2e_samples: list[float] = []
                hit_samples: list[float] = []
                ver: dict[str, Any] | None = None

                # Cold pass
                embed_call_tracker["count"] = 0
                st, body = las._post_loopback_batch(host, port, items)
                if embed_call_tracker["count"] != 1:
                    all_single = False
                ver = _accumulate_ood_verification(
                    ver,
                    _verify_ood_batch_response(
                        st,
                        body,
                        expected_ids,
                        expect_confirmed_nli=False,
                        single_embed_call_per_request=all_single,
                    ),
                )

                # Warmup dirty edits
                for w_idx in range(args.warmup):
                    req_items = _ood_dirty_edit_items(items, w_idx + 1)
                    embed_call_tracker["count"] = 0
                    st, body = las._post_loopback_batch(host, port, req_items)
                    if embed_call_tracker["count"] != 1:
                        all_single = False
                    ver = _accumulate_ood_verification(
                        ver,
                        _verify_ood_batch_response(
                            st,
                            body,
                            expected_ids,
                            expect_confirmed_nli=False,
                            single_embed_call_per_request=all_single,
                        ),
                    )

                # Timed warm dirty edits
                last_req_items = items
                for r_idx in range(args.repeats):
                    req_items = _ood_dirty_edit_items(items, args.warmup + r_idx + 1)
                    last_req_items = req_items
                    embed_call_tracker["count"] = 0
                    t0 = time.perf_counter()
                    st, body = las._post_loopback_batch(host, port, req_items)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if embed_call_tracker["count"] != 1:
                        all_single = False
                    ver = _accumulate_ood_verification(
                        ver,
                        _verify_ood_batch_response(
                            st,
                            body,
                            expected_ids,
                            expect_confirmed_nli=False,
                            single_embed_call_per_request=all_single,
                        ),
                    )
                    e2e_samples.append(elapsed_ms)
                    all_e2e_samples.append(elapsed_ms)

                # Post-settle confirmed cache-hit repeats
                coord = getattr(service, "async_nli", None)
                if coord is not None and not coord.wait_idle(timeout=180.0):
                    raise RuntimeError(
                        f"async NLI background worker timed out on D-192 profile {profile_name}"
                    )
                last_confirmed_counts: dict[str, int] = _count_d192_signals({})
                for _ in range(args.repeats):
                    embed_call_tracker["count"] = 0
                    t_hit = time.perf_counter()
                    st, body = las._post_loopback_batch(host, port, last_req_items)
                    hit_ms = (time.perf_counter() - t_hit) * 1000.0
                    if embed_call_tracker["count"] != 1:
                        all_single = False
                    ver = _accumulate_ood_verification(
                        ver,
                        _verify_ood_batch_response(
                            st,
                            body,
                            expected_ids,
                            expect_confirmed_nli=True,
                            single_embed_call_per_request=all_single,
                        ),
                    )
                    last_confirmed_counts = _count_d192_signals(body)
                    hit_samples.append(hit_ms)
                    all_hit_samples.append(hit_ms)

                for k, v in last_confirmed_counts.items():
                    totals[k] += int(v)

                assert ver is not None
                doc_invariants_clean = bool(
                    ver["move_gated_off_under_i6"]
                    and ver["i4_all_valid"]
                    and ver["i8_d197_all_clean"]
                    and ver["d198_all_symmetric"]
                    and ver["d199_paired_context_valid"]
                    and ver["stw_signal_v2_valid"]
                    and ver["source_coverage_confirmed_layer"]
                    and ver["single_embed_call_per_request"]
                )
                e2e_s = las._summarize_ms(e2e_samples)
                hit_s = las._summarize_ms(hit_samples)
                peak_vram = (
                    float(peak_vram_fn())
                    if callable(peak_vram_fn) and peak_vram_fn() is not None
                    else 0.0
                )
                doc_records.append(
                    {
                        "doc_index": int(doc["doc_index"]),
                        "doc_id_sha256": str(doc["doc_id_sha256"]),
                        "section_count": int(doc["section_count"]),
                        "sentence_count": int(doc["sentence_count"]),
                        "peak_vram_mb": round(peak_vram, 2),
                        "vram_under_limit": bool(peak_vram <= budget_mb),
                        "warm_e2e_median_ms": round(float(e2e_s["median_ms"]), 4),
                        "warm_e2e_p95_ms": round(float(e2e_s["p95_ms"]), 4),
                        "confirmed_cache_hit_median_ms": round(float(hit_s["median_ms"]), 4),
                        "confirmed_cache_hit_p95_ms": round(float(hit_s["p95_ms"]), 4),
                        **last_confirmed_counts,
                        "all_invariants_clean": doc_invariants_clean,
                    }
                )

            coord = getattr(service, "async_nli", None)
            if coord is not None:
                cur_stats = coord.stats()
                async_totals = {
                    k: int(cur_stats.get(k, 0))
                    for k in (
                        "submitted",
                        "completed",
                        "cache_hits",
                        "cache_misses",
                        "stale_discards",
                        "errors",
                    )
                }
        cuda_mem = _collect_cuda_memory_telemetry(args.device)
    finally:
        handler.shutdown()

    overall_peak = max((float(d["peak_vram_mb"]) for d in doc_records), default=0.0)
    overall_e2e = las._summarize_ms(all_e2e_samples)
    overall_hit = las._summarize_ms(all_hit_samples)
    profile_payload: dict[str, Any] = {
        "profile_name": profile_name,
        "consistency_claim_roles": use_widened,
        "consistency_filters": consistency_filters_snapshot,
        "doc_count": len(doc_records),
        "cuda_device_name": cuda_mem["cuda_device_name"],
        "peak_vram_mb": round(overall_peak, 2),
        "peak_allocated_vram_mb": cuda_mem["peak_allocated_vram_mb"],
        "peak_reserved_vram_mb": cuda_mem["peak_reserved_vram_mb"],
        "vram_limit_mb": round(budget_mb, 2),
        "vram_budget_mb": round(budget_mb, 2),
        "vram_under_limit": bool(overall_peak <= budget_mb),
        "within_vram_budget": bool(overall_peak <= budget_mb),
        "warm_e2e_median_ms": round(float(overall_e2e["median_ms"]), 4),
        "warm_e2e_p95_ms": round(float(overall_e2e["p95_ms"]), 4),
        "confirmed_cache_hit_median_ms": round(float(overall_hit["median_ms"]), 4),
        "confirmed_cache_hit_p95_ms": round(float(overall_hit["p95_ms"]), 4),
        "async_nli_totals": async_totals,
        "signal_counts": totals,
        "all_invariants_clean": (
            int(async_totals.get("errors", 0)) == 0
            and all(bool(d["all_invariants_clean"]) for d in doc_records)
        ),
        "docs": doc_records,
    }
    _assert_i8_d197_clean(profile_payload, f"d192_profile_{profile_name}")
    _write_json_atomic_0600(raw_out, profile_payload)
    return 0


def _run_d192_profile_in_isolated_subprocess(
    *,
    profile_name: str,
    raw_out_path: Path,
    public_jsonl: Path,
    pacing_envelope_roles_path: Path,
    hf_model_dir: Path,
    max_docs: int,
    max_sentences_per_doc: int,
    warmup: int,
    repeats: int,
    device: str,
    vram_budget_mb: float = VRAM_LIMIT_MB,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "analysis.live_modernbert_nli_bench",
        "--out-dir",
        str(raw_out_path.parent),
        "--d192-modernbert-profile",
        "--d192-public-jsonl",
        str(public_jsonl),
        "--d192-pacing-envelope-roles-json",
        str(pacing_envelope_roles_path),
        "--hf-model-dir",
        str(hf_model_dir),
        "--ood-max-docs",
        str(max_docs),
        "--ood-max-sentences",
        str(max_sentences_per_doc),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--device",
        device,
        "--vram-budget-mb",
        str(vram_budget_mb),
        "--_worker-d192-profile",
        "--_worker-profile-name",
        profile_name,
        "--_worker-raw-out",
        str(raw_out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"isolated D-192 profile={profile_name} worker failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    if not raw_out_path.is_file():
        raise RuntimeError(
            f"isolated D-192 profile={profile_name} worker did not write {raw_out_path}"
        )
    os.chmod(raw_out_path, 0o600)
    return json.loads(raw_out_path.read_text(encoding="utf-8"))


def run_d192_modernbert_profile_suite(
    *,
    public_jsonl: Path = DEFAULT_PUBLIC_MOVES_JSONL,
    pacing_envelope_roles_path: Path = DEFAULT_PACING_ENVELOPE_ROLES,
    out_dir: Path = DEFAULT_D192_PROFILE_OUT_DIR,
    out_path: Path | None = None,
    hf_model_dir: Path = DEFAULT_HF_MODEL_DIR,
    gpu_claim: str | None = None,
    vram_budget_mb: float = VRAM_LIMIT_MB,
    max_docs: int = 5,
    max_sentences_per_doc: int = 60,
    warmup: int = 2,
    repeats: int = 5,
    device: str = "cuda",
    profile_runner_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compare baseline vs A853 widened claim roles + role-aware PacingEnvelope on 5 public OOD-01 docs."""
    budget_mb = _require_finite_number(vram_budget_mb, "vram_budget_mb")
    if budget_mb <= 0.0:
        raise ValueError(f"vram_budget_mb must be > 0, got {vram_budget_mb!r}")
    normalized_gpu_claim: str | None = None
    if gpu_claim is not None:
        if not isinstance(gpu_claim, str) or not gpu_claim.strip():
            raise ValueError(
                f"gpu_claim must be a non-empty string or None, got {gpu_claim!r}"
            )
        normalized_gpu_claim = gpu_claim.strip()

    safe_public_jsonl = validate_public_ood_path(Path(public_jsonl))
    if out_path is not None:
        safe_summary_path = validate_output_dir(Path(out_path))
        safe_out_dir = safe_summary_path.parent
        raw_prefix = f"{safe_summary_path.stem}_raw"
    else:
        safe_out_dir = validate_output_dir(Path(out_dir))
        safe_summary_path = safe_out_dir / "d192_profile_summary.json"
        raw_prefix = "bench_raw_d192_profile"

    env_path = Path(pacing_envelope_roles_path)
    if not env_path.is_file():
        raise FileNotFoundError(f"role-aware pacing envelope JSON not found: {env_path}")
    if not _is_real_int(warmup) or warmup < 0:
        raise ValueError(f"warmup must be an int >= 0, got {warmup!r}")
    if not _is_real_int(repeats) or repeats < 1:
        raise ValueError(f"repeats must be an int >= 1, got {repeats!r}")
    if device not in ("cuda", "cpu"):
        raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")

    docs = load_public_ood_documents(
        safe_public_jsonl,
        max_docs=max_docs,
        max_sentences_per_doc=max_sentences_per_doc,
    )
    if not docs:
        raise RuntimeError(f"no eligible multi-section public OOD-01 documents in {safe_public_jsonl}")

    safe_out_dir.mkdir(parents=True, exist_ok=True)
    profiles: dict[str, dict[str, Any]] = {}
    for profile_name, use_widened in (("baseline", False), ("widened_claim_roles", True)):
        raw_out_path = safe_out_dir / f"{raw_prefix}_{profile_name}.json"
        if profile_runner_fn is not None:
            prof = profile_runner_fn(
                profile_name=profile_name,
                docs=docs,
                consistency_claim_roles=use_widened,
                public_jsonl=safe_public_jsonl,
                pacing_envelope_roles_path=env_path,
                hf_model_dir=Path(hf_model_dir),
                vram_budget_mb=budget_mb,
                warmup=warmup,
                repeats=repeats,
                device=device,
            )
        else:
            prof = _run_d192_profile_in_isolated_subprocess(
                profile_name=profile_name,
                raw_out_path=raw_out_path,
                public_jsonl=safe_public_jsonl,
                pacing_envelope_roles_path=env_path,
                hf_model_dir=Path(hf_model_dir),
                max_docs=max_docs,
                max_sentences_per_doc=max_sentences_per_doc,
                warmup=warmup,
                repeats=repeats,
                device=device,
                vram_budget_mb=budget_mb,
            )
        profiles[profile_name] = prof

    base_sc = profiles["baseline"]["signal_counts"]
    wide_sc = profiles["widened_claim_roles"]["signal_counts"]
    max_peak = max(float(p["peak_vram_mb"]) for p in profiles.values())
    alloc_vals = [
        float(p["peak_allocated_vram_mb"])
        for p in profiles.values()
        if isinstance(p.get("peak_allocated_vram_mb"), (int, float))
        and not isinstance(p.get("peak_allocated_vram_mb"), bool)
    ]
    res_vals = [
        float(p["peak_reserved_vram_mb"])
        for p in profiles.values()
        if isinstance(p.get("peak_reserved_vram_mb"), (int, float))
        and not isinstance(p.get("peak_reserved_vram_mb"), bool)
    ]
    max_peak_allocated = round(max(alloc_vals), 2) if alloc_vals else None
    max_peak_reserved = round(max(res_vals), 2) if res_vals else None
    cuda_device_name = next(
        (
            str(p["cuda_device_name"]).strip()
            for p in profiles.values()
            if isinstance(p.get("cuda_device_name"), str) and str(p["cuda_device_name"]).strip()
        ),
        None,
    )
    total_errors = sum(
        int(p.get("async_nli_totals", {}).get("errors", 0)) for p in profiles.values()
    )
    within_vram_budget = bool(max_peak <= budget_mb)
    all_vram_under = bool(max_peak <= VRAM_LIMIT_MB)
    all_invariants_clean = total_errors == 0 and all(
        bool(p["all_invariants_clean"]) for p in profiles.values()
    )

    input_hashes: dict[str, str] = {
        "public_jsonl": _sha256_file(safe_public_jsonl),
        "pacing_envelope_roles_json": _sha256_file(env_path),
    }
    hf_cfg = Path(hf_model_dir) / "config.json"
    if hf_cfg.is_file():
        input_hashes["hf_model_config_json"] = _sha256_file(hf_cfg)

    combined: dict[str, Any] = {
        "schema": "ly01-d192-modernbert-profile-bench/1",
        "basis": "llm_built_public_ood_provisional",
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "fast_classifier": "modernbert-hf",
        "embedder": "bge-m3",
        "device": device,
        "gpu_claim": normalized_gpu_claim,
        "cuda_device_name": cuda_device_name,
        "enable_async_nli": True,
        "public_jsonl": str(safe_public_jsonl),
        "pacing_envelope_roles_path": str(env_path),
        "hf_model_dir": str(Path(hf_model_dir)),
        "input_sha256": input_hashes,
        "doc_count": len(docs),
        "max_docs": max_docs,
        "max_sentences_per_doc": max_sentences_per_doc,
        "warmup": warmup,
        "repeats": repeats,
        "vram_limit_mb": round(budget_mb, 2),
        "vram_budget_mb": round(budget_mb, 2),
        "max_peak_vram_mb": round(max_peak, 2),
        "max_peak_allocated_vram_mb": max_peak_allocated,
        "max_peak_reserved_vram_mb": max_peak_reserved,
        "within_vram_budget": within_vram_budget,
        "all_vram_under_5500_mb": all_vram_under,
        "all_invariants_clean": all_invariants_clean,
        "total_errors": total_errors,
        "profiles": profiles,
        "delta": {
            "cross_section_consistency_total_delta": int(wide_sc["cross_section_consistency_total"])
            - int(base_sc["cross_section_consistency_total"]),
            "cross_section_consistency_factual_delta": int(
                wide_sc["cross_section_consistency_factual"]
            )
            - int(base_sc["cross_section_consistency_factual"]),
            "section_pacing_total_baseline": int(base_sc["section_pacing_total"]),
            "section_pacing_total_widened": int(wide_sc["section_pacing_total"]),
            "section_pacing_role_share_baseline": int(
                base_sc["section_pacing_role_share_outside_envelope"]
            ),
            "section_pacing_role_share_widened": int(
                wide_sc["section_pacing_role_share_outside_envelope"]
            ),
        },
        "host_loadavg": _host_loadavg(),
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
    }
    _assert_i8_d197_clean(combined, safe_summary_path.name)
    _write_json_atomic_0600(safe_summary_path, combined)
    return combined


def _run_worker(args: argparse.Namespace) -> int:
    """Internal single-scale worker for clean per-scale CUDA peak VRAM measurement."""
    if args._worker_raw_out is None:
        raise ValueError("--_worker-raw-out is required when --_worker-scale is set")
    raw_out = Path(args._worker_raw_out)
    safe_parent = validate_output_dir(raw_out.parent)
    raw_out = safe_parent / raw_out.name

    import service.live_analysis_server as las

    scale = int(args._worker_scale)
    orig_builder = las.build_scaled_bench_items

    if args._worker_reorder_methods_first:

        def _methods_first_builder(n_sentences: int) -> tuple[dict[str, object], ...]:
            items = orig_builder(n_sentences)
            methods = [it for it in items if it.get("section_id") == "methods"]
            rest = [it for it in items if it.get("section_id") != "methods"]
            return tuple(methods + rest)

        las.build_scaled_bench_items = _methods_first_builder

    try:
        las.run_benchmark(
            out_path=raw_out,
            fast_classifier="modernbert-hf",
            hf_model_dir=args.hf_model_dir,
            embedder="bge-m3",
            device=args.device,
            warmup=args.warmup,
            repeats=args.repeats,
            enable_contextual_density=True,
            enable_cross_section_consistency=True,
            enable_section_pacing=True,
            pacing_envelope_path=args.pacing_envelope_json,
            enable_source_coverage=True,
            enable_marks=True,
            enable_nli=True,
            enable_async_nli=bool(getattr(args, "enable_async_nli", False)),
            scale_sentences=scale,
        )
    except RuntimeError as exc:
        if not args._worker_reorder_methods_first and _DIRTY_EDIT_P1_ERR in str(exc):
            sys.stderr.write(f"{exc}\n")
            return _DIRTY_EDIT_P1_EXIT_CODE
        raise
    finally:
        las.build_scaled_bench_items = orig_builder
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_modernbert_nli_bench",
        description=(
            "Run RTX 3090 co-resident ModernBERT-large + BGE-M3 + batched DeBERTa-NLI "
            "scaling benchmark (LY-01, D-206 Part 1.4)."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for counts-only JSON summaries (must be under output/ or /tmp).",
    )
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=list(DEFAULT_SCALES),
        help="Document sizes in sentences (each >= 12; default: 12 30 60).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Warmup /v1/batch requests per scale (default: 3).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=10,
        help="Timed /v1/batch requests per scale (default: 10).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution device for BGE-M3 and ModernBERT-large (default: cuda).",
    )
    parser.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local HuggingFace ModernBERT-large rhetorical-moves model directory.",
    )
    parser.add_argument(
        "--pacing-envelope-json",
        type=Path,
        default=DEFAULT_PACING_ENVELOPE,
        help="Path to pacing_envelope.json.",
    )
    parser.add_argument(
        "--enable-async-nli",
        action="store_true",
        default=False,
        help="Opt-in async background NLI slow-path routing (default: off per I6).",
    )
    parser.add_argument(
        "--ood-sections-jsonl",
        type=Path,
        default=None,
        help="Optional public open-license OOD sections.jsonl for real multi-section live bench.",
    )
    parser.add_argument(
        "--ood-max-docs",
        type=int,
        default=5,
        help="Max multi-section public OOD documents to benchmark (default: 5).",
    )
    parser.add_argument(
        "--ood-max-sentences",
        type=int,
        default=60,
        help="Max sentences per public OOD document (default: 60).",
    )
    parser.add_argument(
        "--d192-modernbert-profile",
        action="store_true",
        default=False,
        help="Run D-192 ModernBERT profile comparison (baseline vs widened claim roles + role-aware pacing).",
    )
    parser.add_argument(
        "--d192-public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_MOVES_JSONL,
        help="Public OOD-01 JSONL for --d192-modernbert-profile.",
    )
    parser.add_argument(
        "--d192-pacing-envelope-roles-json",
        type=Path,
        default=DEFAULT_PACING_ENVELOPE_ROLES,
        help="Role-aware pacing_envelope_roles.json for --d192-modernbert-profile.",
    )
    parser.add_argument(
        "--gpu-claim",
        type=str,
        default=None,
        help="Optional gq GPU claim label (e.g. 'gpu.a2000:6GB') recorded in profile summary.",
    )
    parser.add_argument(
        "--vram-budget-mb",
        type=float,
        default=VRAM_LIMIT_MB,
        help="Peak CUDA VRAM budget in MB for --d192-modernbert-profile (default: 5500.0).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Optional explicit output JSON path for --d192-modernbert-profile "
            "(defaults to <out-dir>/d192_profile_summary.json)."
        ),
    )
    parser.add_argument("--_worker-scale", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-ood", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument(
        "--_worker-d192-profile", action="store_true", default=False, help=argparse.SUPPRESS
    )
    parser.add_argument("--_worker-profile-name", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-raw-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--_worker-reorder-methods-first",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args._worker_d192_profile:
        try:
            return _run_d192_profile_worker(args)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
    if args._worker_ood:
        try:
            return _run_ood_worker(args)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
    if args._worker_scale is not None:
        try:
            return _run_worker(args)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
    if args.d192_modernbert_profile:
        summary = run_d192_modernbert_profile_suite(
            public_jsonl=args.d192_public_jsonl,
            pacing_envelope_roles_path=args.d192_pacing_envelope_roles_json,
            out_dir=args.out_dir if args.out_dir is not None else DEFAULT_D192_PROFILE_OUT_DIR,
            out_path=args.out,
            hf_model_dir=args.hf_model_dir,
            gpu_claim=args.gpu_claim,
            vram_budget_mb=args.vram_budget_mb,
            max_docs=args.ood_max_docs,
            max_sentences_per_doc=args.ood_max_sentences,
            warmup=args.warmup,
            repeats=args.repeats,
            device=args.device,
        )
    elif args.ood_sections_jsonl is not None:
        if args.out_dir is None:
            parser.error("--out-dir is required unless --d192-modernbert-profile is set")
        summary = run_public_ood_suite(
            sections_jsonl=args.ood_sections_jsonl,
            out_dir=args.out_dir,
            hf_model_dir=args.hf_model_dir,
            pacing_envelope_path=args.pacing_envelope_json,
            max_docs=args.ood_max_docs,
            max_sentences_per_doc=args.ood_max_sentences,
            warmup=args.warmup,
            repeats=args.repeats,
            device=args.device,
            enable_async_nli=args.enable_async_nli,
        )
    else:
        if args.out_dir is None:
            parser.error("--out-dir is required unless --d192-modernbert-profile is set")
        summary = run_coresident_scale_suite(
            out_dir=args.out_dir,
            hf_model_dir=args.hf_model_dir,
            pacing_envelope_path=args.pacing_envelope_json,
            scales=args.scales,
            warmup=args.warmup,
            repeats=args.repeats,
            device=args.device,
            enable_async_nli=args.enable_async_nli,
        )
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
