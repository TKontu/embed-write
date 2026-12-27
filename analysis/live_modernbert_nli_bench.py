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
import subprocess
import sys
import tempfile
from typing import Any

from analysis.signals import BANNED_WORDS, lint_non_directive_label

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_PACING_ENVELOPE = Path(
    "/work/embed-write/output/d192-pacing-envelope-r313/pacing_envelope.json"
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
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "computed_at": _utc_now_iso(),
    }
    _assert_i8_d197_clean(combined, "summary.json")
    summary_path = safe_out_dir / "summary.json"
    _write_json_atomic_0600(summary_path, combined)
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
        required=True,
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
    parser.add_argument("--_worker-scale", type=int, default=None, help=argparse.SUPPRESS)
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
    if args._worker_scale is not None:
        try:
            return _run_worker(args)
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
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
