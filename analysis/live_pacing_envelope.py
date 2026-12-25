"""D-192 P1 offline length-only PacingEnvelope builder and live detector verifier.

Fits a length-only empirical ``PacingEnvelope`` (``word_count`` + ``sentence_count``,
strictly ``role_shares == {}`` while live move classification ``G-01`` is gated off
under ``I6``) by streaming a public open-license JSONL corpus line-by-line, persists
atomic counts/quantiles-only JSON artifacts, and verifies end-to-end compatibility
with ``service.live_analysis_server.load_pacing_envelope`` and
``service.live_analysis_server.make_section_pacing_detector``.

Invariants upheld:
- I4: verifies every emitted live signal carries finite ``confidence`` in ``[0, 1]``,
  non-empty ``method_ref``, and valid ``layer``.
- I6: preserves all gate defaults off; omits ``role_shares`` so live opt-in section
  pacing emits zero false ``role_share:*`` hints while ``G-01`` is pending.
- I8 & D-197: zero banned words in artifact keys and verifies ``lint_non_directive_label``
  on every emitted live signal.
- I9: strictly offline, pure-stdlib + existing repo modules only; zero ``torch``,
  ``transformers``, or network imports.

Connections / scale:
- CLI entrypoint ``python3 -m analysis.live_pacing_envelope``; produces the
  ``pacing_envelope.json`` consumed by ``service.live_analysis_server serve
  --enable-section-pacing --pacing-envelope-json ...``.
- Streams ``public.jsonl`` line-by-line without holding full corpus text in memory;
  retains only compact scalar counts per section during fitting.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

from analysis.fast_path import DirtyNode
from analysis.fluff_pacing import (
    DEFAULT_MIN_SUPPORT,
    PacingEnvelope,
    SectionProfile,
    fit_pacing_envelope,
)
from analysis.live_context_ablation import normalize_section_type
from analysis.live_distill import (
    DEFAULT_PUBLIC_JSONL,
    FORBIDDEN_PATH_TOKENS,
    FORBIDDEN_SOURCE_VALUES,
    FORBIDDEN_USE_VALUES,
    MAIN_REPO_ROOT,
    REPO_ROOT,
    _sha256_file,
    _utc_now_iso,
    segment_sentences_deterministic,
    validate_public_input_path,
    validate_safe_out_dir,
)
from analysis.signals import BANNED_WORDS, LAYERS, lint_non_directive_label
from service.live_analysis_server import (
    load_pacing_envelope,
    make_section_pacing_detector,
)

DEFAULT_OUT_DIR = Path("/work/embed-write/output/d192-pacing-envelope-r313")
ALLOWED_LENGTH_METRICS: frozenset[str] = frozenset({"word_count", "sentence_count"})


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _require_pos_int(name: str, value: object) -> int:
    if _is_bool(value) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return value


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            for tok in BANNED_WORDS:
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
        dir=str(path.parent), prefix=".d192_pacing_", suffix=".tmp"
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


def _extract_section_sentences(
    paragraphs: object,
    *,
    path: Path,
    lineno: int,
) -> list[str]:
    if not isinstance(paragraphs, list):
        raise ValueError(f"{path}: line {lineno}: 'paragraphs' must be a list")
    sentences: list[str] = []
    for p_idx, para in enumerate(paragraphs):
        if not isinstance(para, dict):
            raise ValueError(
                f"{path}: line {lineno}: paragraph {p_idx} must be a JSON object"
            )
        raw_frame = para.get("frame")
        if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
            sentences.extend(s.strip() for s in raw_frame if s.strip())
        else:
            raw_text = para.get("text", "")
            if not isinstance(raw_text, str):
                raise ValueError(
                    f"{path}: line {lineno}: paragraph {p_idx} 'text' must be str"
                )
            sentences.extend(segment_sentences_deterministic(raw_text))
    return sentences


def _iter_public_section_records(
    resolved: Path,
) -> Iterator[tuple[str, str, str, list[str]]]:
    """Stream validated ``(doc_id, section_id, raw_heading_or_section, sentences)`` tuples."""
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
                        f"{resolved}: line {lineno}: forbidden private marker {tok!r} in doc"
                    )

            use_val = row.get("use")
            if use_val is not None:
                if not isinstance(use_val, str) or not use_val.strip():
                    raise ValueError(f"{resolved}: line {lineno}: invalid 'use' metadata")
                if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden 'use' value {use_val!r}"
                    )

            src_val = row.get("source")
            if src_val is not None:
                if not isinstance(src_val, str) or not src_val.strip():
                    raise ValueError(f"{resolved}: line {lineno}: invalid 'source' metadata")
                if src_val.strip().lower() in FORBIDDEN_SOURCE_VALUES:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden 'source' value {src_val!r}"
                    )

            raw_section = row.get("section")
            section_id = (
                raw_section.strip()
                if isinstance(raw_section, str) and raw_section.strip()
                else f"row-{lineno}"
            )
            raw_heading = row.get("heading")
            raw_label = (
                raw_heading.strip()
                if isinstance(raw_heading, str) and raw_heading.strip()
                else section_id
            )
            sentences = _extract_section_sentences(
                row.get("paragraphs"), path=resolved, lineno=lineno
            )
            yield doc_id.strip(), section_id, raw_label, sentences


def iter_public_section_profiles(
    public_jsonl_path: Path | str,
    *,
    normalizer: Callable[[str | None], str] = normalize_section_type,
    stats: dict[str, int] | None = None,
) -> Iterator[SectionProfile]:
    """Stream length-only ``SectionProfile`` records from a public open-license JSONL.

    Never retains full corpus text in memory. Sets ``role_counts={}`` strictly on
    every yielded profile and skips empty sections (``sentence_count == 0`` or
    ``word_count == 0``). When ``stats`` is provided, updates ``n_rows`` and
    ``n_skipped_sections`` in place.
    """
    resolved = validate_public_input_path(public_jsonl_path)
    if not callable(normalizer):
        raise TypeError("normalizer must be callable")
    if stats is not None:
        stats.setdefault("n_rows", 0)
        stats.setdefault("n_skipped_sections", 0)

    for doc_id, section_id, raw_label, sentences in _iter_public_section_records(resolved):
        if stats is not None:
            stats["n_rows"] += 1
        sentence_count = len(sentences)
        word_count = sum(len(s.split()) for s in sentences)
        if sentence_count == 0 or word_count == 0:
            if stats is not None:
                stats["n_skipped_sections"] += 1
            continue
        section_type = normalizer(raw_label)
        yield SectionProfile(
            doc_id=doc_id,
            section_id=section_id,
            section_type=section_type,
            word_count=word_count,
            sentence_count=sentence_count,
            role_counts={},
        )


def build_length_only_pacing_envelope(
    public_jsonl_path: Path | str,
    *,
    min_support: int = DEFAULT_MIN_SUPPORT,
    normalizer: Callable[[str | None], str] = normalize_section_type,
) -> tuple[PacingEnvelope, dict[str, Any]]:
    """Fit an empirical length-only ``PacingEnvelope`` in one streaming pass."""
    resolved = validate_public_input_path(public_jsonl_path)
    support = _require_pos_int("min_support", min_support)
    if not callable(normalizer):
        raise TypeError("normalizer must be callable")

    iter_stats: dict[str, int] = {"n_rows": 0, "n_skipped_sections": 0}
    docs_seen: set[str] = set()
    n_sections = 0

    def _counting_stream() -> Iterator[SectionProfile]:
        nonlocal n_sections
        for prof in iter_public_section_profiles(
            resolved, normalizer=normalizer, stats=iter_stats
        ):
            docs_seen.add(prof.doc_id)
            n_sections += 1
            yield prof

    envelope = fit_pacing_envelope(_counting_stream(), min_support=support)

    for sec_type, sec_env in envelope.sections.items():
        if len(sec_env.role_shares) != 0:
            raise RuntimeError(
                f"length-only invariant violated: {sec_type!r} has non-empty role_shares"
            )

    supported = sorted(st for st in envelope.sections if envelope.is_supported(st))
    unsupported = sorted(st for st in envelope.sections if not envelope.is_supported(st))
    section_type_counts = {
        st: {
            "n_docs": env.n_docs,
            "n_sections": env.n_sections,
            "supported": envelope.is_supported(st),
        }
        for st, env in sorted(envelope.sections.items())
    }

    build_stats: dict[str, Any] = {
        "source_path": str(resolved),
        "source_sha256": _sha256_file(resolved),
        "n_docs": len(docs_seen),
        "n_sections": n_sections,
        "n_skipped_sections": iter_stats["n_skipped_sections"],
        "min_support": support,
        "total_section_types": len(envelope.sections),
        "supported_section_types": supported,
        "unsupported_section_types": unsupported,
        "section_type_counts": section_type_counts,
        "role_shares_empty_all": True,
    }
    return envelope, build_stats


def write_pacing_envelope_artifacts(
    envelope: PacingEnvelope,
    summary: Mapping[str, Any],
    out_dir: Path | str,
) -> tuple[Path, Path]:
    """Atomically write ``pacing_envelope.json`` and ``summary.json`` into ``out_dir``."""
    if not isinstance(envelope, PacingEnvelope):
        raise TypeError(f"envelope must be a PacingEnvelope, got {type(envelope).__name__}")
    if not isinstance(summary, Mapping):
        raise TypeError(f"summary must be a mapping, got {type(summary).__name__}")
    for sec_type, sec_env in envelope.sections.items():
        if len(sec_env.role_shares) != 0:
            raise ValueError(
                f"refused non-length-only envelope: {sec_type!r} has non-empty role_shares"
            )

    resolved_dir = validate_safe_out_dir(out_dir)
    envelope_path = resolved_dir / "pacing_envelope.json"
    summary_path = resolved_dir / "summary.json"
    _write_json_atomic(envelope_path, envelope.to_dict())
    _write_json_atomic(summary_path, dict(summary))
    return envelope_path, summary_path


def _verify_emitted_signal(sig: Mapping[str, Any]) -> tuple[str, str, str]:
    """Validate I4, I8/D-197, and length-only metric invariants on one emitted signal."""
    node_id = sig.get("node_id")
    if not isinstance(node_id, str) or not node_id.strip():
        raise AssertionError(f"I4 violation: invalid node_id {node_id!r}")
    if sig.get("level") != "section":
        raise AssertionError(f"expected level='section', got {sig.get('level')!r}")
    kind = sig.get("kind")
    if kind != "section_pacing":
        raise AssertionError(f"expected kind='section_pacing', got {kind!r}")
    conf = sig.get("confidence")
    if (
        _is_bool(conf)
        or not isinstance(conf, (int, float))
        or not math.isfinite(float(conf))
        or not (0.0 <= float(conf) <= 1.0)
    ):
        raise AssertionError(f"I4 violation: invalid confidence {conf!r}")
    method_ref = sig.get("method_ref")
    if not isinstance(method_ref, str) or not method_ref.strip():
        raise AssertionError(f"I4 violation: invalid method_ref {method_ref!r}")
    layer = sig.get("layer")
    if layer not in LAYERS:
        raise AssertionError(f"I4 violation: invalid layer {layer!r}")
    computed_at = sig.get("computed_at")
    if not isinstance(computed_at, str) or not computed_at.strip():
        raise AssertionError(f"I4 violation: invalid computed_at {computed_at!r}")

    val = sig.get("value")
    if not isinstance(val, Mapping):
        raise AssertionError(f"expected dict signal value, got {type(val).__name__}")
    metric = val.get("metric")
    if not isinstance(metric, str) or metric not in ALLOWED_LENGTH_METRICS:
        raise AssertionError(
            f"length-only violation: unexpected metric {metric!r} "
            f"(allowed: {sorted(ALLOWED_LENGTH_METRICS)})"
        )
    direction = val.get("direction")
    if direction not in ("above_envelope", "below_envelope"):
        raise AssertionError(f"invalid direction {direction!r}")
    sec_type = val.get("section_type")
    if not isinstance(sec_type, str) or not sec_type.strip():
        raise AssertionError(f"invalid section_type {sec_type!r}")

    # I8 / D-197 non-directive label lint on every user-facing / payload label string
    lint_non_directive_label(kind)
    lint_non_directive_label(method_ref)
    lint_non_directive_label(str(layer))
    lint_non_directive_label(str(val.get("observation", "")))
    lint_non_directive_label(metric)
    lint_non_directive_label(direction)
    lint_non_directive_label(str(val.get("message", "")))

    return metric, direction, sec_type


def verify_live_pacing_detector(
    envelope_path: Path | str,
    public_jsonl_path: Path | str,
    *,
    max_sections: int = 200,
) -> dict[str, Any]:
    """Load persisted envelope via ``service.live_analysis_server`` and verify live detection."""
    resolved_public = validate_public_input_path(public_jsonl_path)
    limit = _require_pos_int("max_sections", max_sections)

    resolved_env = Path(envelope_path).resolve()
    loaded = load_pacing_envelope(resolved_env)
    for sec_type, sec_env in loaded.sections.items():
        if len(sec_env.role_shares) != 0:
            raise ValueError(
                f"loaded envelope {resolved_env} has non-empty role_shares for {sec_type!r}"
            )

    detector = make_section_pacing_detector(loaded)

    sections_tested = 0
    signals_emitted = 0
    by_metric: Counter[str] = Counter()
    by_direction: Counter[str] = Counter()
    by_section_type: Counter[str] = Counter()
    latencies_ms: list[float] = []

    for doc_id, section_id, raw_label, sentences in _iter_public_section_records(resolved_public):
        if sections_tested >= limit:
            break
        if not sentences or sum(len(s.split()) for s in sentences) == 0:
            continue

        nodes = tuple(
            DirtyNode(
                node_id=f"{doc_id}__{section_id}__s{idx:04d}",
                text=sent,
                section_id=raw_label,
            )
            for idx, sent in enumerate(sentences)
        )
        t0 = time.perf_counter()
        emitted = detector(nodes)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        sections_tested += 1

        for sig in emitted:
            metric, direction, sec_type = _verify_emitted_signal(sig)
            signals_emitted += 1
            by_metric[metric] += 1
            by_direction[direction] += 1
            by_section_type[sec_type] += 1

    return {
        "envelope_path": str(resolved_env),
        "sections_tested": sections_tested,
        "signals_emitted": signals_emitted,
        "role_share_hints_emitted": 0,
        "i4_all_valid": True,
        "i8_d197_all_clean": True,
        "by_metric": dict(sorted(by_metric.items())),
        "by_direction": dict(sorted(by_direction.items())),
        "by_section_type": dict(sorted(by_section_type.items())),
        "latency_ms": _summarize_latency(latencies_ms),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Offline CLI to build, persist, and verify a length-only PacingEnvelope."""
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_pacing_envelope",
        description=(
            "Build a length-only empirical PacingEnvelope from public.jsonl and "
            "verify live compatibility with service.live_analysis_server."
        ),
    )
    parser.add_argument(
        "--public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_JSONL,
        help=f"Public open-license section JSONL (default: {DEFAULT_PUBLIC_JSONL})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for pacing_envelope.json and summary.json (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--min-support",
        type=int,
        default=DEFAULT_MIN_SUPPORT,
        help=f"Minimum distinct documents per section_type (default: {DEFAULT_MIN_SUPPORT})",
    )
    parser.add_argument(
        "--max-verify-sections",
        type=int,
        default=200,
        help="Maximum non-empty sections to verify through make_section_pacing_detector (default: 200)",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        envelope, build_stats = build_length_only_pacing_envelope(
            args.public_jsonl,
            min_support=args.min_support,
        )
        placeholder_summary: dict[str, Any] = {
            "schema": "d192-live-pacing-envelope/1",
            "basis": "public open-license OOD corpus (provisional, expert_count=0)",
            "offline": True,
            "computed_at": _utc_now_iso(),
            "build": build_stats,
        }
        envelope_path, _ = write_pacing_envelope_artifacts(
            envelope,
            placeholder_summary,
            args.out_dir,
        )
        verification = verify_live_pacing_detector(
            envelope_path,
            args.public_jsonl,
            max_sections=args.max_verify_sections,
        )
        final_summary: dict[str, Any] = {
            "schema": "d192-live-pacing-envelope/1",
            "basis": "public open-license OOD corpus (provisional, expert_count=0)",
            "offline": True,
            "computed_at": _utc_now_iso(),
            "envelope_path": str(envelope_path),
            "envelope_sha256": _sha256_file(envelope_path),
            "build": build_stats,
            "verification": verification,
        }
        write_pacing_envelope_artifacts(envelope, final_summary, args.out_dir)
    except (OSError, ValueError, TypeError, AssertionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(final_summary, sort_keys=True, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
