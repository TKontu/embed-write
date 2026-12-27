"""D-192 P1 offline PacingEnvelope builder and live detector verifier.

Fits an empirical ``PacingEnvelope`` by streaming a public open-license JSONL
corpus line-by-line, persists atomic ``0o600`` counts/quantiles-only JSON
artifacts, and verifies end-to-end compatibility with
``service.live_analysis_server.load_pacing_envelope`` and
``service.live_analysis_server.make_section_pacing_detector``.

Modes:
- **Default (length-only, ``--include-role-shares`` omitted):** fits
  ``word_count`` + ``sentence_count`` with strictly ``role_shares == {}`` so
  length-only live pacing emits zero false ``role_share:*`` hints under ``I6``.
- **Opt-in role-aware (``--include-role-shares``):** classifies section
  sentences via an injectable ``role_scorer`` or lazy-imported
  ``ModernBertFastPathScorer`` (``hf-rhetorical-moves-v1``, ``bf16`` SDPA on
  RTX 3090), fits per-section-type ``role_shares`` alongside length quantiles,
  and verifies ``assess_section_pacing`` with both real ``role_counts`` and
  ``role_counts={}``.

Invariants upheld:
- I4: verifies every emitted live signal carries finite ``confidence`` in ``[0, 1]``,
  non-empty ``method_ref``, and valid ``layer``.
- I6: preserves all gate defaults off; default mode omits ``role_shares`` and
  opt-in role-aware artifacts write to distinct filenames via ``--out-prefix``.
- I8 & D-197: zero banned words in artifact keys and verifies ``lint_non_directive_label``
  on every emitted live signal.
- I9: strictly offline; zero top-level ``torch``, ``transformers``, or network
  imports (ML backends are imported lazily only inside ``make_modernbert_role_scorer``).

Connections / scale:
- CLI entrypoint ``python3 -m analysis.live_pacing_envelope``; produces the
  ``pacing_envelope*.json`` consumed by ``service.live_analysis_server serve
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
import re
import statistics
import sys
import tempfile
import time
from typing import Any

from analysis.bundle_fast_path import BundlePrediction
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
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
ALLOWED_LENGTH_METRICS: frozenset[str] = frozenset({"word_count", "sentence_count"})
_SAFE_OUT_PREFIX_RE = re.compile(r"^[A-Za-z0-9_-]*$")
RoleScorer = Callable[[str, Sequence[str]], Sequence[str]]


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


def _validate_out_prefix(out_prefix: str) -> str:
    if not isinstance(out_prefix, str):
        raise TypeError(f"out_prefix must be a str, got {type(out_prefix).__name__}")
    if not _SAFE_OUT_PREFIX_RE.match(out_prefix):
        raise ValueError(
            f"out_prefix must match ^[A-Za-z0-9_-]*$, got {out_prefix!r}"
        )
    low = out_prefix.lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise ValueError(f"forbidden token {tok!r} in out_prefix {out_prefix!r}")
    for tok in BANNED_WORDS:
        if tok in low:
            raise ValueError(f"I8 forbidden token {tok!r} in out_prefix {out_prefix!r}")
    return out_prefix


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


def _invoke_role_scorer(
    role_scorer: RoleScorer,
    raw_label: str,
    sentences: Sequence[str],
) -> list[str]:
    roles = role_scorer(raw_label, sentences)
    if isinstance(roles, (str, bytes)) or not isinstance(roles, Sequence):
        raise ValueError(
            f"role_scorer must return a sequence of role labels, got {type(roles).__name__}"
        )
    if len(roles) != len(sentences):
        raise ValueError(
            f"role_scorer returned {len(roles)} roles for {len(sentences)} sentences"
        )
    cleaned: list[str] = []
    for idx, role in enumerate(roles):
        if not isinstance(role, str) or not role.strip():
            raise ValueError(
                f"role_scorer returned invalid role label at index {idx}: {role!r}"
            )
        cleaned.append(role.strip())
    return cleaned


def make_modernbert_role_scorer(
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    *,
    device: str = "cuda",
    use_cautious_abstention: bool = False,
    operating_point: str = "strict_5pct",
) -> RoleScorer:
    """Create a lazy-imported ModernBERT section role classifier (I9-safe).

    Imports ``ModernBertFastPathScorer``, ``SectionNode``, and ``torch`` ONLY
    inside this function body so importing ``analysis.live_pacing_envelope``
    keeps ``"torch" not in sys.modules`` and ``"transformers" not in sys.modules``.

    Role aggregation mode:
    - ``use_cautious_abstention=False`` (default, recommended): uses full top-1
      predicted ``pred.role_label`` for every sentence, matching
      ``service.live_analysis_server.make_section_pacing_detector`` and yielding
      complete section role-share distributions.
    - ``use_cautious_abstention=True``: maps sentences with
      ``not pred.role_accepted`` (confidence below ``role_accept_tau``) to
      ``"other"``.
    """
    if device not in ("cuda", "cpu"):
        raise ValueError(f'device must be "cuda" or "cpu", got {device!r}')
    if not isinstance(use_cautious_abstention, bool):
        raise ValueError(
            f"use_cautious_abstention must be a bool, got {use_cautious_abstention!r}"
        )

    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    torch_mod: Any = None
    if device == "cuda":
        import torch

        torch_mod = torch

    scorer = ModernBertFastPathScorer(
        hf_model_dir,
        device=device,
        operating_point=operating_point,
        warmup_passes=2,
    )
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()

    role_mode = (
        "abstained_other_below_tau"
        if use_cautious_abstention
        else "top1_role_label"
    )

    class _ModernBertRoleClassifier:
        def __init__(self) -> None:
            self.role_mode = role_mode
            self.use_cautious_abstention = use_cautious_abstention
            self._call_idx = 0
            self._sections_classified = 0
            self._sentences_classified = 0
            self._abstained_sentences = 0
            self._latencies_ms: list[float] = []

        def __call__(self, heading: str, sentences: Sequence[str]) -> list[str]:
            if not sentences:
                return []
            self._call_idx += 1
            sec_id = f"d192-sec-{self._call_idx:06d}"
            nodes = tuple(
                SectionNode(node_id=f"{sec_id}__s{i:04d}", text=sent)
                for i, sent in enumerate(sentences)
            )
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            t0 = time.perf_counter()
            preds = scorer.score_section(
                sec_id,
                nodes,
                section_heading=heading,
                live=False,
            )
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.synchronize()
            self._latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            roles: list[str] = []
            for node in nodes:
                pred = preds.get(node.node_id)
                if pred is None:
                    raise RuntimeError(
                        f"ModernBertFastPathScorer omitted prediction for {node.node_id!r}"
                    )
                if use_cautious_abstention and not pred.role_accepted:
                    roles.append("other")
                    self._abstained_sentences += 1
                else:
                    roles.append(pred.role_label)
            self._sections_classified += 1
            self._sentences_classified += len(roles)
            return roles

        def telemetry(self) -> dict[str, Any]:
            info: dict[str, Any] = {
                "model_dir": str(Path(hf_model_dir).expanduser().resolve()),
                "model_version": scorer.model_version,
                "device": scorer.device,
                "precision": scorer.precision,
                "operating_point": scorer.operating_point,
                "role_accept_tau": round(float(scorer.role_accept_tau), 6),
                "use_cautious_abstention": use_cautious_abstention,
                "role_mode": role_mode,
                "model_load_seconds": scorer.model_load_seconds,
                "sections_classified": self._sections_classified,
                "sentences_classified": self._sentences_classified,
                "abstained_sentences": self._abstained_sentences,
                "inference_latency_ms": _summarize_latency(self._latencies_ms),
            }
            if torch_mod is not None and torch_mod.cuda.is_available():
                info["cuda_device_name"] = str(torch_mod.cuda.get_device_name(0))
                info["peak_cuda_vram_allocated_mb"] = round(
                    float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0),
                    2,
                )
                info["peak_cuda_vram_reserved_mb"] = round(
                    float(torch_mod.cuda.max_memory_reserved()) / (1024.0 * 1024.0),
                    2,
                )
            return info

    return _ModernBertRoleClassifier()


def iter_public_section_profiles(
    public_jsonl_path: Path | str,
    *,
    normalizer: Callable[[str | None], str] = normalize_section_type,
    stats: dict[str, int] | None = None,
    role_scorer: RoleScorer | None = None,
) -> Iterator[SectionProfile]:
    """Stream ``SectionProfile`` records from a public open-license JSONL.

    Never retains full corpus text in memory. When ``role_scorer`` is ``None``
    (default), sets ``role_counts={}`` strictly on every yielded profile. When
    ``role_scorer`` is provided, classifies each non-empty section's sentences
    into per-section ``role_counts``. Skips empty sections
    (``sentence_count == 0`` or ``word_count == 0``). When ``stats`` is
    provided, updates ``n_rows`` and ``n_skipped_sections`` in place.
    """
    resolved = validate_public_input_path(public_jsonl_path)
    if not callable(normalizer):
        raise TypeError("normalizer must be callable")
    if role_scorer is not None and not callable(role_scorer):
        raise TypeError("role_scorer must be callable or None")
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
        role_counts: dict[str, int] = {}
        if role_scorer is not None:
            roles = _invoke_role_scorer(role_scorer, raw_label, sentences)
            role_counts = dict(Counter(roles))
        yield SectionProfile(
            doc_id=doc_id,
            section_id=section_id,
            section_type=section_type,
            word_count=word_count,
            sentence_count=sentence_count,
            role_counts=role_counts,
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


def build_role_aware_pacing_envelope(
    public_jsonl_path: Path | str,
    *,
    role_scorer: RoleScorer,
    min_support: int = DEFAULT_MIN_SUPPORT,
    normalizer: Callable[[str | None], str] = normalize_section_type,
    role_mode: str | None = None,
) -> tuple[PacingEnvelope, dict[str, Any]]:
    """Fit an empirical role-aware ``PacingEnvelope`` in one streaming pass."""
    resolved = validate_public_input_path(public_jsonl_path)
    support = _require_pos_int("min_support", min_support)
    if not callable(normalizer):
        raise TypeError("normalizer must be callable")
    if not callable(role_scorer):
        raise TypeError("role_scorer must be callable")

    resolved_role_mode = (
        role_mode
        if isinstance(role_mode, str) and role_mode.strip()
        else str(getattr(role_scorer, "role_mode", "top1_role_label"))
    )

    iter_stats: dict[str, int] = {"n_rows": 0, "n_skipped_sections": 0}
    docs_seen: set[str] = set()
    n_sections = 0
    n_sentences = 0
    role_totals: Counter[str] = Counter()
    per_section_latencies_ms: list[float] = []
    t_build_0 = time.perf_counter()

    def _counting_stream() -> Iterator[SectionProfile]:
        nonlocal n_sections, n_sentences
        for doc_id, section_id, raw_label, sentences in _iter_public_section_records(resolved):
            iter_stats["n_rows"] += 1
            sentence_count = len(sentences)
            word_count = sum(len(s.split()) for s in sentences)
            if sentence_count == 0 or word_count == 0:
                iter_stats["n_skipped_sections"] += 1
                continue
            t0 = time.perf_counter()
            roles = _invoke_role_scorer(role_scorer, raw_label, sentences)
            per_section_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            role_counts = Counter(roles)
            role_totals.update(role_counts)
            docs_seen.add(doc_id)
            n_sections += 1
            n_sentences += sentence_count
            yield SectionProfile(
                doc_id=doc_id,
                section_id=section_id,
                section_type=normalizer(raw_label),
                word_count=word_count,
                sentence_count=sentence_count,
                role_counts=dict(role_counts),
            )

    envelope = fit_pacing_envelope(_counting_stream(), min_support=support)
    wall_clock_seconds = round(time.perf_counter() - t_build_0, 4)

    role_shares_empty_all = all(
        len(sec_env.role_shares) == 0 for sec_env in envelope.sections.values()
    )
    if role_shares_empty_all:
        raise RuntimeError(
            "role-aware invariant violated: all section types have empty role_shares"
        )

    supported = sorted(st for st in envelope.sections if envelope.is_supported(st))
    unsupported = sorted(st for st in envelope.sections if not envelope.is_supported(st))
    section_type_counts = {
        st: {
            "n_docs": env.n_docs,
            "n_sections": env.n_sections,
            "n_role_keys": len(env.role_shares),
            "supported": envelope.is_supported(st),
        }
        for st, env in sorted(envelope.sections.items())
    }

    build_stats: dict[str, Any] = {
        "source_path": str(resolved),
        "source_sha256": _sha256_file(resolved),
        "n_docs": len(docs_seen),
        "n_sections": n_sections,
        "n_sentences": n_sentences,
        "n_skipped_sections": iter_stats["n_skipped_sections"],
        "min_support": support,
        "total_section_types": len(envelope.sections),
        "supported_section_types": supported,
        "unsupported_section_types": unsupported,
        "section_type_counts": section_type_counts,
        "role_shares_empty_all": role_shares_empty_all,
        "role_mode": resolved_role_mode,
        "distinct_roles": sorted(role_totals.keys()),
        "role_totals": dict(sorted(role_totals.items())),
        "wall_clock_seconds": wall_clock_seconds,
        "per_section_inference_latency_ms": _summarize_latency(per_section_latencies_ms),
    }
    telemetry_fn = getattr(role_scorer, "telemetry", None)
    if callable(telemetry_fn):
        build_stats["role_classifier_telemetry"] = telemetry_fn()
    return envelope, build_stats


def write_pacing_envelope_artifacts(
    envelope: PacingEnvelope,
    summary: Mapping[str, Any],
    out_dir: Path | str,
    *,
    allow_role_shares: bool = False,
    out_prefix: str = "",
) -> tuple[Path, Path]:
    """Atomically write ``pacing_envelope{out_prefix}.json`` and ``summary{out_prefix}.json``."""
    if not isinstance(envelope, PacingEnvelope):
        raise TypeError(f"envelope must be a PacingEnvelope, got {type(envelope).__name__}")
    if not isinstance(summary, Mapping):
        raise TypeError(f"summary must be a mapping, got {type(summary).__name__}")
    if not isinstance(allow_role_shares, bool):
        raise TypeError(
            f"allow_role_shares must be a bool, got {type(allow_role_shares).__name__}"
        )
    prefix = _validate_out_prefix(out_prefix)
    if not allow_role_shares:
        for sec_type, sec_env in envelope.sections.items():
            if len(sec_env.role_shares) != 0:
                raise ValueError(
                    f"refused non-length-only envelope: {sec_type!r} has non-empty role_shares"
                )

    resolved_dir = validate_safe_out_dir(out_dir)
    envelope_path = resolved_dir / f"pacing_envelope{prefix}.json"
    summary_path = resolved_dir / f"summary{prefix}.json"
    _write_json_atomic(envelope_path, envelope.to_dict())
    _write_json_atomic(summary_path, dict(summary))
    return envelope_path, summary_path


def _verify_emitted_signal(
    sig: Mapping[str, Any],
    *,
    allow_role_share_metrics: bool = False,
) -> tuple[str, str, str]:
    """Validate I4, I8/D-197, and metric invariants on one emitted signal."""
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
    metric_ok = isinstance(metric, str) and (
        metric in ALLOWED_LENGTH_METRICS
        or (
            allow_role_share_metrics
            and metric.startswith("role_share:")
            and len(metric) > len("role_share:")
        )
    )
    if not metric_ok:
        raise AssertionError(
            f"metric violation: unexpected metric {metric!r} "
            f"(allow_role_share_metrics={allow_role_share_metrics})"
        )
    assert isinstance(metric, str)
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


def verify_role_aware_pacing_detector(
    envelope_path: Path | str,
    public_jsonl_path: Path | str,
    *,
    role_scorer: RoleScorer,
    max_sections: int = 200,
) -> dict[str, Any]:
    """Load persisted role-aware envelope and verify ``assess_section_pacing`` end-to-end.

    Exercises ``service.live_analysis_server.make_section_pacing_detector`` both
    with live ``role_counts`` (supplied via ``predictions_provider``) and with
    ``role_counts={}`` fallback, validating ``I4``, ``I8``/``D-197``, and metric
    invariants on every emitted signal.
    """
    resolved_public = validate_public_input_path(public_jsonl_path)
    limit = _require_pos_int("max_sections", max_sections)
    if not callable(role_scorer):
        raise TypeError("role_scorer must be callable")

    resolved_env = Path(envelope_path).resolve()
    loaded = load_pacing_envelope(resolved_env)
    if not any(len(sec_env.role_shares) > 0 for sec_env in loaded.sections.values()):
        raise ValueError(
            f"loaded envelope {resolved_env} has empty role_shares across all section types"
        )

    current_preds: dict[str, BundlePrediction] = {}
    detector_with_roles = make_section_pacing_detector(
        loaded,
        predictions_provider=lambda: current_preds,
    )
    detector_empty_roles = make_section_pacing_detector(loaded)

    sections_tested = 0
    signals_emitted = 0
    length_hints_emitted = 0
    role_share_hints_emitted = 0
    by_metric: Counter[str] = Counter()
    by_direction: Counter[str] = Counter()
    by_section_type: Counter[str] = Counter()
    latencies_ms: list[float] = []

    empty_signals_emitted = 0
    empty_length_hints = 0
    empty_role_share_hints = 0

    for doc_id, section_id, raw_label, sentences in _iter_public_section_records(resolved_public):
        if sections_tested >= limit:
            break
        if not sentences or sum(len(s.split()) for s in sentences) == 0:
            continue

        roles = _invoke_role_scorer(role_scorer, raw_label, sentences)
        nodes = tuple(
            DirtyNode(
                node_id=f"{doc_id}__{section_id}__s{idx:04d}",
                text=sent,
                section_id=raw_label,
            )
            for idx, sent in enumerate(sentences)
        )
        current_preds = {
            node.node_id: BundlePrediction(
                node_id=node.node_id,
                role_label=role,
                role_confidence=1.0,
                role_accepted=True,
                role_probs={role: 1.0},
                marks={},
            )
            for node, role in zip(nodes, roles, strict=True)
        }

        t0 = time.perf_counter()
        emitted = detector_with_roles(nodes)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        sections_tested += 1

        for sig in emitted:
            metric, direction, sec_type = _verify_emitted_signal(
                sig, allow_role_share_metrics=True
            )
            signals_emitted += 1
            if metric.startswith("role_share:"):
                role_share_hints_emitted += 1
            else:
                length_hints_emitted += 1
            by_metric[metric] += 1
            by_direction[direction] += 1
            by_section_type[sec_type] += 1

        empty_emitted = detector_empty_roles(nodes)
        for sig in empty_emitted:
            metric, _, _ = _verify_emitted_signal(sig, allow_role_share_metrics=True)
            empty_signals_emitted += 1
            if metric.startswith("role_share:"):
                empty_role_share_hints += 1
            else:
                empty_length_hints += 1

    return {
        "envelope_path": str(resolved_env),
        "sections_tested": sections_tested,
        "signals_emitted": signals_emitted,
        "length_hints_emitted": length_hints_emitted,
        "role_share_hints_emitted": role_share_hints_emitted,
        "i4_all_valid": True,
        "i8_d197_all_clean": True,
        "by_metric": dict(sorted(by_metric.items())),
        "by_direction": dict(sorted(by_direction.items())),
        "by_section_type": dict(sorted(by_section_type.items())),
        "latency_ms": _summarize_latency(latencies_ms),
        "empty_role_counts_check": {
            "sections_tested": sections_tested,
            "signals_emitted": empty_signals_emitted,
            "length_hints_emitted": empty_length_hints,
            "role_share_hints_emitted": empty_role_share_hints,
            "i4_all_valid": True,
            "i8_d197_all_clean": True,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Offline CLI to build, persist, and verify a length-only or role-aware PacingEnvelope."""
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_pacing_envelope",
        description=(
            "Build an empirical PacingEnvelope (length-only by default, or opt-in "
            "role-aware with --include-role-shares) from public.jsonl and verify "
            "live compatibility with service.live_analysis_server."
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
        help=f"Output directory for pacing_envelope*.json and summary*.json (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help=(
            "Filename suffix before .json (default: '' -> pacing_envelope.json/summary.json; "
            "e.g. '_roles' -> pacing_envelope_roles.json/summary_roles.json)"
        ),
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
    parser.add_argument(
        "--include-role-shares",
        action="store_true",
        default=False,
        help=(
            "Opt-in role-aware fitting using ModernBertFastPathScorer (default: False, "
            "preserving length-only role_shares == {} behavior)."
        ),
    )
    parser.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help=f"Local HF release directory for ModernBertFastPathScorer (default: {DEFAULT_HF_MODEL_DIR})",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Device for ModernBertFastPathScorer when --include-role-shares is set (default: cuda)",
    )
    parser.add_argument(
        "--use-cautious-abstention",
        action="store_true",
        default=False,
        help=(
            "Map sentences below role_accept_tau to 'other' instead of using full top-1 "
            "predicted roles (default: False, matching live_analysis_server.py)."
        ),
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        validate_public_input_path(args.public_jsonl)
        validate_safe_out_dir(args.out_dir)
        out_prefix = _validate_out_prefix(args.out_prefix)

        if args.include_role_shares:
            role_scorer = make_modernbert_role_scorer(
                args.hf_model_dir,
                device=args.device,
                use_cautious_abstention=args.use_cautious_abstention,
            )
            envelope, build_stats = build_role_aware_pacing_envelope(
                args.public_jsonl,
                role_scorer=role_scorer,
                min_support=args.min_support,
            )
            placeholder_summary: dict[str, Any] = {
                "schema": "d192-live-pacing-envelope/1",
                "mode": "role_aware",
                "role_mode": build_stats["role_mode"],
                "basis": "LLM-built / public-OOD provisional (expert_count=0, $0.00 USD, not a gate verdict)",
                "offline": True,
                "computed_at": _utc_now_iso(),
                "build": build_stats,
            }
            envelope_path, _ = write_pacing_envelope_artifacts(
                envelope,
                placeholder_summary,
                args.out_dir,
                allow_role_shares=True,
                out_prefix=out_prefix,
            )
            verification = verify_role_aware_pacing_detector(
                envelope_path,
                args.public_jsonl,
                role_scorer=role_scorer,
                max_sections=args.max_verify_sections,
            )
            final_summary: dict[str, Any] = {
                "schema": "d192-live-pacing-envelope/1",
                "mode": "role_aware",
                "role_mode": build_stats["role_mode"],
                "basis": "LLM-built / public-OOD provisional (expert_count=0, $0.00 USD, not a gate verdict)",
                "offline": True,
                "computed_at": _utc_now_iso(),
                "envelope_path": str(envelope_path),
                "envelope_sha256": _sha256_file(envelope_path),
                "build": build_stats,
                "verification": verification,
            }
            write_pacing_envelope_artifacts(
                envelope,
                final_summary,
                args.out_dir,
                allow_role_shares=True,
                out_prefix=out_prefix,
            )
        else:
            envelope, build_stats = build_length_only_pacing_envelope(
                args.public_jsonl,
                min_support=args.min_support,
            )
            placeholder_summary = {
                "schema": "d192-live-pacing-envelope/1",
                "mode": "length_only",
                "basis": "public open-license OOD corpus (provisional, expert_count=0)",
                "offline": True,
                "computed_at": _utc_now_iso(),
                "build": build_stats,
            }
            envelope_path, _ = write_pacing_envelope_artifacts(
                envelope,
                placeholder_summary,
                args.out_dir,
                allow_role_shares=False,
                out_prefix=out_prefix,
            )
            verification = verify_live_pacing_detector(
                envelope_path,
                args.public_jsonl,
                max_sections=args.max_verify_sections,
            )
            final_summary = {
                "schema": "d192-live-pacing-envelope/1",
                "mode": "length_only",
                "basis": "public open-license OOD corpus (provisional, expert_count=0)",
                "offline": True,
                "computed_at": _utc_now_iso(),
                "envelope_path": str(envelope_path),
                "envelope_sha256": _sha256_file(envelope_path),
                "build": build_stats,
                "verification": verification,
            }
            write_pacing_envelope_artifacts(
                envelope,
                final_summary,
                args.out_dir,
                allow_role_shares=False,
                out_prefix=out_prefix,
            )
    except (OSError, ValueError, TypeError, AssertionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(final_summary, sort_keys=True, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
