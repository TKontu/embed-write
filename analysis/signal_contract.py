"""Canonical unified ``stw.signal/v2`` non-directive signal contract and Stage-2 LLM serializer.

Covers all four D-192 diagnostic signals plus objective D-194 paired repetition:
- ``redundancy`` (``subkind="repeated_passage"``, ``label="Repeated passage"``, symmetric ``pair``)
- ``contextual_density`` (``low_concrete_density``, ``framing_metadiscourse``, ``contextual_restatement``)
- ``section_pacing`` (``section_pacing_envelope``, ``length_outside_envelope``, ``role_share_outside_envelope``, ``level="section"``)
- ``cross_section_consistency`` (``quantity_conflict``, ``date_conflict``, ``factual_contradiction``, symmetric ``pair``)
- ``source_coverage`` (``unaddressed_source_item``, ``partial_source_coverage``, ``addressed_source_item``)

Invariants:
- I4: Every signal carries ``confidence``, ``method_ref``, and ``layer``.
- I8 & D-197: Unified non-directive validation across ``kind``, ``subkind``, ``label``,
  ``writer_note``, ``reasons``, and ``method_ref`` via ``analysis.signals.lint_non_directive_label``.
- I9: Offline stdlib + local ``analysis.signals`` only; zero network or GPU/torch imports.

Connections:
- ``build_signal_v2`` / ``validate_signal_v2``: unwired in ``service/live_analysis_server.py`` by design
  in R313/A831; wired in Wave 2 (``R313/A833``, ``LY-01-wire-modernbert-fast-path-live-server``).
- ``format_signals_for_llm_context``: unwired in Stage-2 ``AD-*`` by design; wired when Stage-2
  ``AD-02``/``AD-03``/``AD-08`` consume ``stw.signal/v2``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import re
from typing import Any

from analysis.signals import LAYERS, NON_DIRECTIVE_BANNED_TERMS, lint_non_directive_label

SIGNAL_SCHEMA_V2 = "stw.signal/v2"

VALID_LEVELS_V2: frozenset[str] = frozenset({"sentence", "block", "section", "document"})

SIGNAL_V2_SUBKINDS: dict[str, frozenset[str]] = {
    "redundancy": frozenset({"repeated_passage"}),
    "contextual_density": frozenset({
        "low_concrete_density",
        "framing_metadiscourse",
        "contextual_restatement",
    }),
    "section_pacing": frozenset({
        "section_pacing_envelope",
        "length_outside_envelope",
        "role_share_outside_envelope",
    }),
    "cross_section_consistency": frozenset({
        "quantity_conflict",
        "date_conflict",
        "factual_contradiction",
    }),
    "source_coverage": frozenset({
        "unaddressed_source_item",
        "partial_source_coverage",
        "addressed_source_item",
    }),
}

PAIRED_KINDS_V2: frozenset[str] = frozenset({"redundancy", "cross_section_consistency"})
GROUNDING_AND_CONSISTENCY_KINDS: frozenset[str] = frozenset({
    "source_coverage",
    "cross_section_consistency",
})
STRUCTURAL_AWARENESS_KINDS: frozenset[str] = frozenset({
    "contextual_density",
    "redundancy",
    "section_pacing",
})

EPISTEMIC_NOTICE_V2 = lint_non_directive_label(
    "Objective, non-directive observations for writer awareness only; not editorial "
    "prescriptions or automated editing instructions. Grounding and consistency items "
    "require human review and explicit diff approval; structural awareness items are "
    "strictly read-only context."
)

_INTERNAL_IDENTIFIERS_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:FluffCandidate|detect_fluff|redundancy)(?![A-Za-z0-9_])"
)


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _require_nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _require_unit_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return fval


def _validate_span(name: str, span: object) -> tuple[int, int]:
    if not isinstance(span, (tuple, list)) or len(span) != 2:
        raise ValueError(f"{name} must be a 2-item [start, end] span")
    start, end = span
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValueError(f"{name}[0] must be an int")
    if isinstance(end, bool) or not isinstance(end, int):
        raise ValueError(f"{name}[1] must be an int")
    if start < 0 or end < start:
        raise ValueError(f"{name} must satisfy 0 <= start <= end, got {(start, end)!r}")
    return (start, end)


@dataclass(frozen=True)
class PairedAnchor:
    """One side of a symmetric D-199 paired signal with surrounding paragraph context."""

    node_id: str
    section_id: str
    section_heading: str
    section_type: str
    sentence_text: str
    context_text: str
    highlight_span: tuple[int, int]
    mention_span: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_str("section_heading", self.section_heading)
        _require_nonempty_str("section_type", self.section_type)
        _require_nonempty_str("sentence_text", self.sentence_text)
        _require_nonempty_str("context_text", self.context_text)
        h_span = _validate_span("highlight_span", self.highlight_span)
        if h_span[1] > len(self.context_text):
            raise ValueError(
                f"highlight_span {h_span!r} exceeds context_text length {len(self.context_text)}"
            )
        object.__setattr__(self, "highlight_span", h_span)
        if self.mention_span is not None:
            m_span = _validate_span("mention_span", self.mention_span)
            object.__setattr__(self, "mention_span", m_span)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "section_id": self.section_id,
            "section_heading": self.section_heading,
            "section_type": self.section_type,
            "sentence_text": self.sentence_text,
            "context_text": self.context_text,
            "highlight_span": [self.highlight_span[0], self.highlight_span[1]],
        }
        if self.mention_span is not None:
            out["mention_span"] = [self.mention_span[0], self.mention_span[1]]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PairedAnchor:
        if not isinstance(data, Mapping):
            raise ValueError("PairedAnchor data must be a mapping")
        raw_mention = data.get("mention_span")
        return cls(
            node_id=data.get("node_id"),  # type: ignore[arg-type]
            section_id=data.get("section_id"),  # type: ignore[arg-type]
            section_heading=data.get("section_heading", ""),  # type: ignore[arg-type]
            section_type=data.get("section_type"),  # type: ignore[arg-type]
            sentence_text=data.get("sentence_text"),  # type: ignore[arg-type]
            context_text=data.get("context_text"),  # type: ignore[arg-type]
            highlight_span=data.get("highlight_span"),  # type: ignore[arg-type]
            mention_span=raw_mention,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SignalPair:
    """Symmetric pair of anchors for D-194 repetition and D-192 P2 consistency signals."""

    pair_id: str
    anchor_a: PairedAnchor
    anchor_b: PairedAnchor

    def __post_init__(self) -> None:
        _require_nonempty_str("pair_id", self.pair_id)
        if not isinstance(self.anchor_a, PairedAnchor):
            raise TypeError("anchor_a must be a PairedAnchor")
        if not isinstance(self.anchor_b, PairedAnchor):
            raise TypeError("anchor_b must be a PairedAnchor")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "anchor_a": self.anchor_a.to_dict(),
            "anchor_b": self.anchor_b.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalPair:
        if not isinstance(data, Mapping):
            raise ValueError("SignalPair data must be a mapping")
        return cls(
            pair_id=data.get("pair_id"),  # type: ignore[arg-type]
            anchor_a=PairedAnchor.from_dict(data.get("anchor_a")),  # type: ignore[arg-type]
            anchor_b=PairedAnchor.from_dict(data.get("anchor_b")),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SignalProvenance:
    """Provenance record distinguishing LLM-built provisional vs expert-judged signals."""

    basis: str
    expert_count: int
    calibration: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("basis", self.basis)
        _require_nonneg_int("expert_count", self.expert_count)
        if self.calibration is not None:
            if not isinstance(self.calibration, Mapping):
                raise ValueError("calibration must be a mapping or None")
            object.__setattr__(self, "calibration", dict(self.calibration))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "basis": self.basis,
            "expert_count": self.expert_count,
        }
        if self.calibration is not None:
            out["calibration"] = dict(self.calibration)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalProvenance:
        if not isinstance(data, Mapping):
            raise ValueError("SignalProvenance data must be a mapping")
        return cls(
            basis=data.get("basis"),  # type: ignore[arg-type]
            expert_count=data.get("expert_count"),  # type: ignore[arg-type]
            calibration=data.get("calibration"),
        )


def _lint_reasons(reasons: object) -> None:
    if reasons is None:
        return
    if isinstance(reasons, (str, bytes)) or not isinstance(reasons, (list, tuple)):
        raise ValueError("reasons must be a list or tuple of non-empty strings")
    for idx, item in enumerate(reasons):
        _require_nonempty_str(f"reasons[{idx}]", item)
        lint_non_directive_label(item)


def validate_signal_v2(signal: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return a normalized ``stw.signal/v2`` signal dict.

    Enforces schema identity, allowed kind/subkind combinations, paired anchor
    requirements (``redundancy``, ``cross_section_consistency``), section level
    for ``section_pacing``, and unified I8 + D-197 non-directive checks across
    ``kind``, ``subkind``, ``label``, ``writer_note``, ``reasons``, and ``method_ref``.
    """
    if not isinstance(signal, Mapping):
        raise ValueError("signal must be a mapping")
    schema = signal.get("schema")
    if schema != SIGNAL_SCHEMA_V2:
        raise ValueError(f"schema must be {SIGNAL_SCHEMA_V2!r}, got {schema!r}")

    node_id = _require_nonempty_str("node_id", signal.get("node_id"))
    level = _require_nonempty_str("level", signal.get("level"))
    if level not in VALID_LEVELS_V2:
        raise ValueError(f"level must be one of {sorted(VALID_LEVELS_V2)}, got {level!r}")

    kind = _require_nonempty_str("kind", signal.get("kind"))
    if kind not in SIGNAL_V2_SUBKINDS:
        raise ValueError(f"unsupported stw.signal/v2 kind {kind!r}")
    lint_non_directive_label(kind)

    subkind = _require_nonempty_str("subkind", signal.get("subkind"))
    if subkind not in SIGNAL_V2_SUBKINDS[kind]:
        raise ValueError(
            f"subkind {subkind!r} not allowed for kind {kind!r}; "
            f"expected one of {sorted(SIGNAL_V2_SUBKINDS[kind])}"
        )
    lint_non_directive_label(subkind)

    label = _require_nonempty_str("label", signal.get("label"))
    lint_non_directive_label(label)

    if kind == "redundancy" and label != "Repeated passage":
        raise ValueError(
            f"redundancy signal must use label 'Repeated passage' (D-194/D-197), got {label!r}"
        )
    if kind == "section_pacing" and level != "section":
        raise ValueError(f"section_pacing signal must have level='section', got {level!r}")

    confidence = _require_unit_float("confidence", signal.get("confidence"))
    method_ref = _require_nonempty_str("method_ref", signal.get("method_ref"))
    lint_non_directive_label(method_ref)

    layer = _require_nonempty_str("layer", signal.get("layer"))
    if layer not in LAYERS:
        raise ValueError(f"layer must be one of {LAYERS}, got {layer!r}")

    computed_at = _require_nonempty_str("computed_at", signal.get("computed_at"))
    provenance = SignalProvenance.from_dict(signal.get("provenance"))  # type: ignore[arg-type]

    raw_value = signal.get("value")
    if not isinstance(raw_value, Mapping):
        raise ValueError("value must be a mapping")

    observation = _require_nonempty_str("value.observation", raw_value.get("observation"))
    lint_non_directive_label(observation)

    section_id = _require_nonempty_str("value.section_id", raw_value.get("section_id"))
    section_heading = _require_str("value.section_heading", raw_value.get("section_heading", ""))
    section_type = _require_nonempty_str("value.section_type", raw_value.get("section_type"))

    raw_span = raw_value.get("span")
    span_list: list[int] | None = None
    if raw_span is not None:
        s_start, s_end = _validate_span("value.span", raw_span)
        span_list = [s_start, s_end]

    writer_note = _require_str("value.writer_note", raw_value.get("writer_note", ""))
    if writer_note.strip():
        lint_non_directive_label(writer_note)

    raw_evidence = raw_value.get("evidence", {})
    if not isinstance(raw_evidence, Mapping):
        raise ValueError("value.evidence must be a mapping")
    evidence = dict(raw_evidence)

    if "reasons" in raw_value:
        _lint_reasons(raw_value["reasons"])
    if "reasons" in evidence:
        _lint_reasons(evidence["reasons"])

    raw_pair = raw_value.get("pair")
    pair_dict: dict[str, Any] | None = None
    if raw_pair is not None:
        pair_dict = SignalPair.from_dict(raw_pair).to_dict()
    elif kind in PAIRED_KINDS_V2:
        raise ValueError(f"kind {kind!r} requires a symmetric value.pair (D-199)")

    normalized_value: dict[str, Any] = {
        "observation": observation,
        "section_id": section_id,
        "section_heading": section_heading,
        "section_type": section_type,
        "span": span_list,
        "writer_note": writer_note,
        "evidence": evidence,
    }
    if "reasons" in raw_value:
        normalized_value["reasons"] = list(raw_value["reasons"])
    if pair_dict is not None:
        normalized_value["pair"] = pair_dict

    return {
        "schema": SIGNAL_SCHEMA_V2,
        "node_id": node_id,
        "level": level,
        "kind": kind,
        "subkind": subkind,
        "label": label,
        "confidence": confidence,
        "method_ref": method_ref,
        "layer": layer,
        "computed_at": computed_at,
        "provenance": provenance.to_dict(),
        "value": normalized_value,
    }


def build_signal_v2(
    *,
    node_id: str,
    level: str,
    kind: str,
    subkind: str,
    label: str,
    confidence: float,
    method_ref: str,
    layer: str,
    computed_at: str,
    provenance: SignalProvenance | Mapping[str, Any],
    observation: str,
    section_id: str,
    section_heading: str = "",
    section_type: str = "other",
    span: tuple[int, int] | list[int] | None = None,
    writer_note: str = "",
    evidence: Mapping[str, Any] | None = None,
    pair: SignalPair | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and validate a canonical ``stw.signal/v2`` payload."""
    prov_dict = provenance.to_dict() if isinstance(provenance, SignalProvenance) else provenance
    pair_dict = pair.to_dict() if isinstance(pair, SignalPair) else pair
    value: dict[str, Any] = {
        "observation": observation,
        "section_id": section_id,
        "section_heading": section_heading,
        "section_type": section_type,
        "span": list(span) if span is not None else None,
        "writer_note": writer_note,
        "evidence": dict(evidence) if evidence is not None else {},
    }
    if pair_dict is not None:
        value["pair"] = pair_dict

    candidate: dict[str, Any] = {
        "schema": SIGNAL_SCHEMA_V2,
        "node_id": node_id,
        "level": level,
        "kind": kind,
        "subkind": subkind,
        "label": label,
        "confidence": confidence,
        "method_ref": method_ref,
        "layer": layer,
        "computed_at": computed_at,
        "provenance": prov_dict,
        "value": value,
    }
    return validate_signal_v2(candidate)


def _strip_internal_identifiers(obj: Any) -> Any:
    """Recursively scrub internal Python identifiers from LLM-facing evidence payloads."""
    if isinstance(obj, str):
        cleaned = _INTERNAL_IDENTIFIERS_RE.sub("", obj).strip()
        return cleaned
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _INTERNAL_IDENTIFIERS_RE.search(key_str):
                continue
            if isinstance(v, str) and _INTERNAL_IDENTIFIERS_RE.fullmatch(v.strip()):
                continue
            out[key_str] = _strip_internal_identifiers(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [
            _strip_internal_identifiers(item)
            for item in obj
            if not (isinstance(item, str) and _INTERNAL_IDENTIFIERS_RE.fullmatch(item.strip()))
        ]
    return obj


def format_signals_for_llm_context(
    signals: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Serialize ``stw.signal/v2`` signals into a non-directive Stage-2 LLM context envelope.

    Unwired in Stage-2 ``AD-*`` by design; wired when ``AD-02``/``AD-03``/``AD-08``
    consume ``stw.signal/v2``. Strips internal identifiers (``FluffCandidate``,
    ``detect_fluff``, ``redundancy``), attaches the mandatory non-directive
    ``epistemic_notice``, and splits signals into ``grounding_and_consistency``
    (``source_coverage``, ``cross_section_consistency``) vs
    ``structural_awareness_only`` (``contextual_density``, ``repeated_passage``,
    ``section_pacing``).
    """
    grounding_and_consistency: list[dict[str, Any]] = []
    structural_awareness_only: list[dict[str, Any]] = []

    for raw_sig in signals:
        sig = validate_signal_v2(raw_sig)
        raw_kind = sig["kind"]
        llm_kind = "repeated_passage" if raw_kind == "redundancy" else raw_kind
        val = sig["value"]
        llm_entry: dict[str, Any] = {
            "node_id": sig["node_id"],
            "level": sig["level"],
            "kind": llm_kind,
            "subkind": sig["subkind"],
            "label": sig["label"],
            "confidence": sig["confidence"],
            "layer": sig["layer"],
            "provenance": sig["provenance"],
            "observation": _strip_internal_identifiers(val["observation"]),
            "section_id": val["section_id"],
            "section_heading": val["section_heading"],
            "section_type": val["section_type"],
            "writer_note": _strip_internal_identifiers(val["writer_note"]),
            "evidence": _strip_internal_identifiers(val["evidence"]),
        }
        if val["span"] is not None:
            llm_entry["span"] = val["span"]
        if "pair" in val:
            llm_entry["pair"] = val["pair"]

        if raw_kind in GROUNDING_AND_CONSISTENCY_KINDS:
            grounding_and_consistency.append(llm_entry)
        elif raw_kind in STRUCTURAL_AWARENESS_KINDS:
            structural_awareness_only.append(llm_entry)

    return {
        "schema": SIGNAL_SCHEMA_V2,
        "epistemic_notice": EPISTEMIC_NOTICE_V2,
        "grounding_and_consistency": grounding_and_consistency,
        "structural_awareness_only": structural_awareness_only,
    }


__all__ = [
    "EPISTEMIC_NOTICE_V2",
    "GROUNDING_AND_CONSISTENCY_KINDS",
    "NON_DIRECTIVE_BANNED_TERMS",
    "PAIRED_KINDS_V2",
    "SIGNAL_SCHEMA_V2",
    "SIGNAL_V2_SUBKINDS",
    "STRUCTURAL_AWARENESS_KINDS",
    "VALID_LEVELS_V2",
    "PairedAnchor",
    "SignalPair",
    "SignalProvenance",
    "build_signal_v2",
    "format_signals_for_llm_context",
    "lint_non_directive_label",
    "validate_signal_v2",
]
