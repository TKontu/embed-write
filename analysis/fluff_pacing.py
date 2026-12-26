"""D-192 Priority 1 (reconciled under D-197): Contextual Density / Restatement and Move-Budget Pacing.

Pure-CPU, offline (invariant I9) diagnostic helpers reusing local ``analysis.*``
primitives without importing ``torch`` or mutating ``analysis.signals``'s
registered signal-kind table:

1. **Contextual Density & Restatement (D-197 objective, descriptive taxonomy):**
   Fast structural-metadiscourse check over ``SentenceInfo`` records combining:
   - metadiscourse role (``other``, ``signposting_or_metadiscourse``) with zero
     substantive marks;
   - low concrete-entity / numeric density (consuming
     ``analysis.numbers.extract_quantities`` plus a capitalized/technical-term
     heuristic); and
   - deterministic section-framing / metadiscourse phrase patterns.
   Optionally runs a pluggable unidirectional entailment callable
   ``entailment_fn(preceding_context, sentence) -> float`` (e.g. DeBERTa-NLI)
   to surface ``contextual_restatement`` sentences already entailed by preceding
   section context.

2. **Move-Budget & Length Pacing:**
   Streaming deterministic empirical envelopes per ``section_type`` over
   ``SectionProfile`` records (``word_count``, ``sentence_count``, and per-role
   shares) with distinct-document ``min_support`` gating (default ``5``,
   suppressing hints below support like ``SQ-04``) and lossless JSON
   ``to_dict`` / ``from_dict`` round-tripping.

Invariants:
- I4: ``DiagnosticSignal`` carries ``confidence``, ``method_ref``, and ``layer``.
- I6: Default flags (``DEFAULT_FLUFF_FLAG``, ``DEFAULT_PACING_FLAG``) are off.
- I8 & D-197: Zero I8 banned words (``quality``, ``score``, ``correct``,
  ``coherence``) and zero D-197 judgmental/prescriptive terms (``filler``,
  ``fluff``, ``cuttable``, ``trim``, ``keep``, ``cut``, ``delete``, ``remove``,
  ``rewrite``) in any display name, signal kind, reason token, field name, hint
  message, or payload key/value.
- I9: Offline stdlib + local ``analysis.*`` only; zero network calls.

Scale:
- ``detect_fluff`` streams sentences in one pass with O(context_window) memory
  for the active section's preceding text.
- ``fit_pacing_envelope`` streams ``SectionProfile`` records in one pass,
  retaining only compact scalar lists per section type before summarizing into
  fixed-grid quantile distributions.

Unwired by design in the editor/service layer until live wiring under D-197.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from types import MappingProxyType
from typing import Any

from analysis.numbers import extract_quantities
from analysis.signal_gates import SignalFlag
from analysis.signals import (
    BANNED_WORDS,
    LAYERS,
    NON_DIRECTIVE_BANNED_TERMS,
    lint_display_name,
    lint_non_directive_label,
)


SUBSTANTIVE_MARKS = frozenset({
    "hedged",
    "cites_source",
    "quantified",
    "evaluative",
    "comparative_or_contrastive",
    "causal_or_explanatory",
    "states_own_conclusion",
})

METADISCOURSE_ROLES = frozenset({
    "other",
    "signposting_or_metadiscourse",
})
CONTEXTUAL_DENSITY_ROLES = METADISCOURSE_ROLES
# Backward-compatible alias for callers importing the previous constant name.
FILLER_ROLES = CONTEXTUAL_DENSITY_ROLES

CONTEXTUAL_DENSITY_DISPLAY_NAME = lint_non_directive_label("Contextual density")
FLUFF_DISPLAY_NAME = CONTEXTUAL_DENSITY_DISPLAY_NAME
PACING_DISPLAY_NAME = lint_non_directive_label("Section pacing")
FLUFF_METHOD_REF = "d192-contextual-density-v1"
PACING_METHOD_REF = "d192-move-budget-pacing-v1"

DEFAULT_MIN_SUPPORT = 5
DEFAULT_ENTAILMENT_THRESHOLD = 0.85
DEFAULT_MAX_CONCRETE_DENSITY = 0.08
DEFAULT_LOW_QUANTILE = 0.10
DEFAULT_HIGH_QUANTILE = 0.90
DEFAULT_CONTEXT_WINDOW = 3
DEFAULT_QUANTILE_GRID = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Flag-gated off by default per invariant I6.
DEFAULT_FLUFF_FLAG = SignalFlag("contextual_density", ("G-04",), enabled=False)
DEFAULT_PACING_FLAG = SignalFlag("section_pacing", ("G-04",), enabled=False)

_BOUND_TOL = 1e-12

# Deterministic section-framing and metadiscourse phrase patterns.
_FRAMING_PHRASE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("it_is_important_to_note", re.compile(
        r"\bit\s+is\s+(?:important|worth|useful|helpful|essential|necessary)\s+"
        r"to\s+(?:note|mention|point\s+out|remember|emphasize|highlight)\s+that\b",
        re.IGNORECASE,
    )),
    ("it_should_be_noted", re.compile(
        r"\bit\s+(?:should|must|can)\s+be\s+(?:noted|mentioned|emphasized|pointed\s+out)\s+that\b",
        re.IGNORECASE,
    )),
    ("in_this_section_discuss", re.compile(
        r"\bin\s+this\s+(?:section|chapter|part|subsection)\s*,?\s*"
        r"(?:we\s+(?:will\s+)?(?:discuss|present|examine|explore|describe|outline|review|address)|"
        r"the\s+following\s+is\s+discussed)\b",
        re.IGNORECASE,
    )),
    ("section_overview_frame", re.compile(
        r"\b(?:this\s+(?:section|chapter|subsection)\s+(?:provides\s+an\s+overview\s+of|aims\s+to|focuses\s+on)|"
        r"the\s+(?:aim|purpose|goal)\s+of\s+this\s+(?:section|subsection)\s+is\s+to|"
        r"the\s+following\s+(?:section|subsection)\s+(?:will\s+)?(?:discuss|describe|outline|present))\b",
        re.IGNORECASE,
    )),
    ("as_mentioned_above", re.compile(
        r"\bas\s+(?:mentioned|noted|stated|discussed|described|outlined)\s+"
        r"(?:above|earlier|previously|before)\b",
        re.IGNORECASE,
    )),
    ("needless_to_say", re.compile(
        r"\b(?:needless\s+to\s+say|it\s+goes\s+without\s+saying|at\s+the\s+end\s+of\s+the\s+day)\b",
        re.IGNORECASE,
    )),
    ("general_framing_phrase", re.compile(
        r"\b(?:in\s+general\s+terms|broadly\s+speaking|generally\s+speaking|"
        r"in\s+order\s+to\s+better\s+understand|we\s+now\s+turn\s+to|let\s+us\s+now\s+consider)\b",
        re.IGNORECASE,
    )),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-_/.]*")
_INLINE_CITATION_RE = re.compile(
    r"(?:\[\s*\d+(?:\s*[-,]\s*\d+)*\s*\]|\([A-Z][A-Za-z\-]+(?:\s+et\s+al\.)?,?\s*(?:19|20)\d{2}[a-z]?\))"
)
_TECHNICAL_TOKEN_RE = re.compile(
    r"^(?:"
    r"[A-Z]{2,}(?:-[A-Za-z0-9]+)*"          # acronyms: EU, GDP, CO2, ISO
    r"|[A-Za-z]+[-_][A-Za-z0-9]+"           # hyphen/underscore technical terms: bge-m3, COVID-19
    r"|[a-z]+[A-Z][A-Za-z0-9]*"             # camelCase/mixed: mRNA, DeBERTa
    r"|[A-Z][a-z]+[A-Z][A-Za-z0-9]*"        # PascalCase/internal caps: DeBERTa, LoRA
    r"|[A-Za-z]+\d+[A-Za-z0-9]*"            # alphanumeric codes: PM2, v2, G04
    r")$"
)


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _require_pos_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an int >= 1")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be a finite number")
    return fval


def _require_unit_float(name: str, value: object, *, allow_zero: bool = True) -> float:
    fval = _require_finite_float(name, value)
    low_ok = fval >= 0.0 if allow_zero else fval > 0.0
    if not (low_ok and fval <= 1.0):
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be a finite number in {bound}")
    return fval


def _normalize_str_tuple(name: str, values: object, *, allow_empty: bool = True) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{name} must be an iterable of non-empty strings")
    out: list[str] = []
    for item in values:
        out.append(_require_nonempty_str(f"{name} item", item))
    if not allow_empty and not out:
        raise ValueError(f"{name} must not be empty")
    return tuple(out)


@dataclass(frozen=True)
class SentenceInfo:
    node_id: str
    section_id: str
    section_type: str
    text: str
    role: str
    marks: tuple[str, ...] = ()
    word_count: int | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("section_type", self.section_type)
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        _require_nonempty_str("role", self.role)
        normalized_marks = _normalize_str_tuple("marks", self.marks, allow_empty=True)
        object.__setattr__(self, "marks", normalized_marks)
        if self.word_count is None:
            object.__setattr__(self, "word_count", len(self.text.split()))
        else:
            _require_nonneg_int("word_count", self.word_count)


@dataclass(frozen=True)
class ContextualDensityObservation:
    node_id: str
    section_id: str
    reasons: tuple[str, ...]
    confidence: float
    entailment_prob: float | None = None
    matched_patterns: tuple[str, ...] = ()
    concrete_density: float | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        reasons = _normalize_str_tuple("reasons", self.reasons, allow_empty=False)
        object.__setattr__(self, "reasons", reasons)
        conf = _require_unit_float("confidence", self.confidence)
        object.__setattr__(self, "confidence", conf)
        if self.entailment_prob is not None:
            prob = _require_unit_float("entailment_prob", self.entailment_prob)
            object.__setattr__(self, "entailment_prob", prob)
        patterns = _normalize_str_tuple("matched_patterns", self.matched_patterns, allow_empty=True)
        object.__setattr__(self, "matched_patterns", patterns)
        if self.concrete_density is not None:
            density = _require_finite_float("concrete_density", self.concrete_density)
            if density < 0.0:
                raise ValueError("concrete_density must be non-negative")
            object.__setattr__(self, "concrete_density", density)

    def to_payload(self) -> dict[str, Any]:
        parts = [f"reasons: {', '.join(self.reasons)}"]
        if self.matched_patterns:
            parts.append(f"patterns: {', '.join(self.matched_patterns)}")
        if self.entailment_prob is not None:
            parts.append(f"entailment_prob={self.entailment_prob:.3f}")
        observation = f"Contextual density observation ({'; '.join(parts)})."
        return {
            "node_id": self.node_id,
            "section_id": self.section_id,
            "display_name": CONTEXTUAL_DENSITY_DISPLAY_NAME,
            "reasons": list(self.reasons),
            "confidence": self.confidence,
            "entailment_prob": self.entailment_prob,
            "matched_patterns": list(self.matched_patterns),
            "concrete_density": self.concrete_density,
            "observation": observation,
            "summary": observation,
        }


# Backward-compatible alias for callers importing the previous class name.
FluffCandidate = ContextualDensityObservation


@dataclass(frozen=True)
class DiagnosticSignal:
    """Diagnostic-only signal envelope (I4, I6, I8) without mutating analysis.signals."""

    node_id: str
    level: str
    kind: str
    display_name: str
    value: dict[str, Any]
    confidence: float
    method_ref: str
    layer: str
    computed_at: str

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        if self.level not in ("sentence", "section"):
            raise ValueError("level must be 'sentence' or 'section'")
        _require_nonempty_str("kind", self.kind)
        lint_non_directive_label(self.kind)
        lint_non_directive_label(self.display_name)
        if not isinstance(self.value, dict):
            raise TypeError("value must be a dict")
        conf = _require_unit_float("confidence", self.confidence)
        object.__setattr__(self, "confidence", conf)
        _require_nonempty_str("method_ref", self.method_ref)
        if self.layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, got {self.layer!r}")
        _require_nonempty_str("computed_at", self.computed_at)

    def to_payload(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "level": self.level,
            "kind": self.kind,
            "display_name": self.display_name,
            "value": dict(self.value),
            "confidence": self.confidence,
            "method_ref": self.method_ref,
            "layer": self.layer,
            "computed_at": self.computed_at,
        }


def match_framing_phrases(text: str) -> tuple[str, ...]:
    """Return deterministic section-framing / metadiscourse pattern names."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return tuple(name for name, pat in _FRAMING_PHRASE_PATTERNS if pat.search(text))


# Backward-compatible alias for callers importing the previous function name.
match_throat_clearing = match_framing_phrases


def count_concrete_entities(text: str) -> tuple[int, int]:
    """Return ``(n_quantities, n_concrete_terms)`` using local deterministic rules.

    Consumes ``analysis.numbers.extract_quantities`` for numeric quantities and a
    lightweight proper-noun / technical-term / inline-citation heuristic for
    non-numeric concrete entities.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        quantities = extract_quantities(text)
        n_quantities = len(quantities)
        qty_spans = [q.span for q in quantities]
    except ValueError:
        # Overflowing numeric literal still counts as concrete numeric content.
        n_quantities = 1
        qty_spans = []

    n_terms = len(_INLINE_CITATION_RE.findall(text))
    for idx, match in enumerate(_TOKEN_RE.finditer(text)):
        start, end = match.span()
        if any(qs <= start and end <= qe for qs, qe in qty_spans):
            continue
        token = match.group(0)
        if _TECHNICAL_TOKEN_RE.match(token):
            n_terms += 1
        elif idx > 0 and len(token) > 1 and token[0].isupper() and token[1:].islower():
            # Non-sentence-initial capitalized word (proper noun heuristic).
            n_terms += 1
    return n_quantities, n_terms


def detect_contextual_density(
    sentences: Iterable[SentenceInfo],
    *,
    entailment_fn: Callable[[str, str], float] | None = None,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    max_concrete_density: float = DEFAULT_MAX_CONCRETE_DENSITY,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> tuple[ContextualDensityObservation, ...]:
    """Detect metadiscourse/low-contextual-density and contextual-restatement sentences in one pass."""
    if entailment_fn is not None and not callable(entailment_fn):
        raise TypeError("entailment_fn must be callable or None")
    threshold = _require_unit_float("entailment_threshold", entailment_threshold, allow_zero=False)
    density_cap = _require_unit_float("max_concrete_density", max_concrete_density, allow_zero=True)
    window = _require_pos_int("context_window", context_window)

    candidates: list[ContextualDensityObservation] = []
    active_section: str | None = None
    preceding: deque[str] = deque(maxlen=window)
    score_batch = getattr(entailment_fn, "score_batch", None) if entailment_fn is not None else None

    if entailment_fn is not None and callable(score_batch):
        staged: list[tuple[SentenceInfo, list[str], float, tuple[str, ...], float, int | None]] = []
        nli_pairs: list[tuple[str, str]] = []
        for sentence in sentences:
            if not isinstance(sentence, SentenceInfo):
                raise TypeError(f"expected SentenceInfo, got {type(sentence).__name__}")
            if sentence.section_id != active_section:
                active_section = sentence.section_id
                preceding.clear()

            has_substantive_mark = bool(set(sentence.marks) & SUBSTANTIVE_MARKS)
            is_metadiscourse_role = sentence.role in METADISCOURSE_ROLES
            n_qty, n_terms = count_concrete_entities(sentence.text)
            denom = max(sentence.word_count or 0, 1)
            concrete_density = (n_qty + n_terms) / denom
            low_density = (n_qty == 0) and (concrete_density <= density_cap)
            matched_patterns = match_framing_phrases(sentence.text)

            reasons: list[str] = []
            structural_conf = 0.0

            if is_metadiscourse_role and not has_substantive_mark and low_density:
                if matched_patterns:
                    reasons.extend((
                        "metadiscourse_role",
                        "low_contextual_density",
                        "framing_phrase",
                    ))
                    structural_conf = 0.85 if sentence.role == "signposting_or_metadiscourse" else 0.80
                elif sentence.role == "signposting_or_metadiscourse":
                    reasons.extend((
                        "metadiscourse_role",
                        "low_contextual_density",
                    ))
                    structural_conf = 0.65

            pair_idx: int | None = None
            if preceding:
                pair_idx = len(nli_pairs)
                nli_pairs.append((" ".join(preceding), sentence.text))

            staged.append((sentence, reasons, structural_conf, matched_patterns, concrete_density, pair_idx))

            if sentence.text.strip():
                preceding.append(sentence.text.strip())

        batch_probs = score_batch(nli_pairs) if nli_pairs else []
        if len(batch_probs) != len(nli_pairs):
            raise ValueError(
                f"entailment_fn.score_batch returned {len(batch_probs)} results for {len(nli_pairs)} pairs"
            )

        for sentence, reasons, structural_conf, matched_patterns, concrete_density, pair_idx in staged:
            entailment_prob: float | None = None
            if pair_idx is not None:
                entailment_prob = _require_unit_float("entailment_fn result", batch_probs[pair_idx])
                if entailment_prob >= threshold:
                    reasons.append("contextual_restatement")

            if reasons:
                conf = max(structural_conf, entailment_prob or 0.0)
                candidates.append(
                    ContextualDensityObservation(
                        node_id=sentence.node_id,
                        section_id=sentence.section_id,
                        reasons=tuple(reasons),
                        confidence=conf,
                        entailment_prob=entailment_prob,
                        matched_patterns=matched_patterns,
                        concrete_density=round(concrete_density, 6),
                    )
                )

        return tuple(candidates)

    for sentence in sentences:
        if not isinstance(sentence, SentenceInfo):
            raise TypeError(f"expected SentenceInfo, got {type(sentence).__name__}")
        if sentence.section_id != active_section:
            active_section = sentence.section_id
            preceding.clear()

        has_substantive_mark = bool(set(sentence.marks) & SUBSTANTIVE_MARKS)
        is_metadiscourse_role = sentence.role in METADISCOURSE_ROLES
        n_qty, n_terms = count_concrete_entities(sentence.text)
        denom = max(sentence.word_count or 0, 1)
        concrete_density = (n_qty + n_terms) / denom
        low_density = (n_qty == 0) and (concrete_density <= density_cap)
        matched_patterns = match_framing_phrases(sentence.text)

        reasons: list[str] = []
        structural_conf = 0.0

        if is_metadiscourse_role and not has_substantive_mark and low_density:
            if matched_patterns:
                reasons.extend((
                    "metadiscourse_role",
                    "low_contextual_density",
                    "framing_phrase",
                ))
                structural_conf = 0.85 if sentence.role == "signposting_or_metadiscourse" else 0.80
            elif sentence.role == "signposting_or_metadiscourse":
                reasons.extend((
                    "metadiscourse_role",
                    "low_contextual_density",
                ))
                structural_conf = 0.65

        entailment_prob: float | None = None
        if entailment_fn is not None and preceding:
            context_text = " ".join(preceding)
            raw_prob = entailment_fn(context_text, sentence.text)
            entailment_prob = _require_unit_float("entailment_fn result", raw_prob)
            if entailment_prob >= threshold:
                reasons.append("contextual_restatement")

        if reasons:
            conf = max(structural_conf, entailment_prob or 0.0)
            candidates.append(
                ContextualDensityObservation(
                    node_id=sentence.node_id,
                    section_id=sentence.section_id,
                    reasons=tuple(reasons),
                    confidence=conf,
                    entailment_prob=entailment_prob,
                    matched_patterns=matched_patterns,
                    concrete_density=round(concrete_density, 6),
                )
            )

        if sentence.text.strip():
            preceding.append(sentence.text.strip())

    return tuple(candidates)


# Backward-compatible alias for callers importing the previous function name.
detect_fluff = detect_contextual_density


def contextual_density_to_signals(
    candidates: Iterable[ContextualDensityObservation],
    *,
    flag: SignalFlag = DEFAULT_FLUFF_FLAG,
    computed_at: str = "",
    layer: str = "provisional",
    method_ref: str = FLUFF_METHOD_REF,
) -> tuple[DiagnosticSignal, ...]:
    """Convert ``ContextualDensityObservation`` objects to ``DiagnosticSignal`` when enabled."""
    if not isinstance(flag, SignalFlag):
        raise TypeError("flag must be a SignalFlag")
    if not flag.enabled:
        return ()
    out: list[DiagnosticSignal] = []
    for cand in candidates:
        if not isinstance(cand, ContextualDensityObservation):
            raise TypeError(f"expected ContextualDensityObservation, got {type(cand).__name__}")
        out.append(
            DiagnosticSignal(
                node_id=cand.node_id,
                level="sentence",
                kind=flag.kind,
                display_name=CONTEXTUAL_DENSITY_DISPLAY_NAME,
                value=cand.to_payload(),
                confidence=cand.confidence,
                method_ref=method_ref,
                layer=layer,
                computed_at=computed_at,
            )
        )
    return tuple(out)


# Backward-compatible alias for callers importing the previous function name.
fluff_candidates_to_signals = contextual_density_to_signals


# ---------------------------------------------------------------------------
# Move-Budget & Length Pacing Envelopes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SectionProfile:
    doc_id: str
    section_id: str
    section_type: str
    word_count: int
    sentence_count: int
    role_counts: Mapping[str, int]

    def __post_init__(self) -> None:
        _require_nonempty_str("doc_id", self.doc_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("section_type", self.section_type)
        _require_nonneg_int("word_count", self.word_count)
        _require_nonneg_int("sentence_count", self.sentence_count)
        if not isinstance(self.role_counts, Mapping):
            raise TypeError("role_counts must be a mapping")
        cleaned: dict[str, int] = {}
        total_roles = 0
        for role, count in self.role_counts.items():
            key = _require_nonempty_str("role_counts key", role)
            val = _require_nonneg_int(f"role_counts[{key!r}]", count)
            cleaned[key] = val
            total_roles += val
        if total_roles > self.sentence_count:
            raise ValueError(
                f"sum(role_counts)={total_roles} exceeds sentence_count={self.sentence_count}"
            )
        object.__setattr__(self, "role_counts", MappingProxyType(dict(sorted(cleaned.items()))))


def _empirical_quantile(sorted_values: list[float], q: float) -> float:
    n = len(sorted_values)
    if n == 0:
        raise ValueError("cannot compute quantile of empty sequence")
    if n == 1:
        return sorted_values[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


@dataclass(frozen=True)
class EmpiricalDistribution:
    count: int
    quantiles: Mapping[float, float]
    min_value: float
    max_value: float

    def __post_init__(self) -> None:
        _require_pos_int("count", self.count)
        min_v = _require_finite_float("min_value", self.min_value)
        max_v = _require_finite_float("max_value", self.max_value)
        if min_v > max_v:
            raise ValueError("min_value cannot exceed max_value")
        object.__setattr__(self, "min_value", min_v)
        object.__setattr__(self, "max_value", max_v)
        if not isinstance(self.quantiles, Mapping) or not self.quantiles:
            raise ValueError("quantiles must be a non-empty mapping")
        cleaned: dict[float, float] = {}
        for k, v in self.quantiles.items():
            qf = _require_unit_float("quantile key", k)
            vf = _require_finite_float("quantile value", v)
            cleaned[qf] = vf
        object.__setattr__(self, "quantiles", MappingProxyType(dict(sorted(cleaned.items()))))

    @classmethod
    def from_samples(
        cls,
        values: Iterable[float],
        *,
        grid: Iterable[float] = DEFAULT_QUANTILE_GRID,
    ) -> EmpiricalDistribution:
        xs = sorted(_require_finite_float("sample", v) for v in values)
        if not xs:
            raise ValueError("values must be non-empty")
        qs = sorted({_require_unit_float("grid quantile", q) for q in grid})
        if not qs:
            raise ValueError("grid must be non-empty")
        table = {q: _empirical_quantile(xs, q) for q in qs}
        return cls(count=len(xs), quantiles=table, min_value=xs[0], max_value=xs[-1])

    def quantile(self, q: float) -> float:
        qf = _require_unit_float("q", q)
        if qf in self.quantiles:
            return self.quantiles[qf]
        points: list[tuple[float, float]] = [(0.0, self.min_value)]
        for k, v in self.quantiles.items():
            if 0.0 < k < 1.0:
                points.append((k, v))
        points.append((1.0, self.max_value))
        points.sort(key=lambda p: p[0])
        for i in range(len(points) - 1):
            q0, v0 = points[i]
            q1, v1 = points[i + 1]
            if q0 <= qf <= q1:
                if q1 == q0:
                    return v0
                frac = (qf - q0) / (q1 - q0)
                return v0 + frac * (v1 - v0)
        return self.max_value

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "quantiles": {f"{k:.6g}": v for k, v in self.quantiles.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EmpiricalDistribution:
        if not isinstance(data, Mapping):
            raise ValueError("distribution data must be a mapping")
        raw_q = data.get("quantiles")
        if not isinstance(raw_q, Mapping) or not raw_q:
            raise ValueError("distribution quantiles must be a non-empty mapping")
        parsed_q: dict[float, float] = {}
        for k, v in raw_q.items():
            try:
                qf = float(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid quantile key {k!r}") from exc
            parsed_q[qf] = _require_finite_float("quantile value", v)
        return cls(
            count=data.get("count"),  # type: ignore[arg-type]
            quantiles=parsed_q,
            min_value=data.get("min_value"),  # type: ignore[arg-type]
            max_value=data.get("max_value"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class SectionTypeEnvelope:
    section_type: str
    n_docs: int
    n_sections: int
    word_count: EmpiricalDistribution
    sentence_count: EmpiricalDistribution
    role_shares: Mapping[str, EmpiricalDistribution]

    def __post_init__(self) -> None:
        _require_nonempty_str("section_type", self.section_type)
        _require_pos_int("n_docs", self.n_docs)
        _require_pos_int("n_sections", self.n_sections)
        if not isinstance(self.word_count, EmpiricalDistribution):
            raise TypeError("word_count must be an EmpiricalDistribution")
        if not isinstance(self.sentence_count, EmpiricalDistribution):
            raise TypeError("sentence_count must be an EmpiricalDistribution")
        if not isinstance(self.role_shares, Mapping):
            raise TypeError("role_shares must be a mapping")
        cleaned: dict[str, EmpiricalDistribution] = {}
        for role, dist in self.role_shares.items():
            key = _require_nonempty_str("role_shares key", role)
            if not isinstance(dist, EmpiricalDistribution):
                raise TypeError(f"role_shares[{key!r}] must be an EmpiricalDistribution")
            cleaned[key] = dist
        object.__setattr__(self, "role_shares", MappingProxyType(dict(sorted(cleaned.items()))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_type": self.section_type,
            "n_docs": self.n_docs,
            "n_sections": self.n_sections,
            "word_count": self.word_count.to_dict(),
            "sentence_count": self.sentence_count.to_dict(),
            "role_shares": {r: d.to_dict() for r, d in self.role_shares.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SectionTypeEnvelope:
        if not isinstance(data, Mapping):
            raise ValueError("section envelope data must be a mapping")
        raw_roles = data.get("role_shares", {})
        if not isinstance(raw_roles, Mapping):
            raise ValueError("role_shares must be a mapping")
        return cls(
            section_type=data.get("section_type"),  # type: ignore[arg-type]
            n_docs=data.get("n_docs"),  # type: ignore[arg-type]
            n_sections=data.get("n_sections"),  # type: ignore[arg-type]
            word_count=EmpiricalDistribution.from_dict(data.get("word_count")),  # type: ignore[arg-type]
            sentence_count=EmpiricalDistribution.from_dict(data.get("sentence_count")),  # type: ignore[arg-type]
            role_shares={
                role: EmpiricalDistribution.from_dict(dist)
                for role, dist in raw_roles.items()
            },
        )


@dataclass(frozen=True)
class PacingEnvelope:
    min_support: int
    sections: Mapping[str, SectionTypeEnvelope]

    def __post_init__(self) -> None:
        _require_pos_int("min_support", self.min_support)
        if not isinstance(self.sections, Mapping):
            raise TypeError("sections must be a mapping")
        cleaned: dict[str, SectionTypeEnvelope] = {}
        for sec_type, env in self.sections.items():
            key = _require_nonempty_str("sections key", sec_type)
            if not isinstance(env, SectionTypeEnvelope):
                raise TypeError(f"sections[{key!r}] must be a SectionTypeEnvelope")
            if env.section_type != key:
                raise ValueError(f"section_type mismatch: key={key!r} vs {env.section_type!r}")
            cleaned[key] = env
        object.__setattr__(self, "sections", MappingProxyType(dict(sorted(cleaned.items()))))

    def is_supported(self, section_type: str, *, min_support: int | None = None) -> bool:
        threshold = self.min_support if min_support is None else _require_pos_int("min_support", min_support)
        env = self.sections.get(section_type)
        return env is not None and env.n_docs >= threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "min_support": self.min_support,
            "sections": {k: v.to_dict() for k, v in self.sections.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PacingEnvelope:
        if not isinstance(data, Mapping):
            raise ValueError("envelope data must be a mapping")
        raw_sections = data.get("sections")
        if not isinstance(raw_sections, Mapping):
            raise ValueError("envelope sections must be a mapping")
        return cls(
            min_support=data.get("min_support"),  # type: ignore[arg-type]
            sections={
                k: SectionTypeEnvelope.from_dict(v)
                for k, v in raw_sections.items()
            },
        )


@dataclass(frozen=True)
class PacingHint:
    section_id: str
    section_type: str
    metric: str
    direction: str
    observed: float
    low_bound: float
    high_bound: float
    low_quantile: float
    high_quantile: float
    n_docs: int
    n_sections: int
    message: str

    def __post_init__(self) -> None:
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("section_type", self.section_type)
        _require_nonempty_str("metric", self.metric)
        if self.direction not in ("above_envelope", "below_envelope"):
            raise ValueError("direction must be 'above_envelope' or 'below_envelope'")
        object.__setattr__(self, "observed", _require_finite_float("observed", self.observed))
        object.__setattr__(self, "low_bound", _require_finite_float("low_bound", self.low_bound))
        object.__setattr__(self, "high_bound", _require_finite_float("high_bound", self.high_bound))
        lq = _require_unit_float("low_quantile", self.low_quantile)
        hq = _require_unit_float("high_quantile", self.high_quantile)
        if not lq < hq:
            raise ValueError("low_quantile must be strictly less than high_quantile")
        object.__setattr__(self, "low_quantile", lq)
        object.__setattr__(self, "high_quantile", hq)
        _require_pos_int("n_docs", self.n_docs)
        _require_pos_int("n_sections", self.n_sections)
        _require_nonempty_str("message", self.message)

    def to_payload(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "section_type": self.section_type,
            "display_name": PACING_DISPLAY_NAME,
            "metric": self.metric,
            "direction": self.direction,
            "observed": self.observed,
            "low_bound": self.low_bound,
            "high_bound": self.high_bound,
            "low_quantile": self.low_quantile,
            "high_quantile": self.high_quantile,
            "n_docs": self.n_docs,
            "n_sections": self.n_sections,
            "message": self.message,
        }


def fit_pacing_envelope(
    profiles: Iterable[SectionProfile],
    *,
    min_support: int = DEFAULT_MIN_SUPPORT,
    quantiles: Iterable[float] = DEFAULT_QUANTILE_GRID,
) -> PacingEnvelope:
    """Fit empirical per-section-type pacing envelopes by streaming ``profiles`` once."""
    support = _require_pos_int("min_support", min_support)
    grid = tuple(sorted({_require_unit_float("quantile", q) for q in quantiles}))
    if not grid:
        raise ValueError("quantiles must be non-empty")

    # Accumulate only compact scalars per section_type; never retain SectionProfile records.
    docs_by_type: dict[str, set[str]] = {}
    words_by_type: dict[str, list[float]] = {}
    sents_by_type: dict[str, list[float]] = {}
    roles_by_type: dict[str, list[dict[str, float]]] = {}
    seen_roles_by_type: dict[str, set[str]] = {}

    for prof in profiles:
        if not isinstance(prof, SectionProfile):
            raise TypeError(f"expected SectionProfile, got {type(prof).__name__}")
        st = prof.section_type
        docs_by_type.setdefault(st, set()).add(prof.doc_id)
        words_by_type.setdefault(st, []).append(float(prof.word_count))
        sents_by_type.setdefault(st, []).append(float(prof.sentence_count))
        share_map: dict[str, float] = {}
        if prof.sentence_count > 0:
            for role, cnt in prof.role_counts.items():
                share_map[role] = cnt / prof.sentence_count
                seen_roles_by_type.setdefault(st, set()).add(role)
        else:
            seen_roles_by_type.setdefault(st, set())
        roles_by_type.setdefault(st, []).append(share_map)

    sections: dict[str, SectionTypeEnvelope] = {}
    for st in sorted(words_by_type):
        n_sections = len(words_by_type[st])
        role_dists: dict[str, EmpiricalDistribution] = {}
        for role in sorted(seen_roles_by_type.get(st, ())):
            role_samples = [m.get(role, 0.0) for m in roles_by_type[st]]
            role_dists[role] = EmpiricalDistribution.from_samples(role_samples, grid=grid)
        sections[st] = SectionTypeEnvelope(
            section_type=st,
            n_docs=len(docs_by_type[st]),
            n_sections=n_sections,
            word_count=EmpiricalDistribution.from_samples(words_by_type[st], grid=grid),
            sentence_count=EmpiricalDistribution.from_samples(sents_by_type[st], grid=grid),
            role_shares=role_dists,
        )

    return PacingEnvelope(min_support=support, sections=sections)


def _format_quantile_label(q: float) -> str:
    pct = q * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return f"p{int(round(pct))}"
    return f"p{pct:.1f}"


def _build_hint(
    section: SectionProfile,
    sec_env: SectionTypeEnvelope,
    metric: str,
    observed: float,
    dist: EmpiricalDistribution,
    low_q: float,
    high_q: float,
) -> PacingHint | None:
    lo = dist.quantile(low_q)
    hi = dist.quantile(high_q)
    if observed > hi + _BOUND_TOL:
        direction = "above_envelope"
        bound_label = f"{_format_quantile_label(high_q)} ({hi:.3g})"
        rel = "above"
    elif observed < lo - _BOUND_TOL:
        direction = "below_envelope"
        bound_label = f"{_format_quantile_label(low_q)} ({lo:.3g})"
        rel = "below"
    else:
        return None
    message = (
        f"Section {metric} ({observed:.3g}) is {rel} corpus {bound_label} "
        f"for {section.section_type!r} (n_docs={sec_env.n_docs}, n_sections={sec_env.n_sections})."
    )
    return PacingHint(
        section_id=section.section_id,
        section_type=section.section_type,
        metric=metric,
        direction=direction,
        observed=observed,
        low_bound=lo,
        high_bound=hi,
        low_quantile=low_q,
        high_quantile=high_q,
        n_docs=sec_env.n_docs,
        n_sections=sec_env.n_sections,
        message=message,
    )


def assess_section_pacing(
    section: SectionProfile,
    envelope: PacingEnvelope,
    *,
    low_quantile: float = DEFAULT_LOW_QUANTILE,
    high_quantile: float = DEFAULT_HIGH_QUANTILE,
    min_support: int | None = None,
) -> tuple[PacingHint, ...]:
    """Compare one ``SectionProfile`` against a corpus ``PacingEnvelope``."""
    if not isinstance(section, SectionProfile):
        raise TypeError(f"expected SectionProfile, got {type(section).__name__}")
    if not isinstance(envelope, PacingEnvelope):
        raise TypeError(f"expected PacingEnvelope, got {type(envelope).__name__}")
    lq = _require_unit_float("low_quantile", low_quantile)
    hq = _require_unit_float("high_quantile", high_quantile)
    if not lq < hq:
        raise ValueError("low_quantile must be strictly less than high_quantile")
    support = envelope.min_support if min_support is None else _require_pos_int("min_support", min_support)

    sec_env = envelope.sections.get(section.section_type)
    if sec_env is None or sec_env.n_docs < support:
        return ()

    hints: list[PacingHint] = []
    for metric, observed, dist in (
        ("word_count", float(section.word_count), sec_env.word_count),
        ("sentence_count", float(section.sentence_count), sec_env.sentence_count),
    ):
        hint = _build_hint(section, sec_env, metric, observed, dist, lq, hq)
        if hint is not None:
            hints.append(hint)

    for role in sorted(sec_env.role_shares):
        observed_share = (
            section.role_counts.get(role, 0) / section.sentence_count
            if section.sentence_count > 0
            else 0.0
        )
        hint = _build_hint(
            section,
            sec_env,
            f"role_share:{role}",
            observed_share,
            sec_env.role_shares[role],
            lq,
            hq,
        )
        if hint is not None:
            hints.append(hint)

    return tuple(hints)


def pacing_hints_to_signals(
    hints: Iterable[PacingHint],
    *,
    flag: SignalFlag = DEFAULT_PACING_FLAG,
    computed_at: str = "",
    layer: str = "provisional",
    method_ref: str = PACING_METHOD_REF,
) -> tuple[DiagnosticSignal, ...]:
    """Convert ``PacingHint`` objects to ``DiagnosticSignal`` when enabled."""
    if not isinstance(flag, SignalFlag):
        raise TypeError("flag must be a SignalFlag")
    if not flag.enabled:
        return ()
    out: list[DiagnosticSignal] = []
    for hint in hints:
        if not isinstance(hint, PacingHint):
            raise TypeError(f"expected PacingHint, got {type(hint).__name__}")
        out.append(
            DiagnosticSignal(
                node_id=hint.section_id,
                level="section",
                kind=flag.kind,
                display_name=PACING_DISPLAY_NAME,
                value=hint.to_payload(),
                confidence=1.0,
                method_ref=method_ref,
                layer=layer,
                computed_at=computed_at,
            )
        )
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    """Offline CLI for fluff detection and pacing-envelope inspection."""
    parser = argparse.ArgumentParser(prog="python3 -m analysis.fluff_pacing")
    parser.add_argument("--fluff", type=Path, help="JSON list of SentenceInfo records")
    parser.add_argument("--fit-envelope", type=Path, help="JSON list of SectionProfile records")
    parser.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    if args.fluff is None and args.fit_envelope is None:
        print(
            json.dumps({
                "density_display_name": FLUFF_DISPLAY_NAME,
                "pacing_display_name": PACING_DISPLAY_NAME,
                "density_flag_enabled": DEFAULT_FLUFF_FLAG.enabled,
                "pacing_flag_enabled": DEFAULT_PACING_FLAG.enabled,
            })
        )
        return 0

    try:
        if args.fluff is not None:
            raw = json.loads(args.fluff.read_text(encoding="utf-8"))
            sentences = [SentenceInfo(**item) for item in raw]
            cands = detect_fluff(sentences)
            print(json.dumps([c.to_payload() for c in cands], indent=2))
        if args.fit_envelope is not None:
            raw = json.loads(args.fit_envelope.read_text(encoding="utf-8"))
            profiles = [SectionProfile(**item) for item in raw]
            env = fit_pacing_envelope(profiles, min_support=args.min_support)
            print(json.dumps(env.to_dict(), indent=2))
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
