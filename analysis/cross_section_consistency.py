"""D-192 Priority 2: cross-section numerical and factual consistency checks.

Unwired in the live editor by design (invariant I6: no signal flag enabled by
default; no changes to ``analysis.signals``). Offline only (invariant I9:
standard library plus local ``analysis.*`` and ``service.support_check``
imports only; zero network calls and zero top-level ML framework imports).

Objective paired surfacing only (invariant I8): emits paired mentions and
contradiction records with both ``node_id``s and ``section_id``s, never an
aggregate quality/coherence judgement.

Scale: single pass over one document's sentences; numerical mentions are
bucketed by dimension/date and capped at ``max_pairs`` without materializing
all O(N^2) pairs; factual NLI pre-filtering uses a bounded heap of size
``max_pairs``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import datetime
import heapq
import math
import re
from typing import Any

from analysis.entailment import EntailmentResult
from analysis.numbers import Quantity, extract_quantities
from analysis.signals import lint_non_directive_label
from service.support_check import _CITE, _MD_LINK, _URL

METHOD_REF_NUMERICAL = lint_non_directive_label("d192-cross-section-numerical")
METHOD_REF_FACTUAL = lint_non_directive_label("d192-cross-section-nli")
METHOD_REF_REPORT = lint_non_directive_label("d192-cross-section-consistency")
LAYER_PROVISIONAL = "provisional"
LAYER_CONFIRMED = "confirmed"

PRIORITY_SECTION_TYPES: tuple[str, ...] = ("summary", "abstract", "results", "conclusion")
DEFAULT_TARGET_SECTION_TYPES: tuple[str, ...] = (
    "summary",
    "abstract",
    "results",
    "conclusion",
)
DEFAULT_TARGET_ROLES: tuple[str, ...] = (
    "report_finding_or_observation",
    "report_finding",
)
DEFAULT_TARGET_MARKS: tuple[str, ...] = ("states_own_conclusion",)

_SPACE = r"[ \t\u00a0]"
_DOI_RE = re.compile(
    r"(?:\bdoi:\s*10\.\d{4,9}/\S+|\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)",
    re.IGNORECASE,
)

# Extension units on top of analysis.numbers._UNITS (preserving canonical bases).
_EXTRA_SUFFIX_UNITS: dict[str, tuple[str, str, float]] = {
    "ms": ("s", "time", 1e-3),
    "µs": ("s", "time", 1e-6),
    "us": ("s", "time", 1e-6),
    "ns": ("s", "time", 1e-9),
    "sec": ("s", "time", 1.0),
    "secs": ("s", "time", 1.0),
    "second": ("s", "time", 1.0),
    "seconds": ("s", "time", 1.0),
    "mins": ("s", "time", 60.0),
    "minute": ("s", "time", 60.0),
    "minutes": ("s", "time", 60.0),
    "hr": ("s", "time", 3600.0),
    "hrs": ("s", "time", 3600.0),
    "hour": ("s", "time", 3600.0),
    "hours": ("s", "time", 3600.0),
    "ml": ("L", "volume", 1e-3),
    "mL": ("L", "volume", 1e-3),
    "l": ("L", "volume", 1.0),
    "L": ("L", "volume", 1.0),
    "B": ("B", "bytes", 1.0),
    "KB": ("B", "bytes", 1e3),
    "kB": ("B", "bytes", 1e3),
    "MB": ("B", "bytes", 1e6),
    "GB": ("B", "bytes", 1e9),
    "TB": ("B", "bytes", 1e12),
    "Hz": ("Hz", "frequency", 1.0),
    "kHz": ("Hz", "frequency", 1e3),
    "MHz": ("Hz", "frequency", 1e6),
    "GHz": ("Hz", "frequency", 1e9),
    "W": ("W", "power", 1.0),
    "kW": ("W", "power", 1e3),
    "MW": ("W", "power", 1e6),
    "GBP": ("GBP", "currency:GBP", 1.0),
    "£": ("GBP", "currency:GBP", 1.0),
}
_EXTRA_SUFFIX_RE = re.compile(
    rf"{_SPACE}*("
    + "|".join(re.escape(u) for u in sorted(_EXTRA_SUFFIX_UNITS, key=len, reverse=True))
    + r")(?!\w)"
)
_EXTRA_PREFIX_UNITS: dict[str, tuple[str, str, float]] = {
    "£": ("GBP", "currency:GBP", 1.0),
    "GBP": ("GBP", "currency:GBP", 1.0),
}
_EXTRA_PREFIX_RE = re.compile(rf"(?<!\w)(GBP|£){_SPACE}*$")

_MONTHS: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_YEAR_CORE = r"(?:19\d{2}|20\d{2}|2100)"

_ISO_DATE_RE = re.compile(
    rf"(?<![\w-])(?P<year>{_YEAR_CORE})-(?P<month>0[1-9]|1[0-2])-(?P<day>0[1-9]|[12]\d|3[01])(?![\w-])"
)
_MONTH_DAY_YEAR_RE = re.compile(
    rf"\b(?P<month>{_MONTH_ALT})\.?\s+(?P<day>[12]?\d|3[01])(?:st|nd|rd|th)?,\s*(?P<year>{_YEAR_CORE})\b",
    re.IGNORECASE,
)
_DAY_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<day>[12]?\d|3[01])(?:st|nd|rd|th)?\s+(?P<month>{_MONTH_ALT})\.?,?\s+(?P<year>{_YEAR_CORE})\b",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    rf"\b(?P<month>{_MONTH_ALT})\.?\s+(?P<year>{_YEAR_CORE})\b",
    re.IGNORECASE,
)
_STANDALONE_YEAR_RE = re.compile(
    rf"(?<![\w.,+-])(?P<year>{_YEAR_CORE})(?!\w|\.\d|,\d)"
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "across",
        "after",
        "all",
        "almost",
        "also",
        "among",
        "an",
        "and",
        "another",
        "any",
        "approximately",
        "are",
        "around",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "every",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "less",
        "may",
        "might",
        "more",
        "most",
        "nearly",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "other",
        "our",
        "over",
        "per",
        "roughly",
        "shall",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "then",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "very",
        "via",
        "was",
        "we",
        "were",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "will",
        "with",
        "within",
        "would",
    }
)


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_nonneg_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return fval


def _require_unit_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return fval


def _require_int_at_least(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


def _validate_embedding(embedding: object) -> tuple[float, ...] | None:
    if embedding is None:
        return None
    if isinstance(embedding, (str, bytes)) or not isinstance(embedding, Sequence):
        raise ValueError("embedding must be a non-empty sequence of finite numbers or None")
    if len(embedding) == 0:
        raise ValueError("embedding must be non-empty when provided")
    out: list[float] = []
    for item in embedding:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("embedding entries must be finite numbers, not bool")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError("embedding entries must be finite numbers")
        out.append(fval)
    return tuple(out)


def _validate_optional_span(name: str, span: object) -> tuple[int, int] | None:
    if span is None:
        return None
    if not isinstance(span, (tuple, list)) or len(span) != 2:
        raise ValueError(f"{name} must be a 2-tuple of non-negative ints or None")
    start, end = span
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValueError(f"{name}[0] must be an int")
    if isinstance(end, bool) or not isinstance(end, int):
        raise ValueError(f"{name}[1] must be an int")
    if start < 0 or end < start:
        raise ValueError(f"{name} must satisfy 0 <= start <= end")
    return (start, end)


@dataclass(frozen=True)
class SectionSentence:
    node_id: str
    section_id: str
    section_type: str
    text: str
    role: str = ""
    marks: tuple[str, ...] = ()
    embedding: Sequence[float] | None = None
    context_text: str | None = None
    highlight_span: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("section_type", self.section_type)
        _require_nonempty_str("text", self.text)
        if not isinstance(self.role, str):
            raise ValueError("role must be a string")
        if not isinstance(self.marks, tuple):
            raise ValueError("marks must be a tuple of non-empty strings")
        for mark in self.marks:
            _require_nonempty_str("marks item", mark)
        normalized_emb = _validate_embedding(self.embedding)
        object.__setattr__(self, "embedding", normalized_emb)
        if self.context_text is not None and not isinstance(self.context_text, str):
            raise ValueError("context_text must be a string or None")
        norm_span = _validate_optional_span("highlight_span", self.highlight_span)
        object.__setattr__(self, "highlight_span", norm_span)


@dataclass(frozen=True)
class QuantityMention:
    value: float
    unit: str | None
    dimension: str | None
    span: tuple[int, int]
    text: str
    anchors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)):
            raise ValueError("value must be a finite number")
        if not math.isfinite(self.value):
            raise ValueError("value must be finite")
        _require_nonempty_str("text", self.text)

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "quantity",
            "value": float(self.value),
            "unit": self.unit,
            "dimension": self.dimension,
            "span": [self.span[0], self.span[1]],
            "text": self.text,
            "anchors": list(self.anchors),
        }


@dataclass(frozen=True)
class DateMention:
    year: int
    month: int | None
    day: int | None
    canonical: str
    span: tuple[int, int]
    text: str
    anchors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.year, bool) or not isinstance(self.year, int):
            raise ValueError("year must be an int")
        if not 1900 <= self.year <= 2100:
            raise ValueError("year must be in [1900, 2100]")
        if self.month is not None:
            if isinstance(self.month, bool) or not isinstance(self.month, int):
                raise ValueError("month must be an int or None")
            if not 1 <= self.month <= 12:
                raise ValueError("month must be in [1, 12]")
        if self.day is not None:
            if self.month is None:
                raise ValueError("day requires month")
            if isinstance(self.day, bool) or not isinstance(self.day, int):
                raise ValueError("day must be an int or None")
            datetime.date(self.year, self.month, self.day)
        _require_nonempty_str("canonical", self.canonical)
        _require_nonempty_str("text", self.text)

    def to_payload(self) -> dict[str, Any]:
        return {
            "type": "date",
            "year": self.year,
            "month": self.month,
            "day": self.day,
            "canonical": self.canonical,
            "span": [self.span[0], self.span[1]],
            "text": self.text,
            "anchors": list(self.anchors),
        }


@dataclass(frozen=True)
class NumericalConflict:
    node_id_a: str
    section_id_a: str
    section_type_a: str
    mention_a: QuantityMention | DateMention
    node_id_b: str
    section_id_b: str
    section_type_b: str
    mention_b: QuantityMention | DateMention
    shared_anchors: tuple[str, ...]
    context_overlap: float
    kind: str
    method_ref: str = METHOD_REF_NUMERICAL
    layer: str = LAYER_PROVISIONAL
    context_text_a: str | None = None
    highlight_span_a: tuple[int, int] | None = None
    context_text_b: str | None = None
    highlight_span_b: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        lint_non_directive_label(self.kind)
        lint_non_directive_label(self.method_ref)
        lint_non_directive_label(self.layer)
        if self.context_text_a is not None and not isinstance(self.context_text_a, str):
            raise ValueError("context_text_a must be a string or None")
        if self.context_text_b is not None and not isinstance(self.context_text_b, str):
            raise ValueError("context_text_b must be a string or None")
        object.__setattr__(
            self, "highlight_span_a", _validate_optional_span("highlight_span_a", self.highlight_span_a)
        )
        object.__setattr__(
            self, "highlight_span_b", _validate_optional_span("highlight_span_b", self.highlight_span_b)
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "node_id_a": self.node_id_a,
            "section_id_a": self.section_id_a,
            "section_type_a": self.section_type_a,
            "mention_a": self.mention_a.to_payload(),
            "node_id_b": self.node_id_b,
            "section_id_b": self.section_id_b,
            "section_type_b": self.section_type_b,
            "mention_b": self.mention_b.to_payload(),
            "shared_anchors": list(self.shared_anchors),
            "context_overlap": round(float(self.context_overlap), 6),
            "kind": self.kind,
            "method_ref": self.method_ref,
            "layer": self.layer,
        }
        if self.context_text_a is not None:
            payload["context_text_a"] = self.context_text_a
        if self.highlight_span_a is not None:
            payload["highlight_span_a"] = [self.highlight_span_a[0], self.highlight_span_a[1]]
        if self.context_text_b is not None:
            payload["context_text_b"] = self.context_text_b
        if self.highlight_span_b is not None:
            payload["highlight_span_b"] = [self.highlight_span_b[0], self.highlight_span_b[1]]
        return payload


@dataclass(frozen=True)
class FactualContradiction:
    node_id_a: str
    section_id_a: str
    section_type_a: str
    text_a: str
    node_id_b: str
    section_id_b: str
    section_type_b: str
    text_b: str
    contradiction_prob: float
    entailment_prob: float
    neutral_prob: float
    similarity: float
    rationale: str = ""
    method_ref: str = METHOD_REF_FACTUAL
    layer: str = LAYER_CONFIRMED
    context_text_a: str | None = None
    highlight_span_a: tuple[int, int] | None = None
    context_text_b: str | None = None
    highlight_span_b: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.rationale, str):
            raise TypeError("rationale must be a string")
        if self.rationale.strip():
            lint_non_directive_label(self.rationale)
        lint_non_directive_label(self.method_ref)
        lint_non_directive_label(self.layer)
        if self.context_text_a is not None and not isinstance(self.context_text_a, str):
            raise ValueError("context_text_a must be a string or None")
        if self.context_text_b is not None and not isinstance(self.context_text_b, str):
            raise ValueError("context_text_b must be a string or None")
        object.__setattr__(
            self, "highlight_span_a", _validate_optional_span("highlight_span_a", self.highlight_span_a)
        )
        object.__setattr__(
            self, "highlight_span_b", _validate_optional_span("highlight_span_b", self.highlight_span_b)
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "node_id_a": self.node_id_a,
            "section_id_a": self.section_id_a,
            "section_type_a": self.section_type_a,
            "text_a": self.text_a,
            "node_id_b": self.node_id_b,
            "section_id_b": self.section_id_b,
            "section_type_b": self.section_type_b,
            "text_b": self.text_b,
            "contradiction_prob": round(float(self.contradiction_prob), 6),
            "entailment_prob": round(float(self.entailment_prob), 6),
            "neutral_prob": round(float(self.neutral_prob), 6),
            "similarity": round(float(self.similarity), 6),
            "rationale": self.rationale,
            "method_ref": self.method_ref,
            "layer": self.layer,
        }
        if self.context_text_a is not None:
            payload["context_text_a"] = self.context_text_a
        if self.highlight_span_a is not None:
            payload["highlight_span_a"] = [self.highlight_span_a[0], self.highlight_span_a[1]]
        if self.context_text_b is not None:
            payload["context_text_b"] = self.context_text_b
        if self.highlight_span_b is not None:
            payload["highlight_span_b"] = [self.highlight_span_b[0], self.highlight_span_b[1]]
        return payload


@dataclass(frozen=True)
class CrossSectionReport:
    numerical_conflicts: tuple[NumericalConflict, ...]
    factual_contradictions: tuple[FactualContradiction, ...]
    pairs_checked_numerical: int
    pairs_checked_factual: int
    truncated: bool
    method_ref: str = METHOD_REF_REPORT

    def __post_init__(self) -> None:
        lint_non_directive_label(self.method_ref)

    def to_payload(self) -> dict[str, Any]:
        return {
            "method_ref": self.method_ref,
            "pairs_checked_numerical": self.pairs_checked_numerical,
            "pairs_checked_factual": self.pairs_checked_factual,
            "truncated": self.truncated,
            "numerical_conflicts": [c.to_payload() for c in self.numerical_conflicts],
            "factual_contradictions": [c.to_payload() for c in self.factual_contradictions],
        }


def strip_non_prose_tokens(text: str) -> str:
    """Replace Markdown links, citation keys, bare URLs and DOIs with equal-length spaces.

    Reuses ``service.support_check`` patterns while preserving character offsets
    so extracted mention spans align with the original text.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    def _blank(match: re.Match[str]) -> str:
        return " " * (match.end() - match.start())

    cleaned = _MD_LINK.sub(_blank, text)
    cleaned = _CITE.sub(_blank, cleaned)
    cleaned = _URL.sub(_blank, cleaned)
    cleaned = _DOI_RE.sub(_blank, cleaned)
    return cleaned


def _normalize_token(raw: str) -> str:
    tok = raw.lower().strip("_-")
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith(("ss", "us", "is", "ics")):
        tok = tok[:-1]
    return tok


def _tokenize_content(cleaned: str) -> list[tuple[int, int, str]]:
    tokens: list[tuple[int, int, str]] = []
    for match in _TOKEN_RE.finditer(cleaned):
        tok = _normalize_token(match.group(0))
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        tokens.append((match.start(), match.end(), tok))
    return tokens


def _anchors_for_span(
    tokens: Sequence[tuple[int, int, str]],
    span: tuple[int, int],
    window: int,
) -> tuple[str, ...]:
    start, end = span
    left: list[str] = []
    right: list[str] = []
    for t_start, t_end, tok in tokens:
        if t_end <= start:
            left.append(tok)
        elif t_start >= end:
            right.append(tok)
            if len(right) >= window:
                break
    selected = left[-window:] + right[:window]
    return tuple(sorted(set(selected)))


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _extract_enriched_quantities(cleaned: str) -> list[Quantity]:
    """Run SP-04 extract_quantities and attach extended units where present."""
    raw_quantities = extract_quantities(cleaned)
    enriched: list[Quantity] = []
    for q in raw_quantities:
        if q.unit is None and q.dimension is None:
            suffix = _EXTRA_SUFFIX_RE.match(cleaned, q.span[1])
            if suffix:
                unit_key = suffix.group(1)
                canon_unit, dimension, mult = _EXTRA_SUFFIX_UNITS[unit_key]
                new_val = q.value * mult
                if math.isfinite(new_val):
                    new_end = suffix.end()
                    enriched.append(
                        Quantity(
                            value=new_val,
                            unit=canon_unit,
                            dimension=dimension,
                            span=(q.span[0], new_end),
                            text=cleaned[q.span[0] : new_end],
                        )
                    )
                    continue
            prefix = _EXTRA_PREFIX_RE.search(cleaned[: q.span[0]])
            if prefix:
                unit_key = prefix.group(1)
                canon_unit, dimension, mult = _EXTRA_PREFIX_UNITS[unit_key]
                new_val = q.value * mult
                if math.isfinite(new_val):
                    new_start = prefix.start(1)
                    enriched.append(
                        Quantity(
                            value=new_val,
                            unit=canon_unit,
                            dimension=dimension,
                            span=(new_start, q.span[1]),
                            text=cleaned[new_start : q.span[1]],
                        )
                    )
                    continue
        enriched.append(q)
    return enriched


def _extract_dates_internal(
    cleaned: str,
    enriched_quantities: Sequence[Quantity],
    tokens: Sequence[tuple[int, int, str]],
    anchor_window: int,
) -> list[DateMention]:
    dates: list[DateMention] = []
    occupied: list[tuple[int, int]] = []

    def _add_date(
        year: int,
        month: int | None,
        day: int | None,
        span: tuple[int, int],
    ) -> None:
        if any(_spans_overlap(span, other) for other in occupied):
            return
        if day is not None and month is not None:
            try:
                datetime.date(year, month, day)
            except ValueError:
                return
            canonical = f"{year:04d}-{month:02d}-{day:02d}"
        elif month is not None:
            canonical = f"{year:04d}-{month:02d}"
        else:
            canonical = f"{year:04d}"
        anchors = _anchors_for_span(tokens, span, anchor_window)
        dates.append(
            DateMention(
                year=year,
                month=month,
                day=day,
                canonical=canonical,
                span=span,
                text=cleaned[span[0] : span[1]],
                anchors=anchors,
            )
        )
        occupied.append(span)

    for m in _ISO_DATE_RE.finditer(cleaned):
        _add_date(int(m["year"]), int(m["month"]), int(m["day"]), m.span())

    for m in _MONTH_DAY_YEAR_RE.finditer(cleaned):
        _add_date(
            int(m["year"]),
            _MONTHS[m["month"].lower()],
            int(m["day"]),
            m.span(),
        )

    for m in _DAY_MONTH_YEAR_RE.finditer(cleaned):
        _add_date(
            int(m["year"]),
            _MONTHS[m["month"].lower()],
            int(m["day"]),
            m.span(),
        )

    for m in _MONTH_YEAR_RE.finditer(cleaned):
        _add_date(
            int(m["year"]),
            _MONTHS[m["month"].lower()],
            None,
            m.span(),
        )

    unit_or_scaled_spans = [
        q.span
        for q in enriched_quantities
        if q.unit is not None or q.dimension is not None or not q.text.strip().isdigit()
    ]
    for m in _STANDALONE_YEAR_RE.finditer(cleaned):
        span = m.span()
        if any(_spans_overlap(span, other) for other in occupied):
            continue
        if any(_spans_overlap(span, q_span) for q_span in unit_or_scaled_spans):
            continue
        _add_date(int(m["year"]), None, None, span)

    dates.sort(key=lambda d: d.span)
    return dates


def extract_date_mentions(text: str, *, anchor_window: int = 8) -> list[DateMention]:
    """Extract explicit calendar dates and standalone 4-digit years with local anchors."""
    _require_int_at_least("anchor_window", anchor_window, 1)
    cleaned = strip_non_prose_tokens(text)
    tokens = _tokenize_content(cleaned)
    enriched = _extract_enriched_quantities(cleaned)
    return _extract_dates_internal(cleaned, enriched, tokens, anchor_window)


def extract_quantity_mentions(text: str, *, anchor_window: int = 8) -> list[QuantityMention]:
    """Extract canonical quantities with local anchors, excluding date-covered spans."""
    _require_int_at_least("anchor_window", anchor_window, 1)
    cleaned = strip_non_prose_tokens(text)
    tokens = _tokenize_content(cleaned)
    enriched = _extract_enriched_quantities(cleaned)
    dates = _extract_dates_internal(cleaned, enriched, tokens, anchor_window)
    date_spans = [d.span for d in dates]

    mentions: list[QuantityMention] = []
    for q in enriched:
        if q.dimension is None and any(_spans_overlap(q.span, ds) for ds in date_spans):
            continue
        anchors = _anchors_for_span(tokens, q.span, anchor_window)
        mentions.append(
            QuantityMention(
                value=float(q.value),
                unit=q.unit,
                dimension=q.dimension,
                span=q.span,
                text=q.text,
                anchors=anchors,
            )
        )
    return mentions


def _anchor_overlap(
    anchors_a: Sequence[str],
    anchors_b: Sequence[str],
) -> tuple[tuple[str, ...], float]:
    if not anchors_a or not anchors_b:
        return (), 0.0
    set_a = set(anchors_a)
    set_b = set(anchors_b)
    shared = tuple(sorted(set_a & set_b))
    if not shared:
        return (), 0.0
    denom = min(len(set_a), len(set_b))
    return shared, len(shared) / denom


def _dates_compatible(a: DateMention, b: DateMention) -> bool:
    if a.year != b.year:
        return False
    if a.month is not None and b.month is not None and a.month != b.month:
        return False
    if a.day is not None and b.day is not None and a.day != b.day:
        return False
    return True


def _validate_sentences(sentences: Sequence[SectionSentence]) -> list[SectionSentence]:
    if isinstance(sentences, (str, bytes)) or not isinstance(sentences, Sequence):
        raise TypeError("sentences must be a sequence of SectionSentence")
    validated: list[SectionSentence] = []
    for item in sentences:
        if not isinstance(item, SectionSentence):
            raise TypeError("every sentence must be a SectionSentence")
        validated.append(item)
    return validated


def _normalize_section_pairs(
    section_pairs: Sequence[tuple[str, str]] | None,
) -> frozenset[frozenset[str]] | None:
    if section_pairs is None:
        return None
    if isinstance(section_pairs, (str, bytes)) or not isinstance(section_pairs, Sequence):
        raise TypeError("section_pairs must be a sequence of (section_type_a, section_type_b) tuples")
    allowed: set[frozenset[str]] = set()
    for pair in section_pairs:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError("each section_pairs entry must be a 2-tuple of non-empty strings")
        a = _require_nonempty_str("section_pairs[0]", pair[0]).strip().lower()
        b = _require_nonempty_str("section_pairs[1]", pair[1]).strip().lower()
        allowed.add(frozenset((a, b)))
    return frozenset(allowed)


def _pair_allowed(
    sec_type_a: str,
    sec_type_b: str,
    allowed_pairs: frozenset[frozenset[str]] | None,
) -> bool:
    if allowed_pairs is None:
        return True
    key = frozenset((sec_type_a.strip().lower(), sec_type_b.strip().lower()))
    return key in allowed_pairs


def _iter_bucket_pairs(
    items: Sequence[tuple[int, SectionSentence, tuple[QuantityMention | DateMention, ...]]],
    priority_set: frozenset[str],
) -> Iterable[
    tuple[
        tuple[int, SectionSentence, tuple[QuantityMention | DateMention, ...]],
        tuple[int, SectionSentence, tuple[QuantityMention | DateMention, ...]],
    ]
]:
    """Yield cross-section sentence pairs in priority order without materializing O(N^2) lists."""
    priority_items = [
        item for item in items if item[1].section_type.strip().lower() in priority_set
    ]
    other_items = [
        item for item in items if item[1].section_type.strip().lower() not in priority_set
    ]

    # Tier 1: priority <-> priority (cross section_type first, then same section_type)
    for i, item_a in enumerate(priority_items):
        type_a = item_a[1].section_type.strip().lower()
        for item_b in priority_items[i + 1 :]:
            if item_a[1].section_id == item_b[1].section_id:
                continue
            if type_a != item_b[1].section_type.strip().lower():
                yield (item_a, item_b) if item_a[0] <= item_b[0] else (item_b, item_a)

    for i, item_a in enumerate(priority_items):
        type_a = item_a[1].section_type.strip().lower()
        for item_b in priority_items[i + 1 :]:
            if item_a[1].section_id == item_b[1].section_id:
                continue
            if type_a == item_b[1].section_type.strip().lower():
                yield (item_a, item_b) if item_a[0] <= item_b[0] else (item_b, item_a)

    # Tier 2: priority <-> other
    for item_a in priority_items:
        for item_b in other_items:
            if item_a[1].section_id == item_b[1].section_id:
                continue
            yield (item_a, item_b) if item_a[0] <= item_b[0] else (item_b, item_a)

    # Tier 3: other <-> other
    for i, item_a in enumerate(other_items):
        for item_b in other_items[i + 1 :]:
            if item_a[1].section_id == item_b[1].section_id:
                continue
            yield (item_a, item_b) if item_a[0] <= item_b[0] else (item_b, item_a)


def _reconcile_mentions(
    mentions_a: Sequence[QuantityMention | DateMention],
    mentions_b: Sequence[QuantityMention | DateMention],
    *,
    rel_tol: float,
    abs_tol: float,
) -> tuple[list[QuantityMention | DateMention], list[QuantityMention | DateMention]]:
    """Cancel compatible/identical mentions 1-to-1 across two sentences in one bucket."""
    candidates: list[tuple[int, float, int, int]] = []
    for i, m_a in enumerate(mentions_a):
        for j, m_b in enumerate(mentions_b):
            if isinstance(m_a, QuantityMention) and isinstance(m_b, QuantityMention):
                if math.isclose(m_a.value, m_b.value, rel_tol=rel_tol, abs_tol=abs_tol):
                    diff = abs(m_a.value - m_b.value)
                    exact_rank = 0 if diff == 0.0 else 1
                    candidates.append((exact_rank, diff, i, j))
            elif isinstance(m_a, DateMention) and isinstance(m_b, DateMention):
                if _dates_compatible(m_a, m_b):
                    exact_rank = 0 if m_a.canonical == m_b.canonical else 1
                    candidates.append((exact_rank, 0.0, i, j))

    candidates.sort()
    matched_a: set[int] = set()
    matched_b: set[int] = set()
    for _exact_rank, _diff, i, j in candidates:
        if i not in matched_a and j not in matched_b:
            matched_a.add(i)
            matched_b.add(j)

    rem_a = [m for i, m in enumerate(mentions_a) if i not in matched_a]
    rem_b = [m for j, m in enumerate(mentions_b) if j not in matched_b]
    return rem_a, rem_b


def _scan_numerical_conflicts(
    sentences: Sequence[SectionSentence],
    *,
    section_pairs: Sequence[tuple[str, str]] | None = None,
    rel_tol: float = 0.005,
    abs_tol: float = 0.0,
    min_context_overlap: float = 0.34,
    min_shared_anchors: int = 1,
    max_pairs: int = 5000,
    anchor_window: int = 8,
) -> tuple[list[NumericalConflict], int, bool]:
    validated = _validate_sentences(sentences)
    allowed_pairs = _normalize_section_pairs(section_pairs)
    rel_tol_f = _require_nonneg_finite("rel_tol", rel_tol)
    abs_tol_f = _require_nonneg_finite("abs_tol", abs_tol)
    min_overlap_f = _require_unit_float("min_context_overlap", min_context_overlap)
    min_anchors_i = _require_int_at_least("min_shared_anchors", min_shared_anchors, 1)
    max_pairs_i = _require_int_at_least("max_pairs", max_pairs, 0)
    window_i = _require_int_at_least("anchor_window", anchor_window, 1)

    buckets: dict[
        str,
        list[tuple[int, SectionSentence, tuple[QuantityMention | DateMention, ...]]],
    ] = {}
    for idx, sent in enumerate(validated):
        cleaned = strip_non_prose_tokens(sent.text)
        tokens = _tokenize_content(cleaned)
        enriched = _extract_enriched_quantities(cleaned)
        dates = _extract_dates_internal(cleaned, enriched, tokens, window_i)
        date_spans = [d.span for d in dates]

        if dates:
            buckets.setdefault("date", []).append((idx, sent, tuple(dates)))

        sent_qty_buckets: dict[str, list[QuantityMention]] = {}
        for q in enriched:
            if q.dimension is None and any(_spans_overlap(q.span, ds) for ds in date_spans):
                continue
            anchors = _anchors_for_span(tokens, q.span, window_i)
            qm = QuantityMention(
                value=float(q.value),
                unit=q.unit,
                dimension=q.dimension,
                span=q.span,
                text=q.text,
                anchors=anchors,
            )
            key = f"dim:{qm.dimension}" if qm.dimension is not None else "unitless"
            sent_qty_buckets.setdefault(key, []).append(qm)

        for key, qms in sent_qty_buckets.items():
            buckets.setdefault(key, []).append((idx, sent, tuple(qms)))

    priority_set = frozenset(PRIORITY_SECTION_TYPES)
    conflicts: list[NumericalConflict] = []
    pairs_checked = 0
    truncated = False

    for key in sorted(buckets):
        items = buckets[key]
        if len(items) < 2:
            continue
        is_unitless = key == "unitless"
        required_anchors = max(2, min_anchors_i) if is_unitless else min_anchors_i

        for item_a, item_b in _iter_bucket_pairs(items, priority_set):
            sent_a, mentions_a = item_a[1], item_a[2]
            sent_b, mentions_b = item_b[1], item_b[2]
            if not _pair_allowed(sent_a.section_type, sent_b.section_type, allowed_pairs):
                continue
            if pairs_checked >= max_pairs_i:
                truncated = True
                return conflicts, pairs_checked, truncated

            rem_a, rem_b = _reconcile_mentions(
                mentions_a,
                mentions_b,
                rel_tol=rel_tol_f,
                abs_tol=abs_tol_f,
            )
            if not rem_a or not rem_b:
                pairs_checked += 1
                continue

            for mention_a in rem_a:
                for mention_b in rem_b:
                    if pairs_checked >= max_pairs_i:
                        truncated = True
                        return conflicts, pairs_checked, truncated
                    pairs_checked += 1

                    shared, overlap = _anchor_overlap(mention_a.anchors, mention_b.anchors)
                    if len(shared) < required_anchors or overlap < min_overlap_f:
                        continue

                    if isinstance(mention_a, QuantityMention) and isinstance(
                        mention_b, QuantityMention
                    ):
                        if math.isclose(
                            mention_a.value,
                            mention_b.value,
                            rel_tol=rel_tol_f,
                            abs_tol=abs_tol_f,
                        ):
                            continue
                        kind = "quantity_conflict"
                    elif isinstance(mention_a, DateMention) and isinstance(mention_b, DateMention):
                        if _dates_compatible(mention_a, mention_b):
                            continue
                        kind = "date_conflict"
                    else:
                        continue

                    conflicts.append(
                        NumericalConflict(
                            node_id_a=sent_a.node_id,
                            section_id_a=sent_a.section_id,
                            section_type_a=sent_a.section_type,
                            mention_a=mention_a,
                            node_id_b=sent_b.node_id,
                            section_id_b=sent_b.section_id,
                            section_type_b=sent_b.section_type,
                            mention_b=mention_b,
                            shared_anchors=shared,
                            context_overlap=overlap,
                            kind=kind,
                            method_ref=METHOD_REF_NUMERICAL,
                            layer=LAYER_PROVISIONAL,
                            context_text_a=sent_a.context_text,
                            highlight_span_a=sent_a.highlight_span,
                            context_text_b=sent_b.context_text,
                            highlight_span_b=sent_b.highlight_span,
                        )
                    )

    return conflicts, pairs_checked, truncated


def find_numerical_conflicts(
    sentences: Sequence[SectionSentence],
    *,
    section_pairs: Sequence[tuple[str, str]] | None = None,
    rel_tol: float = 0.005,
    abs_tol: float = 0.0,
    min_context_overlap: float = 0.34,
    min_shared_anchors: int = 1,
    max_pairs: int = 5000,
) -> list[NumericalConflict]:
    """Find cross-section numerical, unit, and date conflicts deterministically."""
    conflicts, _, _ = _scan_numerical_conflicts(
        sentences,
        section_pairs=section_pairs,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        min_context_overlap=min_context_overlap,
        min_shared_anchors=min_shared_anchors,
        max_pairs=max_pairs,
    )
    return conflicts


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError("embeddings must have matching dimensions")
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _lexical_jaccard(tokens_a: frozenset[str], tokens_b: frozenset[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    if inter == 0:
        return 0.0
    union = len(tokens_a | tokens_b)
    return inter / union


def _normalize_string_set(name: str, values: Sequence[str]) -> frozenset[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of non-empty strings")
    out: set[str] = set()
    for val in values:
        out.add(_require_nonempty_str(name, val).strip().lower())
    return frozenset(out)


def _scan_factual_contradictions(
    sentences: Sequence[SectionSentence],
    *,
    nli_fn: Callable[[str, str], EntailmentResult] | None = None,
    target_section_types: Sequence[str] = DEFAULT_TARGET_SECTION_TYPES,
    target_roles: Sequence[str] = DEFAULT_TARGET_ROLES,
    target_marks: Sequence[str] = DEFAULT_TARGET_MARKS,
    contradiction_threshold: float = 0.70,
    min_similarity: float = 0.25,
    max_pairs: int = 200,
) -> tuple[list[FactualContradiction], int, bool]:
    validated = _validate_sentences(sentences)
    if nli_fn is not None and not callable(nli_fn):
        raise TypeError("nli_fn must be callable or None")
    sec_types = _normalize_string_set("target_section_types", target_section_types)
    roles = _normalize_string_set("target_roles", target_roles)
    marks = _normalize_string_set("target_marks", target_marks)
    threshold_f = _require_unit_float("contradiction_threshold", contradiction_threshold)
    min_sim_f = _require_unit_float("min_similarity", min_similarity)
    max_pairs_i = _require_int_at_least("max_pairs", max_pairs, 0)

    if nli_fn is None:
        return [], 0, False

    candidates: list[tuple[SectionSentence, frozenset[str]]] = []
    for sent in validated:
        if sent.section_type.strip().lower() not in sec_types:
            continue
        role_match = bool(sent.role.strip()) and sent.role.strip().lower() in roles
        mark_match = any(m.strip().lower() in marks for m in sent.marks)
        if not (role_match or mark_match):
            continue
        cleaned = strip_non_prose_tokens(sent.text)
        tok_set = frozenset(tok for _, _, tok in _tokenize_content(cleaned))
        candidates.append((sent, tok_set))

    # Bounded min-heap holding top max_pairs pairs by (similarity, -i, -j).
    top_heap: list[tuple[float, int, int]] = []
    truncated = False
    for i in range(len(candidates)):
        sent_a, toks_a = candidates[i]
        for j in range(i + 1, len(candidates)):
            sent_b, toks_b = candidates[j]
            if sent_a.section_id == sent_b.section_id:
                continue
            if sent_a.embedding is not None and sent_b.embedding is not None:
                sim = _cosine_similarity(sent_a.embedding, sent_b.embedding)
            else:
                sim = _lexical_jaccard(toks_a, toks_b)
            if sim < min_sim_f:
                continue
            if max_pairs_i == 0:
                truncated = True
                continue
            entry = (sim, -i, -j)
            if len(top_heap) < max_pairs_i:
                heapq.heappush(top_heap, entry)
            else:
                truncated = True
                if entry > top_heap[0]:
                    heapq.heapreplace(top_heap, entry)

    selected = sorted(top_heap, key=lambda item: (-item[0], -item[1], -item[2]))
    contradictions: list[FactualContradiction] = []
    score_batch = getattr(nli_fn, "score_batch", None)
    if selected and callable(score_batch):
        pairs: list[tuple[str, str]] = []
        for _sim, neg_i, neg_j in selected:
            sent_a = candidates[-neg_i][0]
            sent_b = candidates[-neg_j][0]
            pairs.append((sent_a.text, sent_b.text))
            pairs.append((sent_b.text, sent_a.text))
        batch_results = score_batch(pairs)
        if len(batch_results) != len(pairs):
            raise ValueError(
                f"nli_fn.score_batch returned {len(batch_results)} results for {len(pairs)} pairs"
            )
        for idx, (sim, neg_i, neg_j) in enumerate(selected):
            sent_a = candidates[-neg_i][0]
            sent_b = candidates[-neg_j][0]
            res_ab = batch_results[2 * idx]
            res_ba = batch_results[2 * idx + 1]
            if not isinstance(res_ab, EntailmentResult) or not isinstance(res_ba, EntailmentResult):
                raise TypeError("nli_fn must return EntailmentResult instances")
            best = res_ba if res_ba.contradiction_prob > res_ab.contradiction_prob else res_ab
            if best.contradiction_prob >= threshold_f:
                contradictions.append(
                    FactualContradiction(
                        node_id_a=sent_a.node_id,
                        section_id_a=sent_a.section_id,
                        section_type_a=sent_a.section_type,
                        text_a=sent_a.text,
                        node_id_b=sent_b.node_id,
                        section_id_b=sent_b.section_id,
                        section_type_b=sent_b.section_type,
                        text_b=sent_b.text,
                        contradiction_prob=float(best.contradiction_prob),
                        entailment_prob=float(best.entailment_prob),
                        neutral_prob=float(best.neutral_prob),
                        similarity=float(sim),
                        rationale=best.rationale,
                        method_ref=METHOD_REF_FACTUAL,
                        layer=LAYER_CONFIRMED,
                        context_text_a=sent_a.context_text,
                        highlight_span_a=sent_a.highlight_span,
                        context_text_b=sent_b.context_text,
                        highlight_span_b=sent_b.highlight_span,
                    )
                )
    else:
        for sim, neg_i, neg_j in selected:
            sent_a = candidates[-neg_i][0]
            sent_b = candidates[-neg_j][0]
            res_ab = nli_fn(sent_a.text, sent_b.text)
            res_ba = nli_fn(sent_b.text, sent_a.text)
            if not isinstance(res_ab, EntailmentResult) or not isinstance(res_ba, EntailmentResult):
                raise TypeError("nli_fn must return EntailmentResult instances")
            best = res_ba if res_ba.contradiction_prob > res_ab.contradiction_prob else res_ab
            if best.contradiction_prob >= threshold_f:
                contradictions.append(
                    FactualContradiction(
                        node_id_a=sent_a.node_id,
                        section_id_a=sent_a.section_id,
                        section_type_a=sent_a.section_type,
                        text_a=sent_a.text,
                        node_id_b=sent_b.node_id,
                        section_id_b=sent_b.section_id,
                        section_type_b=sent_b.section_type,
                        text_b=sent_b.text,
                        contradiction_prob=float(best.contradiction_prob),
                        entailment_prob=float(best.entailment_prob),
                        neutral_prob=float(best.neutral_prob),
                        similarity=float(sim),
                        rationale=best.rationale,
                        method_ref=METHOD_REF_FACTUAL,
                        layer=LAYER_CONFIRMED,
                        context_text_a=sent_a.context_text,
                        highlight_span_a=sent_a.highlight_span,
                        context_text_b=sent_b.context_text,
                        highlight_span_b=sent_b.highlight_span,
                    )
                )

    return contradictions, len(selected), truncated


def find_factual_contradictions(
    sentences: Sequence[SectionSentence],
    *,
    nli_fn: Callable[[str, str], EntailmentResult] | None = None,
    target_section_types: Sequence[str] = DEFAULT_TARGET_SECTION_TYPES,
    target_roles: Sequence[str] = DEFAULT_TARGET_ROLES,
    target_marks: Sequence[str] = DEFAULT_TARGET_MARKS,
    contradiction_threshold: float = 0.70,
    min_similarity: float = 0.25,
    max_pairs: int = 200,
) -> list[FactualContradiction]:
    """Find cross-section factual contradictions via an injected NLI callable."""
    contradictions, _, _ = _scan_factual_contradictions(
        sentences,
        nli_fn=nli_fn,
        target_section_types=target_section_types,
        target_roles=target_roles,
        target_marks=target_marks,
        contradiction_threshold=contradiction_threshold,
        min_similarity=min_similarity,
        max_pairs=max_pairs,
    )
    return contradictions


def check_cross_section_consistency(
    sentences: Sequence[SectionSentence],
    *,
    nli_fn: Callable[[str, str], EntailmentResult] | None = None,
    section_pairs: Sequence[tuple[str, str]] | None = None,
    rel_tol: float = 0.005,
    abs_tol: float = 0.0,
    min_context_overlap: float = 0.34,
    min_shared_anchors: int = 1,
    max_pairs_numerical: int = 5000,
    target_section_types: Sequence[str] = DEFAULT_TARGET_SECTION_TYPES,
    target_roles: Sequence[str] = DEFAULT_TARGET_ROLES,
    target_marks: Sequence[str] = DEFAULT_TARGET_MARKS,
    contradiction_threshold: float = 0.70,
    min_similarity: float = 0.25,
    max_pairs_factual: int = 200,
) -> CrossSectionReport:
    """Run deterministic numerical/date and optional NLI cross-section checks."""
    num_conflicts, num_checked, num_trunc = _scan_numerical_conflicts(
        sentences,
        section_pairs=section_pairs,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        min_context_overlap=min_context_overlap,
        min_shared_anchors=min_shared_anchors,
        max_pairs=max_pairs_numerical,
    )
    fact_contradictions, fact_checked, fact_trunc = _scan_factual_contradictions(
        sentences,
        nli_fn=nli_fn,
        target_section_types=target_section_types,
        target_roles=target_roles,
        target_marks=target_marks,
        contradiction_threshold=contradiction_threshold,
        min_similarity=min_similarity,
        max_pairs=max_pairs_factual,
    )
    return CrossSectionReport(
        numerical_conflicts=tuple(num_conflicts),
        factual_contradictions=tuple(fact_contradictions),
        pairs_checked_numerical=num_checked,
        pairs_checked_factual=fact_checked,
        truncated=num_trunc or fact_trunc,
        method_ref=METHOD_REF_REPORT,
    )
