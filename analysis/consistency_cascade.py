"""D-211 M3a: Opt-in LY-02 cross-section & scope-shift slow-cascade backend.

Unwired by design in D211-M3a; production caller wired in D211-M3b
(service/live_analysis_server.py).

Escalates only neutral/borderline high-similarity claim pairs
(``states_own_conclusion`` / ``report_finding_or_observation``) from fast-layer
NLI to an injectable cross-family local LLM verifier (``$GQ_MODEL`` per D-196)
to detect scope, causal, and qualifier shifts while staying silent on entailed
paraphrases, unrelated pairs, cancelled runs, and verifier failures.

Invariants:
- I4: Every emitted ``stw.signal/v2`` observation carries finite ``confidence``
  in ``[0, 1]``, ``method_ref="slow_cascade:<verifier_model>"``,
  ``layer="confirmed"``, ISO-8601 UTC ``computed_at``, and ``SignalProvenance``.
- I8 / D-197: Strictly non-directive prompt template and response validation
  via ``analysis.signal_contract.lint_non_directive_label``; malformed or
  directive verifier output fails closed.
- I9: Strict stdlib + ``analysis.signal_contract`` import hygiene; zero
  top-level ``torch``, ``transformers``, ``numpy``, or ``onnxruntime`` imports.
- D-198 / D-199: Symmetric paired ``cross_section_consistency`` signals carrying
  both anchors, section headings, surrounding context, and highlight spans.
- Scale: ``select_cascade_candidates`` streams any iterable of candidates using
  a bounded min-heap of size ``max_pairs_per_doc`` (O(max_pairs_per_doc) memory).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
import heapq
import json
import math
import re
import threading
import time
from types import MappingProxyType
from typing import Any

from analysis.signal_contract import (
    PairedAnchor,
    SignalPair,
    SignalProvenance,
    build_signal_v2,
    lint_non_directive_label,
)

CLAIM_ROLES: frozenset[str] = frozenset(
    {
        "states_own_conclusion",
        "report_finding_or_observation",
    }
)

ALLOWED_LABELS: frozenset[str] = frozenset(
    {
        "aligned",
        "scope_shift",
        "causal_shift",
        "qualifier_conflict",
        "direct_contradiction",
        "unrelated",
    }
)

CONFLICT_LABELS: frozenset[str] = frozenset(
    {
        "scope_shift",
        "causal_shift",
        "qualifier_conflict",
        "direct_contradiction",
    }
)

LABEL_DEFINITIONS: Mapping[str, str] = MappingProxyType(
    {
        "aligned": (
            "Both statements express compatible or equivalent factual claims with matching scope, "
            "causal strength, and qualifiers, or one simply paraphrases or adds compatible detail "
            "to the other."
        ),
        "scope_shift": (
            "One statement restricts a finding or claim to a narrower subset, condition, context, "
            "or population while the other generalizes it broadly or universally (e.g. some or a "
            "specific condition vs all or unconditional), or vice versa."
        ),
        "causal_shift": (
            "One statement reports a correlation, association, co-occurrence, observation, or design "
            "aim while the other asserts direct causation or a driving mechanism (e.g. association "
            "or observation vs direct causal driver or proof), reverses causal direction, "
            "or downgrades a causal mechanism to mere coincidence."
        ),
        "qualifier_conflict": (
            "Both statements address the same claim but apply incompatible certainty, strength, "
            "or frequency qualifiers (e.g. modest, partial, may, or sometimes vs complete, always, "
            "consistently, or inevitably)."
        ),
        "direct_contradiction": (
            "The two statements assert opposite empirical directions, outcomes, or factual "
            "polarities (e.g. improves vs degrades, increases vs decreases, correlated vs "
            "uncorrelated)."
        ),
        "unrelated": (
            "The two statements address different topics, entities, or aspects and neither "
            "conflict nor paraphrase each other."
        ),
    }
)

DEFAULT_MIN_SIMILARITY: float = 0.70
DEFAULT_AUTO_CONTRADICTION_THRESHOLD: float = 0.75
DEFAULT_AUTO_ENTAILMENT_THRESHOLD: float = 0.80
DEFAULT_MIN_NEUTRAL: float = 0.20
DEFAULT_MIN_BORDERLINE_CONTRA: float = 0.20
DEFAULT_MAX_PAIRS_PER_DOC: int = 12
DEFAULT_MIN_CONFIDENCE: float = 0.70
DEFAULT_VERIFIER_MODEL: str = "local-llm-verifier"
DEFAULT_LAYER: str = "confirmed"
DEFAULT_PROVENANCE_BASIS: str = "llm_slow_cascade_verifier"
SIGNAL_KIND_CONSISTENCY: str = lint_non_directive_label("cross_section_consistency")
SIGNAL_SUBKIND_FACTUAL: str = lint_non_directive_label("factual_contradiction")
SIGNAL_LABEL_CONSISTENCY: str = lint_non_directive_label("Cross-section consistency")

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)

_STATIC_PROMPT_TEMPLATE = (
    "Task: Classify the relationship between two statements from different sections of a document.\n"
    "Allowed labels: {labels_block}.\n"
    "Label definitions:\n"
    "{definitions_block}\n"
    'Return only a JSON object with keys "label", "confidence" '
    '(a finite number between 0.0 and 1.0), and "observation" '
    "(one brief, factual, objective sentence describing the comparison with no editorial advice).\n"
    "Statement A ({section_a}): {text_a}\n"
    "Statement B ({section_b}): {text_b}"
)


def _require_nonempty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_unit_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return fval


def _require_similarity_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [-1, 1]")
    fval = float(value)
    if not math.isfinite(fval) or not -1.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be a finite number in [-1, 1]")
    return fval


def _require_int_at_least(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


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
class CascadeUnit:
    """One sentence/claim unit participating in a cross-section cascade pair."""

    node_id: str
    section_id: str
    text: str
    section_heading: str = ""
    section_type: str = "other"
    role: str = ""
    marks: tuple[str, ...] = ()
    states_own_conclusion: bool = False
    context_text: str | None = None
    highlight_span: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("node_id", self.node_id)
        _require_nonempty_str("section_id", self.section_id)
        _require_nonempty_str("text", self.text)
        if not isinstance(self.section_heading, str):
            raise ValueError("section_heading must be a string")
        _require_nonempty_str("section_type", self.section_type)
        if not isinstance(self.role, str):
            raise ValueError("role must be a string")
        if not isinstance(self.marks, tuple):
            raise ValueError("marks must be a tuple of non-empty strings")
        for mark in self.marks:
            _require_nonempty_str("marks item", mark)
        if not isinstance(self.states_own_conclusion, bool):
            raise ValueError("states_own_conclusion must be a bool")
        if self.context_text is not None and not isinstance(self.context_text, str):
            raise ValueError("context_text must be a string or None")
        norm_span = _validate_optional_span("highlight_span", self.highlight_span)
        if norm_span is not None:
            ctx = self.context_text if self.context_text is not None else self.text
            if norm_span[1] > len(ctx):
                raise ValueError(
                    f"highlight_span {norm_span!r} exceeds context length {len(ctx)}"
                )
        object.__setattr__(self, "highlight_span", norm_span)

    def is_claim_unit(self, claim_roles: frozenset[str] = CLAIM_ROLES) -> bool:
        """Return True iff this unit satisfies the claim role or conclusion mark filter."""
        if self.states_own_conclusion:
            return True
        if self.role.strip().lower() in claim_roles:
            return True
        for mark in self.marks:
            low = mark.strip().lower()
            if low == "states_own_conclusion" or low in claim_roles:
                return True
        return False

    def to_paired_anchor(self) -> PairedAnchor:
        ctx = self.context_text if (self.context_text is not None and self.context_text.strip()) else self.text
        span = self.highlight_span if self.highlight_span is not None else (0, len(ctx))
        return PairedAnchor(
            node_id=self.node_id,
            section_id=self.section_id,
            section_heading=self.section_heading,
            section_type=self.section_type,
            sentence_text=self.text,
            context_text=ctx,
            highlight_span=span,
        )


@dataclass(frozen=True)
class CascadeCandidate:
    """Fast-layer cross-section candidate pair with similarity and NLI probabilities."""

    unit_a: CascadeUnit
    unit_b: CascadeUnit
    similarity: float
    nli_contradiction: float
    nli_entailment: float
    nli_neutral: float
    pair_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.unit_a, CascadeUnit):
            raise TypeError("unit_a must be a CascadeUnit")
        if not isinstance(self.unit_b, CascadeUnit):
            raise TypeError("unit_b must be a CascadeUnit")
        object.__setattr__(self, "similarity", _require_similarity_float("similarity", self.similarity))
        object.__setattr__(
            self, "nli_contradiction", _require_unit_float("nli_contradiction", self.nli_contradiction)
        )
        object.__setattr__(
            self, "nli_entailment", _require_unit_float("nli_entailment", self.nli_entailment)
        )
        object.__setattr__(self, "nli_neutral", _require_unit_float("nli_neutral", self.nli_neutral))
        if not isinstance(self.pair_id, str):
            raise ValueError("pair_id must be a string")
        if not self.pair_id.strip():
            canonical_id = "::".join(sorted((self.unit_a.node_id, self.unit_b.node_id)))
            object.__setattr__(self, "pair_id", canonical_id)


@dataclass(frozen=True)
class ScopeShiftVerdict:
    """Validated structured verdict returned by the slow-cascade LLM verifier."""

    label: str
    confidence: float
    observation: str

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or self.label not in ALLOWED_LABELS:
            raise ValueError(
                f"label must be one of {sorted(ALLOWED_LABELS)}, got {self.label!r}"
            )
        object.__setattr__(self, "confidence", _require_unit_float("confidence", self.confidence))
        _require_nonempty_str("observation", self.observation)
        lint_non_directive_label(self.observation)

    @property
    def is_conflict(self) -> bool:
        return self.label in CONFLICT_LABELS


class _ReverseStr:
    """Wrapper inverting string ordering for deterministic min-heap top-K selection."""

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        self.value = value

    def __lt__(self, other: _ReverseStr) -> bool:
        return self.value > other.value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ReverseStr) and self.value == other.value


class _HeapEntry:
    """Min-heap entry ordering worst-of-top-K first: lower similarity or larger pair_id."""

    __slots__ = ("similarity", "rev_pair_id", "rev_node_a", "rev_node_b", "candidate")

    def __init__(self, candidate: CascadeCandidate) -> None:
        self.similarity = candidate.similarity
        self.rev_pair_id = _ReverseStr(candidate.pair_id)
        self.rev_node_a = _ReverseStr(candidate.unit_a.node_id)
        self.rev_node_b = _ReverseStr(candidate.unit_b.node_id)
        self.candidate = candidate

    def _key(self) -> tuple[float, _ReverseStr, _ReverseStr, _ReverseStr]:
        return (self.similarity, self.rev_pair_id, self.rev_node_a, self.rev_node_b)

    def __lt__(self, other: _HeapEntry) -> bool:
        return self._key() < other._key()


def select_cascade_candidates(
    candidates: Iterable[CascadeCandidate],
    *,
    claim_roles: Iterable[str] = CLAIM_ROLES,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    auto_contradiction_threshold: float = DEFAULT_AUTO_CONTRADICTION_THRESHOLD,
    auto_entailment_threshold: float = DEFAULT_AUTO_ENTAILMENT_THRESHOLD,
    min_neutral: float = DEFAULT_MIN_NEUTRAL,
    min_borderline_contra: float = DEFAULT_MIN_BORDERLINE_CONTRA,
    max_pairs_per_doc: int = DEFAULT_MAX_PAIRS_PER_DOC,
) -> list[CascadeCandidate]:
    """Stream-filter and cap cross-section pairs to neutral/borderline claim pairs.

    Uses a bounded min-heap of size ``max_pairs_per_doc`` so memory remains
    O(max_pairs_per_doc) even on 100k-pair streams. Output is sorted
    deterministically by descending similarity, then ascending ``pair_id``.
    """
    normalized_roles = frozenset(
        _require_nonempty_str("claim_roles item", r).strip().lower() for r in claim_roles
    )
    if not normalized_roles:
        raise ValueError("claim_roles must not be empty")
    min_sim_f = _require_similarity_float("min_similarity", min_similarity)
    auto_contra_f = _require_unit_float("auto_contradiction_threshold", auto_contradiction_threshold)
    auto_entail_f = _require_unit_float("auto_entailment_threshold", auto_entailment_threshold)
    min_neutral_f = _require_unit_float("min_neutral", min_neutral)
    min_border_f = _require_unit_float("min_borderline_contra", min_borderline_contra)
    max_pairs_i = _require_int_at_least("max_pairs_per_doc", max_pairs_per_doc, 0)

    if max_pairs_i == 0:
        return []

    top_heap: list[_HeapEntry] = []
    for cand in candidates:
        if not isinstance(cand, CascadeCandidate):
            raise TypeError("each candidate must be a CascadeCandidate")
        if cand.unit_a.section_id == cand.unit_b.section_id:
            continue
        if cand.unit_a.node_id == cand.unit_b.node_id:
            continue
        if not (
            cand.unit_a.is_claim_unit(normalized_roles)
            and cand.unit_b.is_claim_unit(normalized_roles)
        ):
            continue
        if cand.similarity < min_sim_f:
            continue
        if cand.nli_contradiction >= auto_contra_f:
            continue
        if cand.nli_entailment >= auto_entail_f:
            continue
        if cand.nli_neutral < min_neutral_f and cand.nli_contradiction < min_border_f:
            continue

        entry = _HeapEntry(cand)
        if len(top_heap) < max_pairs_i:
            heapq.heappush(top_heap, entry)
        elif top_heap[0] < entry:
            heapq.heapreplace(top_heap, entry)

    ordered = sorted(
        (e.candidate for e in top_heap),
        key=lambda c: (-c.similarity, c.pair_id, c.unit_a.node_id, c.unit_b.node_id),
    )
    return ordered


def _format_definitions_block() -> str:
    return "\n".join(
        f"- {label}: {LABEL_DEFINITIONS[label]}" for label in sorted(ALLOWED_LABELS)
    )


def _lint_static_prompt_template() -> None:
    labels_block = ", ".join(sorted(ALLOWED_LABELS))
    for label in ALLOWED_LABELS:
        lint_non_directive_label(label)
        lint_non_directive_label(LABEL_DEFINITIONS[label])
    definitions_block = _format_definitions_block()
    static_only = _STATIC_PROMPT_TEMPLATE.format(
        labels_block=labels_block,
        definitions_block=definitions_block,
        section_a="",
        text_a="",
        section_b="",
        text_b="",
    )
    lint_non_directive_label(static_only)


def build_scope_shift_prompt(candidate: CascadeCandidate) -> str:
    """Build a strictly non-directive structured prompt for verifying one pair."""
    if not isinstance(candidate, CascadeCandidate):
        raise TypeError("candidate must be a CascadeCandidate")
    _lint_static_prompt_template()
    labels_block = ", ".join(sorted(ALLOWED_LABELS))
    definitions_block = _format_definitions_block()
    sec_a = candidate.unit_a.section_heading or candidate.unit_a.section_id
    sec_b = candidate.unit_b.section_heading or candidate.unit_b.section_id
    return _STATIC_PROMPT_TEMPLATE.format(
        labels_block=labels_block,
        definitions_block=definitions_block,
        section_a=sec_a,
        text_a=candidate.unit_a.text,
        section_b=sec_b,
        text_b=candidate.unit_b.text,
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _extract_json_payload(raw_text: str) -> str:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_scope_shift_response(
    raw_text: str,
    *,
    fail_closed: bool = True,
) -> ScopeShiftVerdict | None:
    """Strictly parse and lint a verifier JSON response.

    Handles optional fenced ``json`` blocks, rejects ``NaN``/``Inf``, validates
    the label enum and finite ``confidence`` in ``[0.0, 1.0]``, and lints
    ``observation`` through ``analysis.signal_contract.lint_non_directive_label``.

    When ``fail_closed=True`` (default), returns ``None`` on malformed,
    out-of-range, or directive output. When ``fail_closed=False``, raises
    ``ValueError``.
    """
    try:
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("verifier response must be a non-empty string")
        candidate = _extract_json_payload(raw_text)
        try:
            parsed = json.loads(candidate, parse_constant=_reject_json_constant)
        except (ValueError, TypeError):
            raise ValueError("invalid JSON payload in verifier response") from None
        if not isinstance(parsed, dict):
            raise ValueError("verifier response must be a JSON object")

        label = parsed.get("label")
        confidence = parsed.get("confidence")
        observation = parsed.get("observation")
        return ScopeShiftVerdict(
            label=label,  # type: ignore[arg-type]
            confidence=confidence,  # type: ignore[arg-type]
            observation=observation,  # type: ignore[arg-type]
        )
    except ValueError:
        if fail_closed:
            return None
        raise


def _utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _build_symmetric_signals(
    candidate: CascadeCandidate,
    verdict: ScopeShiftVerdict,
    *,
    verifier_model: str,
    computed_at: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    method_ref = lint_non_directive_label(f"slow_cascade:{verifier_model}")
    provenance = SignalProvenance(
        basis=DEFAULT_PROVENANCE_BASIS,
        expert_count=0,
        calibration={
            "verifier_model": verifier_model,
            "conflict_subtype": verdict.label,
        },
    )
    anchor_a = candidate.unit_a.to_paired_anchor()
    anchor_b = candidate.unit_b.to_paired_anchor()
    evidence = {
        "conflict_subtype": verdict.label,
        "verifier_model": verifier_model,
        "pair_id": candidate.pair_id,
        "similarity": round(float(candidate.similarity), 6),
        "nli_contradiction": round(float(candidate.nli_contradiction), 6),
        "nli_entailment": round(float(candidate.nli_entailment), 6),
        "nli_neutral": round(float(candidate.nli_neutral), 6),
    }

    pair_ab = SignalPair(pair_id=candidate.pair_id, anchor_a=anchor_a, anchor_b=anchor_b)
    sig_a = build_signal_v2(
        node_id=anchor_a.node_id,
        level="sentence",
        kind=SIGNAL_KIND_CONSISTENCY,
        subkind=SIGNAL_SUBKIND_FACTUAL,
        label=SIGNAL_LABEL_CONSISTENCY,
        confidence=verdict.confidence,
        method_ref=method_ref,
        layer=DEFAULT_LAYER,
        computed_at=computed_at,
        provenance=provenance,
        observation=verdict.observation,
        section_id=anchor_a.section_id,
        section_heading=anchor_a.section_heading,
        section_type=anchor_a.section_type,
        span=anchor_a.highlight_span,
        writer_note="",
        evidence=evidence,
        pair=pair_ab,
    )

    pair_ba = SignalPair(pair_id=candidate.pair_id, anchor_a=anchor_b, anchor_b=anchor_a)
    sig_b = build_signal_v2(
        node_id=anchor_b.node_id,
        level="sentence",
        kind=SIGNAL_KIND_CONSISTENCY,
        subkind=SIGNAL_SUBKIND_FACTUAL,
        label=SIGNAL_LABEL_CONSISTENCY,
        confidence=verdict.confidence,
        method_ref=method_ref,
        layer=DEFAULT_LAYER,
        computed_at=computed_at,
        provenance=provenance,
        observation=verdict.observation,
        section_id=anchor_b.section_id,
        section_heading=anchor_b.section_heading,
        section_type=anchor_b.section_type,
        span=anchor_b.highlight_span,
        writer_note="",
        evidence=evidence,
        pair=pair_ba,
    )
    return sig_a, sig_b


def run_consistency_cascade(
    candidates: Iterable[CascadeCandidate],
    *,
    verifier_fn: Callable[[str], str],
    verifier_model: str = DEFAULT_VERIFIER_MODEL,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_workers: int = 2,
    timeout_s: float | None = 30.0,
    cancel_event: threading.Event | None = None,
    pre_filtered: bool = False,
    claim_roles: Iterable[str] = CLAIM_ROLES,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    auto_contradiction_threshold: float = DEFAULT_AUTO_CONTRADICTION_THRESHOLD,
    auto_entailment_threshold: float = DEFAULT_AUTO_ENTAILMENT_THRESHOLD,
    min_neutral: float = DEFAULT_MIN_NEUTRAL,
    min_borderline_contra: float = DEFAULT_MIN_BORDERLINE_CONTRA,
    max_pairs_per_doc: int = DEFAULT_MAX_PAIRS_PER_DOC,
    computed_at: str | None = None,
) -> list[dict[str, Any]]:
    """Run the bounded cross-section slow-cascade verifier and emit symmetric v2 signals.

    Stays silent on ``"aligned"``, ``"unrelated"``, sub-threshold confidences,
    cancelled runs, timeouts, malformed/directive responses, and verifier errors.
    """
    if not callable(verifier_fn):
        raise TypeError("verifier_fn must be callable")
    model_str = _require_nonempty_str("verifier_model", verifier_model).strip()
    lint_non_directive_label(f"slow_cascade:{model_str}")
    min_conf_f = _require_unit_float("min_confidence", min_confidence)
    max_workers_i = _require_int_at_least("max_workers", max_workers, 1)
    if timeout_s is not None:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0.0
        ):
            raise ValueError("timeout_s must be a positive finite number or None")
    if cancel_event is not None and not isinstance(cancel_event, threading.Event):
        raise TypeError("cancel_event must be a threading.Event or None")
    if computed_at is not None:
        _require_nonempty_str("computed_at", computed_at)

    if cancel_event is not None and cancel_event.is_set():
        return []

    if pre_filtered:
        selected = list(candidates)
        for cand in selected:
            if not isinstance(cand, CascadeCandidate):
                raise TypeError("each candidate must be a CascadeCandidate")
    else:
        selected = select_cascade_candidates(
            candidates,
            claim_roles=claim_roles,
            min_similarity=min_similarity,
            auto_contradiction_threshold=auto_contradiction_threshold,
            auto_entailment_threshold=auto_entailment_threshold,
            min_neutral=min_neutral,
            min_borderline_contra=min_borderline_contra,
            max_pairs_per_doc=max_pairs_per_doc,
        )

    if not selected:
        return []

    if cancel_event is not None and cancel_event.is_set():
        return []

    def _verify_one(cand: CascadeCandidate) -> ScopeShiftVerdict | None:
        if cancel_event is not None and cancel_event.is_set():
            return None
        try:
            prompt = build_scope_shift_prompt(cand)
            raw = verifier_fn(prompt)
        except Exception:
            return None
        if cancel_event is not None and cancel_event.is_set():
            return None
        return parse_scope_shift_response(raw, fail_closed=True)

    verdicts: list[ScopeShiftVerdict | None] = [None] * len(selected)
    deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
    worker_count = min(max_workers_i, len(selected))

    executor = ThreadPoolExecutor(max_workers=worker_count)
    cancelled_or_timed_out = False
    try:
        futures: list[tuple[int, Future[ScopeShiftVerdict | None]]] = []
        for idx, cand in enumerate(selected):
            if cancel_event is not None and cancel_event.is_set():
                cancelled_or_timed_out = True
                break
            futures.append((idx, executor.submit(_verify_one, cand)))

        for idx, fut in futures:
            if cancel_event is not None and cancel_event.is_set():
                cancelled_or_timed_out = True
                break
            remaining: float | None = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    cancelled_or_timed_out = True
                    break
            try:
                verdicts[idx] = fut.result(timeout=remaining)
            except (FuturesTimeoutError, TimeoutError):
                cancelled_or_timed_out = True
                break
            except Exception:
                verdicts[idx] = None
    finally:
        executor.shutdown(wait=not cancelled_or_timed_out, cancel_futures=True)

    if cancel_event is not None and cancel_event.is_set():
        return []

    ts = computed_at if computed_at is not None else _utc_now_iso()
    emitted: list[dict[str, Any]] = []
    for cand, verdict in zip(selected, verdicts):
        if verdict is None:
            continue
        if not verdict.is_conflict:
            continue
        if verdict.confidence < min_conf_f:
            continue
        sig_a, sig_b = _build_symmetric_signals(
            cand,
            verdict,
            verifier_model=model_str,
            computed_at=ts,
        )
        emitted.append(sig_a)
        emitted.append(sig_b)

    return emitted


__all__ = [
    "ALLOWED_LABELS",
    "CLAIM_ROLES",
    "CONFLICT_LABELS",
    "DEFAULT_AUTO_CONTRADICTION_THRESHOLD",
    "DEFAULT_AUTO_ENTAILMENT_THRESHOLD",
    "DEFAULT_LAYER",
    "DEFAULT_MAX_PAIRS_PER_DOC",
    "DEFAULT_MIN_BORDERLINE_CONTRA",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MIN_NEUTRAL",
    "DEFAULT_MIN_SIMILARITY",
    "DEFAULT_PROVENANCE_BASIS",
    "DEFAULT_VERIFIER_MODEL",
    "LABEL_DEFINITIONS",
    "SIGNAL_KIND_CONSISTENCY",
    "SIGNAL_LABEL_CONSISTENCY",
    "SIGNAL_SUBKIND_FACTUAL",
    "CascadeCandidate",
    "CascadeUnit",
    "ScopeShiftVerdict",
    "build_scope_shift_prompt",
    "parse_scope_shift_response",
    "run_consistency_cascade",
    "select_cascade_candidates",
]
