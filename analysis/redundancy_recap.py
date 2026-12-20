"""RD-02 slow-layer redundancy classifier: separate repetition from intentional recap.

Consumes RD-01 ``RedundantPair`` candidates, RD-03 ``filter_suppressed``, GE-04
``LLMClient`` and SF-01..04 ``Signal`` / ``SignalFlag``. Summary, abstract,
conclusion and recommendation sections restate earlier points by design and are
classified deterministically as ``intentional_recap`` without an LLM call unless
``consult_llm_on_recap_section=True`` is requested. Other cross-section pairs
are sent to a local ``LLMClient`` for structured JSON classification.

Invariants (docs/architecture.md):
- I2: cross-level pairs are rejected.
- I4: emitted signals carry confidence, method_ref and layer="confirmed".
- I6: ``emit_redundancy_signals`` defaults to ``default_flags()`` where
  ``"redundancy"`` is off until gate G-04 reads ``passed``.
- I8: no aggregate quality label; prompt avoids banned I8 words.
- I9: stdlib + local modules only; network policy owned by ``LLMClient``.

Unwired in live editor / slow-path orchestration by design until the app shell
and gate G-04 pass. Single pass over one document's candidate pairs (O(pairs)
memory and calls, bounded by RD-01 ``limit``; no corpus loops).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
import json
import math
import re

from analysis.redundancy import RedundantPair
from analysis.redundancy_suppression import filter_suppressed
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams

VERDICT_REPETITION = "repetition"
VERDICT_INTENTIONAL_RECAP = "intentional_recap"
VERDICTS = frozenset({VERDICT_REPETITION, VERDICT_INTENTIONAL_RECAP})
SOURCES = frozenset({"section_rule", "fast_scorer", "llm"})
LEVELS = frozenset({"sentence", "block", "section"})
# Both thresholds of the two-layer path by default: the fast score decides alone (D-164).
DEFAULT_FAST_CUTOFF = 0.5
DEFAULT_RECAP_SECTION_TYPES = frozenset({
    "summary",
    "executive_summary",
    "abstract",
    "conclusion",
    "conclusions",
    "recommendations",
})
METHOD_REF = "rd-02-slow-recap-check"
FAST_METHOD_REF = "rd-02-fast-recap-check"
DEFAULT_SAMPLING = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=256)

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```$", re.IGNORECASE | re.DOTALL)


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _validate_unit_interval(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0]")
    return float(value)


def _validate_confidence(value: object) -> float:
    return _validate_unit_interval("confidence", value)


def _normalize_section_type(section_type: str, field_name: str = "section_type") -> str:
    _require_non_empty_str(field_name, section_type)
    cleaned = section_type.strip().lower().replace("-", " ").replace("_", " ")
    return "_".join(cleaned.split())


@dataclass(frozen=True)
class UnitContext:
    node_id: str
    section_id: str
    section_type: str
    text: str
    level: str = "sentence"

    def __post_init__(self) -> None:
        for field_name in ("node_id", "section_id", "section_type", "text"):
            _require_non_empty_str(field_name, getattr(self, field_name))
        if not isinstance(self.level, str) or self.level not in LEVELS:
            raise ValueError(f"level must be one of {sorted(LEVELS)}")


@dataclass(frozen=True)
class FastRecapScore:
    repetition_prob: float
    rationale: str

    def __post_init__(self) -> None:
        prob = _validate_unit_interval("repetition_prob", self.repetition_prob)
        object.__setattr__(self, "repetition_prob", prob)
        _require_non_empty_str("rationale", self.rationale)


@dataclass(frozen=True)
class RecapVerdict:
    pair: RedundantPair
    verdict: str
    confidence: float
    rationale: str
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.pair, RedundantPair):
            raise TypeError("pair must be a RedundantPair")
        if not isinstance(self.verdict, str) or self.verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
        _validate_confidence(self.confidence)
        _require_non_empty_str("rationale", self.rationale)
        if not isinstance(self.source, str) or self.source not in SOURCES:
            raise ValueError(f"source must be one of {sorted(SOURCES)}")


def is_recap_section_pair(
    first_section_type: str,
    second_section_type: str,
    recap_section_types: Collection[str] = DEFAULT_RECAP_SECTION_TYPES,
) -> bool:
    """Return True iff either section type belongs to ``recap_section_types``."""
    first_norm = _normalize_section_type(first_section_type, "first_section_type")
    second_norm = _normalize_section_type(second_section_type, "second_section_type")
    normalized_recaps = {
        _normalize_section_type(item, "recap_section_types entry")
        for item in recap_section_types
    }
    return first_norm in normalized_recaps or second_norm in normalized_recaps


def render_recap_prompt(
    pair: RedundantPair,
    first: UnitContext,
    second: UnitContext,
) -> str:
    """Render a deterministic local-LLM prompt for repetition vs intentional recap."""
    if not isinstance(pair, RedundantPair):
        raise TypeError("pair must be a RedundantPair")
    if not isinstance(first, UnitContext) or not isinstance(second, UnitContext):
        raise TypeError("first and second must be UnitContext instances")
    return (
        "Decide whether the second passage is unintentional repetition of the first "
        "passage across sections, or an intentional recap (such as summarizing, "
        "synthesizing, or explicitly calling back an earlier point).\n\n"
        f"Level: {first.level}\n"
        f"Cosine similarity: {pair.score:.4f}\n\n"
        f"First passage (section type: {first.section_type}):\n"
        f"{first.text}\n\n"
        f"Second passage (section type: {second.section_type}):\n"
        f"{second.text}\n\n"
        "Respond with strict JSON only, using this exact schema:\n"
        '{"verdict": "repetition" | "intentional_recap", '
        '"confidence": <number between 0.0 and 1.0>, '
        '"rationale": "<brief reason>"}'
    )


def parse_recap_response(raw: str) -> tuple[str, float, str]:
    """Parse strict JSON verdict from an LLM response without echoing raw text on error."""
    if not isinstance(raw, str):
        raise ValueError("malformed recap response: expected string")
    text = raw.strip()
    match = _FENCE_RE.match(text)
    if match is not None:
        text = match.group(1).strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError("malformed recap response: invalid JSON") from None
    if not isinstance(data, dict):
        raise ValueError("malformed recap response: expected JSON object")

    verdict = data.get("verdict")
    if not isinstance(verdict, str) or verdict not in VERDICTS:
        raise ValueError("malformed recap response: invalid verdict")

    try:
        confidence = _validate_confidence(data.get("confidence"))
    except ValueError:
        raise ValueError("malformed recap response: invalid confidence") from None

    rationale_raw = data.get("rationale")
    if not isinstance(rationale_raw, str) or not rationale_raw.strip():
        raise ValueError("malformed recap response: invalid rationale")

    return verdict, confidence, rationale_raw.strip()


def _validate_pair_and_contexts(
    pair: RedundantPair,
    first: UnitContext,
    second: UnitContext,
) -> None:
    if not isinstance(pair, RedundantPair):
        raise TypeError("pair must be a RedundantPair")
    if not isinstance(first, UnitContext) or not isinstance(second, UnitContext):
        raise TypeError("first and second must be UnitContext instances")
    if first.node_id != pair.first or second.node_id != pair.second:
        raise ValueError("context node_ids must match pair.first and pair.second")
    if first.section_id != pair.first_section or second.section_id != pair.second_section:
        raise ValueError("context section_ids must match pair.first_section and pair.second_section")
    if first.level != second.level:
        raise ValueError("cross-level pair rejected (invariant I2)")


def _validate_two_layer_thresholds(
    low_threshold: float,
    high_threshold: float,
) -> tuple[float, float]:
    lo = _validate_unit_interval("low_threshold", low_threshold)
    hi = _validate_unit_interval("high_threshold", high_threshold)
    if lo > hi:
        raise ValueError("low_threshold must be <= high_threshold")
    return lo, hi


def classify_pair(
    pair: RedundantPair,
    first: UnitContext,
    second: UnitContext,
    *,
    client: LLMClient | None = None,
    sampling: SamplingParams | None = None,
    recap_section_types: Collection[str] = DEFAULT_RECAP_SECTION_TYPES,
    consult_llm_on_recap_section: bool = False,
) -> RecapVerdict:
    """Classify one cross-section pair as repetition or intentional recap."""
    _validate_pair_and_contexts(pair, first, second)

    if not consult_llm_on_recap_section and is_recap_section_pair(
        first.section_type, second.section_type, recap_section_types
    ):
        return RecapVerdict(
            pair=pair,
            verdict=VERDICT_INTENTIONAL_RECAP,
            confidence=1.0,
            rationale="restate-by-design section type",
            source="section_rule",
        )

    if not isinstance(client, LLMClient):
        raise TypeError("client must be an LLMClient when LLM review is required")
    effective_sampling = DEFAULT_SAMPLING if sampling is None else sampling
    raw = client.complete(render_recap_prompt(pair, first, second), effective_sampling)
    verdict, confidence, rationale = parse_recap_response(raw)
    return RecapVerdict(
        pair=pair,
        verdict=verdict,
        confidence=confidence,
        rationale=rationale,
        source="llm",
    )


def classify_pair_two_layer(
    pair: RedundantPair,
    first: UnitContext,
    second: UnitContext,
    *,
    fast_scorer: Callable[[RedundantPair, UnitContext, UnitContext], FastRecapScore],
    client: LLMClient | None = None,
    sampling: SamplingParams | None = None,
    recap_section_types: Collection[str] = DEFAULT_RECAP_SECTION_TYPES,
    consult_llm_on_recap_section: bool = False,
    low_threshold: float = DEFAULT_FAST_CUTOFF,
    high_threshold: float = DEFAULT_FAST_CUTOFF,
) -> RecapVerdict:
    """Fast-first two-layer classifier: section rule -> fast model -> LLM only in a band the caller names.

    By default the fast score decides alone: a probability of ``0.5`` or more is a repetition, and no
    client is called. With ``low_threshold < high_threshold`` a given client is asked strictly between
    them. The band was measured on public pairs and showed no gain (OOD-08, LLM-built labels). Whoever
    wires a fast scorer maps the audited raw cut-off ``5.5625`` to ``0.5`` (D-164).
    """
    _validate_pair_and_contexts(pair, first, second)
    if not callable(fast_scorer):
        raise TypeError("fast_scorer must be callable")
    lo, hi = _validate_two_layer_thresholds(low_threshold, high_threshold)

    if not consult_llm_on_recap_section and is_recap_section_pair(
        first.section_type, second.section_type, recap_section_types
    ):
        return RecapVerdict(
            pair=pair,
            verdict=VERDICT_INTENTIONAL_RECAP,
            confidence=1.0,
            rationale="restate-by-design section type",
            source="section_rule",
        )

    fast_result = fast_scorer(pair, first, second)
    if not isinstance(fast_result, FastRecapScore):
        raise TypeError("fast_scorer must return a FastRecapScore")
    prob = fast_result.repetition_prob

    if prob >= hi:
        return RecapVerdict(
            pair=pair,
            verdict=VERDICT_REPETITION,
            confidence=prob,
            rationale=fast_result.rationale,
            source="fast_scorer",
        )
    if prob <= lo:
        return RecapVerdict(
            pair=pair,
            verdict=VERDICT_INTENTIONAL_RECAP,
            confidence=1.0 - prob,
            rationale=fast_result.rationale,
            source="fast_scorer",
        )

    if client is not None:
        if not isinstance(client, LLMClient):
            raise TypeError("client must be an LLMClient when LLM review is required")
        effective_sampling = DEFAULT_SAMPLING if sampling is None else sampling
        raw = client.complete(render_recap_prompt(pair, first, second), effective_sampling)
        verdict, confidence, rationale = parse_recap_response(raw)
        return RecapVerdict(
            pair=pair,
            verdict=verdict,
            confidence=confidence,
            rationale=rationale,
            source="llm",
        )

    verdict = VERDICT_REPETITION if prob >= 0.5 else VERDICT_INTENTIONAL_RECAP
    return RecapVerdict(
        pair=pair,
        verdict=verdict,
        confidence=max(prob, 1.0 - prob),
        rationale=fast_result.rationale,
        source="fast_scorer",
    )


def classify_redundant_pairs(
    pairs: Iterable[RedundantPair],
    contexts: Mapping[str, UnitContext],
    *,
    client: LLMClient | None = None,
    sampling: SamplingParams | None = None,
    suppressed: frozenset = frozenset(),
    recap_section_types: Collection[str] = DEFAULT_RECAP_SECTION_TYPES,
    consult_llm_on_recap_section: bool = False,
) -> tuple[RecapVerdict, ...]:
    """Filter RD-03 suppressed pairs, then classify remaining pairs in input order."""
    remaining = filter_suppressed(pairs, suppressed)
    verdicts: list[RecapVerdict] = []
    for pair in remaining:
        first = contexts[pair.first]
        second = contexts[pair.second]
        verdicts.append(
            classify_pair(
                pair,
                first,
                second,
                client=client,
                sampling=sampling,
                recap_section_types=recap_section_types,
                consult_llm_on_recap_section=consult_llm_on_recap_section,
            )
        )
    return tuple(verdicts)


def classify_redundant_pairs_two_layer(
    pairs: Iterable[RedundantPair],
    contexts: Mapping[str, UnitContext],
    *,
    fast_scorer: Callable[[RedundantPair, UnitContext, UnitContext], FastRecapScore],
    client: LLMClient | None = None,
    sampling: SamplingParams | None = None,
    suppressed: frozenset = frozenset(),
    recap_section_types: Collection[str] = DEFAULT_RECAP_SECTION_TYPES,
    consult_llm_on_recap_section: bool = False,
    low_threshold: float = DEFAULT_FAST_CUTOFF,
    high_threshold: float = DEFAULT_FAST_CUTOFF,
) -> tuple[RecapVerdict, ...]:
    """Filter RD-03 suppressed pairs, then classify remaining pairs via two-layer path.

    By default the fast score decides alone and no client is called, as in ``classify_pair_two_layer``.
    The band was measured on public pairs and showed no gain (OOD-08, LLM-built labels). Whoever wires
    a fast scorer maps the audited raw cut-off ``5.5625`` to ``0.5`` (D-164).
    """
    if not callable(fast_scorer):
        raise TypeError("fast_scorer must be callable")
    lo, hi = _validate_two_layer_thresholds(low_threshold, high_threshold)
    remaining = filter_suppressed(pairs, suppressed)
    verdicts: list[RecapVerdict] = []
    for pair in remaining:
        first = contexts[pair.first]
        second = contexts[pair.second]
        verdicts.append(
            classify_pair_two_layer(
                pair,
                first,
                second,
                fast_scorer=fast_scorer,
                client=client,
                sampling=sampling,
                recap_section_types=recap_section_types,
                consult_llm_on_recap_section=consult_llm_on_recap_section,
                low_threshold=lo,
                high_threshold=hi,
            )
        )
    return tuple(verdicts)


def emit_redundancy_signals(
    verdicts: Iterable[RecapVerdict],
    contexts: Mapping[str, UnitContext],
    *,
    computed_at: str,
    flags: Mapping[str, SignalFlag] | None = None,
    method_ref: str = METHOD_REF,
    fast_method_ref: str = FAST_METHOD_REF,
) -> tuple[Signal, ...]:
    """Emit redundancy Signals for repetitions only when gate G-04 is enabled."""
    _require_non_empty_str("computed_at", computed_at)
    active_flags = default_flags() if flags is None else flags
    flag = active_flags.get("redundancy")
    if flag is None or not flag.enabled:
        return ()

    signals: list[Signal] = []
    for verdict in verdicts:
        if not isinstance(verdict, RecapVerdict):
            raise TypeError("verdicts must contain RecapVerdict instances")
        if verdict.verdict != VERDICT_REPETITION:
            continue
        second_ctx = contexts[verdict.pair.second]
        if verdict.source == "fast_scorer":
            layer = "provisional"
            sig_method_ref = fast_method_ref
        else:
            layer = "confirmed"
            sig_method_ref = method_ref
        signals.append(
            Signal(
                node_id=verdict.pair.second,
                level=second_ctx.level,
                kind="redundancy",
                value={
                    "other_node_id": verdict.pair.first,
                    "first_section": verdict.pair.first_section,
                    "second_section": verdict.pair.second_section,
                    "similarity": verdict.pair.score,
                    "verdict": VERDICT_REPETITION,
                    "rationale": verdict.rationale,
                    "source": verdict.source,
                },
                confidence=verdict.confidence,
                method_ref=sig_method_ref,
                layer=layer,
                computed_at=computed_at,
            )
        )
    return tuple(signals)
