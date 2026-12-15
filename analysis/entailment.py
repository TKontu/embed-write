"""SP-03 slow layer: entailment check between candidate evidence and claims.

Unwired in live editor/slow-path orchestration by design until the app shell
and gate G-07 pass. Consumes Candidate (SP-02), check_consistency (SP-04),
SupportLink/SupportMap (SP-05), LLMClient (GE-04), and Signal/SignalFlag
(SF-01..04).

Scale: single pass over one document's retrieved candidates, O(claims * k)
memory and entailment calls bounded by SP-02 k; no corpus loops.
Residuals: real NLI/LLM calibration and G-07 accuracy are not yet measured;
probabilities and SP-04 quantity reports are kept separate (invariant I8).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import math

from analysis.numbers import ConsistencyReport, check_consistency
from analysis.retrieval import Candidate
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import Signal
from analysis.support_signals import SupportLink, SupportMap
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams

LABEL_ENTAILS = "entails"
LABEL_NEUTRAL = "neutral"
LABEL_CONTRADICTS = "contradicts"
LABELS = frozenset({LABEL_ENTAILS, LABEL_NEUTRAL, LABEL_CONTRADICTS})
LEVELS = frozenset({"sentence", "block", "section"})
METHOD_REF = "sp-03-slow-entailment-check"

_PROB_SUM_TOL = 1e-3
_DEFAULT_SAMPLING = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=256)


def _require_nonempty_str(name: str, value: object) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_unit_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    fval = float(value)
    if not math.isfinite(fval) or not 0.0 <= fval <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return fval


def _validate_probabilities(
    entailment_prob: object,
    neutral_prob: object,
    contradiction_prob: object,
) -> None:
    p_ent = _require_unit_float("entailment_prob", entailment_prob)
    p_neu = _require_unit_float("neutral_prob", neutral_prob)
    p_con = _require_unit_float("contradiction_prob", contradiction_prob)
    if abs((p_ent + p_neu + p_con) - 1.0) > _PROB_SUM_TOL:
        raise ValueError("entailment probabilities must sum to 1.0 within 1e-3")


@dataclass(frozen=True)
class EntailmentResult:
    label: str
    entailment_prob: float
    neutral_prob: float
    contradiction_prob: float
    rationale: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or self.label not in LABELS:
            raise ValueError(f"label must be one of {sorted(LABELS)}")
        _validate_probabilities(
            self.entailment_prob,
            self.neutral_prob,
            self.contradiction_prob,
        )
        if not isinstance(self.rationale, str):
            raise ValueError("rationale must be a string")


@dataclass(frozen=True)
class EntailmentVerdict:
    claim_id: str
    evidence_id: str
    source: str
    label: str
    entailment_prob: float
    neutral_prob: float
    contradiction_prob: float
    retrieval_score: float
    rank: int
    rationale: str = ""
    quantity_report: ConsistencyReport | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str("claim_id", self.claim_id)
        _require_nonempty_str("evidence_id", self.evidence_id)
        _require_nonempty_str("source", self.source)
        if not isinstance(self.label, str) or self.label not in LABELS:
            raise ValueError(f"label must be one of {sorted(LABELS)}")
        _validate_probabilities(
            self.entailment_prob,
            self.neutral_prob,
            self.contradiction_prob,
        )
        _require_unit_float("retrieval_score", self.retrieval_score)
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must be an int >= 1")
        if not isinstance(self.rationale, str):
            raise ValueError("rationale must be a string")
        if self.quantity_report is not None and not isinstance(
            self.quantity_report, ConsistencyReport
        ):
            raise TypeError("quantity_report must be a ConsistencyReport or None")


def render_entailment_prompt(claim_text: str, evidence_text: str) -> str:
    """Render a deterministic NLI prompt requesting strict JSON output."""
    _require_nonempty_str("claim_text", claim_text)
    _require_nonempty_str("evidence_text", evidence_text)
    return (
        "Determine whether the evidence entails, is neutral toward, or contradicts the claim.\n"
        'Respond with a single JSON object matching this schema:\n'
        '{"label": "entails"|"neutral"|"contradicts", '
        '"entailment_prob": <0..1>, "neutral_prob": <0..1>, '
        '"contradiction_prob": <0..1>, "rationale": "<brief reason>"}\n'
        "Probabilities must sum to 1.0.\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        f"Claim:\n{claim_text}\n"
    )


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def parse_entailment_response(raw: str) -> EntailmentResult:
    """Parse strict JSON (with optional markdown fences) into EntailmentResult.

    Raises ValueError on malformed or invalid output without echoing raw text.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("malformed entailment response: empty input")
    cleaned = _strip_code_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except (ValueError, RecursionError):
        raise ValueError("malformed entailment response: invalid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("malformed entailment response: expected JSON object")
    required = ("label", "entailment_prob", "neutral_prob", "contradiction_prob")
    for key in required:
        if key not in parsed:
            raise ValueError(f"malformed entailment response: missing field {key!r}")
    rationale = parsed.get("rationale", "")
    try:
        return EntailmentResult(
            label=parsed["label"],
            entailment_prob=parsed["entailment_prob"],
            neutral_prob=parsed["neutral_prob"],
            contradiction_prob=parsed["contradiction_prob"],
            rationale=rationale,
        )
    except (ValueError, TypeError):
        raise ValueError("malformed entailment response: invalid field values") from None


def llm_entailment_checker(
    client: LLMClient,
    *,
    sampling: SamplingParams | None = None,
) -> Callable[[str, str], EntailmentResult]:
    """Adapt a local LLMClient into an entailment_fn(premise, hypothesis) callable."""
    if not isinstance(client, LLMClient):
        raise TypeError("client must be an LLMClient")
    effective_sampling = _DEFAULT_SAMPLING if sampling is None else sampling
    if not isinstance(effective_sampling, SamplingParams):
        raise TypeError("sampling must be SamplingParams or None")

    def _check(evidence_text: str, claim_text: str) -> EntailmentResult:
        prompt = render_entailment_prompt(claim_text, evidence_text)
        raw = client.complete(prompt, effective_sampling)
        return parse_entailment_response(raw)

    return _check


def check_candidate(
    candidate: Candidate,
    claim_text: str,
    evidence_text: str,
    *,
    entailment_fn: Callable[[str, str], EntailmentResult],
    check_quantities: bool = True,
) -> EntailmentVerdict:
    """Evaluate one retrieved candidate against its claim text."""
    if not isinstance(candidate, Candidate):
        raise TypeError("candidate must be a Candidate")
    if not callable(entailment_fn):
        raise TypeError("entailment_fn must be callable")
    _require_nonempty_str("claim_text", claim_text)
    _require_nonempty_str("evidence_text", evidence_text)

    result = entailment_fn(evidence_text, claim_text)
    if not isinstance(result, EntailmentResult):
        raise TypeError("entailment_fn must return an EntailmentResult")

    quantity_report = (
        check_consistency(claim_text, (evidence_text,)) if check_quantities else None
    )
    return EntailmentVerdict(
        claim_id=candidate.claim_id,
        evidence_id=candidate.evidence_id,
        source=candidate.source,
        label=result.label,
        entailment_prob=float(result.entailment_prob),
        neutral_prob=float(result.neutral_prob),
        contradiction_prob=float(result.contradiction_prob),
        retrieval_score=float(candidate.score),
        rank=candidate.rank,
        rationale=result.rationale,
        quantity_report=quantity_report,
    )


def check_candidates(
    candidates: Mapping[str, Sequence[Candidate]],
    claim_texts: Mapping[str, str],
    evidence_texts: Mapping[str, str],
    *,
    entailment_fn: Callable[[str, str], EntailmentResult],
    check_quantities: bool = True,
) -> dict[str, list[EntailmentVerdict]]:
    """Evaluate retrieved candidates per claim in rank order in a single pass."""
    verdicts: dict[str, list[EntailmentVerdict]] = {}
    for claim_id, claim_candidates in candidates.items():
        claim_text = claim_texts[claim_id]
        validated: list[Candidate] = []
        for cand in claim_candidates:
            if not isinstance(cand, Candidate):
                raise TypeError("candidates entries must be Candidate instances")
            validated.append(cand)
        ordered = sorted(validated, key=lambda c: c.rank)
        claim_verdicts: list[EntailmentVerdict] = []
        for cand in ordered:
            c_text = claim_texts[cand.claim_id] if cand.claim_id != claim_id else claim_text
            e_text = evidence_texts[cand.evidence_id]
            claim_verdicts.append(
                check_candidate(
                    cand,
                    c_text,
                    e_text,
                    entailment_fn=entailment_fn,
                    check_quantities=check_quantities,
                )
            )
        verdicts[claim_id] = claim_verdicts
    return verdicts


def to_support_map(
    verdicts: Mapping[str, Sequence[EntailmentVerdict]],
    *,
    level: str,
    claim_ids: Sequence[str],
    evidence_ids: Sequence[str],
) -> SupportMap:
    """Convert entailment verdicts to a SupportMap, zeroing out contradictions."""
    if not isinstance(level, str) or level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}")
    links: list[SupportLink] = []
    for claim_verdicts in verdicts.values():
        validated: list[EntailmentVerdict] = []
        for verdict in claim_verdicts:
            if not isinstance(verdict, EntailmentVerdict):
                raise TypeError("verdicts entries must be EntailmentVerdict instances")
            validated.append(verdict)
        for verdict in sorted(validated, key=lambda v: v.rank):
            link_weight = (
                0.0 if verdict.label == LABEL_CONTRADICTS else float(verdict.entailment_prob)
            )
            links.append(SupportLink(verdict.claim_id, verdict.evidence_id, link_weight))
    return SupportMap(
        level=level,
        claim_ids=tuple(claim_ids),
        evidence_ids=tuple(evidence_ids),
        links=tuple(links),
    )


def emit_confirmed_support_signals(
    support_map: SupportMap,
    verdicts: Mapping[str, Sequence[EntailmentVerdict]],
    *,
    computed_at: str,
    flags: Mapping[str, SignalFlag] | None = None,
    threshold: float = 0.5,
    method_ref: str = METHOD_REF,
) -> tuple[Signal, ...]:
    """Emit confirmed support signals when the G-07 support flag is enabled.

    Order: contradicted claims, then unsupported claims, then unused evidence,
    each following the input order of support_map.claim_ids / evidence_ids.
    """
    if not isinstance(support_map, SupportMap):
        raise TypeError("support_map must be a SupportMap")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.0 < threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number in (0, 1]")
    _require_nonempty_str("computed_at", computed_at)
    _require_nonempty_str("method_ref", method_ref)

    active_flags = default_flags() if flags is None else flags
    flag = active_flags.get("support")
    if flag is None or not flag.enabled:
        return ()

    contradictions_by_claim: dict[str, list[EntailmentVerdict]] = {}
    for claim_verdicts in verdicts.values():
        for verdict in claim_verdicts:
            if not isinstance(verdict, EntailmentVerdict):
                raise TypeError("verdicts entries must be EntailmentVerdict instances")
            if verdict.label == LABEL_CONTRADICTS:
                contradictions_by_claim.setdefault(verdict.claim_id, []).append(verdict)

    best_claim: dict[str, float] = {}
    best_evidence: dict[str, float] = {}
    for link in support_map.links:
        weight = float(link.score)
        best_claim[link.claim_id] = max(best_claim.get(link.claim_id, 0.0), weight)
        best_evidence[link.evidence_id] = max(best_evidence.get(link.evidence_id, 0.0), weight)

    signals: list[Signal] = []
    contradicted_claims: set[str] = set()

    for claim_id in support_map.claim_ids:
        contras = contradictions_by_claim.get(claim_id)
        if contras:
            strongest = max(contras, key=lambda v: (v.contradiction_prob, -v.rank))
            contradicted_claims.add(claim_id)
            signals.append(
                Signal(
                    node_id=claim_id,
                    level=support_map.level,
                    kind="support",
                    value={
                        "status": "contradicted",
                        "evidence_id": strongest.evidence_id,
                        "contradiction_prob": strongest.contradiction_prob,
                        "rationale": strongest.rationale,
                    },
                    confidence=strongest.contradiction_prob,
                    method_ref=method_ref,
                    layer="confirmed",
                    computed_at=computed_at,
                )
            )

    for claim_id in support_map.claim_ids:
        if claim_id in contradicted_claims:
            continue
        best = best_claim.get(claim_id)
        if best is None or best < threshold:
            signals.append(
                Signal(
                    node_id=claim_id,
                    level=support_map.level,
                    kind="support",
                    value={"status": "unsupported", "best_entailment": best},
                    confidence=1.0 if best is None else 1.0 - best,
                    method_ref=method_ref,
                    layer="confirmed",
                    computed_at=computed_at,
                )
            )

    for evidence_id in support_map.evidence_ids:
        best = best_evidence.get(evidence_id)
        if best is None or best < threshold:
            signals.append(
                Signal(
                    node_id=evidence_id,
                    level=support_map.level,
                    kind="support",
                    value={"status": "evidence_unused", "best_entailment": best},
                    confidence=1.0 if best is None else 1.0 - best,
                    method_ref=method_ref,
                    layer="confirmed",
                    computed_at=computed_at,
                )
            )

    return tuple(signals)
