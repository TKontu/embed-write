"""RG-02 baseline-LLM default-style rewrites of corpus sentences (G-06).

Generates, validates, persists (streaming JSONL), and bridges content-controlled
default-style baseline-LLM rewrites of corpus sentences into RG-04
(``analysis.register_features.compare``) and RG-03
(``analysis.register_classifier.RegisterExample``).

Invariants upheld:
    - I2 (same-level embeddings only): ``to_register_examples`` raises
      ``CrossLevelError`` for non-sentence levels.
    - I8 (no aggregate quality/coherence score): content preservation is a
      boolean guard with explicit failure reasons and a separate
      ``ConsistencyReport``; no combined quality score is computed.
    - I9 (local models only): all completions go through local
      ``generation.llm_client.LLMClient``; no remote network calls.

Connections:
    Consumes ``LLMClient`` (GE-04), ``SamplingParams`` (GE-06),
    ``check_consistency`` / ``ConsistencyReport`` (SP-04), ``compare`` /
    ``FeatureReport`` (RG-04), ``RegisterExample`` (RG-03), and
    ``CrossLevelError`` (I2). Unwired in live editor/CLI orchestration by
    design until gate G-06 runs on the corpus with a local baseline LLM.

Scale and memory bound:
    ``rewrite_sentences``, ``save_rewrites``, ``load_rewrites``, and
    ``to_register_examples`` stream in ``O(1)`` per record (plus
    ``O(|skip_node_ids|)`` when resuming). ``compare_rewrite_features``
    delegates to RG-04's ``compare`` (``O(n)`` per feature; 100k-sentence
    bound untested and recorded as a residual).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from analysis.numbers import ConsistencyReport, Quantity, check_consistency
from analysis.register_classifier import (
    CORPUS_LABEL,
    LEVEL,
    LLM_LABEL,
    RegisterExample,
)
from analysis.register_features import FeatureReport, compare
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.vectors import CrossLevelError

__all__ = [
    "PROMPT_VERSION",
    "STATUS_ERROR",
    "STATUS_OK",
    "STATUS_REJECTED",
    "STATUSES",
    "ContentCheck",
    "RewriteRecord",
    "SourceSentence",
    "check_content_preserved",
    "compare_rewrite_features",
    "load_rewrites",
    "parse_rewrite_response",
    "render_rewrite_prompt",
    "rewrite_sentences",
    "save_rewrites",
    "to_register_examples",
]

PROMPT_VERSION = "rg-02-baseline-rewrite-v1"
STATUS_OK = "ok"
STATUS_REJECTED = "rejected"
STATUS_ERROR = "error"
STATUSES = frozenset({STATUS_OK, STATUS_REJECTED, STATUS_ERROR})

_KNOWN_LEVELS = frozenset({"sentence", "block", "section"})


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_optional_non_empty_str(name: str, value: object) -> str | None:
    if value is None:
        return None
    return _require_non_empty_str(name, value)


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number (not bool)")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite")
    return fval


def _require_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer (not bool)")
    return value


def _require_sentence_level(name: str, value: object) -> str:
    if not isinstance(value, str) or value not in _KNOWN_LEVELS:
        raise ValueError(f"{name} must be {LEVEL!r}, got {value!r}")
    if value != LEVEL:
        raise CrossLevelError(
            f"RG-02 baseline rewrites require {LEVEL!r} embeddings, got {value!r}"
        )
    return value


def _quantity_to_dict(q: Quantity) -> dict[str, Any]:
    return {
        "value": q.value,
        "unit": q.unit,
        "dimension": q.dimension,
        "span": [q.span[0], q.span[1]],
        "text": q.text,
    }


def _quantity_from_dict(data: object) -> Quantity:
    if not isinstance(data, Mapping):
        raise ValueError("quantity must be a mapping")
    expected = {"value", "unit", "dimension", "span", "text"}
    if set(data.keys()) != expected:
        raise ValueError("quantity keys mismatch")
    value = _require_finite_float("quantity.value", data["value"])
    unit = _require_optional_non_empty_str("quantity.unit", data["unit"])
    dimension = _require_optional_non_empty_str("quantity.dimension", data["dimension"])
    raw_span = data["span"]
    if not isinstance(raw_span, list) or len(raw_span) != 2:
        raise ValueError("quantity.span must be a 2-element list")
    start = _require_int("quantity.span[0]", raw_span[0])
    end = _require_int("quantity.span[1]", raw_span[1])
    if start < 0 or end < start:
        raise ValueError("quantity.span must satisfy 0 <= start <= end")
    text = _require_non_empty_str("quantity.text", data["text"])
    return Quantity(value=value, unit=unit, dimension=dimension, span=(start, end), text=text)


def _consistency_to_dict(report: ConsistencyReport) -> dict[str, Any]:
    return {
        "supported": [
            [_quantity_to_dict(claim_q), _quantity_to_dict(src_q)]
            for claim_q, src_q in report.supported
        ],
        "unsupported": [_quantity_to_dict(q) for q in report.unsupported],
    }


def _consistency_from_dict(data: object) -> ConsistencyReport:
    if not isinstance(data, Mapping):
        raise ValueError("number_consistency must be a mapping")
    if set(data.keys()) != {"supported", "unsupported"}:
        raise ValueError("number_consistency keys mismatch")
    raw_supported = data["supported"]
    raw_unsupported = data["unsupported"]
    if not isinstance(raw_supported, list) or not isinstance(raw_unsupported, list):
        raise ValueError("number_consistency supported and unsupported must be lists")
    supported: list[tuple[Quantity, Quantity]] = []
    for pair in raw_supported:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("supported entry must be a 2-element list")
        supported.append((_quantity_from_dict(pair[0]), _quantity_from_dict(pair[1])))
    unsupported = [_quantity_from_dict(item) for item in raw_unsupported]
    return ConsistencyReport(supported=supported, unsupported=unsupported)


@dataclass(frozen=True)
class SourceSentence:
    """One corpus sentence to be rewritten in neutral default LLM style."""

    node_id: str
    document_id: str
    text: str
    move: str | None = None
    section_type: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_non_empty_str("document_id", self.document_id)
        _require_non_empty_str("text", self.text)
        _require_optional_non_empty_str("move", self.move)
        _require_optional_non_empty_str("section_type", self.section_type)


@dataclass(frozen=True)
class ContentCheck:
    """Deterministic content-preservation check result (no aggregate score)."""

    preserved: bool
    number_consistency: ConsistencyReport | None = None
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.preserved, bool):
            raise ValueError("preserved must be a bool")
        if self.number_consistency is not None and not isinstance(
            self.number_consistency, ConsistencyReport
        ):
            raise TypeError("number_consistency must be a ConsistencyReport or None")
        if not isinstance(self.reasons, tuple):
            raise ValueError("reasons must be a tuple of non-empty strings")
        for reason in self.reasons:
            _require_non_empty_str("reason", reason)
        if not self.preserved and not self.reasons:
            raise ValueError("reasons must be non-empty when preserved is False")
        if self.preserved and self.reasons:
            raise ValueError("reasons must be empty when preserved is True")

    def to_dict(self) -> dict[str, Any]:
        return {
            "preserved": self.preserved,
            "number_consistency": (
                None
                if self.number_consistency is None
                else _consistency_to_dict(self.number_consistency)
            ),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ContentCheck:
        if not isinstance(data, Mapping):
            raise ValueError("content_check must be a mapping")
        if set(data.keys()) != {"preserved", "number_consistency", "reasons"}:
            raise ValueError("content_check keys mismatch")
        preserved = data["preserved"]
        raw_nc = data["number_consistency"]
        nc = None if raw_nc is None else _consistency_from_dict(raw_nc)
        raw_reasons = data["reasons"]
        if not isinstance(raw_reasons, list):
            raise ValueError("content_check.reasons must be a list")
        return cls(preserved=preserved, number_consistency=nc, reasons=tuple(raw_reasons))


@dataclass(frozen=True)
class RewriteRecord:
    """One baseline-LLM rewrite attempt with deterministic content-check outcome."""

    node_id: str
    document_id: str
    source_text: str
    rewrite_text: str | None
    model: str
    prompt_version: str
    move: str | None = None
    section_type: str | None = None
    content_check: ContentCheck | None = None
    status: str = STATUS_OK
    error: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str("node_id", self.node_id)
        _require_non_empty_str("document_id", self.document_id)
        _require_non_empty_str("source_text", self.source_text)
        _require_non_empty_str("model", self.model)
        _require_non_empty_str("prompt_version", self.prompt_version)
        _require_optional_non_empty_str("move", self.move)
        _require_optional_non_empty_str("section_type", self.section_type)
        if self.rewrite_text is not None and not isinstance(self.rewrite_text, str):
            raise ValueError("rewrite_text must be a string or None")
        if self.content_check is not None and not isinstance(self.content_check, ContentCheck):
            raise TypeError("content_check must be a ContentCheck or None")
        if not isinstance(self.status, str) or self.status not in STATUSES:
            raise ValueError(f"status must be one of {sorted(STATUSES)}, got {self.status!r}")
        _require_optional_non_empty_str("error", self.error)

        if self.status == STATUS_OK:
            _require_non_empty_str("rewrite_text", self.rewrite_text)
            if self.content_check is None or not self.content_check.preserved:
                raise ValueError("status='ok' requires content_check with preserved=True")
            if self.error is not None:
                raise ValueError("status='ok' must have error=None")
        elif self.status == STATUS_REJECTED:
            if not isinstance(self.rewrite_text, str):
                raise ValueError("status='rejected' requires string rewrite_text")
            if self.content_check is None or self.content_check.preserved:
                raise ValueError("status='rejected' requires content_check with preserved=False")
            if self.error is not None:
                raise ValueError("status='rejected' must have error=None")
        else:
            _require_non_empty_str("error", self.error)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "document_id": self.document_id,
            "source_text": self.source_text,
            "rewrite_text": self.rewrite_text,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "move": self.move,
            "section_type": self.section_type,
            "content_check": (
                None if self.content_check is None else self.content_check.to_dict()
            ),
            "status": self.status,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RewriteRecord:
        if not isinstance(data, Mapping):
            raise ValueError("rewrite record must be a mapping")
        expected = {
            "node_id",
            "document_id",
            "source_text",
            "rewrite_text",
            "model",
            "prompt_version",
            "move",
            "section_type",
            "content_check",
            "status",
            "error",
        }
        keys = set(data.keys())
        if keys != expected:
            missing = sorted(expected - keys)
            extra = sorted(keys - expected)
            raise ValueError(f"rewrite record keys mismatch: missing={missing}, extra={extra}")
        raw_check = data["content_check"]
        check = None if raw_check is None else ContentCheck.from_dict(raw_check)
        return cls(
            node_id=data["node_id"],
            document_id=data["document_id"],
            source_text=data["source_text"],
            rewrite_text=data["rewrite_text"],
            model=data["model"],
            prompt_version=data["prompt_version"],
            move=data["move"],
            section_type=data["section_type"],
            content_check=check,
            status=data["status"],
            error=data["error"],
        )


def render_rewrite_prompt(sentence: SourceSentence) -> str:
    """Render a deterministic neutral-style rewrite prompt requesting strict JSON."""
    if not isinstance(sentence, SourceSentence):
        raise TypeError(f"sentence must be a SourceSentence, got {type(sentence).__name__}")
    return (
        "Rewrite the following sentence in a clear, neutral default style.\n"
        "Hold all facts, quantities, numbers, units, entities, and claims strictly constant: "
        "do not add, omit, round, or alter any factual claim or numeric value.\n"
        'Respond with a single JSON object matching this exact schema:\n'
        '{"rewrite": "<rewritten sentence>"}\n\n'
        f"Sentence:\n{sentence.text}\n"
    )


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def parse_rewrite_response(raw: str) -> str:
    """Parse strict JSON (with optional markdown fences) and return the rewrite string.

    Raises ValueError on malformed, missing, non-string, or empty output
    without echoing raw response text.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("malformed rewrite response: empty input")
    cleaned = _strip_code_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except (ValueError, RecursionError):
        raise ValueError("malformed rewrite response: invalid JSON") from None
    if not isinstance(parsed, dict):
        raise ValueError("malformed rewrite response: expected JSON object")
    if "rewrite" not in parsed:
        raise ValueError("malformed rewrite response: missing 'rewrite' key")
    rewrite = parsed["rewrite"]
    if not isinstance(rewrite, str) or not rewrite.strip():
        raise ValueError("malformed rewrite response: 'rewrite' must be a non-empty string")
    return rewrite.strip()


def check_content_preserved(
    source_text: str,
    rewrite_text: str,
    *,
    min_length_ratio: float = 0.35,
    max_length_ratio: float = 2.5,
    number_tolerance: float = 1e-6,
    require_distinct: bool = False,
) -> ContentCheck:
    """Deterministically check whether ``rewrite_text`` preserves ``source_text`` content."""
    _require_non_empty_str("source_text", source_text)
    if not isinstance(rewrite_text, str):
        raise ValueError("rewrite_text must be a string")
    min_ratio = _require_finite_float("min_length_ratio", min_length_ratio)
    max_ratio = _require_finite_float("max_length_ratio", max_length_ratio)
    if min_ratio <= 0.0:
        raise ValueError("min_length_ratio must be > 0")
    if max_ratio < min_ratio:
        raise ValueError("max_length_ratio must be >= min_length_ratio")
    tol = _require_finite_float("number_tolerance", number_tolerance)
    if tol < 0.0:
        raise ValueError("number_tolerance must be >= 0")
    if not isinstance(require_distinct, bool):
        raise ValueError("require_distinct must be a bool")

    src_clean = " ".join(source_text.split())
    rew_clean = " ".join(rewrite_text.split())
    if not rew_clean:
        return ContentCheck(
            preserved=False,
            number_consistency=None,
            reasons=("empty_rewrite",),
        )

    reasons: list[str] = []
    if require_distinct and src_clean == rew_clean:
        reasons.append("verbatim_copy")

    ratio = len(rew_clean) / len(src_clean)
    if ratio < min_ratio:
        reasons.append("length_too_short")
    elif ratio > max_ratio:
        reasons.append("length_too_long")

    number_report: ConsistencyReport | None
    try:
        forward = check_consistency(source_text, (rewrite_text,), rel_tol=tol)
        reverse = check_consistency(rewrite_text, (source_text,), rel_tol=tol)
    except ValueError:
        number_report = None
        reasons.append("invalid_quantity")
    else:
        if not forward.ok:
            reasons.append("missing_or_mismatched_source_numbers")
        if not reverse.ok:
            reasons.append("hallucinated_rewrite_numbers")
        number_report = forward if not forward.ok else (reverse if not reverse.ok else forward)

    return ContentCheck(
        preserved=not reasons,
        number_consistency=number_report,
        reasons=tuple(reasons),
    )


def rewrite_sentences(
    sentences: Iterable[SourceSentence],
    client: LLMClient,
    *,
    model: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    skip_node_ids: Collection[str] = (),
    on_record: Callable[[RewriteRecord], None] | None = None,
    top_p: float = 1.0,
    seed: int = 0,
    min_length_ratio: float = 0.35,
    max_length_ratio: float = 2.5,
    number_tolerance: float = 1e-6,
    require_distinct: bool = False,
) -> Iterator[RewriteRecord]:
    """Stream baseline-LLM rewrites one sentence at a time in ``O(1)`` memory.

    Per-sentence LLM or JSON parsing errors are isolated into ``status="error"``
    records rather than aborting the stream. All completions go through the
    local ``LLMClient`` (invariant I9).
    """
    if not isinstance(client, LLMClient):
        raise TypeError(f"client must be an LLMClient, got {type(client).__name__}")
    _require_non_empty_str("model", model)
    if model != client.model:
        raise ValueError(
            f"model {model!r} does not match client.model {client.model!r}"
        )
    if isinstance(skip_node_ids, (str, bytes)):
        raise TypeError("skip_node_ids must be a collection of node IDs, not str or bytes")
    _require_int("max_tokens", max_tokens)
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    temp = _require_finite_float("temperature", temperature)
    if temp < 0.0:
        raise ValueError("temperature must be >= 0")
    tp = _require_finite_float("top_p", top_p)
    if not 0.0 < tp <= 1.0:
        raise ValueError("top_p must be in (0.0, 1.0]")
    _require_int("seed", seed)
    if on_record is not None and not callable(on_record):
        raise TypeError("on_record must be callable or None")

    # Validate guard parameters eagerly.
    min_ratio = _require_finite_float("min_length_ratio", min_length_ratio)
    max_ratio = _require_finite_float("max_length_ratio", max_length_ratio)
    if min_ratio <= 0.0 or max_ratio < min_ratio:
        raise ValueError("length ratios must satisfy 0 < min_length_ratio <= max_length_ratio")
    tol = _require_finite_float("number_tolerance", number_tolerance)
    if tol < 0.0:
        raise ValueError("number_tolerance must be >= 0")
    if not isinstance(require_distinct, bool):
        raise ValueError("require_distinct must be a bool")

    skip_set = frozenset(skip_node_ids)
    sampling = SamplingParams(
        seed=seed,
        temperature=temp,
        top_p=tp,
        max_tokens=max_tokens,
    )

    def _stream() -> Iterator[RewriteRecord]:
        for sentence in sentences:
            if not isinstance(sentence, SourceSentence):
                raise TypeError(
                    f"sentence must be a SourceSentence, got {type(sentence).__name__}"
                )
            if sentence.node_id in skip_set:
                continue

            prompt = render_rewrite_prompt(sentence)
            try:
                raw_response = client.complete(prompt, sampling)
                rewrite_text = parse_rewrite_response(raw_response)
            except Exception as exc:
                record = RewriteRecord(
                    node_id=sentence.node_id,
                    document_id=sentence.document_id,
                    source_text=sentence.text,
                    rewrite_text=None,
                    model=model,
                    prompt_version=PROMPT_VERSION,
                    move=sentence.move,
                    section_type=sentence.section_type,
                    content_check=None,
                    status=STATUS_ERROR,
                    error=f"{type(exc).__name__}: {exc}",
                )
            else:
                check = check_content_preserved(
                    sentence.text,
                    rewrite_text,
                    min_length_ratio=min_ratio,
                    max_length_ratio=max_ratio,
                    number_tolerance=tol,
                    require_distinct=require_distinct,
                )
                record = RewriteRecord(
                    node_id=sentence.node_id,
                    document_id=sentence.document_id,
                    source_text=sentence.text,
                    rewrite_text=rewrite_text,
                    model=model,
                    prompt_version=PROMPT_VERSION,
                    move=sentence.move,
                    section_type=sentence.section_type,
                    content_check=check,
                    status=STATUS_OK if check.preserved else STATUS_REJECTED,
                    error=None,
                )

            if on_record is not None:
                on_record(record)
            yield record

    return _stream()


def save_rewrites(
    records: Iterable[RewriteRecord],
    path: Path | str,
    *,
    append: bool = False,
) -> int:
    """Stream ``RewriteRecord`` objects to a JSONL file and return the count written."""
    if not isinstance(append, bool):
        raise ValueError("append must be a bool")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    count = 0
    with target.open(mode, encoding="utf-8") as fh:
        for record in records:
            if not isinstance(record, RewriteRecord):
                raise TypeError(
                    f"record must be a RewriteRecord, got {type(record).__name__}"
                )
            line = json.dumps(record.to_dict(), ensure_ascii=False, allow_nan=False)
            fh.write(line + "\n")
            count += 1
    return count


def load_rewrites(path: Path | str) -> Iterator[RewriteRecord]:
    """Stream ``RewriteRecord`` objects from a JSONL file, naming line numbers on errors."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{target}:{line_no}: invalid JSON ({exc})") from None
            try:
                yield RewriteRecord.from_dict(payload)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{target}:{line_no}: invalid rewrite record ({exc})") from None


def compare_rewrite_features(records: Iterable[RewriteRecord]) -> FeatureReport:
    """Feed accepted (``status='ok'``) source/rewrite pairs into RG-04 ``compare``."""
    sources: list[str] = []
    rewrites: list[str] = []
    for record in records:
        if not isinstance(record, RewriteRecord):
            raise TypeError(f"record must be a RewriteRecord, got {type(record).__name__}")
        if record.status != STATUS_OK or record.rewrite_text is None:
            continue
        sources.append(record.source_text)
        rewrites.append(record.rewrite_text)
    return compare(sources, rewrites)


def to_register_examples(
    records: Iterable[RewriteRecord],
    embed_fn: Callable[[str], Sequence[float]],
    *,
    level: str = LEVEL,
) -> Iterator[RegisterExample]:
    """Stream paired ``"corpus"`` and ``"llm"`` ``RegisterExample`` objects for RG-03.

    Only accepted (``status="ok"``) records are emitted. Enforces invariant I2
    by raising ``CrossLevelError`` if ``level != "sentence"``.
    """
    validated_level = _require_sentence_level("level", level)
    if not callable(embed_fn):
        raise TypeError("embed_fn must be callable")

    def _stream() -> Iterator[RegisterExample]:
        for record in records:
            if not isinstance(record, RewriteRecord):
                raise TypeError(
                    f"record must be a RewriteRecord, got {type(record).__name__}"
                )
            if record.status != STATUS_OK or record.rewrite_text is None:
                continue
            yield RegisterExample(
                node_id=f"{record.node_id}:corpus",
                document_id=record.document_id,
                source=CORPUS_LABEL,
                level=validated_level,
                vector=tuple(embed_fn(record.source_text)),
            )
            yield RegisterExample(
                node_id=f"{record.node_id}:llm",
                document_id=record.document_id,
                source=LLM_LABEL,
                level=validated_level,
                vector=tuple(embed_fn(record.rewrite_text)),
            )

    return _stream()
