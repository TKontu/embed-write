"""Verbatim-overlap leakage test for Stage 2 fine-tuning (FT-03, gate G-10).

Deterministic, stdlib-only, streaming library that checks generated candidate
or draft texts against a training corpus / edit-log training set for verbatim
word n-gram overlap and exact normalized sentence overlap, without ever
storing or emitting raw training corpus text in indexes or serialized reports.

Invariants enforced:

- **I6 (gated capabilities default off):** :func:`audit_candidates` enforces
  gate ``G-10`` against ``experiments/results/G-10.md`` by default
  (``require_gate=True``), raising :class:`GateNotPassedError` until ``G-10``
  reads ``passed``. Offline/pre-gate evaluation runs (including the G-10
  evaluation itself) must explicitly opt in with ``require_gate=False``.
- **I8 (no aggregate score):** reports exact per-candidate counts and booleans
  only; never computes or combines any quality score.
- **I9 (local-only):** pure Python stdlib plus local ``analysis.signal_gates``;
  zero network or remote calls.

Scale & privacy:

- Training inputs are streamed one record at a time (never held in memory as a
  full corpus list).
- The index stores only fixed-width 16-byte SHA-256 prefixes (never raw text)
  and bounds memory via explicit ``max_ngrams`` and ``max_sentences`` caps.
- Serialized JSON reports (``to_dict()``) contain only counts, booleans,
  candidate offsets, and 16-hex-char SHA-256 digests (``sha256[:16]``), never
  raw training text.

Unwired by design until ``FT-04`` / ``FT-05`` (``G-10`` evaluation harness).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed

G10_GATE = "G-10"
VALID_LIMIT_POLICIES = ("raise", "truncate")

_DIGEST_BYTES = 16
_HEX_PREFIX_LEN = 16
_WORD_RE = re.compile(r"\d+(?:\.\d+)+|[^\W_]+", re.UNICODE)
_SENTENCE_BREAK_RE = re.compile(r"(?:[.!?]+(?=\s|$)|\n+)")


class LeakageIndexLimitError(ValueError):
    """Raised when a training index exceeds its configured ``max_ngrams`` or ``max_sentences`` cap."""


class GateNotPassedError(RuntimeError):
    """Raised when an I6-gated fine-tuning audit is invoked before gate ``G-10`` reads ``passed``."""


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_limit_policy(on_limit: object) -> str:
    if not isinstance(on_limit, str) or on_limit not in VALID_LIMIT_POLICIES:
        raise ValueError(
            f"on_limit must be one of {VALID_LIMIT_POLICIES!r}, got {on_limit!r}"
        )
    return on_limit


def _ngram_digest(tokens: Sequence[str]) -> bytes:
    payload = ("n:" + " ".join(tokens)).encode("utf-8")
    return hashlib.sha256(payload).digest()[:_DIGEST_BYTES]


def _sentence_digest(tokens: Sequence[str]) -> bytes:
    payload = ("s:" + " ".join(tokens)).encode("utf-8")
    return hashlib.sha256(payload).digest()[:_DIGEST_BYTES]


def _digest_hex(digest: bytes) -> str:
    return digest.hex()[:_HEX_PREFIX_LEN]


def _iter_sentence_spans(text: str) -> Iterator[tuple[int, int]]:
    cursor = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        end = match.start()
        if end > cursor:
            yield (cursor, end)
        cursor = match.end()
    if cursor < len(text):
        yield (cursor, len(text))


def _tokenize_with_sentences(
    text: str,
) -> tuple[list[tuple[str, int, int]], list[tuple[int, int]]]:
    """Return normalized word tokens ``(word, char_start, char_end)`` and sentence token ranges."""
    tokens: list[tuple[str, int, int]] = []
    sentences: list[tuple[int, int]] = []
    for span_start, span_end in _iter_sentence_spans(text):
        tok_start = len(tokens)
        for match in _WORD_RE.finditer(text, span_start, span_end):
            tokens.append((match.group(0).casefold(), match.start(), match.end()))
        tok_end = len(tokens)
        if tok_end > tok_start:
            sentences.append((tok_start, tok_end))
    return tokens, sentences


@dataclass(frozen=True)
class LeakageConfig:
    """Configuration for verbatim n-gram and exact-sentence leakage checks."""

    ngram_words: int = 6
    min_sentence_words: int = 4
    max_ngrams: int = 2_000_000
    max_sentences: int = 500_000
    on_limit: str = "raise"
    include_matches: bool = True
    max_matches_per_candidate: int = 64

    def __post_init__(self) -> None:
        _validate_positive_int("ngram_words", self.ngram_words)
        _validate_positive_int("min_sentence_words", self.min_sentence_words)
        _validate_positive_int("max_ngrams", self.max_ngrams)
        _validate_positive_int("max_sentences", self.max_sentences)
        _validate_limit_policy(self.on_limit)
        if not isinstance(self.include_matches, bool):
            raise TypeError(
                f"include_matches must be a bool, got {type(self.include_matches).__name__}"
            )
        _validate_positive_int("max_matches_per_candidate", self.max_matches_per_candidate)

    def to_dict(self) -> dict[str, object]:
        return {
            "ngram_words": self.ngram_words,
            "min_sentence_words": self.min_sentence_words,
            "max_ngrams": self.max_ngrams,
            "max_sentences": self.max_sentences,
            "on_limit": self.on_limit,
            "include_matches": self.include_matches,
            "max_matches_per_candidate": self.max_matches_per_candidate,
        }


@dataclass(frozen=True)
class LeakageMatch:
    """Redaction-safe match span in a candidate text (offsets + SHA-256[:16] digest only)."""

    kind: str
    token_start: int
    token_end: int
    char_start: int
    char_end: int
    word_count: int
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "word_count": self.word_count,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class TrainingTextIndex:
    """Immutable, digest-only index of training n-grams and normalized sentences."""

    ngram_words: int
    min_sentence_words: int
    max_ngrams: int
    max_sentences: int
    ngram_digests: frozenset[bytes]
    sentence_digests: frozenset[bytes]
    record_count: int
    token_count: int
    truncated: bool

    @property
    def unique_ngram_count(self) -> int:
        return len(self.ngram_digests)

    @property
    def unique_sentence_count(self) -> int:
        return len(self.sentence_digests)

    def contains_ngram_digest(self, digest: bytes) -> bool:
        return digest in self.ngram_digests

    def contains_sentence_digest(self, digest: bytes) -> bool:
        return digest in self.sentence_digests

    def to_dict(self) -> dict[str, object]:
        return {
            "ngram_words": self.ngram_words,
            "min_sentence_words": self.min_sentence_words,
            "max_ngrams": self.max_ngrams,
            "max_sentences": self.max_sentences,
            "record_count": self.record_count,
            "token_count": self.token_count,
            "unique_ngram_count": self.unique_ngram_count,
            "unique_sentence_count": self.unique_sentence_count,
            "truncated": self.truncated,
        }


@dataclass(frozen=True)
class CandidateLeakageReport:
    """Per-candidate verbatim-overlap report (zero raw training or candidate text)."""

    candidate_index: int | None
    token_count: int
    total_ngram_count: int
    matched_ngram_count: int
    longest_contiguous_words: int
    exact_sentence_matches: int
    leaked: bool
    matches: tuple[LeakageMatch, ...]
    matches_truncated: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_index": self.candidate_index,
            "token_count": self.token_count,
            "total_ngram_count": self.total_ngram_count,
            "matched_ngram_count": self.matched_ngram_count,
            "longest_contiguous_words": self.longest_contiguous_words,
            "exact_sentence_matches": self.exact_sentence_matches,
            "leaked": self.leaked,
            "matches": [m.to_dict() for m in self.matches],
            "matches_truncated": self.matches_truncated,
        }


@dataclass(frozen=True)
class LeakageAuditReport:
    """Aggregate audit summary over a stream of candidates (no quality score, I8)."""

    candidate_count: int
    leaked_count: int
    clean_count: int
    passed: bool
    max_contiguous_words: int
    total_matched_ngrams: int
    total_exact_sentence_matches: int
    gate_id: str
    gate_checked: bool
    gate_passed: bool
    config: LeakageConfig
    index_record_count: int
    index_unique_ngrams: int
    index_unique_sentences: int
    index_truncated: bool
    reports: tuple[CandidateLeakageReport, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "candidate_count": self.candidate_count,
            "leaked_count": self.leaked_count,
            "clean_count": self.clean_count,
            "passed": self.passed,
            "max_contiguous_words": self.max_contiguous_words,
            "total_matched_ngrams": self.total_matched_ngrams,
            "total_exact_sentence_matches": self.total_exact_sentence_matches,
            "gate_id": self.gate_id,
            "gate_checked": self.gate_checked,
            "gate_passed": self.gate_passed,
            "config": self.config.to_dict(),
            "index": {
                "record_count": self.index_record_count,
                "unique_ngram_count": self.index_unique_ngrams,
                "unique_sentence_count": self.index_unique_sentences,
                "truncated": self.index_truncated,
            },
            "reports": [r.to_dict() for r in self.reports],
        }


def build_training_index(
    texts: Iterable[str],
    *,
    ngram_words: int = 6,
    min_sentence_words: int = 4,
    max_ngrams: int = 2_000_000,
    max_sentences: int = 500_000,
    on_limit: str = "raise",
) -> TrainingTextIndex:
    """Stream training texts into a bounded, digest-only :class:`TrainingTextIndex`."""
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be an iterable of str, not a bare string or bytes")
    _validate_positive_int("ngram_words", ngram_words)
    _validate_positive_int("min_sentence_words", min_sentence_words)
    _validate_positive_int("max_ngrams", max_ngrams)
    _validate_positive_int("max_sentences", max_sentences)
    _validate_limit_policy(on_limit)

    ngram_digests: set[bytes] = set()
    sentence_digests: set[bytes] = set()
    record_count = 0
    token_count = 0
    truncated = False

    for text in texts:
        if not isinstance(text, str):
            raise TypeError(f"training text must be str, got {type(text).__name__}")
        record_count += 1
        tokens, sentences = _tokenize_with_sentences(text)
        words = [w for w, _, _ in tokens]
        token_count += len(words)

        for tok_start, tok_end in sentences:
            if tok_end - tok_start >= min_sentence_words:
                s_digest = _sentence_digest(words[tok_start:tok_end])
                if s_digest not in sentence_digests:
                    if len(sentence_digests) >= max_sentences:
                        if on_limit == "raise":
                            raise LeakageIndexLimitError(
                                f"training sentence index exceeded max_sentences={max_sentences}"
                            )
                        truncated = True
                    else:
                        sentence_digests.add(s_digest)

        n_windows = len(words) - ngram_words + 1
        for i in range(max(0, n_windows)):
            n_digest = _ngram_digest(words[i : i + ngram_words])
            if n_digest not in ngram_digests:
                if len(ngram_digests) >= max_ngrams:
                    if on_limit == "raise":
                        raise LeakageIndexLimitError(
                            f"training n-gram index exceeded max_ngrams={max_ngrams}"
                        )
                    truncated = True
                else:
                    ngram_digests.add(n_digest)

    return TrainingTextIndex(
        ngram_words=ngram_words,
        min_sentence_words=min_sentence_words,
        max_ngrams=max_ngrams,
        max_sentences=max_sentences,
        ngram_digests=frozenset(ngram_digests),
        sentence_digests=frozenset(sentence_digests),
        record_count=record_count,
        token_count=token_count,
        truncated=truncated,
    )


def _iter_jsonl_texts(
    paths: Sequence[Path],
    text_fields: Sequence[str],
) -> Iterator[str]:
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"malformed JSON in {path}:{line_no}: {exc.msg}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise ValueError(
                        f"expected JSON object in {path}:{line_no}, got {type(obj).__name__}"
                    )
                for field in text_fields:
                    val = obj.get(field)
                    if isinstance(val, str):
                        yield val


def build_training_index_from_jsonl(
    paths: Path | str | Iterable[Path | str],
    *,
    text_fields: Sequence[str] = ("text",),
    ngram_words: int = 6,
    min_sentence_words: int = 4,
    max_ngrams: int = 2_000_000,
    max_sentences: int = 500_000,
    on_limit: str = "raise",
) -> TrainingTextIndex:
    """Stream one or more JSONL files into a bounded :class:`TrainingTextIndex`."""
    if isinstance(text_fields, (str, bytes)):
        raise TypeError("text_fields must be a sequence of field names, not a bare string")
    fields_tuple = tuple(text_fields)
    if not fields_tuple or any(not isinstance(f, str) or not f for f in fields_tuple):
        raise ValueError("text_fields must be a non-empty sequence of non-empty str")

    if isinstance(paths, (str, Path)):
        path_list = (Path(paths),)
    else:
        path_list = tuple(Path(p) for p in paths)

    return build_training_index(
        _iter_jsonl_texts(path_list, fields_tuple),
        ngram_words=ngram_words,
        min_sentence_words=min_sentence_words,
        max_ngrams=max_ngrams,
        max_sentences=max_sentences,
        on_limit=on_limit,
    )


def _resolve_config(index: TrainingTextIndex, config: LeakageConfig | None) -> LeakageConfig:
    if config is None:
        return LeakageConfig(
            ngram_words=index.ngram_words,
            min_sentence_words=index.min_sentence_words,
            max_ngrams=index.max_ngrams,
            max_sentences=index.max_sentences,
        )
    if not isinstance(config, LeakageConfig):
        raise TypeError(f"config must be a LeakageConfig, got {type(config).__name__}")
    if config.ngram_words != index.ngram_words:
        raise ValueError(
            f"config.ngram_words ({config.ngram_words}) does not match "
            f"index.ngram_words ({index.ngram_words})"
        )
    if config.min_sentence_words != index.min_sentence_words:
        raise ValueError(
            f"config.min_sentence_words ({config.min_sentence_words}) does not match "
            f"index.min_sentence_words ({index.min_sentence_words})"
        )
    return config


def check_candidate_leakage(
    candidate_text: str,
    index: TrainingTextIndex,
    *,
    config: LeakageConfig | None = None,
) -> CandidateLeakageReport:
    """Check one candidate text against ``index`` for verbatim n-gram and sentence overlap."""
    if not isinstance(candidate_text, str):
        raise TypeError(
            f"candidate_text must be str, got {type(candidate_text).__name__}"
        )
    if not isinstance(index, TrainingTextIndex):
        raise TypeError(
            f"index must be TrainingTextIndex, got {type(index).__name__}"
        )
    cfg = _resolve_config(index, config)

    tokens, sentences = _tokenize_with_sentences(candidate_text)
    words = [w for w, _, _ in tokens]
    token_count = len(words)
    total_ngram_count = max(0, token_count - cfg.ngram_words + 1)

    matches: list[LeakageMatch] = []
    matches_truncated = False

    def _record_match(match: LeakageMatch) -> None:
        nonlocal matches_truncated
        if not cfg.include_matches:
            return
        if len(matches) < cfg.max_matches_per_candidate:
            matches.append(match)
        else:
            matches_truncated = True

    exact_sentence_matches = 0
    longest_contiguous_words = 0

    for tok_start, tok_end in sentences:
        sent_len = tok_end - tok_start
        if sent_len >= cfg.min_sentence_words:
            s_digest = _sentence_digest(words[tok_start:tok_end])
            if index.contains_sentence_digest(s_digest):
                exact_sentence_matches += 1
                if sent_len > longest_contiguous_words:
                    longest_contiguous_words = sent_len
                _record_match(
                    LeakageMatch(
                        kind="sentence",
                        token_start=tok_start,
                        token_end=tok_end,
                        char_start=tokens[tok_start][1],
                        char_end=tokens[tok_end - 1][2],
                        word_count=sent_len,
                        digest=_digest_hex(s_digest),
                    )
                )

    matched_ngram_count = 0
    consecutive_matched_windows = 0

    for i in range(total_ngram_count):
        n_digest = _ngram_digest(words[i : i + cfg.ngram_words])
        if index.contains_ngram_digest(n_digest):
            matched_ngram_count += 1
            consecutive_matched_windows += 1
            span_words = cfg.ngram_words + consecutive_matched_windows - 1
            if span_words > longest_contiguous_words:
                longest_contiguous_words = span_words
            _record_match(
                LeakageMatch(
                    kind="ngram",
                    token_start=i,
                    token_end=i + cfg.ngram_words,
                    char_start=tokens[i][1],
                    char_end=tokens[i + cfg.ngram_words - 1][2],
                    word_count=cfg.ngram_words,
                    digest=_digest_hex(n_digest),
                )
            )
        else:
            consecutive_matched_windows = 0

    leaked = matched_ngram_count > 0 or exact_sentence_matches > 0
    return CandidateLeakageReport(
        candidate_index=None,
        token_count=token_count,
        total_ngram_count=total_ngram_count,
        matched_ngram_count=matched_ngram_count,
        longest_contiguous_words=longest_contiguous_words,
        exact_sentence_matches=exact_sentence_matches,
        leaked=leaked,
        matches=tuple(matches),
        matches_truncated=matches_truncated,
    )


def audit_candidates(
    candidates: Iterable[str],
    index: TrainingTextIndex,
    *,
    config: LeakageConfig | None = None,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    require_gate: bool = True,
) -> LeakageAuditReport:
    """Audit a stream of candidates against ``index``, enforcing I6 gate ``G-10`` by default."""
    if isinstance(candidates, (str, bytes)):
        raise TypeError(
            "candidates must be an iterable of str, not a bare string or bytes"
        )
    if not isinstance(index, TrainingTextIndex):
        raise TypeError(
            f"index must be TrainingTextIndex, got {type(index).__name__}"
        )
    if not isinstance(require_gate, bool):
        raise TypeError(
            f"require_gate must be a bool, got {type(require_gate).__name__}"
        )
    cfg = _resolve_config(index, config)

    g10_path = Path(results_dir) / f"{G10_GATE}.md"
    g10_passed = gate_passed(g10_path)
    if require_gate and not g10_passed:
        raise GateNotPassedError(
            f"gate {G10_GATE} has not passed at {g10_path} (invariant I6); "
            "pass require_gate=False explicitly for pre-gate G-10 evaluation runs"
        )

    reports: list[CandidateLeakageReport] = []
    leaked_count = 0
    max_contiguous_words = 0
    total_matched_ngrams = 0
    total_exact_sentence_matches = 0

    for idx, candidate in enumerate(candidates):
        rep = replace(
            check_candidate_leakage(candidate, index, config=cfg),
            candidate_index=idx,
        )
        reports.append(rep)
        if rep.leaked:
            leaked_count += 1
        if rep.longest_contiguous_words > max_contiguous_words:
            max_contiguous_words = rep.longest_contiguous_words
        total_matched_ngrams += rep.matched_ngram_count
        total_exact_sentence_matches += rep.exact_sentence_matches

    candidate_count = len(reports)
    return LeakageAuditReport(
        candidate_count=candidate_count,
        leaked_count=leaked_count,
        clean_count=candidate_count - leaked_count,
        passed=(leaked_count == 0),
        max_contiguous_words=max_contiguous_words,
        total_matched_ngrams=total_matched_ngrams,
        total_exact_sentence_matches=total_exact_sentence_matches,
        gate_id=G10_GATE,
        gate_checked=require_gate,
        gate_passed=g10_passed,
        config=cfg,
        index_record_count=index.record_count,
        index_unique_ngrams=index.unique_ngram_count,
        index_unique_sentences=index.unique_sentence_count,
        index_truncated=index.truncated,
        reports=tuple(reports),
    )
