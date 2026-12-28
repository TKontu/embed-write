"""Stdlib local-LLM proposal bridge (GE-03/GE-04/GE-06/UX-01/VF-07/I6/I8/I9).

Production caller: ``editor/demo/server.js`` (opt-in behind ``--enable-proposals``
and ``--proposal-llm-url`` / ``--proposal-llm-model``).

Bridges a single JSON request on stdin to ``generation.context.build_context`` ->
``generation.propose.propose`` using ``generation.llm_client.LLMClient`` and a
deterministic stdlib ``HashedVectorEmbedder`` (``dim=128``, ``cutoff=0.95``,
``Level.BLOCK``), then attaches ``service.word_diff.word_diff`` ops and the
default-OFF ``service.verify_panel.build_panel`` 6-axis panel.

Invariants upheld:
- I5: returns proposal data only; never mutates documents or writes edit logs.
- I6: verification panel keeps the 4 gated axes ``not_available`` by default.
- I8: returns separate verification axes only; zero combined metrics.
- I9: stdlib-only (zero heavy ML imports); loopback-only URL policy by default,
  RFC1918 LAN only when ``allow_lan=True``, public hosts always refused, proxies
  disabled, redirects refused, optional ``LOCAL_LLM_API_KEY`` read from env and
  never logged or echoed.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
import errno
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from generation.context import Passage, Section, build_context
from generation.exemplars import Exemplar
from generation.llm_client import LLMClient
from generation.propose import (
    PROMPT_FORMAT_LEGACY_JSON,
    VALID_PROMPT_FORMATS,
    propose,
)
from generation.run_record import SamplingParams
from service.proposal_filter import filter_candidates
from service.proposal_rerank import rerank_filtered
from service.support_check import support_diff
from service.vectors import Level, LevelVector
from service.verify_panel import AxisEntry
from service.word_diff import word_diff

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_THINK_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>",
    re.DOTALL | re.IGNORECASE,
)

DEFAULT_CANDIDATES = 2
MIN_CANDIDATES = 1
MAX_CANDIDATES = 4
DEFAULT_SEED = 7
DEFAULT_TEMPERATURE = 0.4
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 512
DEFAULT_TIMEOUT_S = 45.0
DEFAULT_DEDUP_CUTOFF = 0.95
DEFAULT_EMBED_DIM = 128
DEFAULT_MEANING_THRESHOLD = 0.8
DEFAULT_ORDERING_NOTE = "Default order by move and register fit, not a verdict."
MAX_STDIN_BYTES = 2 * 1024 * 1024
MAX_SIGNALS_CONTEXT_BYTES = 64 * 1024
DEFAULT_EXEMPLARS_MAX_BYTES = 16 * 1024 * 1024
MAX_EXEMPLAR_LIMIT = 10
MAX_NEIGHBOURS_PER_SIDE = 5
_EXEMPLAR_REQUIRED_FIELDS = ("id", "document_id", "section_type", "move", "text")


class DisallowedGatewayUrlError(ValueError):
    """Raised when a gateway URL violates the I9 local-only URL policy."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise ValueError(f"LLM endpoint redirects are disabled (HTTP {code})")


def validate_gateway_url(base_url: str, *, allow_lan: bool = False) -> str:
    """Validate local-only gateway URL: loopback by default, optional RFC1918 LAN opt-in.

    Public/remote hosts, credentials, query/fragment components, and IPv4-mapped
    IPv6 addresses are always refused (invariant I9).
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise DisallowedGatewayUrlError("gateway URL must be a non-empty string")
    if any(c.isspace() or ord(c) < 32 for c in base_url):
        raise DisallowedGatewayUrlError("gateway URL must not contain whitespace or control characters")
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise DisallowedGatewayUrlError("invalid gateway URL") from exc
    if (
        parts.scheme not in ("http", "https")
        or not host
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "?" in base_url
        or "#" in base_url
    ):
        raise DisallowedGatewayUrlError(
            "gateway URL must be HTTP(S) without credentials, query, or fragment"
        )

    normalized_host = "127.0.0.1" if host.lower() == "localhost" else host.lower()
    try:
        addr = ipaddress.ip_address(normalized_host)
    except ValueError:
        raise DisallowedGatewayUrlError(
            "refused non-loopback/remote gateway URL (invariant I9 local-only)"
        ) from None

    if getattr(addr, "ipv4_mapped", None) is not None:
        raise DisallowedGatewayUrlError("refused IPv4-mapped IPv6 gateway URL (invariant I9)")

    is_loopback = addr.is_loopback
    is_rfc1918 = isinstance(addr, ipaddress.IPv4Address) and any(
        addr in net for net in _RFC1918_NETWORKS
    )
    if not is_loopback and not (allow_lan is True and is_rfc1918):
        raise DisallowedGatewayUrlError(
            "refused non-loopback gateway URL without explicit local-LAN opt-in (invariant I9)"
        )

    authority = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    if port is not None:
        authority += f":{port}"
    return urlunsplit((parts.scheme, authority, parts.path.rstrip("/"), "", ""))


def _is_loopback_url(normalized_url: str) -> bool:
    host = (urlsplit(normalized_url).hostname or "").lower()
    addr = ipaddress.ip_address(host)
    return addr.is_loopback and getattr(addr, "ipv4_mapped", None) is None


class HashedVectorEmbedder:
    """Deterministic stdlib-only offline embedder returning ``LevelVector`` instances."""

    def __init__(self, *, dim: int = DEFAULT_EMBED_DIM, level: Level = Level.BLOCK):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 8:
            raise ValueError("dim must be an integer >= 8")
        if not isinstance(level, Level):
            raise TypeError("level must be a Level")
        self._dim = dim
        self._level = level

    def _embed_one(self, text: str) -> LevelVector:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        counts = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[str] = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        compact = " ".join(tokens)
        for i in range(max(0, len(compact) - 2)):
            features.append(f"c:{compact[i:i + 3]}")
        if not features:
            counts[0] = 1.0
        else:
            for feat in features:
                digest = hashlib.sha256(feat.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self._dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                counts[bucket] += sign
        norm = math.sqrt(math.fsum(v * v for v in counts))
        if norm == 0.0:
            counts[0] = 1.0
            norm = 1.0
        return LevelVector(self._level, tuple(v / norm for v in counts))

    def __call__(self, texts: list[str]) -> list[LevelVector]:
        return [self._embed_one(text) for text in texts]


class _ThoughtStreamFilter:
    """Stateful streaming filter suppressing ``<thought>...</thought>`` and ``<think>...</think>``."""

    _OPEN_TAGS: tuple[tuple[str, str], ...] = (
        ("<thought>", "thought"),
        ("<think>", "think"),
    )

    def __init__(self) -> None:
        self._in_tag: str | None = None
        self._buf: str = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            if self._in_tag is not None:
                close_tag = f"</{self._in_tag}>"
                lower = self._buf.lower()
                end_pos = lower.find(close_tag)
                if end_pos != -1:
                    self._buf = self._buf[end_pos + len(close_tag):]
                    self._in_tag = None
                    continue
                keep = len(close_tag) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break

            lt_pos = self._buf.find("<")
            if lt_pos == -1:
                out.append(self._buf)
                self._buf = ""
                break
            if lt_pos > 0:
                out.append(self._buf[:lt_pos])
                self._buf = self._buf[lt_pos:]

            lower = self._buf.lower()
            matched_tag: str | None = None
            for open_tag, tag_name in self._OPEN_TAGS:
                if lower.startswith(open_tag):
                    self._buf = self._buf[len(open_tag):]
                    self._in_tag = tag_name
                    matched_tag = tag_name
                    break
            if matched_tag is not None:
                continue

            if any(open_tag.startswith(lower) for open_tag, _ in self._OPEN_TAGS):
                break

            out.append(self._buf[0])
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        if self._in_tag is not None:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


class _LocalProposalLLMClient(LLMClient):
    """Thin ``LLMClient`` subclass adding timeout, optional bearer header, and empty-output guard."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        allow_lan: bool = False,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        api_key: str | None = None,
    ):
        normalized = validate_gateway_url(base_url, allow_lan=allow_lan)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive number")
        resolved_key = (
            api_key.strip()
            if isinstance(api_key, str)
            else os.environ.get("LOCAL_LLM_API_KEY", "").strip()
        )
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        timeout_val = float(timeout_s)

        def _transport(request: Request) -> Any:
            if resolved_key:
                request.add_header("Authorization", f"Bearer {resolved_key}")
            return opener.open(request, timeout=timeout_val)

        allow_remote = bool(allow_lan and not _is_loopback_url(normalized))
        super().__init__(
            normalized,
            model.strip() if isinstance(model, str) else model,
            allow_remote=allow_remote,
            transport=_transport,
        )

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        raw_text = super().complete(prompt, sampling)
        cleaned = _THINK_RE.sub("", raw_text).strip()
        if not cleaned:
            raise ValueError("empty LLM proposal candidate")
        return cleaned

    def stream_complete(
        self,
        prompt: str,
        sampling: SamplingParams,
        *,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Stream SSE content tokens, suppressing reasoning blocks, and return assembled candidate."""
        if on_token is not None and not callable(on_token):
            raise TypeError(f"on_token must be callable or None, got {type(on_token).__name__}")
        stream_filter = _ThoughtStreamFilter()
        visible_parts: list[str] = []
        for chunk in self.stream(prompt, sampling):
            visible = stream_filter.feed(chunk)
            if visible:
                visible_parts.append(visible)
                if on_token is not None:
                    on_token(visible)
        tail = stream_filter.flush()
        if tail:
            visible_parts.append(tail)
            if on_token is not None:
                on_token(tail)
        cleaned = _THINK_RE.sub("", "".join(visible_parts)).strip()
        if not cleaned:
            raise ValueError("empty LLM proposal candidate")
        return cleaned


def _validate_int_range(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < lo or value > hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    return value


def _validate_finite_number(value: Any, name: str, *, min_val: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    num = float(value)
    if min_val is not None and num < min_val:
        raise ValueError(f"{name} must be >= {min_val}")
    return num


def _validate_neighbours(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of non-empty strings")
    if len(value) > MAX_NEIGHBOURS_PER_SIDE:
        raise ValueError(f"{name} must have at most {MAX_NEIGHBOURS_PER_SIDE} entries")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name}[{idx}] must be a non-empty string")
        out.append(item)
    return tuple(out)


def iter_exemplars_jsonl(
    path: str | Path,
    *,
    max_bytes: int = DEFAULT_EXEMPLARS_MAX_BYTES,
) -> Iterator[Exemplar]:
    """Stream ``Exemplar`` records from a local regular JSONL file fail-closed.

    Refuses symlinks (``lstat`` + ``O_NOFOLLOW``), non-regular files, missing
    files, files exceeding ``max_bytes``, and malformed lines with ``ValueError``.
    Streams line-by-line without loading the entire file into memory.
    """
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")
    if isinstance(path, str):
        if not path.strip():
            raise ValueError("exemplars_path must be a non-empty path")
        target = Path(path)
    elif isinstance(path, Path):
        target = path
    else:
        raise ValueError("exemplars_path must be a string or Path")

    try:
        lst = os.lstat(target)
    except FileNotFoundError as exc:
        raise ValueError("exemplars file not found") from exc
    except OSError as exc:
        raise ValueError(f"cannot stat exemplars file: {exc.strerror or type(exc).__name__}") from exc

    if stat.S_ISLNK(lst.st_mode):
        raise ValueError("exemplars_path must not be a symlink")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError("exemplars_path must be a regular file")
    if lst.st_size > max_bytes:
        raise ValueError(f"exemplars file exceeds max_bytes ({max_bytes})")

    def _stream() -> Iterator[Exemplar]:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(target, flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError("exemplars_path must not be a symlink") from exc
            if exc.errno == errno.ENOENT:
                raise ValueError("exemplars file not found") from exc
            if exc.errno == errno.EISDIR:
                raise ValueError("exemplars_path must be a regular file") from exc
            raise ValueError(
                f"cannot open exemplars file: {exc.strerror or type(exc).__name__}"
            ) from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError("exemplars_path must be a regular file")
            if st.st_size > max_bytes:
                raise ValueError(f"exemplars file exceeds max_bytes ({max_bytes})")
        except Exception:
            os.close(fd)
            raise

        total_bytes = 0
        with os.fdopen(fd, "rb") as fh:
            for lineno, raw_line in enumerate(fh, start=1):
                total_bytes += len(raw_line)
                if total_bytes > max_bytes:
                    raise ValueError(f"exemplars file exceeds max_bytes ({max_bytes})")
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"exemplars line {lineno}: invalid UTF-8") from exc
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"exemplars line {lineno}: malformed JSON") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"exemplars line {lineno}: expected JSON object")
                for field in _EXEMPLAR_REQUIRED_FIELDS:
                    val = record.get(field)
                    if not isinstance(val, str) or not val.strip():
                        raise ValueError(
                            f"exemplars line {lineno}: field {field!r} must be a non-empty string"
                        )
                yield Exemplar(
                    id=record["id"],
                    document_id=record["document_id"],
                    section_type=record["section_type"],
                    move=record["move"],
                    text=record["text"],
                )

    return _stream()


def _validate_signals_context(
    signals_context: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if signals_context is None:
        return None
    if not isinstance(signals_context, Mapping):
        raise ValueError(
            f"signals_context must be a Mapping or None, got {type(signals_context).__name__}"
        )
    try:
        encoded = json.dumps(
            dict(signals_context),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("signals_context must be JSON-serializable without NaN/Inf") from exc
    if len(encoded) > MAX_SIGNALS_CONTEXT_BYTES:
        raise ValueError(
            f"signals_context exceeds size limit ({MAX_SIGNALS_CONTEXT_BYTES} bytes)"
        )
    return signals_context


def generate_proposal(
    *,
    text: str,
    base_url: str,
    model: str,
    allow_lan: bool = False,
    n_candidates: int = DEFAULT_CANDIDATES,
    seed: int = DEFAULT_SEED,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    document_id: str = "demo-doc",
    section_id: str = "section-1",
    section_title: str = "Section",
    section_type: str = "body",
    move: str = "context",
    exemplars_path: str | Path | None = None,
    exemplar_limit: int = 0,
    neighbours_before: Sequence[str] = (),
    neighbours_after: Sequence[str] = (),
    signals_context: Mapping[str, Any] | None = None,
    dedup_cutoff: float = DEFAULT_DEDUP_CUTOFF,
    embedder: Callable[[list[str]], list[LevelVector]] | None = None,
    axis_builders: Mapping[str, Callable[[str, str], AxisEntry]] | None = None,
    on_token: Callable[[int, str], None] | None = None,
    results_dir: Path | None = None,
    prefer_support_preserved: bool = False,
    prompt_format: str = PROMPT_FORMAT_LEGACY_JSON,
) -> dict[str, Any]:
    """Run ``build_context`` -> ``propose`` -> ``word_diff`` + ``build_panel`` over local LLM."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(allow_lan, bool):
        raise ValueError("allow_lan must be a boolean")
    if not isinstance(prefer_support_preserved, bool):
        raise ValueError("prefer_support_preserved must be a boolean")
    if not isinstance(prompt_format, str) or prompt_format not in VALID_PROMPT_FORMATS:
        raise ValueError(
            f"prompt_format must be one of {sorted(VALID_PROMPT_FORMATS)}, got {prompt_format!r}"
        )

    n_val = _validate_int_range(n_candidates, "n_candidates", MIN_CANDIDATES, MAX_CANDIDATES)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    temp_val = _validate_finite_number(temperature, "temperature", min_val=0.0)
    top_p_val = _validate_finite_number(top_p, "top_p", min_val=0.0)
    if top_p_val <= 0.0 or top_p_val > 1.0:
        raise ValueError("top_p must be in (0, 1]")
    max_tok_val = _validate_int_range(max_tokens, "max_tokens", 1, 8192)
    timeout_val = _validate_finite_number(timeout_s, "timeout_s", min_val=0.1)
    dedup_cutoff_val = _validate_finite_number(dedup_cutoff, "dedup_cutoff", min_val=0.0)
    if dedup_cutoff_val <= 0.0 or dedup_cutoff_val > 1.0:
        raise ValueError("dedup_cutoff must be in (0, 1]")
    if embedder is not None and not callable(embedder):
        raise TypeError(f"embedder must be callable or None, got {type(embedder).__name__}")
    validated_signals = _validate_signals_context(signals_context)
    exemplar_limit_val = _validate_int_range(
        exemplar_limit, "exemplar_limit", 0, MAX_EXEMPLAR_LIMIT
    )
    if exemplars_path is not None:
        if isinstance(exemplars_path, str):
            if not exemplars_path.strip():
                raise ValueError("exemplars_path must be a non-empty string or Path")
        elif not isinstance(exemplars_path, Path):
            raise ValueError("exemplars_path must be a string, Path, or None")

    before_tuple = _validate_neighbours(neighbours_before, "neighbours_before")
    after_tuple = _validate_neighbours(neighbours_after, "neighbours_after")

    for label, val in (
        ("document_id", document_id),
        ("section_id", section_id),
        ("section_title", section_title),
        ("section_type", section_type),
        ("move", move),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{label} must be a non-empty string")

    client = _LocalProposalLLMClient(
        base_url,
        model.strip(),
        allow_lan=allow_lan,
        timeout_s=timeout_val,
    )

    move_clean = move.strip()
    passage = Passage(id="p0", text=text, move=move_clean)
    if before_tuple or after_tuple:
        before_passages = tuple(
            Passage(id=f"b{idx}", text=nb, move=move_clean)
            for idx, nb in enumerate(before_tuple)
        )
        after_passages = tuple(
            Passage(id=f"a{idx}", text=na, move=move_clean)
            for idx, na in enumerate(after_tuple)
        )
        passages = before_passages + (passage,) + after_passages
        section_text = "\n\n".join(p.text for p in passages)
        k_window = max(len(before_tuple), len(after_tuple))
    else:
        passages = (passage,)
        section_text = text
        k_window = 0

    section = Section(
        id=section_id.strip(),
        title=section_title.strip(),
        text=section_text,
        passages=passages,
    )
    budget = max(16000, len(section_text) * 4 + 2048)
    context = build_context(section, passage.id, k=k_window, max_chars=budget)

    exemplar_stream: Iterable[Exemplar] = (
        iter_exemplars_jsonl(exemplars_path)
        if exemplars_path is not None and exemplar_limit_val > 0
        else ()
    )

    resolved_embedder = (
        embedder
        if embedder is not None
        else HashedVectorEmbedder(dim=DEFAULT_EMBED_DIM, level=Level.BLOCK)
    )
    sampling = SamplingParams(
        seed=seed,
        temperature=temp_val,
        top_p=top_p_val,
        max_tokens=max_tok_val,
    )

    proposal = propose(
        context,
        exemplar_stream,
        client=client,
        base_sampling=sampling,
        n=n_val,
        embed=resolved_embedder,
        cutoff=dedup_cutoff_val,
        current_document_id=document_id.strip(),
        section_type=section_type.strip(),
        exemplar_limit=exemplar_limit_val,
        axis_builders=axis_builders,
        signals_context=validated_signals,
        on_token=on_token,
        prompt_format=prompt_format,
    )
    if not proposal.candidates or not proposal.panels:
        raise ValueError("no proposal candidates were retained")

    if results_dir is not None:
        filtered = filter_candidates(
            proposal.candidates,
            proposal.panels,
            threshold=DEFAULT_MEANING_THRESHOLD,
            results_dir=Path(results_dir),
        )
    else:
        filtered = filter_candidates(
            proposal.candidates,
            proposal.panels,
            threshold=DEFAULT_MEANING_THRESHOLD,
        )
    reranked = rerank_filtered(filtered)
    ordered = list(reranked.all_candidates(include_hidden=True))
    if not ordered:
        raise ValueError("no proposal candidates were retained")
    if prefer_support_preserved:
        # Stably order support-preserved candidates first within visible and hidden groups
        # (preserving relative order within each group; zero I8 aggregate scores).
        ordered.sort(
            key=lambda item: (item.hidden, not support_diff(text, item.text).preserved)
        )

    candidates_payload = [
        {
            "text": item.text,
            "ops": [
                {
                    "kind": op.kind,
                    "original_text": op.original_text,
                    "candidate_text": op.candidate_text,
                }
                for op in word_diff(text, item.text)
            ],
            "panel": item.panel.to_dict(),
            "hidden": item.hidden,
            "filterReason": item.reason,
            "index": idx,
        }
        for idx, item in enumerate(ordered)
    ]
    top = candidates_payload[0]

    return {
        "original": text,
        "candidate": top["text"],
        "ops": top["ops"],
        "panel": top["panel"],
        "candidates": candidates_payload,
        "hidden_count": reranked.hidden_count,
        "ordering_note": DEFAULT_ORDERING_NOTE,
        "generation_run_id": proposal.record.run_id,
        "exemplar_ids": list(proposal.record.exemplar_ids),
        "candidates_count": len(candidates_payload),
        "dropped_count": proposal.dropped_count,
        "model": proposal.record.model,
    }


def _sanitize_error(exc: BaseException) -> str:
    """Return a bounded, sanitized error string that never echoes prompt text or API keys."""
    if isinstance(exc, DisallowedGatewayUrlError):
        return f"disallowed_url: {exc}"
    if isinstance(exc, HTTPError):
        return f"llm_http_error: HTTP {exc.code}"
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "llm_timeout: local LLM request timed out"
    if isinstance(exc, URLError):
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            return "llm_timeout: local LLM request timed out"
        return "llm_unreachable: local LLM endpoint could not be reached"
    if isinstance(exc, (ValueError, TypeError)):
        msg = str(exc).splitlines()[0][:200]
        return f"invalid_proposal_request: {msg}"
    return f"proposal_bridge_error: {type(exc).__name__}"


def _parse_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("stdin payload must be a JSON object")
    return {
        "text": payload.get("text"),
        "base_url": payload.get("base_url"),
        "model": payload.get("model"),
        "allow_lan": payload.get("allow_lan", False),
        "n_candidates": payload.get("n_candidates", DEFAULT_CANDIDATES),
        "seed": payload.get("seed", DEFAULT_SEED),
        "temperature": payload.get("temperature", DEFAULT_TEMPERATURE),
        "top_p": payload.get("top_p", DEFAULT_TOP_P),
        "max_tokens": payload.get("max_tokens", DEFAULT_MAX_TOKENS),
        "timeout_s": payload.get("timeout_s", DEFAULT_TIMEOUT_S),
        "document_id": payload.get("document_id", "demo-doc"),
        "section_id": payload.get("section_id", "section-1"),
        "section_title": payload.get("section_title", "Section"),
        "section_type": payload.get("section_type", "body"),
        "move": payload.get("move", "context"),
        "exemplars_path": payload.get("exemplars_path"),
        "exemplar_limit": payload.get("exemplar_limit", 0),
        "neighbours_before": payload.get("neighbours_before", ()),
        "neighbours_after": payload.get("neighbours_after", ()),
        "signals_context": payload.get("signals_context"),
        "dedup_cutoff": payload.get("dedup_cutoff", DEFAULT_DEDUP_CUTOFF),
        "prefer_support_preserved": payload.get("prefer_support_preserved", False),
        "prompt_format": payload.get("prompt_format", PROMPT_FORMAT_LEGACY_JSON),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: read one JSON request on stdin, write JSON (or NDJSON) on stdout."""
    parser = argparse.ArgumentParser(
        prog="proposal_bridge",
        description="Local-LLM proposal bridge (stdin JSON -> stdout JSON or NDJSON).",
    )
    parser.add_argument(
        "--stream-ndjson",
        action="store_true",
        default=False,
        help="Emit NDJSON token events followed by a final result event on stdout.",
    )
    try:
        args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
        raw_bytes = sys.stdin.buffer.read(MAX_STDIN_BYTES + 1)
        if len(raw_bytes) > MAX_STDIN_BYTES:
            raise ValueError("stdin payload exceeds size limit")
        payload = json.loads(raw_bytes.decode("utf-8"))
        kwargs = _parse_request(payload)
        if args.stream_ndjson:
            def _emit_token(idx: int, delta: str) -> None:
                json.dump(
                    {"type": "token", "candidate_index": idx, "delta": delta},
                    sys.stdout,
                    ensure_ascii=False,
                )
                sys.stdout.write("\n")
                sys.stdout.flush()

            result = generate_proposal(**kwargs, on_token=_emit_token)
            json.dump({"type": "result", "result": result}, sys.stdout, ensure_ascii=False)
            sys.stdout.write("\n")
            sys.stdout.flush()
        else:
            result = generate_proposal(**kwargs)
            json.dump(result, sys.stdout, ensure_ascii=False)
            sys.stdout.write("\n")
            sys.stdout.flush()
        return 0
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(_sanitize_error(exc) + "\n")
        sys.stderr.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
