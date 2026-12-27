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

import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from generation.context import Passage, Section, build_context
from generation.llm_client import LLMClient
from generation.propose import propose
from generation.run_record import SamplingParams
from service.proposal_filter import filter_candidates
from service.proposal_rerank import rerank_filtered
from service.vectors import Level, LevelVector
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
) -> dict[str, Any]:
    """Run ``build_context`` -> ``propose`` -> ``word_diff`` + ``build_panel`` over local LLM."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not isinstance(allow_lan, bool):
        raise ValueError("allow_lan must be a boolean")

    n_val = _validate_int_range(n_candidates, "n_candidates", MIN_CANDIDATES, MAX_CANDIDATES)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    temp_val = _validate_finite_number(temperature, "temperature", min_val=0.0)
    top_p_val = _validate_finite_number(top_p, "top_p", min_val=0.0)
    if top_p_val <= 0.0 or top_p_val > 1.0:
        raise ValueError("top_p must be in (0, 1]")
    max_tok_val = _validate_int_range(max_tokens, "max_tokens", 1, 8192)
    timeout_val = _validate_finite_number(timeout_s, "timeout_s", min_val=0.1)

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

    passage = Passage(id="p0", text=text, move=move.strip())
    section = Section(
        id=section_id.strip(),
        title=section_title.strip(),
        text=text,
        passages=(passage,),
    )
    budget = max(16000, len(text) * 4 + 2048)
    context = build_context(section, passage.id, k=0, max_chars=budget)

    embedder = HashedVectorEmbedder(dim=DEFAULT_EMBED_DIM, level=Level.BLOCK)
    sampling = SamplingParams(
        seed=seed,
        temperature=temp_val,
        top_p=top_p_val,
        max_tokens=max_tok_val,
    )

    proposal = propose(
        context,
        (),
        client=client,
        base_sampling=sampling,
        n=n_val,
        embed=embedder,
        cutoff=DEFAULT_DEDUP_CUTOFF,
        current_document_id=document_id.strip(),
        section_type=section_type.strip(),
        exemplar_limit=0,
    )
    if not proposal.candidates or not proposal.panels:
        raise ValueError("no proposal candidates were retained")

    filtered = filter_candidates(
        proposal.candidates,
        proposal.panels,
        threshold=DEFAULT_MEANING_THRESHOLD,
    )
    reranked = rerank_filtered(filtered)
    ordered = reranked.all_candidates(include_hidden=True)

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


def main() -> int:
    """CLI entrypoint: read one JSON request on stdin, write one JSON result on stdout."""
    try:
        raw_bytes = sys.stdin.buffer.read(MAX_STDIN_BYTES + 1)
        if len(raw_bytes) > MAX_STDIN_BYTES:
            raise ValueError("stdin payload exceeds size limit")
        payload = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("stdin payload must be a JSON object")

        result = generate_proposal(
            text=payload.get("text"),
            base_url=payload.get("base_url"),
            model=payload.get("model"),
            allow_lan=payload.get("allow_lan", False),
            n_candidates=payload.get("n_candidates", DEFAULT_CANDIDATES),
            seed=payload.get("seed", DEFAULT_SEED),
            temperature=payload.get("temperature", DEFAULT_TEMPERATURE),
            top_p=payload.get("top_p", DEFAULT_TOP_P),
            max_tokens=payload.get("max_tokens", DEFAULT_MAX_TOKENS),
            timeout_s=payload.get("timeout_s", DEFAULT_TIMEOUT_S),
            document_id=payload.get("document_id", "demo-doc"),
            section_id=payload.get("section_id", "section-1"),
            section_title=payload.get("section_title", "Section"),
            section_type=payload.get("section_type", "body"),
            move=payload.get("move", "context"),
        )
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
