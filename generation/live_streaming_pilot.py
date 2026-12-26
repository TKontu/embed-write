"""Live public-OOD streaming & cancellation pilot (GE-05 / GE-04 / GE-06).

Pure-stdlib offline/local-only pilot exercising ``generation.llm_client.LLMClient.stream``
and ``LLMClient.complete`` against the local ``llama-swap`` gateway over public
open-license OOD-01 passages (``/work/embed-write/output/distill-r313/``, read-only;
zero private corpus text, zero ``test_half``, ``$0.00`` USD):

1. ``build-set``:
   - Deterministically selects 20 passages from 20 distinct public OOD-01 documents
     (seed-pinned, public-only path guards).
   - Writes counts-only ``passage_set_manifest.json`` atomically (``0o600``, zero raw text).

2. ``run``:
   - Exercises three live ``LLMClient.stream()`` regimes:
     (A) Full streaming (15 passages) + ``complete()`` parity comparison (5 of the same).
     (B) Pre-set cancellation (5 passages): ``cancel.set()`` before ``stream()``; verifies
         0 HTTP requests sent and 0 chunks yielded.
     (C) Mid-stream cancellation (5 passages): ``cancel.set()`` immediately after the k=5th
         non-empty chunk; measures ``cancel_to_stop_ms``, verifies 0 extra chunks and clean
         response close without socket leaks.
   - Writes atomic counts-only ``summary.json`` (``0o600``, zero raw text, refuses tracked
     repository paths outside ``output/``).

Unwired in the live editor shell by design until gate ``G-02`` passes (invariant I6).

Invariants upheld:
- I4: explicit provenance metadata (``basis``, ``model``, ``sampling``, ``computed_at``).
- I5: reporting-only; never modifies any document or logs edits.
- I6: verifies ``gate_passed("G-02") is False`` and refuses default-OFF execution unless
  explicitly invoked as an offline pilot (``offline_pilot=True``).
- I8 / D-197: zero aggregate quality/coherence score; counts and timing distributions only.
- I9: zero top-level heavy ML imports; loopback/RFC1918 local LAN gateway only; proxies and
  redirects disabled; zero private corpus access; zero paid APIs; secrets never logged.

Scale: streams ``documents.jsonl`` and public JSONL line-by-line; keeps only the selected
20 passages in memory during the pilot run.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from analysis.live_distill import (
    DEFAULT_PUBLIC_JSONL,
    FORBIDDEN_PATH_TOKENS,
    load_public_sentences,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR, gate_passed
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ge05-streaming-pilot-r313")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_TIMEOUT_S = 60.0

DEFAULT_SEED = 42
DEFAULT_TOTAL_PASSAGES = 20
DEFAULT_FULL_STREAM_COUNT = 15
DEFAULT_COMPLETE_COMPARE_COUNT = 5
DEFAULT_CANCEL_COUNT = 5
DEFAULT_CANCEL_AFTER_K = 5

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

BASIS_LABEL = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a G-02 gate verdict)"
)


@dataclass(frozen=True)
class SelectedPassage:
    """One deterministically selected public OOD-01 passage."""

    document_id: str
    node_id: str
    area: str
    text: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_distill_dir(distill_dir: Path | str) -> Path:
    """Validate read-only public OOD distill directory under an output/ directory."""
    resolved = Path(distill_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused distill_dir {distill_dir}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"Refused distill_dir {distill_dir}: must reside under an output/ directory"
        )
    if not resolved.is_dir():
        raise ValueError(f"distill_dir does not exist or is not a directory: {resolved}")
    if not (resolved / "documents.jsonl").is_file():
        raise ValueError(f"distill_dir missing required file: {resolved / 'documents.jsonl'}")
    return resolved


def validate_safe_out_dir(out_dir: Path | str) -> Path:
    """Refuse tracked repository output paths outside output/ or private corpus paths."""
    resolved = Path(out_dir).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused output path {out_dir}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def write_json_atomic(path: Path | str, payload: Mapping[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return SHA-256 hex digest."""
    out_path = Path(path).resolve(strict=False)
    validate_safe_out_dir(out_path.parent)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digest


def validate_gateway_url(url: str) -> str:
    """Validate that a local gateway URL targets localhost, loopback, or RFC1918 LAN."""
    if not isinstance(url, str) or not url or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError("Gateway URL must be a non-empty string without whitespace or control characters")
    raw = url
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Refused gateway URL with unsupported scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Refused gateway URL containing embedded credentials")
    if parsed.query or parsed.fragment or "?" in raw or "#" in raw:
        raise ValueError("Refused gateway URL containing query or fragment")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("Refused gateway URL without hostname")

    is_allowed = host == "localhost"
    if not is_allowed:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            is_allowed = False
        else:
            if getattr(ip, "ipv4_mapped", None) is not None:
                is_allowed = False
            elif ip.is_loopback:
                is_allowed = True
            elif isinstance(ip, ipaddress.IPv4Address):
                is_allowed = any(ip in net for net in _RFC1918_NETWORKS)
    if not is_allowed:
        raise ValueError("Refused non-local/remote gateway URL (invariant I9 local-only)")
    return raw.rstrip("/")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise ValueError(f"Refused HTTP redirect ({code}) from local gateway")


def _read_api_key(api_key: str | None = None) -> str:
    """Read optional LOCAL_LLM_API_KEY (or LLAMASWAP_API_KEY) without logging it."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
            if env_file.is_file():
                for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                    key, sep, value = raw_line.strip().partition("=")
                    if sep and not key.startswith("#") and key.strip() == env_name:
                        cleaned = value.strip().strip("\"'")
                        if cleaned:
                            return cleaned
    return ""


def make_local_transport(
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
) -> Callable[[urllib.request.Request], Any]:
    """Build a proxy-free, redirect-free local HTTP transport for GE-04 LLMClient."""
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a positive finite number")
    resolved_key = _read_api_key(api_key)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )

    def _transport(request: urllib.request.Request) -> Any:
        # Defense-in-depth host validation on every outbound request.
        validate_gateway_url(request.full_url)
        if resolved_key:
            request.add_header("Authorization", f"Bearer {resolved_key}")
        try:
            return opener.open(request, timeout=float(timeout_s))
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Local gateway returned HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise ValueError(f"Local gateway connection error: {exc.reason}") from None

    return _transport


def build_local_llm_client(
    *,
    base_url: str = DEFAULT_GATEWAY_URL,
    model: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> LLMClient:
    """Create a GE-04 LLMClient restricted to localhost/loopback/RFC1918 endpoints."""
    validated_url = validate_gateway_url(base_url)
    effective_transport = (
        transport
        if transport is not None
        else make_local_transport(timeout_s=timeout_s, api_key=api_key)
    )
    return LLMClient(
        validated_url,
        model.strip(),
        allow_remote=True,
        transport=effective_transport,
    )


def is_g02_passed(results_dir: Path | str = DEFAULT_RESULTS_DIR) -> bool:
    """Return True iff gate G-02 has a recorded 'passed' verdict."""
    return gate_passed(Path(results_dir) / "G-02.md")


def check_g02_gate(
    *,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    offline_pilot: bool = False,
) -> dict[str, bool]:
    """Enforce I6: G-02 is default-OFF unless explicitly running an offline pilot."""
    passed = is_g02_passed(results_dir)
    if not passed and not offline_pilot:
        raise RuntimeError(
            "Gate G-02 has not passed; streaming generation stays default-OFF (invariant I6). "
            "Pass offline_pilot=True only for explicit offline pilot runs."
        )
    return {
        "g02_gate_passed": passed,
        "g02_default_off": not passed,
    }


class _CloseTrackingResponse:
    """Thin response wrapper verifying that close()/__exit__() is always called.

    When ``normalize_sse_null_content=True``, normalizes standard OpenAI/llama.cpp
    SSE lines where ``choices[0].delta.content`` is JSON ``null`` (e.g. chunk 0
    ``{"role":"assistant","content":null}``) into ``""`` one line at a time so
    ``GE-05`` ``LLMClient.stream`` can be benchmarked end-to-end without read-ahead
    or modifying ``generation/llm_client.py``.
    """

    def __init__(self, inner: Any, *, normalize_sse_null_content: bool = False) -> None:
        self._inner = inner
        self._normalize = normalize_sse_null_content
        self._buf = bytearray()
        self.closed_called = False
        self.null_content_events_normalized = 0

    def _normalize_line(self, line: bytes) -> bytes:
        if not line.startswith(b"data:"):
            return line
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return line
        try:
            obj = json.loads(payload)
        except (ValueError, UnicodeError):
            return line
        if not isinstance(obj, dict):
            return line
        choices = obj.get("choices")
        if isinstance(choices, list) and not choices:
            # Skip usage-only trailing SSE frames with empty choices[]
            return b"\n"
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            if isinstance(delta, dict) and "content" in delta and delta["content"] is None:
                delta["content"] = ""
                self.null_content_events_normalized += 1
                ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
                return b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + ending
        return line

    def read(self, size: int = -1) -> bytes:
        if not self._normalize:
            return self._inner.read(size)
        if size == 0:
            return b""
        if size < 0:
            rest = bytes(self._buf) + self._inner.read(-1)
            self._buf.clear()
            return rest
        while len(self._buf) < size:
            line = self._inner.readline()
            if not line:
                break
            self._buf.extend(self._normalize_line(line))
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def close(self) -> None:
        self.closed_called = True
        self._inner.close()

    def __enter__(self) -> "_CloseTrackingResponse":
        if hasattr(self._inner, "__enter__"):
            self._inner.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        self.closed_called = True
        if hasattr(self._inner, "__exit__"):
            return self._inner.__exit__(exc_type, exc, tb)
        self._inner.close()
        return False


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (q / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_distribution(values: Sequence[float]) -> dict[str, float | int]:
    """Return count/min/median/p95/max/mean for a numeric sequence."""
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "mean": 0.0,
        }
    mean_val = math.fsum(values) / len(values)
    return {
        "count": len(values),
        "min": round(min(values), 4),
        "median": round(percentile(values, 50.0), 4),
        "p95": round(percentile(values, 95.0), 4),
        "max": round(max(values), 4),
        "mean": round(mean_val, 4),
    }


def select_public_passages(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    count: int = DEFAULT_TOTAL_PASSAGES,
    seed: int = DEFAULT_SEED,
) -> tuple[list[SelectedPassage], dict[str, Any]]:
    """Deterministically select ``count`` passages from distinct public OOD-01 documents."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive int, got {count!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an int, got {seed!r}")

    resolved_distill = validate_distill_dir(distill_dir)
    doc_to_nodes: dict[str, list[str]] = {}
    node_to_doc: dict[str, str] = {}
    inline_texts: dict[str, str] = {}

    with (resolved_distill / "documents.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = str(row["node_id"])
            did = str(row["document_id"])
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in did.lower():
                    raise ValueError(f"Refused document_id containing private marker {tok!r}")
            node_to_doc[nid] = did
            doc_to_nodes.setdefault(did, []).append(nid)
            if isinstance(row.get("text"), str) and row["text"].strip():
                inline_texts[nid] = row["text"].strip()

    node_to_text: dict[str, str] = dict(inline_texts)
    if len(node_to_text) < len(node_to_doc):
        effective_public = public_jsonl if public_jsonl is not None else DEFAULT_PUBLIC_JSONL
        pub_sents, _ = load_public_sentences(effective_public)
        for ps in pub_sents:
            if ps.node_id in node_to_doc:
                node_to_text[ps.node_id] = ps.text

    eligible_docs = sorted(doc_to_nodes.keys())
    if len(eligible_docs) < count:
        raise ValueError(
            f"Requested {count} distinct public documents, but only {len(eligible_docs)} available"
        )

    rng = random.Random(seed)
    chosen_docs = sorted(rng.sample(eligible_docs, count))

    selected: list[SelectedPassage] = []
    area_counts: Counter[str] = Counter()
    for did in chosen_docs:
        nodes = sorted(doc_to_nodes[did])
        # Prefer mid-length sentences (60..400 chars) so prompts are representative and bounded.
        mid_nodes = [
            nid
            for nid in nodes
            if nid in node_to_text and 60 <= len(node_to_text[nid]) <= 400
        ]
        pool = mid_nodes if mid_nodes else [nid for nid in nodes if nid in node_to_text]
        if not pool:
            raise ValueError(f"Document {did!r} has no available sentence texts")
        chosen_nid = rng.choice(pool)
        area = did.split("__", 1)[0] if "__" in did else "public"
        area_counts[area] += 1
        selected.append(
            SelectedPassage(
                document_id=did,
                node_id=chosen_nid,
                area=area,
                text=node_to_text[chosen_nid],
            )
        )

    manifest = {
        "schema": "ge05-passage-set/1",
        "basis": BASIS_LABEL,
        "computed_at": _utc_now_iso(),
        "seed": seed,
        "distill_dir": str(resolved_distill),
        "selected_count": len(selected),
        "distinct_documents": len({p.document_id for p in selected}),
        "area_counts": dict(sorted(area_counts.items())),
        "items": [
            {
                "index": idx,
                "document_id": p.document_id,
                "node_id": p.node_id,
                "area": p.area,
                "char_length": len(p.text),
            }
            for idx, p in enumerate(selected)
        ],
    }
    return selected, manifest


def render_pilot_prompt(passage_text: str) -> str:
    """Build a bounded, non-directive rewrite prompt for streaming throughput exercise."""
    return (
        "Rewrite the following passage in clear, concise academic prose while preserving "
        "all factual statements and numerical values. Return only the rewritten passage.\n\n"
        f"Passage: {passage_text}"
    )


def _sanitize_error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:160]}"


def run_streaming_pilot(
    *,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    seed: int = DEFAULT_SEED,
    max_tokens: int = 128,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
    results_dir: Path | str = DEFAULT_RESULTS_DIR,
    offline_pilot: bool = False,
    cancel_after_k: int = DEFAULT_CANCEL_AFTER_K,
    normalize_sse_null_content: bool = True,
) -> dict[str, Any]:
    """Execute the live GE-05 streaming and cancellation pilot and write summary.json."""
    gate_status = check_g02_gate(results_dir=results_dir, offline_pilot=offline_pilot)
    validated_url = validate_gateway_url(base_url)
    resolved_out = validate_safe_out_dir(out_dir)

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model_id = model.strip()

    passages, selection_manifest = select_public_passages(
        distill_dir=distill_dir,
        public_jsonl=public_jsonl,
        count=DEFAULT_TOTAL_PASSAGES,
        seed=seed,
    )
    sampling = SamplingParams(
        seed=seed,
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
    )

    base_transport = (
        transport
        if transport is not None
        else make_local_transport(timeout_s=timeout_s, api_key=api_key)
    )

    request_counter = {"count": 0}
    tracked_responses: list[_CloseTrackingResponse] = []

    def _instrumented_transport(req: urllib.request.Request) -> _CloseTrackingResponse:
        request_counter["count"] += 1
        is_stream = False
        try:
            body_obj = json.loads((req.data or b"{}").decode("utf-8"))
            is_stream = bool(body_obj.get("stream", False))
        except (ValueError, UnicodeError):
            is_stream = False
        resp = _CloseTrackingResponse(
            base_transport(req),
            normalize_sse_null_content=normalize_sse_null_content and is_stream,
        )
        tracked_responses.append(resp)
        return resp

    client = build_local_llm_client(
        base_url=validated_url,
        model=model_id,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=_instrumented_transport,
    )

    # ------------------------------------------------------------------
    # Regime (A): Full streaming on 15 passages (indices 0..14)
    # ------------------------------------------------------------------
    full_passages = passages[:DEFAULT_FULL_STREAM_COUNT]
    full_records: list[dict[str, Any]] = []
    stream_texts_for_compare: dict[int, str] = {}
    stream_ms_for_compare: dict[int, float] = {}

    ttft_values: list[float] = []
    total_ms_values: list[float] = []
    chars_per_sec_values: list[float] = []
    chunks_per_sec_values: list[float] = []
    chunk_count_values: list[float] = []
    char_count_values: list[float] = []
    full_succeeded = 0
    full_non_empty = 0

    for idx, passage in enumerate(full_passages):
        prompt = render_pilot_prompt(passage.text)
        t_start = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        error_str: str | None = None
        try:
            for chunk in client.stream(prompt, sampling):
                if chunk:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t_start) * 1000.0
                    chunks.append(chunk)
        except Exception as exc:  # noqa: BLE001
            error_str = _sanitize_error(exc)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        assembled = "".join(chunks)
        chunk_count = len(chunks)
        char_count = len(assembled)
        non_empty = char_count > 0
        elapsed_s = total_ms / 1000.0
        chars_per_sec = (char_count / elapsed_s) if elapsed_s > 0 else 0.0
        chunks_per_sec = (chunk_count / elapsed_s) if elapsed_s > 0 else 0.0

        if error_str is None:
            full_succeeded += 1
            if non_empty:
                full_non_empty += 1
            if ttft_ms is not None:
                ttft_values.append(ttft_ms)
            total_ms_values.append(total_ms)
            chars_per_sec_values.append(chars_per_sec)
            chunks_per_sec_values.append(chunks_per_sec)
            chunk_count_values.append(float(chunk_count))
            char_count_values.append(float(char_count))
            if idx < DEFAULT_COMPLETE_COMPARE_COUNT:
                stream_texts_for_compare[idx] = assembled
                stream_ms_for_compare[idx] = total_ms

        full_records.append(
            {
                "item_index": idx,
                "document_id": passage.document_id,
                "node_id": passage.node_id,
                "prompt_chars": len(prompt),
                "ttft_ms": round(ttft_ms, 4) if ttft_ms is not None else None,
                "total_ms": round(total_ms, 4),
                "chunk_count": chunk_count,
                "char_count": char_count,
                "chars_per_sec": round(chars_per_sec, 4),
                "chunks_per_sec": round(chunks_per_sec, 4),
                "non_empty": non_empty,
                "error": error_str,
            }
        )

    # Complete() comparison on first 5 passages
    complete_records: list[dict[str, Any]] = []
    complete_ms_values: list[float] = []
    stream_cmp_ms_values: list[float] = []
    latency_delta_values: list[float] = []
    complete_succeeded = 0
    non_empty_parity_count = 0
    exact_text_match_count = 0

    for idx in range(DEFAULT_COMPLETE_COMPARE_COUNT):
        passage = full_passages[idx]
        prompt = render_pilot_prompt(passage.text)
        t_start = time.perf_counter()
        comp_text = ""
        error_str = None
        try:
            comp_text = client.complete(prompt, sampling)
        except Exception as exc:  # noqa: BLE001
            error_str = _sanitize_error(exc)
        comp_ms = (time.perf_counter() - t_start) * 1000.0
        comp_non_empty = len(comp_text) > 0
        stream_text = stream_texts_for_compare.get(idx)
        stream_non_empty = bool(stream_text) if stream_text is not None else False
        stream_ms = stream_ms_for_compare.get(idx)

        parity = error_str is None and stream_text is not None and (comp_non_empty == stream_non_empty)
        exact_match = error_str is None and stream_text is not None and (comp_text == stream_text)
        delta_ms = (stream_ms - comp_ms) if (error_str is None and stream_ms is not None) else None

        if error_str is None:
            complete_succeeded += 1
            complete_ms_values.append(comp_ms)
            if stream_ms is not None:
                stream_cmp_ms_values.append(stream_ms)
            if delta_ms is not None:
                latency_delta_values.append(delta_ms)
            if parity:
                non_empty_parity_count += 1
            if exact_match:
                exact_text_match_count += 1

        complete_records.append(
            {
                "item_index": idx,
                "document_id": passage.document_id,
                "node_id": passage.node_id,
                "complete_total_ms": round(comp_ms, 4),
                "stream_total_ms": round(stream_ms, 4) if stream_ms is not None else None,
                "latency_delta_ms": round(delta_ms, 4) if delta_ms is not None else None,
                "complete_char_count": len(comp_text),
                "stream_char_count": len(stream_text) if stream_text is not None else None,
                "complete_non_empty": comp_non_empty,
                "non_empty_parity": parity,
                "exact_text_match": exact_match,
                "error": error_str,
            }
        )

    # ------------------------------------------------------------------
    # Regime (B): Pre-set cancellation on 5 passages (indices 15..19)
    # ------------------------------------------------------------------
    cancel_passages = passages[
        DEFAULT_FULL_STREAM_COUNT : DEFAULT_FULL_STREAM_COUNT + DEFAULT_CANCEL_COUNT
    ]
    preset_records: list[dict[str, Any]] = []
    preset_total_requests = 0
    preset_total_chunks = 0

    for offset, passage in enumerate(cancel_passages):
        item_index = DEFAULT_FULL_STREAM_COUNT + offset
        prompt = render_pilot_prompt(passage.text)
        cancel_ev = threading.Event()
        cancel_ev.set()
        before_req = request_counter["count"]
        t_start = time.perf_counter()
        chunks_out = list(client.stream(prompt, sampling, cancel=cancel_ev))
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        reqs_sent = request_counter["count"] - before_req
        n_chunks = len(chunks_out)
        preset_total_requests += reqs_sent
        preset_total_chunks += n_chunks
        preset_records.append(
            {
                "item_index": item_index,
                "document_id": passage.document_id,
                "node_id": passage.node_id,
                "request_count": reqs_sent,
                "chunk_count": n_chunks,
                "elapsed_ms": round(elapsed_ms, 4),
                "verified_zero_requests": reqs_sent == 0 and n_chunks == 0,
            }
        )

    # ------------------------------------------------------------------
    # Regime (C): Mid-stream cancellation on 5 passages (indices 15..19)
    # ------------------------------------------------------------------
    mid_records: list[dict[str, Any]] = []
    cancel_to_stop_values: list[float] = []
    mid_triggered_count = 0
    mid_total_after_cancel = 0
    mid_all_closed = True

    for offset, passage in enumerate(cancel_passages):
        item_index = DEFAULT_FULL_STREAM_COUNT + offset
        prompt = render_pilot_prompt(passage.text)
        cancel_ev = threading.Event()
        resp_start_idx = len(tracked_responses)
        chunks_before = 0
        chunks_after = 0
        cancel_triggered = False
        t_cancel: float | None = None
        cancel_to_stop_ms: float | None = None
        error_str = None

        t_start = time.perf_counter()
        try:
            for chunk in client.stream(prompt, sampling, cancel=cancel_ev):
                if not chunk:
                    continue
                if cancel_triggered:
                    chunks_after += 1
                    continue
                chunks_before += 1
                if chunks_before == cancel_after_k:
                    cancel_triggered = True
                    t_cancel = time.perf_counter()
                    cancel_ev.set()
        except Exception as exc:  # noqa: BLE001
            error_str = _sanitize_error(exc)
        t_end = time.perf_counter()

        if cancel_triggered and t_cancel is not None:
            cancel_to_stop_ms = (t_end - t_cancel) * 1000.0
            cancel_to_stop_values.append(cancel_to_stop_ms)
            mid_triggered_count += 1
        mid_total_after_cancel += chunks_after

        new_resps = tracked_responses[resp_start_idx:]
        response_closed = bool(new_resps) and all(r.closed_called for r in new_resps)
        if not response_closed:
            mid_all_closed = False

        mid_records.append(
            {
                "item_index": item_index,
                "document_id": passage.document_id,
                "node_id": passage.node_id,
                "chunks_before_cancel": chunks_before,
                "chunks_after_cancel": chunks_after,
                "cancel_triggered": cancel_triggered,
                "cancel_to_stop_ms": round(cancel_to_stop_ms, 4) if cancel_to_stop_ms is not None else None,
                "total_ms": round((t_end - t_start) * 1000.0, 4),
                "response_closed": response_closed,
                "error": error_str,
            }
        )

    summary: dict[str, Any] = {
        "schema": "ge05-live-streaming-pilot/1",
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "spend_usd": 0.0,
        "not_a_gate_verdict": True,
        "g02_gate_passed": gate_status["g02_gate_passed"],
        "g02_default_off": gate_status["g02_default_off"],
        "computed_at": _utc_now_iso(),
        "model": model_id,
        "gateway_url": validated_url,
        "seed": seed,
        "sampling": sampling.to_dict(),
        "passage_selection": {
            "selected_count": selection_manifest["selected_count"],
            "distinct_documents": selection_manifest["distinct_documents"],
            "area_counts": selection_manifest["area_counts"],
            "seed": seed,
        },
        "full_stream": {
            "total": len(full_passages),
            "succeeded": full_succeeded,
            "failed": len(full_passages) - full_succeeded,
            "non_empty_count": full_non_empty,
            "ttft_ms": summarize_distribution(ttft_values),
            "total_ms": summarize_distribution(total_ms_values),
            "chars_per_sec": summarize_distribution(chars_per_sec_values),
            "chunks_per_sec": summarize_distribution(chunks_per_sec_values),
            "chunk_count": summarize_distribution(chunk_count_values),
            "char_count": summarize_distribution(char_count_values),
            "items": full_records,
        },
        "complete_comparison": {
            "total": DEFAULT_COMPLETE_COMPARE_COUNT,
            "succeeded": complete_succeeded,
            "non_empty_parity_count": non_empty_parity_count,
            "exact_text_match_count": exact_text_match_count,
            "complete_total_ms": summarize_distribution(complete_ms_values),
            "stream_total_ms": summarize_distribution(stream_cmp_ms_values),
            "latency_delta_ms": summarize_distribution(latency_delta_values),
            "items": complete_records,
        },
        "preset_cancel": {
            "total": len(cancel_passages),
            "total_http_requests": preset_total_requests,
            "total_chunks_yielded": preset_total_chunks,
            "all_zero_requests_verified": preset_total_requests == 0 and preset_total_chunks == 0,
            "items": preset_records,
        },
        "midstream_cancel": {
            "total": len(cancel_passages),
            "cancel_after_k": cancel_after_k,
            "cancel_triggered_count": mid_triggered_count,
            "total_chunks_after_cancel": mid_total_after_cancel,
            "all_zero_extra_chunks_verified": mid_total_after_cancel == 0,
            "all_responses_closed_verified": mid_all_closed,
            "cancel_to_stop_ms": summarize_distribution(cancel_to_stop_values),
            "items": mid_records,
        },
        "sse_null_content_normalization": {
            "enabled": normalize_sse_null_content,
            "events_normalized_total": sum(
                r.null_content_events_normalized for r in tracked_responses
            ),
        },
        "residuals": [
            "LLM-built / public-OOD provisional only (expert_count = 0, $0.00 USD, not a G-02 gate verdict).",
            "Live GE-05 wire-format finding: llama.cpp/llama-swap emits delta.content=null on SSE chunk 0, which GE-05 LLMClient.stream rejects as malformed; pilot transport normalizes null delta.content to empty string while keeping generation/llm_client.py untouched (follow-up GE-05 fix required).",
            "GE-05 LLMClient.stream reads one byte at a time (response.read(1)) to prevent read-ahead past a data line.",
            "Cancellation is checked before each byte read and yield; it cannot interrupt an in-flight blocking socket read.",
            "Unwired in the live editor shell by design until gate G-02 passes (invariant I6).",
        ],
    }

    summary_path = resolved_out / "summary.json"
    summary_sha256 = write_json_atomic(summary_path, summary)
    summary["summary_sha256"] = summary_sha256
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m generation.live_streaming_pilot",
        description="GE-05 live public-OOD streaming and cancellation pilot (local-only, I9).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-set", help="Deterministically select 20 public OOD-01 passages.")
    p_build.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_build.add_argument("--public-jsonl", type=Path, default=None)
    p_build.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_run = sub.add_parser("run", help="Run the live streaming and cancellation pilot.")
    p_run.add_argument("--model", type=str, required=True)
    p_run.add_argument("--base-url", type=str, default=DEFAULT_GATEWAY_URL)
    p_run.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_run.add_argument("--public-jsonl", type=Path, default=None)
    p_run.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_run.add_argument("--max-tokens", type=int, default=128)
    p_run.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    p_run.add_argument("--cancel-after-k", type=int, default=DEFAULT_CANCEL_AFTER_K)

    args = parser.parse_args(argv)

    if args.command == "build-set":
        resolved_out = validate_safe_out_dir(args.out)
        _, manifest = select_public_passages(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            count=DEFAULT_TOTAL_PASSAGES,
            seed=args.seed,
        )
        manifest_path = resolved_out / "passage_set_manifest.json"
        digest = write_json_atomic(manifest_path, manifest)
        print(
            json.dumps(
                {
                    "command": "build-set",
                    "manifest_path": str(manifest_path),
                    "manifest_sha256": digest,
                    "selected_count": manifest["selected_count"],
                    "distinct_documents": manifest["distinct_documents"],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.command == "run":
        summary = run_streaming_pilot(
            model=args.model,
            base_url=args.base_url,
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            seed=args.seed,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            offline_pilot=True,
            cancel_after_k=args.cancel_after_k,
        )
        print(
            json.dumps(
                {
                    "command": "run",
                    "model": summary["model"],
                    "summary_path": str(Path(args.out).resolve() / "summary.json"),
                    "summary_sha256": summary["summary_sha256"],
                    "full_stream_succeeded": summary["full_stream"]["succeeded"],
                    "ttft_median_ms": summary["full_stream"]["ttft_ms"]["median"],
                    "chars_per_sec_median": summary["full_stream"]["chars_per_sec"]["median"],
                    "preset_cancel_verified": summary["preset_cancel"]["all_zero_requests_verified"],
                    "midstream_cancel_verified": (
                        summary["midstream_cancel"]["all_zero_extra_chunks_verified"]
                        and summary["midstream_cancel"]["all_responses_closed_verified"]
                    ),
                },
                sort_keys=True,
            )
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
