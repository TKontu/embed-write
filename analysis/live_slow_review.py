"""LY-02..LY-08 + DS-01 live local-LLM slow-path adapter and two-layer exercise.

Stdlib-only, offline/local-only adapter connecting ``SlowPath`` (LY-02),
``TriageSession`` (LY-03), ``LayerReconciler`` (LY-04/LY-11), ``StalenessGuard``
(LY-05), ``SlowLayerCache`` (LY-06), ``DisagreementMonitor`` (LY-08), and
``CandidateLabelStore`` (DS-01) to the local ``llama-swap`` gateway.

Unwired in ``service/live_analysis_server.py`` and the Tauri desktop app shell
by design until ``G-01`` passes (invariant I6) and ``AP-01`` lands.

Invariants upheld:
- I2: sentence-level ``move`` signals only.
- I4: every emitted ``Signal`` carries finite ``confidence`` in ``[0, 1]``,
  ``method_ref="slow_llm:<model_version>"``, ``layer="confirmed"``, and
  ISO-8601 UTC ``computed_at``.
- I6: ``default_flags()`` keeps ``move`` gated OFF by default.
- I8 / D-197: strictly objective, non-directive prompts and counts-only output
  with zero aggregate quality/coherence/score fields and zero raw text.
- I9: zero top-level ``torch``, ``transformers``, ``numpy``, ``onnxruntime``,
  ``lmdb``, or third-party imports; loopback/RFC1918 LAN gateway only, proxies
  disabled, redirects refused, response size bounded to 4 MiB.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from analysis.disagreement_monitor import DisagreementMonitor, observe_before_reconcile
from analysis.fast_path import DirtyNode, EditedSection, FastPath
from analysis.label_store import CandidateLabelStore
from analysis.reconcile_layers import LayerReconciler
from analysis.signal_gates import SignalFlag, default_flags
from analysis.signals import BANNED_WORDS, Signal, lint_non_directive_label
from analysis.slow_path import SlowPath
from analysis.triage import TriageSession

D161_ROLES: tuple[str, ...] = (
    "provide_background_or_context",
    "define_or_classify",
    "describe_method_or_procedure",
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "compare_or_contrast",
    "state_limitation_or_caveat",
    "propose_or_recommend",
    "other",
)
_D161_ROLE_SET: frozenset[str] = frozenset(D161_ROLES)

DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_TRIAGE_CUTOFF = 0.7302

_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "corpus",
    "private",
    "test_half",
    "mv33",
    "mv-33",
    "annotations",
    "edit_log",
    ".env",
)
_FORBIDDEN_USE_VALUES: frozenset[str] = frozenset(
    {"test_half", "private", "locked", "corpus"}
)
_FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset(
    {"private", "corpus", "expert", "human"}
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_STATIC_PROMPT_TEMPLATE = (
    "Task: Assign each listed sentence one descriptive rhetorical role from the fixed taxonomy.\n"
    "Allowed roles: {roles_block}.\n"
    'Return only a JSON array of objects with keys "node_id", "role", and "confidence" '
    "(a finite number between 0.0 and 1.0).\n"
    "Emit one entry per listed node_id, with no commentary outside the JSON array.\n"
    "Section ID: {section_id}\n"
    "Section context: {text}\n"
    "Sentences:\n"
    "{sentences_block}"
)

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)

# Newly invented 2-section / 8-sentence synthetic technical draft for live
# local-LLM two-layer exercise (zero private corpus text, zero test_half).
SYNTHETIC_SLOW_REVIEW_SECTIONS: tuple[dict[str, Any], ...] = (
    {
        "section_id": "sec-method",
        "sentences": (
            {
                "node_id": "sec-method::s1",
                "text": "Thermal drift in capacitive pressure transducers introduces systematic bias over multi-hour runs.",
            },
            {
                "node_id": "sec-method::s2",
                "text": "We define baseline offset as the zero-load output measured after thirty minutes of thermal equilibration.",
            },
            {
                "node_id": "sec-method::s3",
                "text": "Each transducer assembly was cycled between twenty and eighty degrees Celsius at five-degree intervals.",
            },
            {
                "node_id": "sec-method::s4",
                "text": "Calibration logs were sampled at two hertz using an isolated twenty-four-bit analog converter.",
            },
        ),
    },
    {
        "section_id": "sec-results",
        "sentences": (
            {
                "node_id": "sec-results::s1",
                "text": "Zero-load drift remained below 0.14 millivolts across all four repeated heating cycles.",
            },
            {
                "node_id": "sec-results::s2",
                "text": "This stability arises because the ceramic substrate matches the thermal expansion of the sensing diaphragm.",
            },
            {
                "node_id": "sec-results::s3",
                "text": "Unlike earlier polymer-bonded assemblies, the brazed housing showed no hysteresis above sixty degrees.",
            },
            {
                "node_id": "sec-results::s4",
                "text": "These measurements cover dry nitrogen atmospheres only and do not test condensing humidity.",
            },
        ),
    },
)


def _repo_roots() -> tuple[Path, ...]:
    roots: list[Path] = [Path(__file__).resolve().parent.parent]
    primary = Path("/work/embed-write").resolve()
    if primary not in roots:
        roots.append(primary)
    return tuple(roots)


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside ``output/`` (temp dirs allowed)."""
    resolved = Path(path).resolve(strict=False)
    roots = (repo_root.resolve(strict=False),) if repo_root is not None else _repo_roots()
    for root in roots:
        if _is_relative_to(resolved, root):
            allowed_output = (root / "output").resolve(strict=False)
            if not _is_relative_to(resolved, allowed_output):
                raise ValueError(
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def validate_gateway_url(url: str) -> str:
    """Validate that a local LLM gateway URL targets localhost, loopback, or RFC1918 LAN."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Gateway URL must be a non-empty string")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Refused gateway URL with unsupported scheme {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("Refused gateway URL containing embedded credentials")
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
            if ip.is_loopback:
                is_allowed = True
            elif isinstance(ip, ipaddress.IPv4Address):
                is_allowed = any(ip in net for net in _RFC1918_NETWORKS)
    if not is_allowed:
        raise ValueError("Refused non-local/remote gateway URL (invariant I9 local-only)")
    return url.strip().rstrip("/")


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
    """Read optional LLAMASWAP_API_KEY from arg, env, or local .env (never logged)."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    env_key = os.environ.get("LLAMASWAP_API_KEY", "").strip()
    if env_key:
        return env_key
    for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and not key.startswith("#") and key.strip() == "LLAMASWAP_API_KEY":
                    return value.strip().strip("\"'")
    return ""


def _write_bytes_atomic(path: str | Path, data: bytes) -> str:
    """Atomically write bytes with 0o600 permissions and return SHA-256 hex digest."""
    out_path = validate_output_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.name}.",
        suffix=".tmp",
        dir=str(out_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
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


def _lint_static_prompt_template(
    template: str = _STATIC_PROMPT_TEMPLATE,
    roles: Sequence[str] = D161_ROLES,
) -> str:
    """Lint only the static instruction preamble and D-161 role taxonomy (I8/D-197).

    Never lints author prose (``section_id``, ``text``, or sentence texts), which
    legitimately contain ordinary words that overlap ``NON_DIRECTIVE_BANNED_TERMS``.
    """
    if not isinstance(template, str) or not template.strip():
        raise ValueError("template must be a non-empty string")
    roles_tuple = tuple(roles)
    if not roles_tuple:
        raise ValueError("roles must be non-empty")
    for role in roles_tuple:
        lint_non_directive_label(role)
    static_only = template.format(
        roles_block=", ".join(roles_tuple),
        section_id="",
        text="",
        sentences_block="",
    )
    return lint_non_directive_label(static_only)


def render_slow_review_prompt(
    section_id: str,
    text: str,
    sentences: Sequence[Mapping[str, str]],
) -> str:
    """Render a deterministic, strictly non-directive D-161 prompt for one section."""
    if not isinstance(section_id, str) or not section_id.strip():
        raise ValueError("section_id must be a non-empty string")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(sentences, Sequence) or isinstance(sentences, (str, bytes)) or not sentences:
        raise ValueError("sentences must be a non-empty sequence")

    seen_ids: set[str] = set()
    sentence_lines: list[str] = []
    for item in sentences:
        if not isinstance(item, Mapping):
            raise TypeError("each sentence entry must be a mapping")
        nid = item.get("node_id")
        stext = item.get("text")
        if not isinstance(nid, str) or not nid.strip():
            raise ValueError("sentence node_id must be a non-empty string")
        if not isinstance(stext, str):
            raise TypeError("sentence text must be a string")
        if nid in seen_ids:
            raise ValueError(f"duplicate sentence node_id in prompt: {nid!r}")
        seen_ids.add(nid)
        sentence_lines.append(f"- [{nid}] {stext}")

    _lint_static_prompt_template(_STATIC_PROMPT_TEMPLATE, D161_ROLES)
    roles_block = ", ".join(D161_ROLES)
    return _STATIC_PROMPT_TEMPLATE.format(
        roles_block=roles_block,
        section_id=section_id,
        text=text,
        sentences_block="\n".join(sentence_lines),
    )


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _extract_json_payload(raw_text: str) -> str:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def parse_slow_review_response(
    raw_text: str,
    allowed_node_ids: Iterable[str],
    *,
    model_version: str,
    computed_at: str,
) -> tuple[Signal, ...]:
    """Strictly parse a slow-layer JSON array into confirmed sentence-level Signals.

    Rejects malformed JSON, duplicate node_ids, unknown node_ids, unknown roles,
    and bool/NaN/Inf/out-of-range confidences without echoing ``raw_text``.
    """
    if not isinstance(raw_text, str):
        raise ValueError("slow review response must be a string")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if not isinstance(computed_at, str) or not computed_at.strip():
        raise ValueError("computed_at must be a non-empty string")

    allowed = set()
    for nid in allowed_node_ids:
        if not isinstance(nid, str) or not nid.strip():
            raise ValueError("allowed_node_ids must contain non-empty strings")
        allowed.add(nid)
    if not allowed:
        raise ValueError("allowed_node_ids must not be empty")

    candidate = _extract_json_payload(raw_text)
    try:
        parsed = json.loads(candidate, parse_constant=_reject_json_constant)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid JSON payload in slow review response") from None

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Slow review response must be a non-empty JSON array")

    method_ref = f"slow_llm:{model_version}"
    seen: set[str] = set()
    signals: list[Signal] = []

    for idx, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            raise ValueError(f"Slow review item {idx} must be a JSON object")
        node_id = entry.get("node_id")
        role = entry.get("role")
        conf = entry.get("confidence")

        if not isinstance(node_id, str) or node_id not in allowed:
            raise ValueError(f"Slow review item {idx} has unknown or invalid node_id")
        if node_id in seen:
            raise ValueError(f"Slow review response contains duplicate node_id at item {idx}")
        seen.add(node_id)

        if not isinstance(role, str) or role not in _D161_ROLE_SET:
            raise ValueError(f"Slow review item {idx} has invalid D-161 role")

        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            raise ValueError(f"Slow review item {idx} confidence must be a finite number")
        conf_f = float(conf)
        if not math.isfinite(conf_f) or not (0.0 <= conf_f <= 1.0):
            raise ValueError(f"Slow review item {idx} confidence out of [0.0, 1.0]")

        signals.append(
            Signal(
                node_id=node_id,
                level="sentence",
                kind="move",
                value=role,
                confidence=conf_f,
                method_ref=method_ref,
                layer="confirmed",
                computed_at=computed_at,
            )
        )

    return tuple(signals)


def call_local_llm(
    prompt: str,
    *,
    base_url: str = DEFAULT_GATEWAY_URL,
    model: str,
    api_key: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
    transport: Callable[[urllib.request.Request, float], bytes] | None = None,
) -> str:
    """POST a chat completion request to the local llama-swap gateway."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be a positive finite number")
    if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int) or max_response_bytes < 1 or max_response_bytes > MAX_RESPONSE_BYTES:
        raise ValueError(f"max_response_bytes must be an int in [1, {MAX_RESPONSE_BYTES}]")

    base = validate_gateway_url(base_url)
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    payload = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
    }
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    resolved_key = _read_api_key(api_key)
    if resolved_key:
        headers["Authorization"] = f"Bearer {resolved_key}"

    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")

    if transport is not None:
        raw_bytes = transport(req, float(timeout_s))
        if not isinstance(raw_bytes, (bytes, bytearray)):
            raise TypeError("transport must return bytes")
        if len(raw_bytes) > max_response_bytes:
            raise ValueError(f"Gateway response exceeded {max_response_bytes} bytes")
    else:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )
        try:
            with opener.open(req, timeout=float(timeout_s)) as resp:
                raw_bytes = resp.read(max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Local gateway returned HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise ValueError(f"Local gateway connection error: {exc.reason}") from None
        if len(raw_bytes) > max_response_bytes:
            raise ValueError(f"Gateway response exceeded {max_response_bytes} bytes")

    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("Local gateway returned invalid JSON") from None

    if not isinstance(parsed, dict):
        raise ValueError("Local gateway response must be a JSON object")
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("Local gateway response missing choices[0]")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("Local gateway response missing message")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Local gateway response missing non-empty message content")
    return content


class LocalGatewayClient:
    """Callable client for the local llama-swap OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = DEFAULT_GATEWAY_URL,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        self._base_url = validate_gateway_url(base_url)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self._model = model.strip()
        self._api_key = api_key
        self._timeout_s = float(timeout_s)
        self._max_response_bytes = int(max_response_bytes)
        self._transport = transport

    def complete(self, prompt: str) -> str:
        return call_local_llm(
            prompt,
            base_url=self._base_url,
            model=self._model,
            api_key=self._api_key,
            timeout_s=self._timeout_s,
            max_response_bytes=self._max_response_bytes,
            transport=self._transport,
        )

    def __call__(self, prompt: str) -> str:
        return self.complete(prompt)


def make_local_llm_slow_review_fn(
    complete_fn: Callable[[str], str],
    *,
    model_version: str,
    clock: Callable[[], float] = time.time,
) -> Callable[[str, Mapping[str, Any]], tuple[Signal, ...]]:
    """Build a SlowPath-compatible review_fn backed by a local LLM completion callable."""
    if not callable(complete_fn):
        raise TypeError("complete_fn must be callable")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if not callable(clock):
        raise TypeError("clock must be callable")

    def _review(text: str, context: Mapping[str, Any]) -> tuple[Signal, ...]:
        if not isinstance(context, Mapping):
            raise TypeError("context must be a mapping")
        section_id = context.get("section_id")
        sentences = context.get("sentences")
        if not isinstance(section_id, str) or not section_id.strip():
            raise ValueError("context['section_id'] must be a non-empty string")
        if not isinstance(sentences, Sequence) or isinstance(sentences, (str, bytes)) or not sentences:
            raise ValueError("context['sentences'] must be a non-empty sequence")

        # If TriageSession submitted a single sentence with section context,
        # scope the review strictly to that sentence so SlowPath ownership stays clean.
        target_sentences: Sequence[Mapping[str, str]] = sentences
        if len(sentences) > 1:
            exact = [s for s in sentences if isinstance(s, Mapping) and s.get("text") == text]
            if len(exact) == 1:
                target_sentences = exact

        prompt = render_slow_review_prompt(section_id, text, target_sentences)
        raw = complete_fn(prompt)
        ts = clock()
        computed_at = datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat()
        allowed_ids = [s["node_id"] for s in target_sentences]
        return parse_slow_review_response(
            raw,
            allowed_ids,
            model_version=model_version,
            computed_at=computed_at,
        )

    return _review


class _MonitoringReconciler(LayerReconciler):
    """LayerReconciler recording LY-08 provisional-vs-confirmed comparisons on offer."""

    def __init__(self, monitor: DisagreementMonitor) -> None:
        super().__init__()
        self._monitor = monitor

    def offer(self, signal: Signal, content_hash: str) -> str:
        if isinstance(signal, Signal) and signal.layer == "confirmed":
            observe_before_reconcile(self, signal, content_hash, self._monitor)
        return super().offer(signal, content_hash)


class _CapturingTriageSession(TriageSession):
    """TriageSession subclass that records submitted futures for exercise inspection."""

    def __init__(self, slow_path: SlowPath, *, session_id: str, cutoff: float) -> None:
        super().__init__(slow_path, session_id=session_id, cutoff=cutoff)
        self.last_futures: dict[str, Future[str]] = {}

    def submit_section(
        self,
        section_id: str,
        text: str,
        sentences: Any,
        *,
        edited_section_id: str | None,
        context: Any,
        node_hashes: Any = None,
    ) -> dict[str, Future[str]]:
        futures = super().submit_section(
            section_id,
            text,
            sentences,
            edited_section_id=edited_section_id,
            context=context,
            node_hashes=node_hashes,
        )
        self.last_futures = dict(futures)
        return futures


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_summary_i8_d197(obj: Any) -> bool:
    """Verify no banned I8 words appear in keys or string values of the summary."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(w in str(k).lower() for w in BANNED_WORDS):
                return False
            if not _check_summary_i8_d197(v):
                return False
        return True
    if isinstance(obj, list):
        return all(_check_summary_i8_d197(item) for item in obj)
    if isinstance(obj, str):
        low = obj.lower()
        return not any(w in low for w in BANNED_WORDS)
    return True


def run_live_two_layer_exercise(
    *,
    complete_fn: Callable[[str], str],
    model_version: str,
    out_dir: str | Path,
    triage_cutoff: float = DEFAULT_TRIAGE_CUTOFF,
) -> dict[str, Any]:
    """Run the end-to-end two-layer local-LLM exercise on synthetic text.

    Writes atomic counts-only ``<out_dir>/summary.json`` and
    ``<out_dir>/candidates.jsonl`` (never committed; tracked repo paths outside
    ``output/`` are refused).
    """
    if not callable(complete_fn):
        raise TypeError("complete_fn must be callable")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")

    out_path = validate_output_path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_path = validate_output_path(out_path / "summary.json")
    candidates_path = validate_output_path(out_path / "candidates.jsonl")
    if candidates_path.exists():
        candidates_path.unlink()

    # I6 verification: default_flags() keeps move gated OFF.
    defaults = default_flags()
    default_move_flag_off = not defaults["move"].enabled

    # Exercise-local flags (never modifies defaults).
    exercise_flags = dict(defaults)
    exercise_flags["move"] = SignalFlag("move", defaults["move"].gates, True)

    monitor = DisagreementMonitor(window_size=200)
    reconciler = _MonitoringReconciler(monitor)
    label_store = CandidateLabelStore(candidates_path)

    llm_lock = threading.Lock()
    llm_call_count = 0
    llm_call_latencies_ms: list[float] = []
    stale_gate_armed = threading.Event()
    stale_in_flight = threading.Event()
    stale_edit_done = threading.Event()

    def _instrumented_complete(prompt: str) -> str:
        nonlocal llm_call_count
        if stale_gate_armed.is_set():
            stale_in_flight.set()
            stale_edit_done.wait(timeout=10.0)
        t0 = time.perf_counter()
        raw = complete_fn(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with llm_lock:
            llm_call_count += 1
            llm_call_latencies_ms.append(round(elapsed_ms, 4))
        return raw

    review_fn = make_local_llm_slow_review_fn(
        _instrumented_complete,
        model_version=model_version,
    )
    slow_path = SlowPath(
        review_fn,
        max_workers=2,
        max_pending=4,
        cache_entries=32,
        reconciler=reconciler,
        label_store=label_store,
        model_version=model_version,
    )
    triage = _CapturingTriageSession(
        slow_path,
        session_id="ly02-live-slow-r313",
        cutoff=triage_cutoff,
    )

    def _synthetic_embed(nodes: tuple[DirtyNode, ...]) -> dict[str, list[float]]:
        return {n.node_id: [1.0, 0.0, 0.0, 0.0] for n in nodes}

    def _synthetic_classify(
        nodes: tuple[DirtyNode, ...], _embeds: Any
    ) -> tuple[Signal, ...]:
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        emitted: list[Signal] = []
        for idx, node in enumerate(nodes):
            # Deterministic offline provisional move hook: assign one low-confidence
            # sentence below triage_cutoff and three above, exercising both section
            # and uncertain-sentence triage while guaranteeing fast-vs-slow comparison.
            conf = 0.62 if idx == 0 else 0.84
            emitted.append(
                Signal(
                    node_id=node.node_id,
                    level="sentence",
                    kind="move",
                    value="other",
                    confidence=conf,
                    method_ref="fast_synthetic:ly02-exercise",
                    layer="provisional",
                    computed_at=now_iso,
                )
            )
        return tuple(emitted)

    fast_path = FastPath(
        _synthetic_embed,
        _synthetic_classify,
        reconciler=reconciler,
        slow_path=slow_path,
        triage=triage,
        flags=exercise_flags,
    )

    try:
        # 1. LY-01 / LY-02 / LY-03: FastPath.on_dirty dispatches Section 1 asynchronously.
        sec1 = SYNTHETIC_SLOW_REVIEW_SECTIONS[0]
        sec1_id = sec1["section_id"]
        sec1_sents = list(sec1["sentences"])
        sec1_text = " ".join(s["text"] for s in sec1_sents)
        sec1_hashes = {s["node_id"]: _sha256_text(s["text"]) for s in sec1_sents}
        sec1_ctx = {
            "section_id": sec1_id,
            "sentences": sec1_sents,
            "model_version": model_version,
        }
        sec1_nodes = tuple(
            DirtyNode(
                node_id=s["node_id"],
                text=s["text"],
                level="sentence",
                section_id=sec1_id,
                content_hash=sec1_hashes[s["node_id"]],
            )
            for s in sec1_sents
        )
        sec1_edited = EditedSection(
            section_id=sec1_id,
            text=sec1_text,
            context=sec1_ctx,
            edited=True,
            sentence_hashes=sec1_hashes,
        )

        fast_result = fast_path.on_dirty(sec1_nodes, edited_sections=(sec1_edited,))
        fast_path_ms = round(fast_result.elapsed_ms, 4)

        # 2. LY-04 / LY-11: Await initial slow review future and verify confirmed signals.
        captured_futures = dict(triage.last_futures)
        sec1_future = captured_futures[sec1_id]
        t_slow_start = time.perf_counter()
        initial_status = sec1_future.result(timeout=180.0)
        slow_review_ms = round((time.perf_counter() - t_slow_start) * 1000.0, 4)
        for fid, fut in captured_futures.items():
            if fid != sec1_id:
                fut.result(timeout=180.0)

        confirmed_signals = [
            reconciler.current(s["node_id"], "sentence", "move") for s in sec1_sents
        ]
        confirmed_replaced_provisional = all(
            sig is not None
            and sig.layer == "confirmed"
            and sig.method_ref == f"slow_llm:{model_version}"
            for sig in confirmed_signals
        )
        i4_fields_valid = all(
            sig is not None
            and isinstance(sig.confidence, (int, float))
            and not isinstance(sig.confidence, bool)
            and math.isfinite(sig.confidence)
            and 0.0 <= sig.confidence <= 1.0
            and bool(sig.method_ref)
            and sig.layer == "confirmed"
            and bool(sig.computed_at)
            for sig in confirmed_signals
        )

        # 3. LY-06: Re-submit unchanged Section 1 -> cached with zero extra LLM calls.
        with llm_lock:
            calls_before_cache = llm_call_count
        cached_future = slow_path.submit(
            sec1_id, sec1_text, sec1_ctx, node_hashes=sec1_hashes
        )
        cached_status = cached_future.result(timeout=30.0)
        with llm_lock:
            cached_extra_llm_calls = llm_call_count - calls_before_cache

        # 4. LY-05: Submit Section 2 and call note_edit while in-flight -> stale + discard >= 1.
        sec2 = SYNTHETIC_SLOW_REVIEW_SECTIONS[1]
        sec2_id = sec2["section_id"]
        sec2_sents = list(sec2["sentences"])
        sec2_text_v1 = " ".join(s["text"] for s in sec2_sents)
        sec2_hashes_v1 = {s["node_id"]: _sha256_text(s["text"]) for s in sec2_sents}
        sec2_ctx_v1 = {
            "section_id": sec2_id,
            "sentences": sec2_sents,
            "model_version": model_version,
        }
        sec2_sents_v2 = [
            {
                "node_id": s["node_id"],
                "text": (s["text"] + " Revised after recalibration." if idx == 0 else s["text"]),
            }
            for idx, s in enumerate(sec2_sents)
        ]
        sec2_text_v2 = " ".join(s["text"] for s in sec2_sents_v2)
        sec2_ctx_v2 = {
            "section_id": sec2_id,
            "sentences": sec2_sents_v2,
            "model_version": model_version,
        }

        stale_gate_armed.set()
        stale_future = slow_path.submit(
            sec2_id, sec2_text_v1, sec2_ctx_v1, node_hashes=sec2_hashes_v1
        )
        started = stale_in_flight.wait(timeout=30.0)
        slow_path.note_edit(sec2_id, sec2_text_v2, sec2_ctx_v2)
        stale_edit_done.set()
        stale_gate_armed.clear()
        stale_status = stale_future.result(timeout=180.0)
        stale_discard_count = slow_path.discard_count

        # 5. LY-08: Capture DisagreementMonitor debug payload.
        disagreement_payload = monitor.debug_payload()
        move_stats = disagreement_payload["kinds"].get("move", {})
        disagreement_comparisons = int(move_stats.get("total", 0))
        disagreement_count = int(move_stats.get("disagreements", 0))
        disagreement_rate = move_stats.get("rate")

        # 6. DS-01: Read back CandidateLabelStore entries.
        stored_records = list(label_store.iter_candidates())
        stored_candidates = len(stored_records)
        candidates_model_version_match = bool(stored_records) and all(
            rec.get("model_version") == model_version and rec.get("source") == "slow_layer"
            for rec in stored_records
        )

        with llm_lock:
            total_llm_calls = llm_call_count
            call_latencies = list(llm_call_latencies_ms)
    finally:
        slow_path.shutdown(wait=True)

    summary: dict[str, Any] = {
        "basis": "LLM-built / synthetic benchmark (provisional)",
        "expert_count": 0,
        "cost_usd": 0.0,
        "model_version": model_version,
        "synthetic_sections": len(SYNTHETIC_SLOW_REVIEW_SECTIONS),
        "synthetic_sentences": sum(len(s["sentences"]) for s in SYNTHETIC_SLOW_REVIEW_SECTIONS),
        "default_move_flag_off": default_move_flag_off,
        "triage_cutoff": triage_cutoff,
        "triage_calls": triage.call_count,
        "triage_busy": triage.busy_count,
        "fast_path_ms": fast_path_ms,
        "slow_review_ms": slow_review_ms,
        "initial_status": initial_status,
        "confirmed_replaced_provisional": confirmed_replaced_provisional,
        "cached_status": cached_status,
        "cached_extra_llm_calls": cached_extra_llm_calls,
        "stale_in_flight_observed": started,
        "stale_status": stale_status,
        "stale_discard_count": stale_discard_count,
        "disagreement_comparisons": disagreement_comparisons,
        "disagreement_count": disagreement_count,
        "disagreement_rate": disagreement_rate,
        "disagreement_debug_payload": disagreement_payload,
        "stored_candidates": stored_candidates,
        "candidates_model_version_match": candidates_model_version_match,
        "total_llm_calls": total_llm_calls,
        "llm_call_latencies_ms": call_latencies,
        "i4_fields_valid": i4_fields_valid,
        "i8_d197_clean": True,
    }
    summary["i8_d197_clean"] = _check_summary_i8_d197(summary)
    if not summary["i8_d197_clean"]:
        raise ValueError("Summary failed I8/D-197 hygiene check")

    encoded = (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    summary_sha256 = _write_bytes_atomic(summary_path, encoded)
    summary["summary_sha256"] = summary_sha256
    return summary


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in _FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_public_input_path(path: str | Path, *, expect_dir: bool = False) -> Path:
    """Refuse private/corpus/test_half paths or inputs outside an ``output/`` directory."""
    resolved = Path(path).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused public input path {path}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"Refused public input path {path}: input must reside under an output/ directory"
        )
    if expect_dir:
        if not resolved.is_dir():
            raise ValueError(f"Public input directory does not exist: {resolved}")
    else:
        if not resolved.is_file():
            raise ValueError(f"Public input file does not exist: {resolved}")
    return resolved


def _is_held_out_document(document_id: str, seed: int, held_out_fraction: float) -> bool:
    digest = hashlib.sha256(f"{seed}:{document_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < held_out_fraction


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 4)
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(float(sorted_vals[lo]), 4)
    frac = idx - lo
    return round(float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac), 4)


def _prose_triggers_legacy_prompt_lint(
    section_id: str,
    text: str,
    sentences: Sequence[Mapping[str, str]],
) -> bool:
    """Return True if the pre-fix whole-prompt lint would have rejected this section."""
    candidates = [section_id, text] + [s["text"] for s in sentences]
    for item in candidates:
        try:
            lint_non_directive_label(item)
        except ValueError:
            return True
    return False


def select_previously_lint_rejected_ood_sections(
    distill_dir: str | Path,
    *,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    max_sections: int = 12,
    max_sentences_per_section: int = 8,
    min_sentences_per_section: int = 2,
    seed: int = 0,
    held_out_fraction: float = 0.2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select deterministic held-out public OOD-01 sections that previously triggered prompt lint.

    Enforces public-only path guards, zero ``test_half``, zero private corpus text,
    and deterministic document-level held-out split matching ``analysis.training_set``.
    """
    if isinstance(max_sections, bool) or not isinstance(max_sections, int) or max_sections < 1:
        raise ValueError("max_sections must be a positive int")
    if (
        isinstance(max_sentences_per_section, bool)
        or not isinstance(max_sentences_per_section, int)
        or max_sentences_per_section < 1
    ):
        raise ValueError("max_sentences_per_section must be a positive int")
    if (
        isinstance(min_sentences_per_section, bool)
        or not isinstance(min_sentences_per_section, int)
        or min_sentences_per_section < 1
    ):
        raise ValueError("min_sentences_per_section must be a positive int")
    if isinstance(held_out_fraction, bool) or not (0.0 < float(held_out_fraction) <= 1.0):
        raise ValueError("held_out_fraction must be within (0, 1]")

    safe_distill = validate_public_input_path(distill_dir, expect_dir=True)
    docs_jsonl = validate_public_input_path(safe_distill / "documents.jsonl", expect_dir=False)
    safe_public = validate_public_input_path(public_jsonl, expect_dir=False)

    doc_map: dict[str, str] = {}
    with docs_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError:
                raise ValueError(f"{docs_jsonl}: line {lineno}: invalid JSON") from None
            if not isinstance(rec, dict):
                raise ValueError(f"{docs_jsonl}: line {lineno}: expected JSON object")
            nid = rec.get("node_id")
            did = rec.get("document_id")
            if not isinstance(nid, str) or not nid.strip() or not isinstance(did, str) or not did.strip():
                raise ValueError(f"{docs_jsonl}: line {lineno}: invalid node_id/document_id")
            did_low = did.lower()
            for tok in _FORBIDDEN_PATH_TOKENS:
                if tok in did_low:
                    raise ValueError(
                        f"{docs_jsonl}: line {lineno}: forbidden private token {tok!r} in document_id"
                    )
            doc_map[nid] = did

    all_docs = sorted(set(doc_map.values()))
    held_out_docs = {d for d in all_docs if _is_held_out_document(d, seed, held_out_fraction)}
    train_docs = set(all_docs) - held_out_docs

    by_section: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    seen_node_ids: set[str] = set()
    with safe_public.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError:
                raise ValueError(f"{safe_public}: line {lineno}: invalid JSON") from None
            if not isinstance(row, dict):
                raise ValueError(f"{safe_public}: line {lineno}: expected JSON object")

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{safe_public}: line {lineno}: missing 'doc' metadata")
            doc_low = doc_id.lower()
            for tok in _FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{safe_public}: line {lineno}: forbidden private token {tok!r} in doc"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(f"{safe_public}: line {lineno}: missing 'use' metadata")
            if use_val.strip().lower() in _FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{safe_public}: line {lineno}: forbidden 'use' metadata {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in _FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{safe_public}: line {lineno}: forbidden 'source' metadata {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{safe_public}: line {lineno}: 'paragraphs' must be a list")

            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(f"{safe_public}: line {lineno}: paragraph must be an object")
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        raise ValueError(f"{safe_public}: line {lineno}: paragraph 'text' must be str")
                    para_sents = [
                        p.strip()
                        for p in _SENTENCE_SPLIT_RE.split(raw_text.strip())
                        if p.strip()
                    ]

                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    mapped_doc = doc_map.get(node_id)
                    if mapped_doc is not None and mapped_doc in held_out_docs:
                        by_section[(mapped_doc, section_id)].append(
                            {"node_id": node_id, "text": sent_text}
                        )

    eligible_sections = 0
    previously_rejected_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    previously_rejected_total = 0

    for (doc_id, sec_id) in sorted(by_section):
        sents = by_section[(doc_id, sec_id)]
        if len(sents) < min_sentences_per_section:
            continue
        eligible_sections += 1
        chunk = sents[:max_sentences_per_section]
        sec_text = " ".join(s["text"] for s in chunk)
        full_sec_id = f"{doc_id}__{sec_id}"
        if _prose_triggers_legacy_prompt_lint(full_sec_id, sec_text, chunk):
            previously_rejected_total += 1
            previously_rejected_by_doc[doc_id].append(
                {
                    "document_id": doc_id,
                    "section_id": full_sec_id,
                    "text": sec_text,
                    "sentences": chunk,
                }
            )

    # Round-robin deterministically across sorted held-out documents.
    selected: list[dict[str, Any]] = []
    doc_order = sorted(previously_rejected_by_doc)
    cursor = 0
    while len(selected) < max_sections and doc_order:
        progressed = False
        for doc_id in doc_order:
            bucket = previously_rejected_by_doc[doc_id]
            if cursor < len(bucket):
                selected.append(bucket[cursor])
                progressed = True
                if len(selected) >= max_sections:
                    break
        if not progressed:
            break
        cursor += 1

    stats: dict[str, Any] = {
        "total_documents": len(all_docs),
        "train_documents": len(train_docs),
        "held_out_documents": len(held_out_docs),
        "train_doc_overlap": len(train_docs & held_out_docs),
        "seed": seed,
        "held_out_fraction": held_out_fraction,
        "eligible_held_out_sections": eligible_sections,
        "previously_lint_rejected_sections": previously_rejected_total,
        "selected_sections": len(selected),
        "selected_sentences": sum(len(s["sentences"]) for s in selected),
        "represented_held_out_documents": len({s["document_id"] for s in selected}),
        "sentences_per_section": [len(s["sentences"]) for s in selected],
    }
    return selected, stats


def run_ood_lint_fix_probe(
    *,
    distill_dir: str | Path,
    complete_fn: Callable[[str], str],
    model_version: str,
    out_dir: str | Path,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    max_sections: int = 12,
    max_sentences_per_section: int = 8,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    triage_cutoff: float = DEFAULT_TRIAGE_CUTOFF,
) -> dict[str, Any]:
    """Validate the prompt-lint fix on held-out public OOD-01 sections that previously failed lint.

    Runs up to ``max_sections`` previously-rejected held-out sections through
    ``make_local_llm_slow_review_fn`` + ``SlowPath`` / ``SlowLayerCache`` /
    ``StalenessGuard`` / ``LayerReconciler`` / ``CandidateLabelStore`` (LY-02..LY-08 + DS-01),
    and writes an atomic 0o600 counts-only ``summary.json`` with zero raw prose.
    """
    if not callable(complete_fn):
        raise TypeError("complete_fn must be callable")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")

    out_path = validate_output_path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_path = validate_output_path(out_path / "summary.json")
    candidates_path = validate_output_path(out_path / "candidates.jsonl")
    if candidates_path.exists():
        candidates_path.unlink()

    selected_sections, selection_stats = select_previously_lint_rejected_ood_sections(
        distill_dir,
        public_jsonl=public_jsonl,
        max_sections=max_sections,
        max_sentences_per_section=max_sentences_per_section,
        seed=seed,
        held_out_fraction=held_out_fraction,
    )
    if not selected_sections:
        raise ValueError("No previously lint-rejected held-out OOD-01 sections found")

    defaults = default_flags()
    default_move_flag_off = not defaults["move"].enabled

    monitor = DisagreementMonitor(window_size=500)
    reconciler = _MonitoringReconciler(monitor)
    label_store = CandidateLabelStore(candidates_path)

    llm_lock = threading.Lock()
    llm_call_count = 0
    llm_call_latencies_ms: list[float] = []
    stale_gate_armed = threading.Event()
    stale_in_flight = threading.Event()
    stale_edit_done = threading.Event()

    def _instrumented_complete(prompt: str) -> str:
        nonlocal llm_call_count
        if stale_gate_armed.is_set():
            stale_in_flight.set()
            stale_edit_done.wait(timeout=10.0)
        t0 = time.perf_counter()
        raw = complete_fn(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with llm_lock:
            llm_call_count += 1
            llm_call_latencies_ms.append(round(elapsed_ms, 4))
        return raw

    base_review_fn = make_local_llm_slow_review_fn(
        _instrumented_complete,
        model_version=model_version,
    )

    parse_error_count = 0
    prompt_lint_rejection_count = 0

    def _counting_review_fn(text: str, context: Mapping[str, Any]) -> tuple[Signal, ...]:
        nonlocal parse_error_count, prompt_lint_rejection_count
        try:
            return base_review_fn(text, context)
        except ValueError as exc:
            msg = str(exc).lower()
            if "banned" in msg or "non-directive" in msg:
                prompt_lint_rejection_count += 1
            else:
                parse_error_count += 1
            raise

    slow_path = SlowPath(
        _counting_review_fn,
        max_workers=1,
        max_pending=max(16, len(selected_sections) + 4),
        cache_entries=max(64, len(selected_sections) * 4),
        reconciler=reconciler,
        label_store=label_store,
        model_version=model_version,
    )

    accepted_sections = 0
    failed_sections = 0
    accepted_sentences = 0
    role_counts: Counter[str] = Counter()
    section_latencies_ms: list[float] = []
    confirmed_all_replaced = True
    i4_all_valid = True
    prepared_sections: list[tuple[str, str, dict[str, Any], dict[str, str], list[dict[str, str]]]] = []

    try:
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        for sec in selected_sections:
            sec_id = sec["section_id"]
            sec_text = sec["text"]
            sents = sec["sentences"]
            node_hashes = {s["node_id"]: _sha256_text(s["text"]) for s in sents}
            ctx = {
                "section_id": sec_id,
                "sentences": sents,
                "model_version": model_version,
            }
            # Offer provisional move signals so LayerReconciler + DisagreementMonitor exercise LY-04/LY-08.
            for s in sents:
                reconciler.offer(
                    Signal(
                        node_id=s["node_id"],
                        level="sentence",
                        kind="move",
                        value="other",
                        confidence=0.65,
                        method_ref="fast_probe:provisional",
                        layer="provisional",
                        computed_at=now_iso,
                    ),
                    node_hashes[s["node_id"]],
                )

            t0 = time.perf_counter()
            fut = slow_path.submit(sec_id, sec_text, ctx, node_hashes=node_hashes)
            try:
                status = fut.result(timeout=180.0)
            except Exception:
                failed_sections += 1
                confirmed_all_replaced = False
                i4_all_valid = False
                continue
            section_latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 4))

            if status == "accepted":
                accepted_sections += 1
                accepted_sentences += len(sents)
                prepared_sections.append((sec_id, sec_text, ctx, node_hashes, sents))
                for s in sents:
                    sig = reconciler.current(s["node_id"], "sentence", "move")
                    if (
                        sig is None
                        or sig.layer != "confirmed"
                        or sig.method_ref != f"slow_llm:{model_version}"
                    ):
                        confirmed_all_replaced = False
                    if (
                        sig is None
                        or isinstance(sig.confidence, bool)
                        or not isinstance(sig.confidence, (int, float))
                        or not math.isfinite(sig.confidence)
                        or not (0.0 <= sig.confidence <= 1.0)
                        or not sig.method_ref
                        or sig.layer != "confirmed"
                        or not sig.computed_at
                    ):
                        i4_all_valid = False
                    elif isinstance(sig.value, str):
                        role_counts[sig.value] += 1
            else:
                failed_sections += 1
                confirmed_all_replaced = False
                i4_all_valid = False

        # LY-06: Re-submit all accepted sections unchanged -> cached with 0 extra LLM calls.
        with llm_lock:
            calls_before_cache = llm_call_count
        cache_hits = 0
        for sec_id, sec_text, ctx, node_hashes, _sents in prepared_sections:
            cached_fut = slow_path.submit(sec_id, sec_text, ctx, node_hashes=node_hashes)
            if cached_fut.result(timeout=30.0) == "cached":
                cache_hits += 1
        with llm_lock:
            cached_extra_llm_calls = llm_call_count - calls_before_cache

        # LY-05: Stale-discard check on first selected section with an in-flight edit.
        first_sec = selected_sections[0]
        stale_sec_id = f"{first_sec['section_id']}__stale_check"
        stale_sents_v1 = [
            {
                "node_id": f"{s['node_id']}__stale",
                "text": s["text"],
            }
            for s in first_sec["sentences"]
        ]
        stale_text_v1 = " ".join(s["text"] for s in stale_sents_v1)
        stale_hashes_v1 = {s["node_id"]: _sha256_text(s["text"]) for s in stale_sents_v1}
        stale_ctx_v1 = {
            "section_id": stale_sec_id,
            "sentences": stale_sents_v1,
            "model_version": model_version,
        }
        stale_sents_v2 = [
            {
                "node_id": s["node_id"],
                "text": (s["text"] + " Revised during edit." if idx == 0 else s["text"]),
            }
            for idx, s in enumerate(stale_sents_v1)
        ]
        stale_text_v2 = " ".join(s["text"] for s in stale_sents_v2)
        stale_ctx_v2 = {
            "section_id": stale_sec_id,
            "sentences": stale_sents_v2,
            "model_version": model_version,
        }

        stale_gate_armed.set()
        stale_fut = slow_path.submit(
            stale_sec_id, stale_text_v1, stale_ctx_v1, node_hashes=stale_hashes_v1
        )
        stale_started = stale_in_flight.wait(timeout=30.0)
        slow_path.note_edit(stale_sec_id, stale_text_v2, stale_ctx_v2)
        stale_edit_done.set()
        stale_gate_armed.clear()
        stale_status = stale_fut.result(timeout=180.0)
        stale_discard_count = slow_path.discard_count

        disagreement_payload = monitor.debug_payload()
        move_stats = disagreement_payload["kinds"].get("move", {})
        stored_records = list(label_store.iter_candidates())
        stored_candidates = len(stored_records)
        candidates_model_version_match = bool(stored_records) and all(
            rec.get("model_version") == model_version and rec.get("source") == "slow_layer"
            for rec in stored_records
        )

        with llm_lock:
            total_llm_calls = llm_call_count
            call_latencies = list(llm_call_latencies_ms)
    finally:
        slow_path.shutdown(wait=True)

    submitted_sections = len(selected_sections)
    acceptance_rate = round(accepted_sections / submitted_sections, 6) if submitted_sections else 0.0
    sorted_all = sorted(section_latencies_ms)
    warm_latencies = sorted(section_latencies_ms[1:]) if len(section_latencies_ms) > 1 else []

    summary: dict[str, Any] = {
        "schema": "ly02-slow-prompt-lint-fix-probe/1",
        "computed_at": datetime.now(tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "basis": "LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, not a gate verdict)",
        "expert_count": 0,
        "cost_usd": 0.0,
        "not_a_gate_verdict": True,
        "model_version": model_version,
        "triage_cutoff": triage_cutoff,
        "i6_default_move_flag_off": default_move_flag_off,
        "selection": selection_stats,
        "prompt_lint_fix": {
            "before_fix_rejected_sections": submitted_sections,
            "after_fix_prompt_lint_rejections": prompt_lint_rejection_count,
            "submitted_sections": submitted_sections,
            "accepted_sections": accepted_sections,
            "failed_sections": failed_sections,
            "acceptance_rate": acceptance_rate,
            "accepted_sentences": accepted_sentences,
            "parse_error_count": parse_error_count,
            "confirmed_replaced_provisional": confirmed_all_replaced,
            "i4_fields_valid": i4_all_valid,
            "role_distribution": dict(sorted(role_counts.items())),
        },
        "latency_ms": {
            "cold_first_ms": section_latencies_ms[0] if section_latencies_ms else 0.0,
            "overall_min_ms": sorted_all[0] if sorted_all else 0.0,
            "overall_median_ms": _percentile(sorted_all, 50.0),
            "overall_mean_ms": round(sum(sorted_all) / len(sorted_all), 4) if sorted_all else 0.0,
            "overall_p95_ms": _percentile(sorted_all, 95.0),
            "overall_max_ms": sorted_all[-1] if sorted_all else 0.0,
            "warm_count": len(warm_latencies),
            "warm_median_ms": _percentile(warm_latencies, 50.0),
            "warm_mean_ms": round(sum(warm_latencies) / len(warm_latencies), 4) if warm_latencies else 0.0,
            "warm_p95_ms": _percentile(warm_latencies, 95.0),
            "warm_max_ms": warm_latencies[-1] if warm_latencies else 0.0,
        },
        "ly06_cache": {
            "resubmitted_sections": len(prepared_sections),
            "cache_hits": cache_hits,
            "cache_hit_rate": round(cache_hits / len(prepared_sections), 6) if prepared_sections else 0.0,
            "extra_llm_calls": cached_extra_llm_calls,
        },
        "ly05_staleness": {
            "in_flight_observed": stale_started,
            "stale_status": stale_status,
            "stale_discard_count": stale_discard_count,
        },
        "ly08_disagreement": {
            "comparisons": int(move_stats.get("total", 0)),
            "disagreements": int(move_stats.get("disagreements", 0)),
            "rate": move_stats.get("rate"),
            "debug_payload": disagreement_payload,
        },
        "ds01_candidate_store": {
            "stored_candidates": stored_candidates,
            "model_version_match": candidates_model_version_match,
        },
        "total_llm_calls": total_llm_calls,
        "llm_call_latencies_ms": call_latencies,
        "i8_d197_clean": True,
    }
    summary["i8_d197_clean"] = _check_summary_i8_d197(summary)
    if not summary["i8_d197_clean"]:
        raise ValueError("Summary failed I8/D-197 hygiene check")

    encoded = (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    summary_sha256 = _write_bytes_atomic(summary_path, encoded)
    summary["summary_sha256"] = summary_sha256
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "probe-ood-lint":
        probe_parser = argparse.ArgumentParser(
            prog="python3 -m analysis.live_slow_review probe-ood-lint",
            description=(
                "Validate prompt-lint fix on held-out public OOD-01 sections that "
                "previously triggered lint_non_directive_label."
            ),
        )
        probe_parser.add_argument(
            "--distill-dir",
            type=Path,
            default=DEFAULT_DISTILL_DIR,
            help=f"Read-only distill directory containing documents.jsonl (default: {DEFAULT_DISTILL_DIR}).",
        )
        probe_parser.add_argument(
            "--public-jsonl",
            type=Path,
            default=DEFAULT_PUBLIC_JSONL,
            help=f"Read-only public OOD-01 JSONL (default: {DEFAULT_PUBLIC_JSONL}).",
        )
        probe_parser.add_argument(
            "--model",
            required=True,
            help="Local llama-swap model id (use $GQ_MODEL inside a gq lease).",
        )
        probe_parser.add_argument(
            "--out",
            type=Path,
            required=True,
            help="Output directory for untracked summary.json and candidates.jsonl.",
        )
        probe_parser.add_argument(
            "--base-url",
            default=DEFAULT_GATEWAY_URL,
            help=f"Local/LAN llama-swap gateway base URL (default: {DEFAULT_GATEWAY_URL}).",
        )
        probe_parser.add_argument(
            "--timeout",
            type=float,
            default=DEFAULT_TIMEOUT_S,
            help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
        )
        probe_parser.add_argument(
            "--max-sections",
            type=int,
            default=12,
            help="Maximum previously-rejected held-out sections to probe (default: 12).",
        )
        probe_parser.add_argument(
            "--max-sentences-per-section",
            type=int,
            default=8,
            help="Maximum sentences per section (default: 8).",
        )
        probe_parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="Deterministic held-out split seed (default: 0).",
        )
        probe_parser.add_argument(
            "--held-out-fraction",
            type=float,
            default=0.2,
            help="Held-out document fraction (default: 0.2).",
        )
        probe_args = probe_parser.parse_args(raw_argv[1:])

        client = LocalGatewayClient(
            model=probe_args.model,
            base_url=probe_args.base_url,
            timeout_s=probe_args.timeout,
        )
        summary = run_ood_lint_fix_probe(
            distill_dir=probe_args.distill_dir,
            public_jsonl=probe_args.public_jsonl,
            complete_fn=client,
            model_version=probe_args.model,
            out_dir=probe_args.out,
            max_sections=probe_args.max_sections,
            max_sentences_per_section=probe_args.max_sentences_per_section,
            seed=probe_args.seed,
            held_out_fraction=probe_args.held_out_fraction,
        )
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_slow_review",
        description="Run the offline/local-only live local-LLM slow-path two-layer exercise.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Local llama-swap model id (use $GQ_MODEL inside a gq lease).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for untracked summary.json and candidates.jsonl.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_GATEWAY_URL,
        help=f"Local/LAN llama-swap gateway base URL (default: {DEFAULT_GATEWAY_URL}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--triage-cutoff",
        type=float,
        default=DEFAULT_TRIAGE_CUTOFF,
        help=f"Triage confidence cutoff (default: {DEFAULT_TRIAGE_CUTOFF}).",
    )
    args = parser.parse_args(raw_argv)

    client = LocalGatewayClient(
        model=args.model,
        base_url=args.base_url,
        timeout_s=args.timeout,
    )
    summary = run_live_two_layer_exercise(
        complete_fn=client,
        model_version=args.model,
        out_dir=args.out,
        triage_cutoff=args.triage_cutoff,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
