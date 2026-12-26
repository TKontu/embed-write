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
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_TRIAGE_CUTOFF = 0.7302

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

    roles_block = ", ".join(D161_ROLES)
    prompt = (
        "Task: Assign each listed sentence one descriptive rhetorical role from the fixed taxonomy.\n"
        f"Allowed roles: {roles_block}.\n"
        'Return only a JSON array of objects with keys "node_id", "role", and "confidence" '
        "(a finite number between 0.0 and 1.0).\n"
        "Emit one entry per listed node_id, with no commentary outside the JSON array.\n"
        f"Section ID: {section_id}\n"
        f"Section context: {text}\n"
        "Sentences:\n"
        + "\n".join(sentence_lines)
    )
    lint_non_directive_label(prompt)
    return prompt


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


def main(argv: Sequence[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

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
