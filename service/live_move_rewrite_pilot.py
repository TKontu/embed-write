"""Same-document rewrite move-preservation pilot (VF-01 / LY-04 / VF-07 / VF-09).

Offline, local-only CLI evaluating ``service/move_check.py`` on same-document
local-LLM rewrites (15 same-move rewrites + 15 shifted-move rewrites from held-out
public open-license OOD-01 sentences) embedded live on RTX 3090 ``BAAI/bge-m3``:

1. ``generate`` (local ``llama-swap`` lease, e.g. ``llm=gemma-26b-gguf``):
   - Deterministically selects 15 held-out public OOD-01 sentences from the 9
     held-out documents of ``output/distill-r313`` (``held_out_seed=0``,
     ``held_out_fraction=0.2``), stratified across all 9 ``D-161`` moves.
   - Generates 15 same-move rewrites and 15 shifted-move rewrites (same entities
     and topic, different specified ``D-161`` target move) with a non-verbatim
     guard (``normalized != original_normalized`` and ``token_jaccard < 0.90``,
     up to 1 retry).
   - Writes ``rewrites.jsonl`` (``0o600`` atomic) and counts-only
     ``generate_meta.json`` (``0o600`` atomic, zero raw text) under gitignored
     ``--out``.

2. ``embed`` (``gpu.3090:1`` lease, ``/opt/venv/bin/python3``):
   - Lazily loads ``BAAI/bge-m3`` (``bf16``, 1024-dim CLS+L2,
     ``local_files_only=True``, ``HF_HUB_OFFLINE=1``) and embeds the 15 original
     sentences and 30 candidate rewrites.
   - Writes ``rewrite_vectors.jsonl`` (``0o600`` atomic) and counts-only
     ``embed_meta.json`` (``0o600`` atomic, zero raw text).

3. ``evaluate`` (local ``llama-swap`` lease, e.g. ``llm=gemma-26b-gguf``):
   - Runs ``service/move_check.py`` with CPU ONNX ``r313-mlp-candidate.onnx``
     (``CPUExecutionProvider``, ``intra_op_num_threads=1``) + slow local LLM
     reviewer on all 30 same-doc rewrite pairs.
   - Verifies ``LY-04`` precedence (confirmed supersedes provisional, zero
     confidence blending), ``I6`` (``move_axis_entry(..., require_gate=True)`` ->
     ``not_available`` with 0 calls), ``VF-07`` / ``VF-08`` / ``VF-09`` default
     lexicographic rerank (zero aggregate score per ``I8`` / ``D-197``), and
     writes atomic ``0o600`` counts-only ``summary.json`` with zero raw text.

Invariants upheld:
- **I2:** sentence-level ``LevelVector(Level.SENTENCE, ...)`` only.
- **I4 / LY-04:** confirmed supersedes provisional while retaining both and
  ``layers_agree`` without blending confidences.
- **I5:** reporting-only; explicitly labeled **LLM-built / public-OOD
  provisional** (``expert_count = 0``, ``$0.00`` USD, not a gate verdict).
- **I6:** ``G-02``, ``G-05``, and ``G-08`` remain default-OFF.
- **I8 / D-197:** zero aggregate/combined/composite score fields (``VF-10``
  lint clean).
- **I9:** zero top-level ML/numpy imports; loopback/RFC1918 local gateway only
  (no proxies, no redirects, bounded response size); strict public-only input
  and non-tracked output guards; ``0o600`` atomic outputs.

Connections / scale:
    Unwired in live proposal UI by design until ``UX-01``/``UX-02`` UI wiring
    and gates ``G-02``/``G-05`` pass. Streams ``vectors.jsonl`` and
    ``public.jsonl``; ``documents.jsonl`` and ``labels.jsonl`` metadata maps
    scale ``O(sentences)`` (100k+-sentence scale untested).
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from analysis.signals import lint_non_directive_label
from analysis.training_set import _held_out
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.move_check import (
    LAYER_CONFIRMED,
    LAYER_PROVISIONAL,
    MOVE_AXIS,
    REQUIRED_GATES,
    MovePrediction,
    MovePreservationResult,
    check_move_preservation,
    move_axis_entry,
)
from service.proposal_filter import filter_candidates
from service.proposal_rerank import rerank_filtered
from service.vectors import Level, LevelVector
from service.verify_panel import build_full_panel

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "corpus",
    "private",
    "test_half",
    "mv33",
    "mv-33",
    "annotations",
    "edit_log",
    ".env",
)
FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset(
    {"private", "corpus", "expert", "human"}
)
FORBIDDEN_USE_VALUES: frozenset[str] = frozenset(
    {"private", "locked", "corpus", "test_half"}
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_ONNX_NAME = "r313-mlp-candidate.onnx"
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/vf01-same-doc-rewrite-pilot-r313")
VALID_FAST_CLASSIFIERS: tuple[str, ...] = ("onnx", "modernbert-hf")
_FORBIDDEN_PROSE_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "original_text",
        "candidate_text",
        "sentence",
        "sentences",
        "paragraph",
        "paragraphs",
        "prose",
        "rewrite",
        "raw_text",
        "prompt",
        "response",
    }
)
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_TIMEOUT_S = 60.0
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_JACCARD = 0.90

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
_SUBSTANTIVE_ROLES: tuple[str, ...] = tuple(r for r in D161_ROLES if r != "other")

_ROLE_DESCRIPTIONS: Mapping[str, str] = {
    "provide_background_or_context": "situate the topic in prior work, general context, or established background",
    "define_or_classify": "define a concept, term, or category, or classify an item into a taxonomy",
    "describe_method_or_procedure": "describe a concrete method, protocol, setup, or step-by-step procedure",
    "report_finding_or_observation": "report an empirical result, measurement, or concrete observation",
    "explain_mechanism_or_cause": "explain why or how a phenomenon occurs through a mechanism or causal link",
    "compare_or_contrast": "explicitly compare or contrast two or more approaches, conditions, or items",
    "state_limitation_or_caveat": "state a limitation, scope restriction, threat to validity, or caveat",
    "propose_or_recommend": "propose a new direction, design choice, or recommendation for future action",
    "other": "provide a meta-textual pointer, transition, or administrative note outside substantive moves",
}

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")

BASIS_LABEL = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a G-02 or G-05 gate verdict)"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse any input path outside an output/ directory or containing private corpus markers."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused public input path {path}: contains forbidden private token {bad_tok!r}"
        )
    parent_parts_lower = [p.lower() for p in resolved.parent.parts]
    if "output" not in parent_parts_lower:
        raise ValueError(
            f"refused public input path {path}: input must reside under an output/ directory"
        )
    if not resolved.is_file():
        raise ValueError(f"public input file does not exist: {resolved}")
    return resolved


def segment_sentences_deterministic(text: str) -> list[str]:
    """Deterministically segment paragraph text when pre-framed sentences are absent."""
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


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
    for fname in ("documents.jsonl", "labels.jsonl", "vectors.jsonl"):
        if not (resolved / fname).is_file():
            raise ValueError(f"distill_dir missing required file: {resolved / fname}")
    return resolved


def validate_onnx_path(onnx_path: Path | str) -> Path:
    """Validate local ONNX model path (refuse forbidden private path tokens)."""
    resolved = Path(onnx_path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused onnx_path {onnx_path}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_file():
        raise ValueError(f"ONNX model file does not exist: {resolved}")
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


def write_jsonl_atomic(path: Path | str, records: Sequence[Mapping[str, Any]]) -> str:
    """Atomically write JSONL with 0o600 permissions and return SHA-256 hex digest."""
    out_path = Path(path).resolve(strict=False)
    validate_safe_out_dir(out_path.parent)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        for rec in records
    ]
    encoded = "".join(lines).encode("utf-8")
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
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Gateway URL must be a non-empty string")
    raw = url.strip()
    if any(c.isspace() or ord(c) < 32 for c in raw):
        raise ValueError("Gateway URL must not contain whitespace or control characters")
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


class _BoundedHTTPResponse:
    """Context-managed HTTP response wrapper enforcing a hard byte ceiling."""

    def __init__(self, inner: Any, *, max_bytes: int = MAX_RESPONSE_BYTES) -> None:
        self._inner = inner
        self._max_bytes = max_bytes

    def read(self, size: int = -1) -> bytes:
        limit = self._max_bytes if size < 0 else min(size, self._max_bytes)
        data = self._inner.read(limit + 1)
        if len(data) > self._max_bytes:
            raise ValueError(
                f"Local gateway response exceeded maximum allowed size ({self._max_bytes} bytes)"
            )
        return data

    def __enter__(self) -> _BoundedHTTPResponse:
        if hasattr(self._inner, "__enter__"):
            self._inner.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        if hasattr(self._inner, "__exit__"):
            self._inner.__exit__(*args)
        elif hasattr(self._inner, "close"):
            self._inner.close()


def _read_api_key(api_key: str | None = None) -> str:
    """Read optional LOCAL_LLM_API_KEY / LLAMASWAP_API_KEY from arg, env, or local .env."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        env_key = os.environ.get(env_name, "").strip()
        if env_key:
            return env_key
    for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            env_map: dict[str, str] = {}
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and not key.startswith("#"):
                    env_map[key.strip()] = value.strip().strip("\"'")
            for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
                val = env_map.get(env_name, "").strip()
                if val:
                    return val
    return ""


def make_local_transport(
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    max_response_bytes: int = MAX_RESPONSE_BYTES,
) -> Callable[[urllib.request.Request], Any]:
    """Build a proxy-free, redirect-free, bounded-size local HTTP transport."""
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
        if resolved_key:
            request.add_header("Authorization", f"Bearer {resolved_key}")
        try:
            resp = opener.open(request, timeout=float(timeout_s))
        except urllib.error.HTTPError as exc:
            raise ValueError(f"Local gateway returned HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            raise ValueError(f"Local gateway connection error: {exc.reason}") from None
        return _BoundedHTTPResponse(resp, max_bytes=max_response_bytes)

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


def normalize_text(text: str) -> str:
    """Normalize text for verbatim comparison (lowercase alphanumeric tokens)."""
    return " ".join(_TOKEN_RE.findall(text.lower()))


def token_set(text: str) -> set[str]:
    """Return lowercase alphanumeric token set."""
    return set(_TOKEN_RE.findall(text.lower()))


def token_jaccard(a: str, b: str) -> float:
    """Compute token Jaccard overlap in [0.0, 1.0]."""
    ta = token_set(a)
    tb = token_set(b)
    if not ta and not tb:
        return 0.0
    union = ta | tb
    return len(ta & tb) / len(union) if union else 0.0


def check_non_verbatim_rewrite(
    original: str,
    candidate: str,
    *,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
) -> tuple[bool, float, str]:
    """Check non-verbatim rewrite constraint: normalized != original and Jaccard < max_jaccard."""
    if not isinstance(candidate, str) or not candidate.strip():
        return False, 0.0, "empty"
    jac = token_jaccard(original, candidate)
    if normalize_text(candidate) == normalize_text(original):
        return False, jac, "verbatim"
    if jac >= max_jaccard:
        return False, jac, "jaccard_above_threshold"
    return True, jac, "ok"


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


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


def summarize_distribution(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p95": 0.0,
            "max": 0.0,
            "mean": 0.0,
        }
    mean_val = math.fsum(values) / len(values)
    return {
        "count": len(values),
        "min": round(min(values), 6),
        "p25": round(percentile(values, 25.0), 6),
        "median": round(percentile(values, 50.0), 6),
        "p75": round(percentile(values, 75.0), 6),
        "p95": round(percentile(values, 95.0), 6),
        "max": round(max(values), 6),
        "mean": round(mean_val, 6),
    }


def _binary_metrics(
    expected: Sequence[bool],
    predicted: Sequence[bool],
) -> dict[str, Any]:
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted must have equal length")
    tp = sum(1 for y, yhat in zip(expected, predicted) if y and yhat)
    fp = sum(1 for y, yhat in zip(expected, predicted) if (not y) and yhat)
    tn = sum(1 for y, yhat in zip(expected, predicted) if (not y) and (not yhat))
    fn = sum(1 for y, yhat in zip(expected, predicted) if y and (not yhat))
    total = len(expected)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    pos_total = tp + fn
    neg_total = tn + fp
    return {
        "count": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "same_move_preserved_rate": round(tp / pos_total, 6) if pos_total else 0.0,
        "shifted_move_not_preserved_rate": round(tn / neg_total, 6) if neg_total else 0.0,
    }


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _extract_json_payload(raw_text: str) -> str:
    cleaned = _THINK_RE.sub("", raw_text).strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def render_same_move_rewrite_prompt(
    original_text: str,
    role: str,
    *,
    retry: bool = False,
) -> str:
    """Render a non-directive prompt for a same-move sentence rewrite."""
    if not isinstance(original_text, str) or not original_text.strip():
        raise ValueError("original_text must be a non-empty string")
    role_desc = _ROLE_DESCRIPTIONS.get(role, role)
    retry_line = (
        "Note: The previous attempt stayed too close to the source wording; "
        "use substantially different phrasing and sentence structure.\n"
        if retry
        else ""
    )
    header = (
        "Task: Produce one single-sentence rewrite of the source sentence below.\n"
        f"Rhetorical move to preserve: {role} ({role_desc}).\n"
        "Keep the same subject matter, core meaning, and rhetorical move, while using fresh wording.\n"
        f"{retry_line}"
        'Return only a JSON object with one key "rewrite" mapped to the rewritten sentence string.\n'
        "Return no commentary outside the JSON object.\n"
    )
    return f"{header}Source sentence:\n{original_text.strip()}\n"


def render_shifted_move_rewrite_prompt(
    original_text: str,
    original_role: str,
    target_role: str,
    *,
    retry: bool = False,
) -> str:
    """Render a non-directive prompt for a shifted-move same-topic rewrite."""
    if not isinstance(original_text, str) or not original_text.strip():
        raise ValueError("original_text must be a non-empty string")
    orig_desc = _ROLE_DESCRIPTIONS.get(original_role, original_role)
    target_desc = _ROLE_DESCRIPTIONS.get(target_role, target_role)
    retry_line = (
        "Note: The previous attempt stayed too close to the source wording; "
        "recast the sentence structure clearly into the target rhetorical move.\n"
        if retry
        else ""
    )
    header = (
        "Task: Produce one single-sentence rewrite of the source sentence below.\n"
        f"Source rhetorical move: {original_role} ({orig_desc}).\n"
        f"Target rhetorical move: {target_role} ({target_desc}).\n"
        "Keep the same subject matter, topic, and key entities from the source sentence, "
        "while rewriting it so it performs the target rhetorical move instead of the source move.\n"
        f"{retry_line}"
        'Return only a JSON object with one key "rewrite" mapped to the rewritten sentence string.\n'
        "Return no commentary outside the JSON object.\n"
    )
    return f"{header}Source sentence:\n{original_text.strip()}\n"


def parse_rewrite_response(raw_text: str) -> str:
    """Strictly parse a JSON object ``{"rewrite": "..."}`` without echoing raw text."""
    if not isinstance(raw_text, str):
        raise ValueError("Rewrite response must be a string")
    candidate = _extract_json_payload(raw_text)
    try:
        parsed = json.loads(candidate, parse_constant=_reject_json_constant)
    except (ValueError, TypeError):
        raise ValueError("Invalid JSON payload in rewrite response") from None
    if not isinstance(parsed, dict):
        raise ValueError("Rewrite response must be a JSON object")
    rewrite = parsed.get("rewrite")
    if not isinstance(rewrite, str) or not rewrite.strip():
        raise ValueError("Rewrite response missing non-empty 'rewrite' string")
    return " ".join(rewrite.strip().split())


def render_slow_move_prompt(candidate_text: str) -> str:
    """Render a strictly non-directive D-161 move classification prompt for one sentence."""
    if not isinstance(candidate_text, str) or not candidate_text.strip():
        raise ValueError("candidate_text must be a non-empty string")
    roles_block = ", ".join(D161_ROLES)
    header = (
        "Task: Assign the sentence below one descriptive rhetorical move from the fixed taxonomy.\n"
        f"Allowed moves: {roles_block}.\n"
        'Return only a JSON object with keys "move" (one of the allowed moves) and '
        '"confidence" (a finite number between 0.0 and 1.0).\n'
        "Return no commentary outside the JSON object.\n"
    )
    lint_non_directive_label(header)
    return f"{header}Sentence:\n{candidate_text.strip()}\n"


def parse_slow_move_response(
    raw_text: str,
    *,
    allowed_moves: Sequence[str] = D161_ROLES,
) -> tuple[str, float]:
    """Strictly parse a slow-layer JSON object ``{"move", "confidence"}`` without echoing raw text."""
    if not isinstance(raw_text, str):
        raise ValueError("Slow move response must be a string")
    allowed = frozenset(allowed_moves)
    candidate = _extract_json_payload(raw_text)
    try:
        parsed = json.loads(candidate, parse_constant=_reject_json_constant)
    except (ValueError, TypeError):
        raise ValueError("Invalid JSON payload in slow move response") from None

    if not isinstance(parsed, dict):
        raise ValueError("Slow move response must be a JSON object")

    move = parsed.get("move")
    conf = parsed.get("confidence")
    if not isinstance(move, str) or move not in allowed:
        raise ValueError("Slow move response has missing or invalid move label")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        raise ValueError("Slow move response confidence must be a finite number")
    conf_f = float(conf)
    if not math.isfinite(conf_f) or not (0.0 <= conf_f <= 1.0):
        raise ValueError("Slow move response confidence out of [0.0, 1.0]")
    return move, conf_f


@dataclass(frozen=True)
class _SentenceRecord:
    node_id: str
    document_id: str
    label: str
    text: str


def _load_held_out_sentences(
    distill_dir: Path,
    *,
    public_jsonl: Path | None,
    held_out_seed: int,
    held_out_fraction: float,
) -> tuple[list[_SentenceRecord], int, int]:
    """Load public OOD-01 held-out sentences and return (records, total_docs, held_out_docs)."""
    node_to_doc: dict[str, str] = {}
    inline_texts: dict[str, str] = {}
    all_docs: set[str] = set()

    with (distill_dir / "documents.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            did = row["document_id"]
            node_to_doc[nid] = did
            all_docs.add(did)
            if isinstance(row.get("text"), str) and row["text"].strip():
                inline_texts[nid] = row["text"].strip()

    held_out_docs = {
        did for did in all_docs if _held_out(did, held_out_seed, held_out_fraction)
    }

    node_to_label: dict[str, str] = {}
    with (distill_dir / "labels.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row["node_id"]
            if node_to_doc.get(nid) in held_out_docs:
                node_to_label[nid] = row["label"]

    node_to_text: dict[str, str] = {
        nid: inline_texts[nid] for nid in node_to_label if nid in inline_texts
    }
    if len(node_to_text) < len(node_to_label):
        from analysis.live_distill import load_public_sentences

        effective_public = (
            public_jsonl if public_jsonl is not None else DEFAULT_PUBLIC_JSONL
        )
        pub_sents, _ = load_public_sentences(effective_public)
        for ps in pub_sents:
            if ps.node_id in node_to_label:
                node_to_text[ps.node_id] = ps.text

    records: list[_SentenceRecord] = []
    for nid in sorted(node_to_label):
        text = node_to_text.get(nid, "").strip()
        if not text:
            continue
        records.append(
            _SentenceRecord(
                node_id=nid,
                document_id=node_to_doc[nid],
                label=node_to_label[nid],
                text=text,
            )
        )
    return records, len(all_docs), len(held_out_docs)


def _stream_verify_vector_ids(distill_dir: Path, target_ids: set[str]) -> None:
    """Stream vectors.jsonl to verify every selected node_id has a vector."""
    found: set[str] = set()
    with (distill_dir / "vectors.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            nid = row.get("node_id")
            if nid in target_ids:
                found.add(nid)
                if len(found) == len(target_ids):
                    return
    missing = target_ids - found
    if missing:
        raise ValueError(
            f"Missing {len(missing)} selected original node_ids in {distill_dir / 'vectors.jsonl'}"
        )


def _select_stratified_originals(
    records: Sequence[_SentenceRecord],
    *,
    n_originals: int,
    seed: int,
) -> list[_SentenceRecord]:
    """Deterministically select n_originals held-out sentences stratified across D-161 moves."""
    if n_originals < 1:
        raise ValueError("n_originals must be >= 1")
    rng = random.Random(seed)
    by_move: dict[str, list[_SentenceRecord]] = {}
    for rec in records:
        by_move.setdefault(rec.label, []).append(rec)

    moves_sorted = [m for m in D161_ROLES if m in by_move]
    for extra in sorted(set(by_move) - set(moves_sorted)):
        moves_sorted.append(extra)

    # Prefer medium-length sentences (12-45 word tokens) first, then others
    for move in moves_sorted:
        pool = sorted(by_move[move], key=lambda r: (r.document_id, r.node_id))
        medium = [r for r in pool if 12 <= len(_TOKEN_RE.findall(r.text.lower())) <= 45]
        other = [r for r in pool if r not in medium]
        rng.shuffle(medium)
        rng.shuffle(other)
        by_move[move] = medium + other

    selected: list[_SentenceRecord] = []
    used_ids: set[str] = set()
    cursor = 0
    stalls = 0
    while len(selected) < n_originals and stalls < len(moves_sorted) * 2:
        move = moves_sorted[cursor % len(moves_sorted)]
        cursor += 1
        picked: _SentenceRecord | None = None
        for rec in by_move[move]:
            if rec.node_id not in used_ids:
                picked = rec
                break
        if picked is None:
            stalls += 1
            continue
        stalls = 0
        used_ids.add(picked.node_id)
        selected.append(picked)

    if len(selected) < n_originals:
        raise ValueError(
            f"Could only select {len(selected)} held-out sentences (requested {n_originals})"
        )
    return selected


def _pick_shifted_target(original_move: str, index: int) -> str:
    """Deterministically pick a distinct substantive D-161 target move."""
    candidates = [r for r in _SUBSTANTIVE_ROLES if r != original_move]
    return candidates[index % len(candidates)]


def run_generate(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str | None = None,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    n_originals: int = 15,
    seed: int = 42,
    held_out_seed: int = 0,
    held_out_fraction: float = 0.2,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    lease_id: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Generate 15 same-move + 15 shifted-move same-doc rewrites via local llama-swap."""
    resolved_distill = validate_distill_dir(distill_dir)
    resolved_out = validate_safe_out_dir(out_dir)
    validated_url = validate_gateway_url(base_url)
    pub_path = Path(public_jsonl) if public_jsonl is not None else None
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model_id = model.strip()
    effective_lease = (
        lease_id.strip()
        if isinstance(lease_id, str) and lease_id.strip()
        else os.environ.get("GQ_LEASE_ID", "").strip()
    )

    records, total_docs, held_out_docs = _load_held_out_sentences(
        resolved_distill,
        public_jsonl=pub_path,
        held_out_seed=held_out_seed,
        held_out_fraction=held_out_fraction,
    )
    originals = _select_stratified_originals(records, n_originals=n_originals, seed=seed)
    _stream_verify_vector_ids(resolved_distill, {r.node_id for r in originals})

    client = build_local_llm_client(
        base_url=validated_url,
        model=model_id,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )

    rewrites: list[dict[str, Any]] = []
    gen_ms_list: list[float] = []
    retries_used = 0
    same_jaccards: list[float] = []
    shifted_jaccards: list[float] = []
    non_verbatim_ok_count = 0

    def _generate_one(
        *,
        orig: _SentenceRecord,
        condition: str,
        target_move: str,
        pair_idx: int,
    ) -> dict[str, Any]:
        nonlocal retries_used, non_verbatim_ok_count
        last_candidate = ""
        last_jac = 1.0
        last_ok = False
        last_reason = "not_run"
        attempts = 0

        for attempt in range(2):
            attempts = attempt + 1
            if attempt > 0:
                retries_used += 1
            if condition == "same_move":
                prompt = render_same_move_rewrite_prompt(
                    orig.text, orig.label, retry=(attempt > 0)
                )
            else:
                prompt = render_shifted_move_rewrite_prompt(
                    orig.text, orig.label, target_move, retry=(attempt > 0)
                )
            sampling = SamplingParams(
                seed=seed + pair_idx * 10 + attempt,
                temperature=0.2 if attempt == 0 else 0.5,
                top_p=0.95,
                max_tokens=512,
            )
            t0 = time.perf_counter()
            raw = client.complete(prompt, sampling)
            gen_ms_list.append((time.perf_counter() - t0) * 1000.0)
            try:
                cand = parse_rewrite_response(raw)
            except ValueError:
                last_reason = "parse_error"
                continue
            ok, jac, reason = check_non_verbatim_rewrite(
                orig.text, cand, max_jaccard=max_jaccard
            )
            last_candidate = cand
            last_jac = jac
            last_ok = ok
            last_reason = reason
            if ok:
                break

        if not last_candidate:
            raise RuntimeError(
                f"Failed to generate valid rewrite for {orig.node_id} ({condition}): {last_reason}"
            )
        if last_ok:
            non_verbatim_ok_count += 1
        if condition == "same_move":
            same_jaccards.append(last_jac)
        else:
            shifted_jaccards.append(last_jac)

        prefix = "same" if condition == "same_move" else "shifted"
        return {
            "pair_id": f"{prefix}-{pair_idx:02d}",
            "condition": condition,
            "expected_preserved": condition == "same_move",
            "original_node_id": orig.node_id,
            "document_id": orig.document_id,
            "intended_move": orig.label,
            "target_move": target_move,
            "original_text": orig.text,
            "candidate_text": last_candidate,
            "token_jaccard": round(last_jac, 6),
            "non_verbatim_ok": last_ok,
            "non_verbatim_reason": last_reason,
            "attempts": attempts,
        }

    for idx, orig in enumerate(originals, start=1):
        rewrites.append(
            _generate_one(
                orig=orig,
                condition="same_move",
                target_move=orig.label,
                pair_idx=idx,
            )
        )
        shifted_target = _pick_shifted_target(orig.label, idx - 1)
        rewrites.append(
            _generate_one(
                orig=orig,
                condition="shifted_move",
                target_move=shifted_target,
                pair_idx=idx,
            )
        )

    rewrites_path = resolved_out / "rewrites.jsonl"
    rewrites_sha256 = write_jsonl_atomic(rewrites_path, rewrites)

    orig_dist = Counter(r.label for r in originals)
    shifted_target_dist = Counter(
        row["target_move"] for row in rewrites if row["condition"] == "shifted_move"
    )

    meta: dict[str, Any] = {
        "schema": "vf01-same-doc-rewrite-generate/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "lease_id": effective_lease,
        "model": model_id,
        "base_url": validated_url,
        "distill_dir": str(resolved_distill),
        "total_documents": total_docs,
        "held_out_documents": held_out_docs,
        "held_out_sentences": len(records),
        "n_originals": len(originals),
        "n_same_move": sum(1 for r in rewrites if r["condition"] == "same_move"),
        "n_shifted_move": sum(1 for r in rewrites if r["condition"] == "shifted_move"),
        "total_pairs": len(rewrites),
        "max_jaccard_threshold": max_jaccard,
        "non_verbatim_ok_count": non_verbatim_ok_count,
        "retries_used": retries_used,
        "original_move_distribution": dict(sorted(orig_dist.items())),
        "shifted_target_move_distribution": dict(sorted(shifted_target_dist.items())),
        "lexical_jaccard": {
            "same_move": summarize_distribution(same_jaccards),
            "shifted_move": summarize_distribution(shifted_jaccards),
            "all": summarize_distribution(same_jaccards + shifted_jaccards),
        },
        "latency_ms": summarize_distribution(gen_ms_list),
        "rewrites_path": str(rewrites_path),
        "rewrites_sha256": rewrites_sha256,
    }
    meta_path = resolved_out / "generate_meta.json"
    meta_sha256 = write_json_atomic(meta_path, meta)
    return {**meta, "meta_path": str(meta_path), "meta_sha256": meta_sha256}


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_length: int = 512,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import GPU BGE-M3 CLS+L2 sentence embedding (offline, local_files_only=True)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}; expected 'bf16' or 'fp32'")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for _embed_bge_m3_cuda")

    device = torch.device("cuda")
    card_name = torch.cuda.get_device_name(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, local_files_only=True)
    model = model.to(device)
    model.eval()
    t_load = time.perf_counter() - t0

    use_bf16 = precision == "bf16"
    vectors: list[list[float]] = []
    t_infer_start = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = list(texts[start : start + batch_size])
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(device, non_blocking=True) for k, v in encoded.items()}
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with cast_ctx:
                outputs = model(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0].float()
            norm_emb = F.normalize(cls_emb, p=2, dim=-1)
            vectors.extend(norm_emb.cpu().tolist())

    torch.cuda.synchronize(device)
    t_infer = time.perf_counter() - t_infer_start
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**2), 2)

    del model, tokenizer
    torch.cuda.empty_cache()

    dim = len(vectors[0]) if vectors else 0
    return vectors, {
        "model_id": model_id,
        "dim": dim,
        "precision": precision,
        "device": str(device),
        "card": card_name,
        "load_s": round(t_load, 4),
        "infer_s": round(t_infer, 4),
        "peak_vram_mb": peak_vram_mb,
        "batch_size": batch_size,
    }


def _load_rewrites(out_dir: Path) -> list[dict[str, Any]]:
    rewrites_path = out_dir / "rewrites.jsonl"
    if not rewrites_path.is_file():
        raise ValueError(f"rewrites.jsonl not found in {out_dir}; run `generate` first")
    rows: list[dict[str, Any]] = []
    with rewrites_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    if not rows:
        raise ValueError(f"rewrites.jsonl is empty: {rewrites_path}")
    return rows


def run_embed(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 32,
    max_length: int = 512,
    lease_id: str | None = None,
    embed_fn: Callable[..., tuple[list[list[float]], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Embed original sentences and generated rewrite candidates with BAAI/bge-m3."""
    resolved_out = validate_safe_out_dir(out_dir)
    rows = _load_rewrites(resolved_out)
    effective_lease = (
        lease_id.strip()
        if isinstance(lease_id, str) and lease_id.strip()
        else os.environ.get("GQ_LEASE_ID", "").strip()
    )

    orig_ordered: list[tuple[str, str]] = []
    seen_orig: set[str] = set()
    for row in rows:
        oid = row["original_node_id"]
        if oid not in seen_orig:
            seen_orig.add(oid)
            orig_ordered.append((oid, row["original_text"]))

    cand_ordered: list[tuple[str, str]] = [
        (row["pair_id"], row["candidate_text"]) for row in rows
    ]

    all_texts = [t for _, t in orig_ordered] + [t for _, t in cand_ordered]
    fn = embed_fn if embed_fn is not None else _embed_bge_m3_cuda
    vectors, gpu_stats = fn(
        all_texts,
        model_id=model_id,
        precision=precision,
        batch_size=batch_size,
        max_length=max_length,
    )
    if len(vectors) != len(all_texts):
        raise RuntimeError(
            f"Embedder returned {len(vectors)} vectors for {len(all_texts)} texts"
        )

    orig_vecs: dict[str, list[float]] = {}
    cand_vecs: dict[str, list[float]] = {}
    records: list[dict[str, Any]] = []

    for idx, (oid, _txt) in enumerate(orig_ordered):
        vec = vectors[idx]
        orig_vecs[oid] = vec
        records.append({"kind": "original", "id": oid, "vector": vec})

    offset = len(orig_ordered)
    for idx, (pid, _txt) in enumerate(cand_ordered):
        vec = vectors[offset + idx]
        cand_vecs[pid] = vec
        records.append({"kind": "candidate", "id": pid, "vector": vec})

    same_cos: list[float] = []
    shifted_cos: list[float] = []
    for row in rows:
        cos = _cosine_similarity(
            orig_vecs[row["original_node_id"]], cand_vecs[row["pair_id"]]
        )
        if row["condition"] == "same_move":
            same_cos.append(cos)
        else:
            shifted_cos.append(cos)

    vec_path = resolved_out / "rewrite_vectors.jsonl"
    vec_sha256 = write_jsonl_atomic(vec_path, records)

    meta: dict[str, Any] = {
        "schema": "vf01-same-doc-rewrite-embed/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "lease_id": effective_lease,
        "n_originals": len(orig_ordered),
        "n_candidates": len(cand_ordered),
        "total_embedded": len(records),
        "embedding": gpu_stats,
        "cosine_similarity": {
            "same_move": summarize_distribution(same_cos),
            "shifted_move": summarize_distribution(shifted_cos),
            "all": summarize_distribution(same_cos + shifted_cos),
        },
        "vectors_path": str(vec_path),
        "vectors_sha256": vec_sha256,
    }
    meta_path = resolved_out / "embed_meta.json"
    meta_sha256 = write_json_atomic(meta_path, meta)
    return {**meta, "meta_path": str(meta_path), "meta_sha256": meta_sha256}


def _load_rewrite_vectors(
    out_dir: Path,
) -> tuple[dict[str, tuple[float, ...]], dict[str, tuple[float, ...]]]:
    vec_path = out_dir / "rewrite_vectors.jsonl"
    if not vec_path.is_file():
        raise ValueError(
            f"rewrite_vectors.jsonl not found in {out_dir}; run `embed` first"
        )
    orig_vecs: dict[str, tuple[float, ...]] = {}
    cand_vecs: dict[str, tuple[float, ...]] = {}
    with vec_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            vec = tuple(float(x) for x in row["vector"])
            if row.get("kind") == "original":
                orig_vecs[row["id"]] = vec
            elif row.get("kind") == "candidate":
                cand_vecs[row["id"]] = vec
    return orig_vecs, cand_vecs


def _default_fast_predictor_factory(
    onnx_path: Path,
) -> Callable[[tuple[float, ...], str], MovePrediction]:
    """Lazily load OnnxClassifier (CPUExecutionProvider, intra_op_num_threads=1)."""
    from analysis.onnx_export import OnnxClassifier

    clf = OnnxClassifier.load(onnx_path, intra_op_num_threads=1)
    source_tag = f"onnx:{onnx_path.stem}"

    def _predict(vec: tuple[float, ...], _text: str) -> MovePrediction:
        lv = LevelVector(Level.SENTENCE, vec)
        label, conf, _probs = clf.predict_one(lv, level="sentence")
        return MovePrediction(
            move=label,
            confidence=float(conf),
            layer=LAYER_PROVISIONAL,
            source=source_tag,
        )

    return _predict


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_optional_json(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@dataclass(frozen=True)
class _PublicSection:
    section_id: str
    heading: str
    items: tuple[tuple[str, str, str], ...]  # (node_id, text, paragraph_id)


@dataclass(frozen=True)
class _OfflineSectionNode:
    """Lightweight SectionNode-compatible record used when section_scorer is injected."""

    node_id: str
    text: str
    paragraph_id: str | None = None
    level: str = "sentence"


def _stream_parent_sections(
    public_jsonl: Path | str,
    target_node_ids: set[str],
) -> dict[str, _PublicSection]:
    """Stream public.jsonl and retain ONLY parent sections matching target_node_ids."""
    if not target_node_ids:
        return {}
    resolved = validate_public_input_path(public_jsonl)
    seen_node_ids: set[str] = set()
    matched_sections: dict[str, _PublicSection] = {}

    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"{resolved}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{resolved}: line {lineno}: expected JSON object")

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing or empty 'doc' metadata")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden private marker {tok!r} in doc metadata"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing or empty 'use' metadata")
            if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'use' metadata value {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'source' metadata value {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            heading = str(row.get("heading", "")).strip()
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{resolved}: line {lineno}: 'paragraphs' must be a list")

            sec_items: list[tuple[str, str, str]] = []
            sec_matches: list[str] = []
            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{resolved}: line {lineno}: paragraph {p_idx} must be a JSON object"
                    )
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        raise ValueError(
                            f"{resolved}: line {lineno}: paragraph {p_idx} 'text' must be str"
                        )
                    para_sents = segment_sentences_deterministic(raw_text)

                para_id = f"p{p_idx:04d}"
                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    sec_items.append((node_id, sent_text, para_id))
                    if node_id in target_node_ids:
                        sec_matches.append(node_id)

            if sec_matches:
                sec_obj = _PublicSection(
                    section_id=f"{doc_id}__{section_id}",
                    heading=heading,
                    items=tuple(sec_items),
                )
                for nid in sec_matches:
                    matched_sections[nid] = sec_obj
                if len(matched_sections) == len(target_node_ids):
                    break

    missing = target_node_ids - set(matched_sections)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} original_node_id parent sections in {resolved}"
        )
    return matched_sections


def _extract_modernbert_pred(pred_obj: Any, node_id: str) -> tuple[str, float]:
    """Normalize BundlePrediction / MovePrediction / Mapping into (move, confidence)."""
    if pred_obj is None:
        raise RuntimeError(f"ModernBERT scorer returned no prediction for {node_id!r}")
    if hasattr(pred_obj, "role_label") and hasattr(pred_obj, "role_confidence"):
        move = str(pred_obj.role_label)
        conf = float(pred_obj.role_confidence)
    elif hasattr(pred_obj, "move") and hasattr(pred_obj, "confidence"):
        move = str(pred_obj.move)
        conf = float(pred_obj.confidence)
    elif isinstance(pred_obj, Mapping):
        move = str(pred_obj.get("move", pred_obj.get("role_label", "")))
        raw_conf = pred_obj.get("confidence", pred_obj.get("role_confidence"))
        if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
            raise ValueError(f"Non-numeric confidence for {node_id!r}")
        conf = float(raw_conf)
    else:
        raise TypeError(f"Unsupported ModernBERT prediction object for {node_id!r}")

    if move not in D161_ROLES:
        raise ValueError(f"Invalid D-161 move {move!r} for {node_id!r}")
    if not math.isfinite(conf) or not (0.0 <= conf <= 1.0):
        raise ValueError(f"Confidence out of [0.0, 1.0] for {node_id!r}: {conf!r}")
    return move, conf


def _assert_no_prose_keys(obj: Any, *, context: str = "payload") -> None:
    """Recursively verify that no prose/text keys appear in a counts-only JSON payload."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_low = str(k).strip().lower()
            if key_low in _FORBIDDEN_PROSE_KEYS:
                raise ValueError(f"Refused forbidden prose key {k!r} in {context}")
            _assert_no_prose_keys(v, context=context)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_prose_keys(item, context=context)


def run_score_modernbert(
    *,
    rewrites_dir: Path | str = DEFAULT_OUT_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    operating_point: str = "strict_5pct",
    out_dir: Path | str = DEFAULT_OUT_DIR / "modernbert",
    lease_id: str | None = None,
    section_scorer: Any | None = None,
) -> dict[str, Any]:
    """Score same-doc rewrites with ModernBertFastPathScorer (in_section vs standalone)."""
    if device not in ("cuda", "cpu"):
        raise ValueError(f"device must be 'cuda' or 'cpu', got {device!r}")

    resolved_rewrites = Path(rewrites_dir).resolve()
    bad_rw = _has_forbidden_path_token(resolved_rewrites)
    if bad_rw is not None:
        raise ValueError(
            f"Refused rewrites_dir {rewrites_dir}: contains forbidden private token {bad_rw!r}"
        )
    resolved_out = validate_safe_out_dir(out_dir)
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_hf = Path(hf_model_dir).resolve()
    bad_hf = _has_forbidden_path_token(resolved_hf)
    if bad_hf is not None:
        raise ValueError(
            f"Refused hf_model_dir {hf_model_dir}: contains forbidden private token {bad_hf!r}"
        )

    effective_lease = (
        lease_id.strip()
        if isinstance(lease_id, str) and lease_id.strip()
        else os.environ.get("GQ_LEASE_ID", "").strip()
    )

    rows = _load_rewrites(resolved_rewrites)
    target_node_ids = {str(r["original_node_id"]) for r in rows}
    parent_sections = _stream_parent_sections(resolved_public, target_node_ids)

    torch_mod: Any | None = None
    gpu_stats: dict[str, Any] = {
        "device": device,
        "precision": "bf16" if device == "cuda" else "fp32",
        "card": "injected" if section_scorer is not None else "cpu",
        "model_load_seconds": 0.0,
        "peak_vram_mb": 0.0,
    }
    model_version = "injected-section-scorer"

    if section_scorer is not None:
        node_cls: Any = _OfflineSectionNode
        if hasattr(section_scorer, "score_section") and callable(
            section_scorer.score_section
        ):
            score_fn = section_scorer.score_section
            model_version = str(
                getattr(section_scorer, "model_version", model_version)
            )
        elif callable(section_scorer):
            score_fn = section_scorer
        else:
            raise TypeError(
                "section_scorer must be callable or expose score_section(...)"
            )
    else:
        # Lazy import inside function body to preserve strict I9 isolation.
        from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

        node_cls = SectionNode
        if not resolved_hf.is_dir():
            raise ValueError(f"hf_model_dir does not exist: {resolved_hf}")
        if device == "cuda":
            import torch as _torch

            torch_mod = _torch
            if not torch_mod.cuda.is_available():
                raise RuntimeError("CUDA requested for score-modernbert but unavailable")
            torch_mod.cuda.empty_cache()
            torch_mod.cuda.reset_peak_memory_stats()

        scorer = ModernBertFastPathScorer(
            resolved_hf,
            device=device,
            operating_point=operating_point,
            warmup_passes=2,
        )
        score_fn = scorer.score_section
        model_version = scorer.model_version
        gpu_stats["device"] = scorer.device
        gpu_stats["precision"] = scorer.precision
        gpu_stats["model_load_seconds"] = scorer.model_load_seconds
        if torch_mod is not None:
            gpu_stats["card"] = str(torch_mod.cuda.get_device_name(0))

    scores: list[dict[str, Any]] = []
    in_sec_ms_list: list[float] = []
    standalone_ms_list: list[float] = []
    section_lengths: list[float] = []

    expected_flags: list[bool] = []
    in_sec_preserved_flags: list[bool] = []
    standalone_preserved_flags: list[bool] = []
    in_sec_target_exact = 0
    standalone_target_exact = 0

    for row in rows:
        pair_id = str(row["pair_id"])
        orig_nid = str(row["original_node_id"])
        cand_text = str(row["candidate_text"])
        intended_move = str(row["intended_move"])
        target_move = str(row["target_move"])
        expected_preserved = bool(row["expected_preserved"])

        parent_sec = parent_sections[orig_nid]
        section_lengths.append(float(len(parent_sec.items)))

        # 1. Primary arm: substitute candidate_text into original_node_id slot inside parent section
        in_sec_nodes = [
            node_cls(
                node_id=nid,
                text=cand_text if nid == orig_nid else txt,
                paragraph_id=pid,
            )
            for nid, txt, pid in parent_sec.items
        ]
        if torch_mod is not None:
            torch_mod.cuda.synchronize()
        t0 = time.perf_counter()
        in_sec_preds = score_fn(
            parent_sec.section_id,
            in_sec_nodes,
            section_heading=parent_sec.heading,
            dirty_node_ids=(orig_nid,),
            live=False,
        )
        if torch_mod is not None:
            torch_mod.cuda.synchronize()
        in_ms = (time.perf_counter() - t0) * 1000.0
        in_move, in_conf = _extract_modernbert_pred(in_sec_preds.get(orig_nid), orig_nid)
        in_sec_ms_list.append(in_ms)

        # 2. Context ablation arm: standalone 1-sentence SectionNode containing only candidate_text
        standalone_nodes = [
            node_cls(
                node_id=orig_nid,
                text=cand_text,
                paragraph_id="p0000",
            )
        ]
        if torch_mod is not None:
            torch_mod.cuda.synchronize()
        t1 = time.perf_counter()
        standalone_preds = score_fn(
            f"standalone__{pair_id}",
            standalone_nodes,
            section_heading="",
            dirty_node_ids=(orig_nid,),
            live=False,
        )
        if torch_mod is not None:
            torch_mod.cuda.synchronize()
        st_ms = (time.perf_counter() - t1) * 1000.0
        st_move, st_conf = _extract_modernbert_pred(
            standalone_preds.get(orig_nid), orig_nid
        )
        standalone_ms_list.append(st_ms)

        expected_flags.append(expected_preserved)
        in_sec_preserved_flags.append(in_move == intended_move)
        standalone_preserved_flags.append(st_move == intended_move)
        if in_move == target_move:
            in_sec_target_exact += 1
        if st_move == target_move:
            standalone_target_exact += 1

        scores.append(
            {
                "pair_id": pair_id,
                "original_node_id": orig_nid,
                "condition": str(row["condition"]),
                "intended_move": intended_move,
                "target_move": target_move,
                "expected_preserved": expected_preserved,
                "in_section": {
                    "move": in_move,
                    "confidence": round(in_conf, 6),
                    "latency_ms": round(in_ms, 4),
                },
                "standalone": {
                    "move": st_move,
                    "confidence": round(st_conf, 6),
                    "latency_ms": round(st_ms, 4),
                },
            }
        )

    if torch_mod is not None:
        torch_mod.cuda.synchronize()
        gpu_stats["peak_vram_mb"] = round(
            float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2), 2
        )

    in_sec_metrics = _binary_metrics(expected_flags, in_sec_preserved_flags)
    in_sec_metrics["target_move_exact_match_count"] = in_sec_target_exact
    in_sec_metrics["target_move_exact_match_rate"] = (
        round(in_sec_target_exact / len(rows), 6) if rows else 0.0
    )

    standalone_metrics = _binary_metrics(expected_flags, standalone_preserved_flags)
    standalone_metrics["target_move_exact_match_count"] = standalone_target_exact
    standalone_metrics["target_move_exact_match_rate"] = (
        round(standalone_target_exact / len(rows), 6) if rows else 0.0
    )

    payload: dict[str, Any] = {
        "schema": "vf01-same-doc-rewrite-modernbert-scores/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "gq_lease_id": effective_lease,
        "config": {
            "rewrites_dir": str(resolved_rewrites),
            "public_jsonl": str(resolved_public),
            "hf_model_dir": str(resolved_hf),
            "device": gpu_stats["device"],
            "precision": gpu_stats["precision"],
            "operating_point": operating_point,
            "model_version": model_version,
        },
        "gpu_stats": gpu_stats,
        "section_stats": {
            "unique_originals": len(target_node_ids),
            "total_pairs": len(scores),
            "section_sentence_counts": summarize_distribution(section_lengths),
        },
        "latency_ms": {
            "in_section": summarize_distribution(in_sec_ms_list),
            "standalone": summarize_distribution(standalone_ms_list),
        },
        "fast_preservation_preview": {
            "in_section": in_sec_metrics,
            "standalone": standalone_metrics,
        },
        "scores": scores,
    }
    _assert_no_prose_keys(payload, context="modernbert_fast_scores.json")

    scores_path = resolved_out / "modernbert_fast_scores.json"
    scores_sha256 = write_json_atomic(scores_path, payload)
    return {
        **payload,
        "output": {
            "scores_path": str(scores_path),
            "scores_sha256": scores_sha256,
        },
    }


def _validate_fast_scores_json(
    fast_scores_json: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    """Validate modernbert_fast_scores.json: exact pair_id alignment, finite confidence, zero prose."""
    resolved = Path(fast_scores_json).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused fast_scores_json {fast_scores_json}: contains forbidden private token {bad_tok!r}"
        )
    if not resolved.is_file():
        raise ValueError(f"fast_scores_json does not exist: {resolved}")

    raw_bytes = resolved.read_bytes()
    scores_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(
            raw_bytes.decode("utf-8"), parse_constant=_reject_json_constant
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid JSON in fast_scores_json: {exc}") from None
    if not isinstance(payload, dict):
        raise ValueError("fast_scores_json must be a JSON object")

    _assert_no_prose_keys(payload, context="fast_scores_json")

    raw_scores = payload.get("scores")
    if not isinstance(raw_scores, list) or not raw_scores:
        raise ValueError("fast_scores_json missing non-empty 'scores' list")

    expected_pair_ids = [str(r["pair_id"]) for r in rows]
    by_pair_id: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw_scores):
        if not isinstance(entry, dict):
            raise ValueError(f"fast_scores_json scores[{idx}] must be a JSON object")
        pid = entry.get("pair_id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"fast_scores_json scores[{idx}] missing valid pair_id")
        if pid in by_pair_id:
            raise ValueError(f"Duplicate pair_id {pid!r} in fast_scores_json")

        for arm in ("in_section", "standalone"):
            arm_obj = entry.get(arm)
            if not isinstance(arm_obj, dict):
                raise ValueError(
                    f"fast_scores_json scores[{idx}] ({pid}) missing {arm!r} object"
                )
            move = arm_obj.get("move")
            if not isinstance(move, str) or move not in D161_ROLES:
                raise ValueError(
                    f"fast_scores_json {pid}.{arm} has invalid move {move!r}"
                )
            conf = arm_obj.get("confidence")
            if (
                isinstance(conf, bool)
                or not isinstance(conf, (int, float))
                or not math.isfinite(float(conf))
                or not (0.0 <= float(conf) <= 1.0)
            ):
                raise ValueError(
                    f"fast_scores_json {pid}.{arm} confidence out of [0.0, 1.0]: {conf!r}"
                )
            lat = arm_obj.get("latency_ms", 0.0)
            if (
                isinstance(lat, bool)
                or not isinstance(lat, (int, float))
                or not math.isfinite(float(lat))
                or float(lat) < 0.0
            ):
                raise ValueError(
                    f"fast_scores_json {pid}.{arm} invalid latency_ms: {lat!r}"
                )
        by_pair_id[pid] = entry

    expected_set = set(expected_pair_ids)
    actual_set = set(by_pair_id)
    if expected_set != actual_set:
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        raise ValueError(
            f"pair_id mismatch between rewrites.jsonl and fast_scores_json "
            f"(missing={missing[:5]}, extra={extra[:5]})"
        )
    return payload, by_pair_id, scores_sha256


def _run_vf07_vf09_rerank_check(
    evaluated_pairs: Sequence[tuple[dict[str, Any], MovePreservationResult]],
    *,
    results_dir: Path,
) -> dict[str, Any]:
    """Exercise VF-07 build_full_panel, VF-08 filter_candidates, and VF-09 rerank_filtered."""
    preserved_items = [item for item in evaluated_pairs if item[1].preserved]
    not_preserved_items = [item for item in evaluated_pairs if not item[1].preserved]
    group_items: list[tuple[dict[str, Any], MovePreservationResult]] = []
    group_items.extend(not_preserved_items[:2])
    group_items.extend(preserved_items[:2])
    if not group_items:
        group_items = list(evaluated_pairs[:4])

    anchor_original = group_items[0][0]["original_text"]
    group_candidates: list[str] = []
    group_panels = []
    i6_panel_not_available = True

    for row, res in group_items:
        fast_pred = res.fast
        slow_pred = res.slow

        gated_panel = build_full_panel(
            anchor_original,
            row["candidate_text"],
            move_kwargs={
                "intended_move": row["intended_move"],
                "classifier_fn": lambda _t, _p=fast_pred: _p,
                "slow_confirm_fn": lambda _t, _m, _s=slow_pred: _s,
            },
            results_dir=results_dir,
            require_gate=True,
        )
        if gated_panel.entry(MOVE_AXIS).status != "not_available":
            i6_panel_not_available = False

        panel = build_full_panel(
            anchor_original,
            row["candidate_text"],
            move_kwargs={
                "intended_move": row["intended_move"],
                "classifier_fn": lambda _t, _p=fast_pred: _p,
                "slow_confirm_fn": lambda _t, _m, _s=slow_pred: _s,
            },
            results_dir=results_dir,
            require_gate=False,
        )
        group_candidates.append(row["candidate_text"])
        group_panels.append(panel)

    filtered = filter_candidates(
        group_candidates,
        group_panels,
        threshold=0.5,
        results_dir=results_dir,
    )
    reranked = rerank_filtered(filtered)

    seen_not_preserved = False
    preserved_before_not = True
    ranked_order_summary: list[dict[str, Any]] = []
    for item in reranked.visible:
        if item.move_preserved is False:
            seen_not_preserved = True
        elif item.move_preserved is True and seen_not_preserved:
            preserved_before_not = False
        entry_val = item.candidate.panel.entry(MOVE_AXIS).value or {}
        ranked_order_summary.append(
            {
                "rank": item.rank,
                "candidate_index": item.candidate.index,
                "move_preserved": item.move_preserved,
                "move_confidence": item.move_confidence,
                "layer": entry_val.get("layer"),
            }
        )

    return {
        "candidate_count": len(group_candidates),
        "ordering_kind": reranked.ordering_kind,
        "criteria": list(reranked.criteria),
        "g08_gate_active": filtered.gate_active,
        "hidden_count": reranked.hidden_count,
        "preserved_ranked_before_not_preserved": preserved_before_not,
        "i6_panel_move_axis_not_available": i6_panel_not_available,
        "ranked_order": ranked_order_summary,
    }


def _evaluate_modernbert_arm(
    *,
    arm_name: str,
    rows: Sequence[dict[str, Any]],
    scores_by_pair: Mapping[str, Mapping[str, Any]],
    slow_verdicts: Mapping[str, MovePrediction | None],
    slow_http_errors: int,
    slow_parse_errors: int,
    model_version: str,
    results_dir: Path,
) -> dict[str, Any]:
    """Run service/move_check.py (VF-01/LY-04/I6/VF-07/VF-08/VF-09) for one ModernBERT arm."""
    i6_all_not_available = True
    i6_fast_calls = 0
    i6_slow_calls = 0

    confirmed_count = 0
    provisional_fallback_count = 0
    layers_agree_count = 0
    same_agree_count = 0
    same_confirmed_count = 0
    shifted_agree_count = 0
    shifted_confirmed_count = 0
    confirmed_supersedes_ok = True
    no_blending_ok = True

    expected_flags: list[bool] = []
    fast_preserved_flags: list[bool] = []
    effective_preserved_flags: list[bool] = []
    confirmed_expected_flags: list[bool] = []
    confirmed_preserved_flags: list[bool] = []

    fast_target_exact = 0
    effective_target_exact = 0
    confirmed_target_exact = 0
    fast_ms_list: list[float] = []

    evaluated_pairs: list[tuple[dict[str, Any], MovePreservationResult]] = []

    for row in rows:
        pid = str(row["pair_id"])
        cand_text = str(row["candidate_text"])
        intended_move = str(row["intended_move"])
        target_move = str(row["target_move"])
        expected_preserved = bool(row["expected_preserved"])

        arm_entry = scores_by_pair[pid][arm_name]
        fast_ms_list.append(float(arm_entry.get("latency_ms", 0.0)))
        fast_pred = MovePrediction(
            move=str(arm_entry["move"]),
            confidence=float(arm_entry["confidence"]),
            layer=LAYER_PROVISIONAL,
            source=f"modernbert_hf:{arm_name}:{model_version}",
        )
        slow_pred = slow_verdicts[pid]

        def _gated_fast(_text: str, _fp: MovePrediction = fast_pred) -> MovePrediction:
            nonlocal i6_fast_calls
            i6_fast_calls += 1
            return _fp

        def _gated_slow(
            _text: str, _intended: str, _sp: MovePrediction | None = slow_pred
        ) -> MovePrediction | None:
            nonlocal i6_slow_calls
            i6_slow_calls += 1
            return _sp

        gated_entry = move_axis_entry(
            cand_text,
            intended_move=intended_move,
            classifier_fn=_gated_fast,
            slow_confirm_fn=_gated_slow,
            results_dir=results_dir,
            require_gate=True,
        )
        if gated_entry.status != "not_available":
            i6_all_not_available = False

        res = check_move_preservation(
            cand_text,
            intended_move=intended_move,
            classifier_fn=lambda _t, _fp=fast_pred: _fp,
            slow_confirm_fn=lambda _t, _m, _sp=slow_pred: _sp,
        )
        axis_entry = move_axis_entry(
            cand_text,
            intended_move=intended_move,
            classifier_fn=lambda _t, _fp=fast_pred: _fp,
            slow_confirm_fn=lambda _t, _m, _sp=slow_pred: _sp,
            results_dir=results_dir,
            require_gate=False,
        )
        if axis_entry.status != "ok" or axis_entry.axis != MOVE_AXIS:
            raise RuntimeError(
                f"move_axis_entry(require_gate=False) failed for arm {arm_name!r}"
            )

        if res.slow is not None:
            confirmed_count += 1
            if res.layer != LAYER_CONFIRMED or res.predicted_move != res.slow.move:
                confirmed_supersedes_ok = False
            if res.confidence != res.slow.confidence:
                no_blending_ok = False
            if row["condition"] == "same_move":
                same_confirmed_count += 1
                if res.layers_agree:
                    same_agree_count += 1
            else:
                shifted_confirmed_count += 1
                if res.layers_agree:
                    shifted_agree_count += 1
            if res.layers_agree:
                layers_agree_count += 1
            confirmed_expected_flags.append(expected_preserved)
            confirmed_preserved_flags.append(res.preserved)
            if res.slow.move == target_move:
                confirmed_target_exact += 1
        else:
            provisional_fallback_count += 1
            if res.layer != LAYER_PROVISIONAL or res.predicted_move != res.fast.move:
                confirmed_supersedes_ok = False
            if res.confidence != res.fast.confidence:
                no_blending_ok = False

        expected_flags.append(expected_preserved)
        fast_preserved_flags.append(res.fast.move == intended_move)
        effective_preserved_flags.append(res.preserved)
        if res.fast.move == target_move:
            fast_target_exact += 1
        if res.predicted_move == target_move:
            effective_target_exact += 1

        evaluated_pairs.append((row, res))

    fast_metrics = _binary_metrics(expected_flags, fast_preserved_flags)
    fast_metrics["target_move_exact_match_count"] = fast_target_exact
    fast_metrics["target_move_exact_match_rate"] = (
        round(fast_target_exact / len(rows), 6) if rows else 0.0
    )

    effective_metrics = _binary_metrics(expected_flags, effective_preserved_flags)
    effective_metrics["target_move_exact_match_count"] = effective_target_exact
    effective_metrics["target_move_exact_match_rate"] = (
        round(effective_target_exact / len(rows), 6) if rows else 0.0
    )

    confirmed_metrics = _binary_metrics(
        confirmed_expected_flags, confirmed_preserved_flags
    )
    confirmed_metrics["target_move_exact_match_count"] = confirmed_target_exact
    confirmed_metrics["target_move_exact_match_rate"] = (
        round(confirmed_target_exact / confirmed_count, 6) if confirmed_count else 0.0
    )

    rerank_summary = _run_vf07_vf09_rerank_check(
        evaluated_pairs, results_dir=results_dir
    )

    return {
        "arm": arm_name,
        "i6_gate_check": {
            "required_gates": list(REQUIRED_GATES),
            "checked_pairs": len(rows),
            "all_not_available": i6_all_not_available,
            "fast_calls_under_gate": i6_fast_calls,
            "slow_calls_under_gate": i6_slow_calls,
        },
        "ly04_reconciliation": {
            "total_pairs": len(rows),
            "confirmed_count": confirmed_count,
            "provisional_fallback_count": provisional_fallback_count,
            "slow_http_errors": slow_http_errors,
            "slow_parse_errors": slow_parse_errors,
            "layers_agree_count": layers_agree_count,
            "layers_agree_rate": (
                round(layers_agree_count / confirmed_count, 6)
                if confirmed_count
                else 0.0
            ),
            "same_move_layers_agree_rate": (
                round(same_agree_count / same_confirmed_count, 6)
                if same_confirmed_count
                else 0.0
            ),
            "shifted_move_layers_agree_rate": (
                round(shifted_agree_count / shifted_confirmed_count, 6)
                if shifted_confirmed_count
                else 0.0
            ),
            "confirmed_supersedes_provisional_verified": confirmed_supersedes_ok,
            "no_confidence_blending_verified": no_blending_ok,
        },
        "preservation_metrics": {
            "fast_only": fast_metrics,
            "confirmed_or_effective": effective_metrics,
            "confirmed_only_subset": confirmed_metrics,
        },
        "latency_ms": summarize_distribution(fast_ms_list),
        "vf07_vf09_panel_rerank": rerank_summary,
    }


def _run_evaluate_modernbert_hf(
    *,
    resolved_out: Path,
    resolved_rewrites: Path,
    fast_scores_json: Path | str,
    model_id: str,
    validated_url: str,
    seed: int,
    timeout_s: float,
    api_key: str | None,
    effective_lease: str,
    results_dir: Path,
    transport: Callable[[urllib.request.Request], Any] | None,
) -> dict[str, Any]:
    """Evaluate ModernBertFastPathScorer (in_section + standalone) paired against live slow LLM."""
    rows = _load_rewrites(resolved_rewrites)
    gen_meta = _load_optional_json(resolved_rewrites / "generate_meta.json")
    scores_payload, scores_by_pair, scores_sha256 = _validate_fast_scores_json(
        fast_scores_json, rows
    )
    model_version = str(
        scores_payload.get("config", {}).get("model_version", "modernbert-hf")
    )

    client = build_local_llm_client(
        base_url=validated_url,
        model=model_id,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    sampling = SamplingParams(
        seed=seed,
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
    )

    # Exactly ONE slow LLM call per rewrite, shared across in_section and standalone arms.
    slow_verdicts: dict[str, MovePrediction | None] = {}
    slow_ms_list: list[float] = []
    slow_http_errors = 0
    slow_parse_errors = 0
    same_jaccards: list[float] = []
    shifted_jaccards: list[float] = []

    for row in rows:
        pid = str(row["pair_id"])
        cand_text = str(row["candidate_text"])
        jac = float(
            row.get("token_jaccard", token_jaccard(str(row["original_text"]), cand_text))
        )
        if row["condition"] == "same_move":
            same_jaccards.append(jac)
        else:
            shifted_jaccards.append(jac)

        prompt = render_slow_move_prompt(cand_text)
        t0 = time.perf_counter()
        try:
            raw_response = client.complete(prompt, sampling)
        except Exception:
            slow_ms_list.append((time.perf_counter() - t0) * 1000.0)
            slow_http_errors += 1
            slow_verdicts[pid] = None
            continue
        slow_ms_list.append((time.perf_counter() - t0) * 1000.0)
        try:
            move_label, conf = parse_slow_move_response(raw_response)
        except ValueError:
            slow_parse_errors += 1
            slow_verdicts[pid] = None
            continue
        slow_verdicts[pid] = MovePrediction(
            move=move_label,
            confidence=conf,
            layer=LAYER_CONFIRMED,
            source=f"slow_llm:{model_id}",
        )

    in_sec_arm = _evaluate_modernbert_arm(
        arm_name="in_section",
        rows=rows,
        scores_by_pair=scores_by_pair,
        slow_verdicts=slow_verdicts,
        slow_http_errors=slow_http_errors,
        slow_parse_errors=slow_parse_errors,
        model_version=model_version,
        results_dir=results_dir,
    )
    standalone_arm = _evaluate_modernbert_arm(
        arm_name="standalone",
        rows=rows,
        scores_by_pair=scores_by_pair,
        slow_verdicts=slow_verdicts,
        slow_http_errors=slow_http_errors,
        slow_parse_errors=slow_parse_errors,
        model_version=model_version,
        results_dir=results_dir,
    )

    in_fast = in_sec_arm["preservation_metrics"]["fast_only"]
    st_fast = standalone_arm["preservation_metrics"]["fast_only"]
    ablation_delta = {
        "f1": round(in_fast["f1"] - st_fast["f1"], 6),
        "accuracy": round(in_fast["accuracy"] - st_fast["accuracy"], 6),
        "recall": round(in_fast["recall"] - st_fast["recall"], 6),
        "shifted_move_not_preserved_rate": round(
            in_fast["shifted_move_not_preserved_rate"]
            - st_fast["shifted_move_not_preserved_rate"],
            6,
        ),
        "target_move_exact_match_rate": round(
            in_fast["target_move_exact_match_rate"]
            - st_fast["target_move_exact_match_rate"],
            6,
        ),
        "layers_agree_rate": round(
            in_sec_arm["ly04_reconciliation"]["layers_agree_rate"]
            - standalone_arm["ly04_reconciliation"]["layers_agree_rate"],
            6,
        ),
    }

    non_verbatim_ok = sum(1 for r in rows if bool(r.get("non_verbatim_ok", False)))

    summary: dict[str, Any] = {
        "schema": "vf01-same-doc-rewrite-pilot-modernbert/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "leases": {
            "generate": str(gen_meta.get("lease_id", "")),
            "modernbert_score": str(scores_payload.get("gq_lease_id", "")),
            "evaluate": effective_lease,
        },
        "config": {
            "fast_classifier": "modernbert-hf",
            "rewrites_dir": str(resolved_rewrites),
            "fast_scores_json": str(Path(fast_scores_json).resolve()),
            "fast_scores_sha256": scores_sha256,
            "modernbert_model_version": model_version,
            "modernbert_gpu_stats": scores_payload.get("gpu_stats", {}),
            "model": model_id,
            "base_url": validated_url,
            "seed": seed,
            "generate_model": str(gen_meta.get("model", "")),
        },
        "rewrites_summary": {
            "total_pairs": len(rows),
            "same_move_pairs": sum(1 for r in rows if r["condition"] == "same_move"),
            "shifted_move_pairs": sum(
                1 for r in rows if r["condition"] == "shifted_move"
            ),
            "unique_originals": len({r["original_node_id"] for r in rows}),
            "unique_documents": len({r["document_id"] for r in rows}),
            "non_verbatim_ok_count": non_verbatim_ok,
            "lexical_jaccard": {
                "same_move": summarize_distribution(same_jaccards),
                "shifted_move": summarize_distribution(shifted_jaccards),
                "all": summarize_distribution(same_jaccards + shifted_jaccards),
            },
        },
        "i6_gate_check": {
            "required_gates": list(REQUIRED_GATES),
            "checked_pairs": len(rows),
            "all_not_available": (
                in_sec_arm["i6_gate_check"]["all_not_available"]
                and standalone_arm["i6_gate_check"]["all_not_available"]
            ),
            "fast_calls_under_gate": (
                in_sec_arm["i6_gate_check"]["fast_calls_under_gate"]
                + standalone_arm["i6_gate_check"]["fast_calls_under_gate"]
            ),
            "slow_calls_under_gate": (
                in_sec_arm["i6_gate_check"]["slow_calls_under_gate"]
                + standalone_arm["i6_gate_check"]["slow_calls_under_gate"]
            ),
        },
        "ly04_reconciliation": in_sec_arm["ly04_reconciliation"],
        "preservation_metrics": in_sec_arm["preservation_metrics"],
        "latency_ms": {
            "modernbert_in_section": in_sec_arm["latency_ms"],
            "modernbert_standalone": standalone_arm["latency_ms"],
            "slow_llm": summarize_distribution(slow_ms_list),
        },
        "vf07_vf09_panel_rerank": in_sec_arm["vf07_vf09_panel_rerank"],
        "arms": {
            "in_section": in_sec_arm,
            "standalone": standalone_arm,
        },
        "ablation_delta_in_section_minus_standalone": ablation_delta,
    }
    _assert_no_prose_keys(summary, context="summary.json")

    summary_path = resolved_out / "summary.json"
    summary_sha256 = write_json_atomic(summary_path, summary)
    return {
        **summary,
        "output": {
            "summary_path": str(summary_path),
            "summary_sha256": summary_sha256,
        },
    }


def run_evaluate(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    rewrites_dir: Path | str | None = None,
    fast_classifier: str = "onnx",
    fast_scores_json: Path | str | None = None,
    onnx_path: Path | str = DEFAULT_DISTILL_DIR / DEFAULT_ONNX_NAME,
    model: str,
    base_url: str = DEFAULT_GATEWAY_URL,
    seed: int = 42,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    api_key: str | None = None,
    lease_id: str | None = None,
    results_dir: Path = REPO_ROOT / "experiments" / "results",
    fast_predictor_factory: Callable[
        [Path], Callable[[tuple[float, ...], str], MovePrediction]
    ]
    | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate fast classifier (CPU ONNX or ModernBERT-HF) + slow local LLM via service/move_check.py."""
    if fast_classifier not in VALID_FAST_CLASSIFIERS:
        raise ValueError(
            f"Unsupported fast_classifier {fast_classifier!r}; expected one of {VALID_FAST_CLASSIFIERS}"
        )
    resolved_out = validate_safe_out_dir(out_dir)
    resolved_rewrites = (
        Path(rewrites_dir).resolve() if rewrites_dir is not None else resolved_out
    )
    bad_rw = _has_forbidden_path_token(resolved_rewrites)
    if bad_rw is not None:
        raise ValueError(
            f"Refused rewrites_dir {rewrites_dir}: contains forbidden private token {bad_rw!r}"
        )
    validated_url = validate_gateway_url(base_url)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model_id = model.strip()
    effective_lease = (
        lease_id.strip()
        if isinstance(lease_id, str) and lease_id.strip()
        else os.environ.get("GQ_LEASE_ID", "").strip()
    )

    if fast_classifier == "modernbert-hf":
        if fast_scores_json is None:
            raise ValueError(
                "--fast-scores-json is required when --fast-classifier modernbert-hf is selected"
            )
        return _run_evaluate_modernbert_hf(
            resolved_out=resolved_out,
            resolved_rewrites=resolved_rewrites,
            fast_scores_json=fast_scores_json,
            model_id=model_id,
            validated_url=validated_url,
            seed=seed,
            timeout_s=timeout_s,
            api_key=api_key,
            effective_lease=effective_lease,
            results_dir=results_dir,
            transport=transport,
        )

    resolved_onnx = validate_onnx_path(onnx_path)

    rows = _load_rewrites(resolved_rewrites)
    orig_vecs, cand_vecs = _load_rewrite_vectors(resolved_rewrites)
    gen_meta = _load_optional_json(resolved_rewrites / "generate_meta.json")
    embed_meta = _load_optional_json(resolved_rewrites / "embed_meta.json")

    missing_cands = [r["pair_id"] for r in rows if r["pair_id"] not in cand_vecs]
    if missing_cands:
        raise ValueError(
            f"Missing {len(missing_cands)} candidate vectors in rewrite_vectors.jsonl"
        )

    factory = (
        fast_predictor_factory
        if fast_predictor_factory is not None
        else _default_fast_predictor_factory
    )
    fast_predict = factory(resolved_onnx)
    client = build_local_llm_client(
        base_url=validated_url,
        model=model_id,
        timeout_s=timeout_s,
        api_key=api_key,
        transport=transport,
    )
    sampling = SamplingParams(
        seed=seed,
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
    )

    i6_all_not_available = True
    i6_fast_calls = 0
    i6_slow_calls = 0

    fast_ms_list: list[float] = []
    slow_ms_list: list[float] = []
    slow_http_errors = 0
    slow_parse_errors = 0

    confirmed_count = 0
    provisional_fallback_count = 0
    layers_agree_count = 0
    same_agree_count = 0
    same_confirmed_count = 0
    shifted_agree_count = 0
    shifted_confirmed_count = 0
    confirmed_supersedes_ok = True
    no_blending_ok = True

    expected_flags: list[bool] = []
    fast_preserved_flags: list[bool] = []
    effective_preserved_flags: list[bool] = []
    confirmed_expected_flags: list[bool] = []
    confirmed_preserved_flags: list[bool] = []

    fast_target_exact = 0
    effective_target_exact = 0
    confirmed_target_exact = 0

    same_jaccards: list[float] = []
    shifted_jaccards: list[float] = []
    same_cos: list[float] = []
    shifted_cos: list[float] = []

    evaluated_pairs: list[tuple[dict[str, Any], MovePreservationResult]] = []

    for row in rows:
        pid = row["pair_id"]
        cand_vec = cand_vecs[pid]
        cand_text = row["candidate_text"]
        intended_move = row["intended_move"]
        target_move = row["target_move"]
        expected_preserved = bool(row["expected_preserved"])

        jac = float(row.get("token_jaccard", token_jaccard(row["original_text"], cand_text)))
        if row["condition"] == "same_move":
            same_jaccards.append(jac)
        else:
            shifted_jaccards.append(jac)

        if row["original_node_id"] in orig_vecs:
            cos = _cosine_similarity(orig_vecs[row["original_node_id"]], cand_vec)
            if row["condition"] == "same_move":
                same_cos.append(cos)
            else:
                shifted_cos.append(cos)

        # 1. I6 check: move_axis_entry(require_gate=True) -> not_available with 0 calls
        def _gated_fast(_text: str) -> MovePrediction:
            nonlocal i6_fast_calls
            i6_fast_calls += 1
            return fast_predict(cand_vec, _text)

        def _gated_slow(_text: str, _intended: str) -> MovePrediction | None:
            nonlocal i6_slow_calls
            i6_slow_calls += 1
            return None

        gated_entry = move_axis_entry(
            cand_text,
            intended_move=intended_move,
            classifier_fn=_gated_fast,
            slow_confirm_fn=_gated_slow,
            results_dir=results_dir,
            require_gate=True,
        )
        if gated_entry.status != "not_available":
            i6_all_not_available = False

        # 2. Live fast + slow hooks
        cached_fast: list[MovePrediction] = []
        cached_slow: list[MovePrediction | None] = []

        def _live_fast(text: str) -> MovePrediction:
            if cached_fast:
                return cached_fast[0]
            t0 = time.perf_counter()
            pred = fast_predict(cand_vec, text)
            fast_ms_list.append((time.perf_counter() - t0) * 1000.0)
            cached_fast.append(pred)
            return pred

        def _live_slow(text: str, _intended: str) -> MovePrediction | None:
            nonlocal slow_http_errors, slow_parse_errors
            if cached_slow:
                return cached_slow[0]
            prompt = render_slow_move_prompt(text)
            t0 = time.perf_counter()
            try:
                raw_response = client.complete(prompt, sampling)
            except Exception:
                slow_ms_list.append((time.perf_counter() - t0) * 1000.0)
                slow_http_errors += 1
                cached_slow.append(None)
                return None
            slow_ms_list.append((time.perf_counter() - t0) * 1000.0)
            try:
                move_label, conf = parse_slow_move_response(raw_response)
            except ValueError:
                slow_parse_errors += 1
                cached_slow.append(None)
                return None
            pred = MovePrediction(
                move=move_label,
                confidence=conf,
                layer=LAYER_CONFIRMED,
                source=f"slow_llm:{model_id}",
            )
            cached_slow.append(pred)
            return pred

        res = check_move_preservation(
            cand_text,
            intended_move=intended_move,
            classifier_fn=_live_fast,
            slow_confirm_fn=_live_slow,
        )
        axis_entry = move_axis_entry(
            cand_text,
            intended_move=intended_move,
            classifier_fn=_live_fast,
            slow_confirm_fn=_live_slow,
            results_dir=results_dir,
            require_gate=False,
        )
        if axis_entry.status != "ok" or axis_entry.axis != MOVE_AXIS:
            raise RuntimeError(
                "move_axis_entry(require_gate=False) failed to emit Move preserved axis"
            )

        # LY-04 checks
        if res.slow is not None:
            confirmed_count += 1
            if res.layer != LAYER_CONFIRMED or res.predicted_move != res.slow.move:
                confirmed_supersedes_ok = False
            if res.confidence != res.slow.confidence:
                no_blending_ok = False
            if row["condition"] == "same_move":
                same_confirmed_count += 1
                if res.layers_agree:
                    same_agree_count += 1
            else:
                shifted_confirmed_count += 1
                if res.layers_agree:
                    shifted_agree_count += 1
            if res.layers_agree:
                layers_agree_count += 1
            confirmed_expected_flags.append(expected_preserved)
            confirmed_preserved_flags.append(res.preserved)
            if res.slow.move == target_move:
                confirmed_target_exact += 1
        else:
            provisional_fallback_count += 1
            if res.layer != LAYER_PROVISIONAL or res.predicted_move != res.fast.move:
                confirmed_supersedes_ok = False
            if res.confidence != res.fast.confidence:
                no_blending_ok = False

        expected_flags.append(expected_preserved)
        fast_preserved_flags.append(res.fast.move == intended_move)
        effective_preserved_flags.append(res.preserved)
        if res.fast.move == target_move:
            fast_target_exact += 1
        if res.predicted_move == target_move:
            effective_target_exact += 1

        evaluated_pairs.append((row, res))

    # 3. VF-07 (build_full_panel) + VF-08 (filter_candidates) + VF-09 (rerank_filtered)
    preserved_items = [item for item in evaluated_pairs if item[1].preserved]
    not_preserved_items = [item for item in evaluated_pairs if not item[1].preserved]
    group_items: list[tuple[dict[str, Any], MovePreservationResult]] = []
    group_items.extend(not_preserved_items[:2])
    group_items.extend(preserved_items[:2])
    if not group_items:
        group_items = evaluated_pairs[:4]

    anchor_original = group_items[0][0]["original_text"]
    group_candidates: list[str] = []
    group_panels = []
    i6_panel_not_available = True

    for row, res in group_items:
        fast_pred = res.fast
        slow_pred = res.slow

        gated_panel = build_full_panel(
            anchor_original,
            row["candidate_text"],
            move_kwargs={
                "intended_move": row["intended_move"],
                "classifier_fn": lambda _t, _p=fast_pred: _p,
                "slow_confirm_fn": lambda _t, _m, _s=slow_pred: _s,
            },
            results_dir=results_dir,
            require_gate=True,
        )
        if gated_panel.entry(MOVE_AXIS).status != "not_available":
            i6_panel_not_available = False

        panel = build_full_panel(
            anchor_original,
            row["candidate_text"],
            move_kwargs={
                "intended_move": row["intended_move"],
                "classifier_fn": lambda _t, _p=fast_pred: _p,
                "slow_confirm_fn": lambda _t, _m, _s=slow_pred: _s,
            },
            results_dir=results_dir,
            require_gate=False,
        )
        group_candidates.append(row["candidate_text"])
        group_panels.append(panel)

    filtered = filter_candidates(
        group_candidates,
        group_panels,
        threshold=0.5,
        results_dir=results_dir,
    )
    reranked = rerank_filtered(filtered)

    seen_not_preserved = False
    preserved_before_not = True
    ranked_order_summary: list[dict[str, Any]] = []
    for item in reranked.visible:
        if item.move_preserved is False:
            seen_not_preserved = True
        elif item.move_preserved is True and seen_not_preserved:
            preserved_before_not = False
        entry_val = item.candidate.panel.entry(MOVE_AXIS).value or {}
        ranked_order_summary.append(
            {
                "rank": item.rank,
                "candidate_index": item.candidate.index,
                "move_preserved": item.move_preserved,
                "move_confidence": item.move_confidence,
                "layer": entry_val.get("layer"),
            }
        )

    fast_metrics = _binary_metrics(expected_flags, fast_preserved_flags)
    fast_metrics["target_move_exact_match_count"] = fast_target_exact
    fast_metrics["target_move_exact_match_rate"] = (
        round(fast_target_exact / len(rows), 6) if rows else 0.0
    )

    effective_metrics = _binary_metrics(expected_flags, effective_preserved_flags)
    effective_metrics["target_move_exact_match_count"] = effective_target_exact
    effective_metrics["target_move_exact_match_rate"] = (
        round(effective_target_exact / len(rows), 6) if rows else 0.0
    )

    confirmed_metrics = _binary_metrics(confirmed_expected_flags, confirmed_preserved_flags)
    confirmed_metrics["target_move_exact_match_count"] = confirmed_target_exact
    confirmed_metrics["target_move_exact_match_rate"] = (
        round(confirmed_target_exact / confirmed_count, 6) if confirmed_count else 0.0
    )

    non_verbatim_ok = sum(1 for r in rows if bool(r.get("non_verbatim_ok", False)))

    summary: dict[str, Any] = {
        "schema": "vf01-same-doc-rewrite-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": BASIS_LABEL,
        "expert_count": 0,
        "cost_usd": 0.0,
        "is_gate_verdict": False,
        "leases": {
            "generate": str(gen_meta.get("lease_id", "")),
            "embed": str(embed_meta.get("lease_id", "")),
            "evaluate": effective_lease,
        },
        "config": {
            "onnx_path": str(resolved_onnx),
            "onnx_sha256": _file_sha256(resolved_onnx),
            "model": model_id,
            "base_url": validated_url,
            "seed": seed,
            "generate_model": str(gen_meta.get("model", "")),
            "embedding": embed_meta.get("embedding", {}),
        },
        "rewrites_summary": {
            "total_pairs": len(rows),
            "same_move_pairs": sum(1 for r in rows if r["condition"] == "same_move"),
            "shifted_move_pairs": sum(1 for r in rows if r["condition"] == "shifted_move"),
            "unique_originals": len({r["original_node_id"] for r in rows}),
            "unique_documents": len({r["document_id"] for r in rows}),
            "non_verbatim_ok_count": non_verbatim_ok,
            "lexical_jaccard": {
                "same_move": summarize_distribution(same_jaccards),
                "shifted_move": summarize_distribution(shifted_jaccards),
                "all": summarize_distribution(same_jaccards + shifted_jaccards),
            },
            "cosine_similarity": {
                "same_move": summarize_distribution(same_cos),
                "shifted_move": summarize_distribution(shifted_cos),
                "all": summarize_distribution(same_cos + shifted_cos),
            },
        },
        "i6_gate_check": {
            "required_gates": list(REQUIRED_GATES),
            "checked_pairs": len(rows),
            "all_not_available": i6_all_not_available,
            "fast_calls_under_gate": i6_fast_calls,
            "slow_calls_under_gate": i6_slow_calls,
        },
        "ly04_reconciliation": {
            "total_pairs": len(rows),
            "confirmed_count": confirmed_count,
            "provisional_fallback_count": provisional_fallback_count,
            "slow_http_errors": slow_http_errors,
            "slow_parse_errors": slow_parse_errors,
            "layers_agree_count": layers_agree_count,
            "layers_agree_rate": (
                round(layers_agree_count / confirmed_count, 6)
                if confirmed_count
                else 0.0
            ),
            "same_move_layers_agree_rate": (
                round(same_agree_count / same_confirmed_count, 6)
                if same_confirmed_count
                else 0.0
            ),
            "shifted_move_layers_agree_rate": (
                round(shifted_agree_count / shifted_confirmed_count, 6)
                if shifted_confirmed_count
                else 0.0
            ),
            "confirmed_supersedes_provisional_verified": confirmed_supersedes_ok,
            "no_confidence_blending_verified": no_blending_ok,
        },
        "preservation_metrics": {
            "fast_only": fast_metrics,
            "confirmed_or_effective": effective_metrics,
            "confirmed_only_subset": confirmed_metrics,
        },
        "latency_ms": {
            "fast_onnx": summarize_distribution(fast_ms_list),
            "slow_llm": summarize_distribution(slow_ms_list),
        },
        "vf07_vf09_panel_rerank": {
            "candidate_count": len(group_candidates),
            "ordering_kind": reranked.ordering_kind,
            "criteria": list(reranked.criteria),
            "g08_gate_active": filtered.gate_active,
            "hidden_count": reranked.hidden_count,
            "preserved_ranked_before_not_preserved": preserved_before_not,
            "i6_panel_move_axis_not_available": i6_panel_not_available,
            "ranked_order": ranked_order_summary,
        },
    }

    summary_path = resolved_out / "summary.json"
    summary_sha256 = write_json_atomic(summary_path, summary)
    return {
        **summary,
        "output": {
            "summary_path": str(summary_path),
            "summary_sha256": summary_sha256,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m service.live_move_rewrite_pilot",
        description="VF-01 same-doc rewrite move-preservation pilot (offline/local-only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen_p = sub.add_parser(
        "generate",
        help="Generate same-move and shifted-move rewrites via local llama-swap.",
    )
    gen_p.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    gen_p.add_argument("--public-jsonl", type=Path, default=None)
    gen_p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    gen_p.add_argument("--model", required=True, help="Local llama-swap model id ($GQ_MODEL).")
    gen_p.add_argument("--base-url", default=DEFAULT_GATEWAY_URL)
    gen_p.add_argument("--n-originals", type=int, default=15)
    gen_p.add_argument("--seed", type=int, default=42)
    gen_p.add_argument("--held-out-seed", type=int, default=0)
    gen_p.add_argument("--held-out-fraction", type=float, default=0.2)
    gen_p.add_argument("--max-jaccard", type=float, default=DEFAULT_MAX_JACCARD)
    gen_p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    gen_p.add_argument("--lease-id", default=None)

    emb_p = sub.add_parser(
        "embed",
        help="Embed originals and generated rewrites with local RTX 3090 BAAI/bge-m3.",
    )
    emb_p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    emb_p.add_argument("--model-id", default=DEFAULT_BGE_M3_MODEL_ID)
    emb_p.add_argument("--precision", default="bf16", choices=("bf16", "fp32"))
    emb_p.add_argument("--batch-size", type=int, default=32)
    emb_p.add_argument("--max-length", type=int, default=512)
    emb_p.add_argument("--lease-id", default=None)

    mb_p = sub.add_parser(
        "score-modernbert",
        help="Score same-doc rewrites with ModernBertFastPathScorer (in_section vs standalone).",
    )
    mb_p.add_argument("--rewrites-dir", type=Path, default=DEFAULT_OUT_DIR)
    mb_p.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    mb_p.add_argument("--hf-model-dir", type=Path, default=DEFAULT_HF_MODEL_DIR)
    mb_p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    mb_p.add_argument("--operating-point", default="strict_5pct")
    mb_p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "modernbert")
    mb_p.add_argument("--lease-id", default=None)

    ev_p = sub.add_parser(
        "evaluate",
        help="Evaluate fast classifier (CPU ONNX or ModernBERT-HF) + slow local LLM via service/move_check.py.",
    )
    ev_p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ev_p.add_argument("--rewrites-dir", type=Path, default=None)
    ev_p.add_argument(
        "--fast-classifier",
        default="onnx",
        choices=VALID_FAST_CLASSIFIERS,
    )
    ev_p.add_argument("--fast-scores-json", type=Path, default=None)
    ev_p.add_argument(
        "--onnx-path",
        type=Path,
        default=DEFAULT_DISTILL_DIR / DEFAULT_ONNX_NAME,
    )
    ev_p.add_argument("--model", required=True, help="Local llama-swap model id ($GQ_MODEL).")
    ev_p.add_argument("--base-url", default=DEFAULT_GATEWAY_URL)
    ev_p.add_argument("--seed", type=int, default=42)
    ev_p.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    ev_p.add_argument("--lease-id", default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "generate":
        result = run_generate(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out,
            model=args.model,
            base_url=args.base_url,
            n_originals=args.n_originals,
            seed=args.seed,
            held_out_seed=args.held_out_seed,
            held_out_fraction=args.held_out_fraction,
            max_jaccard=args.max_jaccard,
            timeout_s=args.timeout_s,
            lease_id=args.lease_id,
        )
    elif args.command == "embed":
        result = run_embed(
            out_dir=args.out,
            model_id=args.model_id,
            precision=args.precision,
            batch_size=args.batch_size,
            max_length=args.max_length,
            lease_id=args.lease_id,
        )
    elif args.command == "score-modernbert":
        result = run_score_modernbert(
            rewrites_dir=args.rewrites_dir,
            public_jsonl=args.public_jsonl,
            hf_model_dir=args.hf_model_dir,
            device=args.device,
            operating_point=args.operating_point,
            out_dir=args.out,
            lease_id=args.lease_id,
        )
    elif args.command == "evaluate":
        result = run_evaluate(
            out_dir=args.out,
            rewrites_dir=args.rewrites_dir,
            fast_classifier=args.fast_classifier,
            fast_scores_json=args.fast_scores_json,
            onnx_path=args.onnx_path,
            model=args.model,
            base_url=args.base_url,
            seed=args.seed,
            timeout_s=args.timeout_s,
            lease_id=args.lease_id,
        )
    else:
        return 1

    json.dump(result, sys.stdout, sort_keys=True, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
