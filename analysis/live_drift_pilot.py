"""DS-03 / DS-04 / LY-08 / LY-02 live local-LLM fast-vs-slow drift & retrain pilot.

Offline/local-only pilot that deterministically samples held-out public
open-license OOD-01 multi-sentence sections from ``output/distill-r313/`` and
``output/moves/mv136-r313/public.jsonl``, runs CPU ONNX fast-layer move
classifiers (``before`` bootstrap vs ``after`` candidate) on cached 1024-dim
``BAAI/bge-m3`` vectors, runs live local ``llama-swap`` slow-layer section
reviews (``$GQ_MODEL``), feeds before/after fast-vs-slow pairs into
``DisagreementMonitor`` (LY-08), evaluates adoption via ``analysis.retrain_gate``
(DS-03, D-170 ``reference_provenance="llm_built"``, ``expert_count=0``), and
emits a DS-04 ``DriftReport`` plus an atomic counts-only ``summary.json``.

Unwired in live editor/server orchestration by design until G-01/G-04 pass.

Invariants upheld:
- D-170: strictly ``reference_provenance="llm_built"``, ``expert_count=0``;
  ``"expert"`` label sources are refused.
- I2: sentence-level ``move`` signals and 1024-dim sentence vectors only.
- I4: every fast/slow ``Signal`` carries finite ``confidence`` in ``[0, 1]``,
  ``method_ref``, ``layer``, and ISO-8601 UTC ``computed_at``.
- I6: never mutates ``analysis.signals`` or default-OFF signal flags.
- I8 / D-197: counts-only output, zero raw text, zero banned words.
- I9: zero top-level ``numpy``/``onnxruntime``/``torch``/``transformers``
  imports (lazy-imported only inside ``load_onnx_fast_classifier``); loopback
  or RFC1918 LAN gateway only, proxies disabled, redirects refused, response
  bounded to 4 MiB, ``$0.00`` USD spend.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from analysis.disagreement_monitor import DisagreementMonitor
from analysis.live_slow_review import (
    D161_ROLES,
    parse_slow_review_response,
)
from analysis.retrain_gate import build_drift_report, evaluate_retrain
from analysis.signal_gates import default_flags
from analysis.signals import BANNED_WORDS, Signal, lint_non_directive_label
from analysis.training_set import _held_out, load_document_map

DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_BEFORE_ONNX = DEFAULT_DISTILL_DIR / "r313-logreg-bootstrap.onnx"
DEFAULT_AFTER_ONNX = DEFAULT_DISTILL_DIR / "r313-mlp-candidate.onnx"
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ds04-drift-pilot-r313")

DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_S = 90.0
DEFAULT_N_SECTIONS = 12
DEFAULT_MAX_SENTENCES_PER_SECTION = 8
DEFAULT_HELD_OUT_FRACTION = 0.2
DEFAULT_SPLIT_SEED = 0
DEFAULT_SAMPLE_SEED = 313

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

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
FORBIDDEN_USE_VALUES: frozenset[str] = frozenset(
    {"test_half", "private", "locked", "corpus"}
)
FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset(
    {"private", "corpus", "expert", "human"}
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PARA_TOKEN_RE = re.compile(r"__(p\d{4})__s\d{4}")

FastClassifierFn = Callable[[Sequence[float]], tuple[str, float]]


@dataclass(frozen=True)
class SectionFastPrediction:
    """One sentence prediction emitted by a section-context fast classifier."""

    node_id: str
    label: str
    confidence: float
    accepted: bool = True


@dataclass(frozen=True)
class SectionScorerResult:
    """Per-section output and telemetry from a section-context fast classifier."""

    predictions: Mapping[str, SectionFastPrediction]
    latency_ms: float
    peak_vram_mb: float | None = None


SectionFastClassifierFn = Callable[["SampledSection"], SectionScorerResult]


@dataclass(frozen=True)
class SampledSentence:
    """One sampled held-out public sentence with its cached 1024-dim vector."""

    node_id: str
    document_id: str
    section_id: str
    text: str
    content_hash: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class SampledSection:
    """One sampled held-out public multi-sentence section (2..max_sentences)."""

    document_id: str
    section_id: str
    sentences: tuple[SampledSentence, ...]


def _repo_roots() -> tuple[Path, ...]:
    roots: list[Path] = [Path(__file__).resolve().parents[1]]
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


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_public_input_path(path: str | Path, *, expect_dir: bool = False) -> Path:
    """Refuse any input path outside an output/ directory or containing private markers."""
    resolved = Path(path).resolve()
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


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside ``output/`` or private markers."""
    resolved = Path(path).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused output path {path}: contains forbidden private token {bad_tok!r}"
        )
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


def _read_local_llm_api_key(api_key: str | None = None) -> str:
    """Read optional LOCAL_LLM_API_KEY / LLAMASWAP_API_KEY without ever logging it."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    for env_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and not key.startswith("#"):
                    k = key.strip()
                    if k in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
                        cleaned = value.strip().strip("\"'")
                        if cleaned:
                            return cleaned
    return ""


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
    """POST a chat completion request to the local llama-swap gateway (I9 local-only)."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("timeout_s must be a positive finite number")
    if (
        isinstance(max_response_bytes, bool)
        or not isinstance(max_response_bytes, int)
        or max_response_bytes < 1
        or max_response_bytes > MAX_RESPONSE_BYTES
    ):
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
    resolved_key = _read_local_llm_api_key(api_key)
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


class LocalDriftGatewayClient:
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

    def __call__(self, prompt: str) -> str:
        return call_local_llm(
            prompt,
            base_url=self._base_url,
            model=self._model,
            api_key=self._api_key,
            timeout_s=self._timeout_s,
            max_response_bytes=self._max_response_bytes,
            transport=self._transport,
        )


def load_onnx_fast_classifier(
    onnx_path: str | Path,
    *,
    intra_op_num_threads: int = 1,
) -> FastClassifierFn:
    """Lazy-import ONNX Runtime classifier loader (CPUExecutionProvider only, I9)."""
    resolved = validate_public_input_path(onnx_path, expect_dir=False)
    from analysis.onnx_export import OnnxClassifier

    clf = OnnxClassifier.load(resolved, intra_op_num_threads=intra_op_num_threads)

    def _predict(vector: Sequence[float]) -> tuple[str, float]:
        label, conf, _probs = clf.predict_one(vector, level="sentence")
        return str(label), float(conf)

    return _predict


def _extract_paragraph_id(node_id: str) -> str | None:
    m = _PARA_TOKEN_RE.search(node_id)
    return m.group(1) if m else None


def load_modernbert_fast_classifier(
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    *,
    device: str = "cuda",
    operating_point: str = "strict_5pct",
) -> tuple[SectionFastClassifierFn, dict[str, Any]]:
    """Lazy-import ModernBertFastPathScorer + torch ONLY when invoked (I9)."""
    if device not in ("cuda", "cpu"):
        raise ValueError(f'device must be "cuda" or "cpu", got {device!r}')
    resolved = validate_public_input_path(hf_model_dir, expect_dir=True)

    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    torch_mod: Any = None
    if device == "cuda":
        import torch as torch_mod  # noqa: PLC0415

    scorer = ModernBertFastPathScorer(
        resolved,
        device=device,
        operating_point=operating_point,
        apply_d191_overrides=True,
        warmup_passes=2,
    )
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
        torch_mod.cuda.reset_peak_memory_stats()

    meta: dict[str, Any] = {
        "device": scorer.device,
        "precision": scorer.precision,
        "model_version": scorer.model_version,
        "operating_point": scorer.operating_point,
        "role_accept_tau": float(scorer.role_accept_tau),
        "model_load_seconds": float(scorer.model_load_seconds),
        "config_or_manifest_sha256": scorer.metadata.config_or_manifest_sha256,
        "calibration_sha256": scorer.metadata.calibration_sha256,
    }

    def _predict_section(sec: SampledSection) -> SectionScorerResult:
        section_key = f"{sec.document_id}::{sec.section_id}"
        nodes = [
            SectionNode(
                node_id=s.node_id,
                text=s.text,
                content_hash=s.content_hash,
                paragraph_id=_extract_paragraph_id(s.node_id),
            )
            for s in sec.sentences
        ]
        if torch_mod is not None:
            torch_mod.cuda.synchronize()
        t0 = time.perf_counter()
        raw_preds = scorer.score_section(
            section_key,
            nodes,
            section_heading=sec.section_id,
            live=False,
        )
        if torch_mod is not None:
            torch_mod.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_vram_mb = (
            round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            if torch_mod is not None
            else None
        )

        out_preds: dict[str, SectionFastPrediction] = {}
        for s in sec.sentences:
            bp = raw_preds.get(s.node_id)
            if bp is None:
                raise ValueError(
                    f"ModernBertFastPathScorer omitted prediction for node_id {s.node_id!r}"
                )
            out_preds[s.node_id] = SectionFastPrediction(
                node_id=s.node_id,
                label=str(bp.role_label),
                confidence=float(bp.role_confidence),
                accepted=bool(bp.role_accepted),
            )
        return SectionScorerResult(
            predictions=out_preds,
            latency_ms=elapsed_ms,
            peak_vram_mb=peak_vram_mb,
        )

    return _predict_section, meta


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


def render_drift_review_prompt(
    section_id: str,
    text: str,
    sentences: Sequence[Mapping[str, str]],
) -> str:
    """Render a deterministic D-161 prompt whose instruction template is I8/D-197 clean.

    Lints the fixed instruction template via ``lint_non_directive_label`` without
    rejecting legitimate technical vocabulary (e.g. "bias-corrected") inside
    the document sentences being classified.
    """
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
    instructions = (
        "Task: Assign each listed sentence one descriptive rhetorical role from the fixed taxonomy.\n"
        f"Allowed roles: {roles_block}.\n"
        'Return only a JSON array of objects with keys "node_id", "role", and "confidence" '
        "(a finite number between 0.0 and 1.0).\n"
        "Emit one entry per listed node_id, with no commentary outside the JSON array."
    )
    lint_non_directive_label(instructions)
    return (
        f"{instructions}\n"
        f"Section ID: {section_id}\n"
        f"Section context: {text}\n"
        "Sentences:\n"
        + "\n".join(sentence_lines)
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _stream_public_held_out_sections(
    public_jsonl: Path,
    held_out_docs: frozenset[str],
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Stream public JSONL and return (doc_id, section_id) -> [(node_id, text), ...]."""
    sections: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    seen_node_ids: set[str] = set()

    with public_jsonl.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except ValueError as exc:
                raise ValueError(f"{public_jsonl}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{public_jsonl}: line {lineno}: expected JSON object")

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{public_jsonl}: line {lineno}: missing 'doc' metadata")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{public_jsonl}: line {lineno}: forbidden marker {tok!r} in doc"
                    )

            use_val = row.get("use")
            if not isinstance(use_val, str) or not use_val.strip():
                raise ValueError(f"{public_jsonl}: line {lineno}: missing 'use' metadata")
            if use_val.strip().lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: forbidden 'use' value {use_val!r}"
                )

            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{public_jsonl}: line {lineno}: forbidden 'source' value {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{public_jsonl}: line {lineno}: 'paragraphs' must be a list")

            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(
                        f"{public_jsonl}: line {lineno}: paragraph {p_idx} must be a JSON object"
                    )
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        raise ValueError(
                            f"{public_jsonl}: line {lineno}: paragraph {p_idx} 'text' must be str"
                        )
                    para_sents = _segment_sentences_deterministic(raw_text)

                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    if doc_id in held_out_docs:
                        sections[(doc_id, section_id)].append((node_id, sent_text))

    return sections


def _stream_selected_vectors(
    vectors_path: Path,
    needed_ids: frozenset[str],
) -> dict[str, tuple[float, ...]]:
    """Stream vectors.jsonl line-by-line, keeping only needed_ids in memory."""
    selected: dict[str, tuple[float, ...]] = {}
    with vectors_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{vectors_path}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(obj, dict):
                continue
            nid = obj.get("node_id")
            if nid not in needed_ids:
                continue
            vec = obj.get("vector")
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"{vectors_path}: line {lineno}: invalid vector for {nid!r}")
            selected[nid] = tuple(float(x) for x in vec)
            if len(selected) == len(needed_ids):
                break
    return selected


def _stream_selected_labels(
    labels_path: Path,
    needed_ids: frozenset[str],
) -> list[dict[str, Any]]:
    """Stream labels.jsonl for needed_ids and enforce D-170 (refuse 'expert' source)."""
    records: list[dict[str, Any]] = []
    with labels_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{labels_path}: line {lineno}: invalid JSON: {exc}") from None
            if not isinstance(obj, dict):
                raise ValueError(f"{labels_path}: line {lineno}: expected JSON object")
            source = obj.get("source")
            if source == "expert":
                raise ValueError(
                    f"{labels_path}: line {lineno}: refused 'expert' label source (D-170)"
                )
            if obj.get("node_id") in needed_ids:
                records.append(obj)
    return records


def sample_held_out_sections(
    distill_dir: str | Path,
    public_jsonl: str | Path,
    *,
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences_per_section: int = DEFAULT_MAX_SENTENCES_PER_SECTION,
    held_out_fraction: float = DEFAULT_HELD_OUT_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
) -> tuple[tuple[SampledSection, ...], tuple[dict[str, Any], ...]]:
    """Deterministically sample held-out multi-sentence public OOD-01 sections."""
    if isinstance(n_sections, bool) or not isinstance(n_sections, int) or n_sections < 1:
        raise ValueError("n_sections must be an int >= 1")
    if (
        isinstance(max_sentences_per_section, bool)
        or not isinstance(max_sentences_per_section, int)
        or max_sentences_per_section < 2
    ):
        raise ValueError("max_sentences_per_section must be an int >= 2")

    distill_path = validate_public_input_path(distill_dir, expect_dir=True)
    public_path = validate_public_input_path(public_jsonl, expect_dir=False)
    documents_path = validate_public_input_path(distill_path / "documents.jsonl")
    labels_path = validate_public_input_path(distill_path / "labels.jsonl")
    vectors_path = validate_public_input_path(distill_path / "vectors.jsonl")

    doc_map = load_document_map(documents_path)
    all_docs = sorted(set(doc_map.values()))
    held_out_docs = frozenset(
        d for d in all_docs if _held_out(d, split_seed, held_out_fraction)
    )
    if not held_out_docs:
        raise ValueError("No held-out documents found for split parameters")

    raw_sections = _stream_public_held_out_sections(public_path, held_out_docs)
    eligible_keys = [
        key for key, sents in raw_sections.items() if len(sents) >= 2
    ]
    if len(eligible_keys) < n_sections:
        raise ValueError(
            f"Requested {n_sections} multi-sentence held-out sections, "
            f"but only {len(eligible_keys)} eligible sections exist"
        )

    def _section_sort_key(key: tuple[str, str]) -> str:
        doc_id, sec_id = key
        return hashlib.sha256(f"{sample_seed}:{doc_id}:{sec_id}".encode("utf-8")).hexdigest()

    chosen_keys = sorted(eligible_keys, key=_section_sort_key)[:n_sections]

    needed_ids_set: set[str] = set()
    chosen_raw: list[tuple[str, str, list[tuple[str, str]]]] = []
    for doc_id, sec_id in chosen_keys:
        capped = raw_sections[(doc_id, sec_id)][:max_sentences_per_section]
        chosen_raw.append((doc_id, sec_id, capped))
        for nid, _text in capped:
            needed_ids_set.add(nid)

    needed_ids = frozenset(needed_ids_set)
    vectors = _stream_selected_vectors(vectors_path, needed_ids)
    missing_vecs = sorted(needed_ids - set(vectors.keys()))
    if missing_vecs:
        raise ValueError(
            f"Missing {len(missing_vecs)} sentence vector(s) in {vectors_path}: "
            f"{missing_vecs[:3]!r}"
        )

    held_out_records = _stream_selected_labels(labels_path, needed_ids)

    sampled_sections: list[SampledSection] = []
    for doc_id, sec_id, capped in chosen_raw:
        sents = tuple(
            SampledSentence(
                node_id=nid,
                document_id=doc_id,
                section_id=sec_id,
                text=text,
                content_hash=_sha256_text(text),
                vector=vectors[nid],
            )
            for nid, text in capped
        )
        sampled_sections.append(
            SampledSection(
                document_id=doc_id,
                section_id=sec_id,
                sentences=sents,
            )
        )

    return tuple(sampled_sections), tuple(held_out_records)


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


def _latency_summary(latencies_ms: Sequence[float]) -> dict[str, Any]:
    if not latencies_ms:
        return {
            "calls": 0,
            "min_ms": None,
            "median_ms": None,
            "mean_ms": None,
            "p95_ms": None,
            "max_ms": None,
        }
    ordered = sorted(float(x) for x in latencies_ms)
    n = len(ordered)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    return {
        "calls": n,
        "min_ms": round(ordered[0], 4),
        "median_ms": round(statistics.median(ordered), 4),
        "mean_ms": round(statistics.fmean(ordered), 4),
        "p95_ms": round(ordered[p95_idx], 4),
        "max_ms": round(ordered[-1], 4),
    }


def _validate_signal_i4(sig: Signal, expected_layer: str) -> bool:
    return (
        isinstance(sig, Signal)
        and sig.level == "sentence"
        and sig.kind == "move"
        and sig.layer == expected_layer
        and sig.value in D161_ROLES
        and isinstance(sig.confidence, (int, float))
        and not isinstance(sig.confidence, bool)
        and math.isfinite(sig.confidence)
        and 0.0 <= sig.confidence <= 1.0
        and isinstance(sig.method_ref, str)
        and bool(sig.method_ref.strip())
        and isinstance(sig.computed_at, str)
        and bool(sig.computed_at.strip())
    )


def _run_slow_reviews(
    sampled_sections: Sequence[SampledSection],
    *,
    model_version: str,
    slow_complete_fn: Callable[[str], str],
    max_retries: int = 1,
) -> tuple[dict[str, Signal], list[dict[str, Any]], list[dict[str, Any]], list[float], int, int]:
    """Run live slow-layer LLM section reviews and return confirmed signals + verdict rows."""
    slow_latencies_ms: list[float] = []
    parse_error_count = 0
    sections_reviewed = 0
    slow_confirmed_signals: dict[str, Signal] = {}
    slow_layer_records: list[dict[str, Any]] = []
    verdict_rows: list[dict[str, Any]] = []

    for sec in sampled_sections:
        section_key = f"{sec.document_id}::{sec.section_id}"
        sec_text = " ".join(s.text for s in sec.sentences)
        sent_entries = [{"node_id": s.node_id, "text": s.text} for s in sec.sentences]
        allowed_ids = [s.node_id for s in sec.sentences]
        prompt = render_drift_review_prompt(section_key, sec_text, sent_entries)

        parsed_signals: tuple[Signal, ...] | None = None
        for _attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            raw = slow_complete_fn(prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            slow_latencies_ms.append(elapsed_ms)
            computed_at = datetime.now(tz=timezone.utc).isoformat()
            try:
                parsed_signals = parse_slow_review_response(
                    raw,
                    allowed_ids,
                    model_version=model_version,
                    computed_at=computed_at,
                )
                break
            except ValueError:
                parse_error_count += 1

        if parsed_signals is None:
            continue

        sections_reviewed += 1
        for confirmed_sig in parsed_signals:
            nid = confirmed_sig.node_id
            slow_confirmed_signals[nid] = confirmed_sig
            slow_layer_records.append(
                {
                    "node_id": nid,
                    "label": confirmed_sig.value,
                    "source": "slow_layer",
                    "model_version": model_version,
                    "timestamp": time.time(),
                }
            )
            verdict_rows.append(
                {
                    "node_id": nid,
                    "document_id": sec.document_id,
                    "section_id": sec.section_id,
                    "role": confirmed_sig.value,
                    "confidence": float(confirmed_sig.confidence),
                    "source": "slow_layer",
                    "method_ref": confirmed_sig.method_ref,
                    "computed_at": confirmed_sig.computed_at,
                }
            )

    return (
        slow_confirmed_signals,
        slow_layer_records,
        verdict_rows,
        slow_latencies_ms,
        parse_error_count,
        sections_reviewed,
    )


def _save_slow_verdicts_file(
    save_path: str | Path,
    *,
    model_version: str,
    sampled_sections: Sequence[SampledSection],
    verdict_rows: Sequence[Mapping[str, Any]],
    slow_latencies_ms: Sequence[float],
    parse_error_count: int,
    sections_reviewed: int,
    n_sections: int,
    max_sentences_per_section: int,
    held_out_fraction: float,
    split_seed: int,
    sample_seed: int,
) -> tuple[dict[str, Any], str]:
    """Atomically write counts/labels/node_ids-only slow verdicts JSON (0o600, zero prose)."""
    sampled_node_ids = [s.node_id for sec in sampled_sections for s in sec.sentences]
    payload: dict[str, Any] = {
        "schema": "ds04-slow-verdicts/1",
        "basis": "LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, not a gate verdict)",
        "source": "slow_layer",
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "model_version": model_version,
        "n_sections": n_sections,
        "max_sentences_per_section": max_sentences_per_section,
        "held_out_fraction": held_out_fraction,
        "split_seed": split_seed,
        "sample_seed": sample_seed,
        "sections_sampled": len(sampled_sections),
        "sections_reviewed": sections_reviewed,
        "sentences_sampled": len(sampled_node_ids),
        "sentences_evaluated": len(verdict_rows),
        "parse_error_count": parse_error_count,
        "slow_layer_latency_ms": _latency_summary(slow_latencies_ms),
        "slow_latencies_ms": [round(float(x), 4) for x in slow_latencies_ms],
        "sampled_node_ids": sampled_node_ids,
        "verdicts": [dict(row) for row in verdict_rows],
        "computed_at": datetime.now(tz=timezone.utc).isoformat(),
    }
    if not _check_summary_i8_d197(payload):
        raise ValueError("Slow verdicts payload failed I8/D-197 hygiene check")

    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    digest = _write_bytes_atomic(save_path, encoded)
    return payload, digest


def collect_slow_verdicts(
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    save_path: str | Path,
    model_version: str,
    slow_complete_fn: Callable[[str], str],
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences_per_section: int = DEFAULT_MAX_SENTENCES_PER_SECTION,
    held_out_fraction: float = DEFAULT_HELD_OUT_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    max_retries: int = 1,
) -> dict[str, Any]:
    """Step A helper: collect slow LLM verdicts only and persist counts/labels-only JSON."""
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if not callable(slow_complete_fn):
        raise TypeError("slow_complete_fn must be callable")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be an int >= 0")

    validate_output_path(save_path)
    sampled_sections, _held_out_records = sample_held_out_sections(
        distill_dir,
        public_jsonl,
        n_sections=n_sections,
        max_sentences_per_section=max_sentences_per_section,
        held_out_fraction=held_out_fraction,
        split_seed=split_seed,
        sample_seed=sample_seed,
    )

    (
        _signals,
        _records,
        verdict_rows,
        slow_latencies_ms,
        parse_error_count,
        sections_reviewed,
    ) = _run_slow_reviews(
        sampled_sections,
        model_version=model_version.strip(),
        slow_complete_fn=slow_complete_fn,
        max_retries=max_retries,
    )

    payload, digest = _save_slow_verdicts_file(
        save_path,
        model_version=model_version.strip(),
        sampled_sections=sampled_sections,
        verdict_rows=verdict_rows,
        slow_latencies_ms=slow_latencies_ms,
        parse_error_count=parse_error_count,
        sections_reviewed=sections_reviewed,
        n_sections=n_sections,
        max_sentences_per_section=max_sentences_per_section,
        held_out_fraction=held_out_fraction,
        split_seed=split_seed,
        sample_seed=sample_seed,
    )
    return {
        "schema": payload["schema"],
        "basis": payload["basis"],
        "model_version": payload["model_version"],
        "reference_provenance": payload["reference_provenance"],
        "expert_count": payload["expert_count"],
        "cost_usd": payload["cost_usd"],
        "sections_sampled": payload["sections_sampled"],
        "sections_reviewed": payload["sections_reviewed"],
        "sentences_sampled": payload["sentences_sampled"],
        "sentences_evaluated": payload["sentences_evaluated"],
        "parse_error_count": payload["parse_error_count"],
        "slow_layer_latency_ms": payload["slow_layer_latency_ms"],
        "slow_verdicts_path": str(Path(save_path).resolve(strict=False)),
        "slow_verdicts_sha256": digest,
        "computed_at": payload["computed_at"],
    }


def load_slow_verdicts(
    path: str | Path,
    *,
    expected_node_ids: frozenset[str],
) -> tuple[dict[str, Signal], list[dict[str, Any]], dict[str, Any]]:
    """Load saved Step A slow verdicts with strict D-170 and node-ID alignment checks."""
    resolved = validate_public_input_path(path, expect_dir=False)
    raw_bytes = resolved.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"Invalid slow verdicts JSON {resolved}: {exc}") from None

    if not isinstance(payload, dict):
        raise ValueError(f"Slow verdicts JSON must be an object: {resolved}")

    top_source = str(payload.get("source", "")).strip().lower()
    if top_source in FORBIDDEN_SOURCE_VALUES or top_source == "expert":
        raise ValueError(
            f"Refused slow verdicts source {payload.get('source')!r} (D-170)"
        )
    expert_count = payload.get("expert_count", 0)
    if isinstance(expert_count, bool) or not isinstance(expert_count, int) or expert_count != 0:
        raise ValueError(
            f"Refused slow verdicts with expert_count={expert_count!r} (D-170)"
        )
    ref_prov = payload.get("reference_provenance", "llm_built")
    if ref_prov != "llm_built":
        raise ValueError(
            f"Refused slow verdicts with reference_provenance={ref_prov!r} (D-170)"
        )

    model_version = payload.get("model_version")
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("Slow verdicts JSON must carry a non-empty model_version")
    model_version = model_version.strip()

    sampled_ids_raw = payload.get("sampled_node_ids")
    if sampled_ids_raw is not None:
        if not isinstance(sampled_ids_raw, list) or not all(
            isinstance(x, str) and x.strip() for x in sampled_ids_raw
        ):
            raise ValueError("Slow verdicts sampled_node_ids must be a list of non-empty strings")
        saved_sampled_set = frozenset(sampled_ids_raw)
        if saved_sampled_set != expected_node_ids:
            raise ValueError(
                "Slow verdicts sampled_node_ids do not match current sampled held-out node_ids "
                f"(saved={len(saved_sampled_set)}, expected={len(expected_node_ids)})"
            )

    verdicts_raw = payload.get("verdicts")
    if not isinstance(verdicts_raw, list) or not verdicts_raw:
        raise ValueError("Slow verdicts JSON must contain a non-empty 'verdicts' list")

    parse_error_count = payload.get("parse_error_count", 0)
    if isinstance(parse_error_count, bool) or not isinstance(parse_error_count, int) or parse_error_count < 0:
        raise ValueError("Slow verdicts parse_error_count must be an int >= 0")

    slow_confirmed_signals: dict[str, Signal] = {}
    slow_layer_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(verdicts_raw):
        if not isinstance(row, dict):
            raise ValueError(f"Slow verdict entry {idx} must be a JSON object")
        row_source = str(row.get("source", "slow_layer")).strip().lower()
        if row_source in FORBIDDEN_SOURCE_VALUES or row_source == "expert":
            raise ValueError(
                f"Refused slow verdict entry {idx} with source={row.get('source')!r} (D-170)"
            )
        nid = row.get("node_id")
        if not isinstance(nid, str) or not nid.strip():
            raise ValueError(f"Slow verdict entry {idx} missing non-empty node_id")
        if nid in seen_ids:
            raise ValueError(f"Duplicate node_id in slow verdicts: {nid!r}")
        if nid not in expected_node_ids:
            raise ValueError(
                f"Slow verdict node_id {nid!r} is not in current sampled held-out node_ids"
            )
        seen_ids.add(nid)

        role = row.get("role")
        if not isinstance(role, str) or role not in D161_ROLES:
            raise ValueError(f"Slow verdict entry {idx} has invalid role {role!r}")
        conf = row.get("confidence")
        if (
            isinstance(conf, bool)
            or not isinstance(conf, (int, float))
            or not math.isfinite(float(conf))
            or not (0.0 <= float(conf) <= 1.0)
        ):
            raise ValueError(f"Slow verdict entry {idx} has invalid confidence {conf!r}")
        computed_at = row.get("computed_at")
        if not isinstance(computed_at, str) or not computed_at.strip():
            raise ValueError(f"Slow verdict entry {idx} missing non-empty computed_at")
        method_ref = row.get("method_ref")
        if not isinstance(method_ref, str) or not method_ref.strip():
            method_ref = f"slow_llm:{model_version}"

        sig = Signal(
            node_id=nid,
            level="sentence",
            kind="move",
            value=role,
            confidence=float(conf),
            method_ref=method_ref,
            layer="confirmed",
            computed_at=computed_at,
        )
        slow_confirmed_signals[nid] = sig
        slow_layer_records.append(
            {
                "node_id": nid,
                "label": role,
                "source": "slow_layer",
                "model_version": model_version,
                "timestamp": time.time(),
            }
        )

    if parse_error_count == 0 and seen_ids != expected_node_ids:
        missing = sorted(expected_node_ids - seen_ids)
        raise ValueError(
            f"Slow verdicts missing {len(missing)} sampled node_id(s): {missing[:3]!r}"
        )

    raw_latencies = payload.get("slow_latencies_ms")
    slow_latencies_ms: list[float] = []
    if isinstance(raw_latencies, list):
        for val in raw_latencies:
            if not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val)):
                slow_latencies_ms.append(float(val))

    sections_reviewed_val = payload.get("sections_reviewed")
    if isinstance(sections_reviewed_val, bool) or not isinstance(sections_reviewed_val, int):
        sections_reviewed_val = len(
            {(row.get("document_id"), row.get("section_id")) for row in verdicts_raw}
        )

    meta = {
        "model_version": model_version,
        "parse_error_count": parse_error_count,
        "sections_reviewed": sections_reviewed_val,
        "slow_latencies_ms": slow_latencies_ms,
        "slow_verdicts_sha256": file_sha256,
        "slow_verdicts_path": str(resolved),
    }
    return slow_confirmed_signals, slow_layer_records, meta


def _agreement_counts(
    predictions: Mapping[str, str],
    references: Mapping[str, str],
    node_ids: Sequence[str],
) -> dict[str, Any]:
    total = len(node_ids)
    if total == 0:
        return {
            "evaluated_count": 0,
            "agreement_count": 0,
            "agreement_rate": None,
            "disagreement_count": 0,
            "disagreement_rate": None,
        }
    agree = sum(1 for nid in node_ids if predictions[nid] == references[nid])
    disagree = total - agree
    return {
        "evaluated_count": total,
        "agreement_count": agree,
        "agreement_rate": round(agree / total, 6),
        "disagreement_count": disagree,
        "disagreement_rate": round(disagree / total, 6),
    }


def run_pilot(
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    model_version: str | None = None,
    before_classifier: FastClassifierFn,
    after_classifier: FastClassifierFn | None = None,
    slow_complete_fn: Callable[[str], str] | None = None,
    before_model_label: str = "r313-logreg-bootstrap.onnx",
    after_model_label: str = "r313-mlp-candidate.onnx",
    retrain_id: str = "r313-logreg-to-mlp-drift-pilot",
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences_per_section: int = DEFAULT_MAX_SENTENCES_PER_SECTION,
    held_out_fraction: float = DEFAULT_HELD_OUT_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    max_retries: int = 1,
    after_section_classifier: SectionFastClassifierFn | None = None,
    after_classifier_kind: str = "onnx",
    after_classifier_meta: Mapping[str, Any] | None = None,
    slow_verdicts_json: str | Path | None = None,
    save_slow_verdicts: str | Path | None = None,
) -> dict[str, Any]:
    """Run the DS-03/DS-04/LY-08/LY-02 fast-vs-slow drift & retrain pilot."""
    if not callable(before_classifier):
        raise TypeError("before_classifier must be callable")
    if (after_classifier is None) == (after_section_classifier is None):
        raise ValueError("Provide exactly one of after_classifier or after_section_classifier")
    if after_classifier is not None and not callable(after_classifier):
        raise TypeError("after_classifier must be callable")
    if after_section_classifier is not None and not callable(after_section_classifier):
        raise TypeError("after_section_classifier must be callable")
    if slow_verdicts_json is None:
        if not callable(slow_complete_fn):
            raise TypeError("slow_complete_fn must be callable when slow_verdicts_json is not set")
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be an int >= 0")

    out_path = validate_output_path(out_dir)
    summary_path = validate_output_path(out_path / "summary.json")
    if save_slow_verdicts is not None:
        validate_output_path(save_slow_verdicts)

    # I6 verification: default_flags() keeps move gated OFF.
    defaults = default_flags()
    i6_default_move_flag_off = not defaults["move"].enabled

    sampled_sections, held_out_records = sample_held_out_sections(
        distill_dir,
        public_jsonl,
        n_sections=n_sections,
        max_sentences_per_section=max_sentences_per_section,
        held_out_fraction=held_out_fraction,
        split_seed=split_seed,
        sample_seed=sample_seed,
    )

    total_sentences_sampled = sum(len(sec.sentences) for sec in sampled_sections)
    sampled_node_ids = frozenset(s.node_id for sec in sampled_sections for s in sec.sentences)
    window_size = max(200, total_sentences_sampled)
    before_monitor = DisagreementMonitor(window_size=window_size)
    after_monitor = DisagreementMonitor(window_size=window_size)

    before_signals: dict[str, Signal] = {}
    after_signals: dict[str, Signal] = {}
    before_predictions: dict[str, str] = {}
    after_predictions: dict[str, str] = {}
    after_accepted_map: dict[str, bool] = {}
    content_hashes: dict[str, str] = {}

    before_section_latencies_ms: list[float] = []
    before_sentence_latencies_ms: list[float] = []
    after_section_latencies_ms: list[float] = []
    after_sentence_latencies_ms: list[float] = []
    after_peak_vram_mb: float | None = None

    after_method_prefix = (
        "fast_modernbert_hf" if after_classifier_kind == "modernbert-hf" else "fast_onnx"
    )
    now_iso = datetime.now(tz=timezone.utc).isoformat()
    for sec in sampled_sections:
        t_bsec0 = time.perf_counter()
        for sent in sec.sentences:
            t_bs0 = time.perf_counter()
            b_label, b_conf = before_classifier(sent.vector)
            before_sentence_latencies_ms.append((time.perf_counter() - t_bs0) * 1000.0)
            b_sig = Signal(
                node_id=sent.node_id,
                level="sentence",
                kind="move",
                value=b_label,
                confidence=float(b_conf),
                method_ref=f"fast_onnx:{before_model_label}",
                layer="provisional",
                computed_at=now_iso,
            )
            before_signals[sent.node_id] = b_sig
            before_predictions[sent.node_id] = b_label
            content_hashes[sent.node_id] = sent.content_hash
        before_section_latencies_ms.append((time.perf_counter() - t_bsec0) * 1000.0)

        if after_section_classifier is not None:
            sec_res = after_section_classifier(sec)
            after_section_latencies_ms.append(float(sec_res.latency_ms))
            per_sent_ms = float(sec_res.latency_ms) / max(1, len(sec.sentences))
            for _ in sec.sentences:
                after_sentence_latencies_ms.append(per_sent_ms)
            if sec_res.peak_vram_mb is not None:
                vram_val = float(sec_res.peak_vram_mb)
                after_peak_vram_mb = (
                    vram_val if after_peak_vram_mb is None else max(after_peak_vram_mb, vram_val)
                )
            for sent in sec.sentences:
                pred = sec_res.predictions.get(sent.node_id)
                if pred is None:
                    raise ValueError(
                        f"after_section_classifier omitted prediction for {sent.node_id!r}"
                    )
                a_sig = Signal(
                    node_id=sent.node_id,
                    level="sentence",
                    kind="move",
                    value=pred.label,
                    confidence=float(pred.confidence),
                    method_ref=f"{after_method_prefix}:{after_model_label}",
                    layer="provisional",
                    computed_at=now_iso,
                )
                after_signals[sent.node_id] = a_sig
                after_predictions[sent.node_id] = pred.label
                after_accepted_map[sent.node_id] = bool(pred.accepted)
        else:
            assert after_classifier is not None
            t_asec0 = time.perf_counter()
            for sent in sec.sentences:
                t_as0 = time.perf_counter()
                a_label, a_conf = after_classifier(sent.vector)
                after_sentence_latencies_ms.append((time.perf_counter() - t_as0) * 1000.0)
                a_sig = Signal(
                    node_id=sent.node_id,
                    level="sentence",
                    kind="move",
                    value=a_label,
                    confidence=float(a_conf),
                    method_ref=f"{after_method_prefix}:{after_model_label}",
                    layer="provisional",
                    computed_at=now_iso,
                )
                after_signals[sent.node_id] = a_sig
                after_predictions[sent.node_id] = a_label
                after_accepted_map[sent.node_id] = True
            after_section_latencies_ms.append((time.perf_counter() - t_asec0) * 1000.0)

    slow_verdicts_sha256: str | None = None
    if slow_verdicts_json is not None:
        slow_confirmed_signals, slow_layer_records, loaded_meta = load_slow_verdicts(
            slow_verdicts_json,
            expected_node_ids=sampled_node_ids,
        )
        resolved_model_version = str(loaded_meta["model_version"])
        slow_latencies_ms = list(loaded_meta["slow_latencies_ms"])
        parse_error_count = int(loaded_meta["parse_error_count"])
        sections_reviewed = int(loaded_meta["sections_reviewed"])
        slow_verdicts_sha256 = str(loaded_meta["slow_verdicts_sha256"])
    else:
        assert slow_complete_fn is not None
        assert model_version is not None
        resolved_model_version = model_version.strip()
        (
            slow_confirmed_signals,
            slow_layer_records,
            verdict_rows,
            slow_latencies_ms,
            parse_error_count,
            sections_reviewed,
        ) = _run_slow_reviews(
            sampled_sections,
            model_version=resolved_model_version,
            slow_complete_fn=slow_complete_fn,
            max_retries=max_retries,
        )
        if save_slow_verdicts is not None:
            _sv_payload, slow_verdicts_sha256 = _save_slow_verdicts_file(
                save_slow_verdicts,
                model_version=resolved_model_version,
                sampled_sections=sampled_sections,
                verdict_rows=verdict_rows,
                slow_latencies_ms=slow_latencies_ms,
                parse_error_count=parse_error_count,
                sections_reviewed=sections_reviewed,
                n_sections=n_sections,
                max_sentences_per_section=max_sentences_per_section,
                held_out_fraction=held_out_fraction,
                split_seed=split_seed,
                sample_seed=sample_seed,
            )

    for nid, confirmed_sig in slow_confirmed_signals.items():
        before_monitor.observe(before_signals[nid], confirmed_sig, content_hashes[nid])
        after_monitor.observe(after_signals[nid], confirmed_sig, content_hashes[nid])

    sentences_evaluated = len(slow_confirmed_signals)
    evaluated_ids = frozenset(slow_confirmed_signals.keys())

    # Filter DS-03 held_out_records strictly to evaluated sentences (and verify zero expert).
    filtered_consensus_records = [
        rec for rec in held_out_records if rec.get("node_id") in evaluated_ids
    ]
    if any(rec.get("source") == "expert" for rec in filtered_consensus_records):
        raise ValueError("Refused 'expert' record in DS-03 pilot evaluation (D-170)")

    decision = evaluate_retrain(
        filtered_consensus_records,
        before_predictions,
        after_predictions,
        min_reference_samples=1,
        reference_sources=("llm_consensus",),
    )
    if decision.expert_count != 0:
        raise ValueError("D-170 invariant violated: expert_count must be 0")

    slow_decision = evaluate_retrain(
        slow_layer_records,
        before_predictions,
        after_predictions,
        min_reference_samples=1,
        reference_sources=("slow_layer",),
    )

    before_snap = before_monitor.snapshot()
    after_snap = after_monitor.snapshot()
    drift_report = build_drift_report(
        retrain_id=retrain_id,
        adopted=decision.adopted,
        before_snapshot=before_snap,
        after_snapshot=after_snap,
    )
    drift_payload = drift_report.to_payload()

    before_rate = before_monitor.rate("move")
    after_rate = after_monitor.rate("move")
    disagreement_delta = (
        (after_rate - before_rate)
        if (before_rate is not None and after_rate is not None)
        else None
    )

    i4_fields_valid = bool(slow_confirmed_signals) and all(
        _validate_signal_i4(before_signals[nid], "provisional")
        and _validate_signal_i4(after_signals[nid], "provisional")
        and _validate_signal_i4(sig, "confirmed")
        for nid, sig in slow_confirmed_signals.items()
    )

    # Secondary full-coverage vs tau_5pct-abstained agreement counts against slow verdicts
    # and against held-out llm_consensus reference labels.
    eval_id_list = sorted(evaluated_ids)
    slow_ref_labels = {nid: sig.value for nid, sig in slow_confirmed_signals.items()}
    consensus_ref_labels = {
        str(rec["node_id"]): str(rec["label"])
        for rec in filtered_consensus_records
        if isinstance(rec.get("node_id"), str) and isinstance(rec.get("label"), str)
    }
    accepted_eval_ids = [nid for nid in eval_id_list if after_accepted_map.get(nid, True)]
    abstained_count = len(eval_id_list) - len(accepted_eval_ids)
    accepted_consensus_ids = [nid for nid in accepted_eval_ids if nid in consensus_ref_labels]
    full_consensus_ids = [nid for nid in eval_id_list if nid in consensus_ref_labels]

    full_cov_vs_slow = _agreement_counts(after_predictions, slow_ref_labels, eval_id_list)
    tau_vs_slow = _agreement_counts(after_predictions, slow_ref_labels, accepted_eval_ids)
    tau_vs_consensus = _agreement_counts(after_predictions, consensus_ref_labels, accepted_consensus_ids)
    full_cov_vs_consensus = _agreement_counts(after_predictions, consensus_ref_labels, full_consensus_ids)

    after_fast_layer: dict[str, Any] = {
        "classifier_kind": after_classifier_kind,
        "section_latency_ms": _latency_summary(after_section_latencies_ms),
        "sentence_latency_ms": _latency_summary(after_sentence_latencies_ms),
        "peak_vram_mb": after_peak_vram_mb,
        "full_coverage": full_cov_vs_slow,
        "full_coverage_vs_consensus": full_cov_vs_consensus,
        "tau_5pct_abstained": {
            "accepted_count": len(accepted_eval_ids),
            "abstained_count": abstained_count,
            "coverage": round(len(accepted_eval_ids) / len(eval_id_list), 6) if eval_id_list else None,
            "agreement_count": tau_vs_slow["agreement_count"],
            "agreement_rate": tau_vs_slow["agreement_rate"],
            "disagreement_count": tau_vs_slow["disagreement_count"],
            "disagreement_rate": tau_vs_slow["disagreement_rate"],
            "consensus_evaluated_count": tau_vs_consensus["evaluated_count"],
            "consensus_agreement_count": tau_vs_consensus["agreement_count"],
            "consensus_agreement_rate": tau_vs_consensus["agreement_rate"],
        },
    }
    if after_classifier_meta:
        for k, v in after_classifier_meta.items():
            if k not in after_fast_layer:
                after_fast_layer[k] = v

    before_fast_layer: dict[str, Any] = {
        "classifier_kind": "onnx",
        "section_latency_ms": _latency_summary(before_section_latencies_ms),
        "sentence_latency_ms": _latency_summary(before_sentence_latencies_ms),
    }

    summary: dict[str, Any] = {
        "schema": "ds04-live-drift-pilot/1",
        "basis": "LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, not a gate verdict)",
        "retrain_id": retrain_id,
        "model_version": resolved_model_version,
        "before_model": before_model_label,
        "after_model": after_model_label,
        "after_classifier_kind": after_classifier_kind,
        "cost_usd": 0.0,
        "reference_provenance": decision.reference_provenance,
        "expert_count": decision.expert_count,
        "consensus_count": decision.consensus_count,
        "sections_sampled": len(sampled_sections),
        "sections_reviewed": sections_reviewed,
        "sentences_sampled": total_sentences_sampled,
        "sentences_evaluated": sentences_evaluated,
        "slow_layer_latency_ms": _latency_summary(slow_latencies_ms),
        "slow_verdicts_source": "loaded_json" if slow_verdicts_json is not None else "live_llm",
        "slow_verdicts_sha256": slow_verdicts_sha256,
        "parse_error_count": parse_error_count,
        "before_fast_layer": before_fast_layer,
        "after_fast_layer": after_fast_layer,
        "before_disagreement_rate": before_rate,
        "after_disagreement_rate": after_rate,
        "disagreement_delta": disagreement_delta,
        "before_disagreement_payload": before_monitor.debug_payload(),
        "after_disagreement_payload": after_monitor.debug_payload(),
        "before_macro_f1": decision.baseline.macro_f1,
        "after_macro_f1": decision.candidate.macro_f1,
        "macro_f1_delta": decision.f1_delta,
        "adopted": decision.adopted,
        "adoption_reason": decision.reason,
        "slow_layer_reference_eval": {
            "before_macro_f1": slow_decision.baseline.macro_f1,
            "after_macro_f1": slow_decision.candidate.macro_f1,
            "macro_f1_delta": slow_decision.f1_delta,
            "adopted": slow_decision.adopted,
            "evaluated_count": slow_decision.evaluated_count,
            "reference_provenance": slow_decision.reference_provenance,
            "expert_count": slow_decision.expert_count,
        },
        "drift_report": drift_payload,
        "i4_fields_valid": i4_fields_valid,
        "i6_default_move_flag_off": i6_default_move_flag_off,
        "i8_d197_clean": True,
        "sample_seed": sample_seed,
        "split_seed": split_seed,
        "computed_at": datetime.now(tz=timezone.utc).isoformat(),
    }
    summary["i8_d197_clean"] = _check_summary_i8_d197(summary)
    if not summary["i8_d197_clean"]:
        raise ValueError("Summary failed I8/D-197 hygiene check")

    encoded = (
        json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    summary_sha256 = _write_bytes_atomic(summary_path, encoded)
    summary["summary_sha256"] = summary_sha256
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_drift_pilot",
        description="Run the offline/local-only DS-03/DS-04/LY-08/LY-02 live drift pilot.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local llama-swap model id (use $GQ_MODEL inside a gq lease; omitted when --slow-verdicts-json is set).",
    )
    parser.add_argument(
        "--out",
        "--out-dir",
        dest="out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for untracked summary.json (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help=f"Public distill directory (default: {DEFAULT_DISTILL_DIR}).",
    )
    parser.add_argument(
        "--public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_JSONL,
        help=f"Public open-license OOD-01 JSONL (default: {DEFAULT_PUBLIC_JSONL}).",
    )
    parser.add_argument(
        "--before-onnx",
        type=Path,
        default=DEFAULT_BEFORE_ONNX,
        help=f"Before ONNX fast classifier (default: {DEFAULT_BEFORE_ONNX}).",
    )
    parser.add_argument(
        "--after-onnx",
        type=Path,
        default=DEFAULT_AFTER_ONNX,
        help=f"After ONNX fast classifier when --after-classifier=onnx (default: {DEFAULT_AFTER_ONNX}).",
    )
    parser.add_argument(
        "--after-classifier",
        choices=("onnx", "modernbert-hf"),
        default="onnx",
        help="After fast-layer classifier backend: 'onnx' (default) or 'modernbert-hf'.",
    )
    parser.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help=f"Local ModernBERT HF release directory (default: {DEFAULT_HF_MODEL_DIR}).",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Device for --after-classifier modernbert-hf (default: cuda).",
    )
    parser.add_argument(
        "--collect-slow-only",
        action="store_true",
        help="Step A mode: run only slow LLM review, save verdicts via --save-slow-verdicts, and exit.",
    )
    parser.add_argument(
        "--save-slow-verdicts",
        type=Path,
        default=None,
        help="Optional path to persist counts/labels/node_ids-only slow verdicts JSON (0o600, zero prose).",
    )
    parser.add_argument(
        "--slow-verdicts-json",
        type=Path,
        default=None,
        help="Optional path to load saved Step A slow verdicts JSON for Step B (zero LLM calls).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_GATEWAY_URL,
        help=f"Local/LAN llama-swap gateway base URL (default: {DEFAULT_GATEWAY_URL}).",
    )
    parser.add_argument(
        "--n-sections",
        type=int,
        default=DEFAULT_N_SECTIONS,
        help=f"Number of held-out multi-sentence sections to sample (default: {DEFAULT_N_SECTIONS}).",
    )
    parser.add_argument(
        "--max-sentences",
        "--max-sentences-per-section",
        dest="max_sentences",
        type=int,
        default=DEFAULT_MAX_SENTENCES_PER_SECTION,
        help=f"Max sentences per sampled section (default: {DEFAULT_MAX_SENTENCES_PER_SECTION}).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help=f"Deterministic section sampling seed (default: {DEFAULT_SAMPLE_SEED}).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help=f"Document held-out split seed (default: {DEFAULT_SPLIT_SEED}).",
    )
    parser.add_argument(
        "--held-out-fraction",
        type=float,
        default=DEFAULT_HELD_OUT_FRACTION,
        help=f"Document held-out fraction (default: {DEFAULT_HELD_OUT_FRACTION}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Max retries on slow-layer JSON parse error (default: 1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Preserve backward compatibility with `python -m analysis.live_drift_pilot run ...`
    if raw_argv and raw_argv[0] == "run":
        raw_argv = raw_argv[1:]
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    if args.collect_slow_only:
        if args.slow_verdicts_json is not None:
            parser.error("--collect-slow-only cannot be combined with --slow-verdicts-json")
        if not args.model:
            parser.error("--model is required with --collect-slow-only")
        save_path = args.save_slow_verdicts or (args.out / "slow_verdicts.json")
        client = LocalDriftGatewayClient(
            model=args.model,
            base_url=args.base_url,
            timeout_s=args.timeout,
        )
        step_a = collect_slow_verdicts(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            save_path=save_path,
            model_version=args.model,
            slow_complete_fn=client,
            n_sections=args.n_sections,
            max_sentences_per_section=args.max_sentences,
            held_out_fraction=args.held_out_fraction,
            split_seed=args.split_seed,
            sample_seed=args.sample_seed,
            max_retries=args.max_retries,
        )
        print(json.dumps(step_a, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    if args.slow_verdicts_json is None and not args.model:
        parser.error("--model is required unless --slow-verdicts-json is provided")

    before_clf = load_onnx_fast_classifier(args.before_onnx)
    after_clf: FastClassifierFn | None = None
    after_sec_clf: SectionFastClassifierFn | None = None
    after_meta: dict[str, Any] | None = None
    if args.after_classifier == "modernbert-hf":
        after_sec_clf, after_meta = load_modernbert_fast_classifier(
            args.hf_model_dir,
            device=args.device,
        )
        after_model_label = args.hf_model_dir.name
        retrain_id = f"r313-{args.before_onnx.stem}-to-{args.hf_model_dir.name}-drift-pilot"
    else:
        after_clf = load_onnx_fast_classifier(args.after_onnx)
        after_model_label = args.after_onnx.name
        retrain_id = "r313-logreg-to-mlp-drift-pilot"

    client_fn: Callable[[str], str] | None = None
    if args.slow_verdicts_json is None:
        assert args.model is not None
        client_fn = LocalDriftGatewayClient(
            model=args.model,
            base_url=args.base_url,
            timeout_s=args.timeout,
        )

    summary = run_pilot(
        distill_dir=args.distill_dir,
        public_jsonl=args.public_jsonl,
        out_dir=args.out,
        model_version=args.model,
        before_classifier=before_clf,
        after_classifier=after_clf,
        after_section_classifier=after_sec_clf,
        after_classifier_kind=args.after_classifier,
        after_classifier_meta=after_meta,
        slow_complete_fn=client_fn,
        slow_verdicts_json=args.slow_verdicts_json,
        save_slow_verdicts=args.save_slow_verdicts,
        before_model_label=args.before_onnx.name,
        after_model_label=after_model_label,
        retrain_id=retrain_id,
        n_sections=args.n_sections,
        max_sentences_per_section=args.max_sentences,
        held_out_fraction=args.held_out_fraction,
        split_seed=args.split_seed,
        sample_seed=args.sample_seed,
        max_retries=args.max_retries,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
