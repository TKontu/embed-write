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

FastClassifierFn = Callable[[Sequence[float]], tuple[str, float]]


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


def run_pilot(
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    model_version: str,
    before_classifier: FastClassifierFn,
    after_classifier: FastClassifierFn,
    slow_complete_fn: Callable[[str], str],
    before_model_label: str = "r313-logreg-bootstrap.onnx",
    after_model_label: str = "r313-mlp-candidate.onnx",
    retrain_id: str = "r313-logreg-to-mlp-drift-pilot",
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences_per_section: int = DEFAULT_MAX_SENTENCES_PER_SECTION,
    held_out_fraction: float = DEFAULT_HELD_OUT_FRACTION,
    split_seed: int = DEFAULT_SPLIT_SEED,
    sample_seed: int = DEFAULT_SAMPLE_SEED,
    max_retries: int = 1,
) -> dict[str, Any]:
    """Run the DS-03/DS-04/LY-08/LY-02 fast-vs-slow drift & retrain pilot."""
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty string")
    if not callable(before_classifier) or not callable(after_classifier):
        raise TypeError("before_classifier and after_classifier must be callable")
    if not callable(slow_complete_fn):
        raise TypeError("slow_complete_fn must be callable")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be an int >= 0")

    out_path = validate_output_path(out_dir)
    summary_path = validate_output_path(out_path / "summary.json")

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
    window_size = max(200, total_sentences_sampled)
    before_monitor = DisagreementMonitor(window_size=window_size)
    after_monitor = DisagreementMonitor(window_size=window_size)

    before_signals: dict[str, Signal] = {}
    after_signals: dict[str, Signal] = {}
    before_predictions: dict[str, str] = {}
    after_predictions: dict[str, str] = {}
    content_hashes: dict[str, str] = {}

    now_iso = datetime.now(tz=timezone.utc).isoformat()
    for sec in sampled_sections:
        for sent in sec.sentences:
            b_label, b_conf = before_classifier(sent.vector)
            a_label, a_conf = after_classifier(sent.vector)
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
            a_sig = Signal(
                node_id=sent.node_id,
                level="sentence",
                kind="move",
                value=a_label,
                confidence=float(a_conf),
                method_ref=f"fast_onnx:{after_model_label}",
                layer="provisional",
                computed_at=now_iso,
            )
            before_signals[sent.node_id] = b_sig
            after_signals[sent.node_id] = a_sig
            before_predictions[sent.node_id] = b_label
            after_predictions[sent.node_id] = a_label
            content_hashes[sent.node_id] = sent.content_hash

    slow_latencies_ms: list[float] = []
    parse_error_count = 0
    sections_reviewed = 0
    slow_confirmed_signals: dict[str, Signal] = {}
    slow_layer_records: list[dict[str, Any]] = []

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
            before_monitor.observe(before_signals[nid], confirmed_sig, content_hashes[nid])
            after_monitor.observe(after_signals[nid], confirmed_sig, content_hashes[nid])
            slow_layer_records.append(
                {
                    "node_id": nid,
                    "label": confirmed_sig.value,
                    "source": "slow_layer",
                    "model_version": model_version,
                    "timestamp": time.time(),
                }
            )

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

    summary: dict[str, Any] = {
        "schema": "ds04-live-drift-pilot/1",
        "basis": "LLM-built / public-OOD provisional (expert_count = 0, $0.00 USD, not a gate verdict)",
        "retrain_id": retrain_id,
        "model_version": model_version,
        "before_model": before_model_label,
        "after_model": after_model_label,
        "cost_usd": 0.0,
        "reference_provenance": decision.reference_provenance,
        "expert_count": decision.expert_count,
        "consensus_count": decision.consensus_count,
        "sections_sampled": len(sampled_sections),
        "sections_reviewed": sections_reviewed,
        "sentences_sampled": total_sentences_sampled,
        "sentences_evaluated": sentences_evaluated,
        "slow_layer_latency_ms": _latency_summary(slow_latencies_ms),
        "parse_error_count": parse_error_count,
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_drift_pilot",
        description="Run the offline/local-only DS-03/DS-04/LY-08/LY-02 live drift pilot.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Execute the live fast-vs-slow drift & retrain pilot.")
    run_p.add_argument(
        "--model",
        required=True,
        help="Local llama-swap model id (use $GQ_MODEL inside a gq lease).",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for untracked summary.json (default: {DEFAULT_OUT_DIR}).",
    )
    run_p.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help=f"Public distill directory (default: {DEFAULT_DISTILL_DIR}).",
    )
    run_p.add_argument(
        "--public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_JSONL,
        help=f"Public open-license OOD-01 JSONL (default: {DEFAULT_PUBLIC_JSONL}).",
    )
    run_p.add_argument(
        "--before-onnx",
        type=Path,
        default=DEFAULT_BEFORE_ONNX,
        help=f"Before ONNX fast classifier (default: {DEFAULT_BEFORE_ONNX}).",
    )
    run_p.add_argument(
        "--after-onnx",
        type=Path,
        default=DEFAULT_AFTER_ONNX,
        help=f"After ONNX fast classifier (default: {DEFAULT_AFTER_ONNX}).",
    )
    run_p.add_argument(
        "--base-url",
        default=DEFAULT_GATEWAY_URL,
        help=f"Local/LAN llama-swap gateway base URL (default: {DEFAULT_GATEWAY_URL}).",
    )
    run_p.add_argument(
        "--n-sections",
        type=int,
        default=DEFAULT_N_SECTIONS,
        help=f"Number of held-out multi-sentence sections to sample (default: {DEFAULT_N_SECTIONS}).",
    )
    run_p.add_argument(
        "--max-sentences",
        type=int,
        default=DEFAULT_MAX_SENTENCES_PER_SECTION,
        help=f"Max sentences per sampled section (default: {DEFAULT_MAX_SENTENCES_PER_SECTION}).",
    )
    run_p.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help=f"Deterministic section sampling seed (default: {DEFAULT_SAMPLE_SEED}).",
    )
    run_p.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help=f"Document held-out split seed (default: {DEFAULT_SPLIT_SEED}).",
    )
    run_p.add_argument(
        "--held-out-fraction",
        type=float,
        default=DEFAULT_HELD_OUT_FRACTION,
        help=f"Document held-out fraction (default: {DEFAULT_HELD_OUT_FRACTION}).",
    )
    run_p.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_S}).",
    )
    run_p.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Max retries on slow-layer JSON parse error (default: 1).",
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        before_clf = load_onnx_fast_classifier(args.before_onnx)
        after_clf = load_onnx_fast_classifier(args.after_onnx)
        client = LocalDriftGatewayClient(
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
            slow_complete_fn=client,
            before_model_label=args.before_onnx.name,
            after_model_label=args.after_onnx.name,
            n_sections=args.n_sections,
            max_sentences_per_section=args.max_sentences,
            held_out_fraction=args.held_out_fraction,
            split_seed=args.split_seed,
            sample_seed=args.sample_seed,
            max_retries=args.max_retries,
        )
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
