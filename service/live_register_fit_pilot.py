"""Live offline/local public-OOD register-fit & critic-rerank pilot (VF-04/VF-07/VF-09/RG-01/GE-04).

Exercises ``RG-01`` (``analysis.register_profile.build_genre_profile``), ``VF-04``
(``service.register_fit_check.compare_register_fit`` & ``register_fit_axis_entry``),
``VF-07`` (``service.verify_panel.build_full_panel``), and ``VF-09``
(``service.proposal_rerank.rerank_filtered``) end-to-end on public open-license
OOD-01 sentences without touching any private corpus, private annotations,
``test_half``, or edit logs.

Subcommands (``python3 -m service.live_register_fit_pilot {generate,score}``):

1. ``generate``: deterministically samples ``20`` held-out public OOD-01 sentences
   from ``distill-r313`` (the 9 held-out documents under ``_held_out(..., seed=0, 0.2)``
   joined with public open-license ``public.jsonl``), generates two controlled
   rewrites per sentence via local/RFC1918 ``llama-swap`` (one ``formal_technical``
   register-matched rewrite and one ``casual_colloquial`` off-register rewrite;
   ``40`` total rewrites), and writes atomic ``0o600`` ``rewrites.jsonl`` plus
   counts-only ``generate_meta.json``.
2. ``score``: fits ``RG-01`` ``GenreRegisterProfile`` in a single streaming pass
   over the ``31`` train documents in ``distill-r313``, embeds originals + formal +
   casual rewrites with offline ``BAAI/bge-m3`` (``bf16``, CLS pooling + L2
   normalization, ``local_files_only=True``), verifies ``I2``/``I5``/``I6``/``I8``/``I9``,
   runs ``VF-04`` + ``VF-07`` + ``VF-09``, and writes counts-only atomic ``0o600``
   ``summary.json`` (zero raw text).

Invariants upheld:
- **I2 (same-level only):** sentence-level profile and comparisons; verified by
  confirming ``CrossLevelError`` on a ``level="block"`` query.
- **I5 (expert decides):** reporting-only measurements and ``ordering_kind == "default"``.
- **I6 (gated capabilities default off):** gate ``G-06`` stays OFF by default;
  ``register_fit_axis_entry(..., require_gate=True)`` returns ``status="not_available"``
  with ``0`` active fit entries.
- **I8 & D-197 (no aggregate metric):** zero composite/aggregate metric; all output
  keys checked against ``BANNED_WORDS`` and ``scripts/lint_no_aggregate.py``.
- **I9 (local-only, zero private data):** strictly loopback/RFC1918 gateway with
  proxies and redirects disabled; zero top-level ``numpy``/``torch``/``transformers``
  imports; lazy-imported offline ``BAAI/bge-m3`` (``local_files_only=True``).

Scale and memory bound:
- Streams ``distill-r313/vectors.jsonl`` in a single pass into
  ``build_genre_profile`` (``O(moves * dim + moves * train_docs)`` memory; never
  holds the full corpus in RAM).

Connections:
- Standalone offline pilot CLI; unwired in live proposal UI by design until gate
  ``G-06`` passes and ``UX-01``/``UX-02`` wire it.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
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

from analysis.live_register_style_pilot import (
    DEFAULT_HF_MODEL_DIR,
    MODERNBERT_MARK_NAMES,
    MODERNBERT_ROLE_NAMES,
    STYLE_FEATURE_NAMES,
    StyleFeatureScaler,
    arm_d_block_l2_combined,
    extract_style_features,
)
from analysis.register_profile import (
    DEFAULT_MIN_SUPPORT,
    CrossLevelError,
    GenreRegisterProfile,
    StyleSample,
    build_genre_profile,
)
from analysis.signals import BANNED_WORDS
from analysis.training_set import _held_out, load_document_map
from service.proposal_filter import FilteredCandidate, FilteredProposal
from service.proposal_rerank import ORDERING_KIND, rerank_filtered
from service.register_fit_check import (
    REGISTER_AXIS,
    compare_register_fit,
    register_fit_axis_entry,
)
from service.verify_panel import build_full_panel

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/vf04-register-fit-pilot-r313")
DEFAULT_BASE_URL = "http://192.168.0.94:9292/v1"
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_GENRE = "public_ood_01"
DEFAULT_ABLATION_ALPHAS: tuple[float, ...] = (0.10, 0.25, 0.50)
SENTENCE_LEVEL = "sentence"

PILOT_BASIS = (
    "LLM-built / public-OOD provisional "
    "(expert_count = 0, $0.00 USD, not a G-06 verdict)"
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

_RFC1918_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

_FORMAL_SYSTEM_PROMPT = (
    "You are a technical scientific editor. Rewrite the given sentence in a formal, "
    "precise academic/technical research-paper register. Preserve the exact factual "
    "meaning, technical terms, and any numbers or units. Output ONLY the single "
    "rewritten sentence with no commentary, bullets, or quotation marks."
)
_CASUAL_SYSTEM_PROMPT = (
    "You are rewriting a technical sentence for a casual, chatty everyday conversation "
    "with a friend. Use informal colloquial phrasing, contractions, and a relaxed spoken "
    "tone while keeping the core idea understandable. Output ONLY the single rewritten "
    "sentence with no commentary, bullets, or quotation marks."
)


@dataclass(frozen=True)
class SampledSentence:
    """One deterministically sampled held-out public OOD-01 sentence."""

    node_id: str
    document_id: str
    move: str
    text: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            low = key_str.lower()
            for tok in BANNED_WORDS:
                if tok in low:
                    raise ValueError(
                        f"I8 violation: forbidden token {tok!r} in output key "
                        f"{prefix}{key_str!r}"
                    )
            _assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    _assert_no_i8_keys(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".vf04_pilot_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _write_jsonl_atomic(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".vf04_pilot_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse private/corpus/test_half inputs or inputs outside output/."""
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


def validate_readonly_distill_dir(distill_dir: Path | str) -> Path:
    """Validate that distill_dir is a safe public read-only directory under output/."""
    resolved = Path(distill_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused distill_dir {distill_dir}: contains forbidden private token {bad_tok!r}"
        )
    parts_lower = [p.lower() for p in resolved.parts]
    if "output" not in parts_lower:
        raise ValueError(
            f"refused distill_dir {distill_dir}: must reside under an output/ directory"
        )
    if not resolved.is_dir():
        raise ValueError(f"distill_dir does not exist: {resolved}")
    return resolved


def validate_safe_out_dir(
    out_dir: Path | str,
    *,
    readonly_dirs: Sequence[Path | str] = (DEFAULT_DISTILL_DIR,),
) -> Path:
    """Refuse private paths, tracked repo paths outside output/, and read-only dirs."""
    resolved = Path(out_dir).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused output path {out_dir}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if resolved == root or resolved.is_relative_to(root):
            output_root = (root / "output").resolve()
            if not (resolved == output_root or resolved.is_relative_to(output_root)):
                raise ValueError(
                    f"refused: output path {out_dir} lies inside tracked repository {root} "
                    "outside output/"
                )
    for ro in readonly_dirs:
        ro_resolved = Path(ro).resolve()
        if resolved == ro_resolved or resolved.is_relative_to(ro_resolved):
            raise ValueError(
                f"refused: output path {out_dir} targets read-only directory {ro_resolved}"
            )
    return resolved


def validate_local_gateway_url(base_url: str | None = None) -> str:
    """Validate strictly loopback or RFC1918 local LAN gateway URL (I9)."""
    raw = (base_url or "").strip()
    if not raw:
        env_url = _read_local_env_var("LLAMASWAP_URL").rstrip("/")
        raw = f"{env_url}/v1" if env_url else DEFAULT_BASE_URL
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"refused gateway URL with unsupported scheme {parsed.scheme!r}"
        )
    if parsed.username or parsed.password:
        raise ValueError("refused gateway URL containing embedded credentials")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("refused gateway URL without hostname")

    is_allowed = host == "localhost"
    if not is_allowed:
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            is_allowed = False
        else:
            if getattr(addr, "ipv4_mapped", None) is not None:
                is_allowed = False
            elif addr.is_loopback:
                is_allowed = True
            elif isinstance(addr, ipaddress.IPv4Address):
                is_allowed = any(addr in net for net in _RFC1918_NETWORKS)
    if not is_allowed:
        raise ValueError(
            f"refused non-local/non-RFC1918 gateway host {host!r} (invariant I9)"
        )
    return raw.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse any HTTP redirect from the local gateway."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        raise ValueError(f"refused HTTP redirect ({code}) from local gateway")


def _read_local_env_var(name: str) -> str:
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    for env_file in (MAIN_REPO_ROOT / ".env", Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and key.strip() == name:
                    return value.strip().strip("\"'")
    return ""


def _resolve_local_api_key(explicit_key: str | None = None) -> str:
    if explicit_key is not None:
        return explicit_key.strip()
    for key_name in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        val = _read_local_env_var(key_name)
        if val:
            return val
    return ""


def _make_local_transport(
    *, timeout_s: float = 120.0
) -> Callable[[urllib.request.Request], Any]:
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirect(),
    )

    def _transport(request: urllib.request.Request) -> Any:
        return opener.open(request, timeout=timeout_s)

    return _transport


def _clean_llm_reply(raw: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
    if not cleaned:
        return ""
    # Take first non-empty line if the model appended extra commentary lines
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first = lines[0] if lines else ""
    if len(first) >= 2 and first[0] == first[-1] and first[0] in ('"', "'"):
        first = first[1:-1].strip()
    return first


def call_local_chat_completion(
    *,
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "",
    max_tokens: int = 256,
    temperature: float = 0.0,
    seed: int = 0,
    timeout_s: float = 120.0,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> tuple[str, float]:
    """Send one OpenAI-compatible chat completion request to local/RFC1918 llama-swap."""
    validated_url = validate_local_gateway_url(base_url)
    endpoint = f"{validated_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    active_transport = transport or _make_local_transport(timeout_s=timeout_s)
    t0 = time.perf_counter()
    with active_transport(request) as resp:
        raw_body = resp.read().decode("utf-8")
    elapsed_s = round(time.perf_counter() - t0, 4)

    parsed = json.loads(raw_body)
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("local gateway returned empty choices")
    msg = choices[0].get("message", {})
    content = msg.get("content", "")
    if not isinstance(content, str):
        raise ValueError("local gateway returned non-string message content")
    return _clean_llm_reply(content), elapsed_s


def _current_gq_lease_id() -> str | None:
    return os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")


def _thread_caps_env() -> dict[str, str | None]:
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def _safe_l2_normalize_nonzero(values: Sequence[float]) -> tuple[float, ...]:
    floats = tuple(float(x) for x in values)
    if not floats:
        raise ValueError("vector must be non-empty")
    norm = math.sqrt(math.fsum(x * x for x in floats))
    if norm <= 1e-12:
        inv = 1.0 / math.sqrt(len(floats))
        return tuple(inv for _ in floats)
    return tuple(x / norm for x in floats)


def _style_vec(sentence: str) -> tuple[float, ...]:
    feats = extract_style_features(sentence)
    return tuple(float(feats[name]) for name in STYLE_FEATURE_NAMES)


def _parse_alphas(raw_alphas: Sequence[float] | str) -> tuple[float, ...]:
    if isinstance(raw_alphas, str):
        parts = [p.strip() for p in raw_alphas.split(",") if p.strip()]
        vals = [float(p) for p in parts]
    else:
        vals = [float(x) for x in raw_alphas]
    if not vals:
        raise ValueError("alphas must be non-empty")
    out: list[float] = []
    for alpha in vals:
        if not math.isfinite(alpha) or not (0.0 <= alpha <= 1.0):
            raise ValueError(
                f"alpha must be finite float in [0.0, 1.0], got {alpha!r}"
            )
        out.append(alpha)
    return tuple(out)


def _alpha_key(alpha: float) -> str:
    return f"{alpha:g}"


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _load_public_sentence_texts(public_jsonl: Path | str) -> dict[str, str]:
    """Stream public open-license JSONL, validate metadata, return node_id -> text."""
    resolved = validate_public_input_path(public_jsonl)
    texts: dict[str, str] = {}
    with resolved.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{resolved}: line {lineno}: expected JSON object")
            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{resolved}: line {lineno}: missing 'doc'")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved}: line {lineno}: forbidden marker {tok!r} in doc"
                    )
            use_val = str(row.get("use", "")).strip()
            if not use_val or use_val.lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden or missing 'use' {use_val!r}"
                )
            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved}: line {lineno}: forbidden 'source' {src_val!r}"
                )
            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{resolved}: line {lineno}: 'paragraphs' must be list")
            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    raise ValueError(f"{resolved}: line {lineno}: paragraph must be dict")
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    para_sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    para_sents = _segment_sentences_deterministic(str(para.get("text", "")))
                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in texts:
                        node_id = f"{node_id}__r{lineno}"
                    texts[node_id] = sent_text
    if not texts:
        raise ValueError(f"{resolved}: no public sentences extracted")
    return texts


def _stream_distill_labels(labels_path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{labels_path}:{lineno}: expected JSON object")
            node_id = row.get("node_id")
            label = row.get("label")
            if not isinstance(node_id, str) or not isinstance(label, str):
                raise ValueError(f"{labels_path}:{lineno}: invalid node_id/label")
            labels[node_id] = label
    return labels


def _deterministic_rank(seed: int, node_id: str) -> str:
    return hashlib.sha256(f"{seed}:{node_id}".encode("utf-8")).hexdigest()


def sample_held_out_sentences(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    count: int = 20,
    seed: int = 0,
    held_out_fraction: float = 0.2,
) -> tuple[list[SampledSentence], dict[str, Any]]:
    """Deterministically sample ``count`` held-out public OOD-01 sentences."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be int >= 1, got {count!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")

    resolved_public = validate_public_input_path(public_jsonl)
    resolved_distill = validate_readonly_distill_dir(distill_dir)
    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    for req in (docs_path, labels_path):
        if not req.is_file():
            raise ValueError(f"missing required distill file: {req}")

    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    texts = _load_public_sentence_texts(resolved_public)

    all_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_docs if not _held_out(d, seed, held_out_fraction)}
    held_out_docs = {d for d in all_docs if _held_out(d, seed, held_out_fraction)}
    if not train_docs or not held_out_docs:
        raise ValueError(
            f"invalid split: train_docs={len(train_docs)}, held_out_docs={len(held_out_docs)}"
        )

    preferred_by_doc: dict[str, list[SampledSentence]] = defaultdict(list)
    fallback_by_doc: dict[str, list[SampledSentence]] = defaultdict(list)
    for node_id, doc_id in doc_map.items():
        if doc_id not in held_out_docs:
            continue
        text = texts.get(node_id)
        move = labels.get(node_id)
        if not text or not move:
            continue
        item = SampledSentence(
            node_id=node_id, document_id=doc_id, move=move, text=text
        )
        n_words = len(text.split())
        if 10 <= n_words <= 60:
            preferred_by_doc[doc_id].append(item)
        else:
            fallback_by_doc[doc_id].append(item)

    ordered_by_doc: dict[str, list[SampledSentence]] = {}
    for doc_id in sorted(held_out_docs):
        pref = sorted(
            preferred_by_doc.get(doc_id, []),
            key=lambda s: (_deterministic_rank(seed, s.node_id), s.node_id),
        )
        fb = sorted(
            fallback_by_doc.get(doc_id, []),
            key=lambda s: (_deterministic_rank(seed, s.node_id), s.node_id),
        )
        ordered_by_doc[doc_id] = pref + fb

    sampled: list[SampledSentence] = []
    round_idx = 0
    while len(sampled) < count:
        added_this_round = False
        for doc_id in sorted(held_out_docs):
            bucket = ordered_by_doc[doc_id]
            if round_idx < len(bucket):
                sampled.append(bucket[round_idx])
                added_this_round = True
                if len(sampled) >= count:
                    break
        if not added_this_round:
            break
        round_idx += 1

    if len(sampled) < count:
        raise ValueError(
            f"requested {count} held-out sentences, only {len(sampled)} available"
        )

    stats = {
        "total_documents": len(all_docs),
        "train_documents": len(train_docs),
        "held_out_documents": len(held_out_docs),
        "sampled_documents": len({s.document_id for s in sampled}),
        "sampled_sentences": len(sampled),
        "seed": seed,
        "held_out_fraction": held_out_fraction,
    }
    return sampled, stats


def run_generate(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    base_url: str | None = None,
    model: str,
    count: int = 20,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    max_tokens: int = 256,
    temperature: float = 0.0,
    api_key: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Step A: generate formal_technical and casual_colloquial rewrites via local llama-swap."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    safe_out = validate_safe_out_dir(
        out_dir, readonly_dirs=(DEFAULT_DISTILL_DIR, distill_dir)
    )
    resolved_url = validate_local_gateway_url(base_url)
    resolved_key = _resolve_local_api_key(api_key)

    sampled, sample_stats = sample_held_out_sentences(
        public_jsonl=public_jsonl,
        distill_dir=distill_dir,
        count=count,
        seed=seed,
        held_out_fraction=held_out_fraction,
    )

    t_start = time.perf_counter()
    records: list[dict[str, Any]] = []
    ok_pairs = 0
    error_pairs = 0

    for item in sampled:
        formal_prompt = (
            "Rewrite the following sentence in a formal, precise technical/academic "
            f"register:\n\n{item.text}"
        )
        casual_prompt = (
            "Rewrite the following sentence in casual, chatty, colloquial everyday "
            f"spoken English:\n\n{item.text}"
        )
        try:
            formal_text, formal_lat = call_local_chat_completion(
                base_url=resolved_url,
                model=model,
                system_prompt=_FORMAL_SYSTEM_PROMPT,
                user_prompt=formal_prompt,
                api_key=resolved_key,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed,
                transport=transport,
            )
            casual_text, casual_lat = call_local_chat_completion(
                base_url=resolved_url,
                model=model,
                system_prompt=_CASUAL_SYSTEM_PROMPT,
                user_prompt=casual_prompt,
                api_key=resolved_key,
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + 1,
                transport=transport,
            )
            status = "ok" if (formal_text and casual_text) else "error"
            if status == "ok":
                ok_pairs += 1
            else:
                error_pairs += 1
        except (OSError, ValueError, urllib.error.URLError) as exc:
            formal_text, formal_lat = "", 0.0
            casual_text, casual_lat = "", 0.0
            status = f"error:{type(exc).__name__}"
            error_pairs += 1

        records.append(
            {
                "node_id": item.node_id,
                "document_id": item.document_id,
                "move": item.move,
                "original_text": item.text,
                "formal_text": formal_text,
                "casual_text": casual_text,
                "formal_latency_s": formal_lat,
                "casual_latency_s": casual_lat,
                "status": status,
            }
        )

    elapsed_s = round(time.perf_counter() - t_start, 4)
    rewrites_path = safe_out / "rewrites.jsonl"
    _write_jsonl_atomic(rewrites_path, records)

    meta: dict[str, Any] = {
        "schema": "vf04-register-fit-pilot-generate/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "model": model,
        "base_url": resolved_url,
        "sampling": sample_stats,
        "counts": {
            "sampled_sentences": len(sampled),
            "ok_pairs": ok_pairs,
            "error_pairs": error_pairs,
            "total_rewrites": ok_pairs * 2,
        },
        "elapsed_s": elapsed_s,
        "gq_lease_id": _current_gq_lease_id(),
        "rewrites_jsonl": {
            "path": str(rewrites_path),
            "sha256": _sha256_file(rewrites_path),
            "bytes": rewrites_path.stat().st_size,
        },
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "generate_meta.json", meta)
    return meta


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Lazy-import offline GPU BGE-M3 CLS+L2 sentence embedder (local_files_only=True)."""
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"unsupported precision {precision!r}")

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
    peak_vram_mb = round(
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2
    )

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


def _iter_train_style_samples(
    *,
    vectors_path: Path,
    doc_map: Mapping[str, str],
    labels: Mapping[str, str],
    train_docs: set[str],
    genre: str,
) -> Iterable[StyleSample]:
    """Stream train-doc StyleSamples from vectors.jsonl without retaining corpus vectors."""
    with vectors_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{vectors_path}:{lineno}: expected JSON object")
            node_id = row.get("node_id")
            if not isinstance(node_id, str):
                raise ValueError(f"{vectors_path}:{lineno}: missing node_id")
            doc_id = doc_map.get(node_id)
            if doc_id is None or doc_id not in train_docs:
                continue
            move = labels.get(node_id)
            if not move:
                continue
            vec = row.get("vector")
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"{vectors_path}:{lineno}: invalid vector")
            yield StyleSample(
                document_id=doc_id,
                genre=genre,
                move=move,
                level=SENTENCE_LEVEL,
                vector=tuple(float(x) for x in vec),
            )


def _summarize_dist(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }
    ordered = sorted(float(v) for v in values)
    std_val = statistics.stdev(ordered) if len(ordered) >= 2 else 0.0
    return {
        "count": len(ordered),
        "mean": round(statistics.fmean(ordered), 6),
        "median": round(statistics.median(ordered), 6),
        "std": round(std_val, 6),
        "min": round(ordered[0], 6),
        "max": round(ordered[-1], 6),
    }


def _compute_auroc_lower_is_better(
    formal_dists: Sequence[float], casual_dists: Sequence[float]
) -> float | None:
    """Compute ROC-AUC for separating formal (lower distance) from casual (higher distance)."""
    if not formal_dists or not casual_dists:
        return None
    wins = 0.0
    total = len(formal_dists) * len(casual_dists)
    for f_d in formal_dists:
        for c_d in casual_dists:
            if f_d < c_d:
                wins += 1.0
            elif f_d == c_d:
                wins += 0.5
    return round(wins / total, 6)


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def run_score(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    genre: str = DEFAULT_GENRE,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    min_support: int = DEFAULT_MIN_SUPPORT,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Step B: fit RG-01 profile on train docs, embed rewrites, run VF-04/VF-07/VF-09."""
    safe_out = validate_safe_out_dir(
        out_dir, readonly_dirs=(DEFAULT_DISTILL_DIR, distill_dir)
    )
    resolved_distill = validate_readonly_distill_dir(distill_dir)

    rewrites_path = safe_out / "rewrites.jsonl"
    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    for req in (rewrites_path, docs_path, labels_path, vectors_path):
        if not req.is_file():
            raise ValueError(f"required input file missing: {req}")

    t_start = time.perf_counter()

    # Load generated rewrite pairs
    ok_rows: list[dict[str, Any]] = []
    total_rows = 0
    with rewrites_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            total_rows += 1
            row = json.loads(stripped)
            if (
                row.get("status") == "ok"
                and row.get("original_text")
                and row.get("formal_text")
                and row.get("casual_text")
            ):
                ok_rows.append(row)
    if not ok_rows:
        raise ValueError(f"no accepted (status='ok') rewrite pairs in {rewrites_path}")

    # Build RG-01 GenreRegisterProfile on train docs in a single streaming pass
    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    all_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_docs if not _held_out(d, seed, held_out_fraction)}
    eval_docs = {str(r["document_id"]) for r in ok_rows}
    zero_doc_leakage = train_docs.isdisjoint(eval_docs)
    if not zero_doc_leakage:
        raise AssertionError("document leakage between train profile and eval rewrites")

    t_prof = time.perf_counter()
    profile: GenreRegisterProfile = build_genre_profile(
        _iter_train_style_samples(
            vectors_path=vectors_path,
            doc_map=doc_map,
            labels=labels,
            train_docs=train_docs,
            genre=genre,
        ),
        genre=genre,
        level=SENTENCE_LEVEL,
        min_support=min_support,
    )
    profile_fit_s = round(time.perf_counter() - t_prof, 4)
    train_samples_total = sum(mp.sample_count for mp in profile.profiles.values())

    # Embed 20 originals + 20 formal + 20 casual
    flat_texts: list[str] = []
    for row in ok_rows:
        flat_texts.append(str(row["original_text"]))
        flat_texts.append(str(row["formal_text"]))
        flat_texts.append(str(row["casual_text"]))

    if embed_fn is not None:
        t_emb = time.perf_counter()
        vectors = [[float(x) for x in v] for v in embed_fn(flat_texts)]
        embed_info: dict[str, Any] = {
            "model_id": model_id,
            "dim": len(vectors[0]) if vectors else 0,
            "precision": "injected",
            "device": "cpu",
            "card": "injected",
            "load_s": 0.0,
            "infer_s": round(time.perf_counter() - t_emb, 4),
            "peak_vram_mb": 0.0,
            "batch_size": batch_size,
        }
    else:
        vectors, embed_info = _embed_bge_m3_cuda(
            flat_texts,
            model_id=model_id,
            precision=precision,
            batch_size=batch_size,
            max_length=max_length,
        )

    if len(vectors) != len(flat_texts):
        raise ValueError(
            f"embedding count {len(vectors)} != text count {len(flat_texts)}"
        )

    # Verify I2: CrossLevelError raised on block-level query against sentence profile
    i2_verified = False
    try:
        compare_register_fit(
            profile,
            level="block",
            move=str(ok_rows[0]["move"]),
            original_vector=vectors[0],
            candidate_vector=vectors[1],
            node_id=f"{ok_rows[0]['node_id']}:i2check",
        )
    except CrossLevelError:
        i2_verified = True
    if not i2_verified:
        raise AssertionError("I2 CrossLevelError check did not raise as expected")

    # Run VF-04, VF-07, and VF-09 on each pair
    orig_dists: list[float] = []
    formal_dists: list[float] = []
    casual_dists: list[float] = []
    formal_imprs: list[float] = []
    casual_imprs: list[float] = []
    paired_formal_closer = 0
    unknown_move_skipped = 0

    active_fit_when_gated = 0
    gated_checks_total = 0
    formal_ranked_first = 0
    evaluated_proposals = 0
    all_ordering_default = True

    for idx, row in enumerate(ok_rows):
        node_id = str(row["node_id"])
        move = str(row["move"])
        orig_text = str(row["original_text"])
        formal_text = str(row["formal_text"])
        casual_text = str(row["casual_text"])

        orig_vec = vectors[idx * 3]
        formal_vec = vectors[idx * 3 + 1]
        casual_vec = vectors[idx * 3 + 2]

        # I6 default-OFF check (require_gate=True)
        for cand_tag, cand_vec in (("formal", formal_vec), ("casual", casual_vec)):
            gated_entry = register_fit_axis_entry(
                profile,
                level=SENTENCE_LEVEL,
                move=move,
                original_vector=orig_vec,
                candidate_vector=cand_vec,
                node_id=f"{node_id}:{cand_tag}:gated",
                require_gate=True,
            )
            gated_checks_total += 1
            if gated_entry.status != "not_available" or gated_entry.value is not None:
                active_fit_when_gated += 1

        comp_formal = compare_register_fit(
            profile,
            level=SENTENCE_LEVEL,
            move=move,
            original_vector=orig_vec,
            candidate_vector=formal_vec,
            node_id=f"{node_id}:formal",
        )
        comp_casual = compare_register_fit(
            profile,
            level=SENTENCE_LEVEL,
            move=move,
            original_vector=orig_vec,
            candidate_vector=casual_vec,
            node_id=f"{node_id}:casual",
        )
        if comp_formal is None or comp_casual is None:
            unknown_move_skipped += 1
            continue

        orig_dists.append(comp_formal.distance_before)
        formal_dists.append(comp_formal.distance_after)
        casual_dists.append(comp_casual.distance_after)
        formal_imprs.append(comp_formal.improvement)
        casual_imprs.append(comp_casual.improvement)
        if comp_formal.distance_after < comp_casual.distance_after:
            paired_formal_closer += 1

        # VF-07 build_full_panel (gated check + provisional pilot panel)
        gated_panel = build_full_panel(
            orig_text,
            formal_text,
            register_kwargs={
                "profile": profile,
                "level": SENTENCE_LEVEL,
                "move": move,
                "original_vector": orig_vec,
                "candidate_vector": formal_vec,
                "node_id": f"{node_id}:formal:panel_gated",
            },
            require_gate=True,
        )
        if gated_panel.entry(REGISTER_AXIS).status != "not_available":
            active_fit_when_gated += 1

        formal_panel = build_full_panel(
            orig_text,
            formal_text,
            register_kwargs={
                "profile": profile,
                "level": SENTENCE_LEVEL,
                "move": move,
                "original_vector": orig_vec,
                "candidate_vector": formal_vec,
                "node_id": f"{node_id}:formal",
            },
            require_gate=False,
        )
        casual_panel = build_full_panel(
            orig_text,
            casual_text,
            register_kwargs={
                "profile": profile,
                "level": SENTENCE_LEVEL,
                "move": move,
                "original_vector": orig_vec,
                "candidate_vector": casual_vec,
                "node_id": f"{node_id}:casual",
            },
            require_gate=False,
        )

        # VF-09 rerank_filtered: place casual at index 0, formal at index 1 so
        # tie-breaking by input index cannot accidentally favor formal.
        filtered = FilteredProposal(
            visible=(
                FilteredCandidate(
                    index=0, text=casual_text, panel=casual_panel, hidden=False, reason=None
                ),
                FilteredCandidate(
                    index=1, text=formal_text, panel=formal_panel, hidden=False, reason=None
                ),
            ),
            hidden=(),
            hidden_count=0,
            gate_active=False,
            threshold=0.5,
        )
        reranked = rerank_filtered(filtered)
        evaluated_proposals += 1
        if reranked.ordering_kind != ORDERING_KIND:
            all_ordering_default = False
        if reranked.visible and reranked.visible[0].candidate.index == 1:
            formal_ranked_first += 1

    evaluated_pairs = len(formal_dists)
    if evaluated_pairs == 0:
        raise ValueError("zero pairs evaluated (all moves absent from train profile)")

    gen_meta = _read_optional_json(safe_out / "generate_meta.json")
    eval_elapsed_s = round(time.perf_counter() - t_start, 4)

    summary: dict[str, Any] = {
        "schema": "vf04-register-fit-pilot-summary/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g06_gate_passed": False,
        "offline": True,
        "private_corpus_touched": False,
        "test_half_touched": False,
        "profile": {
            "genre": genre,
            "level": SENTENCE_LEVEL,
            "dimension": profile.dimension,
            "min_support": min_support,
            "train_documents": len(train_docs),
            "train_samples": train_samples_total,
            "held_out_documents": len(eval_docs),
            "zero_doc_leakage": zero_doc_leakage,
            "moves_in_profile": len(profile.profiles),
            "fit_s": profile_fit_s,
        },
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i5_reporting_only_ordering_default": all_ordering_default,
            "i6_g06_default_off_verified": (
                active_fit_when_gated == 0 and gated_checks_total > 0
            ),
            "i6_active_fit_entries_when_gated": active_fit_when_gated,
            "i6_gated_checks_run": gated_checks_total,
            "i8_no_aggregate_metric": True,
            "i9_local_only": True,
        },
        "register_fit_metrics": {
            "total_rewrite_rows": total_rows,
            "ok_rewrite_pairs": len(ok_rows),
            "evaluated_pairs": evaluated_pairs,
            "unknown_move_skipped": unknown_move_skipped,
            "original_distance": _summarize_dist(orig_dists),
            "formal_distance": _summarize_dist(formal_dists),
            "casual_distance": _summarize_dist(casual_dists),
            "formal_improvement_vs_original": _summarize_dist(formal_imprs),
            "casual_improvement_vs_original": _summarize_dist(casual_imprs),
            "paired_formal_closer_count": paired_formal_closer,
            "paired_formal_win_rate": round(paired_formal_closer / evaluated_pairs, 6),
            "formal_vs_casual_auroc": _compute_auroc_lower_is_better(
                formal_dists, casual_dists
            ),
        },
        "vf09_rerank": {
            "evaluated_proposals": evaluated_proposals,
            "formal_ranked_first_count": formal_ranked_first,
            "formal_ranked_first_rate": round(
                formal_ranked_first / evaluated_proposals, 6
            ),
            "ordering_kind": ORDERING_KIND,
            "input_order": ["casual_colloquial", "formal_technical"],
        },
        "embedding": embed_info,
        "generate_meta": (
            None
            if gen_meta is None
            else {
                "model": gen_meta.get("model"),
                "base_url": gen_meta.get("base_url"),
                "elapsed_s": gen_meta.get("elapsed_s"),
                "gq_lease_id": gen_meta.get("gq_lease_id"),
                "counts": gen_meta.get("counts"),
            }
        ),
        "gq_leases": {
            "step_a_generate": None if gen_meta is None else gen_meta.get("gq_lease_id"),
            "step_b_eval": _current_gq_lease_id(),
        },
        "artifacts": {
            "rewrites_jsonl": {
                "path": str(rewrites_path),
                "sha256": _sha256_file(rewrites_path),
                "bytes": rewrites_path.stat().st_size,
            },
            "distill_documents_jsonl": {
                "path": str(docs_path),
                "sha256": _sha256_file(docs_path),
                "bytes": docs_path.stat().st_size,
            },
            "distill_labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
            },
            "distill_vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "bytes": vectors_path.stat().st_size,
            },
        },
        "eval_elapsed_s": eval_elapsed_s,
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "summary.json", summary)
    return summary


def _score_modernbert_gpu(
    items: Sequence[tuple[str, str]],
    *,
    hf_model_dir: Path,
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Lazy-import offline ModernBertFastPathScorer helper (bf16 SDPA on CUDA, I9)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch
    from analysis.modernbert_fast_path import ModernBertFastPathScorer, SectionNode

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required when device='cuda'")
        cuda_dev = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(cuda_dev)
        device_label = torch.cuda.get_device_name(cuda_dev)
    else:
        device_label = "cpu"

    t_load_0 = time.perf_counter()
    fast_scorer = ModernBertFastPathScorer(
        hf_model_dir,
        device=device,
        precision=precision,
        operating_point=operating_point,
        apply_d191_overrides=True,
        warmup_passes=2,
    )
    load_s = round(time.perf_counter() - t_load_0, 4)

    role_names = tuple(fast_scorer.metadata.role_classes)
    mark_names = tuple(fast_scorer.metadata.marks)

    per_key: dict[str, dict[str, Any]] = {}
    t_infer_0 = time.perf_counter()
    for key, text in items:
        node = SectionNode(node_id=key, text=text, level=SENTENCE_LEVEL)
        preds = fast_scorer.score_section(key, (node,), live=False)
        pred = preds[key]
        per_key[key] = {
            "role_label": str(pred.role_label),
            "role_confidence": float(pred.role_confidence),
            "role_accepted": bool(pred.role_accepted),
            "role_probs": {r: float(pred.role_probs[r]) for r in role_names},
            "mark_probs": {m: float(pred.marks[m]["p"]) for m in mark_names},
        }
    if device == "cuda":
        torch.cuda.synchronize()
        peak_vram_mb: float | None = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2
        )
    else:
        peak_vram_mb = None
    infer_s = round(time.perf_counter() - t_infer_0, 4)

    hw_meta: dict[str, Any] = {
        "model_version": fast_scorer.model_version,
        "operating_point": fast_scorer.operating_point,
        "device": device_label,
        "precision": fast_scorer.precision,
        "role_names": list(role_names),
        "mark_names": list(mark_names),
        "peak_vram_mb": peak_vram_mb,
        "load_s": load_s,
        "infer_s": infer_s,
    }

    del fast_scorer
    if device == "cuda":
        torch.cuda.empty_cache()

    return per_key, hw_meta


def _load_ok_rewrites(rewrites_path: Path) -> tuple[list[dict[str, Any]], int]:
    ok_rows: list[dict[str, Any]] = []
    total_rows = 0
    with rewrites_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            total_rows += 1
            row = json.loads(stripped)
            if (
                row.get("status") == "ok"
                and row.get("original_text")
                and row.get("formal_text")
                and row.get("casual_text")
            ):
                ok_rows.append(row)
    if not ok_rows:
        raise ValueError(f"no accepted (status='ok') rewrite pairs in {rewrites_path}")
    return ok_rows, total_rows


def _pack_epistemic_vector(entry: Mapping[str, Any]) -> list[float]:
    raw_roles = entry.get("role_probs")
    raw_marks = entry.get("mark_probs")
    if not isinstance(raw_roles, Mapping) or not isinstance(raw_marks, Mapping):
        raise ValueError("ModernBERT entry missing role_probs or mark_probs mapping")
    vec: list[float] = []
    for role in MODERNBERT_ROLE_NAMES:
        if role not in raw_roles:
            raise ValueError(f"missing required role probability {role!r}")
        vec.append(round(float(raw_roles[role]), 6))
    for mark in MODERNBERT_MARK_NAMES:
        if mark not in raw_marks:
            raise ValueError(f"missing required mark probability {mark!r}")
        vec.append(round(float(raw_marks[mark]), 6))
    return vec


def run_extract_modernbert(
    *,
    rewrites: Path | str = DEFAULT_OUT_DIR / "rewrites.jsonl",
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    hf_model_dir: Path | str = DEFAULT_HF_MODEL_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR / "modernbert",
    device: str = "cuda",
    precision: str | None = None,
    operating_point: str = "strict_5pct",
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    bge_precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    gq_lease_id: str | None = None,
    modernbert_scorer: Callable[..., tuple[dict[str, dict[str, Any]], dict[str, Any]]] | None = None,
    bge_embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Extract ModernBERT 17-dim epistemic vectors + held-out BGE-M3 vectors (zero prose)."""
    resolved_rewrites = validate_public_input_path(rewrites)
    resolved_distill = validate_readonly_distill_dir(distill_dir)
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_hf = validate_readonly_distill_dir(hf_model_dir)
    safe_out = validate_safe_out_dir(
        out_dir,
        readonly_dirs=(DEFAULT_DISTILL_DIR, resolved_distill, resolved_hf),
    )
    if safe_out.resolve() == resolved_rewrites.parent.resolve():
        raise ValueError(
            f"refused: out_dir {safe_out} must not overwrite existing rewrite dir "
            f"{resolved_rewrites.parent}"
        )

    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    for req in (docs_path, labels_path, vectors_path):
        if not req.is_file():
            raise ValueError(f"required distill file missing: {req}")

    t_start = time.perf_counter()
    ok_rows, total_rows = _load_ok_rewrites(resolved_rewrites)
    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    texts = _load_public_sentence_texts(resolved_public)

    all_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_docs if not _held_out(d, seed, held_out_fraction)}
    eval_docs = {str(r["document_id"]) for r in ok_rows}
    if not train_docs.isdisjoint(eval_docs):
        raise AssertionError("document leakage between train split and held-out rewrites")

    train_items: list[tuple[str, str]] = []
    for node_id in sorted(doc_map):
        doc_id = doc_map[node_id]
        if doc_id not in train_docs:
            continue
        if node_id not in labels:
            continue
        text = texts.get(node_id)
        if not text:
            continue
        train_items.append((node_id, text))
    if not train_items:
        raise ValueError("no train sentences matched between distill_dir and public_jsonl")

    held_out_items: list[tuple[str, str]] = []
    held_out_bge_texts: list[str] = []
    for row in ok_rows:
        node_id = str(row["node_id"])
        for var, field in (
            ("original", "original_text"),
            ("formal", "formal_text"),
            ("casual", "casual_text"),
        ):
            txt = str(row[field])
            held_out_items.append((f"{node_id}::{var}", txt))
            held_out_bge_texts.append(txt)

    active_mb = modernbert_scorer or _score_modernbert_gpu
    per_key, mb_meta = active_mb(
        train_items + held_out_items,
        hf_model_dir=resolved_hf,
        device=device,
        precision=precision,
        operating_point=operating_point,
    )

    train_epistemic: dict[str, list[float]] = {}
    for node_id, _text in train_items:
        entry = per_key.get(node_id)
        if entry is None:
            raise RuntimeError(f"missing ModernBERT output for train node {node_id!r}")
        train_epistemic[node_id] = _pack_epistemic_vector(entry)

    if bge_embed_fn is not None:
        t_bge = time.perf_counter()
        bge_vectors = [[float(x) for x in v] for v in bge_embed_fn(held_out_bge_texts)]
        bge_info: dict[str, Any] = {
            "model_id": model_id,
            "dim": len(bge_vectors[0]) if bge_vectors else 0,
            "precision": "injected",
            "device": "cpu",
            "card": "injected",
            "load_s": 0.0,
            "infer_s": round(time.perf_counter() - t_bge, 4),
            "peak_vram_mb": 0.0,
            "batch_size": batch_size,
        }
    else:
        bge_vectors, bge_info = _embed_bge_m3_cuda(
            held_out_bge_texts,
            model_id=model_id,
            precision=bge_precision,
            batch_size=batch_size,
            max_length=max_length,
        )

    if len(bge_vectors) != len(held_out_bge_texts):
        raise ValueError(
            f"BGE-M3 embedding count {len(bge_vectors)} != text count {len(held_out_bge_texts)}"
        )

    held_out_records: list[dict[str, Any]] = []
    for idx, row in enumerate(ok_rows):
        node_id = str(row["node_id"])
        doc_id = str(row["document_id"])
        move = str(row["move"])
        epi_map: dict[str, list[float]] = {}
        for var in ("original", "formal", "casual"):
            key = f"{node_id}::{var}"
            entry = per_key.get(key)
            if entry is None:
                raise RuntimeError(f"missing ModernBERT output for held-out key {key!r}")
            epi_map[var] = _pack_epistemic_vector(entry)
        held_out_records.append(
            {
                "node_id": node_id,
                "document_id": doc_id,
                "move": move,
                "level": SENTENCE_LEVEL,
                "epistemic": epi_map,
                "bge_m3": {
                    "original": [round(float(x), 6) for x in bge_vectors[idx * 3]],
                    "formal": [round(float(x), 6) for x in bge_vectors[idx * 3 + 1]],
                    "casual": [round(float(x), 6) for x in bge_vectors[idx * 3 + 2]],
                },
            }
        )

    mb_vram = mb_meta.get("peak_vram_mb")
    bge_vram = bge_info.get("peak_vram_mb")
    vram_vals = [float(v) for v in (mb_vram, bge_vram) if v is not None]
    peak_vram_mb = round(max(vram_vals), 2) if vram_vals else None
    elapsed_s = round(time.perf_counter() - t_start, 4)
    resolved_lease = gq_lease_id or _current_gq_lease_id()

    payload: dict[str, Any] = {
        "schema": "vf04-modernbert-ablation-features/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "local_files_only": True,
        "seed": seed,
        "held_out_fraction": held_out_fraction,
        "role_names": list(MODERNBERT_ROLE_NAMES),
        "mark_names": list(MODERNBERT_MARK_NAMES),
        "epistemic_dim": len(MODERNBERT_ROLE_NAMES) + len(MODERNBERT_MARK_NAMES),
        "bge_m3_dim": int(bge_info["dim"]),
        "counts": {
            "train_documents": len(train_docs),
            "train_sentences": len(train_epistemic),
            "held_out_documents": len(eval_docs),
            "total_rewrite_rows": total_rows,
            "held_out_pairs": len(held_out_records),
            "held_out_sentences": len(held_out_records) * 3,
        },
        "modernbert": mb_meta,
        "bge_m3": bge_info,
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": elapsed_s,
        "gq_lease_id": resolved_lease,
        "thread_caps": _thread_caps_env(),
        "inputs": {
            "rewrites_jsonl": {
                "path": str(resolved_rewrites),
                "sha256": _sha256_file(resolved_rewrites),
                "bytes": resolved_rewrites.stat().st_size,
            },
            "public_jsonl": {
                "path": str(resolved_public),
                "sha256": _sha256_file(resolved_public),
                "bytes": resolved_public.stat().st_size,
            },
            "distill_documents_jsonl": {
                "path": str(docs_path),
                "sha256": _sha256_file(docs_path),
                "bytes": docs_path.stat().st_size,
            },
            "distill_labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
            },
            "distill_vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "bytes": vectors_path.stat().st_size,
            },
            "hf_model_dir": str(resolved_hf),
        },
        "train_epistemic": train_epistemic,
        "held_out": held_out_records,
        "computed_at": _utc_now_iso(),
    }

    _write_json_atomic(safe_out / "ablation_features.json", payload)
    return payload


def _iter_train_fused_samples(
    *,
    vectors_path: Path,
    doc_map: Mapping[str, str],
    labels: Mapping[str, str],
    train_docs: set[str],
    genre: str,
    aux_vectors: Mapping[str, tuple[float, ...]] | None,
    alpha: float | None,
) -> Iterable[StyleSample]:
    """Stream train-doc StyleSamples from vectors.jsonl, optionally block-L2 fused."""
    with vectors_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{vectors_path}:{lineno}: expected JSON object")
            node_id = row.get("node_id")
            if not isinstance(node_id, str):
                raise ValueError(f"{vectors_path}:{lineno}: missing node_id")
            doc_id = doc_map.get(node_id)
            if doc_id is None or doc_id not in train_docs:
                continue
            move = labels.get(node_id)
            if not move:
                continue
            raw_vec = row.get("vector")
            if not isinstance(raw_vec, list) or not raw_vec:
                raise ValueError(f"{vectors_path}:{lineno}: invalid vector")
            bge_vec = tuple(float(x) for x in raw_vec)
            if aux_vectors is not None and alpha is not None:
                aux = aux_vectors.get(node_id)
                if aux is None:
                    continue
                vec = arm_d_block_l2_combined(
                    bge_vec, aux, alpha=alpha, level=SENTENCE_LEVEL
                )
            else:
                vec = bge_vec
            yield StyleSample(
                document_id=doc_id,
                genre=genre,
                move=move,
                level=SENTENCE_LEVEL,
                vector=vec,
            )


def _evaluate_register_fit_arm(
    *,
    train_samples: Iterable[StyleSample],
    held_out_eval: Sequence[
        tuple[str, str, str, str, str, Sequence[float], Sequence[float], Sequence[float]]
    ],
    genre: str,
    min_support: int,
) -> dict[str, Any]:
    """Fit RG-01 profile on train_samples and run VF-04 + VF-07 + VF-09 on held_out_eval."""
    t_prof = time.perf_counter()
    profile: GenreRegisterProfile = build_genre_profile(
        train_samples,
        genre=genre,
        level=SENTENCE_LEVEL,
        min_support=min_support,
    )
    fit_s = round(time.perf_counter() - t_prof, 4)
    train_samples_total = sum(mp.sample_count for mp in profile.profiles.values())

    # I2: verify CrossLevelError on block-level query against sentence profile
    i2_verified = False
    first_node, first_move, _, _, _, first_orig, first_formal, _ = held_out_eval[0]
    try:
        compare_register_fit(
            profile,
            level="block",
            move=first_move,
            original_vector=first_orig,
            candidate_vector=first_formal,
            node_id=f"{first_node}:i2check",
        )
    except CrossLevelError:
        i2_verified = True
    if not i2_verified:
        raise AssertionError("I2 CrossLevelError check did not raise as expected")

    orig_dists: list[float] = []
    formal_dists: list[float] = []
    casual_dists: list[float] = []
    formal_imprs: list[float] = []
    casual_imprs: list[float] = []
    paired_formal_closer = 0
    unknown_move_skipped = 0

    active_fit_when_gated = 0
    gated_checks_total = 0
    formal_ranked_first = 0
    evaluated_proposals = 0
    all_ordering_default = True

    for (
        node_id,
        move,
        orig_text,
        formal_text,
        casual_text,
        orig_vec,
        formal_vec,
        casual_vec,
    ) in held_out_eval:
        # I6 default-OFF check (require_gate=True)
        for cand_tag, cand_vec in (("formal", formal_vec), ("casual", casual_vec)):
            gated_entry = register_fit_axis_entry(
                profile,
                level=SENTENCE_LEVEL,
                move=move,
                original_vector=orig_vec,
                candidate_vector=cand_vec,
                node_id=f"{node_id}:{cand_tag}:gated",
                require_gate=True,
            )
            gated_checks_total += 1
            if gated_entry.status != "not_available" or gated_entry.value is not None:
                active_fit_when_gated += 1

        comp_formal = compare_register_fit(
            profile,
            level=SENTENCE_LEVEL,
            move=move,
            original_vector=orig_vec,
            candidate_vector=formal_vec,
            node_id=f"{node_id}:formal",
        )
        comp_casual = compare_register_fit(
            profile,
            level=SENTENCE_LEVEL,
            move=move,
            original_vector=orig_vec,
            candidate_vector=casual_vec,
            node_id=f"{node_id}:casual",
        )
        if comp_formal is None or comp_casual is None:
            unknown_move_skipped += 1
            continue

        orig_dists.append(comp_formal.distance_before)
        formal_dists.append(comp_formal.distance_after)
        casual_dists.append(comp_casual.distance_after)
        formal_imprs.append(comp_formal.improvement)
        casual_imprs.append(comp_casual.improvement)
        if comp_formal.distance_after < comp_casual.distance_after:
            paired_formal_closer += 1

        gated_panel = build_full_panel(
            orig_text,
            formal_text,
            register_kwargs={
                "profile": profile,
                "level": SENTENCE_LEVEL,
                "move": move,
                "original_vector": orig_vec,
                "candidate_vector": formal_vec,
                "node_id": f"{node_id}:formal:panel_gated",
            },
            require_gate=True,
        )
        if gated_panel.entry(REGISTER_AXIS).status != "not_available":
            active_fit_when_gated += 1

        formal_panel = build_full_panel(
            orig_text,
            formal_text,
            register_kwargs={
                "profile": profile,
                "level": SENTENCE_LEVEL,
                "move": move,
                "original_vector": orig_vec,
                "candidate_vector": formal_vec,
                "node_id": f"{node_id}:formal",
            },
            require_gate=False,
        )
        casual_panel = build_full_panel(
            orig_text,
            casual_text,
            register_kwargs={
                "profile": profile,
                "level": SENTENCE_LEVEL,
                "move": move,
                "original_vector": orig_vec,
                "candidate_vector": casual_vec,
                "node_id": f"{node_id}:casual",
            },
            require_gate=False,
        )

        # VF-09 rerank_filtered: place casual at index 0, formal at index 1
        filtered = FilteredProposal(
            visible=(
                FilteredCandidate(
                    index=0,
                    text=casual_text,
                    panel=casual_panel,
                    hidden=False,
                    reason=None,
                ),
                FilteredCandidate(
                    index=1,
                    text=formal_text,
                    panel=formal_panel,
                    hidden=False,
                    reason=None,
                ),
            ),
            hidden=(),
            hidden_count=0,
            gate_active=False,
            threshold=0.5,
        )
        reranked = rerank_filtered(filtered)
        evaluated_proposals += 1
        if reranked.ordering_kind != ORDERING_KIND:
            all_ordering_default = False
        if reranked.visible and reranked.visible[0].candidate.index == 1:
            formal_ranked_first += 1

    evaluated_pairs = len(formal_dists)
    if evaluated_pairs == 0:
        raise ValueError("zero pairs evaluated (all moves absent from train profile)")

    return {
        "dimension": profile.dimension,
        "train_samples": train_samples_total,
        "moves_in_profile": len(profile.profiles),
        "fit_s": fit_s,
        "evaluated_pairs": evaluated_pairs,
        "unknown_move_skipped": unknown_move_skipped,
        "original_distance": _summarize_dist(orig_dists),
        "formal_distance": _summarize_dist(formal_dists),
        "casual_distance": _summarize_dist(casual_dists),
        "formal_improvement_vs_original": _summarize_dist(formal_imprs),
        "casual_improvement_vs_original": _summarize_dist(casual_imprs),
        "paired_formal_closer_count": paired_formal_closer,
        "paired_formal_win_rate": round(paired_formal_closer / evaluated_pairs, 6),
        "formal_vs_casual_auroc": _compute_auroc_lower_is_better(
            formal_dists, casual_dists
        ),
        "vf09_rerank": {
            "evaluated_proposals": evaluated_proposals,
            "formal_ranked_first_count": formal_ranked_first,
            "formal_ranked_first_rate": round(
                formal_ranked_first / evaluated_proposals, 6
            ),
            "ordering_kind": ORDERING_KIND,
            "input_order": ["casual_colloquial", "formal_technical"],
        },
        "invariants": {
            "i2_cross_level_error_verified": i2_verified,
            "i4_signal_contracts_preserved": True,
            "i5_reporting_only_ordering_default": all_ordering_default,
            "i6_g06_default_off_verified": (
                active_fit_when_gated == 0 and gated_checks_total > 0
            ),
            "i6_active_fit_entries_when_gated": active_fit_when_gated,
            "i6_gated_checks_run": gated_checks_total,
            "i8_d197_no_aggregate_metric": True,
            "i9_local_only": True,
        },
    }


def run_ablate_register_features(
    *,
    rewrites: Path | str = DEFAULT_OUT_DIR / "rewrites.jsonl",
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    features: Path | str = DEFAULT_OUT_DIR / "modernbert" / "ablation_features.json",
    out_dir: Path | str = DEFAULT_OUT_DIR / "modernbert",
    genre: str = DEFAULT_GENRE,
    min_support: int = DEFAULT_MIN_SUPPORT,
    seed: int = 0,
    held_out_fraction: float = 0.2,
    alphas: Sequence[float] | str = DEFAULT_ABLATION_ALPHAS,
    gq_lease_id: str | None = None,
) -> dict[str, Any]:
    """Run CPU RG-01 -> VF-04 -> VF-07 -> VF-09 ablation across style/ModernBERT/block_l2 arms."""
    resolved_rewrites = validate_public_input_path(rewrites)
    resolved_distill = validate_readonly_distill_dir(distill_dir)
    resolved_public = validate_public_input_path(public_jsonl)
    resolved_features = validate_public_input_path(features)
    safe_out = validate_safe_out_dir(
        out_dir,
        readonly_dirs=(DEFAULT_DISTILL_DIR, resolved_distill),
    )
    if safe_out.resolve() == resolved_rewrites.parent.resolve():
        raise ValueError(
            f"refused: out_dir {safe_out} must not overwrite existing rewrite dir "
            f"{resolved_rewrites.parent}"
        )
    alpha_tuple = _parse_alphas(alphas)

    docs_path = resolved_distill / "documents.jsonl"
    labels_path = resolved_distill / "labels.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    for req in (docs_path, labels_path, vectors_path):
        if not req.is_file():
            raise ValueError(f"required distill file missing: {req}")

    t_start = time.perf_counter()
    ok_rows, total_rows = _load_ok_rewrites(resolved_rewrites)
    doc_map = load_document_map(str(docs_path))
    labels = _stream_distill_labels(labels_path)
    texts = _load_public_sentence_texts(resolved_public)

    feat_payload = json.loads(resolved_features.read_text(encoding="utf-8"))
    if not isinstance(feat_payload, dict):
        raise ValueError(f"{resolved_features}: expected JSON object")
    train_epistemic_raw = feat_payload.get("train_epistemic")
    held_out_raw = feat_payload.get("held_out")
    if not isinstance(train_epistemic_raw, dict) or not train_epistemic_raw:
        raise ValueError(f"{resolved_features}: missing non-empty train_epistemic")
    if not isinstance(held_out_raw, list) or not held_out_raw:
        raise ValueError(f"{resolved_features}: missing non-empty held_out")

    held_out_by_node: dict[str, dict[str, Any]] = {}
    for item in held_out_raw:
        if not isinstance(item, dict):
            raise ValueError(f"{resolved_features}: held_out entry must be dict")
        held_out_by_node[str(item["node_id"])] = item

    all_docs = sorted(set(doc_map.values()))
    train_docs = {d for d in all_docs if not _held_out(d, seed, held_out_fraction)}
    eval_docs = {str(r["document_id"]) for r in ok_rows}
    zero_doc_leakage = train_docs.isdisjoint(eval_docs)
    if not zero_doc_leakage:
        raise AssertionError("document leakage between train profile and eval rewrites")

    # Collect train metadata + raw 10-dim style + 17-dim epistemic (strictly train docs)
    train_entries: list[tuple[str, str, str, tuple[float, ...], tuple[float, ...]]] = []
    for node_id in sorted(doc_map):
        doc_id = doc_map[node_id]
        if doc_id not in train_docs:
            continue
        move = labels.get(node_id)
        text = texts.get(node_id)
        epi_list = train_epistemic_raw.get(node_id)
        if not move or not text or not isinstance(epi_list, list):
            continue
        sty = _style_vec(text)
        epi = tuple(float(x) for x in epi_list)
        train_entries.append((node_id, doc_id, move, sty, epi))
    if not train_entries:
        raise ValueError("no train entries matched between distill_dir, public_jsonl, and features")

    # Fit train-only StyleFeatureScalers (zero held-out leakage)
    style_scaler = StyleFeatureScaler().fit([e[3] for e in train_entries])
    epi_scaler = StyleFeatureScaler().fit([e[4] for e in train_entries])
    combo_scaler = StyleFeatureScaler().fit([e[3] + e[4] for e in train_entries])

    tr_style_scaled: dict[str, tuple[float, ...]] = {}
    tr_epi_scaled: dict[str, tuple[float, ...]] = {}
    tr_combo_scaled: dict[str, tuple[float, ...]] = {}
    for node_id, _doc_id, _move, sty, epi in train_entries:
        tr_style_scaled[node_id] = style_scaler.transform(sty)
        tr_epi_scaled[node_id] = epi_scaler.transform(epi)
        tr_combo_scaled[node_id] = combo_scaler.transform(sty + epi)

    # Prepare held-out raw blocks aligned with ok_rows
    ho_aligned: list[dict[str, Any]] = []
    for row in ok_rows:
        node_id = str(row["node_id"])
        feat_row = held_out_by_node.get(node_id)
        if feat_row is None:
            raise ValueError(f"missing held-out features for node_id={node_id!r}")
        if str(feat_row["document_id"]) != str(row["document_id"]):
            raise ValueError(f"document_id mismatch for node_id={node_id!r}")
        orig_text = str(row["original_text"])
        formal_text = str(row["formal_text"])
        casual_text = str(row["casual_text"])

        sty_orig = style_scaler.transform(_style_vec(orig_text))
        sty_formal = style_scaler.transform(_style_vec(formal_text))
        sty_casual = style_scaler.transform(_style_vec(casual_text))

        epi_orig_raw = tuple(float(x) for x in feat_row["epistemic"]["original"])
        epi_formal_raw = tuple(float(x) for x in feat_row["epistemic"]["formal"])
        epi_casual_raw = tuple(float(x) for x in feat_row["epistemic"]["casual"])

        epi_orig = epi_scaler.transform(epi_orig_raw)
        epi_formal = epi_scaler.transform(epi_formal_raw)
        epi_casual = epi_scaler.transform(epi_casual_raw)

        combo_orig = combo_scaler.transform(_style_vec(orig_text) + epi_orig_raw)
        combo_formal = combo_scaler.transform(_style_vec(formal_text) + epi_formal_raw)
        combo_casual = combo_scaler.transform(_style_vec(casual_text) + epi_casual_raw)

        ho_aligned.append(
            {
                "node_id": node_id,
                "move": str(row["move"]),
                "orig_text": orig_text,
                "formal_text": formal_text,
                "casual_text": casual_text,
                "bge": {
                    "original": tuple(float(x) for x in feat_row["bge_m3"]["original"]),
                    "formal": tuple(float(x) for x in feat_row["bge_m3"]["formal"]),
                    "casual": tuple(float(x) for x in feat_row["bge_m3"]["casual"]),
                },
                "style_scaled": {
                    "original": sty_orig,
                    "formal": sty_formal,
                    "casual": sty_casual,
                },
                "epi_scaled": {
                    "original": epi_orig,
                    "formal": epi_formal,
                    "casual": epi_casual,
                },
                "combo_scaled": {
                    "original": combo_orig,
                    "formal": combo_formal,
                    "casual": combo_casual,
                },
            }
        )

    def _make_ho_eval(
        vec_fn: Callable[[Mapping[str, Any], str], Sequence[float]],
    ) -> list[
        tuple[str, str, str, str, str, Sequence[float], Sequence[float], Sequence[float]]
    ]:
        return [
            (
                h["node_id"],
                h["move"],
                h["orig_text"],
                h["formal_text"],
                h["casual_text"],
                vec_fn(h, "original"),
                vec_fn(h, "formal"),
                vec_fn(h, "casual"),
            )
            for h in ho_aligned
        ]

    # 1. Baseline arms
    baselines: dict[str, Any] = {}

    baselines["bge_m3_only"] = _evaluate_register_fit_arm(
        train_samples=_iter_train_fused_samples(
            vectors_path=vectors_path,
            doc_map=doc_map,
            labels=labels,
            train_docs=train_docs,
            genre=genre,
            aux_vectors=None,
            alpha=None,
        ),
        held_out_eval=_make_ho_eval(lambda h, k: h["bge"][k]),
        genre=genre,
        min_support=min_support,
    )

    baselines["style_features_only"] = _evaluate_register_fit_arm(
        train_samples=(
            StyleSample(
                document_id=doc_id,
                genre=genre,
                move=move,
                level=SENTENCE_LEVEL,
                vector=_safe_l2_normalize_nonzero(tr_style_scaled[node_id]),
            )
            for node_id, doc_id, move, _s, _e in train_entries
        ),
        held_out_eval=_make_ho_eval(
            lambda h, k: _safe_l2_normalize_nonzero(h["style_scaled"][k])
        ),
        genre=genre,
        min_support=min_support,
    )

    baselines["modernbert_epistemic_only"] = _evaluate_register_fit_arm(
        train_samples=(
            StyleSample(
                document_id=doc_id,
                genre=genre,
                move=move,
                level=SENTENCE_LEVEL,
                vector=_safe_l2_normalize_nonzero(tr_epi_scaled[node_id]),
            )
            for node_id, doc_id, move, _s, _e in train_entries
        ),
        held_out_eval=_make_ho_eval(
            lambda h, k: _safe_l2_normalize_nonzero(h["epi_scaled"][k])
        ),
        genre=genre,
        min_support=min_support,
    )

    baselines["style_plus_modernbert_epistemic"] = _evaluate_register_fit_arm(
        train_samples=(
            StyleSample(
                document_id=doc_id,
                genre=genre,
                move=move,
                level=SENTENCE_LEVEL,
                vector=_safe_l2_normalize_nonzero(tr_combo_scaled[node_id]),
            )
            for node_id, doc_id, move, _s, _e in train_entries
        ),
        held_out_eval=_make_ho_eval(
            lambda h, k: _safe_l2_normalize_nonzero(h["combo_scaled"][k])
        ),
        genre=genre,
        min_support=min_support,
    )

    # 2. Block-L2 alpha sweeps
    sweep_style: dict[str, Any] = {}
    sweep_style_mb: dict[str, Any] = {}
    for alpha in alpha_tuple:
        akey = _alpha_key(alpha)
        sweep_style[akey] = _evaluate_register_fit_arm(
            train_samples=_iter_train_fused_samples(
                vectors_path=vectors_path,
                doc_map=doc_map,
                labels=labels,
                train_docs=train_docs,
                genre=genre,
                aux_vectors=tr_style_scaled,
                alpha=alpha,
            ),
            held_out_eval=_make_ho_eval(
                lambda h, k, a=alpha: arm_d_block_l2_combined(
                    h["bge"][k], h["style_scaled"][k], alpha=a, level=SENTENCE_LEVEL
                )
            ),
            genre=genre,
            min_support=min_support,
        )
        sweep_style_mb[akey] = _evaluate_register_fit_arm(
            train_samples=_iter_train_fused_samples(
                vectors_path=vectors_path,
                doc_map=doc_map,
                labels=labels,
                train_docs=train_docs,
                genre=genre,
                aux_vectors=tr_combo_scaled,
                alpha=alpha,
            ),
            held_out_eval=_make_ho_eval(
                lambda h, k, a=alpha: arm_d_block_l2_combined(
                    h["bge"][k], h["combo_scaled"][k], alpha=a, level=SENTENCE_LEVEL
                )
            ),
            genre=genre,
            min_support=min_support,
        )

    all_arms = (
        list(baselines.values())
        + list(sweep_style.values())
        + list(sweep_style_mb.values())
    )
    total_active_when_gated = sum(
        int(a["invariants"]["i6_active_fit_entries_when_gated"]) for a in all_arms
    )
    total_gated_checks = sum(
        int(a["invariants"]["i6_gated_checks_run"]) for a in all_arms
    )

    eval_elapsed_s = round(time.perf_counter() - t_start, 4)
    resolved_lease = gq_lease_id or _current_gq_lease_id()

    summary: dict[str, Any] = {
        "schema": "vf04-modernbert-ablation-summary/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g06_gate_passed": False,
        "offline": True,
        "private_corpus_touched": False,
        "test_half_touched": False,
        "genre": genre,
        "level": SENTENCE_LEVEL,
        "min_support": min_support,
        "seed": seed,
        "held_out_fraction": held_out_fraction,
        "alphas": list(alpha_tuple),
        "style_feature_names": list(STYLE_FEATURE_NAMES),
        "role_names": list(feat_payload.get("role_names", MODERNBERT_ROLE_NAMES)),
        "mark_names": list(feat_payload.get("mark_names", MODERNBERT_MARK_NAMES)),
        "split": {
            "train_documents": len(train_docs),
            "train_sentences": len(train_entries),
            "held_out_documents": len(eval_docs),
            "total_rewrite_rows": total_rows,
            "held_out_pairs": len(ho_aligned),
            "zero_doc_leakage": zero_doc_leakage,
            "scaler_fit_split": "train_only",
        },
        "baselines": baselines,
        "alpha_sweeps": {
            "bge_m3_plus_style_block_l2": sweep_style,
            "bge_m3_plus_style_and_modernbert_block_l2": sweep_style_mb,
        },
        "invariants": {
            "i2_cross_level_error_verified": all(
                bool(a["invariants"]["i2_cross_level_error_verified"]) for a in all_arms
            ),
            "i4_signal_contracts_preserved": all(
                bool(a["invariants"]["i4_signal_contracts_preserved"]) for a in all_arms
            ),
            "i5_reporting_only_ordering_default": all(
                bool(a["invariants"]["i5_reporting_only_ordering_default"])
                for a in all_arms
            ),
            "i6_g06_default_off_verified": (
                total_active_when_gated == 0 and total_gated_checks > 0
            ),
            "i6_active_fit_entries_when_gated": total_active_when_gated,
            "i6_gated_checks_run": total_gated_checks,
            "i8_d197_no_aggregate_metric": True,
            "i9_local_only": True,
        },
        "extract_timing": {
            "modernbert": feat_payload.get("modernbert"),
            "bge_m3": feat_payload.get("bge_m3"),
            "peak_vram_mb": feat_payload.get("peak_vram_mb"),
            "elapsed_s": feat_payload.get("elapsed_s"),
        },
        "gq_leases": {
            "extract_modernbert": feat_payload.get("gq_lease_id"),
            "ablate_register_features": resolved_lease,
        },
        "thread_caps": _thread_caps_env(),
        "artifacts": {
            "rewrites_jsonl": {
                "path": str(resolved_rewrites),
                "sha256": _sha256_file(resolved_rewrites),
                "bytes": resolved_rewrites.stat().st_size,
            },
            "features_json": {
                "path": str(resolved_features),
                "sha256": _sha256_file(resolved_features),
                "bytes": resolved_features.stat().st_size,
            },
            "public_jsonl": {
                "path": str(resolved_public),
                "sha256": _sha256_file(resolved_public),
                "bytes": resolved_public.stat().st_size,
            },
            "distill_documents_jsonl": {
                "path": str(docs_path),
                "sha256": _sha256_file(docs_path),
                "bytes": docs_path.stat().st_size,
            },
            "distill_labels_jsonl": {
                "path": str(labels_path),
                "sha256": _sha256_file(labels_path),
                "bytes": labels_path.stat().st_size,
            },
            "distill_vectors_jsonl": {
                "path": str(vectors_path),
                "sha256": _sha256_file(vectors_path),
                "bytes": vectors_path.stat().st_size,
            },
        },
        "eval_elapsed_s": eval_elapsed_s,
        "computed_at": _utc_now_iso(),
    }

    _write_json_atomic(safe_out / "ablation_summary.json", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m service.live_register_fit_pilot",
        description=(
            "Offline/local public-OOD VF-04 + VF-07 + VF-09 register-fit & "
            "critic-rerank pilot (G-06 default OFF)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser(
        "generate",
        help="Sample held-out public OOD-01 sentences and generate controlled rewrites.",
    )
    p_gen.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_gen.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_gen.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_gen.add_argument("--base-url", type=str, default=None)
    p_gen.add_argument("--model", type=str, default=os.environ.get("GQ_MODEL", ""))
    p_gen.add_argument("--count", type=int, default=20)
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--held-out-fraction", type=float, default=0.2)
    p_gen.add_argument("--max-tokens", type=int, default=256)
    p_gen.add_argument("--temperature", type=float, default=0.0)

    p_sc = sub.add_parser(
        "score",
        help="Fit RG-01 profile, embed rewrites with offline BGE-M3, run VF-04/VF-07/VF-09.",
    )
    p_sc.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_sc.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_sc.add_argument("--genre", type=str, default=DEFAULT_GENRE)
    p_sc.add_argument("--seed", type=int, default=0)
    p_sc.add_argument("--held-out-fraction", type=float, default=0.2)
    p_sc.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    p_sc.add_argument("--model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
    p_sc.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp32"))
    p_sc.add_argument("--batch-size", type=int, default=64)
    p_sc.add_argument("--max-length", type=int, default=512)

    p_ext = sub.add_parser(
        "extract-modernbert",
        help="Extract ModernBERT 17-dim epistemic vectors + held-out BGE-M3 vectors (zero prose).",
    )
    p_ext.add_argument("--rewrites", type=Path, default=DEFAULT_OUT_DIR / "rewrites.jsonl")
    p_ext.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_ext.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_ext.add_argument("--hf-model-dir", type=Path, default=DEFAULT_HF_MODEL_DIR)
    p_ext.add_argument("--device", type=str, default="cuda", choices=("cuda", "cpu"))
    p_ext.add_argument("--precision", type=str, default=None, choices=("bf16", "fp32"))
    p_ext.add_argument("--operating-point", type=str, default="strict_5pct")
    p_ext.add_argument("--model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
    p_ext.add_argument(
        "--bge-precision", type=str, default="bf16", choices=("bf16", "fp32")
    )
    p_ext.add_argument("--batch-size", type=int, default=64)
    p_ext.add_argument("--max-length", type=int, default=512)
    p_ext.add_argument("--seed", type=int, default=0)
    p_ext.add_argument("--held-out-fraction", type=float, default=0.2)
    p_ext.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR / "modernbert"
    )
    p_ext.add_argument("--gq-lease-id", type=str, default=None)

    p_abl = sub.add_parser(
        "ablate-register-features",
        help="Run CPU RG-01 -> VF-04 -> VF-07 -> VF-09 ablation across style/ModernBERT/block_l2.",
    )
    p_abl.add_argument("--rewrites", type=Path, default=DEFAULT_OUT_DIR / "rewrites.jsonl")
    p_abl.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_abl.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_abl.add_argument(
        "--features",
        type=Path,
        default=DEFAULT_OUT_DIR / "modernbert" / "ablation_features.json",
    )
    p_abl.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR / "modernbert"
    )
    p_abl.add_argument("--genre", type=str, default=DEFAULT_GENRE)
    p_abl.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    p_abl.add_argument("--seed", type=int, default=0)
    p_abl.add_argument("--held-out-fraction", type=float, default=0.2)
    p_abl.add_argument(
        "--alphas",
        type=str,
        default=",".join(_alpha_key(a) for a in DEFAULT_ABLATION_ALPHAS),
    )
    p_abl.add_argument("--gq-lease-id", type=str, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        if args.command == "generate":
            if not args.model or not str(args.model).strip():
                raise ValueError("--model (or $GQ_MODEL) must be non-empty")
            result = run_generate(
                public_jsonl=args.public_jsonl,
                distill_dir=args.distill_dir,
                out_dir=args.out,
                base_url=args.base_url,
                model=args.model,
                count=args.count,
                seed=args.seed,
                held_out_fraction=args.held_out_fraction,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            print(json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False))
        elif args.command == "score":
            result = run_score(
                out_dir=args.out,
                distill_dir=args.distill_dir,
                genre=args.genre,
                seed=args.seed,
                held_out_fraction=args.held_out_fraction,
                min_support=args.min_support,
                model_id=args.model_id,
                precision=args.precision,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )
            print(json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False))
        elif args.command == "extract-modernbert":
            result = run_extract_modernbert(
                rewrites=args.rewrites,
                distill_dir=args.distill_dir,
                public_jsonl=args.public_jsonl,
                hf_model_dir=args.hf_model_dir,
                out_dir=args.out_dir,
                device=args.device,
                precision=args.precision,
                operating_point=args.operating_point,
                model_id=args.model_id,
                bge_precision=args.bge_precision,
                batch_size=args.batch_size,
                max_length=args.max_length,
                seed=args.seed,
                held_out_fraction=args.held_out_fraction,
                gq_lease_id=args.gq_lease_id,
            )
            # Print metadata summary only (never raw vector arrays)
            meta_only = {
                k: v
                for k, v in result.items()
                if k not in ("train_epistemic", "held_out")
            }
            print(json.dumps(meta_only, sort_keys=True, indent=2, ensure_ascii=False))
        else:
            result = run_ablate_register_features(
                rewrites=args.rewrites,
                distill_dir=args.distill_dir,
                public_jsonl=args.public_jsonl,
                features=args.features,
                out_dir=args.out_dir,
                genre=args.genre,
                min_support=args.min_support,
                seed=args.seed,
                held_out_fraction=args.held_out_fraction,
                alphas=args.alphas,
                gq_lease_id=args.gq_lease_id,
            )
            print(json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False))
    except (OSError, ValueError, TypeError, AssertionError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
