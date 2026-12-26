"""Live offline/local public-OOD register profile pilot (RG-01..RG-05, GE-04, G-06).

Exercises ``RG-01``/``RG-05`` (``analysis.register_profile``), ``RG-02``
(``analysis.baseline_rewrites``), ``RG-03`` (``analysis.register_classifier``),
``RG-04`` (``analysis.register_features``), and ``GE-04`` (``generation.llm_client``)
end-to-end on public open-license OOD-01 sentences without touching any private
corpus text or ``test_half``, while keeping ``register_fit`` strictly gated OFF
by default (invariant I6, gate G-06 pending).

Pipeline subcommands (``python3 -m analysis.live_register_pilot {rewrite,embed,evaluate}``):
1. ``rewrite``: deterministically samples ``160`` public open-license sentences
   (``4`` per document across the ``40`` public OOD-01 docs in ``public.jsonl``,
   preferring sentences present in ``distill-r313/{labels,vectors}.jsonl``, seed ``0``),
   runs ``RG-02`` ``rewrite_sentences`` against local ``LLMClient``, supports
   ``--resume`` via ``skip_node_ids``, and persists ``rewrites.jsonl`` atomically
   (``0o600``).
2. ``embed``: embeds accepted (``status == "ok"``) rewrite texts on RTX 3090 with
   offline ``BAAI/bge-m3`` (``bf16``, CLS pooling + L2 normalization,
   ``local_files_only=True``) and persists ``rewrite_vectors.jsonl`` atomically
   (``0o600``).
3. ``evaluate``: pairs corpus sentences + read-only ``distill-r313/vectors.jsonl``
   with accepted rewrites + ``rewrite_vectors.jsonl``, runs ``RG-04``
   ``compare_rewrite_features``, ``RG-01``/``RG-05`` ``build_genre_profile`` +
   ``assess_register_fit`` + ``emit_register_signal`` (verifying default-OFF), and
   ``RG-03`` ``CorpusVsLLMClassifier`` (``logreg`` and ``mlp``) + ``to_register_examples``
   + ``split_by_document`` + ``emit_classifier_signal`` (verifying default-OFF), and
   writes a counts-only ``register_pilot_summary.json`` atomically (``0o600``, zero
   raw sentence/rewrite text).

Invariants upheld:
- I2: sentence-level embeddings only across ``RG-01``/``RG-02``/``RG-03``/``RG-05``.
- I4: emitted signal contracts preserved; no unverified signal emitted.
- I6: ``register_fit`` stays disabled by default (``G-06`` pending).
- I8 & D-197: zero aggregate quality/coherence score; all summary keys checked
  against ``BANNED_WORDS``.
- I9: strictly offline/local; zero top-level ``torch``, ``transformers``, or
  ``numpy`` imports; GPU libraries lazy-imported inside ``_embed_bge_m3_cuda``
  with ``local_files_only=True``.

Scale and memory bound:
- Streams ``distill-r313/{labels,vectors}.jsonl`` in a single pass, retaining only
  vectors for the sampled ``node_id``s (``O(sampled * dim)``).
- ``CorpusVsLLMClassifier.fit`` retains training vectors in memory (inherited from
  PT-02; 100k-sentence bound untested and recorded as a residual).

Connections:
- Standalone offline CLI pilot; unwired in live editor/fast-path orchestration by
  design until gate G-06 passes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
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
import re
import statistics
import sys
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

from analysis.baseline_rewrites import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_REJECTED,
    RewriteRecord,
    SourceSentence,
    compare_rewrite_features,
    load_rewrites,
    rewrite_sentences,
    to_register_examples,
)
from analysis.register_classifier import (
    CORPUS_LABEL,
    LEVEL as SENTENCE_LEVEL,
    LLM_LABEL,
    CorpusVsLLMClassifier,
    emit_classifier_signal,
    split_by_document,
)
from analysis.register_profile import (
    DEFAULT_MIN_SUPPORT,
    StyleSample,
    assess_register_fit,
    build_genre_profile,
    emit_register_signal,
)
from analysis.signal_gates import default_flags
from analysis.signals import BANNED_WORDS
from generation.llm_client import LLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/g06-register-pilot-r313")
DEFAULT_BASE_URL = "http://127.0.0.1:9292/v1"
DEFAULT_GENRE = "public_ood_01"
_ALLOWED_LOCAL_GATEWAY_HOSTS = frozenset({"localhost", "192.168.0.94"})
PILOT_BASIS = (
    "LLM-built / public-OOD provisional "
    "(no expert judgment, not a G-06 gate verdict)"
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


@dataclass(frozen=True)
class _PublicSentence:
    node_id: str
    document_id: str
    section_id: str
    paragraph_index: int
    sentence_index: int
    text: str
    use: str
    source: str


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
        dir=str(path.parent), prefix=".g06_pilot_", suffix=".tmp"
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
        dir=str(path.parent), prefix=".g06_pilot_", suffix=".tmp"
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


def _segment_sentences_deterministic(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _load_public_sentences(
    input_path: Path | str,
) -> tuple[list[_PublicSentence], dict[str, Any]]:
    """Stream public open-license JSONL, verify metadata, and return deterministic sentences."""
    resolved = validate_public_input_path(input_path)
    sentences: list[_PublicSentence] = []
    seen_node_ids: set[str] = set()
    docs_seen: set[str] = set()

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
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                raise ValueError(f"{resolved}: line {lineno}: 'paragraphs' must be a list")

            docs_seen.add(doc_id)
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
                    para_sents = _segment_sentences_deterministic(raw_text)

                for s_idx, sent_text in enumerate(para_sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    sentences.append(
                        _PublicSentence(
                            node_id=node_id,
                            document_id=doc_id,
                            section_id=section_id,
                            paragraph_index=p_idx,
                            sentence_index=s_idx,
                            text=sent_text,
                            use=use_val,
                            source=src_val,
                        )
                    )

    if not sentences:
        raise ValueError(f"{resolved}: no sentences extracted")

    return sentences, {
        "documents": len(docs_seen),
        "sentences": len(sentences),
    }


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
    """Refuse private paths, tracked repo paths outside output/, and read-only distill dirs."""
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


def _thread_caps_env() -> dict[str, str | None]:
    return {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
    }


def _current_gq_lease_id() -> str | None:
    return os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE")


def _read_local_env_var(name: str) -> str:
    env_val = os.environ.get(name, "").strip()
    if env_val:
        return env_val
    for env_file in (Path("/work/gpuqueue/.env"), MAIN_REPO_ROOT / ".env"):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and key.strip() == name:
                    return value.strip().strip("\"'")
    return ""


def resolve_local_gateway_url(base_url: str | None = None) -> str:
    """Resolve and validate a strictly local/LAN llama-swap gateway URL (I9)."""
    raw = (base_url or "").strip()
    if not raw:
        env_url = _read_local_env_var("LLAMASWAP_URL").rstrip("/")
        raw = f"{env_url}/v1" if env_url else DEFAULT_BASE_URL
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"refused gateway URL with unsupported scheme {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("refused gateway URL containing embedded credentials")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("refused gateway URL without hostname")
    is_allowed = host in _ALLOWED_LOCAL_GATEWAY_HOSTS
    if not is_allowed:
        try:
            addr = ipaddress.ip_address(host)
            is_allowed = addr.is_loopback and getattr(addr, "ipv4_mapped", None) is None
        except ValueError:
            is_allowed = False
    if not is_allowed:
        raise ValueError(
            f"refused non-local gateway URL host {host!r} (invariant I9 local-only)"
        )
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
        raise ValueError(f"refused HTTP redirect ({code}) from local gateway")


def _make_local_gateway_transport(
    api_key: str, *, timeout_s: float = 120.0
) -> Callable[[urllib.request.Request], Any]:
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )

    def _transport(request: urllib.request.Request) -> Any:
        if api_key and not request.has_header("Authorization"):
            request.add_header("Authorization", f"Bearer {api_key}")
        return opener.open(request, timeout=timeout_s)

    return _transport


def _build_local_llm_client(base_url: str | None, model: str) -> tuple[LLMClient, str]:
    resolved_url = resolve_local_gateway_url(base_url)
    host = (urllib.parse.urlparse(resolved_url).hostname or "").strip().lower()
    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            addr = ipaddress.ip_address(host)
            is_loopback = addr.is_loopback and getattr(addr, "ipv4_mapped", None) is None
        except ValueError:
            is_loopback = False
    api_key = _read_local_env_var("LLAMASWAP_API_KEY")
    transport = _make_local_gateway_transport(api_key, timeout_s=120.0)
    client = LLMClient(
        base_url=resolved_url,
        model=model,
        allow_remote=(not is_loopback),
        transport=transport,
    )
    return client, resolved_url


def _stream_distill_labels(
    labels_path: Path,
    *,
    only_node_ids: set[str] | None = None,
) -> dict[str, str]:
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
            if only_node_ids is None or node_id in only_node_ids:
                labels[node_id] = label
    return labels


def _stream_vector_node_ids(vectors_path: Path) -> set[str]:
    node_ids: set[str] = set()
    with vectors_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{vectors_path}:{lineno}: expected JSON object")
            node_id = row.get("node_id")
            if not isinstance(node_id, str) or not node_id.strip():
                raise ValueError(f"{vectors_path}:{lineno}: missing node_id")
            node_ids.add(node_id)
    return node_ids


def _stream_selected_vectors(
    vectors_path: Path,
    selected_node_ids: set[str],
) -> dict[str, tuple[float, ...]]:
    vectors: dict[str, tuple[float, ...]] = {}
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
            if node_id not in selected_node_ids:
                continue
            vec = row.get("vector")
            if not isinstance(vec, list) or not vec:
                raise ValueError(f"{vectors_path}:{lineno}: invalid vector")
            vectors[node_id] = tuple(float(x) for x in vec)
    return vectors


def _deterministic_rank(seed: int, node_id: str) -> str:
    return hashlib.sha256(f"{seed}:{node_id}".encode("utf-8")).hexdigest()


def sample_public_sentences(
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    per_doc: int = 4,
    max_sentences: int = 160,
    seed: int = 0,
) -> tuple[list[SourceSentence], dict[str, Any]]:
    """Deterministically sample public OOD sentences, preferring distill-indexed nodes."""
    if isinstance(per_doc, bool) or not isinstance(per_doc, int) or per_doc < 1:
        raise ValueError(f"per_doc must be int >= 1, got {per_doc!r}")
    if isinstance(max_sentences, bool) or not isinstance(max_sentences, int) or max_sentences < 1:
        raise ValueError(f"max_sentences must be int >= 1, got {max_sentences!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be int, got {seed!r}")

    resolved_public = validate_public_input_path(public_jsonl)
    resolved_distill = validate_readonly_distill_dir(distill_dir)
    labels_path = resolved_distill / "labels.jsonl"
    vectors_path = resolved_distill / "vectors.jsonl"
    if not labels_path.is_file() or not vectors_path.is_file():
        raise ValueError(
            f"distill_dir {resolved_distill} must contain labels.jsonl and vectors.jsonl"
        )

    sentences, public_stats = _load_public_sentences(resolved_public)
    labels = _stream_distill_labels(labels_path)
    vector_ids = _stream_vector_node_ids(vectors_path)
    distill_ready = set(labels.keys()) & vector_ids

    by_doc: dict[str, list[Any]] = defaultdict(list)
    for sent in sentences:
        by_doc[sent.document_id].append(sent)

    sampled: list[SourceSentence] = []
    sampled_docs: set[str] = set()
    preferred_hits = 0

    for doc_id in sorted(by_doc.keys()):
        if len(sampled) >= max_sentences:
            break
        doc_sents = by_doc[doc_id]
        preferred = [s for s in doc_sents if s.node_id in distill_ready]
        fallback = [s for s in doc_sents if s.node_id not in distill_ready]
        preferred.sort(key=lambda s: (_deterministic_rank(seed, s.node_id), s.node_id))
        fallback.sort(key=lambda s: (_deterministic_rank(seed, s.node_id), s.node_id))

        ordered = preferred + fallback
        take_n = min(per_doc, len(ordered), max_sentences - len(sampled))
        for sent in ordered[:take_n]:
            if sent.node_id in distill_ready:
                preferred_hits += 1
            sampled.append(
                SourceSentence(
                    node_id=sent.node_id,
                    document_id=sent.document_id,
                    text=sent.text,
                    move=labels.get(sent.node_id),
                    section_type=sent.section_id,
                )
            )
            sampled_docs.add(doc_id)

    if not sampled:
        raise ValueError("no public sentences sampled")

    stats = {
        "public_documents": public_stats["documents"],
        "public_sentences": public_stats["sentences"],
        "distill_ready_sentences": len(distill_ready),
        "per_doc": per_doc,
        "max_sentences": max_sentences,
        "seed": seed,
        "sampled_documents": len(sampled_docs),
        "sampled_sentences": len(sampled),
        "sampled_in_distill": preferred_hits,
    }
    return sampled, stats


def run_rewrite(
    *,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    base_url: str | None = None,
    model: str,
    per_doc: int = 4,
    max_sentences: int = 160,
    seed: int = 0,
    max_tokens: int = 256,
    temperature: float = 0.0,
    resume: bool = False,
    client: LLMClient | None = None,
) -> dict[str, Any]:
    """Step A: deterministically sample public OOD sentences and run RG-02 rewrites."""
    safe_out = validate_safe_out_dir(
        out_dir, readonly_dirs=(DEFAULT_DISTILL_DIR, distill_dir)
    )
    sampled, sample_stats = sample_public_sentences(
        public_jsonl,
        distill_dir=distill_dir,
        per_doc=per_doc,
        max_sentences=max_sentences,
        seed=seed,
    )

    rewrites_path = safe_out / "rewrites.jsonl"
    existing_records: list[RewriteRecord] = []
    skip_ids: set[str] = set()
    if resume and rewrites_path.is_file():
        for rec in load_rewrites(rewrites_path):
            existing_records.append(rec)
            skip_ids.add(rec.node_id)

    if client is not None:
        llm = client
        resolved_base_url = base_url or DEFAULT_BASE_URL
    else:
        llm, resolved_base_url = _build_local_llm_client(base_url, model)
    t0 = time.perf_counter()
    new_records = list(
        rewrite_sentences(
            sampled,
            llm,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            skip_node_ids=skip_ids,
            seed=seed,
        )
    )
    elapsed_s = round(time.perf_counter() - t0, 4)

    all_records = existing_records + new_records
    _write_jsonl_atomic(rewrites_path, [rec.to_dict() for rec in all_records])

    status_counts: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    for rec in all_records:
        status_counts[rec.status] += 1
        if rec.status == STATUS_REJECTED and rec.content_check is not None:
            for reason in rec.content_check.reasons:
                rejection_reasons[reason] += 1

    meta: dict[str, Any] = {
        "schema": "g06-register-pilot-rewrite/1",
        "basis": PILOT_BASIS,
        "model": model,
        "base_url": resolved_base_url,
        "sampling": sample_stats,
        "counts": {
            "sampled": len(sampled),
            "resumed_skipped": len(skip_ids),
            "new_attempted": len(new_records),
            "total_records": len(all_records),
            "ok": status_counts[STATUS_OK],
            "rejected": status_counts[STATUS_REJECTED],
            "error": status_counts[STATUS_ERROR],
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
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
    _write_json_atomic(safe_out / "rewrite_meta.json", meta)
    return meta


def _embed_bge_m3_cuda(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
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


def run_embed(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    precision: str = "bf16",
    batch_size: int = 64,
    max_length: int = 512,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Step B: embed accepted (status == 'ok') rewrites with offline BGE-M3."""
    safe_out = validate_safe_out_dir(out_dir, readonly_dirs=(DEFAULT_DISTILL_DIR,))
    rewrites_path = safe_out / "rewrites.jsonl"
    if not rewrites_path.is_file():
        raise ValueError(f"missing rewrites.jsonl in {safe_out}")

    ok_records = [
        rec
        for rec in load_rewrites(rewrites_path)
        if rec.status == STATUS_OK and rec.rewrite_text is not None
    ]
    if not ok_records:
        raise ValueError(f"no accepted (status='ok') records found in {rewrites_path}")

    texts = [rec.rewrite_text for rec in ok_records if rec.rewrite_text is not None]
    if embed_fn is not None:
        t0 = time.perf_counter()
        vectors = [[float(x) for x in v] for v in embed_fn(texts)]
        embed_info: dict[str, Any] = {
            "model_id": model_id,
            "dim": len(vectors[0]) if vectors else 0,
            "precision": "injected",
            "device": "cpu",
            "card": "injected",
            "load_s": 0.0,
            "infer_s": round(time.perf_counter() - t0, 4),
            "peak_vram_mb": 0.0,
            "batch_size": batch_size,
        }
    else:
        vectors, embed_info = _embed_bge_m3_cuda(
            texts,
            model_id=model_id,
            precision=precision,
            batch_size=batch_size,
            max_length=max_length,
        )

    if len(vectors) != len(ok_records):
        raise ValueError(
            f"embedding count {len(vectors)} != accepted rewrite count {len(ok_records)}"
        )

    vec_records = [
        {
            "node_id": rec.node_id,
            "document_id": rec.document_id,
            "level": SENTENCE_LEVEL,
            "vector": vec,
        }
        for rec, vec in zip(ok_records, vectors, strict=True)
    ]
    vec_path = safe_out / "rewrite_vectors.jsonl"
    _write_jsonl_atomic(vec_path, vec_records)

    meta: dict[str, Any] = {
        "schema": "g06-register-pilot-embed/1",
        "basis": PILOT_BASIS,
        "embedded_count": len(vec_records),
        "embedding": embed_info,
        "gq_lease_id": _current_gq_lease_id(),
        "rewrite_vectors_jsonl": {
            "path": str(vec_path),
            "sha256": _sha256_file(vec_path),
            "bytes": vec_path.stat().st_size,
        },
        "computed_at": _utc_now_iso(),
    }
    _write_json_atomic(safe_out / "embed_meta.json", meta)
    return meta


def _summarize_scalar_dist(values: Sequence[float]) -> dict[str, Any]:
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


def _cohens_d_lists(a: Sequence[float], b: Sequence[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = (
        (len(a) - 1) * statistics.variance(a) + (len(b) - 1) * statistics.variance(b)
    ) / (len(a) + len(b) - 2)
    if pooled <= 0.0:
        return None
    return round((statistics.fmean(b) - statistics.fmean(a)) / math.sqrt(pooled), 6)


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def run_evaluate(
    *,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    genre: str = DEFAULT_GENRE,
    held_out_fraction: float = 0.2,
    seed: int = 0,
    min_support: int = DEFAULT_MIN_SUPPORT,
) -> dict[str, Any]:
    """Step C: run RG-01/RG-03/RG-04/RG-05 evaluation and emit counts-only summary."""
    safe_out = validate_safe_out_dir(
        out_dir, readonly_dirs=(DEFAULT_DISTILL_DIR, distill_dir)
    )
    resolved_distill = validate_readonly_distill_dir(distill_dir)

    rewrites_path = safe_out / "rewrites.jsonl"
    rewrite_vecs_path = safe_out / "rewrite_vectors.jsonl"
    distill_labels_path = resolved_distill / "labels.jsonl"
    distill_vecs_path = resolved_distill / "vectors.jsonl"
    for req_path in (
        rewrites_path,
        rewrite_vecs_path,
        distill_labels_path,
        distill_vecs_path,
    ):
        if not req_path.is_file():
            raise ValueError(f"required input file missing: {req_path}")

    t_start = time.perf_counter()
    all_records = list(load_rewrites(rewrites_path))
    if not all_records:
        raise ValueError(f"no rewrite records found in {rewrites_path}")

    status_counts: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    for rec in all_records:
        status_counts[rec.status] += 1
        if rec.status == STATUS_REJECTED and rec.content_check is not None:
            for reason in rec.content_check.reasons:
                rejection_reasons[reason] += 1

    ok_records = [
        rec
        for rec in all_records
        if rec.status == STATUS_OK and rec.rewrite_text is not None
    ]
    if not ok_records:
        raise ValueError("no accepted (status='ok') rewrite records to evaluate")

    ok_node_ids = {rec.node_id for rec in ok_records}
    corpus_vectors = _stream_selected_vectors(distill_vecs_path, ok_node_ids)
    rewrite_vectors = _stream_selected_vectors(rewrite_vecs_path, ok_node_ids)
    distill_labels = _stream_distill_labels(distill_labels_path, only_node_ids=ok_node_ids)

    paired_records = [
        rec
        for rec in ok_records
        if rec.node_id in corpus_vectors and rec.node_id in rewrite_vectors
    ]
    if not paired_records:
        raise ValueError("no paired corpus + rewrite vectors available for evaluation")

    # 1. RG-04 surface feature comparison (no aggregate score per I8)
    feature_report = compare_rewrite_features(paired_records)
    rg04_features: dict[str, Any] = {}
    for comp in feature_report.features:
        rg04_features[comp.name] = {
            "n_corpus": comp.a.n,
            "corpus_mean": None if comp.a.mean is None else round(comp.a.mean, 6),
            "corpus_median": None if comp.a.median is None else round(comp.a.median, 6),
            "n_llm": comp.b.n,
            "llm_mean": None if comp.b.mean is None else round(comp.b.mean, 6),
            "llm_median": None if comp.b.median is None else round(comp.b.median, 6),
            "mean_diff_llm_minus_corpus": (
                None if comp.mean_diff is None else round(comp.mean_diff, 6)
            ),
            "cohens_d": None if comp.cohens_d is None else round(comp.cohens_d, 6),
        }
    rg04_summary = {
        "features": rg04_features,
        "display_order_by_abs_d": [c.name for c in feature_report.sorted_by_effect()],
        "no_aggregate_metric": True,
    }

    # 2. RG-02 -> RG-03 RegisterExample stream with ordered FIFO lookup (handles verbatim pairs)
    vec_queues: dict[str, deque[tuple[float, ...]]] = defaultdict(deque)
    for rec in paired_records:
        assert rec.rewrite_text is not None
        vec_queues[rec.source_text].append(corpus_vectors[rec.node_id])
        vec_queues[rec.rewrite_text].append(rewrite_vectors[rec.node_id])

    def _lookup_embed(text: str) -> Sequence[float]:
        q = vec_queues.get(text)
        if not q:
            raise KeyError("unexpected text not found in paired vector queue")
        return q.popleft()

    examples = list(
        to_register_examples(paired_records, _lookup_embed, level=SENTENCE_LEVEL)
    )
    train_examples, held_out_examples = split_by_document(
        examples, held_out_fraction=held_out_fraction, seed=seed
    )
    train_docs = {ex.document_id for ex in train_examples}
    held_out_docs = {ex.document_id for ex in held_out_examples}
    zero_doc_leakage = train_docs.isdisjoint(held_out_docs)
    if not zero_doc_leakage:
        raise AssertionError("document leakage detected between train and held_out")

    now_iso = _utc_now_iso()
    flags_default = default_flags()
    register_fit_flag = flags_default.get("register_fit")
    register_fit_default_off = (
        register_fit_flag is None or not register_fit_flag.enabled
    )

    # 3. RG-01 / RG-05 GenreRegisterProfile on train docs, assess held-out docs
    train_style_samples: list[StyleSample] = []
    for rec in paired_records:
        if rec.document_id not in train_docs:
            continue
        move = rec.move or distill_labels.get(rec.node_id) or "unlabeled"
        train_style_samples.append(
            StyleSample(
                document_id=rec.document_id,
                genre=genre,
                move=move,
                level=SENTENCE_LEVEL,
                vector=corpus_vectors[rec.node_id],
            )
        )

    profile = build_genre_profile(
        train_style_samples,
        genre=genre,
        level=SENTENCE_LEVEL,
        min_support=min_support,
    )

    held_out_corpus_dists: list[float] = []
    held_out_llm_dists: list[float] = []
    held_out_unknown_move = 0
    register_signal_emitted_default = 0

    for rec in paired_records:
        if rec.document_id not in held_out_docs:
            continue
        move = rec.move or distill_labels.get(rec.node_id) or "unlabeled"
        c_assess = assess_register_fit(
            profile,
            node_id=f"{rec.node_id}:corpus",
            level=SENTENCE_LEVEL,
            move=move,
            vector=corpus_vectors[rec.node_id],
        )
        l_assess = assess_register_fit(
            profile,
            node_id=f"{rec.node_id}:llm",
            level=SENTENCE_LEVEL,
            move=move,
            vector=rewrite_vectors[rec.node_id],
        )
        if c_assess is None or l_assess is None:
            held_out_unknown_move += 1
            continue
        held_out_corpus_dists.append(c_assess.distance)
        held_out_llm_dists.append(l_assess.distance)
        if emit_register_signal(c_assess, computed_at=now_iso) is not None:
            register_signal_emitted_default += 1
        if emit_register_signal(l_assess, computed_at=now_iso) is not None:
            register_signal_emitted_default += 1

    move_support = {
        mv: {
            "sample_count": mp.sample_count,
            "document_support": mp.document_support,
            "mean_distance": round(mp.mean_distance, 6),
            "std_distance": round(mp.std_distance, 6),
        }
        for mv, mp in profile.profiles.items()
    }
    mean_dist_diff = (
        round(
            statistics.fmean(held_out_llm_dists) - statistics.fmean(held_out_corpus_dists),
            6,
        )
        if held_out_corpus_dists and held_out_llm_dists
        else None
    )
    rg01_summary = {
        "genre": genre,
        "level": SENTENCE_LEVEL,
        "dimension": profile.dimension,
        "min_support": min_support,
        "train_documents": len(train_docs),
        "held_out_documents": len(held_out_docs),
        "zero_doc_leakage": zero_doc_leakage,
        "moves_in_profile": len(profile.profiles),
        "move_profiles": move_support,
        "held_out_unknown_move_skipped": held_out_unknown_move,
        "held_out_corpus_distance": _summarize_scalar_dist(held_out_corpus_dists),
        "held_out_llm_distance": _summarize_scalar_dist(held_out_llm_dists),
        "held_out_mean_distance_diff_llm_minus_corpus": mean_dist_diff,
        "held_out_distance_cohens_d": _cohens_d_lists(
            held_out_corpus_dists, held_out_llm_dists
        ),
        "emit_register_signal_default_off_verified": register_signal_emitted_default == 0,
        "emit_register_signal_emitted_default": register_signal_emitted_default,
    }

    # 4. RG-03 CorpusVsLLMClassifier (logreg & mlp)
    rg03_summary: dict[str, Any] = {
        "level": SENTENCE_LEVEL,
        "held_out_fraction": held_out_fraction,
        "seed": seed,
        "train_examples": len(train_examples),
        "train_documents": len(train_docs),
        "held_out_examples": len(held_out_examples),
        "held_out_documents": len(held_out_docs),
        "zero_doc_leakage": zero_doc_leakage,
        "i2_sentence_level_enforced": True,
    }
    for kind in ("logreg", "mlp"):
        clf = CorpusVsLLMClassifier(
            model_kind=kind,
            seed=seed,
            min_support=min_support,
        )
        t_fit = time.perf_counter()
        clf.fit(train_examples)
        fit_s = round(time.perf_counter() - t_fit, 4)

        metrics = clf.evaluate(held_out_examples)
        preds = clf.predict_batch(held_out_examples)
        clf_signal_emitted_default = 0
        for pred in preds:
            if emit_classifier_signal(pred, computed_at=now_iso) is not None:
                clf_signal_emitted_default += 1

        rg03_summary[kind] = {
            "fit_s": fit_s,
            "document_support": clf.document_support,
            "held_out": {
                "examples": metrics.examples,
                "documents": metrics.documents,
                "corpus_count": metrics.corpus_count,
                "llm_count": metrics.llm_count,
                "accuracy": round(metrics.accuracy, 6),
                "precision_llm": round(metrics.precision_llm, 6),
                "recall_llm": round(metrics.recall_llm, 6),
                "f1_llm": round(metrics.f1_llm, 6),
                "macro_f1": round(metrics.macro_f1, 6),
                "roc_auc": None if metrics.roc_auc is None else round(metrics.roc_auc, 6),
            },
            "emit_classifier_signal_default_off_verified": (
                clf_signal_emitted_default == 0
            ),
            "emit_classifier_signal_emitted_default": clf_signal_emitted_default,
        }

    rewrite_meta = _read_optional_json(safe_out / "rewrite_meta.json")
    embed_meta = _read_optional_json(safe_out / "embed_meta.json")
    gq_leases: dict[str, Any] = {
        "rewrite": None if rewrite_meta is None else rewrite_meta.get("gq_lease_id"),
        "embed": None if embed_meta is None else embed_meta.get("gq_lease_id"),
        "evaluate": _current_gq_lease_id(),
    }

    summary: dict[str, Any] = {
        "schema": "g06-register-pilot-summary/1",
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g06_gate_passed": False,
        "register_fit_default_off": register_fit_default_off,
        "offline": True,
        "private_corpus_touched": False,
        "test_half_touched": False,
        "gq_leases": gq_leases,
        "thread_caps": _thread_caps_env(),
        "rg02_rewrites": {
            "model": None if rewrite_meta is None else rewrite_meta.get("model"),
            "total_records": len(all_records),
            "ok": status_counts[STATUS_OK],
            "rejected": status_counts[STATUS_REJECTED],
            "error": status_counts[STATUS_ERROR],
            "paired_with_vectors": len(paired_records),
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
        },
        "rg04_features": rg04_summary,
        "rg01_rg05_profile": rg01_summary,
        "rg03_classifier": rg03_summary,
        "artifacts": {
            "rewrites_jsonl": {
                "path": str(rewrites_path),
                "sha256": _sha256_file(rewrites_path),
                "bytes": rewrites_path.stat().st_size,
            },
            "rewrite_vectors_jsonl": {
                "path": str(rewrite_vecs_path),
                "sha256": _sha256_file(rewrite_vecs_path),
                "bytes": rewrite_vecs_path.stat().st_size,
            },
            "distill_labels_jsonl": {
                "path": str(distill_labels_path),
                "sha256": _sha256_file(distill_labels_path),
                "bytes": distill_labels_path.stat().st_size,
            },
            "distill_vectors_jsonl": {
                "path": str(distill_vecs_path),
                "sha256": _sha256_file(distill_vecs_path),
                "bytes": distill_vecs_path.stat().st_size,
            },
        },
        "eval_elapsed_s": round(time.perf_counter() - t_start, 4),
        "computed_at": now_iso,
    }
    _write_json_atomic(safe_out / "register_pilot_summary.json", summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_register_pilot",
        description=(
            "Offline/local public-OOD register profile pilot exercising "
            "RG-01..RG-05 and GE-04 (G-06 pending, register_fit default OFF)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rew = sub.add_parser("rewrite", help="Sample public OOD sentences and run RG-02 rewrites.")
    p_rew.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_rew.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_rew.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_rew.add_argument("--base-url", type=str, default=None)
    p_rew.add_argument("--model", type=str, default=os.environ.get("GQ_MODEL", ""))
    p_rew.add_argument("--per-doc", type=int, default=4)
    p_rew.add_argument("--max-sentences", type=int, default=160)
    p_rew.add_argument("--seed", type=int, default=0)
    p_rew.add_argument("--max-tokens", type=int, default=256)
    p_rew.add_argument("--temperature", type=float, default=0.0)
    p_rew.add_argument("--resume", action="store_true")

    p_emb = sub.add_parser("embed", help="Embed accepted rewrites with offline BGE-M3.")
    p_emb.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_emb.add_argument("--model-id", type=str, default=DEFAULT_BGE_M3_MODEL_ID)
    p_emb.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp32"))
    p_emb.add_argument("--batch-size", type=int, default=64)
    p_emb.add_argument("--max-length", type=int, default=512)

    p_ev = sub.add_parser("evaluate", help="Run RG-01/RG-03/RG-04/RG-05 evaluation.")
    p_ev.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_ev.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_ev.add_argument("--genre", type=str, default=DEFAULT_GENRE)
    p_ev.add_argument("--held-out-fraction", type=float, default=0.2)
    p_ev.add_argument("--seed", type=int, default=0)
    p_ev.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    try:
        if args.command == "rewrite":
            if not args.model or not str(args.model).strip():
                raise ValueError("--model (or $GQ_MODEL) must be non-empty")
            result = run_rewrite(
                public_jsonl=args.public_jsonl,
                distill_dir=args.distill_dir,
                out_dir=args.out,
                base_url=args.base_url,
                model=args.model,
                per_doc=args.per_doc,
                max_sentences=args.max_sentences,
                seed=args.seed,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                resume=args.resume,
            )
        elif args.command == "embed":
            result = run_embed(
                out_dir=args.out,
                model_id=args.model_id,
                precision=args.precision,
                batch_size=args.batch_size,
                max_length=args.max_length,
            )
        else:
            result = run_evaluate(
                out_dir=args.out,
                distill_dir=args.distill_dir,
                genre=args.genre,
                held_out_fraction=args.held_out_fraction,
                seed=args.seed,
                min_support=args.min_support,
            )
    except (OSError, ValueError, TypeError, AssertionError, RuntimeError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
