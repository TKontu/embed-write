"""Live offline/local Stage-2 grounded drafting pilot (R313/A778).

Exercises the full Stage-2 drafting stack end-to-end on public open-license
OOD-01 documents (zero private corpus text, zero ``test_half``, ``$0.00`` USD):

- ``AD-01`` (``service.draft_planner``: ``plan_section`` / ``plan_report``)
- ``AD-02`` (``service.source_selection``: ``select_sources``)
- ``AD-03`` (``service.draft_generator``: ``generate_draft``)
- ``AD-04`` (``service.grounding_check``: ``check_grounding``)
- ``AD-05`` (``service.number_check``: ``check_quantities``)
- ``AD-06`` (``service.draft_assembly``: ``assemble_draft``, ``status="draft"``,
  ``provenance="machine"``)
- ``AD-07`` (``service.draft_status``: strict I5 — drafts stay ``"draft"``,
  ``mark_reviewed`` is never called automatically)
- ``AD-08`` (``service.draft_review``: ``open_draft_review``, ``to_editor_payload``)
- ``EX-01``/``EX-02`` (``analysis.exemplar_index``: 128-dim PCA per D-193,
  sentence level per I2, strict ``current_document_id`` exclusion)
- ``GE-04``/``GE-06`` (``generation.llm_client.LLMClient`` +
  ``GenerationRunRecord``)
- ``D-192`` P3 (``analysis.source_coverage``: ``from_source_item`` +
  ``check_source_coverage`` with offline ``BAAI/bge-m3`` + directional
  ``DeBERTa-v3-large-mnli-fever-anli-ling-wanli`` NLI)

Unwired in live UI/editor by design until gates ``G-02`` and ``G-05`` pass (I6).
Offline/local only (I9): zero top-level ``torch``, ``transformers``, or ``numpy``
imports; local gateway only, no proxies, no HTTP redirects. Counts-only summary
output with zero raw text and zero aggregate quality metrics (I8, D-197).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.exemplar_index import (
    DEFAULT_PCA_DIMS,
    ExemplarIndex,
    IndexedPassage,
    fit_pca_projection,
)
from analysis.expected_moves import ExpectedMoves
from analysis.source_coverage import (
    DraftUnit,
    check_source_coverage,
    from_source_item,
)
from analysis.transitions import LabelledSection, TransitionStats
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams, to_json as run_record_to_json
from service.draft_planner import SectionPlan, plan_report
from service.draft_status import DRAFT
from service.quantities import extract_quantities
from service.source_items import (
    CANONICAL_UNITS,
    Provenance,
    SourceItem,
    to_dict as source_item_to_dict,
    validate_source_item,
)
from service.source_selection import lexical_score, make_embedding_scorer

DEFAULT_PUBLIC_PATH = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ad03-draft-pilot-r313")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

SOURCE_SCORER_LEXICAL = "lexical"
SOURCE_SCORER_EMBEDDING = "embedding"
VALID_SOURCE_SCORERS: tuple[str, ...] = (SOURCE_SCORER_LEXICAL, SOURCE_SCORER_EMBEDDING)
DEFAULT_SOURCE_VECTORS_FILENAME = "source_vectors.json"

DEFAULT_GENRE = "public_ood"
DEFAULT_SECTION_TYPES: tuple[str, ...] = ("introduction", "results")
FALLBACK_SECTION_TYPES: tuple[str, ...] = ("introduction", "body")
DEFAULT_SEED = 0
DEFAULT_TRAIN_COUNT = 31
DEFAULT_TARGET_DOCS = 5
DEFAULT_MIN_SUPPORT = 5
DEFAULT_MAX_MOVES = 3
DEFAULT_K_SOURCES = 5
DEFAULT_EXEMPLAR_LIMIT = 3
DEFAULT_MIN_SOURCE_ITEMS = 8
DEFAULT_MAX_SOURCE_ITEMS = 12
MAX_RESPONSE_BYTES = 4 * 1024 * 1024

PILOT_BASIS = (
    "LLM-built / public-OOD provisional "
    "(no expert judgment, not a G-02 or G-05 gate verdict)"
)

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

_ALLOWED_PUBLIC_SOURCES = frozenset({"arxiv", "gutenberg", "public", "open"})
_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_THINK_BLOCK_RE = re.compile(
    r"<(?:thought|think)>.*?</(?:thought|think)>",
    re.DOTALL | re.IGNORECASE,
)
_HEADING_PREFIX_RE = re.compile(r"(?m)^[ \t]*#+\s*")
_SAFE_ID_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_SEVERITY_ORDER: tuple[str, ...] = ("high", "medium", "low")
_SEVERITY_RANK: dict[str, int] = {label: i for i, label in enumerate(_SEVERITY_ORDER)}

_DRAFT_SYSTEM_PROMPT = (
    "You are a technical writer drafting one prose block for the requested move. "
    "Write 2 to 3 plain prose sentences grounded strictly in the provided Source items, "
    "preserving exact numbers and units. Do not output Markdown headings (#), bullet lists, "
    "preamble, or meta-commentary."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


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


def _find_forbidden_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in _FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def validate_public_input_path(path: str | Path) -> Path:
    """Refuse private corpus, test_half, annotations, or .env input paths."""
    raw = Path(path)
    resolved = raw.resolve(strict=False)
    for candidate in (raw, resolved):
        bad = _find_forbidden_token(candidate)
        if bad is not None:
            raise ValueError(
                f"Refused input path containing forbidden private token {bad!r}: {path}"
            )
    return resolved


def validate_safe_output_path(
    path: str | Path,
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    repo_root: Path | None = None,
) -> Path:
    """Refuse private tokens, tracked repo paths outside output/, and read-only distill-r313."""
    raw = Path(path)
    resolved = raw.resolve(strict=False)
    for candidate in (raw, resolved):
        bad = _find_forbidden_token(candidate)
        if bad is not None:
            raise ValueError(
                f"Refused output path containing forbidden private token {bad!r}: {path}"
            )

    ro_distill = Path(distill_dir).resolve(strict=False)
    if resolved == ro_distill or _is_relative_to(resolved, ro_distill):
        raise ValueError(
            f"Refused write into read-only distill directory {ro_distill}: {path}"
        )

    roots = (repo_root.resolve(strict=False),) if repo_root is not None else _repo_roots()
    for root in roots:
        if resolved == root or _is_relative_to(resolved, root):
            allowed_output = (root / "output").resolve(strict=False)
            if not (resolved == allowed_output or _is_relative_to(resolved, allowed_output)):
                raise ValueError(
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def resolve_gateway_url(gateway_url: str | None = None) -> str:
    """Resolve and validate the local llama-swap gateway URL (I9)."""
    raw = gateway_url if gateway_url is not None else os.environ.get("LLAMASWAP_URL", "")
    raw = raw.strip() if isinstance(raw, str) else ""
    if not raw:
        raw = DEFAULT_GATEWAY_URL
    return validate_gateway_url(raw)


def validate_gateway_url(url: str) -> str:
    """Allow only localhost, loopback, or RFC1918 LAN HTTP(S) gateway URLs (I9)."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Gateway URL must be a non-empty string")
    cleaned = url.strip()
    if any(c.isspace() or ord(c) < 32 for c in cleaned):
        raise ValueError("Gateway URL contains control or whitespace characters")
    parts = urllib.parse.urlsplit(cleaned)
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or "?" in cleaned
        or "#" in cleaned
    ):
        raise ValueError(
            "Gateway URL must be an HTTP(S) URL without credentials, query, or fragment"
        )
    host = parts.hostname.lower()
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
            f"Refused non-local/remote gateway URL (invariant I9 local-only): {url}"
        )
    return cleaned.rstrip("/")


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


class _BytesResponse(io.BytesIO):
    def __enter__(self) -> _BytesResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False


def _read_local_gateway_api_key() -> str:
    """Read local llama-swap API key from env or local .env files (never logged)."""
    env_key = os.environ.get("LLAMASWAP_API_KEY", "").strip()
    if env_key:
        return env_key
    for env_file in (Path("/work/gpuqueue/.env"), Path("/work/embed-write/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and key.strip() == "LLAMASWAP_API_KEY":
                    return value.strip().strip("\"'")
    return ""


def _sanitize_generated_block(text: str) -> str:
    """Strip thinking tags and accidental Markdown heading prefixes from model output."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    cleaned = _HEADING_PREFIX_RE.sub("", cleaned).strip()
    # Collapse blank lines inside a single move block into spaces so assembly keeps 1 block.
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return " ".join(lines).strip()


def make_local_gateway_transport(
    gateway_url: str,
    *,
    timeout_s: float = 180.0,
    api_key: str | None = None,
) -> Callable[[urllib.request.Request], Any]:
    """Build a proxy-free, redirect-free local HTTP transport for LLMClient."""
    validate_gateway_url(gateway_url)
    resolved_key = _read_local_gateway_api_key() if api_key is None else api_key
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )

    def _transport(request: urllib.request.Request) -> _BytesResponse:
        validate_gateway_url(request.full_url)
        raw_body = request.data or b"{}"
        payload = json.loads(raw_body.decode("utf-8"))
        messages = list(payload.get("messages") or [])
        payload["messages"] = [
            {"role": "system", "content": _DRAFT_SYSTEM_PROMPT},
            *messages,
        ]
        headers = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"
        outbound = urllib.request.Request(
            request.full_url,
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with opener.open(outbound, timeout=timeout_s) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("LLM response exceeds 4 MiB cap")
        parsed = json.loads(raw.decode("utf-8"))
        choices = parsed.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                content = _sanitize_generated_block(msg["content"])
                if not content and isinstance(msg.get("reasoning_content"), str):
                    content = _sanitize_generated_block(msg["reasoning_content"])
                msg["content"] = content
        encoded = json.dumps(parsed, allow_nan=False).encode("utf-8")
        return _BytesResponse(encoded)

    return _transport


def build_local_llm_client(
    model: str,
    *,
    gateway_url: str | None = None,
    timeout_s: float = 180.0,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> LLMClient:
    """Create a GE-04 LLMClient bound strictly to the validated local gateway."""
    resolved_url = resolve_gateway_url(gateway_url)
    host = (urllib.parse.urlsplit(resolved_url).hostname or "").lower()
    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    chosen_transport = (
        transport
        if transport is not None
        else make_local_gateway_transport(resolved_url, timeout_s=timeout_s)
    )
    return LLMClient(
        resolved_url,
        model,
        allow_remote=not is_loopback,
        transport=chosen_transport,
    )


def _write_bytes_atomic(
    path: str | Path,
    data: bytes,
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
) -> str:
    """Atomically write bytes with 0o600 permissions and return SHA-256 hex digest."""
    out_path = validate_safe_output_path(path, distill_dir=distill_dir)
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


def write_json_atomic(
    path: str | Path,
    payload: Mapping[str, Any],
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
) -> str:
    data = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    return _write_bytes_atomic(path, data, distill_dir=distill_dir)


def write_jsonl_atomic(
    path: str | Path,
    records: Sequence[Mapping[str, Any]],
    *,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
) -> str:
    lines = [
        json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False)
        for rec in records
    ]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return _write_bytes_atomic(path, data, distill_dir=distill_dir)


def normalize_section_type(heading: str) -> str:
    """Map raw section headings deterministically to canonical section types."""
    h = heading.strip().lower()
    if "intro" in h:
        return "introduction"
    if "related" in h or "background" in h or "preliminar" in h:
        return "background"
    if any(tok in h for tok in ("method", "model", "algorithm", "formulation", "setup", "approach")):
        return "methods"
    if any(tok in h for tok in ("result", "experiment", "evaluation", "empirical")):
        return "results"
    if "discuss" in h or "limitation" in h:
        return "discussion"
    if "conclu" in h or "summary" in h:
        return "conclusion"
    return "body"


def split_document_ids(
    doc_ids: Iterable[str],
    *,
    train_count: int = DEFAULT_TRAIN_COUNT,
    seed: int = DEFAULT_SEED,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Deterministically split unique document IDs into disjoint train and held-out sets."""
    unique = sorted(set(doc_ids))
    if train_count < 1 or train_count >= len(unique):
        raise ValueError(
            f"train_count ({train_count}) must be in [1, {len(unique) - 1}]"
        )
    shuffled = list(unique)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    train_ids = tuple(sorted(shuffled[:train_count]))
    heldout_ids = tuple(sorted(shuffled[train_count:]))
    return train_ids, heldout_ids


@dataclass(frozen=True)
class SentenceRecord:
    node_id: str
    document_id: str
    section_id: str
    section_type: str
    heading: str
    text: str
    move: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class PublicDocRecord:
    document_id: str
    area: str
    source: str
    sections: tuple[tuple[str, str, tuple[SentenceRecord, ...]], ...]

    @property
    def all_sentences(self) -> tuple[SentenceRecord, ...]:
        return tuple(s for _, _, sents in self.sections for s in sents)


def load_public_ood_corpus(
    public_path: str | Path = DEFAULT_PUBLIC_PATH,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
) -> dict[str, PublicDocRecord]:
    """Load public OOD-01 documents joined with read-only distill labels and vectors."""
    pub_file = validate_public_input_path(public_path)
    dist_path = validate_public_input_path(distill_dir)

    labels_path = dist_path / "labels.jsonl"
    vectors_path = dist_path / "vectors.jsonl"
    docs_path = dist_path / "documents.jsonl"

    doc_map: dict[str, str] = {}
    with docs_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            doc_map[str(row["node_id"])] = str(row["document_id"])

    label_map: dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            label_map[str(row["node_id"])] = str(row["label"])

    vector_map: dict[str, tuple[float, ...]] = {}
    with vectors_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            vector_map[str(row["node_id"])] = tuple(float(v) for v in row["vector"])

    by_doc_meta: dict[str, tuple[str, str]] = {}
    by_doc_sections: dict[str, list[tuple[str, str, tuple[SentenceRecord, ...]]]] = {}

    with pub_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            src = str(row.get("source", "")).strip().lower()
            if src not in _ALLOWED_PUBLIC_SOURCES:
                raise ValueError(
                    f"Refused non-public source metadata {src!r} in {pub_file}"
                )
            doc_id = str(row["doc"])
            sec_id = str(row["section"])
            heading = str(row.get("heading", sec_id))
            sec_type = normalize_section_type(heading)
            area = str(row.get("area", "public_ood"))
            by_doc_meta.setdefault(doc_id, (area, src))

            sents: list[SentenceRecord] = []
            for pi, para in enumerate(row.get("paragraphs", ())):
                for si, sent_text in enumerate(para.get("frame", ())):
                    node_id = f"{doc_id}__{sec_id}__p{pi:04d}__s{si:04d}"
                    if node_id not in label_map or node_id not in vector_map:
                        continue
                    if node_id in doc_map and doc_map[node_id] != doc_id:
                        raise ValueError(
                            f"Document ID mismatch for {node_id}: {doc_map[node_id]!r} vs {doc_id!r}"
                        )
                    text_clean = str(sent_text).strip()
                    if not text_clean:
                        continue
                    sents.append(
                        SentenceRecord(
                            node_id=node_id,
                            document_id=doc_id,
                            section_id=sec_id,
                            section_type=sec_type,
                            heading=heading,
                            text=text_clean,
                            move=label_map[node_id],
                            vector=vector_map[node_id],
                        )
                    )
            if sents:
                by_doc_sections.setdefault(doc_id, []).append((sec_id, sec_type, tuple(sents)))

    corpus: dict[str, PublicDocRecord] = {}
    for doc_id in sorted(by_doc_sections):
        area, src = by_doc_meta[doc_id]
        corpus[doc_id] = PublicDocRecord(
            document_id=doc_id,
            area=area,
            source=src,
            sections=tuple(by_doc_sections[doc_id]),
        )
    return corpus


def select_target_documents(
    corpus: Mapping[str, PublicDocRecord],
    heldout_ids: Sequence[str],
    *,
    count: int = DEFAULT_TARGET_DOCS,
) -> tuple[str, ...]:
    """Deterministically pick held-out docs, prioritizing docs with numeric sentences."""
    if count < 1 or count > len(heldout_ids):
        raise ValueError(
            f"target_docs ({count}) must be in [1, {len(heldout_ids)}]"
        )
    scored: list[tuple[int, int, str]] = []
    for doc_id in heldout_ids:
        rec = corpus[doc_id]
        sents = rec.all_sentences
        qty_sents = sum(1 for s in sents if extract_quantities(s.text))
        scored.append((-qty_sents, -len(sents), doc_id))
    scored.sort()
    return tuple(doc_id for _, _, doc_id in scored[:count])


def _safe_source_item_id(prefix: str, node_id: str) -> str:
    cleaned = _SAFE_ID_CHAR_RE.sub("_", node_id).strip("_")
    return f"{prefix}_{cleaned}" if cleaned else prefix


def build_source_items_for_doc(
    doc: PublicDocRecord,
    *,
    min_items: int = DEFAULT_MIN_SOURCE_ITEMS,
    max_items: int = DEFAULT_MAX_SOURCE_ITEMS,
) -> tuple[SourceItem, ...]:
    """Build bounded SR-02 SourceItem inputs from a public OOD target document."""
    sents = list(doc.all_sentences)
    if not sents:
        raise ValueError(f"Document {doc.document_id!r} has no sentences")

    numeric: list[SentenceRecord] = []
    other: list[SentenceRecord] = []
    for s in sents:
        if extract_quantities(s.text):
            numeric.append(s)
        else:
            other.append(s)

    # Prefer numeric sentences (up to ~70% of budget) plus contextual non-numeric ones.
    target_n = min(max_items, max(min_items, len(sents)))
    target_n = min(target_n, len(sents))
    num_quota = min(len(numeric), max(1, (target_n * 2) // 3))
    chosen: list[SentenceRecord] = numeric[:num_quota]
    rem = target_n - len(chosen)
    if rem > 0:
        chosen.extend(other[:rem])
    if len(chosen) < target_n:
        chosen.extend(numeric[num_quota : num_quota + (target_n - len(chosen))])

    items: list[SourceItem] = []
    for idx, s in enumerate(chosen, start=1):
        qs = extract_quantities(s.text)
        units = tuple(sorted({q.unit for q in qs if q.unit in CANONICAL_UNITS}))
        item_type = "measurement" if qs else "observation"
        item = SourceItem(
            id=_safe_source_item_id(f"s{idx:02d}", s.node_id),
            type=item_type,
            content=s.text,
            units=units,
            provenance=Provenance(
                source=doc.document_id,
                locator=s.node_id,
                recorded_by="live_draft_pilot",
                recorded_at=None,
            ),
        )
        # Round-trip through SR-02 validator to guarantee schema conformance.
        items.append(validate_source_item(source_item_to_dict(item)))
    return tuple(items)


def _mean_vector_stdlib(vectors: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    dim = len(vectors[0])
    n = len(vectors)
    return tuple(math.fsum(v[j] for v in vectors) / n for j in range(dim))


def build_train_models(
    corpus: Mapping[str, PublicDocRecord],
    train_ids: Sequence[str],
    *,
    genre: str = DEFAULT_GENRE,
    pca_dims: int = DEFAULT_PCA_DIMS,
) -> tuple[
    TransitionStats,
    ExpectedMoves,
    ExemplarIndex,
    dict[tuple[str, str], tuple[float, ...]],
    tuple[float, ...],
    dict[str, str],
]:
    """Fit SQ-01 TransitionStats, SQ-02 ExpectedMoves, and EX-01 ExemplarIndex on train docs only."""
    labelled_sections: list[LabelledSection] = []
    passages: list[IndexedPassage] = []
    bucket_vecs: dict[tuple[str, str], list[tuple[float, ...]]] = {}
    all_vecs: list[tuple[float, ...]] = []
    exemplar_doc_map: dict[str, str] = {}

    for doc_id in train_ids:
        doc = corpus[doc_id]
        for _, sec_type, sents in doc.sections:
            moves = tuple(s.move for s in sents)
            labelled_sections.append(
                LabelledSection(
                    document_id=doc_id,
                    section_type=sec_type,
                    moves=moves,
                )
            )
            for s in sents:
                passages.append(
                    IndexedPassage(
                        id=s.node_id,
                        document_id=doc_id,
                        genre=genre,
                        section_type=sec_type,
                        move=s.move,
                        level="sentence",
                        text=s.text,
                        vector=s.vector,
                    )
                )
                exemplar_doc_map[s.node_id] = doc_id
                bucket_vecs.setdefault((sec_type, s.move), []).append(s.vector)
                all_vecs.append(s.vector)

    transitions = TransitionStats.from_sections(labelled_sections)
    expected = ExpectedMoves.from_sections(labelled_sections)

    input_dim = len(passages[0].vector)
    effective_pca = min(pca_dims, len(passages), input_dim)
    projection = fit_pca_projection(
        passages,
        n_components=effective_pca,
        center_by_document=True,
    )
    exemplar_index = ExemplarIndex.from_passages(passages, projection=projection)

    move_centroids: dict[tuple[str, str], tuple[float, ...]] = {
        key: _mean_vector_stdlib(vecs) for key, vecs in bucket_vecs.items()
    }
    global_centroid = _mean_vector_stdlib(all_vecs)
    return (
        transitions,
        expected,
        exemplar_index,
        move_centroids,
        global_centroid,
        exemplar_doc_map,
    )


def _is_severity_sorted(open_issues: Sequence[Mapping[str, Any]]) -> bool:
    ranks = [_SEVERITY_RANK.get(str(i["severity"]), len(_SEVERITY_ORDER)) for i in open_issues]
    return ranks == sorted(ranks)


def _plan_sections_with_fallback(
    genre: str,
    section_types: Sequence[str],
    transitions: TransitionStats,
    expected: ExpectedMoves,
    *,
    min_support: int,
    max_moves: int,
) -> tuple[tuple[SectionPlan, ...], bool]:
    """Plan requested sections; fall back cleanly if none meet min_support."""
    plans = plan_report(
        genre,
        section_types,
        transitions,
        expected,
        include_optional=True,
        min_support=min_support,
        max_moves=max_moves,
    )
    if any(not p.insufficient_support and p.moves for p in plans):
        return plans, False
    fallback_plans = plan_report(
        genre,
        FALLBACK_SECTION_TYPES,
        transitions,
        expected,
        include_optional=True,
        min_support=min_support,
        max_moves=max_moves,
    )
    return fallback_plans, True


def _move_query_text(query: str) -> str:
    """Format a MoveRequest query ('<section_type>: <move>') as natural text for embedding."""
    return query.replace("_", " ").strip()


def _collect_plan_queries(plans: Sequence[SectionPlan]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for plan in plans:
        for req in plan.to_move_requests():
            if req.query not in seen:
                seen.add(req.query)
                ordered.append(req.query)
    return tuple(ordered)


def run_embed_sources(
    *,
    public_path: str | Path = DEFAULT_PUBLIC_PATH,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    section_types: Sequence[str] = DEFAULT_SECTION_TYPES,
    genre: str = DEFAULT_GENRE,
    train_count: int = DEFAULT_TRAIN_COUNT,
    target_docs: int = DEFAULT_TARGET_DOCS,
    min_support: int = DEFAULT_MIN_SUPPORT,
    max_moves: int = DEFAULT_MAX_MOVES,
    pca_dims: int = DEFAULT_PCA_DIMS,
    seed: int = DEFAULT_SEED,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    batch_size: int = 32,
    embed_lease_id: str | None = None,
    embed_texts_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Pre-embed AD-02 move queries and SourceItems under a clean GPU lease (I9)."""
    safe_out = validate_safe_output_path(out_dir, distill_dir=distill_dir)
    corpus = load_public_ood_corpus(public_path, distill_dir)
    train_ids, heldout_ids = split_document_ids(
        corpus.keys(),
        train_count=train_count,
        seed=seed,
    )
    transitions, expected, _, _, _, _ = build_train_models(
        corpus, train_ids, genre=genre, pca_dims=pca_dims
    )
    plans, used_fallback = _plan_sections_with_fallback(
        genre,
        section_types,
        transitions,
        expected,
        min_support=min_support,
        max_moves=max_moves,
    )
    selected_targets = select_target_documents(corpus, heldout_ids, count=target_docs)
    queries = _collect_plan_queries(plans)

    doc_items: dict[str, tuple[SourceItem, ...]] = {
        doc_id: build_source_items_for_doc(corpus[doc_id])
        for doc_id in selected_targets
    }

    embed_stats: dict[str, Any] = {
        "model_id": bge_model_id if embed_texts_fn is None else "injected",
        "device": "injected" if embed_texts_fn is not None else "unknown",
        "precision": "injected" if embed_texts_fn is not None else "unknown",
        "load_s": 0.0,
        "embed_s": 0.0,
        "peak_vram_mb": 0.0,
    }
    if embed_texts_fn is None:
        embed_texts_fn, embed_stats = _load_local_bge_m3_text_embedder(
            bge_model_id, batch_size=batch_size
        )

    texts_to_embed: list[str] = [_move_query_text(q) for q in queries]
    item_refs: list[tuple[str, str]] = []
    for doc_id in selected_targets:
        for it in doc_items[doc_id]:
            texts_to_embed.append(it.content)
            item_refs.append((doc_id, it.id))

    all_vecs = [list(map(float, v)) for v in embed_texts_fn(texts_to_embed)]
    query_vectors: dict[str, list[float]] = {
        q: all_vecs[idx] for idx, q in enumerate(queries)
    }
    item_vectors_by_doc: dict[str, dict[str, list[float]]] = {
        doc_id: {} for doc_id in selected_targets
    }
    offset = len(queries)
    for idx, (doc_id, item_id) in enumerate(item_refs):
        item_vectors_by_doc[doc_id][item_id] = all_vecs[offset + idx]

    vector_dim = len(all_vecs[0]) if all_vecs else 0
    resolved_lease = embed_lease_id or os.environ.get("GQ_LEASE_ID", "").strip() or None

    # Vectors artifact contains only query keys, item IDs, and numeric vectors (zero raw text).
    payload: dict[str, Any] = {
        "embedded_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "model_id": embed_stats["model_id"],
        "embed_stats": embed_stats,
        "embed_lease_id": resolved_lease,
        "genre": genre,
        "section_types": [p.section_type for p in plans],
        "used_fallback_sections": used_fallback,
        "split": {
            "seed": seed,
            "total_docs": len(corpus),
            "train_docs": len(train_ids),
            "heldout_docs": len(heldout_ids),
            "target_docs": len(selected_targets),
            "target_doc_ids": list(selected_targets),
        },
        "vector_dim": vector_dim,
        "query_count": len(query_vectors),
        "item_count": len(item_refs),
        "query_vectors": query_vectors,
        "item_vectors_by_doc": item_vectors_by_doc,
    }
    vec_path = safe_out / DEFAULT_SOURCE_VECTORS_FILENAME
    vec_sha256 = write_json_atomic(vec_path, payload, distill_dir=distill_dir)
    return {
        "source_vectors_path": str(vec_path),
        "source_vectors_sha256": vec_sha256,
        "model_id": embed_stats["model_id"],
        "embed_stats": embed_stats,
        "peak_vram_mb": float(embed_stats.get("peak_vram_mb", 0.0)),
        "embed_lease_id": resolved_lease,
        "vector_dim": vector_dim,
        "query_count": len(query_vectors),
        "item_count": len(item_refs),
        "target_doc_ids": list(selected_targets),
    }


def _load_source_vectors_file(
    path: str | Path,
) -> tuple[dict[str, list[float]], dict[str, dict[str, list[float]]], str, str | None]:
    safe_path = validate_public_input_path(path)
    raw_bytes = safe_path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    q_vecs = data.get("query_vectors")
    i_vecs = data.get("item_vectors_by_doc")
    if not isinstance(q_vecs, dict) or not isinstance(i_vecs, dict):
        raise ValueError(f"Invalid source vectors artifact: {safe_path}")
    return q_vecs, i_vecs, sha256, data.get("embed_lease_id")


def run_generate(
    *,
    model: str,
    public_path: str | Path = DEFAULT_PUBLIC_PATH,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    gateway_url: str | None = None,
    section_types: Sequence[str] = DEFAULT_SECTION_TYPES,
    genre: str = DEFAULT_GENRE,
    train_count: int = DEFAULT_TRAIN_COUNT,
    target_docs: int = DEFAULT_TARGET_DOCS,
    min_support: int = DEFAULT_MIN_SUPPORT,
    max_moves: int = DEFAULT_MAX_MOVES,
    k_sources: int = DEFAULT_K_SOURCES,
    min_source_score: float = 0.0,
    coverage_penalty: float = 0.0,
    exemplar_limit: int = DEFAULT_EXEMPLAR_LIMIT,
    pca_dims: int = DEFAULT_PCA_DIMS,
    seed: int = DEFAULT_SEED,
    max_tokens: int = 512,
    timeout_s: float = 180.0,
    lease_id: str | None = None,
    source_scorer: str = SOURCE_SCORER_LEXICAL,
    source_vectors_path: str | Path | None = None,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    embed_texts_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Step A: plan, generate, check, review-open, and persist Stage-2 drafts."""
    if source_scorer not in VALID_SOURCE_SCORERS:
        raise ValueError(
            f"source_scorer must be one of {VALID_SOURCE_SCORERS}, got {source_scorer!r}"
        )
    if isinstance(coverage_penalty, bool) or not isinstance(coverage_penalty, (int, float)):
        raise TypeError(
            f"coverage_penalty must be a real number, got {type(coverage_penalty).__name__}"
        )
    coverage_penalty = float(coverage_penalty)
    if not math.isfinite(coverage_penalty) or coverage_penalty < 0.0:
        raise ValueError(f"coverage_penalty must be finite and >= 0.0, got {coverage_penalty!r}")
    # Lazy-import pysbd-backed drafting/review modules so Step B (`verify`) can run
    # in GPU Python environments (/opt/venv/bin/python3) where pysbd is not installed.
    from service.draft_generator import generate_draft  # noqa: PLC0415
    from service.draft_review import (  # noqa: PLC0415
        SEVERITY_HIGH,
        SEVERITY_LOW,
        SEVERITY_MEDIUM,
        SEVERITY_ORDER,
        open_draft_review,
        to_editor_payload,
    )
    from service.segment import segment_sentences  # noqa: PLC0415

    safe_out = validate_safe_output_path(out_dir, distill_dir=distill_dir)
    corpus = load_public_ood_corpus(public_path, distill_dir)
    train_ids, heldout_ids = split_document_ids(
        corpus.keys(),
        train_count=train_count,
        seed=seed,
    )
    zero_doc_leakage = len(set(train_ids) & set(heldout_ids)) == 0
    if not zero_doc_leakage:
        raise RuntimeError("Train/held-out split leakage detected")

    (
        transitions,
        expected,
        exemplar_index,
        move_centroids,
        global_centroid,
        exemplar_doc_map,
    ) = build_train_models(corpus, train_ids, genre=genre, pca_dims=pca_dims)

    plans, used_fallback = _plan_sections_with_fallback(
        genre,
        section_types,
        transitions,
        expected,
        min_support=min_support,
        max_moves=max_moves,
    )
    headings = tuple(p.section_type.replace("_", " ").title() for p in plans)
    selected_targets = select_target_documents(corpus, heldout_ids, count=target_docs)

    pre_query_vectors: dict[str, list[float]] | None = None
    pre_item_vectors_by_doc: dict[str, dict[str, list[float]]] | None = None
    source_vectors_sha256: str | None = None
    embed_sources_lease_id: str | None = None

    if source_scorer == SOURCE_SCORER_EMBEDDING:
        candidate_vec_path: Path | None = None
        if source_vectors_path is not None:
            candidate_vec_path = Path(source_vectors_path)
        elif embed_texts_fn is None and (safe_out / DEFAULT_SOURCE_VECTORS_FILENAME).is_file():
            candidate_vec_path = safe_out / DEFAULT_SOURCE_VECTORS_FILENAME

        if candidate_vec_path is not None:
            (
                pre_query_vectors,
                pre_item_vectors_by_doc,
                source_vectors_sha256,
                embed_sources_lease_id,
            ) = _load_source_vectors_file(candidate_vec_path)
        else:
            active_embed = embed_texts_fn
            if active_embed is None:
                active_embed, _ = _load_local_bge_m3_text_embedder(bge_model_id)
            queries = _collect_plan_queries(plans)
            texts_to_embed = [_move_query_text(q) for q in queries]
            item_refs: list[tuple[str, str]] = []
            for d_id in selected_targets:
                for it in build_source_items_for_doc(corpus[d_id]):
                    texts_to_embed.append(it.content)
                    item_refs.append((d_id, it.id))
            all_vecs = [list(map(float, v)) for v in active_embed(texts_to_embed)]
            pre_query_vectors = {q: all_vecs[idx] for idx, q in enumerate(queries)}
            pre_item_vectors_by_doc = {d_id: {} for d_id in selected_targets}
            offset = len(queries)
            for idx, (d_id, it_id) in enumerate(item_refs):
                pre_item_vectors_by_doc[d_id][it_id] = all_vecs[offset + idx]

    client = build_local_llm_client(
        model,
        gateway_url=gateway_url,
        timeout_s=timeout_s,
        transport=transport,
    )
    sampling = SamplingParams(
        seed=seed,
        temperature=0.2,
        top_p=0.95,
        max_tokens=max_tokens,
    )

    draft_records: list[dict[str, Any]] = []
    total_self_leaks = 0
    all_status_draft = True
    all_machine_prov = True
    t_gen_start = time.perf_counter()

    agg_planned_moves = 0
    agg_generated_moves = 0
    agg_generated_sentences = 0
    agg_linked = 0
    agg_unlinked = 0
    agg_unknown_source = 0
    agg_qty_matched = 0
    agg_qty_unmatched = 0
    agg_issues_sev = {SEVERITY_HIGH: 0, SEVERITY_MEDIUM: 0, SEVERITY_LOW: 0}
    agg_total_source_items = 0
    agg_unique_selected = 0
    agg_unused_sources = 0
    agg_per_section_unused = 0

    for doc_id in selected_targets:
        doc = corpus[doc_id]
        source_items = build_source_items_for_doc(doc)

        def _query_vec_for_move(move_name: str) -> tuple[float, ...]:
            for plan in plans:
                vec = move_centroids.get((plan.section_type, move_name))
                if vec is not None:
                    return vec
            return global_centroid

        if source_scorer == SOURCE_SCORER_EMBEDDING:
            assert pre_query_vectors is not None
            assert pre_item_vectors_by_doc is not None
            doc_score_fn = make_embedding_scorer(
                pre_query_vectors,
                pre_item_vectors_by_doc[doc_id],
            )
        else:
            doc_score_fn = lexical_score

        t_doc = time.perf_counter()
        draft = generate_draft(
            plans,
            headings=headings,
            items=source_items,
            client=client,
            sampling=sampling,
            score=doc_score_fn,
            k_sources=k_sources,
            min_source_score=min_source_score,
            coverage_penalty=coverage_penalty,
            exemplar_index=exemplar_index,
            query_vector_for_move=_query_vec_for_move,
            query_level="sentence",
            current_document_id=doc_id,
            exemplar_limit=exemplar_limit,
            max_exemplars_per_document=1,
        )
        doc_gen_s = round(time.perf_counter() - t_doc, 4)

        # Strict I5 verification (AD-06 / AD-07): status must remain "draft",
        # every block must carry provenance == "machine", mark_reviewed NEVER called.
        status_is_draft = draft.assembled.status == DRAFT
        blocks_machine = all(b.provenance == "machine" for b in draft.assembled.blocks)
        all_status_draft = all_status_draft and status_is_draft
        all_machine_prov = all_machine_prov and blocks_machine
        if not status_is_draft or not blocks_machine:
            raise RuntimeError(f"I5 invariant violation on {doc_id}")

        # Strict EX-02 self-document exclusion check.
        doc_self_leaks = 0
        heldout_set = set(heldout_ids)
        for sec in draft.sections:
            for mv in sec.moves:
                for ex_id in mv.exemplar_ids:
                    ex_doc = exemplar_doc_map.get(ex_id)
                    if ex_doc == doc_id or ex_doc in heldout_set:
                        doc_self_leaks += 1
        total_self_leaks += doc_self_leaks

        # AD-08 review session + editor payload verification.
        session = open_draft_review(draft)
        payload = to_editor_payload(session)
        overlays_enabled = bool(payload["overlays"]["enabled"])
        issues_sorted = _is_severity_sorted(payload["open_issues"])
        if not overlays_enabled or not issues_sorted:
            raise RuntimeError(f"AD-08 review payload check failed on {doc_id}")

        # Collect AD-01..AD-08 counts.
        planned_moves = sum(len(p.moves) for p in plans)
        generated_moves = sum(len(sec.moves) for sec in draft.sections)
        insufficient_sections = [p.section_type for p in plans if p.insufficient_support]

        linked_cnt = 0
        unlinked_cnt = 0
        unknown_src_cnt = 0
        gen_sents: list[dict[str, Any]] = []
        for b_idx, block in enumerate(draft.assembled.blocks):
            for s_idx, sent_text in enumerate(segment_sentences(block.text)):
                gen_sents.append(
                    {
                        "node_id": f"{doc_id}__draft__b{b_idx:02d}__s{s_idx:02d}",
                        "section_id": block.section,
                        "move": block.move,
                        "text": sent_text,
                    }
                )
        for rep in draft.grounding_reports:
            for sg in rep.sentences:
                if not sg.flagged and sg.linked_ids:
                    linked_cnt += 1
                elif sg.reason == "unknown-source":
                    unknown_src_cnt += 1
                elif sg.flagged:
                    unlinked_cnt += 1

        qty_matched = 0
        qty_unmatched = 0
        if draft.assembled.quantity_checks is not None:
            for qc in draft.assembled.quantity_checks:
                for qm in qc.matches:
                    if qm.item_ids:
                        qty_matched += 1
                    else:
                        qty_unmatched += 1

        sev_counts = {SEVERITY_HIGH: 0, SEVERITY_MEDIUM: 0, SEVERITY_LOW: 0}
        kind_counts: dict[str, int] = {}
        for issue in session.open_issues:
            sev_counts[issue.severity] = sev_counts.get(issue.severity, 0) + 1
            kind_counts[issue.kind] = kind_counts.get(issue.kind, 0) + 1

        unique_selected_ids = {
            sid for sec in draft.sections for mv in sec.moves for sid in mv.source_ids
        }
        unique_selected_cnt = len(unique_selected_ids)
        unused_source_cnt = len(source_items) - unique_selected_cnt
        per_sec_unused_cnt = sum(len(sec.selection_report.unused_ids) for sec in draft.sections)

        agg_planned_moves += planned_moves
        agg_generated_moves += generated_moves
        agg_generated_sentences += len(gen_sents)
        agg_linked += linked_cnt
        agg_unlinked += unlinked_cnt
        agg_unknown_source += unknown_src_cnt
        agg_qty_matched += qty_matched
        agg_qty_unmatched += qty_unmatched
        agg_total_source_items += len(source_items)
        agg_unique_selected += unique_selected_cnt
        agg_unused_sources += unused_source_cnt
        agg_per_section_unused += per_sec_unused_cnt
        for sev in SEVERITY_ORDER:
            agg_issues_sev[sev] += sev_counts[sev]

        draft_records.append(
            {
                "document_id": doc_id,
                "genre": genre,
                "model": model,
                "status": draft.assembled.status,
                "all_blocks_machine_provenance": blocks_machine,
                "exemplar_self_doc_leaks": doc_self_leaks,
                "used_fallback_sections": used_fallback,
                "insufficient_support_sections": insufficient_sections,
                "planned_moves": planned_moves,
                "generated_moves": generated_moves,
                "generated_sentence_count": len(gen_sents),
                "source_item_count": len(source_items),
                "ad02_source_selection": {
                    "total_source_items": len(source_items),
                    "unique_selected_count": unique_selected_cnt,
                    "unused_source_count": unused_source_cnt,
                    "per_section_unused_count": per_sec_unused_cnt,
                },
                "ad04_grounding": {
                    "linked_count": linked_cnt,
                    "unlinked_count": unlinked_cnt,
                    "unknown_source_count": unknown_src_cnt,
                    "flagged_count": draft.total_flagged_sentences,
                },
                "ad05_quantities": {
                    "matched_count": qty_matched,
                    "unmatched_count": qty_unmatched,
                },
                "ad08_open_issues": {
                    "total_open": len(session.open_issues),
                    "by_severity": sev_counts,
                    "by_kind": kind_counts,
                },
                "editor_payload_checks": {
                    "overlays_enabled": overlays_enabled,
                    "issues_severity_sorted": issues_sorted,
                    "active_signals": list(payload["overlays"]["active_signals"]),
                    "show_provenance": bool(payload["overlays"]["show_provenance"]),
                },
                "generation_latency_s": doc_gen_s,
                "source_items": [source_item_to_dict(it) for it in source_items],
                "draft_sentences": gen_sents,
                "run_record_ids": [rr.run_id for rr in draft.run_records],
                "run_records_json": [run_record_to_json(rr) for rr in draft.run_records],
            }
        )

    total_gen_s = round(time.perf_counter() - t_gen_start, 4)
    drafts_path = safe_out / "drafts.jsonl"
    drafts_sha256 = write_jsonl_atomic(drafts_path, draft_records, distill_dir=distill_dir)

    resolved_lease = lease_id or os.environ.get("GQ_LEASE_ID", "").strip() or None
    manifest = {
        "generated_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "model": model,
        "source_scorer": source_scorer,
        "coverage_penalty": coverage_penalty,
        "source_vectors_sha256": source_vectors_sha256,
        "embed_sources_lease_id": embed_sources_lease_id,
        "genre": genre,
        "section_types": [p.section_type for p in plans],
        "used_fallback_sections": used_fallback,
        "min_support": min_support,
        "pca_dims": exemplar_index.projection.output_dim if exemplar_index.projection else None,
        "split": {
            "seed": seed,
            "total_docs": len(corpus),
            "train_docs": len(train_ids),
            "heldout_docs": len(heldout_ids),
            "target_docs": len(selected_targets),
            "target_doc_ids": list(selected_targets),
        },
        "draft_count": len(draft_records),
        "all_drafts_status_draft": all_status_draft,
        "all_blocks_machine_provenance": all_machine_prov,
        "zero_doc_leakage": zero_doc_leakage,
        "exemplar_self_doc_leaks": total_self_leaks,
        "aggregate": {
            "planned_moves": agg_planned_moves,
            "generated_moves": agg_generated_moves,
            "generated_sentences": agg_generated_sentences,
            "ad02_source_selection": {
                "total_source_items": agg_total_source_items,
                "unique_selected_count": agg_unique_selected,
                "unused_source_count": agg_unused_sources,
                "per_section_unused_count": agg_per_section_unused,
            },
            "ad04_grounding": {
                "linked_count": agg_linked,
                "unlinked_count": agg_unlinked,
                "unknown_source_count": agg_unknown_source,
            },
            "ad05_quantities": {
                "matched_count": agg_qty_matched,
                "unmatched_count": agg_qty_unmatched,
            },
            "ad08_open_issues": {
                "total_open": sum(agg_issues_sev.values()),
                "by_severity": agg_issues_sev,
            },
        },
        "generation_latency_s": total_gen_s,
        "generate_lease_id": resolved_lease,
        "drafts_jsonl_sha256": drafts_sha256,
    }
    manifest_sha256 = write_json_atomic(
        safe_out / "generate_manifest.json",
        manifest,
        distill_dir=distill_dir,
    )
    manifest["generate_manifest_sha256"] = manifest_sha256
    return manifest


def _resolve_local_hf_model_path(model_id: str) -> str:
    direct = Path(model_id)
    if direct.is_dir():
        return str(direct)
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        for snap in sorted(repo_dir.iterdir()):
            if snap.is_dir() and (snap / "config.json").is_file():
                return str(snap)
    return model_id


def _load_local_bge_m3_text_embedder(
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    *,
    batch_size: int = 32,
    max_length: int = 512,
) -> tuple[Callable[[Sequence[str]], list[list[float]]], dict[str, Any]]:
    """Lazy-load offline BGE-M3 CLS+L2 embedder (bf16 on CUDA, I9)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(torch_device)

    t0 = time.perf_counter()
    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModel.from_pretrained(resolved, local_files_only=True)
    model = model.to(torch_device)
    model.eval()
    load_s = round(time.perf_counter() - t0, 4)

    use_bf16 = device == "cuda"
    stats: dict[str, Any] = {
        "model_id": model_id,
        "device": device,
        "precision": "bf16" if use_bf16 else "fp32",
        "load_s": load_s,
        "embed_s": 0.0,
        "peak_vram_mb": 0.0,
    }

    def _embed(texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        t_call = time.perf_counter()
        out: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = list(texts[start : start + batch_size])
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(torch_device) for k, v in encoded.items()}
                cast_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_bf16
                    else contextlib.nullcontext()
                )
                with cast_ctx:
                    hidden = model(**encoded).last_hidden_state[:, 0].float()
                normed = F.normalize(hidden, p=2, dim=-1).cpu().tolist()
                out.extend(normed)
        stats["embed_s"] = round(stats["embed_s"] + (time.perf_counter() - t_call), 4)
        if device == "cuda":
            peak = torch.cuda.max_memory_allocated(torch_device) / (1024 * 1024)
            stats["peak_vram_mb"] = round(max(stats["peak_vram_mb"], peak), 2)
        return out

    return _embed, stats


def _load_local_deberta_nli_fn(
    model_id: str = DEFAULT_NLI_MODEL_ID,
    *,
    batch_size: int = 32,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Lazy-load offline DeBERTa-v3-large NLI scorer (fp16 on CUDA, I9)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForSequenceClassification,
        AutoTokenizer,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    t0 = time.perf_counter()
    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved, local_files_only=True
    )
    if device == "cuda":
        model = model.to(device=torch_device, dtype=torch.float16)
    else:
        model = model.to(device=torch_device)
    model.eval()
    load_s = round(time.perf_counter() - t0, 4)

    id2label = getattr(model.config, "id2label", None) or {}
    entail_idx, neutral_idx, contra_idx = 0, 1, 2
    for idx_raw, lbl in id2label.items():
        idx = int(idx_raw)
        low = str(lbl).lower()
        if "entail" in low:
            entail_idx = idx
        elif "neutral" in low:
            neutral_idx = idx
        elif "contra" in low:
            contra_idx = idx

    stats: dict[str, Any] = {
        "model_id": model_id,
        "device": device,
        "precision": "fp16" if device == "cuda" else "fp32",
        "load_s": load_s,
        "nli_s": 0.0,
        "pairs": 0,
        "peak_vram_mb": 0.0,
    }

    def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        t_call = time.perf_counter()
        results: list[EntailmentResult] = []
        with torch.inference_mode():
            for start in range(0, len(pair_list), batch_size):
                chunk = pair_list[start : start + batch_size]
                premises = [p for p, _ in chunk]
                hypotheses = [h for _, h in chunk]
                enc = tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(torch_device) for k, v in enc.items()}
                logits = model(**enc).logits.float()
                probs_batch = torch.softmax(logits, dim=-1).cpu().tolist()
                for probs in probs_batch:
                    p_ent = max(0.0, min(1.0, float(probs[entail_idx])))
                    p_neu = max(0.0, min(1.0, float(probs[neutral_idx])))
                    p_con = max(0.0, min(1.0, float(probs[contra_idx])))
                    total = p_ent + p_neu + p_con
                    if total > 0.0:
                        p_ent, p_neu, p_con = p_ent / total, p_neu / total, p_con / total
                    else:
                        p_ent, p_neu, p_con = 0.0, 1.0, 0.0
                    if p_con >= p_ent and p_con >= p_neu:
                        label = LABEL_CONTRADICTS
                    elif p_ent >= p_neu:
                        label = LABEL_ENTAILS
                    else:
                        label = LABEL_NEUTRAL
                    results.append(
                        EntailmentResult(
                            label=label,
                            entailment_prob=p_ent,
                            neutral_prob=p_neu,
                            contradiction_prob=p_con,
                            rationale="",
                        )
                    )
        stats["pairs"] += len(pair_list)
        stats["nli_s"] = round(stats["nli_s"] + (time.perf_counter() - t_call), 4)
        if device == "cuda":
            peak = torch.cuda.max_memory_allocated(torch_device) / (1024 * 1024)
            stats["peak_vram_mb"] = round(max(stats["peak_vram_mb"], peak), 2)
        return results

    def _score(premise: str, hypothesis: str) -> EntailmentResult:
        return _score_batch([(premise, hypothesis)])[0]

    _score.score_batch = _score_batch  # type: ignore[attr-defined]
    return _score, stats


def run_verify(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    distill_dir: str | Path = DEFAULT_DISTILL_DIR,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    nli_model_id: str = DEFAULT_NLI_MODEL_ID,
    top_k: int = 3,
    batch_size: int = 32,
    verify_lease_id: str | None = None,
    embed_texts_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    entailment_fn: Callable[[str, str], EntailmentResult | float] | None = None,
) -> dict[str, Any]:
    """Step B: evaluate drafts.jsonl via D-192 P3 source_coverage and emit counts-only summary."""
    safe_out = validate_safe_output_path(out_dir, distill_dir=distill_dir)
    drafts_path = safe_out / "drafts.jsonl"
    if not drafts_path.is_file():
        raise FileNotFoundError(f"Missing drafts artifact: {drafts_path}")

    drafts_bytes = drafts_path.read_bytes()
    drafts_sha256 = hashlib.sha256(drafts_bytes).hexdigest()
    draft_records = [
        json.loads(line)
        for line in drafts_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not draft_records:
        raise ValueError(f"No draft records found in {drafts_path}")

    manifest_path = safe_out / "generate_manifest.json"
    manifest: dict[str, Any] = {}
    manifest_sha256: str | None = None
    if manifest_path.is_file():
        m_bytes = manifest_path.read_bytes()
        manifest_sha256 = hashlib.sha256(m_bytes).hexdigest()
        manifest = json.loads(m_bytes.decode("utf-8"))

    embed_stats: dict[str, Any] = {
        "model_id": bge_model_id if embed_texts_fn is None else "injected",
        "device": "injected" if embed_texts_fn is not None else "unknown",
        "precision": "injected" if embed_texts_fn is not None else "unknown",
        "load_s": 0.0,
        "embed_s": 0.0,
        "peak_vram_mb": 0.0,
    }
    nli_stats: dict[str, Any] = {
        "model_id": nli_model_id if entailment_fn is None else "injected",
        "device": "injected" if entailment_fn is not None else "unknown",
        "precision": "injected" if entailment_fn is not None else "unknown",
        "load_s": 0.0,
        "nli_s": 0.0,
        "pairs": 0,
        "peak_vram_mb": 0.0,
    }

    if embed_texts_fn is None:
        embed_texts_fn, embed_stats = _load_local_bge_m3_text_embedder(
            bge_model_id, batch_size=batch_size
        )
    if entailment_fn is None:
        entailment_fn, nli_stats = _load_local_deberta_nli_fn(
            nli_model_id, batch_size=batch_size
        )

    per_draft_summaries: list[dict[str, Any]] = []
    sc_total_facts = 0
    sc_total_draft_units = 0
    sc_addressed = 0
    sc_partial = 0
    sc_unaddressed = 0
    total_retrieval_nli_s = 0.0

    all_status_draft = True
    all_machine_prov = True
    total_self_leaks = 0

    for rec in draft_records:
        doc_id = str(rec["document_id"])
        status_ok = rec.get("status") == DRAFT
        prov_ok = bool(rec.get("all_blocks_machine_provenance", False))
        self_leaks = int(rec.get("exemplar_self_doc_leaks", 0))
        all_status_draft = all_status_draft and status_ok
        all_machine_prov = all_machine_prov and prov_ok
        total_self_leaks += self_leaks

        source_items = tuple(
            validate_source_item(raw_it) for raw_it in rec["source_items"]
        )
        draft_sents = list(rec["draft_sentences"])

        t_check = time.perf_counter()
        all_texts = [it.content for it in source_items] + [
            str(s["text"]) for s in draft_sents
        ]
        all_vecs = list(embed_texts_fn(all_texts))
        src_vecs = all_vecs[: len(source_items)]
        draft_vecs = all_vecs[len(source_items) :]

        facts = tuple(
            from_source_item(it, vec, level="sentence")
            for it, vec in zip(source_items, src_vecs, strict=True)
        )
        draft_units = tuple(
            DraftUnit(
                node_id=str(s["node_id"]),
                section_id=str(s["section_id"]),
                text=str(s["text"]),
                vector=vec,
                level="sentence",
            )
            for s, vec in zip(draft_sents, draft_vecs, strict=True)
        )
        coverage_report = check_source_coverage(
            facts,
            draft_units,
            top_k=top_k,
            entailment_fn=entailment_fn,
        )
        check_s = round(time.perf_counter() - t_check, 4)
        total_retrieval_nli_s = round(total_retrieval_nli_s + check_s, 4)

        sc_dict = coverage_report.to_summary_dict()
        sc_total_facts += int(sc_dict["total_facts"])
        sc_total_draft_units += int(sc_dict["total_draft_units"])
        sc_addressed += int(sc_dict["addressed_count"])
        sc_partial += int(sc_dict["partial_count"])
        sc_unaddressed += int(sc_dict["unaddressed_count"])

        # Counts-only per-draft summary (strictly zero raw text).
        per_draft_summaries.append(
            {
                "document_id": doc_id,
                "status": rec["status"],
                "all_blocks_machine_provenance": prov_ok,
                "exemplar_self_doc_leaks": self_leaks,
                "planned_moves": int(rec["planned_moves"]),
                "generated_moves": int(rec["generated_moves"]),
                "generated_sentence_count": int(rec["generated_sentence_count"]),
                "source_item_count": int(rec["source_item_count"]),
                "ad02_source_selection": dict(rec.get("ad02_source_selection", {})),
                "ad04_grounding": dict(rec["ad04_grounding"]),
                "ad05_quantities": dict(rec["ad05_quantities"]),
                "ad08_open_issues": dict(rec["ad08_open_issues"]),
                "editor_payload_checks": dict(rec["editor_payload_checks"]),
                "generation_latency_s": float(rec["generation_latency_s"]),
                "source_coverage": sc_dict,
                "verify_latency_s": check_s,
            }
        )

    peak_vram_mb = round(
        max(float(embed_stats.get("peak_vram_mb", 0.0)), float(nli_stats.get("peak_vram_mb", 0.0))),
        2,
    )
    resolved_verify_lease = verify_lease_id or os.environ.get("GQ_LEASE_ID", "").strip() or None

    summary: dict[str, Any] = {
        "verified_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g02_gate_passed": False,
        "g05_gate_passed": False,
        "stage2_wired_in_ui": False,
        "all_drafts_status_draft": all_status_draft,
        "all_blocks_machine_provenance": all_machine_prov,
        "zero_doc_leakage": bool(manifest.get("zero_doc_leakage", True)),
        "exemplar_self_doc_leaks": total_self_leaks,
        "model": manifest.get("model") or draft_records[0].get("model"),
        "source_scorer": manifest.get("source_scorer", SOURCE_SCORER_LEXICAL),
        "coverage_penalty": float(manifest.get("coverage_penalty", 0.0)),
        "split": manifest.get("split", {}),
        "aggregate": manifest.get("aggregate", {}),
        "source_coverage_aggregate": {
            "total_facts": sc_total_facts,
            "total_draft_units": sc_total_draft_units,
            "addressed_count": sc_addressed,
            "partial_count": sc_partial,
            "unaddressed_count": sc_unaddressed,
            "top_k": top_k,
        },
        "per_draft": per_draft_summaries,
        "models_verify": {
            "embedder": embed_stats,
            "nli": nli_stats,
        },
        "latency_s": {
            "generation_total_s": float(manifest.get("generation_latency_s", 0.0)),
            "verify_total_s": total_retrieval_nli_s,
            "embed_s": float(embed_stats.get("embed_s", 0.0)),
            "nli_s": float(nli_stats.get("nli_s", 0.0)),
        },
        "peak_vram_mb": peak_vram_mb,
        "gq_leases": {
            "embed_sources": manifest.get("embed_sources_lease_id"),
            "generate": manifest.get("generate_lease_id"),
            "verify": resolved_verify_lease,
        },
        "artifacts": {
            "source_vectors_sha256": manifest.get("source_vectors_sha256"),
            "drafts_jsonl_sha256": drafts_sha256,
            "generate_manifest_sha256": manifest_sha256,
        },
    }
    summary_path = safe_out / "draft_pilot_summary.json"
    summary_sha256 = write_json_atomic(summary_path, summary, distill_dir=distill_dir)
    summary["artifacts"]["draft_pilot_summary_sha256"] = summary_sha256
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live offline/local Stage-2 grounded drafting pilot (R313/A778)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_emb = sub.add_parser(
        "embed-sources",
        help="Step A0: pre-embed AD-02 move queries and SourceItems via offline BGE-M3.",
    )
    p_emb.add_argument("--public", default=str(DEFAULT_PUBLIC_PATH))
    p_emb.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    p_emb.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p_emb.add_argument("--train-count", type=int, default=DEFAULT_TRAIN_COUNT)
    p_emb.add_argument("--target-docs", type=int, default=DEFAULT_TARGET_DOCS)
    p_emb.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    p_emb.add_argument("--max-moves", type=int, default=DEFAULT_MAX_MOVES)
    p_emb.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    p_emb.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_emb.add_argument("--bge-model", default=DEFAULT_BGE_M3_MODEL_ID)
    p_emb.add_argument("--batch-size", type=int, default=32)
    p_emb.add_argument("--lease-id", default=None)

    p_gen = sub.add_parser("generate", help="Step A: plan and generate Stage-2 drafts.")
    p_gen.add_argument("--model", required=True, help="Local llama-swap model id ($GQ_MODEL).")
    p_gen.add_argument("--public", default=str(DEFAULT_PUBLIC_PATH))
    p_gen.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    p_gen.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p_gen.add_argument("--gateway-url", default=None)
    p_gen.add_argument(
        "--source-scorer",
        choices=VALID_SOURCE_SCORERS,
        default=SOURCE_SCORER_LEXICAL,
        help="AD-02 source scorer: 'lexical' (default) or 'embedding'.",
    )
    p_gen.add_argument(
        "--coverage-penalty",
        type=float,
        default=0.0,
        help="AD-02 cross-move coverage penalty (>= 0.0; default 0.0).",
    )
    p_gen.add_argument(
        "--source-vectors",
        default=None,
        help="Optional path to pre-embedded source_vectors.json (auto-detected in --out if present).",
    )
    p_gen.add_argument("--bge-model", default=DEFAULT_BGE_M3_MODEL_ID)
    p_gen.add_argument("--train-count", type=int, default=DEFAULT_TRAIN_COUNT)
    p_gen.add_argument("--target-docs", type=int, default=DEFAULT_TARGET_DOCS)
    p_gen.add_argument("--min-support", type=int, default=DEFAULT_MIN_SUPPORT)
    p_gen.add_argument("--max-moves", type=int, default=DEFAULT_MAX_MOVES)
    p_gen.add_argument("--pca-dims", type=int, default=DEFAULT_PCA_DIMS)
    p_gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_gen.add_argument("--max-tokens", type=int, default=512)
    p_gen.add_argument("--timeout-s", type=float, default=180.0)
    p_gen.add_argument("--lease-id", default=None)

    p_ver = sub.add_parser("verify", help="Step B: D-192 P3 semantic source coverage verification.")
    p_ver.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    p_ver.add_argument("--distill-dir", default=str(DEFAULT_DISTILL_DIR))
    p_ver.add_argument("--bge-model", default=DEFAULT_BGE_M3_MODEL_ID)
    p_ver.add_argument("--nli-model", default=DEFAULT_NLI_MODEL_ID)
    p_ver.add_argument("--top-k", type=int, default=3)
    p_ver.add_argument("--batch-size", type=int, default=32)
    p_ver.add_argument("--lease-id", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "embed-sources":
        emb_summary = run_embed_sources(
            public_path=args.public,
            distill_dir=args.distill_dir,
            out_dir=args.out,
            train_count=args.train_count,
            target_docs=args.target_docs,
            min_support=args.min_support,
            max_moves=args.max_moves,
            pca_dims=args.pca_dims,
            seed=args.seed,
            bge_model_id=args.bge_model,
            batch_size=args.batch_size,
            embed_lease_id=args.lease_id,
        )
        print(json.dumps(emb_summary, indent=2, sort_keys=True))
        return 0
    if args.command == "generate":
        manifest = run_generate(
            model=args.model,
            public_path=args.public,
            distill_dir=args.distill_dir,
            out_dir=args.out,
            gateway_url=args.gateway_url,
            source_scorer=args.source_scorer,
            coverage_penalty=args.coverage_penalty,
            source_vectors_path=args.source_vectors,
            bge_model_id=args.bge_model,
            train_count=args.train_count,
            target_docs=args.target_docs,
            min_support=args.min_support,
            max_moves=args.max_moves,
            pca_dims=args.pca_dims,
            seed=args.seed,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            lease_id=args.lease_id,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    if args.command == "verify":
        summary = run_verify(
            out_dir=args.out,
            distill_dir=args.distill_dir,
            bge_model_id=args.bge_model,
            nli_model_id=args.nli_model,
            top_k=args.top_k,
            batch_size=args.batch_size,
            verify_lease_id=args.lease_id,
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
