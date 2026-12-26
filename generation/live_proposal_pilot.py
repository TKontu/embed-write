"""GE-03 / VF-01..VF-10 live offline/local-only proposal & verification pilot.

Connects the existing ``generation/`` pipeline (``generation/context.py``,
``generation/exemplars.py``, ``generation/candidates.py``, ``generation/propose.py``,
``generation/run_record.py``) and ``service/verify_panel.py`` (``build_panel``,
``VerificationPanel``) to the local ``llama-swap`` gateway over public open-license
OOD passages (or synthetic passages in ``--dry-run`` / ``--synthetic`` mode).

Unwired by design in ``service/live_analysis_server.py`` and the editor UI until
``G-02``/``G-08`` pass and ``UX-01``/``VF-08`` consume ``propose`` (invariants I5, I6).
Nothing is applied to a document or logged as an edit.

Invariants upheld:
- I5 / I6: unwired by design; ``G-02``/``G-08`` remain default-OFF; gated verification
  axes remain ``status="not_available"``; zero document edits or edit-log writes.
- I8 / VF-10: zero aggregate quality, coherence, or ranking scores anywhere.
- I9: stdlib-only at module top level (zero top-level ``numpy``, ``torch``,
  ``transformers``, ``onnxruntime``); local-only gateway URL guard (loopback-only by
  default, optional explicit RFC1918 LAN opt-in, public/remote hosts always refused,
  proxies disabled, redirects refused, 4 MiB response cap); zero private corpus,
  private annotations, ``test_half``, edit log, or repo ``.env`` access; ``$0.00`` USD.
- GE-02: verifies ``0`` same-document exemplars enter any prompt.
- Attribution: all outputs are explicitly labelled LLM-built / synthetic provisional,
  ``expert_count = 0``, ``$0.00`` USD, public OOD only, not a ``G-02``/``G-08`` verdict.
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
import re
import statistics
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from generation.context import Passage, Section, build_context
from generation.exemplars import Exemplar
from generation.propose import propose
from generation.run_record import (
    GenerationRunRecord,
    SamplingParams,
    compute_run_id,
    from_json,
    replay,
    to_json,
)
from service.vectors import Level, LevelVector
from service.verify_panel import AXIS_ORDER

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_LABELS_JSONL = Path("/work/embed-write/output/distill-r313/labels.jsonl")
DEFAULT_DOCUMENTS_JSONL = Path("/work/embed-write/output/distill-r313/documents.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/ge03-live-proposal-r313")
DEFAULT_LOOPBACK_URL = "http://127.0.0.1:9292/v1"
DEFAULT_LAN_GATEWAY_URL = "http://192.168.0.94:9292/v1"
GPUQUEUE_ENV_FILE = Path("/work/gpuqueue/.env")

MAX_RESPONSE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_S = 120.0

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_THINK_RE = re.compile(r"<(?:thought|think)>.*?</(?:thought|think)>", re.DOTALL | re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_LEADING_NUM_RE = re.compile(
    r"^\s*(?:(?:section|chapter|part)\s+)?(?:[0-9]+(?:\.[0-9]+)*|[ivxlcdm]+)(?:[\s.:)\-]+|$)",
    re.IGNORECASE,
)

_SECTION_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abstract", ("abstract", "summary")),
    ("introduction", ("introduction", "intro", "overview", "motivation")),
    ("background", ("related work", "background", "literature", "prior work", "preliminar")),
    (
        "methods",
        (
            "method",
            "approach",
            "model",
            "algorithm",
            "formulation",
            "setup",
            "design",
            "framework",
            "architecture",
            "theory",
            "analysis",
            "proof",
            "identifiability",
        ),
    ),
    (
        "results",
        ("result", "experiment", "evaluation", "empirical", "finding", "benchmark", "ablation"),
    ),
    ("discussion", ("discussion", "implication", "limitation", "future work")),
    ("conclusion", ("conclusion", "concluding", "closing")),
    ("appendix", ("appendix", "supplement")),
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
FORBIDDEN_USE_VALUES: frozenset[str] = frozenset({"test_half", "private", "locked", "corpus"})
FORBIDDEN_SOURCE_VALUES: frozenset[str] = frozenset({"private", "corpus", "expert", "human"})
ALLOWED_LABEL_SOURCES: frozenset[str] = frozenset({"llm_consensus", "slow_layer"})
FORBIDDEN_I8_KEY_RE = re.compile(
    r"(?:aggregate|overall|combined|composite|total)_?score"
    r"|score_?(?:sum|total|mean|avg)|weighted_(?:sum|score)",
    re.IGNORECASE,
)

DEFAULT_SYSTEM_PROMPT = (
    "You are an offline scientific writing assistant. Rewrite only the selected passage "
    "so that it preserves its rhetorical move, factual meaning, and literal numbers, units, "
    "and citations. Output only the rewritten passage text with no commentary, headings, "
    "or markdown fences."
)


@dataclass(frozen=True)
class PilotCase:
    """One bounded public-OOD or synthetic proposal request case."""

    case_id: str
    document_id: str
    section_type: str
    move: str
    passage_id: str
    section: Section
    source: str
    area: str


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
    """Refuse private paths or inputs outside an output/ directory (invariant I9)."""
    resolved = Path(path).resolve()
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"Refused public input path {path}: contains forbidden private token {bad_tok!r}"
        )
    parent_parts_lower = [p.lower() for p in resolved.parent.parts]
    if "output" not in parent_parts_lower:
        raise ValueError(
            f"Refused public input path {path}: input must reside under an output/ directory"
        )
    if not resolved.is_file():
        raise ValueError(f"Public input file does not exist: {resolved}")
    return resolved


def validate_safe_out_dir(out_dir: Path | str) -> Path:
    """Refuse tracked repository output paths outside output/ or private paths."""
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
                    f"Refused output path inside tracked repository outside output/: {resolved}"
                )
    return resolved


def validate_proposal_gateway_url(base_url: str, *, allow_lan: bool = False) -> str:
    """Validate local-only gateway URL: loopback by default, optional RFC1918 LAN opt-in.

    Public/remote hosts, embedded credentials, query/fragment components, and
    IPv4-mapped IPv6 addresses (``::ffff:127.0.0.1``) are always refused.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Gateway URL must be a non-empty string")
    if any(c.isspace() or ord(c) < 32 for c in base_url):
        raise ValueError("Gateway URL must not contain whitespace or control characters")
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid gateway URL") from exc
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
        raise ValueError(
            "Gateway URL must be HTTP(S) without credentials, query, or fragment"
        )

    normalized_host = "127.0.0.1" if host.lower() == "localhost" else host.lower()
    try:
        addr = ipaddress.ip_address(normalized_host)
    except ValueError:
        raise ValueError(
            "Refused non-loopback/remote gateway URL (invariant I9 local-only)"
        ) from None

    if getattr(addr, "ipv4_mapped", None) is not None:
        raise ValueError("Refused IPv4-mapped IPv6 gateway URL (invariant I9)")

    is_loopback = addr.is_loopback
    is_rfc1918 = isinstance(addr, ipaddress.IPv4Address) and any(
        addr in net for net in _RFC1918_NETWORKS
    )
    if not is_loopback and not (allow_lan is True and is_rfc1918):
        raise ValueError(
            "Refused non-loopback gateway URL without explicit local-LAN opt-in (invariant I9)"
        )

    authority = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    if port is not None:
        authority += f":{port}"
    return urlunsplit((parts.scheme, authority, parts.path.rstrip("/"), "", ""))


def _read_gateway_api_key(api_key: str | None = None) -> str:
    """Read optional LLAMASWAP_API_KEY from arg, env, or /work/gpuqueue/.env (never repo .env)."""
    if api_key is not None:
        if not isinstance(api_key, str):
            raise TypeError("api_key must be a str or None")
        return api_key.strip()
    env_key = os.environ.get("LLAMASWAP_API_KEY", "").strip()
    if env_key:
        return env_key
    if GPUQUEUE_ENV_FILE.is_file():
        for raw_line in GPUQUEUE_ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = raw_line.strip().partition("=")
            if sep and not key.startswith("#") and key.strip() == "LLAMASWAP_API_KEY":
                return value.strip().strip("\"'")
    return ""


class LlamaSwapProposalClient:
    """Local-only OpenAI-compatible client adapter for ``generation.propose.propose``.

    Loopback-only by default (``allow_lan=False``); proxies disabled, redirects
    refused, 4 MiB response cap, deterministic retry-free completion.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        allow_lan: bool = False,
        api_key: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        transport: Callable[[Request], Any] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ):
        normalized = validate_proposal_gateway_url(base_url, allow_lan=allow_lan)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive number")
        self._base_url = normalized
        self._endpoint = f"{normalized}/chat/completions"
        self._model = model.strip()
        self._api_key = _read_gateway_api_key(api_key)
        self._timeout_s = float(timeout_s)
        self._transport = transport
        self._system_prompt = system_prompt
        self.call_latencies_ms: list[float] = []

    @property
    def model(self) -> str:
        """Model identifier sent with every completion request (read-only)."""
        return self._model

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        """Execute one retry-free completion against the local gateway."""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(sampling, SamplingParams):
            raise ValueError("sampling must be SamplingParams")

        messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": prompt},
        ]
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            **sampling.to_dict(),
        }
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        request = Request(
            self._endpoint,
            json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers,
            method="POST",
        )
        t0 = time.perf_counter()
        if self._transport is None:
            opener = build_opener(ProxyHandler({}), _NoRedirect())
            response = opener.open(request, timeout=self._timeout_s)
        else:
            response = self._transport(request)
        with response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.call_latencies_ms.append(round(elapsed_ms, 4))

        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError("LLM response exceeds size limit (4 MiB)")
        try:
            data = json.loads(raw.decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            if not isinstance(text, str):
                raise ValueError("non-text content")
        except (ValueError, UnicodeError, KeyError, IndexError, TypeError, RecursionError):
            raise ValueError(
                "Malformed LLM response: expected choices[0].message.content text"
            ) from None

        cleaned = _THINK_RE.sub("", text).strip()
        if not cleaned:
            raise ValueError("Empty LLM proposal content after stripping thinking tags")
        return cleaned


class HashedVectorEmbedder:
    """Deterministic stdlib-only offline embedder returning ``LevelVector`` instances."""

    def __init__(self, *, dim: int = 128, level: Level = Level.BLOCK):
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
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        features: list[str] = list(tokens)
        # Include word bigrams and character trigrams for sensitivity to local edits.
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
        unit = tuple(v / norm for v in counts)
        return LevelVector(self._level, unit)

    def __call__(self, texts: list[str]) -> list[LevelVector]:
        return [self._embed_one(text) for text in texts]


def normalize_section_type(heading: str | None) -> str:
    """Deterministically normalize a section heading into a canonical section type."""
    if not isinstance(heading, str):
        return "body"
    cleaned = " ".join(heading.strip().lower().split())
    if not cleaned:
        return "body"
    stripped = _LEADING_NUM_RE.sub("", cleaned).strip()
    candidate = stripped or cleaned
    for canonical, keywords in _SECTION_RULES:
        for kw in keywords:
            if kw in candidate:
                return canonical
    return "body"


def load_public_ood_pilot_cases(
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    labels_jsonl: Path | str = DEFAULT_LABELS_JSONL,
    documents_jsonl: Path | str = DEFAULT_DOCUMENTS_JSONL,
    *,
    count: int = 8,
    max_section_chars: int = 8000,
    min_passage_chars: int = 80,
    max_passage_chars: int = 900,
) -> tuple[tuple[PilotCase, ...], tuple[Exemplar, ...]]:
    """Stream public open-license OOD files and select diverse bounded pilot cases."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")

    pub_path = validate_public_input_path(public_jsonl)
    lab_path = validate_public_input_path(labels_jsonl)
    doc_path = validate_public_input_path(documents_jsonl)

    # Stream labels.jsonl (sentence-level LLM-built provisional move labels).
    para_move_votes: dict[str, Counter[str]] = {}
    with lab_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            source = str(row.get("source", "")).strip().lower()
            if source in FORBIDDEN_SOURCE_VALUES or source not in ALLOWED_LABEL_SOURCES:
                raise ValueError(f"Refused non-LLM or forbidden label source: {source!r}")
            node_id = str(row["node_id"])
            label = str(row["label"])
            para_key = node_id.rsplit("__s", 1)[0]
            bucket = para_move_votes.get(para_key)
            if bucket is None:
                bucket = Counter()
                para_move_votes[para_key] = bucket
            bucket[label] += 1

    # Stream documents.jsonl to confirm document_id mapping exists.
    known_docs: set[str] = set()
    with doc_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            known_docs.add(str(row["document_id"]))

    para_move: dict[str, str] = {
        pkey: sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for pkey, votes in para_move_votes.items()
    }

    all_exemplars: list[Exemplar] = []
    bucket_docs: dict[tuple[str, str], set[str]] = {}
    candidate_cases: list[PilotCase] = []

    with pub_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            use = str(row.get("use", "")).strip().lower()
            source = str(row.get("source", "")).strip().lower()
            if use in FORBIDDEN_USE_VALUES or source in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"Refused forbidden public.jsonl record use={use!r} source={source!r}"
                )
            doc_id = str(row["doc"])
            if known_docs and doc_id not in known_docs:
                continue
            sec_id = str(row["section"])
            heading = str(row.get("heading") or sec_id)
            section_type = normalize_section_type(heading)
            area = str(row.get("area") or "unknown")
            raw_paras = row.get("paragraphs") or []

            passages: list[Passage] = []
            for pi, p_obj in enumerate(raw_paras):
                text = str(p_obj.get("text", "")).strip()
                if not text:
                    continue
                pid = f"{doc_id}__{sec_id}__p{pi:04d}"
                move = para_move.get(pid)
                if not move:
                    continue
                passages.append(Passage(id=pid, text=text, move=move))
                if min_passage_chars <= len(text) <= max_passage_chars:
                    all_exemplars.append(
                        Exemplar(
                            id=pid,
                            document_id=doc_id,
                            section_type=section_type,
                            move=move,
                            text=text,
                        )
                    )
                    bucket_docs.setdefault((section_type, move), set()).add(doc_id)

            if not passages:
                continue
            section_text = "\n\n".join(p.text for p in passages)
            if len(section_text) > max_section_chars:
                continue
            section = Section(
                id=f"{doc_id}__{sec_id}",
                title=heading,
                text=section_text,
                passages=tuple(passages),
            )
            for p in passages:
                if min_passage_chars <= len(p.text) <= max_passage_chars:
                    candidate_cases.append(
                        PilotCase(
                            case_id=p.id,
                            document_id=doc_id,
                            section_type=section_type,
                            move=p.move,
                            passage_id=p.id,
                            section=section,
                            source=source,
                            area=area,
                        )
                    )

    # Filter to cases whose (section_type, move) has >= 2 distinct documents (cross-doc exemplars exist).
    eligible = [
        c
        for c in candidate_cases
        if len(bucket_docs.get((c.section_type, c.move), ())) >= 2
    ]
    if not eligible:
        raise ValueError("No eligible multi-document public OOD pilot cases found")

    # Deterministic diversity selection: distinct documents first, then distinct (section_type, move).
    selected: list[PilotCase] = []
    used_docs: set[str] = set()
    used_buckets: set[tuple[str, str]] = set()

    for case in eligible:
        if len(selected) >= count:
            break
        bucket = (case.section_type, case.move)
        if case.document_id not in used_docs and bucket not in used_buckets:
            selected.append(case)
            used_docs.add(case.document_id)
            used_buckets.add(bucket)

    for case in eligible:
        if len(selected) >= count:
            break
        if case.document_id not in used_docs:
            selected.append(case)
            used_docs.add(case.document_id)

    for case in eligible:
        if len(selected) >= count:
            break
        if case.case_id not in {s.case_id for s in selected}:
            selected.append(case)

    return tuple(selected), tuple(all_exemplars)


def build_synthetic_pilot_cases(count: int = 6) -> tuple[tuple[PilotCase, ...], tuple[Exemplar, ...]]:
    """Build deterministic offline synthetic cases + mixed same/cross-doc exemplar pool."""
    raw_specs = (
        (
            "syn-doc-1",
            "introduction",
            "provide_background_or_context",
            "Thermal drift in capacitive pressure sensors introduces systematic bias of 0.14 mV across 4 cycles (Table 1).",
        ),
        (
            "syn-doc-2",
            "introduction",
            "provide_background_or_context",
            "Optical interferometers require sub-nanometer path stability over 12 hours of continuous acquisition (Fig. 2).",
        ),
        (
            "syn-doc-3",
            "methods",
            "describe_method_or_procedure",
            "Each ceramic assembly was cycled between 20 C and 80 C in 5 C increments at 2 Hz sampling (Section 2.1).",
        ),
        (
            "syn-doc-4",
            "methods",
            "describe_method_or_procedure",
            "Samples were annealed at 450 K for 30 minutes under dry nitrogen prior to impedance spectroscopy (Eq. 3).",
        ),
        (
            "syn-doc-5",
            "results",
            "report_finding_or_observation",
            "Zero-load offset remained below 0.14 mV across all 4 heating cycles, reducing variance by 62% (Table 2).",
        ),
        (
            "syn-doc-6",
            "results",
            "report_finding_or_observation",
            "Brazed housings showed 0.02% hysteresis above 60 C compared with 1.8% in polymer-bonded units (Fig. 4).",
        ),
    )

    cases: list[PilotCase] = []
    exemplars: list[Exemplar] = []
    for idx, (doc_id, sec_type, move, text) in enumerate(raw_specs):
        pid = f"{doc_id}__sec-1__p0000"
        lead = Passage(
            id=f"{doc_id}__sec-1__p_lead",
            text=f"Overview of {sec_type} measurements for {doc_id}.",
            move="provide_background_or_context",
        )
        target = Passage(id=pid, text=text, move=move)
        sec = Section(
            id=f"{doc_id}__sec-1",
            title=sec_type.title(),
            text=f"{lead.text}\n\n{target.text}",
            passages=(lead, target),
        )
        # Add both a same-document exemplar (to prove GE-02 filters it) and cross-document pool.
        exemplars.append(
            Exemplar(
                id=f"{pid}__same_doc",
                document_id=doc_id,
                section_type=sec_type,
                move=move,
                text=text,
            )
        )
        cases.append(
            PilotCase(
                case_id=pid,
                document_id=doc_id,
                section_type=sec_type,
                move=move,
                passage_id=pid,
                section=sec,
                source="synthetic",
                area=f"synthetic_{idx + 1}",
            )
        )

    return tuple(cases[: max(1, min(count, len(cases)))]), tuple(exemplars)


def _assert_no_i8_keys(obj: object, prefix: str = "") -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            key_str = str(key)
            if FORBIDDEN_I8_KEY_RE.search(key_str):
                raise ValueError(
                    f"I8 / VF-10 violation: forbidden aggregate key {prefix}{key_str!r}"
                )
            _assert_no_i8_keys(value, prefix=f"{prefix}{key_str}.")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_i8_keys(item, prefix=f"{prefix}[{idx}].")


def _write_bytes_atomic(path: Path, data: bytes) -> str:
    validate_safe_out_dir(path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        os.chmod(tmp_path, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return digest


def run_live_proposal_pilot(
    *,
    cases: Sequence[PilotCase],
    exemplars: Sequence[Exemplar],
    client: Any,
    base_sampling: SamplingParams,
    n: int = 3,
    embed: Callable[[list[str]], list[LevelVector]] | None = None,
    cutoff: float = 0.95,
    exemplar_limit: int = 2,
    continue_on_error: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run GE-03 ``propose()`` + VF-01..VF-10 panel inspection over bounded pilot cases."""
    if not cases:
        raise ValueError("cases must be non-empty")
    embed_fn = embed if embed is not None else HashedVectorEmbedder(dim=128, level=Level.BLOCK)
    exemplar_doc_by_id = {ex.id: ex.document_id for ex in exemplars}

    request_entries: list[dict[str, Any]] = []
    run_records_json: list[str] = []
    request_latencies_ms: list[float] = []

    total_raw = 0
    total_dropped = 0
    total_kept = 0
    total_leaks = 0
    requests_failed = 0
    support_preserved_count = 0
    support_checked_count = 0
    all_reproducible = True

    t_start = time.perf_counter()
    for case in cases:
        t0 = time.perf_counter()
        try:
            context = build_context(case.section, case.passage_id, k=2, max_chars=16000)
            proposal = propose(
                context,
                exemplars,
                client=client,
                base_sampling=base_sampling,
                n=n,
                embed=embed_fn,
                cutoff=cutoff,
                current_document_id=case.document_id,
                section_type=case.section_type,
                exemplar_limit=exemplar_limit,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            requests_failed += 1
            request_entries.append(
                {
                    "case_id": case.case_id,
                    "document_id": case.document_id,
                    "section_type": case.section_type,
                    "move": case.move,
                    "source": case.source,
                    "area": case.area,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "latency_ms": elapsed_ms,
                }
            )
            if not continue_on_error:
                raise
            continue

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        request_latencies_ms.append(elapsed_ms)

        rec: GenerationRunRecord = proposal.record
        # Verify GE-02 same-document exemplar exclusion.
        leaks = sum(
            1 for ex_id in rec.exemplar_ids if exemplar_doc_by_id.get(ex_id) == case.document_id
        )
        total_leaks += leaks

        # Verify GE-06 reproducibility (hash + JSON round-trip + deterministic replay).
        rec_json = to_json(rec)
        round_tripped = from_json(rec_json)
        replay_map = {
            (rec.prompt, rec.exemplar_ids, rec.model, s): c
            for s, c in zip(rec.sampling, rec.candidates, strict=True)
        }
        reproducible = (
            rec.run_id == compute_run_id(rec)
            and round_tripped == rec
            and replay(rec, lambda p, exs, m, s: replay_map[(p, exs, m, s)])
        )
        if not reproducible:
            all_reproducible = False

        run_records_json.append(rec_json)

        raw_count = len(rec.candidates)
        kept_count = len(proposal.candidates)
        dropped_count = proposal.dropped_count
        total_raw += raw_count
        total_kept += kept_count
        total_dropped += dropped_count

        panel_dicts: list[dict[str, Any]] = []
        for panel in proposal.panels:
            pdict = panel.to_dict()
            _assert_no_i8_keys(pdict)
            if tuple(a["axis"] for a in pdict["axes"]) != AXIS_ORDER:
                raise ValueError("VerificationPanel axes deviated from AXIS_ORDER")
            support_axis = panel.entry("Support preserved")
            if support_axis.status == "ok" and isinstance(support_axis.value, dict):
                support_checked_count += 1
                if support_axis.value.get("preserved") is True:
                    support_preserved_count += 1
            panel_dicts.append(pdict)

        request_entries.append(
            {
                "case_id": case.case_id,
                "document_id": case.document_id,
                "section_type": case.section_type,
                "move": case.move,
                "source": case.source,
                "area": case.area,
                "status": "ok",
                "run_id": rec.run_id,
                "reproducible": reproducible,
                "exemplar_ids": list(rec.exemplar_ids),
                "exemplar_count": len(rec.exemplar_ids),
                "same_document_leaks": leaks,
                "sampling": [s.to_dict() for s in rec.sampling],
                "raw_candidate_count": raw_count,
                "dropped_count": dropped_count,
                "kept_candidate_count": kept_count,
                "latency_ms": elapsed_ms,
                "candidate_panels": panel_dicts,
            }
        )

    total_wall_s = round(time.perf_counter() - t_start, 4)
    sorted_lat = sorted(request_latencies_ms)
    latency_summary = (
        {
            "min_ms": sorted_lat[0],
            "median_ms": round(statistics.median(sorted_lat), 4),
            "mean_ms": round(statistics.fmean(sorted_lat), 4),
            "max_ms": sorted_lat[-1],
        }
        if sorted_lat
        else None
    )

    summary: dict[str, Any] = {
        "schema": "ge03-live-proposal-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / synthetic provisional (public open-license OOD or synthetic passages only; "
            "expert_count=0; $0.00 USD; not a G-02/G-08 gate verdict)"
        ),
        "reference_provenance": "llm_built",
        "expert_count": 0,
        "cost_usd": 0.0,
        "dry_run": dry_run,
        "offline_local_only": True,
        "unwired_by_design": True,
        "gates_default_off": True,
        "i8_zero_aggregate_verified": True,
        "model": client.model,
        "n_per_request": n,
        "cutoff": cutoff,
        "exemplar_limit": exemplar_limit,
        "requests_attempted": len(cases),
        "requests_succeeded": len(cases) - requests_failed,
        "requests_failed": requests_failed,
        "distinct_documents": len({c.document_id for c in cases}),
        "distinct_section_types": sorted({c.section_type for c in cases}),
        "distinct_moves": sorted({c.move for c in cases}),
        "same_document_exemplar_leaks": total_leaks,
        "reproducibility_verified": all_reproducible and requests_failed == 0,
        "total_raw_candidates": total_raw,
        "total_dropped_near_duplicates": total_dropped,
        "total_kept_candidates": total_kept,
        "support_literal_preserved_count": support_preserved_count,
        "support_literal_checked_count": support_checked_count,
        "request_latency_ms": latency_summary,
        "total_wall_s": total_wall_s,
        "requests": request_entries,
    }
    _assert_no_i8_keys(summary)
    return {"summary": summary, "run_records": run_records_json}


class _DryRunStubClient:
    """Offline deterministic client for ``--dry-run`` CLI execution."""

    def __init__(self, model: str = "dry-run-local-stub"):
        self._model = model
        self._counter = 0

    @property
    def model(self) -> str:
        return self._model

    def complete(self, prompt: str, sampling: SamplingParams) -> str:
        self._counter += 1
        return (
            f"Offline dry-run rewrite variant {self._counter} "
            f"(seed={sampling.seed}, temp={sampling.temperature:.2f}) preserving 0.14 mV."
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GE-03 / VF-01..VF-10 live local-LLM proposal & verification pilot."
    )
    parser.add_argument("--model", type=str, default="", help="Local llama-swap model id ($GQ_MODEL)")
    parser.add_argument(
        "--base-url",
        type=str,
        default="",
        help="Local llama-swap base URL (defaults to LLAMA_SWAP_URL / LLAMASWAP_URL / local LAN gateway)",
    )
    parser.add_argument(
        "--loopback-only",
        action="store_true",
        help="Enforce strict loopback-only URL guard (disallow RFC1918 LAN)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Gitignored output directory")
    parser.add_argument("--count", type=int, default=8, help="Number of bounded pilot cases (default: 8)")
    parser.add_argument("--n", type=int, default=3, help="Candidates per request (default: 3)")
    parser.add_argument("--cutoff", type=float, default=0.95, help="Near-duplicate cosine cutoff")
    parser.add_argument("--exemplar-limit", type=int, default=2, help="Max exemplars per request")
    parser.add_argument("--seed", type=int, default=42, help="Base sampling seed")
    parser.add_argument("--temperature", type=float, default=0.3, help="Base sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Sampling top_p")
    parser.add_argument("--max-tokens", type=int, default=256, help="Sampling max_tokens")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP socket timeout (s)")
    parser.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    parser.add_argument("--labels-jsonl", type=Path, default=DEFAULT_LABELS_JSONL)
    parser.add_argument("--documents-jsonl", type=Path, default=DEFAULT_DOCUMENTS_JSONL)
    parser.add_argument("--synthetic", action="store_true", help="Use built-in synthetic cases")
    parser.add_argument("--dry-run", action="store_true", help="Run offline with deterministic stub client")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    out_dir = validate_safe_out_dir(args.out)
    if args.synthetic:
        cases, exemplars = build_synthetic_pilot_cases(count=args.count)
    else:
        cases, exemplars = load_public_ood_pilot_cases(
            args.public_jsonl,
            args.labels_jsonl,
            args.documents_jsonl,
            count=args.count,
        )

    if args.dry_run:
        client: Any = _DryRunStubClient(model=args.model or "dry-run-local-stub")
    else:
        if not args.model.strip():
            raise ValueError("--model is required for live runs (pass $GQ_MODEL or --dry-run)")
        base_url = (
            args.base_url.strip()
            or os.environ.get("LLAMA_SWAP_URL", "").strip()
            or os.environ.get("LLAMASWAP_URL", "").strip()
            or (DEFAULT_LOOPBACK_URL if args.loopback_only else DEFAULT_LAN_GATEWAY_URL)
        )
        client = LlamaSwapProposalClient(
            base_url,
            args.model.strip(),
            allow_lan=not args.loopback_only,
            timeout_s=args.timeout_s,
        )

    base_sampling = SamplingParams(
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    result = run_live_proposal_pilot(
        cases=cases,
        exemplars=exemplars,
        client=client,
        base_sampling=base_sampling,
        n=args.n,
        cutoff=args.cutoff,
        exemplar_limit=args.exemplar_limit,
        continue_on_error=True,
        dry_run=args.dry_run,
    )

    summary_bytes = (
        json.dumps(
            result["summary"],
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    records_bytes = ("\n".join(result["run_records"]) + ("\n" if result["run_records"] else "")).encode(
        "utf-8"
    )

    summary_path = out_dir / "summary.json"
    records_path = out_dir / "run_records.jsonl"
    summary_sha = _write_bytes_atomic(summary_path, summary_bytes)
    records_sha = _write_bytes_atomic(records_path, records_bytes)

    summary = result["summary"]
    print(
        json.dumps(
            {
                "summary_path": str(summary_path),
                "summary_sha256": summary_sha,
                "run_records_path": str(records_path),
                "run_records_sha256": records_sha,
                "requests_succeeded": summary["requests_succeeded"],
                "requests_failed": summary["requests_failed"],
                "same_document_exemplar_leaks": summary["same_document_exemplar_leaks"],
                "total_raw_candidates": summary["total_raw_candidates"],
                "total_dropped_near_duplicates": summary["total_dropped_near_duplicates"],
                "total_kept_candidates": summary["total_kept_candidates"],
                "reproducibility_verified": summary["reproducibility_verified"],
                "total_wall_s": summary["total_wall_s"],
            },
            sort_keys=True,
        )
    )
    return 0 if summary["requests_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
