"""D-192 Priority 1 (LY-01): Local-LLM Abstractive Paraphrase vs Novel Continuation NLI Pilot.

Offline, local-only validation pilot closing Residual #2 from R313/A785:
evaluates ``analysis.fluff_pacing.detect_fluff`` (``contextual_restatement``)
with live RTX 3090 batched ``DeBERTa-v3-large-mnli-fever-anli-ling-wanli`` NLI
on **local-LLM abstractive paraphrases** (low lexical overlap) vs **cross-doc
novel continuations** drawn from public open-license OOD-01 sections.

Subcommands (separate clean ``gq`` leases per D-069/D-089/D-196)::

    python -m analysis.live_fluff_paraphrase_pilot generate --model "$GQ_MODEL" --out OUT
    python -m analysis.live_fluff_paraphrase_pilot score --out OUT

Invariants enforced:
  - I4: ``DiagnosticSignal`` carries ``confidence``, ``method_ref``, ``layer``.
  - I6: ``DEFAULT_FLUFF_FLAG`` remains default-OFF; ``analysis.signals`` is
    never mutated.
  - I8 & D-197: zero I8 banned words and zero D-197 directive terms in any
    emitted label, reason, message, or counts-only ``summary.json``.
  - I9: zero top-level ``torch``, ``transformers``, ``onnxruntime``, or
    ``numpy`` imports; lazy GPU NLI loader enforces ``local_files_only=True``
    and fails fast if ``id2label`` lacks ``"entail"``; local LLM gateway URLs
    restricted to loopback or RFC1918 LAN addresses with proxies disabled,
    redirects disabled, and bounded response size; refuses private/corpus/
    ``test_half`` inputs and tracked-repo outputs.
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
import random
import re
import sys
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

from analysis.fluff_pacing import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_ENTAILMENT_THRESHOLD,
    DEFAULT_FLUFF_FLAG,
    DEFAULT_MAX_CONCRETE_DENSITY,
    FLUFF_DISPLAY_NAME,
    FLUFF_METHOD_REF,
    FluffCandidate,
    SentenceInfo,
    detect_fluff,
    fluff_candidates_to_signals,
)
from analysis.signal_gates import SignalFlag
from analysis.signals import BANNED_WORDS, LAYERS, lint_non_directive_label

DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_LABELS_JSONL = Path("/work/embed-write/output/distill-r313/labels.jsonl")
DEFAULT_OUTPUT_DIR = Path("/work/embed-write/output/d192-fluff-paraphrase-pilot-r313")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

DEFAULT_N_SECTIONS = 40
DEFAULT_MAX_SENTENCES = 12
DEFAULT_SEED = 192101
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_JACCARD = 0.85
DEFAULT_LOW_JACCARD_CUTOFF = 0.35
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB bounded response cap

DEFAULT_SWEEP_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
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

_RFC1918_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_THOUGHT_BLOCK_RE = re.compile(r"<thought>.*?</thought>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class PublicSection:
    """Immutable public OOD-01 section record."""

    doc_id: str
    section_id: str
    section_type: str
    area: str
    source: str
    sentences: tuple[SentenceInfo, ...]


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


def _has_forbidden_token(path_str: str) -> str | None:
    low = path_str.lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in low:
            return token
    return None


def validate_public_input_path(path: str | Path) -> Path:
    """Refuse private, corpus, test_half, annotations, edit_log, or .env input paths (I9)."""
    raw_tok = _has_forbidden_token(str(path))
    if raw_tok is not None:
        raise ValueError(
            f"Refused input path containing forbidden private token {raw_tok!r}: {path}"
        )
    resolved = Path(path).resolve(strict=False)
    res_tok = _has_forbidden_token(str(resolved))
    if res_tok is not None:
        raise ValueError(
            f"Refused resolved input path containing forbidden private token {res_tok!r}: {resolved}"
        )
    return resolved


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside ``output/`` and private paths (I9)."""
    raw_tok = _has_forbidden_token(str(path))
    if raw_tok is not None:
        raise ValueError(
            f"Refused output path containing forbidden private token {raw_tok!r}: {path}"
        )
    resolved = Path(path).resolve(strict=False)
    res_tok = _has_forbidden_token(str(resolved))
    if res_tok is not None:
        raise ValueError(
            f"Refused resolved output path containing forbidden private token {res_tok!r}: {resolved}"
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
    """Restrict local LLM gateway URLs to localhost, loopback, or RFC1918 LAN IPs (I9)."""
    if not isinstance(url, str) or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError(f"Refused malformed gateway URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Refused gateway URL with unsupported scheme {parsed.scheme!r}: {url}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Refused gateway URL containing embedded credentials: {url}")
    if parsed.query or parsed.fragment or "?" in url or "#" in url:
        raise ValueError(f"Refused gateway URL with query or fragment: {url}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Refused gateway URL without hostname: {url}")

    if host != "localhost":
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(
                f"Refused non-local/non-RFC1918 gateway host {host!r} (I9): {url}"
            ) from exc
        if getattr(ip, "ipv4_mapped", None) is not None:
            raise ValueError(f"Refused IPv4-mapped IPv6 gateway address: {url}")
        is_loopback = ip.is_loopback
        is_rfc1918 = isinstance(ip, ipaddress.IPv4Address) and any(
            ip in net for net in _RFC1918_NETWORKS
        )
        if not (is_loopback or is_rfc1918):
            raise ValueError(
                f"Refused non-loopback/non-RFC1918 gateway IP {host!r} (I9): {url}"
            )
    return url.rstrip("/")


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


def _read_local_gateway_api_key() -> str:
    """Read local llama-swap API key from env or local .env files (never logged)."""
    for var in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    for env_file in (Path("/work/embed-write/.env"), Path("/work/gpuqueue/.env")):
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, value = raw_line.strip().partition("=")
                if sep and key.strip() in ("LOCAL_LLM_API_KEY", "LLAMASWAP_API_KEY"):
                    cleaned = value.strip().strip("\"'")
                    if cleaned:
                        return cleaned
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


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> str:
    data = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    return _write_bytes_atomic(path, data)


def write_jsonl_atomic(path: str | Path, records: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        json.dumps(rec, sort_keys=True, ensure_ascii=False, allow_nan=False)
        for rec in records
    ]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return _write_bytes_atomic(path, data)


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def _split_sentences(text: str) -> list[str]:
    cleaned = _normalize_sentence(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def _normalize_section_type(heading: str) -> str:
    low = heading.strip().lower()
    if not low:
        return "body"
    if "intro" in low:
        return "introduction"
    if "method" in low or "setup" in low or "experiment" in low:
        return "methods"
    if "result" in low or "finding" in low or "eval" in low:
        return "results"
    if "discuss" in low:
        return "discussion"
    if "conclu" in low or "summary" in low:
        return "conclusion"
    if "related" in low or "background" in low or "prelim" in low:
        return "background"
    return "body"


def token_jaccard(text_a: str, text_b: str) -> float:
    """Compute case-insensitive alphanumeric token Jaccard similarity."""
    toks_a = set(_ALNUM_TOKEN_RE.findall(text_a.lower()))
    toks_b = set(_ALNUM_TOKEN_RE.findall(text_b.lower()))
    union = toks_a | toks_b
    if not union:
        return 1.0
    return round(len(toks_a & toks_b) / len(union), 6)


def check_paraphrase_lexical_distance(
    source_text: str,
    candidate_text: str,
    *,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
) -> tuple[bool, str, float]:
    """Reject empty, verbatim, or high-Jaccard (>= max_jaccard) paraphrases."""
    src_norm = _normalize_sentence(source_text)
    cand_norm = _normalize_sentence(candidate_text)
    if not cand_norm:
        return False, "empty", 0.0
    if cand_norm.lower() == src_norm.lower():
        return False, "verbatim_copy", 1.0
    jacc = token_jaccard(src_norm, cand_norm)
    if jacc >= max_jaccard:
        return False, "high_jaccard", jacc
    return True, "ok", jacc


def load_public_sections(
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    *,
    labels_path: str | Path | None = DEFAULT_LABELS_JSONL,
) -> tuple[list[PublicSection], str, str | None]:
    """Stream public open-license OOD-01 sections and optional LLM-built move roles line-by-line."""
    resolved_pub = validate_public_input_path(public_jsonl)
    if not resolved_pub.is_file():
        raise FileNotFoundError(f"Public OOD JSONL not found: {resolved_pub}")

    labels_map: dict[str, str] = {}
    labels_sha256: str | None = None
    if labels_path is not None:
        resolved_labels = validate_public_input_path(labels_path)
        if not resolved_labels.is_file():
            raise FileNotFoundError(f"Labels JSONL not found: {resolved_labels}")
        label_hasher = hashlib.sha256()
        with resolved_labels.open("rb") as lfh:
            for raw_bytes in lfh:
                label_hasher.update(raw_bytes)
                line = raw_bytes.decode("utf-8").strip()
                if not line:
                    continue
                rec = json.loads(line)
                labels_map[str(rec["node_id"])] = str(rec["label"])
        labels_sha256 = label_hasher.hexdigest()

    pub_hasher = hashlib.sha256()
    sections: list[PublicSection] = []
    with resolved_pub.open("rb") as pfh:
        for line_no, raw_bytes in enumerate(pfh, start=1):
            pub_hasher.update(raw_bytes)
            line = raw_bytes.decode("utf-8").strip()
            if not line:
                continue
            rec = json.loads(line)
            use_val = str(rec.get("use") or "").lower()
            for tok in ("test_half", "private", "corpus"):
                if tok in use_val:
                    raise ValueError(
                        f"Refused record with forbidden use={rec.get('use')!r} at line {line_no}"
                    )
            doc_id = str(rec["doc"])
            bad_doc_tok = _has_forbidden_token(doc_id)
            if bad_doc_tok is not None:
                raise ValueError(
                    f"Refused record with forbidden doc token {bad_doc_tok!r} at line {line_no}"
                )
            sec_id = str(rec["section"])
            area = str(rec.get("area") or "unknown")
            source = str(rec.get("source") or "unknown")
            sec_type = _normalize_section_type(str(rec.get("heading") or ""))

            sent_infos: list[SentenceInfo] = []
            for p_idx, para in enumerate(rec.get("paragraphs") or []):
                if isinstance(para, dict):
                    frame = para.get("frame")
                    if isinstance(frame, list) and frame:
                        raw_sents = [str(s) for s in frame]
                    elif para.get("text"):
                        raw_sents = _split_sentences(str(para["text"]))
                    else:
                        raw_sents = []
                elif isinstance(para, str):
                    raw_sents = _split_sentences(para)
                else:
                    raw_sents = []

                for s_idx, raw_sent in enumerate(raw_sents):
                    text = _normalize_sentence(raw_sent)
                    if not text:
                        continue
                    nid = f"{doc_id}__{sec_id}__p{p_idx:04d}__s{s_idx:04d}"
                    role = labels_map.get(nid, "provide_background_or_context")
                    sent_infos.append(
                        SentenceInfo(
                            node_id=nid,
                            section_id=f"{doc_id}::{sec_id}",
                            section_type=sec_type,
                            text=text,
                            role=role,
                            marks=(),
                        )
                    )

            if sent_infos:
                sections.append(
                    PublicSection(
                        doc_id=doc_id,
                        section_id=f"{doc_id}::{sec_id}",
                        section_type=sec_type,
                        area=area,
                        source=source,
                        sentences=tuple(sent_infos),
                    )
                )

    return sections, pub_hasher.hexdigest(), labels_sha256


def sample_public_sections(
    sections: Sequence[PublicSection],
    *,
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    seed: int = DEFAULT_SEED,
) -> list[PublicSection]:
    """Deterministically sample ``n_sections`` multi-sentence sections (``<= max_sentences``)."""
    if n_sections < 1:
        raise ValueError("n_sections must be >= 1")
    if max_sentences < 2:
        raise ValueError("max_sentences must be >= 2")

    eligible = [sec for sec in sections if len(sec.sentences) >= 2]
    if len(eligible) < n_sections:
        raise ValueError(
            f"Requested {n_sections} multi-sentence sections, but only {len(eligible)} available"
        )

    by_doc: dict[str, list[PublicSection]] = defaultdict(list)
    for sec in sorted(eligible, key=lambda s: (s.doc_id, s.section_id)):
        by_doc[sec.doc_id].append(sec)

    doc_ids = sorted(by_doc)
    if len(doc_ids) < 2:
        raise ValueError("Need at least 2 distinct documents for cross-doc novel continuations")

    rng = random.Random(seed)
    chosen: list[PublicSection] = []
    used_keys: set[tuple[str, str]] = set()

    shuffled_docs = list(doc_ids)
    rng.shuffle(shuffled_docs)
    for doc_id in shuffled_docs:
        if len(chosen) >= n_sections:
            break
        candidates = by_doc[doc_id]
        rich = [s for s in candidates if len(s.sentences) >= 3]
        pool = rich if rich else candidates
        picked = rng.choice(pool)
        chosen.append(picked)
        used_keys.add((picked.doc_id, picked.section_id))

    if len(chosen) < n_sections:
        remaining = [
            sec for sec in eligible if (sec.doc_id, sec.section_id) not in used_keys
        ]
        remaining.sort(key=lambda s: (s.doc_id, s.section_id))
        rng.shuffle(remaining)
        chosen.extend(remaining[: n_sections - len(chosen)])

    chosen.sort(key=lambda s: (s.doc_id, s.section_id))
    return [
        PublicSection(
            doc_id=sec.doc_id,
            section_id=sec.section_id,
            section_type=sec.section_type,
            area=sec.area,
            source=sec.source,
            sentences=sec.sentences[:max_sentences],
        )
        for sec in chosen
    ]


def render_abstractive_paraphrase_prompt(sentence: str, *, retry: bool = False) -> str:
    """Build prompt requesting an abstractive paraphrase with low lexical overlap."""
    if retry:
        return (
            "Rewrite the sentence below using completely different wording and a fresh "
            "sentence structure while preserving its exact factual meaning, polarity, "
            "and scope. Avoid reusing phrases or vocabulary from the original wherever "
            "natural synonyms exist. Output ONLY the single rewritten sentence with no "
            "preamble, quotes, labels, or explanation.\n\n"
            f"Sentence:\n{sentence}"
        )
    return (
        "Write a single abstractive paraphrase of the following sentence using "
        "substantially different wording and sentence structure while preserving its "
        "factual meaning, polarity, and scope. Avoid copying clauses verbatim. "
        "Output ONLY the single rewritten sentence with no preamble, quotes, labels, "
        "or explanation.\n\n"
        f"Sentence:\n{sentence}"
    )


def clean_paraphrase_response(raw: str) -> str:
    """Extract a clean single sentence from a local LLM completion."""
    cleaned = _THOUGHT_BLOCK_RE.sub(" ", raw or "")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return ""
    text = _normalize_sentence(lines[-1] if lines[0].startswith("#") and len(lines) > 1 else lines[0])
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'", "`"):
        text = _normalize_sentence(text[1:-1])
    if text.startswith("- "):
        text = _normalize_sentence(text[2:])
    return text


def call_local_llm_paraphrase(
    prompt: str,
    *,
    model: str,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    temperature: float = 0.2,
    top_p: float = 0.9,
    seed: int = DEFAULT_SEED,
    max_tokens: int = 512,
    timeout_s: float = 180.0,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> str:
    """Call local llama-swap chat/completions with strict URL, proxy, redirect, and size guards."""
    base = validate_gateway_url(gateway_url)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    endpoint = f"{base}/chat/completions"
    payload = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "seed": int(seed),
        "max_tokens": int(max_tokens),
    }
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if transport is None:
        api_key = _read_local_gateway_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")

    if transport is not None:
        response = transport(request)
    else:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )
        response = opener.open(request, timeout=timeout_s)

    with response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError(
            f"Local LLM response exceeded bounded size limit ({MAX_RESPONSE_BYTES} bytes)"
        )
    try:
        parsed = json.loads(raw.decode("utf-8"))
        content = parsed["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("non-string message content")
    except (ValueError, UnicodeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("Malformed local LLM response: expected choices[0].message.content") from exc
    return clean_paraphrase_response(content)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def summarize_distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    """Counts-only distribution summary (mean, median, p10, p25, p75, p90, p95, min, max)."""
    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    svals = sorted(float(v) for v in values)
    return {
        "count": n,
        "mean": round(math.fsum(svals) / n, 6),
        "median": round(_percentile(svals, 0.50), 6),
        "p10": round(_percentile(svals, 0.10), 6),
        "p25": round(_percentile(svals, 0.25), 6),
        "p75": round(_percentile(svals, 0.75), 6),
        "p90": round(_percentile(svals, 0.90), 6),
        "p95": round(_percentile(svals, 0.95), 6),
        "min": round(svals[0], 6),
        "max": round(svals[-1], 6),
    }


def summarize_jaccard_distribution(
    values: Sequence[float],
    *,
    low_cutoff: float = DEFAULT_LOW_JACCARD_CUTOFF,
) -> dict[str, float | int | None]:
    """Token Jaccard distribution including median/p25/p75/max and low-overlap count (< 0.35)."""
    dist = summarize_distribution(values)
    dist["low_overlap_count_lt_0_35"] = sum(1 for v in values if float(v) < low_cutoff)
    return dist


def mann_whitney_auroc(
    positives: Sequence[float],
    negatives: Sequence[float],
) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC: P(pos > neg) + 0.5 * P(pos == neg)."""
    n_pos = len(positives)
    n_neg = len(negatives)
    if n_pos == 0 or n_neg == 0:
        return None
    combined: list[tuple[float, int]] = [(float(v), 1) for v in positives] + [
        (float(v), 0) for v in negatives
    ]
    combined.sort(key=lambda item: item[0])

    rank_sum_pos = 0.0
    idx = 0
    total = len(combined)
    while idx < total:
        end = idx + 1
        val = combined[idx][0]
        while end < total and combined[end][0] == val:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_group = sum(label for _, label in combined[idx:end])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 6)


def binary_classification_metrics(
    positive_preds: Sequence[bool],
    negative_preds: Sequence[bool],
) -> dict[str, float | int]:
    """Compute TP/FP/TN/FN, precision, recall, F1, specificity, balanced_accuracy."""
    tp = sum(1 for flag in positive_preds if flag)
    fn = len(positive_preds) - tp
    fp = sum(1 for flag in negative_preds if flag)
    tn = len(negative_preds) - fp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "specificity": round(specificity, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
    }


def restatement_threshold_sweep(
    paraphrase_probs: Sequence[float],
    novel_probs: Sequence[float],
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep entailment threshold (predicted restatement iff prob >= threshold)."""
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        fthr = float(thr)
        metrics = binary_classification_metrics(
            [float(p) >= fthr for p in paraphrase_probs],
            [float(p) >= fthr for p in novel_probs],
        )
        rows.append({"threshold": round(fthr, 4), **metrics})
    return rows


def extract_entailment_label_index(id2label: Mapping[Any, Any] | None) -> int:
    """Return the integer index of the entailment label, failing fast if absent."""
    if not isinstance(id2label, Mapping) or not id2label:
        raise ValueError("NLI model config.id2label is empty or missing; cannot identify entailment label")
    for idx_raw, lbl in id2label.items():
        if "entail" in str(lbl).lower():
            return int(idx_raw)
    raise ValueError(
        f"NLI model config.id2label lacks an 'entail' label: {dict(id2label)!r}"
    )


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


def make_live_deberta_nli_fn(
    model_id: str = DEFAULT_NLI_MODEL_ID,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[Callable[[str, str], float], dict[str, Any]]:
    """Lazily load local-only DeBERTa-v3-large NLI fp16 batched GPU scorer (I9)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    t0 = time.perf_counter()
    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved, local_files_only=True
    )
    id2label = getattr(model.config, "id2label", None)
    entail_idx = extract_entailment_label_index(id2label)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = "fp16" if device == "cuda" else "fp32"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        model = model.to(device=device, dtype=torch.float16)
        device_name = torch.cuda.get_device_name(0)
    else:
        model = model.to(device=device)
        device_name = "cpu"
    model.eval()
    load_s = round(time.perf_counter() - t0, 4)

    def _run_batch(pairs: Sequence[tuple[str, str]]) -> list[float]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        probs_out: list[float] = []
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
                enc = {k: v.to(device) for k, v in enc.items()}
                logits = model(**enc).logits.float()
                probs_batch = torch.softmax(logits, dim=-1)[:, entail_idx].cpu().tolist()
                probs_out.extend(max(0.0, min(1.0, float(p))) for p in probs_batch)
        return probs_out

    def _run_single(premise: str, hypothesis: str) -> float:
        return _run_batch([(premise, hypothesis)])[0]

    _run_single.score_batch = _run_batch  # type: ignore[attr-defined]
    meta: dict[str, Any] = {
        "model_id": model_id,
        "device": device,
        "device_name": device_name,
        "precision": precision,
        "load_s": load_s,
        "batch_size": batch_size,
        "entail_label_index": entail_idx,
        "local_files_only": True,
    }
    return _run_single, meta


def _current_peak_vram_mb() -> float | None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return None
    return round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2), 2)


class _RecordingBatchNli:
    """Thin wrapper preserving ``score_batch`` while recording probabilities and batch latencies."""

    def __init__(self, inner: Callable[[str, str], float]) -> None:
        self._inner = inner
        self._inner_batch = getattr(inner, "score_batch", None)
        self.pair_probs: dict[tuple[str, str], float] = {}
        self.batch_latencies_ms: list[float] = []
        self.total_pairs: int = 0
        self.total_batches: int = 0

    def __call__(self, premise: str, hypothesis: str) -> float:
        t0 = time.perf_counter()
        prob = float(self._inner(premise, hypothesis))
        self.batch_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        self.total_pairs += 1
        self.total_batches += 1
        self.pair_probs[(premise, hypothesis)] = prob
        return prob

    def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        t0 = time.perf_counter()
        if callable(self._inner_batch):
            probs = [float(p) for p in self._inner_batch(pair_list)]
        else:
            probs = [float(self._inner(p, h)) for p, h in pair_list]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.batch_latencies_ms.append(elapsed_ms)
        self.total_pairs += len(pair_list)
        self.total_batches += 1
        for pair, prob in zip(pair_list, probs):
            self.pair_probs[pair] = prob
        return probs


def _check_invariants_on_candidates(
    candidates: Sequence[FluffCandidate],
) -> dict[str, bool]:
    """Verify I4, I6, D-197, and I8 on emitted FluffCandidate & DiagnosticSignal payloads."""
    i6_flag_off = not DEFAULT_FLUFF_FLAG.enabled
    lint_non_directive_label(FLUFF_DISPLAY_NAME)
    lint_non_directive_label(DEFAULT_FLUFF_FLAG.kind)
    lint_non_directive_label(FLUFF_METHOD_REF)

    test_flag = SignalFlag(DEFAULT_FLUFF_FLAG.kind, DEFAULT_FLUFF_FLAG.gates, enabled=True)
    signals = fluff_candidates_to_signals(
        candidates,
        flag=test_flag,
        computed_at=_utc_now_iso(),
        layer="provisional",
        method_ref=FLUFF_METHOD_REF,
    )

    def _walk_check(obj: Any) -> None:
        if isinstance(obj, str):
            low = obj.lower()
            for word in BANNED_WORDS:
                if word in low:
                    raise ValueError(f"I8 banned word {word!r} in emitted payload: {obj!r}")
            if obj.strip():
                lint_non_directive_label(obj)
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _walk_check(k)
                _walk_check(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk_check(item)

    for cand in candidates:
        for r in cand.reasons:
            lint_non_directive_label(r)
        _walk_check(cand.to_payload())

    i4_valid = True
    for sig in signals:
        if not (0.0 <= sig.confidence <= 1.0 and bool(sig.method_ref) and sig.layer in LAYERS):
            i4_valid = False
        _walk_check(sig.to_payload())

    return {
        "i4_diagnostic_signal_metadata_valid": i4_valid,
        "i6_default_flag_off": i6_flag_off,
        "d197_non_directive_labels_clean": True,
        "i8_zero_aggregate_terms": True,
        "i9_offline_public_only": True,
    }


def _preceding_context(
    sentences: Sequence[SentenceInfo],
    target_idx: int,
    window: int = DEFAULT_CONTEXT_WINDOW,
) -> str:
    start = max(0, target_idx - window)
    return " ".join(s.text.strip() for s in sentences[start:target_idx] if s.text.strip())


def generate_paraphrase_candidates(
    *,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    labels_jsonl: str | Path | None = DEFAULT_LABELS_JSONL,
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    model: str,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    seed: int = DEFAULT_SEED,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    lease_id: str | None = None,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Generate abstractive paraphrases via local llama-swap and write 0o600 candidates.jsonl."""
    resolved_out_dir = validate_output_path(out_dir)
    validate_gateway_url(gateway_url)

    t0 = time.perf_counter()
    all_sections, public_sha256, labels_sha256 = load_public_sections(
        public_jsonl, labels_path=labels_jsonl
    )
    sampled = sample_public_sections(
        all_sections,
        n_sections=n_sections,
        max_sentences=max_sentences,
        seed=seed,
    )

    by_doc_sents: dict[str, list[SentenceInfo]] = defaultdict(list)
    for sec in all_sections:
        for sent in sec.sentences:
            if len(sent.text.split()) >= 6:
                by_doc_sents[sec.doc_id].append(sent)
    if not by_doc_sents:
        for sec in all_sections:
            for sent in sec.sentences:
                by_doc_sents[sec.doc_id].append(sent)

    all_doc_ids = sorted(by_doc_sents)
    rng = random.Random(seed + 17)

    records: list[dict[str, Any]] = []
    accepted_jaccards: list[float] = []
    n_accepted = 0
    n_rejected = 0
    n_retried = 0
    n_errors = 0
    llm_latencies_ms: list[float] = []

    for idx, sec in enumerate(sampled):
        window_sents = sec.sentences[-context_window:]
        anchor = max(window_sents, key=lambda s: len(s.text.split()))

        other_docs = [d for d in all_doc_ids if d != sec.doc_id]
        if not other_docs:
            raise ValueError(f"No distinct document available for novel continuation of {sec.doc_id}")
        other_doc = rng.choice(other_docs)
        novel_src = rng.choice(by_doc_sents[other_doc])

        paraphrase_text = ""
        accepted = False
        reject_reason = "generation_error"
        jacc = 1.0
        attempts = 0
        retried = False

        try:
            t_req = time.perf_counter()
            attempts = 1
            cand1 = call_local_llm_paraphrase(
                render_abstractive_paraphrase_prompt(anchor.text, retry=False),
                model=model,
                gateway_url=gateway_url,
                temperature=0.2,
                top_p=0.9,
                seed=seed + idx,
                transport=transport,
            )
            llm_latencies_ms.append((time.perf_counter() - t_req) * 1000.0)
            ok1, reason1, jacc1 = check_paraphrase_lexical_distance(
                anchor.text, cand1, max_jaccard=max_jaccard
            )
            paraphrase_text, accepted, reject_reason, jacc = cand1, ok1, reason1, jacc1

            if not accepted:
                retried = True
                n_retried += 1
                attempts = 2
                t_retry = time.perf_counter()
                cand2 = call_local_llm_paraphrase(
                    render_abstractive_paraphrase_prompt(anchor.text, retry=True),
                    model=model,
                    gateway_url=gateway_url,
                    temperature=0.5,
                    top_p=0.95,
                    seed=seed + 1000 + idx,
                    transport=transport,
                )
                llm_latencies_ms.append((time.perf_counter() - t_retry) * 1000.0)
                ok2, reason2, jacc2 = check_paraphrase_lexical_distance(
                    anchor.text, cand2, max_jaccard=max_jaccard
                )
                paraphrase_text, accepted, reject_reason, jacc = cand2, ok2, reason2, jacc2
        except Exception:
            n_errors += 1
            accepted = False
            reject_reason = "generation_error"

        if accepted:
            n_accepted += 1
            accepted_jaccards.append(jacc)
        else:
            n_rejected += 1

        records.append(
            {
                "index": idx,
                "doc_id": sec.doc_id,
                "section_id": sec.section_id,
                "section_type": sec.section_type,
                "area": sec.area,
                "source": sec.source,
                "anchor_node_id": anchor.node_id,
                "anchor_text": anchor.text,
                "paraphrase_node_id": f"{sec.section_id}__paraphrase_{idx:03d}",
                "paraphrase_text": paraphrase_text,
                "accepted": accepted,
                "status_reason": reject_reason,
                "token_jaccard": jacc,
                "attempts": attempts,
                "retried": retried,
                "novel_node_id": f"{sec.section_id}__novel_{idx:03d}",
                "novel_source_doc_id": other_doc,
                "novel_text": novel_src.text,
                "context_sentences": [
                    {
                        "node_id": s.node_id,
                        "section_id": s.section_id,
                        "section_type": s.section_type,
                        "text": s.text,
                        "role": s.role,
                    }
                    for s in sec.sentences
                ],
            }
        )

    candidates_path = resolved_out_dir / "candidates.jsonl"
    candidates_sha256 = write_jsonl_atomic(candidates_path, records)

    area_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    for sec in sampled:
        area_counts[sec.area] += 1
        source_counts[sec.source] += 1

    meta_payload: dict[str, Any] = {
        "schema": "d192-p1-fluff-paraphrase-generate/1",
        "computed_at": _utc_now_iso(),
        "model": model,
        "gateway_url": validate_gateway_url(gateway_url),
        "gq_lease_id": lease_id or os.environ.get("GQ_LEASE_ID") or None,
        "public_jsonl": str(Path(public_jsonl)),
        "public_sha256": public_sha256,
        "labels_jsonl": str(Path(labels_jsonl)) if labels_jsonl is not None else None,
        "labels_sha256": labels_sha256,
        "seed": seed,
        "max_sentences_per_section": max_sentences,
        "context_window": context_window,
        "max_jaccard": max_jaccard,
        "n_sections_requested": len(sampled),
        "distinct_documents": len({s.doc_id for s in sampled}),
        "area_counts": dict(sorted(area_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "n_retried": n_retried,
        "n_errors": n_errors,
        "jaccard_distribution": summarize_jaccard_distribution(accepted_jaccards),
        "llm_request_latency_ms": summarize_distribution(llm_latencies_ms),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "candidates_sha256": candidates_sha256,
    }
    meta_path = resolved_out_dir / "generate_meta.json"
    meta_sha256 = write_json_atomic(meta_path, meta_payload)
    out = dict(meta_payload)
    out["candidates_path"] = str(candidates_path)
    out["meta_path"] = str(meta_path)
    out["meta_sha256"] = meta_sha256
    return out


def score_paraphrase_candidates(
    *,
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    candidates_path: str | Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    max_concrete_density: float = DEFAULT_MAX_CONCRETE_DENSITY,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    max_jaccard: float = DEFAULT_MAX_JACCARD,
    low_jaccard_cutoff: float = DEFAULT_LOW_JACCARD_CUTOFF,
    lease_id: str | None = None,
    nli_scorer: Callable[[str, str], float] | None = None,
    nli_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run detect_fluff with batched DeBERTa-NLI on abstractive paraphrases vs novel continuations."""
    resolved_out_dir = validate_output_path(out_dir)
    cand_file = (
        validate_public_input_path(candidates_path)
        if candidates_path is not None
        else validate_public_input_path(resolved_out_dir / "candidates.jsonl")
    )
    if not cand_file.is_file():
        raise FileNotFoundError(f"Candidates JSONL not found: {cand_file}")

    gen_meta_file = resolved_out_dir / "generate_meta.json"
    gen_meta: dict[str, Any] = {}
    if gen_meta_file.is_file():
        gen_meta = json.loads(gen_meta_file.read_text(encoding="utf-8"))

    t_total = time.perf_counter()
    cand_hasher = hashlib.sha256()
    raw_records: list[dict[str, Any]] = []
    with cand_file.open("rb") as cfh:
        for raw_bytes in cfh:
            cand_hasher.update(raw_bytes)
            line = raw_bytes.decode("utf-8").strip()
            if not line:
                continue
            raw_records.append(json.loads(line))
    candidates_sha256 = cand_hasher.hexdigest()

    accepted_records: list[tuple[dict[str, Any], float]] = []
    rejected_count = 0
    verbatim_count = 0
    for rec in raw_records:
        ok, reason, jacc = check_paraphrase_lexical_distance(
            str(rec.get("anchor_text") or ""),
            str(rec.get("paraphrase_text") or ""),
            max_jaccard=max_jaccard,
        )
        if reason == "verbatim_copy":
            verbatim_count += 1
        if rec.get("accepted") and ok:
            accepted_records.append((rec, jacc))
        else:
            rejected_count += 1

    if not accepted_records:
        raise ValueError("No accepted non-verbatim abstractive paraphrase candidates to evaluate")

    if nli_scorer is None:
        nli_scorer, loaded_meta = make_live_deberta_nli_fn(
            model_id=model_id, batch_size=batch_size
        )
        runtime_meta = dict(loaded_meta)
    else:
        runtime_meta = dict(nli_meta or {"model_id": model_id, "device": "injected"})

    recorder = _RecordingBatchNli(nli_scorer)

    para_probs: list[float] = []
    novel_probs: list[float] = []
    para_flagged: list[bool] = []
    novel_flagged: list[bool] = []
    para_jaccards: list[float] = []
    section_lat_ms: list[float] = []
    all_candidates: list[FluffCandidate] = []

    for rec, jacc in accepted_records:
        ctx_sents = tuple(
            SentenceInfo(
                node_id=str(s["node_id"]),
                section_id=str(s["section_id"]),
                section_type=str(s["section_type"]),
                text=str(s["text"]),
                role=str(s["role"]),
                marks=(),
            )
            for s in rec["context_sentences"]
        )
        para_sent = SentenceInfo(
            node_id=str(rec["paraphrase_node_id"]),
            section_id=str(rec["section_id"]),
            section_type=str(rec["section_type"]),
            text=str(rec["paraphrase_text"]),
            role="provide_background_or_context",
            marks=(),
        )
        novel_sent = SentenceInfo(
            node_id=str(rec["novel_node_id"]),
            section_id=str(rec["section_id"]),
            section_type=str(rec["section_type"]),
            text=str(rec["novel_text"]),
            role="provide_background_or_context",
            marks=(),
        )

        para_seq = ctx_sents + (para_sent,)
        t0 = time.perf_counter()
        p_cands = detect_fluff(
            para_seq,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        section_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        all_candidates.extend(p_cands)

        p_idx = len(para_seq) - 1
        p_ctx = _preceding_context(para_seq, p_idx, context_window)
        p_prob = recorder.pair_probs[(p_ctx, para_seq[p_idx].text)]
        para_probs.append(p_prob)
        para_jaccards.append(jacc)
        para_flagged.append(
            any(
                c.node_id == para_sent.node_id and "contextual_restatement" in c.reasons
                for c in p_cands
            )
        )

        novel_seq = ctx_sents + (novel_sent,)
        t1 = time.perf_counter()
        n_cands = detect_fluff(
            novel_seq,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        section_lat_ms.append((time.perf_counter() - t1) * 1000.0)
        all_candidates.extend(n_cands)

        n_idx = len(novel_seq) - 1
        n_ctx = _preceding_context(novel_seq, n_idx, context_window)
        n_prob = recorder.pair_probs[(n_ctx, novel_seq[n_idx].text)]
        novel_probs.append(n_prob)
        novel_flagged.append(
            any(
                c.node_id == novel_sent.node_id and "contextual_restatement" in c.reasons
                for c in n_cands
            )
        )

    overall_auroc = mann_whitney_auroc(para_probs, novel_probs)
    default_metrics = binary_classification_metrics(para_flagged, novel_flagged)
    sweep = restatement_threshold_sweep(para_probs, novel_probs)

    # Low-Jaccard (< 0.35) subgroup analysis
    low_indices = [i for i, j in enumerate(para_jaccards) if j < low_jaccard_cutoff]
    low_para_probs = [para_probs[i] for i in low_indices]
    low_para_flagged = [para_flagged[i] for i in low_indices]
    low_paired_novel_probs = [novel_probs[i] for i in low_indices]
    low_recall = (
        round(sum(1 for f in low_para_flagged if f) / len(low_para_flagged), 6)
        if low_para_flagged
        else None
    )
    low_subgroup: dict[str, Any] = {
        "jaccard_cutoff": low_jaccard_cutoff,
        "n_paraphrase": len(low_para_probs),
        "n_novel_all": len(novel_probs),
        "auroc": mann_whitney_auroc(low_para_probs, novel_probs),
        "auroc_paired_novel": mann_whitney_auroc(low_para_probs, low_paired_novel_probs),
        "recall_at_default_threshold": low_recall,
        "paraphrase_entailment_distribution": summarize_distribution(low_para_probs),
        "threshold_sweep": restatement_threshold_sweep(low_para_probs, novel_probs)
        if low_para_probs
        else [],
    }

    invariants = _check_invariants_on_candidates(all_candidates)
    peak_vram_mb = _current_peak_vram_mb()
    total_s = round(time.perf_counter() - t_total, 4)

    summary_payload: dict[str, Any] = {
        "schema": "d192-p1-fluff-paraphrase-nli-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": (
            "LLM-built / public-OOD synthetic-perturbation provisional "
            "(expert_count=0, $0.00 USD, not a gate verdict)"
        ),
        "expert_count": 0,
        "api_spend_usd": 0.0,
        "is_gate_verdict": False,
        "provisional": True,
        "gq_lease_id": lease_id or os.environ.get("GQ_LEASE_ID") or None,
        "generation": {
            "model": gen_meta.get("model"),
            "gq_lease_id": gen_meta.get("gq_lease_id"),
            "public_jsonl": gen_meta.get("public_jsonl"),
            "public_sha256": gen_meta.get("public_sha256"),
            "labels_jsonl": gen_meta.get("labels_jsonl"),
            "labels_sha256": gen_meta.get("labels_sha256"),
            "candidates_sha256": candidates_sha256,
            "n_total_candidates": len(raw_records),
            "n_accepted": len(accepted_records),
            "n_rejected": rejected_count,
            "n_retried": gen_meta.get("n_retried"),
            "elapsed_s": gen_meta.get("elapsed_s"),
        },
        "runtime": {
            "nli_model": runtime_meta,
            "peak_vram_mb": peak_vram_mb,
            "total_nli_pairs": recorder.total_pairs,
            "total_nli_batches": recorder.total_batches,
            "total_elapsed_s": total_s,
            "batch_latency_ms": summarize_distribution(recorder.batch_latencies_ms),
            "section_latency_ms": summarize_distribution(section_lat_ms),
            "parameters": {
                "entailment_threshold": entailment_threshold,
                "max_concrete_density": max_concrete_density,
                "context_window": context_window,
                "max_jaccard": max_jaccard,
                "low_jaccard_cutoff": low_jaccard_cutoff,
            },
        },
        "paraphrase_vs_novel": {
            "n_paraphrase": len(para_probs),
            "n_novel": len(novel_probs),
            "auroc": overall_auroc,
            "default_threshold": entailment_threshold,
            "default_threshold_metrics": default_metrics,
            "paraphrase_entailment_distribution": summarize_distribution(para_probs),
            "novel_entailment_distribution": summarize_distribution(novel_probs),
            "paraphrase_lexical_overlap": {
                "verbatim_count": verbatim_count,
                "accepted_verbatim_count": 0,
                "token_jaccard_distribution": summarize_jaccard_distribution(
                    para_jaccards, low_cutoff=low_jaccard_cutoff
                ),
            },
            "low_jaccard_subgroup_lt_0_35": low_subgroup,
            "threshold_sweep": sweep,
        },
        "invariants": invariants,
    }

    summary_path = resolved_out_dir / "summary.json"
    output_sha256 = write_json_atomic(summary_path, summary_payload)
    result = dict(summary_payload)
    result["output_path"] = str(summary_path)
    result["output_sha256"] = output_sha256
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "D-192 P1 local-LLM abstractive paraphrase vs novel continuation NLI pilot."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen_p = sub.add_parser(
        "generate", help="Generate abstractive paraphrase candidates via local llama-swap."
    )
    gen_p.add_argument("--model", type=str, required=True, help="Local llama-swap model ($GQ_MODEL).")
    gen_p.add_argument("--gateway-url", type=str, default=DEFAULT_GATEWAY_URL)
    gen_p.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    gen_p.add_argument("--labels-jsonl", type=Path, default=DEFAULT_LABELS_JSONL)
    gen_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    gen_p.add_argument("--n-sections", type=int, default=DEFAULT_N_SECTIONS)
    gen_p.add_argument("--max-sentences", type=int, default=DEFAULT_MAX_SENTENCES)
    gen_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    gen_p.add_argument("--max-jaccard", type=float, default=DEFAULT_MAX_JACCARD)
    gen_p.add_argument("--lease-id", type=str, default=None)

    score_p = sub.add_parser(
        "score", help="Run detect_fluff with batched GPU DeBERTa-NLI on generated candidates."
    )
    score_p.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR)
    score_p.add_argument("--candidates", type=Path, default=None)
    score_p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    score_p.add_argument("--model-id", type=str, default=DEFAULT_NLI_MODEL_ID)
    score_p.add_argument(
        "--entailment-threshold", type=float, default=DEFAULT_ENTAILMENT_THRESHOLD
    )
    score_p.add_argument("--max-jaccard", type=float, default=DEFAULT_MAX_JACCARD)
    score_p.add_argument("--lease-id", type=str, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "generate":
        result = generate_paraphrase_candidates(
            public_jsonl=args.public_jsonl,
            labels_jsonl=args.labels_jsonl,
            out_dir=args.out,
            model=args.model,
            gateway_url=args.gateway_url,
            n_sections=args.n_sections,
            max_sentences=args.max_sentences,
            seed=args.seed,
            max_jaccard=args.max_jaccard,
            lease_id=args.lease_id,
        )
        print(
            json.dumps(
                {
                    "candidates_path": result["candidates_path"],
                    "candidates_sha256": result["candidates_sha256"],
                    "meta_path": result["meta_path"],
                    "meta_sha256": result["meta_sha256"],
                    "model": result["model"],
                    "gq_lease_id": result["gq_lease_id"],
                    "n_accepted": result["n_accepted"],
                    "n_rejected": result["n_rejected"],
                    "n_retried": result["n_retried"],
                    "jaccard_distribution": result["jaccard_distribution"],
                    "elapsed_s": result["elapsed_s"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.command == "score":
        result = score_paraphrase_candidates(
            out_dir=args.out,
            candidates_path=args.candidates,
            batch_size=args.batch_size,
            model_id=args.model_id,
            entailment_threshold=args.entailment_threshold,
            max_jaccard=args.max_jaccard,
            lease_id=args.lease_id,
        )
        print(
            json.dumps(
                {
                    "output_path": result["output_path"],
                    "output_sha256": result["output_sha256"],
                    "gq_lease_id": result["gq_lease_id"],
                    "auroc": result["paraphrase_vs_novel"]["auroc"],
                    "low_jaccard_auroc": result["paraphrase_vs_novel"][
                        "low_jaccard_subgroup_lt_0_35"
                    ]["auroc"],
                    "peak_vram_mb": result["runtime"]["peak_vram_mb"],
                    "total_elapsed_s": result["runtime"]["total_elapsed_s"],
                    "invariants": result["invariants"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
