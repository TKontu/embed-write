"""D-192 Priority 3: offline public-OOD source-coverage GPU validation benchmark.

Evaluates ``analysis.source_coverage.check_source_coverage`` on public open-license
OOD-01 documents using a controlled deterministic perturbation protocol:
  1. ``present_intact``: sampled target-section sentences checked against the intact doc.
  2. ``omitted_section_drop``: same target sentences checked with target section removed.
  3. ``omitted_cross_doc``: sentences sampled from a different public OOD-01 doc checked
     against the intact doc (strict negative control).

Both ``retrieval_only`` (``layer="provisional"``) and ``retrieval_plus_nli``
(``layer="confirmed"``) modes are evaluated at ``level="sentence"`` (invariant I2).

Invariants:
  - I2 (same-level only): all ``SourceFact`` and ``DraftUnit`` objects use ``level="sentence"``.
  - I4/I6: unwired in the live editor and ``service/live_analysis_server.py`` by design;
    ``DEFAULT_SOURCE_COVERAGE_FLAG = "source_coverage"`` remains OFF.
  - I8 + D-197: counts-only metrics, zero raw document/sentence text in output JSON,
    zero aggregate quality/coherence/coverage scores.
  - I9 (offline, zero top-level ML imports): top-level imports are restricted to Python
    stdlib and local ``analysis.*`` modules. ``torch``, ``transformers``,
    ``service.live_analysis_server.make_bge_m3_embedder``, and
    ``service.review_consistency._build_deberta_nli_fn`` are lazily imported inside
    GPU helper functions with ``local_files_only=True``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
import hashlib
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
import urllib.error
import urllib.parse
import urllib.request

from analysis.entailment import EntailmentResult
from analysis.fast_path import DirtyNode
from analysis.source_coverage import (
    DEFAULT_SOURCE_COVERAGE_ENABLED,
    DEFAULT_SOURCE_COVERAGE_FLAG,
    DraftUnit,
    OBSERVATION_ADDRESSED,
    OBSERVATION_UNADDRESSED,
    SourceFact,
    check_source_coverage,
)

DEFAULT_INPUT_PATH = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUTPUT_PATH = Path(
    "/work/embed-write/output/d192-source-coverage-r313/validation_summary.json"
)
DEFAULT_PARAPHRASES_OUTPUT_PATH = Path(
    "/work/embed-write/output/d192-source-coverage-r313/paraphrases_gemma26b.jsonl"
)
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_SEED = 192301
DEFAULT_FACTS_PER_DOC = 4
DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.55
DEFAULT_PARTIAL_SIMILARITY_THRESHOLD = 0.35
DEFAULT_ENTAILMENT_THRESHOLD = 0.60
DEFAULT_PARTIAL_ENTAILMENT_THRESHOLD = 0.35
DEFAULT_SWEEP_THRESHOLDS: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)

BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEBERTA_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

_FORBIDDEN_INPUT_TOKENS = ("test_half", "private")
_ALLOWED_LOCAL_GATEWAY_HOSTS = frozenset({"localhost", "192.168.0.94"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?")

_PARAPHRASE_SYSTEM_PROMPT = (
    "You are a precise scientific editor. Restate the given sentence as a single "
    "concise, faithful paraphrase using different wording and sentence structure. "
    "Preserve all numbers, units, and key factual claims accurately. Output only "
    "the single paraphrased sentence with no preamble, quotes, or explanation."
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


def validate_input_path(path: str | Path) -> Path:
    """Validate that input path does not reference ``test_half`` or ``private`` data."""
    raw_str = str(path).lower()
    p = Path(path)
    resolved = p.resolve(strict=False)
    resolved_str = str(resolved).lower()
    for token in _FORBIDDEN_INPUT_TOKENS:
        if token in raw_str or token in resolved_str:
            raise ValueError(
                f"Refused input path containing forbidden token {token!r}: {path}"
            )
    return resolved


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside ``output/`` (temp dirs allowed)."""
    p = Path(path)
    resolved = p.resolve(strict=False)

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
    """Validate that a local LLM gateway URL targets localhost, loopback, or local LAN gateway."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Refused gateway URL with unsupported scheme {parsed.scheme!r}: {url}")
    if parsed.username or parsed.password:
        raise ValueError(f"Refused gateway URL containing embedded credentials: {url}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Refused gateway URL without hostname: {url}")

    is_allowed = host in _ALLOWED_LOCAL_GATEWAY_HOSTS
    if not is_allowed:
        try:
            is_allowed = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_allowed = False
    if not is_allowed:
        raise ValueError(
            f"Refused non-local/remote gateway URL (invariant I9 local-only): {url}"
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
    """Read local llama-swap API key from env or /work/gpuqueue/.env (never logged)."""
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


def _post_local_chat_completion(
    gateway_url: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """POST to local OpenAI-compatible chat completions endpoint (no proxy, no redirects)."""
    base = validate_gateway_url(gateway_url)
    endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    api_key = _read_local_gateway_api_key()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers=headers,
        method="POST",
    )
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )
    with opener.open(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Gateway response must be a JSON object")
    return parsed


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


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return its SHA-256 digest."""
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _write_bytes_atomic(path, data)


def write_jsonl_atomic(path: str | Path, records: Sequence[dict[str, Any]]) -> str:
    """Atomically write JSONL with 0o600 permissions and return its SHA-256 digest."""
    lines = [json.dumps(rec, sort_keys=True) for rec in records]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return _write_bytes_atomic(path, data)


def _tokenize_alnum(text: str) -> set[str]:
    return set(_ALNUM_TOKEN_RE.findall(text.lower()))


def token_jaccard(original: str, paraphrase: str) -> float:
    """Lowercase alphanumeric token-set Jaccard similarity between two strings."""
    orig_toks = _tokenize_alnum(original)
    para_toks = _tokenize_alnum(paraphrase)
    union = orig_toks | para_toks
    if not union:
        return 1.0
    return round(len(orig_toks & para_toks) / len(union), 6)


def is_exact_match(original: str, paraphrase: str) -> bool:
    """Case-insensitive whitespace-normalized exact match check."""
    return _normalize_sentence(original).lower() == _normalize_sentence(paraphrase).lower()


def number_preservation_rate(original: str, paraphrase: str) -> float:
    """Fraction of numeric tokens from original preserved in paraphrase (1.0 if none)."""
    orig_nums = set(_NUMBER_TOKEN_RE.findall(original))
    if not orig_nums:
        return 1.0
    para_nums = set(_NUMBER_TOKEN_RE.findall(paraphrase))
    return round(len(orig_nums & para_nums) / len(orig_nums), 6)


def _clean_paraphrase_response(raw: str) -> str:
    """Normalize a single-sentence model response, stripping preamble blank lines/quotes."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ""
    text = _normalize_sentence(lines[0])
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = _normalize_sentence(text[1:-1])
    return text


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def _split_sentences(text: str) -> list[str]:
    cleaned = _normalize_sentence(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def load_public_documents(
    input_path: str | Path,
) -> tuple[dict[str, list[tuple[str, list[str]]]], str]:
    """Load public OOD-01 documents grouped by doc -> [(section_id, sentences), ...]."""
    resolved = validate_input_path(input_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {resolved}")

    raw_bytes = resolved.read_bytes()
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    docs_sections: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        use_val = str(rec.get("use") or "").lower()
        for token in _FORBIDDEN_INPUT_TOKENS:
            if token in use_val:
                raise ValueError(
                    f"Refused record with forbidden use={rec.get('use')!r} at line {line_no}"
                )
        doc_id = str(rec["doc"])
        section_id = str(rec["section"])
        sents: list[str] = []
        for para in rec.get("paragraphs") or []:
            if isinstance(para, dict):
                frame = para.get("frame")
                if isinstance(frame, list) and frame:
                    for raw_sent in frame:
                        s = _normalize_sentence(str(raw_sent))
                        if s:
                            sents.append(s)
                elif para.get("text"):
                    sents.extend(_split_sentences(str(para["text"])))
            elif isinstance(para, str):
                sents.extend(_split_sentences(para))
        if sents:
            docs_sections[doc_id].append((section_id, sents))

    return dict(docs_sections), input_sha256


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
    """Return counts-only distribution summary (mean, median, p10, p90, min, max)."""
    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p90": None,
            "min": None,
            "max": None,
        }
    svals = sorted(float(v) for v in values)
    return {
        "count": n,
        "mean": round(math.fsum(svals) / n, 6),
        "median": round(_percentile(svals, 0.50), 6),
        "p10": round(_percentile(svals, 0.10), 6),
        "p90": round(_percentile(svals, 0.90), 6),
        "min": round(svals[0], 6),
        "max": round(svals[-1], 6),
    }


def mann_whitney_auroc(
    positives: Sequence[float],
    negatives: Sequence[float],
) -> float | None:
    """Exact tie-aware Mann-Whitney AUROC (P(pos > neg) + 0.5 * P(pos == neg))."""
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
        # 1-indexed midrank for ties across [idx, end)
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_group = sum(label for _, label in combined[idx:end])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 6)


def binary_omission_metrics(
    present_predicted_omitted: Sequence[bool],
    omitted_predicted_omitted: Sequence[bool],
) -> dict[str, float | int]:
    """Compute precision, recall, F1, specificity, and balanced accuracy for omission."""
    tp = sum(1 for flag in omitted_predicted_omitted if flag)
    fn = len(omitted_predicted_omitted) - tp
    fp = sum(1 for flag in present_predicted_omitted if flag)
    tn = len(present_predicted_omitted) - fp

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


def threshold_sweep(
    present_values: Sequence[float],
    omitted_values: Sequence[float],
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep omission threshold (predicted omitted iff value < threshold)."""
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        fthr = float(thr)
        metrics = binary_omission_metrics(
            [float(v) < fthr for v in present_values],
            [float(v) < fthr for v in omitted_values],
        )
        rows.append({"threshold": round(fthr, 4), **metrics})
    return rows


def _make_live_bge_m3_embedder(
    model_id: str = BGE_M3_MODEL_ID,
    *,
    batch_size: int = 64,
) -> tuple[Callable[[Sequence[str]], list[list[float]]], dict[str, Any]]:
    """Lazily load local-only BGE-M3 CLS+L2 bf16 embedder (invariant I9)."""
    import torch  # noqa: PLC0415
    from service.live_analysis_server import make_bge_m3_embedder  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    node_embed_fn = make_bge_m3_embedder(
        model_id=model_id,
        device=device,
        batch_size=batch_size,
        local_files_only=True,
    )

    def _embed_texts(texts: Sequence[str]) -> list[list[float]]:
        nodes = tuple(
            DirtyNode(node_id=f"s{idx}", text=text, level="sentence")
            for idx, text in enumerate(texts)
        )
        return node_embed_fn(nodes)

    meta: dict[str, Any] = {
        "model_id": model_id,
        "device": getattr(node_embed_fn, "device_name", device),
        "torch_device": device,
        "load_s": getattr(node_embed_fn, "load_s", None),
        "peak_vram_fn": getattr(node_embed_fn, "peak_vram_mb", None),
        "node_embed_fn": node_embed_fn,
    }
    return _embed_texts, meta


def _make_live_deberta_nli_fn(
    model_id: str = DEBERTA_NLI_MODEL_ID,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Lazily load local-only DeBERTa-NLI fp16 scorer (invariant I9)."""
    from service.review_consistency import _build_deberta_nli_fn  # noqa: PLC0415

    scorer, stats = _build_deberta_nli_fn(model_id=model_id)
    return scorer, stats


def _current_peak_vram_mb() -> float | None:
    """Query CUDA peak memory allocated if torch was lazily imported and CUDA is active."""
    import sys  # noqa: PLC0415

    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return None
    return round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2), 2)


def sample_validation_plans(
    docs_sections: dict[str, list[tuple[str, list[str]]]],
    *,
    seed: int = DEFAULT_SEED,
    facts_per_doc: int = DEFAULT_FACTS_PER_DOC,
) -> tuple[
    list[str],
    dict[str, list[tuple[str, int, str]]],
    int,
    list[dict[str, Any]],
]:
    """Deterministically sample target-section and cross-doc facts per eligible doc."""
    eligible_docs: dict[str, list[tuple[str, list[str]]]] = {}
    for doc_id in sorted(docs_sections):
        sections = [(sec_id, sents) for sec_id, sents in docs_sections[doc_id] if sents]
        if len(sections) >= 2 and any(len(sents) >= 2 for _, sents in sections):
            eligible_docs[doc_id] = sections

    eligible_doc_ids = sorted(eligible_docs)
    if len(eligible_doc_ids) < 2:
        raise ValueError(
            f"Need at least 2 eligible multi-section documents, found {len(eligible_doc_ids)}"
        )

    rng = random.Random(seed)

    doc_all_sents: dict[str, list[tuple[str, int, str]]] = {}
    total_draft_sentences = 0
    for doc_id in eligible_doc_ids:
        flat: list[tuple[str, int, str]] = []
        for sec_id, sents in eligible_docs[doc_id]:
            for s_idx, text in enumerate(sents):
                flat.append((sec_id, s_idx, text))
        doc_all_sents[doc_id] = flat
        total_draft_sentences += len(flat)

    doc_plans: list[dict[str, Any]] = []
    for doc_id in eligible_doc_ids:
        candidate_secs = [
            (sec_id, sents) for sec_id, sents in eligible_docs[doc_id] if len(sents) >= 2
        ]
        target_sec_id, target_sec_sents = rng.choice(candidate_secs)
        k_target = min(facts_per_doc, len(target_sec_sents))
        target_indices = sorted(rng.sample(range(len(target_sec_sents)), k_target))
        target_facts_raw = [
            (f"{doc_id}::target::{target_sec_id}:s{i}", target_sec_sents[i])
            for i in target_indices
        ]

        other_doc_id = rng.choice([d for d in eligible_doc_ids if d != doc_id])
        other_flat = doc_all_sents[other_doc_id]
        k_cross = min(facts_per_doc, len(other_flat))
        cross_indices = sorted(rng.sample(range(len(other_flat)), k_cross))
        cross_facts_raw = [
            (
                f"{doc_id}::cross::{other_doc_id}:{other_flat[i][0]}:s{other_flat[i][1]}",
                other_flat[i][2],
            )
            for i in cross_indices
        ]

        doc_plans.append(
            {
                "doc_id": doc_id,
                "target_sec_id": target_sec_id,
                "target_facts_raw": target_facts_raw,
                "cross_facts_raw": cross_facts_raw,
            }
        )

    return eligible_doc_ids, doc_all_sents, total_draft_sentences, doc_plans


def _summarize_paraphrase_records(
    records: Sequence[dict[str, Any]],
    *,
    paraphrases_sha256: str | None,
    paraphrase_model: str | None = None,
) -> dict[str, Any]:
    """Compute counts-only paraphrase statistics (zero raw text, I8/D-197)."""
    total = len(records)
    jaccards = [float(r["token_jaccard"]) for r in records]
    num_rates = [float(r["numbers_preserved"]) for r in records]
    len_ratios = [float(r["length_ratio"]) for r in records]
    non_exact_count = sum(1 for r in records if not bool(r["exact_match"]))

    jac_dist = summarize_distribution(jaccards)
    num_dist = summarize_distribution(num_rates)
    len_dist = summarize_distribution(len_ratios)

    resolved_model = paraphrase_model
    if resolved_model is None and records:
        models = sorted({str(r.get("model") or "") for r in records if r.get("model")})
        resolved_model = models[0] if len(models) == 1 else ",".join(models)

    return {
        "total": total,
        "non_exact_count": non_exact_count,
        "exact_match_count": total - non_exact_count,
        "mean_token_jaccard": jac_dist["mean"],
        "median_token_jaccard": jac_dist["median"],
        "p90_token_jaccard": jac_dist["p90"],
        "numbers_preserved_rate": num_dist["mean"],
        "mean_length_ratio": len_dist["mean"],
        "paraphrase_model": resolved_model or "unknown",
        "paraphrases_sha256": paraphrases_sha256,
    }


def _extract_choice_content(resp: dict[str, Any]) -> str:
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    msg = first.get("message")
    if isinstance(msg, dict) and msg.get("content") is not None:
        return str(msg["content"])
    if first.get("text") is not None:
        return str(first["text"])
    return ""


def generate_paraphrases(
    *,
    model: str,
    out_path: str | Path = DEFAULT_PARAPHRASES_OUTPUT_PATH,
    input_path: str | Path = DEFAULT_INPUT_PATH,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    seed: int = DEFAULT_SEED,
    facts_per_doc: int = DEFAULT_FACTS_PER_DOC,
    temperature: float = 0.2,
    max_tokens: int = 160,
    transport_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate single-sentence paraphrases for sampled public OOD target facts via local LLM."""
    if not model or not model.strip():
        raise ValueError("model must be a non-empty string")
    resolved_out = validate_output_path(out_path)
    validated_url = validate_gateway_url(gateway_url)

    docs_sections, input_sha256 = load_public_documents(input_path)
    _doc_ids, _doc_all_sents, _total_sents, doc_plans = sample_validation_plans(
        docs_sections,
        seed=seed,
        facts_per_doc=facts_per_doc,
    )

    caller = transport_fn or _post_local_chat_completion

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []
    retried_count = 0
    failed_count = 0
    fallback_count = 0

    for plan in doc_plans:
        doc_id = plan["doc_id"]
        for fact_id, orig_text in plan["target_facts_raw"]:
            paraphrase_text = ""
            retried = False
            fallback = False

            for attempt in range(2):
                if attempt == 0:
                    user_prompt = (
                        "Paraphrase this sentence faithfully in different wording:\n"
                        f"{orig_text}"
                    )
                    req_temp = temperature
                else:
                    retried = True
                    retried_count += 1
                    user_prompt = (
                        "Rewrite this sentence using substantially different wording and "
                        "phrasing while keeping every fact, number, and unit intact "
                        "(do not repeat the original wording):\n"
                        f"{orig_text}"
                    )
                    req_temp = min(0.5, max(temperature, 0.35))

                payload = {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": _PARAPHRASE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": req_temp,
                    "max_tokens": max_tokens,
                }
                try:
                    resp = caller(validated_url, payload)
                    candidate = _clean_paraphrase_response(_extract_choice_content(resp))
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise
                    candidate = ""
                except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError):
                    candidate = ""

                if candidate and not is_exact_match(orig_text, candidate):
                    paraphrase_text = candidate
                    break
                if candidate:
                    paraphrase_text = candidate

            if not paraphrase_text:
                failed_count += 1
                fallback_count += 1
                fallback = True
                paraphrase_text = orig_text

            exact = is_exact_match(orig_text, paraphrase_text)
            jacc = token_jaccard(orig_text, paraphrase_text)
            num_pres = number_preservation_rate(orig_text, paraphrase_text)
            len_ratio = round(
                len(paraphrase_text.split()) / max(1, len(orig_text.split())),
                6,
            )

            records.append(
                {
                    "doc_id": doc_id,
                    "fact_id": fact_id,
                    "paraphrase": paraphrase_text,
                    "token_jaccard": jacc,
                    "exact_match": exact,
                    "numbers_preserved": num_pres,
                    "length_ratio": len_ratio,
                    "model": model,
                    "retried": retried,
                    "fallback": fallback,
                }
            )

    paraphrases_sha256 = write_jsonl_atomic(resolved_out, records)
    elapsed_seconds = round(time.perf_counter() - t0, 4)

    stats = _summarize_paraphrase_records(
        records,
        paraphrases_sha256=paraphrases_sha256,
        paraphrase_model=model,
    )
    stats["retried_count"] = retried_count
    stats["failed_count"] = failed_count
    stats["fallback_count"] = fallback_count
    stats["input_sha256"] = input_sha256
    stats["elapsed_seconds"] = elapsed_seconds
    return stats


def load_paraphrases(
    path: str | Path,
) -> tuple[dict[tuple[str, str], dict[str, Any]], str]:
    """Load generated paraphrases JSONL keyed by (doc_id, fact_id)."""
    resolved = validate_input_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Paraphrases JSONL not found: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if not isinstance(rec, dict) or "doc_id" not in rec or "fact_id" not in rec:
            raise ValueError(f"Invalid paraphrase record at line {line_no}")
        key = (str(rec["doc_id"]), str(rec["fact_id"]))
        by_key[key] = rec
    return by_key, digest


def run_validation(
    *,
    input_path: str | Path = DEFAULT_INPUT_PATH,
    out_path: str | Path | None = None,
    paraphrases_path: str | Path | None = None,
    paraphrases_by_key: dict[tuple[str, str], dict[str, Any]] | None = None,
    seed: int = DEFAULT_SEED,
    facts_per_doc: int = DEFAULT_FACTS_PER_DOC,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    partial_similarity_threshold: float = DEFAULT_PARTIAL_SIMILARITY_THRESHOLD,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    partial_entailment_threshold: float = DEFAULT_PARTIAL_ENTAILMENT_THRESHOLD,
    sweep_thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
    embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    nli_fn: Callable[[str, str], EntailmentResult | float] | None = None,
) -> dict[str, Any]:
    """Run controlled public-OOD source-coverage validation and return counts-only metrics."""
    if out_path is not None:
        validate_output_path(out_path)

    paraphrases_sha256: str | None = None
    if paraphrases_path is not None:
        if paraphrases_by_key is not None:
            raise ValueError("Provide at most one of paraphrases_path or paraphrases_by_key")
        paraphrases_by_key, paraphrases_sha256 = load_paraphrases(paraphrases_path)

    has_paraphrases = paraphrases_by_key is not None

    docs_sections, input_sha256 = load_public_documents(input_path)
    eligible_doc_ids, doc_all_sents, total_draft_sentences, doc_plans = (
        sample_validation_plans(
            docs_sections,
            seed=seed,
            facts_per_doc=facts_per_doc,
        )
    )

    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}

    def _register_text(text: str) -> None:
        if text not in text_to_idx:
            text_to_idx[text] = len(unique_texts)
            unique_texts.append(text)

    for doc_id in eligible_doc_ids:
        for _sec_id, _s_idx, text in doc_all_sents[doc_id]:
            _register_text(text)

    matched_paraphrase_records: list[dict[str, Any]] = []
    if has_paraphrases:
        assert paraphrases_by_key is not None
        for plan in doc_plans:
            doc_id = plan["doc_id"]
            para_facts_raw: list[tuple[str, str]] = []
            for fid, orig_text in plan["target_facts_raw"]:
                key = (doc_id, fid)
                if key not in paraphrases_by_key:
                    raise ValueError(f"Missing paraphrase record for key {key!r}")
                rec = paraphrases_by_key[key]
                para_text = _normalize_sentence(str(rec.get("paraphrase") or ""))
                if not para_text:
                    raise ValueError(f"Empty paraphrase text for key {key!r}")
                _register_text(para_text)
                para_facts_raw.append((fid, para_text))

                # Normalize metrics if caller passed minimal dict via paraphrases_by_key.
                matched_paraphrase_records.append(
                    {
                        "doc_id": doc_id,
                        "fact_id": fid,
                        "token_jaccard": float(
                            rec["token_jaccard"]
                            if "token_jaccard" in rec
                            else token_jaccard(orig_text, para_text)
                        ),
                        "exact_match": bool(
                            rec["exact_match"]
                            if "exact_match" in rec
                            else is_exact_match(orig_text, para_text)
                        ),
                        "numbers_preserved": float(
                            rec["numbers_preserved"]
                            if "numbers_preserved" in rec
                            else number_preservation_rate(orig_text, para_text)
                        ),
                        "length_ratio": float(
                            rec["length_ratio"]
                            if "length_ratio" in rec
                            else round(
                                len(para_text.split()) / max(1, len(orig_text.split())), 6
                            )
                        ),
                        "model": str(rec.get("model") or "unknown"),
                    }
                )
            plan["paraphrased_facts_raw"] = para_facts_raw

    # Step 1: Embed all unique sentences (plus paraphrases if present) once.
    embed_device = "injected"
    embed_model_name = "injected"
    embed_meta: dict[str, Any] = {}
    if embed_fn is None:
        live_embed_fn, embed_meta = _make_live_bge_m3_embedder(BGE_M3_MODEL_ID)
        embed_device = str(embed_meta.get("device", "unknown"))
        embed_model_name = BGE_M3_MODEL_ID
    else:
        live_embed_fn = embed_fn

    t_embed0 = time.perf_counter()
    embedded_vectors = live_embed_fn(unique_texts)
    embed_seconds = time.perf_counter() - t_embed0
    if len(embedded_vectors) != len(unique_texts):
        raise ValueError(
            f"embed_fn returned {len(embedded_vectors)} vectors for {len(unique_texts)} texts"
        )
    vec_by_text: dict[str, tuple[float, ...]] = {
        text: tuple(float(x) for x in vec)
        for text, vec in zip(unique_texts, embedded_vectors)
    }

    # Release embedder reference before loading DeBERTa on GPU to avoid unnecessary VRAM overlap.
    peak_vram_embed = _current_peak_vram_mb()
    if embed_fn is None:
        embed_meta.clear()
        del live_embed_fn

    # Step 2: Prepare NLI scorer.
    nli_model_name = "injected"
    if nli_fn is None:
        raw_nli_fn, _nli_stats = _make_live_deberta_nli_fn(DEBERTA_NLI_MODEL_ID)
        nli_model_name = DEBERTA_NLI_MODEL_ID
    else:
        raw_nli_fn = nli_fn

    nli_calls = 0
    nli_seconds = 0.0

    def _timed_nli_fn(premise: str, hypothesis: str) -> EntailmentResult | float:
        nonlocal nli_calls, nli_seconds
        t0 = time.perf_counter()
        res = raw_nli_fn(premise, hypothesis)
        nli_seconds += time.perf_counter() - t0
        nli_calls += 1
        return res

    # Step 3: Evaluate all conditions across both modes (same-level sentence only, I2).
    modes = ("retrieval_only", "retrieval_plus_nli")
    conditions: tuple[str, ...] = (
        ("present_intact", "present_paraphrased", "omitted_section_drop", "omitted_cross_doc")
        if has_paraphrases
        else ("present_intact", "omitted_section_drop", "omitted_cross_doc")
    )

    records: dict[str, dict[str, list[dict[str, Any]]]] = {
        mode: {cond: [] for cond in conditions} for mode in modes
    }
    meta_by_mode_cond: dict[str, dict[str, dict[str, Any]]] = {
        mode: {} for mode in modes
    }

    retrieval_seconds = 0.0

    for plan in doc_plans:
        doc_id = plan["doc_id"]
        target_sec_id = plan["target_sec_id"]

        intact_units: list[DraftUnit] = []
        dropped_units: list[DraftUnit] = []
        for sec_id, s_idx, text in doc_all_sents[doc_id]:
            unit = DraftUnit(
                node_id=f"{doc_id}::{sec_id}:s{s_idx}",
                section_id=sec_id,
                text=text,
                vector=vec_by_text[text],
                level="sentence",
            )
            intact_units.append(unit)
            if sec_id != target_sec_id:
                dropped_units.append(unit)

        target_facts = [
            SourceFact(
                fact_id=fid,
                text=text,
                vector=vec_by_text[text],
                level="sentence",
                category="target_section",
                source_ref=doc_id,
            )
            for fid, text in plan["target_facts_raw"]
        ]
        cross_facts = [
            SourceFact(
                fact_id=fid,
                text=text,
                vector=vec_by_text[text],
                level="sentence",
                category="cross_doc",
                source_ref=doc_id,
            )
            for fid, text in plan["cross_facts_raw"]
        ]

        condition_inputs: list[tuple[str, list[SourceFact], list[DraftUnit]]] = [
            ("present_intact", target_facts, intact_units),
        ]
        if has_paraphrases:
            paraphrased_facts = [
                SourceFact(
                    fact_id=fid,
                    text=para_text,
                    vector=vec_by_text[para_text],
                    level="sentence",
                    category="target_section_paraphrased",
                    source_ref=doc_id,
                )
                for fid, para_text in plan["paraphrased_facts_raw"]
            ]
            condition_inputs.append(("present_paraphrased", paraphrased_facts, intact_units))
        condition_inputs.extend(
            [
                ("omitted_section_drop", target_facts, dropped_units),
                ("omitted_cross_doc", cross_facts, intact_units),
            ]
        )

        for cond_name, facts_list, units_list in condition_inputs:
            # Mode 1: retrieval_only (provisional)
            t_r0 = time.perf_counter()
            rep_ret = check_source_coverage(
                facts_list,
                units_list,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                partial_similarity_threshold=partial_similarity_threshold,
                entailment_fn=None,
            )
            retrieval_seconds += time.perf_counter() - t_r0
            meta_by_mode_cond["retrieval_only"][cond_name] = {
                "layer": rep_ret.layer,
                "method_ref": rep_ret.method_ref,
            }
            for item in rep_ret.items:
                records["retrieval_only"][cond_name].append(
                    {
                        "observation": item.observation,
                        "best_similarity": item.best_similarity,
                        "best_entailment": item.best_entailment,
                    }
                )

            # Mode 2: retrieval_plus_nli (confirmed)
            rep_nli = check_source_coverage(
                facts_list,
                units_list,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                partial_similarity_threshold=partial_similarity_threshold,
                entailment_fn=_timed_nli_fn,
                entailment_threshold=entailment_threshold,
                partial_entailment_threshold=partial_entailment_threshold,
            )
            meta_by_mode_cond["retrieval_plus_nli"][cond_name] = {
                "layer": rep_nli.layer,
                "method_ref": rep_nli.method_ref,
            }
            for item in rep_nli.items:
                records["retrieval_plus_nli"][cond_name].append(
                    {
                        "observation": item.observation,
                        "best_similarity": item.best_similarity,
                        "best_entailment": item.best_entailment,
                    }
                )

    peak_vram_after = _current_peak_vram_mb()
    vram_candidates = [v for v in (peak_vram_embed, peak_vram_after) if v is not None]
    peak_vram_mb = max(vram_candidates) if vram_candidates else None

    # Step 4: Aggregate counts-only metrics (zero raw text).
    conditions_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        conditions_summary[mode] = {}
        for cond in conditions:
            recs = records[mode][cond]
            sims = [float(r["best_similarity"]) for r in recs]
            ents = [
                float(r["best_entailment"])
                for r in recs
                if r["best_entailment"] is not None
            ]
            conditions_summary[mode][cond] = {
                "layer": meta_by_mode_cond[mode][cond]["layer"],
                "method_ref": meta_by_mode_cond[mode][cond]["method_ref"],
                "total_facts": len(recs),
                "addressed_count": sum(
                    1 for r in recs if r["observation"] == OBSERVATION_ADDRESSED
                ),
                "partial_count": sum(
                    1
                    for r in recs
                    if r["observation"] not in (OBSERVATION_ADDRESSED, OBSERVATION_UNADDRESSED)
                ),
                "unaddressed_count": sum(
                    1 for r in recs if r["observation"] == OBSERVATION_UNADDRESSED
                ),
                "best_similarity": summarize_distribution(sims),
                "best_entailment": summarize_distribution(ents) if ents else None,
            }

    def _compute_pair_separation(
        pres_recs: Sequence[dict[str, Any]],
        om_recs: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        pres_sims = [float(r["best_similarity"]) for r in pres_recs]
        om_sims = [float(r["best_similarity"]) for r in om_recs]
        pres_ents = [
            float(r["best_entailment"])
            for r in pres_recs
            if r["best_entailment"] is not None
        ]
        om_ents = [
            float(r["best_entailment"])
            for r in om_recs
            if r["best_entailment"] is not None
        ]
        return {
            "auroc_similarity": mann_whitney_auroc(pres_sims, om_sims),
            "auroc_entailment": (
                mann_whitney_auroc(pres_ents, om_ents)
                if pres_ents and om_ents
                else None
            ),
            "strict_unaddressed": binary_omission_metrics(
                [r["observation"] == OBSERVATION_UNADDRESSED for r in pres_recs],
                [r["observation"] == OBSERVATION_UNADDRESSED for r in om_recs],
            ),
            "non_addressed": binary_omission_metrics(
                [r["observation"] != OBSERVATION_ADDRESSED for r in pres_recs],
                [r["observation"] != OBSERVATION_ADDRESSED for r in om_recs],
            ),
        }

    separation_pairs: list[tuple[str, str, str]] = [
        ("present_vs_cross_doc", "present_intact", "omitted_cross_doc"),
        ("present_vs_section_drop", "present_intact", "omitted_section_drop"),
        ("present_intact_vs_omitted_cross_doc", "present_intact", "omitted_cross_doc"),
        ("present_intact_vs_omitted_section_drop", "present_intact", "omitted_section_drop"),
    ]
    if has_paraphrases:
        separation_pairs.extend(
            [
                (
                    "present_paraphrased_vs_omitted_cross_doc",
                    "present_paraphrased",
                    "omitted_cross_doc",
                ),
                (
                    "present_paraphrased_vs_omitted_section_drop",
                    "present_paraphrased",
                    "omitted_section_drop",
                ),
            ]
        )

    separation_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        separation_summary[mode] = {}
        for pair_name, pres_cond, om_cond in separation_pairs:
            separation_summary[mode][pair_name] = _compute_pair_separation(
                records[mode][pres_cond],
                records[mode][om_cond],
            )

    # Threshold sensitivity sweep directly from recorded floats (no extra GPU calls).
    sim_by_cond = {
        cond: [float(r["best_similarity"]) for r in records["retrieval_only"][cond]]
        for cond in conditions
    }
    ent_by_cond = {
        cond: [
            float(r["best_entailment"])
            for r in records["retrieval_plus_nli"][cond]
            if r["best_entailment"] is not None
        ]
        for cond in conditions
    }

    sweep_summary: dict[str, dict[str, Any]] = {"similarity": {}, "entailment": {}}
    for pair_name, pres_cond, om_cond in separation_pairs:
        sweep_summary["similarity"][pair_name] = threshold_sweep(
            sim_by_cond[pres_cond], sim_by_cond[om_cond], sweep_thresholds
        )
        sweep_summary["entailment"][pair_name] = threshold_sweep(
            ent_by_cond[pres_cond], ent_by_cond[om_cond], sweep_thresholds
        )

    summary: dict[str, Any] = {
        "basis": (
            "public_ood_llm_paraphrased_synthetic_perturbation_provisional"
            if has_paraphrases
            else "public_ood_synthetic_perturbation_provisional"
        ),
        "expert_count": 0,
        "flag_name": DEFAULT_SOURCE_COVERAGE_FLAG,
        "flag_default_enabled": DEFAULT_SOURCE_COVERAGE_ENABLED,
        "config": {
            "seed": seed,
            "facts_per_doc": facts_per_doc,
            "top_k": top_k,
            "similarity_threshold": similarity_threshold,
            "partial_similarity_threshold": partial_similarity_threshold,
            "entailment_threshold": entailment_threshold,
            "partial_entailment_threshold": partial_entailment_threshold,
            "sweep_thresholds": [float(t) for t in sweep_thresholds],
        },
        "runtime": {
            "docs_evaluated": len(eligible_doc_ids),
            "total_draft_sentences": total_draft_sentences,
            "unique_sentences_embedded": len(unique_texts),
            "total_facts_per_condition": len(records["retrieval_only"]["present_intact"]),
            "embed_seconds": round(embed_seconds, 4),
            "retrieval_seconds": round(retrieval_seconds, 4),
            "nli_seconds": round(nli_seconds, 4),
            "nli_calls": nli_calls,
            "peak_vram_mb": peak_vram_mb,
            "device": embed_device,
            "embed_model": embed_model_name,
            "nli_model": nli_model_name,
            "input_sha256": input_sha256,
        },
        "conditions": conditions_summary,
        "separation": separation_summary,
        "threshold_sweep": sweep_summary,
    }
    if has_paraphrases:
        summary["paraphrase_stats"] = _summarize_paraphrase_records(
            matched_paraphrase_records,
            paraphrases_sha256=paraphrases_sha256,
        )

    if out_path is not None:
        write_json_atomic(out_path, summary)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    import sys  # noqa: PLC0415

    args_list = list(sys.argv[1:] if argv is None else argv)

    if args_list and args_list[0] == "paraphrase":
        p_parser = argparse.ArgumentParser(
            prog="analysis.validate_source_coverage paraphrase",
            description="Generate single-sentence paraphrases for sampled public OOD facts via local LLM",
        )
        p_parser.add_argument("--model", required=True, help="Local llama-swap model id ($GQ_MODEL)")
        p_parser.add_argument(
            "--out",
            type=Path,
            default=DEFAULT_PARAPHRASES_OUTPUT_PATH,
            help="Output JSONL path (must be under output/ or temp dir)",
        )
        p_parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
        p_parser.add_argument("--gateway-url", default=DEFAULT_GATEWAY_URL)
        p_parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
        p_parser.add_argument("--facts-per-doc", type=int, default=DEFAULT_FACTS_PER_DOC)
        p_args = p_parser.parse_args(args_list[1:])
        stats = generate_paraphrases(
            model=p_args.model,
            out_path=p_args.out,
            input_path=p_args.input,
            gateway_url=p_args.gateway_url,
            seed=p_args.seed,
            facts_per_doc=p_args.facts_per_doc,
        )
        print(json.dumps(stats, indent=2, sort_keys=True))
        return 0

    parser = argparse.ArgumentParser(
        description="D-192 Priority 3 offline public-OOD source-coverage GPU validation"
    )
    parser.add_argument(
        "--generate-paraphrases",
        action="store_true",
        help="Generate paraphrases via local llama-swap instead of running validation",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Local llama-swap model id ($GQ_MODEL), required with --generate-paraphrases",
    )
    parser.add_argument(
        "--gateway-url",
        default=DEFAULT_GATEWAY_URL,
        help="Local llama-swap OpenAI-compatible base URL (non-local URLs refused)",
    )
    parser.add_argument(
        "--paraphrases",
        type=Path,
        default=None,
        help="Optional paraphrases JSONL path to enable 4-condition validation",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to public OOD-01 JSONL (must not contain test_half or private)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path (summary JSON or paraphrases JSONL; must be under output/ or temp dir)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--facts-per-doc", type=int, default=DEFAULT_FACTS_PER_DOC)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--similarity-threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD
    )
    parser.add_argument(
        "--partial-similarity-threshold",
        type=float,
        default=DEFAULT_PARTIAL_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--entailment-threshold", type=float, default=DEFAULT_ENTAILMENT_THRESHOLD
    )
    parser.add_argument(
        "--partial-entailment-threshold",
        type=float,
        default=DEFAULT_PARTIAL_ENTAILMENT_THRESHOLD,
    )
    args = parser.parse_args(args_list)

    if args.generate_paraphrases:
        if not args.model:
            parser.error("--model is required when --generate-paraphrases is set")
        stats = generate_paraphrases(
            model=args.model,
            out_path=args.out or DEFAULT_PARAPHRASES_OUTPUT_PATH,
            input_path=args.input,
            gateway_url=args.gateway_url,
            seed=args.seed,
            facts_per_doc=args.facts_per_doc,
        )
        print(json.dumps(stats, indent=2, sort_keys=True))
        return 0

    summary = run_validation(
        input_path=args.input,
        out_path=args.out or DEFAULT_OUTPUT_PATH,
        paraphrases_path=args.paraphrases,
        seed=args.seed,
        facts_per_doc=args.facts_per_doc,
        top_k=args.top_k,
        similarity_threshold=args.similarity_threshold,
        partial_similarity_threshold=args.partial_similarity_threshold,
        entailment_threshold=args.entailment_threshold,
        partial_entailment_threshold=args.partial_entailment_threshold,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
