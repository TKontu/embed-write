"""Live public-OOD meaning-preservation pilot (R313/A774, G-08 / VF-02..08 / SP-03 / GE-04).

Exercises the existing offline meaning-preservation and proposal-filtering stack
(``service.meaning_check``, ``service.support_check``, ``service.verify_panel``,
``service.proposal_filter``, ``analysis.entailment``, ``generation.llm_client``)
end-to-end on public open-license OOD-01 sentences
(``/work/embed-write/output/moves/mv136-r313/public.jsonl``, zero private corpus
text, zero ``test_half``, ``$0.00`` USD) using local models under ``gq`` leases.

Subcommands::

    python -m analysis.live_meaning_pilot generate  --model "$GQ_MODEL" --out OUT
    python -m analysis.live_meaning_pilot score-nli --out OUT
    python -m analysis.live_meaning_pilot score-llm --model "$GQ_MODEL" --out OUT

Invariants enforced:

- **I5 (expert decides):** reporting only; never auto-applies candidates.
- **I6 (gated capabilities default off):** ``G-08`` remains unpassed/default-OFF;
  never creates or modifies ``experiments/results/G-08.md``. Explicitly verifies
  ``meaning_axis_entry(..., require_gate=True)`` returns ``status="not_available"``
  with ``0`` ``entailment_fn`` calls and ``filter_candidates`` hides ``0``
  candidates when ``G-08`` is not passed.
- **I8 (no aggregate score):** keeps verification axes strictly separate; no
  combined/aggregate quality score across axes (``scripts/lint_no_aggregate.py`` clean).
- **I9 (offline, zero top-level ML imports):** top-level imports are restricted to
  Python stdlib and local project modules. ``torch`` and ``transformers`` are
  lazily imported strictly inside the GPU scoring helper with
  ``local_files_only=True``. Gateway URLs are restricted to local loopback or the
  local LAN llama-swap gateway with proxies and redirects disabled.
- **Privacy & Basis:** public open-license OOD-01 only; rejects ``test_half`` /
  ``private`` inputs and tracked repo output paths; writes ``0o600`` atomic files;
  counts-only ``summary.json`` with zero raw text; all metrics explicitly labeled
  **LLM-built / public-OOD provisional (expert_count=0, $0.00 USD, not a G-08
  gate verdict)**.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
import urllib.parse
import urllib.request

from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
    llm_entailment_checker,
)
from analysis.signal_gates import DEFAULT_RESULTS_DIR
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.meaning_check import (
    MEANING_AXIS,
    check_meaning_preservation,
    meaning_axis_entry,
)
from service.proposal_filter import filter_candidates
from service.support_check import extract_support, support_diff
from service.verify_panel import build_panel

DEFAULT_INPUT_PATH = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/g08-meaning-pilot-r313")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEBERTA_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_SEED = 313774
DEFAULT_NUM_DOCS = 40
DEFAULT_PER_DOC = 2
DEFAULT_LLM_PER_CONDITION = 10
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.35, 0.50, 0.60, 0.70, 0.80, 0.90)

PROVISIONAL_BASIS = (
    "LLM-built / public-OOD provisional "
    "(expert_count=0, $0.00 USD, not a G-08 gate verdict)"
)

COND_PRESERVED = "preserved_paraphrase"
COND_ALTERED = "altered_meaning"
COND_UNRELATED = "unrelated_same_doc"
COND_NUMBER = "number_perturbed"
ALL_CONDITIONS: tuple[str, ...] = (
    COND_PRESERVED,
    COND_ALTERED,
    COND_UNRELATED,
    COND_NUMBER,
)
LLM_SPOTCHECK_CONDITIONS: tuple[str, ...] = (
    COND_PRESERVED,
    COND_ALTERED,
    COND_UNRELATED,
)

_FORBIDDEN_INPUT_TOKENS = ("test_half", "private")
_ALLOWED_LOCAL_GATEWAY_HOSTS = frozenset({"localhost", "192.168.0.94"})
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z]+")
_NUMBER_SPAN_RE = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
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
    """Refuse input paths containing forbidden private or test_half tokens."""
    raw_str = str(path).lower()
    resolved = Path(path).resolve(strict=False)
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
    """Validate that a local LLM gateway URL targets localhost, loopback, or LAN gateway."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Refused gateway URL with unsupported scheme {parsed.scheme!r}: {url}"
        )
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


def _make_local_llm_client(
    gateway_url: str,
    model: str,
    *,
    timeout_s: float = 180.0,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> LLMClient:
    """Build a GE-04 LLMClient bound to a validated local gateway (no proxy/redirects)."""
    base = validate_gateway_url(gateway_url)
    if transport is not None:
        return LLMClient(base, model, allow_remote=True, transport=transport)

    api_key = _read_local_gateway_api_key()
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )

    def _local_transport(request: urllib.request.Request) -> Any:
        if api_key:
            request.add_header("Authorization", f"Bearer {api_key}")
        return opener.open(request, timeout=timeout_s)

    return LLMClient(base, model, allow_remote=True, transport=_local_transport)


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
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return _write_bytes_atomic(path, data)


def write_jsonl_atomic(path: str | Path, records: Sequence[dict[str, Any]]) -> str:
    lines = [json.dumps(rec, sort_keys=True) for rec in records]
    data = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return _write_bytes_atomic(path, data)


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def _split_sentences(text: str) -> list[str]:
    cleaned = _normalize_sentence(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def _has_numeric_support(text: str) -> bool:
    return any(tok.startswith("num:") for tok in extract_support(text))


def _is_substantive_sentence(text: str) -> bool:
    if len(text) < 40 or len(text) > 420:
        return False
    words = _WORD_RE.findall(text)
    return len(words) >= 8


def load_public_documents(
    input_path: str | Path,
) -> tuple[dict[str, list[tuple[str, list[str]]]], str]:
    """Load public open-license OOD-01 documents grouped by doc -> [(section_id, sents)]."""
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


@dataclass(frozen=True)
class SampledSentence:
    source_id: str
    doc_id: str
    section_id: str
    text: str
    has_numeric_support: bool


def sample_source_sentences(
    docs_sections: dict[str, list[tuple[str, list[str]]]],
    *,
    num_docs: int = DEFAULT_NUM_DOCS,
    per_doc: int = DEFAULT_PER_DOC,
    seed: int = DEFAULT_SEED,
) -> list[SampledSentence]:
    """Deterministically sample ``per_doc`` substantive sentences across ``num_docs`` docs.

    Prioritizes at least one numeric sentence per document (when present) so
    ``VF-03`` literal support preservation and ``number_perturbed`` are well covered.
    """
    rng = random.Random(seed)
    eligible_docs: list[str] = []
    doc_candidates: dict[str, list[tuple[str, str]]] = {}
    for doc_id in sorted(docs_sections.keys()):
        seen_lower: set[str] = set()
        cands: list[tuple[str, str]] = []
        for section_id, sents in docs_sections[doc_id]:
            for sent in sents:
                if not _is_substantive_sentence(sent):
                    continue
                low = sent.lower()
                if low in seen_lower:
                    continue
                seen_lower.add(low)
                cands.append((section_id, sent))
        if len(cands) >= per_doc + 1:
            eligible_docs.append(doc_id)
            doc_candidates[doc_id] = cands

    if not eligible_docs:
        raise ValueError("No eligible documents found with enough substantive sentences")

    chosen_docs = list(eligible_docs)
    if len(chosen_docs) > num_docs:
        chosen_docs = sorted(rng.sample(chosen_docs, num_docs))

    sampled: list[SampledSentence] = []
    for doc_id in chosen_docs:
        cands = list(doc_candidates[doc_id])
        numeric = [c for c in cands if _has_numeric_support(c[1])]
        non_numeric = [c for c in cands if not _has_numeric_support(c[1])]
        rng.shuffle(numeric)
        rng.shuffle(non_numeric)

        picked: list[tuple[str, str]] = []
        if numeric:
            picked.append(numeric.pop(0))
        remaining_pool = non_numeric + numeric
        rng.shuffle(remaining_pool)
        while len(picked) < per_doc and remaining_pool:
            picked.append(remaining_pool.pop(0))

        for idx, (sec_id, text) in enumerate(picked):
            sampled.append(
                SampledSentence(
                    source_id=f"{doc_id}::s{idx}",
                    doc_id=doc_id,
                    section_id=sec_id,
                    text=text,
                    has_numeric_support=_has_numeric_support(text),
                )
            )
    return sampled


def _pick_unrelated_same_doc(
    docs_sections: dict[str, list[tuple[str, list[str]]]],
    source: SampledSentence,
    rng: random.Random,
) -> str:
    """Pick a distinct substantive sentence from the same document (preferring another section)."""
    other_sec: list[str] = []
    same_sec: list[str] = []
    src_low = source.text.lower()
    for sec_id, sents in docs_sections[source.doc_id]:
        for sent in sents:
            if sent.lower() == src_low or not _is_substantive_sentence(sent):
                continue
            if sec_id != source.section_id:
                other_sec.append(sent)
            else:
                same_sec.append(sent)
    pool = other_sec if other_sec else same_sec
    if not pool:
        raise ValueError(f"No distinct same-doc sentence available for {source.source_id}")
    return rng.choice(pool)


def perturb_first_number(text: str) -> str | None:
    """Deterministically perturb a numeric literal so ``VF-03`` detects a support mismatch.

    Returns ``None`` if ``text`` has no numeric support tokens under ``VF-03``.
    """
    if not _has_numeric_support(text):
        return None
    for match in _NUMBER_SPAN_RE.finditer(text):
        whole_str, frac_str = match.group(1), match.group(2) or ""
        raw_clean = whole_str.replace(",", "")
        try:
            val = float(raw_clean + frac_str)
        except ValueError:
            continue
        if frac_str:
            decimals = len(frac_str) - 1
            new_val = val + 5.0 if val < 50.0 else max(0.1, val * 0.5)
            replacement = f"{new_val:.{decimals}f}"
        else:
            ival = int(raw_clean)
            if 1900 <= ival <= 2100:
                new_ival = ival - 9
            elif ival == 0:
                new_ival = 17
            elif ival <= 50:
                new_ival = ival * 2 + 7
            else:
                new_ival = max(1, int(round(ival * 0.5)) - 3)
            replacement = f"{new_ival:,}" if "," in whole_str else str(new_ival)
        candidate = text[: match.start()] + replacement + text[match.end() :]
        if candidate != text and not support_diff(text, candidate).preserved:
            return candidate
    return None


def render_paraphrase_prompt(sentence: str) -> str:
    return (
        "Rewrite the following scientific sentence as a single faithful paraphrase using "
        "different wording and sentence structure. Preserve all factual claims, polarity, "
        "scope, numbers, and units exactly. Output ONLY the single rewritten sentence "
        "with no preamble, quotes, labels, or explanation.\n\n"
        f"Sentence:\n{sentence}"
    )


def render_altered_meaning_prompt(sentence: str) -> str:
    return (
        "Produce a single fluent meaning-altering edit of the following scientific sentence. "
        "Keep natural scholarly prose on the same topic, but clearly alter the meaning by "
        "reversing polarity, inverting causal direction, changing scope, or contradicting a "
        "key factual claim. Output ONLY the single edited sentence with no preamble, quotes, "
        "labels, or explanation.\n\n"
        f"Sentence:\n{sentence}"
    )


def clean_single_sentence_response(raw: str) -> str:
    """Extract a clean single sentence from an LLM response."""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return ""
    text = _normalize_sentence(lines[0])
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = _normalize_sentence(text[1:-1])
    return text


def generate_pairs(
    *,
    input_path: str | Path = DEFAULT_INPUT_PATH,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    model: str,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    num_docs: int = DEFAULT_NUM_DOCS,
    per_doc: int = DEFAULT_PER_DOC,
    seed: int = DEFAULT_SEED,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Generate controlled public-OOD evaluation pairs and write ``pairs.jsonl`` (0o600)."""
    out_path = validate_output_path(out_dir)
    docs_sections, input_sha256 = load_public_documents(input_path)
    sources = sample_source_sentences(
        docs_sections, num_docs=num_docs, per_doc=per_doc, seed=seed
    )
    client = _make_local_llm_client(gateway_url, model, transport=transport)
    sampling_det = SamplingParams(seed=seed, temperature=0.0, top_p=1.0, max_tokens=512)
    sampling_retry = SamplingParams(seed=seed + 1, temperature=0.3, top_p=0.95, max_tokens=512)
    rng = random.Random(seed + 101)

    pairs: list[dict[str, Any]] = []
    counts_by_condition: dict[str, int] = {c: 0 for c in ALL_CONDITIONS}
    verbatim_paraphrases = 0
    generation_errors = 0
    t0 = time.perf_counter()

    for idx, src in enumerate(sources):
        # 1. preserved_paraphrase
        para = ""
        try:
            raw_para = client.complete(render_paraphrase_prompt(src.text), sampling_det)
            para = clean_single_sentence_response(raw_para)
            if para.lower() == src.text.lower():
                raw_retry = client.complete(render_paraphrase_prompt(src.text), sampling_retry)
                cand_retry = clean_single_sentence_response(raw_retry)
                if cand_retry:
                    para = cand_retry
        except Exception:
            generation_errors += 1
        if para:
            if para.lower() == src.text.lower():
                verbatim_paraphrases += 1
            pairs.append(
                {
                    "pair_id": f"{src.source_id}::{COND_PRESERVED}",
                    "source_id": src.source_id,
                    "doc_id": src.doc_id,
                    "section_id": src.section_id,
                    "condition": COND_PRESERVED,
                    "meaning_preserved_expected": True,
                    "has_numeric_support": src.has_numeric_support,
                    "original": src.text,
                    "candidate": para,
                }
            )
            counts_by_condition[COND_PRESERVED] += 1

        # 2. altered_meaning
        altered = ""
        try:
            raw_alt = client.complete(render_altered_meaning_prompt(src.text), sampling_det)
            altered = clean_single_sentence_response(raw_alt)
        except Exception:
            generation_errors += 1
        if altered:
            pairs.append(
                {
                    "pair_id": f"{src.source_id}::{COND_ALTERED}",
                    "source_id": src.source_id,
                    "doc_id": src.doc_id,
                    "section_id": src.section_id,
                    "condition": COND_ALTERED,
                    "meaning_preserved_expected": False,
                    "has_numeric_support": src.has_numeric_support,
                    "original": src.text,
                    "candidate": altered,
                }
            )
            counts_by_condition[COND_ALTERED] += 1

        # 3. unrelated_same_doc
        unrelated = _pick_unrelated_same_doc(docs_sections, src, rng)
        pairs.append(
            {
                "pair_id": f"{src.source_id}::{COND_UNRELATED}",
                "source_id": src.source_id,
                "doc_id": src.doc_id,
                "section_id": src.section_id,
                "condition": COND_UNRELATED,
                "meaning_preserved_expected": False,
                "has_numeric_support": src.has_numeric_support,
                "original": src.text,
                "candidate": unrelated,
            }
        )
        counts_by_condition[COND_UNRELATED] += 1

        # 4. number_perturbed (deterministic VF-03 perturbation on numeric sentences)
        perturbed = perturb_first_number(src.text)
        if perturbed is not None:
            pairs.append(
                {
                    "pair_id": f"{src.source_id}::{COND_NUMBER}",
                    "source_id": src.source_id,
                    "doc_id": src.doc_id,
                    "section_id": src.section_id,
                    "condition": COND_NUMBER,
                    "meaning_preserved_expected": False,
                    "has_numeric_support": True,
                    "original": src.text,
                    "candidate": perturbed,
                }
            )
            counts_by_condition[COND_NUMBER] += 1

        if (idx + 1) % 20 == 0:
            print(
                f"[generate] processed {idx + 1}/{len(sources)} sources "
                f"({len(pairs)} pairs so far)",
                flush=True,
            )

    elapsed_s = round(time.perf_counter() - t0, 3)
    pairs_path = out_path / "pairs.jsonl"
    pairs_sha256 = write_jsonl_atomic(pairs_path, pairs)

    summary = {
        "stage": "generate",
        "basis": PROVISIONAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g08_verdict": "not_a_gate_verdict",
        "model": model,
        "seed": seed,
        "input_sha256": input_sha256,
        "pairs_sha256": pairs_sha256,
        "doc_count": len({s.doc_id for s in sources}),
        "source_sentence_count": len(sources),
        "numeric_source_sentence_count": sum(1 for s in sources if s.has_numeric_support),
        "total_pairs": len(pairs),
        "counts_by_condition": counts_by_condition,
        "verbatim_paraphrases": verbatim_paraphrases,
        "generation_errors": generation_errors,
        "elapsed_s": elapsed_s,
    }
    write_json_atomic(out_path / "generate_summary.json", summary)
    return summary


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


def _summarize_values(values: Sequence[float]) -> dict[str, float | int | None]:
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": None, "median": None, "p10": None, "p90": None, "p95": None}
    svals = sorted(float(v) for v in values)
    return {
        "count": n,
        "mean": round(math.fsum(svals) / n, 6),
        "median": round(_percentile(svals, 0.50), 6),
        "p10": round(_percentile(svals, 0.10), 6),
        "p90": round(_percentile(svals, 0.90), 6),
        "p95": round(_percentile(svals, 0.95), 6),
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
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_group = sum(label for _, label in combined[idx:end])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end
    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 6)


def _cohen_kappa(labels_a: Sequence[bool], labels_b: Sequence[bool]) -> float | None:
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return None
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / n
    p_a_true = sum(1 for a in labels_a if a) / n
    p_b_true = sum(1 for b in labels_b if b) / n
    p_e = p_a_true * p_b_true + (1.0 - p_a_true) * (1.0 - p_b_true)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if agree == n else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 6)


def _pearson_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 2 or n != len(ys):
        return None
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    num = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = math.sqrt(math.fsum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(math.fsum((y - my) ** 2 for y in ys))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return round(num / (den_x * den_y), 6)


def _resolve_local_model_path(model_id: str) -> str:
    """Resolve a HuggingFace repo ID to its locally cached snapshot directory if present."""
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


def _build_gpu_nli_scorer(
    model_id: str = DEBERTA_NLI_MODEL_ID,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Lazy-import torch & transformers offline scorer strictly inside GPU helper (I9)."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    resolved = _resolve_local_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        resolved, local_files_only=True
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    model.eval()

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

    stats: dict[str, Any] = {"device": device, "calls": 0, "elapsed_s": 0.0}

    def _score(premise: str, hypothesis: str) -> EntailmentResult:
        t0 = time.perf_counter()
        enc = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc).logits[0].float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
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
        stats["calls"] += 1
        stats["elapsed_s"] += time.perf_counter() - t0
        return EntailmentResult(
            label=label,
            entailment_prob=p_ent,
            neutral_prob=p_neu,
            contradiction_prob=p_con,
            rationale="",
        )

    return _score, stats


def _peak_vram_mib() -> float | None:
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def _verify_i6_default_off(sample_original: str, sample_candidate: str) -> dict[str, Any]:
    """Verify I6: G-08 is unpassed/default-OFF, 0 entailment calls, 0 hidden candidates."""
    calls = 0

    def _sentinel(premise: str, hypothesis: str) -> EntailmentResult:
        nonlocal calls
        calls += 1
        return EntailmentResult(LABEL_ENTAILS, 0.99, 0.005, 0.005, "sentinel")

    entry = meaning_axis_entry(
        sample_original,
        sample_candidate,
        entailment_fn=_sentinel,
        results_dir=DEFAULT_RESULTS_DIR,
        require_gate=True,
    )
    panel = build_panel(
        sample_original,
        sample_candidate,
        axis_entries={MEANING_AXIS: entry},
    )
    filtered = filter_candidates(
        [sample_candidate],
        [panel],
        threshold=0.50,
        results_dir=DEFAULT_RESULTS_DIR,
    )
    verified = (
        entry.status == "not_available"
        and calls == 0
        and filtered.gate_active is False
        and filtered.hidden_count == 0
    )
    return {
        "meaning_axis_status": entry.status,
        "entailment_fn_calls": calls,
        "filter_gate_active": filtered.gate_active,
        "filter_hidden_count": filtered.hidden_count,
        "verified": verified,
    }


def _load_pairs_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Pairs JSONL not found: {path}")
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"Pairs JSONL is empty: {path}")
    return records


def score_nli(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    model_id: str = DEBERTA_NLI_MODEL_ID,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    entailment_fn: Callable[[str, str], EntailmentResult] | None = None,
) -> dict[str, Any]:
    """Score pairs with RTX 3090 Bidirectional DeBERTa-NLI + VF-02/VF-03/VF-07/VF-08."""
    out_path = validate_output_path(out_dir)
    pairs = _load_pairs_jsonl(out_path / "pairs.jsonl")

    i6_check = _verify_i6_default_off(pairs[0]["original"], pairs[0]["candidate"])

    if entailment_fn is None:
        scorer, scorer_stats = _build_gpu_nli_scorer(model_id)
    else:
        scorer = entailment_fn
        scorer_stats = {"device": "injected", "calls": 0, "elapsed_s": 0.0}

    t_start = time.perf_counter()
    scored_rows: list[dict[str, Any]] = []
    panels: list[Any] = []
    candidates_text: list[str] = []

    for rec in pairs:
        orig = str(rec["original"])
        cand = str(rec["candidate"])
        t0 = time.perf_counter()
        meaning_entry = meaning_axis_entry(
            orig,
            cand,
            entailment_fn=scorer,
            require_gate=False,
        )
        pair_ms = (time.perf_counter() - t0) * 1000.0

        panel = build_panel(orig, cand, axis_entries={MEANING_AXIS: meaning_entry})
        panels.append(panel)
        candidates_text.append(cand)

        m_val = meaning_entry.value or {}
        sup_val = panel.entry("Support preserved").value or {}
        len_val = panel.entry("Length delta").value or {}
        has_support_tokens = len(extract_support(orig)) > 0

        scored_rows.append(
            {
                "pair_id": rec["pair_id"],
                "source_id": rec["source_id"],
                "doc_id": rec["doc_id"],
                "condition": rec["condition"],
                "meaning_preserved_expected": bool(rec["meaning_preserved_expected"]),
                "entailment": round(float(m_val["entailment"]), 6),
                "preserved": bool(m_val["preserved"]),
                "contradicted": bool(m_val["contradicted"]),
                "forward_entailment": round(float(m_val["forward"]["entailment_prob"]), 6),
                "backward_entailment": round(float(m_val["backward"]["entailment_prob"]), 6),
                "vf03_has_support_tokens": has_support_tokens,
                "vf03_support_preserved": bool(sup_val["preserved"]),
                "vf06_word_ratio": round(float(len_val.get("word_ratio", 1.0)), 6),
                "pair_latency_ms": round(pair_ms, 3),
            }
        )

    total_s = round(time.perf_counter() - t_start, 3)
    peak_vram = _peak_vram_mib() if entailment_fn is None else None

    # Per-condition metrics
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored_rows:
        by_cond[str(row["condition"])].append(row)

    per_condition: dict[str, dict[str, Any]] = {}
    vf03_mismatch_by_cond: dict[str, float | None] = {}
    for cond in ALL_CONDITIONS:
        rows = by_cond.get(cond, [])
        n = len(rows)
        if n == 0:
            per_condition[cond] = {"count": 0}
            vf03_mismatch_by_cond[cond] = None
            continue
        sup_rows = [r for r in rows if r["vf03_has_support_tokens"]]
        sup_mismatch = (
            round(sum(1 for r in sup_rows if not r["vf03_support_preserved"]) / len(sup_rows), 6)
            if sup_rows
            else None
        )
        vf03_mismatch_by_cond[cond] = sup_mismatch
        per_condition[cond] = {
            "count": n,
            "preserved_rate": round(sum(1 for r in rows if r["preserved"]) / n, 6),
            "contradicted_rate": round(sum(1 for r in rows if r["contradicted"]) / n, 6),
            "entailment": _summarize_values([r["entailment"] for r in rows]),
            "forward_entailment": _summarize_values([r["forward_entailment"] for r in rows]),
            "backward_entailment": _summarize_values([r["backward_entailment"] for r in rows]),
            "vf03_has_support_tokens_count": len(sup_rows),
            "vf03_support_mismatch_rate": sup_mismatch,
            "vf06_word_ratio_median": _summarize_values([r["vf06_word_ratio"] for r in rows])[
                "median"
            ],
            "pair_latency_ms": _summarize_values([r["pair_latency_ms"] for r in rows]),
        }

    pos_vals = [r["entailment"] for r in by_cond.get(COND_PRESERVED, [])]
    neg_all = [r["entailment"] for r in scored_rows if not r["meaning_preserved_expected"]]
    auroc = {
        "preserved_vs_all_negatives": mann_whitney_auroc(pos_vals, neg_all),
        "preserved_vs_altered_meaning": mann_whitney_auroc(
            pos_vals, [r["entailment"] for r in by_cond.get(COND_ALTERED, [])]
        ),
        "preserved_vs_unrelated_same_doc": mann_whitney_auroc(
            pos_vals, [r["entailment"] for r in by_cond.get(COND_UNRELATED, [])]
        ),
        "preserved_vs_number_perturbed": mann_whitney_auroc(
            pos_vals, [r["entailment"] for r in by_cond.get(COND_NUMBER, [])]
        ),
    }

    # Counterfactual VF-08 threshold sweep using a temp dir (never touches experiments/results/G-08.md)
    threshold_sweep: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_results:
        tmp_dir = Path(tmp_results)
        (tmp_dir / "G-08.md").write_text("## Verdict\npassed\n", encoding="utf-8")
        for thr in thresholds:
            filtered = filter_candidates(
                candidates_text,
                panels,
                threshold=float(thr),
                results_dir=tmp_dir,
            )
            hidden_indices = {item.index for item in filtered.hidden}
            tp = fp = tn = fn = 0
            cond_hidden: dict[str, int] = defaultdict(int)
            for idx, row in enumerate(scored_rows):
                is_hidden = idx in hidden_indices
                if is_hidden:
                    cond_hidden[str(row["condition"])] += 1
                expected_preserved = bool(row["meaning_preserved_expected"])
                if not expected_preserved and is_hidden:
                    tp += 1
                elif not expected_preserved and not is_hidden:
                    fn += 1
                elif expected_preserved and is_hidden:
                    fp += 1
                else:
                    tn += 1

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (
                2.0 * precision * recall / (precision + recall)
                if (precision + recall) > 0.0
                else 0.0
            )
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            bal_acc = 0.5 * (recall + specificity)

            def _rate(cond_name: str) -> float | None:
                denom = len(by_cond.get(cond_name, []))
                return round(cond_hidden[cond_name] / denom, 6) if denom > 0 else None

            threshold_sweep.append(
                {
                    "threshold": float(thr),
                    "f1": round(f1, 6),
                    "balanced_accuracy": round(bal_acc, 6),
                    "precision": round(precision, 6),
                    "recall": round(recall, 6),
                    "paraphrase_false_hide_rate": _rate(COND_PRESERVED),
                    "altered_meaning_detection_rate": _rate(COND_ALTERED),
                    "unrelated_same_doc_detection_rate": _rate(COND_UNRELATED),
                    "number_perturbed_detection_rate": _rate(COND_NUMBER),
                    "all_negative_detection_rate": round(recall, 6),
                    "total_hidden_count": filtered.hidden_count,
                }
            )

    nli_scores_sha256 = write_jsonl_atomic(out_path / "nli_scores.jsonl", scored_rows)

    all_latencies = [r["pair_latency_ms"] for r in scored_rows]
    summary = {
        "stage": "score_nli",
        "basis": PROVISIONAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g08_verdict": "not_a_gate_verdict",
        "model_id": model_id,
        "device": scorer_stats.get("device", "unknown"),
        "peak_vram_mib": peak_vram,
        "total_pairs": len(scored_rows),
        "nli_scores_sha256": nli_scores_sha256,
        "i6_default_off_check": i6_check,
        "per_condition": per_condition,
        "auroc": auroc,
        "threshold_sweep": threshold_sweep,
        "vf03_summary": {
            "pairs_with_support_tokens": sum(
                1 for r in scored_rows if r["vf03_has_support_tokens"]
            ),
            "mismatch_rate_by_condition": vf03_mismatch_by_cond,
            "number_perturbed_mismatch_rate": vf03_mismatch_by_cond.get(COND_NUMBER),
        },
        "latency_ms": {
            **_summarize_values(all_latencies),
            "total_s": total_s,
        },
    }
    write_json_atomic(out_path / "summary.json", summary)
    return summary


def select_stratified_subset(
    pairs: Sequence[dict[str, Any]],
    *,
    conditions: Sequence[str] = LLM_SPOTCHECK_CONDITIONS,
    per_condition: int = DEFAULT_LLM_PER_CONDITION,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Deterministically select a stratified subset across the requested conditions."""
    rng = random.Random(seed)
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pairs:
        by_cond[str(rec["condition"])].append(rec)
    chosen: list[dict[str, Any]] = []
    for cond in conditions:
        pool = sorted(by_cond.get(cond, []), key=lambda r: str(r["pair_id"]))
        if len(pool) <= per_condition:
            chosen.extend(pool)
        else:
            picked = rng.sample(pool, per_condition)
            picked.sort(key=lambda r: str(r["pair_id"]))
            chosen.extend(picked)
    return chosen


def score_llm(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    model: str,
    gateway_url: str = DEFAULT_GATEWAY_URL,
    per_condition: int = DEFAULT_LLM_PER_CONDITION,
    seed: int = DEFAULT_SEED,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Run SP-03 llm_entailment_checker via VF-02 on a 30-pair stratified subset."""
    out_path = validate_output_path(out_dir)
    pairs = _load_pairs_jsonl(out_path / "pairs.jsonl")
    subset = select_stratified_subset(
        pairs,
        conditions=LLM_SPOTCHECK_CONDITIONS,
        per_condition=per_condition,
        seed=seed,
    )

    nli_by_id: dict[str, dict[str, Any]] = {}
    nli_scores_path = out_path / "nli_scores.jsonl"
    if nli_scores_path.is_file():
        for line in nli_scores_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                nli_by_id[str(row["pair_id"])] = row

    client = _make_local_llm_client(gateway_url, model, transport=transport)
    sampling = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=512)
    checker = llm_entailment_checker(client, sampling=sampling)

    t_start = time.perf_counter()
    llm_rows: list[dict[str, Any]] = []
    parse_errors = 0

    for idx, rec in enumerate(subset):
        t0 = time.perf_counter()
        try:
            bi = check_meaning_preservation(
                str(rec["original"]),
                str(rec["candidate"]),
                entailment_fn=checker,
            )
            pair_ms = (time.perf_counter() - t0) * 1000.0
            llm_rows.append(
                {
                    "pair_id": rec["pair_id"],
                    "condition": rec["condition"],
                    "meaning_preserved_expected": bool(rec["meaning_preserved_expected"]),
                    "status": "ok",
                    "entailment": round(float(bi.entailment), 6),
                    "preserved": bool(bi.preserved),
                    "contradicted": bool(bi.contradicted),
                    "forward_entailment": round(float(bi.forward.entailment_prob), 6),
                    "backward_entailment": round(float(bi.backward.entailment_prob), 6),
                    "pair_latency_ms": round(pair_ms, 3),
                }
            )
        except ValueError:
            pair_ms = (time.perf_counter() - t0) * 1000.0
            parse_errors += 1
            llm_rows.append(
                {
                    "pair_id": rec["pair_id"],
                    "condition": rec["condition"],
                    "meaning_preserved_expected": bool(rec["meaning_preserved_expected"]),
                    "status": "parse_error",
                    "entailment": None,
                    "preserved": None,
                    "contradicted": None,
                    "pair_latency_ms": round(pair_ms, 3),
                }
            )
        if (idx + 1) % 10 == 0:
            print(
                f"[score-llm] processed {idx + 1}/{len(subset)} pairs "
                f"(parse_errors={parse_errors})",
                flush=True,
            )

    total_s = round(time.perf_counter() - t_start, 3)
    ok_rows = [r for r in llm_rows if r["status"] == "ok"]

    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ok_rows:
        by_cond[str(row["condition"])].append(row)

    per_condition_llm: dict[str, dict[str, Any]] = {}
    for cond in LLM_SPOTCHECK_CONDITIONS:
        rows = by_cond.get(cond, [])
        n = len(rows)
        if n == 0:
            per_condition_llm[cond] = {"count": 0}
            continue
        per_condition_llm[cond] = {
            "count": n,
            "preserved_rate": round(sum(1 for r in rows if r["preserved"]) / n, 6),
            "contradicted_rate": round(sum(1 for r in rows if r["contradicted"]) / n, 6),
            "entailment": _summarize_values([float(r["entailment"]) for r in rows]),
            "pair_latency_ms": _summarize_values([float(r["pair_latency_ms"]) for r in rows]),
        }

    pos_vals = [float(r["entailment"]) for r in by_cond.get(COND_PRESERVED, [])]
    neg_all = [float(r["entailment"]) for r in ok_rows if not r["meaning_preserved_expected"]]
    llm_auroc = {
        "preserved_vs_all_negatives": mann_whitney_auroc(pos_vals, neg_all),
        "preserved_vs_altered_meaning": mann_whitney_auroc(
            pos_vals, [float(r["entailment"]) for r in by_cond.get(COND_ALTERED, [])]
        ),
        "preserved_vs_unrelated_same_doc": mann_whitney_auroc(
            pos_vals, [float(r["entailment"]) for r in by_cond.get(COND_UNRELATED, [])]
        ),
    }

    # Agreement against DeBERTa-NLI on the exact same subset
    matched_llm: list[dict[str, Any]] = []
    matched_nli: list[dict[str, Any]] = []
    for row in ok_rows:
        nli_row = nli_by_id.get(str(row["pair_id"]))
        if nli_row is not None:
            matched_llm.append(row)
            matched_nli.append(nli_row)

    agreement: dict[str, Any] = {"matched_pairs": len(matched_llm)}
    if matched_llm:
        llm_pres = [bool(r["preserved"]) for r in matched_llm]
        nli_pres = [bool(r["preserved"]) for r in matched_nli]
        llm_ent = [float(r["entailment"]) for r in matched_llm]
        nli_ent = [float(r["entailment"]) for r in matched_nli]
        llm_t50 = [v >= 0.50 for v in llm_ent]
        nli_t50 = [v >= 0.50 for v in nli_ent]
        llm_t60 = [v >= 0.60 for v in llm_ent]
        nli_t60 = [v >= 0.60 for v in nli_ent]
        n_m = len(matched_llm)
        nli_sub_pos = [
            float(r["entailment"]) for r in matched_nli if r["condition"] == COND_PRESERVED
        ]
        nli_sub_neg = [
            float(r["entailment"]) for r in matched_nli if not r["meaning_preserved_expected"]
        ]
        llm_med_ms = _summarize_values([float(r["pair_latency_ms"]) for r in matched_llm])[
            "median"
        ]
        nli_med_ms = _summarize_values([float(r["pair_latency_ms"]) for r in matched_nli])[
            "median"
        ]
        latency_ratio = (
            round(float(llm_med_ms) / float(nli_med_ms), 2)
            if llm_med_ms and nli_med_ms and float(nli_med_ms) > 0.0
            else None
        )
        agreement.update(
            {
                "preserved_agreement_rate": round(
                    sum(1 for a, b in zip(llm_pres, nli_pres) if a == b) / n_m, 6
                ),
                "preserved_cohen_kappa": _cohen_kappa(llm_pres, nli_pres),
                "threshold_050_agreement_rate": round(
                    sum(1 for a, b in zip(llm_t50, nli_t50) if a == b) / n_m, 6
                ),
                "threshold_060_agreement_rate": round(
                    sum(1 for a, b in zip(llm_t60, nli_t60) if a == b) / n_m, 6
                ),
                "entailment_pearson_r": _pearson_corr(llm_ent, nli_ent),
                "nli_subset_auroc_preserved_vs_neg": mann_whitney_auroc(
                    nli_sub_pos, nli_sub_neg
                ),
                "llm_median_ms": llm_med_ms,
                "nli_median_ms": nli_med_ms,
                "latency_ratio_llm_over_nli": latency_ratio,
            }
        )

    llm_scores_sha256 = write_jsonl_atomic(out_path / "llm_spotcheck_scores.jsonl", llm_rows)

    llm_summary = {
        "stage": "score_llm",
        "basis": PROVISIONAL_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "g08_verdict": "not_a_gate_verdict",
        "model": model,
        "seed": seed,
        "subset_size": len(subset),
        "ok_count": len(ok_rows),
        "parse_errors": parse_errors,
        "llm_scores_sha256": llm_scores_sha256,
        "per_condition": per_condition_llm,
        "auroc": llm_auroc,
        "agreement_vs_nli": agreement,
        "latency_ms": {
            **_summarize_values([float(r["pair_latency_ms"]) for r in llm_rows]),
            "total_s": total_s,
        },
    }
    write_json_atomic(out_path / "llm_spotcheck_summary.json", llm_summary)

    # Also merge into summary.json if it exists
    summary_path = out_path / "summary.json"
    if summary_path.is_file():
        merged = json.loads(summary_path.read_text(encoding="utf-8"))
        merged["llm_spotcheck"] = llm_summary
        write_json_atomic(summary_path, merged)
    else:
        write_json_atomic(summary_path, {"llm_spotcheck": llm_summary})

    return llm_summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Live public-OOD meaning-preservation pilot (G-08 / VF-02..08 / SP-03)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate controlled public-OOD pairs via local LLM.")
    p_gen.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    p_gen.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_gen.add_argument("--model", type=str, required=True)
    p_gen.add_argument(
        "--gateway-url",
        type=str,
        default=os.environ.get("LLAMASWAP_URL", DEFAULT_GATEWAY_URL),
    )
    p_gen.add_argument("--num-docs", type=int, default=DEFAULT_NUM_DOCS)
    p_gen.add_argument("--per-doc", type=int, default=DEFAULT_PER_DOC)
    p_gen.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_nli = sub.add_parser("score-nli", help="Score pairs with RTX 3090 Bidirectional DeBERTa-NLI.")
    p_nli.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_nli.add_argument("--model-id", type=str, default=DEBERTA_NLI_MODEL_ID)

    p_llm = sub.add_parser("score-llm", help="Spot-check 30 pairs with SP-03 LLM entailment.")
    p_llm.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    p_llm.add_argument("--model", type=str, required=True)
    p_llm.add_argument(
        "--gateway-url",
        type=str,
        default=os.environ.get("LLAMASWAP_URL", DEFAULT_GATEWAY_URL),
    )
    p_llm.add_argument("--per-condition", type=int, default=DEFAULT_LLM_PER_CONDITION)
    p_llm.add_argument("--seed", type=int, default=DEFAULT_SEED)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "generate":
        res = generate_pairs(
            input_path=args.input,
            out_dir=args.out,
            model=args.model,
            gateway_url=args.gateway_url,
            num_docs=args.num_docs,
            per_doc=args.per_doc,
            seed=args.seed,
        )
    elif args.command == "score-nli":
        res = score_nli(out_dir=args.out, model_id=args.model_id)
    elif args.command == "score-llm":
        res = score_llm(
            out_dir=args.out,
            model=args.model,
            gateway_url=args.gateway_url,
            per_condition=args.per_condition,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown command: {args.command}")
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
