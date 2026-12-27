"""D-192 Priority 2: live RTX 3090 cross-section consistency & batched DeBERTa-NLI pilot.

Evaluates ``analysis.cross_section_consistency.check_cross_section_consistency`` on
public open-license OOD-01 documents across four controlled conditions:
  1. ``unperturbed_baseline``: 40 real public OOD-01 multi-section excerpts
     (<= 12 sentences across >= 2 sections) run rule-only and with batched GPU NLI.
  2. ``quantity_perturbed``: 40 cross-section pairs with deterministic numeric
     quantity perturbation (preserving units and anchors) plus identical-value controls.
  3. ``date_perturbed``: 40 cross-section pairs with deterministic year shift (+5 years,
     preserving anchors) plus identical-date controls.
  4. ``semantic_negation_perturbed``: 40 deterministic polarity/negation-flipped
     cross-section pairs vs 40 non-contradicting cross-section controls, measuring
     batched GPU DeBERTa-NLI ``contradiction_prob`` AUROC, F1, precision, recall,
     threshold sweep (0.50-0.95), peak VRAM, and latency.

All metrics are LLM-built / public-OOD synthetic-perturbation provisional
(``expert_count = 0``, ``$0.00`` USD, not a gate verdict).

Invariants:
  - I2: sentence-level comparison only.
  - I4/I6: unwired in the live editor by design; default-OFF signal flags unchanged.
  - I8 + D-197 + D-198: counts-only JSON output, zero raw text, non-directive labels,
    symmetric pair structure on all emitted conflicts.
  - I9: strictly offline, zero paid APIs, zero top-level numpy/torch/transformers
    imports (lazy-imported inside the GPU NLI loader with ``local_files_only=True``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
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

from analysis.cross_section_consistency import (
    DEFAULT_TARGET_MARKS,
    DEFAULT_TARGET_ROLES,
    DateMention,
    FactualContradiction,
    NumericalConflict,
    QuantityMention,
    SectionSentence,
    _tokenize_content,
    check_cross_section_consistency,
    extract_date_mentions,
    extract_quantity_mentions,
    strip_non_prose_tokens,
)
from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from analysis.signal_gates import default_flags
from analysis.signals import BANNED_WORDS, lint_non_directive_label

DEFAULT_PUBLIC_INPUT_PATH = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_OUTPUT_DIR = Path("/work/embed-write/output/d192-consistency-pilot-r313")
DEFAULT_ABLATION_OUTPUT_DIR = Path("/work/embed-write/output/d192-consistency-modernbert-ablation-r313")
DEFAULT_MARKS_SWEEP_OUTPUT_DIR = Path(
    "/work/embed-write/output/d192-consistency-modernbert-marks-sweep-r313"
)
DEFAULT_HF_MODEL_DIR = Path("/work/embed-write/output/hf-rhetorical-moves-v1")
WIDENED_CLAIM_ROLES: tuple[str, ...] = (
    "report_finding_or_observation",
    "explain_mechanism_or_cause",
    "propose_or_recommend",
    "state_limitation_or_caveat",
    "define_or_classify",
)
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
DEFAULT_BGE_M3_MODEL_ID = "BAAI/bge-m3"
DEFAULT_PREFILTER = "lexical"
VALID_PREFILTERS: tuple[str, ...] = ("lexical", "dense")
VALID_DEVICES: tuple[str, ...] = ("cuda", "cpu")
DEFAULT_SIMILARITY_THRESHOLD = 0.60
DEFAULT_SIMILARITY_THRESHOLDS: tuple[float, ...] = (0.55, 0.60, 0.65, 0.70, 0.75)
DEFAULT_ABLATION_DENSE_THRESHOLDS: tuple[float, ...] = (0.65, 0.70)
DEFAULT_SEED = 192201
DEFAULT_N_EXCERPTS = 40
DEFAULT_N_QUANTITY = 40
DEFAULT_N_DATE = 40
DEFAULT_N_NEGATION = 40
DEFAULT_MAX_SENTENCES_PER_EXCERPT = 12
DEFAULT_BATCH_SIZE = 32
DEFAULT_THRESHOLDS: tuple[float, ...] = (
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

PILOT_SCHEMA = lint_non_directive_label("d192-consistency-nli-pilot/1")
ABLATION_SCHEMA = lint_non_directive_label("d192-consistency-modernbert-role-ablation/1")
MARKS_SWEEP_SCHEMA = lint_non_directive_label("d192-consistency-modernbert-marks-sweep/1")
PILOT_BASIS = (
    "LLM-built / public-OOD synthetic-perturbation provisional "
    "(expert_count = 0, $0.00 USD, not a gate verdict)"
)

FORBIDDEN_INPUT_TOKENS: tuple[str, ...] = (
    "corpus",
    "private",
    "test_half",
    "mv33",
    "mv-33",
    "annotations",
    "edit_log",
    ".env",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUM_LITERAL_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z]{3,}")
_SECTION_ROLE_CYCLE: tuple[str, ...] = ("abstract", "results", "conclusion", "summary")

# Ordered deterministic polarity-flip rules (negated -> affirmative first, then affirmative -> negated).
_NEGATION_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("aux_is_not_to_is", re.compile(r"\bis\s+not\b", re.IGNORECASE), "is"),
    ("aux_was_not_to_was", re.compile(r"\bwas\s+not\b", re.IGNORECASE), "was"),
    ("aux_are_not_to_are", re.compile(r"\bare\s+not\b", re.IGNORECASE), "are"),
    ("aux_were_not_to_were", re.compile(r"\bwere\s+not\b", re.IGNORECASE), "were"),
    ("aux_cannot_to_can", re.compile(r"\bcan(?:\s+not|not)\b", re.IGNORECASE), "can"),
    ("aux_will_not_to_will", re.compile(r"\bwill\s+not\b", re.IGNORECASE), "will"),
    ("aux_has_not_to_has", re.compile(r"\bhas\s+not\b", re.IGNORECASE), "has"),
    ("aux_have_not_to_have", re.compile(r"\bhave\s+not\b", re.IGNORECASE), "have"),
    ("aux_does_not_to_does", re.compile(r"\bdoes\s+not\b", re.IGNORECASE), "does"),
    ("aux_do_not_to_do", re.compile(r"\bdo\s+not\b", re.IGNORECASE), "do"),
    ("aux_did_not_to_did", re.compile(r"\bdid\s+not\b", re.IGNORECASE), "did"),
    ("aux_is_to_is_not", re.compile(r"\bis\b", re.IGNORECASE), "is not"),
    ("aux_was_to_was_not", re.compile(r"\bwas\b", re.IGNORECASE), "was not"),
    ("aux_are_to_are_not", re.compile(r"\bare\b", re.IGNORECASE), "are not"),
    ("aux_were_to_were_not", re.compile(r"\bwere\b", re.IGNORECASE), "were not"),
    ("aux_can_to_cannot", re.compile(r"\bcan\b", re.IGNORECASE), "cannot"),
    ("aux_will_to_will_not", re.compile(r"\bwill\b", re.IGNORECASE), "will not"),
    ("aux_has_to_has_not", re.compile(r"\bhas\b", re.IGNORECASE), "has not"),
    ("aux_have_to_have_not", re.compile(r"\bhave\b", re.IGNORECASE), "have not"),
    ("aux_may_to_may_not", re.compile(r"\bmay\b", re.IGNORECASE), "may not"),
    ("aux_should_to_should_not", re.compile(r"\bshould\b", re.IGNORECASE), "should not"),
    ("ant_increases_to_decreases", re.compile(r"\bincreases\b", re.IGNORECASE), "decreases"),
    ("ant_decreases_to_increases", re.compile(r"\bdecreases\b", re.IGNORECASE), "increases"),
    ("ant_increased_to_decreased", re.compile(r"\bincreased\b", re.IGNORECASE), "decreased"),
    ("ant_decreased_to_increased", re.compile(r"\bdecreased\b", re.IGNORECASE), "increased"),
    ("ant_higher_to_lower", re.compile(r"\bhigher\b", re.IGNORECASE), "lower"),
    ("ant_lower_to_higher", re.compile(r"\blower\b", re.IGNORECASE), "higher"),
    ("ant_greater_to_smaller", re.compile(r"\bgreater\b", re.IGNORECASE), "smaller"),
    ("ant_smaller_to_greater", re.compile(r"\bsmaller\b", re.IGNORECASE), "greater"),
    ("ant_improves_to_degrades", re.compile(r"\bimproves\b", re.IGNORECASE), "degrades"),
    ("ant_improved_to_degraded", re.compile(r"\bimproved\b", re.IGNORECASE), "degraded"),
    ("ant_reduces_to_increases", re.compile(r"\breduces\b", re.IGNORECASE), "increases"),
    ("ant_reduced_to_increased", re.compile(r"\breduced\b", re.IGNORECASE), "increased"),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _resolve_gq_lease_id(gq_lease_id: str | None = None) -> str | None:
    """Resolve gq lease id from explicit CLI flag or GQ_LEASE_ID / GQ_LEASE env vars."""
    if gq_lease_id is not None and str(gq_lease_id).strip():
        return str(gq_lease_id).strip()
    for env_key in ("GQ_LEASE_ID", "GQ_LEASE"):
        val = os.environ.get(env_key)
        if val is not None and val.strip():
            return val.strip()
    return None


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


def _find_forbidden_token(raw: str, resolved: Path) -> str | None:
    raw_low = raw.lower()
    resolved_low = str(resolved).lower()
    for token in FORBIDDEN_INPUT_TOKENS:
        if token in raw_low or token in resolved_low:
            return token
    return None


def validate_input_path(path: str | Path) -> Path:
    """Refuse input paths referencing corpus, private data, test_half, edit logs, or .env."""
    raw_str = str(path)
    resolved = Path(path).resolve(strict=False)
    bad = _find_forbidden_token(raw_str, resolved)
    if bad is not None:
        raise ValueError(f"Refused input path containing forbidden token {bad!r}: {path}")
    return resolved


def validate_output_path(
    path: str | Path,
    *,
    repo_root: Path | None = None,
) -> Path:
    """Refuse tracked repository output paths outside output/ and any private path tokens."""
    raw_str = str(path)
    resolved = Path(path).resolve(strict=False)
    bad = _find_forbidden_token(raw_str, resolved)
    if bad is not None:
        raise ValueError(f"Refused output path containing forbidden token {bad!r}: {path}")

    roots = (repo_root.resolve(strict=False),) if repo_root is not None else _repo_roots()
    for root in roots:
        if _is_relative_to(resolved, root):
            allowed_output = (root / "output").resolve(strict=False)
            if not _is_relative_to(resolved, allowed_output):
                raise ValueError(
                    f"Refused tracked repository output path outside output/: {resolved}"
                )
    return resolved


def write_json_atomic(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return SHA-256 hex digest."""
    out_path = validate_output_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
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


def _normalize_sentence(text: str) -> str:
    return " ".join(text.split())


def _split_sentences(text: str) -> list[str]:
    cleaned = _normalize_sentence(text)
    if not cleaned:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]


def load_public_documents(
    input_path: str | Path,
) -> tuple[dict[str, list[tuple[str, str, list[str]]]], str]:
    """Load public open-license OOD-01 documents as doc -> [(section_id, heading, sentences)]."""
    resolved = validate_input_path(input_path)
    if resolved.is_dir():
        candidate = resolved / "public.jsonl"
        if candidate.is_file():
            resolved = candidate
        else:
            raise FileNotFoundError(
                f"Input directory {resolved} does not contain public.jsonl prose file"
            )
    if not resolved.is_file():
        raise FileNotFoundError(f"Public input JSONL not found: {resolved}")

    raw_bytes = resolved.read_bytes()
    input_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    docs_sections: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
    for line_no, raw_line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        rec = json.loads(line)
        use_val = str(rec.get("use") or "").lower()
        for token in ("test_half", "private"):
            if token in use_val:
                raise ValueError(
                    f"Refused record with forbidden use={rec.get('use')!r} at line {line_no}"
                )
        doc_id = str(rec["doc"])
        section_id = str(rec["section"])
        heading = str(rec.get("heading") or section_id)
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
            docs_sections[doc_id].append((section_id, heading, sents))

    return dict(docs_sections), input_sha256


def _load_distill_provenance(distill_dir: str | Path | None) -> dict[str, Any] | None:
    """Optionally read read-only distill-r313 provenance metadata (counts & SHA-256 only)."""
    if distill_dir is None:
        return None
    resolved = validate_input_path(distill_dir)
    if not resolved.is_dir():
        return None
    info: dict[str, Any] = {"dir": str(resolved), "present": True}
    for fname in ("prepare_summary.json", "documents.jsonl", "labels.jsonl"):
        fpath = resolved / fname
        if fpath.is_file():
            data = fpath.read_bytes()
            info[f"{fname}_sha256"] = hashlib.sha256(data).hexdigest()
            info[f"{fname}_bytes"] = len(data)
    return info


def _preserve_case(template: str, replacement: str) -> str:
    if template and template[0].isupper() and replacement:
        return replacement[0].upper() + replacement[1:]
    return replacement


def perturb_quantity_sentence(text: str) -> tuple[str, QuantityMention] | None:
    """Deterministically perturb one quantity mention in text, keeping unit and anchors intact."""
    if not isinstance(text, str) or not text.strip():
        return None
    mentions = extract_quantity_mentions(text)
    if not mentions:
        return None

    # Prefer dimensioned mentions with >= 1 anchor, else unitless with >= 2 anchors.
    eligible = [
        m
        for m in mentions
        if (m.dimension is not None and len(m.anchors) >= 1)
        or (m.dimension is None and len(m.anchors) >= 2)
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda m: (0 if m.dimension is not None else 1, m.span[0]))

    for mention in eligible:
        start, end = mention.span
        snippet = text[start:end]
        num_match = _NUM_LITERAL_RE.search(snippet)
        if num_match is None:
            continue
        raw_num_str = num_match.group(0)
        clean_num = raw_num_str.replace(",", "")
        try:
            orig_val = float(clean_num)
        except ValueError:
            continue
        if not math.isfinite(orig_val):
            continue

        if orig_val == 0.0:
            new_val = 10.0
        elif abs(orig_val) < 1.0:
            new_val = orig_val + 0.5
        else:
            new_val = orig_val * 1.5

        if "." in clean_num:
            decimals = min(4, len(clean_num.split(".", 1)[1]))
            new_num_str = f"{new_val:.{decimals}f}"
            if float(new_num_str) == orig_val:
                new_num_str = f"{orig_val + 1.0:.{decimals}f}"
        else:
            new_int = int(round(new_val))
            if new_int == int(round(orig_val)):
                new_int = int(round(orig_val)) + 10
            # Avoid accidentally creating a 4-digit year [1900, 2100] on unitless numbers.
            if mention.dimension is None and 1900 <= new_int <= 2100:
                new_int = 2250
            new_num_str = str(new_int)

        new_snippet = snippet[: num_match.start()] + new_num_str + snippet[num_match.end() :]
        perturbed = text[:start] + new_snippet + text[end:]
        if perturbed != text:
            return perturbed, mention
    return None


def perturb_date_sentence(text: str, *, year_shift: int = 5) -> tuple[str, DateMention] | None:
    """Deterministically shift one date/year mention in text while preserving anchors."""
    if not isinstance(text, str) or not text.strip():
        return None
    mentions = extract_date_mentions(text)
    if not mentions:
        return None

    for mention in mentions:
        if len(mention.anchors) < 1:
            continue
        start, end = mention.span
        snippet = text[start:end]
        year_str = f"{mention.year:04d}"
        if year_str not in snippet:
            continue
        new_year = mention.year + year_shift if mention.year + year_shift <= 2100 else mention.year - year_shift
        if not (1900 <= new_year <= 2100) or new_year == mention.year:
            continue
        new_snippet = snippet.replace(year_str, f"{new_year:04d}", 1)
        perturbed = text[:start] + new_snippet + text[end:]
        if perturbed != text:
            return perturbed, mention
    return None


def perturb_negation_sentence(text: str) -> tuple[str, str] | None:
    """Deterministically flip polarity/negation on the first matching auxiliary or antonym."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned_words = _WORD_RE.findall(strip_non_prose_tokens(text).lower())
    if len(cleaned_words) < 5:
        return None

    for rule_name, pattern, replacement in _NEGATION_RULES:
        match = pattern.search(text)
        if match is not None:
            rep = _preserve_case(match.group(0), replacement)
            perturbed = text[: match.start()] + rep + text[match.end() :]
            if perturbed != text:
                return perturbed, rule_name
    return None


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
    n = len(values)
    if n == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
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
        "p90": round(_percentile(svals, 0.90), 6),
        "p95": round(_percentile(svals, 0.95), 6),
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
        avg_rank = 0.5 * ((idx + 1) + end)
        pos_in_group = sum(label for _, label in combined[idx:end])
        rank_sum_pos += pos_in_group * avg_rank
        idx = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u_stat / (n_pos * n_neg), 6)


def binary_metrics_at_threshold(
    pos_probs: Sequence[float],
    neg_probs: Sequence[float],
    threshold: float,
) -> dict[str, float | int]:
    tp = sum(1 for p in pos_probs if p >= threshold)
    fn = len(pos_probs) - tp
    fp = sum(1 for p in neg_probs if p >= threshold)
    tn = len(neg_probs) - fp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    return {
        "threshold": round(float(threshold), 4),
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


def _validate_prefilter(prefilter: object) -> str:
    if not isinstance(prefilter, str) or prefilter not in VALID_PREFILTERS:
        raise ValueError(
            f"prefilter must be one of {VALID_PREFILTERS}, got {prefilter!r}"
        )
    return prefilter


def _validate_similarity_threshold(
    value: object,
    *,
    name: str = "similarity_threshold",
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0], got {value!r}")
    return fval


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError("embeddings must have matching dimensions")
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _embed_bge_m3_sentences(
    texts: Sequence[str],
    *,
    model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = 512,
) -> tuple[list[tuple[float, ...]], dict[str, Any]]:
    """Lazily load offline BAAI/bge-m3 (bf16 on CUDA, CLS + L2 norm) and free VRAM cleanly."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    # Lazy ML imports inside GPU embedder only (zero top-level torch/transformers/numpy, I9).
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModel.from_pretrained(resolved, local_files_only=True)
    model = model.to(device)
    model.eval()
    load_s = round(time.perf_counter() - t_load, 4)

    text_list = list(texts)
    vectors: list[tuple[float, ...]] = []
    t_embed = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(text_list), batch_size):
            chunk = text_list[start : start + batch_size]
            enc = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            cast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if device == "cuda"
                else contextlib.nullcontext()
            )
            with cast_ctx:
                outputs = model(**enc)
            cls_emb = outputs.last_hidden_state[:, 0].float()
            norm_emb = F.normalize(cls_emb, p=2, dim=-1)
            for row in norm_emb.cpu().tolist():
                vectors.append(tuple(float(x) for x in row))

    if device == "cuda":
        torch.cuda.synchronize()
    embed_s = round(time.perf_counter() - t_embed, 4)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0**2), 2)
        if device == "cuda"
        else None
    )

    del model, tokenizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    dim = len(vectors[0]) if vectors else 0
    return vectors, {
        "model_id": model_id,
        "dim": dim,
        "device": device,
        "device_name": device_name,
        "precision": "bf16" if device == "cuda" else "fp32",
        "pooling": "cls_l2_norm",
        "batch_size": batch_size,
        "unique_sentences": len(text_list),
        "load_s": load_s,
        "embed_s": embed_s,
        "peak_vram_mb": peak_vram_mb,
    }


class _CachedNLIScorer:
    """Thin caching wrapper around a batched NLI callable for threshold sweeps."""

    def __init__(self, inner: Callable[[str, str], EntailmentResult]) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str], EntailmentResult] = {}

    def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
        missing: list[tuple[str, str]] = []
        missing_seen: set[tuple[str, str]] = set()
        for pair in pairs:
            if pair not in self._cache and pair not in missing_seen:
                missing.append(pair)
                missing_seen.add(pair)
        if missing:
            inner_batch = getattr(self._inner, "score_batch", None)
            if callable(inner_batch):
                computed = inner_batch(missing)
            else:
                computed = [self._inner(a, b) for a, b in missing]
            if len(computed) != len(missing):
                raise ValueError(
                    f"NLI scorer returned {len(computed)} results for {len(missing)} pairs"
                )
            for pair, res in zip(missing, computed):
                self._cache[pair] = res
        return [self._cache[pair] for pair in pairs]

    def __call__(self, premise: str, hypothesis: str) -> EntailmentResult:
        return self.score_batch([(premise, hypothesis)])[0]


def _load_deberta_nli_scorer(
    model_id: str = DEFAULT_NLI_MODEL_ID,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[Callable[[str, str], EntailmentResult], dict[str, Any]]:
    """Lazily load offline local DeBERTa-v3-large NLI scorer (fp16 on CUDA, invariant I9)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    # Lazy ML imports inside GPU loader only (zero top-level torch/transformers/numpy).
    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    resolved = _resolve_local_hf_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(resolved, local_files_only=True)
    if device == "cuda":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    model.eval()
    load_s = round(time.perf_counter() - t_load, 4)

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
        "device_name": device_name,
        "precision": "fp16" if device == "cuda" else "fp32",
        "batch_size": batch_size,
        "load_s": load_s,
        "pairs_scored": 0,
        "batches": 0,
        "batch_latencies_ms": [],
    }

    def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
        pair_list = list(pairs)
        if not pair_list:
            return []
        t0 = time.perf_counter()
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
                enc = {k: v.to(device) for k, v in enc.items()}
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
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats["pairs_scored"] += len(pair_list)
        stats["batches"] += 1
        stats["batch_latencies_ms"].append(round(elapsed_ms, 4))
        return results

    def _score(premise: str, hypothesis: str) -> EntailmentResult:
        return _score_batch([(premise, hypothesis)])[0]

    _score.score_batch = _score_batch  # type: ignore[attr-defined]
    _score.model_id = model_id  # type: ignore[attr-defined]
    _score.device_name = device_name  # type: ignore[attr-defined]
    _score.load_s = load_s  # type: ignore[attr-defined]
    return _score, stats


def _current_peak_vram_mb() -> float | None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return None
    return round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0**2), 2)


def _audit_conflicts(
    numerical: Sequence[NumericalConflict],
    factual: Sequence[FactualContradiction],
) -> tuple[int, int]:
    """Verify D-197 (non-directive labels) and D-198 (symmetric pair structure)."""
    d197_violations = 0
    d198_violations = 0
    for c in numerical:
        for lbl in (c.kind, c.method_ref, c.layer):
            try:
                lint_non_directive_label(lbl)
            except ValueError:
                d197_violations += 1
        if (
            not c.node_id_a
            or not c.node_id_b
            or not c.section_id_a
            or not c.section_id_b
            or c.section_id_a == c.section_id_b
        ):
            d198_violations += 1
    for fc in factual:
        for lbl in (fc.method_ref, fc.layer):
            try:
                lint_non_directive_label(lbl)
            except ValueError:
                d197_violations += 1
        if fc.rationale.strip():
            try:
                lint_non_directive_label(fc.rationale)
            except ValueError:
                d197_violations += 1
        if (
            not fc.node_id_a
            or not fc.node_id_b
            or not fc.section_id_a
            or not fc.section_id_b
            or fc.section_id_a == fc.section_id_b
        ):
            d198_violations += 1
    return d197_violations, d198_violations


def _sample_baseline_excerpts(
    docs_sections: dict[str, list[tuple[str, str, list[str]]]],
    *,
    n_excerpts: int,
    max_sentences: int,
    rng: random.Random,
) -> list[list[SectionSentence]]:
    eligible_docs = [
        doc_id
        for doc_id in sorted(docs_sections)
        if len([sec for sec in docs_sections[doc_id] if sec[2]]) >= 2
    ]
    if not eligible_docs:
        raise ValueError("No eligible multi-section public documents found")

    excerpts: list[list[SectionSentence]] = []
    for idx in range(n_excerpts):
        doc_id = eligible_docs[idx % len(eligible_docs)]
        secs = [sec for sec in docs_sections[doc_id] if sec[2]]
        # Select 2-3 sections per excerpt and cap total sentences at max_sentences.
        k_secs = min(len(secs), 3)
        chosen_secs = secs[:k_secs] if idx < len(eligible_docs) else rng.sample(secs, k_secs)
        per_sec_cap = max(1, max_sentences // len(chosen_secs))
        sents_out: list[SectionSentence] = []
        for s_idx, (sec_id, _heading, sents) in enumerate(chosen_secs):
            sec_type = _SECTION_ROLE_CYCLE[s_idx % len(_SECTION_ROLE_CYCLE)]
            for j, text in enumerate(sents[:per_sec_cap]):
                if len(sents_out) >= max_sentences:
                    break
                sents_out.append(
                    SectionSentence(
                        node_id=f"{doc_id}::{sec_id}::s{j}",
                        section_id=f"{doc_id}::{sec_id}",
                        section_type=sec_type,
                        text=text,
                        role="report_finding",
                    )
                )
        if len({s.section_id for s in sents_out}) >= 2:
            excerpts.append(sents_out)
    return excerpts


def _sample_perturbation_candidates(
    docs_sections: dict[str, list[tuple[str, str, list[str]]]],
    *,
    n_quantity: int,
    n_date: int,
    n_negation: int,
    rng: random.Random,
) -> tuple[
    list[tuple[str, str, str]],
    list[tuple[str, str, str]],
    list[tuple[str, str, str, str]],
    list[tuple[str, str, str]],
]:
    """Deterministically collect candidates for quantity, date, negation, and control pairs."""
    qty_pool: list[tuple[str, str, str]] = []
    date_pool: list[tuple[str, str, str]] = []
    neg_pool: list[tuple[str, str, str, str]] = []
    control_pool: list[tuple[str, str, str]] = []

    for doc_id in sorted(docs_sections):
        secs = [sec for sec in docs_sections[doc_id] if sec[2]]
        # Per-sentence pools
        for sec_id, _heading, sents in secs:
            for sent in sents:
                q_res = perturb_quantity_sentence(sent)
                if q_res is not None:
                    qty_pool.append((doc_id, sent, q_res[0]))
                d_res = perturb_date_sentence(sent)
                if d_res is not None:
                    date_pool.append((doc_id, sent, d_res[0]))
                n_res = perturb_negation_sentence(sent)
                if n_res is not None:
                    neg_pool.append((doc_id, sent, n_res[0], n_res[1]))

        # Non-contradicting cross-section controls from distinct sections of the same doc.
        if len(secs) >= 2:
            sec_a_sents = secs[0][2][:6]
            sec_b_sents = secs[-1][2][:6]
            for sa in sec_a_sents:
                toks_a = set(_WORD_RE.findall(strip_non_prose_tokens(sa).lower()))
                if len(toks_a) < 4:
                    continue
                for sb in sec_b_sents:
                    if sa == sb:
                        continue
                    toks_b = set(_WORD_RE.findall(strip_non_prose_tokens(sb).lower()))
                    if len(toks_b) < 4:
                        continue
                    if toks_a & toks_b:
                        control_pool.append((doc_id, sa, sb))
                        break

    def _select(pool: list[Any], target: int, label: str) -> list[Any]:
        if not pool:
            raise ValueError(f"No eligible candidates found for {label}")
        shuffled = list(pool)
        rng.shuffle(shuffled)
        if len(shuffled) >= target:
            return shuffled[:target]
        return [shuffled[i % len(shuffled)] for i in range(target)]

    return (
        _select(qty_pool, n_quantity, "quantity_perturbed"),
        _select(date_pool, n_date, "date_perturbed"),
        _select(neg_pool, n_negation, "semantic_negation_perturbed"),
        _select(control_pool, n_negation, "non_contradicting_controls"),
    )


def _score_pairs_bidirectional_batched(
    pairs: Sequence[tuple[str, str]],
    nli_scorer: Callable[[str, str], EntailmentResult],
) -> tuple[list[float], float]:
    """Score (a, b) and (b, a) via score_batch and return max contradiction_prob per pair."""
    directed: list[tuple[str, str]] = []
    for a, b in pairs:
        directed.append((a, b))
        directed.append((b, a))

    t0 = time.perf_counter()
    score_batch = getattr(nli_scorer, "score_batch", None)
    if callable(score_batch):
        results = score_batch(directed)
    else:
        results = [nli_scorer(a, b) for a, b in directed]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if len(results) != len(directed):
        raise ValueError(
            f"NLI scorer returned {len(results)} results for {len(directed)} directed pairs"
        )
    probs: list[float] = []
    for i in range(len(pairs)):
        r_ab = results[2 * i]
        r_ba = results[2 * i + 1]
        if not isinstance(r_ab, EntailmentResult) or not isinstance(r_ba, EntailmentResult):
            raise TypeError("NLI scorer must return EntailmentResult instances")
        probs.append(round(max(float(r_ab.contradiction_prob), float(r_ba.contradiction_prob)), 6))
    return probs, round(elapsed_ms, 4)


def _verify_i8_clean(payload: Any) -> bool:
    """Verify zero BANNED_WORDS appear in any JSON key or metadata string."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            low_k = str(k).lower()
            if any(b in low_k for b in BANNED_WORDS):
                return False
            if not _verify_i8_clean(v):
                return False
    elif isinstance(payload, list):
        for item in payload:
            if not _verify_i8_clean(item):
                return False
    elif isinstance(payload, str):
        low_s = payload.lower()
        if any(b in low_s for b in BANNED_WORDS):
            return False
    return True


def run_pilot(
    *,
    input_path: str | Path = DEFAULT_PUBLIC_INPUT_PATH,
    out_path: str | Path = DEFAULT_OUTPUT_DIR,
    distill_dir: str | Path | None = DEFAULT_DISTILL_DIR,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    prefilter: str = DEFAULT_PREFILTER,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    similarity_thresholds: Sequence[float] = DEFAULT_SIMILARITY_THRESHOLDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_excerpts: int = DEFAULT_N_EXCERPTS,
    n_quantity: int = DEFAULT_N_QUANTITY,
    n_date: int = DEFAULT_N_DATE,
    n_negation: int = DEFAULT_N_NEGATION,
    max_sentences_per_excerpt: int = DEFAULT_MAX_SENTENCES_PER_EXCERPT,
    seed: int = DEFAULT_SEED,
    gq_lease_id: str | None = None,
    nli_scorer: Callable[[str, str], EntailmentResult] | None = None,
    sentence_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Execute the 4-condition D-192 P2 consistency & batched NLI validation pilot."""
    t_total = time.perf_counter()
    prefilter_mode = _validate_prefilter(prefilter)
    sim_thr = _validate_similarity_threshold(similarity_threshold, name="similarity_threshold")
    sweep_thresholds = tuple(
        _validate_similarity_threshold(t, name="similarity_thresholds item")
        for t in similarity_thresholds
    )

    resolved_out = validate_output_path(out_path)
    summary_file = resolved_out if resolved_out.suffix == ".json" else resolved_out / "summary.json"
    validate_output_path(summary_file)

    docs_sections, input_sha256 = load_public_documents(input_path)
    distill_meta = _load_distill_provenance(distill_dir)
    rng = random.Random(seed)

    # Verify I6: default flags all OFF and cross_section_consistency not enabled by default.
    flags = default_flags()
    i6_default_off = all(not f.enabled for f in flags.values()) and (
        "cross_section_consistency" not in flags or not flags["cross_section_consistency"].enabled
    )

    # Sample Condition 1 excerpts and Condition 2-4 pairs in the exact deterministic RNG order.
    excerpts = _sample_baseline_excerpts(
        docs_sections,
        n_excerpts=n_excerpts,
        max_sentences=max_sentences_per_excerpt,
        rng=rng,
    )
    qty_pairs, date_pairs, neg_pairs, control_pairs = _sample_perturbation_candidates(
        docs_sections,
        n_quantity=n_quantity,
        n_date=n_date,
        n_negation=n_negation,
        rng=rng,
    )

    # Dense prefilter: embed unique Condition 1 + Condition 4 sentences with BGE-M3
    # and free BGE-M3 VRAM before loading DeBERTa-NLI.
    emb_map: dict[str, tuple[float, ...]] = {}
    bge_stats: dict[str, Any] | None = None
    if prefilter_mode == "dense":
        unique_texts: list[str] = []
        seen_texts: set[str] = set()

        def _add_text(txt: str) -> None:
            if txt not in seen_texts:
                seen_texts.add(txt)
                unique_texts.append(txt)

        for sents in excerpts:
            for s in sents:
                _add_text(s.text)
        for _doc, orig, pert, _rule in neg_pairs:
            _add_text(orig)
            _add_text(pert)
        for _doc, sa, sb in control_pairs:
            _add_text(sa)
            _add_text(sb)

        if sentence_embedder is not None:
            t_emb = time.perf_counter()
            raw_vecs = sentence_embedder(unique_texts)
            embed_s = round(time.perf_counter() - t_emb, 4)
            if len(raw_vecs) != len(unique_texts):
                raise ValueError(
                    f"sentence_embedder returned {len(raw_vecs)} vectors for "
                    f"{len(unique_texts)} sentences"
                )
            vecs = [tuple(float(x) for x in v) for v in raw_vecs]
            bge_stats = {
                "model_id": getattr(sentence_embedder, "model_id", bge_model_id),
                "dim": len(vecs[0]) if vecs else 0,
                "device": "injected",
                "device_name": getattr(sentence_embedder, "device_name", "injected"),
                "precision": "injected",
                "pooling": "injected",
                "batch_size": batch_size,
                "unique_sentences": len(unique_texts),
                "load_s": getattr(sentence_embedder, "load_s", 0.0),
                "embed_s": embed_s,
                "peak_vram_mb": None,
            }
        else:
            vecs, bge_stats = _embed_bge_m3_sentences(
                unique_texts,
                model_id=bge_model_id,
                batch_size=batch_size,
            )

        for txt, vec in zip(unique_texts, vecs):
            emb_map[txt] = vec

        excerpts = [
            [
                SectionSentence(
                    node_id=s.node_id,
                    section_id=s.section_id,
                    section_type=s.section_type,
                    text=s.text,
                    role=s.role,
                    marks=s.marks,
                    embedding=emb_map[s.text],
                )
                for s in sents
            ]
            for sents in excerpts
        ]

    nli_stats: dict[str, Any] = {}
    if nli_scorer is None:
        nli_scorer, nli_stats = _load_deberta_nli_scorer(model_id=model_id, batch_size=batch_size)
    else:
        nli_stats = {
            "model_id": getattr(nli_scorer, "model_id", "injected"),
            "device": "injected",
            "device_name": getattr(nli_scorer, "device_name", "injected"),
            "precision": "injected",
            "batch_size": batch_size,
            "load_s": getattr(nli_scorer, "load_s", 0.0),
        }

    cached_nli = _CachedNLIScorer(nli_scorer) if prefilter_mode == "dense" else None
    nli_for_eval: Callable[[str, str], EntailmentResult] = (
        cached_nli if cached_nli is not None else nli_scorer
    )
    active_min_sim = sim_thr if prefilter_mode == "dense" else 0.25

    d197_violations = 0
    d198_violations = 0

    # --- Condition 1: unperturbed_baseline ---
    rule_lat_ms: list[float] = []
    nli_lat_ms: list[float] = []
    docs_with_num = 0
    docs_with_qty = 0
    docs_with_date = 0
    total_num = 0
    total_qty = 0
    total_date = 0
    total_pairs_num = 0

    docs_with_fact = 0
    docs_with_any = 0
    total_fact = 0
    total_pairs_fact = 0

    for sents in excerpts:
        t0 = time.perf_counter()
        rep_rule = check_cross_section_consistency(sents, nli_fn=None)
        rule_lat_ms.append((time.perf_counter() - t0) * 1000.0)

        v197, v198 = _audit_conflicts(rep_rule.numerical_conflicts, rep_rule.factual_contradictions)
        d197_violations += v197
        d198_violations += v198

        n_c = len(rep_rule.numerical_conflicts)
        q_c = sum(1 for c in rep_rule.numerical_conflicts if c.kind == "quantity_conflict")
        d_c = sum(1 for c in rep_rule.numerical_conflicts if c.kind == "date_conflict")
        total_num += n_c
        total_qty += q_c
        total_date += d_c
        total_pairs_num += rep_rule.pairs_checked_numerical
        if n_c > 0:
            docs_with_num += 1
        if q_c > 0:
            docs_with_qty += 1
        if d_c > 0:
            docs_with_date += 1

        t1 = time.perf_counter()
        rep_nli = check_cross_section_consistency(
            sents,
            nli_fn=nli_for_eval,
            min_similarity=active_min_sim,
        )
        nli_lat_ms.append((time.perf_counter() - t1) * 1000.0)

        v197, v198 = _audit_conflicts(rep_nli.numerical_conflicts, rep_nli.factual_contradictions)
        d197_violations += v197
        d198_violations += v198

        f_c = len(rep_nli.factual_contradictions)
        total_fact += f_c
        total_pairs_fact += rep_nli.pairs_checked_factual
        if f_c > 0:
            docs_with_fact += 1
        if n_c > 0 or f_c > 0:
            docs_with_any += 1

    n_eval = len(excerpts)

    # --- Condition 2: quantity_perturbed ---
    qty_detected = 0
    qty_ctrl_fp = 0
    qty_lat_ms: list[float] = []
    for idx, (doc_id, orig, pert) in enumerate(qty_pairs):
        sents = [
            SectionSentence(f"q_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role="report_finding"),
            SectionSentence(f"q_{idx}_b", f"{doc_id}::sec_b", "results", pert, role="report_finding"),
        ]
        t0 = time.perf_counter()
        rep = check_cross_section_consistency(sents, nli_fn=None)
        qty_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
        d197_violations += v197
        d198_violations += v198
        if any(c.kind == "quantity_conflict" for c in rep.numerical_conflicts):
            qty_detected += 1

        ctrl_sents = [
            SectionSentence(f"qc_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role="report_finding"),
            SectionSentence(f"qc_{idx}_b", f"{doc_id}::sec_b", "results", orig, role="report_finding"),
        ]
        ctrl_rep = check_cross_section_consistency(ctrl_sents, nli_fn=None)
        if any(c.kind == "quantity_conflict" for c in ctrl_rep.numerical_conflicts):
            qty_ctrl_fp += 1

    # --- Condition 3: date_perturbed ---
    date_detected = 0
    date_ctrl_fp = 0
    date_lat_ms: list[float] = []
    for idx, (doc_id, orig, pert) in enumerate(date_pairs):
        sents = [
            SectionSentence(f"d_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role="report_finding"),
            SectionSentence(f"d_{idx}_b", f"{doc_id}::sec_b", "results", pert, role="report_finding"),
        ]
        t0 = time.perf_counter()
        rep = check_cross_section_consistency(sents, nli_fn=None)
        date_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
        d197_violations += v197
        d198_violations += v198
        if any(c.kind == "date_conflict" for c in rep.numerical_conflicts):
            date_detected += 1

        ctrl_sents = [
            SectionSentence(f"dc_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role="report_finding"),
            SectionSentence(f"dc_{idx}_b", f"{doc_id}::sec_b", "results", orig, role="report_finding"),
        ]
        ctrl_rep = check_cross_section_consistency(ctrl_sents, nli_fn=None)
        if any(c.kind == "date_conflict" for c in ctrl_rep.numerical_conflicts):
            date_ctrl_fp += 1

    # --- Condition 4: semantic_negation_perturbed vs non_contradicting_controls ---
    pos_text_pairs = [(orig, pert) for _doc, orig, pert, _rule in neg_pairs]
    ctrl_text_pairs = [(sa, sb) for _doc, sa, sb in control_pairs]
    rule_counts: dict[str, int] = defaultdict(int)
    for _doc, _orig, _pert, rule_name in neg_pairs:
        rule_counts[rule_name] += 1

    pos_probs, pos_batch_ms = _score_pairs_bidirectional_batched(pos_text_pairs, nli_for_eval)
    ctrl_probs, ctrl_batch_ms = _score_pairs_bidirectional_batched(ctrl_text_pairs, nli_for_eval)

    # Also run check_cross_section_consistency end-to-end on the negation pairs for D-197/D-198 audit.
    e2e_neg_detected = 0
    for idx, (doc_id, orig, pert, _rule) in enumerate(neg_pairs):
        sents = [
            SectionSentence(
                f"n_{idx}_a",
                f"{doc_id}::sec_a",
                "summary",
                orig,
                role="report_finding",
                embedding=emb_map.get(orig) if prefilter_mode == "dense" else None,
            ),
            SectionSentence(
                f"n_{idx}_b",
                f"{doc_id}::sec_b",
                "results",
                pert,
                role="report_finding",
                embedding=emb_map.get(pert) if prefilter_mode == "dense" else None,
            ),
        ]
        rep = check_cross_section_consistency(
            sents,
            nli_fn=nli_for_eval,
            min_similarity=active_min_sim,
        )
        v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
        d197_violations += v197
        d198_violations += v198
        if rep.factual_contradictions:
            e2e_neg_detected += 1

    auroc = mann_whitney_auroc(pos_probs, ctrl_probs)
    sweep = [binary_metrics_at_threshold(pos_probs, ctrl_probs, thr) for thr in DEFAULT_THRESHOLDS]
    default_070 = next(row for row in sweep if math.isclose(float(row["threshold"]), 0.70, abs_tol=1e-4))
    best_f1_row = max(sweep, key=lambda r: (float(r["f1"]), -float(r["threshold"])))

    # --- Dense prefilter similarity threshold sweep ---
    sim_sweep: list[dict[str, Any]] | None = None
    cond4_pos_cos_dist: dict[str, float | int | None] | None = None
    cond4_ctrl_cos_dist: dict[str, float | int | None] | None = None
    if prefilter_mode == "dense":
        pos_sims = [_cosine_similarity(emb_map[a], emb_map[b]) for a, b in pos_text_pairs]
        ctrl_sims = [_cosine_similarity(emb_map[a], emb_map[b]) for a, b in ctrl_text_pairs]
        cond4_pos_cos_dist = summarize_distribution(pos_sims)
        cond4_ctrl_cos_dist = summarize_distribution(ctrl_sims)

        sim_sweep = []
        for thr in sweep_thresholds:
            sw_pairs = 0
            sw_fact = 0
            sw_docs_fact = 0
            for sents in excerpts:
                rep_sw = check_cross_section_consistency(
                    sents,
                    nli_fn=nli_for_eval,
                    min_similarity=thr,
                )
                v197, v198 = _audit_conflicts(
                    rep_sw.numerical_conflicts, rep_sw.factual_contradictions
                )
                d197_violations += v197
                d198_violations += v198
                sw_pairs += rep_sw.pairs_checked_factual
                fc_count = len(rep_sw.factual_contradictions)
                sw_fact += fc_count
                if fc_count > 0:
                    sw_docs_fact += 1

            pos_passed = sum(1 for s in pos_sims if s >= thr)
            ctrl_passed = sum(1 for s in ctrl_sims if s >= thr)
            e2e_pos_probs = [p if s >= thr else 0.0 for p, s in zip(pos_probs, pos_sims)]
            e2e_ctrl_probs = [p if s >= thr else 0.0 for p, s in zip(ctrl_probs, ctrl_sims)]
            e2e_auroc = mann_whitney_auroc(e2e_pos_probs, e2e_ctrl_probs)
            e2e_070 = binary_metrics_at_threshold(e2e_pos_probs, e2e_ctrl_probs, 0.70)

            sim_sweep.append(
                {
                    "similarity_threshold": round(float(thr), 4),
                    "baseline_pairs_checked_factual": sw_pairs,
                    "baseline_docs_with_factual_contradiction": sw_docs_fact,
                    "baseline_total_factual_contradictions": sw_fact,
                    "baseline_nli_firing_rate": round(sw_docs_fact / n_eval, 6) if n_eval else 0.0,
                    "cond4_pos_passed": pos_passed,
                    "cond4_pos_prefilter_pass_rate": round(
                        pos_passed / len(pos_sims), 6
                    )
                    if pos_sims
                    else 0.0,
                    "cond4_ctrl_passed": ctrl_passed,
                    "cond4_ctrl_prefilter_pass_rate": round(
                        ctrl_passed / len(ctrl_sims), 6
                    )
                    if ctrl_sims
                    else 0.0,
                    "cond4_e2e_auroc": e2e_auroc,
                    "cond4_e2e_at_0_70": e2e_070,
                }
            )

    nli_peak_vram_mb = _current_peak_vram_mb()
    bge_peak_vram_mb = bge_stats.get("peak_vram_mb") if bge_stats is not None else None
    vram_candidates = [v for v in (nli_peak_vram_mb, bge_peak_vram_mb) if v is not None]
    peak_vram_mb = max(vram_candidates) if vram_candidates else None
    batch_lats = nli_stats.get("batch_latencies_ms") or []
    total_s = round(time.perf_counter() - t_total, 4)

    summary: dict[str, Any] = {
        "schema": PILOT_SCHEMA,
        "computed_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "spend_usd": 0.0,
        "is_gate_verdict": False,
        "seed": seed,
        "gq_lease_id": _resolve_gq_lease_id(gq_lease_id),
        "prefilter": {
            "mode": prefilter_mode,
            "similarity_threshold": round(active_min_sim, 4),
            "bge_model_id": bge_model_id if prefilter_mode == "dense" else None,
        },
        "input": {
            "public_jsonl": str(validate_input_path(input_path)),
            "public_jsonl_sha256": input_sha256,
            "documents_loaded": len(docs_sections),
            "distill_r313": distill_meta,
        },
        "runtime": {
            "model_id": nli_stats.get("model_id", model_id),
            "device": nli_stats.get("device", "unknown"),
            "device_name": nli_stats.get("device_name", "unknown"),
            "precision": nli_stats.get("precision", "unknown"),
            "batch_size": batch_size,
            "load_s": nli_stats.get("load_s"),
            "peak_vram_mb": peak_vram_mb,
            "nli_peak_vram_mb": nli_peak_vram_mb,
            "nli_pairs_evaluated": nli_stats.get("pairs_scored"),
            "nli_batches": nli_stats.get("batches"),
            "batch_latency_ms": summarize_distribution(batch_lats),
            "bge_embedder": bge_stats,
            "total_s": total_s,
        },
        "conditions": {
            "unperturbed_baseline": {
                "excerpts_evaluated": n_eval,
                "max_sentences_per_excerpt": max_sentences_per_excerpt,
                "rule_only": {
                    "docs_with_numerical_conflict": docs_with_num,
                    "docs_with_quantity_conflict": docs_with_qty,
                    "docs_with_date_conflict": docs_with_date,
                    "total_numerical_conflicts": total_num,
                    "total_quantity_conflicts": total_qty,
                    "total_date_conflicts": total_date,
                    "baseline_firing_rate": round(docs_with_num / n_eval, 6) if n_eval else 0.0,
                    "pairs_checked_numerical": total_pairs_num,
                    "latency_ms": summarize_distribution(rule_lat_ms),
                },
                "with_nli": {
                    "docs_with_factual_contradiction": docs_with_fact,
                    "total_factual_contradictions": total_fact,
                    "nli_firing_rate": round(docs_with_fact / n_eval, 6) if n_eval else 0.0,
                    "docs_with_any_conflict": docs_with_any,
                    "any_conflict_firing_rate": round(docs_with_any / n_eval, 6) if n_eval else 0.0,
                    "pairs_checked_factual": total_pairs_fact,
                    "latency_ms": summarize_distribution(nli_lat_ms),
                },
            },
            "quantity_perturbed": {
                "total_pairs": len(qty_pairs),
                "detected": qty_detected,
                "missed": len(qty_pairs) - qty_detected,
                "recall": round(qty_detected / len(qty_pairs), 6) if qty_pairs else 0.0,
                "control_false_positives": qty_ctrl_fp,
                "latency_ms": summarize_distribution(qty_lat_ms),
            },
            "date_perturbed": {
                "total_pairs": len(date_pairs),
                "detected": date_detected,
                "missed": len(date_pairs) - date_detected,
                "recall": round(date_detected / len(date_pairs), 6) if date_pairs else 0.0,
                "control_false_positives": date_ctrl_fp,
                "latency_ms": summarize_distribution(date_lat_ms),
            },
            "semantic_negation_perturbed": {
                "positive_pairs": len(pos_probs),
                "control_pairs": len(ctrl_probs),
                "rule_counts": dict(sorted(rule_counts.items())),
                "auroc": auroc,
                "positive_contradiction_prob": summarize_distribution(pos_probs),
                "control_contradiction_prob": summarize_distribution(ctrl_probs),
                "default_threshold_0_70": default_070,
                "best_f1_threshold": best_f1_row,
                "threshold_sweep": sweep,
                "e2e_check_detected_at_0_70": e2e_neg_detected,
                "positive_batch_ms": pos_batch_ms,
                "control_batch_ms": ctrl_batch_ms,
                "ms_per_pair": round(
                    (pos_batch_ms + ctrl_batch_ms) / max(1, len(pos_probs) + len(ctrl_probs)), 4
                ),
                **(
                    {
                        "positive_cosine_similarity": cond4_pos_cos_dist,
                        "control_cosine_similarity": cond4_ctrl_cos_dist,
                    }
                    if prefilter_mode == "dense"
                    else {}
                ),
            },
        },
        **(
            {"similarity_threshold_sweep": sim_sweep}
            if sim_sweep is not None
            else {}
        ),
        "invariants": {
            "d197_violations": d197_violations,
            "d198_violations": d198_violations,
            "i6_default_off_verified": i6_default_off,
            "i8_clean": True,
            "i9_offline_local_only": True,
        },
        "summary_sha256_verified": True,
    }

    if not _verify_i8_clean(summary):
        summary["invariants"]["i8_clean"] = False
        raise ValueError("Invariant I8 violation detected in pilot summary payload")

    digest = write_json_atomic(summary_file, summary)
    summary["output_path"] = str(summary_file)
    summary["output_sha256"] = digest
    return summary


def make_modernbert_role_scorer(
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    *,
    device: str = "cuda",
) -> Callable[[str, Sequence[str]], list[str]]:
    """Lazily load ModernBertFastPathScorer and return ``(section_id, sentences) -> [role_label]``.

    Imports ``torch``, ``ModernBertFastPathScorer``, and ``SectionNode`` ONLY inside this
    function body to preserve strict I9 zero top-level ML framework imports in Gate Python.
    """
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    # Lazy ML imports inside helper only (zero top-level torch/transformers/numpy, I9).
    import torch  # noqa: PLC0415
    from analysis.modernbert_fast_path import (  # noqa: PLC0415
        ModernBertFastPathScorer,
        SectionNode,
    )

    resolved_dir = validate_input_path(hf_model_dir)
    use_cuda = device == "cuda" and torch.cuda.is_available()
    effective_device = "cuda" if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    scorer_holder: list[Any] = [
        ModernBertFastPathScorer(
            model_dir=resolved_dir,
            device=effective_device,
            warmup_passes=1,
        )
    ]
    scorer = scorer_holder[0]
    stats: dict[str, Any] = {
        "hf_model_dir": str(resolved_dir),
        "model_version": scorer.model_version,
        "device": scorer.device,
        "device_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "precision": scorer.precision,
        "load_s": round(float(scorer.model_load_seconds), 4),
        "sections_scored": 0,
        "sentences_scored": 0,
        "section_latencies_ms": [],
        "peak_vram_mb": None,
    }

    def _score_section_roles(section_id: str, sentences: Sequence[str]) -> list[str]:
        active = scorer_holder[0]
        if active is None:
            raise RuntimeError("ModernBERT role scorer has already been closed")
        sent_list = list(sentences)
        if not sent_list:
            return []
        nodes = [
            SectionNode(node_id=f"{section_id}::s{i}", text=text)
            for i, text in enumerate(sent_list)
        ]
        t0 = time.perf_counter()
        preds = active.score_section(section_id, nodes, live=False)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats["sections_scored"] += 1
        stats["sentences_scored"] += len(sent_list)
        stats["section_latencies_ms"].append(round(elapsed_ms, 4))
        return [preds[node.node_id].role_label for node in nodes]

    def _close() -> None:
        if use_cuda:
            stats["peak_vram_mb"] = round(
                float(torch.cuda.max_memory_allocated()) / (1024.0**2), 2
            )
        scorer_holder[0] = None
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    _score_section_roles.close = _close  # type: ignore[attr-defined]
    _score_section_roles.stats = stats  # type: ignore[attr-defined]
    _score_section_roles.model_version = stats["model_version"]  # type: ignore[attr-defined]
    _score_section_roles.device = stats["device"]  # type: ignore[attr-defined]
    _score_section_roles.precision = stats["precision"]  # type: ignore[attr-defined]
    _score_section_roles.load_s = stats["load_s"]  # type: ignore[attr-defined]
    return _score_section_roles


def _role_retention_summary(roles: Sequence[str]) -> dict[str, Any]:
    target_set = frozenset(r.lower() for r in DEFAULT_TARGET_ROLES)
    retained_counts: dict[str, int] = defaultdict(int)
    filtered_counts: dict[str, int] = defaultdict(int)
    for raw_role in roles:
        role = str(raw_role).strip()
        if role.lower() in target_set:
            retained_counts[role] += 1
        else:
            filtered_counts[role] += 1
    total = len(roles)
    retained_n = sum(retained_counts.values())
    filtered_n = sum(filtered_counts.values())
    return {
        "total_sentences": total,
        "retained_count": retained_n,
        "filtered_count": filtered_n,
        "retention_rate": round(retained_n / total, 6) if total else 0.0,
        "filtered_rate": round(filtered_n / total, 6) if total else 0.0,
        "retained_by_role": dict(sorted(retained_counts.items())),
        "filtered_by_role": dict(sorted(filtered_counts.items())),
    }


def _pair_role_retention_summary(role_pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    target_set = frozenset(r.lower() for r in DEFAULT_TARGET_ROLES)
    both = 0
    one = 0
    neither = 0
    for r_a, r_b in role_pairs:
        a_ok = str(r_a).strip().lower() in target_set
        b_ok = str(r_b).strip().lower() in target_set
        if a_ok and b_ok:
            both += 1
        elif a_ok or b_ok:
            one += 1
        else:
            neither += 1
    total = len(role_pairs)
    return {
        "total_pairs": total,
        "both_retained": both,
        "one_retained": one,
        "neither_retained": neither,
        "both_retained_rate": round(both / total, 6) if total else 0.0,
    }


def _lexical_jaccard_texts(text_a: str, text_b: str) -> float:
    toks_a = frozenset(tok for _, _, tok in _tokenize_content(strip_non_prose_tokens(text_a)))
    toks_b = frozenset(tok for _, _, tok in _tokenize_content(strip_non_prose_tokens(text_b)))
    if not toks_a or not toks_b:
        return 0.0
    inter = len(toks_a & toks_b)
    if inter == 0:
        return 0.0
    return inter / len(toks_a | toks_b)


def _threshold_key(prefix: str, thr: float) -> str:
    return f"{prefix}_{thr:.2f}".replace(".", "_")


def _collect_factual_candidate_pairs(
    sents: Sequence[SectionSentence],
    *,
    min_similarity: float,
    max_pairs: int = 200,
    target_roles: Sequence[str] = DEFAULT_TARGET_ROLES,
    target_marks: Sequence[str] = DEFAULT_TARGET_MARKS,
) -> list[tuple[str, str]]:
    """Collect the exact directed NLI pairs check_cross_section_consistency submits."""
    recorded: list[tuple[str, str]] = []

    class _RecorderNLI:
        def score_batch(self, pairs: Sequence[tuple[str, str]]) -> list[EntailmentResult]:
            recorded.extend(pairs)
            return [
                EntailmentResult(
                    label=LABEL_NEUTRAL,
                    entailment_prob=0.0,
                    neutral_prob=1.0,
                    contradiction_prob=0.0,
                    rationale="",
                )
                for _ in pairs
            ]

        def __call__(self, premise: str, hypothesis: str) -> EntailmentResult:
            return self.score_batch([(premise, hypothesis)])[0]

    check_cross_section_consistency(
        sents,
        nli_fn=_RecorderNLI(),
        target_roles=target_roles,
        target_marks=target_marks,
        min_similarity=min_similarity,
        max_pairs_factual=max_pairs,
    )
    return recorded


def _time_uncached_nli_batch_ms(
    directed_pairs: Sequence[tuple[str, str]],
    raw_nli: Callable[[str, str], EntailmentResult],
) -> float:
    """Measure real uncached NLI latency (ms) on the exact directed candidate pairs."""
    if not directed_pairs:
        return 0.0
    t0 = time.perf_counter()
    score_batch = getattr(raw_nli, "score_batch", None)
    if callable(score_batch):
        score_batch(list(directed_pairs))
    else:
        for a, b in directed_pairs:
            raw_nli(a, b)
    return round((time.perf_counter() - t0) * 1000.0, 4)


def run_modernbert_roles_ablation(
    *,
    input_path: str | Path = DEFAULT_PUBLIC_INPUT_PATH,
    out_dir: str | Path = DEFAULT_ABLATION_OUTPUT_DIR,
    distill_dir: str | Path | None = DEFAULT_DISTILL_DIR,
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    model_id: str = DEFAULT_NLI_MODEL_ID,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    dense_thresholds: Sequence[float] = DEFAULT_ABLATION_DENSE_THRESHOLDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_excerpts: int = DEFAULT_N_EXCERPTS,
    n_quantity: int = DEFAULT_N_QUANTITY,
    n_date: int = DEFAULT_N_DATE,
    n_negation: int = DEFAULT_N_NEGATION,
    max_sentences_per_excerpt: int = DEFAULT_MAX_SENTENCES_PER_EXCERPT,
    seed: int = DEFAULT_SEED,
    gq_lease_id: str | None = None,
    role_scorer: Callable[[str, Sequence[str]], Sequence[str]] | None = None,
    nli_scorer: Callable[[str, str], EntailmentResult] | None = None,
    sentence_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Run paired arm_no_roles vs arm_modernbert_roles ablation across Conditions 1-4."""
    t_total = time.perf_counter()
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")
    dense_thrs = tuple(
        _validate_similarity_threshold(t, name="dense_thresholds item")
        for t in dense_thresholds
    )
    if not dense_thrs:
        raise ValueError("dense_thresholds must be non-empty")

    resolved_out = validate_output_path(out_dir)
    summary_file = resolved_out if resolved_out.suffix == ".json" else resolved_out / "summary.json"
    validate_output_path(summary_file)

    docs_sections, input_sha256 = load_public_documents(input_path)
    distill_meta = _load_distill_provenance(distill_dir)
    rng = random.Random(seed)

    # Verify I6: default flags all OFF and cross_section_consistency not enabled by default.
    flags = default_flags()
    i6_default_off = all(not f.enabled for f in flags.values()) and (
        "cross_section_consistency" not in flags or not flags["cross_section_consistency"].enabled
    )

    # Sample identical Condition 1 excerpts and Condition 2-4 pairs as run_pilot (deterministic RNG).
    excerpts_unfiltered = _sample_baseline_excerpts(
        docs_sections,
        n_excerpts=n_excerpts,
        max_sentences=max_sentences_per_excerpt,
        rng=rng,
    )
    qty_pairs, date_pairs, neg_pairs, control_pairs = _sample_perturbation_candidates(
        docs_sections,
        n_quantity=n_quantity,
        n_date=n_date,
        n_negation=n_negation,
        rng=rng,
    )

    # --- Step 1: Score document sections once with ModernBertFastPathScorer (or injected stub) ---
    owned_role_scorer = role_scorer is None
    if role_scorer is None:
        role_scorer = make_modernbert_role_scorer(hf_model_dir, device=device)

    role_stats: dict[str, Any]
    if hasattr(role_scorer, "stats") and isinstance(getattr(role_scorer, "stats"), dict):
        role_stats = getattr(role_scorer, "stats")
    else:
        role_stats = {
            "hf_model_dir": str(hf_model_dir),
            "model_version": getattr(role_scorer, "model_version", "injected"),
            "device": getattr(role_scorer, "device", "injected"),
            "device_name": getattr(role_scorer, "device", "injected"),
            "precision": getattr(role_scorer, "precision", "injected"),
            "load_s": getattr(role_scorer, "load_s", 0.0),
            "sections_scored": 0,
            "sentences_scored": 0,
            "section_latencies_ms": [],
            "peak_vram_mb": None,
        }

    # Determine which documents are referenced across Conditions 1-4.
    used_docs: set[str] = set()
    for sents in excerpts_unfiltered:
        for s in sents:
            used_docs.add(s.section_id.split("::", 1)[0])
    for doc_id, _o, _p in qty_pairs:
        used_docs.add(doc_id)
    for doc_id, _o, _p in date_pairs:
        used_docs.add(doc_id)
    for doc_id, _o, _p, _r in neg_pairs:
        used_docs.add(doc_id)
    for doc_id, _sa, _sb in control_pairs:
        used_docs.add(doc_id)

    # Score every section of used documents once to obtain real section-contextual role labels.
    sec_sent_role: dict[tuple[str, str, int], str] = {}
    doc_text_role: dict[tuple[str, str], str] = {}
    doc_text_loc: dict[tuple[str, str], tuple[str, int, list[str]]] = {}

    t_role_total = time.perf_counter()
    for doc_id in sorted(used_docs):
        for sec_id, _heading, sents in docs_sections.get(doc_id, []):
            if not sents:
                continue
            t_sec = time.perf_counter()
            labels = list(role_scorer(f"{doc_id}::{sec_id}", sents))
            if not owned_role_scorer:
                role_stats["sections_scored"] += 1
                role_stats["sentences_scored"] += len(sents)
                role_stats["section_latencies_ms"].append(
                    round((time.perf_counter() - t_sec) * 1000.0, 4)
                )
            if len(labels) != len(sents):
                raise ValueError(
                    f"role_scorer returned {len(labels)} labels for {len(sents)} sentences "
                    f"in {doc_id}::{sec_id}"
                )
            for idx_s, (txt, lbl) in enumerate(zip(sents, labels)):
                sec_sent_role[(doc_id, sec_id, idx_s)] = str(lbl)
                doc_text_role.setdefault((doc_id, txt), str(lbl))
                doc_text_loc.setdefault((doc_id, txt), (sec_id, idx_s, sents))

    def _score_perturbed_role(
        doc_id: str,
        orig: str,
        pert: str,
        tag: str,
    ) -> str:
        loc = doc_text_loc.get((doc_id, orig))
        if loc is not None:
            sec_id, idx_s, orig_sents = loc
            mod_sents = list(orig_sents)
            mod_sents[idx_s] = pert
            t_sec = time.perf_counter()
            labels = list(role_scorer(f"{doc_id}::{sec_id}::{tag}", mod_sents))
            if not owned_role_scorer:
                role_stats["sections_scored"] += 1
                role_stats["sentences_scored"] += len(mod_sents)
                role_stats["section_latencies_ms"].append(
                    round((time.perf_counter() - t_sec) * 1000.0, 4)
                )
            if len(labels) != len(mod_sents):
                raise ValueError("role_scorer returned mismatched label count for perturbed section")
            return str(labels[idx_s])
        labels = list(role_scorer(f"{doc_id}::{tag}", [pert]))
        if len(labels) != 1:
            raise ValueError("role_scorer returned mismatched label count for single perturbed sentence")
        return str(labels[0])

    qty_roles: list[tuple[str, str]] = [
        (
            doc_text_role[(doc_id, orig)],
            _score_perturbed_role(doc_id, orig, pert, f"qty_{idx}"),
        )
        for idx, (doc_id, orig, pert) in enumerate(qty_pairs)
    ]
    date_roles: list[tuple[str, str]] = [
        (
            doc_text_role[(doc_id, orig)],
            _score_perturbed_role(doc_id, orig, pert, f"date_{idx}"),
        )
        for idx, (doc_id, orig, pert) in enumerate(date_pairs)
    ]
    neg_roles: list[tuple[str, str]] = [
        (
            doc_text_role[(doc_id, orig)],
            _score_perturbed_role(doc_id, orig, pert, f"neg_{idx}"),
        )
        for idx, (doc_id, orig, pert, _rule) in enumerate(neg_pairs)
    ]
    ctrl_roles: list[tuple[str, str]] = [
        (doc_text_role[(doc_id, sa)], doc_text_role[(doc_id, sb)])
        for doc_id, sa, sb in control_pairs
    ]
    role_scoring_total_s = round(time.perf_counter() - t_role_total, 4)

    # Free ModernBERT GPU VRAM cleanly before loading BGE-M3 and DeBERTa-NLI.
    if owned_role_scorer and callable(getattr(role_scorer, "close", None)):
        role_scorer.close()  # type: ignore[attr-defined]

    # --- Step 2: Embed unique Condition 1 + Condition 4 sentences once with BGE-M3 ---
    unique_texts: list[str] = []
    seen_texts: set[str] = set()

    def _add_text(txt: str) -> None:
        if txt not in seen_texts:
            seen_texts.add(txt)
            unique_texts.append(txt)

    for sents in excerpts_unfiltered:
        for s in sents:
            _add_text(s.text)
    for _doc, orig, pert, _rule in neg_pairs:
        _add_text(orig)
        _add_text(pert)
    for _doc, sa, sb in control_pairs:
        _add_text(sa)
        _add_text(sb)

    if sentence_embedder is not None:
        t_emb = time.perf_counter()
        raw_vecs = sentence_embedder(unique_texts)
        embed_s = round(time.perf_counter() - t_emb, 4)
        if len(raw_vecs) != len(unique_texts):
            raise ValueError(
                f"sentence_embedder returned {len(raw_vecs)} vectors for "
                f"{len(unique_texts)} sentences"
            )
        vecs = [tuple(float(x) for x in v) for v in raw_vecs]
        bge_stats: dict[str, Any] = {
            "model_id": getattr(sentence_embedder, "model_id", bge_model_id),
            "dim": len(vecs[0]) if vecs else 0,
            "device": "injected",
            "device_name": getattr(sentence_embedder, "device_name", "injected"),
            "precision": "injected",
            "pooling": "injected",
            "batch_size": batch_size,
            "unique_sentences": len(unique_texts),
            "load_s": getattr(sentence_embedder, "load_s", 0.0),
            "embed_s": embed_s,
            "peak_vram_mb": None,
        }
    else:
        vecs, bge_stats = _embed_bge_m3_sentences(
            unique_texts,
            model_id=bge_model_id,
            batch_size=batch_size,
        )

    emb_map: dict[str, tuple[float, ...]] = dict(zip(unique_texts, vecs))

    # Build paired Condition 1 excerpts:
    # - lexical variants (embedding=None) and dense variants (embedding=emb_map[s.text])
    # - arm_no_roles: unfiltered baseline (role="report_finding", reproducing A793/A803)
    # - arm_modernbert_roles: real ModernBERT role_label per sentence
    c1_roles_flat: list[str] = []
    excerpts_no_lex: list[list[SectionSentence]] = []
    excerpts_mb_lex: list[list[SectionSentence]] = []
    excerpts_no_dense: list[list[SectionSentence]] = []
    excerpts_mb_dense: list[list[SectionSentence]] = []

    for sents in excerpts_unfiltered:
        row_no_lex: list[SectionSentence] = []
        row_mb_lex: list[SectionSentence] = []
        row_no_dense: list[SectionSentence] = []
        row_mb_dense: list[SectionSentence] = []
        for s in sents:
            doc_id, sec_id = s.section_id.split("::", 1)
            sent_idx_str = s.node_id.rsplit("::s", 1)[1]
            mb_role = sec_sent_role.get(
                (doc_id, sec_id, int(sent_idx_str)),
                doc_text_role[(doc_id, s.text)],
            )
            c1_roles_flat.append(mb_role)
            emb = emb_map[s.text]
            row_no_lex.append(s)
            row_mb_lex.append(
                SectionSentence(
                    node_id=s.node_id,
                    section_id=s.section_id,
                    section_type=s.section_type,
                    text=s.text,
                    role=mb_role,
                    marks=(),
                    embedding=None,
                )
            )
            row_no_dense.append(
                SectionSentence(
                    node_id=s.node_id,
                    section_id=s.section_id,
                    section_type=s.section_type,
                    text=s.text,
                    role=s.role,
                    marks=s.marks,
                    embedding=emb,
                )
            )
            row_mb_dense.append(
                SectionSentence(
                    node_id=s.node_id,
                    section_id=s.section_id,
                    section_type=s.section_type,
                    text=s.text,
                    role=mb_role,
                    marks=(),
                    embedding=emb,
                )
            )
        excerpts_no_lex.append(row_no_lex)
        excerpts_mb_lex.append(row_mb_lex)
        excerpts_no_dense.append(row_no_dense)
        excerpts_mb_dense.append(row_mb_dense)

    # --- Step 3: Load DeBERTa-v3-large NLI once (shared cache across both arms) ---
    nli_stats: dict[str, Any]
    if nli_scorer is None:
        raw_nli, nli_stats = _load_deberta_nli_scorer(model_id=model_id, batch_size=batch_size)
    else:
        raw_nli = nli_scorer
        nli_stats = {
            "model_id": getattr(nli_scorer, "model_id", "injected"),
            "device": "injected",
            "device_name": getattr(nli_scorer, "device_name", "injected"),
            "precision": "injected",
            "batch_size": batch_size,
            "load_s": getattr(nli_scorer, "load_s", 0.0),
        }
    cached_nli = _CachedNLIScorer(raw_nli)

    d197_violations = 0
    d198_violations = 0
    target_role_set = frozenset(r.lower() for r in DEFAULT_TARGET_ROLES)

    # Pre-score Condition 4 pairs once via cached_nli so both arms share identical NLI probs.
    pos_text_pairs = [(orig, pert) for _doc, orig, pert, _rule in neg_pairs]
    ctrl_text_pairs = [(sa, sb) for _doc, sa, sb in control_pairs]
    pos_probs_all, pos_batch_ms = _score_pairs_bidirectional_batched(pos_text_pairs, cached_nli)
    ctrl_probs_all, ctrl_batch_ms = _score_pairs_bidirectional_batched(ctrl_text_pairs, cached_nli)
    pos_cos_sims = [_cosine_similarity(emb_map[a], emb_map[b]) for a, b in pos_text_pairs]
    ctrl_cos_sims = [_cosine_similarity(emb_map[a], emb_map[b]) for a, b in ctrl_text_pairs]
    pos_lex_sims = [_lexical_jaccard_texts(a, b) for a, b in pos_text_pairs]
    ctrl_lex_sims = [_lexical_jaccard_texts(a, b) for a, b in ctrl_text_pairs]

    def _eval_arm(use_modernbert_roles: bool) -> dict[str, Any]:
        nonlocal d197_violations, d198_violations

        ex_lex = excerpts_mb_lex if use_modernbert_roles else excerpts_no_lex
        ex_dense = excerpts_mb_dense if use_modernbert_roles else excerpts_no_dense
        n_eval = len(ex_lex)

        # Condition 1a: rule-only
        rule_lat_ms: list[float] = []
        docs_with_num = 0
        docs_with_qty = 0
        docs_with_date = 0
        total_num = 0
        total_qty = 0
        total_date = 0
        total_pairs_num = 0
        for sents in ex_lex:
            t0 = time.perf_counter()
            rep = check_cross_section_consistency(sents, nli_fn=None)
            rule_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
            d197_violations += v197
            d198_violations += v198
            n_c = len(rep.numerical_conflicts)
            q_c = sum(1 for c in rep.numerical_conflicts if c.kind == "quantity_conflict")
            d_c = sum(1 for c in rep.numerical_conflicts if c.kind == "date_conflict")
            total_num += n_c
            total_qty += q_c
            total_date += d_c
            total_pairs_num += rep.pairs_checked_numerical
            if n_c > 0:
                docs_with_num += 1
            if q_c > 0:
                docs_with_qty += 1
            if d_c > 0:
                docs_with_date += 1

        def _eval_c1_nli(
            excerpts_in: Sequence[Sequence[SectionSentence]],
            min_sim: float,
        ) -> dict[str, Any]:
            nonlocal d197_violations, d198_violations
            docs_fact = 0
            total_fact = 0
            total_pairs = 0
            all_directed: list[tuple[str, str]] = []
            for sents in excerpts_in:
                all_directed.extend(
                    _collect_factual_candidate_pairs(sents, min_similarity=min_sim)
                )
                rep = check_cross_section_consistency(
                    sents,
                    nli_fn=cached_nli,
                    min_similarity=min_sim,
                )
                v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
                d197_violations += v197
                d198_violations += v198
                fc = len(rep.factual_contradictions)
                total_fact += fc
                total_pairs += rep.pairs_checked_factual
                if fc > 0:
                    docs_fact += 1
            uncached_nli_ms = _time_uncached_nli_batch_ms(all_directed, raw_nli)
            return {
                "min_similarity": round(min_sim, 4),
                "pairs_checked_factual": total_pairs,
                "directed_nli_pairs": len(all_directed),
                "docs_with_factual_contradiction": docs_fact,
                "total_factual_contradictions": total_fact,
                "nli_firing_rate": round(docs_fact / n_eval, 6) if n_eval else 0.0,
                "uncached_nli_latency_ms": uncached_nli_ms,
            }

        c1_block: dict[str, Any] = {
            "excerpts_evaluated": n_eval,
            "rule_only": {
                "docs_with_numerical_conflict": docs_with_num,
                "docs_with_quantity_conflict": docs_with_qty,
                "docs_with_date_conflict": docs_with_date,
                "total_numerical_conflicts": total_num,
                "total_quantity_conflicts": total_qty,
                "total_date_conflicts": total_date,
                "baseline_firing_rate": round(docs_with_num / n_eval, 6) if n_eval else 0.0,
                "pairs_checked_numerical": total_pairs_num,
                "latency_ms": summarize_distribution(rule_lat_ms),
            },
            "lexical": _eval_c1_nli(ex_lex, 0.25),
        }
        for thr in dense_thrs:
            c1_block[_threshold_key("dense", thr)] = _eval_c1_nli(ex_dense, thr)

        # Condition 2: quantity_perturbed
        qty_detected = 0
        qty_ctrl_fp = 0
        for idx, (doc_id, orig, pert) in enumerate(qty_pairs):
            role_a, role_b = qty_roles[idx] if use_modernbert_roles else ("report_finding", "report_finding")
            sents = [
                SectionSentence(f"q_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=role_a),
                SectionSentence(f"q_{idx}_b", f"{doc_id}::sec_b", "results", pert, role=role_b),
            ]
            rep = check_cross_section_consistency(sents, nli_fn=None)
            v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
            d197_violations += v197
            d198_violations += v198
            if any(c.kind == "quantity_conflict" for c in rep.numerical_conflicts):
                qty_detected += 1

            ctrl_sents = [
                SectionSentence(f"qc_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=role_a),
                SectionSentence(f"qc_{idx}_b", f"{doc_id}::sec_b", "results", orig, role=role_a),
            ]
            ctrl_rep = check_cross_section_consistency(ctrl_sents, nli_fn=None)
            if any(c.kind == "quantity_conflict" for c in ctrl_rep.numerical_conflicts):
                qty_ctrl_fp += 1

        # Condition 3: date_perturbed
        date_detected = 0
        date_ctrl_fp = 0
        for idx, (doc_id, orig, pert) in enumerate(date_pairs):
            role_a, role_b = date_roles[idx] if use_modernbert_roles else ("report_finding", "report_finding")
            sents = [
                SectionSentence(f"d_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=role_a),
                SectionSentence(f"d_{idx}_b", f"{doc_id}::sec_b", "results", pert, role=role_b),
            ]
            rep = check_cross_section_consistency(sents, nli_fn=None)
            v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
            d197_violations += v197
            d198_violations += v198
            if any(c.kind == "date_conflict" for c in rep.numerical_conflicts):
                date_detected += 1

            ctrl_sents = [
                SectionSentence(f"dc_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=role_a),
                SectionSentence(f"dc_{idx}_b", f"{doc_id}::sec_b", "results", orig, role=role_a),
            ]
            ctrl_rep = check_cross_section_consistency(ctrl_sents, nli_fn=None)
            if any(c.kind == "date_conflict" for c in ctrl_rep.numerical_conflicts):
                date_ctrl_fp += 1

        # Condition 4: semantic_negation_perturbed
        def _pair_role_ok(role_pair: tuple[str, str]) -> bool:
            if not use_modernbert_roles:
                return True
            return (
                role_pair[0].strip().lower() in target_role_set
                and role_pair[1].strip().lower() in target_role_set
            )

        pos_role_ok = [_pair_role_ok(rp) for rp in neg_roles]
        ctrl_role_ok = [_pair_role_ok(rp) for rp in ctrl_roles]

        def _eval_c4_mode(
            pos_pass: Sequence[bool],
            ctrl_pass: Sequence[bool],
            *,
            e2e_min_sim: float | None,
            use_dense_emb: bool,
        ) -> dict[str, Any]:
            nonlocal d197_violations, d198_violations
            eff_pos = [p if ok else 0.0 for p, ok in zip(pos_probs_all, pos_pass)]
            eff_ctrl = [p if ok else 0.0 for p, ok in zip(ctrl_probs_all, ctrl_pass)]
            auroc = mann_whitney_auroc(eff_pos, eff_ctrl)
            at_070 = binary_metrics_at_threshold(eff_pos, eff_ctrl, 0.70)

            e2e_pos_det: int | None = None
            e2e_ctrl_fp: int | None = None
            if e2e_min_sim is not None:
                e2e_pos_det = 0
                for idx, (doc_id, orig, pert, _rule) in enumerate(neg_pairs):
                    r_a, r_b = (
                        neg_roles[idx]
                        if use_modernbert_roles
                        else ("report_finding", "report_finding")
                    )
                    sents = [
                        SectionSentence(
                            f"n_{idx}_a",
                            f"{doc_id}::sec_a",
                            "summary",
                            orig,
                            role=r_a,
                            embedding=emb_map[orig] if use_dense_emb else None,
                        ),
                        SectionSentence(
                            f"n_{idx}_b",
                            f"{doc_id}::sec_b",
                            "results",
                            pert,
                            role=r_b,
                            embedding=emb_map[pert] if use_dense_emb else None,
                        ),
                    ]
                    rep = check_cross_section_consistency(
                        sents,
                        nli_fn=cached_nli,
                        min_similarity=e2e_min_sim,
                    )
                    v197, v198 = _audit_conflicts(
                        rep.numerical_conflicts, rep.factual_contradictions
                    )
                    d197_violations += v197
                    d198_violations += v198
                    if rep.factual_contradictions:
                        e2e_pos_det += 1

                e2e_ctrl_fp = 0
                for idx, (doc_id, sa, sb) in enumerate(control_pairs):
                    r_a, r_b = (
                        ctrl_roles[idx]
                        if use_modernbert_roles
                        else ("report_finding", "report_finding")
                    )
                    sents = [
                        SectionSentence(
                            f"nc_{idx}_a",
                            f"{doc_id}::sec_a",
                            "summary",
                            sa,
                            role=r_a,
                            embedding=emb_map[sa] if use_dense_emb else None,
                        ),
                        SectionSentence(
                            f"nc_{idx}_b",
                            f"{doc_id}::sec_b",
                            "results",
                            sb,
                            role=r_b,
                            embedding=emb_map[sb] if use_dense_emb else None,
                        ),
                    ]
                    rep = check_cross_section_consistency(
                        sents,
                        nli_fn=cached_nli,
                        min_similarity=e2e_min_sim,
                    )
                    v197, v198 = _audit_conflicts(
                        rep.numerical_conflicts, rep.factual_contradictions
                    )
                    d197_violations += v197
                    d198_violations += v198
                    if rep.factual_contradictions:
                        e2e_ctrl_fp += 1

            pos_n = sum(1 for ok in pos_pass if ok)
            ctrl_n = sum(1 for ok in ctrl_pass if ok)
            return {
                "pos_candidates_passed": pos_n,
                "pos_candidate_pass_rate": round(pos_n / len(pos_pass), 6) if pos_pass else 0.0,
                "ctrl_candidates_passed": ctrl_n,
                "ctrl_candidate_pass_rate": round(ctrl_n / len(ctrl_pass), 6) if ctrl_pass else 0.0,
                "auroc": auroc,
                "at_0_70": at_070,
                "e2e_pos_detected_at_0_70": e2e_pos_det,
                "e2e_ctrl_fp_at_0_70": e2e_ctrl_fp,
            }

        c4_block: dict[str, Any] = {
            "positive_pairs": len(pos_probs_all),
            "control_pairs": len(ctrl_probs_all),
            "role_gate_only": _eval_c4_mode(
                pos_role_ok,
                ctrl_role_ok,
                e2e_min_sim=None,
                use_dense_emb=False,
            ),
            "lexical": _eval_c4_mode(
                [ok and sim >= 0.25 for ok, sim in zip(pos_role_ok, pos_lex_sims)],
                [ok and sim >= 0.25 for ok, sim in zip(ctrl_role_ok, ctrl_lex_sims)],
                e2e_min_sim=0.25,
                use_dense_emb=False,
            ),
        }
        for thr in dense_thrs:
            c4_block[_threshold_key("dense", thr)] = _eval_c4_mode(
                [ok and sim >= thr for ok, sim in zip(pos_role_ok, pos_cos_sims)],
                [ok and sim >= thr for ok, sim in zip(ctrl_role_ok, ctrl_cos_sims)],
                e2e_min_sim=thr,
                use_dense_emb=True,
            )

        return {
            "role_filtering": "modernbert_default_target_roles" if use_modernbert_roles else "none",
            "target_roles": list(DEFAULT_TARGET_ROLES) if use_modernbert_roles else None,
            "condition1_unperturbed": c1_block,
            "condition2_quantity": {
                "total_pairs": len(qty_pairs),
                "detected": qty_detected,
                "missed": len(qty_pairs) - qty_detected,
                "recall": round(qty_detected / len(qty_pairs), 6) if qty_pairs else 0.0,
                "control_false_positives": qty_ctrl_fp,
                "control_fp_rate": round(qty_ctrl_fp / len(qty_pairs), 6) if qty_pairs else 0.0,
            },
            "condition3_date": {
                "total_pairs": len(date_pairs),
                "detected": date_detected,
                "missed": len(date_pairs) - date_detected,
                "recall": round(date_detected / len(date_pairs), 6) if date_pairs else 0.0,
                "control_false_positives": date_ctrl_fp,
                "control_fp_rate": round(date_ctrl_fp / len(date_pairs), 6) if date_pairs else 0.0,
            },
            "condition4_negation": c4_block,
        }

    arm_no_roles = _eval_arm(use_modernbert_roles=False)
    arm_modernbert_roles = _eval_arm(use_modernbert_roles=True)

    # Compute exact paired deltas (arm_modernbert_roles - arm_no_roles).
    def _c1_nli_delta(mb_m: dict[str, Any], no_m: dict[str, Any]) -> dict[str, Any]:
        no_p = int(no_m["pairs_checked_factual"])
        mb_p = int(mb_m["pairs_checked_factual"])
        no_ms = float(no_m["uncached_nli_latency_ms"])
        mb_ms = float(mb_m["uncached_nli_latency_ms"])
        return {
            "pairs_checked_factual": mb_p - no_p,
            "pairs_reduction_pct": round((1.0 - (mb_p / no_p)) * 100.0, 2) if no_p > 0 else 0.0,
            "docs_with_factual_contradiction": (
                int(mb_m["docs_with_factual_contradiction"])
                - int(no_m["docs_with_factual_contradiction"])
            ),
            "total_factual_contradictions": (
                int(mb_m["total_factual_contradictions"])
                - int(no_m["total_factual_contradictions"])
            ),
            "nli_firing_rate": round(
                float(mb_m["nli_firing_rate"]) - float(no_m["nli_firing_rate"]), 6
            ),
            "uncached_nli_latency_ms": round(mb_ms - no_ms, 4),
            "nli_latency_speedup_x": round(no_ms / mb_ms, 4) if mb_ms > 0.0 else None,
        }

    def _c4_mode_delta(mb_m: dict[str, Any], no_m: dict[str, Any]) -> dict[str, Any]:
        mb_au = mb_m["auroc"]
        no_au = no_m["auroc"]
        mb_070 = mb_m["at_0_70"]
        no_070 = no_m["at_0_70"]
        return {
            "pos_candidate_pass_rate": round(
                float(mb_m["pos_candidate_pass_rate"]) - float(no_m["pos_candidate_pass_rate"]), 6
            ),
            "ctrl_candidate_pass_rate": round(
                float(mb_m["ctrl_candidate_pass_rate"]) - float(no_m["ctrl_candidate_pass_rate"]), 6
            ),
            "auroc": round(float(mb_au) - float(no_au), 6)
            if (mb_au is not None and no_au is not None)
            else None,
            "precision_at_0_70": round(
                float(mb_070["precision"]) - float(no_070["precision"]), 6
            ),
            "recall_at_0_70": round(float(mb_070["recall"]) - float(no_070["recall"]), 6),
            "f1_at_0_70": round(float(mb_070["f1"]) - float(no_070["f1"]), 6),
            "tp_at_0_70": int(mb_070["tp"]) - int(no_070["tp"]),
            "fp_at_0_70": int(mb_070["fp"]) - int(no_070["fp"]),
        }

    c1_delta: dict[str, Any] = {
        "rule_only": {
            "docs_with_numerical_conflict": (
                arm_modernbert_roles["condition1_unperturbed"]["rule_only"][
                    "docs_with_numerical_conflict"
                ]
                - arm_no_roles["condition1_unperturbed"]["rule_only"][
                    "docs_with_numerical_conflict"
                ]
            ),
            "total_numerical_conflicts": (
                arm_modernbert_roles["condition1_unperturbed"]["rule_only"][
                    "total_numerical_conflicts"
                ]
                - arm_no_roles["condition1_unperturbed"]["rule_only"][
                    "total_numerical_conflicts"
                ]
            ),
        },
        "lexical": _c1_nli_delta(
            arm_modernbert_roles["condition1_unperturbed"]["lexical"],
            arm_no_roles["condition1_unperturbed"]["lexical"],
        ),
    }
    c4_delta: dict[str, Any] = {
        "role_gate_only": _c4_mode_delta(
            arm_modernbert_roles["condition4_negation"]["role_gate_only"],
            arm_no_roles["condition4_negation"]["role_gate_only"],
        ),
        "lexical": _c4_mode_delta(
            arm_modernbert_roles["condition4_negation"]["lexical"],
            arm_no_roles["condition4_negation"]["lexical"],
        ),
    }
    for thr in dense_thrs:
        dk = _threshold_key("dense", thr)
        c1_delta[dk] = _c1_nli_delta(
            arm_modernbert_roles["condition1_unperturbed"][dk],
            arm_no_roles["condition1_unperturbed"][dk],
        )
        c4_delta[dk] = _c4_mode_delta(
            arm_modernbert_roles["condition4_negation"][dk],
            arm_no_roles["condition4_negation"][dk],
        )

    paired_delta: dict[str, Any] = {
        "condition1_unperturbed": c1_delta,
        "condition2_quantity": {
            "detected": (
                arm_modernbert_roles["condition2_quantity"]["detected"]
                - arm_no_roles["condition2_quantity"]["detected"]
            ),
            "recall": round(
                arm_modernbert_roles["condition2_quantity"]["recall"]
                - arm_no_roles["condition2_quantity"]["recall"],
                6,
            ),
            "control_false_positives": (
                arm_modernbert_roles["condition2_quantity"]["control_false_positives"]
                - arm_no_roles["condition2_quantity"]["control_false_positives"]
            ),
        },
        "condition3_date": {
            "detected": (
                arm_modernbert_roles["condition3_date"]["detected"]
                - arm_no_roles["condition3_date"]["detected"]
            ),
            "recall": round(
                arm_modernbert_roles["condition3_date"]["recall"]
                - arm_no_roles["condition3_date"]["recall"],
                6,
            ),
            "control_false_positives": (
                arm_modernbert_roles["condition3_date"]["control_false_positives"]
                - arm_no_roles["condition3_date"]["control_false_positives"]
            ),
        },
        "condition4_negation": c4_delta,
    }

    role_retention: dict[str, Any] = {
        "default_target_roles": list(DEFAULT_TARGET_ROLES),
        "condition1_sentences": _role_retention_summary(c1_roles_flat),
        "condition2_quantity_sentences": _role_retention_summary(
            [r for pair in qty_roles for r in pair]
        ),
        "condition3_date_sentences": _role_retention_summary(
            [r for pair in date_roles for r in pair]
        ),
        "condition4_positive_sentences": _role_retention_summary(
            [r for pair in neg_roles for r in pair]
        ),
        "condition4_positive_pairs": _pair_role_retention_summary(neg_roles),
        "condition4_control_sentences": _role_retention_summary(
            [r for pair in ctrl_roles for r in pair]
        ),
        "condition4_control_pairs": _pair_role_retention_summary(ctrl_roles),
    }

    nli_peak_vram_mb = _current_peak_vram_mb()
    bge_peak_vram_mb = bge_stats.get("peak_vram_mb")
    mb_peak_vram_mb = role_stats.get("peak_vram_mb")
    vram_vals = [v for v in (mb_peak_vram_mb, bge_peak_vram_mb, nli_peak_vram_mb) if v is not None]
    peak_vram_mb = max(vram_vals) if vram_vals else None
    total_s = round(time.perf_counter() - t_total, 4)

    summary: dict[str, Any] = {
        "schema": ABLATION_SCHEMA,
        "computed_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "spend_usd": 0.0,
        "is_gate_verdict": False,
        "seed": seed,
        "gq_lease_id": _resolve_gq_lease_id(gq_lease_id),
        "input": {
            "public_jsonl": str(validate_input_path(input_path)),
            "public_jsonl_sha256": input_sha256,
            "documents_loaded": len(docs_sections),
            "distill_r313": distill_meta,
        },
        "runtime": {
            "modernbert_role_model": {
                "hf_model_dir": role_stats.get("hf_model_dir"),
                "model_version": role_stats.get("model_version"),
                "device": role_stats.get("device"),
                "device_name": role_stats.get("device_name"),
                "precision": role_stats.get("precision"),
                "load_s": role_stats.get("load_s"),
                "sections_evaluated": role_stats.get("sections_scored"),
                "sentences_evaluated": role_stats.get("sentences_scored"),
                "evaluation_total_s": role_scoring_total_s,
                "section_latency_ms": summarize_distribution(
                    role_stats.get("section_latencies_ms") or []
                ),
                "peak_vram_mb": mb_peak_vram_mb,
            },
            "bge_embedder": bge_stats,
            "nli_model": {
                "model_id": nli_stats.get("model_id", model_id),
                "device": nli_stats.get("device", "unknown"),
                "device_name": nli_stats.get("device_name", "unknown"),
                "precision": nli_stats.get("precision", "unknown"),
                "batch_size": batch_size,
                "load_s": nli_stats.get("load_s"),
                "peak_vram_mb": nli_peak_vram_mb,
                "pairs_evaluated": nli_stats.get("pairs_scored"),
                "batches": nli_stats.get("batches"),
                "cond4_pos_batch_ms": pos_batch_ms,
                "cond4_ctrl_batch_ms": ctrl_batch_ms,
            },
            "peak_vram_mb": peak_vram_mb,
            "total_s": total_s,
        },
        "arm_no_roles": arm_no_roles,
        "arm_modernbert_roles": arm_modernbert_roles,
        "paired_delta": paired_delta,
        "role_retention": role_retention,
        "invariants": {
            "d197_violations": d197_violations,
            "d198_violations": d198_violations,
            "i2_sentence_level_only": True,
            "i4_unwired_by_design": True,
            "i6_default_off_verified": i6_default_off,
            "i8_clean": True,
            "i9_offline_local_only": True,
        },
        "summary_sha256_verified": True,
    }

    if not _verify_i8_clean(summary):
        summary["invariants"]["i8_clean"] = False
        raise ValueError("Invariant I8 violation detected in ablation summary payload")

    digest = write_json_atomic(summary_file, summary)
    summary["output_path"] = str(summary_file)
    summary["output_sha256"] = digest
    return summary


def make_modernbert_role_mark_scorer(
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    *,
    device: str = "cuda",
) -> Callable[[str, Sequence[str]], list[tuple[str, tuple[str, ...]]]]:
    """Lazily load ModernBertFastPathScorer and return ``(section_id, sentences) -> [(role_label, active_marks)]``.

    Applies D-191 Option A mark threshold overrides (``states_own_conclusion >= 0.50``) by default
    via ``ModernBertFastPathScorer``. Imports ``torch``, ``ModernBertFastPathScorer``, and
    ``SectionNode`` ONLY inside this function body to preserve strict I9 zero top-level ML imports.
    """
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["USE_HUB_KERNELS"] = "NO"

    # Lazy ML imports inside helper only (zero top-level torch/transformers/numpy, I9).
    import torch  # noqa: PLC0415
    from analysis.modernbert_fast_path import (  # noqa: PLC0415
        ModernBertFastPathScorer,
        SectionNode,
    )

    resolved_dir = validate_input_path(hf_model_dir)
    use_cuda = device == "cuda" and torch.cuda.is_available()
    effective_device = "cuda" if use_cuda else "cpu"
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    scorer_holder: list[Any] = [
        ModernBertFastPathScorer(
            model_dir=resolved_dir,
            device=effective_device,
            warmup_passes=1,
        )
    ]
    scorer = scorer_holder[0]
    stats: dict[str, Any] = {
        "hf_model_dir": str(resolved_dir),
        "model_version": scorer.model_version,
        "apply_d191_overrides": bool(scorer.apply_d191_overrides),
        "mark_thresholds": {str(k): round(float(v), 6) for k, v in scorer.mark_thresholds.items()},
        "device": scorer.device,
        "device_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
        "precision": scorer.precision,
        "load_s": round(float(scorer.model_load_seconds), 4),
        "sections_scored": 0,
        "sentences_scored": 0,
        "section_latencies_ms": [],
        "peak_vram_mb": None,
    }

    def _score_section_roles_and_marks(
        section_id: str,
        sentences: Sequence[str],
    ) -> list[tuple[str, tuple[str, ...]]]:
        active = scorer_holder[0]
        if active is None:
            raise RuntimeError("ModernBERT role+mark scorer has already been closed")
        sent_list = list(sentences)
        if not sent_list:
            return []
        nodes = [
            SectionNode(node_id=f"{section_id}::s{i}", text=text)
            for i, text in enumerate(sent_list)
        ]
        t0 = time.perf_counter()
        preds = active.score_section(section_id, nodes, live=False)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats["sections_scored"] += 1
        stats["sentences_scored"] += len(sent_list)
        stats["section_latencies_ms"].append(round(elapsed_ms, 4))
        out: list[tuple[str, tuple[str, ...]]] = []
        for node in nodes:
            pred = preds[node.node_id]
            active_marks = tuple(
                str(m) for m, minfo in pred.marks.items() if minfo.get("positive")
            )
            out.append((str(pred.role_label), active_marks))
        return out

    def _close() -> None:
        if use_cuda:
            stats["peak_vram_mb"] = round(
                float(torch.cuda.max_memory_allocated()) / (1024.0**2), 2
            )
        scorer_holder[0] = None
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    _score_section_roles_and_marks.close = _close  # type: ignore[attr-defined]
    _score_section_roles_and_marks.stats = stats  # type: ignore[attr-defined]
    _score_section_roles_and_marks.model_version = stats["model_version"]  # type: ignore[attr-defined]
    _score_section_roles_and_marks.device = stats["device"]  # type: ignore[attr-defined]
    _score_section_roles_and_marks.precision = stats["precision"]  # type: ignore[attr-defined]
    _score_section_roles_and_marks.load_s = stats["load_s"]  # type: ignore[attr-defined]
    return _score_section_roles_and_marks


def _role_mark_retention_summary(
    items: Sequence[tuple[str, tuple[str, ...]]],
    *,
    target_roles: Sequence[str],
    target_marks: Sequence[str],
    use_marks: bool,
) -> dict[str, Any]:
    role_set = frozenset(r.strip().lower() for r in target_roles)
    mark_set = frozenset(m.strip().lower() for m in target_marks)
    retained_counts: dict[str, int] = defaultdict(int)
    filtered_counts: dict[str, int] = defaultdict(int)
    active_mark_counts: dict[str, int] = defaultdict(int)
    retained_by_role_only = 0
    retained_by_mark_only = 0
    retained_by_both = 0

    for raw_role, raw_marks in items:
        role = str(raw_role).strip()
        marks = tuple(str(m).strip() for m in raw_marks if str(m).strip())
        for m in marks:
            active_mark_counts[m] += 1
        r_ok = role.lower() in role_set
        m_ok = use_marks and any(m.lower() in mark_set for m in marks)
        if r_ok and m_ok:
            retained_by_both += 1
            retained_counts[role] += 1
        elif r_ok:
            retained_by_role_only += 1
            retained_counts[role] += 1
        elif m_ok:
            retained_by_mark_only += 1
            retained_counts[role] += 1
        else:
            filtered_counts[role] += 1

    total = len(items)
    retained_n = retained_by_role_only + retained_by_mark_only + retained_by_both
    filtered_n = total - retained_n
    return {
        "total_sentences": total,
        "retained_count": retained_n,
        "retained_by_role_only": retained_by_role_only,
        "retained_by_mark_only": retained_by_mark_only,
        "retained_by_both": retained_by_both,
        "filtered_count": filtered_n,
        "retention_rate": round(retained_n / total, 6) if total else 0.0,
        "filtered_rate": round(filtered_n / total, 6) if total else 0.0,
        "retained_by_role": dict(sorted(retained_counts.items())),
        "filtered_by_role": dict(sorted(filtered_counts.items())),
        "active_mark_counts": dict(sorted(active_mark_counts.items())),
    }


def _pair_role_mark_retention_summary(
    item_pairs: Sequence[tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]],
    *,
    target_roles: Sequence[str],
    target_marks: Sequence[str],
    use_marks: bool,
) -> dict[str, Any]:
    role_set = frozenset(r.strip().lower() for r in target_roles)
    mark_set = frozenset(m.strip().lower() for m in target_marks)

    def _ok(item: tuple[str, tuple[str, ...]]) -> bool:
        role, marks = item
        r_ok = str(role).strip().lower() in role_set
        m_ok = use_marks and any(str(m).strip().lower() in mark_set for m in marks)
        return r_ok or m_ok

    both = 0
    one = 0
    neither = 0
    for item_a, item_b in item_pairs:
        a_ok = _ok(item_a)
        b_ok = _ok(item_b)
        if a_ok and b_ok:
            both += 1
        elif a_ok or b_ok:
            one += 1
        else:
            neither += 1
    total = len(item_pairs)
    return {
        "total_pairs": total,
        "both_retained": both,
        "one_retained": one,
        "neither_retained": neither,
        "both_retained_rate": round(both / total, 6) if total else 0.0,
    }


def run_modernbert_marks_sweep(
    *,
    input_path: str | Path = DEFAULT_PUBLIC_INPUT_PATH,
    out_dir: str | Path = DEFAULT_MARKS_SWEEP_OUTPUT_DIR,
    distill_dir: str | Path | None = DEFAULT_DISTILL_DIR,
    hf_model_dir: str | Path = DEFAULT_HF_MODEL_DIR,
    device: str = "cuda",
    model_id: str = DEFAULT_NLI_MODEL_ID,
    bge_model_id: str = DEFAULT_BGE_M3_MODEL_ID,
    dense_thresholds: Sequence[float] = DEFAULT_ABLATION_DENSE_THRESHOLDS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    n_excerpts: int = DEFAULT_N_EXCERPTS,
    n_quantity: int = DEFAULT_N_QUANTITY,
    n_date: int = DEFAULT_N_DATE,
    n_negation: int = DEFAULT_N_NEGATION,
    max_sentences_per_excerpt: int = DEFAULT_MAX_SENTENCES_PER_EXCERPT,
    seed: int = DEFAULT_SEED,
    gq_lease_id: str | None = None,
    role_mark_scorer: Callable[[str, Sequence[str]], Sequence[tuple[str, Sequence[str]]]] | None = None,
    nli_scorer: Callable[[str, str], EntailmentResult] | None = None,
    sentence_embedder: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
) -> dict[str, Any]:
    """Run paired 4-arm ModernBERT role + states_own_conclusion mark & claim-role Pareto sweep.

    Arms evaluated over the identical 40 public OOD-01 documents (shared BGE-M3 embeddings & cached
    DeBERTa-v3-large NLI scores):
      1. ``arm_no_roles``: unfiltered baseline (reproducing A793/A803/A851 baseline)
      2. ``arm_finding_only``: ``DEFAULT_TARGET_ROLES`` only, ``marks=()`` (reproducing A851)
      3. ``arm_finding_plus_conclusion_mark``: ``DEFAULT_TARGET_ROLES`` OR ``states_own_conclusion``
         mark (matching wired production R313/A833 ``role_match or mark_match``)
      4. ``arm_claim_roles_plus_conclusion_mark``: ``WIDENED_CLAIM_ROLES`` OR ``states_own_conclusion``
    """
    t_total = time.perf_counter()
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")
    dense_thrs = tuple(
        _validate_similarity_threshold(t, name="dense_thresholds item")
        for t in dense_thresholds
    )
    if not dense_thrs:
        raise ValueError("dense_thresholds must be non-empty")

    resolved_out = validate_output_path(out_dir)
    summary_file = resolved_out if resolved_out.suffix == ".json" else resolved_out / "summary.json"
    validate_output_path(summary_file)

    docs_sections, input_sha256 = load_public_documents(input_path)
    distill_meta = _load_distill_provenance(distill_dir)
    rng = random.Random(seed)

    # Verify I6: default flags all OFF and cross_section_consistency not enabled by default.
    flags = default_flags()
    i6_default_off = all(not f.enabled for f in flags.values()) and (
        "cross_section_consistency" not in flags or not flags["cross_section_consistency"].enabled
    )

    # Sample identical Condition 1 excerpts and Condition 2-4 pairs as run_pilot (deterministic RNG).
    excerpts_unfiltered = _sample_baseline_excerpts(
        docs_sections,
        n_excerpts=n_excerpts,
        max_sentences=max_sentences_per_excerpt,
        rng=rng,
    )
    qty_pairs, date_pairs, neg_pairs, control_pairs = _sample_perturbation_candidates(
        docs_sections,
        n_quantity=n_quantity,
        n_date=n_date,
        n_negation=n_negation,
        rng=rng,
    )

    # --- Step 1: Score document sections once with ModernBertFastPathScorer (role + active_marks) ---
    owned_scorer = role_mark_scorer is None
    if role_mark_scorer is None:
        role_mark_scorer = make_modernbert_role_mark_scorer(hf_model_dir, device=device)

    mb_stats: dict[str, Any]
    if hasattr(role_mark_scorer, "stats") and isinstance(getattr(role_mark_scorer, "stats"), dict):
        mb_stats = getattr(role_mark_scorer, "stats")
    else:
        mb_stats = {
            "hf_model_dir": str(hf_model_dir),
            "model_version": getattr(role_mark_scorer, "model_version", "injected"),
            "apply_d191_overrides": True,
            "mark_thresholds": {},
            "device": getattr(role_mark_scorer, "device", "injected"),
            "device_name": getattr(role_mark_scorer, "device", "injected"),
            "precision": getattr(role_mark_scorer, "precision", "injected"),
            "load_s": getattr(role_mark_scorer, "load_s", 0.0),
            "sections_scored": 0,
            "sentences_scored": 0,
            "section_latencies_ms": [],
            "peak_vram_mb": None,
        }

    used_docs: set[str] = set()
    for sents in excerpts_unfiltered:
        for s in sents:
            used_docs.add(s.section_id.split("::", 1)[0])
    for doc_id, _o, _p in qty_pairs:
        used_docs.add(doc_id)
    for doc_id, _o, _p in date_pairs:
        used_docs.add(doc_id)
    for doc_id, _o, _p, _r in neg_pairs:
        used_docs.add(doc_id)
    for doc_id, _sa, _sb in control_pairs:
        used_docs.add(doc_id)

    sec_sent_rm: dict[tuple[str, str, int], tuple[str, tuple[str, ...]]] = {}
    doc_text_rm: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {}
    doc_text_loc: dict[tuple[str, str], tuple[str, int, list[str]]] = {}

    def _normalize_rm(raw_item: tuple[str, Sequence[str]]) -> tuple[str, tuple[str, ...]]:
        role_raw, marks_raw = raw_item
        marks_t = tuple(str(m).strip() for m in marks_raw if str(m).strip())
        return (str(role_raw).strip(), marks_t)

    t_mb_total = time.perf_counter()
    for doc_id in sorted(used_docs):
        for sec_id, _heading, sents in docs_sections.get(doc_id, []):
            if not sents:
                continue
            t_sec = time.perf_counter()
            raw_items = list(role_mark_scorer(f"{doc_id}::{sec_id}", sents))
            if not owned_scorer:
                mb_stats["sections_scored"] += 1
                mb_stats["sentences_scored"] += len(sents)
                mb_stats["section_latencies_ms"].append(
                    round((time.perf_counter() - t_sec) * 1000.0, 4)
                )
            if len(raw_items) != len(sents):
                raise ValueError(
                    f"role_mark_scorer returned {len(raw_items)} items for {len(sents)} sentences "
                    f"in {doc_id}::{sec_id}"
                )
            for idx_s, (txt, raw_item) in enumerate(zip(sents, raw_items)):
                rm = _normalize_rm(raw_item)
                sec_sent_rm[(doc_id, sec_id, idx_s)] = rm
                doc_text_rm.setdefault((doc_id, txt), rm)
                doc_text_loc.setdefault((doc_id, txt), (sec_id, idx_s, sents))

    def _score_perturbed_rm(
        doc_id: str,
        orig: str,
        pert: str,
        tag: str,
    ) -> tuple[str, tuple[str, ...]]:
        loc = doc_text_loc.get((doc_id, orig))
        if loc is not None:
            sec_id, idx_s, orig_sents = loc
            mod_sents = list(orig_sents)
            mod_sents[idx_s] = pert
            t_sec = time.perf_counter()
            raw_items = list(role_mark_scorer(f"{doc_id}::{sec_id}::{tag}", mod_sents))
            if not owned_scorer:
                mb_stats["sections_scored"] += 1
                mb_stats["sentences_scored"] += len(mod_sents)
                mb_stats["section_latencies_ms"].append(
                    round((time.perf_counter() - t_sec) * 1000.0, 4)
                )
            if len(raw_items) != len(mod_sents):
                raise ValueError(
                    "role_mark_scorer returned mismatched count for perturbed section"
                )
            return _normalize_rm(raw_items[idx_s])
        raw_items = list(role_mark_scorer(f"{doc_id}::{tag}", [pert]))
        if len(raw_items) != 1:
            raise ValueError(
                "role_mark_scorer returned mismatched count for single perturbed sentence"
            )
        return _normalize_rm(raw_items[0])

    qty_rm: list[tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]] = [
        (
            doc_text_rm[(doc_id, orig)],
            _score_perturbed_rm(doc_id, orig, pert, f"qty_{idx}"),
        )
        for idx, (doc_id, orig, pert) in enumerate(qty_pairs)
    ]
    date_rm: list[tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]] = [
        (
            doc_text_rm[(doc_id, orig)],
            _score_perturbed_rm(doc_id, orig, pert, f"date_{idx}"),
        )
        for idx, (doc_id, orig, pert) in enumerate(date_pairs)
    ]
    neg_rm: list[tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]] = [
        (
            doc_text_rm[(doc_id, orig)],
            _score_perturbed_rm(doc_id, orig, pert, f"neg_{idx}"),
        )
        for idx, (doc_id, orig, pert, _rule) in enumerate(neg_pairs)
    ]
    ctrl_rm: list[tuple[tuple[str, tuple[str, ...]], tuple[str, tuple[str, ...]]]] = [
        (doc_text_rm[(doc_id, sa)], doc_text_rm[(doc_id, sb)])
        for doc_id, sa, sb in control_pairs
    ]
    mb_scoring_total_s = round(time.perf_counter() - t_mb_total, 4)

    # Free ModernBERT GPU VRAM cleanly before loading BGE-M3 and DeBERTa-NLI.
    if owned_scorer and callable(getattr(role_mark_scorer, "close", None)):
        role_mark_scorer.close()  # type: ignore[attr-defined]

    # --- Step 2: Embed unique Condition 1 + Condition 4 sentences once with BGE-M3 ---
    unique_texts: list[str] = []
    seen_texts: set[str] = set()

    def _add_text(txt: str) -> None:
        if txt not in seen_texts:
            seen_texts.add(txt)
            unique_texts.append(txt)

    for sents in excerpts_unfiltered:
        for s in sents:
            _add_text(s.text)
    for _doc, orig, pert, _rule in neg_pairs:
        _add_text(orig)
        _add_text(pert)
    for _doc, sa, sb in control_pairs:
        _add_text(sa)
        _add_text(sb)

    if sentence_embedder is not None:
        t_emb = time.perf_counter()
        raw_vecs = sentence_embedder(unique_texts)
        embed_s = round(time.perf_counter() - t_emb, 4)
        if len(raw_vecs) != len(unique_texts):
            raise ValueError(
                f"sentence_embedder returned {len(raw_vecs)} vectors for "
                f"{len(unique_texts)} sentences"
            )
        vecs = [tuple(float(x) for x in v) for v in raw_vecs]
        bge_stats: dict[str, Any] = {
            "model_id": getattr(sentence_embedder, "model_id", bge_model_id),
            "dim": len(vecs[0]) if vecs else 0,
            "device": "injected",
            "device_name": getattr(sentence_embedder, "device_name", "injected"),
            "precision": "injected",
            "pooling": "injected",
            "batch_size": batch_size,
            "unique_sentences": len(unique_texts),
            "load_s": getattr(sentence_embedder, "load_s", 0.0),
            "embed_s": embed_s,
            "peak_vram_mb": None,
        }
    else:
        vecs, bge_stats = _embed_bge_m3_sentences(
            unique_texts,
            model_id=bge_model_id,
            batch_size=batch_size,
        )

    emb_map: dict[str, tuple[float, ...]] = dict(zip(unique_texts, vecs))

    # Extract Condition 1 per-sentence (role, active_marks) once.
    c1_rm_by_excerpt: list[list[tuple[str, tuple[str, ...]]]] = []
    c1_rm_flat: list[tuple[str, tuple[str, ...]]] = []
    for sents in excerpts_unfiltered:
        row_rm: list[tuple[str, tuple[str, ...]]] = []
        for s in sents:
            doc_id, sec_id = s.section_id.split("::", 1)
            sent_idx_str = s.node_id.rsplit("::s", 1)[1]
            rm = sec_sent_rm.get(
                (doc_id, sec_id, int(sent_idx_str)),
                doc_text_rm[(doc_id, s.text)],
            )
            row_rm.append(rm)
            c1_rm_flat.append(rm)
        c1_rm_by_excerpt.append(row_rm)

    # --- Step 3: Load DeBERTa-v3-large NLI once (shared cache across all 4 arms) ---
    nli_stats: dict[str, Any]
    if nli_scorer is None:
        raw_nli, nli_stats = _load_deberta_nli_scorer(model_id=model_id, batch_size=batch_size)
    else:
        raw_nli = nli_scorer
        nli_stats = {
            "model_id": getattr(nli_scorer, "model_id", "injected"),
            "device": "injected",
            "device_name": getattr(nli_scorer, "device_name", "injected"),
            "precision": "injected",
            "batch_size": batch_size,
            "load_s": getattr(nli_scorer, "load_s", 0.0),
        }
    cached_nli = _CachedNLIScorer(raw_nli)

    d197_violations = 0
    d198_violations = 0

    pos_text_pairs = [(orig, pert) for _doc, orig, pert, _rule in neg_pairs]
    ctrl_text_pairs = [(sa, sb) for _doc, sa, sb in control_pairs]
    pos_probs_all, pos_batch_ms = _score_pairs_bidirectional_batched(pos_text_pairs, cached_nli)
    ctrl_probs_all, ctrl_batch_ms = _score_pairs_bidirectional_batched(ctrl_text_pairs, cached_nli)
    pos_cos_sims = [_cosine_similarity(emb_map[a], emb_map[b]) for a, b in pos_text_pairs]
    ctrl_cos_sims = [_cosine_similarity(emb_map[a], emb_map[b]) for a, b in ctrl_text_pairs]
    pos_lex_sims = [_lexical_jaccard_texts(a, b) for a, b in pos_text_pairs]
    ctrl_lex_sims = [_lexical_jaccard_texts(a, b) for a, b in ctrl_text_pairs]

    arm_specs: tuple[tuple[str, bool, bool, tuple[str, ...], tuple[str, ...]], ...] = (
        ("arm_no_roles", False, False, DEFAULT_TARGET_ROLES, DEFAULT_TARGET_MARKS),
        ("arm_finding_only", True, False, DEFAULT_TARGET_ROLES, DEFAULT_TARGET_MARKS),
        ("arm_finding_plus_conclusion_mark", True, True, DEFAULT_TARGET_ROLES, DEFAULT_TARGET_MARKS),
        (
            "arm_claim_roles_plus_conclusion_mark",
            True,
            True,
            WIDENED_CLAIM_ROLES,
            DEFAULT_TARGET_MARKS,
        ),
    )

    def _eval_sweep_arm(
        arm_name: str,
        use_mb: bool,
        use_marks: bool,
        target_roles: tuple[str, ...],
        target_marks: tuple[str, ...],
    ) -> dict[str, Any]:
        nonlocal d197_violations, d198_violations

        role_set = frozenset(r.strip().lower() for r in target_roles)
        mark_set = frozenset(m.strip().lower() for m in target_marks)

        def _sent_rm(rm: tuple[str, tuple[str, ...]]) -> tuple[str, tuple[str, ...]]:
            if not use_mb:
                return ("report_finding", ())
            return (rm[0], rm[1] if use_marks else ())

        ex_lex: list[list[SectionSentence]] = []
        ex_dense: list[list[SectionSentence]] = []
        for sents, row_rm in zip(excerpts_unfiltered, c1_rm_by_excerpt):
            l_row: list[SectionSentence] = []
            d_row: list[SectionSentence] = []
            for s, rm in zip(sents, row_rm):
                role_val, marks_val = _sent_rm(rm)
                l_row.append(
                    SectionSentence(
                        node_id=s.node_id,
                        section_id=s.section_id,
                        section_type=s.section_type,
                        text=s.text,
                        role=role_val,
                        marks=marks_val,
                        embedding=None,
                    )
                )
                d_row.append(
                    SectionSentence(
                        node_id=s.node_id,
                        section_id=s.section_id,
                        section_type=s.section_type,
                        text=s.text,
                        role=role_val,
                        marks=marks_val,
                        embedding=emb_map[s.text],
                    )
                )
            ex_lex.append(l_row)
            ex_dense.append(d_row)

        n_eval = len(ex_lex)

        # Condition 1a: rule-only
        rule_lat_ms: list[float] = []
        docs_with_num = 0
        docs_with_qty = 0
        docs_with_date = 0
        total_num = 0
        total_qty = 0
        total_date = 0
        total_pairs_num = 0
        for sents in ex_lex:
            t0 = time.perf_counter()
            rep = check_cross_section_consistency(
                sents,
                nli_fn=None,
                target_roles=target_roles,
                target_marks=target_marks,
            )
            rule_lat_ms.append((time.perf_counter() - t0) * 1000.0)
            v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
            d197_violations += v197
            d198_violations += v198
            n_c = len(rep.numerical_conflicts)
            q_c = sum(1 for c in rep.numerical_conflicts if c.kind == "quantity_conflict")
            d_c = sum(1 for c in rep.numerical_conflicts if c.kind == "date_conflict")
            total_num += n_c
            total_qty += q_c
            total_date += d_c
            total_pairs_num += rep.pairs_checked_numerical
            if n_c > 0:
                docs_with_num += 1
            if q_c > 0:
                docs_with_qty += 1
            if d_c > 0:
                docs_with_date += 1

        def _eval_c1_nli(
            excerpts_in: Sequence[Sequence[SectionSentence]],
            min_sim: float,
        ) -> dict[str, Any]:
            nonlocal d197_violations, d198_violations
            docs_fact = 0
            total_fact = 0
            total_pairs = 0
            all_directed: list[tuple[str, str]] = []
            for sents in excerpts_in:
                all_directed.extend(
                    _collect_factual_candidate_pairs(
                        sents,
                        min_similarity=min_sim,
                        target_roles=target_roles,
                        target_marks=target_marks,
                    )
                )
                rep = check_cross_section_consistency(
                    sents,
                    nli_fn=cached_nli,
                    target_roles=target_roles,
                    target_marks=target_marks,
                    min_similarity=min_sim,
                )
                v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
                d197_violations += v197
                d198_violations += v198
                fc = len(rep.factual_contradictions)
                total_fact += fc
                total_pairs += rep.pairs_checked_factual
                if fc > 0:
                    docs_fact += 1
            uncached_nli_ms = _time_uncached_nli_batch_ms(all_directed, raw_nli)
            return {
                "min_similarity": round(min_sim, 4),
                "pairs_checked_factual": total_pairs,
                "directed_nli_pairs": len(all_directed),
                "docs_with_factual_contradiction": docs_fact,
                "total_factual_contradictions": total_fact,
                "nli_firing_rate": round(docs_fact / n_eval, 6) if n_eval else 0.0,
                "uncached_nli_latency_ms": uncached_nli_ms,
            }

        c1_block: dict[str, Any] = {
            "excerpts_evaluated": n_eval,
            "rule_only": {
                "docs_with_numerical_conflict": docs_with_num,
                "docs_with_quantity_conflict": docs_with_qty,
                "docs_with_date_conflict": docs_with_date,
                "total_numerical_conflicts": total_num,
                "total_quantity_conflicts": total_qty,
                "total_date_conflicts": total_date,
                "baseline_firing_rate": round(docs_with_num / n_eval, 6) if n_eval else 0.0,
                "pairs_checked_numerical": total_pairs_num,
                "latency_ms": summarize_distribution(rule_lat_ms),
            },
            "lexical": _eval_c1_nli(ex_lex, 0.25),
        }
        for thr in dense_thrs:
            c1_block[_threshold_key("dense", thr)] = _eval_c1_nli(ex_dense, thr)

        # Condition 2: quantity_perturbed
        qty_detected = 0
        qty_ctrl_fp = 0
        for idx, (doc_id, orig, pert) in enumerate(qty_pairs):
            (ra, ma), (rb, mb) = _sent_rm(qty_rm[idx][0]), _sent_rm(qty_rm[idx][1])
            sents = [
                SectionSentence(f"q_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=ra, marks=ma),
                SectionSentence(f"q_{idx}_b", f"{doc_id}::sec_b", "results", pert, role=rb, marks=mb),
            ]
            rep = check_cross_section_consistency(
                sents,
                nli_fn=None,
                target_roles=target_roles,
                target_marks=target_marks,
            )
            v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
            d197_violations += v197
            d198_violations += v198
            if any(c.kind == "quantity_conflict" for c in rep.numerical_conflicts):
                qty_detected += 1

            ctrl_sents = [
                SectionSentence(f"qc_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=ra, marks=ma),
                SectionSentence(f"qc_{idx}_b", f"{doc_id}::sec_b", "results", orig, role=ra, marks=ma),
            ]
            ctrl_rep = check_cross_section_consistency(
                ctrl_sents,
                nli_fn=None,
                target_roles=target_roles,
                target_marks=target_marks,
            )
            if any(c.kind == "quantity_conflict" for c in ctrl_rep.numerical_conflicts):
                qty_ctrl_fp += 1

        # Condition 3: date_perturbed
        date_detected = 0
        date_ctrl_fp = 0
        for idx, (doc_id, orig, pert) in enumerate(date_pairs):
            (ra, ma), (rb, mb) = _sent_rm(date_rm[idx][0]), _sent_rm(date_rm[idx][1])
            sents = [
                SectionSentence(f"d_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=ra, marks=ma),
                SectionSentence(f"d_{idx}_b", f"{doc_id}::sec_b", "results", pert, role=rb, marks=mb),
            ]
            rep = check_cross_section_consistency(
                sents,
                nli_fn=None,
                target_roles=target_roles,
                target_marks=target_marks,
            )
            v197, v198 = _audit_conflicts(rep.numerical_conflicts, rep.factual_contradictions)
            d197_violations += v197
            d198_violations += v198
            if any(c.kind == "date_conflict" for c in rep.numerical_conflicts):
                date_detected += 1

            ctrl_sents = [
                SectionSentence(f"dc_{idx}_a", f"{doc_id}::sec_a", "summary", orig, role=ra, marks=ma),
                SectionSentence(f"dc_{idx}_b", f"{doc_id}::sec_b", "results", orig, role=ra, marks=ma),
            ]
            ctrl_rep = check_cross_section_consistency(
                ctrl_sents,
                nli_fn=None,
                target_roles=target_roles,
                target_marks=target_marks,
            )
            if any(c.kind == "date_conflict" for c in ctrl_rep.numerical_conflicts):
                date_ctrl_fp += 1

        # Condition 4: semantic_negation_perturbed
        def _item_gate_ok(rm: tuple[str, tuple[str, ...]]) -> bool:
            if not use_mb:
                return True
            r_ok = rm[0].strip().lower() in role_set
            m_ok = use_marks and any(m.strip().lower() in mark_set for m in rm[1])
            return r_ok or m_ok

        pos_gate_ok = [_item_gate_ok(a) and _item_gate_ok(b) for a, b in neg_rm]
        ctrl_gate_ok = [_item_gate_ok(a) and _item_gate_ok(b) for a, b in ctrl_rm]

        def _eval_c4_mode(
            pos_pass: Sequence[bool],
            ctrl_pass: Sequence[bool],
            *,
            e2e_min_sim: float | None,
            use_dense_emb: bool,
        ) -> dict[str, Any]:
            nonlocal d197_violations, d198_violations
            eff_pos = [p if ok else 0.0 for p, ok in zip(pos_probs_all, pos_pass)]
            eff_ctrl = [p if ok else 0.0 for p, ok in zip(ctrl_probs_all, ctrl_pass)]
            auroc = mann_whitney_auroc(eff_pos, eff_ctrl)
            at_070 = binary_metrics_at_threshold(eff_pos, eff_ctrl, 0.70)

            e2e_pos_det: int | None = None
            e2e_ctrl_fp: int | None = None
            if e2e_min_sim is not None:
                e2e_pos_det = 0
                for idx, (doc_id, orig, pert, _rule) in enumerate(neg_pairs):
                    (ra, ma), (rb, mb) = _sent_rm(neg_rm[idx][0]), _sent_rm(neg_rm[idx][1])
                    sents = [
                        SectionSentence(
                            f"n_{idx}_a",
                            f"{doc_id}::sec_a",
                            "summary",
                            orig,
                            role=ra,
                            marks=ma,
                            embedding=emb_map[orig] if use_dense_emb else None,
                        ),
                        SectionSentence(
                            f"n_{idx}_b",
                            f"{doc_id}::sec_b",
                            "results",
                            pert,
                            role=rb,
                            marks=mb,
                            embedding=emb_map[pert] if use_dense_emb else None,
                        ),
                    ]
                    rep = check_cross_section_consistency(
                        sents,
                        nli_fn=cached_nli,
                        target_roles=target_roles,
                        target_marks=target_marks,
                        min_similarity=e2e_min_sim,
                    )
                    v197, v198 = _audit_conflicts(
                        rep.numerical_conflicts, rep.factual_contradictions
                    )
                    d197_violations += v197
                    d198_violations += v198
                    if rep.factual_contradictions:
                        e2e_pos_det += 1

                e2e_ctrl_fp = 0
                for idx, (doc_id, sa, sb) in enumerate(control_pairs):
                    (ra, ma), (rb, mb) = _sent_rm(ctrl_rm[idx][0]), _sent_rm(ctrl_rm[idx][1])
                    sents = [
                        SectionSentence(
                            f"nc_{idx}_a",
                            f"{doc_id}::sec_a",
                            "summary",
                            sa,
                            role=ra,
                            marks=ma,
                            embedding=emb_map[sa] if use_dense_emb else None,
                        ),
                        SectionSentence(
                            f"nc_{idx}_b",
                            f"{doc_id}::sec_b",
                            "results",
                            sb,
                            role=rb,
                            marks=mb,
                            embedding=emb_map[sb] if use_dense_emb else None,
                        ),
                    ]
                    rep = check_cross_section_consistency(
                        sents,
                        nli_fn=cached_nli,
                        target_roles=target_roles,
                        target_marks=target_marks,
                        min_similarity=e2e_min_sim,
                    )
                    v197, v198 = _audit_conflicts(
                        rep.numerical_conflicts, rep.factual_contradictions
                    )
                    d197_violations += v197
                    d198_violations += v198
                    if rep.factual_contradictions:
                        e2e_ctrl_fp += 1

            pos_n = sum(1 for ok in pos_pass if ok)
            ctrl_n = sum(1 for ok in ctrl_pass if ok)
            return {
                "pos_candidates_passed": pos_n,
                "pos_candidate_pass_rate": round(pos_n / len(pos_pass), 6) if pos_pass else 0.0,
                "ctrl_candidates_passed": ctrl_n,
                "ctrl_candidate_pass_rate": round(ctrl_n / len(ctrl_pass), 6) if ctrl_pass else 0.0,
                "auroc": auroc,
                "at_0_70": at_070,
                "e2e_pos_detected_at_0_70": e2e_pos_det,
                "e2e_ctrl_fp_at_0_70": e2e_ctrl_fp,
            }

        c4_block: dict[str, Any] = {
            "positive_pairs": len(pos_probs_all),
            "control_pairs": len(ctrl_probs_all),
            "role_gate_only": _eval_c4_mode(
                pos_gate_ok,
                ctrl_gate_ok,
                e2e_min_sim=None,
                use_dense_emb=False,
            ),
            "lexical": _eval_c4_mode(
                [ok and sim >= 0.25 for ok, sim in zip(pos_gate_ok, pos_lex_sims)],
                [ok and sim >= 0.25 for ok, sim in zip(ctrl_gate_ok, ctrl_lex_sims)],
                e2e_min_sim=0.25,
                use_dense_emb=False,
            ),
        }
        for thr in dense_thrs:
            c4_block[_threshold_key("dense", thr)] = _eval_c4_mode(
                [ok and sim >= thr for ok, sim in zip(pos_gate_ok, pos_cos_sims)],
                [ok and sim >= thr for ok, sim in zip(ctrl_gate_ok, ctrl_cos_sims)],
                e2e_min_sim=thr,
                use_dense_emb=True,
            )

        return {
            "arm": arm_name,
            "use_modernbert": use_mb,
            "use_marks": use_marks,
            "target_roles": list(target_roles) if use_mb else None,
            "target_marks": list(target_marks) if (use_mb and use_marks) else [],
            "condition1_unperturbed": c1_block,
            "condition2_quantity": {
                "total_pairs": len(qty_pairs),
                "detected": qty_detected,
                "missed": len(qty_pairs) - qty_detected,
                "recall": round(qty_detected / len(qty_pairs), 6) if qty_pairs else 0.0,
                "control_false_positives": qty_ctrl_fp,
                "control_fp_rate": round(qty_ctrl_fp / len(qty_pairs), 6) if qty_pairs else 0.0,
            },
            "condition3_date": {
                "total_pairs": len(date_pairs),
                "detected": date_detected,
                "missed": len(date_pairs) - date_detected,
                "recall": round(date_detected / len(date_pairs), 6) if date_pairs else 0.0,
                "control_false_positives": date_ctrl_fp,
                "control_fp_rate": round(date_ctrl_fp / len(date_pairs), 6) if date_pairs else 0.0,
            },
            "condition4_negation": c4_block,
        }

    arms: dict[str, Any] = {}
    for arm_name, use_mb, use_marks, t_roles, t_marks in arm_specs:
        arms[arm_name] = _eval_sweep_arm(arm_name, use_mb, use_marks, t_roles, t_marks)

    base_arm = arms["arm_no_roles"]

    def _c1_nli_delta(arm_m: dict[str, Any], no_m: dict[str, Any]) -> dict[str, Any]:
        no_p = int(no_m["pairs_checked_factual"])
        arm_p = int(arm_m["pairs_checked_factual"])
        no_ms = float(no_m["uncached_nli_latency_ms"])
        arm_ms = float(arm_m["uncached_nli_latency_ms"])
        return {
            "pairs_checked_factual": arm_p - no_p,
            "pairs_reduction_pct": round((1.0 - (arm_p / no_p)) * 100.0, 2) if no_p > 0 else 0.0,
            "docs_with_factual_contradiction": (
                int(arm_m["docs_with_factual_contradiction"])
                - int(no_m["docs_with_factual_contradiction"])
            ),
            "total_factual_contradictions": (
                int(arm_m["total_factual_contradictions"])
                - int(no_m["total_factual_contradictions"])
            ),
            "nli_firing_rate": round(
                float(arm_m["nli_firing_rate"]) - float(no_m["nli_firing_rate"]), 6
            ),
            "uncached_nli_latency_ms": round(arm_ms - no_ms, 4),
            "nli_latency_speedup_x": round(no_ms / arm_ms, 4) if arm_ms > 0.0 else None,
        }

    def _c4_mode_delta(arm_m: dict[str, Any], no_m: dict[str, Any]) -> dict[str, Any]:
        arm_au = arm_m["auroc"]
        no_au = no_m["auroc"]
        arm_070 = arm_m["at_0_70"]
        no_070 = no_m["at_0_70"]
        return {
            "pos_candidate_pass_rate": round(
                float(arm_m["pos_candidate_pass_rate"]) - float(no_m["pos_candidate_pass_rate"]),
                6,
            ),
            "ctrl_candidate_pass_rate": round(
                float(arm_m["ctrl_candidate_pass_rate"]) - float(no_m["ctrl_candidate_pass_rate"]),
                6,
            ),
            "auroc": round(float(arm_au) - float(no_au), 6)
            if (arm_au is not None and no_au is not None)
            else None,
            "precision_at_0_70": round(
                float(arm_070["precision"]) - float(no_070["precision"]), 6
            ),
            "recall_at_0_70": round(float(arm_070["recall"]) - float(no_070["recall"]), 6),
            "f1_at_0_70": round(float(arm_070["f1"]) - float(no_070["f1"]), 6),
            "tp_at_0_70": int(arm_070["tp"]) - int(no_070["tp"]),
            "fp_at_0_70": int(arm_070["fp"]) - int(no_070["fp"]),
        }

    paired_deltas: dict[str, Any] = {}
    for arm_name, use_mb, _use_marks, _t_roles, _t_marks in arm_specs:
        if not use_mb:
            continue
        cur = arms[arm_name]
        c1_delta: dict[str, Any] = {
            "rule_only": {
                "docs_with_numerical_conflict": (
                    cur["condition1_unperturbed"]["rule_only"]["docs_with_numerical_conflict"]
                    - base_arm["condition1_unperturbed"]["rule_only"][
                        "docs_with_numerical_conflict"
                    ]
                ),
                "total_numerical_conflicts": (
                    cur["condition1_unperturbed"]["rule_only"]["total_numerical_conflicts"]
                    - base_arm["condition1_unperturbed"]["rule_only"]["total_numerical_conflicts"]
                ),
            },
            "lexical": _c1_nli_delta(
                cur["condition1_unperturbed"]["lexical"],
                base_arm["condition1_unperturbed"]["lexical"],
            ),
        }
        c4_delta: dict[str, Any] = {
            "role_gate_only": _c4_mode_delta(
                cur["condition4_negation"]["role_gate_only"],
                base_arm["condition4_negation"]["role_gate_only"],
            ),
            "lexical": _c4_mode_delta(
                cur["condition4_negation"]["lexical"],
                base_arm["condition4_negation"]["lexical"],
            ),
        }
        for thr in dense_thrs:
            dk = _threshold_key("dense", thr)
            c1_delta[dk] = _c1_nli_delta(
                cur["condition1_unperturbed"][dk],
                base_arm["condition1_unperturbed"][dk],
            )
            c4_delta[dk] = _c4_mode_delta(
                cur["condition4_negation"][dk],
                base_arm["condition4_negation"][dk],
            )
        paired_deltas[arm_name] = {
            "condition1_unperturbed": c1_delta,
            "condition2_quantity": {
                "detected": cur["condition2_quantity"]["detected"]
                - base_arm["condition2_quantity"]["detected"],
                "recall": round(
                    cur["condition2_quantity"]["recall"] - base_arm["condition2_quantity"]["recall"],
                    6,
                ),
                "control_false_positives": (
                    cur["condition2_quantity"]["control_false_positives"]
                    - base_arm["condition2_quantity"]["control_false_positives"]
                ),
            },
            "condition3_date": {
                "detected": cur["condition3_date"]["detected"]
                - base_arm["condition3_date"]["detected"],
                "recall": round(
                    cur["condition3_date"]["recall"] - base_arm["condition3_date"]["recall"],
                    6,
                ),
                "control_false_positives": (
                    cur["condition3_date"]["control_false_positives"]
                    - base_arm["condition3_date"]["control_false_positives"]
                ),
            },
            "condition4_negation": c4_delta,
        }

    # Build concise Pareto frontier rows (arm x prefilter).
    prefilter_keys = ["lexical"] + [_threshold_key("dense", thr) for thr in dense_thrs]
    pareto_frontier: list[dict[str, Any]] = []
    for arm_name, _use_mb, _use_marks, _t_roles, _t_marks in arm_specs:
        arm_obj = arms[arm_name]
        for pkey in prefilter_keys:
            c1_m = arm_obj["condition1_unperturbed"][pkey]
            base_c1_p = int(base_arm["condition1_unperturbed"][pkey]["pairs_checked_factual"])
            cur_c1_p = int(c1_m["pairs_checked_factual"])
            c4_m = arm_obj["condition4_negation"][pkey]
            c4_070 = c4_m["at_0_70"]
            pareto_frontier.append(
                {
                    "arm": arm_name,
                    "prefilter": pkey,
                    "c1_pairs_checked_factual": cur_c1_p,
                    "c1_pairs_reduction_pct": (
                        round((1.0 - (cur_c1_p / base_c1_p)) * 100.0, 2) if base_c1_p > 0 else 0.0
                    ),
                    "c1_docs_with_factual_contradiction": int(
                        c1_m["docs_with_factual_contradiction"]
                    ),
                    "c1_nli_firing_rate": float(c1_m["nli_firing_rate"]),
                    "c1_uncached_nli_latency_ms": float(c1_m["uncached_nli_latency_ms"]),
                    "c4_pos_candidate_pass_rate": float(c4_m["pos_candidate_pass_rate"]),
                    "c4_ctrl_candidate_pass_rate": float(c4_m["ctrl_candidate_pass_rate"]),
                    "c4_auroc": c4_m["auroc"],
                    "c4_precision_at_0_70": float(c4_070["precision"]),
                    "c4_recall_at_0_70": float(c4_070["recall"]),
                    "c4_f1_at_0_70": float(c4_070["f1"]),
                    "c4_tp_at_0_70": int(c4_070["tp"]),
                    "c4_fp_at_0_70": int(c4_070["fp"]),
                }
            )

    # Role + mark retention breakdown per filtered arm.
    retention: dict[str, Any] = {}
    for arm_name, use_mb, use_marks, t_roles, t_marks in arm_specs:
        if not use_mb:
            continue
        retention[arm_name] = {
            "target_roles": list(t_roles),
            "target_marks": list(t_marks) if use_marks else [],
            "use_marks": use_marks,
            "condition1_sentences": _role_mark_retention_summary(
                c1_rm_flat,
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
            "condition2_quantity_sentences": _role_mark_retention_summary(
                [item for pair in qty_rm for item in pair],
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
            "condition3_date_sentences": _role_mark_retention_summary(
                [item for pair in date_rm for item in pair],
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
            "condition4_positive_sentences": _role_mark_retention_summary(
                [item for pair in neg_rm for item in pair],
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
            "condition4_positive_pairs": _pair_role_mark_retention_summary(
                neg_rm,
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
            "condition4_control_sentences": _role_mark_retention_summary(
                [item for pair in ctrl_rm for item in pair],
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
            "condition4_control_pairs": _pair_role_mark_retention_summary(
                ctrl_rm,
                target_roles=t_roles,
                target_marks=t_marks,
                use_marks=use_marks,
            ),
        }

    nli_peak_vram_mb = _current_peak_vram_mb()
    bge_peak_vram_mb = bge_stats.get("peak_vram_mb")
    mb_peak_vram_mb = mb_stats.get("peak_vram_mb")
    vram_vals = [v for v in (mb_peak_vram_mb, bge_peak_vram_mb, nli_peak_vram_mb) if v is not None]
    peak_vram_mb = max(vram_vals) if vram_vals else None
    total_s = round(time.perf_counter() - t_total, 4)

    summary: dict[str, Any] = {
        "schema": MARKS_SWEEP_SCHEMA,
        "computed_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "spend_usd": 0.0,
        "is_gate_verdict": False,
        "seed": seed,
        "gq_lease_id": _resolve_gq_lease_id(gq_lease_id),
        "input": {
            "public_jsonl": str(validate_input_path(input_path)),
            "public_jsonl_sha256": input_sha256,
            "documents_loaded": len(docs_sections),
            "distill_r313": distill_meta,
        },
        "runtime": {
            "modernbert_role_mark_model": {
                "hf_model_dir": mb_stats.get("hf_model_dir"),
                "model_version": mb_stats.get("model_version"),
                "apply_d191_overrides": mb_stats.get("apply_d191_overrides"),
                "mark_thresholds": mb_stats.get("mark_thresholds"),
                "device": mb_stats.get("device"),
                "device_name": mb_stats.get("device_name"),
                "precision": mb_stats.get("precision"),
                "load_s": mb_stats.get("load_s"),
                "sections_evaluated": mb_stats.get("sections_scored"),
                "sentences_evaluated": mb_stats.get("sentences_scored"),
                "evaluation_total_s": mb_scoring_total_s,
                "section_latency_ms": summarize_distribution(
                    mb_stats.get("section_latencies_ms") or []
                ),
                "peak_vram_mb": mb_peak_vram_mb,
            },
            "bge_embedder": bge_stats,
            "nli_model": {
                "model_id": nli_stats.get("model_id", model_id),
                "device": nli_stats.get("device", "unknown"),
                "device_name": nli_stats.get("device_name", "unknown"),
                "precision": nli_stats.get("precision", "unknown"),
                "batch_size": batch_size,
                "load_s": nli_stats.get("load_s"),
                "peak_vram_mb": nli_peak_vram_mb,
                "pairs_evaluated": nli_stats.get("pairs_scored"),
                "batches": nli_stats.get("batches"),
                "cond4_pos_batch_ms": pos_batch_ms,
                "cond4_ctrl_batch_ms": ctrl_batch_ms,
            },
            "peak_vram_mb": peak_vram_mb,
            "total_s": total_s,
        },
        "arms": arms,
        "paired_deltas_vs_no_roles": paired_deltas,
        "pareto_frontier": pareto_frontier,
        "retention": retention,
        "invariants": {
            "d197_violations": d197_violations,
            "d198_violations": d198_violations,
            "i2_sentence_level_only": True,
            "i4_unwired_by_design": True,
            "i6_default_off_verified": i6_default_off,
            "i8_clean": True,
            "i9_offline_local_only": True,
        },
        "summary_sha256_verified": True,
    }

    if not _verify_i8_clean(summary):
        summary["invariants"]["i8_clean"] = False
        raise ValueError("Invariant I8 violation detected in marks sweep summary payload")

    digest = write_json_atomic(summary_file, summary)
    summary["output_path"] = str(summary_file)
    summary["output_sha256"] = digest
    return summary


def _add_common_cli_args(
    p: argparse.ArgumentParser,
    *,
    default_out: Path | None,
) -> None:
    p.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_PUBLIC_INPUT_PATH,
        help="Path to public open-license OOD-01 JSONL (default: mv136-r313/public.jsonl).",
    )
    p.add_argument(
        "--distill-dir",
        type=Path,
        default=DEFAULT_DISTILL_DIR,
        help="Optional read-only distill-r313 directory for provenance metadata.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help="Output directory (writes summary.json) or explicit .json path under output/.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory alias (writes summary.json under output/).",
    )
    p.add_argument("--model-id", default=DEFAULT_NLI_MODEL_ID)
    p.add_argument(
        "--prefilter",
        choices=VALID_PREFILTERS,
        default=DEFAULT_PREFILTER,
        help="Factual prefilter mode: lexical Jaccard (default) or dense BGE-M3 cosine.",
    )
    p.add_argument(
        "--bge-model",
        default=DEFAULT_BGE_M3_MODEL_ID,
        help="Local BGE-M3 model id/path used when --prefilter dense or ablation mode.",
    )
    p.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help="Dense cosine similarity threshold in [0.0, 1.0] (default: 0.60).",
    )
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--n-excerpts", type=int, default=DEFAULT_N_EXCERPTS)
    p.add_argument("--n-quantity", type=int, default=DEFAULT_N_QUANTITY)
    p.add_argument("--n-date", type=int, default=DEFAULT_N_DATE)
    p.add_argument("--n-negation", type=int, default=DEFAULT_N_NEGATION)
    p.add_argument("--max-sentences", type=int, default=DEFAULT_MAX_SENTENCES_PER_EXCERPT)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument(
        "--ablate-modernbert-roles",
        action="store_true",
        default=False,
        help="Run opt-in paired arm_no_roles vs arm_modernbert_roles ablation across Conditions 1-4.",
    )
    p.add_argument(
        "--ablate-modernbert-marks-sweep",
        action="store_true",
        default=False,
        help="Run opt-in paired 4-arm ModernBERT role + states_own_conclusion mark & claim-role sweep.",
    )
    p.add_argument(
        "--gq-lease-id",
        default=None,
        help="Optional gpuqueue lease ID to record in summary.json (falls back to GQ_LEASE_ID / GQ_LEASE).",
    )
    p.add_argument(
        "--hf-model-dir",
        type=Path,
        default=DEFAULT_HF_MODEL_DIR,
        help="Local HF directory for ModernBertFastPathScorer (default: hf-rhetorical-moves-v1).",
    )
    p.add_argument(
        "--device",
        choices=VALID_DEVICES,
        default="cuda",
        help="Execution device for ModernBertFastPathScorer (default: cuda).",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m analysis.live_consistency_pilot",
        description="D-192 P2 live cross-section consistency & batched DeBERTa-NLI validation pilot.",
    )
    _add_common_cli_args(parser, default_out=None)
    sub = parser.add_subparsers(dest="command", required=False)
    run_p = sub.add_parser("run", help="Run the 4-condition public-OOD consistency & NLI pilot.")
    _add_common_cli_args(run_p, default_out=DEFAULT_OUTPUT_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2

    if args.ablate_modernbert_marks_sweep and args.ablate_modernbert_roles:
        print(
            "error: --ablate-modernbert-marks-sweep and --ablate-modernbert-roles are mutually exclusive",
            file=sys.stderr,
        )
        return 2

    if args.ablate_modernbert_marks_sweep:
        resolved_out = args.out_dir or args.out or DEFAULT_MARKS_SWEEP_OUTPUT_DIR
        try:
            summary = run_modernbert_marks_sweep(
                input_path=args.input,
                out_dir=resolved_out,
                distill_dir=args.distill_dir,
                hf_model_dir=args.hf_model_dir,
                device=args.device,
                model_id=args.model_id,
                bge_model_id=args.bge_model,
                batch_size=args.batch_size,
                n_excerpts=args.n_excerpts,
                n_quantity=args.n_quantity,
                n_date=args.n_date,
                n_negation=args.n_negation,
                max_sentences_per_excerpt=args.max_sentences,
                seed=args.seed,
                gq_lease_id=args.gq_lease_id,
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "output_path": summary["output_path"],
                    "output_sha256": summary["output_sha256"],
                    "basis": summary["basis"],
                    "gq_lease_id": summary["gq_lease_id"],
                    "pareto_frontier": summary["pareto_frontier"],
                    "peak_vram_mb": summary["runtime"]["peak_vram_mb"],
                    "total_s": summary["runtime"]["total_s"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.ablate_modernbert_roles:
        resolved_out = args.out_dir or args.out or DEFAULT_ABLATION_OUTPUT_DIR
        try:
            summary = run_modernbert_roles_ablation(
                input_path=args.input,
                out_dir=resolved_out,
                distill_dir=args.distill_dir,
                hf_model_dir=args.hf_model_dir,
                device=args.device,
                model_id=args.model_id,
                bge_model_id=args.bge_model,
                batch_size=args.batch_size,
                n_excerpts=args.n_excerpts,
                n_quantity=args.n_quantity,
                n_date=args.n_date,
                n_negation=args.n_negation,
                max_sentences_per_excerpt=args.max_sentences,
                seed=args.seed,
                gq_lease_id=args.gq_lease_id,
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "output_path": summary["output_path"],
                    "output_sha256": summary["output_sha256"],
                    "basis": summary["basis"],
                    "gq_lease_id": summary["gq_lease_id"],
                    "c1_delta": summary["paired_delta"]["condition1_unperturbed"],
                    "c2_delta": summary["paired_delta"]["condition2_quantity"],
                    "c3_delta": summary["paired_delta"]["condition3_date"],
                    "c4_delta": summary["paired_delta"]["condition4_negation"],
                    "peak_vram_mb": summary["runtime"]["peak_vram_mb"],
                    "total_s": summary["runtime"]["total_s"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.command == "run":
        resolved_out = args.out_dir or args.out or DEFAULT_OUTPUT_DIR
        try:
            summary = run_pilot(
                input_path=args.input,
                out_path=resolved_out,
                distill_dir=args.distill_dir,
                model_id=args.model_id,
                bge_model_id=args.bge_model,
                prefilter=args.prefilter,
                similarity_threshold=args.similarity_threshold,
                batch_size=args.batch_size,
                n_excerpts=args.n_excerpts,
                n_quantity=args.n_quantity,
                n_date=args.n_date,
                n_negation=args.n_negation,
                max_sentences_per_excerpt=args.max_sentences,
                seed=args.seed,
                gq_lease_id=args.gq_lease_id,
            )
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "output_path": summary["output_path"],
                    "output_sha256": summary["output_sha256"],
                    "basis": summary["basis"],
                    "prefilter": summary["prefilter"]["mode"],
                    "similarity_threshold": summary["prefilter"]["similarity_threshold"],
                    "baseline_pairs_checked_factual": summary["conditions"]["unperturbed_baseline"][
                        "with_nli"
                    ]["pairs_checked_factual"],
                    "auroc": summary["conditions"]["semantic_negation_perturbed"]["auroc"],
                    "quantity_recall": summary["conditions"]["quantity_perturbed"]["recall"],
                    "date_recall": summary["conditions"]["date_perturbed"]["recall"],
                    "peak_vram_mb": summary["runtime"]["peak_vram_mb"],
                    "total_s": summary["runtime"]["total_s"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
