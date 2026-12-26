"""D-192 Priority 1 (LY-01): Live RTX 3090 Public-OOD Contextual Density & Batched DeBERTa-NLI Pilot.

Offline validation pilot for ``analysis.fluff_pacing.detect_fluff`` on public
open-license OOD-01 documents (arXiv + Project Gutenberg, ``use="main"``) joined
with LLM-built move roles from ``distill-r313/labels.jsonl``.

Evaluates 3 controlled conditions over 40 sampled multi-sentence sections
(``<= 12`` sentences per section, seed-pinned):
  1. ``unperturbed_baseline``: real public OOD-01 sections run through
     ``detect_fluff`` both rule-only and with batched GPU DeBERTa-NLI
     (``entailment_fn.score_batch``) to measure baseline firing rates and latency.
  2. ``metadiscourse_inserted``: 1 deterministic framing/metadiscourse sentence
     (``role="signposting_or_metadiscourse"``, zero substantive marks, zero
     quantities) inserted into each section to measure deterministic
     ``metadiscourse_low_density`` recall and surrounding false-positive rate.
  3. ``restatement_vs_novel``: 40 sections with a deterministic context-entailed
     restatement of a preceding sentence paired against 40 non-entailed novel
     continuations from distinct public OOD-01 documents to measure batched GPU
     DeBERTa-NLI ``entailment_prob`` AUROC, F1, precision, recall, threshold
     sweep (``0.50``-``0.95``), ``peak_vram_mb``, and median/p95 latency.

Invariants:
  - I4: ``DiagnosticSignal`` carries ``confidence``, ``method_ref``, ``layer``.
  - I6: ``DEFAULT_FLUFF_FLAG`` remains default-OFF; ``analysis.signals`` is
    never mutated.
  - I8 & D-197: zero I8 banned words and zero D-197 directive terms in any
    emitted label, reason, message, or counts-only summary.
  - I9: pure-stdlib + local ``analysis.*`` at top level (zero top-level
    ``numpy``, ``torch``, or ``transformers`` imports); lazy GPU NLI loader
    enforces ``local_files_only=True``; refuses private/corpus/``test_half``
    inputs and tracked-repo outputs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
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
from analysis.signals import BANNED_WORDS, lint_non_directive_label

DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_LABELS_JSONL = Path("/work/embed-write/output/distill-r313/labels.jsonl")
DEFAULT_OUTPUT_DIR = Path("/work/embed-write/output/d192-fluff-pilot-r313")
DEFAULT_NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

DEFAULT_N_SECTIONS = 40
DEFAULT_MAX_SENTENCES = 12
DEFAULT_SEED = 192101
DEFAULT_BATCH_SIZE = 32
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

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PAREN_RE = re.compile(r"\s*[\(\[][^\)\]]{1,120}[\)\]]")
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s+|,\s+(?:while|whereas|although|though|which|and|but)\s+|,\s+)",
    re.IGNORECASE,
)
_DANGLING_LEAD_WORDS = frozenset({
    "and",
    "but",
    "or",
    "nor",
    "while",
    "whereas",
    "although",
    "though",
    "which",
    "because",
    "since",
    "that",
    "if",
    "when",
    "where",
})

# Deterministic low-concrete-density framing/metadiscourse sentences for Condition 2.
_METADISCOURSE_TEMPLATES: tuple[str, ...] = (
    "In this section, we will discuss the general approach in general terms.",
    "It is important to note that this section provides an overview of the general framework.",
    "As mentioned above, we now turn to the following general discussion.",
    "Broadly speaking, the purpose of this section is to outline the general background.",
)


@dataclass(frozen=True)
class PublicSection:
    """Immutable public OOD-01 section record."""

    doc_id: str
    section_id: str
    section_type: str
    area: str
    source: str
    sentences: tuple[SentenceInfo, ...]


@dataclass(frozen=True)
class MetadiscourseInsertedSection:
    """Section with one deterministic framing/metadiscourse sentence inserted."""

    doc_id: str
    section_id: str
    inserted_node_id: str
    inserted_index: int
    sentences: tuple[SentenceInfo, ...]


@dataclass(frozen=True)
class RestatementVsNovelPair:
    """Paired context-entailed restatement vs cross-doc novel continuation."""

    doc_id: str
    section_id: str
    anchor_node_id: str
    restatement_node_id: str
    novel_node_id: str
    novel_source_doc_id: str
    restatement_sentences: tuple[SentenceInfo, ...]
    novel_sentences: tuple[SentenceInfo, ...]
    restatement_jaccard: float
    restatement_exact_match: bool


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


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return SHA-256 hex digest."""
    out_path = validate_output_path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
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


def _token_jaccard(text_a: str, text_b: str) -> float:
    toks_a = set(_ALNUM_TOKEN_RE.findall(text_a.lower()))
    toks_b = set(_ALNUM_TOKEN_RE.findall(text_b.lower()))
    union = toks_a | toks_b
    if not union:
        return 1.0
    return round(len(toks_a & toks_b) / len(union), 6)


def load_public_sections(
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    *,
    labels_path: str | Path | None = DEFAULT_LABELS_JSONL,
) -> tuple[list[PublicSection], str, str | None]:
    """Load public open-license OOD-01 sections and optional LLM-built move roles."""
    resolved_pub = validate_public_input_path(public_jsonl)
    if not resolved_pub.is_file():
        raise FileNotFoundError(f"Public OOD JSONL not found: {resolved_pub}")

    labels_map: dict[str, str] = {}
    labels_sha256: str | None = None
    if labels_path is not None:
        resolved_labels = validate_public_input_path(labels_path)
        if not resolved_labels.is_file():
            raise FileNotFoundError(f"Labels JSONL not found: {resolved_labels}")
        label_bytes = resolved_labels.read_bytes()
        labels_sha256 = hashlib.sha256(label_bytes).hexdigest()
        for raw_line in label_bytes.decode("utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            nid = str(rec["node_id"])
            lbl = str(rec["label"])
            labels_map[nid] = lbl

    pub_bytes = resolved_pub.read_bytes()
    pub_sha256 = hashlib.sha256(pub_bytes).hexdigest()

    sections: list[PublicSection] = []
    for line_no, raw_line in enumerate(pub_bytes.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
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

    return sections, pub_sha256, labels_sha256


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

    # Prefer 1 section per distinct document first (preferring sections with >= 3 sentences).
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

    # Sort deterministically by (doc_id, section_id) and cap each section at max_sentences.
    chosen.sort(key=lambda s: (s.doc_id, s.section_id))
    bounded: list[PublicSection] = []
    for sec in chosen:
        bounded.append(
            PublicSection(
                doc_id=sec.doc_id,
                section_id=sec.section_id,
                section_type=sec.section_type,
                area=sec.area,
                source=sec.source,
                sentences=sec.sentences[:max_sentences],
            )
        )
    return bounded


def build_metadiscourse_inserted_sections(
    sampled: Sequence[PublicSection],
) -> list[MetadiscourseInsertedSection]:
    """Build Condition 2 sections with 1 deterministic framing/metadiscourse sentence inserted."""
    out: list[MetadiscourseInsertedSection] = []
    for idx, sec in enumerate(sampled):
        template_text = _METADISCOURSE_TEMPLATES[idx % len(_METADISCOURSE_TEMPLATES)]
        insert_pos = min(1, len(sec.sentences))
        inserted_nid = f"{sec.section_id}__inserted_meta_{idx:03d}"
        inserted_sent = SentenceInfo(
            node_id=inserted_nid,
            section_id=sec.section_id,
            section_type=sec.section_type,
            text=template_text,
            role="signposting_or_metadiscourse",
            marks=(),
        )
        new_sents = (
            sec.sentences[:insert_pos]
            + (inserted_sent,)
            + sec.sentences[insert_pos:]
        )
        out.append(
            MetadiscourseInsertedSection(
                doc_id=sec.doc_id,
                section_id=sec.section_id,
                inserted_node_id=inserted_nid,
                inserted_index=insert_pos,
                sentences=new_sents,
            )
        )
    return out


def make_deterministic_restatement(anchor_text: str) -> str:
    """Create a deterministic clause-extracted / shortened restatement entailed by anchor_text."""
    cleaned = _normalize_sentence(anchor_text)
    if not cleaned:
        return cleaned

    # Step 1: strip parentheticals/bracketed asides if enough content remains.
    no_paren = _normalize_sentence(_PAREN_RE.sub(" ", cleaned))
    base = no_paren if len(no_paren.split()) >= 5 else cleaned

    # Step 2: attempt clean clause extraction when multi-clause structure is present.
    clauses = [c.strip(" ,;:-") for c in _CLAUSE_SPLIT_RE.split(base) if c.strip(" ,;:-")]
    viable: list[str] = []
    for clause in clauses:
        words = clause.split()
        if len(words) < 5:
            continue
        first_word = words[0].lower().strip("\"'(")
        if first_word in _DANGLING_LEAD_WORDS:
            continue
        viable.append(clause)

    chosen = max(viable, key=lambda c: len(c.split())) if viable else base
    chosen = _normalize_sentence(chosen).rstrip(" ,;:")
    if not chosen:
        chosen = cleaned
    if chosen[0].islower():
        chosen = chosen[0].upper() + chosen[1:]
    if chosen[-1] not in ".!?":
        chosen = chosen + "."
    return chosen


def build_restatement_vs_novel_sections(
    sampled: Sequence[PublicSection],
    all_sections: Sequence[PublicSection],
    *,
    seed: int = DEFAULT_SEED,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> list[RestatementVsNovelPair]:
    """Build Condition 3 paired restatement vs cross-doc novel continuation sections."""
    by_doc_sents: dict[str, list[SentenceInfo]] = defaultdict(list)
    for sec in all_sections:
        for sent in sec.sentences:
            if len(sent.text.split()) >= 6:
                by_doc_sents[sec.doc_id].append(sent)
    # Fallback if a small test fixture has short sentences.
    if not by_doc_sents:
        for sec in all_sections:
            for sent in sec.sentences:
                by_doc_sents[sec.doc_id].append(sent)

    all_doc_ids = sorted(by_doc_sents)
    rng = random.Random(seed + 17)
    pairs: list[RestatementVsNovelPair] = []

    for idx, sec in enumerate(sampled):
        window_sents = sec.sentences[-context_window:]
        # Prefer the longest sentence in the active context window for clause extraction.
        anchor = max(window_sents, key=lambda s: len(s.text.split()))
        restatement_text = make_deterministic_restatement(anchor.text)
        rest_nid = f"{sec.section_id}__restatement_{idx:03d}"
        rest_sent = SentenceInfo(
            node_id=rest_nid,
            section_id=sec.section_id,
            section_type=sec.section_type,
            text=restatement_text,
            role="provide_background_or_context",
            marks=(),
        )

        other_docs = [d for d in all_doc_ids if d != sec.doc_id]
        if not other_docs:
            raise ValueError(f"No distinct document available for novel continuation of {sec.doc_id}")
        other_doc = rng.choice(other_docs)
        novel_src = rng.choice(by_doc_sents[other_doc])
        novel_nid = f"{sec.section_id}__novel_{idx:03d}"
        novel_sent = SentenceInfo(
            node_id=novel_nid,
            section_id=sec.section_id,
            section_type=sec.section_type,
            text=novel_src.text,
            role="provide_background_or_context",
            marks=(),
        )

        jacc = _token_jaccard(anchor.text, restatement_text)
        exact = _normalize_sentence(anchor.text).lower() == _normalize_sentence(restatement_text).lower()

        pairs.append(
            RestatementVsNovelPair(
                doc_id=sec.doc_id,
                section_id=sec.section_id,
                anchor_node_id=anchor.node_id,
                restatement_node_id=rest_nid,
                novel_node_id=novel_nid,
                novel_source_doc_id=other_doc,
                restatement_sentences=sec.sentences + (rest_sent,),
                novel_sentences=sec.sentences + (novel_sent,),
                restatement_jaccard=jacc,
                restatement_exact_match=exact,
            )
        )

    return pairs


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
    """Counts-only distribution summary (mean, median, p10, p90, p95, min, max)."""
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
    restatement_probs: Sequence[float],
    novel_probs: Sequence[float],
    thresholds: Sequence[float] = DEFAULT_SWEEP_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Sweep entailment threshold (predicted restatement iff prob >= threshold)."""
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        fthr = float(thr)
        metrics = binary_classification_metrics(
            [float(p) >= fthr for p in restatement_probs],
            [float(p) >= fthr for p in novel_probs],
        )
        rows.append({"threshold": round(fthr, 4), **metrics})
    return rows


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

    id2label = getattr(model.config, "id2label", None) or {}
    entail_idx = 0
    for idx_raw, lbl in id2label.items():
        if "entail" in str(lbl).lower():
            entail_idx = int(idx_raw)
            break

    def _score_batch(pairs: Sequence[tuple[str, str]]) -> list[float]:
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

    def _score(premise: str, hypothesis: str) -> float:
        return _score_batch([(premise, hypothesis)])[0]

    _score.score_batch = _score_batch  # type: ignore[attr-defined]
    meta: dict[str, Any] = {
        "model_id": model_id,
        "device": device,
        "device_name": device_name,
        "precision": precision,
        "load_s": load_s,
        "batch_size": batch_size,
        "local_files_only": True,
    }
    return _score, meta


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
    """Verify I6, D-197, and I8 on emitted FluffCandidate & DiagnosticSignal payloads."""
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
    for sig in signals:
        _walk_check(sig.to_payload())

    return {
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


def run_pilot(
    *,
    public_jsonl: str | Path = DEFAULT_PUBLIC_JSONL,
    labels_jsonl: str | Path | None = DEFAULT_LABELS_JSONL,
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    n_sections: int = DEFAULT_N_SECTIONS,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    seed: int = DEFAULT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_id: str = DEFAULT_NLI_MODEL_ID,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    max_concrete_density: float = DEFAULT_MAX_CONCRETE_DENSITY,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
    lease_id: str | None = None,
    nli_scorer: Callable[[str, str], float] | None = None,
    nli_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the 3-condition D-192 P1 pilot and write atomic counts-only summary.json."""
    out_path_raw = Path(out_dir)
    summary_path = (
        out_path_raw if out_path_raw.suffix == ".json" else out_path_raw / "summary.json"
    )
    resolved_summary_path = validate_output_path(summary_path)

    t_total = time.perf_counter()
    all_sections, public_sha256, labels_sha256 = load_public_sections(
        public_jsonl, labels_path=labels_jsonl
    )
    sampled = sample_public_sections(
        all_sections,
        n_sections=n_sections,
        max_sentences=max_sentences,
        seed=seed,
    )

    if nli_scorer is None:
        nli_scorer, loaded_meta = make_live_deberta_nli_fn(
            model_id=model_id, batch_size=batch_size
        )
        runtime_meta = dict(loaded_meta)
    else:
        runtime_meta = dict(nli_meta or {"model_id": model_id, "device": "injected"})

    recorder = _RecordingBatchNli(nli_scorer)

    # ------------------------------------------------------------------
    # Condition 1: unperturbed_baseline
    # ------------------------------------------------------------------
    c1_rule_lat_ms: list[float] = []
    c1_nli_lat_ms: list[float] = []
    c1_rule_candidates: list[FluffCandidate] = []
    c1_nli_candidates: list[FluffCandidate] = []
    c1_entail_probs: list[float] = []
    c1_total_sents = 0
    c1_total_nli_pairs = 0
    c1_batch_start_idx = len(recorder.batch_latencies_ms)

    for sec in sampled:
        c1_total_sents += len(sec.sentences)
        t0 = time.perf_counter()
        r_cands = detect_fluff(
            sec.sentences,
            entailment_fn=None,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        c1_rule_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        c1_rule_candidates.extend(r_cands)

        t1 = time.perf_counter()
        n_cands = detect_fluff(
            sec.sentences,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        c1_nli_lat_ms.append((time.perf_counter() - t1) * 1000.0)
        c1_nli_candidates.extend(n_cands)

        for idx in range(1, len(sec.sentences)):
            ctx = _preceding_context(sec.sentences, idx, context_window)
            if ctx:
                c1_total_nli_pairs += 1
                prob = recorder.pair_probs.get((ctx, sec.sentences[idx].text))
                if prob is not None:
                    c1_entail_probs.append(prob)

    c1_batch_lat_ms = recorder.batch_latencies_ms[c1_batch_start_idx:]
    c1_meta_count = len(c1_rule_candidates)
    c1_restatement_count = sum(
        1 for c in c1_nli_candidates if "contextual_restatement" in c.reasons
    )
    c1_combined_count = len(c1_nli_candidates)

    # ------------------------------------------------------------------
    # Condition 2: metadiscourse_inserted
    # ------------------------------------------------------------------
    c2_sections = build_metadiscourse_inserted_sections(sampled)
    c2_inserted_tp = 0
    c2_surrounding_total = 0
    c2_surrounding_flagged = 0
    c2_all_candidates: list[FluffCandidate] = []
    c2_lat_ms: list[float] = []

    for item in c2_sections:
        t0 = time.perf_counter()
        cands = detect_fluff(
            item.sentences,
            entailment_fn=None,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        c2_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        c2_all_candidates.extend(cands)
        flagged_ids = {c.node_id for c in cands}
        if item.inserted_node_id in flagged_ids:
            c2_inserted_tp += 1
        surrounding_ids = [
            s.node_id for s in item.sentences if s.node_id != item.inserted_node_id
        ]
        c2_surrounding_total += len(surrounding_ids)
        c2_surrounding_flagged += sum(1 for nid in surrounding_ids if nid in flagged_ids)

    c2_inserted_fn = len(c2_sections) - c2_inserted_tp
    c2_inserted_recall = round(c2_inserted_tp / max(1, len(c2_sections)), 6)
    c2_surrounding_fp_rate = round(
        c2_surrounding_flagged / max(1, c2_surrounding_total), 6
    )
    c2_precision = round(
        c2_inserted_tp / max(1, c2_inserted_tp + c2_surrounding_flagged), 6
    )
    c2_f1 = round(
        2.0 * c2_precision * c2_inserted_recall / (c2_precision + c2_inserted_recall)
        if (c2_precision + c2_inserted_recall) > 0.0
        else 0.0,
        6,
    )

    # ------------------------------------------------------------------
    # Condition 3: restatement_vs_novel
    # ------------------------------------------------------------------
    c3_pairs = build_restatement_vs_novel_sections(
        sampled, all_sections, seed=seed, context_window=context_window
    )
    c3_rest_probs: list[float] = []
    c3_novel_probs: list[float] = []
    c3_rest_flagged_by_detect: list[bool] = []
    c3_novel_flagged_by_detect: list[bool] = []
    c3_section_lat_ms: list[float] = []
    c3_all_candidates: list[FluffCandidate] = []
    c3_batch_start_idx = len(recorder.batch_latencies_ms)

    for pair in c3_pairs:
        t0 = time.perf_counter()
        rest_cands = detect_fluff(
            pair.restatement_sentences,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        c3_section_lat_ms.append((time.perf_counter() - t0) * 1000.0)
        c3_all_candidates.extend(rest_cands)

        rest_idx = len(pair.restatement_sentences) - 1
        rest_ctx = _preceding_context(pair.restatement_sentences, rest_idx, context_window)
        rest_prob = recorder.pair_probs[(rest_ctx, pair.restatement_sentences[rest_idx].text)]
        c3_rest_probs.append(rest_prob)
        c3_rest_flagged_by_detect.append(
            any(
                c.node_id == pair.restatement_node_id and "contextual_restatement" in c.reasons
                for c in rest_cands
            )
        )

        t1 = time.perf_counter()
        novel_cands = detect_fluff(
            pair.novel_sentences,
            entailment_fn=recorder,
            entailment_threshold=entailment_threshold,
            max_concrete_density=max_concrete_density,
            context_window=context_window,
        )
        c3_section_lat_ms.append((time.perf_counter() - t1) * 1000.0)
        c3_all_candidates.extend(novel_cands)

        novel_idx = len(pair.novel_sentences) - 1
        novel_ctx = _preceding_context(pair.novel_sentences, novel_idx, context_window)
        novel_prob = recorder.pair_probs[(novel_ctx, pair.novel_sentences[novel_idx].text)]
        c3_novel_probs.append(novel_prob)
        c3_novel_flagged_by_detect.append(
            any(
                c.node_id == pair.novel_node_id and "contextual_restatement" in c.reasons
                for c in novel_cands
            )
        )

    c3_batch_lat_ms = recorder.batch_latencies_ms[c3_batch_start_idx:]
    c3_auroc = mann_whitney_auroc(c3_rest_probs, c3_novel_probs)
    c3_default_metrics = binary_classification_metrics(
        c3_rest_flagged_by_detect, c3_novel_flagged_by_detect
    )
    c3_sweep = restatement_threshold_sweep(c3_rest_probs, c3_novel_probs)

    # Invariant verification on all emitted candidates across all 3 conditions.
    all_candidates = c1_nli_candidates + c2_all_candidates + c3_all_candidates
    invariants = _check_invariants_on_candidates(all_candidates)

    peak_vram_mb = _current_peak_vram_mb()
    total_s = round(time.perf_counter() - t_total, 4)

    distinct_docs = sorted({s.doc_id for s in sampled})
    area_counts: dict[str, int] = defaultdict(int)
    source_counts: dict[str, int] = defaultdict(int)
    for sec in sampled:
        area_counts[sec.area] += 1
        source_counts[sec.source] += 1

    summary_payload: dict[str, Any] = {
        "schema": "d192-p1-contextual-density-nli-pilot/1",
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
        "inputs": {
            "public_jsonl": str(Path(public_jsonl)),
            "public_sha256": public_sha256,
            "labels_jsonl": str(Path(labels_jsonl)) if labels_jsonl is not None else None,
            "labels_sha256": labels_sha256,
            "seed": seed,
            "n_sections": len(sampled),
            "distinct_documents": len(distinct_docs),
            "max_sentences_per_section": max_sentences,
            "area_counts": dict(sorted(area_counts.items())),
            "source_counts": dict(sorted(source_counts.items())),
        },
        "runtime": {
            "nli_model": runtime_meta,
            "peak_vram_mb": peak_vram_mb,
            "total_nli_pairs": recorder.total_pairs,
            "total_nli_batches": recorder.total_batches,
            "total_elapsed_s": total_s,
            "batch_latency_ms": summarize_distribution(recorder.batch_latencies_ms),
            "parameters": {
                "entailment_threshold": entailment_threshold,
                "max_concrete_density": max_concrete_density,
                "context_window": context_window,
            },
        },
        "conditions": {
            "unperturbed_baseline": {
                "n_sections": len(sampled),
                "n_sentences": c1_total_sents,
                "n_nli_pairs": c1_total_nli_pairs,
                "metadiscourse_low_density_count": c1_meta_count,
                "metadiscourse_low_density_rate": round(
                    c1_meta_count / max(1, c1_total_sents), 6
                ),
                "contextual_restatement_count": c1_restatement_count,
                "contextual_restatement_rate": round(
                    c1_restatement_count / max(1, c1_total_nli_pairs), 6
                ),
                "combined_candidate_count": c1_combined_count,
                "combined_candidate_rate": round(
                    c1_combined_count / max(1, c1_total_sents), 6
                ),
                "entailment_prob_distribution": summarize_distribution(c1_entail_probs),
                "rule_only_section_latency_ms": summarize_distribution(c1_rule_lat_ms),
                "nli_section_latency_ms": summarize_distribution(c1_nli_lat_ms),
                "nli_batch_latency_ms": summarize_distribution(c1_batch_lat_ms),
            },
            "metadiscourse_inserted": {
                "n_sections": len(c2_sections),
                "n_inserted": len(c2_sections),
                "inserted_tp": c2_inserted_tp,
                "inserted_fn": c2_inserted_fn,
                "inserted_recall": c2_inserted_recall,
                "surrounding_sentences": c2_surrounding_total,
                "surrounding_false_positives": c2_surrounding_flagged,
                "surrounding_false_positive_rate": c2_surrounding_fp_rate,
                "surrounding_delta_vs_baseline": c2_surrounding_flagged - c1_meta_count,
                "precision": c2_precision,
                "f1": c2_f1,
                "section_latency_ms": summarize_distribution(c2_lat_ms),
            },
            "restatement_vs_novel": {
                "n_restatement": len(c3_rest_probs),
                "n_novel": len(c3_novel_probs),
                "auroc": c3_auroc,
                "default_threshold": entailment_threshold,
                "default_threshold_metrics": c3_default_metrics,
                "restatement_entailment_distribution": summarize_distribution(
                    c3_rest_probs
                ),
                "novel_entailment_distribution": summarize_distribution(c3_novel_probs),
                "restatement_lexical_overlap": {
                    "exact_match_count": sum(
                        1 for p in c3_pairs if p.restatement_exact_match
                    ),
                    "token_jaccard_distribution": summarize_distribution(
                        [p.restatement_jaccard for p in c3_pairs]
                    ),
                },
                "threshold_sweep": c3_sweep,
                "section_latency_ms": summarize_distribution(c3_section_lat_ms),
                "batch_latency_ms": summarize_distribution(c3_batch_lat_ms),
            },
        },
        "invariants": invariants,
    }

    output_sha256 = write_json_atomic(resolved_summary_path, summary_payload)
    result = dict(summary_payload)
    result["output_path"] = str(resolved_summary_path)
    result["output_sha256"] = output_sha256
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "D-192 P1 offline public-OOD contextual density & batched DeBERTa-NLI pilot."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="Run the 3-condition validation pilot.")
    run_p.add_argument(
        "--public-jsonl",
        type=Path,
        default=DEFAULT_PUBLIC_JSONL,
        help="Path to public open-license OOD-01 JSONL.",
    )
    run_p.add_argument(
        "--labels-jsonl",
        type=Path,
        default=DEFAULT_LABELS_JSONL,
        help="Path to distill-r313 LLM-built labels.jsonl.",
    )
    run_p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (writes summary.json) or explicit .json path under output/.",
    )
    run_p.add_argument("--n-sections", type=int, default=DEFAULT_N_SECTIONS)
    run_p.add_argument("--max-sentences", type=int, default=DEFAULT_MAX_SENTENCES)
    run_p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run_p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    run_p.add_argument("--model-id", type=str, default=DEFAULT_NLI_MODEL_ID)
    run_p.add_argument(
        "--entailment-threshold",
        type=float,
        default=DEFAULT_ENTAILMENT_THRESHOLD,
    )
    run_p.add_argument("--lease-id", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        result = run_pilot(
            public_jsonl=args.public_jsonl,
            labels_jsonl=args.labels_jsonl,
            out_dir=args.out,
            n_sections=args.n_sections,
            max_sentences=args.max_sentences,
            seed=args.seed,
            batch_size=args.batch_size,
            model_id=args.model_id,
            entailment_threshold=args.entailment_threshold,
            lease_id=args.lease_id,
        )
        print(
            json.dumps(
                {
                    "output_path": result["output_path"],
                    "output_sha256": result["output_sha256"],
                    "auroc": result["conditions"]["restatement_vs_novel"]["auroc"],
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
