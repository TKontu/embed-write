"""Live public-OOD grammar-correction pilot (R313/A780, VF-05/VF-03/VF-06/VF-07/GE-04).

Exercises ``service.grammar_check`` (VF-05), ``service.support_check`` (VF-03),
``service.length_delta`` (VF-06), ``service.verify_panel`` (VF-07), and
``generation.llm_client`` (GE-04) end-to-end on public open-license OOD-01
sentences (``/work/embed-write/output/distill-r313/`` +
``/work/embed-write/output/moves/mv136-r313/public.jsonl``, read-only; zero
private corpus text, zero ``test_half``, ``$0.00`` USD) using a local
``llama-swap`` model under a ``gq`` lease.

Subcommands::

    python -m service.live_grammar_pilot build-set --distill-dir DIR --out-dir OUT
    python -m service.live_grammar_pilot run --distill-dir DIR --out-dir OUT --model "$GQ_MODEL"

Invariants enforced:

- **I4 (honest signal provenance):** every output explicitly records basis
  ``LLM-built / public-OOD synthetic perturbation provisional (expert_count=0,
  $0.00 USD, not a G-02 gate verdict)``.
- **I5 (expert decides):** grammar findings are reported only; never auto-applied
  or turned into a pass/fail gate.
- **I6 (gated capabilities default off):** ``G-02`` stays unpassed and default-OFF;
  never creates or modifies ``experiments/results/G-02.md``. Explicitly verifies
  ``build_full_panel(..., grammar_kwargs=...)`` with default ``require_gate=True``
  returns ``status="not_available"`` and invokes ``corrector_fn`` ``0`` times,
  while ``require_gate=False`` in memory returns a valid reporting-only
  ``AxisEntry``.
- **I8 / D-197 (no aggregate score):** keeps verification axes strictly separate;
  all summary keys are checked against ``analysis.signals.BANNED_WORDS`` and
  ``scripts/lint_no_aggregate.py`` clean.
- **I9 (offline local-only):** Python stdlib + local modules only; zero top-level
  ML/numpy imports; gateway URLs restricted to loopback or RFC1918 private IPv4
  with proxies and redirects disabled and bounded ``<= 4 MiB`` response reads
  enforced by ``GE-04`` ``LLMClient``.

Connections and scale:
    Standalone offline CLI pilot; unwired in live editor/proposal UI by design
    until gate ``G-02`` passes (I6). Streams ``distill-r313/documents.jsonl`` and
    ``public.jsonl`` line-by-line, retaining only bounded per-document candidate
    sentences for the sampled ``40`` documents (``80`` items total).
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
import statistics
import tempfile
import time
from typing import Any
import urllib.parse
import urllib.request

from analysis.signal_gates import DEFAULT_RESULTS_DIR
from analysis.signals import BANNED_WORDS
from generation.llm_client import LLMClient
from generation.run_record import SamplingParams
from service.grammar_check import GRAMMAR_AXIS, check_grammar
from service.length_delta import count_words, length_delta
from service.support_check import extract_support, support_diff
from service.verify_panel import AXIS_ORDER, build_full_panel

__all__ = [
    "COND_CLEAN",
    "COND_PERTURBED",
    "DEFECT_CATEGORIES",
    "DEFAULT_DISTILL_DIR",
    "DEFAULT_NUM_DOCS",
    "DEFAULT_OUT_DIR",
    "DEFAULT_PUBLIC_JSONL",
    "DEFAULT_SEED",
    "PILOT_BASIS",
    "PROMPT_MODES",
    "PROMPT_MODE_BASELINE",
    "PROMPT_MODE_CALIBRATED",
    "GrammarPilotItem",
    "build_grammar_pilot_set",
    "build_grammar_prompt",
    "compare_pilot_summaries",
    "make_llm_grammar_corrector",
    "run_grammar_pilot",
    "validate_gateway_url",
    "validate_public_input_path",
    "validate_readonly_distill_dir",
    "validate_safe_out_dir",
    "validate_safe_out_path",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_REPO_ROOT = Path("/work/embed-write")
DEFAULT_DISTILL_DIR = Path("/work/embed-write/output/distill-r313")
DEFAULT_PUBLIC_JSONL = Path("/work/embed-write/output/moves/mv136-r313/public.jsonl")
DEFAULT_OUT_DIR = Path("/work/embed-write/output/vf05-grammar-pilot-r313")
DEFAULT_GATEWAY_URL = "http://192.168.0.94:9292/v1"
DEFAULT_NUM_DOCS = 40
DEFAULT_SEED = 313780
MIN_WORDS = 10
MAX_WORDS = 35

COND_CLEAN = "clean_original"
COND_PERTURBED = "perturbed_grammar"

CAT_DUPLICATED_WORD = "duplicated_word"
CAT_ARTICLE_A_AN = "article_a_an"
CAT_SUBJECT_VERB_AUX = "subject_verb_or_aux"
CAT_MISSING_PUNCT = "missing_terminal_punct"

DEFECT_CATEGORIES: tuple[str, ...] = (
    CAT_DUPLICATED_WORD,
    CAT_ARTICLE_A_AN,
    CAT_SUBJECT_VERB_AUX,
    CAT_MISSING_PUNCT,
)

# Order rarest syntactic requirements first when allocating documents to categories.
_ALLOCATION_ORDER: tuple[str, ...] = (
    CAT_SUBJECT_VERB_AUX,
    CAT_ARTICLE_A_AN,
    CAT_MISSING_PUNCT,
    CAT_DUPLICATED_WORD,
)

PILOT_BASIS = (
    "LLM-built / public-OOD synthetic perturbation provisional "
    "(expert_count=0, $0.00 USD, not a G-02 gate verdict)"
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
_DUP_WORD_RE = re.compile(r"(?<=\s)([a-z]{2,})(?=\s)")
_ARTICLE_RE = re.compile(r"\b(a|an)\s+([a-z]{3,})\b")
_ABBREV_END_RE = re.compile(
    r"(?:(?i:\b(?:al|e\.g|i\.e|vs|etc|fig|eq|sec|dr|mr|mrs|ms|prof|no|vol)\.)|(?:\s|^)[A-Z]\.)$",
)

_SV_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(\b(?:it|this|that|he|she|which)\s+)(is)\b", re.IGNORECASE), "are"),
    (re.compile(r"(\b(?:they|we|these|those)\s+)(are)\b", re.IGNORECASE), "is"),
    (re.compile(r"(\b(?:it|this|that|he|she)\s+)(has)\b", re.IGNORECASE), "have"),
    (re.compile(r"(\b(?:they|we|these|those)\s+)(have)\b", re.IGNORECASE), "has"),
    (re.compile(r"(\b(?:it|this|that|he|she)\s+)(was)\b", re.IGNORECASE), "were"),
    (re.compile(r"(\b(?:they|we|these|those)\s+)(were)\b", re.IGNORECASE), "was"),
    (re.compile(r"(\bthere\s+)(is)(\s+a\b)", re.IGNORECASE), "are"),
    (re.compile(r"(\b[a-z]{3,}(?<!s)\s+)(is)(\s+(?:a|an|the)\b)"), "are"),
    (re.compile(r"(\b[a-z]{3,}(?<!s)\s+)(was)(\s+(?:a|an|the)\b)"), "were"),
    (re.compile(r"(\b[a-z]{3,}(?<!s)\s+)(has)(\s+(?:a|an|the|been)\b)"), "have"),
)

_CONSONANT_START_RE = re.compile(r"^[bcdfgjklmnpqrstvwxz]")
_VOWEL_START_RE = re.compile(r"^[aeio]")

PROMPT_MODE_BASELINE = "baseline"
PROMPT_MODE_CALIBRATED = "calibrated"
PROMPT_MODES: tuple[str, ...] = (PROMPT_MODE_BASELINE, PROMPT_MODE_CALIBRATED)
_MAX_JSON_SCAN_CANDIDATES = 16

_PROMPT_PREFIX = (
    "You are a conservative English copy-editor. Fix ONLY clear grammatical, "
    "subject-verb agreement, indefinite article (a/an), duplicated-word, or "
    "missing terminal punctuation errors in the sentence below. Preserve all "
    "numbers, units, proper nouns, technical terms, and wording verbatim. "
    "If the sentence is already grammatically acceptable, return it unchanged. "
    'Reply with ONLY a valid JSON object of the form {"corrected": "<sentence>"}.\n\n'
    "Sentence:\n"
)

_CALIBRATED_PROMPT_PREFIX = (
    "You are a strict minimal-edit English grammar checker.\n"
    "Check the sentence below for clear mechanical grammar errors in these four areas:\n"
    "1. Indefinite article agreement: use 'a' before a consonant sound (e.g., 'a model', "
    "'a method') and 'an' before a vowel sound (e.g., 'an observer', 'an empirical'). "
    "Check every 'a' and 'an' carefully.\n"
    "2. Subject-verb / auxiliary agreement: singular subjects take 'is/was/has' and "
    "plural subjects take 'are/were/have' (e.g., 'it are' -> 'it is', 'method are a' -> "
    "'method is a', 'result were a' -> 'result was a', 'there are a' -> 'there is a', "
    "'they is' -> 'they are', 'this have' -> 'this has').\n"
    "3. Duplicated consecutive words (e.g., 'the the' -> 'the', 'of of' -> 'of').\n"
    "4. Missing terminal punctuation at the end of the sentence (add '.').\n\n"
    "Strict preservation rules:\n"
    "- Fix ONLY clear grammatical errors like the four above. Do NOT rephrase style, "
    "word choice, commas, hyphens, or academic phrasing.\n"
    "- If the sentence is already grammatically sound, return it VERBATIM unchanged.\n"
    "- Preserve all numbers, units, percentages, proper nouns, links, citation keys, "
    "and technical terms verbatim.\n"
    "- Output ONLY a single strict JSON object on one line with no markdown fences, "
    "preamble, or commentary: "
    '{"corrected": "<sentence>"}\n\n'
    "Sentence:\n"
)

_JSON_RETRY_PROMPT_PREFIX = (
    "Your previous reply was not valid JSON. Output ONLY a single strict JSON object "
    'of the exact form {"corrected": "<sentence>"} with no markdown fences, no '
    "commentary, and no extra keys. Fix only clear mechanical grammar defects "
    "(indefinite article a/an agreement, subject-verb agreement, duplicated consecutive "
    "words, or missing terminal punctuation); otherwise return the sentence verbatim.\n\n"
    "Sentence:\n"
)


def build_grammar_prompt(
    sentence: str,
    *,
    prompt_mode: str = PROMPT_MODE_BASELINE,
) -> str:
    """Build the grammar-check prompt for the requested prompt_mode."""
    if prompt_mode == PROMPT_MODE_BASELINE:
        return _PROMPT_PREFIX + sentence
    if prompt_mode == PROMPT_MODE_CALIBRATED:
        return _CALIBRATED_PROMPT_PREFIX + sentence
    raise ValueError(
        f"unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}"
    )


@dataclass(frozen=True)
class _PublicSentence:
    node_id: str
    document_id: str
    text: str
    word_count: int
    has_support_tokens: bool


@dataclass(frozen=True)
class GrammarPilotItem:
    """One controlled evaluation item (clean or single-defect perturbed)."""

    item_id: str
    node_id: str
    document_id: str
    condition: str
    defect_category: str
    input_text: str
    reference_clean_text: str
    defect_span_start: int | None
    defect_span_end: int | None
    has_support_tokens: bool


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _has_forbidden_path_token(path: Path) -> str | None:
    for part in path.parts:
        low = part.lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in low:
                return token
    return None


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_public_input_path(path: Path | str) -> Path:
    """Refuse private/corpus/test_half inputs or inputs outside output/."""
    resolved = Path(path).resolve(strict=False)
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
    resolved = Path(distill_dir).resolve(strict=False)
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
    resolved = Path(out_dir).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused output path {out_dir}: contains forbidden private token {bad_tok!r}"
        )
    for root in (REPO_ROOT.resolve(), MAIN_REPO_ROOT.resolve()):
        if _is_relative_to(resolved, root):
            output_root = (root / "output").resolve()
            if not _is_relative_to(resolved, output_root):
                raise ValueError(
                    f"refused: output path {out_dir} lies inside tracked repository {root} "
                    "outside output/"
                )
    for ro in readonly_dirs:
        ro_resolved = Path(ro).resolve(strict=False)
        if resolved == ro_resolved or _is_relative_to(resolved, ro_resolved):
            raise ValueError(
                f"refused: output path {out_dir} targets read-only directory {ro_resolved}"
            )
    return resolved


def validate_safe_out_path(
    out_path: Path | str,
    *,
    readonly_dirs: Sequence[Path | str] = (DEFAULT_DISTILL_DIR,),
) -> Path:
    """Validate an explicit output JSON file path against private/tracked/read-only guards."""
    resolved = Path(out_path).resolve(strict=False)
    bad_tok = _has_forbidden_path_token(resolved)
    if bad_tok is not None:
        raise ValueError(
            f"refused output file path {out_path}: contains forbidden private token {bad_tok!r}"
        )
    validate_safe_out_dir(resolved.parent, readonly_dirs=readonly_dirs)
    return resolved


def validate_gateway_url(url: str) -> str:
    """Validate that a local LLM gateway URL targets loopback or RFC1918 private IPv4."""
    if not isinstance(url, str) or any(c.isspace() or ord(c) < 32 for c in url):
        raise ValueError(f"refused malformed gateway URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"refused gateway URL with unsupported scheme {parsed.scheme!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("refused gateway URL containing embedded credentials")
    if parsed.query or parsed.fragment or "?" in url or "#" in url:
        raise ValueError("refused gateway URL containing query or fragment")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("refused gateway URL without hostname")

    is_local = False
    if host == "localhost":
        is_local = True
    else:
        try:
            addr = ipaddress.ip_address(host)
            if getattr(addr, "ipv4_mapped", None) is not None:
                is_local = False
            elif addr.is_loopback:
                is_local = True
            elif isinstance(addr, ipaddress.IPv4Address) and addr.is_private:
                is_local = True
        except ValueError:
            is_local = False

    if not is_local:
        raise ValueError(
            f"refused non-local/remote gateway URL (invariant I9 local-only): {url}"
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
        raise ValueError(f"refused HTTP redirect ({code}) from local gateway")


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


def _resolve_default_gateway_url() -> str:
    raw = _read_local_env_var("LLAMASWAP_URL")
    if not raw:
        return DEFAULT_GATEWAY_URL
    cleaned = raw.rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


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


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    """Atomically write JSON with 0o600 permissions and return SHA-256 hex digest."""
    _assert_no_i8_keys(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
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
    return digest


def _segment_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    return [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]


def _load_distill_node_ids(distill_dir: Path) -> set[str]:
    docs_path = distill_dir / "documents.jsonl"
    if not docs_path.is_file():
        raise ValueError(f"missing documents.jsonl in distill_dir: {docs_path}")
    node_ids: set[str] = set()
    with docs_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{docs_path}:{lineno}: expected JSON object")
            node_id = row.get("node_id")
            if isinstance(node_id, str) and node_id:
                node_ids.add(node_id)
    if not node_ids:
        raise ValueError(f"{docs_path}: no node_ids found")
    return node_ids


def _is_well_formed_sentence(text: str) -> bool:
    if not text or "\n" in text or "\r" in text or "\t" in text:
        return False
    if not text[0].isupper():
        return False
    if text[-1] not in ".!?":
        return False
    wc = count_words(text)
    if wc < MIN_WORDS or wc > MAX_WORDS:
        return False
    return True


def _stream_eligible_public_sentences(
    *,
    distill_dir: Path,
    public_jsonl: Path,
) -> dict[str, list[_PublicSentence]]:
    """Stream public open-license OOD-01 sentences restricted to distill_dir node_ids."""
    allowed_node_ids = _load_distill_node_ids(distill_dir)
    resolved_public = validate_public_input_path(public_jsonl)

    by_doc: dict[str, list[_PublicSentence]] = defaultdict(list)
    seen_node_ids: set[str] = set()

    with resolved_public.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{resolved_public}:{lineno}: expected JSON object")

            doc_id = row.get("doc")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(f"{resolved_public}:{lineno}: missing 'doc' metadata")
            doc_low = doc_id.lower()
            for tok in FORBIDDEN_PATH_TOKENS:
                if tok in doc_low:
                    raise ValueError(
                        f"{resolved_public}:{lineno}: forbidden marker {tok!r} in doc"
                    )

            use_val = str(row.get("use", "")).strip()
            if not use_val or use_val.lower() in FORBIDDEN_USE_VALUES:
                raise ValueError(
                    f"{resolved_public}:{lineno}: invalid/forbidden 'use' value {use_val!r}"
                )
            src_val = str(row.get("source", "public")).strip()
            if src_val.lower() in FORBIDDEN_SOURCE_VALUES:
                raise ValueError(
                    f"{resolved_public}:{lineno}: forbidden 'source' value {src_val!r}"
                )

            section_id = str(row.get("section", f"row-{lineno}")).strip() or f"row-{lineno}"
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                continue

            for p_idx, para in enumerate(paragraphs):
                if not isinstance(para, dict):
                    continue
                raw_frame = para.get("frame")
                if isinstance(raw_frame, list) and all(isinstance(s, str) for s in raw_frame):
                    sents = [s.strip() for s in raw_frame if s.strip()]
                else:
                    raw_text = para.get("text", "")
                    if not isinstance(raw_text, str):
                        continue
                    sents = _segment_sentences(raw_text)

                for s_idx, sent_text in enumerate(sents):
                    node_id = f"{doc_id}__{section_id}__p{p_idx:04d}__s{s_idx:04d}"
                    if node_id in seen_node_ids:
                        node_id = f"{node_id}__r{lineno}"
                    seen_node_ids.add(node_id)
                    if node_id not in allowed_node_ids:
                        continue
                    if not _is_well_formed_sentence(sent_text):
                        continue
                    by_doc[doc_id].append(
                        _PublicSentence(
                            node_id=node_id,
                            document_id=doc_id,
                            text=sent_text,
                            word_count=count_words(sent_text),
                            has_support_tokens=len(extract_support(sent_text)) > 0,
                        )
                    )

    return dict(by_doc)


def _apply_perturbation(
    sentence: str,
    category: str,
) -> tuple[str, int, int] | None:
    """Apply a single deterministic grammatical defect; return (perturbed, start, end) or None."""
    if category == CAT_DUPLICATED_WORD:
        matches = list(_DUP_WORD_RE.finditer(sentence))
        if not matches:
            return None
        chosen = matches[len(matches) // 2]
        word = chosen.group(1)
        start, end = chosen.start(1), chosen.end(1)
        perturbed = sentence[:end] + " " + word + sentence[end:]
        return perturbed, start, start + len(word) * 2 + 1

    if category == CAT_ARTICLE_A_AN:
        for match in _ARTICLE_RE.finditer(sentence):
            article = match.group(1)
            nxt = match.group(2)
            if article == "a" and _CONSONANT_START_RE.match(nxt):
                replacement = "an"
            elif article == "an" and _VOWEL_START_RE.match(nxt):
                replacement = "a"
            else:
                continue
            start, end = match.start(1), match.end(1)
            perturbed = sentence[:start] + replacement + sentence[end:]
            return perturbed, start, start + len(replacement)
        return None

    if category == CAT_SUBJECT_VERB_AUX:
        for pattern, replacement in _SV_PATTERNS:
            match = pattern.search(sentence)
            if match is not None:
                start, end = match.start(2), match.end(2)
                perturbed = sentence[:start] + replacement + sentence[end:]
                return perturbed, start, start + len(replacement)
        return None

    if category == CAT_MISSING_PUNCT:
        if not sentence.endswith("."):
            return None
        if len(sentence) < 4 or not sentence[-2].isalnum():
            return None
        if _ABBREV_END_RE.search(sentence):
            return None
        perturbed = sentence[:-1]
        return perturbed, len(perturbed), len(perturbed)

    raise ValueError(f"unknown defect category: {category!r}")


def build_grammar_pilot_set(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    num_docs: int = DEFAULT_NUM_DOCS,
    seed: int = DEFAULT_SEED,
) -> tuple[tuple[GrammarPilotItem, ...], dict[str, Any]]:
    """Deterministically build 2*num_docs items (clean + single-defect perturbed)."""
    if isinstance(num_docs, bool) or not isinstance(num_docs, int) or num_docs < 4:
        raise ValueError("num_docs must be an int >= 4")

    resolved_distill = validate_readonly_distill_dir(distill_dir)
    by_doc = _stream_eligible_public_sentences(
        distill_dir=resolved_distill,
        public_jsonl=Path(public_jsonl),
    )
    if len(by_doc) < num_docs:
        raise ValueError(
            f"insufficient eligible public documents: found {len(by_doc)}, need {num_docs}"
        )

    rng = random.Random(seed)
    doc_ids = sorted(by_doc.keys())
    rng.shuffle(doc_ids)

    base_quota, remainder = divmod(num_docs, len(DEFECT_CATEGORIES))
    quotas: dict[str, int] = {
        cat: base_quota + (1 if idx < remainder else 0)
        for idx, cat in enumerate(DEFECT_CATEGORIES)
    }

    chosen_pairs: list[tuple[_PublicSentence, str, str, int, int]] = []
    used_docs: set[str] = set()

    for category in _ALLOCATION_ORDER:
        target = quotas[category]
        picked = 0
        # Two passes: first prefer docs that have an eligible sentence with numeric/unit support.
        for prefer_support in (True, False):
            if picked >= target:
                break
            for doc_id in doc_ids:
                if picked >= target:
                    break
                if doc_id in used_docs:
                    continue
                candidates = by_doc[doc_id]
                ordered = sorted(
                    candidates,
                    key=lambda s: (not s.has_support_tokens, s.node_id),
                )
                for sent in ordered:
                    if prefer_support and not sent.has_support_tokens:
                        continue
                    perturbed_res = _apply_perturbation(sent.text, category)
                    if perturbed_res is not None:
                        p_text, p_start, p_end = perturbed_res
                        chosen_pairs.append((sent, category, p_text, p_start, p_end))
                        used_docs.add(doc_id)
                        picked += 1
                        break
        if picked < target:
            raise ValueError(
                f"could not satisfy quota {target} for defect category {category!r} "
                f"(only found {picked} eligible documents)"
            )

    # Sort deterministically by (defect_category, document_id, node_id)
    chosen_pairs.sort(key=lambda tup: (tup[1], tup[0].document_id, tup[0].node_id))

    items: list[GrammarPilotItem] = []
    for idx, (sent, category, p_text, p_start, p_end) in enumerate(chosen_pairs):
        items.append(
            GrammarPilotItem(
                item_id=f"clean_{idx:03d}",
                node_id=sent.node_id,
                document_id=sent.document_id,
                condition=COND_CLEAN,
                defect_category="none",
                input_text=sent.text,
                reference_clean_text=sent.text,
                defect_span_start=None,
                defect_span_end=None,
                has_support_tokens=sent.has_support_tokens,
            )
        )
        items.append(
            GrammarPilotItem(
                item_id=f"perturbed_{idx:03d}",
                node_id=sent.node_id,
                document_id=sent.document_id,
                condition=COND_PERTURBED,
                defect_category=category,
                input_text=p_text,
                reference_clean_text=sent.text,
                defect_span_start=p_start,
                defect_span_end=p_end,
                has_support_tokens=sent.has_support_tokens,
            )
        )

    support_docs = sum(1 for sent, *_ in chosen_pairs if sent.has_support_tokens)
    meta = {
        "seed": seed,
        "num_docs": num_docs,
        "total_items": len(items),
        "clean_items": num_docs,
        "perturbed_items": num_docs,
        "docs_with_support_tokens": support_docs,
        "category_counts": {
            cat: sum(1 for _, c, *_ in chosen_pairs if c == cat)
            for cat in DEFECT_CATEGORIES
        },
        "word_count_range": [MIN_WORDS, MAX_WORDS],
    }
    return tuple(items), meta


def _extract_corrected_from_obj(parsed: object) -> str | None:
    if not isinstance(parsed, dict):
        return None
    if set(parsed.keys()) != {"corrected"}:
        return None
    corrected = parsed.get("corrected")
    if not isinstance(corrected, str) or not corrected.strip():
        return None
    return corrected.strip()


def _parse_corrected_json(raw_reply: str) -> str | None:
    """Strictly parse ``{"corrected": "..."}`` from an LLM reply; return None on parse error."""
    text = raw_reply.strip()
    if not text:
        return None

    # Strip a single outer markdown code fence if present.
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    extracted = _extract_corrected_from_obj(parsed)
    if extracted is not None:
        return extracted

    # Bounded strict scan for a single {"corrected": "..."} JSON object.
    decoder = json.JSONDecoder()
    pos = 0
    attempts = 0
    while attempts < _MAX_JSON_SCAN_CANDIDATES:
        idx = text.find("{", pos)
        if idx == -1:
            break
        attempts += 1
        try:
            obj, end_idx = decoder.raw_decode(text, idx)
        except ValueError:
            pos = idx + 1
            continue
        extracted = _extract_corrected_from_obj(obj)
        if extracted is not None:
            return extracted
        pos = max(idx + 1, end_idx)
    return None


def make_llm_grammar_corrector(
    *,
    gateway_url: str,
    model: str,
    prompt_mode: str = PROMPT_MODE_BASELINE,
    max_json_retries: int | None = None,
    timeout_s: float = 120.0,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> tuple[Callable[[str], str], dict[str, Any]]:
    """Build a local-only GE-04 LLMClient grammar corrector and mutable telemetry dict."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(
            f"unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}"
        )
    if max_json_retries is None:
        retries = 1 if prompt_mode == PROMPT_MODE_CALIBRATED else 0
    else:
        if isinstance(max_json_retries, bool) or not isinstance(max_json_retries, int):
            raise ValueError("max_json_retries must be an int in {0, 1}")
        if max_json_retries < 0 or max_json_retries > 1:
            raise ValueError("max_json_retries must be bounded in {0, 1}")
        retries = max_json_retries

    base = validate_gateway_url(gateway_url)
    if transport is not None:
        client = LLMClient(base, model, allow_remote=True, transport=transport)
    else:
        api_key = _read_local_env_var("LLAMASWAP_API_KEY")
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

        def _local_transport(request: urllib.request.Request) -> Any:
            if api_key:
                request.add_header("Authorization", f"Bearer {api_key}")
            return opener.open(request, timeout=timeout_s)

        client = LLMClient(base, model, allow_remote=True, transport=_local_transport)

    sampling = SamplingParams(seed=0, temperature=0.0, top_p=1.0, max_tokens=256)
    stats: dict[str, Any] = {
        "calls": 0,
        "parse_errors": 0,
        "transport_errors": 0,
        "json_retries": 0,
        "json_retry_recoveries": 0,
        "latencies_ms": [],
    }

    def _call_once(prompt: str) -> tuple[str | None, bool]:
        stats["calls"] += 1
        t0 = time.perf_counter()
        try:
            raw_reply = client.complete(prompt, sampling)
        except Exception:
            stats["transport_errors"] += 1
            stats["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
            return None, True
        stats["latencies_ms"].append((time.perf_counter() - t0) * 1000.0)
        return raw_reply, False

    def _corrector(sentence: str) -> str:
        prompt = build_grammar_prompt(sentence, prompt_mode=prompt_mode)
        raw_reply, had_transport_error = _call_once(prompt)
        if had_transport_error or raw_reply is None:
            return sentence

        parsed = _parse_corrected_json(raw_reply)
        if parsed is not None:
            return parsed

        if retries > 0:
            stats["json_retries"] += 1
            retry_reply, retry_transport_error = _call_once(
                _JSON_RETRY_PROMPT_PREFIX + sentence
            )
            if retry_transport_error or retry_reply is None:
                return sentence
            retry_parsed = _parse_corrected_json(retry_reply)
            if retry_parsed is not None:
                stats["json_retry_recoveries"] += 1
                return retry_parsed

        stats["parse_errors"] += 1
        return sentence

    return _corrector, stats


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _summarize_int_distribution(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "median": None,
            "p95": None,
            "max": None,
            "zero_count": 0,
        }
    floats = [float(v) for v in values]
    return {
        "count": len(values),
        "min": min(values),
        "median": round(float(statistics.median(floats)), 4),
        "p95": round(float(_percentile(floats, 95.0) or 0.0), 4),
        "max": max(values),
        "zero_count": sum(1 for v in values if v == 0),
    }


def _spans_overlap(
    edit_start: int,
    edit_end: int,
    defect_start: int,
    defect_end: int,
) -> bool:
    return edit_start <= defect_end and defect_start <= edit_end


def compare_pilot_summaries(
    baseline: Mapping[str, Any],
    calibrated: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute paired baseline vs calibrated counts and deltas on identical dataset settings."""
    b_ds = baseline.get("dataset", {})
    c_ds = calibrated.get("dataset", {})
    for key in ("seed", "num_docs", "total_items", "clean_items", "perturbed_items"):
        if b_ds.get(key) != c_ds.get(key):
            raise ValueError(
                f"cannot compare summaries with mismatched dataset.{key}: "
                f"{b_ds.get(key)!r} != {c_ds.get(key)!r}"
            )

    b_det = baseline["detection"]
    c_det = calibrated["detection"]
    b_vf03 = baseline["vf03_support_preservation"]
    c_vf03 = calibrated["vf03_support_preservation"]
    b_i6 = baseline["vf07_panel_i6_verification"]
    c_i6 = calibrated["vf07_panel_i6_verification"]
    b_rt = baseline["llm_runtime"]
    c_rt = calibrated["llm_runtime"]

    per_category: dict[str, dict[str, Any]] = {}
    for cat in DEFECT_CATEGORIES:
        bc = b_det["per_category"][cat]
        cc = c_det["per_category"][cat]
        per_category[cat] = {
            "n": cc["n"],
            "baseline_detected": bc["detected"],
            "calibrated_detected": cc["detected"],
            "baseline_recall": bc["recall"],
            "calibrated_recall": cc["recall"],
            "delta_recall": round(cc["recall"] - bc["recall"], 4),
            "baseline_exact_restoration_rate": bc["exact_restoration_rate"],
            "calibrated_exact_restoration_rate": cc["exact_restoration_rate"],
            "delta_exact_restoration_rate": round(
                cc["exact_restoration_rate"] - bc["exact_restoration_rate"], 4
            ),
            "baseline_span_overlap_rate": bc["span_overlap_rate"],
            "calibrated_span_overlap_rate": cc["span_overlap_rate"],
            "delta_span_overlap_rate": round(
                cc["span_overlap_rate"] - bc["span_overlap_rate"], 4
            ),
        }

    comparison: dict[str, Any] = {
        "schema": "vf05-live-grammar-pilot-comparison/1",
        "basis": PILOT_BASIS,
        "dataset": {
            "seed": c_ds["seed"],
            "num_docs": c_ds["num_docs"],
            "total_items": c_ds["total_items"],
            "clean_items": c_ds["clean_items"],
            "perturbed_items": c_ds["perturbed_items"],
        },
        "baseline_prompt_mode": baseline.get("prompt_mode", PROMPT_MODE_BASELINE),
        "calibrated_prompt_mode": calibrated.get("prompt_mode", PROMPT_MODE_CALIBRATED),
        "baseline_model": baseline.get("model"),
        "calibrated_model": calibrated.get("model"),
        "detection": {
            "baseline": {
                "tp": b_det["tp"],
                "fp": b_det["fp"],
                "tn": b_det["tn"],
                "fn": b_det["fn"],
                "precision": b_det["precision"],
                "recall": b_det["recall"],
                "f1": b_det["f1"],
                "false_positive_rate": b_det["false_positive_rate"],
                "exact_restoration_rate": b_det["exact_restoration_rate"],
                "span_overlap_rate": b_det["span_overlap_rate"],
            },
            "calibrated": {
                "tp": c_det["tp"],
                "fp": c_det["fp"],
                "tn": c_det["tn"],
                "fn": c_det["fn"],
                "precision": c_det["precision"],
                "recall": c_det["recall"],
                "f1": c_det["f1"],
                "false_positive_rate": c_det["false_positive_rate"],
                "exact_restoration_rate": c_det["exact_restoration_rate"],
                "span_overlap_rate": c_det["span_overlap_rate"],
            },
        },
        "deltas": {
            "tp": c_det["tp"] - b_det["tp"],
            "fp": c_det["fp"] - b_det["fp"],
            "tn": c_det["tn"] - b_det["tn"],
            "fn": c_det["fn"] - b_det["fn"],
            "precision": round(c_det["precision"] - b_det["precision"], 4),
            "recall": round(c_det["recall"] - b_det["recall"], 4),
            "f1": round(c_det["f1"] - b_det["f1"], 4),
            "false_positive_rate": round(
                c_det["false_positive_rate"] - b_det["false_positive_rate"], 4
            ),
            "exact_restoration_rate": round(
                c_det["exact_restoration_rate"] - b_det["exact_restoration_rate"], 4
            ),
            "span_overlap_rate": round(
                c_det["span_overlap_rate"] - b_det["span_overlap_rate"], 4
            ),
            "parse_errors": c_rt["parse_errors"] - b_rt["parse_errors"],
        },
        "per_category": per_category,
        "vf03_support_preservation": {
            "baseline_rate_all": b_vf03["preservation_rate_all"],
            "calibrated_rate_all": c_vf03["preservation_rate_all"],
            "baseline_rate_with_support": b_vf03["preservation_rate_with_support"],
            "calibrated_rate_with_support": c_vf03["preservation_rate_with_support"],
        },
        "i6_g02_default_off": {
            "baseline": bool(b_i6["g02_gate_default_off"]),
            "calibrated": bool(c_i6["g02_gate_default_off"]),
        },
        "llm_runtime": {
            "baseline_parse_errors": b_rt["parse_errors"],
            "calibrated_parse_errors": c_rt["parse_errors"],
            "calibrated_json_retries": c_rt.get("json_retries", 0),
            "calibrated_json_retry_recoveries": c_rt.get("json_retry_recoveries", 0),
            "baseline_latency_ms_median": b_rt["latency_ms"]["median"],
            "calibrated_latency_ms_median": c_rt["latency_ms"]["median"],
            "baseline_latency_ms_p95": b_rt["latency_ms"]["p95"],
            "calibrated_latency_ms_p95": c_rt["latency_ms"]["p95"],
        },
    }
    _assert_no_i8_keys(comparison)
    return comparison


def run_grammar_pilot(
    *,
    distill_dir: Path | str = DEFAULT_DISTILL_DIR,
    public_jsonl: Path | str = DEFAULT_PUBLIC_JSONL,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    out_path: Path | str | None = None,
    model: str,
    prompt_mode: str = PROMPT_MODE_BASELINE,
    max_json_retries: int | None = None,
    baseline_summary_path: Path | str | None = None,
    gateway_url: str | None = None,
    num_docs: int = DEFAULT_NUM_DOCS,
    seed: int = DEFAULT_SEED,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    transport: Callable[[urllib.request.Request], Any] | None = None,
) -> dict[str, Any]:
    """Run the full VF-05 / VF-03 / VF-06 / VF-07 / GE-04 live pilot and write summary JSON."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(
            f"unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}"
        )
    resolved_distill = validate_readonly_distill_dir(distill_dir)
    if out_path is not None:
        summary_path = validate_safe_out_path(out_path, readonly_dirs=(resolved_distill,))
    else:
        resolved_out = validate_safe_out_dir(out_dir, readonly_dirs=(resolved_distill,))
        summary_path = resolved_out / "summary.json"
    resolved_gateway = validate_gateway_url(
        gateway_url if gateway_url is not None else _resolve_default_gateway_url()
    )

    baseline_summary: dict[str, Any] | None = None
    if baseline_summary_path is not None:
        resolved_baseline = validate_public_input_path(baseline_summary_path)
        baseline_summary = json.loads(resolved_baseline.read_text(encoding="utf-8"))
        if not isinstance(baseline_summary, dict):
            raise ValueError(f"baseline summary must be a JSON object: {resolved_baseline}")

    items, set_meta = build_grammar_pilot_set(
        distill_dir=resolved_distill,
        public_jsonl=public_jsonl,
        num_docs=num_docs,
        seed=seed,
    )

    corrector_fn, runtime_stats = make_llm_grammar_corrector(
        gateway_url=resolved_gateway,
        model=model,
        prompt_mode=prompt_mode,
        max_json_retries=max_json_retries,
        transport=transport,
    )

    t_start = time.perf_counter()

    tp = fp = tn = fn = 0
    exact_restored = 0
    span_overlaps = 0
    per_cat: dict[str, dict[str, int]] = {
        cat: {"n": 0, "detected": 0, "exact_restored": 0, "span_overlap": 0}
        for cat in DEFECT_CATEGORIES
    }

    vf03_preserved_all = 0
    vf03_with_support_total = 0
    vf03_with_support_preserved = 0
    vf03_missing_items = 0
    vf03_added_items = 0

    word_deltas_clean: list[int] = []
    char_deltas_clean: list[int] = []
    word_deltas_perturbed: list[int] = []
    char_deltas_perturbed: list[int] = []

    sample_item: GrammarPilotItem | None = None
    sample_corrected: str | None = None

    for item in items:
        res = check_grammar(
            item.input_text,
            corrector_fn=corrector_fn,
            model_id=model,
        )
        if sample_item is None and item.condition == COND_PERTURBED:
            sample_item = item
            sample_corrected = res.corrected

        predicted_defect = not res.clean
        expected_defect = item.condition == COND_PERTURBED

        if expected_defect and predicted_defect:
            tp += 1
        elif not expected_defect and predicted_defect:
            fp += 1
        elif not expected_defect and not predicted_defect:
            tn += 1
        else:
            fn += 1

        if expected_defect:
            bucket = per_cat[item.defect_category]
            bucket["n"] += 1
            if predicted_defect:
                bucket["detected"] += 1
            if res.corrected == item.reference_clean_text:
                exact_restored += 1
                bucket["exact_restored"] += 1
            if (
                item.defect_span_start is not None
                and item.defect_span_end is not None
                and any(
                    _spans_overlap(
                        e.start,
                        e.end,
                        item.defect_span_start,
                        item.defect_span_end,
                    )
                    for e in res.edits
                )
            ):
                span_overlaps += 1
                bucket["span_overlap"] += 1

        # VF-03 literal support preservation against ground-truth clean reference
        sdiff = support_diff(item.reference_clean_text, res.corrected)
        if sdiff.preserved:
            vf03_preserved_all += 1
        if sdiff.missing:
            vf03_missing_items += 1
        if sdiff.added:
            vf03_added_items += 1
        if item.has_support_tokens:
            vf03_with_support_total += 1
            if sdiff.preserved:
                vf03_with_support_preserved += 1

        # VF-06 length delta between input_text and corrected output
        ld = length_delta(item.input_text, res.corrected)
        if item.condition == COND_CLEAN:
            word_deltas_clean.append(ld.word_delta)
            char_deltas_clean.append(ld.char_delta)
        else:
            word_deltas_perturbed.append(ld.word_delta)
            char_deltas_perturbed.append(ld.char_delta)

    total_s = time.perf_counter() - t_start

    # VF-05 + VF-07 I6 verification on a sample item
    assert sample_item is not None and sample_corrected is not None
    default_gate_calls = 0

    def _counting_corrector(_text: str) -> str:
        nonlocal default_gate_calls
        default_gate_calls += 1
        return sample_corrected

    panel_default = build_full_panel(
        sample_item.reference_clean_text,
        sample_item.input_text,
        grammar_kwargs={"corrector_fn": _counting_corrector, "model_id": model},
        results_dir=results_dir,
    )
    grammar_default = panel_default.entry(GRAMMAR_AXIS)

    panel_bypass = build_full_panel(
        sample_item.reference_clean_text,
        sample_item.input_text,
        grammar_kwargs={"corrector_fn": lambda _t: sample_corrected, "model_id": model},
        results_dir=results_dir,
        require_gate=False,
    )
    grammar_bypass = panel_bypass.entry(GRAMMAR_AXIS)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    n_perturbed = tp + fn
    exact_rate = exact_restored / n_perturbed if n_perturbed else 0.0
    overlap_rate = span_overlaps / n_perturbed if n_perturbed else 0.0

    per_category_report: dict[str, dict[str, Any]] = {}
    for cat in DEFECT_CATEGORIES:
        b = per_cat[cat]
        n = b["n"]
        per_category_report[cat] = {
            "n": n,
            "detected": b["detected"],
            "recall": round(b["detected"] / n, 4) if n else 0.0,
            "exact_restored": b["exact_restored"],
            "exact_restoration_rate": round(b["exact_restored"] / n, 4) if n else 0.0,
            "span_overlap_count": b["span_overlap"],
            "span_overlap_rate": round(b["span_overlap"] / n, 4) if n else 0.0,
        }

    latencies = runtime_stats["latencies_ms"]
    calls = runtime_stats["calls"]
    parse_errors = runtime_stats["parse_errors"]
    transport_errors = runtime_stats["transport_errors"]
    json_retries = runtime_stats["json_retries"]
    json_retry_recoveries = runtime_stats["json_retry_recoveries"]
    error_rate = (parse_errors + transport_errors) / len(items) if items else 0.0

    summary: dict[str, Any] = {
        "schema": "vf05-live-grammar-pilot/1",
        "computed_at": _utc_now_iso(),
        "basis": PILOT_BASIS,
        "expert_count": 0,
        "cost_usd": 0.0,
        "offline": True,
        "model": model,
        "prompt_mode": prompt_mode,
        "gateway_host": urllib.parse.urlsplit(resolved_gateway).hostname,
        "gq_lease_id": os.environ.get("GQ_LEASE_ID") or os.environ.get("GQ_LEASE"),
        "dataset": set_meta,
        "detection": {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
            "exact_restored": exact_restored,
            "exact_restoration_rate": round(exact_rate, 4),
            "span_overlap_count": span_overlaps,
            "span_overlap_rate": round(overlap_rate, 4),
            "per_category": per_category_report,
        },
        "vf03_support_preservation": {
            "items_evaluated": len(items),
            "preserved_all": vf03_preserved_all,
            "preservation_rate_all": round(vf03_preserved_all / len(items), 4),
            "items_with_support_tokens": vf03_with_support_total,
            "preserved_with_support_tokens": vf03_with_support_preserved,
            "preservation_rate_with_support": (
                round(vf03_with_support_preserved / vf03_with_support_total, 4)
                if vf03_with_support_total
                else None
            ),
            "items_with_missing_support": vf03_missing_items,
            "items_with_added_support": vf03_added_items,
        },
        "vf06_length_delta": {
            "clean_original": {
                "word_delta": _summarize_int_distribution(word_deltas_clean),
                "char_delta": _summarize_int_distribution(char_deltas_clean),
            },
            "perturbed_grammar": {
                "word_delta": _summarize_int_distribution(word_deltas_perturbed),
                "char_delta": _summarize_int_distribution(char_deltas_perturbed),
            },
        },
        "vf07_panel_i6_verification": {
            "g02_gate_default_off": grammar_default.status == "not_available"
            and default_gate_calls == 0,
            "default_require_gate_status": grammar_default.status,
            "default_require_gate_value_is_none": grammar_default.value is None,
            "default_require_gate_model_calls": default_gate_calls,
            "explicit_bypass_status": grammar_bypass.status,
            "explicit_bypass_confidence": grammar_bypass.confidence,
            "explicit_bypass_i5_reporting_only": "never auto-applied" in grammar_bypass.note,
            "panel_axes": list(AXIS_ORDER),
            "support_axis_status": panel_bypass.entry("Support preserved").status,
            "length_axis_status": panel_bypass.entry("Length delta").status,
        },
        "llm_runtime": {
            "calls": calls,
            "parse_errors": parse_errors,
            "transport_errors": transport_errors,
            "json_retries": json_retries,
            "json_retry_recoveries": json_retry_recoveries,
            "error_rate": round(error_rate, 4),
            "total_s": round(total_s, 4),
            "latency_ms": {
                "min": round(min(latencies), 2) if latencies else None,
                "median": round(float(statistics.median(latencies)), 2) if latencies else None,
                "p95": round(float(_percentile(latencies, 95.0) or 0.0), 2) if latencies else None,
                "max": round(max(latencies), 2) if latencies else None,
            },
        },
    }

    if baseline_summary is not None:
        summary["baseline_comparison"] = compare_pilot_summaries(
            baseline_summary, summary
        )

    summary_sha256 = _write_json_atomic(summary_path, summary)
    summary["summary_sha256"] = summary_sha256
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Live public-OOD VF-05 grammar-correction pilot (offline local-only)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-set", help="Build controlled 80-item perturbation set.")
    p_build.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_build.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_build.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_build.add_argument("--num-docs", type=int, default=DEFAULT_NUM_DOCS)
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_run = sub.add_parser("run", help="Run live local-LLM grammar pilot.")
    p_run.add_argument("--distill-dir", type=Path, default=DEFAULT_DISTILL_DIR)
    p_run.add_argument("--public-jsonl", type=Path, default=DEFAULT_PUBLIC_JSONL)
    p_run.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_run.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output JSON path (overrides --out-dir/summary.json).",
    )
    p_run.add_argument("--model", required=True, help="Local llama-swap model id ($GQ_MODEL)")
    p_run.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default=PROMPT_MODE_BASELINE,
        help="Prompt calibration mode (default: baseline).",
    )
    p_run.add_argument(
        "--baseline-summary",
        type=Path,
        default=None,
        help="Optional existing baseline summary.json to embed paired comparison.",
    )
    p_run.add_argument(
        "--compare-modes",
        action="store_true",
        help="Run both baseline and calibrated modes on the exact same set and output paired comparison.",
    )
    p_run.add_argument("--gateway-url", default=None, help="Local loopback/RFC1918 /v1 URL")
    p_run.add_argument("--num-docs", type=int, default=DEFAULT_NUM_DOCS)
    p_run.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_cmp = sub.add_parser(
        "compare",
        help="Compare saved baseline and calibrated summary JSON files.",
    )
    p_cmp.add_argument("--baseline", type=Path, required=True)
    p_cmp.add_argument("--calibrated", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.command == "build-set":
        resolved_out = validate_safe_out_dir(
            args.out_dir, readonly_dirs=(args.distill_dir,)
        )
        _, meta = build_grammar_pilot_set(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            num_docs=args.num_docs,
            seed=args.seed,
        )
        manifest = {
            "schema": "vf05-live-grammar-pilot-set/1",
            "computed_at": _utc_now_iso(),
            "basis": PILOT_BASIS,
            "dataset": meta,
        }
        digest = _write_json_atomic(resolved_out / "set_manifest.json", manifest)
        print(json.dumps({"set_manifest_sha256": digest, "dataset": meta}, indent=2))
        return 0

    if args.command == "compare":
        base_path = validate_public_input_path(args.baseline)
        cal_path = validate_public_input_path(args.calibrated)
        base_data = json.loads(base_path.read_text(encoding="utf-8"))
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        comparison = compare_pilot_summaries(base_data, cal_data)
        out_payload: dict[str, Any] = {"comparison": comparison}
        if args.out is not None:
            safe_out = validate_safe_out_path(args.out)
            out_payload["comparison_path"] = str(safe_out)
            out_payload["comparison_sha256"] = _write_json_atomic(safe_out, comparison)
        print(json.dumps(out_payload, indent=2))
        return 0

    if args.command == "run":
        if args.compare_modes:
            resolved_out = validate_safe_out_dir(
                args.out_dir, readonly_dirs=(args.distill_dir,)
            )
            base_path = resolved_out / "baseline_summary.json"
            cal_path = (
                validate_safe_out_path(args.out, readonly_dirs=(args.distill_dir,))
                if args.out is not None
                else resolved_out / "calibrated_summary.json"
            )
            base_summary = run_grammar_pilot(
                distill_dir=args.distill_dir,
                public_jsonl=args.public_jsonl,
                out_path=base_path,
                model=args.model,
                prompt_mode=PROMPT_MODE_BASELINE,
                gateway_url=args.gateway_url,
                num_docs=args.num_docs,
                seed=args.seed,
            )
            cal_summary = run_grammar_pilot(
                distill_dir=args.distill_dir,
                public_jsonl=args.public_jsonl,
                out_path=cal_path,
                model=args.model,
                prompt_mode=PROMPT_MODE_CALIBRATED,
                baseline_summary_path=base_path,
                gateway_url=args.gateway_url,
                num_docs=args.num_docs,
                seed=args.seed,
            )
            print(
                json.dumps(
                    {
                        "baseline_summary_path": str(base_path),
                        "baseline_summary_sha256": base_summary["summary_sha256"],
                        "calibrated_summary_path": str(cal_path),
                        "calibrated_summary_sha256": cal_summary["summary_sha256"],
                        "baseline_comparison": cal_summary["baseline_comparison"],
                    },
                    indent=2,
                )
            )
            return 0

        resolved_summary_path = (
            validate_safe_out_path(args.out, readonly_dirs=(args.distill_dir,))
            if args.out is not None
            else Path(args.out_dir).resolve() / "summary.json"
        )
        summary = run_grammar_pilot(
            distill_dir=args.distill_dir,
            public_jsonl=args.public_jsonl,
            out_dir=args.out_dir,
            out_path=args.out,
            model=args.model,
            prompt_mode=args.prompt_mode,
            baseline_summary_path=args.baseline_summary,
            gateway_url=args.gateway_url,
            num_docs=args.num_docs,
            seed=args.seed,
        )
        out_print: dict[str, Any] = {
            "summary_path": str(resolved_summary_path),
            "summary_sha256": summary["summary_sha256"],
            "prompt_mode": summary["prompt_mode"],
            "detection": summary["detection"],
            "vf03_support_preservation": summary["vf03_support_preservation"],
            "vf07_panel_i6_verification": summary["vf07_panel_i6_verification"],
            "llm_runtime": summary["llm_runtime"],
        }
        if "baseline_comparison" in summary:
            out_print["baseline_comparison"] = summary["baseline_comparison"]
        print(json.dumps(out_print, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
