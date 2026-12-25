"""D-192 Priority 1 (reconciled under D-197): DeBERTa-NLI GPU validation and ~30-sentence
contextual-density doc-review page (D-192, D-197, D-079, D-080, LP-27) on top of
``analysis.fluff_pacing``.

Commands, in order::

    python -m service.review_fluff score-nli     --out OUT [--batch-size 32] [--max-length 512]
    python -m service.review_fluff freeze        --out OUT
    python -m service.review_fluff verify-freeze --out OUT
    python -m service.review_fluff build         --out OUT --root ROOT [--page ID]
    python -m service.review_fluff read-answers  --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line; ``service.review_server`` serves what ``build`` registers (live only after
independent review and loop-manager check). OUT and ROOT must be gitignored or outside any git work tree,
and OUT may not lie inside ROOT. Private keys and freeze records stay in OUT; all commands print counts
only and never read ``test_half`` or private corpus documents. ``torch`` and ``transformers`` are imported
strictly inside ``_score_pairs_deberta`` so Gate Python imports this module with zero ML dependencies (I9).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time

from analysis.fluff_pacing import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_ENTAILMENT_THRESHOLD,
    DEFAULT_MIN_SUPPORT,
    SectionProfile,
    SentenceInfo,
    assess_section_pacing,
    detect_fluff,
    fit_pacing_envelope,
    lint_non_directive_label,
)
from service import review_placement as rp
from service.review_calibration import Refusal, _root
from service.review_pages import _register

PAGE = 'd192-fluff-r313'
TEMPLATE = rp.TEMPLATE
TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'  # shared doc-review template (D-080)
TEMPLATE_COPY = 'doc-review-template.html'
OUTPUT = Path('/work/embed-write/output')
SOURCE_NAME = 'public-ood-01'
MODEL_ID = 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'
SAMPLE_SIZE = 30
PASS_THRESHOLD = 0.80
SEED = 192001
ORDER_SEED = 192002

INPUTS = {
    'moves/mv136-r313/public.jsonl': '81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7',
    'moves/mv134-r313/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
}

CHOICES = ('low_contextual_value', 'partial_restatement', 'substantive_content')
CHOICE_LABELS = {
    'low_contextual_value': 'Low contextual value',
    'partial_restatement': 'Partial restatement or framing',
    'substantive_content': 'Substantive content',
}
OPTION_HINTS = {
    'Low contextual value': (
        'Metadiscourse or restatement that adds no new claim, evidence, or distinct point '
        'beyond the surrounding lines.'
    ),
    'Partial restatement or framing': (
        'Carries a minor point or section transition alongside framing or repetition of preceding lines.'
    ),
    'Substantive content': 'Introduces distinct information, evidence, framing, or reasoning.',
}
CATEGORIES = (
    {
        'key': 'metadiscourse',
        'label': 'Metadiscourse / low density',
        'hint': 'Metadiscourse or section-framing sentence with low concrete detail and no substantive marks',
        'color': '#0077BB',
    },
    {
        'key': 'contextual_restatement',
        'label': 'Contextual restatement',
        'hint': 'Sentence whose content appears already stated in the preceding lines',
        'color': '#EE7733',
    },
    {
        'key': 'combined_observation',
        'label': 'Metadiscourse + restatement',
        'hint': 'Matches both metadiscourse/low-density criteria and preceding-context restatement',
        'color': '#CC3311',
    },
)
TRIGGER_TO_CATEGORY = {
    'structural': 'metadiscourse',
    'entailment': 'contextual_restatement',
    'both': 'combined_observation',
}
REASON_LABELS = {
    'metadiscourse_role': 'Metadiscourse role without substantive marks',
    'low_contextual_density': 'Low concrete-entity density',
    'framing_phrase': 'Section-framing phrase',
    'contextual_restatement': 'Contextual restatement of preceding lines',
}

TITLE = 'Contextual density and restatement review (D-192 / D-197)'
SUBTITLE = (
    'Thirty highlighted sentences from open-license public drafts (discovery split only). '
    'Each highlight sits in place inside its running section text; classify whether the highlighted '
    'sentence has low contextual value, partial restatement or framing, or substantive content.'
)
QUESTION = 'Descriptive category'
NO_HEADING = 'Section without a heading'

_TELLING = re.compile(
    r'mv134|mv136|deberta|wording-m|test_half',
    re.IGNORECASE,
)
_BANNED_I8 = re.compile(
    r'\b(?:quality|qualities|score|scores|scored|scoring|correct|correctly|correctness|coherence|coherent)\b',
    re.IGNORECASE,
)
_RAW_SECTION_KEY = re.compile(r'(?:\.md#[A-Za-z0-9_-]+|#[0-9a-fA-F]{6,}\b|\bsec-\d+\b)')


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code_sha() -> str:
    return _sha(Path(__file__).read_bytes())


def _bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=1, ensure_ascii=False) + '\n').encode('utf-8')


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _template(path: Path) -> bytes:
    path = Path(path)
    if not path.is_file() or _sha(path.read_bytes()) != TEMPLATE_SHA:
        raise Refusal('refused: the template is missing or not the pinned one')
    return path.read_bytes()


def _normalize_heading(raw: str | None, *, doc: str, section_key: str) -> str:
    """Normalize a section heading; fall back to NO_HEADING if empty or a raw section/doc key."""
    text = rp.show(raw or '')
    if not text:
        return NO_HEADING
    if text == section_key:
        return NO_HEADING
    if doc and (text == doc or text.startswith(f'{doc}#')):
        return NO_HEADING
    if _RAW_SECTION_KEY.search(text):
        return NO_HEADING
    return text


def _normalize_section_type(heading: str | None) -> str:
    low = (heading or '').strip().lower()
    if not low:
        return 'other'
    if 'intro' in low:
        return 'introduction'
    if 'related' in low or 'prior work' in low or 'literature' in low:
        return 'related_work'
    if 'background' in low or 'preliminar' in low:
        return 'background'
    if 'method' in low or 'approach' in low or 'setup' in low or 'model' in low or 'design' in low:
        return 'methods'
    if 'result' in low or 'experiment' in low or 'evaluat' in low or 'finding' in low:
        return 'results'
    if 'discuss' in low or 'limit' in low or 'ablation' in low or 'analysis' in low:
        return 'discussion'
    if 'conclu' in low or 'summary' in low or 'future' in low:
        return 'conclusion'
    return 'other'


def _extract_role_and_marks(row: dict) -> tuple[str, tuple[str, ...]]:
    """Extract Wording-M primary role and active marks from a table-public.jsonl row."""
    rd = row.get('role') or {}
    soft = rd.get('soft')
    if isinstance(soft, dict) and soft:
        primary_role = max(soft.items(), key=lambda kv: (float(kv[1]), str(kv[0])))[0]
    else:
        primary_role = str(rd.get('A') or rd.get('B') or 'other')

    active_marks: list[str] = []
    for mark_name, mval in sorted((row.get('marks') or {}).items()):
        if isinstance(mval, dict):
            s = mval.get('soft')
            if (isinstance(s, (int, float)) and float(s) >= 0.5) or mval.get('A') == 'yes' or mval.get('B') == 'yes':
                active_marks.append(str(mark_name))
    return primary_role, tuple(active_marks)


def _find_span(paragraphs: list[str], sentence: str) -> tuple[int, int, int] | None:
    """Return ``(para_idx, start_char, end_char)`` of ``sentence`` in ``paragraphs``, or None."""
    if not sentence:
        return None
    for idx, text in enumerate(paragraphs):
        pos = text.find(sentence)
        if pos != -1:
            return idx, pos, pos + len(sentence)
    return None


def _quote_occurrence(block_text: str, quote: str, char_start: int) -> int:
    """Return the 1-based occurrence index of ``quote`` in ``block_text`` starting at ``char_start``."""
    occ = 0
    pos = 0
    while True:
        idx = block_text.find(quote, pos)
        if idx == -1:
            raise Refusal('refused: quote not found in block text')
        occ += 1
        if idx == char_start:
            return occ
        pos = idx + 1


def _resolve_quote(block_text: str, quote: str, occurrence: int) -> tuple[int, int] | None:
    """Mirror doc-review/1 quote+occurrence resolution; return ``(start, end)`` or None."""
    if not quote or not isinstance(occurrence, int) or occurrence < 1:
        return None
    pos = 0
    idx = -1
    for _ in range(occurrence):
        idx = block_text.find(quote, pos)
        if idx == -1:
            return None
        pos = idx + 1
    return idx, idx + len(quote)


def _load_public_inputs() -> tuple[list[dict], list[SentenceInfo], list[SectionProfile], dict[tuple[str, str], dict], dict[str, dict]]:
    """Load pinned mv136 public.jsonl and mv134 table-public.jsonl.

    Verifies SHA-256 pins and refuses if any ``test_half`` row is present.
    Returns:
      - ``records``: aligned per-sentence metadata dicts in deterministic section/sentence order
      - ``sentences``: ``SentenceInfo`` sequence for ``analysis.fluff_pacing.detect_fluff``
      - ``profiles``: ``SectionProfile`` sequence for ``fit_pacing_envelope`` / ``assess_section_pacing``
      - ``sec_cache``: ``(doc, section) -> {doc, section, heading, section_type, paragraphs}``
      - ``meta_by_node``: ``node_id -> record``
    """
    for name, want in INPUTS.items():
        path = OUTPUT / name
        if not path.is_file() or _sha(path.read_bytes()) != want:
            raise Refusal(f'refused: {name} is missing or not the pinned file')

    pub_order: list[tuple[str, str]] = []
    pub_sections: dict[tuple[str, str], dict] = {}
    with (OUTPUT / 'moves/mv136-r313/public.jsonl').open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('use') == 'test_half':
                raise Refusal('refused: test_half section found in public.jsonl; test_half must never be read')
            key = (str(row['doc']), str(row['section']))
            pub_order.append(key)
            pub_sections[key] = row

    tbl_by_sec: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with (OUTPUT / 'moves/mv134-r313/table-public.jsonl').open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('use') == 'test_half':
                raise Refusal('refused: test_half row found in table-public.jsonl; test_half must never be read')
            tbl_by_sec[(str(row['doc']), str(row['section']))].append(row)

    records: list[dict] = []
    sentences: list[SentenceInfo] = []
    profiles: list[SectionProfile] = []
    sec_cache: dict[tuple[str, str], dict] = {}
    meta_by_node: dict[str, dict] = {}

    for doc, sec_key in pub_order:
        pub = pub_sections[(doc, sec_key)]
        raw_paras = pub.get('paragraphs') or []
        rendered_paras = [rp.show(p.get('text') or '') for p in raw_paras]
        flat_sents = [str(s) for p in raw_paras for s in (p.get('frame') or ())]
        heading = _normalize_heading(pub.get('heading'), doc=doc, section_key=sec_key)
        sec_type = _normalize_section_type(pub.get('heading'))
        section_uid = f'{doc}::{sec_key}'

        sec_cache[(doc, sec_key)] = {
            'doc': doc,
            'section': sec_key,
            'heading': heading,
            'section_type': sec_type,
            'paragraphs': rendered_paras,
        }

        sec_rows = sorted(tbl_by_sec.get((doc, sec_key), ()), key=lambda r: int(r['sentence']))
        role_counts: Counter[str] = Counter()
        sec_word_count = 0

        for r in sec_rows:
            s_idx = int(r['sentence'])
            if s_idx < 0 or s_idx >= len(flat_sents):
                continue
            raw_text = flat_sents[s_idx]
            shown_text = rp.show(raw_text)
            primary_role, active_marks = _extract_role_and_marks(r)
            effective_role = 'signposting_or_metadiscourse' if 'signposting_or_metadiscourse' in active_marks else primary_role
            node_id = f'{doc}::{sec_key}::{s_idx}'
            wc = len(shown_text.split())
            role_counts[primary_role] += 1
            sec_word_count += wc

            sinfo = SentenceInfo(
                node_id=node_id,
                section_id=section_uid,
                section_type=sec_type,
                text=shown_text,
                role=effective_role,
                marks=active_marks,
                word_count=wc,
            )
            sentences.append(sinfo)
            rec = {
                'node_id': node_id,
                'doc': doc,
                'section': sec_key,
                'section_id': section_uid,
                'section_type': sec_type,
                'heading': heading,
                'sentence_idx': s_idx,
                'text': shown_text,
                'primary_role': primary_role,
                'effective_role': effective_role,
                'marks': list(active_marks),
                'word_count': wc,
            }
            records.append(rec)
            meta_by_node[node_id] = rec

        if sec_rows:
            profiles.append(
                SectionProfile(
                    doc_id=doc,
                    section_id=section_uid,
                    section_type=sec_type,
                    word_count=sec_word_count,
                    sentence_count=sum(role_counts.values()),
                    role_counts=dict(role_counts),
                )
            )

    return records, sentences, profiles, sec_cache, meta_by_node


def _build_entailment_pairs(
    sentences: list[SentenceInfo],
    *,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
) -> list[tuple[str, str, str]]:
    """Build ``(node_id, preceding_context, sentence_text)`` matching ``detect_fluff``'s exact window."""
    pairs: list[tuple[str, str, str]] = []
    active_section: str | None = None
    preceding: deque[str] = deque(maxlen=context_window)
    for sent in sentences:
        if sent.section_id != active_section:
            active_section = sent.section_id
            preceding.clear()
        if preceding:
            pairs.append((sent.node_id, ' '.join(preceding), sent.text))
        if sent.text.strip():
            preceding.append(sent.text.strip())
    return pairs


def _resolve_local_model_path(model_id: str) -> str:
    """Resolve a HuggingFace repo ID to its local cached snapshot directory if present."""
    if Path(model_id).is_dir():
        return model_id
    hub_dir = Path(
        os.environ.get('HF_HUB_CACHE')
        or (Path(os.environ['HF_HOME']) / 'hub' if 'HF_HOME' in os.environ else Path.home() / '.cache/huggingface/hub')
    )
    repo_dir = hub_dir / f'models--{model_id.replace("/", "--")}'
    snaps_dir = repo_dir / 'snapshots'
    if snaps_dir.is_dir():
        ref_main = repo_dir / 'refs' / 'main'
        if ref_main.is_file():
            rev = ref_main.read_text(encoding='utf-8').strip()
            cand = snaps_dir / rev
            if (cand / 'config.json').is_file():
                return str(cand)
        for cand in sorted(snaps_dir.iterdir()):
            if cand.is_dir() and (cand / 'config.json').is_file():
                return str(cand)
    return model_id


def _score_pairs_deberta(
    pairs: list[tuple[str, str]],
    *,
    model_id: str = MODEL_ID,
    batch_size: int = 32,
    max_length: int = 512,
) -> list[float]:
    """Score unidirectional entailment ``preceding_context => sentence`` using local DeBERTa-NLI.

    Lazy-imports ``torch`` and ``transformers`` so Gate Python imports ``service.review_fluff``
    with zero ML dependencies (invariant I9).
    """
    if not pairs:
        return []
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    resolved = _resolve_local_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(resolved, local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    id2label = getattr(model.config, 'id2label', {}) or {}
    entail_idx: int | None = None
    for idx, label in id2label.items():
        if str(label).strip().lower() == 'entailment':
            entail_idx = int(idx)
            break
    if entail_idx is None:
        raise RuntimeError(f'entailment label not found in model config id2label={id2label!r}')

    probs: list[float] = []
    use_amp = device == 'cuda'
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            enc = tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt',
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            if use_amp:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
            p_ent = torch.softmax(logits.float(), dim=-1)[:, entail_idx]
            probs.extend(float(x) for x in p_ent.cpu().tolist())
    return probs


def _classify_trigger(reasons: tuple[str, ...]) -> str:
    has_entail = 'contextual_restatement' in reasons
    has_struct = any(r != 'contextual_restatement' for r in reasons)
    if has_entail and has_struct:
        return 'both'
    if has_entail:
        return 'entailment'
    return 'structural'


def _make_lookup_entailment_fn(
    sentences: list[SentenceInfo],
    entail_by_node: dict[str, float],
    *,
    context_window: int = DEFAULT_CONTEXT_WINDOW,
):
    """Return an ``entailment_fn(ctx, sent) -> float`` backed by precomputed per-node probabilities."""
    ordered = _build_entailment_pairs(sentences, context_window=context_window)
    by_pair: dict[tuple[str, str], deque[float]] = defaultdict(deque)
    for node_id, ctx, sent in ordered:
        if node_id in entail_by_node:
            by_pair[(ctx, sent)].append(float(entail_by_node[node_id]))

    def _fn(ctx: str, sent: str) -> float:
        q = by_pair.get((ctx, sent))
        if not q:
            return 0.0
        return q.popleft() if len(q) > 1 else q[0]

    return _fn


def score_nli(
    out: str | Path,
    *,
    batch_size: int = 32,
    max_length: int = 512,
    entailment_threshold: float = DEFAULT_ENTAILMENT_THRESHOLD,
    min_support: int = DEFAULT_MIN_SUPPORT,
) -> dict:
    """Run live GPU DeBERTa-NLI unidirectional entailment + fluff_pacing diagnostics on public OOD-01."""
    out_p = Path(out)
    _root(out_p, 'output directory')
    out_p.mkdir(parents=True, exist_ok=True)

    records, sentences, profiles, _, meta_by_node = _load_public_inputs()
    triples = _build_entailment_pairs(sentences, context_window=DEFAULT_CONTEXT_WINDOW)
    text_pairs = [(ctx, sent) for _, ctx, sent in triples]

    t0 = time.monotonic()
    probs = _score_pairs_deberta(text_pairs, model_id=MODEL_ID, batch_size=batch_size, max_length=max_length)
    latency_s = round(time.monotonic() - t0, 3)

    if len(probs) != len(triples):
        raise RuntimeError(f'scorer returned {len(probs)} probabilities for {len(triples)} pairs')

    entail_by_node: dict[str, float] = {}
    score_lines: list[str] = []
    for (node_id, ctx, _), prob in zip(triples, probs, strict=True):
        prob_f = min(1.0, max(0.0, round(float(prob), 6)))
        entail_by_node[node_id] = prob_f
        m = meta_by_node[node_id]
        score_lines.append(json.dumps({
            'node_id': node_id,
            'doc': m['doc'],
            'section': m['section'],
            'sentence_idx': m['sentence_idx'],
            'entailment_prob': prob_f,
            'context_chars': len(ctx),
            'primary_role': m['primary_role'],
            'effective_role': m['effective_role'],
            'marks': m['marks'],
        }, ensure_ascii=False))

    scores_bytes = ('\n'.join(score_lines) + ('\n' if score_lines else '')).encode('utf-8')
    _atomic_write_bytes(out_p / 'nli_scores.jsonl', scores_bytes)

    entail_fn = _make_lookup_entailment_fn(sentences, entail_by_node)
    candidates = detect_fluff(
        sentences,
        entailment_fn=entail_fn,
        entailment_threshold=entailment_threshold,
        context_window=DEFAULT_CONTEXT_WINDOW,
    )

    envelope = fit_pacing_envelope(profiles, min_support=min_support)
    pacing_hints_by_metric: Counter[str] = Counter()
    sections_with_pacing_hints = 0
    for prof in profiles:
        hints = assess_section_pacing(prof, envelope, min_support=min_support)
        if hints:
            sections_with_pacing_hints += 1
            for h in hints:
                pacing_hints_by_metric[h.metric] += 1

    trigger_counts = Counter(_classify_trigger(c.reasons) for c in candidates)
    cand_records = [
        {
            'node_id': c.node_id,
            'section_id': c.section_id,
            'trigger': _classify_trigger(c.reasons),
            'reasons': list(c.reasons),
            'confidence': round(c.confidence, 6),
            'entailment_prob': round(c.entailment_prob, 6) if c.entailment_prob is not None else None,
            'matched_patterns': list(c.matched_patterns),
        }
        for c in candidates
    ]

    summary = {
        'decision': 'D-192',
        'source': SOURCE_NAME,
        'model_id': MODEL_ID,
        'documents': len({r['doc'] for r in records}),
        'sections': len(profiles),
        'sentences': len(sentences),
        'pairs_scored': len(triples),
        'entailment_threshold': entailment_threshold,
        'candidates': len(candidates),
        'by_trigger': dict(sorted(trigger_counts.items())),
        'pacing_supported_section_types': sorted(
            st for st in envelope.sections if envelope.is_supported(st, min_support=min_support)
        ),
        'sections_with_pacing_hints': sections_with_pacing_hints,
        'pacing_hints_total': sum(pacing_hints_by_metric.values()),
        'pacing_hints_by_metric': dict(sorted(pacing_hints_by_metric.items())),
        'latency_s': latency_s,
        'nli_scores_sha256': _sha(scores_bytes),
    }

    _atomic_write_bytes(out_p / 'pacing_envelope.json', _bytes(envelope.to_dict()))
    _atomic_write_bytes(out_p / 'fluff_candidates.json', _bytes({'candidates': cand_records}))
    _atomic_write_bytes(out_p / 'nli_summary.json', _bytes(summary))
    return summary


def _load_nli_scores(out: Path) -> tuple[dict[str, float], str]:
    path = out / 'nli_scores.jsonl'
    if not path.is_file():
        raise Refusal('refused: no nli_scores.jsonl; run score-nli first')
    raw = path.read_bytes()
    entail_by_node: dict[str, float] = {}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        entail_by_node[str(row['node_id'])] = float(row['entailment_prob'])
    return entail_by_node, _sha(raw)


def pool(
    sentences: list[SentenceInfo],
    entail_by_node: dict[str, float],
    sec_cache: dict[tuple[str, str], dict],
    meta_by_node: dict[str, dict],
) -> tuple[list[dict], dict]:
    """Run ``detect_fluff`` with stored NLI scores and keep candidates anchoring cleanly in paragraphs."""
    entail_fn = _make_lookup_entailment_fn(sentences, entail_by_node)
    candidates = detect_fluff(
        sentences,
        entailment_fn=entail_fn,
        entailment_threshold=DEFAULT_ENTAILMENT_THRESHOLD,
        context_window=DEFAULT_CONTEXT_WINDOW,
    )

    items: list[dict] = []
    seen_spans: set[tuple[str, str, int, int, int]] = set()
    for cand in candidates:
        meta = meta_by_node.get(cand.node_id)
        if meta is None:
            continue
        doc, sec_key = meta['doc'], meta['section']
        sec = sec_cache.get((doc, sec_key))
        if sec is None:
            continue
        span = _find_span(sec['paragraphs'], meta['text'])
        if span is None:
            continue
        para_idx, start, end = span
        span_key = (doc, sec_key, para_idx, start, end)
        if span_key in seen_spans:
            continue
        seen_spans.add(span_key)
        trigger = _classify_trigger(cand.reasons)
        items.append({
            'node_id': cand.node_id,
            'doc': doc,
            'section': sec_key,
            'heading': sec['heading'],
            'para_idx': para_idx,
            'start': start,
            'end': end,
            'text': meta['text'],
            'trigger': trigger,
            'reasons': list(cand.reasons),
            'matched_patterns': list(cand.matched_patterns),
            'confidence': round(cand.confidence, 6),
            'entailment_prob': round(cand.entailment_prob, 6) if cand.entailment_prob is not None else None,
            'primary_role': meta['primary_role'],
            'effective_role': meta['effective_role'],
        })

    counts = {
        'detected': len(candidates),
        'qualify': len(items),
        'documents': len({x['doc'] for x in items}),
        'sections': len({(x['doc'], x['section']) for x in items}),
        'by_trigger': dict(sorted(Counter(x['trigger'] for x in items).items())),
    }
    return items, counts


def _round_robin_pick(bucket: list[dict], limit: int, rng: random.Random) -> list[dict]:
    """Deterministically pick up to ``limit`` items from ``bucket``, spread round-robin across docs."""
    if limit <= 0 or not bucket:
        return []
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for item in sorted(bucket, key=lambda x: x['node_id']):
        by_doc[item['doc']].append(item)
    doc_order = sorted(by_doc)
    rng.shuffle(doc_order)
    for d in doc_order:
        rng.shuffle(by_doc[d])

    picked: list[dict] = []
    while len(picked) < limit:
        progressed = False
        for d in doc_order:
            if len(picked) >= limit:
                break
            if by_doc[d]:
                picked.append(by_doc[d].pop())
                progressed = True
        if not progressed:
            break
    return picked


def draw(items: list[dict], size: int = SAMPLE_SIZE) -> list[dict]:
    """Deterministically select up to ``size`` flagged sentences, balanced across triggers and documents."""
    if not items:
        raise Refusal('refused: no qualifying fluff candidates')
    target = min(size, len(items))
    rng = random.Random(str(SEED))

    by_trig: dict[str, list[dict]] = {'both': [], 'structural': [], 'entailment': []}
    for item in items:
        by_trig[item['trigger']].append(item)

    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    # 1. Include combined-trigger items first (up to target // 3 so pure structural & entailment keep space).
    both_cap = min(len(by_trig['both']), max(1, target // 3)) if by_trig['both'] else 0
    for it in _round_robin_pick(by_trig['both'], both_cap, rng):
        chosen.append(it)
        chosen_ids.add(it['node_id'])

    # 2. Split remaining slots evenly between structural and entailment triggers.
    rem = target - len(chosen)
    half = rem // 2
    ent_pick = _round_robin_pick(by_trig['entailment'], half, rng)
    str_pick = _round_robin_pick(by_trig['structural'], rem - len(ent_pick), rng)
    for it in (*ent_pick, *str_pick):
        chosen.append(it)
        chosen_ids.add(it['node_id'])

    # 3. Fill any remaining shortfall from leftover candidates across all triggers.
    if len(chosen) < target:
        leftovers = [it for it in items if it['node_id'] not in chosen_ids]
        for it in _round_robin_pick(leftovers, target - len(chosen), rng):
            chosen.append(it)
            chosen_ids.add(it['node_id'])

    docs = sorted({x['doc'] for x in chosen})
    random.Random(str(ORDER_SEED)).shuffle(docs)
    doc_rank = {d: i for i, d in enumerate(docs)}
    return sorted(chosen, key=lambda x: (doc_rank[x['doc']], x['section'], x['para_idx'], x['start'], x['node_id']))


def _annotation_body(item: dict) -> str:
    """Concise descriptive explanation free of banned I8 / D-197 words and raw IDs."""
    trig = item['trigger']
    prob = item.get('entailment_prob')
    patterns = item.get('matched_patterns') or []
    parts: list[str] = []
    if trig in ('structural', 'both'):
        if patterns:
            parts.append('Matches a section-framing or metadiscourse phrase with low concrete detail and no substantive marks.')
        else:
            parts.append('Marked as metadiscourse or section framing with low concrete detail and no substantive marks.')
    if trig in ('entailment', 'both') and prob is not None:
        parts.append(f'Preceding-context entailment check identified this line as a contextual restatement (p = {prob:.2f}).')
    return ' '.join(parts) or 'Highlighted by contextual density observation.'


def page_view(chosen: list[dict], sections_by_key: dict[str, dict]) -> dict:
    """Build the ``doc-review/1`` JSON payload with full running section text in reading order."""
    blocks: list[dict] = []
    annotations: list[dict] = []
    para_block_id: dict[tuple[str, str, int], str] = {}

    seen_sections: list[tuple[str, str]] = []
    seen_set: set[tuple[str, str]] = set()
    doc_seen: set[str] = set()
    for item in chosen:
        doc_seen.add(item['doc'])
        skey = (item['doc'], item['section'])
        if skey not in seen_set:
            seen_set.add(skey)
            seen_sections.append(skey)

    p_counter = 0
    for h_idx, (doc, sec_key) in enumerate(seen_sections, 1):
        sec = sections_by_key[f'{doc}::{sec_key}']
        blocks.append({'id': f'h{h_idx:02d}', 'type': 'h2', 'text': sec['heading']})
        for para_idx, text in enumerate(sec['paragraphs']):
            p_counter += 1
            pid = f'p{p_counter:03d}'
            blocks.append({'id': pid, 'type': 'p', 'text': text})
            para_block_id[(doc, sec_key, para_idx)] = pid

    option_labels = [CHOICE_LABELS[c] for c in CHOICES]
    for idx, item in enumerate(chosen, 1):
        tag = f'#{idx:02d}'
        sec = sections_by_key[f'{item["doc"]}::{item["section"]}']
        para_text = sec['paragraphs'][item['para_idx']]
        pid = para_block_id[(item['doc'], item['section'], item['para_idx'])]
        occ = _quote_occurrence(para_text, item['text'], int(item['start']))
        cat_key = TRIGGER_TO_CATEGORY[item['trigger']]
        fields = {
            'Item': tag,
            'Observation': next(c['label'] for c in CATEGORIES if c['key'] == cat_key),
        }
        if item.get('entailment_prob') is not None and item['trigger'] in ('entailment', 'both'):
            fields['Entailment p'] = f'{item["entailment_prob"]:.2f}'

        annotations.append({
            'id': f'q{idx:02d}',
            'side': 'right',
            'kind': 'question',
            'category': cat_key,
            'status': 'open',
            'block': pid,
            'quote': item['text'],
            'occurrence': occ,
            'title': f'Item {tag} — {QUESTION}',
            'body': _annotation_body(item),
            'fields': fields,
            'options': list(option_labels),
        })

    return {
        'schema': 'doc-review/1',
        'title': TITLE,
        'subtitle': SUBTITLE,
        'meta': {
            'Source': f'{SOURCE_NAME} discovery split ({len(doc_seen)} docs)',
            'Items': f'{len(chosen)} highlighted sentences across {len(seen_sections)} sections',
            'Target bar': f'>= {int(PASS_THRESHOLD * 100)}% descriptive agreement (D-192 / D-197)',
        },
        'categories': [dict(c) for c in CATEGORIES],
        'option_hints': dict(OPTION_HINTS),
        'blocks': blocks,
        'annotations': annotations,
    }


def give_aways(html: str, forbidden_docs: set[str] | None = None) -> list[str]:
    """Verify the rendered page contains no leaked doc/section IDs, telling tokens, banned I8 words,
    broken quotes, or unexpected fields."""
    m = rp._DATA_SCRIPT.search(html.encode('utf-8'))
    if not m:
        return ['missing review-data JSON block']
    data = json.loads(m.group(2))
    found: list[str] = []
    say = lambda ok, what: ok or found.append(what)

    say(
        set(data) == {
            'schema', 'title', 'subtitle', 'meta', 'categories', 'option_hints',
            'blocks', 'annotations', 'id', 'page_sha256',
        },
        'unexpected top-level fields',
    )
    cats = data.get('categories') or []
    say([c.get('key') for c in cats] == [c['key'] for c in CATEGORIES], 'unexpected categories')

    blocks = data['blocks']
    say(all(set(b) == {'id', 'type', 'text'} and b['type'] in ('h2', 'p') for b in blocks), 'unexpected block fields')
    heads = [b['id'] for b in blocks if b['type'] == 'h2']
    paras = [b['id'] for b in blocks if b['type'] == 'p']
    say(heads == [f'h{i:02d}' for i in range(1, len(heads) + 1)], 'non-sequential heading ids')
    say(paras == [f'p{i:03d}' for i in range(1, len(paras) + 1)], 'non-sequential paragraph ids')
    block_by_id = {b['id']: b for b in blocks}

    ann = data['annotations']
    say([a['id'] for a in ann] == [f'q{i:02d}' for i in range(1, len(ann) + 1)], 'non-sequential annotation ids')
    expected_opts = [CHOICE_LABELS[c] for c in CHOICES]
    valid_cats = {c['key'] for c in CATEGORIES}
    for a in ann:
        say(
            a.get('side') == 'right'
            and a.get('kind') == 'question'
            and a.get('category') in valid_cats
            and a.get('options') == expected_opts,
            f'unexpected annotation shape on {a.get("id")}',
        )
        blk = block_by_id.get(a.get('block'))
        if blk is None or blk['type'] != 'p':
            found.append(f'annotation {a.get("id")} does not anchor a paragraph block')
            continue
        if _resolve_quote(blk['text'], a.get('quote', ''), a.get('occurrence', 0)) is None:
            found.append(f'annotation {a.get("id")} quote does not resolve in block {a.get("block")}')

    # Check page chrome & identifiers (not paper prose or quoted sentences) for telling tokens,
    # banned I8/D-197 words, or leaked IDs.
    user_facing_chrome = [
        data['title'],
        data['subtitle'],
        *(f'{k}: {v}' for k, v in data['meta'].items()),
        *(c.get('key', '') for c in cats),
        *(f'{c.get("label", "")}: {c.get("hint", "")}' for c in cats),
        *(f'{k}: {v}' for k, v in (data.get('option_hints') or {}).items()),
        *(a['title'] for a in ann),
        *(a['body'] for a in ann),
        *(opt for a in ann for opt in (a.get('options') or ())),
        *(f'{k}: {v}' for a in ann for k, v in (a.get('fields') or {}).items()),
    ]
    chrome = [
        data.get('id', ''),
        *user_facing_chrome,
        *(b['id'] for b in blocks),
        *(a['id'] for a in ann),
    ]
    headings = [
        *(b['text'] for b in blocks if b['type'] == 'h2'),
        *(str(v) for a in ann for v in (a.get('fields') or {}).values()),
        *(a['body'] for a in ann),
    ]
    for text in chrome:
        for hit in _TELLING.finditer(text):
            found.append(f'telling token {hit.group()!r}')
        for hit in _BANNED_I8.finditer(text):
            found.append(f'banned I8 word {hit.group()!r}')
    for text in user_facing_chrome:
        try:
            lint_non_directive_label(text)
        except ValueError as exc:
            found.append(f'banned D-197/I8 wording: {exc}')
    for text in headings:
        if _RAW_SECTION_KEY.search(text):
            found.append('raw section key leaked into heading or field')
            break
    if forbidden_docs:
        checked = '\n'.join((*chrome, *headings))
        for doc_id in sorted(forbidden_docs):
            if doc_id and doc_id in checked:
                found.append('document id leaked into page chrome or heading')
                break
    return found


def _record(out: Path) -> dict:
    _, sentences, _, sec_cache, meta_by_node = _load_public_inputs()
    entail_by_node, nli_sha = _load_nli_scores(out)
    items, counts = pool(sentences, entail_by_node, sec_cache, meta_by_node)
    chosen = draw(items, SAMPLE_SIZE)
    used_sections = {
        f'{x["doc"]}::{x["section"]}': sec_cache[(x['doc'], x['section'])]
        for x in chosen
    }
    return {
        'decision': 'D-192',
        'source': SOURCE_NAME,
        'model_id': MODEL_ID,
        'entailment_threshold': DEFAULT_ENTAILMENT_THRESHOLD,
        'code_sha256': _code_sha(),
        'template_sha256': TEMPLATE_SHA,
        'inputs_sha256': dict(INPUTS),
        'nli_scores_sha256': nli_sha,
        'seeds': [SEED, ORDER_SEED],
        'pool': counts,
        'chosen': chosen,
        'sections': used_sections,
    }


def _frozen(out: str | Path) -> tuple[dict, bytes]:
    path = Path(out) / 'freeze.json'
    if not path.is_file():
        raise Refusal('refused: no freeze.json; freeze first')
    raw = path.read_bytes()
    try:
        record = json.loads(raw)
    except ValueError:
        raise Refusal('refused: freeze.json is not JSON') from None
    if record.get('code_sha256') != _code_sha():
        raise Refusal('refused: the code has changed since the freeze')
    return record, raw


def _summary(record: dict, raw: bytes) -> dict:
    chosen = record['chosen']
    return {
        'freeze_sha256': _sha(raw),
        'source': record['source'],
        'pool': record['pool'],
        'flags': len(chosen),
        'sections': len(record['sections']),
        'documents': len({x['doc'] for x in chosen}),
        'by_trigger': dict(sorted(Counter(x['trigger'] for x in chosen).items())),
    }


def freeze(out: str | Path) -> dict:
    """Freeze deterministic ~30-sentence fluff sample and copy pinned doc-review template to OUT."""
    out_p = Path(out)
    _root(out_p, 'output directory')
    template = _template(TEMPLATE)
    record = _record(out_p)
    path = rp.write_freeze(out_p, record)
    (out_p / TEMPLATE_COPY).write_bytes(template)
    return _summary(record, path.read_bytes())


def verify_freeze(out: str | Path) -> dict:
    """Re-run freeze rule from pinned inputs + stored NLI scores and compare exact bytes."""
    out_p = Path(out)
    _, raw = _frozen(out_p)
    _template(out_p / TEMPLATE_COPY)
    if _bytes(_record(out_p)) != raw:
        raise Refusal('refused: freeze.json differs from what the rule gives')
    return {'ok': True, 'freeze_sha256': _sha(raw)}


def build(out: str | Path, root: str | Path, page: str = PAGE) -> dict:
    """Build and register the blind D-192 fluff doc-review page; private key stays in OUT."""
    out_p, root_p = Path(out), Path(root).resolve()
    if out_p.resolve().is_relative_to(root_p):
        raise Refusal('refused: the output directory with the key lies inside the review root')
    _, code = rp.build_checks(out_p, root_p, page)
    record, raw = _frozen(out_p)
    template = _template(out_p / TEMPLATE_COPY)
    verify_freeze(out_p)

    view = page_view(record['chosen'], record['sections'])
    html, page_sha, template_sha = rp.render_doc_review(page, view, template)
    forbidden_docs = {x['doc'] for x in record['chosen']}
    found = give_aways(html, forbidden_docs=forbidden_docs)
    if found:
        raise Refusal(f'refused: page gives away private metadata or banned wording: {"; ".join(found)}')

    asked = [a['id'] for a in view['annotations'] if a['side'] == 'right']
    choice_map = {CHOICE_LABELS[c]: c for c in CHOICES}
    key = {
        'page': page,
        'page_sha256': page_sha,
        'template_sha256': template_sha,
        'freeze_sha256': _sha(raw),
        'source': record['source'],
        'model_id': record['model_id'],
        'code': code,
        'items': {
            ident: {
                k: x[k]
                for k in ('node_id', 'doc', 'section', 'trigger', 'reasons', 'matched_patterns',
                          'confidence', 'entailment_prob', 'primary_role', 'effective_role')
            }
            for ident, x in zip(asked, record['chosen'], strict=True)
        },
        'choices': {ident: dict(choice_map) for ident in asked},
    }
    (out_p / f'key-{page}-{page_sha[:12]}.json').write_text(
        json.dumps(key, ensure_ascii=False) + '\n', encoding='utf-8')
    try:
        _register(root_p, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None

    return {
        'flags': len(key['items']),
        'annotations': len(view['annotations']),
        'sections': len(record['sections']),
        'documents': len(forbidden_docs),
        'page_sha256': page_sha,
        'html_sha256': _sha(html.encode('utf-8')),
        'code_commit': code['commit'],
    }


def _tally(given) -> dict[str, int]:
    vals = list(given)
    return {name: sum(v == name for v in vals) for name in (*CHOICES, 'unanswered')}


def read_answers(out: str | Path, answers: str | Path, page: str = PAGE) -> dict:
    """Read saved operator answers and return counts-only precision tallies against the >= 80% D-192 bar."""
    _, raw = _frozen(out)
    key, answer, _ = rp.saved_answer(out, answers, page)
    if key['freeze_sha256'] != _sha(raw):
        raise Refusal('refused: the page was built from another freeze')
    entries = rp.template_entries(answer, key['choices']) if answer else {}
    if any(not isinstance(note, (str, type(None))) for _, note in entries.values()):
        raise Refusal('answers: malformed item')

    given = {ident: entries.get(ident, (None, None))[0] or 'unanswered' for ident in key['choices']}
    counts = _tally(given.values())
    answered = sum(counts[c] for c in CHOICES)
    strict_precision = (counts['low_contextual_value'] / answered) if answered else None
    broad_precision = ((counts['low_contextual_value'] + counts['partial_restatement']) / answered) if answered else None

    by_trigger: dict[str, dict[str, int]] = {}
    triggers = sorted({meta['trigger'] for meta in key['items'].values()})
    for trig in triggers:
        idents = [ident for ident, meta in key['items'].items() if meta['trigger'] == trig]
        by_trigger[trig] = _tally(given[i] for i in idents)

    return {
        'decision': 'D-192',
        'source': key['source'],
        'flags': len(key['items']),
        'answered': answered,
        'complete': answered == len(key['items']),
        'counts': counts,
        'pass_threshold': PASS_THRESHOLD,
        'strict_precision': strict_precision,
        'broad_precision': broad_precision,
        'strict_meets_bar': bool(strict_precision is not None and strict_precision >= PASS_THRESHOLD),
        'broad_meets_bar': bool(broad_precision is not None and broad_precision >= PASS_THRESHOLD),
        'by_trigger': by_trigger,
        'notes': sum(bool((note or '').strip()) for _, note in entries.values()),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)

    s_nli = sub.add_parser('score-nli')
    s_nli.add_argument('--out', required=True)
    s_nli.add_argument('--batch-size', type=int, default=32)
    s_nli.add_argument('--max-length', type=int, default=512)

    for name, other in (('freeze', None), ('verify-freeze', None), ('build', '--root'), ('read-answers', '--answers')):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        if other:
            s.add_argument(other, required=True)
            s.add_argument('--page', default=PAGE)

    a = p.parse_args(argv)
    try:
        got = (
            score_nli(a.out, batch_size=a.batch_size, max_length=a.max_length) if a.cmd == 'score-nli' else
            freeze(a.out) if a.cmd == 'freeze' else
            verify_freeze(a.out) if a.cmd == 'verify-freeze' else
            build(a.out, a.root, a.page) if a.cmd == 'build' else
            read_answers(a.out, a.answers, a.page)
        )
    except Refusal as exc:
        p.exit(2, f'fluff review page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
