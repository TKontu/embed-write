"""D-192 Priority 2 cross-section consistency validation and doc-review page (D-192, D-079, D-080, LP-27):
live DeBERTa-NLI contradiction scoring + deterministic numerical/date conflict scan over the 40 public
OOD-01 documents (3,360 sentences, zero private corpus text, zero test_half), paired in-place highlighting
on the shared doc-review template, and counts-only precision tallies.

Commands, in order::

    python -m service.review_consistency score-nli     --out OUT
    python -m service.review_consistency freeze        --out OUT
    python -m service.review_consistency verify-freeze --out OUT
    python -m service.review_consistency build         --out OUT --root ROOT [--page ID]
    python -m service.review_consistency read-answers  --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line; ``service.review_server`` serves what ``build`` registers (live only after
independent review and loop-manager browser check). OUT and ROOT must be private (outside git or
gitignored), and OUT may not lie inside ROOT. Private keys and freeze records stay in OUT; all commands
print counts only and never touch ``test_half``.

Offline only (invariant I9): ``torch`` and ``transformers`` are lazy-imported strictly inside
``_build_deberta_nli_fn`` so Gate Python imports this module with zero ML framework dependencies.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import random
import re
import time

from analysis.cross_section_consistency import (
    SectionSentence,
    check_cross_section_consistency,
)
from analysis.entailment import (
    EntailmentResult,
    LABEL_CONTRADICTS,
    LABEL_ENTAILS,
    LABEL_NEUTRAL,
)
from service import review_placement as rp
from service.review_calibration import Refusal, _root
from service.review_pages import _register

PAGE = 'd192-consistency-r313-v2'
TEMPLATE = rp.TEMPLATE
TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'  # shared doc-review template (D-080)
TEMPLATE_COPY = 'doc-review-template.html'
DIFF_PAGE = 'd192-consistency-r313-v3'
DIFF_TEMPLATE = Path('/work/reviewserver/templates/diff-review/index.html')
DIFF_TEMPLATE_SHA = '0ea821cb0a0bd7060090f0d6db094acf1483c5497b0291ddadb5080fdd4e49c7'  # shared diff-review template (D-080, D-199)
_DIFF_DATA_START = '<script type="application/json" id="review-data">'
OUTPUT = Path('/work/embed-write/output')
NLI_MODEL_ID = 'MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'
NLI_SCORES_FILE = 'nli_scores.json'

SAMPLE_SIZE = 30
SEED = 192201
ORDER_SEED = 192202

CONTRADICTION_THRESHOLD = 0.70
MIN_SIMILARITY = 0.15
MAX_PAIRS_FACTUAL = 200
MAX_PAIRS_NUMERICAL = 5000
TARGET_SECTION_TYPES: tuple[str, ...] = (
    'summary',
    'abstract',
    'results',
    'conclusion',
    'introduction',
    'discussion',
    'body',
    'methods',
)
TARGET_ROLES: tuple[str, ...] = (
    'report_finding',
    'report_finding_or_observation',
)
TARGET_MARKS: tuple[str, ...] = ('states_own_conclusion',)

INPUTS = {
    'moves/mv136-r313/public.jsonl': '81f2d74e5b5c9d16e0c9815518b11faea723e1458a32e753e4a112f92d23d4e7',
    'moves/mv134-r313/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
}

CHOICES = ('real_conflict', 'ambiguous_or_context', 'false_alarm')
CHOICE_LABELS = {
    'real_conflict': 'Real conflict',
    'ambiguous_or_context': 'Ambiguous or context-dependent',
    'false_alarm': 'False alarm',
}
OPTION_HINTS = {
    'Real conflict': 'The two passages make incompatible numerical, temporal, or factual claims.',
    'Ambiguous or context-dependent': 'Apparent tension that may depend on scope, subset, or unstated assumptions.',
    'False alarm': 'Compatible statements or distinct referents; no conflict.',
}
CATEGORIES = (
    {
        'key': 'flagged_conflict',
        'label': 'Flagged passage',
        'hint': 'Later sentence flagged as a possible cross-section conflict',
        'color': '#EE7733',
    },
    {
        'key': 'paired_earlier',
        'label': 'Earlier paired passage',
        'hint': 'Earlier sentence from another section paired with the flagged passage',
        'color': '#0077BB',
    },
)

KIND_LABELS = {
    'quantity_conflict': 'Numerical discrepancy',
    'date_conflict': 'Date discrepancy',
    'factual_contradiction': 'Factual contradiction (DeBERTa-NLI)',
}

TITLE = 'Cross-section consistency review (D-192)'
SUBTITLE = (
    'Machine-flagged cross-section sentence pairs from 40 public OOD-01 documents (no test_half). '
    'Both paired passages appear together in each right-margin bubble for direct comparison, '
    'and both are highlighted in place in the document text.'
)
QUESTION = 'Real cross-section conflict?'
NO_HEADING = 'Section without a heading'

DIFF_TITLE = 'Cross-section consistency review (D-199)'
DIFF_SUBTITLE = (
    'Paired cross-section passages from 40 public OOD-01 documents '
    '(no test_half; LLM-built provisional; expert_count = 0; $0.00 USD). '
    'Use Side by side (b) to compare both full surrounding segments with the flagged sentences.'
)
DIFF_LABELS = {'old': 'Earlier section', 'new': 'Later section'}
DIFF_DECISION_TO_CHOICE = {
    'accept': 'real_conflict',
    'revise': 'ambiguous_or_context',
    'reject': 'false_alarm',
}
DIFF_OPTION_HINTS = {
    'Accept': 'Real cross-section conflict: the two passages make incompatible numerical, temporal, or factual claims.',
    'Reject': 'False alarm: compatible statements or distinct referents; no cross-section conflict.',
    'Revise': (
        'Ambiguous or context-dependent: apparent tension depends on scope, subset, or unstated assumptions; '
        'add a note if helpful.'
    ),
}
DIFF_CHANGE_HINTS = {
    'accept': DIFF_OPTION_HINTS['Accept'],
    'reject': DIFF_OPTION_HINTS['Reject'],
    'revise': DIFF_OPTION_HINTS['Revise'],
}

_TELLING = re.compile(
    r'mv134|mv136|table-public|test_half',
    re.IGNORECASE,
)
_RAW_SECTION_KEY = re.compile(r'(?:\.md#[A-Za-z0-9_-]+|#[0-9a-fA-F]{6,}\b|\bsec-\d+\b)')
_PRIVATE_PATH = re.compile(r'(?:/work/|/home/|/Users/)')
_BANNED_I8 = re.compile(
    r'\b(?:quality|score|scores|scored|scoring|correct|correctly|correctness|coherence|coherent)\b',
    re.IGNORECASE,
)
_BANNED_D197 = re.compile(
    r'\b(?:filler|fluff|cuttable|trim|trimmed|trimming|keep|keeping|delete|deleted|deleting|'
    r'remove|removed|removing|rewrite|rewriting|rewritten)\b',
    re.IGNORECASE,
)
_BANNED_DIFF_DIRECTIVE = re.compile(
    r'\b(?:error|errors|fix|fixes|fixed|fixing|wrong)\b',
    re.IGNORECASE,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code_sha() -> str:
    return _sha(Path(__file__).read_bytes())


def _bytes(record: dict) -> bytes:
    return (json.dumps(record, indent=1, ensure_ascii=False) + '\n').encode('utf-8')


def _template(path: Path) -> bytes:
    path = Path(path)
    if not path.is_file() or _sha(path.read_bytes()) != TEMPLATE_SHA:
        raise Refusal('refused: the template is missing or not the pinned one')
    return path.read_bytes()


def _infer_section_type(heading: str | None) -> str:
    h = (heading or '').strip().lower()
    if 'abstract' in h:
        return 'abstract'
    if any(k in h for k in ('summary', 'overview', 'executive')):
        return 'summary'
    if any(k in h for k in ('conclusion', 'concluding', 'final remark', 'closing')):
        return 'conclusion'
    if any(
        k in h
        for k in (
            'result',
            'experiment',
            'evaluation',
            'empirical',
            'benchmark',
            'finding',
            'ablation',
            'performance',
        )
    ):
        return 'results'
    if any(k in h for k in ('discussion', 'limitation', 'implication')):
        return 'discussion'
    if any(
        k in h
        for k in (
            'method',
            'approach',
            'model',
            'algorithm',
            'setup',
            'architecture',
            'design',
            'implementation',
            'problem formulation',
        )
    ):
        return 'methods'
    if any(k in h for k in ('introduction', 'background', 'related work', 'preliminar')):
        return 'introduction'
    return 'body'


def _normalize_heading(raw: str | None, *, doc: str, section_key: str) -> str:
    text = rp.show(raw or '')
    if not text:
        return NO_HEADING
    if text == section_key:
        return NO_HEADING
    if doc and (text == doc or text.startswith(f'{doc}#') or doc in text):
        return NO_HEADING
    if _RAW_SECTION_KEY.search(text):
        return NO_HEADING
    return text


def _find_span(paragraphs: list[str], sentence: str) -> tuple[int, int, int] | None:
    if not sentence:
        return None
    for idx, text in enumerate(paragraphs):
        pos = text.find(sentence)
        if pos != -1:
            return idx, pos, pos + len(sentence)
    return None


def _quote_occurrence(block_text: str, quote: str, char_start: int) -> int:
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


def _load() -> tuple[dict[str, list[SectionSentence]], dict[tuple[str, str], dict], dict[tuple[str, str], int]]:
    """Load pinned public OOD-01 sections and MV-134 Wording-M roles/marks.
    Verifies SHA-256 pins and refuses if any ``test_half`` row appears."""
    for name, want in INPUTS.items():
        path = OUTPUT / name
        if not path.is_file() or _sha(path.read_bytes()) != want:
            raise Refusal(f'refused: {name} is missing or not the pinned file')

    tab_map: dict[tuple[str, str, int], dict] = {}
    with (OUTPUT / 'moves/mv134-r313/table-public.jsonl').open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('use') == 'test_half':
                raise Refusal('refused: test_half row found in table-public.jsonl; test_half must never be read')
            tab_map[(str(row['doc']), str(row['section']), int(row['sentence']))] = row

    by_doc: dict[str, list[SectionSentence]] = defaultdict(list)
    sec_map: dict[tuple[str, str], dict] = {}
    sec_order: dict[tuple[str, str], int] = {}
    doc_sec_counter: dict[str, int] = defaultdict(int)

    with (OUTPUT / 'moves/mv136-r313/public.jsonl').open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            sec = json.loads(line)
            if sec.get('use') == 'test_half':
                raise Refusal('refused: test_half section found in public.jsonl; test_half must never be read')
            doc = str(sec['doc'])
            sec_id = str(sec['section'])
            raw_heading = sec.get('heading')
            norm_heading = _normalize_heading(raw_heading, doc=doc, section_key=sec_id)
            sec_type = _infer_section_type(raw_heading)
            paras = [rp.show(p['text']) for p in sec.get('paragraphs') or []]
            sec_map[(doc, sec_id)] = {
                'doc': doc,
                'section': sec_id,
                'heading': norm_heading,
                'section_type': sec_type,
                'paragraphs': paras,
            }
            sec_order[(doc, sec_id)] = doc_sec_counter[doc]
            doc_sec_counter[doc] += 1

            flat_idx = 0
            for p in sec.get('paragraphs') or []:
                for raw_sent in p.get('frame') or []:
                    row = tab_map.get((doc, sec_id, flat_idx))
                    sent_text = rp.show(raw_sent)
                    if row is not None and sent_text:
                        rdict = row.get('role') or {}
                        soft = rdict.get('soft') or {}
                        if soft:
                            top_role = max(soft.items(), key=lambda kv: (float(kv[1] or 0.0), kv[0]))[0]
                        else:
                            top_role = str(rdict.get('A') or rdict.get('B') or '')
                        amarks: list[str] = []
                        for mk, mv in (row.get('marks') or {}).items():
                            if not isinstance(mv, dict):
                                continue
                            sval = mv.get('soft')
                            if (
                                mv.get('A') == 'yes'
                                or mv.get('B') == 'yes'
                                or (sval is not None and float(sval) >= 0.5)
                            ):
                                amarks.append(str(mk))
                        by_doc[doc].append(
                            SectionSentence(
                                node_id=f'{sec_id}:s{flat_idx}',
                                section_id=sec_id,
                                section_type=sec_type,
                                text=sent_text,
                                role=top_role,
                                marks=tuple(sorted(amarks)),
                            )
                        )
                    flat_idx += 1

    return dict(by_doc), sec_map, sec_order


def _resolve_local_model_path(model_id: str) -> str:
    """Resolve a HuggingFace repo ID to its locally cached snapshot directory if present."""
    direct = Path(model_id)
    if direct.is_dir():
        return str(direct)
    cache_root = Path.home() / '.cache' / 'huggingface' / 'hub'
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}" / 'snapshots'
    if repo_dir.is_dir():
        for snap in sorted(repo_dir.iterdir()):
            if snap.is_dir() and (snap / 'config.json').is_file():
                return str(snap)
    return model_id


def _build_deberta_nli_fn(
    model_id: str = NLI_MODEL_ID,
) -> tuple[Callable[[str, str], EntailmentResult], dict]:
    """Lazy-import torch & transformers strictly inside the GPU scorer (invariant I9)."""
    import torch  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

    resolved = _resolve_local_model_path(model_id)
    tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(resolved, local_files_only=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    model.eval()

    id2label = getattr(model.config, 'id2label', None) or {}
    entail_idx, neutral_idx, contra_idx = 0, 1, 2
    for idx_raw, lbl in id2label.items():
        idx = int(idx_raw)
        low = str(lbl).lower()
        if 'entail' in low:
            entail_idx = idx
        elif 'neutral' in low:
            neutral_idx = idx
        elif 'contra' in low:
            contra_idx = idx

    stats = {'device': device, 'calls': 0, 'elapsed_s': 0.0}

    def _score(premise: str, hypothesis: str) -> EntailmentResult:
        t0 = time.perf_counter()
        enc = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            return_tensors='pt',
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
        stats['calls'] += 1
        stats['elapsed_s'] += time.perf_counter() - t0
        return EntailmentResult(
            label=label,
            entailment_prob=p_ent,
            neutral_prob=p_neu,
            contradiction_prob=p_con,
            rationale='',
        )

    return _score, stats


def score_nli(
    out: str | Path,
    *,
    nli_fn: Callable[[str, str], EntailmentResult] | None = None,
) -> dict:
    """Run deterministic numerical/date conflict scan and live DeBERTa-NLI contradiction scoring
    across all 40 public OOD-01 documents; write full private records to ``OUT/nli_scores.json``
    and return counts-only summary metrics."""
    out_p = Path(out)
    _root(out_p, 'output directory')
    by_doc, sec_map, _ = _load()

    t_start = time.perf_counter()
    if nli_fn is None:
        scorer, stats = _build_deberta_nli_fn(NLI_MODEL_ID)
    else:
        stats = {'device': 'injected', 'calls': 0, 'elapsed_s': 0.0}

        def scorer(premise: str, hypothesis: str) -> EntailmentResult:
            t0 = time.perf_counter()
            res = nli_fn(premise, hypothesis)
            stats['calls'] += 1
            stats['elapsed_s'] += time.perf_counter() - t0
            return res

    pairs: list[dict] = []
    total_checked_num = 0
    total_checked_fact = 0
    n_quantity = 0
    n_date = 0
    n_factual = 0
    docs_with_num: set[str] = set()
    docs_with_fact: set[str] = set()

    for doc in sorted(by_doc):
        sents = by_doc[doc]
        sent_by_node = {s.node_id: s for s in sents}
        report = check_cross_section_consistency(
            sents,
            nli_fn=scorer,
            max_pairs_numerical=MAX_PAIRS_NUMERICAL,
            target_section_types=TARGET_SECTION_TYPES,
            target_roles=TARGET_ROLES,
            target_marks=TARGET_MARKS,
            contradiction_threshold=CONTRADICTION_THRESHOLD,
            min_similarity=MIN_SIMILARITY,
            max_pairs_factual=MAX_PAIRS_FACTUAL,
        )
        total_checked_num += report.pairs_checked_numerical
        total_checked_fact += report.pairs_checked_factual

        for idx, nc in enumerate(report.numerical_conflicts):
            sa = sent_by_node[nc.node_id_a]
            sb = sent_by_node[nc.node_id_b]
            docs_with_num.add(doc)
            if nc.kind == 'quantity_conflict':
                n_quantity += 1
            else:
                n_date += 1
            pairs.append({
                'pair_id': f'{doc}::num::{idx:04d}::{nc.node_id_a}::{nc.node_id_b}',
                'doc': doc,
                'kind': nc.kind,
                'node_id_a': nc.node_id_a,
                'section_a': nc.section_id_a,
                'section_type_a': nc.section_type_a,
                'heading_a': sec_map[(doc, nc.section_id_a)]['heading'],
                'text_a': sa.text,
                'node_id_b': nc.node_id_b,
                'section_b': nc.section_id_b,
                'section_type_b': nc.section_type_b,
                'heading_b': sec_map[(doc, nc.section_id_b)]['heading'],
                'text_b': sb.text,
                'mention_a': nc.mention_a.to_payload(),
                'mention_b': nc.mention_b.to_payload(),
                'shared_anchors': list(nc.shared_anchors),
                'context_overlap': round(float(nc.context_overlap), 6),
                'signal_rank': round(float(nc.context_overlap), 6),
            })

        for idx, fc in enumerate(report.factual_contradictions):
            docs_with_fact.add(doc)
            n_factual += 1
            pairs.append({
                'pair_id': f'{doc}::nli::{idx:04d}::{fc.node_id_a}::{fc.node_id_b}',
                'doc': doc,
                'kind': 'factual_contradiction',
                'node_id_a': fc.node_id_a,
                'section_a': fc.section_id_a,
                'section_type_a': fc.section_type_a,
                'heading_a': sec_map[(doc, fc.section_id_a)]['heading'],
                'text_a': fc.text_a,
                'node_id_b': fc.node_id_b,
                'section_b': fc.section_id_b,
                'section_type_b': fc.section_type_b,
                'heading_b': sec_map[(doc, fc.section_id_b)]['heading'],
                'text_b': fc.text_b,
                'contradiction_prob': round(float(fc.contradiction_prob), 6),
                'entailment_prob': round(float(fc.entailment_prob), 6),
                'neutral_prob': round(float(fc.neutral_prob), 6),
                'similarity': round(float(fc.similarity), 6),
                'signal_rank': round(float(fc.contradiction_prob), 6),
            })

    total_elapsed = time.perf_counter() - t_start
    counts = {
        'documents': len(by_doc),
        'sections': len(sec_map),
        'sentences': sum(len(v) for v in by_doc.values()),
        'pairs_checked_numerical': total_checked_num,
        'pairs_checked_factual': total_checked_fact,
        'numerical_conflicts': n_quantity + n_date,
        'quantity_conflicts': n_quantity,
        'date_conflicts': n_date,
        'factual_contradictions': n_factual,
        'total_flagged': len(pairs),
        'docs_with_numerical': len(docs_with_num),
        'docs_with_factual': len(docs_with_fact),
        'nli_calls': stats['calls'],
    }
    timing = {
        'nli_elapsed_s': round(stats['elapsed_s'], 3),
        'total_elapsed_s': round(total_elapsed, 3),
    }

    payload = {
        'row': 'D-192-P2',
        'decision': 'D-192',
        'model_id': NLI_MODEL_ID,
        'device': stats['device'],
        'inputs_sha256': dict(INPUTS),
        'params': {
            'contradiction_threshold': CONTRADICTION_THRESHOLD,
            'min_similarity': MIN_SIMILARITY,
            'max_pairs_factual': MAX_PAIRS_FACTUAL,
            'max_pairs_numerical': MAX_PAIRS_NUMERICAL,
            'target_section_types': list(TARGET_SECTION_TYPES),
            'target_roles': list(TARGET_ROLES),
            'target_marks': list(TARGET_MARKS),
        },
        'counts': counts,
        'pairs': pairs,
    }
    out_p.mkdir(parents=True, exist_ok=True)
    scores_path = out_p / NLI_SCORES_FILE
    raw_bytes = _bytes(payload)
    scores_path.write_bytes(raw_bytes)
    (out_p / 'score_timing.json').write_bytes(_bytes({
        'nli_scores_sha256': _sha(raw_bytes),
        'device': stats['device'],
        'timing': timing,
    }))
    return {
        'nli_scores_sha256': _sha(raw_bytes),
        'model_id': NLI_MODEL_ID,
        'device': stats['device'],
        'counts': counts,
        'timing': timing,
    }


def pool(
    scored: dict,
    sec_map: dict[tuple[str, str], dict],
    sec_order: dict[tuple[str, str], int],
) -> tuple[list[dict], dict[tuple[str, str], dict], dict]:
    """Build the qualifying pool of cross-section pairs where both sentences anchor cleanly
    in distinct running sections, deduplicating identical sentence pairs."""
    best_by_pair: dict[tuple[str, str, str], dict] = {}
    for rec in scored.get('pairs') or []:
        doc = str(rec['doc'])
        sec_a = str(rec['section_a'])
        sec_b = str(rec['section_b'])
        if sec_a == sec_b:
            continue
        node_a = str(rec['node_id_a'])
        node_b = str(rec['node_id_b'])
        # Normalize order so earlier section in document comes first
        ord_a = sec_order.get((doc, sec_a), 0)
        ord_b = sec_order.get((doc, sec_b), 0)
        if ord_b < ord_a:
            rec = dict(rec)
            rec['section_a'], rec['section_b'] = sec_b, sec_a
            rec['section_type_a'], rec['section_type_b'] = rec['section_type_b'], rec['section_type_a']
            rec['heading_a'], rec['heading_b'] = rec['heading_b'], rec['heading_a']
            rec['node_id_a'], rec['node_id_b'] = node_b, node_a
            rec['text_a'], rec['text_b'] = rec['text_b'], rec['text_a']
            if 'mention_a' in rec and 'mention_b' in rec:
                rec['mention_a'], rec['mention_b'] = rec['mention_b'], rec['mention_a']
            sec_a, sec_b = rec['section_a'], rec['section_b']
            node_a, node_b = rec['node_id_a'], rec['node_id_b']

        pair_key = (doc, node_a, node_b)
        prev = best_by_pair.get(pair_key)
        rank = (1 if rec['kind'] == 'factual_contradiction' else 0, float(rec.get('signal_rank', 0.0)), rec['pair_id'])
        if prev is None:
            best_by_pair[pair_key] = rec
        else:
            prev_rank = (
                1 if prev['kind'] == 'factual_contradiction' else 0,
                float(prev.get('signal_rank', 0.0)),
                prev['pair_id'],
            )
            if rank > prev_rank:
                best_by_pair[pair_key] = rec

    items: list[dict] = []
    sec_cache: dict[tuple[str, str], dict] = {}
    seen_right_spans: set[tuple[str, str, int, int, int]] = set()

    for pair_key in sorted(best_by_pair):
        rec = best_by_pair[pair_key]
        doc = str(rec['doc'])
        sec_a = str(rec['section_a'])
        sec_b = str(rec['section_b'])
        s_info_a = sec_map.get((doc, sec_a))
        s_info_b = sec_map.get((doc, sec_b))
        if s_info_a is None or s_info_b is None:
            continue
        span_a = _find_span(s_info_a['paragraphs'], rec['text_a'])
        span_b = _find_span(s_info_b['paragraphs'], rec['text_b'])
        if span_a is None or span_b is None:
            continue
        pa_idx, a_start, a_end = span_a
        pb_idx, b_start, b_end = span_b
        r_span_key = (doc, sec_b, pb_idx, b_start, b_end)
        if r_span_key in seen_right_spans:
            continue
        seen_right_spans.add(r_span_key)

        sec_cache[(doc, sec_a)] = s_info_a
        sec_cache[(doc, sec_b)] = s_info_b

        item = {
            'pair_id': rec['pair_id'],
            'doc': doc,
            'kind': rec['kind'],
            'node_id_a': rec['node_id_a'],
            'section_a': sec_a,
            'heading_a': s_info_a['heading'],
            'para_idx_a': pa_idx,
            'start_a': a_start,
            'end_a': a_end,
            'text_a': rec['text_a'],
            'node_id_b': rec['node_id_b'],
            'section_b': sec_b,
            'heading_b': s_info_b['heading'],
            'para_idx_b': pb_idx,
            'start_b': b_start,
            'end_b': b_end,
            'text_b': rec['text_b'],
            'signal_rank': float(rec.get('signal_rank', 0.0)),
        }
        if rec['kind'] == 'factual_contradiction':
            item['contradiction_prob'] = float(rec['contradiction_prob'])
            item['entailment_prob'] = float(rec['entailment_prob'])
            item['neutral_prob'] = float(rec['neutral_prob'])
            item['similarity'] = float(rec['similarity'])
        else:
            item['mention_a_text'] = str(rec['mention_a']['text'])
            item['mention_b_text'] = str(rec['mention_b']['text'])
            item['shared_anchors'] = list(rec.get('shared_anchors') or [])
            item['context_overlap'] = float(rec.get('context_overlap', 0.0))
        items.append(item)

    counts = {
        'qualify': len(items),
        'documents': len({x['doc'] for x in items}),
        'sections': len(sec_cache),
        'by_kind': dict(sorted(Counter(x['kind'] for x in items).items())),
    }
    return items, sec_cache, counts


def _round_robin_pick(group: list[dict], limit: int, rng: random.Random) -> list[dict]:
    if limit <= 0 or not group:
        return []
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for x in group:
        by_doc[x['doc']].append(x)
    doc_order = sorted(by_doc)
    rng.shuffle(doc_order)
    for d in doc_order:
        by_doc[d].sort(key=lambda x: (-x['signal_rank'], x['pair_id']))

    picked: list[dict] = []
    while len(picked) < limit:
        added = False
        for d in doc_order:
            if len(picked) >= limit:
                break
            if by_doc[d]:
                picked.append(by_doc[d].pop(0))
                added = True
        if not added:
            break
    return picked


def draw(items: list[dict], size: int = SAMPLE_SIZE) -> list[dict]:
    """Deterministic seeded draw of up to ``size`` flagged pairs, balanced across
    DeBERTa-NLI factual contradictions and numerical/date conflicts, spread across
    multiple public documents."""
    if not items:
        raise Refusal('refused: no qualifying cross-section consistency flags')
    target = min(size, len(items))
    rng = random.Random(str(SEED))

    factual = [x for x in items if x['kind'] == 'factual_contradiction']
    dates = [x for x in items if x['kind'] == 'date_conflict']
    quantities = [x for x in items if x['kind'] == 'quantity_conflict']

    half = target // 2
    chosen_fact = _round_robin_pick(factual, min(half, len(factual)), rng)
    rem_for_num = target - len(chosen_fact)
    # Within numerical/date budget, allocate up to half of rem_for_num to dates if available
    date_quota = min(len(dates), max(1, rem_for_num // 3)) if dates else 0
    chosen_date = _round_robin_pick(dates, date_quota, rng)
    chosen_quant = _round_robin_pick(quantities, rem_for_num - len(chosen_date), rng)
    chosen = chosen_fact + chosen_date + chosen_quant

    # Fill any remaining shortfall from leftovers across all groups
    if len(chosen) < target:
        chosen_ids = {x['pair_id'] for x in chosen}
        leftovers = [x for x in items if x['pair_id'] not in chosen_ids]
        chosen.extend(_round_robin_pick(leftovers, target - len(chosen), rng))

    docs = sorted({x['doc'] for x in chosen})
    random.Random(str(ORDER_SEED)).shuffle(docs)
    doc_rank = {d: i for i, d in enumerate(docs)}
    return sorted(
        chosen,
        key=lambda x: (doc_rank[x['doc']], x['section_a'], x['para_idx_a'], x['start_a'], x['pair_id']),
    )


def page_view(chosen: list[dict], sections_by_key: dict[str, dict]) -> dict:
    """Build the ``doc-review/1`` JSON payload with running section text in reading order,
    highlighting both the earlier passage (left-side ``source``) and the flagged passage
    (right-side ``question``) in place with matching ``Pair #NN`` labels."""
    blocks: list[dict] = []
    annotations: list[dict] = []
    para_block_id: dict[tuple[str, str, int], str] = {}

    doc_order: list[str] = []
    doc_seen: set[str] = set()
    for item in chosen:
        if item['doc'] not in doc_seen:
            doc_seen.add(item['doc'])
            doc_order.append(item['doc'])

    seen_sections: list[tuple[str, str]] = []
    seen_set: set[tuple[str, str]] = set()
    for doc in doc_order:
        doc_items = [x for x in chosen if x['doc'] == doc]
        for item in doc_items:
            skey = (doc, item['section_a'])
            if skey not in seen_set:
                seen_set.add(skey)
                seen_sections.append(skey)
        for item in doc_items:
            skey = (doc, item['section_b'])
            if skey not in seen_set:
                seen_set.add(skey)
                seen_sections.append(skey)

    p_counter = 0
    for h_idx, (doc, sec_id) in enumerate(seen_sections, 1):
        sec = sections_by_key[f'{doc}::{sec_id}']
        blocks.append({'id': f'h{h_idx:02d}', 'type': 'h2', 'text': sec['heading']})
        for para_idx, text in enumerate(sec['paragraphs']):
            p_counter += 1
            pid = f'p{p_counter:03d}'
            blocks.append({'id': pid, 'type': 'p', 'text': text})
            para_block_id[(doc, sec_id, para_idx)] = pid

    option_labels = [CHOICE_LABELS[c] for c in CHOICES]
    for idx, item in enumerate(chosen, 1):
        pair_tag = f'#{idx:02d}'
        pair_label = f'Pair {pair_tag}'
        kind_label = KIND_LABELS.get(item['kind'], item['kind'])

        sec_a = sections_by_key[f'{item["doc"]}::{item["section_a"]}']
        para_a = sec_a['paragraphs'][int(item['para_idx_a'])]
        pid_a = para_block_id[(item['doc'], item['section_a'], int(item['para_idx_a']))]
        occ_a = _quote_occurrence(para_a, item['text_a'], int(item['start_a']))

        sec_b = sections_by_key[f'{item["doc"]}::{item["section_b"]}']
        para_b = sec_b['paragraphs'][int(item['para_idx_b'])]
        pid_b = para_block_id[(item['doc'], item['section_b'], int(item['para_idx_b']))]
        occ_b = _quote_occurrence(para_b, item['text_b'], int(item['start_b']))

        if item['kind'] == 'factual_contradiction':
            detail = f'DeBERTa-NLI contradiction probability: {item["contradiction_prob"]:.3f}.'
        elif item['kind'] == 'date_conflict':
            detail = f'Date discrepancy: "{item["mention_a_text"]}" vs "{item["mention_b_text"]}".'
        else:
            detail = f'Quantity discrepancy: "{item["mention_a_text"]}" vs "{item["mention_b_text"]}".'

        right_body = (
            f'Earlier passage ({item["heading_a"]}): “{item["text_a"]}”\n'
            f'Flagged passage ({item["heading_b"]}): “{item["text_b"]}”\n'
            f'{detail}'
        )
        left_body = (
            f'Earlier passage paired with Flag {pair_tag} in section "{item["heading_b"]}".'
        )

        annotations.append({
            'id': f'q{idx:02d}',
            'side': 'right',
            'kind': 'question',
            'category': 'flagged_conflict',
            'status': 'open',
            'block': pid_b,
            'quote': item['text_b'],
            'occurrence': occ_b,
            'title': f'{pair_label} — {QUESTION}',
            'body': right_body,
            'fields': {
                'Pair': pair_tag,
                'Kind': kind_label,
                'Paired section': item['heading_a'],
                'Flagged section': item['heading_b'],
            },
            'options': list(option_labels),
        })
        annotations.append({
            'id': f's{idx:02d}',
            'side': 'left',
            'kind': 'source',
            'category': 'paired_earlier',
            'block': pid_a,
            'quote': item['text_a'],
            'occurrence': occ_a,
            'title': f'{pair_label} — Earlier paired passage',
            'body': left_body,
            'fields': {
                'Pair': pair_tag,
                'Linked': f'Flag {pair_tag}',
                'Flagged section': item['heading_b'],
            },
        })

    by_kind = Counter(x['kind'] for x in chosen)
    kind_summary = ', '.join(f'{k}: {v}' for k, v in sorted(by_kind.items()))
    return {
        'schema': 'doc-review/1',
        'title': TITLE,
        'subtitle': SUBTITLE,
        'meta': {
            'Source': f'Public OOD-01 ({len(doc_order)} docs, no test_half)',
            'Detector': 'Deterministic numerical/date + DeBERTa-NLI',
            'Flags': f'{len(chosen)} paired items ({kind_summary}) across {len(seen_sections)} sections',
        },
        'categories': [dict(c) for c in CATEGORIES],
        'option_hints': dict(OPTION_HINTS),
        'blocks': blocks,
        'annotations': annotations,
    }


def give_aways(html: str, forbidden_docs: set[str] | None = None) -> list[str]:
    """Verify the rendered page contains no private IDs, raw section keys, heading anchors,
    broken quotes, banned I8 words, or unexpected fields."""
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
    right = [a for a in ann if a.get('side') == 'right']
    left = [a for a in ann if a.get('side') == 'left']
    say(len(right) == len(left) and len(right) + len(left) == len(ann), 'unbalanced paired annotations')
    say([a['id'] for a in right] == [f'q{i:02d}' for i in range(1, len(right) + 1)], 'non-sequential right annotation ids')
    say([a['id'] for a in left] == [f's{i:02d}' for i in range(1, len(left) + 1)], 'non-sequential left annotation ids')

    expected_opts = [CHOICE_LABELS[c] for c in CHOICES]
    body_chrome: list[str] = []
    for idx, (ra, la) in enumerate(zip(right, left), 1):
        tag = f'#{idx:02d}'
        say(
            ra.get('kind') == 'question'
            and ra.get('category') == 'flagged_conflict'
            and ra.get('options') == expected_opts
            and (ra.get('fields') or {}).get('Pair') == tag,
            f'unexpected right annotation shape on {ra.get("id")}',
        )
        say(
            la.get('kind') == 'source'
            and la.get('category') == 'paired_earlier'
            and (la.get('fields') or {}).get('Pair') == tag
            and (la.get('fields') or {}).get('Linked') == f'Flag {tag}',
            f'unexpected left annotation shape on {la.get("id")}',
        )
        quote_a = la.get('quote', '')
        quote_b = ra.get('quote', '')
        heading_a = str((ra.get('fields') or {}).get('Paired section', ''))
        heading_b = str((la.get('fields') or {}).get('Flagged section', ''))
        body_r = ra.get('body', '')
        say(
            bool(quote_a) and quote_a in body_r,
            f'D-198: right annotation {ra.get("id")} body missing earlier paired passage',
        )
        say(
            bool(quote_b) and quote_b in body_r,
            f'D-198: right annotation {ra.get("id")} body missing flagged passage',
        )
        say(
            bool(heading_a) and heading_a in body_r,
            f'D-198: right annotation {ra.get("id")} body missing earlier section heading',
        )
        say(
            bool(heading_b) and heading_b in body_r,
            f'D-198: right annotation {ra.get("id")} body missing flagged section heading',
        )
        stripped_r = body_r
        for paper_text in (quote_a, quote_b, heading_a, heading_b):
            if paper_text:
                stripped_r = stripped_r.replace(paper_text, '')
        stripped_l = la.get('body', '')
        if heading_b:
            stripped_l = stripped_l.replace(heading_b, '')
        body_chrome.extend((stripped_r, stripped_l))

    for a in ann:
        blk = block_by_id.get(a.get('block'))
        if blk is None or blk['type'] != 'p':
            found.append(f'annotation {a.get("id")} does not anchor a paragraph block')
            continue
        if _resolve_quote(blk['text'], a.get('quote', ''), a.get('occurrence', 0)) is None:
            found.append(f'annotation {a.get("id")} quote does not resolve in block {a.get("block")}')

    chrome_copy = [
        data.get('id', ''),
        data['title'],
        data['subtitle'],
        *(f'{k}: {v}' for k, v in data['meta'].items()),
        *(f'{c.get("label", "")} {c.get("hint", "")}' for c in cats),
        *(f'{k}: {v}' for k, v in (data.get('option_hints') or {}).items()),
        *(b['id'] for b in blocks),
        *(a['id'] for a in ann),
        *(a['title'] for a in ann),
        *body_chrome,
        *(opt for a in ann for opt in (a.get('options') or [])),
        *(
            f'{k}: {v}'
            for a in ann
            for k, v in (a.get('fields') or {}).items()
            if k not in ('Paired section', 'Flagged section')
        ),
        *(k for a in ann for k in (a.get('fields') or {})),
    ]
    chrome_all = [
        *chrome_copy,
        *(a['body'] for a in ann),
        *(str(v) for a in ann for v in (a.get('fields') or {}).values()),
    ]
    headings = [
        *(b['text'] for b in blocks if b['type'] == 'h2'),
        *(str(v) for a in ann for v in (a.get('fields') or {}).values()),
        *(a['body'] for a in ann),
    ]
    for text in chrome_all:
        for hit in _TELLING.finditer(text):
            if hit.group().lower() == 'test_half' and 'no test_half' in text.lower():
                continue
            found.append(f'telling token {hit.group()!r}')
    for text in chrome_copy:
        for hit in _BANNED_I8.finditer(text):
            found.append(f'banned I8 word {hit.group()!r}')
        for hit in _BANNED_D197.finditer(text):
            found.append(f'banned D-197 word {hit.group()!r}')
    for text in headings:
        if _RAW_SECTION_KEY.search(text):
            found.append('raw section key leaked into heading or field')
            break
    if forbidden_docs:
        checked = '\n'.join((*chrome_all, *headings))
        for doc_id in sorted(forbidden_docs):
            if doc_id and doc_id in checked:
                found.append('document id leaked into page chrome or heading')
                break
    return found


def _load_scores(out: str | Path) -> tuple[dict, bytes]:
    path = Path(out) / NLI_SCORES_FILE
    if not path.is_file():
        raise Refusal(f'refused: no {NLI_SCORES_FILE}; run score-nli first')
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except ValueError:
        raise Refusal(f'refused: {NLI_SCORES_FILE} is not JSON') from None
    if data.get('inputs_sha256') != dict(INPUTS):
        raise Refusal('refused: nli_scores.json inputs_sha256 does not match pinned inputs')
    return data, raw


def _record(out: str | Path) -> dict:
    _, sec_map, sec_order = _load()
    scored, scored_raw = _load_scores(out)
    items, sec_cache, counts = pool(scored, sec_map, sec_order)
    chosen = draw(items, SAMPLE_SIZE)
    used_sections = {}
    for x in chosen:
        for sk in (x['section_a'], x['section_b']):
            used_sections[f'{x["doc"]}::{sk}'] = sec_cache[(x['doc'], sk)]
    return {
        'row': 'D-192-P2',
        'decision': 'D-192',
        'model_id': scored.get('model_id', NLI_MODEL_ID),
        'nli_scores_sha256': _sha(scored_raw),
        'code_sha256': _code_sha(),
        'template_sha256': TEMPLATE_SHA,
        'inputs_sha256': dict(INPUTS),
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
        'nli_scores_sha256': record['nli_scores_sha256'],
        'pool': record['pool'],
        'flags': len(chosen),
        'sections': len(record['sections']),
        'documents': len({x['doc'] for x in chosen}),
        'by_kind': dict(sorted(Counter(x['kind'] for x in chosen).items())),
    }


def freeze(out: str | Path) -> dict:
    """Freeze deterministic sample of up to 30 cross-section consistency pairs and copy
    pinned doc-review template to OUT."""
    template = _template(TEMPLATE)
    record = _record(out)
    path = rp.write_freeze(out, record)
    (Path(out) / TEMPLATE_COPY).write_bytes(template)
    return _summary(record, path.read_bytes())


def verify_freeze(out: str | Path) -> dict:
    """Re-run freeze rule from pinned inputs + nli_scores.json and compare exact bytes."""
    _, raw = _frozen(out)
    _template(Path(out) / TEMPLATE_COPY)
    if _bytes(_record(out)) != raw:
        raise Refusal('refused: freeze.json differs from what the rule gives')
    return {'ok': True, 'freeze_sha256': _sha(raw)}


def build(out: str | Path, root: str | Path, page: str = PAGE) -> dict:
    """Build and register the blind D-192 consistency review page from the freeze;
    private key stays in OUT."""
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
        raise Refusal(f'refused: page gives away private metadata: {"; ".join(found)}')

    asked = [a['id'] for a in view['annotations'] if a['side'] == 'right']
    choice_map = {CHOICE_LABELS[c]: c for c in CHOICES}
    key = {
        'page': page,
        'page_sha256': page_sha,
        'template_sha256': template_sha,
        'freeze_sha256': _sha(raw),
        'nli_scores_sha256': record['nli_scores_sha256'],
        'code': code,
        'items': {
            ident: {
                k: x[k]
                for k in ('pair_id', 'doc', 'kind', 'section_a', 'section_b', 'node_id_a', 'node_id_b', 'signal_rank')
            }
            for ident, x in zip(asked, record['chosen'], strict=True)
        },
        'choices': {ident: dict(choice_map) for ident in asked},
    }
    (out_p / f'key-{page}-{page_sha[:12]}.json').write_text(
        json.dumps(key, ensure_ascii=False) + '\n', encoding='utf-8'
    )
    try:
        _register(root_p, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None

    return {
        'flags': len(key['items']),
        'annotations': len(view['annotations']),
        'sections': len(record['sections']),
        'documents': len(forbidden_docs),
        'by_kind': dict(sorted(Counter(x['kind'] for x in record['chosen']).items())),
        'page_sha256': page_sha,
        'html_sha256': _sha(html.encode('utf-8')),
        'code_commit': code['commit'],
    }


def _tally(given) -> dict[str, int]:
    vals = list(given)
    return {name: sum(v == name for v in vals) for name in (*CHOICES, 'unanswered')}


def read_answers(out: str | Path, answers: str | Path, page: str = PAGE) -> dict:
    """Read saved operator answers and return counts-only precision tallies (zero private text)."""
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
    by_kind: dict[str, dict[str, int]] = {}
    kinds = sorted({meta['kind'] for meta in key['items'].values()})
    for kind in kinds:
        idents = [ident for ident, meta in key['items'].items() if meta['kind'] == kind]
        by_kind[kind] = _tally(given[i] for i in idents)

    return {
        'row': 'D-192-P2',
        'flags': len(key['items']),
        'answered': answered,
        'complete': answered == len(key['items']),
        'counts': counts,
        'strict_precision': (counts['real_conflict'] / answered) if answered else None,
        'broad_precision': (
            (counts['real_conflict'] + counts['ambiguous_or_context']) / answered
        ) if answered else None,
        'by_kind': by_kind,
        'notes': sum(bool((note or '').strip()) for _, note in entries.values()),
    }


def _diff_template(path: Path) -> bytes:
    path = Path(path)
    if not path.is_file() or _sha(path.read_bytes()) != DIFF_TEMPLATE_SHA:
        raise Refusal('refused: the diff-review template is missing or not the pinned one')
    return path.read_bytes()


def _segment_context(paragraphs: list[str], para_idx: int, sentence: str) -> str:
    """Return the full surrounding paragraph; if the paragraph is a single sentence identical
    to the flagged sentence, include adjacent paragraph(s) from the same section for context."""
    para = paragraphs[para_idx]
    if para.strip() == sentence.strip() and len(paragraphs) > 1:
        parts: list[str] = []
        if para_idx > 0:
            parts.append(paragraphs[para_idx - 1])
        parts.append(para)
        if para_idx + 1 < len(paragraphs):
            parts.append(paragraphs[para_idx + 1])
        return ' '.join(p for p in parts if p)
    return para


def build_diff_review_data(
    chosen: list[dict],
    sections_by_key: dict[str, dict],
    *,
    page: str = DIFF_PAGE,
) -> dict:
    """Build a ``diff-review/1`` JSON payload (D-199, D-080, D-197) pairing each frozen
    cross-section item side by side with its full surrounding earlier and later segments."""
    blocks: list[dict] = []
    changes: list[dict] = []
    doc_order: list[str] = []
    doc_seen: set[str] = set()

    for idx, item in enumerate(chosen, 1):
        if item['doc'] not in doc_seen:
            doc_seen.add(item['doc'])
            doc_order.append(item['doc'])

        cid = f'pair_{idx:02d}'
        pair_tag = f'#{idx:02d}'
        kind_label = KIND_LABELS.get(item['kind'], item['kind'])

        sec_a = sections_by_key[f'{item["doc"]}::{item["section_a"]}']
        sec_b = sections_by_key[f'{item["doc"]}::{item["section_b"]}']
        seg_a = _segment_context(sec_a['paragraphs'], int(item['para_idx_a']), item['text_a'])
        seg_b = _segment_context(sec_b['paragraphs'], int(item['para_idx_b']), item['text_b'])

        if item['kind'] == 'factual_contradiction':
            detail = f'DeBERTa-NLI contradiction probability: {item["contradiction_prob"]:.3f}.'
        elif item['kind'] == 'date_conflict':
            detail = f'Date discrepancy: "{item["mention_a_text"]}" vs "{item["mention_b_text"]}".'
        else:
            detail = f'Quantity discrepancy: "{item["mention_a_text"]}" vs "{item["mention_b_text"]}".'

        blocks.append({
            'id': f'h{idx:02d}',
            'type': 'h2',
            'text': f'Pair {pair_tag} — {kind_label} ({item["heading_a"]} ↔ {item["heading_b"]})',
        })
        blocks.append({
            'id': f'p{idx:02d}',
            'type': 'p',
            'ops': [
                ['-', seg_a, cid],
                ['+', seg_b, cid],
            ],
        })
        changes.append({
            'id': cid,
            'title': f'Pair {pair_tag} — {kind_label}',
            'why': (
                f'{kind_label}. {detail} '
                f'Earlier ({item["heading_a"]}): “{item["text_a"]}” | '
                f'Later ({item["heading_b"]}): “{item["text_b"]}”'
            ),
            'source': f'{item["heading_a"]} ↔ {item["heading_b"]}',
            'hints': dict(DIFF_CHANGE_HINTS),
        })

    by_kind = Counter(x['kind'] for x in chosen)
    kind_summary = ', '.join(f'{k}: {v}' for k, v in sorted(by_kind.items()))
    return {
        'schema': 'diff-review/1',
        'id': page,
        'title': DIFF_TITLE,
        'subtitle': DIFF_SUBTITLE,
        'meta': {
            'Source': f'Public OOD-01 ({len(doc_order)} docs, no test_half)',
            'Status': 'LLM-built provisional · expert_count = 0 · $0.00 USD',
            'Pairs': f'{len(chosen)} cross-section items ({kind_summary})',
        },
        'labels': dict(DIFF_LABELS),
        'option_hints': dict(DIFF_OPTION_HINTS),
        'blocks': blocks,
        'changes': changes,
    }


def render_diff_review(data: dict, template_bytes: bytes) -> tuple[str, str, str]:
    """Inject ``diff-review/1`` JSON into the pinned diff-review template without altering
    any template HTML, CSS, or JS (D-080)."""
    template_sha = _sha(template_bytes)
    if template_sha != DIFF_TEMPLATE_SHA:
        raise Refusal('refused: the diff-review template is missing or not the pinned one')
    html = template_bytes.decode('utf-8')
    try:
        start = html.index(_DIFF_DATA_START) + len(_DIFF_DATA_START)
        end = html.index('</script>', start)
    except ValueError:
        raise Refusal('refused: diff-review template is missing review-data script block') from None
    payload = json.dumps(data, ensure_ascii=False, indent=1).replace('</', '<\\/')
    rendered = html[:start] + '\n' + payload + '\n' + html[end:]
    page_sha = _sha(payload.encode('utf-8'))
    return rendered, page_sha, template_sha


def diff_give_aways(html: str, *, forbidden_docs: set[str] | None = None) -> list[str]:
    """Verify a ``diff-review/1`` page has valid structure, full-segment paired ops,
    strictly non-directive wording (D-197/I8), and zero leaked IDs or private paths."""
    m = rp._DATA_SCRIPT.search(html.encode('utf-8'))
    if not m:
        return ['missing review-data JSON block']
    data = json.loads(m.group(2))
    found: list[str] = []
    say = lambda ok, what: ok or found.append(what)

    say(data.get('schema') == 'diff-review/1', 'unexpected schema')
    say(
        set(data) == {
            'schema', 'id', 'title', 'subtitle', 'meta', 'labels',
            'option_hints', 'blocks', 'changes',
        },
        'unexpected top-level fields',
    )
    blocks = data.get('blocks') or []
    changes = data.get('changes') or []
    h2_blocks = [b for b in blocks if b.get('type') == 'h2']
    p_blocks = [b for b in blocks if b.get('type') == 'p']
    say(len(h2_blocks) == len(p_blocks) == len(changes) and len(changes) > 0, 'unbalanced pair blocks or changes')
    say([b.get('id') for b in h2_blocks] == [f'h{i:02d}' for i in range(1, len(h2_blocks) + 1)], 'non-sequential h2 ids')
    say([b.get('id') for b in p_blocks] == [f'p{i:02d}' for i in range(1, len(p_blocks) + 1)], 'non-sequential p ids')
    say([c.get('id') for c in changes] == [f'pair_{i:02d}' for i in range(1, len(changes) + 1)], 'non-sequential change ids')

    why_chrome: list[str] = []
    heading_chrome: list[str] = []
    for idx, (hb, pb, ch) in enumerate(zip(h2_blocks, p_blocks, changes), 1):
        cid = f'pair_{idx:02d}'
        ops = pb.get('ops') or []
        old_segs = [op[1] for op in ops if len(op) >= 3 and op[0] == '-' and op[2] == cid]
        new_segs = [op[1] for op in ops if len(op) >= 3 and op[0] == '+' and op[2] == cid]
        say(bool(old_segs) and bool(new_segs), f'missing paired old/new ops on {cid}')
        # Strip quoted paper text and section headings before checking directive words
        why_stripped = str(ch.get('why', ''))
        why_stripped = re.sub(r'“[^”]*”', '', why_stripped)
        src = str(ch.get('source', ''))
        for part in src.split(' ↔ '):
            if part:
                why_stripped = why_stripped.replace(part, '')
        why_chrome.append(why_stripped)
        h_text = str(hb.get('text', ''))
        for part in src.split(' ↔ '):
            if part:
                h_text = h_text.replace(part, '')
        heading_chrome.append(h_text)

    chrome_copy = [
        str(data.get('id', '')),
        str(data.get('title', '')),
        str(data.get('subtitle', '')),
        *(f'{k}: {v}' for k, v in (data.get('meta') or {}).items()),
        *(f'{k}: {v}' for k, v in (data.get('labels') or {}).items()),
        *(f'{k}: {v}' for k, v in (data.get('option_hints') or {}).items()),
        *heading_chrome,
        *(str(c.get('title', '')) for c in changes),
        *why_chrome,
        *(str(v) for c in changes for v in (c.get('hints') or {}).values()),
    ]
    chrome_all = [
        *chrome_copy,
        *(str(b.get('text', '')) for b in h2_blocks),
        *(str(c.get('source', '')) for c in changes),
        *(str(c.get('why', '')) for c in changes),
    ]
    for text in chrome_all:
        for hit in _TELLING.finditer(text):
            if hit.group().lower() == 'test_half' and 'no test_half' in text.lower():
                continue
            found.append(f'telling token {hit.group()!r}')
        if _PRIVATE_PATH.search(text):
            found.append('private path leaked into page chrome')
            break
    for text in chrome_copy:
        for hit in _BANNED_I8.finditer(text):
            found.append(f'banned I8 word {hit.group()!r}')
        for hit in _BANNED_D197.finditer(text):
            found.append(f'banned D-197 word {hit.group()!r}')
        for hit in _BANNED_DIFF_DIRECTIVE.finditer(text):
            found.append(f'banned directive word {hit.group()!r}')
    for text in (*(str(b.get('text', '')) for b in h2_blocks), *(str(c.get('source', '')) for c in changes)):
        if _RAW_SECTION_KEY.search(text):
            found.append('raw section key leaked into heading or source')
            break
    if forbidden_docs:
        checked = '\n'.join(chrome_all)
        for doc_id in sorted(forbidden_docs):
            if doc_id and doc_id in checked:
                found.append('document id leaked into page chrome or heading')
                break
    return found


def build_diff_review_page(
    out: str | Path,
    root: str | Path,
    *,
    page: str = DIFF_PAGE,
    key_out: str | Path | None = None,
    template_path: str | Path | None = None,
) -> dict:
    """Build the ``diff-review/1`` v3 side-by-side consistency review page from an existing
    ``freeze.json`` + ``nli_scores.json`` (zero GPU, read-only on ``out``)."""
    rp._page_name(page)
    out_p = Path(out).resolve()
    root_p = Path(root).resolve()
    key_out_p = Path(key_out).resolve() if key_out is not None else out_p
    _root(out_p, 'freeze directory')
    _root(root_p, 'review root')
    _root(key_out_p, 'key directory')
    if key_out_p.is_relative_to(root_p):
        raise Refusal('refused: the key directory lies inside the review root')

    freeze_path = out_p / 'freeze.json'
    if not freeze_path.is_file():
        raise Refusal('refused: no freeze.json; freeze first')
    freeze_raw = freeze_path.read_bytes()
    try:
        record = json.loads(freeze_raw)
    except ValueError:
        raise Refusal('refused: freeze.json is not JSON') from None
    _, scored_raw = _load_scores(out_p)
    if record.get('nli_scores_sha256') != _sha(scored_raw):
        raise Refusal('refused: freeze.json nli_scores_sha256 does not match nli_scores.json')
    if record.get('inputs_sha256') != dict(INPUTS):
        raise Refusal('refused: freeze.json inputs_sha256 does not match pinned inputs')

    tpl_bytes = _diff_template(Path(template_path) if template_path is not None else DIFF_TEMPLATE)
    data = build_diff_review_data(record['chosen'], record['sections'], page=page)
    html, page_sha, template_sha = render_diff_review(data, tpl_bytes)
    forbidden_docs = {x['doc'] for x in record['chosen']}
    found = diff_give_aways(html, forbidden_docs=forbidden_docs)
    if found:
        raise Refusal(f'refused: diff-review page gives away private or disallowed metadata: {"; ".join(found)}')

    code = rp.code_commit()
    key = {
        'schema': 'diff-review/1',
        'page': page,
        'page_sha256': page_sha,
        'template_sha256': template_sha,
        'freeze_sha256': _sha(freeze_raw),
        'nli_scores_sha256': record['nli_scores_sha256'],
        'code': code,
        'items': {
            f'pair_{idx:02d}': {
                k: x[k]
                for k in ('pair_id', 'doc', 'kind', 'section_a', 'section_b', 'node_id_a', 'node_id_b', 'signal_rank')
            }
            for idx, x in enumerate(record['chosen'], 1)
        },
        'decision_map': dict(DIFF_DECISION_TO_CHOICE),
    }
    key_out_p.mkdir(parents=True, exist_ok=True)
    (key_out_p / f'key-{page}-{page_sha[:12]}.json').write_text(
        json.dumps(key, ensure_ascii=False, indent=1) + '\n', encoding='utf-8'
    )
    root_p.mkdir(parents=True, exist_ok=True)
    (root_p / 'index.html').write_text(html, encoding='utf-8')

    return {
        'row': 'D-199',
        'page': page,
        'flags': len(key['items']),
        'blocks': len(data['blocks']),
        'changes': len(data['changes']),
        'documents': len(forbidden_docs),
        'by_kind': dict(sorted(Counter(x['kind'] for x in record['chosen']).items())),
        'freeze_sha256': _sha(freeze_raw),
        'nli_scores_sha256': record['nli_scores_sha256'],
        'template_sha256': template_sha,
        'page_sha256': page_sha,
        'html_sha256': _sha(html.encode('utf-8')),
        'code_commit': code['commit'],
    }


def read_diff_answers(key_dir: str | Path, answers: str | Path, page: str = DIFF_PAGE) -> dict:
    """Read ``diff-review-answers/1`` (direct export or wrapped ``answers.json``) and return
    counts-only precision tallies with zero private text."""
    rp._page_name(page)
    keys = [json.loads(k.read_text(encoding='utf-8')) for k in sorted(Path(key_dir).glob(f'key-{page}-*.json'))]
    if not keys:
        raise Refusal(f'refused: no key file found for {page}')
    key = keys[-1]

    ans_path = Path(answers)
    raw_saved = json.loads(ans_path.read_text(encoding='utf-8')) if ans_path.exists() else {}
    if not isinstance(raw_saved, dict):
        raise Refusal('answers: not in the expected shape')
    if raw_saved.get('schema') == 'diff-review-answers/1':
        answer = raw_saved
    else:
        answer = raw_saved.get(page) or {}
    if not isinstance(answer, dict):
        raise Refusal('answers: not in the expected shape')

    if answer:
        if answer.get('schema') != 'diff-review-answers/1' or not isinstance(answer.get('answers'), dict):
            raise Refusal('answers: not in the expected shape')
        doc_id = str(answer.get('doc_id') or '')
        if doc_id not in (page, f'{page}:{key["page_sha256"]}'):
            raise Refusal('answers: saved for a different page')
        raw_entries = answer['answers']
    else:
        raw_entries = {}

    decision_map = key.get('decision_map') or DIFF_DECISION_TO_CHOICE
    valid_items = set(key['items'])
    given: dict[str, str] = {ident: 'unanswered' for ident in valid_items}
    dec_counts = {'accept': 0, 'reject': 0, 'revise': 0, 'open': 0}
    notes_count = 0

    for ident, entry in raw_entries.items():
        if ident not in valid_items:
            raise Refusal('answers: unknown item')
        if not isinstance(entry, dict):
            raise Refusal('answers: malformed item')
        dec = entry.get('decision')
        note = entry.get('note')
        if not isinstance(note, (str, type(None))):
            raise Refusal('answers: malformed item')
        if (note or '').strip():
            notes_count += 1
        if dec is None or dec == '':
            continue
        if not isinstance(dec, str) or dec not in decision_map:
            raise Refusal('answers: unknown decision')
        given[ident] = decision_map[dec]
        dec_counts[dec] += 1

    dec_counts['open'] = len(valid_items) - (dec_counts['accept'] + dec_counts['reject'] + dec_counts['revise'])
    counts = _tally(given.values())
    answered = sum(counts[c] for c in CHOICES)
    by_kind: dict[str, dict[str, int]] = {}
    for kind in sorted({meta['kind'] for meta in key['items'].values()}):
        idents = [ident for ident, meta in key['items'].items() if meta['kind'] == kind]
        by_kind[kind] = _tally(given[i] for i in idents)

    return {
        'row': 'D-199',
        'page': page,
        'flags': len(key['items']),
        'answered': answered,
        'complete': answered == len(key['items']),
        'counts': counts,
        'decision_counts': dec_counts,
        'strict_precision': (counts['real_conflict'] / answered) if answered else None,
        'broad_precision': (
            (counts['real_conflict'] + counts['ambiguous_or_context']) / answered
        ) if answered else None,
        'by_kind': by_kind,
        'notes': notes_count,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, other in (
        ('score-nli', None),
        ('freeze', None),
        ('verify-freeze', None),
        ('build', '--root'),
        ('read-answers', '--answers'),
        ('build-diff', '--root'),
        ('read-diff-answers', '--answers'),
    ):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        if other:
            s.add_argument(other, required=True)
            s.add_argument('--page', default=DIFF_PAGE if 'diff' in name else PAGE)
        if name == 'build-diff':
            s.add_argument('--key-out', default=None)
    a = p.parse_args(argv)
    try:
        got = (
            score_nli(a.out) if a.cmd == 'score-nli' else
            freeze(a.out) if a.cmd == 'freeze' else
            verify_freeze(a.out) if a.cmd == 'verify-freeze' else
            build(a.out, a.root, a.page) if a.cmd == 'build' else
            read_answers(a.out, a.answers, a.page) if a.cmd == 'read-answers' else
            build_diff_review_page(a.out, a.root, page=a.page, key_out=a.key_out) if a.cmd == 'build-diff' else
            read_diff_answers(a.out, a.answers, a.page)
        )
    except Refusal as exc:
        p.exit(2, f'consistency page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
