"""G-04.5 redundancy precision review page (D-191 Option A, D-079, D-080, LP-27): ~50 machine-flagged
redundancy pairs at the audited DeBERTa-NLI cutoff (>= 5.5625 per OOD-06/OOD-09) shown in place inside
their running section text on the shared doc-review template.

Commands, in order::

    python -m service.review_redundancy freeze        --out OUT
    python -m service.review_redundancy verify-freeze --out OUT
    python -m service.review_redundancy build         --out OUT --root ROOT [--page ID]
    python -m service.review_redundancy read-answers  --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line; ``service.review_server`` serves what ``build`` registers (live only after
independent review and loop-manager check). OUT and ROOT must be private (outside git or gitignored),
and OUT may not lie inside ROOT. Private keys and freeze records stay in OUT; all commands print counts
only and never touch ``test_half``.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np

from service import review_placement as rp
from service.review_calibration import Refusal
from service.review_pages import _register

PAGE = 'g04-5-redundancy-r313-v2'
TEMPLATE = rp.TEMPLATE
TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'  # shared doc-review template (D-080)
TEMPLATE_COPY = 'doc-review-template.html'
OUTPUT = Path('/work/embed-write/output')
SOURCE_NAME = 'mv117-r313'
CUTOFF = 5.5625  # audited DeBERTa-NLI bidir min Youden-J cutoff (OOD-06/OOD-09)
SAMPLE_SIZE = 50
SEED = 405001
ORDER_SEED = 405002

INPUTS = {
    'moves/mv117-r313/pairs_manifest.json': 'f6e9cbd0d47beb184e0e4c7f2aa1235a3e3b6399e85e2fc68f2a0399c95de1b3',
    'moves/mv117-r313/fast_scores.npz': '5431a5e2f533b67204c7f8d6879a52d1db28cbbd339ee096a2aeab9614436e79',
    'moves/mv117-r313/generated_qwen4_35b.jsonl': '6aae96302d3db7735811c04d5dbf61b89db5b0932388de7d653246f1d22ce43e',
    'moves/mv117-r313/generated_qwen38_27b.jsonl': '9190f61c96b263b8c70e23c5b5fab336c7942e9084ae13294fe98b5fe9f263e8',
    'moves/mv84-r313/sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'public-ood/ood06-r313/cutoffs.json': '7963f35d0f0fab18b76b6843528d642695b97340ebc0945f5b01b04c8f9f8987',
}

CHOICES = ('repetition', 'intentional_recap', 'not_redundant')
CHOICE_LABELS = {
    'repetition': 'Redundant repetition',
    'intentional_recap': 'Intentional recap',
    'not_redundant': 'Not redundant',
}
OPTION_HINTS = {
    'Redundant repetition': 'Redundant restatement across sections that should be trimmed or merged.',
    'Intentional recap': 'Deliberate summary or structural recap (e.g. abstract, introduction, or conclusion).',
    'Not redundant': 'Distinct point or topical overlap only; not a repetition.',
}
CATEGORIES = (
    {
        'key': 'flagged_repetition',
        'label': 'Flagged sentence',
        'hint': 'Later sentence flagged as a possible repetition',
        'color': '#EE7733',
    },
    {
        'key': 'paired_earlier',
        'label': 'Earlier paired segment',
        'hint': 'Earlier passage that the flagged sentence may repeat',
        'color': '#0077BB',
    },
)

TITLE = 'Redundancy flag precision audit (G-04.5)'
SUBTITLE = (
    'Machine-flagged sentence pairs at the audited DeBERTa-NLI cutoff (>= 5.5625) from the discovery split '
    '(no test_half). Each pair highlights both the earlier paired segment (left margin) and the flagged '
    'sentence (right margin) in place.'
)
QUESTION = 'How should this redundancy flag be classified?'
NO_HEADING = 'Section without a heading'

_TELLING = re.compile(
    r'mv117_|planted_repetition|topical_overlap|qwen4|qwen38|test_half',
    re.IGNORECASE,
)
_RAW_SECTION_KEY = re.compile(r'(?:\.md#[A-Za-z0-9_-]+|#[0-9a-fA-F]{6,}\b)')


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


def _load() -> tuple[dict, dict, dict, dict, dict]:
    """Load pinned mv117 pairs, fast scores, generated paraphrases, mv84 sections, and ood06 cutoff.
    Verifies every SHA-256 and refuses if any ``test_half`` section is present."""
    for name, want in INPUTS.items():
        path = OUTPUT / name
        if not path.is_file() or _sha(path.read_bytes()) != want:
            raise Refusal(f'refused: {name} is missing or not the pinned file')

    cutoffs = json.loads((OUTPUT / 'public-ood/ood06-r313/cutoffs.json').read_text(encoding='utf-8'))
    got_cutoff = float(cutoffs['arms']['deberta_nli_bidir_min']['cutoff'])
    if got_cutoff != CUTOFF:
        raise Refusal(f'refused: cutoffs.json cutoff {got_cutoff} differs from audited {CUTOFF}')

    sections: dict[tuple[str, str], dict] = {}
    with (OUTPUT / 'moves/mv84-r313/sections_compat.jsonl').open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('use') == 'test_half':
                raise Refusal('refused: test_half section found in input; test_half must never be read')
            sections[(str(row['doc']), str(row['section']))] = row

    manifest = json.loads((OUTPUT / 'moves/mv117-r313/pairs_manifest.json').read_text(encoding='utf-8'))
    gen = {}
    for arm, rel in (
        ('qwen4_35b', 'moves/mv117-r313/generated_qwen4_35b.jsonl'),
        ('qwen38_27b', 'moves/mv117-r313/generated_qwen38_27b.jsonl'),
    ):
        arm_map = {}
        with (OUTPUT / rel).open(encoding='utf-8') as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                arm_map[rec['item_id']] = rec
        gen[arm] = arm_map

    with np.load(OUTPUT / 'moves/mv117-r313/fast_scores.npz', allow_pickle=False) as npz:
        scores = {
            'pair_keys': [str(x) for x in npz['pair_keys']],
            'deberta_nli_bidir_min': [float(x) for x in npz['deberta_nli_bidir_min']],
            'bge_cosine': [float(x) for x in npz['bge_cosine']],
            'factcg_bidir_min': [float(x) for x in npz['factcg_bidir_min']],
        }
    return manifest, scores, gen, sections, cutoffs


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


def pool(manifest: dict, scores: dict, gen: dict, sections: dict) -> tuple[list[dict], dict[tuple[str, str], dict], dict]:
    """Build the qualifying pool of unique items with ``deberta_nli_bidir_min >= CUTOFF`` whose earlier
    and flagged sentences both anchor cleanly in their running section text."""
    by_id = {it['item_id']: it for it in manifest['items']}
    best_by_item: dict[str, tuple[float, str, dict]] = {}
    total_above = 0

    for pk, deb, bge, fcg in zip(
        scores['pair_keys'],
        scores['deberta_nli_bidir_min'],
        scores['bge_cosine'],
        scores['factcg_bidir_min'],
        strict=True,
    ):
        if deb < CUTOFF:
            continue
        total_above += 1
        item_id, suffix = pk.split('::', 1)
        it = by_id.get(item_id)
        if it is None:
            continue
        # Deterministic dedup per item_id: highest DeBERTa score, tie-break by pair_key ascending.
        prev = best_by_item.get(item_id)
        if prev is None or deb > prev[0] or (deb == prev[0] and pk < prev[1]):
            best_by_item[item_id] = (deb, pk, {'suffix': suffix, 'deb': deb, 'bge': bge, 'fcg': fcg})

    items: list[dict] = []
    sec_cache: dict[tuple[str, str], dict] = {}
    seen_spans: set[tuple[str, str, int, int, int]] = set()

    for item_id in sorted(best_by_item):
        _, pk, sc = best_by_item[item_id]
        it = by_id[item_id]
        doc = str(it['doc'])
        sec_idx = str(it['first_section'])
        second_sec = str(it['second_section'])
        if sec_idx == second_sec:
            continue
        sec = sections.get((doc, sec_idx))
        sec2 = sections.get((doc, second_sec))
        if sec is None or sec2 is None or not sec2.get('paragraphs'):
            continue
        paras = [rp.show(p['text']) for p in sec['paragraphs']]
        paras2 = [rp.show(p['text']) for p in sec2['paragraphs']]
        flagged = rp.show(it['first_text'] or '')
        span = _find_span(paras, flagged)
        if span is None:
            continue
        para_idx, start, end = span
        span_key = (doc, sec_idx, para_idx, start, end)
        if span_key in seen_spans:
            continue

        suffix = sc['suffix']
        if suffix == 'natural':
            paired = rp.show(it.get('second_text') or '')
            span2 = _find_span(paras2, paired)
            if span2 is None:
                continue
            second_para_idx, second_start, second_end = span2
        else:
            rec = gen.get(suffix, {}).get(item_id)
            paired = rp.show(rec.get('paraphrase') or '') if rec and rec.get('valid') else ''
            if not paired:
                continue
            second_para_idx = int(hashlib.sha256(item_id.encode('utf-8')).hexdigest()[:8], 16) % len(paras2)
            second_start, second_end = None, None

        seen_spans.add(span_key)
        first_heading = _normalize_heading(sec.get('heading'), doc=doc, section_key=sec_idx)
        if first_heading == NO_HEADING:
            first_heading = _normalize_heading(it.get('first_heading'), doc=doc, section_key=sec_idx)
        second_heading = _normalize_heading(sec2.get('heading'), doc=doc, section_key=second_sec)
        if second_heading == NO_HEADING:
            second_heading = _normalize_heading(it.get('second_heading'), doc=doc, section_key=second_sec)
        sec_cache[(doc, sec_idx)] = {
            'doc': doc,
            'section': sec_idx,
            'heading': first_heading,
            'paragraphs': paras,
        }
        sec_cache[(doc, second_sec)] = {
            'doc': doc,
            'section': second_sec,
            'heading': second_heading,
            'paragraphs': paras2,
        }
        items.append({
            'item_id': item_id,
            'pair_key': pk,
            'source_arm': suffix,
            'true_class': it['true_class'],
            'doc': doc,
            'first_section': sec_idx,
            'first_heading': first_heading,
            'second_section': second_sec,
            'second_heading': second_heading,
            'para_idx': para_idx,
            'start': start,
            'end': end,
            'second_para_idx': second_para_idx,
            'second_start': second_start,
            'second_end': second_end,
            'flagged_text': flagged,
            'paired_text': paired,
            'deberta_nli_bidir_min': round(sc['deb'], 6),
            'bge_cosine': round(sc['bge'], 6),
            'factcg_bidir_min': round(sc['fcg'], 6),
        })

    counts = {
        'pairs_above_cutoff': total_above,
        'unique_items_above_cutoff': len(best_by_item),
        'qualify': len(items),
        'documents': len({x['doc'] for x in items}),
        'sections': len(sec_cache),
        'by_true_class': dict(sorted(Counter(x['true_class'] for x in items).items())),
    }
    return items, sec_cache, counts


def draw(items: list[dict], size: int = SAMPLE_SIZE) -> list[dict]:
    """Deterministic seeded draw of ``min(size, len(items))`` flags, including all qualifying natural pairs
    and round-robin balanced across documents, ordered by shuffled document then section/paragraph/offset."""
    if not items:
        raise Refusal('refused: no qualifying redundancy flags at cutoff')
    target = min(size, len(items))
    rng = random.Random(str(SEED))

    natural = sorted([x for x in items if x['source_arm'] == 'natural'], key=lambda x: x['item_id'])
    other = sorted([x for x in items if x['source_arm'] != 'natural'], key=lambda x: x['item_id'])

    chosen: list[dict] = list(natural[:target])
    chosen_ids = {x['item_id'] for x in chosen}

    if len(chosen) < target:
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for x in other:
            if x['item_id'] not in chosen_ids:
                by_doc[x['doc']].append(x)
        doc_order = sorted(by_doc)
        rng.shuffle(doc_order)
        for d in doc_order:
            rng.shuffle(by_doc[d])

        while len(chosen) < target:
            added = False
            for d in doc_order:
                if len(chosen) >= target:
                    break
                if by_doc[d]:
                    chosen.append(by_doc[d].pop())
                    added = True
            if not added:
                break

    docs = sorted({x['doc'] for x in chosen})
    random.Random(str(ORDER_SEED)).shuffle(docs)
    doc_rank = {d: i for i, d in enumerate(docs)}
    return sorted(chosen, key=lambda x: (doc_rank[x['doc']], x['first_section'], x['para_idx'], x['start'], x['item_id']))


def page_view(chosen: list[dict], sections_by_key: dict[str, dict]) -> dict:
    """Build the ``doc-review/1`` JSON payload with full running section text in reading order,
    highlighting both the earlier paired segment (left-side ``source``) and the flagged sentence
    (right-side ``question``) in place with matching ``Pair #NN`` labels."""
    blocks: list[dict] = []
    annotations: list[dict] = []
    para_block_id: dict[tuple[str, str, int], str] = {}

    # Order sections deterministically grouped by document: first_sections then remaining second_sections.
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
            skey = (doc, item['first_section'])
            if skey not in seen_set:
                seen_set.add(skey)
                seen_sections.append(skey)
        for item in doc_items:
            skey = (doc, item['second_section'])
            if skey not in seen_set:
                seen_set.add(skey)
                seen_sections.append(skey)

    rendered_paras: dict[tuple[str, str], list[str]] = {
        skey: list(sections_by_key[f'{skey[0]}::{skey[1]}']['paragraphs'])
        for skey in seen_sections
    }

    # Place planted paraphrases into their target second_section paragraphs without altering existing spans.
    second_starts: dict[str, int] = {}
    for item in chosen:
        if item['source_arm'] == 'natural':
            second_starts[item['item_id']] = int(item['second_start'])
        else:
            skey2 = (item['doc'], item['second_section'])
            p_idx2 = int(item['second_para_idx'])
            cur = rendered_paras[skey2][p_idx2]
            sep = ' ' if cur else ''
            second_starts[item['item_id']] = len(cur) + len(sep)
            rendered_paras[skey2][p_idx2] = f'{cur}{sep}{item["paired_text"]}'

    p_counter = 0
    for h_idx, (doc, sec_idx) in enumerate(seen_sections, 1):
        sec = sections_by_key[f'{doc}::{sec_idx}']
        blocks.append({'id': f'h{h_idx:02d}', 'type': 'h2', 'text': sec['heading']})
        for para_idx, text in enumerate(rendered_paras[(doc, sec_idx)]):
            p_counter += 1
            pid = f'p{p_counter:03d}'
            blocks.append({'id': pid, 'type': 'p', 'text': text})
            para_block_id[(doc, sec_idx, para_idx)] = pid

    option_labels = [CHOICE_LABELS[c] for c in CHOICES]
    for idx, item in enumerate(chosen, 1):
        pair_tag = f'#{idx:02d}'
        pair_label = f'Pair {pair_tag}'

        # Earlier paired segment (first_section) -> left-side source annotation
        skey_a = (item['doc'], item['first_section'])
        para_a = rendered_paras[skey_a][item['para_idx']]
        pid_a = para_block_id[(item['doc'], item['first_section'], item['para_idx'])]
        occ_a = _quote_occurrence(para_a, item['flagged_text'], int(item['start']))

        # Flagged sentence (second_section) -> right-side decision annotation
        skey_b = (item['doc'], item['second_section'])
        para_b = rendered_paras[skey_b][int(item['second_para_idx'])]
        pid_b = para_block_id[(item['doc'], item['second_section'], int(item['second_para_idx']))]
        occ_b = _quote_occurrence(para_b, item['paired_text'], second_starts[item['item_id']])

        right_body = (
            f'Paired earlier segment ({item["first_heading"]}): see {pair_label} highlight in the left margin.\n'
            f'Fast score (DeBERTa-NLI bidir min): {item["deberta_nli_bidir_min"]:.4f} (cutoff >= {CUTOFF})'
        )
        left_body = (
            f'Earlier passage paired with Flag {pair_tag} in section "{item["second_heading"]}".'
        )

        annotations.append({
            'id': f'q{idx:02d}',
            'side': 'right',
            'kind': 'question',
            'category': 'flagged_repetition',
            'status': 'open',
            'block': pid_b,
            'quote': item['paired_text'],
            'occurrence': occ_b,
            'title': f'{pair_label} — {QUESTION}',
            'body': right_body,
            'fields': {
                'Pair': pair_tag,
                'Paired section': item['first_heading'],
                'Score': f'{item["deberta_nli_bidir_min"]:.4f}',
            },
            'options': list(option_labels),
        })
        annotations.append({
            'id': f's{idx:02d}',
            'side': 'left',
            'kind': 'source',
            'category': 'paired_earlier',
            'block': pid_a,
            'quote': item['flagged_text'],
            'occurrence': occ_a,
            'title': f'{pair_label} — Earlier paired segment',
            'body': left_body,
            'fields': {
                'Pair': pair_tag,
                'Linked': f'Flag {pair_tag}',
                'Flagged section': item['second_heading'],
            },
        })

    return {
        'schema': 'doc-review/1',
        'title': TITLE,
        'subtitle': SUBTITLE,
        'meta': {
            'Source': f'{SOURCE_NAME} discovery split ({len(doc_order)} docs, no test_half)',
            'Cutoff': f'DeBERTa-NLI bidir min >= {CUTOFF}',
            'Flags': f'{len(chosen)} flagged pairs ({len(annotations)} in-place highlights across {len(seen_sections)} sections)',
        },
        'categories': [dict(c) for c in CATEGORIES],
        'option_hints': dict(OPTION_HINTS),
        'blocks': blocks,
        'annotations': annotations,
    }


def give_aways(html: str, forbidden_docs: set[str] | None = None) -> list[str]:
    """Verify the rendered page contains no private IDs, class labels, generator names, heading anchors,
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
    right = [a for a in ann if a.get('side') == 'right']
    left = [a for a in ann if a.get('side') == 'left']
    say(len(right) == len(left) and len(right) + len(left) == len(ann), 'unbalanced paired annotations')
    say([a['id'] for a in right] == [f'q{i:02d}' for i in range(1, len(right) + 1)], 'non-sequential right annotation ids')
    say([a['id'] for a in left] == [f's{i:02d}' for i in range(1, len(left) + 1)], 'non-sequential left annotation ids')

    expected_opts = [CHOICE_LABELS[c] for c in CHOICES]
    for idx, (ra, la) in enumerate(zip(right, left), 1):
        tag = f'#{idx:02d}'
        say(
            ra.get('kind') == 'question'
            and ra.get('category') == 'flagged_repetition'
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

    for a in ann:
        blk = block_by_id.get(a.get('block'))
        if blk is None or blk['type'] != 'p':
            found.append(f'annotation {a.get("id")} does not anchor a paragraph block')
            continue
        if _resolve_quote(blk['text'], a.get('quote', ''), a.get('occurrence', 0)) is None:
            found.append(f'annotation {a.get("id")} quote does not resolve in block {a.get("block")}')

    # Check page chrome & identifiers (not paper prose or quoted sentences) for telling tokens or leaked doc IDs
    chrome = [
        data.get('id', ''),
        data['title'],
        data['subtitle'],
        *(f'{k}: {v}' for k, v in data['meta'].items()),
        *(b['id'] for b in blocks),
        *(a['id'] for a in ann),
        *(a['title'] for a in ann),
        *(a['body'] for a in ann),
        *(f'{k}: {v}' for a in ann for k, v in (a.get('fields') or {}).items()),
    ]
    headings = [
        *(b['text'] for b in blocks if b['type'] == 'h2'),
        *(str(v) for a in ann for v in (a.get('fields') or {}).values()),
        *(a['body'] for a in ann),
    ]
    for text in chrome:
        for hit in _TELLING.finditer(text):
            if hit.group().lower() == 'test_half' and 'no test_half' in text.lower():
                continue
            found.append(f'telling token {hit.group()!r}')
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


def _record() -> dict:
    manifest, scores, gen, sections, _ = _load()
    items, sec_cache, counts = pool(manifest, scores, gen, sections)
    chosen = draw(items, SAMPLE_SIZE)
    used_sections = {}
    for x in chosen:
        for sk in (x['first_section'], x['second_section']):
            used_sections[f'{x["doc"]}::{sk}'] = sec_cache[(x['doc'], sk)]
    return {
        'row': 'G-04.5',
        'decision': 'D-191',
        'source': SOURCE_NAME,
        'cutoff': CUTOFF,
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
        'source': record['source'],
        'cutoff': record['cutoff'],
        'pool': record['pool'],
        'flags': len(chosen),
        'sections': len(record['sections']),
        'documents': len({x['doc'] for x in chosen}),
        'by_true_class': dict(sorted(Counter(x['true_class'] for x in chosen).items())),
        'by_source_arm': dict(sorted(Counter(x['source_arm'] for x in chosen).items())),
    }


def freeze(out: str | Path) -> dict:
    """Freeze deterministic sample of ~50 redundancy flags and copy pinned doc-review template to OUT."""
    template = _template(TEMPLATE)
    record = _record()
    path = rp.write_freeze(out, record)
    (Path(out) / TEMPLATE_COPY).write_bytes(template)
    return _summary(record, path.read_bytes())


def verify_freeze(out: str | Path) -> dict:
    """Re-run freeze rule from pinned inputs and compare exact bytes against OUT/freeze.json."""
    _, raw = _frozen(out)
    _template(Path(out) / TEMPLATE_COPY)
    if _bytes(_record()) != raw:
        raise Refusal('refused: freeze.json differs from what the rule gives')
    return {'ok': True, 'freeze_sha256': _sha(raw)}


def build(out: str | Path, root: str | Path, page: str = PAGE) -> dict:
    """Build and register the blind G-04.5 review page from the freeze; private key stays in OUT."""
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
        'source': record['source'],
        'cutoff': record['cutoff'],
        'code': code,
        'items': {
            ident: {
                k: x[k]
                for k in ('item_id', 'pair_key', 'source_arm', 'true_class', 'doc', 'first_section',
                          'second_section', 'deberta_nli_bidir_min', 'bge_cosine', 'factcg_bidir_min')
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
    by_class: dict[str, dict[str, int]] = {}
    classes = sorted({meta['true_class'] for meta in key['items'].values()})
    for cls in classes:
        idents = [ident for ident, meta in key['items'].items() if meta['true_class'] == cls]
        by_class[cls] = _tally(given[i] for i in idents)

    return {
        'row': 'G-04.5',
        'source': key['source'],
        'cutoff': key['cutoff'],
        'flags': len(key['items']),
        'answered': answered,
        'complete': answered == len(key['items']),
        'counts': counts,
        'strict_precision': (counts['repetition'] / answered) if answered else None,
        'broad_precision': ((counts['repetition'] + counts['intentional_recap']) / answered) if answered else None,
        'by_true_class': by_class,
        'notes': sum(bool((note or '').strip()) for _, note in entries.values()),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name, other in (('freeze', None), ('verify-freeze', None), ('build', '--root'), ('read-answers', '--answers')):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True)
        if other:
            s.add_argument(other, required=True)
            s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        got = (
            freeze(a.out) if a.cmd == 'freeze' else
            verify_freeze(a.out) if a.cmd == 'verify-freeze' else
            build(a.out, a.root, a.page) if a.cmd == 'build' else
            read_answers(a.out, a.answers, a.page)
        )
    except Refusal as exc:
        p.exit(2, f'redundancy page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
