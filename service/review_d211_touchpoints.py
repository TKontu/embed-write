"""D-211 M3 & M4 operator touchpoint review pages on the shared diff-review/1 template
(D-079, D-080, D-197, D-199, D-211, I8, I9).

Builds static side-by-side operator review pages for:
- **M3** (15 cross-section scope/causal/qualifier conflict pairs from public arXiv papers)
- **M4** (20 blind randomized G-02/G-08 proposal pairs, Option X vs Option Y, from public arXiv papers)

with full surrounding paragraph context from ``output/public-ood-eval/sections.jsonl``,
deterministic blind/answer keys written outside the public HTML (``m3_key.json`` / ``m4_key.json``),
and a counts-only ``read-answers`` CLI that never prints raw text or operator notes.

Caller: its own CLI (``python3 -m service.review_d211_touchpoints {build-m3,build-m4,read-answers}``),
verified by ``editor/bench/d211-touchpoints-browser.js`` and ready for loop-manager browser
inspection and ``/work/reviewserver/bin/review link`` after independent review and merge.

Offline only (invariant I9): pure Python standard library only; zero network or ML imports.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

DIFF_TEMPLATE = Path('/work/reviewserver/templates/diff-review/index.html')
DIFF_TEMPLATE_SHA = '0ea821cb0a0bd7060090f0d6db094acf1483c5497b0291ddadb5080fdd4e49c7'
_DIFF_DATA_START = '<script type="application/json" id="review-data">'

M3_PAGE_ID = 'd211-m3-touchpoint'
M4_PAGE_ID = 'd211-m4-touchpoint'
DEFAULT_M4_SEED = 21104

M3_TITLE = 'Cross-section conflict touchpoint review (D-211 M3)'
M3_SUBTITLE = (
    'LLM-built provisional · expert_count = 0 · $0.00 USD · Public arXiv only (no test_half). '
    'Use Side by side (b) to inspect both passages in full surrounding context.'
)
M3_LABELS = {'old': 'Earlier section', 'new': 'Later section'}
M3_OPTION_HINTS = {
    'Accept': (
        'Real cross-section conflict: the two passages make incompatible scope, causal, '
        'qualifier, or factual claims.'
    ),
    'Reject': 'No conflict: compatible statements, paraphrase, or distinct referents.',
    'Revise': (
        'Uncertain or context-dependent: apparent tension depends on unstated assumptions; '
        'add a note if helpful.'
    ),
}
M3_DECISION_MAP = {
    'accept': 'real_conflict',
    'reject': 'no_conflict',
    'revise': 'uncertain_or_context',
}

M4_TITLE = 'Blind proposal comparison touchpoint review (D-211 M4)'
M4_SUBTITLE = (
    'LLM-built provisional · expert_count = 0 · $0.00 USD · Public arXiv only (no test_half). '
    'Option X and Option Y are blindly randomized; use Side by side (b) to compare both in paragraph context.'
)
M4_LABELS = {'old': 'Option X', 'new': 'Option Y'}
M4_OPTION_HINTS = {
    'Accept': 'Prefer Option Y over Option X for this passage.',
    'Reject': 'Prefer Option X over Option Y for this passage.',
    'Revise': 'Tie or neither option is preferred; add a note if helpful.',
}

_MOVE_LABELS = {
    'compare_or_contrast': 'Compare or contrast',
    'define_or_classify': 'Define or classify',
    'describe_method_or_procedure': 'Describe method or procedure',
    'explain_mechanism_or_cause': 'Explain mechanism or cause',
    'propose_or_recommend': 'Propose or recommend',
    'provide_background_or_context': 'Provide background or context',
    'report_finding_or_observation': 'Report finding or observation',
    'state_limitation_or_caveat': 'State limitation or caveat',
}

_BANNED_CHROME_RE = re.compile(
    r'\b(?:score|scores|scored|scoring|quality|weak|strong|bad|good|'
    r'must|should|fix|fixes|fixed|fixing|better|worse|'
    r'improve|improves|improved|improving|'
    r'filler|fluff|cuttable|trim|keep|delete|remove|rewrite|'
    r'correct|correctly|correctness|coherence|coherent|error|errors|wrong)\b',
    re.IGNORECASE,
)
_PRIVATE_PATH_RE = re.compile(r'(?:/work/|/home/|/Users/)')
_LITERAL_TOKEN_RE = re.compile(r'\[\d+(?:\s*,\s*\d+)*\]|\b\d+(?:\.\d+)?%?')


class Refusal(ValueError):
    """Raised when a pinned template, input boundary, or blinding invariant is violated."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_pinned_template(template_path: Path | None = None) -> tuple[bytes, str]:
    path = Path(template_path) if template_path is not None else DIFF_TEMPLATE
    if not path.is_file():
        raise Refusal(f'refused: diff-review template not found at {path}')
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    if digest != DIFF_TEMPLATE_SHA:
        raise Refusal(
            f'refused: diff-review template SHA-256 mismatch (got {digest}, expected {DIFF_TEMPLATE_SHA})'
        )
    return raw, digest


def _render_diff_review(data: dict, template_bytes: bytes) -> tuple[str, str]:
    html = template_bytes.decode('utf-8')
    try:
        start = html.index(_DIFF_DATA_START) + len(_DIFF_DATA_START)
        end = html.index('</script>', start)
    except ValueError:
        raise Refusal('refused: diff-review template is missing review-data script block') from None
    payload = json.dumps(data, ensure_ascii=False, indent=1).replace('</', '<\\/')
    rendered = html[:start] + '\n' + payload + '\n' + html[end:]
    return rendered, sha256_bytes(payload.encode('utf-8'))


def _clean_heading(raw: str | None) -> str:
    text = re.sub(r'\s+', ' ', (raw or '').strip())
    if not text:
        return 'Section'
    # Strip leading section numbers like "1." or "2.1" only if needed, keep clean title case when ALL CAPS
    if text.isupper() and len(text) > 3:
        text = text.title()
    return text


def _load_sections_index(
    sections_path: Path | None,
    wanted_docs: set[str],
) -> dict[str, list[dict]]:
    """Stream ``sections.jsonl`` and retain only paragraphs for ``wanted_docs``."""
    if sections_path is None:
        return {}
    path = Path(sections_path)
    if not path.is_file():
        raise Refusal(f'refused: sections file not found at {path}')
    index: dict[str, list[dict]] = {}
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('use') == 'test_half':
                raise Refusal('refused: test_half row found in sections.jsonl; test_half must never be read')
            doc_id = str(row.get('doc') or '')
            if doc_id not in wanted_docs:
                continue
            paras = [
                str(p.get('text') or '').strip()
                for p in (row.get('paragraphs') or [])
                if str(p.get('text') or '').strip()
            ]
            index.setdefault(doc_id, []).append({
                'section': str(row.get('section') or ''),
                'heading': str(row.get('heading') or ''),
                'paragraphs': paras,
            })
    return index


def _expand_single_sentence_paragraph(paragraphs: list[str], idx: int, sentence: str) -> str:
    para = paragraphs[idx]
    if para.strip() == sentence.strip() and len(paragraphs) > 1:
        parts: list[str] = []
        if idx > 0:
            parts.append(paragraphs[idx - 1])
        parts.append(para)
        if idx + 1 < len(paragraphs):
            parts.append(paragraphs[idx + 1])
        return ' '.join(p for p in parts if p)
    return para


def _find_paragraph_context(
    sections_index: dict[str, list[dict]],
    doc_id: str,
    section_id: str,
    sentence_text: str,
) -> tuple[str, bool]:
    """Return ``(paragraph_text, matched)`` for ``sentence_text`` within ``sections_index``."""
    sections = sections_index.get(doc_id) or []
    if not sentence_text or not sections:
        return sentence_text, False

    # Prefer matching section_id first, then fall back to any section in the same document.
    ordered = [s for s in sections if s['section'] == section_id] + [
        s for s in sections if s['section'] != section_id
    ]
    for sec in ordered:
        paras = sec['paragraphs']
        for idx, para in enumerate(paras):
            if sentence_text in para:
                return _expand_single_sentence_paragraph(paras, idx, sentence_text), True
    return sentence_text, False


def _word_count(text: str) -> int:
    return len(re.findall(r'\S+', text))


def _literal_tokens(text: str) -> Counter[str]:
    return Counter(_LITERAL_TOKEN_RE.findall(text))


def _support_fact(original: str, candidate: str) -> str:
    orig_toks = _literal_tokens(original)
    cand_toks = _literal_tokens(candidate)
    if orig_toks == cand_toks:
        return 'numbers/citations match'
    return 'numbers/citations differ'


def _verify_page_hygiene(html: str, data: dict, forbidden_tokens: set[str]) -> None:
    """Refuse to emit HTML if any blinding leak, private path, or banned D-197/I8 word appears."""
    chrome = [
        str(data.get('id', '')),
        str(data.get('title', '')),
        str(data.get('subtitle', '')),
        *(f'{k}: {v}' for k, v in (data.get('meta') or {}).items()),
        *(f'{k}: {v}' for k, v in (data.get('labels') or {}).items()),
        *(f'{k}: {v}' for k, v in (data.get('option_hints') or {}).items()),
    ]
    for blk in data.get('blocks') or []:
        if blk.get('type') == 'h2':
            chrome.append(str(blk.get('text', '')))
    for ch in data.get('changes') or []:
        chrome.append(str(ch.get('title', '')))
        why = re.sub(r'“[^”]*”', '', str(ch.get('why', '')))
        chrome.append(why)
        for v in (ch.get('hints') or {}).values():
            chrome.append(str(v))

    for text in chrome:
        if _PRIVATE_PATH_RE.search(text):
            raise Refusal(f'refused: private path leaked into page chrome: {text!r}')
        hits = _BANNED_CHROME_RE.findall(text)
        if hits:
            raise Refusal(f'refused: banned D-197/I8 wording {hits} in page chrome: {text!r}')

    for tok in sorted(forbidden_tokens):
        if tok and tok in html:
            raise Refusal(f'refused: forbidden blind/ground-truth token leaked into HTML: {tok!r}')


def build_m3(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    sections_path: str | Path | None = None,
    template_path: str | Path | None = None,
    page: str = M3_PAGE_ID,
) -> dict:
    """Build the D-211 M3 15-pair cross-section conflict diff-review page and ``m3_key.json``."""
    tpl_bytes, tpl_sha = _load_pinned_template(Path(template_path) if template_path is not None else None)
    raw_in = json.loads(Path(input_path).read_text(encoding='utf-8'))
    pairs = raw_in.get('pairs') or []
    if not pairs:
        raise Refusal('refused: M3 input contains no pairs')

    wanted_docs = {str(p.get('doc_id') or '') for p in pairs if p.get('doc_id')}
    sections_index = _load_sections_index(
        Path(sections_path) if sections_path is not None else None,
        wanted_docs,
    )

    blocks: list[dict] = []
    changes: list[dict] = []
    key_items: dict[str, dict] = {}
    forbidden_tokens: set[str] = {
        'ground_truth_class',
        'conflict_subtype',
        'scope_shift',
        'causal_shift',
        'qualifier_conflict',
        'direct_contradiction',
        'entailed_paraphrase',
    }
    a_matched_count = 0
    b_matched_count = 0

    for idx, pair in enumerate(pairs, 1):
        cid = f'pair_{idx:02d}'
        doc_id = str(pair.get('doc_id') or '')
        pair_id = str(pair.get('pair_id') or '')
        if pair_id:
            forbidden_tokens.add(pair_id)
        if doc_id:
            forbidden_tokens.add(doc_id)

        anchor_a = pair['anchor_a']
        anchor_b = pair['anchor_b']
        heading_a = _clean_heading(anchor_a.get('section_heading'))
        heading_b = _clean_heading(anchor_b.get('section_heading'))
        sent_a = str(anchor_a.get('sentence_text') or '').strip()
        sent_b = str(anchor_b.get('sentence_text') or '').strip()

        para_a, matched_a = _find_paragraph_context(
            sections_index, doc_id, str(anchor_a.get('section_id') or ''), sent_a
        )
        para_b, matched_b = _find_paragraph_context(
            sections_index, doc_id, str(anchor_b.get('section_id') or ''), sent_b
        )
        a_matched_count += int(matched_a)
        b_matched_count += int(matched_b)

        blocks.append({
            'id': f'h{idx:02d}',
            'type': 'h2',
            'text': f'Pair #{idx:02d} — {heading_a} ↔ {heading_b}',
        })
        blocks.append({
            'id': f'p{idx:02d}',
            'type': 'p',
            'ops': [
                ['-', para_a, cid],
                ['+', para_b, cid],
            ],
        })
        changes.append({
            'id': cid,
            'title': f'Pair #{idx:02d} — {heading_a} ↔ {heading_b}',
            'why': (
                f'Cross-section passage pair ({heading_a} ↔ {heading_b}). '
                f'Earlier ({heading_a}): “{sent_a}” | '
                f'Later ({heading_b}): “{sent_b}”'
            ),
            'source': f'{heading_a} ↔ {heading_b}',
            'hints': {
                'accept': M3_OPTION_HINTS['Accept'],
                'reject': M3_OPTION_HINTS['Reject'],
                'revise': M3_OPTION_HINTS['Revise'],
            },
        })
        key_items[cid] = {
            'pair_id': pair_id,
            'doc_id': doc_id,
            'domain': str(pair.get('domain') or ''),
            'ground_truth_class': str(pair.get('ground_truth_class') or ''),
            'conflict_subtype': str(pair.get('conflict_subtype') or ''),
            'detected_by': str(pair.get('detected_by') or ''),
            'anchor_a_context_matched': matched_a,
            'anchor_b_context_matched': matched_b,
        }

    data = {
        'schema': 'diff-review/1',
        'id': page,
        'title': M3_TITLE,
        'subtitle': M3_SUBTITLE,
        'meta': {
            'Source': f'Public arXiv ({len(wanted_docs)} docs, no test_half)',
            'Status': 'LLM-built provisional · expert_count = 0 · $0.00 USD',
            'Pairs': f'{len(pairs)} cross-section pairs',
        },
        'labels': dict(M3_LABELS),
        'option_hints': dict(M3_OPTION_HINTS),
        'blocks': blocks,
        'changes': changes,
    }
    html, page_sha = _render_diff_review(data, tpl_bytes)
    _verify_page_hygiene(html, data, forbidden_tokens)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / 'index.html').write_text(html, encoding='utf-8')
    key_record = {
        'schema': 'stw.d211.touchpoint-key/v1',
        'kind': 'm3',
        'page': page,
        'page_sha256': page_sha,
        'template_sha256': tpl_sha,
        'decision_map': dict(M3_DECISION_MAP),
        'items': key_items,
    }
    (out_p / 'm3_key.json').write_text(
        json.dumps(key_record, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    return {
        'kind': 'm3',
        'page': page,
        'pair_count': len(pairs),
        'documents': len(wanted_docs),
        'anchor_a_context_matched': a_matched_count,
        'anchor_b_context_matched': b_matched_count,
        'template_sha256': tpl_sha,
        'page_sha256': page_sha,
        'html_sha256': sha256_bytes(html.encode('utf-8')),
    }


def _build_m4_ops(para_orig: str, original: str, opt_x: str, opt_y: str, cid: str) -> list[list[str]]:
    if original and original in para_orig:
        prefix, _, suffix = para_orig.partition(original)
        ops: list[list[str]] = []
        if prefix:
            ops.append(['=', prefix])
        ops.append(['-', opt_x, cid])
        ops.append(['+', opt_y, cid])
        if suffix:
            ops.append(['=', suffix])
        return ops
    return [
        ['-', opt_x, cid],
        ['+', opt_y, cid],
    ]


def build_m4(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    sections_path: str | Path | None = None,
    seed: int = DEFAULT_M4_SEED,
    template_path: str | Path | None = None,
    page: str = M4_PAGE_ID,
) -> dict:
    """Build the D-211 M4 20-pair blind G-02/G-08 diff-review page and ``m4_key.json``."""
    tpl_bytes, tpl_sha = _load_pinned_template(Path(template_path) if template_path is not None else None)
    raw_in = json.loads(Path(input_path).read_text(encoding='utf-8'))
    pairs = raw_in.get('pairs') or []
    if not pairs:
        raise Refusal('refused: M4 input contains no pairs')

    wanted_docs = {str(p.get('doc_id') or '') for p in pairs if p.get('doc_id')}
    sections_index = _load_sections_index(
        Path(sections_path) if sections_path is not None else None,
        wanted_docs,
    )

    rng = random.Random(int(seed))
    blocks: list[dict] = []
    changes: list[dict] = []
    key_items: dict[str, dict] = {}
    forbidden_tokens: set[str] = {
        'condition_a',
        'condition_c',
        'Condition A',
        'Condition C',
        'blind_cross_family_verdict',
        'blind_option_1_source',
        'blind_rationale',
    }
    context_matched = 0

    for idx, pair in enumerate(pairs, 1):
        cid = f'pair_{idx:02d}'
        doc_id = str(pair.get('doc_id') or '')
        if doc_id:
            forbidden_tokens.add(doc_id)

        heading = _clean_heading(pair.get('heading'))
        move_raw = str(pair.get('intended_move') or '')
        move_label = _MOVE_LABELS.get(move_raw, move_raw.replace('_', ' '))
        original = str(pair.get('original') or '').strip()
        cond_a = str(pair.get('condition_a') or '').strip()
        cond_c = str(pair.get('condition_c') or '').strip()

        if rng.random() < 0.5:
            opt_x_src, opt_y_src = 'A', 'C'
            opt_x_text, opt_y_text = cond_a, cond_c
        else:
            opt_x_src, opt_y_src = 'C', 'A'
            opt_x_text, opt_y_text = cond_c, cond_a

        para_orig, matched = _find_paragraph_context(
            sections_index, doc_id, str(pair.get('section') or ''), original
        )
        context_matched += int(matched)

        orig_words = _word_count(original)
        x_words = _word_count(opt_x_text)
        y_words = _word_count(opt_y_text)
        x_delta = x_words - orig_words
        y_delta = y_words - orig_words
        x_support = _support_fact(original, opt_x_text)
        y_support = _support_fact(original, opt_y_text)

        panel_axes = [
            str(ax.get('axis') or '')
            for ax in ((pair.get('verification_panel_c') or {}).get('axes') or [])
            if ax.get('status') == 'ok' and ax.get('axis')
        ]
        axes_note = ', '.join(panel_axes) if panel_axes else 'Move preserved, Meaning preserved, Support preserved, Length delta'

        blocks.append({
            'id': f'h{idx:02d}',
            'type': 'h2',
            'text': f'Pair #{idx:02d} — {heading} ({move_label})',
        })
        blocks.append({
            'id': f'q{idx:02d}',
            'type': 'quote',
            'text': f'Original sentence: {original}',
        })
        blocks.append({
            'id': f'p{idx:02d}',
            'type': 'p',
            'ops': _build_m4_ops(para_orig, original, opt_x_text, opt_y_text, cid),
        })
        changes.append({
            'id': cid,
            'title': f'Pair #{idx:02d} — {move_label}',
            'why': (
                f'Intended move: {move_label}. '
                f'Option X: {x_words} words ({x_delta:+d} vs original), {x_support}. '
                f'Option Y: {y_words} words ({y_delta:+d} vs original), {y_support}. '
                f'Verification axes active on pair (provisional, unattributed): {axes_note}.'
            ),
            'source': f'{heading} · {move_label}',
            'hints': {
                'accept': M4_OPTION_HINTS['Accept'],
                'reject': M4_OPTION_HINTS['Reject'],
                'revise': M4_OPTION_HINTS['Revise'],
            },
        })
        key_items[cid] = {
            'pair_id': str(pair.get('pair_id') or ''),
            'doc_id': doc_id,
            'section': str(pair.get('section') or ''),
            'intended_move': move_raw,
            'option_x': opt_x_src,
            'option_y': opt_y_src,
            'context_matched': matched,
        }

    data = {
        'schema': 'diff-review/1',
        'id': page,
        'title': M4_TITLE,
        'subtitle': M4_SUBTITLE,
        'meta': {
            'Source': f'Public arXiv ({len(wanted_docs)} docs, no test_half)',
            'Status': 'LLM-built provisional · expert_count = 0 · $0.00 USD',
            'Pairs': f'{len(pairs)} blind proposal pairs (Option X vs Option Y)',
        },
        'labels': dict(M4_LABELS),
        'option_hints': dict(M4_OPTION_HINTS),
        'blocks': blocks,
        'changes': changes,
    }
    html, page_sha = _render_diff_review(data, tpl_bytes)
    _verify_page_hygiene(html, data, forbidden_tokens)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / 'index.html').write_text(html, encoding='utf-8')
    key_record = {
        'schema': 'stw.d211.touchpoint-key/v1',
        'kind': 'm4',
        'page': page,
        'seed': int(seed),
        'page_sha256': page_sha,
        'template_sha256': tpl_sha,
        'decision_semantics': {
            'accept': 'option_y',
            'reject': 'option_x',
            'revise': 'tie_or_neither',
        },
        'items': key_items,
    }
    (out_p / 'm4_key.json').write_text(
        json.dumps(key_record, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )

    return {
        'kind': 'm4',
        'page': page,
        'seed': int(seed),
        'pair_count': len(pairs),
        'documents': len(wanted_docs),
        'context_matched': context_matched,
        'option_x_counts': dict(sorted(Counter(v['option_x'] for v in key_items.values()).items())),
        'template_sha256': tpl_sha,
        'page_sha256': page_sha,
        'html_sha256': sha256_bytes(html.encode('utf-8')),
    }


def _extract_answer_entries(answers_path: Path, page: str, page_sha: str) -> dict:
    if not answers_path.is_file():
        return {}
    raw = json.loads(answers_path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise Refusal('answers: expected a JSON object')
    if not raw:
        return {}
    if raw.get('schema') == 'diff-review-answers/1':
        answer = raw
    else:
        answer = raw.get(page) or {}
    if not answer:
        return {}
    if not isinstance(answer, dict) or answer.get('schema') != 'diff-review-answers/1':
        raise Refusal('answers: not in diff-review-answers/1 shape')
    if not isinstance(answer.get('answers'), dict):
        raise Refusal('answers: missing answers mapping')
    doc_id = str(answer.get('doc_id') or '')
    if doc_id and doc_id not in (page, f'{page}:{page_sha}'):
        raise Refusal(f'answers: saved for a different page ({doc_id!r} != {page!r})')
    return answer['answers']


def read_answers(kind: str, key_path: str | Path, answers_path: str | Path) -> dict:
    """Read operator ``answers.json`` and unblind using ``key_path``; returns counts only."""
    if kind not in ('m3', 'm4'):
        raise Refusal(f'refused: unsupported kind {kind!r}')
    key = json.loads(Path(key_path).read_text(encoding='utf-8'))
    if key.get('kind') != kind:
        raise Refusal(f'refused: key kind {key.get("kind")!r} does not match requested {kind!r}')

    page = str(key['page'])
    page_sha = str(key.get('page_sha256') or '')
    items: dict[str, dict] = key['items']
    raw_entries = _extract_answer_entries(Path(answers_path), page, page_sha)

    dec_counts = {'accept': 0, 'reject': 0, 'revise': 0, 'open': 0}
    notes_count = 0
    decisions: dict[str, str | None] = {cid: None for cid in items}

    for cid, entry in raw_entries.items():
        if cid not in items:
            raise Refusal(f'answers: unknown item {cid!r}')
        if not isinstance(entry, dict):
            raise Refusal(f'answers: malformed entry for {cid!r}')
        note = entry.get('note')
        if not isinstance(note, (str, type(None))):
            raise Refusal(f'answers: malformed note for {cid!r}')
        if (note or '').strip():
            notes_count += 1
        dec = entry.get('decision')
        if dec is None or dec == '':
            continue
        if dec not in ('accept', 'reject', 'revise'):
            raise Refusal(f'answers: unknown decision {dec!r}')
        decisions[cid] = dec
        dec_counts[dec] += 1

    dec_counts['open'] = len(items) - (dec_counts['accept'] + dec_counts['reject'] + dec_counts['revise'])

    if kind == 'm3':
        dmap = key.get('decision_map') or M3_DECISION_MAP
        counts = {
            'real_conflict': 0,
            'no_conflict': 0,
            'uncertain_or_context': 0,
            'unanswered': 0,
        }
        by_gt: dict[str, dict[str, int]] = {}
        for cid, meta in items.items():
            gt = str(meta.get('ground_truth_class') or 'unknown')
            bucket = by_gt.setdefault(
                gt,
                {'real_conflict': 0, 'no_conflict': 0, 'uncertain_or_context': 0, 'unanswered': 0},
            )
            dec = decisions[cid]
            label = dmap[dec] if dec is not None else 'unanswered'
            counts[label] += 1
            bucket[label] += 1
        answered = len(items) - counts['unanswered']
        return {
            'kind': 'm3',
            'page': page,
            'total': len(items),
            'answered': answered,
            'complete': answered == len(items),
            'counts': counts,
            'decision_counts': dec_counts,
            'by_ground_truth_class': dict(sorted(by_gt.items())),
            'notes': notes_count,
        }

    # kind == 'm4'
    counts = {
        'prefer_condition_c': 0,
        'prefer_condition_a': 0,
        'tie_or_neither': 0,
        'unanswered': 0,
    }
    by_move: dict[str, dict[str, int]] = {}
    for cid, meta in items.items():
        move = str(meta.get('intended_move') or 'unknown')
        bucket = by_move.setdefault(
            move,
            {'prefer_condition_c': 0, 'prefer_condition_a': 0, 'tie_or_neither': 0, 'unanswered': 0},
        )
        dec = decisions[cid]
        if dec is None:
            outcome = 'unanswered'
        elif dec == 'revise':
            outcome = 'tie_or_neither'
        elif dec == 'accept':
            outcome = 'prefer_condition_c' if meta['option_y'] == 'C' else 'prefer_condition_a'
        else:  # reject -> option_x
            outcome = 'prefer_condition_c' if meta['option_x'] == 'C' else 'prefer_condition_a'
        counts[outcome] += 1
        bucket[outcome] += 1

    answered = len(items) - counts['unanswered']
    return {
        'kind': 'm4',
        'page': page,
        'seed': key.get('seed'),
        'total': len(items),
        'answered': answered,
        'complete': answered == len(items),
        'counts': counts,
        'decision_counts': dec_counts,
        'by_move': dict(sorted(by_move.items())),
        'notes': notes_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Build and read D-211 M3/M4 diff-review touchpoint pages.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_m3 = sub.add_parser('build-m3', help='Build D-211 M3 15-pair cross-section conflict review page')
    p_m3.add_argument('--input', required=True, help='Path to D211-M3-touchpoint-15pair.json')
    p_m3.add_argument('--sections', default=None, help='Optional path to public-ood-eval/sections.jsonl')
    p_m3.add_argument('--out', required=True, help='Output directory for index.html and m3_key.json')
    p_m3.add_argument('--template', default=None, help='Optional override path to pinned diff-review/index.html')

    p_m4 = sub.add_parser('build-m4', help='Build D-211 M4 20-pair blind proposal review page')
    p_m4.add_argument('--input', required=True, help='Path to D211-M4-touchpoint-20pair.json')
    p_m4.add_argument('--sections', default=None, help='Optional path to public-ood-eval/sections.jsonl')
    p_m4.add_argument('--out', required=True, help='Output directory for index.html and m4_key.json')
    p_m4.add_argument('--seed', type=int, default=DEFAULT_M4_SEED, help='Deterministic blind randomization seed')
    p_m4.add_argument('--template', default=None, help='Optional override path to pinned diff-review/index.html')

    p_read = sub.add_parser('read-answers', help='Unblind operator answers.json and print counts-only summary')
    p_read.add_argument('--kind', required=True, choices=('m3', 'm4'))
    p_read.add_argument('--key', required=True, help='Path to m3_key.json or m4_key.json')
    p_read.add_argument('--answers', required=True, help='Path to exported diff-review answers.json')

    args = parser.parse_args(argv)
    try:
        if args.cmd == 'build-m3':
            result = build_m3(
                args.input,
                args.out,
                sections_path=args.sections,
                template_path=args.template,
            )
        elif args.cmd == 'build-m4':
            result = build_m4(
                args.input,
                args.out,
                sections_path=args.sections,
                seed=args.seed,
                template_path=args.template,
            )
        else:
            result = read_answers(args.kind, args.key, args.answers)
    except Refusal as exc:
        parser.exit(2, f'd211 touchpoints refused: {exc}\n')
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
