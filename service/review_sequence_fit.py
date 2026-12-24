"""G-05.3 real-draft sequence-fit flags review page (D-190 Option C1, D-191 Option C1, D-079, D-080, LP-27):
20 machine-flagged sequence-fit items raised on unperturbed Public OOD-01 drafts — combining clean-section
placement flags from audited MV-149 and clean-section missing-move flags from audited MV-153 — shown in place
inside their full running section text on the shared doc-review template.

Commands, in order::

    python -m service.review_sequence_fit freeze        --out OUT
    python -m service.review_sequence_fit verify-freeze --out OUT
    python -m service.review_sequence_fit build         --out OUT --root ROOT [--page ID]
    python -m service.review_sequence_fit read-answers  --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line; ``service.review_server`` serves what ``build`` registers (live only after
independent review and loop-manager check). OUT and ROOT must be gitignored or outside any git work tree,
and OUT may not lie inside ROOT. Private keys and freeze records stay in OUT; all commands print counts
only and never read ``test_half`` or private corpus documents.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

from service import review_placement as rp
from service.review_calibration import Refusal, _root
from service.review_pages import _register

PAGE = 'g05-3-sequence-fit-r313-v2'
TEMPLATE = rp.TEMPLATE
TEMPLATE_SHA = 'dae68dc7dc986552f6c8f5cdad56a16198ca6e09e1a2a2549241a475fce1544a'  # current doc-review template
TEMPLATE_COPY = 'doc-review-template.html'
OUTPUT = Path('/work/embed-write/output')
SAMPLE_SIZE = 20
MIN_PLACEMENT_PRIMARY = 3
SEED = 503001
ORDER_SEED = 503002

PRIMARY_PLACEMENT_ARM = 'qwen_top4_argmax_fixed_ge6'
FALLBACK_PLACEMENT_ARM = 'mean_top4_argmax_tau_oof'
MISSING_MOVE_SURFACE = 'all_student_eligible'
MISSING_MOVE_MODE = 'soft'
MISSING_MOVE_ARM = 'd161_move_plus_marks'

INPUTS = {
    'moves/mv149-r313/freeze.json': '57e10de12a31fe5410a9a243ea4f98e0e1cc375782b4a33fad78ccea829df6b7',
    'moves/mv149-r313/qwen_reads.jsonl': '2f955510fea0b3bb5d29c3d451f1801dd39610656173c3a8df336cea2c054b0b',
    'moves/mv149-r313/gemma_reads.jsonl': 'b7c3e83aa2fdc127d566d0409e96337c9e98f59cb362511dbe65354fb2f8adc5',
    'moves/mv149-r313/results.json': '6b8f63c76b7ff2ef511cbc58111d3f546830d4200c4fa7f75a3c071a779bffdc',
    'moves/mv153-r313/freeze.json': '3267ff807c7cd687d1833f1bd11542c9d211cafaeedf105b4a8854b98c3a7a0d',
    'moves/mv153-r313/results.json': 'c51bf489b161e3b1ee4f8a4cf7fde7901e084b5fd2482fd0160a0ece420ea159',
    'public-ood-eval/sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
}

CHOICES = ('helpful_flag', 'arguable_or_minor', 'false_flag')
OPTION_HINTS = {
    'helpful_flag': 'Genuine placement or missing-move issue worth flagging to an author.',
    'arguable_or_minor': 'Defensible or minor stylistic suggestion, but not clearly wrong as written.',
    'false_flag': 'Unhelpful or incorrect flag; the passage reads fine without this change.',
}
CATEGORIES = (
    {
        'key': 'placement',
        'label': 'Placement',
        'hint': 'Sentence flagged as potentially fitting better in another paragraph of the same section.',
    },
    {
        'key': 'missing_move',
        'label': 'Missing move',
        'hint': 'Section flagged as potentially missing an expected rhetorical move.',
    },
    {
        'key': 'suggested_target',
        'label': 'Suggested target',
        'hint': 'Target paragraph suggested as a better fit for a flagged placement sentence.',
    },
)

ROLE_LABELS = {
    'define_or_classify': 'Define or classify',
    'explain_mechanism_or_cause': 'Explain mechanism or cause',
    'provide_background_or_context': 'Provide background or context',
    'report_finding_or_observation': 'Report finding or observation',
    'state_claim_or_conclusion': 'State claim or conclusion',
    'describe_method_or_setup': 'Describe method or setup',
    'compare_or_contrast': 'Compare or contrast',
    'acknowledge_limit_or_caveat': 'Acknowledge limit or caveat',
}

TITLE = 'Real-draft sequence-fit flags audit (G-05.3)'
SUBTITLE = (
    'Twenty machine-flagged sequence-fit items (sentence placement and missing rhetorical move) raised on '
    'unperturbed Public OOD-01 open-license drafts (no test_half). Judge whether each flag would be helpful '
    'advisory feedback for the author.'
)
PLACEMENT_QUESTION = 'Is this sentence placement flag helpful?'
MISSING_MOVE_QUESTION = 'Is this missing-move flag helpful?'
NO_HEADING = 'Section without a heading'

_Z95 = 1.959963984540054
_TELLING = re.compile(
    r'mv149|mv153|qwen|gemma|sec-c-\d+|test_half',
    re.IGNORECASE,
)
_RAW_SECTION_KEY = re.compile(r'(?:\.md#[A-Za-z0-9_-]+|#[0-9a-fA-F]{6,}\b)')
_RAW_SECTION_TOKEN = re.compile(r'\S*\.md#[A-Za-z0-9_-]+|#[0-9a-fA-F]{6,}\b')


def _sanitize_reason(raw: str | None, *, doc: str, section_key: str) -> str:
    """Sanitize a reader's placement rationale against telling tokens, raw section keys, and doc IDs."""
    text = rp.show(raw or '')
    if not text:
        return ''
    if doc:
        text = re.sub(re.escape(doc), '', text, flags=re.IGNORECASE)
    if section_key and (_RAW_SECTION_KEY.search(section_key) or (doc and section_key.startswith(f'{doc}#'))):
        text = re.sub(re.escape(section_key), '', text, flags=re.IGNORECASE)
    text = _RAW_SECTION_TOKEN.sub('', text)
    text = _TELLING.sub('', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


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


def _wilson(successes: int, n: int) -> list[float] | None:
    if not n:
        return None
    p = successes / n
    denom = 1.0 + (_Z95 ** 2) / n
    centre = (p + (_Z95 ** 2) / (2.0 * n)) / denom
    half = _Z95 * math.sqrt(p * (1.0 - p) / n + (_Z95 ** 2) / (4.0 * n * n)) / denom
    return [round(max(0.0, centre - half), 6), round(min(1.0, centre + half), 6)]


def _load_reads_jsonl(path: Path, expected_model: str) -> dict[str, dict]:
    records: dict[str, dict] = {}
    with path.open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get('type') == 'header':
                if obj.get('model') != expected_model:
                    raise Refusal(f'refused: unexpected model in {path.name}')
                continue
            if obj.get('stage') == 'main':
                records[str(obj['item_id'])] = obj
    return records


def _extract_mv149_clean_flags(
    frz149: dict,
    res149: dict,
    q_recs: dict[str, dict],
    g_recs: dict[str, dict],
    ood_sections: dict[tuple[str, str], dict],
) -> tuple[str, list[dict]]:
    """Extract clean-section placement flags from audited MV-149.

    Uses ``qwen_top4_argmax_fixed_ge6``; if fewer than 3 unique clean flags exist after deduplication,
    falls back to ``mean_top4_argmax_tau_oof`` and returns the exact arm name used.
    """
    from experiments import d183_mv149_graded_two_layer_verify as mv149

    grouped = mv149._group_sections_from_main_items(frz149['main_items'])
    top_k = int(frz149.get('top_k', 4))
    fixed_cutoff = float(frz149.get('fixed_cutoff', 6.0))

    def _collect(arm_name: str, argmax_map: dict[str, dict | None], tau_fn) -> list[dict]:
        flags: list[dict] = []
        seen_spans: set[tuple[str, str, int, int, int]] = set()
        for sec in grouped:
            if sec['is_perturbed']:
                continue
            sid = sec['section_item_id']
            best = argmax_map.get(sid)
            if best is None:
                continue
            cutoff = float(tau_fn(sec))
            if float(best['score']) < cutoff:
                continue
            cand = next(
                (c for c in sec['candidates'] if str(c['candidate_display_sid']) == str(best['candidate_display_sid'])),
                None,
            )
            if cand is None:
                continue
            doc = str(cand['doc_id'])
            sec_key = str(cand['section'])
            ood = ood_sections.get((doc, sec_key))
            if ood is None:
                continue
            paras = [rp.show(p['text']) for p in ood['paragraphs']]
            flagged = rp.show(cand['candidate_sentence_text'])
            span = _find_span(paras, flagged)
            if span is None:
                continue
            para_idx, start, end = span
            span_key = (doc, sec_key, para_idx, start, end)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            target_pid = best.get('target_paragraph')
            target_excerpt = ''
            if isinstance(target_pid, str) and target_pid.startswith('P') and target_pid[1:].isdigit():
                t_idx = int(target_pid[1:]) - 1
                if 0 <= t_idx < len(paras):
                    target_excerpt = _excerpt(paras[t_idx])
            item_id = str(cand['item_id'])
            raw_reason = ((q_recs.get(item_id) or {}).get('parsed') or {}).get('reason')
            if not isinstance(raw_reason, str) or not raw_reason.strip():
                raw_reason = ((g_recs.get(item_id) or {}).get('parsed') or {}).get('reason')
            reason = _sanitize_reason(
                raw_reason if isinstance(raw_reason, str) else '',
                doc=doc,
                section_key=sec_key,
            )
            heading = _normalize_heading(ood.get('heading'), doc=doc, section_key=sec_key)
            flags.append({
                'flag_type': 'placement',
                'arm': arm_name,
                'item_key': f'placement::{doc}::{sec_key}::{para_idx}:{start}:{end}',
                'doc': doc,
                'section': sec_key,
                'heading': heading,
                'para_idx': para_idx,
                'start': start,
                'end': end,
                'flagged_text': flagged,
                'current_pid': str(cand.get('candidate_current_pid') or f'P{para_idx + 1}'),
                'target_pid': str(target_pid) if target_pid else None,
                'target_excerpt': target_excerpt,
                'reason': reason,
                'score': round(float(best['score']), 4),
                'cutoff': round(cutoff, 4),
            })
        return flags

    argmax_q = mv149._section_argmax_candidates(grouped, q_recs, max_rank=top_k)
    q_flags = _collect(PRIMARY_PLACEMENT_ARM, argmax_q, lambda _sec: fixed_cutoff)
    if len(q_flags) >= MIN_PLACEMENT_PRIMARY:
        return PRIMARY_PLACEMENT_ARM, q_flags

    # Fallback: mean_top4_argmax_tau_oof
    all_docs = sorted({str(s['doc_id']) for s in grouped})
    folds = mv149._assign_doc_folds(all_docs)
    tau_by_fold = res149['arms'][FALLBACK_PLACEMENT_ARM]['tau_oof_by_fold']
    argmax_m = mv149._section_mean_argmax_candidates(grouped, q_recs, g_recs, max_rank=top_k)
    m_flags = _collect(
        FALLBACK_PLACEMENT_ARM,
        argmax_m,
        lambda sec: float(tau_by_fold[str(folds[str(sec['doc_id'])])]),
    )
    return FALLBACK_PLACEMENT_ARM, m_flags


def _reconstruct_mv153_clean_flags(tau_oof: float) -> list[dict]:
    """Deterministically reconstruct clean-section missing-move flags on Public OOD-01 via the audited
    ``experiments/d187_mv153_d161_missing_move.py`` scorer without modifying any frozen mv153-r313 file."""
    import numpy as np
    from experiments import d187_mv153_d161_missing_move as mv153

    mv153.verify_inputs(mv153.PRODUCTION)
    disc_full, pub_full, vec_dim = mv153._load_mv153_records(mv153.PRODUCTION)
    disc_secs = mv153.build_section_records(
        mv153._project_surface_records(disc_full, surface=MISSING_MOVE_SURFACE, mode=MISSING_MOVE_MODE)
    )
    pub_secs = mv153.build_section_records(
        mv153._project_surface_records(pub_full, surface=MISSING_MOVE_SURFACE, mode=MISSING_MOVE_MODE)
    )
    models = mv153._fit_all_roles(disc_secs, (MISSING_MOVE_ARM,), vec_dim)

    out: list[dict] = []
    for sec in pub_secs:
        if not (2 <= sec['n_present_roles'] <= mv153.NUM_SUBSTANTIVE - 1):
            continue
        for r in range(mv153.NUM_SUBSTANTIVE):
            if r in sec['present_roles']:
                continue
            logit = mv153._predict_role_logit(models[MISSING_MOVE_ARM][r], sec, r)
            prob = float(1.0 / (1.0 + np.exp(-logit)))
            if prob >= tau_oof:
                out.append({
                    'doc': str(sec['doc']),
                    'section': str(sec['section']),
                    'missing_move': str(mv153.SUBSTANTIVE_ROLES[r]),
                    'score': round(prob, 6),
                    'cutoff': round(float(tau_oof), 6),
                })
    return out


def _find_span(paragraphs: list[str], sentence: str) -> tuple[int, int, int] | None:
    if not sentence:
        return None
    for idx, text in enumerate(paragraphs):
        pos = text.find(sentence)
        if pos != -1:
            return idx, pos, pos + len(sentence)
    return None


def _excerpt(text: str, limit: int = 160) -> str:
    clean = ' '.join(text.split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(' ', 1)[0]
    return (cut or clean[:limit]).rstrip(' ,;:') + '...'


def _load() -> tuple[dict, dict, dict, dict, dict, dict, dict[tuple[str, str], dict]]:
    """Verify every pinned input SHA-256 and load MV-149, MV-153, and Public OOD-01 artifacts.
    Refuses if any ``test_half`` overlap is reported."""
    for name, want in INPUTS.items():
        path = OUTPUT / name
        if not path.is_file() or _sha(path.read_bytes()) != want:
            raise Refusal(f'refused: {name} is missing or not the pinned file')

    frz149 = json.loads((OUTPUT / 'moves/mv149-r313/freeze.json').read_text(encoding='utf-8'))
    res149 = json.loads((OUTPUT / 'moves/mv149-r313/results.json').read_text(encoding='utf-8'))
    frz153 = json.loads((OUTPUT / 'moves/mv153-r313/freeze.json').read_text(encoding='utf-8'))
    res153 = json.loads((OUTPUT / 'moves/mv153-r313/results.json').read_text(encoding='utf-8'))

    if int((frz149.get('isolation') or {}).get('test_half_overlap', 1)) != 0:
        raise Refusal('refused: MV-149 freeze reports test_half overlap')
    if int((res149.get('isolation') or {}).get('test_half_overlap', 1)) != 0:
        raise Refusal('refused: MV-149 results reports test_half overlap')
    if int((frz153.get('isolation') or {}).get('public_vs_test_half_overlap', 1)) != 0:
        raise Refusal('refused: MV-153 freeze reports test_half overlap')
    if int((res153.get('isolation') or {}).get('public_vs_test_half_overlap', 1)) != 0:
        raise Refusal('refused: MV-153 results reports test_half overlap')

    q_recs = _load_reads_jsonl(OUTPUT / 'moves/mv149-r313/qwen_reads.jsonl', str(frz149['models']['qwen']))
    g_recs = _load_reads_jsonl(OUTPUT / 'moves/mv149-r313/gemma_reads.jsonl', str(frz149['models']['gemma']))

    ood_sections: dict[tuple[str, str], dict] = {}
    with (OUTPUT / 'public-ood-eval/sections.jsonl').open(encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('use') == 'test_half':
                raise Refusal('refused: test_half section found in Public OOD-01 input')
            ood_sections[(str(row['doc']), str(row['section']))] = row

    return frz149, res149, q_recs, g_recs, frz153, res153, ood_sections


def pool() -> tuple[str, list[dict], list[dict], dict[tuple[str, str], dict], dict]:
    """Assemble clean-section placement flags (MV-149) and missing-move flags (MV-153) on Public OOD-01."""
    frz149, res149, q_recs, g_recs, _, res153, ood_sections = _load()
    placement_arm, placement_flags = _extract_mv149_clean_flags(frz149, res149, q_recs, g_recs, ood_sections)

    tau_oof = float(
        res153['surfaces'][MISSING_MOVE_SURFACE][MISSING_MOVE_MODE]['public_ood']['operational']['arms'][MISSING_MOVE_ARM]['tau_oof']
    )
    raw_missing = _reconstruct_mv153_clean_flags(tau_oof)

    missing_flags: list[dict] = []
    seen_mm: set[tuple[str, str, str]] = set()
    for rec in sorted(raw_missing, key=lambda x: (x['doc'], x['section'], x['missing_move'])):
        doc = str(rec['doc'])
        sec_key = str(rec['section'])
        role = str(rec['missing_move'])
        mkey = (doc, sec_key, role)
        if mkey in seen_mm:
            continue
        ood = ood_sections.get((doc, sec_key))
        if ood is None or not ood.get('paragraphs'):
            continue
        seen_mm.add(mkey)
        heading = _normalize_heading(ood.get('heading'), doc=doc, section_key=sec_key)
        first_para = rp.show(ood['paragraphs'][0]['text'])
        missing_flags.append({
            'flag_type': 'missing_move',
            'arm': MISSING_MOVE_ARM,
            'item_key': f'missing_move::{doc}::{sec_key}::{role}',
            'doc': doc,
            'section': sec_key,
            'heading': heading,
            'para_idx': 0,  # anchored on section's first body paragraph (never h2)
            'start': 0,
            'end': len(first_para),
            'missing_move': role,
            'missing_move_label': ROLE_LABELS.get(role, role.replace('_', ' ').capitalize()),
            'score': round(float(rec['score']), 6),
            'cutoff': round(float(rec['cutoff']), 6),
        })

    sec_cache: dict[tuple[str, str], dict] = {}
    for item in (*placement_flags, *missing_flags):
        skey = (item['doc'], item['section'])
        if skey not in sec_cache:
            ood = ood_sections[skey]
            sec_cache[skey] = {
                'doc': item['doc'],
                'section': item['section'],
                'heading': _normalize_heading(ood.get('heading'), doc=item['doc'], section_key=item['section']),
                'paragraphs': [rp.show(p['text']) for p in ood['paragraphs']],
            }

    counts = {
        'placement_arm': placement_arm,
        'placement_clean_flags': len(placement_flags),
        'missing_move_arm': MISSING_MOVE_ARM,
        'missing_move_tau_oof': round(tau_oof, 6),
        'missing_move_clean_flags': len(missing_flags),
        'total_qualifying': len(placement_flags) + len(missing_flags),
        'documents': len({x['doc'] for x in (*placement_flags, *missing_flags)}),
        'sections': len(sec_cache),
    }
    return placement_arm, placement_flags, missing_flags, sec_cache, counts


def draw(placement_flags: list[dict], missing_flags: list[dict], size: int = SAMPLE_SIZE) -> list[dict]:
    """Deterministic seeded draw of ``size`` (20) flags: all qualifying clean-section placement flags plus
    round-robin document-balanced missing-move flags, ordered by shuffled document then section/position."""
    chosen: list[dict] = list(sorted(placement_flags, key=lambda x: x['item_key'])[:size])
    remaining = size - len(chosen)
    if remaining > 0:
        if len(missing_flags) < remaining:
            raise Refusal(f'refused: need {remaining} missing-move flags to reach {size}, found {len(missing_flags)}')
        rng = random.Random(str(SEED))
        by_doc: dict[str, list[dict]] = defaultdict(list)
        for item in sorted(missing_flags, key=lambda x: x['item_key']):
            by_doc[item['doc']].append(item)
        doc_order = sorted(by_doc)
        rng.shuffle(doc_order)
        for d in doc_order:
            rng.shuffle(by_doc[d])

        while len(chosen) < size:
            added = False
            for d in doc_order:
                if len(chosen) >= size:
                    break
                if by_doc[d]:
                    chosen.append(by_doc[d].pop())
                    added = True
            if not added:
                break

    if len(chosen) != size:
        raise Refusal(f'refused: expected {size} flags, got {len(chosen)}')

    docs = sorted({x['doc'] for x in chosen})
    random.Random(str(ORDER_SEED)).shuffle(docs)
    doc_rank = {d: i for i, d in enumerate(docs)}
    return sorted(
        chosen,
        key=lambda x: (doc_rank[x['doc']], x['section'], x['para_idx'], x['start'], x['item_key']),
    )


def page_view(chosen: list[dict], sections_by_key: dict[str, dict]) -> dict:
    """Build the ``doc-review/1`` JSON payload with full running section text in reading order, placement
    sentences highlighted in place (paired with left-side target paragraph callouts), missing-move flags
    anchored on each section's first body paragraph (never on h2 headings), and right-side margin bubbles
    with 3 operator choices."""
    blocks: list[dict] = []
    annotations: list[dict] = []
    para_block_id: dict[tuple[str, str, int], str] = {}
    seen_sections: list[tuple[str, str]] = []
    seen_set: set[tuple[str, str]] = set()

    for item in chosen:
        skey = (item['doc'], item['section'])
        if skey not in seen_set:
            seen_set.add(skey)
            seen_sections.append(skey)

    p_counter = 0
    for h_idx, (doc, sec_key) in enumerate(seen_sections, 1):
        sec = sections_by_key[f'{doc}::{sec_key}']
        hid = f'h{h_idx:02d}'
        blocks.append({'id': hid, 'type': 'h2', 'text': sec['heading']})
        for para_idx, text in enumerate(sec['paragraphs']):
            p_counter += 1
            pid = f'p{p_counter:03d}'
            blocks.append({'id': pid, 'type': 'p', 'text': text})
            para_block_id[(doc, sec_key, para_idx)] = pid

    placement_num = 0
    target_num = 0
    for q_idx, item in enumerate(chosen, 1):
        sec = sections_by_key[f'{item["doc"]}::{item["section"]}']
        if item['flag_type'] == 'placement':
            placement_num += 1
            label = f'Placement #{placement_num:02d}'
            para_text = sec['paragraphs'][item['para_idx']]
            block_id = para_block_id[(item['doc'], item['section'], item['para_idx'])]
            start_u16 = rp._utf16(para_text[:item['start']])
            end_u16 = rp._utf16(para_text[:item['end']])
            target_pid = item.get('target_pid')
            target_desc = (
                f'Paragraph {target_pid} (currently {item["current_pid"]})'
                if target_pid
                else f'another paragraph in this section (currently {item["current_pid"]})'
            )
            lines = [f'Suggested target: {target_desc}']
            if item.get('reason'):
                lines.append(f'Why: {item["reason"]}')
            if item.get('target_excerpt'):
                lines.append(f'Target opening: "{item["target_excerpt"]}"')
            lines.append(f'Score: {item["score"]:.1f} / 10 (cutoff >= {item["cutoff"]:.1f})')
            title = f'{label}: {PLACEMENT_QUESTION}'
            body = '\n'.join(lines)
        else:
            para_text = sec['paragraphs'][0]
            block_id = para_block_id[(item['doc'], item['section'], 0)]
            start_u16 = 0
            end_u16 = rp._utf16(para_text)
            title = MISSING_MOVE_QUESTION
            body = (
                f'Missing move: {item["missing_move_label"]} ({item["missing_move"]})\n'
                f'Score: {item["score"]:.4f} (cutoff >= {item["cutoff"]:.4f})'
            )

        annotations.append({
            'id': f'q{q_idx:02d}',
            'side': 'right',
            'kind': 'question',
            'category': item['flag_type'],
            'status': 'open',
            'block': block_id,
            'start': start_u16,
            'end': end_u16,
            'title': title,
            'body': body,
            'options': list(CHOICES),
        })

        if item['flag_type'] == 'placement':
            target_pid = item.get('target_pid')
            if isinstance(target_pid, str) and target_pid.startswith('P') and target_pid[1:].isdigit():
                t_idx = int(target_pid[1:]) - 1
                if 0 <= t_idx < len(sec['paragraphs']):
                    target_num += 1
                    target_block_id = para_block_id[(item['doc'], item['section'], t_idx)]
                    target_text = sec['paragraphs'][t_idx]
                    t_lines = [f'Suggested destination for flagged sentence from {item["current_pid"]}.']
                    if item.get('reason'):
                        t_lines.append(f'Why: {item["reason"]}')
                    annotations.append({
                        'id': f't{target_num:02d}',
                        'side': 'left',
                        'kind': 'source',
                        'category': 'suggested_target',
                        'block': target_block_id,
                        'start': 0,
                        'end': rp._utf16(target_text),
                        'title': f'{label} — Suggested target ({target_pid})',
                        'body': '\n'.join(t_lines),
                        'fields': {
                            'Flag': label,
                            'From': item['current_pid'],
                            'Target': target_pid,
                        },
                    })

    by_type = Counter(x['flag_type'] for x in chosen)
    return {
        'schema': 'doc-review/1',
        'title': TITLE,
        'subtitle': SUBTITLE,
        'meta': {
            'Source': f'Public OOD-01 unperturbed drafts ({len({x["doc"] for x in chosen})} docs, no test_half)',
            'Mix': f'{by_type["placement"]} placement + {by_type["missing_move"]} missing-move flags',
            'Sections': f'{len(seen_sections)} full sections in reading order',
        },
        'categories': [dict(c) for c in CATEGORIES],
        'option_hints': dict(OPTION_HINTS),
        'blocks': blocks,
        'annotations': annotations,
    }


def give_aways(html: str, forbidden_docs: set[str] | None = None) -> list[str]:
    """Verify the rendered page contains no private IDs, raw section keys, model names, or unexpected fields."""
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
    blocks = data['blocks']
    say(all(set(b) == {'id', 'type', 'text'} and b['type'] in ('h2', 'p') for b in blocks), 'unexpected block fields')
    heads = [b['id'] for b in blocks if b['type'] == 'h2']
    paras = [b['id'] for b in blocks if b['type'] == 'p']
    say(heads == [f'h{i:02d}' for i in range(1, len(heads) + 1)], 'non-sequential heading ids')
    say(paras == [f'p{i:03d}' for i in range(1, len(paras) + 1)], 'non-sequential paragraph ids')

    block_types = {b['id']: b['type'] for b in blocks}
    ann = data['annotations']
    for a in ann:
        btype = block_types.get(a.get('block'))
        if btype == 'h2':
            found.append(f'annotation {a.get("id")} anchored on h2 heading block {a.get("block")}')
        elif btype != 'p':
            found.append(f'annotation {a.get("id")} anchored on non-paragraph block {a.get("block")}')

    right_ann = [a for a in ann if a.get('side') == 'right']
    left_ann = [a for a in ann if a.get('side') == 'left']
    say(len(right_ann) + len(left_ann) == len(ann), 'unexpected annotation side')
    say([a['id'] for a in right_ann] == [f'q{i:02d}' for i in range(1, len(right_ann) + 1)], 'non-sequential right annotation ids')
    say([a['id'] for a in left_ann] == [f't{i:02d}' for i in range(1, len(left_ann) + 1)], 'non-sequential left annotation ids')
    for a in right_ann:
        say(
            a.get('kind') == 'question'
            and a.get('category') in ('placement', 'missing_move')
            and a.get('options') == list(CHOICES),
            f'unexpected right annotation shape on {a.get("id")}',
        )
    for a in left_ann:
        say(
            a.get('kind') == 'source'
            and a.get('category') == 'suggested_target'
            and 'options' not in a,
            f'unexpected left annotation shape on {a.get("id")}',
        )

    chrome = [
        data.get('id', ''),
        data['title'],
        data['subtitle'],
        *(f'{k}: {v}' for k, v in data['meta'].items()),
        *(b['id'] for b in blocks),
        *(a['id'] for a in ann),
        *(a['title'] for a in ann),
        *(a['body'] for a in ann),
        *(f'{k}: {v}' for a in left_ann for k, v in (a.get('fields') or {}).items()),
    ]
    headings = [b['text'] for b in blocks if b['type'] == 'h2']

    for text in chrome:
        for hit in _TELLING.finditer(text):
            if hit.group().lower() == 'test_half' and 'no test_half' in text.lower():
                continue
            found.append(f'telling token {hit.group()!r}')
    for text in (*headings, *(a['body'] for a in ann)):
        if _RAW_SECTION_KEY.search(text):
            found.append('raw section key leaked into heading or annotation')
            break
    if forbidden_docs:
        checked = '\n'.join((*chrome, *headings))
        for doc_id in sorted(forbidden_docs):
            if doc_id and doc_id in checked:
                found.append('document id leaked into page chrome, heading, or annotation')
                break
    return found


def _record() -> dict:
    placement_arm, placement_flags, missing_flags, sec_cache, counts = pool()
    chosen = draw(placement_flags, missing_flags, SAMPLE_SIZE)
    used_sections = {
        f'{x["doc"]}::{x["section"]}': sec_cache[(x['doc'], x['section'])]
        for x in chosen
    }
    return {
        'row': 'G-05.3',
        'decisions': ['D-190', 'D-191', 'D-079', 'D-080', 'LP-27'],
        'placement_arm': placement_arm,
        'missing_move_surface': MISSING_MOVE_SURFACE,
        'missing_move_mode': MISSING_MOVE_MODE,
        'missing_move_arm': MISSING_MOVE_ARM,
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
        'placement_arm': record['placement_arm'],
        'missing_move_arm': record['missing_move_arm'],
        'pool': record['pool'],
        'flags': len(chosen),
        'sections': len(record['sections']),
        'documents': len({x['doc'] for x in chosen}),
        'by_flag_type': dict(sorted(Counter(x['flag_type'] for x in chosen).items())),
    }


def freeze(out: str | Path) -> dict:
    """Freeze deterministic sample of 20 real-draft sequence-fit flags and copy pinned template to OUT."""
    out_p = Path(out)
    _root(out_p, 'output directory')
    template = _template(TEMPLATE)
    record = _record()
    path = out_p / 'freeze.json'
    if path.exists():
        raise Refusal('refused: freeze.json exists; the freeze is made once')
    raw = _bytes(record)
    _atomic_write_bytes(path, raw)
    _atomic_write_bytes(out_p / TEMPLATE_COPY, template)
    return _summary(record, raw)


def verify_freeze(out: str | Path) -> dict:
    """Re-run freeze rule from pinned inputs and compare exact bytes against OUT/freeze.json."""
    _, raw = _frozen(out)
    _template(Path(out) / TEMPLATE_COPY)
    if _bytes(_record()) != raw:
        raise Refusal('refused: freeze.json differs from what the rule gives')
    return {'ok': True, 'freeze_sha256': _sha(raw)}


def build(out: str | Path, root: str | Path, page: str = PAGE) -> dict:
    """Build and register the blind G-05.3 review page from the freeze; private key stays in OUT."""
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

    asked = [a['id'] for a in view['annotations'] if a.get('side') == 'right']
    key = {
        'page': page,
        'page_sha256': page_sha,
        'template_sha256': template_sha,
        'freeze_sha256': _sha(raw),
        'placement_arm': record['placement_arm'],
        'missing_move_arm': record['missing_move_arm'],
        'code': code,
        'items': {
            ident: {
                k: x.get(k)
                for k in ('flag_type', 'arm', 'item_key', 'doc', 'section', 'score', 'cutoff',
                          'missing_move', 'current_pid', 'target_pid')
            }
            for ident, x in zip(asked, record['chosen'], strict=True)
        },
        'choices': {ident: {c: c for c in CHOICES} for ident in asked},
    }
    _atomic_write_bytes(
        out_p / f'key-{page}-{page_sha[:12]}.json',
        (json.dumps(key, ensure_ascii=False) + '\n').encode('utf-8'),
    )
    try:
        _register(root_p, {page: (TITLE, html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None

    return {
        'flags': len(key['items']),
        'by_flag_type': dict(sorted(Counter(x['flag_type'] for x in record['chosen']).items())),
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
    """Read saved operator answers and return counts-only tallies by flag type and verdict,
    with Wilson 95% intervals compatible with G-05 gate aggregation."""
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
    helpful = counts['helpful_flag']
    broad = helpful + counts['arguable_or_minor']

    by_flag_type: dict[str, dict[str, int]] = {}
    for ftype in ('placement', 'missing_move'):
        idents = [ident for ident, meta in key['items'].items() if meta['flag_type'] == ftype]
        by_flag_type[ftype] = _tally(given[i] for i in idents)

    strict_p = (helpful / answered) if answered else None
    broad_p = (broad / answered) if answered else None
    metrics = [
        {
            'metric': 'strict_precision',
            'value': round(strict_p, 6) if strict_p is not None else None,
            'n': answered,
            'interval': _wilson(helpful, answered),
            'method': 'wilson95',
        },
        {
            'metric': 'broad_precision',
            'value': round(broad_p, 6) if broad_p is not None else None,
            'n': answered,
            'interval': _wilson(broad, answered),
            'method': 'wilson95',
        },
    ]

    return {
        'row': 'G-05.3',
        'placement_arm': key['placement_arm'],
        'missing_move_arm': key['missing_move_arm'],
        'flags': len(key['items']),
        'answered': answered,
        'complete': answered == len(key['items']),
        'counts': counts,
        'by_flag_type': by_flag_type,
        'strict_precision': strict_p,
        'broad_precision': broad_p,
        'metrics': metrics,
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
        p.exit(2, f'sequence-fit page refused: {exc}\n')
    print(json.dumps(got, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
