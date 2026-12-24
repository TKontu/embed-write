"""MV-59: Gate (5) blind gold-slice doc-review page builder and D-100 person-touchpoint reader.

Consumes MV-57's exact ``scheme.json``, ``sections.jsonl``, ``table.jsonl``, and ``report.json`` plus an explicit
``config.json`` with zero hidden defaults. Caller: its own command line, unwired by design until MV-44's freeze runs
it::

    python -m experiments.closed_labelling_gold build   --scheme FILE --sections FILE --config FILE --out DIR --root DIR [--page ID]
    python -m experiments.closed_labelling_gold summary --out DIR --answers FILE [--page ID]
    python -m experiments.closed_labelling_gold read    --out DIR --table FILE --report FILE --answers FILE [--page ID]
    python -m experiments.closed_labelling_gold blend   --out DIR --table FILE --report FILE --answers FILE --out-table FILE [--page ID]

``build`` is strictly blind: it never opens ``table.jsonl``, ``report.json``, or any reader journal, refuses any
section from ``not_shown``, verifies the pinned ``doc-review`` template sha256 (D-079, D-080), and writes zero model
answers into the generated page. ``read`` implements D-100's Gate (5) touchpoint reading (stops no labelling and drops
nothing by itself). ``blend`` implements MV-44's optional D-100 soft-vote mode, forcing ``counts = false`` on every
gold-slice row and tagging blended heads in ``top_up`` so MV-58 (``experiments/move_tagger_multi.py``) with
``top_up_in_train = true`` trains on blended person votes while keeping them strictly out of ``eval_mask``.

Memory: ``read`` and ``blend`` stream ``table.jsonl`` line by line; ``build`` bounds page size under ``doc-review``'s
4 MiB cap.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from experiments import closed_labelling as cl
from experiments import moves_inventory as mi
from service import review_placement as rp
from service.review_calibration import Refusal
from service.review_moves import sentence_spans
from service.review_pages import _register

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = rp.TEMPLATE
TEMPLATE_SHA = '1bd688d929a41b214d3b5c0931f26949a980097355dd7015802fd9193a89daa0'  # LP-27: repaired doc-review (c7c7486)
USES = ('main', 'top-up')
MARK_ANSWERS = ('yes', 'no', 'unsure', None)
PAGE_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
MAX_PAGE_BYTES = 4 * 1024 * 1024

REQUIRED_CONFIG_KEYS = frozenset({
    'page_id',
    'title',
    'subtitle',
    'meta',
    'tasks',
    'min_answered',
    'person_certainty',
    'published_kappa_range',
    'bootstrap_draws',
    'bootstrap_seed',
    'soft_vote_weight',
    'not_shown',
})
OPTIONAL_CONFIG_KEYS = frozenset({'none_option', 'mark_options'})
ALL_CONFIG_KEYS = REQUIRED_CONFIG_KEYS | OPTIONAL_CONFIG_KEYS


# --- helpers & strict validation ----------------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: _sha256_file(Path(__file__)),
        Path(mi.__file__).name: _sha256_file(Path(mi.__file__)),
    }


def _once(name: str):
    def hook(pairs):
        if len({k for k, _ in pairs}) < len(pairs):
            raise SystemExit(f'refused: {name} has a duplicate field in one object')
        return dict(pairs)
    return hook


def _load_json(path: Path, name: str):
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {name} is missing')
    try:
        return json.loads(p.read_bytes(), object_pairs_hook=_once(name))
    except ValueError as exc:
        raise SystemExit(f'refused: {name} is not valid JSON: {exc}') from None


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    with part.open('w', encoding='utf-8') as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


def _atomic_json(path: Path, obj) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    _atomic_write_text(path, text)


@contextlib.contextmanager
def _dir_lock(folder: Path):
    folder = Path(folder)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = folder / '.lock'
    with lock_path.open('a+', encoding='utf-8') as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _check_private_path(path: Path, label: str) -> Path:
    resolved = Path(path).resolve()
    if resolved.is_relative_to(REPO) and not resolved.is_relative_to(REPO / 'output'):
        raise SystemExit(f'refused: {label} would stand inside tracked repo directories; use a path outside git or under output/')
    if any((parent / '.git').exists() for parent in (resolved, *resolved.parents)):
        base = next((p for p in (resolved, *resolved.parents) if p.is_dir()), None)
        if base is not None:
            ignored = subprocess.run(
                ['git', '-C', str(base), 'check-ignore', '-q', str(resolved)],
                capture_output=True,
            ).returncode == 0
            if not ignored:
                raise SystemExit(
                    f'refused: {label} is inside a git work tree and not gitignored (tracked repo guard)'
                )
    return resolved


def _is_str(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _is_bool(x) -> bool:
    return isinstance(x, bool)


def _req(obj, key, pred, where):
    if not isinstance(obj, dict) or key not in obj or not pred(obj[key]):
        raise SystemExit(f'refused: {where}: {key} is missing or malformed')
    return obj[key]


def _validate_page_id(page_id: str) -> str:
    if not isinstance(page_id, str) or not PAGE_ID_RE.fullmatch(page_id):
        raise SystemExit('refused: invalid page_id')
    return page_id


def check_config(config, scheme) -> dict:
    """Validate explicit config.json against scheme.json with zero hidden defaults."""
    if not isinstance(config, dict):
        raise SystemExit('refused: config.json is not a JSON object')
    unknown = set(config) - ALL_CONFIG_KEYS
    if unknown:
        raise SystemExit(f'refused: config.json has unknown keys: {", ".join(sorted(unknown))}')
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        raise SystemExit(f'refused: config.json missing required keys: {", ".join(sorted(missing))}')

    page_id = _validate_page_id(_req(config, 'page_id', _is_str, 'config'))
    title = _req(config, 'title', _is_str, 'config')
    subtitle = _req(config, 'subtitle', _is_str, 'config')
    meta = _req(config, 'meta', lambda x: isinstance(x, dict), 'config')
    if any(not _is_str(k) or not _is_str(v) for k, v in meta.items()):
        raise SystemExit('refused: config.meta must map non-empty strings to non-empty strings')

    tasks = _req(config, 'tasks', lambda x: isinstance(x, list) and bool(x) and all(_is_str(t) for t in x), 'config')
    if len(set(tasks)) != len(tasks):
        raise SystemExit('refused: config.tasks has duplicate entries')

    role_names = [r['name'] for r in scheme['roles']]
    mark_names = [m['name'] for m in scheme['marks']]
    allowed_tasks = {'role', *mark_names}
    if not set(tasks) <= allowed_tasks:
        raise SystemExit('refused: config.tasks names a task not in scheme.json')

    has_role = 'role' in tasks
    has_marks = any(t != 'role' for t in tasks)

    none_option = config.get('none_option')
    if has_role:
        if not _is_str(none_option):
            raise SystemExit('refused: config.none_option is required when "role" is in tasks')
        none_stripped = none_option.strip()
        if none_stripped.casefold() in {r.strip().casefold() for r in role_names} or none_stripped.casefold() == 'other':
            raise SystemExit('refused: config.none_option must be disjoint from scheme roles and "other"')
    elif none_option is not None and not _is_str(none_option):
        raise SystemExit('refused: config.none_option is malformed')

    mark_options = config.get('mark_options')
    if has_marks and mark_options is None:
        raise SystemExit('refused: config.mark_options must have exact keys yes, no, unsure when marks are in tasks')
    if mark_options is not None:
        if not isinstance(mark_options, dict) or set(mark_options) != {'yes', 'no', 'unsure'}:
            raise SystemExit('refused: config.mark_options must have exact keys yes, no, unsure')
        if not all(_is_str(mark_options[k]) for k in ('yes', 'no', 'unsure')):
            raise SystemExit('refused: config.mark_options values must be non-empty strings')
        vals = [mark_options[k].strip() for k in ('yes', 'no', 'unsure')]
        if len(set(vals)) != 3:
            raise SystemExit('refused: config.mark_options values must be unique')

    min_answered = _req(config, 'min_answered', lambda x: _is_int(x) and x > 0, 'config')
    person_certainty = _req(config, 'person_certainty', lambda x: _is_num(x) and 0.0 < float(x) < 1.0, 'config')
    pub_range = _req(
        config,
        'published_kappa_range',
        lambda x: isinstance(x, list) and len(x) == 2 and all(_is_num(v) and 0.0 <= float(v) <= 1.0 for v in x)
        and float(x[0]) <= float(x[1]),
        'config',
    )
    bootstrap_draws = _req(config, 'bootstrap_draws', lambda x: _is_int(x) and x >= 1, 'config')
    bootstrap_seed = _req(config, 'bootstrap_seed', lambda x: _is_int(x) and x >= 0, 'config')
    soft_vote_weight = _req(config, 'soft_vote_weight', lambda x: _is_num(x) and float(x) > 0.0, 'config')
    not_shown = _req(config, 'not_shown', lambda x: isinstance(x, list) and all(_is_str(d) for d in x), 'config')

    return {
        'page_id': page_id,
        'title': title.strip(),
        'subtitle': subtitle.strip(),
        'meta': {k.strip(): v.strip() for k, v in meta.items()},
        'tasks': list(tasks),
        'none_option': none_option.strip() if isinstance(none_option, str) else None,
        'mark_options': (
            {k: mark_options[k].strip() for k in ('yes', 'no', 'unsure')}
            if isinstance(mark_options, dict) else None
        ),
        'min_answered': int(min_answered),
        'person_certainty': float(person_certainty),
        'published_kappa_range': [float(pub_range[0]), float(pub_range[1])],
        'bootstrap_draws': int(bootstrap_draws),
        'bootstrap_seed': int(bootstrap_seed),
        'soft_vote_weight': float(soft_vote_weight),
        'not_shown': [d.strip() for d in not_shown],
    }


def _read_sections(path: Path, not_shown: set[str], scheme: dict | None = None) -> list[dict]:
    """Validate sections.jsonl against MV-57's schema, deduplicating multi-stretch sections."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit('refused: sections.jsonl is missing')

    example_sections: set[tuple[str, str]] = set()
    if scheme is not None:
        for kind in ('roles', 'marks'):
            for item in scheme.get(kind, ()):
                for ex in item.get('examples', ()):
                    example_sections.add((ex['doc'].strip(), ex['section'].strip()))

    sections_by_key: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []
    spans_by_key: dict[tuple[str, str], list[tuple[int, int]]] = {}

    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw, object_pairs_hook=_once(f'sections.jsonl line {i}'))
            except ValueError as exc:
                raise SystemExit(f'refused: sections.jsonl line {i} is not valid JSON: {exc}') from None

            doc = _req(obj, 'doc', _is_str, f'sections line {i}')
            sec = _req(obj, 'section', _is_str, f'sections line {i}')
            area = _req(obj, 'area', _is_str, f'sections line {i}')
            use = _req(obj, 'use', lambda u: u in USES, f'sections line {i}')
            paras = _req(obj, 'paragraphs', lambda x: isinstance(x, list) and bool(x), f'sections line {i}')

            if doc.strip() in not_shown:
                raise SystemExit(f'refused: sections line {i} is from a document in not_shown')
            if (doc.strip(), sec.strip()) in example_sections:
                raise SystemExit(f'refused: sections line {i} is a prompt-example section from scheme.json')

            for p_idx, para in enumerate(paras, 1):
                _req(para, 'text', _is_str, f'sections line {i} paragraph {p_idx}')
                _req(para, 'frame', lambda f: isinstance(f, list) and all(_is_str(s) for s in f),
                     f'sections line {i} paragraph {p_idx}')
                if sentence_spans(para) is None:
                    raise SystemExit(f'refused: sections line {i} paragraph {p_idx}: frame sentence not found in text')

            n_sents = sum(len(para['frame']) for para in paras)
            if n_sents <= 0:
                raise SystemExit(f'refused: sections line {i} has no frame sentences')

            if 'stretch' in obj:
                st = obj['stretch']
                if not (isinstance(st, list) and len(st) == 2 and all(_is_int(k) for k in st) and 0 <= st[0] < st[1] <= n_sents):
                    raise SystemExit(f'refused: sections line {i}: stretch is malformed or out of range')
                a, b = st[0], st[1]
            else:
                a, b = 0, n_sents

            key = (doc, sec)
            canon = _sha256_obj([area, obj.get('heading'), paras])
            existing_spans = spans_by_key.setdefault(key, [])
            if any(a < d and c < b for c, d in existing_spans):
                raise SystemExit(f'refused: sections line {i} duplicates or overlaps an earlier stretch of the same section')
            existing_spans.append((a, b))

            if key in sections_by_key:
                if sections_by_key[key]['_canon'] != canon:
                    raise SystemExit(f'refused: two stretches of section line {i} differ in area, heading, or paragraphs')
                continue

            sections_by_key[key] = {
                'doc': doc,
                'section': sec,
                'area': area,
                'use': use,
                'heading': obj.get('heading'),
                'paragraphs': paras,
                'n_sentences': n_sents,
                '_canon': canon,
            }
            order.append(key)

    if not order:
        raise SystemExit('refused: sections.jsonl is empty')

    result = []
    for key in order:
        sec_obj = sections_by_key[key]
        asked = sorted({idx for a, b in spans_by_key[key] for idx in range(a, b)})
        sec_obj['asked_indices'] = asked
        result.append(sec_obj)
    return result


def _check_report(report, scheme) -> tuple[list[str], list[str]]:
    if not isinstance(report, dict):
        raise SystemExit('refused: report.json is malformed')
    roles = _req(report, 'roles', lambda x: isinstance(x, list) and bool(x) and all(_is_str(r) for r in x), 'report')
    marks = _req(report, 'marks', lambda x: isinstance(x, list) and all(_is_str(m) for m in x), 'report')
    if len(set(roles)) != len(roles) or 'other' not in roles or len(roles) < 2:
        raise SystemExit('refused: report.json roles are malformed')
    if len(set(marks)) != len(marks) or 'role' in marks or (set(roles) & set(marks)):
        raise SystemExit('refused: report.json marks are malformed')
    scheme_roles = [r['name'] for r in scheme['roles']] + ['other']
    scheme_marks = [m['name'] for m in scheme['marks']]
    if set(roles) != set(scheme_roles):
        raise SystemExit('refused: report.json roles do not match scheme.json')
    if set(marks) != set(scheme_marks):
        raise SystemExit('refused: report.json marks do not match scheme.json')
    return roles, marks


def _validate_table_row(obj, line_no: int, role_set: set[str], mark_list: list[str], mark_set: set[str]) -> dict:
    _req(obj, 'doc', _is_str, f'table line {line_no}')
    _req(obj, 'section', _is_str, f'table line {line_no}')
    _req(obj, 'sentence', lambda x: _is_int(x) and x >= 0, f'table line {line_no}')
    _req(obj, 'area', _is_str, f'table line {line_no}')
    _req(obj, 'use', lambda u: u in USES, f'table line {line_no}')
    _req(obj, 'counts', _is_bool, f'table line {line_no}')
    top_up = _req(obj, 'top_up', lambda x: isinstance(x, list) and all(_is_str(t) for t in x), f'table line {line_no}')
    _req(obj, 'fold', lambda x: _is_int(x) and x >= 0, f'table line {line_no}')
    role_obj = _req(obj, 'role', lambda x: isinstance(x, dict), f'table line {line_no}')
    marks_obj = _req(obj, 'marks', lambda x: isinstance(x, dict), f'table line {line_no}')

    for rk in ('A', 'B'):
        if rk not in role_obj or (role_obj[rk] is not None and role_obj[rk] not in role_set):
            raise SystemExit(f'refused: table line {line_no} malformed role.{rk}')
    if 'soft' not in role_obj:
        raise SystemExit(f'refused: table line {line_no} missing role.soft')
    rsoft = role_obj['soft']
    if rsoft is not None:
        if not isinstance(rsoft, dict) or not rsoft or not set(rsoft) <= role_set:
            raise SystemExit(f'refused: table line {line_no} malformed role.soft')
        if not all(_is_num(v) and float(v) >= 0.0 for v in rsoft.values()) or abs(sum(rsoft.values()) - 1.0) > 1e-4:
            raise SystemExit(f'refused: table line {line_no} role.soft probabilities must sum to 1')

    if not mark_set <= set(marks_obj):
        raise SystemExit(f'refused: table line {line_no} missing mark columns')
    for m in mark_list:
        mc = marks_obj[m]
        if not isinstance(mc, dict) or 'A' not in mc or 'B' not in mc or 'soft' not in mc:
            raise SystemExit(f'refused: table line {line_no} malformed mark {m}')
        if mc['A'] not in MARK_ANSWERS or mc['B'] not in MARK_ANSWERS:
            raise SystemExit(f'refused: table line {line_no} invalid mark answer')
        ms = mc['soft']
        if ms is not None and (not _is_num(ms) or not (0.0 <= float(ms) <= 1.0)):
            raise SystemExit(f'refused: table line {line_no} invalid mark soft value')

    for cat in top_up:
        if cat != 'role' and cat not in role_set and cat not in mark_set:
            raise SystemExit(f'refused: table line {line_no} unknown top_up category')

    return obj


# --- doc-review page construction ---------------------------------------------------------------------------------

def _stop(text: str) -> str:
    s = ' '.join(text.split())
    return s if s and s[-1] in '.?!' else s + '.'


def _build_view(sections: list[dict], scheme: dict, cfg: dict) -> tuple[dict, dict, dict]:
    """Construct doc-review/1 JSON, item key map, and choices map. Strictly blind (zero model answers)."""
    roles = scheme['roles']
    marks_by_name = {m['name']: m for m in scheme['marks']}
    tasks = cfg['tasks']

    option_hints: dict[str, str] = {}
    role_options: list[str] = []
    if 'role' in tasks:
        for r in roles:
            role_options.append(r['name'])
            option_hints[r['name']] = f"{_stop(r['definition'])} Test: {_stop(r['test'])}"
        none_opt = cfg['none_option']
        role_options.append(none_opt)
        option_hints[none_opt] = _stop(scheme['other'])

    mark_tasks = [t for t in tasks if t != 'role']
    mark_opts_cfg = cfg['mark_options']
    if mark_tasks and mark_opts_cfg is not None:
        # Top-level generic fallback hints for Review menu when marks are asked
        option_hints.setdefault(mark_opts_cfg['yes'], 'Mark applies to this sentence (see item-specific hint).')
        option_hints.setdefault(mark_opts_cfg['no'], 'Mark does not apply to this sentence.')
        option_hints.setdefault(mark_opts_cfg['unsure'], 'Unsure whether this mark applies to this sentence.')

    total_asked_sents = sum(len(s['asked_indices']) for s in sections)
    multi_task = len(tasks) > 1

    blocks: list[dict] = []
    annotations: list[dict] = []
    items_key: dict[str, dict] = {}
    choices_map: dict[str, dict[str, str]] = {}

    sent_counter = 0
    ann_counter = 0
    for s_idx, sec in enumerate(sections, 1):
        heading_raw = sec.get('heading')
        heading_text = rp.show(heading_raw) if _is_str(heading_raw) else f'Section {s_idx}'
        blocks.append({'id': f's{s_idx}-heading', 'type': 'h2', 'text': heading_text})
        asked_set = set(sec['asked_indices'])

        local_sent = 0
        for p_idx, para in enumerate(sec['paragraphs'], 1):
            text = rp.show(para['text'])
            spans = sentence_spans(para)
            if spans is None:
                raise SystemExit(f'refused: section {s_idx} paragraph {p_idx}: sentence not found in paragraph')
            block_id = f's{s_idx}-p{p_idx}'
            blocks.append({'id': block_id, 'type': 'p', 'text': text})

            for start, end in spans:
                sent_idx_in_sec = local_sent
                local_sent += 1
                if sent_idx_in_sec not in asked_set:
                    continue
                sent_counter += 1
                u_start = rp._utf16(text[:start])
                u_end = rp._utf16(text[:end])

                for task in tasks:
                    ann_counter += 1
                    ann_id = f'q{ann_counter:04d}'
                    items_key[ann_id] = {
                        'doc': sec['doc'],
                        'section': sec['section'],
                        'sentence': sent_idx_in_sec,
                        'task': task,
                    }
                    if task == 'role':
                        title = (
                            f'Sentence {sent_counter} of {total_asked_sents} · role'
                            if multi_task else f'Sentence {sent_counter} of {total_asked_sents}'
                        )
                        annotations.append({
                            'id': ann_id,
                            'side': 'right',
                            'kind': 'question',
                            'status': 'open',
                            'block': block_id,
                            'start': u_start,
                            'end': u_end,
                            'title': title,
                            'body': 'What role does this sentence play here?',
                            'options': list(role_options),
                        })
                        choices_map[ann_id] = {
                            **{r['name']: r['name'] for r in roles},
                            cfg['none_option']: 'other',
                        }
                    else:
                        m = marks_by_name[task]
                        title = (
                            f'Sentence {sent_counter} of {total_asked_sents} · {task}'
                            if multi_task else f'Sentence {sent_counter} of {total_asked_sents}'
                        )
                        mark_choice_objs = [
                            {
                                'label': mark_opts_cfg['yes'],
                                'hint': f"{_stop(m['definition'])} Test: {_stop(m['test'])}",
                            },
                            {
                                'label': mark_opts_cfg['no'],
                                'hint': _stop(m['no']),
                            },
                            {
                                'label': mark_opts_cfg['unsure'],
                                'hint': 'Unsure whether this mark applies to this sentence.',
                            },
                        ]
                        annotations.append({
                            'id': ann_id,
                            'side': 'right',
                            'kind': 'question',
                            'status': 'open',
                            'block': block_id,
                            'start': u_start,
                            'end': u_end,
                            'title': title,
                            'body': f"{task}: {_stop(m['test'])}",
                            'options': mark_choice_objs,
                        })
                        choices_map[ann_id] = {
                            mark_opts_cfg['yes']: 'yes',
                            mark_opts_cfg['no']: 'no',
                            mark_opts_cfg['unsure']: 'unsure',
                        }

    # Definitions appendix at the foot (after all sections)
    blocks.append({'id': 'definitions-heading', 'type': 'h2', 'text': 'Definitions'})
    def_idx = 0
    if 'role' in tasks:
        for r in roles:
            def_idx += 1
            blocks.append({
                'id': f'def-{def_idx}',
                'type': 'p',
                'text': f"{r['name']}: {_stop(r['definition'])} Test: {_stop(r['test'])}",
            })
        def_idx += 1
        blocks.append({
            'id': f'def-{def_idx}',
            'type': 'p',
            'text': f"{cfg['none_option']}: {_stop(scheme['other'])}",
        })
    for task in tasks:
        if task == 'role':
            continue
        m = marks_by_name[task]
        def_idx += 1
        blocks.append({
            'id': f'def-{def_idx}',
            'type': 'p',
            'text': f"{m['name']}: {_stop(m['definition'])} Test: {_stop(m['test'])} No: {_stop(m['no'])}",
        })

    view = {
        'schema': 'doc-review/1',
        'title': cfg['title'],
        'subtitle': cfg['subtitle'],
        'meta': dict(cfg['meta']),
        'option_hints': option_hints,
        'blocks': blocks,
        'annotations': annotations,
    }
    return view, items_key, choices_map


# --- plan & answer loading/verification ---------------------------------------------------------------------------

def _load_verified_plan(out: Path, page: str | None = None, *, verify_inputs: bool = True) -> tuple[dict, dict, str, str]:
    """Load and verify gold_plan.json and gold_key.json; returns (plan, key, plan_sha, key_sha)."""
    out = Path(out)
    plan_path = out / 'gold_plan.json'
    key_path = out / 'gold_key.json'
    plan = _load_json(plan_path, 'gold_plan.json')
    key = _load_json(key_path, 'gold_key.json')
    if not isinstance(plan, dict) or plan.get('row') != 'MV-59':
        raise SystemExit('refused: gold_plan.json is malformed')
    if not isinstance(key, dict) or 'items' not in key or 'choices' not in key:
        raise SystemExit('refused: gold_key.json is malformed')

    plan_sha = _sha256_file(plan_path)
    key_sha = _sha256_file(key_path)
    if plan.get('key_sha256') != key_sha:
        raise SystemExit('refused: gold_key.json has changed since build')
    if plan.get('code_sha256') != _code_hashes():
        raise SystemExit('refused: code has changed since build')
    if plan.get('template_sha256') != TEMPLATE_SHA:
        raise SystemExit('refused: gold_plan.json template_sha256 does not match pinned TEMPLATE_SHA')
    if key.get('page_id') != plan.get('page_id') or key.get('page_sha256') != plan.get('page_sha256'):
        raise SystemExit('refused: gold_key.json does not match gold_plan.json')
    if page is not None:
        _validate_page_id(page)
        if page != plan['page_id']:
            raise SystemExit(f'refused: --page {page!r} does not match gold_plan.json page_id {plan["page_id"]!r}')

    if verify_inputs:
        files = plan.get('files') or {}
        for name, sha_key in (('scheme', 'scheme_sha256'), ('sections', 'sections_sha256'), ('config', 'config_sha256')):
            fpath = files.get(name)
            if not _is_str(fpath) or not Path(fpath).is_file():
                raise SystemExit(f'refused: pinned input {name} is missing')
            if _sha256_file(Path(fpath)) != plan.get(sha_key):
                raise SystemExit(f'refused: pinned input {name} has changed since build')

    return plan, key, plan_sha, key_sha


def _load_answers(answers_path: Path, plan: dict, key: dict) -> tuple[dict[str, tuple[str | None, str | None, str | None]], str | None, str]:
    """Load answers.json (server format or direct doc-review-answers/1 export).

    Returns ({ann_id: (canonical_choice_or_None, note_or_None, timestamp_or_None)}, exported_at, answers_sha256).
    """
    p = Path(answers_path)
    if not p.is_file():
        raise SystemExit('refused: answers.json is missing')
    answers_sha = _sha256_file(p)
    raw = _load_json(p, 'answers.json')
    if not isinstance(raw, dict):
        raise SystemExit('refused: answers.json is malformed')

    page_id = plan['page_id']
    page_sha = plan['page_sha256']
    if 'schema' in raw:
        payload = raw
    else:
        if page_id not in raw or raw[page_id] is None:
            return {}, None, answers_sha
        payload = raw[page_id]
        if not isinstance(payload, dict):
            raise SystemExit('refused: answers.json entry for page is malformed')

    if payload.get('schema') != 'doc-review-answers/1' or not isinstance(payload.get('answers'), dict):
        raise SystemExit('refused: answers.json is not in doc-review-answers/1 shape')

    expected_doc_id = f'{page_id}:{page_sha}'
    if payload.get('doc_id') != expected_doc_id:
        raise SystemExit('refused: answers.json was saved for a different build of the page')

    choices = key['choices']
    entries: dict[str, tuple[str | None, str | None, str | None]] = {}
    for ann_id, item in payload['answers'].items():
        if ann_id not in choices:
            raise SystemExit(f'refused: answers.json contains unknown item {ann_id}')
        if not isinstance(item, dict):
            raise SystemExit(f'refused: answers.json item {ann_id} is malformed')
        label = item.get('choice')
        if label is not None:
            if not isinstance(label, str) or label not in choices[ann_id]:
                raise SystemExit(f'refused: answers.json item {ann_id} has unknown option')
            canonical = choices[ann_id][label]
        else:
            canonical = None
        note = item.get('note')
        if note is not None and not isinstance(note, str):
            raise SystemExit(f'refused: answers.json item {ann_id} has malformed note')
        at = item.get('at')
        if at is not None and not isinstance(at, str):
            raise SystemExit(f'refused: answers.json item {ann_id} has malformed timestamp')
        entries[ann_id] = (canonical, note, at)

    exported_at = payload.get('exported_at') if isinstance(payload.get('exported_at'), str) else None
    return entries, exported_at, answers_sha


# --- D-100 statistics & whole-document bootstrap ------------------------------------------------------------------

def _raw_agreement(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None) -> float:
    if len(a) == 0:
        return float('nan')
    if w is None:
        return float(np.mean(a == b))
    total = float(w.sum())
    if total <= 0.0:
        return float('nan')
    return float(w[a == b].sum() / total)


def _ci_linear(vals: np.ndarray) -> list[float | None]:
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return [None, None]
    lo, hi = np.percentile(finite, [2.5, 97.5], method='linear')
    return [float(lo), float(hi)]


def _doc_bootstrap_weights(
    docs: list[str], draws: int, seed: int, all_docs: list[str] | None = None
) -> list[np.ndarray]:
    if not docs:
        return []
    universe = np.unique(np.asarray(all_docs if all_docs is not None else docs, dtype=object))
    n_docs = len(universe)
    doc_to_idx = {d: i for i, d in enumerate(universe.tolist())}
    inv = np.array([doc_to_idx[d] for d in docs], dtype=np.intp)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(draws, n_docs))
    return [np.bincount(d, minlength=n_docs).astype(np.float64)[inv] for d in idx]


def _classify_noise(ci: list[float | None], person_certainty: float) -> str:
    lo, hi = ci
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return 'cannot tell'
    if hi < person_certainty:
        return 'further from the person than that noise explains'
    base = "within the person's noise"
    if lo > person_certainty:
        pct = round(person_certainty * 100)
        return (
            f'{base} — and more agreement than a marker right {pct}% allows: '
            f'certainty may be too low for these marks, or errors are shared'
        )
    return base


def _paired_metrics(
    person_vals: list[str],
    other_vals: list[str],
    docs: list[str],
    *,
    draws: int,
    seed: int,
    person_certainty: float | None = None,
    all_docs: list[str] | None = None,
) -> dict:
    n = len(person_vals)
    if n == 0:
        out = {
            'n': 0,
            'raw_agreement': None,
            'raw_agreement_ci': [None, None],
            'kappa': None,
            'kappa_ci': [None, None],
        }
        if person_certainty is not None:
            out['reading'] = 'cannot tell'
        return out

    a = np.asarray(person_vals, dtype=object)
    b = np.asarray(other_vals, dtype=object)
    raw = _raw_agreement(a, b)
    kap = mi.kappa(a, b)
    weights = _doc_bootstrap_weights(docs, draws, seed, all_docs=all_docs)
    raw_boot = np.array([_raw_agreement(a, b, w) for w in weights], dtype=np.float64)
    kap_boot = np.array([mi.kappa(a, b, w) for w in weights], dtype=np.float64)
    raw_ci = _ci_linear(raw_boot)
    kap_ci = _ci_linear(kap_boot)
    out = {
        'n': n,
        'raw_agreement': float(raw) if math.isfinite(raw) else None,
        'raw_agreement_ci': raw_ci,
        'kappa': float(kap) if math.isfinite(kap) else None,
        'kappa_ci': kap_ci,
    }
    if person_certainty is not None:
        out['reading'] = _classify_noise(raw_ci, person_certainty)
    return out


# --- commands -----------------------------------------------------------------------------------------------------

def build(
    scheme_path: Path,
    sections_path: Path,
    config_path: Path,
    out_dir: Path,
    root_dir: Path,
    page: str | None = None,
) -> dict:
    """Strictly blind Gate (5) doc-review page build + private gold_plan.json & gold_key.json."""
    out = _check_private_path(Path(out_dir), 'OUT')
    root = _check_private_path(Path(root_dir), 'ROOT')

    scheme_p = Path(scheme_path).resolve()
    sections_p = Path(sections_path).resolve()
    config_p = Path(config_path).resolve()

    scheme = cl.check_scheme(_load_json(scheme_p, 'scheme.json'))
    cfg = check_config(_load_json(config_p, 'config.json'), scheme)
    page_id = _validate_page_id(page if page is not None else cfg['page_id'])
    cfg['page_id'] = page_id

    sections = _read_sections(sections_p, set(cfg['not_shown']), scheme=scheme)

    if not TEMPLATE.is_file():
        raise SystemExit(f'refused: doc-review template missing at {TEMPLATE}')
    template_bytes = TEMPLATE.read_bytes()
    template_sha = _sha256_bytes(template_bytes)
    if template_sha != TEMPLATE_SHA:
        raise SystemExit('refused: doc-review template sha256 does not match pinned TEMPLATE_SHA')

    with _dir_lock(out):
        if (out / 'gold_plan.json').exists():
            raise SystemExit('refused: gold_plan.json already exists in OUT')
        if (root / 'pages' / f'{page_id}.html').exists():
            raise SystemExit(f'refused: page {page_id} already exists in ROOT')
        answers_file = root / 'answers.json'
        if answers_file.exists():
            saved = _load_json(answers_file, 'answers.json')
            if isinstance(saved, dict) and page_id in saved:
                raise SystemExit(f'refused: saved answers already exist for page {page_id}')

        view, items_key, choices_map = _build_view(sections, scheme, cfg)
        try:
            html, page_sha, rendered_tpl_sha = rp.render_doc_review(page_id, view, template_bytes)
        except Refusal as exc:
            raise SystemExit(f'refused: {exc}') from None
        html_bytes = html.encode('utf-8')
        if len(html_bytes) > MAX_PAGE_BYTES:
            raise SystemExit(f'refused: rendered page exceeds {MAX_PAGE_BYTES} bytes')

        html_sha = _sha256_bytes(html_bytes)
        gold_key = {
            'page_id': page_id,
            'page_sha256': page_sha,
            'template_sha256': rendered_tpl_sha,
            'items': items_key,
            'choices': choices_map,
        }
        key_path = out / 'gold_key.json'
        _atomic_json(key_path, gold_key)
        key_sha = _sha256_file(key_path)

        counts = {
            'documents': len({s['doc'] for s in sections}),
            'sections': len(sections),
            'sentences': sum(len(s['asked_indices']) for s in sections),
            'annotations': len(view['annotations']),
            'blocks': len(view['blocks']),
            'page_bytes': len(html_bytes),
        }
        gold_plan = {
            'row': 'MV-59',
            'page_id': page_id,
            'files': {
                'scheme': str(scheme_p),
                'sections': str(sections_p),
                'config': str(config_p),
            },
            'scheme_sha256': _sha256_file(scheme_p),
            'sections_sha256': _sha256_file(sections_p),
            'config_sha256': _sha256_file(config_p),
            'code_sha256': _code_hashes(),
            'template_sha256': rendered_tpl_sha,
            'page_sha256': page_sha,
            'html_sha256': html_sha,
            'key_sha256': key_sha,
            'tasks': list(cfg['tasks']),
            'counts': counts,
            'config': cfg,
        }
        _atomic_json(out / 'gold_plan.json', gold_plan)

        try:
            _register(root, {page_id: (cfg['title'], html)})
        except ValueError as exc:
            raise SystemExit(f'refused: review root registration failed: {exc}') from None

        return {
            'page_id': page_id,
            'tasks': list(cfg['tasks']),
            'counts': counts,
            'page_sha256': page_sha,
            'html_sha256': html_sha,
            'template_sha256': rendered_tpl_sha,
            'plan_sha256': _sha256_file(out / 'gold_plan.json'),
            'key_sha256': key_sha,
        }


def summary(out_dir: Path, answers_path: Path, page: str | None = None) -> dict:
    """Counts-only progress report per task. Never prints free-text notes or corpus text."""
    plan, key, _, _ = _load_verified_plan(Path(out_dir), page, verify_inputs=False)
    entries, exported_at, answers_sha = _load_answers(Path(answers_path), plan, key)
    cfg = plan['config']
    min_ans = cfg['min_answered']

    tasks_out: dict[str, dict] = {}
    timestamps: list[str] = []
    notes_count = 0

    for ann_id, (canonical, note, at) in entries.items():
        if note is not None and note.strip():
            notes_count += 1
        if at is not None and at.strip():
            timestamps.append(at.strip())

    for task in plan['tasks']:
        task_ids = [aid for aid, info in key['items'].items() if info['task'] == task]
        choice_counts: Counter = Counter()
        answered = 0
        unsure = 0
        valid = 0
        for aid in task_ids:
            canonical = entries.get(aid, (None, None, None))[0]
            if canonical is not None:
                answered += 1
                choice_counts[canonical] += 1
                if task != 'role' and canonical == 'unsure':
                    unsure += 1
                else:
                    valid += 1
        tasks_out[task] = {
            'total': len(task_ids),
            'answered': answered,
            'valid_for_agreement': valid,
            'unsure': unsure,
            'min_answered': min_ans,
            'min_answered_reached': valid >= min_ans,
            'choices': dict(sorted(choice_counts.items())),
        }

    return {
        'page_id': plan['page_id'],
        'answers_sha256': answers_sha,
        'total_items': len(key['items']),
        'total_answered': sum(t['answered'] for t in tasks_out.values()),
        'notes_count': notes_count,
        'timestamps': {
            'earliest': min(timestamps) if timestamps else None,
            'latest': max(timestamps) if timestamps else None,
            'exported_at': exported_at,
        },
        'tasks': tasks_out,
    }


def read(
    out_dir: Path,
    table_path: Path,
    report_path: Path,
    answers_path: Path,
    page: str | None = None,
) -> dict:
    """D-100 Gate (5) touchpoint reading. Stops no labelling and drops nothing by itself."""
    out = _check_private_path(Path(out_dir), 'OUT')
    table_p = Path(table_path).resolve()
    report_p = Path(report_path).resolve()
    answers_p = Path(answers_path).resolve()

    with _dir_lock(out):
        plan, key, plan_sha, key_sha = _load_verified_plan(out, page, verify_inputs=True)
        scheme = cl.check_scheme(_load_json(Path(plan['files']['scheme']), 'scheme.json'))
        cfg = plan['config']
        report = _load_json(report_p, 'report.json')
        roles, marks = _check_report(report, scheme)
        role_set, mark_set = set(roles), set(marks)

        entries, _, answers_sha = _load_answers(answers_p, plan, key)
        if not table_p.is_file():
            raise SystemExit('refused: table.jsonl is missing')
        table_sha = _sha256_file(table_p)
        report_sha = _sha256_file(report_p)

        gold_sent_keys = {(info['doc'], info['section'], info['sentence']) for info in key['items'].values()}
        gold_rows: dict[tuple[str, str, int], dict] = {}
        seen_table_keys: set[tuple[str, str, int]] = set()
        total_table_rows = 0

        with table_p.open('r', encoding='utf-8') as fh:
            for line_no, raw in enumerate(fh, 1):
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw, object_pairs_hook=_once(f'table.jsonl line {line_no}'))
                except ValueError as exc:
                    raise SystemExit(f'refused: table.jsonl line {line_no} is not valid JSON: {exc}') from None
                row = _validate_table_row(obj, line_no, role_set, marks, mark_set)
                rkey = (row['doc'], row['section'], row['sentence'])
                if rkey in seen_table_keys:
                    raise SystemExit(f'refused: table.jsonl line {line_no} has duplicate sentence key')
                seen_table_keys.add(rkey)
                total_table_rows += 1
                if rkey in gold_sent_keys:
                    gold_rows[rkey] = row

        if total_table_rows == 0:
            raise SystemExit('refused: table.jsonl is empty')
        missing_gold = gold_sent_keys - set(gold_rows)
        if missing_gold:
            raise SystemExit(f'refused: table.jsonl is missing {len(missing_gold)} gold-slice sentences')

        min_ans = cfg['min_answered']
        cert = cfg['person_certainty']
        pub_range = cfg['published_kappa_range']
        draws = cfg['bootstrap_draws']
        seed = cfg['bootstrap_seed']

        tasks_public: dict[str, dict] = {}
        disagreements_private: dict[str, dict] = {}

        for task_idx, task in enumerate(plan['tasks']):
            task_items = [(aid, info) for aid, info in key['items'].items() if info['task'] == task]
            is_role = (task == 'role')

            answered = 0
            person_unsure = 0
            reader_unsure = {'A': 0, 'B': 0}
            reader_missing = {'A': 0, 'B': 0}

            # Collect paired records for valid person answers
            valid_records = []
            dis_ab_agree: list[dict] = []
            dis_ab_disagree: list[dict] = []

            for aid, info in task_items:
                rkey = (info['doc'], info['section'], info['sentence'])
                row = gold_rows[rkey]
                p_val = entries.get(aid, (None, None, None))[0]

                if is_role:
                    ra = row['role']['A']
                    rb = row['role']['B']
                    if ra is None:
                        reader_missing['A'] += 1
                    if rb is None:
                        reader_missing['B'] += 1
                    va, vb = ra, rb
                else:
                    ma = row['marks'][task]['A']
                    mb = row['marks'][task]['B']
                    if ma == 'unsure':
                        reader_unsure['A'] += 1
                    elif ma is None:
                        reader_missing['A'] += 1
                    if mb == 'unsure':
                        reader_unsure['B'] += 1
                    elif mb is None:
                        reader_missing['B'] += 1
                    va = ma if ma in ('yes', 'no') else None
                    vb = mb if mb in ('yes', 'no') else None

                if p_val is not None:
                    answered += 1
                    if not is_role and p_val == 'unsure':
                        person_unsure += 1
                        continue
                    vab = va if (va is not None and va == vb) else None
                    valid_records.append((info['doc'], info['section'], info['sentence'], p_val, va, vb, vab))

                    # Disagreement where person differs from BOTH A and B
                    if va is not None and vb is not None and p_val != va and p_val != vb:
                        rec = {
                            'doc': info['doc'],
                            'section': info['section'],
                            'sentence': info['sentence'],
                            'task': task,
                            'person': p_val,
                            'A': va,
                            'B': vb,
                            'ab_agreed': va == vb,
                        }
                        if va == vb:
                            dis_ab_agree.append(rec)
                        else:
                            dis_ab_disagree.append(rec)

            dis_by_cat_agree = Counter(r['person'] for r in dis_ab_agree)
            dis_by_cat_disagree = Counter(r['person'] for r in dis_ab_disagree)
            dis_by_ab_cat = Counter(r['A'] for r in dis_ab_agree)
            dis_counts = {
                'total': len(dis_ab_agree) + len(dis_ab_disagree),
                'ab_agree': len(dis_ab_agree),
                'ab_disagree': len(dis_ab_disagree),
                'by_person_category': {
                    'ab_agree': dict(sorted(dis_by_cat_agree.items())),
                    'ab_disagree': dict(sorted(dis_by_cat_disagree.items())),
                },
                'by_ab_category_when_agreed': dict(sorted(dis_by_ab_cat.items())),
            }
            disagreements_private[task] = {
                'ab_agree': dis_ab_agree,
                'ab_disagree': dis_ab_disagree,
            }

            n_valid = len(valid_records)
            base_task = {
                'total': len(task_items),
                'answered': answered,
                'person_unsure': person_unsure,
                'valid_answered': n_valid,
                'min_answered': min_ans,
                'person_certainty': cert,
                'published_kappa_range': pub_range,
                'reader_unsure': reader_unsure,
                'reader_missing': reader_missing,
                'disagreements': dis_counts,
            }

            if n_valid < min_ans:
                tasks_public[task] = {
                    **base_task,
                    'reading': 'not enough marks',
                    'readers': None,
                    'A_vs_B': None,
                    'per_category': None,
                    'flagged_categories': [],
                }
                continue

            # Compute reader comparisons on valid_records
            readers_out = {}
            for r_offset, (r_label, idx_in_rec) in enumerate((('A', 4), ('B', 5), ('A_and_B_agreed', 6))):
                p_list = [r[3] for r in valid_records if r[idx_in_rec] is not None]
                o_list = [r[idx_in_rec] for r in valid_records if r[idx_in_rec] is not None]
                d_list = [r[0] for r in valid_records if r[idx_in_rec] is not None]
                readers_out[r_label] = _paired_metrics(
                    p_list,
                    o_list,
                    d_list,
                    draws=draws,
                    seed=seed + task_idx * 100 + r_offset,
                    person_certainty=cert,
                )

            # A vs B on the same answered slice
            a_list = [r[4] for r in valid_records if r[4] is not None and r[5] is not None]
            b_list = [r[5] for r in valid_records if r[4] is not None and r[5] is not None]
            ab_docs = [r[0] for r in valid_records if r[4] is not None and r[5] is not None]
            a_vs_b = _paired_metrics(
                a_list,
                b_list,
                ab_docs,
                draws=draws,
                seed=seed + task_idx * 100 + 10,
                person_certainty=None,
            )

            # Per-category breakdown and flagging for Gate (3)'s one definition revision
            per_category: dict[str, dict] = {}
            flagged_categories: list[str] = []
            if is_role:
                cats = list(roles)
                ab_paired = [r for r in valid_records if r[6] is not None]
                ab_paired_docs = [r[0] for r in ab_paired]
                p_all = [r[3] for r in ab_paired]
                ab_all = [r[6] for r in ab_paired]
                for c_idx, cat in enumerate(cats):
                    sub_ab = [r for r in ab_paired if r[6] == cat]
                    m_ab = _paired_metrics(
                        [r[3] for r in sub_ab],
                        [r[6] for r in sub_ab],
                        [r[0] for r in sub_ab],
                        draws=draws,
                        seed=seed + task_idx * 100 + 20 + c_idx,
                        person_certainty=cert,
                        all_docs=ab_paired_docs,
                    )
                    sub_p = [r for r in ab_paired if r[3] == cat]
                    m_p = _paired_metrics(
                        [r[3] for r in sub_p],
                        [r[6] for r in sub_p],
                        [r[0] for r in sub_p],
                        draws=draws,
                        seed=seed + task_idx * 100 + 50 + c_idx,
                        person_certainty=cert,
                        all_docs=ab_paired_docs,
                    )
                    ovr_kap = mi.move_kappa(p_all, ab_all, cat) if ab_paired else float('nan')
                    ci_hi_ab = m_ab['raw_agreement_ci'][1]
                    ci_hi_p = m_p['raw_agreement_ci'][1]
                    flagged = bool(
                        (cat != 'other') and (
                            (m_ab['n'] > 0 and ci_hi_ab is not None and ci_hi_ab < cert)
                            or (m_ab['n'] == 0 and m_p['n'] > 0 and ci_hi_p is not None and ci_hi_p < cert)
                        )
                    )
                    per_category[cat] = {
                        'n_ab_agreed': m_ab['n'],
                        'n_person': m_p['n'],
                        'agreement_on_ab': m_ab['raw_agreement'],
                        'agreement_on_ab_ci': m_ab['raw_agreement_ci'],
                        'agreement_on_person': m_p['raw_agreement'],
                        'agreement_on_person_ci': m_p['raw_agreement_ci'],
                        'one_vs_rest_kappa': float(ovr_kap) if math.isfinite(ovr_kap) else None,
                        'flagged': flagged,
                    }
                    if flagged:
                        flagged_categories.append(cat)
            else:
                ab_paired = [r for r in valid_records if r[6] is not None]
                ab_paired_docs = [r[0] for r in ab_paired]
                for v_idx, val in enumerate(('yes', 'no')):
                    sub = [r for r in ab_paired if r[6] == val]
                    m_val = _paired_metrics(
                        [r[3] for r in sub],
                        [r[6] for r in sub],
                        [r[0] for r in sub],
                        draws=draws,
                        seed=seed + task_idx * 100 + 20 + v_idx,
                        person_certainty=cert,
                        all_docs=ab_paired_docs,
                    )
                    per_category[val] = {
                        'n_ab_agreed': m_val['n'],
                        'agreement_on_ab': m_val['raw_agreement'],
                        'agreement_on_ab_ci': m_val['raw_agreement_ci'],
                    }
                ab_ci_hi = readers_out['A_and_B_agreed']['raw_agreement_ci'][1]
                if ab_ci_hi is not None and ab_ci_hi < cert:
                    flagged_categories.append(task)

            tasks_public[task] = {
                **base_task,
                'reading': readers_out['A_and_B_agreed']['reading'],
                'readers': readers_out,
                'A_vs_B': a_vs_b,
                'per_category': per_category,
                'flagged_categories': flagged_categories,
            }

        results = {
            'row': 'MV-59',
            'decision': 'D-100',
            'note': 'Touchpoint reading only; stops no labelling and drops nothing by itself.',
            'page_id': plan['page_id'],
            'plan_sha256': plan_sha,
            'key_sha256': key_sha,
            'table_sha256': table_sha,
            'report_sha256': report_sha,
            'answers_sha256': answers_sha,
            'tasks': tasks_public,
        }
        disagreements_doc = {
            'row': 'MV-59',
            'page_id': plan['page_id'],
            'plan_sha256': plan_sha,
            'table_sha256': table_sha,
            'answers_sha256': answers_sha,
            'tasks': disagreements_private,
        }
        _atomic_json(out / 'gold_results.json', results)
        _atomic_json(out / 'disagreements.json', disagreements_doc)
        return results


def _blend_role_soft(role_cell: dict, person_role: str, w_p: float) -> dict[str, float]:
    valid_readers = [v for v in (role_cell['A'], role_cell['B']) if v is not None]
    w_r = float(len(valid_readers))
    old_soft = role_cell['soft']
    if w_r > 0.0:
        if old_soft is not None:
            weights = {k: w_r * float(v) for k, v in old_soft.items()}
        else:
            weights = {}
            for v in valid_readers:
                weights[v] = weights.get(v, 0.0) + 1.0
        weights[person_role] = weights.get(person_role, 0.0) + w_p
        denom = sum(weights.values())
        return {k: v / denom for k, v in weights.items() if v > 0.0}
    return {person_role: 1.0}


def _blend_mark_soft(mark_cell: dict, person_mark: str, w_p: float) -> float:
    p_val = 1.0 if person_mark == 'yes' else 0.0
    valid_readers = [v for v in (mark_cell['A'], mark_cell['B']) if v in ('yes', 'no')]
    w_r = float(len(valid_readers))
    old_soft = mark_cell['soft']
    if w_r > 0.0:
        base = float(old_soft) if old_soft is not None else sum(v == 'yes' for v in valid_readers) / w_r
        blended = (w_r * base + w_p * p_val) / (w_r + w_p)
        return min(1.0, max(0.0, float(blended)))
    return p_val


def blend(
    out_dir: Path,
    table_path: Path,
    report_path: Path,
    answers_path: Path,
    out_table_path: Path,
    page: str | None = None,
) -> dict:
    """D-100 optional soft-vote blend: forces counts=false on gold rows and tags blended heads in top_up."""
    out = _check_private_path(Path(out_dir), 'OUT')
    out_table = _check_private_path(Path(out_table_path), '--out-table')
    table_p = Path(table_path).resolve()
    report_p = Path(report_path).resolve()
    answers_p = Path(answers_path).resolve()

    with _dir_lock(out):
        plan, key, plan_sha, key_sha = _load_verified_plan(out, page, verify_inputs=True)
        scheme = cl.check_scheme(_load_json(Path(plan['files']['scheme']), 'scheme.json'))
        cfg = plan['config']
        w_p = float(cfg['soft_vote_weight'])
        report = _load_json(report_p, 'report.json')
        roles, marks = _check_report(report, scheme)
        role_set, mark_set = set(roles), set(marks)

        entries, _, answers_sha = _load_answers(answers_p, plan, key)
        if not table_p.is_file():
            raise SystemExit('refused: table.jsonl is missing')
        table_sha = _sha256_file(table_p)
        report_sha = _sha256_file(report_p)

        # Map (doc, section, sentence) -> {task: canonical_choice_or_None}
        gold_votes: dict[tuple[str, str, int], dict[str, str | None]] = {}
        for ann_id, info in key['items'].items():
            rkey = (info['doc'], info['section'], info['sentence'])
            canonical = entries.get(ann_id, (None, None, None))[0]
            gold_votes.setdefault(rkey, {})[info['task']] = canonical

        out_table.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        part = out_table.with_name(out_table.name + '.part')

        seen_keys: set[tuple[str, str, int]] = set()
        total_rows = 0
        gold_rows_count = 0
        forced_counts_false = 0
        blended_by_task = {t: 0 for t in plan['tasks']}
        skipped_unsure_by_task = {t: 0 for t in plan['tasks']}
        skipped_unanswered_by_task = {t: 0 for t in plan['tasks']}

        try:
            with table_p.open('r', encoding='utf-8') as src, part.open('w', encoding='utf-8') as dst:
                for line_no, raw in enumerate(src, 1):
                    if not raw.strip():
                        continue
                    try:
                        obj = json.loads(raw, object_pairs_hook=_once(f'table.jsonl line {line_no}'))
                    except ValueError as exc:
                        raise SystemExit(f'refused: table.jsonl line {line_no} is not valid JSON: {exc}') from None
                    row = _validate_table_row(obj, line_no, role_set, marks, mark_set)
                    rkey = (row['doc'], row['section'], row['sentence'])
                    if rkey in seen_keys:
                        raise SystemExit(f'refused: table.jsonl line {line_no} has duplicate sentence key')
                    seen_keys.add(rkey)
                    total_rows += 1

                    if rkey in gold_votes:
                        gold_rows_count += 1
                        if row['counts']:
                            forced_counts_false += 1
                        row['counts'] = False
                        top_up = list(row['top_up'])
                        votes = gold_votes[rkey]
                        for task in plan['tasks']:
                            p_val = votes.get(task)
                            if p_val is None:
                                skipped_unanswered_by_task[task] += 1
                                continue
                            if task == 'role':
                                row['role']['soft'] = _blend_role_soft(row['role'], p_val, w_p)
                                if 'role' not in top_up:
                                    top_up.append('role')
                                blended_by_task['role'] += 1
                            else:
                                if p_val == 'unsure':
                                    skipped_unsure_by_task[task] += 1
                                    continue
                                row['marks'][task]['soft'] = _blend_mark_soft(row['marks'][task], p_val, w_p)
                                if task not in top_up:
                                    top_up.append(task)
                                blended_by_task[task] += 1
                        row['top_up'] = top_up

                    dst.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                dst.flush()
                os.fsync(dst.fileno())
        except BaseException:
            if part.exists():
                part.unlink()
            raise

        missing_gold = set(gold_votes) - seen_keys
        if missing_gold:
            part.unlink(missing_ok=True)
            raise SystemExit(f'refused: table.jsonl is missing {len(missing_gold)} gold-slice sentences')

        os.replace(part, out_table)
        out_table_sha = _sha256_file(out_table)

        manifest = {
            'row': 'MV-59',
            'page_id': plan['page_id'],
            'plan_sha256': plan_sha,
            'key_sha256': key_sha,
            'table_sha256': table_sha,
            'report_sha256': report_sha,
            'answers_sha256': answers_sha,
            'out_table': str(out_table),
            'out_table_sha256': out_table_sha,
            'soft_vote_weight': w_p,
            'counts': {
                'total_rows': total_rows,
                'gold_rows': gold_rows_count,
                'gold_rows_forced_counts_false': forced_counts_false,
                'blended_by_task': blended_by_task,
                'skipped_unsure_by_task': skipped_unsure_by_task,
                'skipped_unanswered_by_task': skipped_unanswered_by_task,
            },
        }
        _atomic_json(out / 'blend_manifest.json', manifest)
        return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python -m experiments.closed_labelling_gold',
        description='MV-59: Gate (5) gold-slice doc-review page builder and D-100 touchpoint reader.',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_build = sub.add_parser('build', help='Build blind Gate (5) doc-review page and gold_plan/gold_key.')
    p_build.add_argument('--scheme', type=Path, required=True)
    p_build.add_argument('--sections', type=Path, required=True)
    p_build.add_argument('--config', type=Path, required=True)
    p_build.add_argument('--out', type=Path, required=True)
    p_build.add_argument('--root', type=Path, required=True)
    p_build.add_argument('--page', default=None)

    p_summary = sub.add_parser('summary', help='Print counts-only progress per task.')
    p_summary.add_argument('--out', type=Path, required=True)
    p_summary.add_argument('--answers', type=Path, required=True)
    p_summary.add_argument('--page', default=None)

    p_read = sub.add_parser('read', help='Compute D-100 Gate (5) touchpoint reading.')
    p_read.add_argument('--out', type=Path, required=True)
    p_read.add_argument('--table', type=Path, required=True)
    p_read.add_argument('--report', type=Path, required=True)
    p_read.add_argument('--answers', type=Path, required=True)
    p_read.add_argument('--page', default=None)

    p_blend = sub.add_parser('blend', help='Blend person soft votes into table.jsonl for MV-58 top_up_in_train.')
    p_blend.add_argument('--out', type=Path, required=True)
    p_blend.add_argument('--table', type=Path, required=True)
    p_blend.add_argument('--report', type=Path, required=True)
    p_blend.add_argument('--answers', type=Path, required=True)
    p_blend.add_argument('--out-table', type=Path, required=True)
    p_blend.add_argument('--page', default=None)

    args = parser.parse_args(argv)
    if args.cmd == 'build':
        got = build(args.scheme, args.sections, args.config, args.out, args.root, args.page)
    elif args.cmd == 'summary':
        got = summary(args.out, args.answers, args.page)
    elif args.cmd == 'read':
        got = read(args.out, args.table, args.report, args.answers, args.page)
    else:
        got = blend(args.out, args.table, args.report, args.answers, args.out_table, args.page)
    print(json.dumps(got, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
