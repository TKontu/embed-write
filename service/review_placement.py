"""OP-01 zones and placement page (D-043 item 5, D-046 item 3): one report, its zones and 20 placement suggestions.

Machine-built page; LLM-built zone labels (MV-16's two readers); placement machine-computed from the version-3
sentence vectors (PL-01 reading (b), centred arm). No sentence moves, no provider call, no network. The operator's
marks are the result; this module never marks or judges an item. Commands, in order::

    python -m service.review_placement freeze  --out OUT
    python -m service.review_placement build   --out OUT --root ROOT [--page ID]
    python -m service.review_placement summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line (the planner runs ``build`` into the served root after the D-023 audit and the loop
manager's check). OUT and ROOT must be private (outside git or gitignored). The key (which placement item is a
suggestion, which a blind control, and its strength) stays in OUT and is never in the page.

The report is chosen by rule before any text is read (``choose_report``): among the documents with two sections in
MV-16's ``sequences.jsonl``, the most zoned paragraphs; ties to the smallest ``doc_key``. Its document id comes from
``sequences-keys.private.json``. A candidate whose zoned paragraphs cannot be recovered is passed over (recorded).

Memory: the frame is streamed; only the one report's sentences, vectors (memory-mapped) and paragraphs are held.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_corpus as ec
from experiments.annotation_sample import _sections
from experiments.membership import norm, read_membership
from service.review_calibration import Refusal, _page_name, _root
from service.review_flags import _MATH, _plain_math
from service.review_pages import ASSETS, _register

PAGE = 'placement-r313'
SEED = 20261207
SUGGESTIONS, CONTROLS = 20, 5
MIN_SIZE = 3  # PL-01 population: source paragraphs of 3 or more frame sentences
REPO = Path(__file__).resolve().parents[1]
DATA = Path('/work/embed-write/output')
INPUTS = {
    'sequences': (DATA / 'moves/zones2-r313/sequences.jsonl',
                  '989ec77b20b49d2b287faaa111001108acb48697ee36281abca0b756436b4834'),
    'keys': (DATA / 'moves/zones2-r313/sequences-keys.private.json', None),
    'membership': (DATA / 'moves/paragraphs-r313/membership.jsonl',
                   'fdcb9589d866f8999c18833d92870105edd3bb43e4a2e942cd04651720990702'),
    # MV-16's own membership (MV-12 section keys): maps a drawn section to its paragraphs, as the harness did.
    'membership_zones': (DATA / 'moves/paragraphs-r313-v2/membership.jsonl',
                         'defcdbd94530f4bf121ae66277e4d2784cab92701143e16f51260c9de13b4b01'),
    'frame': (DATA / 'epistemic-corpus-v3/frame.jsonl',
              'cf6037973a91f4adf1f5ab1fbc6da49c93dc721cd9971fa1d5c9a60a84c9a9ab'),
    'vectors': (DATA / 'epistemic-dims/v3-vectors/vectors-sentence.npy',
                '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d'),
    'zone_file': (REPO / 'docs/discovery/moves-zones-zone-file-r313.json',
                  'f708df21d87621d6a170e7b16d2568a5474a491b4c525fe62b7f3141e7e565cf'),
}
CONVERTED = Path('/work/embed-write-worktrees/r261-a1-out/converted')  # MV-16 record: converted_sources
READERS = {'A': 'minimax', 'B': 'deepseek'}
READER_NOTE = ('Reader A is MiniMax and reader B is DeepSeek: the two LLM readers of the MV-16 run, each reading the '
               'whole section once with the frozen zone list. Neither is an expert.')

ZONE_QUESTION = 'What is this paragraph for?'
PLACE_QUESTION = 'Would this sentence fit better in the other paragraph?'
PLACE_CHOICES = [{'value': 'yes', 'label': 'yes'}, {'value': 'no', 'label': 'no, it is fine where it is'},
                 {'value': 'unsure', 'label': 'unsure'}]
FREE_QUESTION = 'What would make this useful to you?'
INTRO = [
    'This page shows one real report from the corpus in two parts. Mark each item; it takes about 10 minutes. '
    'Answers save as you go, and you can stop and come back.',
    'Part 1, zones: the paragraphs of two sections of the report, each with the zone (the role of the paragraph) '
    'that two LLM readers gave it. Say what you think each paragraph is for.',
    'The zone labels are LLM-built and no expert has judged them. The two readers agree only moderately: zone '
    'agreement Kz 0.515 [0.403, 0.621] over 267 paragraphs (MV-16 run, LLM-built, verdict WEAK).',
    'No regular order of zones was shown: "no zone order shown", on WEAK LLM-built zones (Kz 0.515), 40 sections, '
    'one draw (SQ-01, machine-computed). This page claims nothing about the order of zones.',
    'Part 2, placement: each item shows a sentence highlighted in its own paragraph, and another paragraph X from '
    'the same section. Say whether the sentence would fit better in X.',
    'These items are machine-computed from sentence embeddings, not by an LLM or an expert. How good that measure '
    'is: within a section it puts a sentence back in its own paragraph 55.9 % of the time [52.8, 58.2], against a '
    'mean chance of 0.213 (PL-01, reading (b), centred arm, 25,050 sentences, machine-computed). So many items '
    'will be wrong, and some items are checks the machine did not pick out; nothing marks which.',
]


# --- choice of the report -----------------------------------------------------------------------------------------

def choose_report(lines) -> list[dict]:
    """Documents with exactly two sections, by zoned paragraphs descending, then ``doc_key`` ascending."""
    by = defaultdict(list)
    for r in lines:
        if 'doc_key' in r:
            by[r['doc_key']].append(len(r['paragraph_sizes']))
    got = [{'doc_key': d, 'sections': len(v), 'zoned': sum(v)} for d, v in by.items() if len(v) == 2]
    return sorted(got, key=lambda g: (-g['zoned'], g['doc_key']))


# --- placement scoring (PL-01 reading (b), centred arm) -----------------------------------------------------------

def _cos(v, C):
    n = np.linalg.norm(C, axis=-1)
    nv = np.linalg.norm(v)
    return (C @ v) / np.where(n * nv == 0, 1, n * nv)


def score_report(paras, sections) -> list[dict]:
    """Per sentence: home score (leave-one-out centroid) and the score of every other paragraph of its section."""
    means = [np.asarray(p, dtype=np.float64).mean(axis=0) for p in paras]
    out = []
    for h, P in enumerate(paras):
        P = np.asarray(P, dtype=np.float64)
        cands = [j for j, s in enumerate(sections) if s == sections[h] and j != h]
        loo = (P.sum(axis=0, keepdims=True) - P) / (len(P) - 1)
        rivals = np.stack([means[j] for j in cands]) if cands else None
        for i, v in enumerate(P):
            home = float(_cos(v, loo[i][None, :])[0])
            others = dict(zip(cands, map(float, _cos(v, rivals)))) if cands else {}
            out.append({'h': h, 'i': i, 'home': home, 'others': others})
    return out


def _best(s):
    return max(s['others'], key=lambda j: (s['others'][j], -j))


def find_suggestions(scored) -> list[dict]:
    """Sentences whose best-scoring paragraph is not home; strength = best other minus home, strongest first."""
    out = []
    for s in scored:
        if s['others'] and max(s['others'].values()) > s['home']:
            x = _best(s)
            out.append({**s, 'x': x, 'strength': s['others'][x] - s['home']})
    return sorted(out, key=lambda s: (-s['strength'], s['h'], s['i']))


def pick_controls(scored, n, seed) -> list[dict]:
    """Seeded sentences whose home scores strictly best; X is the best other paragraph (second best overall)."""
    pool = [s for s in scored if s['others'] and s['home'] > max(s['others'].values())]
    take = sorted(np.random.default_rng([seed, 1]).permutation(len(pool))[:n])
    return [{**pool[k], 'x': _best(pool[k]), 'strength': pool[k]['others'][_best(pool[k])] - pool[k]['home']}
            for k in take]


def choose_items(report, n_sug=SUGGESTIONS, n_ctrl=CONTROLS, seed=SEED):
    scored = score_report(report['vectors'], report['sections'])
    return find_suggestions(scored)[:n_sug], pick_controls(scored, n_ctrl, seed), seed


def arrange(sugg, ctrl, seed=SEED) -> list:
    both = [('suggestion', s) for s in sugg] + [('control', c) for c in ctrl]
    return [both[k] for k in np.random.default_rng([seed, 2]).permutation(len(both))]


# --- page ---------------------------------------------------------------------------------------------------------

def zone_choices(a, b) -> list[dict]:
    first = [{'value': 'AB', 'label': a}] if a == b else [{'value': 'A', 'label': a}, {'value': 'B', 'label': b}]
    return first + [{'value': 'neither', 'label': 'neither'}, {'value': 'unsure', 'label': 'unsure'}]


def zone_definitions() -> list[dict]:
    z = json.loads(INPUTS['zone_file'][0].read_text(encoding='utf-8'))
    return [{'name': x['name'], 'definition': x['definition']} for x in z['zones']] + [
        {'name': 'other', 'definition': z['other']}]


def page_data(page, report, arranged) -> dict:
    sections, zkey, k = [], {}, 0
    for sec in report['zones']:
        blocks = []
        for b in sec['blocks']:
            if b['kind'] == 'gap':
                blocks.append({'id': None, 'text': b['text']})
                continue
            k += 1
            zid = f'z{k:02d}'
            agreed = b['a'] == b['b']
            zkey[zid] = {'agreed': agreed}
            blocks.append({'id': zid, 'text': b['text'], 'a': b['a'], 'b': b['b'], 'agreed': agreed,
                           'choices': zone_choices(b['a'], b['b'])})
        sections.append({'heading': sec.get('heading') or '', 'blocks': blocks})
    items = []
    for n, (_kind, e) in enumerate(arranged):
        home, other = report['paragraphs'][e['h']], report['paragraphs'][e['x']]
        items.append({'id': f'p{n + 1:02d}', 'sentence': home['sentences'][e['i']],
                      'home': {'text': home['text'], 'span': home['spans'][e['i']]}, 'other': {'text': other['text']}})
    shown = {'intro': INTRO, 'sections': sections, 'placement': items}
    return {'page': page, 'page_sha256': hashlib.sha256(json.dumps(shown, sort_keys=True, ensure_ascii=False)
                                                        .encode()).hexdigest(),
            'intro': INTRO, 'reader_note': READER_NOTE, 'definitions': zone_definitions(),
            'zone_question': ZONE_QUESTION, 'place_question': PLACE_QUESTION, 'place_choices': PLACE_CHOICES,
            'free_question': FREE_QUESTION, 'sections': sections, 'placement': items, '_zkey': zkey}


def render_page(data) -> str:
    data = {k: v for k, v in data.items() if k != '_zkey'}
    blob = json.dumps(data, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    shell = (ASSETS / 'placement.html').read_text(encoding='utf-8')
    script = (ASSETS / 'placement.js').read_text(encoding='utf-8')
    return shell.replace('/*SCRIPT*/', script, 1).replace('/*DATA*/', 'const initial=' + blob + ';', 1)


# --- inputs (real data) -------------------------------------------------------------------------------------------

def _check_inputs() -> dict:
    got = {}
    for name, (path, want) in INPUTS.items():
        if not path.exists():
            raise Refusal(f'input {name} missing: {path}')
        sha = ec.sha256(path)
        if want and sha != want:
            raise Refusal(f'input {name} differs from its pinned sha256')
        got[name] = sha
    return got


def _doc_rows(frame, doc_id):
    """(first frame row index, rows of the document) streamed; the frame is grouped by document."""
    rows, first = [], None
    for i, r in enumerate(ec.read_jsonl(frame)):
        if r['doc_id'] == doc_id:
            first = i if first is None else first
            rows.append(r)
        elif rows:
            break
    return first, rows


def _source_paragraphs(doc_id):
    return list(_sections((CONVERTED / doc_id).read_text(encoding='utf-8'), {}))


def show(text) -> str:
    """Display text: whitespace collapsed; a $...$ span holding TeX (backslash, brace, ^ or _) as plain text, as
    review_flags does; a $ without TeX (a dollar amount) is left as written."""
    tex = lambda m: _plain_math(m) if any(c in m.group(1) for c in '\\{}^_') else m.group(0)
    return ' '.join(_MATH.sub(tex, norm(text)).split())


def _span(text, sentence):
    k = text.find(show(sentence))
    return [k, k + len(show(sentence))] if k >= 0 else None


def zones_part(doc_id, section_keys, lines, paras) -> list[dict]:
    """Zoned paragraphs of the report's sections in reading order with greyed non-frame paragraphs between them.
    Refuses when a section's paragraphs cannot be recovered (sizes or counts differ from the hand-off)."""
    member = defaultdict(lambda: {'paragraphs': [], 'size': {}, 'index': None})
    for r in read_membership(INPUTS['membership_zones'][0]):
        if r['doc_id'] == doc_id and r['section_key'] in section_keys.values():
            m = member[r['section_key']]
            m['index'] = r.get('source_section_index')
            if r['paragraph'] not in m['size']:
                m['paragraphs'].append(r['paragraph'])
                m['size'][r['paragraph']] = int(r['paragraph_size_frame'])
    out = []
    for hashed, line in sorted(lines.items(), key=lambda kv: member[section_keys[kv[0]]]['index'] or 0):
        m = member[section_keys[hashed]]
        if [m['size'][p] for p in m['paragraphs']] != line['paragraph_sizes'] or m['paragraphs'] != sorted(m['paragraphs']):
            raise Refusal('a section\'s paragraphs differ from the hand-off')
        za, zb = line[READERS['A']]['zones'], line[READERS['B']]['zones']
        if len(za) != len(m['paragraphs']) or len(zb) != len(m['paragraphs']):
            raise Refusal('zones and paragraphs differ in number')
        lo, hi = m['paragraphs'][0], m['paragraphs'][-1]
        heading, blocks, zi = None, [], {p: k for k, p in enumerate(m['paragraphs'])}
        for pi, (_, head, index, text) in enumerate(paras):
            if index != m['index']:
                continue
            heading = head if heading is None else heading
            if pi in zi:
                k = zi[pi]
                blocks.append({'kind': 'zoned', 'text': show(text), 'a': za[k], 'b': zb[k]})
            elif lo < pi < hi:
                blocks.append({'kind': 'gap', 'text': show(text)})
        if sum(b['kind'] == 'zoned' for b in blocks) != len(m['paragraphs']):
            raise Refusal('zoned paragraphs not found in the source')
        out.append({'heading': show(heading or ''), 'blocks': blocks})
    return out


def load_report(frozen) -> dict:
    """The one report: zones part, population paragraphs with text, centred vectors and sections."""
    _check_inputs()
    doc_id = frozen['report']['doc_id']
    keys = json.loads(INPUTS['keys'][0].read_text(encoding='utf-8'))
    lines = {r['section_key']: r for r in ec.read_jsonl(INPUTS['sequences'][0])
             if r.get('doc_key') == frozen['report']['doc_key']}
    section_keys = {h: keys[h][1] for h in lines}
    paras = _source_paragraphs(doc_id)
    first, rows = _doc_rows(INPUTS['frame'][0], doc_id)
    zones = zones_part(doc_id, section_keys, lines, paras)
    pop = {}
    for r in read_membership(INPUTS['membership'][0]):
        if r['doc_id'] == doc_id and r['paragraph_size_frame'] >= MIN_SIZE:
            pop[r['sentence_id']] = (r['section_key'], r['paragraph'])
    X = np.load(INPUTS['vectors'][0], mmap_mode='r')
    dX = np.asarray(X[first:first + len(rows)], dtype=np.float64)
    mean = dX.mean(axis=0)
    groups = defaultdict(list)
    for k, r in enumerate(rows):
        if r['sentence_id'] in pop:
            groups[pop[r['sentence_id']]].append(k)
    gkeys = sorted(groups, key=lambda g: g[1])
    out_paras, vecs = [], []
    for g in gkeys:
        text = show(paras[g[1]][3])
        sents = [rows[k]['text'] for k in groups[g]]
        out_paras.append({'text': text, 'sentences': [show(s) for s in sents], 'spans': [_span(text, s) for s in sents]})
        vecs.append(dX[groups[g]] - mean)
    return {'zones': zones, 'paragraphs': out_paras, 'vectors': vecs, 'sections': [g[0] for g in gkeys]}


# --- commands -----------------------------------------------------------------------------------------------------

def write_freeze(out, record) -> Path:
    out = Path(out)
    _root(out, 'output directory')
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'freeze.json'
    if path.exists():
        raise Refusal('refused: freeze.json exists; the freeze is made once')
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    return path


def freeze(out) -> dict:
    """Choose the report by rule (counts only, before any text), check it can be shown, write freeze.json."""
    shas = _check_inputs()
    order = choose_report(ec.read_jsonl(INPUTS['sequences'][0]))
    keys = json.loads(INPUTS['keys'][0].read_text(encoding='utf-8'))
    by_doc = defaultdict(list)
    for h, (doc_id, _sk) in keys.items():
        by_doc[hashlib.sha256(doc_id.encode('utf-8')).hexdigest()].append(doc_id)
    passed, chosen = [], None
    for cand in order:
        ids = set(by_doc.get(cand['doc_key'], ()))
        if len(ids) != 1:
            passed.append({**cand, 'reason': 'no document id in the key map'})
            continue
        doc_id = ids.pop()
        try:
            frozen = {'report': {'doc_id': doc_id, 'doc_key': cand['doc_key']}}
            lines = {r['section_key']: r for r in ec.read_jsonl(INPUTS['sequences'][0])
                     if r.get('doc_key') == cand['doc_key']}
            zones_part(doc_id, {h: keys[h][1] for h in lines}, lines, _source_paragraphs(doc_id))
        except (Refusal, OSError, KeyError) as exc:
            passed.append({**cand, 'reason': type(exc).__name__ + ': ' + str(exc)})
            continue
        za = [z for r in lines.values() for z in r[READERS['A']]['zones']]
        zb = [z for r in lines.values() for z in r[READERS['B']]['zones']]
        chosen = {**frozen['report'], **cand, 'agreed': sum(a == b for a, b in zip(za, zb)),
                  'differing': sum(a != b for a, b in zip(za, zb)), 'rank': order.index(cand)}
        break
    if chosen is None:
        raise Refusal('no candidate report can be shown')
    record = {'row': 'OP-01', 'decision': 'D-046 item 3', 'page': PAGE,
              'rule': 'two-section documents of sequences.jsonl; most zoned paragraphs; ties to the smallest doc_key',
              'candidates': order, 'passed_over': passed, 'report': chosen, 'readers': READERS,
              'seed': SEED, 'suggestions': SUGGESTIONS, 'controls': CONTROLS, 'min_size': MIN_SIZE,
              'arm': 'centred (document mean of all frame sentences removed)',
              'reading': 'PL-01 (b): home leave-one-out centroid against every other population paragraph of the section',
              'wording': {'intro': INTRO, 'reader_note': READER_NOTE, 'zone_question': ZONE_QUESTION,
                          'zone_choices': "reader A's zone, reader B's zone (one when agreed), neither, unsure",
                          'place_question': PLACE_QUESTION, 'place_choices': PLACE_CHOICES,
                          'free_question': FREE_QUESTION},
              'inputs_sha256': shas, 'code_sha256': ec.sha256(Path(__file__)),
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    write_freeze(out, record)
    return record


def build(out, root, page=PAGE, report=None) -> dict:
    """Build and register one private page; the key goes to OUT/key-<page>.json."""
    out, root = Path(out), Path(root).resolve()
    _page_name(page)
    _root(root, 'review root')
    _root(out, 'output directory')
    path = out / 'freeze.json'
    if not path.exists():
        raise Refusal('refused: no freeze.json; freeze before the build')
    if (root / 'pages' / f'{page}.html').exists():
        raise Refusal(f'refused: page {page} exists; use a new page name or a fresh root')
    answers = root / 'answers.json'
    if answers.exists():
        saved = json.loads(answers.read_text(encoding='utf-8'))
        if isinstance(saved, dict) and page in saved:
            raise Refusal(f'saved answers already exist for page {page}')
    frozen = json.loads(path.read_text(encoding='utf-8'))
    report = load_report(frozen) if report is None else report
    sugg, ctrl, seed = choose_items(report, frozen.get('suggestions', SUGGESTIONS),
                                    frozen.get('controls', CONTROLS), frozen.get('seed', SEED))
    arranged = arrange(sugg, ctrl, seed)
    data = page_data(page, report, arranged)
    html = render_page(data)
    scored = score_report(report['vectors'], report['sections'])
    key = {'page': page, 'page_sha256': data['page_sha256'], 'freeze_sha256': ec.sha256(path),
           'items': {f'p{n + 1:02d}': {'kind': kind, 'strength': e['strength'], 'h': e['h'], 'i': e['i'], 'x': e['x']}
                     for n, (kind, e) in enumerate(arranged)},
           'zones': data['_zkey']}
    try:
        _register(root, {page: ('Zones and placement', html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    (out / f'key-{page}.json').write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding='utf-8')
    zoned = data['_zkey']
    return {'sections': len(report['zones']), 'zoned': len(zoned), 'agreed': sum(v['agreed'] for v in zoned.values()),
            'differing': sum(not v['agreed'] for v in zoned.values()),
            'gaps': sum(b['id'] is None for s in data['sections'] for b in s['blocks']),
            'population_paragraphs': len(report['paragraphs']), 'population_sentences': len(scored),
            'scored_with_rivals': sum(bool(s['others']) for s in scored),
            'suggestions_found': len(find_suggestions(scored)), 'suggestions_shown': len(sugg),
            'controls_shown': len(ctrl), 'items': len(arranged),
            'spans_missing': sum(i['home']['span'] is None for i in data['placement']),
            'page_bytes': len(html.encode()), 'page_sha256': data['page_sha256']}


def summary(out, answers, page=PAGE) -> dict:
    """Counts of marks by kind: zones by agreed/differing, placement by suggestion/control."""
    _page_name(page)
    key = json.loads((Path(out) / f'key-{page}.json').read_text(encoding='utf-8'))
    saved = json.loads(Path(answers).read_text(encoding='utf-8')) if Path(answers).exists() else {}
    answer = (saved.get(page) if isinstance(saved, dict) else None) or {}
    if answer and answer.get('page_sha256') != key['page_sha256']:
        raise Refusal('answers: saved for a different build of the page')
    marks, notes = answer.get('marks') or {}, answer.get('notes') or {}
    if not isinstance(marks, dict) or not isinstance(notes, dict):
        raise Refusal('answers: not in the expected shape')
    zc = ('AB', 'A', 'B', 'neither', 'unsure', 'unanswered')
    pc = ('yes', 'no', 'unsure', 'unanswered')
    zones = {k: dict.fromkeys(zc, 0) for k in ('agreed', 'differing')}
    place = {k: dict.fromkeys(pc, 0) for k in ('suggestion', 'control')}
    for i, v in key['zones'].items():
        m = marks.get(i, 'unanswered')
        if m not in zc or (m == 'AB') != v['agreed'] and m in ('AB', 'A', 'B'):
            raise Refusal('answers: unknown zone choice')
        zones['agreed' if v['agreed'] else 'differing'][m] += 1
    for i, v in key['items'].items():
        m = marks.get(i, 'unanswered')
        if m not in pc:
            raise Refusal('answers: unknown placement choice')
        place[v['kind']][m] += 1
    if any(i not in key['zones'] and i not in key['items'] for i in marks):
        raise Refusal('answers: unknown item')
    return {'zones': zones, 'placement': place,
            'free_text_written': bool(isinstance(notes.get('useful'), str) and notes['useful'].strip())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--out', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    b.add_argument('--root', required=True)
    b.add_argument('--page', default=PAGE)
    s = sub.add_parser('summary')
    s.add_argument('--out', required=True)
    s.add_argument('--answers', required=True)
    s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        if a.cmd == 'freeze':
            got = freeze(a.out)
            r = got['report']
            print(json.dumps({'frozen_at': got['frozen_at'], 'rank': r['rank'], 'sections': r['sections'],
                              'zoned': r['zoned'], 'agreed': r['agreed'], 'differing': r['differing'],
                              'candidates': len(got['candidates']), 'passed_over': len(got['passed_over'])}))
        elif a.cmd == 'build':
            print(json.dumps(build(a.out, a.root, a.page)))
        else:
            print(json.dumps(summary(a.out, a.answers, a.page)))
    except Refusal as exc:
        p.exit(2, f'placement refused: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
