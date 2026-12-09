"""ZP-14: does the out-of-order flag point at real paragraphs a reader would move (row ZP-14 of
docs/todo-09-corpus.md, frozen criteria; D-059, D-056, D-019, D-034, D-057).

The row is the specification; the binding contract is the confirmed record
``experiments/preregistration/zone_flag_real.json`` (promoted from ``zone_flag_real.draft.json`` under strong-model
review). ``count`` reads the inputs and writes nothing; ``freeze``, ``label``, ``judge`` and ``read`` refuse without a
confirmed record. Every label and every judgment is LLM-built; no expert judges anything.

Callers, its own command line (unwired by design otherwise)::

    python -m experiments.zone_flag_real count  --root ROOT      (part 1: counts only, nothing written)
    python -m experiments.zone_flag_real freeze --root ROOT      (part 2)
    python -m experiments.zone_flag_real label  --root ROOT
    python -m experiments.zone_flag_real judge  --root ROOT
    python -m experiments.zone_flag_real read   --root ROOT      (part 3, no call)

``ROOT`` is the private output folder; output goes to ``ROOT/moves/zp14-r313`` (private). ZP-01's paragraphs and
stored labels are rebuilt by ``zone_probe._setup`` and ``collect_labels`` behind ``zone_context.check_inputs``' hash
checks (as ``zone_reader_local.zp01_data``), its counts checked by ``zone_reader_local.check_counts``.

Reused unchanged (imported, never copied): ``zone_probe`` (population, windows, ``window_prompt``, ``jobs_of``,
``run_continued``, ``collect_labels``, ``section_views``, ``calls_so_far``, ``SETTINGS``, ``LIMITS``), ``moves_zones``
(``parse_labels``, ``CallCounter``, ``fresh_factory`` -> ``trial_provider``, logs), ``zone_role.build_sections``
(ZP-05's sequences), ``zone_flag`` (``text_positions``, ``move``), ``demo_order.build`` (the flag as the demo applies
it), ``moves_inventory.kappa``.

Each of ``label`` and ``judge`` refuses a second run (its ``label.json`` / ``judge.json`` exists) and continues an
interrupted run from its log by ``zone_probe.run_continued`` (a job with an outcome line is never sent again).
``label`` goes document by document (views built for one document's sections at a time); ``judge`` keeps the one
seeded shuffled job list and builds the views of the judged sections once (bounded by the row's maxima, at most 630
sections). Logs are written line by line.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from experiments import demo_order
from experiments import moves_inventory as mi
from experiments import moves_zones as mz
from experiments import zone_flag as zf
from experiments import zone_probe as zp
from experiments import zone_role as zr

GATE = 'zone_flag_real'
ROW = 'ZP-14'
HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = Path('moves') / 'zp14-r313'
MODELS = zp.MODELS
OTHER = zp.OTHER
KINDS = ('engineering', 'social-science', 'computing')  # k = 0, 1, 2
TARGETS_MAX, POSITIVE_MAX, MIN_AGREED, MIN_SHOWN, MIN_SHIFT = 150, 60, 3, 4, 2
SEEDS = {'targets': 20261217, 'positive_control': 20261218, 'bootstrap': 20261219, 'judge_shuffle': 20261220}
DRAWS = 2000
ANSWERS = ('stays', 'earlier', 'later', 'cannot tell')
PLACED, MOVE = ('stays', 'earlier', 'later'), ('earlier', 'later')
BLIND_DIFF, BLIND_BASE, MIN_PAIRS, PRECISION_BAR, NOISE_PRECISION = 0.20, 0.70, 60, 0.30, 0.10
READINGS = ('instrument blind', 'cannot tell at this size', 'points at paragraphs readers would move',
            'noise on real text', 'not shown')
ROLES = ('flagged', 'control', 'moved', 'unmoved')
RETRY_SHARE = 0.20  # ZP-01's cap arithmetic: 20 % of the jobs as retries
LIMITS_TEXT = [
    'the judges are the two models that read the zones, with another question and no zone in view, so a shared habit '
    'of the two models can raise the figure',
    'stand-in readers, LLM-built, no expert judgment',
    '"would move" is an editor\'s opinion of order, not a fault in the text',
    'only paragraphs of 3 or more sentences',
    'the sections are ZP-01\'s, not the demo\'s heading sections, so the precision is the rule\'s on those sections and '
    'not the demo page\'s own',
    'part L adds mostly engineering paragraphs (about 983 against about 13 social-science and 10 computing left '
    'undrawn), so the per-kind readings of the two smaller kinds rest on few pairs',
]
CODE = ('experiments/zone_probe.py', 'experiments/moves_zones.py', 'experiments/zone_flag.py',
        'experiments/demo_order.py', 'experiments/zone_role.py', 'experiments/trial_provider.py',
        'experiments/zone_context.py', 'experiments/zone_reader_local.py', 'experiments/moves_inventory.py')

JUDGE_PROMPT = '''Below is one section of a longer document. Its paragraphs are shown in the order they appear, \
numbered.

{section}

Look at paragraph {number}. Would a careful editor leave paragraph {number} where it is, or move it earlier or later \
within this section?

Reply with exactly one of these four answers and nothing else: stays, earlier, later, cannot tell'''


def _r(x):
    return None if x is None else round(float(x), 9)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- inputs (real data; tests pass ``data``) ------------------------------------------------------------------------

def load_inputs(root) -> dict:
    """ZP-01's freeze, population (recounted: it must equal ZP-01's), draw and agreed labels, hash-checked."""
    from experiments import zone_context as zc
    from experiments import zone_reader_local as zrl
    record, _ = zc.load_record()
    paths = zc.check_inputs(record, root)
    zout = paths['zp01 freeze.json'].parent
    f, _rec, zpaths, zsrc, secs, drawn, wins = zp._setup(root, zout)
    got = zp.collect_labels(zout, wins)
    both, agreed = zc.agreed_of(got, zp.draw_order(drawn))
    zrl.check_counts(got, both, agreed)
    _secs, _spent, area_of, pop, counts = zp.population_of(zpaths, zp._eligible)
    zp.check_population(counts, f['population'])

    def views(keys):
        keys = sorted(keys)
        return zp.section_views(zpaths['converted_sources'], zpaths['frame.jsonl'], secs,
                                [(k, pop.get(k, [])) for k in keys])
    return {'secs': secs, 'pop': pop, 'drawn': drawn, 'zp01_agreed': agreed, 'area_of': area_of,
            'zones': list(zsrc['zones']), 'rendered': zsrc['rendered'], 'views': views,
            'inputs_sha256': {k: v['sha256'] for k, v in record['inputs'].items() if isinstance(v, dict)}}


# --- part L ---------------------------------------------------------------------------------------------------------

def part_l(data) -> dict:
    """{section key: population paragraphs} of the three kinds' sections ZP-01 did not draw (it drew whole sections)."""
    drawn = {k for k, _ in data['drawn']}
    return {k: list(v) for k, v in sorted(data['pop'].items())
            if k not in drawn and data['area_of'][k[0]] in KINDS}


def part_l_windows(data) -> list:
    """[(section key, window index, window)] by ZP-01's window rule, sections in text order (document id as stored,
    the section's index in its document)."""
    pl = part_l(data)
    pos = zf.text_positions(data['secs'], list(pl))
    out = []
    for k in sorted(pl, key=lambda k: (k[0], pos[k], k[1])):
        out += [(k, wi, w) for wi, w in enumerate(zp.windows(data['secs'][k], pl[k])) if w['drawn']]
    return out


def planned_label(wins) -> dict:
    """First attempts per reader: ZP-01's chunks (6 MiniMax, 12 DeepSeek); no smoke step (the row's part 2)."""
    got = {p: sum(math.ceil(len(w['drawn']) / zp.LIMITS[p]) for _, _, w in wins) for p in MODELS}
    got['total'] = sum(got[p] for p in MODELS)
    return got


def label_jobs_of(frozen) -> list:
    return zp.jobs_of(_wins(frozen), 'zl')


def _wins(frozen):
    return [((d, s), wi, {'pars': p, 'drawn': q}) for d, s, wi, p, q in frozen['windows']]


# --- sequences, flag, targets ---------------------------------------------------------------------------------------

def sequences(data, agreed: dict, extra_drawn=()) -> list:
    """Per section of the three kinds, its agreed paragraphs in text order (``zone_role.build_sections``, as ZP-05:
    sections with fewer than 2 agreed paragraphs are no sequence), sections ordered by document id as stored and the
    section's index in its document (D-057, ``zone_flag.text_positions``)."""
    drawn = [(k, v) for k, v in list(data['drawn']) + list(extra_drawn) if data['area_of'][k[0]] in KINDS]
    secs, _ = zr.build_sections(drawn, data['secs'], list(agreed.items()), data['area_of'], {})
    keys = [(s['doc_key'], s['section']) for s in secs]
    pos = zf.text_positions(data['secs'], keys)
    out = [{'key': (s['doc_key'], s['section']), 'doc': s['doc_key'], 'kind': s['area'],
            'index': pos[(s['doc_key'], s['section'])], 'pars': list(s['pars']), 'zones': list(s['agreed']['zones'])}
           for s in secs]
    return sorted(out, key=lambda s: (s['doc'], s['index'], s['key'][1]))


def flags(seqs) -> list:
    """[[flagged per agreed paragraph]] by ``demo_order.build`` (the demo's rule, ``zone_flag.rank_backward``)."""
    sections, where = [], {}
    for si, s in enumerate(seqs):
        sec = []
        for i, z in enumerate(s['zones']):
            where[len(where)] = (si, i)
            sec.append({'paragraph': len(where) - 1, 'zone': z})
        sections.append(sec)
    got = demo_order.build({'kind': 'zp14', 'report_sha256': '0' * 64, 'sections': sections})
    out = [[False] * len(s['zones']) for s in seqs]
    for p in got['paragraphs']:
        si, i = where[p['paragraph']]
        out[si][i] = bool(p['flagged'])
    return out


def _take(rng, n, most) -> list:
    """Indices kept: all when ``n <= most`` (no draw), else ``most`` drawn without replacement, in sorted order."""
    return list(range(n)) if n <= most else sorted(int(i) for i in rng.choice(n, size=most, replace=False))


def targets(seqs, fl, k) -> tuple[list, int]:
    """(pairs, dropped) of one kind (``seqs`` its sequences in order, ``k`` its index): up to 150 flagged paragraphs of
    sections of 3 or more agreed paragraphs, then per target a control from its own section, unflagged, non-first,
    not yet a control; none left drops the pair. One ``default_rng(20261217 + k)`` started once."""
    rng = np.random.default_rng(SEEDS['targets'] + k)
    cands = [(si, i) for si, s in enumerate(seqs) if len(s['pars']) >= MIN_AGREED
             for i in range(len(s['pars'])) if fl[si][i]]
    cands = [cands[j] for j in _take(rng, len(cands), TARGETS_MAX)]
    used, pairs, dropped = set(), [], 0
    for si, i in cands:
        s = seqs[si]
        pool = [j for j in range(1, len(s['pars'])) if not fl[si][j] and (si, j) not in used]
        if not pool:
            dropped += 1
            continue
        j = pool[int(rng.integers(len(pool)))]
        used.add((si, j))
        pairs.append({'doc': s['doc'], 'kind': s['kind'], 'index': s['index'], 'position': i,
                      'target_section': list(s['key']), 'target': s['pars'][i],
                      'control_section': list(s['key']), 'control_position': j, 'control': s['pars'][j]})
    return pairs, dropped


def window_holding(sec, shown, at, also=None):
    """The paragraphs of ZP-01's window (``zone_probe.windows`` on the shown order) that holds position ``at``; None
    when ``also`` (another position) is given and that window does not hold it too."""
    start = 0
    for w in zp.windows({'paragraphs': list(shown), 'frame_size': sec['frame_size']}, []):
        end = start + len(w['pars'])
        if start <= at < end:
            return list(w['pars']) if also is None or start <= also < end else None
        start = end
    raise SystemExit('stopped: no window holds the position')


def positive_control(seqs, fl, secs, k) -> tuple[list, int]:
    """(items, skipped) of one kind: up to 60 sections with no flagged paragraph and at least 4 shown paragraphs drawn
    without replacement first (``default_rng(20261218 + k)``), then in each, in order, one agreed paragraph not first
    in the shown list and a new position uniform over the shown positions at least 2 from the old; moved by
    ``zone_flag.move``. A moved item whose window does not hold both positions is skipped with its unmoved item."""
    rng = np.random.default_rng(SEEDS['positive_control'] + k)
    pool = [si for si, s in enumerate(seqs) if not any(fl[si]) and len(secs[s['key']]['paragraphs']) >= MIN_SHOWN]
    pool = [pool[j] for j in _take(rng, len(pool), POSITIVE_MAX)]
    items, skipped = [], 0
    for si in pool:
        s = seqs[si]
        sec = secs[s['key']]
        shown = list(sec['paragraphs'])
        cand = [p for p in s['pars'] if shown.index(p) != 0]
        if not cand:
            skipped += 1
            continue
        p = cand[int(rng.integers(len(cand)))]
        i = shown.index(p)
        js = [j for j in range(len(shown)) if abs(j - i) >= MIN_SHIFT]
        j = js[int(rng.integers(len(js)))]
        moved = zf.move(shown, i, j)
        w = window_holding(sec, moved, j, i)
        if w is None:
            skipped += 1
            continue
        base = {'doc': s['doc'], 'kind': s['kind'], 'section': list(s['key']), 'target': p}
        items.append(dict(base, role='moved', shown=moved, window=w, old=i, new=j))
        items.append(dict(base, role='unmoved', shown=shown, window=window_holding(sec, shown, i)))
    return items, skipped


def kind_plan(data, agreed, extra_drawn=()) -> dict:
    """Per kind: sequences, flags, pairs and positive-control items (no call)."""
    seqs = sequences(data, agreed, extra_drawn)
    fl = flags(seqs)
    out = {}
    for k, kind in enumerate(KINDS):
        mine = [(s, f) for s, f in zip(seqs, fl) if s['kind'] == kind]
        ks, kf = [s for s, _ in mine], [f for _, f in mine]
        pairs, dropped = targets(ks, kf, k)
        pos, skipped = positive_control(ks, kf, data['secs'], k)
        flagged = sum(1 for s, f in mine if len(s['pars']) >= MIN_AGREED for x in f if x)
        controls = sum(1 for s, f in mine if len(s['pars']) >= MIN_AGREED and any(f)
                       for i, x in enumerate(f) if i > 0 and not x)
        pool = sum(1 for s, f in mine if not any(f) and len(data['secs'][s['key']]['paragraphs']) >= MIN_SHOWN)
        out[kind] = {'sequences': ks, 'pairs': pairs, 'pairs_dropped': dropped, 'positive': pos,
                     'positive_skipped': skipped, 'flagged_in_sections_of_3': flagged,
                     'controls_available': controls, 'positive_control_sections_available': pool}
    return out


def judge_items(data, agreed, extra_drawn=()) -> tuple[list, dict]:
    """The one job list: per kind its pairs (flagged, control) then its positive-control items (moved, unmoved),
    shuffled once by ``default_rng(20261220)``. Each item carries its shown order, window and target."""
    plan = kind_plan(data, agreed, extra_drawn)
    items = []
    for kind in KINDS:
        for pi, pr in enumerate(plan[kind]['pairs']):
            for role, sk, p in (('flagged', pr['target_section'], pr['target']),
                                ('control', pr['control_section'], pr['control'])):
                sec = data['secs'][tuple(sk)]
                shown = list(sec['paragraphs'])
                items.append({'doc': pr['doc'], 'kind': kind, 'role': role, 'pair': f'{kind}:f{pi}', 'section': sk,
                              'target': p, 'shown': shown, 'window': window_holding(sec, shown, shown.index(p))})
        for n, it in enumerate(plan[kind]['positive']):
            items.append(dict(it, pair=f'{kind}:m{n // 2}'))
    perm = np.random.default_rng(SEEDS['judge_shuffle']).permutation(len(items))
    items = [items[int(i)] for i in perm]
    info = {kind: {k: plan[kind][k] for k in ('pairs_dropped', 'positive_skipped', 'flagged_in_sections_of_3',
                                              'controls_available', 'positive_control_sections_available')}
            | {'pairs_kept': len(plan[kind]['pairs']), 'positive_kept': len(plan[kind]['positive']) // 2}
            for kind in KINDS}
    return items, info


# --- the judges' prompt and replies ---------------------------------------------------------------------------------

def item_prompt(view, item) -> str:
    """The fixed prompt on the item's window of its shown order; nothing of the item's role enters it."""
    text = {q['par']: q['text'] for q in view['paragraphs'] if q.get('par') is not None}
    missing = [p for p in item['window'] if p not in text]
    if missing:
        raise SystemExit(f'stopped: {len(missing)} shown paragraphs have no source text')
    lines = [f'Heading: {" ".join(str(view.get("heading") or "(none)").split())}', '']
    lines += [f'{n}. {" ".join(text[p].split())}\n' for n, p in enumerate(item['window'], 1)]
    number = item['window'].index(item['target']) + 1
    # {number} first: literal '{number}' or '{section}' in a heading or paragraph is left as it is
    return JUDGE_PROMPT.replace('{number}', str(number)).replace('{section}', '\n'.join(lines).rstrip())


def parse_answer(reply):
    """One of the four answers, or None (an unparsed reply)."""
    t = re.sub(r'[^a-z ]+', ' ', str(reply or '').lower())
    t = ' '.join(t.split())
    return t if t in ANSWERS else None


def judge_jobs(items) -> list:
    """(key, reader, 'judge', (item number,), (0, 1)) in the shuffled order; the key names only the number."""
    return [(f'zj:{p}:{n:05d}', p, 'judge', (n,), (0, 1)) for n in range(len(items)) for p in MODELS]


def would_move(a, b) -> bool:
    return a in MOVE and b in MOVE


# --- figures and the reading ----------------------------------------------------------------------------------------

def _diff(pairs, draws=DRAWS) -> dict:
    """pairs: [(doc, x, y)] would-move of the first and second member. Shares, difference, 95 % interval from
    resampling documents with their pairs (``default_rng(20261219)``, fresh for each figure)."""
    if not pairs:
        return {'pairs': 0, 'precision': None, 'base': None, 'diff': None, 'lo': None, 'hi': None}
    x = np.array([a for _, a, _ in pairs], float)
    y = np.array([b for _, _, b in pairs], float)
    docs = sorted({d for d, _, _ in pairs})
    of = np.array([docs.index(d) for d, _, _ in pairs])
    rng = np.random.default_rng(SEEDS['bootstrap'])
    idx = rng.integers(0, len(docs), size=(draws, len(docs)))
    vals = []
    for row in idx:
        w = np.bincount(row, minlength=len(docs)).astype(float)[of]
        if w.sum() > 0:
            vals.append(float((w * (x - y)).sum() / w.sum()))
    lo, hi = (float(v) for v in np.quantile(vals, [0.025, 0.975]))
    return {'pairs': len(pairs), 'documents': len(docs), 'precision': float(x.mean()), 'base': float(y.mean()),
            'diff': float((x - y).mean()), 'lo': lo, 'hi': hi}


def _kappa(rows) -> dict:
    """Kappa of stays against move over items where both judges gave a placed answer."""
    use = [(a, b) for a, b in rows if a in PLACED and b in PLACED]
    k = mi.kappa([a == 'stays' for a, _ in use], [b == 'stays' for _, b in use]) if use else float('nan')
    return {'kappa': None if math.isnan(k) else k, 'n': len(use)}


def figures(items, answers, kinds=KINDS) -> dict:
    """``answers``: {item number: (MiniMax answer, DeepSeek answer)}. Flag (flagged against control) and instrument
    (moved against unmoved) figures over kept pairs, judge agreement and non-answers."""
    by = defaultdict(dict)
    for n, it in enumerate(items):
        if it['kind'] in kinds:
            by[it['pair']][it['role']] = n
    flag, inst = [], []
    for pair, roles in sorted(by.items()):
        if 'flagged' in roles:
            a, b = roles['flagged'], roles['control']
            flag.append((items[a]['doc'], would_move(*answers.get(a, (None, None))),
                         would_move(*answers.get(b, (None, None))), a, b))
        else:
            a, b = roles['moved'], roles['unmoved']
            inst.append((items[a]['doc'], would_move(*answers.get(a, (None, None))),
                         would_move(*answers.get(b, (None, None))), a, b))
    out = {}
    for name, rows in (('flag', flag), ('instrument', inst)):
        out[name] = _diff([r[:3] for r in rows])
        out[name].update(_kappa([answers.get(n, (None, None)) for r in rows for n in r[3:]]))
    mine = [n for n, it in enumerate(items) if it['kind'] in kinds]
    out['non_answers'] = sum(1 for n in mine if any(x not in PLACED for x in answers.get(n, (None, None))))
    out['items'] = len(mine)
    return out


def reading_rule(inst, flag) -> str:
    """The row's readings, in order; the first that holds is the reading."""
    d, lo, base = _r(inst.get('diff')), _r(inst.get('lo')), _r(flag.get('base'))
    if d is None or d < BLIND_DIFF or lo <= 0 or (base is not None and base > BLIND_BASE):
        return READINGS[0]
    if (flag.get('pairs') or 0) < MIN_PAIRS:
        return READINGS[1]
    p, fd, flo, fhi = _r(flag['precision']), _r(flag['diff']), _r(flag['lo']), _r(flag['hi'])
    if flo > 0 and p >= PRECISION_BAR:
        return READINGS[2]
    if fd <= 0 or (p < NOISE_PRECISION and flo <= 0 <= fhi):
        return READINGS[3]
    return READINGS[4]


# --- count ----------------------------------------------------------------------------------------------------------

def count_of(data) -> dict:
    """Part 1's counts (no call): part L per kind, and with ZP-01's stored labels only the flag's targets, controls,
    positive-control sections and the planned judge calls."""
    wins = part_l_windows(data)
    pl = part_l(data)
    part = {}
    for kind in KINDS:
        kw = [w for w in wins if data['area_of'][w[0][0]] == kind]
        part[kind] = {'paragraphs': sum(len(v) for k, v in pl.items() if data['area_of'][k[0]] == kind),
                      'sections': sum(1 for k in pl if data['area_of'][k[0]] == kind),
                      'documents': len({k[0] for k in pl if data['area_of'][k[0]] == kind}),
                      'windows': len(kw), 'planned_calls': planned_label(kw)}
    part['total'] = {'paragraphs': sum(part[k]['paragraphs'] for k in KINDS),
                     'sections': sum(part[k]['sections'] for k in KINDS), 'windows': len(wins),
                     'planned_calls': planned_label(wins)}
    items, info = judge_items(data, dict(data['zp01_agreed']))
    judge = {'items': len(items), 'planned_calls': len(items) * len(MODELS), 'per_kind': info}
    most = len(MODELS) * len(KINDS) * 2 * (TARGETS_MAX + POSITIVE_MAX)
    caps = {'label_max': part['total']['planned_calls']['total'] +
            math.ceil(RETRY_SHARE * part['total']['planned_calls']['total']),
            'judge_max': most + math.ceil(RETRY_SHARE * most)}
    return {'part_l': part, 'zp01_labels_only': judge, 'judge_calls_most': most, 'proposed_caps': caps,
            'estimate_calls': {'label_first_attempts': part['total']['planned_calls']['total'],
                               'judge_first_attempts_zp01_only': judge['planned_calls'],
                               'with_20_percent_retries': math.ceil((1 + RETRY_SHARE) * (
                                   part['total']['planned_calls']['total'] + judge['planned_calls']))}}


def count(root) -> dict:
    return count_of(load_inputs(root))


# --- record, freeze, stages -----------------------------------------------------------------------------------------

def load_record(record_root=None) -> tuple[dict, Path]:
    from experiments import preregistration
    root = Path(record_root or HERE / 'preregistration')
    try:
        rec = preregistration.require_confirmed(GATE, root=root)
    except preregistration.PreregistrationError as exc:
        raise SystemExit(f'refused: {exc}') from exc
    return rec, root / f'{GATE}.json'


def _rule(record, *path):
    o = record.get('rules') or {}
    for p in path:
        o = o.get(p) if isinstance(o, dict) else None
    return o


def code_hashes() -> dict:
    return {rel: sha256(REPO / rel) for rel in CODE}


def freeze(root, out, record_root=None, data=None) -> dict:
    """Once, with the confirmed record: recount part L (stop when it differs from the record), plan the label calls
    (stop over the cap), write ``freeze.json``."""
    out = Path(out)
    record, rpath = load_record(record_root)
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: a freeze exists; one freeze only')
    caps = [_rule(record, 'calls', n) for n in ('label_max', 'judge_max')]
    if not all(isinstance(c, int) for c in caps):
        raise SystemExit('refused: the record lacks rules.calls.label_max or judge_max')
    data = data if data is not None else load_inputs(root)
    have = json.loads(json.dumps(count_of(data)['part_l']))
    if have != _rule(record, 'count', 'part_l'):
        raise SystemExit('stopped: the freeze counts another part L population than the record; no call')
    wins = part_l_windows(data)
    plan = planned_label(wins)
    if plan['total'] > caps[0]:
        raise SystemExit(f'stopped: {plan["total"]} planned label calls exceed the cap {caps[0]}; no call')
    rec = {'row': ROW, 'gate': GATE, 'record_sha256': sha256(rpath), 'harness_sha256': sha256(Path(__file__).resolve()),
           'code_sha256': code_hashes(), 'part_l': have, 'planned_label_calls': plan,
           'windows': [[k[0], k[1], wi, w['pars'], w['drawn']] for k, wi, w in wins],
           'caps': {'label_max': caps[0], 'judge_max': caps[1]}, 'seeds': SEEDS, 'attempts': mz.ATTEMPTS,
           'inputs_sha256': data['inputs_sha256'], 'frozen_at': mz._now()}
    mz._write(out, 'freeze.json', rec)
    return rec


def _frozen(out, record_root=None) -> tuple[dict, dict]:
    """(freeze, record): refuses without a confirmed record, a freeze, or when the harness, code or record differ."""
    record, rpath = load_record(record_root)
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise SystemExit('refused: no freeze.json')
    f = mz._load(out, 'freeze.json')
    if sha256(Path(__file__).resolve()) != f.get('harness_sha256'):
        raise SystemExit('refused: this script differs from the freeze')
    bad = [k for k, v in f['code_sha256'].items() if not (REPO / k).is_file() or sha256(REPO / k) != v]
    if bad:
        raise SystemExit(f'refused: code differs from the freeze: {bad}')
    if sha256(rpath) != f['record_sha256']:
        raise SystemExit('refused: the record differs from the freeze')
    return f, record


def _factory(model_factory):
    return model_factory or mz.fresh_factory(zp.SETTINGS)


def label(root, out, record_root=None, model_factory=None, data=None) -> dict:
    """Part L's labels, once; an interrupted run continues from ``label/first.jsonl``. Prompt, chunks, parser,
    attempts and settings are ZP-01's."""
    out = Path(out)
    f, record = _frozen(out, record_root)
    if (out / 'label.json').exists():
        raise SystemExit('refused: the labelling has run; one run only')
    data = data if data is not None else load_inputs(root)
    lout = out / 'label'
    lout.mkdir(parents=True, exist_ok=True)
    wins = _wins(f)
    names = [z for z in data['zones'] if z != OTHER]
    counter = mz.CallCounter(f['caps']['label_max'], zp.calls_so_far(lout))
    factory = _factory(model_factory)
    by_doc = defaultdict(list)
    for w in wins:
        by_doc[w[0][0]].append(w)
    for d in sorted(by_doc):  # streamed: one document's views at a time
        dw = by_doc[d]
        views = data['views']({k for k, _, _ in dw})
        w_of = {(k[0], k[1], wi): w for k, wi, w in dw}

        def prompt(j, views=views, w_of=w_of):
            return zp.window_prompt(views[(j[3][0], j[3][1])], w_of[j[3]], j[4], data['rendered'])
        zp.run_continued(lout, 'first.jsonl', zp.jobs_of(dw, 'zl'), prompt,
                         lambda j, reply, n: mz.parse_labels(reply, n, names), counter, factory)
    jobs = zp.jobs_of(wins, 'zl')
    st = zp.logged_jobs(lout)
    if not all(st[j[0]]['outcome'] for j in jobs):
        raise SystemExit('stopped: a label job has no outcome')
    res = {'jobs': len(jobs), 'calls_total': counter.used, 'capped': counter.capped, 'at': mz._now()}
    mz._write(out, 'label.json', res)
    return res


def _agreed_all(f, data, out) -> tuple[dict, list]:
    wins = _wins(f)
    got = zp.collect_labels(Path(out) / 'label', wins)
    agreed = dict(data['zp01_agreed'])
    new = {x: got['minimax'][x] for x in got['minimax']
           if got['minimax'][x] is not None and got['minimax'][x] == got['deepseek'].get(x)}
    if set(new) & set(agreed):
        raise SystemExit('stopped: a part L paragraph already has a ZP-01 label')
    pl = part_l(data)
    return agreed | new, [(k, pl[k]) for k in pl]


def _judge_plan(f, data, out) -> tuple[list, dict]:
    """(items, plan as stored in ``judge_plan.json``) rebuilt from the frozen inputs and the labels."""
    agreed, extra = _agreed_all(f, data, out)
    items, info = judge_items(data, agreed, extra)
    return items, json.loads(json.dumps({'items': items, 'info': info}))


def _answers(jout, items) -> dict:
    got = defaultdict(dict)
    for r in mz._log(Path(jout) / 'first.jsonl'):
        if r.get('event') == 'outcome':
            got[r['section'][0]][r['provider']] = r['labels'][0]
    return {n: tuple(got[n].get(p) for p in MODELS) for n in range(len(items))}


def judge(root, out, record_root=None, model_factory=None, data=None) -> dict:
    """The judges, once, over one seeded shuffled job list; continues from ``judge/first.jsonl``."""
    out = Path(out)
    f, record = _frozen(out, record_root)
    if _rule(record, 'judges', 'prompt') != JUDGE_PROMPT:
        raise SystemExit('refused: the record\'s judge prompt is not the harness\'s')
    if not (out / 'label.json').exists():
        raise SystemExit('refused: the labelling has not finished')
    if (out / 'judge.json').exists():
        raise SystemExit('refused: the judging has run; one run only')
    data = data if data is not None else load_inputs(root)
    items, plan = _judge_plan(f, data, out)
    if (out / 'judge_plan.json').exists():
        if mz._load(out, 'judge_plan.json') != plan:
            raise SystemExit('stopped: the rebuilt judge job list differs from judge_plan.json')
    else:
        if len(items) * len(MODELS) > f['caps']['judge_max']:
            raise SystemExit(f'stopped: {len(items) * len(MODELS)} planned judge calls exceed the cap; no call')
        mz._write(out, 'judge_plan.json', plan)
    jout = out / 'judge'
    jout.mkdir(parents=True, exist_ok=True)
    views = data['views']({tuple(it['section']) for it in items})
    counter = mz.CallCounter(f['caps']['judge_max'], zp.calls_so_far(jout))
    jobs = judge_jobs(items)
    zp.run_continued(jout, 'first.jsonl', jobs,
                     lambda j: item_prompt(views[tuple(items[j[3][0]]['section'])], items[j[3][0]]),
                     lambda j, reply, n: [parse_answer(reply)], counter, _factory(model_factory))
    st = zp.logged_jobs(jout)
    if not all(st[j[0]]['outcome'] for j in jobs):
        raise SystemExit('stopped: a judge job has no outcome')
    res = {'items': len(items), 'jobs': len(jobs), 'calls_total': counter.used, 'capped': counter.capped,
           'at': mz._now()}
    mz._write(out, 'judge.json', res)
    return res


def read(root, out, record_root=None, data=None) -> dict:
    """Once, after the judging; no call. Figures pooled and per kind, the reading in the row's order."""
    out = Path(out)
    f, record = _frozen(out, record_root)
    if not (out / 'judge.json').exists():
        raise SystemExit('refused: the judging has not finished')
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists; once only')
    data = data if data is not None else load_inputs(root)
    plan = mz._load(out, 'judge_plan.json')
    if plan != _judge_plan(f, data, out)[1]:
        raise SystemExit('stopped: judge_plan.json differs from the plan rebuilt from the frozen inputs and labels')
    items = plan['items']
    keys = {j[0] for j in judge_jobs(items)}
    stray = {r.get('key') for r in mz._log(out / 'judge' / 'first.jsonl')
             if r.get('event') == 'outcome' and r.get('key') not in keys}
    if stray:
        raise SystemExit(f'stopped: the judge log holds outcomes for {len(stray)} jobs not in judge_plan.json')
    answers = _answers(out / 'judge', items)
    pooled = figures(items, answers)
    per = {k: figures(items, answers, (k,)) for k in KINDS}
    res = {'row': ROW, 'reading': reading_rule(pooled['instrument'], pooled['flag']), 'pooled': pooled,
           'per_kind': {k: dict(v, reading=reading_rule(v['instrument'], v['flag']), indicative=True)
                        for k, v in per.items()},
           'counts': plan['info'], 'freeze_sha256': sha256(out / 'freeze.json'), 'limits': LIMITS_TEXT,
           'built_by': 'LLM-built labels and judgments; no expert judgment'}
    mz._write(out, 'results.json', res)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog='python -m experiments.zone_flag_real')
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('count', 'freeze', 'label', 'judge', 'read'):
        sub.add_parser(c).add_argument('--root', required=True)
    a = ap.parse_args(argv)
    out = Path(a.root) / OUT
    if a.cmd == 'count':
        got = count(a.root)
    elif a.cmd == 'freeze':
        got = {k: v for k, v in freeze(a.root, out).items() if k != 'windows'}
    elif a.cmd == 'label':
        got = label(a.root, out)
    elif a.cmd == 'judge':
        got = judge(a.root, out)
    else:
        got = {'reading': read(a.root, out)['reading'], 'results_sha256': sha256(out / 'results.json')}
    print(json.dumps(got, indent=1, default=str))
    return 0


if __name__ == '__main__':
    sys.exit(main())
