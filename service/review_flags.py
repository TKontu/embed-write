"""EP-46 flag-usefulness page (D-035 item 4): one corpus document, 20 critic flags and 10 blind controls.

LLM-built, no expert judgment: the critic is a single LLM critic (deepseek-v4-flash, D-019 trial model) with the
frozen EP-43 prompt version 2 at temperature 0; the label is derived by ``experiments.epistemic_critic2``'s code.
The operator's marks are the result; this module never marks an item. Commands, in order::

    python -m service.review_flags freeze  --out OUT --corpus V3
    python -m service.review_flags label   --out OUT --corpus V3 [--document DOC_ID]   (resumable)
    python -m service.review_flags build   --out OUT --corpus V3 --root ROOT [--page ID] [--document DOC_ID] [--title TEXT]
    python -m service.review_flags summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line (the planner runs ``build`` into the served root after the D-023 audit). OUT and ROOT
must be private (outside git or gitignored). The key (which item is a flag, which a control) stays in OUT.
Memory: the frame is streamed; one document's units are held at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import time

import numpy as np

from experiments import epistemic_critic as ec
from experiments import epistemic_critic2 as ec2
from experiments import epistemic_markers as em
from experiments.splits import split_documents
from service.review_calibration import Refusal, _page_name, _root
from service.review_pages import ASSETS, _register

PROVIDER = 'deepseek'
PROMPT_SHA256 = '5a48839b2fd9ccfd67e3848c705281dbea66c406bae8ffc8b80eb88683371714'
SEED, MIN_UNITS, MAX_DOCUMENTS = 7307, 150, 3
FLAGS, CONTROLS = 20, 10
CAP, WORKERS = 1200, 4
LEXICON = 6  # the word-list version the version-3 run used
NEAR = ec2.NEAR
SPLIT_FRACTION, SPLIT_SEED = 0.5, 0  # the G-02 chain's document split (g02_notes)
CHOICES = ('useful', 'not useful', 'unsure')
MIN_ANSWERED_FLAGS, MIN_ANSWERED_CONTROLS = 16, 8
PAGE = 'flags-r313'
WORDING = 'flagged: a claim whose grounds are not given'  # frozen record (freeze.json); never shown
# Shown on every item, controls included: the frozen WORDING was false on controls (loop-manager check, R314).
LABEL = 'Possible gap: are the grounds for the boxed claim given?'
QUESTION = 'Is this flag useful to you as the writer or reviewer?'
INTRO = [
    'Each item is a sentence shown in its passage. An LLM flagged most of them as a claim whose grounds are not given '
    'in the surrounding text; some were not flagged by the LLM at all and are mixed in as a check; nothing marks which.',
    'Useful = you would want this pointed out: the text would be better if the grounds were stated, or a reviewer '
    'should ask for them. Not useful = the grounds are there, are not needed, or it is not a claim.',
    'If you cannot tell, answer unsure. A short note is optional.',
    '30 items, about 20 minutes. Answers save as you go; you can stop and come back later.',
    'Several items share a passage with a different sentence boxed; that is intended.',
    'The sentence to judge is boxed. Highlighted words come from fixed word lists and can be ignored.',
]
# Display cleaning (repair after audit 1): applied only to the text shown; the critic saw the raw unit.
ABBREVIATIONS = ('approx.', 'e.g.', 'i.e.', 'cf.', 'vs.', 'ca.', 'resp.', 'fig.', 'no.', 'eq.', 'ref.', 'sect.')
RULES = ('math', 'debris', 'joined', 'header', 'heading_punct')
_MATH = re.compile(r'\$([^$]*)(?:\$|$)')
_LEAD = re.compile(r'^[^\w"“‘\'(\[]+')
_MARKER = re.compile(r'^(?:\d{1,2}|[A-Za-z])\)\s+(?=\S)')
_HEADER = re.compile(r'\bpage\s+\d+\s*$', re.I)
# The EP-43 documents to avoid when possible: the pilot's and the fresh sample's items, by version-2 unit number.
EP43_SAMPLES = ('/work/embed-write/output/epistemic-critic/r313-pilot/sample.jsonl',
                '/work/embed-write/output/epistemic-critic/r313-2/sample.jsonl')
EP43_UNITS = '/work/embed-write/output/epistemic-corpus-v2/units/units-sentence.jsonl'
METHOD = ('Document: training half of the G-02 split (split_documents(sorted converted *.md paths, 0.5, 0); the '
          'split id is the frame doc_id), at least 150 units, not an EP-43 pilot or fresh-sample document if '
          'avoidable; the first in a seeded order (seed 7307). Label every unit in document order with the single '
          'LLM critic, neighbourhood as in EP-43 (up to 3 units each side, same document and heading). If fewer '
          'than 20 units read grounds_not_given or fewer than 10 read grounds_given, the next document (at most 3). '
          'Cap 1200 calls, 4 workers. Items: a seeded 20 grounds_not_given (flags) and a seeded 10 grounds_given '
          '(controls), one seeded shuffled order, all worded identically. Summary: precision = useful flags / '
          'answered flags (unsure counts as not useful, reported separately); control rate = useful controls / '
          'answered controls; lift = precision - control rate; KILL if precision < 0.5 or lift < 0.2, else KEEP; '
          'not decided if fewer than 16 flags or 8 controls are answered.')


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _check_prompt() -> None:
    if ec2._sha(ec2.PROMPT) != PROMPT_SHA256 or ec2.PROMPT_VERSION != 2:
        raise Refusal('the critic prompt differs from frozen version 2')


# --- documents --------------------------------------------------------------------------------------

def split(corpus):
    """The G-02 chain's split, ids built exactly as ``g02_notes`` builds them; ids equal the frame's doc_id."""
    root = Path(corpus) / 'converted'
    ids = sorted(q.relative_to(root).as_posix() for q in root.rglob('*.md') if q.is_file())
    return split_documents(ids, SPLIT_FRACTION, SPLIT_SEED)


def unit_counts(corpus) -> dict:
    counts = {}
    for r in ec.eco.read_jsonl(Path(corpus) / 'frame.jsonl'):
        counts[r['doc_id']] = counts.get(r['doc_id'], 0) + 1
    return counts


def avoid_documents(samples=EP43_SAMPLES, units=EP43_UNITS) -> set:
    """Doc ids of the EP-43 pilot and fresh sample (their ``doc`` is a version-2 unit document number)."""
    nums = set()
    for path in samples:
        if Path(path).exists():
            nums |= {int(r['doc']) for r in ec.eco.read_jsonl(path)}
    found = {}
    if nums and Path(units).exists():
        for u in ec.eco.read_jsonl(units):
            if u['doc'] in nums:
                found[u['doc']] = u['doc_id']
    return set(found.values())


def order(corpus, avoid=()) -> dict:
    """Seeded order of training documents with at least MIN_UNITS units; avoided ones only after the others."""
    sp, counts = split(corpus), unit_counts(corpus)
    train = sorted(d for d in sp.train_ids if counts.get(d, 0) >= MIN_UNITS)
    perm = np.random.default_rng(SEED).permutation(len(train))
    seeded = [train[i] for i in perm]
    avoid = set(avoid)
    return {'order': [d for d in seeded if d not in avoid] + [d for d in seeded if d in avoid],
            'train': len(sp.train_ids), 'test': len(sp.test_ids), 'eligible': len(train),
            'avoided_eligible': sum(d in avoid for d in train), 'mapped': sum(d in counts for d in
                                                                              [*sp.train_ids, *sp.test_ids])}


def check_document(corpus, doc_id) -> None:
    sp = split(corpus)
    if doc_id in sp.test_ids:
        raise Refusal('refused: the document is in the held-out half of the split')
    if doc_id not in sp.train_ids:
        raise Refusal('refused: the document is not in the split')


def units_of(corpus, doc_id) -> list[dict]:
    """One document's units in frame order: row, text, heading. Streams the frame."""
    out = []
    for i, r in enumerate(ec.eco.read_jsonl(Path(corpus) / 'frame.jsonl')):
        if r['doc_id'] == doc_id:
            out.append({'row': i, 'text': r['text'], 'heading': (r.get('context') or {}).get('heading')})
    return out


def passages(units) -> dict:
    """row -> (rows of its neighbourhood, index of the row in it), as in EP-43."""
    place = {u['row']: (0, u['heading']) for u in units}
    out = {}
    for u in units:
        near = ec.neighbourhood(u['row'], place, NEAR)
        out[u['row']] = (near, near.index(u['row']))
    return out


def read_amendment(out) -> tuple[list[int], str | None]:
    """OUT/amend.json: [{row, reason}], a recorded planner amendment; returns (rows, sha256) or ([], None)."""
    path = Path(out) / 'amend.json'
    if not path.exists():
        return [], None
    got = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(got, list) or any(not isinstance(a, dict) or not isinstance(a.get('row'), int)
                                        or not isinstance(a.get('reason'), str) or not a['reason'].strip()
                                        for a in got):
        raise Refusal('amend.json: expected a list of {row, reason}')
    return [a['row'] for a in got], ec.file_sha(path)


# --- freeze and label -------------------------------------------------------------------------------

def freeze(out, corpus, avoid=None) -> dict:
    """Write ``freeze.json`` once, before any critic call on corpus text."""
    out = Path(out)
    _root(out, 'output directory')
    _check_prompt()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise Refusal('refused: freeze.json exists; resume, never a second freeze')
    if (out / 'labels.jsonl').exists():
        raise Refusal('refused: labels exist without a freeze')
    avoid = avoid_documents() if avoid is None else set(avoid)
    plan = order(corpus, avoid)
    record = {'row': 'EP-46', 'method': METHOD, 'prompt_version': ec2.PROMPT_VERSION, 'prompt_sha256': PROMPT_SHA256,
              'provider': PROVIDER, 'model': ec2.tp.PROVIDERS[PROVIDER][2], 'temperature': 0,
              'derivation': 'experiments.epistemic_critic2.parse/derive', 'seed': SEED, 'min_units': MIN_UNITS,
              'max_documents': MAX_DOCUMENTS, 'flags': FLAGS, 'controls': CONTROLS, 'cap': CAP, 'workers': WORKERS,
              'attempts': ec2.ATTEMPTS, 'near': NEAR, 'lexicon': LEXICON, 'split': [SPLIT_FRACTION, SPLIT_SEED],
              'wording': WORDING, 'question': QUESTION, 'choices': list(CHOICES),
              'readings': {'min_flags': MIN_ANSWERED_FLAGS, 'min_controls': MIN_ANSWERED_CONTROLS,
                           'precision_below': 0.5, 'lift_below': 0.2},
              'documents': plan, 'frame_sha256': ec.file_sha(Path(corpus) / 'frame.jsonl'),
              'code_sha256': ec.file_sha(Path(__file__)), 'critic_code_sha256': ec.file_sha(Path(ec2.__file__)),
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def check_frozen(out, corpus) -> dict:
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise Refusal('refused: no freeze.json; freeze before any call')
    _check_prompt()
    frozen = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
    if frozen['prompt_sha256'] != PROMPT_SHA256 or frozen['frame_sha256'] != ec.file_sha(Path(corpus) / 'frame.jsonl'):
        raise Refusal('refused: the prompt or the frame differs from freeze.json')
    return frozen


def counts(labels, units) -> dict:
    got = {x: 0 for x in (*ec2.LABELS, 'unanswered')}
    for u in units:
        got[(labels.get((f"u{u['row']}", PROVIDER, 'full')) or {}).get('label') or 'unanswered'] += 1
    return got


def enough(c) -> bool:
    return c['grounds_not_given'] >= FLAGS and c['grounds_given'] >= CONTROLS


def label(out, corpus, document=None, models=None, workers=WORKERS) -> dict:
    """Label every unit of the first usable document (or ``document``); resumable; writes ``chosen.json``."""
    out = Path(out)
    frozen = check_frozen(out, corpus)
    log = out / 'labels.jsonl'
    models = models or {PROVIDER: ec2.tp.cloud_model(PROVIDER)}
    if document:
        check_document(corpus, document)
        candidates = [document]
    else:
        candidates = frozen['documents']['order'][:MAX_DOCUMENTS]
    tried = []
    for doc in candidates:
        check_document(corpus, doc)
        units = units_of(corpus, doc)
        near = passages(units)
        text = {u['row']: u['text'] for u in units}
        jobs = [{'item': f"u{u['row']}", 'provider': PROVIDER, 'condition': 'full',
                 'units': [text[r] for r in near[u['row']][0]], 'at': near[u['row']][1]} for u in units]
        ran = ec2.run_calls(jobs, models, log, PROMPT_SHA256, CAP, 0, ec2.ATTEMPTS, workers)
        c = counts(ec2.replies(log, PROMPT_SHA256), units)
        tried.append({'position': len(tried), 'units': len(units), 'labels': c, 'enough': enough(c)})
        if enough(c):
            record = {'document': doc, 'tried': tried, 'calls': ec2.sent_calls(log),
                      'freeze_sha256': ec.file_sha(out / 'freeze.json')}
            (out / 'chosen.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
            return {'tried': tried, 'calls': record['calls'], 'chosen_position': len(tried) - 1}
        if ran['stopped_at_cap']:
            break
    return {'tried': tried, 'calls': ec2.sent_calls(log), 'chosen_position': None}


# --- page -------------------------------------------------------------------------------------------

def highlights(text: str) -> list[list[int]]:
    return [[m['start'], m['end']] for m in em.matches(text, LEXICON)]


def _plain_math(m) -> str:
    body = re.sub(r'\\[A-Za-z]+', ' ', m.group(1))
    body = re.sub(r'[{}~_^\\]', ' ', body)
    out = []
    for tok in body.split():
        if out and tok.isalnum() and out[-1].isalnum():
            out[-1] += tok  # OCR math spaces each glyph: "H _ { 0 }" -> "H0", "3 9" -> "39"
        else:
            out.append(tok)
    return ' '.join(out)


def clean_math(text: str) -> str:
    """Simple inline TeX math as plain text; an unclosed $ runs to the end."""
    return _MATH.sub(_plain_math, text) if '$' in text else text


def strip_debris(text: str) -> str:
    """Leading stray symbols, brackets or punctuation, then a short list marker such as '0) ' or 'e) '."""
    text = _LEAD.sub('', text)
    return _MARKER.sub('', text)


def clean_unit(text: str) -> tuple[str, set]:
    rules = set()
    got = clean_math(text)
    if got != text:
        rules.add('math')
    stripped = strip_debris(got)
    if stripped != got:
        rules.add('debris')
    return ' '.join(stripped.split()), rules


def ends_in_abbreviation(text: str) -> bool:
    words = text.rstrip().split()
    return bool(words) and words[-1].lower() in ABBREVIATIONS


def continues(before: str, after: str) -> bool:
    """``after`` reads as the rest of ``before``: it ends in an abbreviation and ``after`` starts lower-case or a digit."""
    first = after.lstrip()[:1]
    return ends_in_abbreviation(before) and bool(first) and (first.islower() or first.isdigit())


def clean_heading(heading) -> tuple[str | None, set]:
    """None for a running page header ('... page 9'); else the heading without stray leading punctuation."""
    if not heading:
        return None, set()
    if _HEADER.search(heading):
        return None, {'header'}
    got = _LEAD.sub('', heading).strip()
    return got or None, ({'heading_punct'} if got != heading.strip() else set())


def display_heading(units, k) -> tuple[str, set]:
    """The heading shown for units[k]: a running header falls back to the previous real heading of the document."""
    got, rules = clean_heading(units[k]['heading'])
    if 'header' not in rules:
        return got or '', rules
    for j in range(k - 1, -1, -1):
        prev, r = clean_heading(units[j]['heading'])
        if prev and 'header' not in r:
            return prev, rules
    return '', rules


def display_item(units, index, rows, at) -> tuple[list[str], int, str, set]:
    """Cleaned texts of a passage, the marked position in them, the heading, the rules that touched it.

    A unit ending in an abbreviation is joined with its continuation (the next unit of the document, even past
    the passage's end) when the continuation starts lower-case or with a digit; a first unit that continues such a
    unit outside the passage gets that unit prepended."""
    k = index[rows[0]]
    rows = list(rows)
    rules = set()
    if k > 0 and units[k - 1]['row'] == rows[0] - 1 and continues(units[k - 1]['text'], units[k]['text']):
        rows.insert(0, rows[0] - 1)
        at += 1
    last = index[rows[-1]]
    if last + 1 < len(units) and continues(units[last]['text'], units[last + 1]['text']):
        rows.append(units[last + 1]['row'])
    groups, new_at = [], 0
    for j, r in enumerate(rows):
        joined = bool(groups) and continues(units[index[rows[j - 1]]]['text'], units[index[r]]['text'])
        if joined:
            groups[-1].append(r)
            rules.add('joined')
        else:
            groups.append([r])
        if j == at:
            new_at = len(groups) - 1
    texts = []
    for g in groups:
        parts = []
        for r in g:
            t, rr = clean_unit(units[index[r]]['text'])
            rules |= rr
            parts.append(t)
        texts.append(' '.join(parts))
    heading, hr = display_heading(units, index[rows[at]])
    return texts, new_at, heading, rules | hr


def pick(labels, units, seed=SEED, exclude=()):
    """Seeded flags and controls, then one seeded shuffled order: [(row, kind)].

    ``exclude`` (amended rows) are skipped; each kind fills from the next positions of the same permutation."""
    lab = lambda u: (labels.get((f"u{u['row']}", PROVIDER, 'full')) or {}).get('label')
    flagged = [u['row'] for u in units if lab(u) == 'grounds_not_given']
    given = [u['row'] for u in units if lab(u) == 'grounds_given']
    exclude = set(exclude)

    def take(rows, n, stream):
        perm = [i for i in np.random.default_rng([seed, stream]).permutation(len(rows)) if rows[i] not in exclude]
        if len(perm) < n:
            raise Refusal(f'refused: {len(flagged)} flags and {len(given)} controls; need {FLAGS} and {CONTROLS}')
        return [rows[i] for i in sorted(perm[:n])]

    f, c = take(flagged, FLAGS, 1), take(given, CONTROLS, 2)
    both = [(r, 'flag') for r in f] + [(r, 'control') for r in c]
    return [both[i] for i in np.random.default_rng([seed, 3]).permutation(len(both))]


def page_data(page, title, units, chosen, touched=None) -> dict:
    """What the page embeds: identical fields per item, no kind, no label, no critic reply. Text is display-cleaned;
    ``touched`` (optional dict) receives rule -> number of items it touched."""
    near = passages(units)
    index = {u['row']: k for k, u in enumerate(units)}
    items = []
    counts = {r: 0 for r in RULES}
    for k, (row, _kind) in enumerate(chosen):
        rows, at = near[row]
        texts, at, heading, rules = display_item(units, index, rows, at)
        for r in rules:
            counts[r] += 1
        items.append({'id': f'i{k + 1:02d}', 'heading': heading, 'at': at,
                      'units': [{'text': t, 'marks': highlights(t)} for t in texts]})
    if touched is not None:
        touched.update(counts)
    title = title or ''
    shown = {'title': title, 'intro': INTRO, 'items': items}
    return {'page': page, 'page_sha256': _sha(json.dumps(shown, sort_keys=True, ensure_ascii=False)), 'title': title,
            'intro': INTRO, 'wording': LABEL, 'question': QUESTION, 'choices': list(CHOICES), 'items': items}


def render_page(data) -> str:
    blob = json.dumps(data, ensure_ascii=False).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    shell = (ASSETS / 'flags.html').read_text(encoding='utf-8')
    script = (ASSETS / 'flags.js').read_text(encoding='utf-8')
    return shell.replace('/*SCRIPT*/', script, 1).replace('/*DATA*/', 'const initial=' + blob + ';', 1)


def build(out, corpus, root, page=PAGE, document=None, title=None) -> dict:
    """Build and register one private page; the key goes to OUT/key-<page>.json. Without ``title`` the page shows
    no document line; OUT/amend.json, if present, excludes its rows from the pick (its sha256 goes into the key)."""
    out, root = Path(out), Path(root).resolve()
    _page_name(page)
    _root(out, 'output directory')
    _root(root, 'review root')
    frozen = check_frozen(out, corpus)
    if document is None:
        if not (out / 'chosen.json').exists():
            raise Refusal('refused: no chosen document; run label first')
        document = json.loads((out / 'chosen.json').read_text(encoding='utf-8'))['document']
    check_document(corpus, document)
    answers = root / 'answers.json'
    if answers.exists():
        saved = json.loads(answers.read_text(encoding='utf-8'))
        if isinstance(saved, dict) and page in saved:
            raise Refusal(f'saved answers already exist for page {page}; use a new page name')
    units = units_of(corpus, document)
    amended, amend_sha = read_amendment(out)
    chosen = pick(ec2.replies(out / 'labels.jsonl', frozen['prompt_sha256']), units, exclude=amended)
    touched = {}
    data = page_data(page, title, units, chosen, touched)
    html = render_page(data)
    data_sha = data['page_sha256']
    key = {'page': page, 'document': document, 'page_sha256': data_sha,
           'freeze_sha256': ec.file_sha(out / 'freeze.json'), 'amend_sha256': amend_sha, 'amended_rows': len(amended),
           'items': {f'i{k + 1:02d}': {'kind': kind, 'row': row} for k, (row, kind) in enumerate(chosen)}}
    try:
        _register(root, {page: ('Flag usefulness', html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    (out / f'key-{page}.json').write_text(json.dumps(key, indent=1, ensure_ascii=False), encoding='utf-8')
    return {'items': len(chosen), 'flags': sum(k == 'flag' for _, k in chosen),
            'controls': sum(k == 'control' for _, k in chosen), 'page_bytes': len(html.encode()),
            'page_sha256': data_sha, 'amended': len(amended), 'amend_sha256': amend_sha, 'cleaned_items': touched}


# --- summary ----------------------------------------------------------------------------------------

def reading(precision, lift, flags_answered, controls_answered) -> str:
    if flags_answered < MIN_ANSWERED_FLAGS or controls_answered < MIN_ANSWERED_CONTROLS:
        return 'not decided'
    if precision < 0.5 or lift < 0.2:
        return 'KILL'
    return 'KEEP'


def tally(marks: dict, key: dict) -> dict:
    """Counts per kind and the two kill figures. ``marks``: item id -> choice; ``key``: item id -> kind."""
    if any(i not in key for i in marks) or any(v not in CHOICES for v in marks.values()):
        raise Refusal('answers: unknown item or choice')
    got = {kind: {**{c: 0 for c in CHOICES}, 'unanswered': 0} for kind in ('flag', 'control')}
    for i, kind in key.items():
        got[kind][marks.get(i, 'unanswered')] += 1
    answered = {k: sum(got[k][c] for c in CHOICES) for k in got}
    precision = got['flag']['useful'] / answered['flag'] if answered['flag'] else None
    control = got['control']['useful'] / answered['control'] if answered['control'] else None
    lift = precision - control if precision is not None and control is not None else None
    read = ('not decided' if precision is None or control is None
            else reading(precision, lift, answered['flag'], answered['control']))
    r4 = lambda x: None if x is None else round(x, 4)
    return {'counts': got, 'answered': answered, 'precision': r4(precision), 'control_rate': r4(control),
            'lift': r4(lift), 'reading': read, 'unsure_flags': got['flag']['unsure'],
            'unsure_controls': got['control']['unsure']}


def summary(out, answers, page=PAGE) -> dict:
    _page_name(page)
    key = json.loads((Path(out) / f'key-{page}.json').read_text(encoding='utf-8'))
    saved = json.loads(Path(answers).read_text(encoding='utf-8')) if Path(answers).exists() else {}
    answer = (saved.get(page) if isinstance(saved, dict) else None) or {}
    if answer and answer.get('page_sha256') != key['page_sha256']:
        raise Refusal('answers: saved for a different build of the page')
    marks = answer.get('marks') or {}
    notes = answer.get('notes') or {}
    if not isinstance(marks, dict) or not isinstance(notes, dict):
        raise Refusal('answers: not in the expected shape')
    result = tally(marks, {i: v['kind'] for i, v in key['items'].items()})
    result['notes_written'] = sum(1 for v in notes.values() if isinstance(v, str) and v.strip())
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--out', required=True)
    f.add_argument('--corpus', required=True)
    lb = sub.add_parser('label')
    b = sub.add_parser('build')
    for q in (lb, b):
        q.add_argument('--out', required=True)
        q.add_argument('--corpus', required=True)
        q.add_argument('--document')
    b.add_argument('--root', required=True)
    b.add_argument('--page', default=PAGE)
    b.add_argument('--title', help='document title shown on the page (private page only); omitted: no document line')
    s = sub.add_parser('summary')
    s.add_argument('--out', required=True)
    s.add_argument('--answers', required=True)
    s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        if a.cmd == 'freeze':
            got = freeze(a.out, a.corpus)
            print('frozen', got['frozen_at'], 'sha256', ec.file_sha(Path(a.out) / 'freeze.json'),
                  json.dumps({k: v for k, v in got['documents'].items() if k != 'order'}))
        elif a.cmd == 'label':
            print(json.dumps(label(a.out, a.corpus, a.document)))
        elif a.cmd == 'build':
            print(json.dumps(build(a.out, a.corpus, a.root, a.page, a.document, a.title)))
        else:
            print(json.dumps(summary(a.out, a.answers, a.page)))
    except Refusal as exc:
        p.exit(2, f'flags refused: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
