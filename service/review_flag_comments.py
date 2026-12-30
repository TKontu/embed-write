"""FL-02: the EP-46 flag page as review comments beside the text (D-065). LLM-built, a single LLM reviewer.

The same 30 items as ``flags-r313-c`` (its key and its audited page data, checked by hash): one reading column of
their passages in document order, one soft highlight per target sentence, one comment card per target in the right
margin. Every item, flag or control, gets one comment from deepseek-v4-flash at temperature 0 with one frozen
prompt that sees the passage only (never the critic's verdict, the item's kind or another item). The operator's
marks are the result; ``summary`` reads them with ``review_flags.tally``. Commands, in order::

    python -m service.review_flag_comments freeze  --out OUT --key C_KEY --corpus V3 --title TEXT
    python -m service.review_flag_comments comment --out OUT --key C_KEY --corpus V3 --title TEXT   (continues)
    python -m service.review_flag_comments build   --out OUT --key C_KEY --corpus V3 --title TEXT --root ROOT [--page ID]
    python -m service.review_flag_comments summary --out OUT --answers ROOT/answers.json [--page ID]

Caller: its own command line (the planner runs ``build`` into the served root after the D-023 audit); unwired by
design beyond that. OUT and ROOT must be private. The key and the ``grounds`` answers stay in OUT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from experiments import trial_provider as tp
from service import review_flags as rf
from service import review_template
from service.review_calibration import Refusal, _page_name, _root
from service.review_pages import _register

PROVIDER = 'deepseek'
PAGE = 'flags-r313-d'
SOURCE_PAGE = 'flags-r313-c'
SOURCE_PAGE_SHA256 = '47482bff234f51536743bc0e96e706904665b9850bebc7ab120fb7ffd4985a39'
ATTEMPTS, MAX_CHARS, CAP = 3, 240, 90
GROUNDS = ('given', 'not given')
CHOICES = rf.CHOICES
REVIEWER = 'Reviewer (LLM)'
TOP = "Each bubble is an LLM's comment on the highlighted sentence. Is it useful to you as writer or reviewer?"
PROMPT = (
    'You are reviewing a draft report as a careful colleague would. Below is a passage from it. The sentence to '
    'comment on is marked with >>> before it and <<< after it; the other sentences are its context.\n\n'
    '{passage}\n\n'
    'Write one comment to the writer about the marked sentence: say whether the evidence or reasoning for it is '
    'stated nearby, and what is missing or where it is. Reply with a JSON object only, with exactly two keys: '
    '"comment": one sentence of at most 240 characters, addressed to the writer; "grounds": "given" if the evidence '
    'or reasoning for the marked sentence is stated in the passage, else "not given".')


class BadReply(ValueError):
    """A failed attempt: the reason is a fixed phrase, never reply text."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _module_sha() -> str:
    return rf.ec.file_sha(Path(__file__))


# --- items and prompt -------------------------------------------------------------------------------

def passage_text(texts, at, heading) -> str:
    lines = [f'Section: {heading}', ''] if heading else []
    lines += [f'>>> {t} <<<' if j == at else t for j, t in enumerate(texts)]
    return '\n'.join(lines)


def render_prompt(passage: str) -> str:
    return PROMPT.replace('{passage}', passage, 1)


def load_source(key_path, corpus, title, expect=SOURCE_PAGE_SHA256):
    """The c key, the document's units and the 30 items (sorted by id), after the page-data hash check."""
    key = json.loads(Path(key_path).read_text(encoding='utf-8'))
    items = key.get('items') or {}
    kinds = [v.get('kind') for v in items.values()]
    if len(items) != rf.FLAGS + rf.CONTROLS or kinds.count('flag') != rf.FLAGS or kinds.count('control') != rf.CONTROLS:
        raise Refusal('refused: the source key does not hold 20 flags and 10 controls')
    if key.get('page_sha256') != expect:
        raise Refusal('refused: the source key is not the expected page')
    units = rf.units_of(corpus, key['document'])
    chosen = [(items[i]['row'], items[i]['kind']) for i in sorted(items)]
    data = rf.page_data(SOURCE_PAGE, title, units, chosen)
    if data['page_sha256'] != expect:
        raise Refusal('refused: rebuilt page data differs from the source page (hash)')
    shown = {i['id']: i for i in data['items']}
    out = []
    for k, i in enumerate(sorted(items)):
        d = shown[f'i{k + 1:02d}']
        texts = [u['text'] for u in d['units']]
        out.append({'id': i, 'row': items[i]['row'], 'kind': items[i]['kind'], 'texts': texts, 'at': d['at'],
                    'heading': d['heading'], 'passage': passage_text(texts, d['at'], d['heading'])})
    return key, units, out


# --- replies ----------------------------------------------------------------------------------------

_END = re.compile(r'[.!?]["\'”’)\]]*$')
_START = re.compile(r'^["“‘(\[]?[A-Z0-9]')


def sentences(text: str) -> int:
    """Sentence count: a boundary is a word ending in . ! or ? (not a listed abbreviation or a single initial)
    followed by a word starting upper-case or with a digit."""
    words = text.split()
    n = 1
    for w, nxt in zip(words, words[1:]):
        bare = w.rstrip('"\'”’)]').lower()
        if _END.search(w) and _START.match(nxt) and bare not in rf.ABBREVIATIONS and not re.fullmatch(r'[a-z]\.', bare):
            n += 1
    return n


def parse_reply(text: str) -> tuple[str, str]:
    body = text.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', body, re.S)
    if fence:
        body = fence.group(1)
    try:
        got = json.loads(body)
    except ValueError:
        raise BadReply('not json') from None
    if not isinstance(got, dict) or not isinstance(got.get('comment'), str) or got.get('grounds') not in GROUNDS:
        raise BadReply('wrong shape')
    comment = ' '.join(got['comment'].split())
    if not comment:
        raise BadReply('empty')
    if len(comment) > MAX_CHARS:
        raise BadReply('over length')
    if sentences(comment) != 1:
        raise BadReply('more than one sentence')
    return comment, got['grounds']


# --- freeze and comment -----------------------------------------------------------------------------

def freeze(out, key_path, corpus, title, expect=SOURCE_PAGE_SHA256) -> dict:
    """Write ``freeze.json`` once, before the first call."""
    out = Path(out)
    _root(out, 'output directory')
    _, _, items = load_source(key_path, corpus, title, expect)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise Refusal('refused: freeze.json exists; continue, never a second freeze')
    if (out / 'comments.jsonl').exists():
        raise Refusal('refused: comments exist without a freeze')
    record = {'row': 'FL-02', 'prompt_sha256': _sha(PROMPT), 'provider': PROVIDER,
              'model': tp.PROVIDERS[PROVIDER][2], 'temperature': 0, 'attempts': ATTEMPTS, 'max_chars': MAX_CHARS,
              'cap': CAP, 'source_page_sha256': expect, 'source_key_sha256': rf.ec.file_sha(Path(key_path)),
              'items': {i['id']: _sha(i['passage']) for i in items}, 'module_sha256': _module_sha(),
              'review_flags_sha256': rf.ec.file_sha(Path(rf.__file__)),
              'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (out / 'freeze.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    return record


def check_frozen(out, key_path, corpus, title, expect=SOURCE_PAGE_SHA256):
    out = Path(out)
    if not (out / 'freeze.json').exists():
        raise Refusal('refused: no freeze.json; freeze before any call')
    frozen = json.loads((out / 'freeze.json').read_text(encoding='utf-8'))
    if frozen['prompt_sha256'] != _sha(PROMPT) or frozen['module_sha256'] != _module_sha():
        raise Refusal('refused: the prompt or the module differs from freeze.json')
    key, units, items = load_source(key_path, corpus, title, expect)
    if frozen['items'] != {i['id']: _sha(i['passage']) for i in items}:
        raise Refusal('refused: the items differ from freeze.json')
    return frozen, key, units, items


def read_log(out) -> list[dict]:
    path = Path(out) / 'comments.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def calls_of(log) -> int:
    return sum(r.get('attempts', 0) for r in log)


def comment(out, key_path, corpus, title, expect=SOURCE_PAGE_SHA256, model=None) -> dict:
    """One pass over the items without a log entry; an item is never asked again once it has an entry."""
    out = Path(out)
    frozen, _, _, items = check_frozen(out, key_path, corpus, title, expect)
    log = read_log(out)
    done = {r['id'] for r in log if r['event'] in ('comment', 'failed')}
    model = model or tp.cloud_model(PROVIDER)
    calls = calls_of(log)
    with (out / 'comments.jsonl').open('a', encoding='utf-8') as fh:
        def write(rec):
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fh.flush()

        for item in items:
            if item['id'] in done:
                continue
            failures = []
            for attempt in range(1, ATTEMPTS + 1):
                if calls >= CAP:
                    write({'event': 'stopped', 'reason': 'cap', 'attempts': attempt - 1})
                    raise Refusal(f'stopped: the cap of {CAP} calls is reached')
                calls += 1
                try:
                    reply = model(render_prompt(item['passage']), temperature=0)
                except tp.TrialProviderError:
                    write({'event': 'stopped', 'reason': 'provider error', 'attempts': attempt})
                    raise Refusal('stopped: provider error; nothing written for the item; run comment again') from None
                try:
                    text, grounds = parse_reply(reply)
                except BadReply as exc:
                    failures.append(str(exc))
                    continue
                write({'event': 'comment', 'id': item['id'], 'item_sha256': frozen['items'][item['id']],
                       'prompt_sha256': frozen['prompt_sha256'], 'model': getattr(model, 'model_id', None),
                       'comment': text, 'grounds': grounds, 'attempts': attempt, 'failures': failures})
                break
            else:
                write({'event': 'failed', 'id': item['id'], 'item_sha256': frozen['items'][item['id']],
                       'attempts': ATTEMPTS, 'failures': failures})
    log = read_log(out)
    return {'comments': sum(r['event'] == 'comment' for r in log), 'failed': sum(r['event'] == 'failed' for r in log),
            'calls': calls_of(log)}


# --- page -------------------------------------------------------------------------------------------

def _extended(units, index, rows):
    """The rows ``review_flags.display_item`` shows for a passage (its abbreviation-join extension)."""
    rows = list(rows)
    k = index[rows[0]]
    if k > 0 and units[k - 1]['row'] == rows[0] - 1 and rf.continues(units[k - 1]['text'], units[k]['text']):
        rows.insert(0, rows[0] - 1)
    last = index[rows[-1]]
    if last + 1 < len(units) and rf.continues(units[last]['text'], units[last + 1]['text']):
        rows.append(units[last + 1]['row'])
    return rows


def page_data(page, title, units, items, comments) -> dict:
    """One merged reading column: blocks {heading, gap, sentences: [{text, item}]} and items {id, comment}.

    The texts are ``review_flags``' display cleaning; every passage's shown texts are checked against it."""
    index = {u['row']: k for k, u in enumerate(units)}
    near = rf.passages(units)
    allrows = sorted({r for i in items for r in _extended(units, index, near[i['row']][0])})
    groups = []
    for r in allrows:
        prev = groups[-1][-1] if groups else None
        if prev is not None and index[r] == index[prev] + 1 and rf.continues(units[index[prev]]['text'],
                                                                             units[index[r]]['text']):
            groups[-1].append(r)
        else:
            groups.append([r])
    text = {tuple(g): ' '.join(rf.clean_unit(units[index[r]]['text'])[0] for r in g) for g in groups}
    shown = set(text.values())
    target = {}
    for i in items:
        if any(t not in shown for t in i['texts']):
            raise Refusal('refused: a merged passage differs from the audited display text')
        g = next(tuple(g) for g in groups if i['row'] in g)
        if text[g] != i['texts'][i['at']] or g in target:
            raise Refusal('refused: a target sentence is not one shown sentence of its own')
        target[g] = i['id']
    blocks, heading_shown, last = [], None, None
    for g in groups:
        heading = rf.display_heading(units, index[g[0]])[0]
        gap = last is not None and index[g[0]] != index[last] + 1
        if not blocks or gap or heading != blocks[-1]['_h']:
            blocks.append({'_h': heading, 'heading': heading if heading != heading_shown else '', 'gap': gap,
                           'sentences': []})
            heading_shown = heading
        blocks[-1]['sentences'].append({'text': text[tuple(g)], 'item': target.get(tuple(g), '')})
        last = g[-1]
    for b in blocks:
        del b['_h']
    order = [s['item'] for b in blocks for s in b['sentences'] if s['item']]
    cards = [{'id': i, 'comment': comments[i]} for i in order]
    title = title or ''
    shown_fields = {'title': title, 'top': TOP, 'reviewer': REVIEWER, 'choices': list(CHOICES), 'blocks': blocks,
                    'items': cards}
    return {'page': page, 'page_sha256': _sha(json.dumps(shown_fields, sort_keys=True, ensure_ascii=False)),
            **shown_fields}


def doc_review(data) -> dict:
    """``page_data`` as the shared doc-review/1 page: the paper with one comment bubble per target sentence.

    Ids, choices and ``page_sha256`` are ``page_data``'s, so answers saved for the same build still load."""
    blocks, notes = [], []
    for b in data['blocks']:
        if b['gap']:
            blocks.append({'id': f'b{len(blocks)}', 'type': 'caption', 'text': '\u00b7 \u00b7 \u00b7'})
        if b['heading']:
            blocks.append({'id': f'b{len(blocks)}', 'type': 'h2', 'text': b['heading']})
        bid, text = f'b{len(blocks)}', ''
        for s in b['sentences']:
            text += (' ' if text else '')
            if s['item']:
                notes.append({'id': s['item'], 'block': bid, 'start': len(text), 'end': len(text) + len(s['text'])})
            text += s['text']
        blocks.append({'id': bid, 'type': 'p', 'text': text})
    comment = {i['id']: i['comment'] for i in data['items']}
    return {'schema': 'doc-review/1', 'id': data['page'], 'title': data['title'] or 'Review comments',
            'subtitle': data['top'], 'options': list(data['choices']), 'blocks': blocks,
            'annotations': [{**n, 'side': 'right', 'kind': 'question', 'title': data['reviewer'],
                             'body': comment[n['id']]} for n in notes],
            'embed_write': {'page_sha256': data['page_sha256']}}


def render_page(data) -> str:
    return review_template.fill('doc-review', doc_review(data))


def comments_of(out) -> dict:
    return {r['id']: r for r in read_log(out) if r['event'] == 'comment'}


def build(out, key_path, corpus, title, root, page=PAGE, expect=SOURCE_PAGE_SHA256) -> dict:
    """Build and register the private page; the key goes to OUT/key-<page>.json (same ids, rows and kinds)."""
    out, root = Path(out), Path(root).resolve()
    _page_name(page)
    _root(out, 'output directory')
    _root(root, 'review root')
    frozen, key, units, items = check_frozen(out, key_path, corpus, title, expect)
    got = comments_of(out)
    if any(i['id'] not in got for i in items):
        raise Refusal(f'refused: {sum(i["id"] not in got for i in items)} item(s) without a comment; no page')
    answers = root / 'answers.json'
    if answers.exists():
        saved = json.loads(answers.read_text(encoding='utf-8'))
        if isinstance(saved, dict) and page in saved:
            raise Refusal(f'saved answers already exist for page {page}; use a new page name')
    data = page_data(page, title, units, items, {i: r['comment'] for i, r in got.items()})
    html = render_page(data)
    record = {'page': page, 'document': key['document'], 'page_sha256': data['page_sha256'],
              'source_page': key.get('page'), 'source_page_sha256': key['page_sha256'],
              'source_key_sha256': rf.ec.file_sha(Path(key_path)), 'freeze_sha256': rf.ec.file_sha(out / 'freeze.json'),
              'comments_sha256': rf.ec.file_sha(out / 'comments.jsonl'), 'items': key['items']}
    try:
        _register(root, {page: ('Review comments', html)})
    except ValueError:
        raise Refusal('review root: invalid registry or page exceeds 4 MiB') from None
    (out / f'key-{page}.json').write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
    kinds = [v['kind'] for v in key['items'].values()]
    return {'items': len(items), 'flags': kinds.count('flag'), 'controls': kinds.count('control'),
            'blocks': len(data['blocks']), 'sentences': sum(len(b['sentences']) for b in data['blocks']),
            'gaps': sum(b['gap'] for b in data['blocks']), 'page_bytes': len(html.encode()),
            'page_sha256': data['page_sha256']}


# --- summary ----------------------------------------------------------------------------------------

def beside(out, page=PAGE) -> dict:
    """Deciding nothing: grounds answers against the critic's verdict per kind, comment lengths, calls and retries."""
    key = json.loads((Path(out) / f'key-{page}.json').read_text(encoding='utf-8'))
    log = read_log(out)
    got = {r['id']: r for r in log if r['event'] == 'comment'}
    critic = {'flag': 'not given', 'control': 'given'}
    agree = {'flag': 0, 'control': 0}
    disagree = {'flag': 0, 'control': 0}
    for i, v in key['items'].items():
        if i in got:
            (agree if got[i]['grounds'] == critic[v['kind']] else disagree)[v['kind']] += 1
    lengths = sorted(len(r['comment']) for r in got.values())
    return {'comments': len(got), 'grounds_agree': agree, 'grounds_disagree': disagree,
            'length_min': lengths[0] if lengths else None, 'length_max': lengths[-1] if lengths else None,
            'length_median': lengths[len(lengths) // 2] if lengths else None, 'calls': calls_of(log),
            'retries': sum(r.get('attempts', 0) - 1 for r in log if r['event'] in ('comment', 'failed')),
            'failed': sum(r['event'] == 'failed' for r in log), 'stops': sum(r['event'] == 'stopped' for r in log)}


def summary(out, answers, page=PAGE, c_page=SOURCE_PAGE) -> dict:
    """``review_flags.summary`` on this page's key, plus the beside counts (marks on the c page: a count only)."""
    result = rf.summary(out, answers, page)
    saved = json.loads(Path(answers).read_text(encoding='utf-8')) if Path(answers).exists() else {}
    c = (saved.get(c_page) if isinstance(saved, dict) else None) or {}
    marks = c.get('marks') if isinstance(c.get('marks'), dict) else {}
    result['beside'] = {**beside(out, page), 'c_page_marks': len(marks)}
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    cmds = {name: sub.add_parser(name) for name in ('freeze', 'comment', 'build')}
    for q in cmds.values():
        q.add_argument('--out', required=True)
        q.add_argument('--key', required=True, help='the source page key (key-flags-r313-c.json)')
        q.add_argument('--corpus', required=True)
        q.add_argument('--title', required=True, help='the source page title (its data hash covers it)')
    cmds['build'].add_argument('--root', required=True)
    cmds['build'].add_argument('--page', default=PAGE)
    s = sub.add_parser('summary')
    s.add_argument('--out', required=True)
    s.add_argument('--answers', required=True)
    s.add_argument('--page', default=PAGE)
    a = p.parse_args(argv)
    try:
        if a.cmd == 'freeze':
            got = freeze(a.out, a.key, a.corpus, a.title)
            print('frozen', got['frozen_at'], 'sha256', rf.ec.file_sha(Path(a.out) / 'freeze.json'),
                  'prompt', got['prompt_sha256'], 'module', got['module_sha256'], 'items', len(got['items']))
        elif a.cmd == 'comment':
            print(json.dumps(comment(a.out, a.key, a.corpus, a.title)))
        elif a.cmd == 'build':
            print(json.dumps(build(a.out, a.key, a.corpus, a.title, a.root, a.page)))
        else:
            print(json.dumps(summary(a.out, a.answers, a.page)))
    except Refusal as exc:
        p.exit(2, f'comments refused: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
