"""A draft of what MV-43's page builder reads, made from MV-42's stored result (D-107 item 2, D-092 step 6).

Made ahead of both rows' ends and tried on invented data only; it freezes nothing. One command, run by the planner once
MV-42 is read and audited (unwired until then)::

    python -m service.scheme_inputs --out OUT --sections N --examples N --longest-words N --seed N

OUT must be private (outside git or gitignored). Two files are written there, once, and only counts are printed:

- ``draft.json``, in the form of ``service.review_scheme``. The planner reviews it and stores it as ``freeze.json``.
- ``beside.json``, for the planner alone: what stands beside each candidate and decides nothing, the candidates that
  MV-42 dropped, with the reason, and those for which the sections drawn hold no example.

On the page go the roles left under role readings (2) and (3) and the marks of mark reading (3). Readings (1) and (4) of
the roles write no draft: the row sends those to the planner first. A revised candidate has its revised wording, which
``results.json`` does not hold; a merged role stands once, under its partner's name with both definitions and tests.

An example is a sentence that both readers gave the candidate in the wording that stands (for a merged role, either of
its two): a revised one, or one merged with a revised one, has examples from set 2 only. Sections are taken whole, at
most N and no more than the examples need, one by one: the one that shows most candidates still without an example, then
the one that gives most examples still wanted, then one of a document already taken, then by a seeded order. Never one
of a document of MV-33's sections, one over the longest, or one in which a sentence is not found in its paragraph. The
text of both sets is held in memory, as in MV-42 (at most 2,502 sentences).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from experiments import candidate_test as ct
from service.review_calibration import Refusal, _root
from service.review_moves import section_words, sentence_spans

DRAFT, BESIDE = 'draft.json', 'beside.json'
QUESTIONS = {'role': 'Is “{name}” one thing that a sentence can do for the reader, is it worth having, and does the '
                     'name say it?',
             'mark': 'Is “{name}” one thing that can be true of a sentence, is it worth marking, and does the name '
                     'say it?'}


def _hidden(work) -> list:
    """The documents of MV-33's sections, as its freeze lists them."""
    return sorted({key[0] for key, _, _ in work.src.person})


def _joined(rows) -> dict:
    """Name, definition and test of a candidate; of a merged role both wordings side by side, the partner's first."""
    first, *others = rows
    stop = lambda text: text if text[-1] in '.?!' else text + '.'
    return dict(name=first['name'],
                definition=' '.join([first['definition'] if not others else stop(first['definition']),
                                     *(f"Joined with {x['name']}: {x['definition']}" for x in others)]),
                test=' '.join([first['test'], *(f"Or, for {x['name']}: {x['test']}" for x in others)]))


def _given(work, sets, kind, numbers, revised) -> list:
    """(section, place in it) of every sentence that both readers gave the candidate in the wording that stands."""
    out = []
    for n, its in sets.items():
        if n == 1 and revised:
            continue
        said = its.marks.get(numbers[0]) if kind == 'mark' else its.roles if set(numbers) <= set(its.asked) else None
        yes = ('yes',) if kind == 'mark' else numbers
        if said:
            out += [row for row, *pair in zip(ct.rows_of(work.src.sets[n]), *(said[r] for r in ct.READERS), strict=True)
                    if all(x in yes for x in pair)]
    return out


def choose(given, documents, sections, examples, seed) -> tuple[list, dict]:
    """The sections taken, and {name: its examples}. ``given``: {name: its sentences in the sections that may be
    shown}; ``documents``: section -> document."""
    rng = np.random.default_rng(seed)
    keys = sorted({key for places in given.values() for key, _ in places})
    rest, taken = [keys[k] for k in rng.permutation(len(keys))], []
    have = Counter((name, key) for name, places in given.items() for key, _ in places)
    shown = Counter()

    def worth(key):
        wanted = [(name, min(examples - shown[name], have[name, key])) for name in given]
        return (sum(n > 0 and not shown[name] for name, n in wanted), sum(n for _, n in wanted),
                documents[key] in {documents[k] for k in taken})
    while rest and len(taken) < sections:
        best = max(rest, key=worth)
        if not worth(best)[1]:
            break
        for name in given:
            shown[name] = min(examples, shown[name] + have[name, best])
        rest.remove(best)
        taken.append(best)
    picked = {}
    for name, places in given.items():
        its = sorted(x for x in places if x[0] in taken)
        picked[name] = {its[k] for k in rng.permutation(len(its))[:examples]}
    return sorted(taken), picked


def _section(view, key, carried) -> dict:
    """A whole section in the page builder's form; ``carried``: place in the section -> the role and marks there."""
    paragraphs, at = [], 0
    for p in view['paragraphs']:
        paragraphs.append(dict(text=p['text'], sentences=[
            dict(text=text, **carried.get(at + k, {})) for k, text in enumerate(p['frame'])]))
        at += len(p['frame'])
    return dict(document=key[0], heading=view['heading'] or '(no heading)', paragraphs=paragraphs)


def _fmt(value, *, pct=False) -> str:
    if not isinstance(value, (int, float)):
        return 'n/a'
    return f'{value:.1%}' if pct else f'{value:.3f}'


def _beside(rows, merge, person) -> dict:
    """What is named beside a candidate and decides nothing. ``rows``: its rows in the result, the first its own."""
    first = rows[0]
    figures = merge['figures'] if merge else first['figures'][f"set {first['decided_on_set']}"]
    return dict(near_the_line=figures['near_the_line'],
                decided_on_set_2=(merge['set'] if merge else first['decided_on_set']) == 2,
                only_d_in_mv41=[x['name'] for x in rows if x.get('only_d_in_mv41')],
                person=person.get(first['number'], ct.UNCHECKED) if first['kind'] == 'role' else ct.UNCHECKED,
                kappa=figures['kappa'], mean_share=figures['mean_share'])


def _candidate_fields(rows, merge, beside) -> dict:
    first = rows[0]
    outcome = 'merged' if merge else first['outcome']
    fields = {'MV-42': f'{outcome}; κ = {_fmt(beside["kappa"])}, share = {_fmt(beside["mean_share"], pct=True)}',
              'Decided on': 'set 2' if beside['decided_on_set_2'] else 'set 1'}
    if beside['near_the_line']:
        fields['Near the line'] = ', '.join(beside['near_the_line'])
    if not merge and first['decided_on_set'] == 1 and 'set 2' in first['figures']:
        s2 = first['figures']['set 2']
        fields['Set-2 check'] = f'κ = {_fmt(s2["kappa"])}, share = {_fmt(s2["mean_share"], pct=True)}'
    if beside['only_d_in_mv41']:
        fields['Only D in MV-41'] = ', '.join(beside['only_d_in_mv41'])
    if first['kind'] == 'role':
        fields['Person check'] = beside['person']
    return fields


def _dropped_fields(row, beside, failed_merges) -> dict:
    fields = {'Decided on': 'set 2' if beside['decided_on_set_2'] else 'set 1',
              'Figures': f'κ = {_fmt(beside["kappa"])}, share = {_fmt(beside["mean_share"], pct=True)}'}
    if beside['near_the_line']:
        fields['Near the line'] = ', '.join(beside['near_the_line'])
    if row['kind'] == 'role' and row['number'] in failed_merges:
        notes = []
        for m in failed_merges[row['number']]:
            others = [name for num, name in zip(m['roles'], m['names']) if num != row['number']]
            notes.append(f'with {", ".join(others)}: κ = {_fmt(m["figures"]["kappa"])}, '
                         f'share = {_fmt(m["figures"]["mean_share"], pct=True)} (failed)')
        fields['Merge tested'] = '; '.join(notes)
    if beside['only_d_in_mv41']:
        fields['Only D in MV-41'] = ', '.join(beside['only_d_in_mv41'])
    return fields


def _draft(work, result, sections, examples, longest_words, seed) -> tuple[dict, dict]:
    if result['roles']['number'] not in (2, 3):
        raise Refusal(f"refused: role reading ({result['roles']['number']}) goes to the planner first; no draft")
    one, two, stands, got = work.settled()
    rows = {(x['kind'], x['number']): x for x in result['candidates']}
    settled = {(kind, n): x['outcome'] for kind in ct.LIMITS for n, x in got[f'{kind}s'].items()}
    if {key: x['outcome'] for key, x in rows.items()} != settled or result['roles']['number'] != got['reading']:
        raise Refusal('refused: results.json is not what the stored labels come to')
    new = {(x['kind'], x['number']): x['new'] for x in work.revisions()['stand']} if stands else {}
    wording = lambda key: work.row(key) | new.get(key, {})
    merges = {m['into']: dict(m, set=got['role_set']) for m in result['roles']['merges'] if m['passes']}
    failed_merges = {}
    for m in result['roles']['merges']:
        if not m['passes']:
            for num in m['roles']:
                failed_merges.setdefault(num, []).append(m)
    person = {x['number']: x['state'] for x in (work.held('person.json') or {}).get('roles', [])}

    page = [('role', [i, *(k for k in merges.get(i, dict(roles=[]))['roles'] if k != i)]) for i in got['left']]
    page += [('mark', [j]) for j, x in got['marks'].items() if x['number'] == 3]
    hidden, views = _hidden(work), work.src.views
    fits = {key for key, _ in {row for its in work.src.sets.values() for row in ct.rows_of(its)}
            if key[0] not in hidden and section_words(views[key]) <= longest_words
            and all(sentence_spans(p) is not None for p in views[key]['paragraphs'])}
    if not fits:
        raise Refusal('refused: no section may be shown')
    sets = {1: one} | ({2: two} if two else {})
    given = {(kind, *its): _given(work, sets, kind, its, any((kind, n) in stands for n in its)) for kind, its in page}
    taken, picked = choose({c: [x for x in its if x[0] in fits] for c, its in given.items()},
                           {key: key[0] for key in fits}, sections, examples, seed)

    carried = {key: {} for key in taken}
    candidates, listed, without = [], [], []
    for c, places in given.items():
        kind, *numbers = c
        its = dict(kind=kind) | _joined([wording((kind, n)) for n in numbers])
        c_rows = [rows[kind, n] for n in numbers]
        merge = merges.get(numbers[0]) if kind == 'role' else None
        beside = _beside(c_rows, merge, person)
        if len(numbers) > 1:
            beside['joined_from'] = [rows[kind, n]['name'] for n in numbers]
        beside |= dict(examples=len(picked[c]), both_readers_gave=len(places))
        if not picked[c]:
            without.append(its | beside)
            continue
        candidates.append(its | dict(question=QUESTIONS[kind].format(name=its['name']),
                                     fields=_candidate_fields(c_rows, merge, beside)))
        listed.append(dict(kind=kind, name=its['name']) | beside)
        for key, i in picked[c]:
            at = carried[key].setdefault(i, {})
            if kind == 'role':
                at['role'] = its['name']
            else:
                at.setdefault('marks', []).append(its['name'])
    dropped, dropped_draft = [], []
    for key, x in rows.items():
        if x['outcome'] != ct.OUTCOMES[3]:
            continue
        b = _beside([x], None, person)
        entry = dict(kind=key[0], **_joined([wording(key)]), reason=x['reason'])
        dropped.append(entry | b)
        dropped_draft.append(entry | dict(fields=_dropped_fields(x, b, failed_merges)))
    draft = dict(candidates=candidates, not_shown=hidden,
                 sections=[_section(views[key], key, carried[key]) for key in taken])
    if dropped_draft:
        draft['dropped'] = dropped_draft
    return draft, dict(candidates=listed, dropped=dropped, without_example=without)


def draft(out, sections, examples, longest_words, seed, *, root=None, source=None, record_root=None) -> dict:
    """Write both files to OUT and return counts. The last three are MV-42's own places unless a test gives others."""
    out, source = Path(out), source or ct.OUT
    _root(out.resolve(), 'output directory')
    if any((out/name).exists() for name in (DRAFT, BESIDE)):
        raise Refusal('refused: a draft exists there; give a new folder')
    if min(sections, examples) < 1:
        raise Refusal('refused: at least one section and one example')
    if not (source/'results.json').is_file():
        raise Refusal('refused: MV-42 has no results.json yet')
    if not (ct.MV33/'freeze.json').is_file():
        raise Refusal("refused: the list of MV-33's sections is missing, so nothing can be kept away")
    plan, digest = ct._confirmed(root or ct.ROOT, source, record_root or ct.preregistration.DEFAULT_ROOT)
    work = ct._Work(source, plan, digest)
    arguments = dict(sections=sections, examples=examples, longest_words=longest_words, seed=seed)
    data, beside = _draft(work, work.held('results.json'), **arguments)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    ct.mt._publish(out/BESIDE, dict(row='MV-43, a draft', arguments=arguments,
                                    results_sha256=ct.mz.ec.sha256(source/'results.json')) | beside)
    ct.mt._publish(out/DRAFT, data)
    kinds, its = Counter(c['kind'] for c in data['candidates']), beside['candidates']
    return dict(candidates=len(its), roles=kinds['role'], marks=kinds['mark'], dropped=len(beside['dropped']),
                without_example=len(beside['without_example']),
                too_few_examples=sum(x['examples'] < examples for x in its), examples=sum(x['examples'] for x in its),
                sections=len(data['sections']), documents=len({s['document'] for s in data['sections']}),
                words=sum(section_words(s) for s in data['sections']))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--out', required=True, help='a private folder for the two files')
    for name, text in (('--sections', 'the most sections'), ('--examples', 'examples a candidate'),
                       ('--longest-words', 'the longest section'), ('--seed', 'of the draw')):
        p.add_argument(name, type=int, required=True, help=text)
    try:
        got = draft(**vars(p.parse_args(argv)))
    except Refusal as exc:
        p.exit(2, f'scheme draft refused: {exc}\n')
    print(json.dumps(got))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
