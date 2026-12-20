"""MV-134 (D-159): the eight roles in wording M and the mark ``states_own_conclusion``, read once more by two readers.

Caller: its own command line (unwired in product code by design; MV-135 reads the label table)::

    python -m experiments.d159_relabel freeze | verify-freeze                             (Step 1, no request)
    python -m experiments.d159_relabel ready                                              (Step 2, first)
    python -m experiments.d159_relabel read --reader gemma|qwen --model "$GQ_MODEL"       (Step 2)
    python -m experiments.d159_relabel score                                              (Step 2)
    python -m experiments.d159_relabel repair --reader gemma|qwen --model "$GQ_MODEL"     (only if the score names it)

Text: the sentences of MV-84's table (private) and of OOD-01's evaluation set (public, never for training). The prompts,
the reader, its journal and its repeats are MV-127's and MV-128's, imported and not changed. ``verdict`` says for each
label and part whether the reading holds; ``label_cell`` is MV-84's label rule. ``read`` and ``repair`` refuse until the
record and the decision that freezes the scheme stand on ``origin/main``. The marks ``epistemic_certainty`` and
``scope_or_limitation`` are open with the operator: nothing here reads them, and the table leaves them out.
LLM-built and provisional: no expert or operator judged a sentence. ``test_half`` is refused by document id.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from typing import NamedTuple

import numpy as np

from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d132_definition_round as d132
from experiments import d135_own_conclusion as d135
from experiments import moves_reader_budget as budget

REPO = d132.REPO
PREREG = REPO / 'experiments' / 'preregistration'


class At(NamedTuple):
    """Every file this row reads or writes."""
    out: Path
    record: Path
    mv84: Path
    ood: Path
    moves: Path
    mv84_record: Path
    ood_record: Path
    decisions: Path


PRODUCTION = At(out=d132.MOVES / 'mv134-r313', record=PREREG / 'd159_relabel.json', mv84=d132.MOVES / 'mv84-r313',
                ood=d132.OOD01, moves=d132.MOVES, mv84_record=PREREG / 'd112_pooled_5x_large_rehearsal.json',
                ood_record=PREREG / 'd116_public_ood_eval.json', decisions=REPO / 'docs' / 'decisions.md')
SCHEME_LINE = 'Scheme-Frozen: wording-M+states_own_conclusion'  # a whole line of the decision that freezes the scheme

MARK = d135.CANDIDATE
TASK = dict(role='M', mark=MARK)
PARTS = dict(discovery='sentence', public='index')  # part -> the name of the sentence's place in its stored table
STAGES = tuple(f'{part}-{label}' for part in PARTS for label in TASK)  # the order of reading
SCOPES = dict(discovery=('private',), public=('public', 'arxiv', 'gutenberg'))
MODELS = {who: f'{d135.CARD[who]}.{name}' for who, name in d132.READERS.items()}  # D-142: a reader stays on its card
KEPT = d132.SEVEN_MARKS
LEFT_OUT = ('boosted (epistemic_certainty)', 'scope_or_limitation')
SEED = dict(bootstrap=134001)
BARS = dict(answered=0.95, twice=0.95, same=0.90)  # the row's two, and D-143's between them
STATES = ('agreed', 'split', 'none')
# Mean seconds a request, the longer of the stored rounds: MV-127 for the role, MV-128 for the mark.
SECONDS = dict(gemma=dict(role=0.75, mark=0.35), qwen=dict(role=3.03, mark=1.47))


def _refuse(text: str) -> SystemExit:
    return SystemExit(f'refused: {text}')


# --- the wording --------------------------------------------------------------------------------------------------

def arms() -> dict[str, dict]:
    return {'M': d132.build_arms()['M']}


def mark_texts() -> dict[str, dict]:
    return {MARK: d135.OWN_CONCLUSION}


def wording_hashes() -> dict[str, str]:
    """The digests of both prompts on the invented section of MV-127 and MV-128; refused unless they are the stored ones."""
    now = {'arm M': d132.role_prompt('M', d135.VIEW, (0, 2), arms()),
           f'mark {MARK}': v3.build_mark_prompt(d135.VIEW, (0, 2), mark_texts()[MARK])}
    now = {k: d132._sha(x.encode()) for k, x in now.items()}
    for key, record in zip(now, (d132.DEFAULT_RECORD, d135.DEFAULT_RECORD), strict=True):
        if d132._load(record)['wording_sha256'][key] != now[key]:
            raise _refuse(f'the wording of {key} is not the one of {record.name}')
    return now


# --- the label rule (MV-84's) -------------------------------------------------------------------------------------

def label_cell(kind: str, a, b) -> dict:
    """A, B and the training target as MV-84's table has them: one label, two halves, or None (unsure or missing)."""
    return dict(A=a, B=b, soft=(cl.soft_role if kind == 'role' else cl.soft_mark)(a, b))


def state(cell: dict) -> str:
    return 'none' if cell['soft'] is None else 'agreed' if cell['A'] == cell['B'] else 'split'


def agreed(cell: dict):
    """The label that counts in an evaluation or a reported share, or None."""
    return cell['A'] if state(cell) == 'agreed' else None


def _answered(x) -> bool:
    return x is not None and x != 'unsure'


# --- the one rule on the reading ----------------------------------------------------------------------------------

def reading_counts(first: list, again: list) -> dict[str, int]:
    """One reader, one label, one part. ``again``: (place in ``first``, second answer). Unsure is no answer."""
    twice = [(first[i], x) for i, x in again if _answered(first[i]) and _answered(x)]
    return dict(sentences=len(first), answered=sum(map(_answered, first)), repeated=len(again), twice=len(twice),
                same=sum(a == b for a, b in twice))


def shares(c: dict) -> dict:
    """The counts with their shares. The repeat share is shown only where enough sentences have two answers (D-143)."""
    twice = c['twice'] / c['repeated'] if c['repeated'] else None
    enough = twice is not None and twice >= BARS['twice']
    return dict(**c, answered_share=c['answered'] / c['sentences'] if c['sentences'] else None, twice_share=twice,
                same_share=c['same'] / c['twice'] if enough else None)


def verdict(counts: dict[str, dict], repaired=()) -> dict:
    """Whether one label of one part is measured. Too few answers in either reader: not measured, no second reading,
    because it would fail in the same way (D-140 item 2). A reader that repeats too little reads this label of this part
    once more; after any repair, not measured (items 3 and 4)."""
    for who, c in counts.items():
        its = [c['same'], c['twice'], c['repeated']], [0, c['answered'], c['sentences']]
        if any(type(x) is not int or x < 0 for row in its for x in row) or any(row != sorted(row) for row in its):
            raise _refuse(f'impossible counts of {who}: {c}')
    got = {who: shares(c) for who, c in counts.items()}

    def below(*names):
        return [(who, name) for who, x in got.items() for name in names if x[name] is None or x[name] < BARS[name[:-6]]]
    few = below('answered_share', 'twice_share')
    low = [] if few else below('same_share')
    again = [who for who, _ in low] if not repaired else []
    return dict(status='repair' if again else 'not_measured' if few or low else 'measured',
                causes=[f'{name} of {who} is below {BARS[name[:-6]]}' for who, name in few + low], repair=again)


# --- the figures beside, deciding nothing -------------------------------------------------------------------------

def targets(cells: list[dict]) -> dict:
    """How many sentences have one label, a split target, or none."""
    n = Counter(map(state, cells))
    return {k: dict(sentences=n[k], share=n[k] / len(cells) if cells else None) for k in STATES}


def role_change(old: list[dict], new: list[dict]) -> dict:
    """Stored roles against new ones. Gained: no agreed role before and one now; lost: the other way round."""
    pairs = [(agreed(a), agreed(b)) for a, b in zip(old, new, strict=True)]
    states = Counter((state(a), state(b)) for a, b in zip(old, new))
    both = Counter(p for p in pairs if None not in p)
    same, names = sum(n for (a, b), n in both.items() if a == b), sorted({x for p in pairs for x in p if x is not None})
    total = sum(both.values())
    return dict(sentences=len(pairs), agreed_in_both=total, same=same, changed=total - same,
                changed_share=(total - same) / total if total else None,
                gained=sum(a is None and b is not None for a, b in pairs),
                lost=sum(b is None and a is not None for a, b in pairs),
                from_to={a: {b: both[a, b] for b in names if both[a, b]} for a in names if any(x == a for x, _ in both)},
                by_role={r: dict(before=sum(a == r for a, _ in pairs), after=sum(b == r for _, b in pairs),
                                 gained=sum(a is None and b == r for a, b in pairs),
                                 lost=sum(b is None and a == r for a, b in pairs)) for r in names},
                states={a: {b: states[a, b] for b in STATES} for a in STATES})


def mark_figures(cells: list[dict]) -> dict:
    """The share of yes of each reader among its own answers, and how the two fall together."""
    said = {who: [c[k] for c in cells if _answered(c[k])] for who, k in zip(d132.READERS, 'AB', strict=True)}
    both = Counter((c['A'], c['B']) for c in cells if state(c) != 'none')
    return dict(yes={who: dict(answered=len(x), yes=x.count('yes'), share=x.count('yes') / len(x) if x else None)
                     for who, x in said.items()},
                both_yes=both['yes', 'yes'], only_gemma_yes=both['yes', 'no'], only_qwen_yes=both['no', 'yes'],
                both_no=both['no', 'no'])


def overlap(roles: list[dict], marks: list[dict]) -> dict:
    """The agreed mark over the agreed roles, on the sentences with an agreed mark."""
    its = [(agreed(r), agreed(m)) for r, m in zip(roles, marks, strict=True) if agreed(m) is not None]
    per, yes = Counter(r for r, _ in its), Counter(r for r, m in its if m == 'yes')
    total = sum(yes.values())

    def of_yes(r):
        return yes[r] / total if total else None
    return dict(agreed_yes=total, sentences=len(its),
                by_role={r: dict(sentences=per[r], yes=yes[r], share_of_the_role=yes[r] / per[r] if per[r] else None,
                                 share_of_the_yes=of_yes(r)) for r in d132.NAMES},
                no_agreed_role=dict(sentences=per[None], yes=yes[None], share_of_the_yes=of_yes(None)))


def agreement(docs, sources, cells: list[dict], kind: str, keep, *, draws: int) -> dict:
    """Kappa of the two readers over the sentences both answered, whole documents drawn again inside each source, over all
    labels and for each role against the rest. An interval covers the draws that have a kappa; the others are counted."""
    code = {x: k for k, x in enumerate(d132.NAMES if kind == 'role' else ('no', 'yes'))}
    pair = tuple(np.array([code.get(c[k], -1) for c in cells], dtype=int) for k in 'AB')
    sample = d132.Sample(docs, sources, {'x': pair})
    per_doc = sample.confusion('x', keep)
    point = d132.kappas(per_doc.sum(0))
    boot = d132.kappas((sample.weights(draws, SEED['bootstrap']) @ per_doc.reshape(len(per_doc), 81)).reshape(-1, 9, 9))

    def shown(value, series):
        return dict(kappa=d132._num(value), ci95=d132._ci(series), draws_without_kappa=int((~np.isfinite(series)).sum()))
    out = dict(sentences=int(per_doc.sum()), **shown(point[0], boot[0]))
    if kind == 'role':
        out['by_label'] = {name: shown(point[1][k], boot[1][:, k]) for k, name in enumerate(d132.NAMES)}
    return out


# --- the sentences and the jobs -----------------------------------------------------------------------------------

def _table(at: At, part: str) -> list[dict]:
    return d132.load_rows((at.mv84 if part == 'discovery' else at.ood) / 'table_compat.jsonl')


def _sections(at: At, part: str) -> list[dict]:
    return d132.load_rows(at.mv84 / 'sections_compat.jsonl' if part == 'discovery' else at.ood / 'sections.jsonl')


def part_rows(table: list[dict], sections: list[dict], place: str) -> list[dict]:
    """One row of MV-127's form for each unbroken stretch of stored sentences, in the order of the table."""
    by, runs, seen = {(s['doc'], s['section']): s for s in sections}, [], set()
    for r in table:
        key, i = (r['doc'], r['section']), r[place]
        if key not in by:
            raise _refuse('a stored sentence names a section that is not there')
        if not 0 <= i < len(d132._frames(by[key])):
            raise _refuse('a stored sentence lies outside its section')
        if (key, i) in seen:
            raise _refuse('a stored sentence stands twice in its table')
        seen.add((key, i))
        if runs and runs[-1][0] == key and runs[-1][2] == i:
            runs[-1][2] = i + 1
        else:
            runs.append([key, i, i + 1])
    return [d132._row(by[key], (a, b), by[key].get('source', 'private')) for key, a, b in runs]


def build_jobs(stage: str, rows: list[dict]) -> list[dict]:
    """MV-127's requests of arm M: its chunks of ten in the order of the rows, then its seeded tenth once more. The mark is
    asked on the same chunks. Both readers get the same list, and a repair reading the whole list of its stage."""
    task = TASK[stage.split('-')[1]]
    return [dict(j, task=task, job_key=f"{j['stage']}:{j['unit']}:{task}")
            for j in d132.build_jobs('round1', rows) if j['task'] == 'M']


# --- Step 2: the readers ------------------------------------------------------------------------------------------

def _main_bytes(path: Path) -> bytes | None:
    """The file as it stands on ``origin/main``, as last fetched."""
    got = subprocess.run(['git', 'show', f'origin/main:./{Path(path).name}'], cwd=Path(path).parent, capture_output=True)
    return got.stdout if got.returncode == 0 else None


def gate(at: At = PRODUCTION) -> dict[str, bool]:
    """The two conditions of Step 2: the record is merged as it stands here, and a decision holds the one exact line."""
    record, text = _main_bytes(at.record), _main_bytes(at.decisions)
    return dict(record_on_main=record is not None and record == Path(at.record).read_bytes(),
                scheme_frozen=text is not None and SCHEME_LINE in text.decode('utf-8').split('\n'))


def _open(at: At, reader: str, model: str) -> None:
    """Everything that must hold before a request."""
    now = gate(at)
    if not now['record_on_main']:
        raise _refuse('the run record does not stand on origin/main as it stands here (fetch first, if it was just merged)')
    if not now['scheme_frozen']:
        raise _refuse(f'no decision on origin/main holds the line "{SCHEME_LINE}"')
    verify_freeze(at)
    if model != MODELS[reader]:
        raise _refuse(f'{model!r} is not {MODELS[reader]}; a reader is claimed on its named card and stays on it (D-142)')
    _check_models(at, reader)


def _reader():
    """A private copy of MV-127's module that reads our stages with its own journal, attempts, parts and checks."""
    m = budget._private_module(d132)
    m.STAGE_FILE = {f'{s}{end}': f"{s.split('-')[0]}.jsonl" for s in STAGES for end in ('', '-repair')}
    m.MARK_TASKS, m.mark_texts = (MARK,), mark_texts
    m.build_jobs = lambda stage, rows, best=None: build_jobs(stage, rows)
    return m


def _headers(at: At, reader: str) -> list[dict]:
    return [h for p in sorted((at.out / 'run').glob(f'*-{reader}.jsonl')) for h in d132.load_journal(p)[1]]


def _check_models(at: At, reader: str) -> None:
    for p in sorted((at.out / 'run').glob(f'*-{reader}.jsonl')):
        jobs, heads = d132.load_journal(p)
        if {r['model'] for r in (*jobs.values(), *heads)} - {MODELS[reader]}:
            raise _refuse(f'{p.name} names another model than {MODELS[reader]} (D-142)')


def read(at: At, reader: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """Every open request of one reader under one lease. The same command resumes a reading that was stopped."""
    _open(at, reader, model)
    m = _reader()
    return [m.read_stage(at.out, s, reader, model, arms(), client=client, pause=pause) for s in STAGES]


def _to_repair(at: At) -> dict[str, list[str]]:
    path = at.out / 'needs-repair.json'
    return d132._load(path)['repair'] if path.is_file() else {}


def repair(at: At, reader: str, model: str, *, client=None, pause: float = 2.0) -> list[dict]:
    """The one repair reading: every request of the labels the score named for this reader, into new files."""
    _open(at, reader, model)
    its = [f'{s}-repair' for s, who in _to_repair(at).items() if reader in who]
    if not its:
        raise _refuse(f'no score names the repeat share of {reader} as the cause')
    if all(len(d132.load_journal(d132._journal_path(at.out, s, reader))[0])
           == len(build_jobs(s, d132.load_rows(at.out / f"{s.split('-')[0]}.jsonl"))) for s in its):
        raise _refuse(f'{reader} has had its one repair reading')
    m = _reader()
    return [m.read_stage(at.out, s, reader, model, arms(), client=client, pause=pause) for s in its]


# --- Step 2: the score --------------------------------------------------------------------------------------------

def load_answers(m, at: At, stage: str, reader: str, rows: list[dict]) -> tuple[list, list]:
    """(first answers in the order of the sentences, second answers with their place). Refused unless the journal is whole
    and fits the job list."""
    first, again, start, label = [], [], {}, stage.split('-')[1]
    for job, rec in m._read_jobs(at.out, stage, reader, rows):
        if any(rec.get(k) != x for k, x in job.items()) or len(rec['labels']) != job['chunk'][1] - job['chunk'][0]:
            raise _refuse(f'a record of {stage}-{reader}.jsonl does not fit the job list')
        said = [None if x is None else d132.NAMES[x] if label == 'role' else x for x in rec['labels']]
        if job['stage'] == 'first':
            start[job['unit']] = len(first)
            first += said
        else:
            again += [(start[job['unit']] + i, x) for i, x in enumerate(said)]
    return first, again


def kept_marks(row: dict) -> dict[str, dict]:
    """The seven kept marks of a stored row, in its order. OOD-01's table has no target, so the rule adds it there."""
    return {m: dict(c) if 'soft' in c else label_cell('mark', c['A'], c['B']) for m, c in row['marks'].items() if m in KEPT}


def _kept_digest(keyed) -> str:
    """Over (document, section, sentence, its kept marks), so that a moved or changed cell shows."""
    return d132._sha(d132._json_bytes([[*key, marks] for key, marks in keyed]))


def _stored_digest(table: list[dict], place: str) -> str:
    return _kept_digest(((r['doc'], r['section'], r[place]), {m: dict(r['marks'][m]) | dict(
        soft=cl.soft_mark(r['marks'][m]['A'], r['marks'][m]['B'])) for m in r['marks'] if m in KEPT}) for r in table)


def new_table(table: list[dict], part: str, new: dict[str, list[dict]], sources: list[str]) -> list[dict]:
    """The label table. A label that is not measured has no column. Discovery rows keep every other field of MV-84's. Public
    rows can train nothing: MV-84's recipe drops a row that neither counts nor tops up, and refuses one without a fold."""
    out = []
    for k, r in enumerate(table):
        if part == 'discovery':
            row = {f: x for f, x in r.items() if f not in ('role', 'marks')}
        else:
            row = dict(doc=r['doc'], section=r['section'], sentence=r[PARTS[part]], area=r['domain'], source=sources[k],
                       use='main', counts=False, top_up=[], fold=None, training='never')
        if 'role' in new:
            row['role'] = new['role'][k]
        row['marks'] = kept_marks(r) | ({MARK: new['mark'][k]} if 'mark' in new else {})
        out.append(row)
    return out


def figures(table: list[dict], sources: list[str], new: dict[str, list[dict]], scope: str, draws: int) -> dict:
    """Every figure of one scope for the labels that are measured. Counts and shares, no text and no document."""
    keep = np.array([scope in ('private', 'public', s) for s in sources])
    mine = {label: [c for c, k in zip(cells, keep) if k] for label, cells in new.items()}
    docs, out = [r['doc'] for r in table], {}
    for label, cells in new.items():
        out[label] = agreement(docs, sources, cells, label, keep, draws=draws)
        out[f'{label}_targets'] = targets(mine[label])
    if 'role' in new:
        out['role_change'] = role_change([label_cell('role', r['role']['A'], r['role']['B'])
                                          for r, k in zip(table, keep) if k], mine['role'])
    if 'mark' in new:
        out['mark_yes'] = mark_figures(mine['mark'])
    if len(new) == 2:
        out['overlap'] = overlap(mine['role'], mine['mark'])
    return out


def score(at: At = PRODUCTION, *, draws: int = d132.DRAWS) -> dict:
    """The bars first, for each label and part. If a repair is due, only the shares of the readings are stored, under a name
    of their own, and nothing about agreement. Otherwise the tables and the result, once."""
    verify_freeze(at)
    for who in MODELS:
        _check_models(at, who)
    m, named = _reader(), _to_repair(at)
    rows = {part: d132.load_rows(at.out / f'{part}.jsonl') for part in PARTS}
    said, labels = {}, {}
    for stage in STAGES:
        part, repaired = stage.split('-')[0], named.get(stage, [])
        said[stage] = {who: load_answers(m, at, f'{stage}-repair' if who in repaired else stage, who, rows[part])
                       for who in MODELS}
        counts = {who: reading_counts(*x) for who, x in said[stage].items()}
        labels[stage] = dict(**verdict(counts, repaired), repaired=repaired, readers={w: shares(c) for w, c in counts.items()})
    due = {stage: x['repair'] for stage, x in labels.items() if x['repair']}
    head = dict(row='MV-134', basis='Two local language models; no expert or operator judgment.',
                status='repair' if due else 'done', labels=labels, models=MODELS)
    if due:
        result = dict(head, repair=due)
        d132.put(at.out / 'needs-repair.json', d132._json_bytes(result))
        return result

    record, shown, files = d132._load(at.record), {}, {}
    for part, place in PARTS.items():
        table = _table(at, part)
        sources = [r['source'] for r in rows[part] for _ in range(*r['stretch'])]
        new = {label: [label_cell(label, a, b) for a, b in zip(*(said[f'{part}-{label}'][w][0] for w in MODELS), strict=True)]
               for label in TASK if labels[f'{part}-{label}']['status'] == 'measured'}
        data = d132.row_bytes(new_table(table, part, new, sources))
        back = [json.loads(x) for x in data.decode('utf-8').splitlines()]
        if _kept_digest(((r['doc'], r['section'], r['sentence']), {m: c for m, c in r['marks'].items() if m != MARK})
                        for r in back) != record['kept_marks_sha256'][part]:
            raise _refuse('the kept marks differ from the stored ones')
        files[f'table-{part}.jsonl'] = data
        shown |= {scope: figures(table, sources, new, scope, draws) for scope in SCOPES[part]}
    result = dict(head, left_out=list(LEFT_OUT), figures=shown, tables={n: d132.put(at.out / n, x) for n, x in files.items()})
    d132.put(at.out / 'results.json', d132._json_bytes(result))
    return json.loads(json.dumps(result))


# --- Step 1: the freeze -------------------------------------------------------------------------------------------

_CODE = ('card_rule', 'candidate_test', 'closed_labelling', 'd159_relabel', 'epistemic_frame', 'epistemic_probe_vs_direction', 'membership',
         'moves_inventory', 'zone_reader_local')


def code_hashes() -> dict[str, str]:
    """Everything MV-127 and MV-128 pin, this file, and the other files whose functions or texts run here."""
    return {**d135.code_hashes(), **{f'experiments/{n}.py': d132._sha((REPO / f'experiments/{n}.py').read_bytes())
                                     for n in _CODE}}


def _inputs(at: At) -> dict[str, Path]:
    return {'mv84/table_compat.jsonl': at.mv84 / 'table_compat.jsonl', 'mv84/sections_compat.jsonl': at.mv84 / 'sections_compat.jsonl',
            'ood01/table_compat.jsonl': at.ood / 'table_compat.jsonl', 'ood01/sections.jsonl': at.ood / 'sections.jsonl',
            'record/' + at.mv84_record.name: at.mv84_record, 'record/' + at.ood_record.name: at.ood_record,
            'record/' + d132.DEFAULT_RECORD.name: d132.DEFAULT_RECORD, 'record/' + d135.DEFAULT_RECORD.name: d135.DEFAULT_RECORD}


def _wording_bytes() -> bytes:
    return d132._json_bytes({'arm M': arms()['M'], f'mark {MARK}': mark_texts()[MARK]})


def _frozen(rows: dict[str, list[dict]], tables: dict[str, list[dict]]) -> dict:
    """What ``verify-freeze`` computes again from the code, the stored tables and the private files."""
    jobs = {s: build_jobs(s, rows[s.split('-')[0]]) for s in STAGES}
    first = {s: [j['chunk'][1] - j['chunk'][0] for j in its if j['stage'] == 'first'] for s, its in jobs.items()}
    return {
        'bars': BARS, 'seeds': {**SEED, 'repeat (MV-127)': d132.SEED['again']}, 'bootstrap_draws': d132.DRAWS,
        'readers': MODELS, 'scheme_line': SCHEME_LINE, 'stages': list(STAGES), 'left_out': list(LEFT_OUT),
        'decoding': dict(temperature=0, max_tokens=d132.MAX_TOKENS, attempts=d132.ATTEMPTS, chunk=d132.CHUNK),
        'population': {part: dict(documents=len({r['doc'] for r in its}), sections=len({(r['doc'], r['section']) for r in its}),
                                  stretches=len(its), sentences=sum(r['stretch'][1] - r['stretch'][0] for r in its),
                                  by_source=d132._count(its)) for part, its in rows.items()},
        'jobs_a_reader': {s: dict(first=len(first[s]), again=len(its) - len(first[s]), sentences_read_twice=sum(
            j['chunk'][1] - j['chunk'][0] for j in its if j['stage'] == 'again')) for s, its in jobs.items()},
        'jobs_sha256': {s: d132._sha(d132._json_bytes(its)) for s, its in jobs.items()},
        'kept_marks_sha256': {part: _stored_digest(tables[part], place) for part, place in PARTS.items()},
        'stored_role_targets': {part: {k: x['sentences'] for k, x in targets([label_cell('role', r['role']['A'], r['role']['B'])
                                                                              for r in its]).items()}
                                for part, its in tables.items()},
        'wording_sha256': wording_hashes(), 'code_sha256': code_hashes()}


def _prompt_bytes(rows: list[dict], stage: str) -> list[int]:
    texts, mark = arms(), mark_texts()[MARK]
    return [len((d132.role_prompt('M', rows[j['row']], j['chunk'], texts) if j['task'] == 'M' else
                 v3.build_mark_prompt(rows[j['row']], tuple(j['chunk']), mark)).encode('utf-8'))
            for j in build_jobs(stage, rows) if j['stage'] == 'first']


def freeze(at: At = PRODUCTION) -> dict:
    """Write the private files once and the tracked record. No request, no label, no text in the record."""
    if (at.out / 'run').exists():
        raise _refuse('a run exists; the freeze comes before it')
    inputs = {name: d132._sha(p.read_bytes()) for name, p in _inputs(at).items()}
    held = {**{f'mv84/{n}': x for n, x in d132._load(at.mv84_record)['artifacts_sha256'].items()},
            **{f'ood01/{n}': x for n, x in d132._load(at.ood_record)['pool_sha256'].items()}}
    for name, x in inputs.items():
        if held.get(name, x) != x:
            raise _refuse(f'{name} differs from the record of its own row')
    tables = {part: _table(at, part) for part in PARTS}  # ids and labels, no text
    docs = {part: {r['doc'] for r in its} for part, its in tables.items()}
    if docs['discovery'] & docs['public']:
        raise _refuse('a document stands in both parts')
    isolation = d132.check_isolation(at.moves, docs['discovery'] | docs['public'])  # before any text is opened
    for r in tables['discovery']:
        if any(label_cell(k, c['A'], c['B']) != c for k, c in (('role', r['role']), *(('mark', c) for c in r['marks'].values()))):
            raise _refuse("a stored target of MV-84 does not follow the row's label rule")
    rows = {part: part_rows(tables[part], _sections(at, part), place) for part, place in PARTS.items()}
    files = {**{f'{part}.jsonl': d132.row_bytes(its) for part, its in rows.items()}, 'wording.json': _wording_bytes()}
    sha = {name: d132.put(at.out / name, data) for name, data in files.items()}
    frozen = _frozen(rows, tables)
    sizes = {s: _prompt_bytes(rows[s.split('-')[0]], s) for s in STAGES}
    minutes = {who: round(sum((x['first'] + x['again']) * sec[s.split('-')[1]] for s, x in frozen['jobs_a_reader'].items()) / 60)
               for who, sec in SECONDS.items()}
    obj = {
        'status': 'frozen', 'row': 'MV-134', 'decision': 'D-159', 'gate': 'd159_relabel', 'provisional': True,
        'not_a_gate_pass': True, 'basis': 'LLM-built wording and rules; no expert or operator judgment.',
        'requests_sent': 0, 'gpu_used': False, 'cloud_spend_usd': 0.0, 'step2_run': False,
        'requests_note': 'None about a sentence of this row. On 2026-12-20 tests run against deliberate faults in this module '
                         'reached both live readers with invented test sentences and without a lease; see the document.',
        'step2_precondition': 'An independent D-034 audit of this freeze is recorded as passed, this record stands on '
                              'origin/main, and a decision on origin/main holds the scheme line. The code checks the last two.',
        'label_rule': 'Both readers the same: the label. They differ: a training target split 0.5/0.5, in no evaluation and no '
                      'reported share. Unsure or missing: no target.',
        'letters': 'In the new columns A is Gemma and B is Qwen. The kept marks keep the letters of their table, where A is '
                   'Gemma in MV-64, MV-67 and OOD-01 and Qwen in MV-73 and MV-78. No target depends on the letters.',
        'ends': {'measured': 'Both readers meet all three bars for this label in this part.',
                 'repair': 'Enough answers, but a reader repeats less than 90 %: it reads this label of this part once more.',
                 'not_measured': 'Too few answers, or still below a bar after the one repair: the table has no such column.'},
        'interrupted_reading': 'The same command resumes. Answered requests are kept, a line cut by a kill is asked again, and '
                               'the score refuses until every request has its record.',
        'request_order': 'The four stages in their order; in each the first pass in the order of the stored table, then the '
                         'tenth of the requests that MV-127\'s seed draws, once more.',
        'isolation': isolation, 'largest_prompt_bytes': {s: max(x) for s, x in sizes.items()},
        'mean_prompt_bytes': {s: round(sum(x) / len(x)) for s, x in sizes.items()},
        'seconds_a_request': SECONDS, 'estimated_minutes': minutes, 'step2_commands': step2_commands(minutes),
        'inputs_sha256': inputs, 'sha256': sha, **frozen}
    data = d132._json_bytes(obj)
    at.record.parent.mkdir(parents=True, exist_ok=True)
    at.record.write_bytes(data)
    return dict(record_sha256=d132._sha(data), **{k: obj[k] for k in (
        'sha256', 'population', 'jobs_a_reader', 'stored_role_targets', 'largest_prompt_bytes', 'mean_prompt_bytes',
        'estimated_minutes', 'isolation')})


def verify_freeze(at: At = PRODUCTION) -> dict:
    """Compute every hash, the jobs, the rules and the isolation again; refuse on any difference."""
    held = d132._load(at.record)
    for name, path in {**{n: at.out / n for n in held['sha256']}, **{n: _inputs(at)[n] for n in held['inputs_sha256']}}.items():
        want = {**held['sha256'], **held['inputs_sha256']}[name]
        if not path.is_file() or d132._sha(path.read_bytes()) != want:
            raise _refuse(f'{name} is missing or differs from the record')
    if set(held['inputs_sha256']) != set(_inputs(at)) or held['sha256'].get('wording.json') != d132._sha(_wording_bytes()):
        raise _refuse('the list of pinned files or the wording differs from the record')
    code = code_hashes()
    changed = sorted(k for k in {*code, *held['code_sha256']} if code.get(k) != held['code_sha256'].get(k))
    if changed:
        raise _refuse(f'{changed} differ from the record')
    tables = {part: _table(at, part) for part in PARTS}
    isolation = d132.check_isolation(at.moves, {r['doc'] for its in tables.values() for r in its})
    now = json.loads(json.dumps(_frozen({part: d132.load_rows(at.out / f'{part}.jsonl') for part in PARTS}, tables)))
    changed = [k for k in now if now[k] != held.get(k)]
    if changed:
        raise _refuse(f'{changed} differ from the record')
    return dict(ok=True, record_sha256=d132._sha(at.record.read_bytes()), files=len(held['sha256']),
                inputs=len(held['inputs_sha256']), code_files=len(code), isolation=isolation)


# --- the commands -------------------------------------------------------------------------------------------------

def step2_commands(minutes: dict | None = None) -> dict[str, str]:
    """Every command of Step 2 in its order. The two readers hold one lease each, on two cards, and run side by side."""
    minutes = minutes or dict.fromkeys(MODELS, 60)
    gq, run = '/work/gpuqueue/bin/gq run', '/work/embed-write/.venv/bin/python -m experiments.d159_relabel'

    def env(n):
        return f'PYTHONPATH=. OPENBLAS_NUM_THREADS={n} OMP_NUM_THREADS={n} MKL_NUM_THREADS={n}'

    def ask(what, who):  # the stored seconds, 30 % more, and ten minutes for the load
        return (f'{gq} -c llm={MODELS[who]} -e {int(minutes[who] * 1.3) + 10}m -n "embed-write MV-134 {what} {who}" -- bash -c '
                f'\'{env(1)} {run} {what} --reader {who} --model "$GQ_MODEL"\'')
    total = f'{gq} -c cpu:2 -e 10m -n "embed-write MV-134 score" -- env {env(2)} {run} score'
    return {'ready': f'git fetch -q origin main && PYTHONPATH=. {run} ready',
            'verify': f'{gq} -c cpu:1 -e 3m -n "embed-write MV-134 verify" -- env {env(1)} {run} verify-freeze',
            **{f'read_{who}': ask('read', who) for who in MODELS}, 'score': total,
            **{f'repair_{who}': ask('repair', who) for who in MODELS}, 'score_after_repair': total,
            **{f'unload_{who}': _UNLOAD.replace('<row/lane>', f'embed-write MV-134 {who}').replace('<model id>', model)
               for who, model in MODELS.items()}}


# The unload command of AGENTS.md (D-089), word for word.
_UNLOAD = r"""/work/gpuqueue/bin/gq run -c llm=<model id> -e 1m -n "<row/lane> unload" -- bash -c '
  n=$(/work/gpuqueue/bin/gq status | grep -cF "llm=$1")
  [ "$n" = 1 ] || { echo "left loaded: $n leases name $1"; exit 0; }
  . /work/gpuqueue/.env
  printf "header = \"Authorization: Bearer %s\"\n" "$LLAMASWAP_API_KEY" |
    curl -fsS -m 60 -K - -X POST "$LLAMASWAP_URL/api/models/unload/$1"' _ <model id>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'ready', 'read', 'repair', 'score'):
        p = sub.add_parser(name)
        for field, default in PRODUCTION._asdict().items():
            p.add_argument(f"--{field.replace('_', '-')}", type=Path, default=default)
        if name in ('read', 'repair'):
            p.add_argument('--reader', choices=list(MODELS), required=True)
            p.add_argument('--model', required=True)
    a = ap.parse_args(argv)
    at = At(*(getattr(a, f) for f in At._fields))
    if a.command in ('read', 'repair'):
        got = {'read': read, 'repair': repair}[a.command](at, a.reader, a.model)
    else:
        got = {'freeze': freeze, 'verify-freeze': verify_freeze, 'ready': gate, 'score': score}[a.command](at)
    print(json.dumps(got, indent=2, ensure_ascii=False))
    return 0 if a.command != 'ready' or all(got.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
