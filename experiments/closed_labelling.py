"""MV-57: the tool for MV-44's closed labelling: two readers label every sentence of the given sections under a given
scheme, and a report says which of D-093 C's mechanical gates hold.

Caller: its own command line, unwired by design until MV-44's lane runs it. It decides nothing: the scheme, the
sections, the readers and every gate's number come in as files, and a missing one is refused::

    python -m experiments.closed_labelling plan --scheme FILE --config FILE --sections FILE --out DIR   # sends nothing
    python -m experiments.closed_labelling label {A,B} --out DIR     # the same command goes on where it stopped
    python -m experiments.closed_labelling report --out DIR          # the table, the gates, the audit sample

The forms of the files stand in ``docs/discovery/closed-labelling-tool-r313.md``, the table's in row MV-57. ``plan``
stores the hashes of the three files and of the code, and the later stages refuse if one has changed, so the gates'
numbers are fixed before the first label. A cloud reader gets nothing before the hash of ``plan.json`` stands in a
record on ``origin/main``. A local one, behind the gateway, gets nothing without the lane's own granted ``gq`` lease on
its model, looked at before every request: MV-40's client and rules (D-069, D-089), through a private instance of
``open_labels.py``, whose file is unchanged too, with D-103's reading of a card. The lane unloads, not this module.

Prompts, replies, journal, money and the rule on the ``model`` field are MV-42's, through a private instance of
``candidate_test.py``, whose file is unchanged. Two things differ: the scheme's examples stand in the prompt, and no
request crosses two sections, of marks either. A line of the sections may name a stretch of its section: the prompts
still show the whole section, and only the stretch is asked, counted, put in the table and drawn.

Everything in DIR is private: it holds names, document ids and, in the audit sample, text. What is printed names no
category, document or text. Memory: the text of one section at a time; of every sentence its labels, of every request
its journal line.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from experiments import candidate_test
from experiments import card_rule
from experiments import move_reports as mr
from experiments import moves_reader_budget as budget
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import open_labels as ol
from experiments import trial_provider as tp
from experiments import zone_reader_local as zrl
from service.network_guard import NetworkGuardError, NetworkPolicy, check_url

REPO = Path(__file__).resolve().parents[1]
KEYS = ('A', 'B')  # the two readers, in the order of the config
USES = ('main', 'top-up')
LOOPBACK, LOCAL = 'loopback', 'local'
NO_KEY = 'no-credential-on-loopback'

_own = budget._private_module(candidate_test)
_own.READERS, _own.PAID = {key: key for key in KEYS}, None  # both are capped here, each by its own price
Labels, OTHER = _own.Labels, _own.OTHER


# --- the files that come in ---------------------------------------------------------------------------------------

def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0


def _share(x):
    return _number(x) and x <= 1


def _above(x):
    return _number(x) and x > 0


def _count(x):
    return isinstance(x, int) and not isinstance(x, bool) and x > 0


def _seed(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _flag(x):
    return isinstance(x, bool)


def _list(x):
    return isinstance(x, list)


EXAMPLE = dict(text=_text, doc=_text, section=_text)
CATEGORY = dict(name=_text, definition=_text, test=_text, examples=_list)
MARK = CATEGORY | dict(no=_text, yes_line=_flag)  # ``yes_line``: MV-42's line with the definition above the no line
SCHEME = dict(other=_text, examples_line=_flag, roles=_list, marks=_list)  # ``examples_line``: whether MV-42's stands
READER = dict(provider=_text, model=_text, timeout=_count, max_tokens=_count, roles_a_request=_count,
              marks_a_request=_count, tokens_per_byte=_above)  # and ``base_url``, ``price``, ``cap_usd``, each or null
PRICE = dict(input_per_million=_above, output_per_million=_above)
GATES = dict(kappa=dict(least=_number), soft=dict(most_without=_share),
             relabel=dict(share=_share, least=_share, seed=_seed),
             examples=dict(least=_count, documents=_count, areas=_count, seed=_seed),
             folds=dict(number=lambda x: _count(x) and x > 1, seed=_seed), audit=dict(number=_count, seed=_seed))


def _need(value, fields, where):
    if not isinstance(value, dict):
        raise SystemExit(f'refused: {where} is missing or malformed')
    for name, sound in fields.items():
        if not sound(value.get(name)):
            raise SystemExit(f'refused: {where}: {name} is missing or malformed')
    return value


def check_scheme(scheme):
    """Refuse a scheme with a gap; categories are named by their place, so that no message gives a name."""
    _need(scheme, SCHEME, 'the scheme')
    if not scheme['roles']:
        raise SystemExit('refused: the scheme: roles is empty')
    for kind, fields in (('roles', CATEGORY), ('marks', MARK)):
        for i, x in enumerate(scheme[kind], 1):
            its = _need(x, fields, f'{kind} {i}')['examples']
            if len(its) not in (2, 3):
                raise SystemExit(f'refused: {kind} {i} needs 2 to 3 examples')
            for k, e in enumerate(its, 1):
                _need(e, EXAMPLE, f'{kind} {i}: example {k}')
    _own.renamed([r['name'] for r in scheme['roles']])  # stops on a name without a letter and on *other*
    forms = [_own.form(x['name']) for kind in ('roles', 'marks') for x in scheme[kind]]
    if '' in forms or len(set(forms)) < len(forms):
        raise SystemExit('refused: a name is doubled, or holds no letter or digit')
    if any(x in json.dumps(scheme) for x in ('{items}', '{inventory}')):
        raise SystemExit('refused: the scheme holds a placeholder of the prompt')
    return scheme


def check_config(config):
    _need(config, dict(readers=_list, gates=lambda x: isinstance(x, dict)), 'the config')
    readers = config['readers']
    if len(readers) != len(KEYS):
        raise SystemExit('refused: the config names two readers')
    for i, x in enumerate(readers, 1):
        where = f'reader {i}'
        _need(x, READER, where)
        if x['provider'] not in (LOOPBACK, LOCAL, *tp.PROVIDERS):
            raise SystemExit(f'refused: {where}: unknown provider')
        if x['provider'] == LOOPBACK:
            try:
                check_url(x.get('base_url'), NetworkPolicy())
            except NetworkGuardError:
                raise SystemExit(f'refused: {where}: its base_url is not on loopback') from None
        elif x.get('base_url') is not None:
            raise SystemExit(f'refused: {where}: a cloud provider and the gateway have their own address')
        if x['provider'] == LOCAL:
            try:
                zrl.check_alias(x['model'])
            except SystemExit:
                raise SystemExit(f'refused: {where}: a local model is an alias on card c0, no split one') from None
        if x.get('price') is None and x['provider'] == 'deepseek':
            raise SystemExit(f'refused: {where}: this provider needs a price and a cap (D-094)')
        if x.get('price') is not None:
            _need(x['price'], PRICE, f'{where}: price')
        if (x.get('price') is None) != (x.get('cap_usd') is None) or not _number(x.get('cap_usd') or 0):
            raise SystemExit(f'refused: {where}: a price and a cap go together')
    if readers[0]['model'] == readers[1]['model']:
        raise SystemExit('refused: both readers are the same model')
    for gate, fields in GATES.items():
        _need(config['gates'].get(gate), fields, f'gate {gate}')
    return config


def _once(name):
    """A hook for ``json`` that refuses a field given twice."""
    def once(pairs):
        if len({k for k, _ in pairs}) < len(pairs):
            raise SystemExit(f'refused: {name} has a field twice in one object')
        return dict(pairs)
    return once


def _stretch(x, n):
    return isinstance(x, list) and len(x) == 2 and all(type(k) is int for k in x) and 0 <= x[0] < x[1] <= n


class Sections:
    """The file of sections, one JSON object a line. Holds where each begins, its ``spans`` (the places of its sentences
    that are labelled, half-open: its stretch, or all), and one text."""
    def __init__(self, path, scheme):
        self.path, self.at, self.keys, self.areas, self.main, self.spans = path, [], [], [], [], []
        self.last, spans, shown = (None, None), {}, {}
        with path.open('rb') as lines:
            at = 0
            for i, line in enumerate(lines, 1):
                x = _need(json.loads(line, object_pairs_hook=_once(f'section {i}')), dict(
                    doc=_text, section=_text, area=_text, use=lambda u: u in USES, paragraphs=_list), f'section {i}')
                for p in x['paragraphs']:
                    _need(p, dict(text=_text, frame=lambda f: _list(f) and all(map(_text, f))),
                          f'section {i}: a paragraph')
                self.at.append(at)
                self.keys.append((x['doc'], x['section']))
                self.areas.append(x['area'])
                self.main.append(x['use'] == 'main')
                at += len(line)
                n = len(mt._frame(x))
                if not n:
                    raise SystemExit(f'refused: section {i} has no sentence')
                if 'stretch' in x and not _stretch(x['stretch'], n):
                    raise SystemExit(f'refused: section {i}: stretch is not two places in it, in order')
                a, b = x.get('stretch', (0, n))
                self.spans.append((a, b))
                if any(a < d and c < b for c, d in spans.setdefault(self.keys[-1], [])):
                    raise SystemExit('refused: a section stands twice in the list, or its stretches overlap')
                spans[self.keys[-1]].append((a, b))
                same = hashlib.sha256(json.dumps([x['area'], x.get('heading'), x['paragraphs']]).encode()).digest()
                if shown.setdefault(self.keys[-1], same) != same:
                    raise SystemExit('refused: two stretches of one section differ in its area, heading or paragraphs')
        if not any(self.main):
            raise SystemExit('refused: the list has no main section')
        keys = {(d.strip(), s.strip()) for d, s in self.keys}
        for kind in ('roles', 'marks'):
            for i, x in enumerate(scheme[kind], 1):
                for k, e in enumerate(x['examples'], 1):
                    if (e['doc'].strip(), e['section'].strip()) in keys:
                        raise SystemExit(f'refused: {kind} {i}: example {k} is from a section that is to be labelled')

    def view(self, i):
        if self.last[0] != i:
            with self.path.open('rb') as lines:
                lines.seek(self.at[i])
                self.last = i, json.loads(lines.readline())
        return self.last[1]


# --- prompts ------------------------------------------------------------------------------------------------------

def _shown(example):
    return ' '.join(example['text'].split())


def role_prompt(view, chunk, scheme):
    """MV-42's role request; the examples, if any, stand after its inventory text."""
    text = _own.inventory(scheme['roles'], scheme['other'], scheme['examples_line'])
    its = [f"- {r['name']}: {_shown(e)}" for r in scheme['roles'] for e in r['examples']]
    return _own.role_prompt(view, chunk, text + '\n\n' + '\n'.join(['Examples (role name: sentence):', *its])
                            if its else text)


def mark_prompt(view, chunk, mark):
    """MV-42's mark request; the examples, if any, stand before the line on the reply."""
    asked = {k: mark[k] for k in ('test', 'no', 'definition')} | (dict(source='list 2') if mark['yes_line'] else {})
    text = _own.mark_prompt([(view, i) for i in range(*chunk)], asked)
    its = [f'- {_shown(e)}' for e in mark['examples']]
    line = '\n\nReply with one line per sentence'
    return text.replace(line, '\n\n' + '\n'.join(['Examples of yes:', *its]) + line, 1) if its else text


# --- the readers --------------------------------------------------------------------------------------------------

_trial = _own._trial
_trial._key = lambda name: NO_KEY if name is None else tp._key(name)


class Reader(_own.Reader):
    """One reader by its config, through the trial client; a loopback one gets no credential."""
    def __init__(self, key, config):
        mr._Cloud.__init__(self)
        self.reader, provider = key, config['provider']
        if provider == LOOPBACK:
            base = config['base_url'].rstrip('/')
            _trial.PROVIDERS[provider] = (urlsplit(base).hostname, base, config['model'], None)
            _trial._REASONING_OFF[provider] = {}
        else:
            host, base, _, name = tp.PROVIDERS[provider]
            _trial.PROVIDERS[provider] = (host, base, config['model'], name)
        try:
            self.models[mr._provider(key)] = _trial.cloud_model(
                provider, timeout=config['timeout'], max_tokens=config['max_tokens'],
                extra_body=mz.SETTINGS_2.get(provider, {}).get('extra_body'))
        except tp.TrialProviderError as e:  # its text names no value
            raise SystemExit(f'refused: credential: {e}') from None


_gateway = budget._private_module(ol)  # MV-40's local reader; the model and settings of each reader are put in it


class Local(_gateway._Reader):
    """One reader behind the gateway, by its config; ``ready`` looks at the lease and the card."""
    def __init__(self, key, config):
        _gateway.ALIASES[key] = config['model']
        client = _gateway.CLIENTS[key] = _gateway._second_client(key)
        client.MAX_TOKENS, client.TIMEOUT, client.card_of = config['max_tokens'], config['timeout'], card_rule.card_of
        super().__init__(key, None)

    def ask(self, text):
        got = super().ask(text)
        if got['text'] is None:
            raise mr._Lost('the body holds no answer')
        return got | dict(prompt_tokens=self.tokens, completion_tokens=self.completion)


class _Run(_own._Run):
    """MV-42's journal with this reader's own reply length, price and cap, and a local one's lease."""
    def __init__(self, out, digest, key, config, client=None, first=None):
        super().__init__(out, digest, key, dict(given=dict(price=config.get('price'))), client, first)
        self.config = config

    def worst(self, text):
        return _own.tokens_of(text, self.config['tokens_per_byte']), self.config['max_tokens']

    def write(self, event, **fields):
        super().write(event, **fields, **(dict(lease_id=self.client.lease) if isinstance(self.client, Local) else {}))

    def request(self, arm, job, attempt, text):
        if self.config.get('price') and self.spent(self.worst(text)) > self.config['cap_usd']:
            raise _own._Capped('spend cap')
        if isinstance(self.client, Local):
            self.client.ready()
        return super().request(arm, job, attempt, text)

    def summary(self):
        return super().summary() | (dict(cost_usd=self.spent(), cap_usd=self.config['cap_usd'])
                                    if self.config.get('price') else {})


# --- the gates: each takes its number, none has a default ---------------------------------------------------------

def gate_kappa(labels, keys, keep, *, least):
    """(3) Kappa per role and mark, on the kept sentences that both answered."""
    its = []
    for key in keys:
        f = _own.figure(_own.counts(labels, key, keep))
        its.append(dict(kind=key[0], number=key[1], **f, holds=f['kappa'] is not None and f['kappa'] >= least))
    return dict(holds=all(x['holds'] for x in its), least=least, categories=its)


def soft_role(a, b):
    """The share of the two answers that each role has; None where one is missing."""
    return None if a is None or b is None else {a: 1.} if a == b else {a: .5, b: .5}


def soft_mark(a, b):
    """The share of yes; None where an answer is missing or *unsure*."""
    return None if not {a, b} <= {'yes', 'no'} else ((a == 'yes') + (b == 'yes')) / 2


def gate_soft(soft, keep, *, most_without):
    """(4) Whether each task has a soft label on enough of the kept sentences. ``soft``: {task: labels}."""
    n, its = sum(keep), []
    for task, labels in soft.items():
        without = sum(x is None for x, k in zip(labels, keep, strict=True) if k)
        its.append(dict(task=task, sentences=n, without=without, holds=without <= most_without * n))
    return dict(holds=all(x['holds'] for x in its), most_without=most_without, tasks=its)


def part_of(share, n):
    return math.ceil(Fraction(str(share)) * n)


def drawn(pool, n, *seed):
    """``n`` of the pool, or all of it, in its order."""
    its = np.random.default_rng(seed).permutation(len(pool))[:n]
    return [pool[i] for i in sorted(its)]


def gate_relabel(pairs, *, least):
    """(6) The share of sentences that a reader answered alike twice. ``pairs``: {(reader, task): (first, second)s}."""
    its = []
    for (reader, task), both in pairs.items():
        full = [x for x in both if None not in x]
        same = sum(a == b for a, b in full)
        share = same / len(both) if both else None  # a missing answer is not the same answer
        holds = bool(full) and share >= least  # with nothing to compare no bar lets it hold, 0 neither
        its.append(dict(reader=reader, task=task, compared=len(full), identical=same, unanswered=len(both) - len(full),
                        share=share, holds=holds))
    return dict(holds=all(x['holds'] for x in its), least=least, tasks=its)


def gate_examples(given, doc_of, area_of, main, *, least, documents, areas, seed):
    """(7) Per category the main sentences that both readers gave it, and the top-up ones that fill a rare one, drawn by
    seed. ``given``: {category: sentences both gave it}. Returns the gate and {sentence: the categories it tops up}."""
    its, tops = [], {}
    for k, (name, rows) in enumerate(given.items()):
        own, spare = [i for i in rows if main[i]], [i for i in rows if not main[i]]
        more = drawn(spare, max(0, least - len(own)), seed, k)
        for i in more:
            tops.setdefault(i, []).append(name)
        full = own + more
        spread = [len({of[i] for i in x}) for x in (own, full) for of in (doc_of, area_of)]
        its.append(dict(examples=len(own), documents=spread[0], areas=spread[1], topped_up=len(more),
                        examples_with=len(full), documents_with=spread[2], areas_with=spread[3],
                        holds=len(full) >= least and spread[2] >= documents and spread[3] >= areas))
    return dict(holds=all(x['holds'] for x in its), least=least, documents=documents, areas=areas, categories=its), tops


def make_folds(sizes, number, seed):
    """Whole documents in ``number`` folds, in an order drawn by seed, each to the fold with the fewest main sentences.
    ``sizes``: {document: its main sentences}."""
    folds, n = [[] for _ in range(number)], [0] * number
    for doc in np.random.default_rng(seed).permutation(sorted(sizes)).tolist():
        k = min(range(number), key=lambda k: (n[k], len(folds[k]), k))
        folds[k].append(doc)
        n[k] += sizes[doc]
    return folds


def gate_folds(folds, sizes, *, number):
    """(8) Refused if a document stands in two folds or in none; holds if every fold has main sentences."""
    its = Counter(doc for fold in folds for doc in set(fold))
    if any(n > 1 for n in its.values()):
        raise SystemExit('refused: a document stands in two folds')
    if set(its) != set(sizes):
        raise SystemExit('refused: a document stands in no fold, or a fold names an unknown one')
    n = [sum(sizes[doc] for doc in fold) for fold in folds]
    return dict(holds=len(folds) == number and min(n) > 0, number=number, documents=[len(set(f)) for f in folds],
                main_sentences=n)


def gate_audit(pool, *, number, seed):
    """(9) Whether the sample could be drawn. Reading it is a strong model's work and no part of this."""
    its = drawn(pool, number, seed)
    return dict(holds=len(its) == number, number=number, drawn=len(its)), its


# --- the stages ---------------------------------------------------------------------------------------------------

def _json(path, name):
    if not Path(path).is_file():
        raise SystemExit(f'refused: the file of {name} is missing')
    return json.loads(Path(path).read_bytes(), object_pairs_hook=_once(name))


def _put(path, lines):
    """Write a private file whole or not at all."""
    part = path.with_name(path.name + '.part')
    with part.open('w', encoding='utf-8') as out:
        for line in lines:
            out.write(line + '\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(part, path)


class _Work:
    """The three files, checked, and what follows from them alone: the jobs, the arms and the plan."""
    def __init__(self, files):
        self.files = {name: str(Path(files[name]).resolve()) for name in ('scheme', 'config', 'sections')}
        self.scheme = check_scheme(_json(self.files['scheme'], 'the scheme'))
        config = check_config(_json(self.files['config'], 'the config'))
        self.config, self.gates = dict(zip(KEYS, config['readers'])), config['gates']
        if not Path(self.files['sections']).is_file():
            raise SystemExit('refused: the file of the sections is missing')
        self.sections = Sections(Path(self.files['sections']), self.scheme)
        self.tasks = ['roles', *(f'mark {k}' for k in range(1, len(self.scheme['marks']) + 1))]

    def jobs(self, key, task):
        """(line of the sections, chunk) of every request of a task; none crosses two sections or stretches."""
        size = self.config[key]['roles_a_request' if task == 'roles' else 'marks_a_request']
        return [(i, (start + a, start + b)) for i, (start, end) in enumerate(self.sections.spans)
                for a, b in mz.chunks(end - start, size)]

    def again(self, key, task):
        """The places in ``jobs`` of the requests that are sent a second time: of main sections, drawn by seed."""
        pool = [k for k, (i, _) in enumerate(self.jobs(key, task)) if self.sections.main[i]]
        g = self.gates['relabel']
        return drawn(pool, part_of(g['share'], len(pool)), g['seed'], self.tasks.index(task))

    def arms(self, key):
        """(arm, jobs, prompt of a job, parser) of every arm, all first requests before any second one."""
        names, view = [r['name'] for r in self.scheme['roles']], self.sections.view
        out = []
        for stage in ('label', 'relabel'):
            for k, task in enumerate(self.tasks):
                jobs = self.jobs(key, task)
                if stage == 'relabel':
                    jobs = [jobs[i] for i in self.again(key, task)]
                if task == 'roles':
                    prompt = lambda job: role_prompt(view(job[0]), job[1], self.scheme)
                    parse = lambda reply, job: _own.parse_roles(reply, job[1][1] - job[1][0], names)
                else:
                    prompt = lambda job, mark=self.scheme['marks'][k - 1]: mark_prompt(view(job[0]), job[1], mark)
                    parse = lambda reply, job: _own.parse_marks(reply, job[1][1] - job[1][0])
                out.append((f'{stage}:{task}', jobs, prompt, parse))
        return out

    def first(self, key):
        out = Counter()
        for arm, jobs, _, _ in self.arms(key):
            out[arm.split(':')[0]] += len(jobs)
        return dict(out)

    def plan(self):
        s = self.sections

        def size(use):
            its = [(key, b - a) for key, (a, b), m in zip(s.keys, s.spans, s.main) if m == use]
            return dict(sections=len({key for key, _ in its}), sentences=sum(n for _, n in its),
                        documents=len({key[0] for key, _ in its}))
        code = {Path(p).name: mz.ec.sha256(p) for p in (
            __file__, candidate_test.__file__, card_rule.__file__, zrl.__file__)} | _own._reused()
        return dict(row='MV-57', files=self.files, sha256={k: mz.ec.sha256(p) for k, p in self.files.items()},
                    code_sha256=code, categories={k: len(self.scheme[k]) for k in ('roles', 'marks')},
                    population={'main': size(True), 'top-up': size(False)},
                    first_requests={key: self.first(key) for key in KEYS})


def plan(files, out):
    if (out/'plan.json').exists():
        raise SystemExit('refused: plan.json exists')
    if out.resolve().is_relative_to(REPO) and not out.resolve().is_relative_to(REPO/'output'):
        raise SystemExit('refused: the private folder would stand among tracked files')
    made = _Work(files).plan()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'plan.json', made)
    return {k: made[k] for k in ('categories', 'population', 'first_requests')} | dict(
        plan_sha256=mz.ec.sha256(out/'plan.json'))


def _planned(out):
    held = _json(out/'plan.json', 'the plan')
    if any(mz.ec.sha256(path) != held['sha256'][name] for name, path in held['files'].items()):
        raise SystemExit('refused: a file of the plan has changed')
    work = _Work(held['files'])
    if json.loads(json.dumps(work.plan())) != held:
        raise SystemExit('refused: the code has changed since the plan')
    return work, mz.ec.sha256(out/'plan.json')


def label(out, key):
    work, digest = _planned(out)
    config = work.config[key]
    if config['provider'] not in (LOOPBACK, LOCAL) and not _own._mv41().recorded_on_main(digest):
        raise SystemExit('refused: the hash of plan.json stands in no record on main, and this reader is in the cloud')
    with mr._locked(out, key):
        client = (Local if config['provider'] == LOCAL else Reader)(key, config)
        run = _Run(out, digest, key, config, client, work.first(key))
        run.check()
        stop = None
        try:
            for arm in work.arms(key):
                run.ask(*arm)
        except _own._Capped as e:
            stop = f'{e}; the planner decides'
        return dict(complete=stop is None, first_requests=run.first) | run.summary() | (
            dict(stop=stop) if stop else {})


def report(out):
    """The table, the gates and the audit sample, from the two journals; nothing is sent."""
    work, digest = _planned(out)
    with mr._locked(out, 'A'), mr._locked(out, 'B'):
        runs = {key: _Run(out, digest, key, work.config[key]) for key in KEYS}
        for run in runs.values():
            run.check()
        said = {key: {arm: run.collected(arm, len(jobs)) for arm, jobs, _, _ in work.arms(key)}
                for key, run in runs.items()}
    s, tasks, marks = work.sections, work.tasks, work.scheme['marks']
    rows = [(i, j) for i, span in enumerate(s.spans) for j in range(*span)]
    main, docs, areas = ([of(i) for i, _ in rows] for of in (
        s.main.__getitem__, lambda i: s.keys[i][0], s.areas.__getitem__))
    names = [OTHER, *(r['name'] for r in work.scheme['roles'])]
    answers = {key: {task: said[key][f'label:{task}'] for task in tasks} for key in KEYS}
    labels = Labels(docs, [False] * len(rows), {key: answers[key]['roles'] for key in KEYS},
                    tuple(range(1, len(names))),
                    {k: {key: answers[key][f'mark {k}'] for key in KEYS} for k in range(1, len(marks) + 1)})
    keys = [*(('role', k) for k in labels.asked), *(('mark', k) for k in labels.marks)]
    name_of = lambda key: names[key[1]] if key[0] == 'role' else marks[key[1] - 1]['name']
    named = [[None if x is None else names[x] for x in labels.roles[key]] for key in KEYS]
    soft = {task: list(map(soft_mark, answers['A'][task], answers['B'][task])) for task in tasks[1:]}
    soft = dict(roles=list(map(soft_role, *named))) | soft

    given = {name_of(key): [i for i, (a, b) in enumerate(zip(*(
        labels.roles if key[0] == 'role' else labels.marks[key[1]]).values())) if a == b == (
            key[1] if key[0] == 'role' else 'yes')] for key in keys}
    pairs = {}
    for key in KEYS:
        for task in tasks:
            jobs, starts = work.jobs(key, task), [0]
            for _, (a, b) in jobs:
                starts.append(starts[-1] + b - a)
            first = [x for k in work.again(key, task) for x in answers[key][task][starts[k]:starts[k + 1]]]
            pairs[key, task] = list(zip(first, said[key][f'relabel:{task}'], strict=True))
    sizes = Counter({doc: 0 for doc in docs})
    sizes.update(doc for doc, m in zip(docs, main) if m)
    folds = make_folds(sizes, **work.gates['folds'])
    fold_of = {doc: k for k, fold in enumerate(folds) for doc in fold}
    gates = {'3 kappa': gate_kappa(labels, keys, main, **work.gates['kappa']),
             '4 soft labels': gate_soft(soft, main, **work.gates['soft']),
             '6 relabelled': gate_relabel(pairs, least=work.gates['relabel']['least'])}
    gates['7 examples'], tops = gate_examples(given, docs, areas, main, **work.gates['examples'])
    for gate in ('3 kappa', '7 examples'):
        for key, x in zip(keys, gates[gate]['categories'], strict=True):
            x |= dict(kind=key[0], number=key[1], name=name_of(key))

    def line(n):
        i, j = rows[n]
        return dict(doc=docs[n], section=s.keys[i][1], sentence=j, area=areas[n], use=USES[not main[n]], counts=main[n],
                    top_up=tops.get(n, []), fold=fold_of[docs[n]],
                    role=dict(A=named[0][n], B=named[1][n], soft=soft['roles'][n]),
                    marks={m['name']: {key: answers[key][f'mark {k}'][n] for key in KEYS} | dict(
                        soft=soft[f'mark {k}'][n]) for k, m in enumerate(marks, 1)})
    _put(out/'table.jsonl', (json.dumps(line(n), ensure_ascii=False, allow_nan=False) for n in range(len(rows))))
    written = [set() for _ in folds]  # the folds as the table has them
    with (out/'table.jsonl').open(encoding='utf-8') as lines:
        for x in map(json.loads, lines):
            written[x['fold']].add(x['doc'])
    gates['8 folds'] = gate_folds(written, sizes, number=work.gates['folds']['number'])
    pool = [n for n in range(len(rows)) if (main[n] or n in tops) and any(x[n] is not None for x in soft.values())]
    gates['9 audit sample'], sample = gate_audit(pool, **work.gates['audit'])
    _put(out/'audit.json', [json.dumps(dict(plan_sha256=digest, sentences=[
        line(n) | dict(number=k, heading=s.view(rows[n][0]).get('heading'), shown=_own.mark_display(
            s.view(rows[n][0]), rows[n][1])) for k, n in enumerate(sample, 1)]), indent=1, ensure_ascii=False)])
    unanswered = {key: {task: sum(x is None for x in its) for task, its in answers[key].items()} for key in KEYS}
    full = dict(plan_sha256=digest, table_sha256=mz.ec.sha256(out/'table.jsonl'),
                audit_sha256=mz.ec.sha256(out/'audit.json'),
                sentences=dict(main=sum(main), top_up=len(main) - sum(main)), roles=names[1:] + names[:1],
                marks=[m['name'] for m in marks], unanswered=unanswered,
                unsure={key: {task: its.count('unsure') for task, its in answers[key].items() if task != 'roles'}
                        for key in KEYS},
                other=_own.figure(_own.role_counts(labels, [0], main)), gates=gates,
                not_here='gate 5 needs a person; gates 1 and 2 are the scheme file and the two journals',
                requests={key: run.summary() for key, run in runs.items()})
    _put(out/'report.json', [json.dumps(full, indent=1, ensure_ascii=False, allow_nan=False)])
    short = {name: dict(holds=g['holds'], **({'missed_by': [f"{x['kind']} {x['number']}" for x in g['categories']
                                                           if not x['holds']]} if 'categories' in g else {}),
                        **(dict(only='the sample was drawn; nobody has read it') if name.startswith('9') else {}))
             for name, g in gates.items()}
    return {k: full[k] for k in ('plan_sha256', 'table_sha256', 'audit_sha256', 'sentences', 'unanswered')} | dict(
        gates=short)


def main(argv=None):
    parser = argparse.ArgumentParser(description="MV-57: closed labelling under a given scheme; see the docstring.")
    stages = parser.add_subparsers(dest='stage', required=True)
    sub = {name: stages.add_parser(name) for name in ('plan', 'label', 'report')}
    for name in ('scheme', 'config', 'sections'):
        sub['plan'].add_argument(f'--{name}', type=Path, required=True)
    sub['label'].add_argument('reader', choices=KEYS)
    for x in sub.values():
        x.add_argument('--out', type=Path, required=True, help='the private folder of this run')
    args = parser.parse_args(argv)
    result = plan(vars(args), args.out) if args.stage == 'plan' else label(args.out, args.reader) \
        if args.stage == 'label' else report(args.out)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
