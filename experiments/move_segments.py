"""MV-26: do readers agree more on segments cut where neighbouring sentences differ than on random cuts (D-084)?

The rule is frozen in row MV-26 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until
step 2 runs it::

    python -m experiments.move_segments {freeze,smoke,cloud,read}

``freeze`` makes no request and runs before the record is reviewed. The other stages refuse until the confirmed
record stands on ``origin/main`` as it stands here. Labels are those of language models.

MV-20's sender, journal and publisher run here from a private instance of ``moves_targets`` with this row's arms and
cap (as SQ-06 did), so the pinned modules and their callers stay as they are.

Memory: the vectors are memory-mapped and read one document at a time; the drawn sections' text, vectors and prompts
are held.

Points the row leaves open, settled here before any request:

- One reader's jobs of the three arms stand in one queue, section by section; MiniMax's queue is sent before
  DeepSeek's. The journal names the reader, the plan knows the arm of each job.
- The attempts of a job are its replies. A request lost in transport counts toward the cap and not toward the three,
  and three losses in a row stop the pass to be resumed, as in MV-20.
- A reply with a numbered line outside the items asked for is no answer and uses an attempt: an item may hold several
  sentences, and a reader that labels sentence by sentence would number on past the last item.
- "A job without an outcome" is one whose three attempts gave no full answer: all its items are unanswered. While a
  job has not been tried to its end (a stop, a reached cap), ``read`` refuses.
- The smoke asks for the items the pass would ask for: segments of paragraphs whose segments differ in length.
- Beside: the figures with S rest on the sentences answered in all three arms, the agreement per move too. The
  differences from S have intervals by the main figure's method; the kappas per move have none. An item is set against the labels its sentences got in S from the same
  reader; a tie for the most frequent one counts as the same label whatever the item got, and the ties where the item
  got none of the tied labels are counted. Items without an answer, or with no sentence answered in S, are left out
  and counted.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from experiments import annotation_sample
from experiments import epistemic_frame
from experiments import membership
from experiments import move_order as mo
from experiments import move_paragraphs as mp
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_reader_budget as budget
from experiments import moves_reader_local as mv18
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import placement_recovery
from experiments import preregistration
from experiments import trial_provider as tp

GATE = 'move_segments'
ROOT, OUT = mt.ROOT, mt.OUT.with_name('mv26-r313')
READERS = {'M': 'minimax', 'D': 'deepseek'}
ARMS = ('S', 'W', 'R')  # single sentences, window cuts, random cuts
FIELD = {'W': 'window', 'R': 'random'}
SEEDS = dict(draw=26001, random_cuts=26002, order=26003, interval=26004)
PER_DOCUMENT, DRAWS = 3, 2000
SQ06_SHA256 = '957494ff984e14cc9bdf80fe52e558575b10cd7a3e944c38d8761de03ac9c665'
# What the row states; a freeze of anything else would not be the row's.
POPULATION = dict(sections=776, documents=37, drawn=89)
THRESHOLD = .799251
ASKED = dict(sentences=986, segments=608, paragraphs=186, sections=75, documents=35)
FIRST_REQUESTS, STOP_REQUESTS = 855, 950
CAPS, SMOKE_CAPS = {'cloud': 1200}, {'cloud': 6}
UNANSWERED_BAR, GAIN_BAR, RULED_OUT_BAR = .10, .05, .10
LINE = 'A numbered item may hold several sentences that stand together; give the whole item one move.'
QUALIFIER = 'on labels of two language models, 75 sections of 35 documents, no expert or operator judgment'
READINGS = ('the readers do not answer steadily',
            'readers agree more on segments cut where neighbouring sentences differ than on random cuts',
            'these cuts do not help the readers by 0.10 or more; a smaller gain is not excluded',
            'cannot tell at this size')
PLANNER = 'the planner decides'
PAGE = "one row that shows the operator's page with these segments beside the present highlights"
NOT_USED = 'these cuts are not used; the next boundary row lets the readers mark the boundaries themselves'

engine = budget._private_module(mt)
engine.GATE, engine.CAPS, engine.SMOKE_CAPS, engine.PROVIDER = GATE, CAPS, SMOKE_CAPS, READERS
engine.STAGES = {'smoke': tuple(f'smoke_{r}' for r in READERS), 'cloud': tuple(READERS)}


class _Zones:
    """``moves_zones`` for this row's sender, whose replies may hold no numbered line outside the items asked for."""
    def __getattr__(self, name):
        return getattr(mz, name)

    @staticmethod
    def parse_labels(reply, n, names):
        numbers = [int(bracketed or bare) for bracketed, bare, _ in mi._LINE.findall(reply)]
        return mz.parse_labels(reply, n, names) if all(1 <= k <= n for k in numbers) else [None] * n


engine.mz = _Zones()


@dataclass(frozen=True)
class Job(mt.Job):
    arm: str


# --- draw and cuts ------------------------------------------------------------------------------------------------

def pool(sections, spent, mv20, sq06):
    """The eligible sections left, per document in key order: MV-20's conditions less its own and SQ-06's."""
    out = spent | set(mv20) | {tuple(row[k]) for row in sq06 for k in ('section', 'neighbour')}
    left = defaultdict(list)
    for key, s in sorted(sections.items()):
        if key not in out and 10 <= len(s['sentences']) <= 40 and len(s['paragraphs']) >= 3:
            left[key[0]].append(key)
    return dict(left)


def draw(left):
    rng = np.random.default_rng(SEEDS['draw'])
    return [left[doc][i] for doc in sorted(left) for i in rng.permutation(len(left[doc]))[:PER_DOCUMENT]]


def threshold():
    """The score of two neighbouring sentences above which a gap is cut: as often as MV-24's readers changed move."""
    data = mw.stored()
    counted = mw.counts(data['sections'])
    mw.check_counts(counted)
    scores = mw.scores(data['sections'], mw.vectors_of(data))[mw.RIVAL]
    value = float(np.quantile(scores, 1 - counted['change'] / counted['used']))
    if round(value, 6) != THRESHOLD:
        raise SystemExit(f'refused: the threshold {value:.6f} differs from {THRESHOLD}')
    return value


def window_lengths(vectors, above):
    """Segment lengths of one paragraph, cut at every gap whose score is above the threshold."""
    units = mw.unit(vectors)
    cuts = [c for c in range(1, len(units)) if mw.score(units, c, mw.RIVAL) > above]
    return tuple(int(n) for n in np.diff([0, *cuts, len(units)]))


def orders(lengths):
    """Every distinct order of the lengths, sorted."""
    if not lengths:
        yield ()
    for first in sorted(set(lengths)):
        rest = list(lengths)
        rest.remove(first)
        for tail in orders(rest):
            yield (first, *tail)


def random_lengths(window, rng):
    others = [o for o in orders(window) if o != window]
    return others[rng.integers(len(others))]


def cut_section(sizes, vectors, above, rng=None):
    """The asked paragraphs: those whose segments differ in length. ``start`` is the first sentence's position in the
    section; without ``rng`` there are no random cuts."""
    out, start = [], 0
    for size in sizes:
        window = window_lengths(vectors[start:start + size], above)
        if len(set(window)) > 1:
            out.append(dict(start=start, window=list(window))
                       | (dict(random=list(random_lengths(window, rng))) if rng else {}))
        start += size
    return out


# --- what the readers see -----------------------------------------------------------------------------------------

def lengths_of(paragraphs, arm):
    """Per asked paragraph the numbers of sentences in the arm's items."""
    return [[1] * sum(p['window']) if arm == 'S' else p[FIELD[arm]] for p in paragraphs]


def items_of(texts, paragraphs, arm):
    out = []
    for p, lengths in zip(paragraphs, lengths_of(paragraphs, arm), strict=True):
        at = p['start']
        for n in lengths:
            out.append(' '.join(mz.norm(text) for text in texts[at:at + n]))
            at += n
    return out


def template():
    return mz.PROMPT_MOVE.replace('{items}', LINE + '\n\n{items}')


def prompt(view, items, inventory):
    """MV-20's display (``moves_targets._prompt``) with the row's line, its numbered targets being ``items``."""
    heading = ' '.join(str(view.get('heading') or '(none)').split())
    context = '\n\n'.join([f'Heading: {heading}', *(mz.norm(p['text']) for p in view['paragraphs'])])
    lines = '\n'.join(f'{i}. SENTENCE: {text}' for i, text in enumerate(items, 1))
    return template().replace('{inventory}', inventory).replace(
        '{items}', context + '\n\nSentences to label:\n' + lines + '\n')


# --- plan ---------------------------------------------------------------------------------------------------------

def _module_hash():
    return mz.ec.sha256(__file__)


def _same(what, got, expected):
    if got != expected:
        raise SystemExit(f'refused: {what} counts {got} differ from {expected}')


def _build(root):
    source, sq06 = root/'moves/zones2-r313', root/'moves/sq06-r313/freeze.json'
    if mz.ec.sha256(sq06) != SQ06_SHA256:
        raise SystemExit('refused: the SQ-06 freeze differs from its record')
    above = threshold()
    record, f, sections, paths = mz._stage_setup(root, source, None, mz.GATE_2)
    first = json.loads(paths['mv10_freeze'].read_bytes())
    spent = {tuple(k) for old in (first, f) for part in ('development', 'main', 'reread') for k in old[part]}
    _, mv20 = mt._draw(sections, (first, f))  # stops unless the eligible sections are MV-20's 918
    left = pool(sections, spent, mv20, json.loads(sq06.read_bytes())['draw'])
    drawn = draw(left)
    _same('population', dict(sections=sum(map(len, left.values())), documents=len(left), drawn=len(drawn)), POPULATION)

    smoke = tuple(f['development'][0])
    keys = [*drawn, smoke]
    views = mz.section_views(root, record, sections, keys)
    vectors = mz.centred_vectors(paths['vectors'], paths['frame.jsonl'],
                                 {sid for k in keys for sid in sections[k]['sentences']})

    def cut(key, rng=None):
        sizes, sids = [len(p['frame']) for p in views[key]['paragraphs'] if p['frame']], sections[key]['sentences']
        if sum(sizes) != len(sids):
            raise SystemExit('refused: a section has another number of sentences than its paragraphs')
        return dict(section=list(key), paragraphs=cut_section(sizes, [vectors[sid] for sid in sids], above, rng))

    rng = np.random.default_rng(SEEDS['random_cuts'])
    asked = [s for s in (cut(key, rng) for key in drawn) if s['paragraphs']]
    rng = np.random.default_rng(SEEDS['order'])
    for s in asked:
        s['order'] = [ARMS[i] for i in rng.permutation(len(ARMS))]
    paragraphs = [p for s in asked for p in s['paragraphs']]
    _same('asked', dict(sentences=sum(sum(p['window']) for p in paragraphs),
                        segments=sum(len(p['window']) for p in paragraphs), paragraphs=len(paragraphs),
                        sections=len(asked), documents=len({s['section'][0] for s in asked})), ASKED)
    practice = cut(smoke)
    if not practice['paragraphs']:
        raise SystemExit('refused: the smoke section has no item to ask')

    inventory = json.loads(paths['inventory'].read_bytes())
    names, rendered = [m['name'] for m in inventory['moves']], mi.render_inventory(inventory)
    if tuple(names) != mw.MOVES:
        raise SystemExit('refused: the inventory differs')

    def jobs_of(s, arm, reader):
        key = tuple(s['section'])
        items = items_of([text for p in views[key]['paragraphs'] for text in p['frame']], s['paragraphs'], arm)
        return [Job(key, chunk, prompt(views[key], items[slice(*chunk)], rendered), arm)
                for chunk in mz.chunks(len(items), mz.LIMITS[READERS[reader]][0])]

    jobs = {f'smoke_{r}': jobs_of(practice, 'W', r)[:1] for r in READERS} | {
        r: [job for s in asked for arm in s['order'] for job in jobs_of(s, arm, r)] for r in READERS}
    planned = sum(len(jobs[r]) for r in READERS)
    if planned > STOP_REQUESTS:
        raise SystemExit(f'stopped: {planned} first requests pass {STOP_REQUESTS}')
    _same('first request', planned, FIRST_REQUESTS)

    modules = (mw, mt, mo, mp, mz, mi, mv18, budget, mt.LOCAL, tp, membership, annotation_sample, epistemic_frame,
               placement_recovery)
    inputs = {k: mz.record_input(record, k, root)[1] for k in paths}
    inputs |= {'mv16_freeze': mz.ec.sha256(source/'freeze.json'), 'sq06_freeze.json': SQ06_SHA256,
               **{f'mv20_{name}': digest for name, digest in mo.SHA256.items()}}
    snapshot = dict(
        row='MV-26', module_sha256=_module_hash(),
        reused_sha256={Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in modules}, inputs_sha256=inputs,
        mv16_record_sha256=f['record_sha256'], population=dict(POPULATION), threshold=above, asked=dict(ASKED),
        drawn=list(map(list, drawn)), sections=asked, smoke=practice, first_requests=planned,
        first_requests_stop=STOP_REQUESTS, jobs={a: len(js) for a, js in jobs.items()},
        prompts_sha256={a: mt._digest(js) for a, js in jobs.items()},
        cloud={p: dict(model=tp.PROVIDERS[p][2], temperature=0, max_tokens=tp.MAX_TOKENS, timeout=120,
                       reasoning=tp._REASONING_OFF[p]) | mz.SETTINGS_2[p] for p in READERS.values()},
        chunks={r: mz.LIMITS[p][0] for r, p in READERS.items()}, attempts=mz.ATTEMPTS, caps=dict(CAPS),
        smoke_caps=dict(SMOKE_CAPS), draws=DRAWS, seeds=dict(SEEDS),
        bars=dict(unanswered=UNANSWERED_BAR, gain=GAIN_BAR, ruled_out=RULED_OUT_BAR))
    return mt.Plan(snapshot, jobs, asked, names, record)


engine._build, engine._module_hash = _build, _module_hash


def freeze(root=ROOT, out=OUT):
    return engine.freeze(root, out)


# --- sending ------------------------------------------------------------------------------------------------------

def on_main(path):
    """Whether the file stands byte for byte on ``origin/main``, as last fetched: the record's merge (D-034)."""
    path = Path(path).resolve()
    got = subprocess.run(['git', 'show', f'origin/main:./{path.name}'], cwd=path.parent, capture_output=True)
    return got.returncode == 0 and got.stdout == path.read_bytes()


def _confirmed(root, out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if 'D-019' not in str(record.get('opt_in', '')):
        raise SystemExit('refused: the opt_in does not cite D-019')
    if not on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != _module_hash():
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build(root)
    if plan.snapshot != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


def run(stage, root=ROOT, out=OUT, record_root=preregistration.DEFAULT_ROOT, *, sleep=time.sleep):
    plan, digest = _confirmed(root, out, record_root)
    with mv18._exclusive(out):
        events = engine._events(out, digest)
        if stage == 'read':
            return _read(plan, out, digest, events)
        try:
            return engine._send(stage, plan, out, digest, events, None, None, sleep)
        except tp.TrialProviderError as e:  # a credential that is missing or malformed; its text names no value
            raise SystemExit(f'refused: {e}') from None


# --- reading ------------------------------------------------------------------------------------------------------

def rows_of(sections, labels):
    """One row per asked sentence: raw document id and, per arm, the labels M and D gave the item that holds it.
    ``labels[arm][reader]`` holds one list of item labels per section."""
    rows = []
    for i, s in enumerate(sections):
        spread, size = {}, {}
        for arm in ARMS:
            lengths = [n for paragraph in lengths_of(s['paragraphs'], arm) for n in paragraph]
            pairs = zip(*(labels[arm][r][i] for r in READERS), strict=True)
            spread[arm] = [pair for pair, n in zip(pairs, lengths, strict=True) for _ in range(n)]
            size[arm] = [n for n in lengths for _ in range(n)]
        rows += [dict(doc=s['section'][0], wide=max(size['W'][k], size['R'][k]) > 1,
                      **{arm: spread[arm][k] for arm in ARMS}) for k in range(len(size['S']))]
    return rows


def _answered(rows, arms):
    return [r for r in rows if not any(None in r[arm] for arm in arms)]


def _number(x):
    return float(x) if mt._finite(x) else None


def difference(rows, first, second, arms=None):
    """kappa(M, D) of one arm minus another's on the sentences answered in ``arms``, with its document bootstrap."""
    rows = _answered(rows, arms or first + second)
    docs = sorted({r['doc'] for r in rows})
    at = np.array([docs.index(r['doc']) for r in rows], dtype=int)
    pairs = {arm: [np.array([r[arm][i] for r in rows], dtype=object) for i in range(2)] for arm in (first, second)}
    of = lambda arm, weights=None: mi.kappa(*pairs[arm], weights)
    samples = np.full(DRAWS, np.nan)
    if rows:
        drawn = np.random.default_rng(SEEDS['interval']).integers(0, len(docs), size=(DRAWS, len(docs)))
        for i, one in enumerate(drawn):
            weights = np.bincount(one, minlength=len(docs))[at]
            samples[i] = of(first, weights) - of(second, weights)
    return dict(sentences=len(rows), documents=len(docs), kappa={arm: _number(of(arm)) for arm in (first, second)},
                difference=_number(of(first) - of(second)), **mt._interval(samples))


def decide(unanswered, figure):
    """The number of the first reading whose condition holds; a figure that is not a number meets no bar."""
    gain, (low, high) = figure['difference'], figure['interval']
    if any(unanswered[arm][r] > UNANSWERED_BAR for arm in FIELD for r in READERS):
        return 1
    if mt._finite(gain) and gain >= GAIN_BAR and mt._finite(low) and low > 0:
        return 2
    return 3 if mt._finite(high) and high < RULED_OUT_BAR else 4


def leads_to(number, kappas):
    """``kappas``: those of W and S on the sentences answered in all three arms."""
    if number == 3:
        return NOT_USED
    w, s = kappas['W'], kappas['S']
    return PAGE if number == 2 and mt._finite(w) and mt._finite(s) and w >= s else PLANNER


def unlike_single(sections, labels):
    """Per cut and reader, the items of two or more sentences labelled unlike most of their sentences in S."""
    out = {arm: {} for arm in FIELD}
    for arm in FIELD:
        for r in READERS:
            n = Counter()
            for i, s in enumerate(sections):
                lengths, at = [x for p in lengths_of(s['paragraphs'], arm) for x in p], 0
                for size, label in zip(lengths, labels[arm][r][i], strict=True):
                    votes = Counter(x for x in labels['S'][r][i][at:at + size] if x is not None)
                    at += size
                    if size == 1:
                        continue
                    if label is None or not votes:
                        n['item_unanswered' if label is None else 'single_unanswered'] += 1
                        continue
                    most = [x for x, v in votes.items() if v == max(votes.values())]
                    tie = len(most) > 1
                    n['items'] += 1
                    n['ties'] += tie
                    n['ties_neither' if tie else 'other_label'] += label not in most
            out[arm][r] = {k: n[k] for k in ('items', 'other_label', 'ties', 'ties_neither', 'item_unanswered',
                                             'single_unanswered')} | dict(
                share=n['other_label'] / n['items'] if n['items'] else None)
    return out


def per_move(rows):
    """One move against the rest, per arm: kappa and how many sentences each reader and both gave it."""
    rows, out = _answered(rows, ARMS), {}
    for name in (*mw.MOVES, mi.OTHER):
        out[name] = {}
        for arm in ARMS:
            m, d = ([r[arm][i] == name for r in rows] for i in range(2))
            out[name][arm] = dict(kappa=_number(mi.kappa(m, d)), M=sum(m), D=sum(d),
                                  both=sum(x and y for x, y in zip(m, d)))
    return out


def summarize(sections, labels):
    rows = rows_of(sections, labels)
    flat = lambda arm, r: [x for s in labels[arm][r] for x in s]
    unanswered = {arm: {r: flat(arm, r).count(None) / len(flat(arm, r)) for r in READERS} for arm in ARMS}
    figure = difference(rows, 'W', 'R')
    against = {arm: difference(rows, arm, 'S', ARMS) for arm in FIELD}
    number = decide(unanswered, figure)
    return dict(number=number, reading=READINGS[number - 1], qualifier=QUALIFIER,
                leads_to=leads_to(number, against['W']['kappa']),
                order='the D-023 audit comes before this reading is reported', unanswered_share=unanswered,
                figure=figure,
                beside=dict(against_single=against, wide=difference([r for r in rows if r['wide']], 'W', 'R'),
                            unlike_single=unlike_single(sections, labels), per_move=per_move(rows)))


def _read(plan, out, digest, events):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    outcomes = {(e['arm'], e['job']): e['labels'] for e in events if e['event'] == 'outcome'}
    at = {tuple(s['section']): i for i, s in enumerate(plan.rows)}
    labels = {arm: {r: [[] for _ in plan.rows] for r in READERS} for arm in ARMS}
    counts = {}
    for name, jobs in plan.jobs.items():
        for i, job in enumerate(jobs):
            if (name, i) not in outcomes:
                raise SystemExit('refused: a job has no outcome')
            if name in READERS:
                section = labels[job.arm][name][at[job.section]]
                if tuple(job.chunk) != (len(section), len(section) + len(outcomes[name, i])):
                    raise SystemExit('refused: labels are not in reading order')
                section += outcomes[name, i]
        log = [e for e in events if e['arm'] == name]
        counts[name] = dict(requests=sum(e['event'] == 'sent' for e in log),
                            attempts=sum(e['event'] in ('attempt', 'outcome') for e in log),
                            failed_jobs=sum(e['event'] == 'outcome' and None in e['labels'] for e in log),
                            length_cuts=sum(bool(e.get('cut')) for e in log))
    result = dict(row='MV-26', freeze_sha256=digest, **summarize(plan.rows, labels), counts=counts,
                  lease_id=os.environ.get('GQ_LEASE'), numpy=np.__version__,
                  thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                              'MKL_NUM_THREADS')})
    engine._publish(out/'results.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', *engine.STAGES, 'read'):
        stages.add_parser(name)
    stage = parser.parse_args(argv).stage
    if stage == 'freeze':
        snapshot = freeze()
        result = {k: snapshot[k] for k in ('population', 'threshold', 'asked', 'first_requests', 'jobs', 'caps')} | {
            'freeze_sha256': mz.ec.sha256(OUT/'freeze.json')}
    else:
        result = run(stage)
        if result.get('stop', '').startswith('waiting:'):
            raise SystemExit(result['stop'])
        if stage == 'read':
            result = {k: result[k] for k in ('number', 'reading', 'qualifier', 'leads_to', 'order')}
    print(json.dumps(result, indent=2, allow_nan=False))
    return 2 if result.get('complete') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
