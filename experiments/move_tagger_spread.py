"""MV-49: how far does a seed move MV-36's encoder, and how often does a start stall?
MV-50: how many labelled documents does this encoder need?

The rules are frozen in rows MV-49 and MV-50 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by
design until a run lane starts it::

    python -m experiments.move_tagger_spread MV-49 {freeze, extra SEED ..., predict, read}
    python -m experiments.move_tagger_spread MV-50 {freeze, fit DRAW ..., predict, read}

``freeze`` and ``read`` run in the gate's Python; ``extra``, ``fit`` and ``predict`` in MV-36's training environment
under a lease for a card. Every stage after ``freeze`` refuses until the row's record stands on ``origin/main``. No
request to any language model; no corpus text, label or document id leaves the private output folders.

Everything is MV-36's own code in a private instance of ``move_tagger``; the stalled rule is MV-47's own function. No
file an earlier freeze pins is changed. ``extra`` is the script R313/A316 ran before this module existed
(``extra_seeds.py``): the same models under the same names, resumable; here it also asks for MV-49's record.

Memory: as MV-36's. One model is held at a time.

Points the rows leave open, settled here before any of these models was read on a test fold:

- A model is judged by MV-47's rule at epoch 3 of MV-36's 12. MV-50's smaller shares have longer schedules (the same
  number of updates), so there the rule looks at the epoch that stands at the same place in the schedule.
- Two sides of a split are the first seven and the next seven of the fifteen seeds in random order. A side's mean takes,
  fold by fold, its first models that did not stall; the variant ``as_trained`` takes its first ones whatever they did.
  A split in which a side cannot be filled is left out and counted.
- The leave-one-seed-out values of Z use the splits whose two sides do not hold that seed in any fold.
- MV-50's stored models lie in one folder per draw, each with a lock of its own, so that two jobs can run on two cards.
- A draw's order of documents depends on the draw and the test fold alone, so its shares are nested and a replaced
  model reads the same documents.
- The whole share has no draw of documents: its five models per fold are the first five of MV-49's seeds, by number,
  that did not stall, read from MV-49's stored predictions.
- In each resample of MV-50 the documents are resampled by MV-36's matrix and, for each share by itself, the five
  draws too.
"""
import argparse
import contextlib
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from experiments import move_tagger
from experiments import move_tagger_wide as wide
from experiments import preregistration

own = wide._private_module(move_tagger)  # MV-36's settings; ``schedule`` alone changes them, for one fit
mi, mt, mz, CLASSES, FOLDS = own.mi, own.mt, own.mz, own.CLASSES, own.FOLDS

GATES = {'MV-49': 'move_tagger_spread', 'MV-50': 'move_tagger_sizes'}
OUT = {'MV-49': mt.OUT.with_name('mv49-r313'), 'MV-50': mt.OUT.with_name('mv50-r313')}
MV36, MV36_FREEZE = move_tagger.OUT, wide.MV36_SHA256['freeze.json']
EXTRA = mt.OUT.with_name('mv36-extra-seeds-r313')
SEEDS = list(range(36004, 36019))
SPLITS, SIDE, MEANS, MAIN = 2000, 7, (1, 2, 3), 2
SHARES, WHOLE, DRAWS = (.25, .5, .75), 1., 5
BAR, MOST_LEFT_OUT = .02, .10
STALLED = dict(epoch_of_mv36s_12=wide.SETTINGS['stalled_epoch'], share=wide.SETTINGS['stalled_share'])
SETTINGS = {
    'MV-49': dict(seeds=SEEDS, splits=SPLITS, seeds_a_side=SIDE, means_of=list(MEANS), split_seed=49000,
                  stalled_interval_seed=49001, draws=own.DRAWS, stalled=STALLED, bar=BAR, trained=own.TRAINED_BAR,
                  most_splits_left_out=MOST_LEFT_OUT),
    'MV-50': dict(shares=list(SHARES), draws_of_documents=DRAWS, document_seed=50000, training_seed=50100, tries=5,
                  interval_seed=own.SETTINGS['interval_seed'], draw_interval_seed=50200, draws=own.DRAWS,
                  stalled=STALLED, bar=BAR, trained=own.TRAINED_BAR)}
READINGS = {
    'MV-49': {
        1: ('not decided: a model did not train', 'the planner decides'),
        2: ('0.02 is more than other seeds alone move a mean of two models',
            "MV-47's bar stands as it is, and MV-46's freeze may take 0.02 for means of two"),
        3: ('other seeds alone move a mean of two models by 0.02 or more',
            "MV-47's reading keeps its words and is reported with Z beside it; MV-46's freeze takes a bar of at least "
            'Z, or means of more models'),
        4: ('cannot tell whether seeds alone reach 0.02',
            "MV-47's reading is reported with Z beside it; MV-46's freeze takes means of three"),
    },
    'MV-50': {
        1: ('not decided: a model did not train', 'the planner decides'),
        2: ('the last doubling of documents still gives a gain worth having',
            'MV-44 plans for at least as many documents as here, and its freeze weighs more against their cost'),
        3: ('the last doubling of documents gives no gain worth having',
            "for this encoder's sake MV-44 need not label more than about half as many documents as here; its other "
            'reasons stand'),
        4: ('cannot tell at this size', 'the planner decides; MV-44 plans for as many documents as here'),
    },
}


# --- plan -----------------------------------------------------------------------------------------------------------

def scaled(epochs, whole, sections):
    """Epochs on ``sections`` sections that make as many updates as ``epochs`` on ``whole``, to the nearest epoch."""
    updates = [math.ceil(x / own.SETTINGS['sections_per_update']) for x in (whole, sections)]
    return max(1, math.floor(epochs * updates[0] / updates[1] + .5))


@contextlib.contextmanager
def schedule(epochs):
    """MV-36's warm-up and decay computed for another number of epochs, for what runs inside."""
    before = own.SETTINGS
    own.SETTINGS = before | dict(epochs=epochs)
    try:
        yield
    finally:
        own.SETTINGS = before


def subset(plan, test, draw, share):
    """The plan with no more units than those of the first ``share`` of the training documents in this draw's order."""
    docs = sorted(d for d, fold in plan.fold.items() if fold != test)
    order = np.random.default_rng([SETTINGS['MV-50']['document_seed'], draw, test]).permutation(len(docs))
    kept = {docs[i] for i in order[:math.floor(share * len(docs) + .5)]}
    return dataclasses.replace(plan, units=[u for u in plan.units if plan.sections[u['section']]['doc'] in kept])


def cells(draws=range(DRAWS)):
    return [(draw, share, test) for draw in draws for share in SHARES for test in range(FOLDS)]


def _sizes(plan, chosen):
    """Per share what its models read, without a document id: counts over the 25 cells, and a digest of the draws."""
    out, drawn = [], []
    for share in SHARES:
        rows = []
        for draw, _, test in [c for c in cells() if c[1] == share]:
            units, whole = subset(plan, test, draw, share).units, len(own.split(plan, test)[2])
            drawn.append([draw, share, test, [u['section'] for u in units]])
            rows.append((len({plan.sections[u['section']]['doc'] for u in units}), len(units),
                         int(sum((u['soft'].sum(1) > 0).sum() for u in units)),
                         scaled(own.SETTINGS['epochs'], whole, len(units)),
                         scaled(chosen[test][1], whole, len(units)) * math.ceil(len(units) / 2)))
        out.append(dict(share=share) | {
            name: dict(minimum=min(x), mean=round(float(np.mean(x)), 1), maximum=max(x))
            for name, x in zip(('documents', 'sections', 'labelled_sentences', 'schedule_epochs', 'updates'),
                               zip(*rows), strict=True)})
    whole = [own.split(plan, test)[2] for test in range(FOLDS)]
    labelled = [int(sum((u['soft'].sum(1) > 0).sum() for u in x)) for x in whole]
    return dict(shares=out, whole_labelled_sentences=labelled, drawn_sha256=own._digest(drawn))


def _build(row):
    own.names.check_digests(MV36, {'freeze.json': MV36_FREEZE})
    plan = own._build()
    before = plan.snapshot
    if json.loads(json.dumps(before)) != json.loads((MV36/'freeze.json').read_bytes()):
        raise SystemExit("refused: the plan is not MV-36's")
    names = [f"final-{test}-{own.SETTINGS['final_seeds'][0]}" for test in range(FOLDS)]
    lines = [own._stored(MV36, name, MV36_FREEZE) for name in names]
    if None in lines:
        raise SystemExit("refused: a final model of MV-36 is absent")
    plan.chosen = [(x['rate'], x['epochs']) for x in lines]
    kept = ('inputs_sha256', 'mv31_sha256', 'counts', 'token_ids_sha256', 'labels_sha256', 'model', 'environment')
    plan.snapshot = dict(
        row=row, module_sha256=mz.ec.sha256(__file__),
        reused_sha256=before['reused_sha256'] | {'move_tagger.py': before['module_sha256'],
                                                 'move_tagger_wide.py': mz.ec.sha256(wide.__file__)},
        mv36_sha256={'freeze.json': MV36_FREEZE} | {f'{n}.json': mz.ec.sha256(MV36/f'{n}.json') for n in names},
        **{k: before[k] for k in kept}, mv36_settings=own.SETTINGS, settings=SETTINGS[row], chosen=plan.chosen,
        class_share_loss=[round(wide.class_share_loss(own.split(plan, k)[2]), 6) for k in range(FOLDS)])
    if row == 'MV-50':
        plan.snapshot['sizes'] = _sizes(plan, plan.chosen)
    return plan


def freeze(row):
    if (OUT[row]/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    if any(x.name.startswith(('predictions', 'results')) for x in [*EXTRA.glob('*'), *OUT['MV-49'].glob('*')]):
        raise SystemExit('refused: a prediction of the extra seeds exists')
    plan = _build(row)
    OUT[row].mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(OUT[row]/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(row, record_root):
    gate, path = GATES[row], OUT[row]/'freeze.json'
    try:
        record = preregistration.require_confirmed(gate, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if not own.ms.on_main(Path(record_root)/f'{gate}.json'):
        raise SystemExit(f'refused: the confirmed record of {row} is not merged to main')
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != mz.ec.sha256(__file__):
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build(row)
    if json.loads(json.dumps(plan.snapshot)) != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- models ---------------------------------------------------------------------------------------------------------

def _tell(name, line, left):
    minutes = math.ceil(left * line['seconds'] / 60)
    print(f"{name}: {line['seconds']:.0f} s; about {minutes} min left in this job if no further model stalls: "
          f"gq revise {os.environ.get('GQ_LEASE')} --remaining {max(1, minutes)}m", file=sys.stderr, flush=True)


def _extra(plan, _, seeds):
    if not seeds or not set(seeds) <= set(SEEDS):
        raise SystemExit(f'refused: seeds {SEEDS[0]} to {SEEDS[-1]}')
    EXTRA.mkdir(mode=0o700, exist_ok=True)
    with own.mv18._exclusive(EXTRA):
        engine = own._engine()
        absent = [(seed, test) for seed in seeds for test in range(FOLDS)
                  if own._stored(EXTRA, f'final-{test}-{seed}', MV36_FREEZE) is None]
        for i, (seed, test) in enumerate(absent, 1):
            name = f'final-{test}-{seed}'
            own._model(plan, EXTRA, MV36_FREEZE, engine, name, test, 'soft', seed, *plan.chosen[test])
            _tell(name, own._stored(EXTRA, name, MV36_FREEZE), len(absent) - i)
    return dict(complete=seeds)


def _checked(folder, name, digest, want, weights):
    """The stored line of a model, or None; refuses one trained otherwise or, if asked, without its weights."""
    line = own._stored(folder, name, digest)
    if line is None:
        return None
    if {k: line.get(k) for k in want} != want:
        raise SystemExit(f'refused: {name} was not trained as the row says')
    path = folder/f'{name}.safetensors'
    if weights and (not path.is_file() or mz.ec.sha256(path) != line['weights_sha256']):
        raise SystemExit(f'refused: the weights of {name} are absent or others')
    return line


def extra_lines(plan, weights=False):
    """[test fold][seed]: the line of every extra model with the rule's verdict; refuses unless all 75 stand."""
    out = []
    for test in range(FOLDS):
        base, (rate, epochs) = wide.class_share_loss(own.split(plan, test)[2]), plan.chosen[test]
        out.append([])
        for seed in SEEDS:
            name = f'final-{test}-{seed}'
            line = _checked(EXTRA, name, MV36_FREEZE,
                            dict(test_fold=test, seed=seed, rate=rate, epochs=epochs, kind='soft'), weights)
            if line is None:
                raise SystemExit(f'refused: {name} is absent')
            out[-1].append(line | dict(name=name, stalled=wide.stalled(line, base)))
    return out


def _cell(plan, digest, cell, engine=None, weights=False):
    """The models of one draw, share and test fold until one did not stall, trained where absent or, without an
    engine, refused."""
    draw, share, test = cell
    folder, less = OUT['MV-50']/f'draw-{draw}', subset(plan, test, draw, share)
    units, whole = own.split(less, test)[2], len(own.split(plan, test)[2])
    base, (rate, epochs) = wide.class_share_loss(units), plan.chosen[test]
    length, stop, judged = (scaled(x, whole, len(units))
                            for x in (own.SETTINGS['epochs'], epochs, STALLED['epoch_of_mv36s_12']))
    first = SETTINGS['MV-50']['training_seed'] + 10 * draw

    def line_of(seed):
        name = f'share-{round(100 * share)}-{test}-{seed}'
        want = dict(test_fold=test, seed=seed, rate=rate, epochs=stop, kind='soft')
        line = _checked(folder, name, digest, want, weights)
        if line is None:
            if engine is None:
                raise SystemExit(f'refused: {folder.name}/{name} is absent')
            with schedule(length):
                own._model(less, folder, digest, engine, name, test, 'soft', seed, rate, stop)
            line = _checked(folder, name, digest, want, weights)
            left = sum(not any(folder.glob(f'share-{round(100 * q)}-{k}-*.json')) for _, q, k in cells([draw]))
            _tell(f'{folder.name}/{name}', line, left)
        return line | dict(name=f'{folder.name}/{name}', draw=draw, share=share,
                           stalled=wide.stalled(line, base, judged))
    return wide.chain(range(first, first + SETTINGS['MV-50']['tries']), 1, line_of)


def _fit(plan, digest, draws):
    """One job: every share and fold of these draws. Resumable: what is stored is not trained again."""
    if not draws or not set(draws) <= set(range(DRAWS)):
        raise SystemExit(f'refused: draws 0 to {DRAWS - 1}')
    engine, made = own._engine(), 0
    for draw in draws:
        folder = OUT['MV-50']/f'draw-{draw}'
        folder.mkdir(mode=0o700, exist_ok=True)
        with own.mv18._exclusive(folder):
            made += sum(len(_cell(plan, digest, cell, engine)) for cell in cells([draw]))
    return dict(complete=draws, models=made)


# --- the one place where a test fold is read --------------------------------------------------------------------------

def _save(out, digest, engine, began, final, models):
    path = out/'predictions.npz'
    with tempfile.NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as fh:
        np.savez(fh, final=final)
    os.replace(fh.name, path)
    own._keep(out, 'predictions', digest, engine, began, models=models, predictions_sha256=mz.ec.sha256(path))


def _held_out(plan, engine, path, test, into):
    units = own.split(plan, test)[3]
    net = engine.load(path)
    for u, p in zip(units, engine.probabilities(net, units), strict=True):
        into[slice(*u['span'])] = p


def _named(lines):
    return [[x['name'], x['weights_sha256']] for x in lines]


def _predict(row, plan, digest):
    """After every model of the row stands with its weights, and not before."""
    out, total = OUT[row], sum(x['sentences'] for x in plan.sections)
    if own._stored(out, 'predictions', digest) is not None:
        return dict(complete=True)
    if row == 'MV-49':
        folds = extra_lines(plan, weights=True)
        jobs = [(i, test, EXTRA, folds[test][i]) for test in range(FOLDS) for i in range(len(SEEDS))]
        final = np.full((len(SEEDS), total, len(CLASSES)), np.nan)
    else:
        lines = {cell: _cell(plan, digest, cell, weights=True) for cell in cells()}
        if any(x[-1]['stalled'] for x in lines.values()):
            return dict(complete=True, predictions='none: a cell has no model that did not stall')
        jobs = [((SHARES.index(share), draw), test, out, lines[draw, share, test][-1])
                for draw, share, test in cells()]
        final = np.full((len(SHARES), DRAWS, total, len(CLASSES)), np.nan)
    engine, began = own._engine(), time.time()
    for at, test, folder, line in jobs:
        _held_out(plan, engine, folder/f"{line['name']}.safetensors", test, final[at])
    _save(out, digest, engine, began, final, _named(line for *_, line in jobs))
    return dict(complete=True, models=len(jobs))


def _predictions(row, digest, lines):
    line, path = own._stored(OUT[row], 'predictions', digest), OUT[row]/'predictions.npz'
    if line is None or not path.is_file() or mz.ec.sha256(path) != line['predictions_sha256'] \
            or line['models'] != _named(lines):
        raise SystemExit(f'refused: the predictions of {row} are not complete')
    with np.load(path) as stored:
        return stored['final']


# --- MV-49's figures --------------------------------------------------------------------------------------------------

def side(order, stalled, number):
    """Per fold the first ``number`` seeds of ``order`` that did not stall there (``stalled`` None: the first ones);
    None if a fold has too few."""
    out = [[int(i) for i in order if stalled is None or not stalled[test][i]][:number] for test in range(FOLDS)]
    return out if all(len(x) == number for x in out) else None


def spread(p, truth, fold, stalled):
    """``p``: (seeds, agreed sentences, 9) held out; ``fold`` of each sentence; ``stalled``: (folds, seeds). Per
    variant and size of the mean: how far two disjoint means lie apart in pooled kappa, over random splits."""
    def one(chosen):
        mean = np.empty(p.shape[1:])
        for test, seeds in enumerate(chosen):
            mean[fold == test] = p[np.ix_(seeds, fold == test)].mean(0)
        return mi.kappa(own.classes(mean), truth)
    rng = np.random.default_rng(SETTINGS['MV-49']['split_seed'])
    orders, out = [rng.permutation(len(SEEDS)) for _ in range(SPLITS)], {}
    for variant, verdicts in (('rule', stalled), ('as_trained', None)):
        out[variant] = {}
        for number in MEANS:
            gaps, used = [], []
            for order in orders:
                sides = [side(x, verdicts, number) for x in (order[:SIDE], order[SIDE:2 * SIDE])]
                if None not in sides:
                    gaps.append(one(sides[0]) - one(sides[1]))
                    used.append({i for x in sides for seeds in x for i in seeds})
            far = np.abs(gaps)
            z = lambda x: float(np.percentile(x, 95, method='linear')) if len(x) else None
            without = [z(far[[i not in u for u in used]]) for i in range(len(SEEDS))] if len(far) else []
            without = [x for x in without if x is not None]
            out[variant][number] = dict(
                Z=z(far), without_one_seed=[min(without), max(without)] if without else [None, None],
                sd_of_one_mean=float(np.std(gaps) / math.sqrt(2)) if gaps else None,
                share_at_or_over_bar=float(np.mean(far >= BAR)) if gaps else None, left_out=SPLITS - len(gaps))
    return out


def stall_share(stalled):
    """The share of stalled starts; its interval resamples whole seeds, since a seed's five models share a start."""
    by_seed = np.asarray(stalled).mean(0)
    draws = np.random.default_rng(SETTINGS['MV-49']['stalled_interval_seed']).integers(
        0, len(by_seed), size=(SETTINGS['MV-49']['draws'], len(by_seed)))
    return dict(models=int(np.size(stalled)), stalled=int(np.sum(stalled)), share=float(np.mean(stalled)),
                by_fold=np.sum(stalled, 1).tolist(), by_seed=dict(zip(map(str, SEEDS), np.sum(stalled, 0).tolist())),
                **own.probe._interval(by_seed[draws].mean(1)))


def _untrained(lines):
    """Why a model that counts did not train, one line each; a stalled one is the other fault."""
    out = []
    for x in lines:
        if not x['finite']:
            out.append(f"{x['name']}: a loss that is no number")
        elif not x['stalled'] and not (x['agreement'] is not None and x['agreement'] >= own.TRAINED_BAR):
            out.append(f"{x['name']}: under the floor of {own.TRAINED_BAR} on its own training sentences")
    return out


def _reading(row, number, why):
    text, leads_to = READINGS[row][number]
    return dict(number=number, text=text, qualifier=own.QUALIFIER, why=why, leads_to=leads_to,
                order='unaudited; the D-023 audit comes before this reading is reported')


def decide_spread(why, main):
    """MV-49's readings in its order. ``main``: the spread of means of two under the rule."""
    if why:
        return _reading('MV-49', 1, why)
    values = [main['Z'], *main['without_one_seed']]
    return _reading('MV-49', 2 if max(values) < BAR else 3 if min(values) >= BAR else 4, [])


def _agreed(plan):
    rows, truth = wide._agreed(plan)
    return [r['n'] for r in rows], truth, [r['doc'] for r in rows]


def _read_spread(plan, digest):
    folds = extra_lines(plan)
    lines = [x for fold in folds for x in fold]
    final = _predictions('MV-49', digest, lines)
    at, truth, docs = _agreed(plan)
    fold, p = np.array([plan.fold[d] for d in docs]), final[:, at]
    stalled = np.array([[x['stalled'] for x in fold] for fold in folds])
    figs, why = spread(p, truth, fold, stalled), _untrained(lines)
    if figs['rule'][MAIN]['left_out'] > MOST_LEFT_OUT * SPLITS:
        why.append('more than a tenth of the splits have too few models that did not stall')
    given = [own.classes(x) for x in p]
    of = lambda x, test: [v for v, k in zip(x, fold, strict=True) if k == test]
    return dict(
        reading=decide_spread(why, figs['rule'][MAIN]), figures=figs, stalled=stall_share(stalled),
        beside_deciding_nothing=dict(
            each_seed_as_trained={str(seed): mi.kappa(g, truth) for seed, g in zip(SEEDS, given, strict=True)},
            each_model=[dict(test_fold=test, seed=seed, stalled=bool(stalled[test][i]),
                             kappa=mi.kappa(of(given[i], test), of(truth, test)))
                        for test in range(FOLDS) for i, seed in enumerate(SEEDS)]),
        models=lines)


# --- MV-50's figures --------------------------------------------------------------------------------------------------

def sizes(given, truth, docs):
    """``given``: {share: its five draws' classes on the agreed sentences}. Per share the mean kappa of one model, and
    what the whole gives more."""
    ids = {doc: i for i, doc in enumerate(sorted(set(docs)))}
    weights = mz.resample_counts(len(ids), own.DRAWS, SETTINGS['MV-50']['interval_seed'])[:, [ids[d] for d in docs]]
    picks = np.random.default_rng(SETTINGS['MV-50']['draw_interval_seed']).integers(
        0, DRAWS, size=(len(weights), len(given), DRAWS))
    point, samples = {}, {}
    for i, (share, draws) in enumerate(given.items()):
        point[share] = [mi.kappa(x, truth) for x in draws]
        table = np.array([[mi.kappa(x, truth, w) for x in draws] for w in weights])
        samples[share] = np.take_along_axis(table, picks[:, i], 1).mean(1)
    mean = {share: float(np.mean(x)) for share, x in point.items()}
    of = lambda figure, x: dict(figure=figure if math.isfinite(figure) else None, **own.probe._interval(x))
    return dict(
        kappa={q: of(mean[q], samples[q]) | dict(each_draw=point[q], sd_of_draws=float(np.std(point[q], ddof=1)))
               for q in given},
        gain={q: of(mean[WHOLE] - mean[q], samples[WHOLE] - samples[q]) for q in given if q != WHOLE})


def decide_sizes(why, gain):
    """MV-50's readings in its order. ``gain``: the whole less the half."""
    if why:
        return _reading('MV-50', 1, why)
    figure, (low, high) = gain['figure'], gain['interval']
    if None not in (figure, low) and low > 0 and figure >= BAR:
        return _reading('MV-50', 2, [])
    return _reading('MV-50', 3 if high is not None and high < BAR else 4, [])


def _read_sizes(plan, digest, record_root):
    lines = {cell: _cell(plan, digest, cell) for cell in cells()}
    last, trained = [x[-1] for x in lines.values()], [y for x in lines.values() for y in x]
    why = _untrained(last) + [f"draw {x['draw']}, share {x['share']}, fold {x['test_fold']}: every try stalled"
                              for x in last if x['stalled']]
    folds = extra_lines(plan)
    whole = [[i for i, x in enumerate(fold) if not x['stalled']][:DRAWS] for fold in folds]
    for test, chosen in enumerate(whole):
        why += _untrained(folds[test][i] for i in chosen)
        if len(chosen) < DRAWS:
            why.append(f'fold {test}: {len(chosen)} models on all documents that did not stall')
    figs = None
    if not any(x['stalled'] for x in last) and min(map(len, whole)) == DRAWS:
        all_extra = _predictions('MV-49', _confirmed('MV-49', record_root)[1], [x for fold in folds for x in fold])
        final = _predictions('MV-50', digest, last)
        at, truth, docs = _agreed(plan)
        fold, given = np.array([plan.fold[d] for d in docs]), {}
        for i, share in enumerate(SHARES):
            given[share] = [own.classes(x[at]) for x in final[i]]
        mean = np.full((DRAWS, len(at), len(CLASSES)), np.nan)
        for test, chosen in enumerate(whole):
            mean[:, fold == test] = all_extra[chosen][:, np.array(at)[fold == test]]
        given[WHOLE] = [own.classes(x) for x in mean]
        figs = sizes(given, truth, docs)
    hits = lambda some: dict(models=len(some), stalled=sum(x['stalled'] for x in some))
    return dict(
        reading=decide_sizes(why, figs and figs['gain'][.5]), figures=figs,
        stalled=[dict(share=q) | hits([x for x in trained if x['share'] == q]) for q in SHARES],
        whole_seeds=[[SEEDS[i] for i in chosen] for chosen in whole], sizes=plan.snapshot['sizes'], models=trained)


def _read(row, plan, digest, record_root):
    path = OUT[row]/'results.json'
    if path.exists():
        raise SystemExit('refused: results.json exists')
    found = _read_spread(plan, digest) if row == 'MV-49' else _read_sizes(plan, digest, record_root)
    mt._publish(path, own._plain(dict(
        row=row, freeze_sha256=digest, **found, counts=plan.snapshot['counts'], lease=os.environ.get('GQ_LEASE'),
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        numpy=np.__version__)))
    return {k: found[k] for k in ('reading', 'figures', 'stalled')} | dict(results_sha256=mz.ec.sha256(path))


# --- commands -------------------------------------------------------------------------------------------------------

STAGES = {'MV-49': ('freeze', 'extra', 'predict', 'read'), 'MV-50': ('freeze', 'fit', 'predict', 'read')}


def run(row, stage, numbers=(), record_root=preregistration.DEFAULT_ROOT):
    plan, digest = _confirmed(row, record_root)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    if stage in ('extra', 'fit'):  # each holds a lock of its own, so that two jobs can run
        return dict(extra=_extra, fit=_fit)[stage](plan, digest, list(numbers))
    with own.mv18._exclusive(OUT[row]):
        return _predict(row, plan, digest) if stage == 'predict' else _read(row, plan, digest, record_root)


def main(argv=None):
    parser = argparse.ArgumentParser(description='MV-49 and MV-50: seeds and sizes of MV-36\'s encoder')
    parser.add_argument('row', choices=list(GATES))
    parser.add_argument('stage', choices=['freeze', 'extra', 'fit', 'predict', 'read'])
    parser.add_argument('numbers', type=int, nargs='*', help='seeds for extra, draws for fit')
    asked = parser.parse_args(argv)
    if asked.stage not in STAGES[asked.row] or bool(asked.numbers) != (asked.stage in ('extra', 'fit')):
        parser.error(f'{asked.row} has the stages {", ".join(STAGES[asked.row])}; numbers go with extra and fit')
    if asked.stage == 'freeze':
        result = freeze(asked.row) | dict(freeze_sha256=mz.ec.sha256(OUT[asked.row]/'freeze.json'))
    else:
        result = run(asked.row, asked.stage, asked.numbers)
    print(json.dumps(own._plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
