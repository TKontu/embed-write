"""MV-47: does MV-36's encoder get better on the old moves with higher learning rates, more epochs and a check for a
stalled start (D-101)?

The rule is frozen in row MV-47 of ``docs/todo-09-corpus.md``, with the planner's ruling of PR #1368
(issuecomment-7691607413). Caller: its own command line, unwired by design until step 2 runs it::

    python -m experiments.move_tagger_wide {freeze,smoke,fit,read}

``freeze`` and ``read`` run in the gate's Python, ``smoke`` and ``fit`` in MV-36's training environment under a lease
for a card and ``cpu:8``. Every stage after ``freeze`` refuses until the confirmed record stands on ``origin/main``.
No request to any language model; no corpus text, label or document id leaves the private output folder.

Everything the row leaves as in MV-36 is MV-36's own code, run in a private instance of ``move_tagger`` whose settings
alone are changed; that module and its callers are untouched, and what its docstring settles holds here. ``freeze`` and
every later stage rebuild MV-36's plan and stop unless it equals MV-36's freeze whole: population, labels, folds,
token ids, weights, environment, code and all its settings but the five the row changes.

Memory: as MV-36's. One model is held at a time.

Points the row leaves open, settled here before any fit on the stored labels:

- The class shares are the mean target over all sentences with a target in the sections that model trains on, each
  sentence counting once. The share loss is then taken as the stored epoch loss is: per section the mean over its
  sentences with a target, then the mean over sections. The bar is 0.95 of it, and a loss at the bar is stalled.
- Epoch 3 is the third epoch of training, also for a final model stopped after a chosen number of epochs. One stopped
  after fewer is judged on its last.
- A model whose loss stops being a number before it has finished epoch 3 is not stalled: that is the other fault, the
  row has reading (1) for it, and a replacement would hide it. So a final model of that kind counts and gives reading
  (1); a search model of that kind keeps its curve, whose missing kappas count as lowest, as in MV-36.
- A stalled model is trained to its end like any other. A search model is stored as its losses and its curve, not its
  weights, as in MV-36; a final model with its weights, also a stalled one.
- Replacements go by seed: the first three seeds are trained, then the next one for as long as fewer than three models
  of the fold are not stalled and a seed is left. A stalled replacement uses up one of the two. The three that count
  stand in the order of their seed numbers; T2' is the mean of the first two of them (the planner's ruling).
- A fold with no rate left gets no final model. The other folds are trained all the same, because the row hands on how
  often the stalled rule was met. If any fold is short, nothing is predicted: no test-fold figure exists, ``read`` gives
  reading (1) with its reason and no figures.
- A stalled final model is never read on its test fold.
- (a), R, R3 and R0 share one resampling matrix (MV-36's 36100) and Q has MV-36's second (36101). P is not among the
  row's figures and arm C is not refitted.
- T0 and MV-36's three come from its stored probabilities. ``freeze`` computes T0's one published figure and stops
  unless it is 0.711; ``read`` stops unless MV-36's three give the figure stored in its result.
- The count on MV-36's fifteen final models rests on their stored training losses and on the share loss of their own
  training folds. Another count than the expected one is reported and stops nothing.
- The share losses in the freeze are rounded to six places, since it is rebuilt by two builds of the same arithmetic;
  the rule itself uses them unrounded.
- Beside: "each seed alone" is pooled over the folds by place among the three that count (the seeds differ between
  folds once one is replaced), and each model alone on its own test fold. The times of MV-36 per section are not taken
  again: the model has the same size.
- ``fit`` tells its pace after every model it trains, in sections read for training, with the time left if no further
  model stalls, so that the lease can be revised.
"""
import argparse
from importlib.util import module_from_spec
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

from experiments import move_tagger
from experiments import preregistration


def _private_module(original):
    """The pinned source with globals of its own, so that its callers keep MV-36's settings."""
    module = module_from_spec(original.__spec__)
    original.__spec__.loader.exec_module(module)
    return module


tagger = _private_module(move_tagger)
mi, ms, mt, mz, CLASSES, FOLDS = (getattr(tagger, x) for x in ('mi', 'ms', 'mt', 'mz', 'CLASSES', 'FOLDS'))

GATE = 'move_tagger_wide'
OUT = mt.OUT.with_name('mv47-r313')
MV36 = move_tagger.OUT
MV36_SHA256 = {
    'freeze.json': 'e3d5c46573140ddce271a14b75e46b528dfc595a1cfbd008ff311cd9d030a0b1',
    'results.json': 'a8026de1801e8797ce235f7ba11747e00907651dc62ccb4e036ba67a5e2c4aef',
    'predictions.npz': '4661a84afea71158619d975f81043f0379728f348d0caae1ca48044cd21b00a6'}
MV36_SETTINGS = move_tagger.SETTINGS
T0_SEEDS, T0_KAPPA = [36002, 36003], .711
SETTINGS = {k: v for k, v in MV36_SETTINGS.items() if k != 'agreed_only_seed'} | dict(
    rates=[1e-4, 2e-4, 3e-4], epochs=24, search_seed=47000, search_refit_seeds=[47100, 47101],
    final_seeds=[47001, 47002, 47003], final_replacement_seeds=[47004, 47005], stalled_epoch=3, stalled_share=.95)
tagger.SETTINGS = SETTINGS  # what MV-36's training loop, schedule and smoke read
COUNTED = len(SETTINGS['final_seeds'])
BARS = dict(R=.02, R_lower_end=0., trained=move_tagger.TRAINED_BAR)
READINGS = {
    1: ('not decided: a model did not train', 'the planner decides'),
    2: ('a wider search gives a better tagger on the old moves',
        "MV-46's freeze takes this grid, and T2 beside MV-36's baseline"),
    3: ('a wider search gives no gain worth having',
        "for MV-46's freeze 1e-4 stays in the middle of its grid and 12 epochs do"),
    4: ('cannot tell at this size', 'the planner decides'),
}


# --- the stalled start ----------------------------------------------------------------------------------------------

def class_share_loss(units):
    """The epoch loss of a model that gives every sentence the class shares of these units' own targets."""
    pooled = np.concatenate([u['soft'] for u in units]).sum(0)
    share = pooled / pooled.sum()
    log = np.log(np.where(share > 0, share, 1))  # a class no target has adds nothing
    has = [u['soft'][u['soft'].sum(1) > 0] for u in units]
    return float(np.mean([-(x @ log).mean() if len(x) else 0. for x in has]))


def judged_loss(line, epoch=None):
    """The loss the rule looks at, or None if it stopped being a number before the epoch was finished."""
    epoch = epoch or SETTINGS['stalled_epoch']
    if not line['losses'] or not line['finite'] and len(line['losses']) < epoch:
        return None
    return line['losses'][min(epoch, len(line['losses'])) - 1]


def stalled(line, base, epoch=None):
    loss = judged_loss(line, epoch)
    return loss is not None and loss >= SETTINGS['stalled_share'] * base


def chain(seeds, wanted, line_of):
    """The models of ``seeds`` in order, until ``wanted`` of them are not stalled or no seed is left."""
    lines = []
    for seed in seeds:
        if sum(not x['stalled'] for x in lines) == wanted:
            break
        lines.append(line_of(seed))
    return lines


# --- plan -----------------------------------------------------------------------------------------------------------

def _mv36():
    """MV-36's stored held-out probabilities (seeds, frame sentences, 9) and its figure (a)."""
    tagger.names.check_digests(MV36, MV36_SHA256)
    with np.load(MV36/'predictions.npz') as stored:
        return stored['final'], json.loads((MV36/'results.json').read_bytes())['figures']['a']['figure']


def _agreed(plan):
    """The rows whose two readers gave the same move, and that move."""
    kept = [(r, x) for r, x in zip(plan.rows, plan.labels, strict=True) if x is not None]
    return [r for r, _ in kept], [x for _, x in kept]


def _classes(final, rows):
    """Classes of the mean of some models' probabilities."""
    return tagger.classes(final[:, [r['n'] for r in rows]].mean(0))


def _t0(final):
    return final[[MV36_SETTINGS['final_seeds'].index(s) for s in T0_SEEDS]]


def stalled_before(plan):
    """How many of MV-36's final models the rule calls stalled, at two epochs; their lines' digests."""
    lines, digests = [], {}
    for test in range(FOLDS):
        base = class_share_loss(tagger.split(plan, test)[2])
        for seed in MV36_SETTINGS['final_seeds']:
            name = f'final-{test}-{seed}'
            line = tagger._stored(MV36, name, MV36_SHA256['freeze.json'])
            if line is None:
                raise SystemExit(f"refused: MV-36's {name} is absent")
            digests[f'{name}.json'] = mz.ec.sha256(MV36/f'{name}.json')
            lines.append((seed, base, line))

    def at(epoch):
        share = [(round(judged_loss(line, epoch) / base, 6), stalled(line, base, epoch)) for _, base, line in lines]
        return dict(
            stalled=sum(s for _, s in share),
            by_seed={str(seed): sum(s for (_, s), (of, *_) in zip(share, lines) if of == seed)
                     for seed in MV36_SETTINGS['final_seeds']},
            lowest_share_of_a_stalled_model=min((x for x, s in share if s), default=None),
            highest_share_of_another=max((x for x, s in share if not s), default=None))
    return dict(models=len(lines), epoch_2=at(2), epoch_3=at(3)), digests


def _build():
    tagger.names.check_digests(MV36, MV36_SHA256)
    plan = tagger._build()
    before = plan.snapshot | dict(settings=MV36_SETTINGS)
    if json.loads(json.dumps(before)) != json.loads((MV36/'freeze.json').read_bytes()):
        raise SystemExit("refused: the plan is not MV-36's")
    rows, truth = _agreed(plan)
    if (got := round(mi.kappa(_classes(_t0(_mv36()[0]), rows), truth), 3)) != T0_KAPPA:
        raise SystemExit(f'refused: T0 gives {got}, not {T0_KAPPA}')
    count, lines = stalled_before(plan)
    kept = ('inputs_sha256', 'mv31_sha256', 'counts', 'tokens_per_section', 'sections_cut', 'token_ids_sha256',
            'labels_sha256', 'model', 'environment')
    plan.snapshot = dict(
        row='MV-47', module_sha256=mz.ec.sha256(__file__),
        reused_sha256=before['reused_sha256'] | {'move_tagger.py': before['module_sha256']},
        mv36_sha256=MV36_SHA256 | lines, **{k: before[k] for k in kept}, settings=SETTINGS, bars=BARS,
        T0=dict(seeds=T0_SEEDS, kappa=got), mv36_stalled=count,
        class_share_loss=[dict(fold=k, search=round(class_share_loss(inner), 6),
                               final=round(class_share_loss(whole), 6))
                          for k in range(FOLDS) for inner, _, whole, _ in [tagger.split(plan, k)]])
    return plan


def freeze(out=OUT):
    if (out/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(out/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(out, record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if not ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = out/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != mz.ec.sha256(__file__):
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build()
    if json.loads(json.dumps(plan.snapshot)) != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- fits -----------------------------------------------------------------------------------------------------------

def left(plan, out, chosen):
    """Sections still to be read for training if no further model stalls. ``chosen``: {test fold: (rate, epochs) or
    None}; a fold whose search is not finished counts with the whole schedule."""
    total, whole = 0, SETTINGS['epochs']
    for test in range(FOLDS):
        inner, _, training, _ = tagger.split(plan, test)
        total += whole * len(inner) * sum(not (out/f"search-{test}-{i}-{SETTINGS['search_seed']}.json").exists()
                                          for i in range(len(SETTINGS['rates'])))
        pair = chosen.get(test, (None, whole))
        total += (pair[1] if pair else 0) * len(training) * sum(
            not (out/f'final-{test}-{seed}.json').exists() for seed in SETTINGS['final_seeds'])
    return total


def _tell(plan, out, chosen, name, line, sections):
    seconds = max(line['seconds'], .1)
    pace = max(len(line['losses']), 1) * sections / seconds
    minutes = max(1, math.ceil(left(plan, out, chosen) / pace / 60))
    print(f"{name}: {seconds:.0f} s, {pace:.1f} sections a second; about {minutes} min left if no further model "
          f"stalls: gq revise {os.environ.get('GQ_LEASE')} --remaining {minutes}m", file=sys.stderr, flush=True)


def _line(plan, out, digest, engine, chosen, name, units, base, make):
    """The stored line of a model with the rule's verdict; without an engine an absent one refuses."""
    line = tagger._stored(out, name, digest)
    if line is None:
        if engine is None:
            raise SystemExit(f'refused: {name} is absent')
        make(name)
        line = tagger._stored(out, name, digest)
        _tell(plan, out, chosen, name, line, len(units))
    return dict(name=name, share_of_class_share_loss=None if judged_loss(line) is None else judged_loss(line) / base,
                stalled=stalled(line, base)) | line


def _search(plan, out, digest, engine, chosen, test):
    """One fold's search: per rate its models and the curve of the first that is not stalled; the chosen pair."""
    training, aside, _, _ = tagger.split(plan, test)
    base, rates = class_share_loss(training), []
    for number, rate in enumerate(SETTINGS['rates']):
        def line_of(seed):
            def make(name):
                began, curve = time.time(), []

                def after(net):
                    given, agreed = tagger._against_agreed(engine, net, aside)
                    curve.append(float('nan') if None in given else mi.kappa(given, agreed))
                _, info = engine.train(training, 'soft', rate, seed, SETTINGS['epochs'], after)
                curve += [float('nan')] * (SETTINGS['epochs'] - len(curve))
                tagger._keep(out, name, digest, engine, began, test_fold=test, set_aside=tagger.set_aside(test),
                             rate=rate, seed=seed, kappa=curve, **info)
            return _line(plan, out, digest, engine, chosen, f'search-{test}-{number}-{seed}', training, base, make)
        lines = chain([SETTINGS['search_seed'], *SETTINGS['search_refit_seeds']], 1, line_of)
        rates.append(dict(rate=rate, lines=lines, curve=next((x for x in lines if not x['stalled']), None)))
    curves = {r['rate']: r['curve']['kappa'] for r in rates if r['curve']}
    return dict(test_fold=test, rates=rates, pair=tagger.pick(curves) if curves else None)


def _finals(plan, out, digest, engine, chosen, test):
    """One fold's final models in the order of their seeds. Without an engine the weights are checked too."""
    if chosen[test] is None:
        return []
    units = tagger.split(plan, test)[2]
    base, (rate, epochs) = class_share_loss(units), chosen[test]

    def line_of(seed):
        line = _line(plan, out, digest, engine, chosen, f'final-{test}-{seed}', units, base,
                     lambda name: tagger._model(plan, out, digest, engine, name, test, 'soft', seed, rate, epochs))
        if (line['rate'], line['epochs']) != (rate, epochs):
            raise SystemExit(f"refused: {line['name']} was not trained at the chosen pair")
        if engine is None:
            weights = out/f"{line['name']}.safetensors"
            if not weights.is_file() or mz.ec.sha256(weights) != line['weights_sha256']:
                raise SystemExit(f"refused: the weights of {line['name']} are absent or others")
        return line
    return chain([*SETTINGS['final_seeds'], *SETTINGS['final_replacement_seeds']], COUNTED, line_of)


def _models(plan, out, digest, engine=None):
    """Every search, then every final model, trained where one is missing or, without an engine, refused."""
    chosen, searches = {}, []
    for test in range(FOLDS):
        searches.append(_search(plan, out, digest, engine, chosen, test))
        chosen[test] = searches[-1]['pair']
    return searches, [_finals(plan, out, digest, engine, chosen, test) for test in range(FOLDS)]


def counted(finals):
    return [[x for x in lines if not x['stalled']] for lines in finals]


def short_folds(searches, finals):
    """Why a fold is left without its three models, one line each."""
    return [f"fold {s['test_fold']}: " + ('no rate left in its search' if s['pair'] is None else
                                          f'{len(lines)} models that did not stall')
            for s, lines in zip(searches, counted(finals), strict=True) if len(lines) < COUNTED]


def _predict(plan, out, digest, engine):
    """The held-out probabilities of every frame sentence by the models that count; the one place where a test fold is
    read, after every final model stands with its weights."""
    searches, finals = _models(plan, out, digest)
    if short_folds(searches, finals) or tagger._stored(out, 'predictions', digest) is not None:
        return searches, finals
    began, total = time.time(), sum(s['sentences'] for s in plan.sections)
    final = np.full((COUNTED, total, len(CLASSES)), np.nan)
    for test, lines in enumerate(counted(finals)):
        units = tagger.split(plan, test)[3]
        for i, line in enumerate(lines):
            net = engine.load(out/f"{line['name']}.safetensors")
            for u, p in zip(units, engine.probabilities(net, units), strict=True):
                final[i, slice(*u['span'])] = p
    path = out/'predictions.npz'
    with tempfile.NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as fh:
        np.savez(fh, final=final)
    os.replace(fh.name, path)
    tagger._keep(out, 'predictions', digest, engine, began, sentences=total,
                 models=[[x['name'] for x in lines] for lines in counted(finals)],
                 predictions_sha256=mz.ec.sha256(path))
    return searches, finals


def _fit(plan, out, digest):
    """Resumable: what is stored is not trained again."""
    if not (tagger._stored(out, 'smoke', digest) or {}).get('finite'):
        raise SystemExit('refused: a smoke that passed comes first')
    engine = tagger._engine()
    _models(plan, out, digest, engine)
    searches, finals = _predict(plan, out, digest, engine)
    return dict(complete=True, search_models=sum(len(r['lines']) for s in searches for r in s['rates']),
                final_models=sum(map(len, finals)), short_folds=short_folds(searches, finals))


# --- figures --------------------------------------------------------------------------------------------------------

def figures(given, L, truth, docs, mv20):
    """(a), R, R3, R0 and Q, all lists over the agreed sentences. ``given``: the classes of T2 (all three models), of
    'two' (T2'), of T0 and of MV-36's 'three'. ``mv20``: whether the sentence is of MV-20's sections."""
    def first(w):
        k = {name: mi.kappa(x, truth, w) for name, x in given.items()}
        return dict(a=k['T2'], R=k['two'] - k['T0'], R3=k['T2'] - k['T0'], R0=k['T2'] - k['three'])
    at = [i for i, here in enumerate(mv20) if here and L[i] is not None]
    t, l, g = ([x[i] for i in at] for x in (given['T2'], L, truth))
    return tagger.resampled(docs, SETTINGS['interval_seed'], first) | tagger.resampled(
        [docs[i] for i in at], SETTINGS['interval_seed_mv20'],
        lambda w: dict(Q=mi.kappa(t, g, w) - mi.kappa(l, g, w)))


def decide(models, short, figs):
    """The row's readings in its order, on unrounded figures; a figure that is not a number meets no bar. ``models``:
    the lines of those that count; ``short``: why a fold lacks its three."""
    why = list(short)
    for m in models:
        if not m['finite']:
            why.append(f"fold {m['test_fold']}, seed {m['seed']}: a loss that is no number")
        elif m['agreement'] is None or not m['agreement'] >= BARS['trained']:
            why.append(f"fold {m['test_fold']}, seed {m['seed']}: under the floor of {BARS['trained']} on its own "
                       'training sentences')
    if why:
        number = 1
    else:
        R, (low, high) = figs['R']['figure'], figs['R']['interval']
        if None not in (R, low) and low > BARS['R_lower_end'] and R >= BARS['R']:
            number = 2
        else:
            number = 3 if high is not None and high < BARS['R'] else 4
    text, leads_to = READINGS[number]
    return dict(number=number, text=text, qualifier=move_tagger.QUALIFIER, why=why, leads_to=leads_to,
                order='unaudited; the D-023 audit comes before this reading is reported')


def _compared(plan, out, finals):
    """The figures and what stands beside them, from the stored predictions."""
    rows, truth = _agreed(plan)
    before, figure = _mv36()
    three = _classes(before, rows)
    if not math.isclose(mi.kappa(three, truth), figure, abs_tol=1e-9):
        raise SystemExit("stopped: MV-36's three models do not give its stored figure")
    with np.load(out/'predictions.npz') as stored:
        final = stored['final']
    given = dict(T2=_classes(final, rows), two=_classes(final[:2], rows), T0=_classes(_t0(before), rows), three=three)
    found = figures(given, [r['L'] for r in rows], truth, [r['doc'] for r in rows],
                    [r['source'] == 'MV-20' for r in rows])
    alone, fold = [_classes(final[[i]], rows) for i in range(COUNTED)], [plan.fold[r['doc']] for r in rows]
    of = lambda x, test: [v for v, k in zip(x, fold, strict=True) if k == test]
    return found, dict(
        each_seed_alone=[dict(place=i + 1, seeds=[lines[i]['seed'] for lines in counted(finals)],
                              kappa=mi.kappa(x, truth)) for i, x in enumerate(alone)],
        each_model_alone=[dict(test_fold=test, seed=line['seed'], kappa=mi.kappa(of(alone[i], test), of(truth, test)))
                          for test, lines in enumerate(counted(finals)) for i, line in enumerate(lines)],
        per_move=tagger.per_move(given['T2'], truth))


def _edge(pair):
    rates = SETTINGS['rates']
    return pair and dict(lowest_rate=pair[0] == min(rates), highest_rate=pair[0] == max(rates),
                         last_epoch=pair[1] == SETTINGS['epochs'])


def _read(plan, out, digest):
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    searches, finals = _models(plan, out, digest)
    short, figs, beside, predictions = short_folds(searches, finals), None, {}, None
    if not short:
        line = tagger._stored(out, 'predictions', digest)
        if line is None or not (out/'predictions.npz').is_file() \
                or mz.ec.sha256(out/'predictions.npz') != line['predictions_sha256'] \
                or line['models'] != [[x['name'] for x in lines] for lines in counted(finals)]:
            raise SystemExit('refused: the fit is not complete')
        predictions = line['predictions_sha256']
        figs, beside = _compared(plan, out, finals)
    searched = [x for s in searches for r in s['rates'] for x in r['lines']]
    trained = [x for lines in finals for x in lines]
    hits = lambda lines: dict(models=len(lines), stalled=sum(x['stalled'] for x in lines))
    seconds = lambda lines: [dict(name=x['name'], seconds=x['seconds'], card=x['card']) for x in lines]
    result = dict(
        row='MV-47', freeze_sha256=digest, reading=decide(sum(counted(finals), []), short, figs), figures=figs,
        stalled=dict(search=hits(searched), final=hits(trained)),
        rates_out=[dict(test_fold=s['test_fold'], rate=r['rate']) for s in searches for r in s['rates']
                   if r['curve'] is None],
        folds=[dict(test_fold=k, seeds_that_count=[x['seed'] for x in lines if not x['stalled']],
                    seeds_stalled=[x['seed'] for x in lines if x['stalled']]) for k, lines in enumerate(finals)],
        beside_deciding_nothing=beside | dict(
            search=[dict(test_fold=s['test_fold'], set_aside=tagger.set_aside(s['test_fold']),
                         chosen=s['pair'] and dict(zip(('rate', 'epochs'), s['pair'])), edge=_edge(s['pair']),
                         rates=[dict(rate=r['rate'], seed_of_the_curve=r['curve'] and r['curve']['seed'],
                                     kappa=r['curve'] and r['curve']['kappa']) for r in s['rates']])
                    for s in searches],
            seconds_per_fit=dict(search=seconds(searched), final=seconds(trained))),
        counts=plan.snapshot['counts'], mv36_stalled=plan.snapshot['mv36_stalled'], search_models=searched,
        final_models=trained, predictions_sha256=predictions,
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease=os.environ.get('GQ_LEASE'), numpy=np.__version__)
    mt._publish(out/'results.json', tagger._plain(result))
    return dict(reading=result['reading'], figures=figs, stalled=result['stalled'],
                results_sha256=mz.ec.sha256(out/'results.json'))


# --- commands -------------------------------------------------------------------------------------------------------

def run(stage, out=OUT, record_root=preregistration.DEFAULT_ROOT):
    plan, digest = _confirmed(out, record_root)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    with tagger.mv18._exclusive(out):
        return dict(smoke=tagger._smoke, fit=_fit, read=_read)[stage](plan, out, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=' '.join(__doc__.split('\n\n')[0].split()))
    parser.add_argument('stage', choices=['freeze', 'smoke', 'fit', 'read'])
    stage = parser.parse_args(argv).stage
    result = freeze() | dict(freeze_sha256=mz.ec.sha256(OUT/'freeze.json')) if stage == 'freeze' else run(stage)
    print(json.dumps(tagger._plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
