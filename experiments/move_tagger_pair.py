"""MV-54: do two tasks on one shared encoder disturb each other?

The rule is frozen in row MV-54 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by design until a
run lane starts it (MV-46 takes the outcome)::

    python -m experiments.move_tagger_pair {freeze, fit FOLD ..., predict, read}

``freeze`` and ``read`` run in the gate's Python; ``fit`` and ``predict`` in MV-36's training environment under a lease
for a card. Every stage after ``freeze`` refuses until the record stands on ``origin/main``. No request to any language
model; no corpus text, label or document id leaves the private output folder.

Training is MV-36's own loop, reached through ``move_tagger_spread``'s private instance of ``move_tagger``; the stalled
rule is MV-47's own function. No file an earlier freeze pins is changed.

Memory: as MV-36's. One model is held at a time.

Points the row leaves open, settled here before any fit:

- Every model has both heads, also one that is trained for a single task: the head without a task has no target, so it
  adds no loss, and a seed gives all three arms the same start, dropout and order of sections.
- A sentence without a label for a task adds nothing to that task's mean. A section without any label for a task adds a
  loss of 0 for it and still counts in the order and the updates, as in MV-36.
- A zone is joined to a sentence by the stored sentence id, through the paragraph that holds it; zones of sentences
  MV-36 does not hold are left aside. ``freeze`` stops on other counts, or if a paragraph stands in both zone sets.
- Stalled starts are judged for each head by itself, and a model counts for a head if that head did not stall. The
  first three seeds that count for a head are its three; a seed past the third is trained only if a head needs it.
- The zones' share loss is taken over all training sections, those without a zone label giving 0, as their epoch loss.
- The floor holds for models trained alone. A shared model under it is no fault: that is what the row looks for.
- A place is a model's position among the three that count for its side, in the order of their seeds; leaving it out
  takes it from both sides, whichever seeds stand there.
- The models of one test fold lie in one folder with a lock of its own, so that two jobs can run on two cards.
- ZP-01's labels are read by its own functions without its check of the harness file, which ZP-16 extended after the
  freeze; the files themselves are checked by the digests ZP-02's record pins, ZP-14's two by those below.
"""
import argparse
from collections import Counter
import contextlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from experiments import move_tagger_spread as spread
from experiments import preregistration
from experiments import zone_context
from experiments import zone_probe

wide, own = spread.wide, spread.own
mi, mt, mz, FOLDS = own.mi, own.mt, own.mz, own.FOLDS

GATE = 'move_tagger_pair'
OUT = mt.OUT.with_name('mv54-r313')
ZP14 = mt.OUT.with_name('zp14-r313')
ZP14_SHA256 = {
    'freeze.json': '17c01ff36951d76a3d765e80673ead46f12c6d3078d8f0a4cefc872ed01a9d85',
    'label/first.jsonl': '57ffc4117702f64781d4f39429ea015fae13af422b404624bdf453455c4eccb4'}
ZONES = ('frame', 'grounding', 'method', 'findings', 'reasoning', 'verdict', 'other')
NAMES = dict(moves=own.CLASSES, zones=ZONES)
WIDTH = len(own.CLASSES) + len(ZONES)
HEADS = dict(moves=slice(0, len(own.CLASSES)), zones=slice(len(own.CLASSES), WIDTH))
ARMS = dict(moves=('moves',), zones=('zones',), shared=('moves', 'zones'))
SIDES = (('moves', 'moves'), ('shared', 'moves'), ('zones', 'zones'), ('shared', 'zones'))  # (arm, head)
COUNTED = 3
BARS = dict(moves=.03, zones=.05)
# D with all three places, and with each left out on both sides: readings (2) and (3) need all four.
DECIDING = ('D', *(f'D_without_{place + 1}' for place in range(COUNTED)))
SETTINGS = dict(
    loss_weights=dict(moves=1, zones=1), seeds=[54001, 54002, 54003], replacement_seeds=[54004, 54005],
    models_a_side=COUNTED, stalled=spread.STALLED, trained=own.TRAINED_BAR, bars=BARS, draws=own.DRAWS,
    deciding=list(DECIDING),
    interval_seeds=dict(moves=own.SETTINGS['interval_seed'], zones=54100))
# What the row states of the second task; a freeze of anything else would not be the row's.
EXPECTED = dict(
    sentences=2184, sections=155, documents=45, agreed=1454, agreed_documents=42,
    agreed_by_fold=[260, 251, 344, 298, 301], agreed_by_zone=dict(
        frame=dict(sentences=343, documents=29), grounding=dict(sentences=221, documents=25),
        method=dict(sentences=122, documents=11), findings=dict(sentences=360, documents=21),
        reasoning=dict(sentences=342, documents=29), verdict=dict(sentences=66, documents=13)))
READINGS = {
    1: ('not decided: a model did not train', 'the planner decides'),
    2: ('sharing the encoder costs a head more than its margin',
        "MV-46's freeze fixes a rule for weighting or splitting before any fit, and keeps a separate model as the "
        'other choice for a head that loses'),
    3: ('sharing the encoder costs neither head its margin',
        "this row gives no reason for a weighting arm, from two related tasks labelled by the same two readers with "
        "equal weights; MV-46's own check, each head trained alone once, stays"),
    4: ('cannot tell at this size', "MV-46's outline stands as it is: each head is also trained alone once"),
}


# --- the second task ------------------------------------------------------------------------------------------------

def stored_zones():
    """{sentence id: (MiniMax's zone, DeepSeek's zone)} for every paragraph both answered in ZP-01 or ZP-14, and the
    files' digests."""
    record, _ = zone_context.load_record()
    paths = zone_context.check_inputs(record, mt.ROOT)
    folder = paths['zp01 freeze.json'].parent
    _, _, _, source, sections, _, windows = zone_probe._setup(mt.ROOT, folder, harness=False)
    if (*source['zones'], mz.OTHER) != ZONES:
        raise SystemExit("refused: the zones are not the row's")
    own.names.check_digests(ZP14, ZP14_SHA256)
    later = [((d, s), i, dict(pars=p, drawn=q))
             for d, s, i, p, q in json.loads((ZP14/'freeze.json').read_bytes())['windows']]
    first, second = (zone_probe.collect_labels(*x) for x in ((folder, windows), (ZP14/'label', later)))
    out, held = {}, {}
    for got in (first, second):
        M, D = (got[reader] for reader in zone_probe.MODELS)
        if held.keys() & M.keys():
            raise SystemExit('refused: a paragraph stands in both zone sets')
        held |= M
        for (key, paragraph), zone in M.items():
            if None not in (zone, other := D.get((key, paragraph))):
                ids = zone_probe.paragraph_ids(sections[key])[paragraph]
                out |= dict.fromkeys(ids, (zone, other))
    return out, {k: v['sha256'] for k, v in record['inputs'].items() if isinstance(v, dict)} | {
        f'zp14 {k}': v for k, v in ZP14_SHA256.items()}


def arms(unit, zone):
    """Sets on a unit the targets of each arm: both heads' columns, zeros where the arm has no task."""
    for arm, heads in ARMS.items():
        unit[arm] = np.zeros((len(zone), WIDTH))
        for head in heads:
            unit[arm][:, HEADS[head]] = unit['soft'] if head == 'moves' else zone


def join(plan, zones):
    """``zones``: {sentence id: both readers' zones}. Sets every unit's targets and ``plan.truth``: per head the label
    both readers gave each frame sentence, or None."""
    at = {r['sid']: r['n'] for r in plan.rows}
    if not zones.keys() <= at.keys():
        raise SystemExit('refused: a sentence with a zone is not in the plan')
    total = sum(s['sentences'] for s in plan.sections)
    soft, plan.truth = np.zeros((total, len(ZONES))), {head: [None] * total for head in HEADS}
    for sid, pair in zones.items():
        for zone in pair:
            soft[at[sid], ZONES.index(zone)] += .5
        if pair[0] == pair[1] != mz.OTHER:
            plan.truth['zones'][at[sid]] = pair[0]
    for r, move in zip(plan.rows, plan.labels, strict=True):
        plan.truth['moves'][r['n']] = move
    for u in plan.units:
        arms(u, soft[slice(*u['span'])])
    plan.doc = [s['doc'] for s in plan.sections for _ in range(s['sentences'])]
    return plan


def counts_of(plan):
    """Every count of the second task ``freeze`` compares with the row's."""
    has = np.concatenate([u['zones'].any(1) for u in plan.units])
    agreed = [(zone, plan.doc[n]) for n, zone in enumerate(plan.truth['zones']) if zone is not None]
    fold = Counter(plan.fold[doc] for _, doc in agreed)
    return dict(
        sentences=int(has.sum()), sections=sum(bool(u['zones'].any()) for u in plan.units),
        documents=len({doc for doc, x in zip(plan.doc, has, strict=True) if x}),
        agreed=len(agreed), agreed_documents=len({doc for _, doc in agreed}),
        agreed_by_fold=[fold[k] for k in range(FOLDS)],
        agreed_by_zone={z: dict(sentences=sum(x == z for x, _ in agreed),
                                documents=len({doc for x, doc in agreed if x == z})) for z in ZONES[:-1]})


# --- plan -----------------------------------------------------------------------------------------------------------

def share_loss(units, head):
    """MV-47's class-share loss for one head."""
    return wide.class_share_loss([dict(soft=u['shared'][:, HEADS[head]]) for u in units])


def _build():
    plan = spread._build('MV-49')  # MV-36's plan, checked whole against its freeze, with its rate and epochs per fold
    before = plan.snapshot
    zones, digests = stored_zones()
    at = {r['sid'] for r in plan.rows}
    join(plan, {sid: pair for sid, pair in zones.items() if sid in at})
    counts = counts_of(plan)
    own.ms._same('zones', counts, EXPECTED)
    kept = ('inputs_sha256', 'mv31_sha256', 'mv36_sha256', 'counts', 'token_ids_sha256', 'labels_sha256', 'model',
            'environment', 'mv36_settings', 'chosen')
    plan.snapshot = dict(
        row='MV-54', module_sha256=mz.ec.sha256(__file__),
        reused_sha256=before['reused_sha256'] | {
            Path(m.__file__).name: mz.ec.sha256(m.__file__) for m in (spread, zone_context, zone_probe)},
        **{k: before[k] for k in kept}, zone_inputs_sha256=digests, zone_counts=counts,
        zone_labels_sha256=own._digest(sorted([r['n'], *zones[r['sid']]] for r in plan.rows if r['sid'] in zones)),
        settings=SETTINGS, class_share_loss={
            head: [round(share_loss(own.split(plan, k)[2], head), 6) for k in range(FOLDS)] for head in HEADS})
    return plan


def freeze():
    if (OUT/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    plan = _build()
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    mt._publish(OUT/'freeze.json', plan.snapshot)
    return plan.snapshot


def _confirmed(record_root):
    try:
        record = preregistration.require_confirmed(GATE, root=record_root)
    except preregistration.PreregistrationError as e:
        raise SystemExit(f'refused: {e}') from None
    if not own.ms.on_main(Path(record_root)/f'{GATE}.json'):
        raise SystemExit('refused: the confirmed record is not merged to main')
    path = OUT/'freeze.json'
    if not path.is_file() or mz.ec.sha256(path) != record.get('freeze_sha256'):
        raise SystemExit('refused: freeze differs from confirmed record')
    if record.get('module_sha256') != mz.ec.sha256(__file__):
        raise SystemExit('refused: module differs from confirmed record')
    plan = _build()
    if json.loads(json.dumps(plan.snapshot)) != json.loads(path.read_bytes()):
        raise SystemExit('refused: rebuilt plan differs from freeze')
    return plan, record['freeze_sha256']


# --- models ---------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def two_heads(seen):
    """MV-36's loss taken for each head and added, weight 1 each, for what runs inside; every section's two losses
    are added to ``seen``."""
    one = own.loss_of

    def both(logits, target):
        losses = [one(logits[:, at], target[:, at]) for at in HEADS.values()]
        seen.append([x.item() for x in losses])
        return sum(losses)
    own.loss_of = both
    try:
        yield
    finally:
        own.loss_of = one


class Engine(own.Engine):
    """MV-36's engine with a second linear layer beside the first, on the same states and the same dropout."""

    def _net(self, seed):
        import torch

        class Heads(torch.nn.Module):
            def __init__(self, moves):
                super().__init__()
                self.moves, self.zones = moves, torch.nn.Linear(moves.in_features, len(ZONES))

            def forward(self, states):
                return torch.cat([self.moves(states), self.zones(states)], 1)
        net = super()._net(seed)
        net.head = Heads(net.head)
        return net

    def fit(self, units, arm, rate, seed, epochs):
        """MV-36's training on one arm's targets, with the mean loss per epoch of each of the arm's heads."""
        seen, by_epoch = [], []
        with two_heads(seen):
            net, info = self.train(units, arm, rate, seed, epochs,
                                   lambda _: by_epoch.append(np.mean(seen[-len(units):], 0)))
        return net, info | dict(losses={
            head: [float(x[i]) for x in by_epoch] for i, head in enumerate(HEADS) if head in ARMS[arm]})

    def probabilities(self, net, units):
        """Per unit a (sentences, both heads' classes) array; each head's columns add up to 1."""
        import torch
        net.eval()
        with torch.inference_mode():
            logits = [self._forward(net, u) for u in units]
            return [torch.cat([torch.softmax(x[:, at], 1) for at in HEADS.values()], 1).cpu().numpy()
                    .astype(np.float64) for x in logits]


def _engine():
    engine = own._engine()
    return Engine(engine.make, engine.device)


def said(p, head):
    """The most probable class of one head per row, None for a row that is not a number."""
    return [NAMES[head][int(x.argmax())] if np.isfinite(x).all() else None for x in p[:, HEADS[head]]]


def _agreement(plan, engine, net, units, head):
    """The share of the agreed sentences of its own training sections that a head gives right."""
    given = said(np.concatenate(engine.probabilities(net, units)), head)
    truth = [x for u in units for x in plan.truth[head][slice(*u['span'])]]
    return float(np.mean([g == x for g, x in zip(given, truth, strict=True) if x is not None]))


def _train(plan, folder, digest, engine, name, test, arm, seed):
    began, units, (rate, epochs) = time.time(), own.split(plan, test)[2], plan.chosen[test]
    net, info = engine.fit(units, arm, rate, seed, epochs)
    agreement = {head: _agreement(plan, engine, net, units, head) for head in ARMS[arm]}
    weights, part = folder/f'{name}.safetensors', folder/f'{name}.part'
    engine.save(net, part)
    os.replace(part, weights)
    own._keep(folder, name, digest, engine, began, test_fold=test, arm=arm, seed=seed, rate=rate, epochs=epochs,
              agreement=agreement, weights_sha256=mz.ec.sha256(weights), **info)


def sides(plan, digest, test, engine=None, weights=False):
    """{(arm, head): the lines of its models in the order of their seeds, until three count}, each with the rule's
    verdict on that head; trained where absent or, without an engine, refused."""
    folder, units, (rate, epochs) = OUT/f'fold-{test}', own.split(plan, test)[2], plan.chosen[test]
    base = {head: share_loss(units, head) for head in HEADS}

    def line_of(arm, head, seed):
        name, want = f'{arm}-{seed}', dict(test_fold=test, arm=arm, seed=seed, rate=rate, epochs=epochs)
        line = spread._checked(folder, name, digest, want, weights)
        if line is None:
            if engine is None:
                raise SystemExit(f'refused: {folder.name}/{name} is absent')
            _train(plan, folder, digest, engine, name, test, arm, seed)
            line = spread._checked(folder, name, digest, want, weights)
            left = sum(not (folder/f'{a}-{s}.json').exists() for a in ARMS for s in SETTINGS['seeds'])
            spread._tell(f'{folder.name}/{name} (this fold only)', line, left)
        return line | dict(name=f'{folder.name}/{name}', stalled=wide.stalled(
            dict(losses=line['losses'][head], finite=line['finite']), base[head]))
    seeds = [*SETTINGS['seeds'], *SETTINGS['replacement_seeds']]
    return {(arm, head): wide.chain(seeds, COUNTED, lambda seed: line_of(arm, head, seed)) for arm, head in SIDES}


def counted(lines):
    return [x for x in lines if not x['stalled']]


def _fit(plan, digest, folds):
    """One job: every arm and seed of these test folds. Resumable: what is stored is not trained again."""
    if not folds or not set(folds) <= set(range(FOLDS)):
        raise SystemExit(f'refused: folds 0 to {FOLDS - 1}')
    engine = _engine()
    for test in folds:
        folder = OUT/f'fold-{test}'
        folder.mkdir(mode=0o700, exist_ok=True)
        with own.mv18._exclusive(folder):
            sides(plan, digest, test, engine)
    return dict(complete=list(folds))


# --- the one place where a test fold is read --------------------------------------------------------------------------

def _short(found):
    return [f'fold {test}, {arm} arm, head {head}: {len(counted(lines))} models that did not stall'
            for test, by in enumerate(found) for (arm, head), lines in by.items() if len(counted(lines)) < COUNTED]


def _named(found):
    return [[x['name'], x['weights_sha256']] for side in SIDES for by in found for x in counted(by[side])]


def _predict(plan, digest):
    """After every model stands with its weights, and not before."""
    found = [sides(plan, digest, test, weights=True) for test in range(FOLDS)]
    if _short(found) or own._stored(OUT, 'predictions', digest) is not None:
        return dict(complete=True, short=_short(found))
    engine, began = _engine(), time.time()
    final = np.full((len(SIDES), COUNTED, len(plan.doc), WIDTH), np.nan)
    for i, side in enumerate(SIDES):
        for test, by in enumerate(found):
            for j, line in enumerate(counted(by[side])):
                spread._held_out(plan, engine, OUT/f"{line['name']}.safetensors", test, final[i, j])
    path = OUT/'predictions.npz'
    with tempfile.NamedTemporaryFile(dir=OUT, suffix='.npz', delete=False) as fh:
        np.savez(fh, final=final)
    os.replace(fh.name, path)
    own._keep(OUT, 'predictions', digest, engine, began, models=_named(found),
              predictions_sha256=mz.ec.sha256(path))
    return dict(complete=True, short=[])


# --- figures --------------------------------------------------------------------------------------------------------

def _on_agreed(plan, final, head):
    """Places of the head's agreed sentences, their labels, and {arm: the three models' probabilities there}."""
    at = [n for n, x in enumerate(plan.truth[head]) if x is not None]
    return at, [plan.truth[head][n] for n in at], {arm: final[i][:, at] for i, (arm, of) in enumerate(SIDES)
                                                   if of == head}


def figures(plan, final):
    """Per head the kappa of the mean of three models, alone and shared, D, shared less alone, and D of the means of
    two with each place left out on both sides, all from the same resamples."""
    out = {}
    for head in HEADS:
        at, truth, p = _on_agreed(plan, final, head)
        kept = [list(range(COUNTED)), *([j for j in range(COUNTED) if j != left] for left in range(COUNTED))]
        given = {name: [said(p[arm][places].mean(0), head) for arm in (head, 'shared')]
                 for name, places in zip(DECIDING, kept, strict=True)}

        def of(w):
            k = {name: [mi.kappa(x, truth, w) for x in pair] for name, pair in given.items()}
            return dict(zip(('alone', 'shared'), k['D'])) | {name: b - a for name, (a, b) in k.items()}
        out[head] = own.resampled([plan.doc[n] for n in at], SETTINGS['interval_seeds'][head], of)
    return out


def decide(why, figs, stalled):
    """The row's readings in its order, on unrounded figures; a figure that is not a number meets no bar. ``stalled``:
    {arm: {head: its starts and the stalled among them}}, told in the reading's text."""
    heads = []
    if why:
        number = 1
    else:
        def all_four(head, holds):
            values = [(figs[head][name]['figure'], *figs[head][name]['interval']) for name in DECIDING]
            return all(None not in x and holds(*x) for x in values)
        heads = [head for head in HEADS if all_four(head, lambda d, _, high: d <= -BARS[head] and high < 0)]
        free = [head for head in HEADS if all_four(head, lambda _, low, __: low > -BARS[head])]
        number = 2 if heads else 3 if len(free) == len(HEADS) else 4
    text, leads_to = READINGS[number]
    starts = ', '.join(f"{arm} arm, head {head} {x['stalled']} of {x['models']}"
                       for arm, by in stalled.items() for head, x in by.items())
    return dict(number=number, text=f'{text}; stalled starts: {starts}', heads=heads,
                qualifier=own.QUALIFIER, why=why, leads_to=leads_to,
                order='unaudited; the D-023 audit comes before this reading is reported')


def _faults(found):
    """Why a model that counts did not train, one line each."""
    out = []
    for by in found:
        for (arm, head), lines in by.items():
            for x in counted(lines):
                if not x['finite']:
                    out.append(f"{x['name']}, head {head}: a loss that is no number")
                elif arm != 'shared' and not x['agreement'][head] >= own.TRAINED_BAR:
                    out.append(f"{x['name']}, head {head}: under the floor of {own.TRAINED_BAR} on its own training "
                               'sentences')
    return out


def _read(plan, digest):
    if (OUT/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    found = [sides(plan, digest, test) for test in range(FOLDS)]
    why, figs, alone, predictions = _short(found) + _faults(found), None, None, None
    if not _short(found):
        line, path = own._stored(OUT, 'predictions', digest), OUT/'predictions.npz'
        if line is None or not path.is_file() or mz.ec.sha256(path) != line['predictions_sha256'] \
                or line['models'] != _named(found):
            raise SystemExit('refused: the predictions are not complete')
        predictions = line['predictions_sha256']
        with np.load(path) as stored:
            final = stored['final']
        figs, alone = figures(plan, final), {}
        for head in HEADS:
            _, truth, p = _on_agreed(plan, final, head)
            alone[head] = {'shared' if arm == 'shared' else 'alone': [mi.kappa(said(x, head), truth) for x in of]
                           for arm, of in p.items()}
    trained = {x['name']: x for by in found for lines in by.values() for x in lines}
    stalled = {arm: {head: dict(models=sum(len(by[arm, head]) for by in found),
                                stalled=sum(x['stalled'] for by in found for x in by[arm, head]))
                     for head in heads} for arm, heads in ARMS.items()}
    result = dict(
        row='MV-54', freeze_sha256=digest, reading=decide(why, figs, stalled), figures=figs, stalled=stalled,
        beside_deciding_nothing=dict(
            each_place_alone=alone,
            agreement_in_training={arm: {head: [x['agreement'][head] for by in found for x in counted(by[arm, head])]
                                         for head in heads} for arm, heads in ARMS.items()}),
        models=[{k: v for k, v in x.items() if k != 'stalled'} for x in trained.values()],
        predictions_sha256=predictions, counts=plan.snapshot['counts'], zone_counts=plan.snapshot['zone_counts'],
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease=os.environ.get('GQ_LEASE'), numpy=np.__version__)
    mt._publish(OUT/'results.json', own._plain(result))
    return dict(reading=result['reading'], figures=figs, stalled=result['stalled'],
                results_sha256=mz.ec.sha256(OUT/'results.json'))


# --- commands -------------------------------------------------------------------------------------------------------

def run(stage, folds=(), record_root=preregistration.DEFAULT_ROOT):
    plan, digest = _confirmed(record_root)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    if stage == 'fit':
        return _fit(plan, digest, folds)
    with own.mv18._exclusive(OUT):
        return dict(predict=_predict, read=_read)[stage](plan, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('freeze', 'fit', 'predict', 'read'):
        stages.add_parser(name)
    stages.choices['fit'].add_argument('folds', type=int, nargs='+')
    given = parser.parse_args(argv)
    result = freeze() | dict(freeze_sha256=mz.ec.sha256(OUT/'freeze.json')) if given.stage == 'freeze' \
        else run(given.stage, getattr(given, 'folds', ()))
    print(json.dumps(own._plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
