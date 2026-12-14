"""MV-52: does a larger encoder of the same family give a better tagger?
MV-53: do the section's heading and a mark at each paragraph start in the input?

The rules are frozen in rows MV-52 and MV-53 of ``docs/todo-09-corpus.md``. Caller: its own command line, unwired by
design until a run lane starts it::

    python -m experiments.move_tagger_arms {MV-52,MV-53} {freeze, fit FOLD ..., predict, read}

``freeze`` and ``read`` run in the gate's Python; ``fit`` and ``predict`` in MV-36's training environment under a lease
for a card. Every stage after ``freeze`` refuses until the row's record stands on ``origin/main``. No request to any
language model; no corpus text, label or document id leaves the private output folders.

Everything is MV-36's own code; the search with its refits, the stalled rule, the replacements and the one place where a
test fold is read are MV-47's, each row in a private instance with settings of its own; the plan and the baseline's
models are read through MV-49's module. No file an earlier freeze pins is changed.

Memory: as MV-36's. One model is held at a time.

Points the rows leave open, settled here before any of these models was trained:

- MV-52's search is MV-36's grid and schedule with MV-47's refits. MV-53 has no search: it takes the rate and the epochs
  MV-36's search chose for the fold, as MV-49's models do, so the input is all that differs.
- A model is judged by MV-47's rule at epoch 3 of the 12.
- The heading is the stored section's own, as ``moves_zones.section_views`` gives it to the readers, runs of white space
  as one space, without its parents' headings; every one of the 204 sections has one. It is written after the start
  token and closed by a separator of its own, which carries no label and is not read by the linear layer.
- The paragraph mark is an empty line (two line feeds), which this tokenizer gives as one ordinary token the published
  encoder knows. It stands before the first sentence of every paragraph that has a frame sentence, the first included.
- The baseline is MV-49's fifteen seeds: in each fold those that did not stall, by number, in disjoint threes, as many
  as the fold with the fewest can fill. Its kappa is the mean of the threes' kappas, so that each side averages the
  probabilities of three models.
- The bar's second part is MV-49's Z for means of three under the stalled rule, read from its stored result.
- One job takes whole test folds and locks each, so that two jobs can run on two cards.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

from experiments import move_tagger
from experiments import move_tagger_spread as spread
from experiments import move_tagger_wide as wide
from experiments import preregistration

own = spread.own  # MV-36's code and settings
mi, mt, mz, FOLDS = own.mi, own.mt, own.mz, own.FOLDS

GATES = {'MV-52': 'move_tagger_large', 'MV-53': 'move_tagger_marks'}
OUT = {'MV-52': mt.OUT.with_name('mv52-r313'), 'MV-53': mt.OUT.with_name('mv53-r313')}
MV49_FREEZE = 'a82c12a0bb07702336eb179fd5b3099ee6990c3262020ec4e508278ccc776b62'
LARGE, LARGE_REVISION = 'answerdotai/ModernBERT-large', '45bb4654a4d5aaff24dd11d4781fa46d39bf8c13'
LARGE_DIR = move_tagger.TRAIN_ROOT/'ModernBERT-large'/LARGE_REVISION
LARGE_FILES = {
    'config.json': '55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca',
    'model.safetensors': '44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f',
    'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2'}
MARK, THREE, BAR = '\n\n', 3, .02
_RULE = {k: wide.SETTINGS[k] for k in ('stalled_epoch', 'stalled_share')}
_KEPT = {k: v for k, v in move_tagger.SETTINGS.items() if k not in ('search_seed', 'final_seeds', 'agreed_only_seed')}
SETTINGS = {
    'MV-52': _KEPT | _RULE | dict(search_seed=52000, search_refit_seeds=[52100, 52101],
                                  final_seeds=[52001, 52002, 52003], final_replacement_seeds=[52004, 52005]),
    'MV-53': {k: v for k, v in _KEPT.items() if k != 'rates'} | _RULE | dict(
        final_seeds=[53001, 53002, 53003], final_replacement_seeds=[53004, 53005])}
NOT_DECIDED = ('not decided: a model did not train', 'the planner decides')
READINGS = {
    'MV-52': {
        1: NOT_DECIDED,
        2: ('a larger encoder of the same family gives a better tagger on the old moves',
            "MV-46's freeze takes the larger encoder as its candidate, after its time per section is measured"),
        3: ('a larger encoder of the same family gives no gain worth having', "MV-46's freeze keeps the base size"),
        4: ('cannot tell at this size', "MV-46's freeze keeps the base size, the cheaper one, and says it is open"),
    },
    'MV-53': {
        1: NOT_DECIDED,
        2: ('the heading and the paragraph marks give a better tagger on the old moves',
            "MV-46's freeze writes both into the input as here"),
        3: ('the heading and the paragraph marks give no gain worth having', "MV-46's freeze keeps MV-36's input"),
        4: ('cannot tell at this size', "MV-46's freeze keeps MV-36's input, the plainer one, and says it is open"),
    },
}


# --- input ----------------------------------------------------------------------------------------------------------

def marked(tokenizer, heading, paragraphs):
    """A section's token ids and the place of each sentence's separator, with its heading and the paragraph marks."""
    start, separator = own.special_tokens(tokenizer)
    tokenizer.encode_special_tokens = True  # a special token written in the text is text
    of = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    mark, title = of(MARK), of(' '.join((heading or '').split()))
    if not title:
        raise SystemExit('refused: a section has no heading')
    if len(mark) != 1:
        raise SystemExit('refused: the paragraph mark is not one token')
    ids, marks = [start, *title, separator], []
    for paragraph in paragraphs:
        ids += mark
        for sentence in paragraph:
            ids += [*of(sentence), separator]
            marks.append(len(ids) - 1)
    if len(ids) > own.LIMIT:
        raise SystemExit('refused: a section is over the token limit')
    return dict(ids=ids, marks=marks)


def _headings(plan):
    """Per section its stored heading; refuses if the text beside it is not the plan's."""
    freezes = own.probe.load_freezes()
    _, _, paths = own.probe.population(freezes)
    keys = [s['key'] for s in plan.sections]
    sections = mz.sections_of(r for r in mz.read_membership(paths['membership'])
                              if (r['doc_id'], r['section_key']) in set(keys))
    views = mz.section_views(mt.ROOT, mz.load_record(gate=mz.GATE_2), sections, keys)
    for s in plan.sections:
        if [p['frame'] for p in views[s['key']]['paragraphs'] if p['frame']] != s['texts']:
            raise SystemExit("refused: a section's text is not the plan's")
    return [views[key]['heading'] for key in keys]


def _write_marks(plan):
    """Put the marked input into the plan's units; counts of what was added."""
    if len(plan.units) != len(plan.sections):
        raise SystemExit('refused: a section is cut')
    tokenizer, headings = own.load_tokenizer(own.MODEL_DIR), _headings(plan)
    before = [len(u['ids']) for u in plan.units]
    plan.units = [u | marked(tokenizer, headings[u['section']], plan.sections[u['section']]['texts'])
                  for u in plan.units]
    of = lambda x: dict(minimum=min(x), median=float(np.median(x)), maximum=max(x))
    return dict(sections_with_a_heading=len(headings), paragraph_marks=sum(len(s['texts']) for s in plan.sections),
                tokens_per_section=of([len(u['ids']) for u in plan.units]),
                tokens_added=of([len(u['ids']) - n for u, n in zip(plan.units, before, strict=True)]))


# --- plan -----------------------------------------------------------------------------------------------------------

def _arm(row):
    """MV-47's module with a ``move_tagger`` of its own, under this row's settings and weights."""
    arm = wide._private_module(wide)
    arm.SETTINGS = arm.tagger.SETTINGS = SETTINGS[row]
    arm._tell = _tell
    if row == 'MV-52':
        arm.tagger.MODEL_DIR = LARGE_DIR
    else:
        arm._search = lambda plan, out, digest, engine, chosen, test: dict(
            test_fold=test, rates=[], pair=tuple(plan.chosen[test]))
    return arm


def _build(row):
    own.names.check_digests(spread.OUT['MV-49'], {'freeze.json': MV49_FREEZE})
    plan = spread._build('MV-49')
    before = plan.snapshot
    if json.loads(json.dumps(before)) != json.loads((spread.OUT['MV-49']/'freeze.json').read_bytes()):
        raise SystemExit("refused: the plan is not MV-49's")
    kept = ('mv36_sha256', 'inputs_sha256', 'mv31_sha256', 'counts', 'token_ids_sha256', 'labels_sha256', 'model',
            'environment', 'class_share_loss')
    plan.snapshot = dict(
        row=row, module_sha256=mz.ec.sha256(__file__),
        reused_sha256=before['reused_sha256'] | {'move_tagger_spread.py': before['module_sha256']},
        mv49_freeze_sha256=MV49_FREEZE, **{k: before[k] for k in kept}, settings=SETTINGS[row], bar=BAR)
    if row == 'MV-52':
        own.names.check_digests(LARGE_DIR, LARGE_FILES)
        plan.snapshot['model'] = dict(name=LARGE, revision=LARGE_REVISION, path=str(LARGE_DIR),
                                      files_sha256=dict(LARGE_FILES))
    else:
        plan.snapshot |= dict(
            chosen=plan.chosen, input=_write_marks(plan),
            token_ids_sha256=own._digest([[u['section'], u['ids'], u['marks']] for u in plan.units]))
    return plan


def freeze(row):
    if (OUT[row]/'freeze.json').exists():
        raise SystemExit('refused: freeze.json exists')
    if any(x.name.startswith(('predictions', 'results'))
           for folder in (spread.EXTRA, spread.OUT['MV-49']) for x in folder.glob('*')):
        raise SystemExit("refused: a prediction of the baseline's models exists")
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

def _tell(plan, out, chosen, name, line, sections):
    print(f"{name}: {line['seconds']:.0f} s, stored", file=sys.stderr, flush=True)


ARMS = {row: _arm(row) for row in GATES}


def _fit(row, plan, digest, folds):
    """One job: the search, if the row has one, and the final models of these test folds. Resumable: what is stored is
    not trained again."""
    if not folds or not set(folds) <= set(range(FOLDS)):
        raise SystemExit(f'refused: folds 0 to {FOLDS - 1}')
    arm, out, made = ARMS[row], OUT[row], 0
    engine = arm.tagger._engine()
    for test in folds:
        lock = out/f'fold-{test}'
        lock.mkdir(mode=0o700, exist_ok=True)
        with own.mv18._exclusive(lock):
            chosen = {}
            chosen[test] = arm._search(plan, out, digest, engine, chosen, test)['pair']
            made += len(arm._finals(plan, out, digest, engine, chosen, test))
    return dict(complete=list(folds), final_models=made)


def _predict(row, plan, digest):
    """After every model of the row stands with its weights, and not before."""
    arm = ARMS[row]
    searches, finals = arm._predict(plan, OUT[row], digest, arm.tagger._engine())
    return dict(complete=True, short_folds=arm.short_folds(searches, finals))


# --- figures --------------------------------------------------------------------------------------------------------

def threes(stalled):
    """[group][test fold]: three places among MV-49's seeds. ``stalled``: (folds, seeds)."""
    good = [[i for i, late in enumerate(fold) if not late] for fold in np.asarray(stalled)]
    return [[x[THREE * g:THREE * (g + 1)] for x in good] for g in range(min(map(len, good)) // THREE)]


def bar_of(Z):
    return max(BAR, Z)


def figures(new, base, truth, docs):
    """(a) and R over the agreed sentences. ``new``: the arm's classes; ``base``: each baseline three's."""
    def of(w):
        a = mi.kappa(new, truth, w)
        return dict(a=a, R=a - np.mean([mi.kappa(x, truth, w) for x in base]))
    return own.resampled(docs, own.SETTINGS['interval_seed'], of)


def decide(row, why, figs, bar):
    """The row's readings in its order, on unrounded figures; a figure that is not a number meets no bar."""
    if why:
        number = 1
    else:
        R, (low, high) = figs['R']['figure'], figs['R']['interval']
        if None not in (R, low) and low > 0 and R >= bar:
            number = 2
        else:
            number = 3 if high is not None and high < BAR else 4
    text, leads_to = READINGS[row][number]
    return dict(number=number, text=text, qualifier=own.QUALIFIER, why=why, leads_to=leads_to,
                order='unaudited; the D-023 audit comes before this reading is reported')


def _baseline(plan):
    """MV-49's stored result, its threes, the held-out probabilities of all its seeds, and why they cannot serve."""
    path = spread.OUT['MV-49']/'results.json'
    if not path.is_file():
        raise SystemExit("refused: MV-49's read comes first")
    stored = json.loads(path.read_bytes())
    if stored['freeze_sha256'] != MV49_FREEZE:
        raise SystemExit("refused: MV-49's result is of another freeze")
    folds = spread.extra_lines(plan)
    final = spread._predictions('MV-49', MV49_FREEZE, [x for fold in folds for x in fold])
    groups, Z = threes([[x['stalled'] for x in fold] for fold in folds]), stored['figures']['rule'][str(THREE)]['Z']
    why = [f"MV-49: {stored['reading']['text']}"] if stored['reading']['number'] == 1 else []
    why += [] if groups else ['a fold of the baseline has fewer than three models that did not stall']
    why += [] if mt._finite(Z) else ['MV-49 gives no Z for means of three']
    return dict(Z=Z, groups=groups, final=final, sha256=mz.ec.sha256(path)), why


def _read(row, plan, digest):
    arm, out = ARMS[row], OUT[row]
    if (out/'results.json').exists():
        raise SystemExit('refused: results.json exists')
    searches, finals = arm._models(plan, out, digest)
    baseline, why = _baseline(plan)
    counted = arm.counted(finals)
    short, figs, beside, predictions, kappas = arm.short_folds(searches, finals), None, {}, None, None
    why += short + spread._untrained(x for lines in counted for x in lines)
    if not short:
        line = arm.tagger._stored(out, 'predictions', digest)
        if line is None or not (out/'predictions.npz').is_file() \
                or mz.ec.sha256(out/'predictions.npz') != line['predictions_sha256'] \
                or line['models'] != [[x['name'] for x in lines] for lines in counted]:
            raise SystemExit('refused: the fit is not complete')
        predictions = line['predictions_sha256']
        with np.load(out/'predictions.npz') as stored:
            final = stored['final']
    if not short and baseline['groups']:
        at, truth, docs = spread._agreed(plan)
        at, fold = np.array(at), np.array([plan.fold[d] for d in docs])
        base = []
        for group in baseline['groups']:
            mean = np.full((len(at), len(own.CLASSES)), np.nan)
            for test, seeds in enumerate(group):
                mean[fold == test] = baseline['final'][np.ix_(seeds, at[fold == test])].mean(0)
            base.append(own.classes(mean))
        new = own.classes(final[:, at].mean(0))
        figs, kappas = figures(new, base, truth, docs), [mi.kappa(x, truth) for x in base]
        beside = dict(each_place_alone=[mi.kappa(own.classes(x[at]), truth) for x in final],
                      per_move=own.per_move(new, truth),
                      per_move_of_the_baselines_first_three=own.per_move(base[0], truth))
    bar = bar_of(baseline['Z']) if mt._finite(baseline['Z']) else None
    searched = [x for s in searches for r in s['rates'] for x in r['lines']]
    trained = [x for lines in finals for x in lines]
    hits = lambda lines: dict(models=len(lines), stalled=sum(x['stalled'] for x in lines))
    result = dict(
        row=row, freeze_sha256=digest, reading=decide(row, why, figs, bar), figures=figs, bar=bar,
        baseline=dict(mv49_results_sha256=baseline['sha256'], Z_means_of_three=baseline['Z'], kappa=kappas,
                      seeds=[[[spread.SEEDS[i] for i in x] for x in group] for group in baseline['groups']]),
        stalled=dict(search=hits(searched), final=hits(trained)),
        beside_deciding_nothing=beside | dict(
            chosen=[s['pair'] and dict(test_fold=s['test_fold'], rate=s['pair'][0], epochs=s['pair'][1])
                    for s in searches],
            edge=[arm._edge(s['pair']) for s in searches] if row == 'MV-52' else None),
        counts=plan.snapshot['counts'], search_models=searched, final_models=trained, predictions_sha256=predictions,
        thread_caps={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        lease=os.environ.get('GQ_LEASE'), numpy=np.__version__)
    mt._publish(out/'results.json', own._plain(result))
    return {k: result[k] for k in ('reading', 'figures', 'bar', 'stalled')} | dict(
        results_sha256=mz.ec.sha256(out/'results.json'))


# --- commands -------------------------------------------------------------------------------------------------------

def run(row, stage, folds=(), record_root=preregistration.DEFAULT_ROOT):
    plan, digest = _confirmed(row, record_root)
    if not os.environ.get('GQ_LEASE', '').strip():
        raise SystemExit('refused: this stage requires a gq lease')
    if stage == 'fit':  # locks its folds, so that two jobs can run
        return _fit(row, plan, digest, list(folds))
    with own.mv18._exclusive(OUT[row]):
        return dict(predict=_predict, read=_read)[stage](row, plan, digest)


def main(argv=None):
    parser = argparse.ArgumentParser(description="MV-52 and MV-53: a larger encoder, and headings in MV-36's input")
    parser.add_argument('row', choices=list(GATES))
    parser.add_argument('stage', choices=['freeze', 'fit', 'predict', 'read'])
    parser.add_argument('folds', type=int, nargs='*', help='test folds for fit')
    asked = parser.parse_args(argv)
    if bool(asked.folds) != (asked.stage == 'fit'):
        parser.error('test folds go with fit, and only there')
    result = freeze(asked.row) | dict(freeze_sha256=mz.ec.sha256(OUT[asked.row]/'freeze.json')) \
        if asked.stage == 'freeze' else run(asked.row, asked.stage, asked.folds)
    print(json.dumps(own._plain(result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
