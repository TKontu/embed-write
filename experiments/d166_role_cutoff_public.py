"""MV-138 (D-166): does the role cut-off fitted on private reports keep its promise on public text?

Caller: its own command line, unwired by design until G-04::

    python -m experiments.d166_role_cutoff_public freeze | verify-freeze [--allow-step2]     (step 1, nothing is computed)
    python -m experiments.d166_role_cutoff_public ready | evaluate                           (step 2, once)

Written before MV-135's predictions exist. ``evaluate`` refuses until MV-135's results record stands on ``origin/main`` with the
digests of its outputs. It runs whichever way MV-135 reads.

The temperature and the cut-off are those the production checkpoint gets: the same function on the same private out-of-fold
predictions. Nothing is fitted on public text. LLM-built and provisional: no person judged a sentence, no gate is passed.
``test_half`` is refused by document id before any label or text is read. Memory: the predictions of MV-135 (about 10,600
sentences, 15 models) and the two label tables.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments import d112_confidence_triage_discovery as mv89
from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d159_mv135_production as prod
from experiments import d159_mv135_retrain as mv135
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_reader_budget as budget
from experiments import preregistration

ROW, GATE = 'MV-138', 'd166_role_cutoff_public'
DRAWS, SEED = 2000, 138001
PROMISE, CARRIES = 0.10, 0.13
PUBLISHED_SHA256 = {
    'freeze.json': 'fcdca6b2220c893d442536f599e0f24cbcd15a850965e8a2ff117557f3eaa634',
    'd159_mv135_production.json': '2e13dd78f957970620a7c37313ba8956124f8bd0bbfd6cac0cf60c47268f37d1',
    'calibration.json': 'b78976d6084585558837301b5eddb620ad590ee756802cba53a5bb190eb5f164'}


class At(NamedTuple):
    """Every place this row reads or writes. Only ``out`` and ``record`` are written."""
    out: Path
    record: Path
    prod: prod.At  # with the places of MV-135
    mv122: Path    # the folder with MV-122's calibration.json, for the old model


PRODUCTION = At(out=mv122.MOVES / 'mv138-r313', record=preregistration.DEFAULT_ROOT / f'{GATE}.json', prod=prod.PRODUCTION,
                mv122=mv122.OUT)
_refuse = mv135._refuse


# --- the reading ----------------------------------------------------------------------------------------------------

NONE, YES, NO, OPEN = ('no cut-off to test', 'the promise carries over', 'the promise does not carry over', 'not decided')
LEADS_TO = {
    NONE: 'the cut-off stays as it is and the limit is written beside it',
    YES: 'the cut-off is the candidate for LY-03 and LY-07 on text of any of the kinds read here',
    NO: 'on a kind of text the model was not trained on, a role is the candidate for being shown only after the slow layer '
        'confirms it, and this is named to the operator with G-04',
    OPEN: 'the cut-off stays as it is and the limit is written beside it',
}


def reading(cutoff, interval) -> str:
    """The four readings in their order, from unrounded values. ``interval``: that of E, or None where E has no value."""
    if cutoff is None:
        return NONE
    if not mv122._num(cutoff) or not 0 < cutoff <= 1:
        raise _refuse('no reading, the cut-off is neither null nor a number above 0 and at most 1')
    if interval is None:
        return OPEN
    low, high = mv135._ends(interval, 'E')
    if low < 0 or high > 1:
        raise _refuse('no reading, the interval of E is not one of a share')
    return YES if high < CARRIES else NO if low > PROMISE else OPEN


# --- the figures ----------------------------------------------------------------------------------------------------

def share(part: np.ndarray, whole: np.ndarray, docs: np.ndarray) -> dict:
    """The share of ``part`` in ``whole`` (models, sentences) for each model, then the mean over the models. The interval
    draws whole documents, the same for every model. Where a model has no sentence in ``whole`` the mean has no value; where
    that happens in a draw there is no interval."""
    names = sorted(set(docs.tolist()))
    top, low = (np.stack([x[:, docs == d].sum(1) for d in names], 1) for x in (part & whole, whole))

    def each(chosen):
        n = low[:, chosen].sum(1)
        return np.divide(top[:, chosen].sum(1), n, out=np.full(len(n), np.nan), where=n > 0)
    models = each(np.arange(len(names)))
    ci = d116._cluster_bootstrap_ci(names, lambda i: float(each(i).mean()), draws=DRAWS, seed=SEED)
    return {'value': float(models.mean()) if np.isfinite(models).all() else None,
            'interval': [ci['lo'], ci['hi']] if ci['n_valid_draws'] == DRAWS else None, 'finite_draws': ci['n_valid_draws'],
            'sentences': float(low.sum(1).mean()), 'each_model': [float(x) if math.isfinite(x) else None for x in models]}


def _calibrated(probs: np.ndarray, temperature: float) -> np.ndarray:
    """(models, sentences, classes) after the served temperature; the checks of the values are MV-89's."""
    checked = mv89._validate_seed_probs(probs, num_seeds=len(probs), num_classes=probs.shape[2])
    return mv89.apply_temperature(checked.reshape(-1, probs.shape[2]), temperature).reshape(probs.shape)


def served(probs: np.ndarray, temperature: float, cutoff) -> tuple:
    """(the role each model says, whether the product would show it), as MV-122's ``apply_calibration`` decides."""
    p = _calibrated(probs, temperature)
    shown = np.zeros(p.shape[:2], bool) if cutoff is None else p.max(2) >= cutoff
    return p.argmax(2), shown


def says_yes(probs: np.ndarray, temperature: float, threshold: float) -> np.ndarray:
    return _calibrated(probs, temperature)[:, :, 1] >= threshold


def _models(probs: np.ndarray) -> np.ndarray:
    """(5 folds, 3 seeds, sentences, classes) -> the 15 models, each alone."""
    return probs.reshape(-1, *probs.shape[2:])


def _role_figures(docs, truth, said, shown) -> dict:
    agreed = np.broadcast_to(truth >= 0, said.shape)
    return {'E': share(said != truth, shown & agreed, docs), 'shown_of_agreed': share(shown, agreed, docs),
            'wrong_without_a_cutoff': share(said != truth, agreed, docs)}


def _each_role(docs, truth, said, shown) -> dict:
    out, agreed, wrong = {}, np.broadcast_to(truth >= 0, said.shape), said != truth
    for k, role in enumerate(mv122.ROLE_CLASSES):
        its = np.broadcast_to(truth == k, said.shape)
        out[role] = {'wrong_when_shown_as_it': share(wrong, shown & agreed & (said == k), docs),
                     'wrong_when_agreed_as_it': share(wrong, shown & its, docs),
                     'shown_when_agreed_as_it': share(shown, its, docs)}
    return out


def _each_reader(docs, rows, said, shown) -> dict:
    """The model against each reader alone and the readers against each other, on the same sentences: those both answered."""
    code = {r: k for k, r in enumerate(mv122.ROLE_CLASSES)}
    gemma, qwen = (np.array([code.get(r['role'][side], -1) for r in rows]) for side in 'AB')
    both = np.broadcast_to((gemma >= 0) & (qwen >= 0), said.shape)
    pairs = {'model_against_gemma': said != gemma, 'model_against_qwen': said != qwen,
             'gemma_against_qwen': np.broadcast_to(gemma != qwen, said.shape)}
    return {'sentences': len(rows), 'both_answered': int(both[0].sum()),
            **{name: {k: share(x, among, docs) for k, x in pairs.items()} for name, among in (('shown', shown & both), ('all', both))}}


def _each_mark(side: mv135.Side, marks, calibration: dict) -> dict:
    out = {}
    for m in marks:
        if m not in side.truth:
            out[m] = None  # not measured on public text
            continue
        truth, at = side.truth[m], side.truth[m] >= 0
        yes = says_yes(_models(side.new[m]), calibration['temperatures'][m], calibration['mark_thresholds'][m])
        kappas = [d116._cohen_kappa(truth[at], x[at].astype(np.int64), 2) for x in yes]
        out[m] = {'kappa': float(np.mean(kappas)) if np.isfinite(kappas).all() else None,
                  'wrong_when_yes': share(yes != truth, yes & at, side.docs),
                  'missed': share(~yes, np.broadcast_to(truth == 1, yes.shape), side.docs)}
    return out


# --- the two numbers ------------------------------------------------------------------------------------------------

def two_numbers(at: At, labels: mv135.Labels) -> tuple:
    """The temperatures, the role cut-off and the thresholds of the production checkpoint, and the role's nested figures on
    private text: by the function its ``calibrate`` uses, on the predictions it uses. ``calibrate`` is not called, and nothing
    is written."""
    kit = prod._kit(labels.marks)
    plan, probs = prod._out_of_fold(at.prod, prod.Run(labels, {}, kit))
    folds = np.array([plan.fold_of_doc[d] for d in plan.doc_of_sent])
    got = {h: kit._calibrate_head(h, probs[h], plan.truth[h], folds, plan.head_classes[h]) for h in kit.HEADS}
    calibration = {'temperatures': {h: x[0] for h, x in got.items()}, 'role_accept_tau': got['role'][1],
                   'mark_thresholds': {m: got[m][1] for m in kit.MARKS}}
    kit.check_calibration(calibration)
    return calibration, got['role'][2]['nested_triage']


def same_as_production(at: At, calibration: dict) -> bool:
    """False while the production checkpoint has no calibration.json; refused if it has other numbers."""
    path = Path(at.prod.out) / 'calibration.json'
    if not path.exists():
        return False
    held = mtm._load_json(path, 'calibration.json')
    differ = [k for k, x in calibration.items() if k not in held or held[k] != x]
    if differ:
        raise _refuse(f"the production checkpoint's calibration.json has other numbers: {differ}")
    return True


# --- step 2 ---------------------------------------------------------------------------------------------------------

def mv135_result(at: At, labels: mv135.Labels) -> dict:
    """The digests of MV-135's outputs on origin/main and its readings. Unlike the production checkpoint's check of the same
    name it takes every reading; else the files must belong together in the same way."""
    folder, names = Path(at.prod.mv135.out), prod.RESULT_FILES
    digests = mv135.pinned(mv135._on_main(at.prod.mv135, prod.RESULT_RECORD), names)
    for name, digest in digests.items():
        if not (folder / name).is_file() or mtm._sha256_file(folder / name) != digest:
            raise _refuse(f"MV-135's {name} is missing or is not the file whose sha256 stands on origin/main")
    results, meta = (mtm._load_json(folder / name, name) for name in names[:2])
    for said in (results, meta):
        if said.get('freeze_sha256') != mtm._sha256_file(folder / 'freeze.json'):
            raise _refuse("MV-135's results were made under another freeze")
        if said.get('predictions_sha256') != digests[names[2]]:
            raise _refuse("MV-135's results were read from other predictions")
        if said.get('labels') != labels.about:
            raise _refuse("MV-135's results come from other labels than origin/main names now")
    try:
        again, stored = prod._read_again(results, [m for m in labels.marks if m not in mv135.KEPT]), results['readings']
    except (AttributeError, KeyError, TypeError) as e:
        raise _refuse(f"MV-135's results.json has no complete reading ({type(e).__name__}: {e})") from None
    if stored != again:
        raise _refuse(f"MV-135's stored reading {stored} does not follow from its stored figures, which give {again}")
    follows = again['leads_to'] == 'production_checkpoint'
    return {'sha256': digests, 'readings': again, 'checkpoint_follows': follows,
            'said': 'a production checkpoint with this cut-off follows' if follows else
                    'no checkpoint follows from MV-135 unless the planner decides otherwise: these figures are of its 15 models'}


def _public_docs(at: At) -> set:
    """The ids of the public documents, from the plan of sentences: it holds no label and no text."""
    plan = mtm._load_json(Path(at.prod.mv135.data.ood_dir) / 'eval_plan.json', 'eval_plan.json')
    return {s['doc'] for s in plan['stretches']}


def _isolation(at: At) -> tuple:
    """Document ids only. The private and the public documents against the 29 of ``test_half`` and those of MV-33, and the
    public ones against those the models were trained on."""
    got, public = mv122.load_isolation(at.prod.mv135.data.mv122()), _public_docs(at)
    locked = got['blocked'] - got['docs']
    if not public or public & locked:
        raise _refuse(f'{len(public & locked)} of {len(public)} public document(s) are locked (test_half or MV-33)')
    if public & got['docs']:
        raise _refuse(f'{len(public & got["docs"])} public document(s) are among those the models were trained on')
    return locked, {**got['counts'], 'public_docs': len(public), 'public_docs_locked_or_trained_on': 0}


def _start(at: At) -> tuple:
    """Everything that must hold before a figure: the pins, the document ids, the records, the labels, MV-135's result."""
    verify_freeze(at, allow_step2=True)
    mv135.verify_freeze(at.prod.mv135, allow_step2=True)
    locked, counts = _isolation(at)
    own._own_record(at)
    mv135._own_record(at.prod.mv135)
    labels = mv135.load_labels(at.prod.mv135, locked)
    return labels, mv135_result(at, labels), counts


def ready(at: At = PRODUCTION) -> dict:
    """The conditions of step 2, each True or the reason why not. Nothing is written."""
    def labels():
        return mv135.load_labels(at.prod.mv135, _isolation(at)[0])
    checks = {'freeze': lambda: verify_freeze(at, allow_step2=True),
              'mv135_freeze': lambda: mv135.verify_freeze(at.prod.mv135, allow_step2=True),
              'isolation': lambda: _isolation(at),
              'own_record': lambda: (own._own_record(at), mv135._own_record(at.prod.mv135)),
              'labels': labels, 'mv135_result': lambda: mv135_result(at, labels())}
    out = {}
    for name, check in checks.items():
        try:
            check()
            out[name] = True
        except SystemExit as e:
            out[name] = str(e)
    return out


def evaluate(at: At = PRODUCTION) -> dict:
    """Every figure once."""
    out, m135 = Path(at.out), at.prod.mv135
    if (out / 'results.json').exists():
        raise _refuse('results.json exists')
    labels, result, counts = _start(at)
    calibration, nested = two_numbers(at, labels)
    equal = same_as_production(at, calibration)
    meta = mtm._load_json(Path(m135.out) / 'score' / 'score.json', 'score/score.json')
    with np.load(Path(m135.out) / prod.RESULT_FILES[2], allow_pickle=False) as held:
        side = mv135._sides(m135, labels, meta, {k: held[k] for k in held.files})['public']  # with MV-135's own checks
    docs, truth, cutoff = side.docs, side.truth['role'], calibration['role_accept_tau']
    probs = _models(side.new['role'])
    said, shown = served(probs, calibration['temperatures']['role'], cutoff)
    main_figures = _role_figures(docs, truth, said, shown)
    E = main_figures.pop('E')

    old_numbers = mtm._load_json(Path(at.mv122) / 'calibration.json', 'mv122/calibration.json')
    mv122.check_calibration(old_numbers)
    old = {'temperature': old_numbers['temperatures']['role'], 'cutoff': old_numbers['role_accept_tau']}
    beside = {
        **main_figures,
        'shown_of_all': share(shown, np.ones(shown.shape, bool), docs),
        'by_source': {name: _role_figures(docs[keep], truth[keep], said[:, keep], shown[:, keep])
                      for name, keep in (('arxiv', side.arxiv), ('books', ~side.arxiv))},
        'each_role': _each_role(docs, truth, said, shown),
        'private_nested': nested,
        'each_reader_alone': _each_reader(docs, labels.public, said, shown),
        'each_mark': _each_mark(side, labels.marks, calibration),
        'old_model': {**old, **_role_figures(docs, truth, *served(_models(side.old['role']), old['temperature'], old['cutoff']))},
    }
    read = reading(cutoff, E['interval'])
    results = {
        'row': ROW, 'gate': GATE, 'disclaimer': DISCLAIMER, 'limits': LIMITS,
        'freeze_sha256': mtm._sha256_file(out / 'freeze.json'), 'mv135': result, 'labels': labels.about, 'isolation': counts,
        'models': len(probs),
        'population': {'sentences': len(truth), 'documents': len(set(docs.tolist())), 'agreed_role': int((truth >= 0).sum())},
        'bootstrap': {'draws': DRAWS, 'seed': SEED},
        'calibration': {**calibration, 'equal_to_the_production_checkpoint': equal},
        'reading': read, 'leads_to': LEADS_TO[read], 'E': E, 'beside': beside,
        'read_by_the_reading': ['calibration/role_accept_tau', 'E/interval'], 'lease': mts._gq_lease(), 'cloud_spend_usd': 0.0,
    }
    results = json.loads(json.dumps(results, allow_nan=False))  # a non-finite figure stops here, before the file exists
    mtm._atomic_json(out / 'results.json', results)
    return results


# --- step 1: the freeze ---------------------------------------------------------------------------------------------

DISCLAIMER = (
    'LLM-built and provisional (D-110, D-112, D-159): the training labels and the reference are two local language models that '
    'agree. No expert or operator judged a sentence, it is no gate pass, and it changes no flag, gate or default. The locked '
    'private test_half is not read.')
LIMITS = [
    'E counts only sentences on which two readers agree, which are the easier ones. It is agreement with two local readers, '
    'not correctness.',
    'The 15 models are fold models, each trained on about 80 % of the documents. The product serves one model trained on all of '
    'them, and that one is not read here.',
    'The public text is of two kinds, arXiv papers and Gutenberg books, 40 documents. Another kind is not tested.',
    'The interval covers which documents were drawn, not which seeds were trained.',
]
RULES = {
    'order': [NONE, YES, NO, OPEN],
    NONE: 'the cut-off is null',
    YES: f'the upper end of E is under {CARRIES}',
    NO: f'the lower end of E is above {PROMISE}',
    OPEN: 'otherwise; also if E has no interval, because a model shows no sentence with an agreed role in the population or in '
          'one of the draws',
    'values': 'unrounded; an interval that is not two finite ordered numbers from 0 to 1, or a cut-off that is neither null nor a '
              'number above 0 and at most 1, stops evaluate, and no results.json is written',
    'leads_to': LEADS_TO,
}
SPEC = {
    'models': "MV-135's 15, 5 folds and 3 seeds, each read alone",
    'two_numbers': {
        'function': "_calibrate_head of MV-122 in the production checkpoint's private copy, as its calibrate uses it",
        'predictions': "MV-135's private out-of-fold predictions, 3 seeds pooled", 'public_text': 'nothing is fitted on it',
        'compared': 'if calibration.json of the production checkpoint exists, its temperatures, role cut-off and mark thresholds '
                    'must be equal to the last digit, or evaluate refuses'},
    'population': "OOD-01's 3,360 sentences in 40 public documents; the reading uses those on whose role both readers of MV-134 "
                  'agree; an agreed other is a class like the rest, as in the fit of the cut-off',
    'figure_E': 'for each model the share of wrong roles among the sentences at or above the cut-off, then the mean over the 15',
    'bootstrap': {'unit': 'whole document', 'draws': DRAWS, 'seed': SEED, 'interval': [0.025, 0.975],
                  'pairing': 'all models and all figures of a population on the same draws'},
    'beside_deciding_nothing': {
        'shown': 'the share shown, of the sentences with an agreed role and of all',
        'by_source': 'arXiv and books apart, each with draws of its own documents',
        'each_role': 'E by the role the model shows and by the agreed role, and the share shown of each agreed role',
        'private_nested': "the production checkpoint's nested figures: each fold with values fitted on the other four",
        'each_reader_alone': 'on all sentences that both readers answered, shown and in all: the model against Gemma, against '
                             'Qwen, and the two against each other',
        'each_mark': 'at its threshold: kappa, the share of wrong ones among the yes, the share of agreed yes missed',
        'old_model': "MV-84's 15 models with MV-122's temperature and cut-off against the same labels",
        'wrong_without_a_cutoff': 'the share of wrong roles among all sentences with an agreed role'},
    'may_run': {
        'record': f'docs/{prod.RESULT_RECORD} on origin/main, one whole line for each file: <sha256><two spaces><name>',
        'files': list(prod.RESULT_FILES),
        'same': 'the files are those of the digests; they name the same freeze, the same predictions and the labels that origin/main '
                'names now; the stored reading follows from the stored figures',
        'any_reading': 'every reading of MV-135 is taken; if it leads to no checkpoint, results.json says so',
        'order': 'both freezes, document ids against test_half and MV-33, both records, the labels, the result; then predictions'},
}
BLIND = {'step2_run': False, 'labels_read': False, 'predictions_read': False, 'upstream_files_parsed_by_freeze': False,
         'model_weights_loaded': False, 'gpu_fits_run': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0}

# Published: MV-90's error among shown roles, 3-seed means on private text; MV-122's share shown by one model;
# MV-134's number of public sentences with an agreed role.
PUBLISHED = {'mv90_error': 0.1001, 'mv90_interval': (0.0824, 0.1270), 'mv90_shown': 2648, 'mv90_documents': 24,
             'mv122_share_shown': 0.629693, 'mv134_public_agreed': 2283, 'public_documents': 40}


def detectable() -> dict:
    """What the interval of E can be expected to tell apart, from published figures only."""
    p, spread = PUBLISHED, PROMISE * (1 - PROMISE)
    half = (p['mv90_interval'][1] - p['mv90_interval'][0]) / 2
    alone = 1.96 * math.sqrt(p['mv90_error'] * (1 - p['mv90_error']) / p['mv90_shown'])
    within = ((half / alone) ** 2 - 1) / (p['mv90_shown'] / p['mv90_documents'] - 1)
    shown = p['mv134_public_agreed'] * p['mv122_share_shown']
    error = math.sqrt(spread / shown * (1 + (shown / p['public_documents'] - 1) * within))
    reach = (1.96 + 0.8416) * error

    def chance(true):
        return round(0.5 * (1 + math.erf(((CARRIES - true) / error - 1.96) / math.sqrt(2))), 2)
    return {
        'published': p, 'expected_sentences_shown': round(shown), 'correlation_within_a_document': round(within, 4),
        'expected_half_width': round(1.96 * error, 4),
        'usually_carries_over_below': round(CARRIES - reach, 4), 'usually_does_not_carry_over_above': round(PROMISE + reach, 4),
        'chance_to_read_carries_over_if_E_is': {str(x): chance(x) for x in (0.08, 0.09, 0.10, 0.11, 0.12)},
        'method': "MV-90's interval on private text gives the likeness of sentences in one document; it is taken over to 40 public "
                  'documents, at an error of 10 %. "Usually" is 80 % of the time.',
        'limits': 'the likeness may differ on public text, the share shown there is not known, and the mean over 15 models is '
                  'taken to be no steadier than one'}


def step2_commands() -> dict:
    """Every command of step 2 in its order."""
    def command(stage, estimate):
        return (f'/work/gpuqueue/bin/gq run -c cpu:1 -e {estimate} -n "embed-write MV-138 {stage}" -- env PYTHONPATH=. '
                'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 '
                f'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none {mv122.GATE_PYTHON} -m experiments.{GATE} {stage}')
    return {'ready': 'git fetch -q origin main && ' + command('ready', '3m'), 'verify_freeze': command('verify-freeze', '3m'),
            'evaluate': command('evaluate', '4m')}


def upstream(at: At) -> dict:
    """Every file that is not code: group -> name -> path."""
    return {**prod.upstream(at.prod),
            'mv135_production': {'freeze.json': Path(at.prod.out) / 'freeze.json',
                                 'd159_mv135_production.json': Path(at.prod.record)},
            'mv122': {'calibration.json': Path(at.mv122) / 'calibration.json'}}


def upstream_hashes(at: At) -> dict:
    """SHA-256 of raw bytes; nothing is parsed."""
    out = prod.upstream_hashes(at.prod)
    for group in ('mv135_production', 'mv122'):
        out[group] = {}
        for name, path in upstream(at)[group].items():
            if not path.is_file():
                raise _refuse(f'{group}/{name} is missing')
            out[group][name] = mtm._sha256_file(path)
            if at.prod.mv135.data.expected_sha256 is not None and out[group][name] != PUBLISHED_SHA256[name]:
                raise _refuse(f'{group}/{name} differs from its published sha256')
    return out


def _body(at: At) -> dict:
    return json.loads(json.dumps({
        'gate': GATE, 'row': ROW, 'decision': 'D-166', 'provisional': True, 'not_a_gate_pass': True, 'disclaimer': DISCLAIMER,
        **BLIND, **SPEC, 'readings': RULES, 'limits': LIMITS, 'detectable': detectable(),
        'step2_precondition': "An independent D-034 review of this freeze is passed and it is merged; MV-135's results are audited "
                              'and merged. ready checks all but the review and the audit.',
        'step2_commands': step2_commands(), 'code_sha256': own.code_hashes(), 'upstream_sha256': upstream_hashes(at)}))


# The freeze, its check and the check of the loaded modules are MV-135's, in a private copy with this row's names.
own = budget._private_module(mv135)
own.GATE, own._body, own.STEP2_NAMES = GATE, _body, {'freeze.json', 'results.json'}


def freeze(at: At = PRODUCTION) -> dict:
    """Write one private file and the tracked record. A second freeze gives the same bytes."""
    return own.freeze(at)


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Compute everything again and refuse on any difference."""
    return own.verify_freeze(at, allow_step2=allow_step2)


# --- the commands ---------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'ready', 'evaluate'):
        p = sub.add_parser(name)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true', help='accept the file that step 2 writes')
    args = parser.parse_args(argv)
    own.check_modules()
    run = {'freeze': freeze, 'verify-freeze': lambda: verify_freeze(allow_step2=args.allow_step2), 'ready': ready,
           'evaluate': evaluate}[args.command]
    got = run()
    print(json.dumps(got, indent=2, ensure_ascii=False, allow_nan=False))
    own.check_modules()
    return 0 if args.command != 'ready' or all(x is True for x in got.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
