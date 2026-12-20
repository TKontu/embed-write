"""MV-135, step 3 (D-159, D-161): the production checkpoint on MV-134's labels, with its own calibration and serve bundle.

Caller: its own command line, unwired by design until the gate passes::

    python -m experiments.d159_mv135_production freeze | verify-freeze [--allow-step2]             (part 1, nothing is fitted)
    python -m experiments.d159_mv135_production ready | train | calibrate | export-bundle | verify-bundle         (part 2)

Written before any fit of MV-135. ``train`` and every later command refuse until MV-135's results record stands on
``origin/main`` with the digests of its outputs and its stored reading leads to a checkpoint.

The recipe, the labels, the heads and the loss weights are MV-135's, through its functions. The fit, the calibration and the
check of the bundle are MV-122's functions. Both modules are pinned and stay as they are: each runs here as a private copy
whose settings (heads, seeds, source of the predictions, names) are this row's.

LLM-built and provisional: no person judged a sentence, no gate is passed. ``test_half`` is refused by document id before any
text is opened. Memory: one model at a time; the text and the predictions of 24 documents.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d119_mv126_topup_effect as t126
from experiments import d159_mv135_retrain as mv135
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import moves_reader_budget as budget
from experiments import preregistration

ROW, GATE = 'MV-135', 'd159_mv135_production'
SEEDS = (135101, 135102, 135103)  # one checkpoint; the last two only replace a stalled or non-finite fit
BUNDLE_SCHEMA = 'mv135-production-bundle/1'
RESULT_RECORD = 'discovery/mv135-retrain-results-r313.md'
RESULT_FILES = ('results.json', 'score/score.json', 'score/predictions.npz')
MV135_SHA256 = {'freeze.json': '732147ff3847d3e52c49443611fc06f65ef64f031ac11af7651fed9b71b9e43f',
                'd159_mv135_retrain.json': 'a0aed228dfd88959eb97ca84ad2b0412e8cb412120695cd8117daec860760f1c'}


class At(NamedTuple):
    """Every place this row reads or writes. Only ``out`` and ``record`` are written."""
    out: Path
    record: Path
    mv135: mv135.At


PRODUCTION = At(out=mv122.MOVES / 'mv135p-r313', record=preregistration.DEFAULT_ROOT / f'{GATE}.json', mv135=mv135.PRODUCTION)
_refuse = mv135._refuse


# --- may a checkpoint be made? ------------------------------------------------------------------------------------

def _read_again(results: dict, new_heads: list) -> dict:
    """MV-135's readings, by its own rules from its stored figures."""
    def ends(x):
        return x['difference_interval']
    role = mv135.role_reading(*(ends(results['role'][p]) for p in mv135.PARTS))
    marks = mv135.marks_reading({p: {m: ends(x) for m, x in results['marks'][p].items()} for p in mv135.PARTS})
    heads = {h: mv135.head_reading(*(results['new_heads'][h]['private'][k] for k in ('new', 'new_interval'))) for h in new_heads}
    return {'role': role, 'marks': marks, 'new_heads': heads, 'leads_to': mv135.leads_to(role, marks)}


def mv135_result(at: At, labels: mv135.Labels) -> dict:
    """The digests of MV-135's outputs on origin/main and its readings; refused unless they lead to a checkpoint."""
    folder = Path(at.mv135.out)
    digests = mv135.pinned(mv135._on_main(at.mv135, RESULT_RECORD), RESULT_FILES)
    for name, digest in digests.items():
        if not (folder / name).is_file() or mtm._sha256_file(folder / name) != digest:
            raise _refuse(f"MV-135's {name} is missing or is not the file whose sha256 stands on origin/main")
    results, meta = (mtm._load_json(folder / name, name) for name in RESULT_FILES[:2])
    for said in (results, meta):
        if said.get('freeze_sha256') != mtm._sha256_file(folder / 'freeze.json'):
            raise _refuse("MV-135's results were made under another freeze")
        if said.get('predictions_sha256') != digests[RESULT_FILES[2]]:
            raise _refuse("MV-135's results were read from other predictions")
        if said.get('labels') != labels.about:
            raise _refuse("MV-135's results come from other labels than origin/main names now")
    try:
        again, stored = _read_again(results, [m for m in labels.marks if m not in mv135.KEPT]), results['readings']
    except (AttributeError, KeyError, TypeError) as e:
        raise _refuse(f"MV-135's results.json has no complete reading ({type(e).__name__}: {e})") from None
    if stored != again:
        raise _refuse(f"MV-135's stored reading {stored} does not follow from its stored figures, which give {again}")
    if again['leads_to'] != 'production_checkpoint':
        raise _refuse(f'the role reads {again["role"]!r} and the kept marks read {again["marks"]!r}: the planner decides, '
                      "and MV-122's checkpoint stays")
    return {'sha256': digests, 'readings': again}


class Run(NamedTuple):
    labels: mv135.Labels
    basis: dict  # what the checkpoint rests on: the labels, MV-135's digests and readings
    kit: object  # MV-122's module with this row's settings


def _start(at: At) -> Run:
    """Everything that must hold before any command of part 2: the pins, the document ids, the records, the reading."""
    verify_freeze(at, allow_step2=True)
    labels, counts = mv135._start(at.mv135)  # its freeze, the ids against test_half and MV-33, its record, the labels
    own._own_record(at)
    basis = json.loads(json.dumps({'labels': labels.about, 'mv135': mv135_result(at, labels)}))
    kit = _kit(labels.marks)
    kit._start_step2 = lambda *_: {'docs': {r['doc'] for r in labels.discovery}, 'counts': counts}  # checked just above
    path = Path(at.out) / 'basis.json'
    if not path.exists():
        mtm._atomic_json(path, basis)
    elif mtm._load_json(path, 'basis.json') != basis:
        raise _refuse('an earlier step ran on other labels or on another result of MV-135')
    return Run(labels, basis, kit)


def ready(at: At = PRODUCTION) -> dict:
    """The conditions of part 2, each True or the reason why not. Nothing is written."""
    def labels():
        return mv135.load_labels(at.mv135, mv135._locked(at.mv135)[0])
    checks = {'freeze': lambda: verify_freeze(at, allow_step2=True),
              'mv135_freeze': lambda: mv135.verify_freeze(at.mv135, allow_step2=True),
              'own_record': lambda: (mv135._own_record(at.mv135), own._own_record(at)),
              'labels': labels, 'mv135_result': lambda: mv135_result(at, labels())}
    out = {}
    for name, check in checks.items():
        try:
            check()
            out[name] = True
        except SystemExit as e:
            out[name] = str(e)
    return out


# --- MV-122's functions with this row's settings --------------------------------------------------------------------

def _kit(marks):
    """A private copy of MV-122's module for these heads. MV-122 itself keeps its own."""
    if ('role', *marks) not in mv135.HEADS.values():
        raise _refuse(f'the heads are not the 9 or 10 of MV-135: {["role", *marks]}')
    kit = budget._private_module(mv122)
    kit.ROW, kit.GATE, kit.BUNDLE_SCHEMA, kit.DISCLAIMER = ROW, GATE, BUNDLE_SCHEMA, DISCLAIMER
    kit.MARKS, kit.HEADS, kit.SEEDS = tuple(marks), ('role', *marks), SEEDS
    kit.MARK_POS_WEIGHTS, kit.LEGACY_ALIAS = {}, {}
    kit.SPEC = {k: SPEC[k] for k in ('calibration', 'label_provenance')}  # what calibration.json says about itself
    return kit


def _write_inputs(at: At, folder: Path, labels: mv135.Labels) -> dict:
    """MV-135's training files for all 24 documents, its check of the plan, then one seed and two replacements."""
    files = mv135._write_inputs(at.mv135, folder, labels)
    mv135.check_plan(mtm.build_plan(files), t126.baseline_plan(at.mv135.data), labels)
    config = mtm._load_json(files['config'], 'config.json')
    config['training'].update(seeds=[SEEDS[0]], replacement_seeds=list(SEEDS[1:]))
    for rule in config['stall'].values():
        rule['max_replacements'] = len(SEEDS) - 1
    mtm._atomic_json(files['config'], config)
    return files


def train(at: At = PRODUCTION, *, engine_factory=mtm.TorchEngine, device=None) -> dict:
    """One checkpoint on all discovery documents, by MV-122's ``train``."""
    run = _start(at)
    run.kit._write_inputs = lambda inputs, folder, topup: _write_inputs(at, folder, run.labels)
    return run.kit.train(at.mv135.data.mv122(), out=at.out, record_path=at.record, engine_factory=engine_factory, device=device)


def _out_of_fold(at: At, run: Run) -> tuple:
    """The private predictions of MV-135's 15 models, each on the documents it never saw, and the agreed labels of
    ``origin/main`` in the same order, as MV-122's ``calibrate`` takes them."""
    base = t126.baseline_plan(at.mv135.data)
    place, n = mv135._places(base), len(base.doc_of_sent)
    classes = {h: mv135._classes(h) for h in run.kit.HEADS}
    with np.load(Path(at.mv135.out) / RESULT_FILES[2], allow_pickle=False) as held:
        probs = {h: held[f'private__{h}'] for h in classes if f'private__{h}' in held.files}
    for h, names in classes.items():
        if h not in probs or probs[h].shape != (len(t126.SEEDS), n, len(names)):
            raise _refuse(f"MV-135's private predictions of {h} do not line up with the sentences")
    truth = {h: [None] * n for h in classes}
    for h, names in classes.items():
        for r, code in zip(run.labels.discovery, mv135._codes(run.labels.discovery, h), strict=True):
            truth[h][place[mv135._key(r)]] = names[code] if code >= 0 else None
    return SimpleNamespace(doc_of_sent=base.doc_of_sent, fold_of_doc=base.fold_of_doc, truth=truth, head_classes=classes), probs


def calibrate(at: At = PRODUCTION) -> dict:
    """MV-122's ``calibrate`` on MV-135's out-of-fold predictions."""
    run = _start(at)
    run.kit._mv84_oof = lambda inputs: _out_of_fold(at, run)
    return run.kit.calibrate(at.mv135.data.mv122(), out=at.out, record_path=at.record)


# --- the bundle ---------------------------------------------------------------------------------------------------

def _heads_read(heads, readings: dict) -> dict:
    """What MV-135 read of each head, and whether a product may show it. Only a weak new head is not shown."""
    said = {h: readings['new_heads'].get(h, 'kept') for h in heads}
    return {h: {'reading': x, 'shown': x != 'weak'} for h, x in said.items()}


def export_bundle(at: At = PRODUCTION) -> dict:
    """The files of MV-122's bundle, with a manifest that says what is shown, what has no head, and the limits."""
    run, out = _start(at), Path(at.out)
    summary, bundle = run.kit._trained(out), out / 'bundle'
    run.kit.check_calibration(mtm._load_json(out / 'calibration.json', 'calibration.json'))
    if bundle.exists():
        raise _refuse('a bundle folder already exists')
    config = mtm._load_json(out / 'inputs' / 'config.json', 'config.json')
    encoder = {k: v for k, v in config['encoder'].items() if k not in ('model_dir', 'files_sha256')}
    sources = {'model.safetensors': out / 'checkpoint' / 'model.safetensors', 'calibration.json': out / 'calibration.json'}
    if encoder['kind'] == 'hf':
        sources |= {n: Path(at.mv135.data.model_dir) / n for n in mv122.BUNDLE_MODEL_FILES}
    files = {name: mtm._sha256_file(source) for name, source in sources.items()}
    for name, source in sources.items():
        mts._copy_atomic(source, bundle / name, files[name])
    manifest = {
        'schema': BUNDLE_SCHEMA, 'row': ROW, 'disclaimer': DISCLAIMER, 'limits': LIMITS, 'roles': list(mv122.ROLES),
        'role_classes': list(mv122.ROLE_CLASSES), 'marks': list(run.kit.MARKS), 'heads': list(run.kit.HEADS),
        'heads_read': _heads_read(run.kit.HEADS, run.basis['mv135']['readings']),
        'no_head': {m: why for m, why in NO_HEAD.items() if m not in run.kit.MARKS}, 'basis': run.basis,
        'encoder': encoder, 'input': config['input'], 'dropout': config['training']['dropout'], 'files': files,
        'freeze_sha256': summary['freeze_sha256'], 'seed': summary['seed'], 'topup_used': False, 'code_sha256': own.code_hashes(),
    }
    manifest['bundle_sha256'] = mtm._sha256_obj(manifest)
    mtm._atomic_json(bundle / 'bundle_manifest.json', manifest)
    return {'ok': True, 'bundle_sha256': manifest['bundle_sha256'], 'files': files, 'heads_read': manifest['heads_read']}


class Bundle(NamedTuple):
    manifest: dict
    calibration: dict
    heads: dict  # head -> reading, shown, temperature, threshold (for the role its cutoff, None: always abstain)


def load_bundle(folder: Path) -> Bundle:
    """The bundle after MV-122's checks of hashes, files, schema and calibration. A caller gets with each head whether it may
    be shown; a manifest that does not say so for every head is refused."""
    said = mtm._load_json(Path(folder) / 'bundle_manifest.json', 'bundle_manifest.json')
    kit = _kit(said.get('marks') or ())
    manifest, calibration = kit.load_bundle(folder)
    read = manifest.get('heads_read')
    allowed = {h: ('kept',) if h in ('role', *mv135.KEPT) else ('usable', 'weak') for h in kit.HEADS}
    if not isinstance(read, dict) or set(read) != set(allowed) or any(
            x.get('reading') not in allowed[h] or x.get('shown') is not (x['reading'] != 'weak') for h, x in read.items()):
        raise _refuse('the manifest does not say rightly for every head whether it may be shown')
    threshold = {'role': calibration['role_accept_tau'], **calibration['mark_thresholds']}
    return Bundle(manifest, calibration, {h: {**read[h], 'temperature': calibration['temperatures'][h],
                                              'threshold': threshold[h]} for h in kit.HEADS})


def verdicts(metrics: dict, role_accept_tau, evaluate=mv122.evaluate_verdicts) -> dict:
    """MV-122's verdicts, and the role cutoff: null is an end of its own and never ready."""
    got = evaluate(metrics)
    cutoff = ('null' if role_accept_tau is None else
              'set' if mv122._num(role_accept_tau) and 0 < role_accept_tau <= 1 else 'invalid')
    if got['production_bundle_verdict'] == 'production_bundle_ready' and cutoff != 'set':
        got['production_bundle_verdict'] = ('production_bundle_without_role_cutoff' if cutoff == 'null'
                                            else 'production_bundle_not_ready')
    return {**got, 'role_cutoff_verdict': f'role_cutoff_{cutoff}'}


def verify_bundle(at: At = PRODUCTION, *, engine_factory=None, device=None) -> dict:
    """MV-122's check of the bundle against the trained model: parity, a second load, time, memory, verdicts."""
    run, out = _start(at), Path(at.out)
    if (out / 'results.json').exists():
        raise _refuse('results.json exists')
    tau, evaluate = load_bundle(out / 'bundle').calibration['role_accept_tau'], run.kit.evaluate_verdicts
    run.kit.evaluate_verdicts = lambda metrics: verdicts(metrics, tau, evaluate)
    return run.kit.verify_bundle(at.mv135.data.mv122(), out=out, record_path=at.record,
                                 engine_factory=engine_factory or run.kit.BundleEngine, device=device)


# --- part 1: the freeze ---------------------------------------------------------------------------------------------

DISCLAIMER = (
    'LLM-built and provisional (D-110, D-112, D-159): the training labels are two local language models that agree. No expert or '
    'operator judged a sentence, it is no gate pass, and it changes no flag, gate or default. The locked private test_half is '
    'not read; an evaluation on it is MV-123 and needs the operator.')
LIMITS = [
    'The calibration is carried over: it comes from fold models trained on about 80 % of the documents, and the served model is '
    'trained on all of them. Nothing in this run can test that.',
    'It is one seed. The kappas of MV-135 are those of means of three seeds (of 15 models on public text), so they overstate '
    'what this checkpoint can be expected to reach.',
    'No figure here estimates the quality on new text. Training agreement says that the fit converged.',
    'The role cutoff aims at 10 % error among accepted sentences; the nested figure may be above it, and no verdict tests it.',
    'The reference is two local readers agreeing. No person checked a label.',
]
NO_HEAD = {
    'epistemic_certainty': 'found by the fixed word list, not trained (D-152, D-161): certainty_hit in '
                           'experiments/d132_definition_round.py',
    'scope_or_limitation': 'stays out of the scheme (D-161)',
    mv135.LIMITS: 'dropped by MV-136 (D-162)',
}
RULES = {
    **mv122.VERDICT_RULES,
    'training_verdict': mv122.VERDICT_RULES['training_verdict'].replace('all 9 heads', 'every head'),
    'role_cutoff_verdict': 'role_cutoff_set iff role_accept_tau is a number above 0 and at most 1; role_cutoff_null iff it is null '
                           '(no cutoff keeps the error among accepted sentences at 10 %, so every role abstains); else '
                           'role_cutoff_invalid',
    'production_bundle_verdict': 'production_bundle_ready iff isolated, trained_ok, serve_ready, not calibration_invalid and '
                                 'role_cutoff_set; production_bundle_without_role_cutoff iff all but the last hold and the cutoff is '
                                 'null; else production_bundle_not_ready',
}
SPEC = {
    'may_run': {
        'record': f'docs/{RESULT_RECORD} on origin/main, one whole line for each file: <sha256><two spaces><name>',
        'files': list(RESULT_FILES),
        'same': 'the files are those of the digests; results.json and score.json name the same freeze, the same predictions and '
                'the labels that origin/main names now; the stored reading follows from the stored figures by the rules of MV-135',
        'refused': 'the role is worse or a kept mark is harmed: the planner decides, and MV-122\'s checkpoint stays',
        'does_not_stop_it': 'uncertain for the kept marks; a weak new head',
        'checked_in': ['train', 'calibrate', 'export-bundle', 'verify-bundle'],
        'order': 'both freezes, document ids against test_half and MV-33, the records, the labels, the result; then text',
        'between_the_steps': 'basis.json holds the labels and the result the first step used; a later step on others is refused',
    },
    'training': {
        'data': 'all 24 discovery documents, every fold; public rows never train; no top-up',
        'recipe': "MV-135's config from its own function; changed are the seeds and the number of replacements only",
        'heads': {end: list(h) for end, h in mv135.HEADS.items()},
        'loss_weights': {end: {'role': 1.0, 'each_mark': f'1/{len(h) - 1}'} for end, h in mv135.HEADS.items()},
        'plan': "checked by MV-135's check_plan: MV-84's text, units and folds, and exactly the targets of the label table",
        'replacement': "MV-122's rule: the next seed if the fit is not finite or any head is stalled at epoch 12 of 24 (at least "
                       '0.95 of the loss of a constant guess); after the third seed the run is refused',
    },
    'seed': SEEDS[0], 'replacement_seeds': list(SEEDS[1:]), 'no_head': NO_HEAD,
    'label_provenance': {
        'role': "MV-134's two readers in wording M", mv135.OWN: "MV-134's two readers",
        mv135.LIMITS: "MV-136's two readers, if the mark is added", 'seven_kept_marks': "MV-84's stored labels"},
    'calibration': {
        'predictions': "MV-135's private out-of-fold predictions: 15 models, 3 seeds pooled as single-model predictions; never "
                       "MV-84's",
        'labels': 'the new labels on which both readers agree',
        'method': 'MV-122\'s function: MV-89 scalar temperature and 10%-error triage cutoff; MV-79 kappa-maximizing mark thresholds',
        'reported': 'nested: every fold is scored with values fitted on the other four',
        'served': 'values refitted on all five folds of those predictions',
        'role_band': 'accept iff calibrated max_prob >= role_accept_tau, else abstain; null tau abstains always',
        'mark_rule': 'positive iff calibrated p_yes >= tau_m',
    },
    'bundle': {
        'schema': BUNDLE_SCHEMA, 'files': ['model.safetensors', 'calibration.json', 'bundle_manifest.json', *mv122.BUNDLE_MODEL_FILES],
        'weak_head': 'it is in the bundle with shown = false; load_bundle gives the flag with the head and refuses a manifest '
                     'without it',
        'parity_atol': mv122.PARITY_ATOL, 'latency_bar_ms': mv122.LATENCY_BAR_MS, 'latency_statistic': 'p95 per section',
        'latency_warmup_sections': mv122.LATENCY_WARMUP_SECTIONS, 'latency_excludes': 'tokenization and model load',
    },
}
BLIND = {'step2_run': False, 'labels_read': False, 'predictions_read': False, 'upstream_files_parsed_by_freeze': False,
         'model_weights_loaded': False, 'gpu_fits_run': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0}


def step2_commands() -> dict:
    """Every command of part 2 in its order."""
    def command(stage, threads, estimate, gpu=False):
        return (f'/work/gpuqueue/bin/gq run {"-c gpu.3090:1 " if gpu else ""}-c cpu:{threads} -e {estimate} '
                f'-n "embed-write MV-135 production {stage}" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS={threads} '
                f'OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} PYTHONDONTWRITEBYTECODE=1 '
                'LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
                f'{"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO " if gpu else ""}'
                f'{mv122.TRAIN_PYTHON if gpu else mv122.GATE_PYTHON} -m experiments.{GATE} {stage}')
    return {'ready': 'git fetch -q origin main && ' + command('ready', 1, '3m'),
            'verify_freeze': command('verify-freeze', 1, '3m'), 'train': command('train', 2, '35m', gpu=True),
            'calibrate': command('calibrate', 1, '5m'), 'export_bundle': command('export-bundle', 1, '5m'),
            'verify_bundle': command('verify-bundle', 2, '10m', gpu=True)}


def upstream(at: At) -> dict:
    """Every file that is not code: group -> name -> path."""
    return {**mv135.upstream(at.mv135), 'mv135': {'freeze.json': Path(at.mv135.out) / 'freeze.json',
                                                  'd159_mv135_retrain.json': Path(at.mv135.record)}}


def upstream_hashes(at: At) -> dict:
    """SHA-256 of raw bytes; nothing is parsed."""
    mine = {}
    for name, path in upstream(at)['mv135'].items():
        if not path.is_file():
            raise _refuse(f'mv135/{name} is missing')
        mine[name] = mtm._sha256_file(path)
        if at.mv135.data.expected_sha256 is not None and mine[name] != MV135_SHA256[name]:
            raise _refuse(f'mv135/{name} differs from its published sha256')
    return {**mv135.upstream_hashes(at.mv135), 'mv135': mine}


def _body(at: At) -> dict:
    return json.loads(json.dumps({
        'gate': GATE, 'row': ROW, 'decision': 'D-119, D-152, D-159, D-161, D-162', 'provisional': True, 'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER, **BLIND, **SPEC, 'verdict_rules': RULES, 'limits': LIMITS,
        'step2_precondition': 'An independent D-034 review of this freeze is passed and it is merged; MV-135\'s results are audited '
                              'and merged. ready checks all but the review and the audit.',
        'step2_commands': step2_commands(), 'code_sha256': own.code_hashes(), 'upstream_sha256': upstream_hashes(at)}))


# The freeze, its check and the check of the loaded modules are MV-135's, in a private copy with this row's names.
own = budget._private_module(mv135)
own.GATE, own._body = GATE, _body
own.STEP2_NAMES = {'freeze.json', 'basis.json', 'inputs', 'checkpoint', 'calibration.json', 'bundle', 'results.json'}


def freeze(at: At = PRODUCTION) -> dict:
    """Write one private file and the tracked record. A second freeze gives the same bytes."""
    return own.freeze(at)


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Compute everything again and refuse on any difference."""
    return own.verify_freeze(at, allow_step2=allow_step2)


# --- the commands -------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'ready', 'train', 'calibrate', 'export-bundle', 'verify-bundle'):
        p = sub.add_parser(name)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true', help='accept the files that part 2 writes')
    args = parser.parse_args(argv)
    own.check_modules()
    run = {'freeze': freeze, 'verify-freeze': lambda: verify_freeze(allow_step2=args.allow_step2), 'ready': ready, 'train': train,
           'calibrate': calibrate, 'export-bundle': export_bundle, 'verify-bundle': verify_bundle}[args.command]
    got = run()
    if 'attempts' in got:  # the losses of every epoch stay in train_summary.json
        got = {**got, 'attempts': [{k: v for k, v in a.items() if k != 'losses'} for a in got['attempts']]}
    print(json.dumps(got, indent=2, ensure_ascii=False, allow_nan=False))
    own.check_modules()
    return 0 if args.command != 'ready' or all(x is True for x in got.values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
