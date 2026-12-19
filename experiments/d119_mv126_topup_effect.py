"""MV-126: does OOD-05's public top-up set make the role model better? A paired comparison with MV-84.

MV-84's recipe, document folds and seeds are refitted with one change: OOD-05's role-labelled public sections join the
training part of every fold. MV-84's stored predictions are the baseline and are not refitted. Both are read on the
same sentences: private ones out of fold, and OOD-01's public ones in sections that hold no top-up row.

How the rows join without a changed trainer: ``move_tagger_multi`` gives every row one fold and trains fold N on the
other folds. A single plan would hold the top-up rows out once, so each fold gets a plan of its own, in which the
top-up rows carry the number of the next fold. They are then always in the training part of the one fold that is fitted.

Strictly LLM-built/provisional (D-110, D-112, D-115): no expert judgment, not a gate pass, decides nothing for MV-33,
MV-43, MV-44 or MV-46. The locked private ``test_half`` is not read; ``fit``, ``score`` and ``evaluate`` compare
document ids with it before any sentence text is opened.

Step 1 (D-034): ``freeze`` and ``verify-freeze`` hash the pinned files as raw bytes only and write one private file.

Caller: its own command line, unwired by design; MV-126 Step 2 is the only user::

    python -m experiments.d119_mv126_topup_effect COMMAND

with COMMAND one of ``freeze``, ``verify-freeze``, ``fit --fold N``, ``score``, ``evaluate``. ``fit`` and ``score`` need
the training environment and a ``gq`` GPU lease; the rest run in ``.venv``.

Memory: one model at a time and one section (at most 2,048 tokens) at a time, as in MV-84; the text of 24 private and
40 public documents and the class probabilities of about 10,600 sentences are held in memory.
"""
from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import dataclass
import functools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-126'
GATE = 'd119_mv126_topup_effect'
REPO = mtm.REPO
MOVES = mv122.MOVES
OUT = MOVES / 'mv126-r313'
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

ROLES, ROLE_CLASSES, PASSING_MARKS = mv122.ROLES, mv122.ROLE_CLASSES, d116.PASSING_MARKS
READ_HEADS = ('role', *PASSING_MARKS)
FOLDS = (0, 1, 2, 3, 4)
SEEDS, REPLACEMENT_SEEDS = (84001, 84002, 84003), (84004, 84005, 84006)
PROBE_MODEL = 'fold-0/shared-s84001.safetensors'

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 126100
MARGIN = 0.02
MIN_PUBLIC_AGREED = 500
MIN_TRAIN_FLOOR = 0.60
BASELINE_ATOL = 1e-9
MAX_PROBE_LABEL_DIFFERENCE = 0.005
ROLE_VERDICTS = ('underpowered', 'topup_helps_public_without_private_harm', 'topup_harms', 'no_clear_difference')
MARK_VERDICTS = ('marks_harmed', 'marks_safe', 'marks_uncertain')

# Digests published by the rows that made the files; the source records are named in the runbook.
EXPECTED_SHA256 = {
    'mv84': {
        **{name: mv122.EXPECTED_SHA256['mv84'][name] for name in (
            'plan.json', 'config.json', 'report_compat.json', 'sections_compat.jsonl', 'table_compat.jsonl',
            'predictions.json', 'predictions.npz', 'results.json')},
        PROBE_MODEL: '3d8cd63a4bc0d6dafb48115538110ae53fe4ed2fb3210a4d02db6fbe87c0e0b1',
    },
    'ood05': {
        'results.json': 'df54c69eb939140a176a4de923fbf1fb50a4eaca2ad0c50bb3f1768447305108',
        'topup_dataset.jsonl': 'eb3e5ee461fb80023de7ca693298d39d427f4a6baba34477224e76a413e9ac2c',
    },
    'ood01': {
        'sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
        'eval_plan.json': 'b409b3f51668bda6ec4c87b78c2e7340b0552ac69f665ad11dd993ccb42b494d',
        'table_compat.jsonl': '8b317300a988faae3ff899abfc65a5682c52afbc800bedbd636728339b40a0f9',
        'mv84_predictions.npz': 'f45b51d4e080273565a622da879e2a3749e47047bb699dc964001804c0257927',
        'results.json': '6211f5785c8ed02ef97be050d1bdd73a3eb81d508cdf9dd7fa4bac90f8c39927',
    },
    'mv40': dict(mv122.EXPECTED_SHA256['mv40']),
    'mv33': {'freeze.json': mv122.MV33_FREEZE_SHA256},
    'modernbert_large': dict(mv122.EXPECTED_SHA256['modernbert_large']),
}

DISCLAIMER = (
    'Strictly LLM-built/provisional paired comparison (D-110, D-112, D-115, D-119). Carries zero expert/operator '
    'judgment, is not a gate pass, and decides nothing for MV-33, MV-43, MV-44 or MV-46. It changes neither the MV-122 '
    'bundle nor the MV-123 freeze. The locked private test_half is not read.'
)
# Published paired role comparisons (d112-pooled-5x-large-rehearsal-results-r313.md) and OOD-01/OOD-05 counts.
TRACKED = {
    'public_sentences_outside_topup_sections': 3360 - 1988, 'ood01_sentences': 3360, 'ood01_agreed_role_sentences': 2171,
    'paired_role_comparisons': [
        {'name': 'MV-84 minus MV-76, 24 documents', 'interval': [0.0068, 0.0372], 'agreed_sentences': 2408},
        {'name': 'MV-84 minus MV-76 zero-shot, 9 documents', 'interval': [-0.0108, 0.0421], 'agreed_sentences': 1694},
    ],
}
VERDICT_RULES = {
    'topup_effect_verdict': [
        f'underpowered iff fewer than {MIN_PUBLIC_AGREED} agreed sentences remain in (b); it is read first',
        'topup_harms iff the upper bound of the 95% interval of the paired role difference is below 0 on (b), or below '
        f'-{MARGIN} on (a)',
        'topup_helps_public_without_private_harm iff the lower bound is above 0 on (b) and above '
        f'-{MARGIN} on (a)',
        'no_clear_difference otherwise',
    ],
    'topup_marks_verdict': [
        f'marks_harmed iff the upper bound of any of the 14 differences (7 marks on (a) and on (b)) is below -{MARGIN}',
        f'marks_safe iff the lower bound of all 14 is above -{MARGIN}',
        'marks_uncertain otherwise',
    ],
    'fail_closed': 'None, NaN, inf, bool, text, a missing figure or an interval with its ends reversed stops evaluate: '
                   'no verdict and no results.json is written. A bad figure is never read as no_clear_difference, '
                   'which would record a broken run as a finding',
    'valid_run_first': [
        f'every selected model reaches training agreement {MIN_TRAIN_FLOOR} on all 10 heads (MV-84 rule), else fit refuses',
        'the stored MV-84 checkpoint scored again by this scorer gives another role label than OOD-01 stored on at most '
        f'{MAX_PROBE_LABEL_DIFFERENCE:.1%} of the public evaluation sentences, else score refuses',
        f'the baseline kappas reproduce the stored MV-84 and OOD-01 results within {BASELINE_ATOL}, else evaluate refuses',
        'every bootstrap draw gives a finite difference, else evaluate refuses',
    ],
}
SPEC = {
    'training': {
        'recipe': "MV-84's pinned config.json; the only changed field is top_up_in_train = true",
        'seeds': list(SEEDS), 'replacement_seeds': list(REPLACEMENT_SEEDS), 'folds': list(FOLDS),
        'base_fits': 15, 'most_fits_with_replacements': 30,
        'topup_rows': 'in the training part of every fold; never in a held-out part, a calibration or a threshold',
        'topup_fold_number': '(N + 1) mod 5 in the plan of fold N, because the trainer needs a fold for each row',
        'topup_labels': 'role only; a mark label, a null role or the class other is refused',
        'topup_mark_targets': 'empty, so the mark losses of a top-up section are exactly 0; fit checks this on the plan '
                              "and on the trainer's own loss function before the first fit",
        'schema': "MV-84's 9 role classes and 9 marks. load_topup returns MV-122's 8 mark columns, all empty; the adapter "
                  'refuses any mark answer and writes 9 empty cells under the MV-84 names',
        'batch_bounds': {'sections_per_update': 1, 'max_tokens_per_unit': 2048, 'models_in_memory': 1},
    },
    'baseline': "MV-84's stored predictions, paired by sentence, not refitted",
    'not_controlled': [
        'more sections mean more updates for the same 24 epochs',
        'the top-up labels come from another reader (one cloud model agreeing with itself)',
        'the role loss is a mean over the labelled sentences of a section, so one top-up label weighs more than one '
        'private label',
        'the public evaluation documents are shared with the top-up set, also in (b)',
        'mark heads get no loss from a top-up section, but the shared encoder and the optimizer state move',
        'the intervals cover which documents were drawn, not which seeds were trained',
    ],
    'readings': {
        'a_private': 'out of fold, 3-seed mean; role kappa on the agreed roles of the 6,037 sentences, each of the 8 '
                     'roles against the rest, and the 7 passing marks',
        'b_public_clean': 'primary; 15-model mean; OOD-01 evaluation sentences with an agreed role in sections without a '
                          'top-up row; overall, by STEM and prose, each role against the rest, and the 7 passing marks',
        'c_public_all': 'all OOD-01 evaluation sentences with an agreed role; context-exposed; read by no verdict',
        'reference': "each side's own agreement rule, unchanged: two local models agree; an agreed other counts as a class",
        'mark_rule': 'the larger class on (a), p_yes >= 0.50 on (b), as MV-84 and OOD-01 read them',
    },
    'exclusion_rule_b': 'drop every evaluation sentence whose (document, section) is a row of topup_dataset.jsonl; refuse '
                        "if none is dropped, or if a top-up section is missing from OOD-01's pool or differs in text",
    'bootstrap': {'unit': 'whole document', 'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED, 'interval': [0.025, 0.975],
                  'pairing': 'both models are read on the same draw'},
    'margin': MARGIN, 'min_public_agreed': MIN_PUBLIC_AGREED,
}
STEP1_COUNTERS = {
    'step2_run': False, 'upstream_files_parsed': False, 'np_load_called': False, 'model_weights_loaded': False,
    'gpu_fits_run': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0,
}
STEP2_NAMES = {'freeze.json', 'score', 'results.json', *(f'fold-{k}' for k in FOLDS)}


@dataclass(frozen=True)
class Inputs:
    mv84_dir: Path = MOVES / 'mv84-r313'
    topup_dir: Path = Path('/work/embed-write/output/public-ood-topup')
    ood_dir: Path = d116.DEFAULT_OUT
    mv40_dir: Path = MOVES / 'mv40-r313'
    mv33_dir: Path = MOVES / 'mv33-r313'
    model_dir: Path = mv122.MODEL_DIR
    expected_sha256: dict | None = None
    mv33_freeze_sha256: str = mv122.MV33_FREEZE_SHA256
    expected_docs: int = mv122.EXPECTED_DISCOVERY_DOCS

    def mv122(self) -> mv122.Inputs:
        return mv122.Inputs(mv84_dir=self.mv84_dir, mv40_dir=self.mv40_dir, mv33_dir=self.mv33_dir,
                            model_dir=self.model_dir, mv33_freeze_sha256=self.mv33_freeze_sha256,
                            expected_docs=self.expected_docs)


PRODUCTION = Inputs(expected_sha256=EXPECTED_SHA256)


# --- pins ---------------------------------------------------------------------------------------------------------

@functools.cache
def code_files(repo: Path = REPO, start: str = f'experiments/{GATE}.py') -> tuple:
    """Repository files that importing ``start`` loads: its module-level imports, followed to the end.

    Only the list is cached for the process; ``code_hashes`` reads every file each time."""
    repo = Path(repo).resolve()

    def files_of(dotted):
        parts = [p for p in dotted.split('.') if p]
        for i in range(1, len(parts) + 1):
            base = repo.joinpath(*parts[:i])
            for path in (base / '__init__.py', base.with_suffix('.py')):
                if path.is_file():
                    yield path
                    break

    def outside_functions(node):
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                yield child
                yield from outside_functions(child)

    seen, todo = set(), [*files_of(start.removesuffix('.py').replace('/', '.'))]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        package = path.relative_to(repo).parent.parts
        for node in outside_functions(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                above = package[:len(package) - node.level + 1] if node.level else ()
                base = '.'.join([*above, *([node.module] if node.module else [])])
                names = [base, *(f'{base}.{a.name}' for a in node.names)]
            else:
                continue
            todo += [p for name in names for p in files_of(name)]
    return tuple(sorted(p.relative_to(repo).as_posix() for p in seen))


def code_hashes() -> dict:
    return {name: mtm._sha256_file(REPO / name) for name in code_files()}


def upstream_groups(inputs: Inputs) -> tuple:
    folders = {'mv84': inputs.mv84_dir, 'ood05': inputs.topup_dir, 'ood01': inputs.ood_dir, 'mv40': inputs.mv40_dir,
               'mv33': inputs.mv33_dir, 'modernbert_large': inputs.model_dir}
    return tuple((label, Path(folders[label]), tuple(names)) for label, names in EXPECTED_SHA256.items())


def upstream_hashes(inputs: Inputs) -> dict:
    """SHA-256 of raw bytes through realpath; nothing is parsed."""
    out = {}
    for label, folder, names in upstream_groups(inputs):
        out[label] = {}
        for name in names:
            path = Path(os.path.realpath(folder / name))
            if not path.is_file():
                raise SystemExit(f'refused: {label}/{name} is missing')
            digest = mtm._sha256_file(path)
            if inputs.expected_sha256 is not None and inputs.expected_sha256[label][name] != digest:
                raise SystemExit(f'refused: {label}/{name} differs from its published sha256')
            out[label][name] = digest
    return out


def detectable_difference() -> dict:
    """Smallest difference on (b) the design can be expected to detect, from tracked figures only."""
    t = TRACKED
    n = t['public_sentences_outside_topup_sections'] * t['ood01_agreed_role_sentences'] / t['ood01_sentences']
    refs = []
    for ref in t['paired_role_comparisons']:
        lo, hi = ref['interval']
        se = (hi - lo) / (2 * 1.96) * math.sqrt(ref['agreed_sentences'] / n)
        refs.append({**ref, 'expected_se': round(se, 4), 'smallest_observed_difference_that_helps': round(1.96 * se, 4),
                     'detectable_at_80_percent_power': round((1.96 + 0.8416) * se, 4)})
    return {'expected_agreed_public_sentences': round(n), 'references': refs,
            'method': 'SE from the width of a published paired interval, scaled by the square root of the sentence counts; '
                      'the agreed share is taken as that of all OOD-01 sentences',
            'limits': 'the references are private documents and 3-seed means; (b) is public, has up to 40 documents and a '
                      '15-model mean, and documents, not sentences, are the unit'}


# --- Step 1 -------------------------------------------------------------------------------------------------------

def step2_commands(out: Path, record_path: Path | None) -> dict:
    tail = f' --out {out}'
    if record_path is not None:
        path = Path(record_path).resolve()
        tail += f' --record {path.relative_to(REPO) if path.is_relative_to(REPO) else path}'

    def command(stage, note, threads, estimate, gpu=False):
        python = mv122.TRAIN_PYTHON if gpu else mv122.GATE_PYTHON
        return (f'/work/gpuqueue/bin/gq run {"-c gpu.3090:1 " if gpu else ""}-c cpu:{threads} -e {estimate} '
                f'-n "embed-write MV-126 Step 2 {note}" -- env PYTHONPATH=. OPENBLAS_NUM_THREADS={threads} '
                f'OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} PYTHONDONTWRITEBYTECODE=1 '
                f'{"HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO " if gpu else ""}'
                f'{python} -m experiments.{GATE} {stage}{tail}')
    return {
        'verify_freeze': command('verify-freeze', 'verify-freeze', 2, '3m'),
        **{f'fit_fold_{k}': command(f'fit --fold {k}', f'fit fold {k}', 4, '160m', gpu=True) for k in FOLDS},
        'score': command('score', 'score', 4, '20m', gpu=True),
        'evaluate': command('evaluate', 'evaluate', 4, '15m'),
    }


def _freeze_body(inputs: Inputs, out: Path, record_path: Path | None) -> dict:
    return {
        'gate': GATE, 'row': ROW, 'decision': 'D-119, D-123 item 4, D-125 item 5', 'provisional': True,
        'not_a_gate_pass': True, 'disclaimer': DISCLAIMER, **STEP1_COUNTERS, **copy.deepcopy(SPEC),
        'verdict_rules': VERDICT_RULES, 'detectable_difference': detectable_difference(),
        'step2_precondition': 'Step 1 passes independent D-034 review and merges to main',
        'step2_commands': step2_commands(out, record_path), 'code_sha256': code_hashes(),
        'upstream_sha256': upstream_hashes(inputs),
    }


def freeze(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD) -> dict:
    out = mts._check_private_out(out)
    if out.exists() and {p.name for p in out.iterdir()} - {'freeze.json'}:
        raise SystemExit('refused: the output folder already holds files other than freeze.json')
    body = _freeze_body(inputs, out, record_path)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(out / 'freeze.json', body)
    digest = mtm._sha256_file(out / 'freeze.json')
    if record_path is not None:
        mtm._atomic_json(Path(record_path), {'status': 'frozen', 'freeze_sha256': digest, **body})
    return {'ok': True, 'freeze_sha256': digest, 'files': sorted(p.name for p in out.iterdir())}


def verify_freeze(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD,
                  allow_step2: bool = False) -> dict:
    out = Path(out)
    held = mtm._load_json(out / 'freeze.json', 'freeze.json')
    for key, want in STEP1_COUNTERS.items():
        got = held.get(key)
        if type(got) is not type(want) or got != want:  # False == 0 == 0.0 in Python, so the type counts too
            raise SystemExit(f'refused: freeze.json must record {key} = {want!r} as {type(want).__name__}')
    present = sorted(p.name for p in out.iterdir())
    if not allow_step2 and present != ['freeze.json']:
        raise SystemExit(f'refused: the Step 1 folder must hold strictly freeze.json, found {present}')
    if set(present) - STEP2_NAMES:
        raise SystemExit(f'refused: unexpected files in the output folder: {sorted(set(present) - STEP2_NAMES)}')
    now = json.loads(json.dumps(_freeze_body(inputs, out, record_path)))
    for group in ('code_sha256', 'upstream_sha256'):
        changed = _changed(held.get(group), now[group])
        if changed:
            raise SystemExit(f'refused: changed since freeze.json ({group}): {changed}')
    changed = _changed(held, now)
    if changed:
        raise SystemExit(f'refused: {changed} differ from freeze.json')
    digest = mtm._sha256_file(out / 'freeze.json')
    record_sha = None
    if record_path is not None:
        record = mtm._load_json(Path(record_path), 'preregistration record')
        if mv122._canonical(record) != mv122._canonical({'status': 'frozen', 'freeze_sha256': digest, **held}):
            raise SystemExit('refused: the preregistration record does not match freeze.json')
        record_sha = mtm._sha256_file(record_path)
    return {'ok': True, **STEP1_COUNTERS, 'files': present, 'freeze_sha256': digest, 'record_sha256': record_sha,
            'code_files': len(now['code_sha256']), 'upstream_files': sum(map(len, now['upstream_sha256'].values()))}


def _changed(held, now) -> list:
    """Names whose values differ, one level down where both sides are tables."""
    held = held if isinstance(held, dict) else {}
    out = []
    for key in sorted({*held, *now}):
        a, b = held.get(key), now.get(key)
        if key in held and key in now and mv122._canonical(a) == mv122._canonical(b):
            continue
        nested = isinstance(a, dict) and isinstance(b, dict)
        out += [f'{key}/{k}' for k in _changed(a, b)] if nested else [key]
    return out


# --- the top-up rows ----------------------------------------------------------------------------------------------

def _start_step2(inputs: Inputs, out: Path, record_path: Path | None) -> dict:
    """Verify the freeze, then compare document ids with test_half and MV-33 before any text is opened."""
    verify_freeze(inputs, out=out, record_path=record_path, allow_step2=True)
    return mv122.load_isolation(inputs.mv122())


def topup_rows(inputs: Inputs, blocked: set, marks: list, fold: int) -> dict:
    """OOD-05's rows through MV-122's reader, with MV-84's mark columns and the fold number they train under."""
    got = mv122.load_topup(inputs.topup_dir, blocked)
    table = []
    for row in got['table']:
        if any(v is not None for cell in row['marks'].values() for v in cell.values()):
            raise SystemExit('refused: a top-up row carries a mark label; this comparison adds role labels only')
        if row['top_up'] != ['role'] or row['role']['A'] not in ROLES:
            raise SystemExit('refused: a top-up row carries no label of the 8 roles')
        table.append({**row, 'fold': fold, 'marks': {m: {'A': None, 'B': None, 'soft': None} for m in marks}})
    return {**got, 'table': table}


def check_public_overlap(inputs: Inputs, topup: dict) -> set:
    """The sections that hold a top-up row, after checking that both rows name the same sections of the same text."""
    def frames(sec):
        return [p['frame'] for p in sec['paragraphs']]
    pool = {(s['doc'], s['section']): frames(s)
            for s in d116._read_jsonl(Path(inputs.ood_dir) / 'sections.jsonl', 'sections.jsonl')}
    for sec in topup['sections']:
        if pool.get((sec['doc'], sec['section'])) != frames(sec):
            raise SystemExit("refused: a top-up section is missing from OOD-01's pool or differs in text")
    stretches = mtm._load_json(Path(inputs.ood_dir) / 'eval_plan.json', 'eval_plan.json')['stretches']
    evaluated = {(s['doc'], s['section'], i) for s in stretches for i in range(s['start'], s['end'])}
    if evaluated & {(r['doc'], r['section'], r['sentence']) for r in topup['table']}:
        raise SystemExit('refused: a top-up label stands on an OOD-01 evaluation sentence')
    return {(s['doc'], s['section']) for s in topup['sections']}


def clean_mask(rows: list, topup_sections: set) -> np.ndarray:
    """(b)'s rule: keep the evaluation sentences whose section holds no top-up row."""
    keep = np.array([(r['doc'], r['section']) not in topup_sections for r in rows], dtype=bool)
    if keep.all():
        raise SystemExit('refused: no evaluation sentence stands in a top-up section, so the section names do not meet')
    return keep


# --- training -----------------------------------------------------------------------------------------------------

def baseline_plan(inputs: Inputs) -> mtm.Plan:
    """MV-84's plan, rebuilt and refused unless its tokens and targets are the ones MV-84 recorded."""
    mv84 = Path(inputs.mv84_dir)
    held = mtm._load_json(mv84 / 'plan.json', 'mv84/plan.json')
    plan = mtm.build_plan({'table': mv84 / 'table_compat.jsonl', 'sections': mv84 / 'sections_compat.jsonl',
                           'report': mv84 / 'report_compat.json', 'config': mv84 / 'config.json'})
    for key in ('token_ids_sha256', 'targets_sha256'):
        if plan.snapshot[key] != held[key]:
            raise SystemExit(f'refused: the rebuilt MV-84 plan differs in {key}')
    training = plan.config['training']
    if (tuple(plan.roles) != ROLE_CLASSES or set(plan.marks) != set(d116.D112_V3_MARKS) or plan.arms != ['shared']
            or plan.folds != len(FOLDS) or tuple(training['seeds']) != SEEDS
            or tuple(training['replacement_seeds']) != REPLACEMENT_SEEDS):
        raise SystemExit('refused: MV-84 roles, marks, arm, folds or seeds are not the ones this comparison was frozen on')
    return plan


def _write_fold_inputs(inputs: Inputs, folder: Path, topup: dict) -> dict:
    """MV-84's table and sections, byte for byte, followed by the top-up rows."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    mv84, files = Path(inputs.mv84_dir), {}
    for key, source, rows in (('table', 'table_compat.jsonl', topup['table']),
                              ('sections', 'sections_compat.jsonl', topup['sections'])):
        files[key] = folder / f'{key}.jsonl'
        held = (mv84 / source).read_text(encoding='utf-8')
        with files[key].open('w', encoding='utf-8') as fh:
            fh.write(held if held.endswith('\n') else held + '\n')
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    files['report'], files['config'] = folder / 'report.json', folder / 'config.json'
    mtm._atomic_json(files['report'], mtm._load_json(mv84 / 'report_compat.json', 'mv84/report_compat.json'))
    mtm._atomic_json(files['config'], {**mtm._load_json(mv84 / 'config.json', 'mv84/config.json'),
                                       'top_up_in_train': True})
    return files


def check_plan(plan: mtm.Plan, base: mtm.Plan, fold: int, n_labels: int) -> None:
    """Refuse unless the plan is MV-84's plus role-only units that are trained on in this fold and held out in none."""
    def same(a, b):
        return (all(a[k] == b[k] for k in ('doc', 'fold', 'ids', 'marks', 'span'))
                and all(np.array_equal(a['targets']['shared'][h], b['targets']['shared'][h]) for h in base.active_heads))
    n_units, n_sents = len(base.units), len(base.doc_of_sent)
    extra = plan.units[n_units:]
    if {**plan.config, 'top_up_in_train': False} != {**base.config, 'top_up_in_train': False} \
            or plan.config['top_up_in_train'] is not True:
        raise SystemExit('refused: the training config differs from MV-84 in more than top_up_in_train')
    if len(plan.units) < n_units or not all(same(a, b) for a, b in zip(plan.units, base.units)):
        raise SystemExit('refused: the private units differ from MV-84')
    if not extra or {u['doc'] for u in extra} & set(base.fold_of_doc) or any(u['fold'] == fold for u in extra):
        raise SystemExit('refused: a top-up unit is missing, private or in the held-out part')
    if plan.eval_mask[:n_sents] != base.eval_mask or any(plan.eval_mask[n_sents:]):
        raise SystemExit('refused: the evaluated sentences differ from MV-84')
    labels = {h: sum(int((u['targets']['shared'][h].sum(axis=1) > 0).sum()) for u in extra) for h in plan.active_heads}
    if labels.pop('role') != n_labels or any(labels.values()):
        raise SystemExit('refused: the top-up units must carry every role label and no mark target')


def mark_loss_probe() -> dict:
    """The trainer's own loss on a section without mark labels: exactly zero, and no gradient."""
    import torch
    worst = {'loss': 0.0, 'gradient': 0.0}
    for pos_weight in (None, 10.0):
        logits = torch.linspace(-3.0, 3.0, 12).reshape(6, 2).requires_grad_()
        loss = mtm.TorchEngine._loss_of(logits, torch.zeros(6, 2), pos_weight=pos_weight)
        loss.backward()
        worst = {'loss': max(worst['loss'], abs(float(loss.detach()))),
                 'gradient': max(worst['gradient'], float(logits.grad.abs().max()))}
    if worst != {'loss': 0.0, 'gradient': 0.0}:
        raise SystemExit(f'refused: a section without mark labels still gives a mark loss: {worst}')
    return worst


def _selected(plan: mtm.Plan, folder: Path, digest: str, fold: int) -> tuple:
    """MV-84's replacement rule: for each head, its first three finite and not stalled seeds."""
    metas, per_head = mtm._resolve_arm_fold(plan, folder, digest, fold, 'shared', engine=None, verify_weights=True)
    kept = {h: [r for r in recs if mtm._is_usable(r)][:len(SEEDS)] for h, recs in per_head.items()}
    short = sorted(h for h, recs in kept.items() if len(recs) < len(SEEDS))
    if short:
        raise SystemExit(f'refused: fold {fold} has fewer than 3 finite, non-stalled seeds for {short}')
    low = [(h, r['seed']) for h, recs in kept.items() for r in recs
           if not mv122._num(r['agreement']) or r['agreement'] < MIN_TRAIN_FLOOR]
    if low:
        raise SystemExit(f'refused: training agreement below the floor {MIN_TRAIN_FLOOR} in fold {fold}: {low}')
    return metas, kept


def fit(fold: int, inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD,
        engine_factory=mtm.TorchEngine, loss_probe=mark_loss_probe, device=None) -> dict:
    """Train one fold into its own folder. A finished fold is refused; a crashed one goes on after its last seed."""
    if not mv122._int(fold) or fold not in FOLDS:
        raise SystemExit(f'refused: fold must be one of {list(FOLDS)}')
    out = Path(out)
    folder = out / f'fold-{fold}'
    if (folder / 'fold_summary.json').exists():
        raise SystemExit(f'refused: fold {fold} is finished')
    isolation = _start_step2(inputs, out, record_path)
    base = baseline_plan(inputs)
    topup = topup_rows(inputs, isolation['blocked'], base.marks, (fold + 1) % len(FOLDS))
    check_public_overlap(inputs, topup)
    files = _write_fold_inputs(inputs, folder / 'inputs', topup)  # the same bytes on a second run, or _planned refuses
    if not (folder / 'plan.json').exists():
        mtm.plan(files, folder)
    plan, digest = mtm._planned(folder)
    check_plan(plan, base, fold, len(topup['table']))
    probe = loss_probe()
    began = time.time()
    mtm.fit(folder, folds=[fold], engine=engine_factory(plan, device=device))
    metas, kept = _selected(plan, folder, digest, fold)
    epochs = plan.config['training']['epochs']
    private_units = sum(u['fold'] != fold for u in base.units)
    summary = {
        'row': ROW, 'fold': fold, 'freeze_sha256': mtm._sha256_file(out / 'freeze.json'), 'plan_sha256': digest,
        'isolation': isolation['counts'], 'mark_loss_probe': probe,
        'topup_documents': topup['documents'], 'topup_sections': len(topup['sections']),
        'topup_role_labels': len(topup['table']), 'topup_units': len(plan.units) - len(base.units),
        'private_training_units': private_units,
        'updates_per_fit': metas[0]['updates'], 'mv84_updates_per_fit': private_units * epochs,
        'seeds_trained': [m['seed'] for m in metas],
        'selected_seeds': {h: [r['seed'] for r in recs] for h, recs in kept.items()},
        'models': [{k: m[k] for k in ('seed', 'finite', 'updates', 'agreement', 'peak_vram_mb', 'precision', 'card',
                                      'lease', 'seconds', 'weights_sha256')} for m in metas],
        'seconds': round(time.time() - began, 1), 'cloud_spend_usd': 0.0,
    }
    mtm._atomic_json(folder / 'fold_summary.json', summary)
    return summary


# --- scoring ------------------------------------------------------------------------------------------------------

def public_units(ood_dir: Path, config: dict, tokenizer) -> tuple:
    """OOD-01's evaluation sentences as its ``score`` reads them: whole sections, then the planned sentences."""
    stretches = mtm._load_json(Path(ood_dir) / 'eval_plan.json', 'eval_plan.json')['stretches']
    needed = {(s['doc'], s['section']) for s in stretches}
    units, starts, total = [], {}, 0
    for sec in d116._read_jsonl(Path(ood_dir) / 'sections.jsonl', 'sections.jsonl'):
        if (sec['doc'], sec['section']) not in needed:
            continue
        starts[(sec['doc'], sec['section'])] = total
        total += sum(len(p['frame']) for p in sec['paragraphs'])
        units += [{'ids': u['ids'], 'marks': u['marks']}
                  for u in mtm.tokenize_section(sec, config['encoder'], config['input'], tokenizer)]
    if sum(len(u['marks']) for u in units) != total:
        raise SystemExit('refused: the public units do not line up with their sentences')
    keys = [(s['doc'], s['section'], i) for s in stretches for i in range(s['start'], s['end'])]
    return units, np.array([starts[(d, s)] + i for d, s, i in keys], dtype=np.int64), keys


def _tokenizer(config: dict):
    if config['encoder']['kind'] != 'hf':
        return None
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(Path(config['encoder']['model_dir']) / 'tokenizer.json'))


def _parity(inputs: Inputs, engine, units: list, index: np.ndarray) -> dict:
    """One stored MV-84 checkpoint through this scorer, against what OOD-01 stored for it."""
    probs = engine.probabilities(engine.load(Path(inputs.mv84_dir) / PROBE_MODEL), units)
    worst, differ = 0.0, None
    with np.load(Path(inputs.ood_dir) / 'mv84_predictions.npz', allow_pickle=False) as held:
        for h in READ_HEADS:
            stored, mine = held[f'shared__{h}'][0, 0], np.concatenate(probs[h])[index]
            if stored.shape != mine.shape:
                raise SystemExit(f'refused: OOD-01 predictions for {h} do not line up with its planned sentences')
            worst = max(worst, float(np.abs(stored - mine).max()))
            if h == 'role':
                differ = int((stored.argmax(1) != mine.argmax(1)).sum())
    if not math.isfinite(worst) or differ > MAX_PROBE_LABEL_DIFFERENCE * len(index):
        raise SystemExit(f'refused: not like with like: {differ} of {len(index)} role labels of a stored MV-84 model '
                         f'differ from OOD-01 (largest probability difference {worst})')
    return {'model': PROBE_MODEL, 'sentences': len(index), 'role_label_differences': differ,
            'max_abs_probability_difference': worst}


def score(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD,
          engine_factory=mtm.TorchEngine, device=None) -> dict:
    """Held-out private and public predictions of the new models, one model in memory at a time."""
    out = Path(out)
    folder = out / 'score'
    if (folder / 'score.json').exists():
        raise SystemExit('refused: score/score.json exists')
    for k in FOLDS:
        if not (out / f'fold-{k}' / 'fold_summary.json').is_file():
            raise SystemExit(f'refused: fold-{k} is not finished')
    _start_step2(inputs, out, record_path)
    base = baseline_plan(inputs)
    units, index, keys = public_units(inputs.ood_dir, base.config, _tokenizer(base.config))
    began = time.time()
    engine = engine_factory(base, device=device)
    parity = _parity(inputs, engine, units, index)
    mtm._release_memory(engine)

    k_seeds, n_private = len(SEEDS), len(base.doc_of_sent)
    arrays = {}
    for h in base.active_heads:
        c = len(base.head_classes[h])
        arrays[f'private__{h}'] = np.full((k_seeds, n_private, c), np.nan)
        arrays[f'public__{h}'] = np.full((len(FOLDS), k_seeds, len(index), c), np.nan)
    used = {}
    for k in FOLDS:
        fold_dir = out / f'fold-{k}'
        plan, digest = mtm._planned(fold_dir)
        if digest != mtm._load_json(fold_dir / 'fold_summary.json', 'fold_summary.json')['plan_sha256']:
            raise SystemExit(f'refused: fold-{k} was summarised under another plan')
        _, kept = _selected(plan, fold_dir, digest, k)
        held_out = [u for u in base.units if u['fold'] == k]
        for stem in sorted({r['stem'] for recs in kept.values() for r in recs}):
            net = engine.load(fold_dir / f'fold-{k}' / f'{stem}.safetensors')
            private, public = engine.probabilities(net, held_out), engine.probabilities(net, units)
            for h, recs in kept.items():
                for place, rec in enumerate(recs):
                    if rec['stem'] == stem:
                        for u, p in zip(held_out, private[h], strict=True):
                            arrays[f'private__{h}'][place, slice(*u['span'])] = p
                        arrays[f'public__{h}'][k, place] = np.concatenate(public[h])[index]
                        used[f'fold-{k}/{stem}'] = rec['weights_sha256']
            del net
            mtm._release_memory(engine)
    bad = sorted(name for name, a in arrays.items() if not np.isfinite(a).all())
    if bad:
        raise SystemExit(f'refused: missing or non-finite predictions for {bad}')
    folder.mkdir(mode=0o700, exist_ok=True)
    part = folder / 'predictions.part.npz'
    np.savez_compressed(part, **arrays)
    os.replace(part, folder / 'predictions.npz')
    meta = {
        'row': ROW, 'freeze_sha256': mtm._sha256_file(out / 'freeze.json'), 'parity': parity, 'models': len(used),
        'weights_sha256': used, 'private_sentences': n_private, 'public_sentences': len(index),
        'public_keys_sha256': mtm._sha256_obj([list(k) for k in keys]),
        'predictions_sha256': mtm._sha256_file(folder / 'predictions.npz'), 'precision': engine.precision,
        'card': engine.card, 'lease': mts._gq_lease(), 'seconds': round(time.time() - began, 1), 'cloud_spend_usd': 0.0,
    }
    mtm._atomic_json(folder / 'score.json', meta)
    return meta


# --- evaluation ---------------------------------------------------------------------------------------------------

def paired_reading(docs: list, truth: np.ndarray, base: np.ndarray, new: np.ndarray, classes: int) -> dict:
    """Kappa of both models and of their difference on the same sentences and the same document draws."""
    def kappa(pred):
        return lambda i: d116._cohen_kappa(truth[i], pred[i], classes)

    def interval(metric):
        ci = d116._cluster_bootstrap_ci(docs, metric, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
        if ci['n_valid_draws'] != BOOTSTRAP_DRAWS:
            raise SystemExit(f'refused: only {ci["n_valid_draws"]} of {BOOTSTRAP_DRAWS} bootstrap draws are finite')
        return [ci['lo'], ci['hi']]
    everything = np.arange(len(truth))
    a, b = kappa(base), kappa(new)
    return {
        'sentences': len(truth), 'documents': len(set(docs)), 'mv84': a(everything), 'mv84_interval': interval(a),
        'with_topup': b(everything), 'with_topup_interval': interval(b),
        'difference': b(everything) - a(everything), 'difference_interval': interval(lambda i: b(i) - a(i)),
    }


def evaluate_verdicts(m: dict) -> dict:
    """Two separate axes; a figure that is missing, not finite, a bool or out of order stops the reading."""
    def ends(where):
        value = m
        for key in where:
            value = value.get(key) if isinstance(value, dict) else None
        if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(map(mv122._num, value)) \
                or value[0] > value[1]:
            raise SystemExit(f'refused: no verdict, the interval of {"/".join(where)} is not two finite ordered numbers')
        return value
    n = m.get('n_public_agreed')
    if not mv122._int(n) or n < 0:
        raise SystemExit('refused: no verdict, the number of agreed public sentences is not a count')
    (a_lo, a_hi), (b_lo, b_hi) = ends(('role', 'private')), ends(('role', 'public_clean'))
    marks = [ends(('marks', p, mark)) for p in ('private', 'public_clean') for mark in PASSING_MARKS]
    conditions = {
        'enough_public_sentences': n >= MIN_PUBLIC_AGREED, 'public_gain': b_lo > 0, 'public_loss': b_hi < 0,
        'private_loss_excluded': a_lo > -MARGIN, 'private_loss': a_hi < -MARGIN,
    }
    if not conditions['enough_public_sentences']:
        role = 'underpowered'
    elif conditions['public_loss'] or conditions['private_loss']:
        role = 'topup_harms'
    elif conditions['public_gain'] and conditions['private_loss_excluded']:
        role = 'topup_helps_public_without_private_harm'
    else:
        role = 'no_clear_difference'
    if any(hi < -MARGIN for _, hi in marks):
        mark = 'marks_harmed'
    elif all(lo > -MARGIN for lo, _ in marks):
        mark = 'marks_safe'
    else:
        mark = 'marks_uncertain'
    return {'topup_effect_verdict': role, 'topup_marks_verdict': mark, 'conditions': conditions}


def _reproduces(name: str, got: float, stored) -> None:
    if not mv122._num(stored) or not abs(got - stored) <= BASELINE_ATOL:
        raise SystemExit(f'refused: the baseline kappa does not reproduce the stored value of {name}')


def _private_side(inputs: Inputs, new: dict) -> tuple:
    """{head: (documents, truth, MV-84's classes, new classes)} on MV-84's agreed held-out sentences."""
    plan, old = mv122._mv84_oof(inputs.mv122())
    stored = mtm._load_json(Path(inputs.mv84_dir) / 'results.json', 'mv84/results.json')['heads']
    out = {}
    for h in READ_HEADS:
        if new[f'private__{h}'].shape != old[h].shape:
            raise SystemExit(f'refused: the new private predictions for {h} do not line up with MV-84')
        at = [i for i, (e, t) in enumerate(zip(plan.eval_mask, plan.truth[h], strict=True)) if e and t is not None]
        truth = np.array([plan.head_classes[h].index(plan.truth[h][i]) for i in at])
        a, b = (p.mean(axis=0)[at].argmax(1) for p in (old[h], new[f'private__{h}']))
        _reproduces(f'MV-84 {h}', d116._cohen_kappa(truth, a, len(plan.head_classes[h])),
                    stored[h]['arms']['shared']['figure'])
        out[h] = ([plan.doc_of_sent[i] for i in at], truth, a, b)
    return out, sum(plan.eval_mask)


def _public_side(inputs: Inputs, new: dict, keys_sha256: str) -> tuple:
    """The same for OOD-01's sentences, with the index of each sentence, and OOD-01's table rows."""
    ood = Path(inputs.ood_dir)
    rows = d116._read_jsonl(ood / 'table_compat.jsonl', 'table_compat.jsonl')
    if mtm._sha256_obj([[r['doc'], r['section'], r['index']] for r in rows]) != keys_sha256:
        raise SystemExit("refused: the new public predictions do not line up with OOD-01's table")
    stored = mtm._load_json(ood / 'results.json', 'ood01/results.json')['mv84_zero_shot']
    complete = [r['role']['A'] in ROLE_CLASSES and r['role']['B'] in ROLE_CLASSES for r in rows]
    out = {}
    with np.load(ood / 'mv84_predictions.npz', allow_pickle=False) as held:
        for h in READ_HEADS:
            classes = ROLE_CLASSES if h == 'role' else mtm.MARK_CLASSES
            label = [r['agreed_role'] if h == 'role' else r['agreed_marks'][h] for r in rows]
            at = np.array([i for i, t in enumerate(label) if complete[i] and t in classes])
            truth = np.array([classes.index(label[i]) for i in at])
            pair = []
            for probs in (held[f'shared__{h}'], new[f'public__{h}']):
                if probs.shape != (len(FOLDS), len(SEEDS), len(rows), len(classes)):
                    raise SystemExit(f"refused: public predictions for {h} do not line up with OOD-01's table")
                mean = probs.mean(axis=(0, 1))[at]
                pair.append(mean.argmax(1) if h == 'role' else (mean[:, 1] >= 0.5).astype(np.int64))
            _reproduces(f'OOD-01 {h}', d116._cohen_kappa(truth, pair[0], len(classes)),
                        stored['overall_role_kappa'] if h == 'role' else stored['marks'][h]['kappa_050'])
            out[h] = (at, truth, *pair)
    return out, rows


def evaluate(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD) -> dict:
    out = Path(out)
    if (out / 'results.json').exists():
        raise SystemExit('refused: results.json exists')
    meta = mtm._load_json(out / 'score' / 'score.json', 'score/score.json')
    npz = out / 'score' / 'predictions.npz'
    if not npz.is_file() or mtm._sha256_file(npz) != meta['predictions_sha256']:
        raise SystemExit('refused: score/predictions.npz is missing or changed since score.json')
    isolation = _start_step2(inputs, out, record_path)
    if meta['freeze_sha256'] != mtm._sha256_file(out / 'freeze.json'):
        raise SystemExit('refused: the predictions were made under another freeze')
    topup = topup_rows(inputs, isolation['blocked'], list(d116.D112_V3_MARKS), 0)
    topup_sections = check_public_overlap(inputs, topup)
    with np.load(npz, allow_pickle=False) as held:
        new = {k: held[k] for h in READ_HEADS for k in (f'private__{h}', f'public__{h}')}
    private, n_private = _private_side(inputs, new)
    public, rows = _public_side(inputs, new, meta['public_keys_sha256'])
    docs = np.array([r['doc'] for r in rows])
    stem = np.array([r['super_domain'] == 'stem_arxiv' for r in rows])
    clean = clean_mask(rows, topup_sections)

    def read_public(h, mask, role=None):
        at, truth, a, b = public[h]
        keep = mask[at]
        arrays = [x[keep] for x in (truth, a, b)]
        if not keep.any():
            raise SystemExit(f'refused: a public reading of {h} has no agreed sentence')
        if role is not None:
            return paired_reading(list(docs[at][keep]), *((x == role).astype(np.int64) for x in arrays), 2)
        return paired_reading(list(docs[at][keep]), *arrays, len(ROLE_CLASSES) if h == 'role' else 2)

    p_docs, p_truth, p_old, p_new = private['role']
    role = {
        'private': paired_reading(p_docs, p_truth, p_old, p_new, len(ROLE_CLASSES)),
        'public_clean': read_public('role', clean),
        'public_clean_stem': read_public('role', clean & stem),
        'public_clean_prose': read_public('role', clean & ~stem),
        'public_all_context_exposed': read_public('role', np.ones(len(rows), dtype=bool)),
    }
    by_role = {'private': {}, 'public_clean': {}}
    for i, name in enumerate(ROLES):
        by_role['private'][name] = {'positives': int((p_truth == i).sum()), **paired_reading(
            p_docs, *((x == i).astype(np.int64) for x in (p_truth, p_old, p_new)), 2)}
        at, truth = public['role'][:2]
        by_role['public_clean'][name] = {'positives': int((truth[clean[at]] == i).sum()),
                                         **read_public('role', clean, role=i)}
    marks = {'private': {m: paired_reading(*private[m], 2) for m in PASSING_MARKS},
             'public_clean': {m: read_public(m, clean) for m in PASSING_MARKS}}
    verdicts = evaluate_verdicts({
        'n_public_agreed': role['public_clean']['sentences'],
        'role': {p: role[p]['difference_interval'] for p in ('private', 'public_clean')},
        'marks': {p: {m: r['difference_interval'] for m, r in table.items()} for p, table in marks.items()},
    })
    results = {
        'row': ROW, 'gate': GATE, 'disclaimer': DISCLAIMER, 'freeze_sha256': meta['freeze_sha256'],
        'predictions_sha256': meta['predictions_sha256'], 'isolation': isolation['counts'],
        'bootstrap': {'draws': BOOTSTRAP_DRAWS, 'seed': BOOTSTRAP_SEED}, 'margin': MARGIN,
        'populations': {
            'private': {'sentences': n_private, 'agreed_role_sentences': role['private']['sentences']},
            'public_all': {'sentences': len(rows), 'documents': len(set(docs)),
                           'agreed_role_sentences': role['public_all_context_exposed']['sentences']},
            'public_clean': {'sentences': int(clean.sum()), 'documents': len(set(docs[clean])),
                             'agreed_role_sentences': role['public_clean']['sentences'],
                             'sections_dropped': len({(r['doc'], r['section']) for r, k in zip(rows, clean) if not k}),
                             'documents_shared_with_topup': len(set(docs[clean]) & {d for d, _ in topup_sections})},
        },
        'role': role, 'roles_one_against_rest': by_role, 'marks': marks, 'verdicts': verdicts,
        'read_by_the_verdicts': ['role/private', 'role/public_clean', 'marks/private', 'marks/public_clean'],
        'lease': mts._gq_lease(), 'cloud_spend_usd': 0.0,
    }
    text = json.dumps(results, allow_nan=False)  # a non-finite figure stops here, before the file exists
    mtm._atomic_json(out / 'results.json', json.loads(text))
    return results


# --- command line -------------------------------------------------------------------------------------------------

def _unpinned_modules() -> list:
    # PyTorch gives some modules a bare name such as '_ops.py', which is no file of this repository.
    loaded = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, '__file__', None)}
    return sorted({p.relative_to(REPO).as_posix() for p in loaded if p.is_relative_to(REPO) and p.is_file()}
                  - set(code_files()))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='MV-126: the effect of the public top-up set on the role model.')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('freeze', 'verify-freeze', 'fit', 'score', 'evaluate'):
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--record', type=Path, default=RECORD)
        if name == 'verify-freeze':
            p.add_argument('--allow-step2', action='store_true', help='accept the folders that Step 2 writes')
        if name == 'fit':
            p.add_argument('--fold', type=int, required=True, choices=FOLDS)
    args = parser.parse_args(argv)
    where = {'out': args.out, 'record_path': args.record}
    if args.command == 'freeze':
        result = freeze(**where)
    elif args.command == 'verify-freeze':
        result = verify_freeze(**where, allow_step2=args.allow_step2)
    elif args.command == 'fit':
        result = fit(args.fold, **where)
    elif args.command == 'score':
        result = score(**where)
    else:
        result = evaluate(**where)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    unpinned = _unpinned_modules()
    if unpinned:
        raise SystemExit(f'refused: the run loaded repository modules that the freeze does not pin: {unpinned}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
