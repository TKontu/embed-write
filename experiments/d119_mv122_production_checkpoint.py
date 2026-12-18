"""MV-122 (D-119): final full-data ModernBERT-large production checkpoint and calibrated serve bundle.

Trains one multi-head checkpoint on all 24 non-MV-33 discovery documents with the D-117 advisory's Option (i)
schema: the 8 D-112 v3 roles (plus the ``other`` class the role head has always had) and 8 marks, namely MV-84's
7 passing marks and ``epistemic_certainty``. ``scope_or_limitation`` is dropped and refused.

``epistemic_certainty`` is the advisory's backward-compatible rename of the ``boosted`` head (``legacy_alias:
"boosted"``). Its discovery labels are MV-84's ``boosted`` column: MV-73's rows were read with the
``epistemic_certainty`` definition and rolled up, the MV-64/67/78 rows with the older ``boosted`` definition.

Calibration applies MV-89's method (scalar temperature, 10%-error triage cutoff) to MV-84's out-of-fold
predictions, because MV-89 itself fitted only MV-76's role head. The three seeds are pooled as single-model
predictions, since the bundle serves one checkpoint and not a seed average.

Strictly LLM-built/provisional (D-110, D-112, D-115): no expert judgment, not a gate pass, decides nothing for
MV-33, MV-43, MV-44 or MV-46. The locked private ``test_half`` is never read: every Step 2 command compares
document ids against MV-40's freeze before it opens any text.

Step 1 (D-034): ``freeze`` and ``verify-freeze`` hash the pinned inputs as raw bytes only and write one private file.

Caller: its own command line, unwired in product code by design until the MV-122 gate passes::

    python -m experiments.d119_mv122_production_checkpoint COMMAND

with COMMAND one of ``freeze``, ``verify-freeze``, ``train``, ``calibrate``, ``export-bundle``, ``verify-bundle``.

``train`` and ``verify-bundle`` need the training environment and a ``gq`` GPU lease; the rest run in ``.venv``.
Memory: one model at a time; 24 documents (about 7,200 sentences) and their predictions are held in memory.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from experiments import d112_confidence_triage_discovery as mv89
from experiments import d112_mark_threshold_calibration as mv79
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts
from experiments import preregistration

ROW = 'MV-122'
GATE = 'd119_mv122_production_checkpoint'
MOVES = Path('/work/embed-write/output/moves')
OUT = MOVES / 'mv122-r313'
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'
TRAIN_PYTHON = '/work/embed-write-train/venv/bin/python'
GATE_PYTHON = '/work/embed-write/.venv/bin/python'
MODEL_REVISION = '45bb4654a4d5aaff24dd11d4781fa46d39bf8c13'
MODEL_DIR = Path('/work/embed-write-train/ModernBERT-large') / MODEL_REVISION

ROLES = (
    'propose_or_recommend', 'state_limitation_or_caveat', 'compare_or_contrast', 'define_or_classify',
    'describe_method_or_procedure', 'report_finding_or_observation', 'explain_mechanism_or_cause',
    'provide_background_or_context',
)
ROLE_CLASSES = (*ROLES, 'other')
MARKS = (
    'hedged', 'epistemic_certainty', 'cites_source', 'quantified', 'evaluative', 'comparative_or_contrastive',
    'causal_or_explanatory', 'signposting_or_metadiscourse',
)
HEADS = ('role', *MARKS)
DROPPED_MARK = 'scope_or_limitation'
LEGACY_ALIAS = {'epistemic_certainty': 'boosted'}

SEEDS = (122001, 122002, 122003)  # one checkpoint; the last two only replace a stalled or non-finite fit
MARK_POS_WEIGHTS = {'epistemic_certainty': 10.0}
EXPECTED_DISCOVERY_DOCS = 24
EXPECTED_TEST_HALF_DOCS = 29
MIN_TRAIN_AGREEMENT = 0.60
PARITY_ATOL = 1e-6
LATENCY_BAR_MS = 100.0
LATENCY_WARMUP_SECTIONS = 10
BUNDLE_SCHEMA = 'mv122-production-bundle/1'
TOPUP_SOURCES = ('arxiv_cc_by', 'project_gutenberg')
TOPUP_FOLD = 0  # the table format needs a fold; top-up rows are never evaluated or calibrated on

MV84_FILES = (
    'plan.json', 'config.json', 'report_compat.json', 'slice_map.json', 'freeze.json', 'sections_compat.jsonl',
    'table_compat.jsonl', 'predictions.json', 'predictions.npz', 'results.json',
)
MV89_FILES = ('freeze.json', 'results.json')
MV40_FILES = ('freeze.json',)
MODEL_FILES = ('config.json', 'model.safetensors', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')
BUNDLE_MODEL_FILES = ('config.json', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json')

EXPECTED_SHA256 = {
    'mv84': {
        'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
        'config.json': '27c0e3a97f0ab38743c525c48288234ffe20c02991283811de14f12e7bc73527',
        'report_compat.json': '35f94c20f099e23cfb6bf443446c48984e61f4eee267f36c078a9b04724a8a48',
        'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
        'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
        'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
        'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
        'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
        'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
        'results.json': 'd6f15ca7243609b2fe78e782c1ecb14591ee3bcf2621d842b5339fbb870fbe45',
    },
    'mv89': {
        'freeze.json': '69197fff22aff920880d84b4759deb00c88e9f0b4b2dc06002dfd5e7cca65502',
        'results.json': 'dda8bfcead1e0ca1a4c40cb983efea2b4f5fa998fe693655c456dc0152ac7a1d',
    },
    'mv40': {'freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588'},
    'modernbert_large': {
        'config.json': '55dca68059e98f0debf8eb63ab355c451c65b1f5d90fdca4754113fdaadd2cca',
        'model.safetensors': '44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f',
        'special_tokens_map.json': 'ea97ecdbcc73713039d8d64dbb05e3689495c96657fbd9a18f5bed381be81049',
        'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
        'tokenizer_config.json': '3cd2017ff46d0a527e5d39cae39272eccfa1f19bb9f89b05d166aab2e38354e2',
    },
}
# Not a Step 1 input: the packet's Step 1 file list leaves MV-33 out. Step 2 checks this digest before using it.
MV33_FREEZE_SHA256 = 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b'

DISCLAIMER = (
    'Strictly LLM-built/provisional production checkpoint and serve bundle (D-110, D-112, D-115, D-119). Carries zero '
    'expert/operator judgment, is not a gate pass and not the final operator-edited scheme, and decides nothing for '
    'MV-33, MV-43, MV-44 or MV-46. The locked private test_half is not read. Training agreement and transferred '
    'out-of-fold calibration say nothing about held-out quality of this checkpoint; that is MV-123, which needs the '
    'operator.'
)
VERDICT_RULES = {
    'isolation_verdict': 'isolated iff test_half_docs_overlap == 0, mv33_docs_overlap == 0, i9_violations == 0, '
                         'discovery_docs == 24 and test_half_docs_checked == 29; else isolation_violated',
    'training_verdict': 'trained_ok iff train_finite is true, stalled_heads == 0 and min_train_agreement >= 0.60 over '
                        'all 9 heads; else training_failed',
    'calibration_verdict': 'nested out-of-fold NLL (scaled - raw): calibration_improves iff role < 0 and the largest '
                           'mark delta <= 0; calibration_neutral_or_mixed iff both are finite otherwise; else '
                           'calibration_invalid',
    'serve_verdict': 'serve_ready iff parity_max_abs_diff <= 1e-6 (bundle vs in-memory trained model), '
                     'reload_max_abs_diff <= 1e-6, latency_p95_ms <= 100, peak_vram_mb is finite and > 0, and the '
                     'card is an RTX 3090; else serve_not_ready',
    'production_bundle_verdict': 'production_bundle_ready iff isolated, trained_ok, serve_ready and not '
                                 'calibration_invalid; else production_bundle_not_ready',
    'fail_closed': 'a missing, null, boolean-for-number, non-finite or wrongly typed metric fails its verdict',
}
SPEC = {
    'schema': {'roles': list(ROLES), 'role_classes': list(ROLE_CLASSES), 'marks': list(MARKS), 'heads': list(HEADS),
               'dropped_mark': DROPPED_MARK, 'legacy_alias': LEGACY_ALIAS, 'option': 'D-117 advisory Option (i)'},
    'label_provenance': {
        'epistemic_certainty': "MV-84's boosted column (53 agreed positives): MV-73 rows were read with the "
                               'epistemic_certainty definition, MV-64/67/78 rows with the older boosted definition',
    },
    'training': {
        'data': 'all 24 MV-84 discovery documents, every fold', 'encoder': 'answerdotai/ModernBERT-large',
        'revision': MODEL_REVISION, 'precision': 'bfloat16_autocast', 'recipe': "MV-84's pinned config.json",
        'changes_to_recipe': 'scope_or_limitation head removed, boosted renamed, mark loss weights 1/8, one seed',
        'mark_pos_weights': MARK_POS_WEIGHTS, 'seed': SEEDS[0], 'replacement_seeds': list(SEEDS[1:]),
        'min_train_agreement': MIN_TRAIN_AGREEMENT,
    },
    'isolation': {
        'expected_discovery_docs': EXPECTED_DISCOVERY_DOCS, 'expected_test_half_docs': EXPECTED_TEST_HALF_DOCS,
        'mv33_freeze_sha256': MV33_FREEZE_SHA256,
        'checked_in': ['train', 'calibrate', 'export-bundle', 'verify-bundle'],
        'order': 'document ids are compared before any sentence text is opened',
    },
    'topup': {
        'optional': True, 'default': 'discovery only', 'requires': {
            'topup_gate_verdict': 'topup_gate_passed', 'i9_violations': 0,
            'topup_dataset_sha256': 'equals the sha256 of topup_dataset.jsonl'},
        'sources': list(TOPUP_SOURCES),
        'row_format': {'doc': 'str', 'section': 'str', 'area': 'str', 'source': 'one of sources', 'heading': 'str|null',
                       'paragraphs': [{'text': 'str', 'frame': ['sentence']}],
                       'labels': [{'sentence': 'int', 'role': 'role class|null', 'marks': {'mark': 'yes|no'}}]},
        'use': 'training only; never in calibration',
    },
    'calibration': {
        'predictions': 'MV-84 shared arm, out of fold, 3 seeds pooled as single-model predictions',
        'method': 'MV-89 scalar temperature and 10%-error triage cutoff; MV-79 kappa-maximizing mark thresholds',
        'reported': 'nested out-of-fold: every fold is scored with values fitted on the other four',
        'served': 'values refitted on all five folds of those out-of-fold predictions',
        'role_band': 'accept iff calibrated max_prob >= role_accept_tau, else abstain; null tau abstains always',
        'mark_rule': 'positive iff calibrated p_yes >= tau_m',
        'limit': 'values transfer from MV-84 fold models to a checkpoint trained on all documents',
    },
    'bundle': {'schema': BUNDLE_SCHEMA, 'files': ['model.safetensors', 'calibration.json', 'bundle_manifest.json',
                                                  *BUNDLE_MODEL_FILES],
               'parity_atol': PARITY_ATOL, 'latency_bar_ms': LATENCY_BAR_MS, 'latency_statistic': 'p95 per section',
               'latency_warmup_sections': LATENCY_WARMUP_SECTIONS, 'latency_excludes': 'tokenization and model load'},
}
STEP1_COUNTERS = {
    'step2_run': False, 'upstream_json_parsed': False, 'np_load_called': False, 'model_weights_loaded': False,
    'gpu_fits_run': 0, 'requests_sent': 0, 'cloud_spend_usd': 0.0,
}


@dataclass(frozen=True)
class Inputs:
    mv84_dir: Path = MOVES / 'mv84-r313'
    mv89_dir: Path = MOVES / 'mv89-r313'
    mv40_dir: Path = MOVES / 'mv40-r313'
    mv33_dir: Path = MOVES / 'mv33-r313'
    model_dir: Path = MODEL_DIR
    expected_sha256: dict | None = None
    mv33_freeze_sha256: str = MV33_FREEZE_SHA256
    expected_docs: int = EXPECTED_DISCOVERY_DOCS


PRODUCTION = Inputs(expected_sha256=EXPECTED_SHA256)


# --- helpers ------------------------------------------------------------------------------------------------------

def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _canonical(obj) -> str:
    """JSON text, so that False, 0 and 0.0 stay different."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _code_hashes() -> dict:
    return {Path(m.__file__).name: mtm._sha256_file(m.__file__) for m in (mv89, mv79, mtm, mts)} | {
        Path(__file__).name: mtm._sha256_file(__file__)}


def validate_schema(roles, marks) -> None:
    if DROPPED_MARK in marks:
        raise SystemExit(f'refused: {DROPPED_MARK} is dropped from the schema (D-117 advisory Option (i))')
    if tuple(roles) != ROLES or tuple(marks) != MARKS:
        raise SystemExit('refused: schema must be exactly the 8 roles and 8 marks of Option (i)')


# --- Step 1: raw-byte freeze --------------------------------------------------------------------------------------

def verify_inputs(inputs: Inputs) -> dict:
    groups = (('mv84', inputs.mv84_dir, MV84_FILES), ('mv89', inputs.mv89_dir, MV89_FILES),
              ('mv40', inputs.mv40_dir, MV40_FILES), ('modernbert_large', inputs.model_dir, MODEL_FILES))
    out = {}
    for label, folder, names in groups:
        out[label] = {}
        for name in names:
            path = Path(os.path.realpath(Path(folder) / name))
            if not path.is_file():
                raise SystemExit(f'refused: {label}/{name} is missing')
            digest = mtm._sha256_file(path)
            if inputs.expected_sha256 is not None and inputs.expected_sha256[label][name] != digest:
                raise SystemExit(f'refused: {label}/{name} sha256 mismatch')
            out[label][name] = digest
    return out


def _step2_commands(out: Path, record_path: Path | None) -> dict:
    tail = f' --out {out}'
    if record_path is not None:
        path = Path(record_path).resolve()
        tail += f' --record {path.relative_to(mtm.REPO) if path.is_relative_to(mtm.REPO) else path}'

    def command(name, claim, estimate, python, threads, extra=''):
        offline = 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO ' if python == TRAIN_PYTHON else ''
        return (f'/work/gpuqueue/bin/gq run -c "{claim}" -e {estimate} -n "embed-write MV-122 Step 2 {name}" -- '
                f'env PYTHONPATH=. OPENBLAS_NUM_THREADS={threads} OMP_NUM_THREADS={threads} '
                f'MKL_NUM_THREADS={threads} PYTHONDONTWRITEBYTECODE=1 {offline}'
                f'{python} -m experiments.{GATE} {name}{extra}{tail}')
    return {
        'verify_freeze': command('verify-freeze', 'cpu:2', '2m', GATE_PYTHON, 2),
        'train': command('train', 'gpu.3090:1 cpu:4', '75m', TRAIN_PYTHON, 4),
        'train_with_topup': command('train', 'gpu.3090:1 cpu:4', '90m', TRAIN_PYTHON, 4,
                                    ' --topup-dir /work/embed-write/output/public-ood-topup'),
        'calibrate': command('calibrate', 'cpu:2', '5m', GATE_PYTHON, 2),
        'export_bundle': command('export-bundle', 'cpu:2', '5m', GATE_PYTHON, 2),
        'verify_bundle': command('verify-bundle', 'gpu.3090:1 cpu:4', '10m', TRAIN_PYTHON, 4),
    }


def _freeze_body(inputs: Inputs, out: Path, record_path: Path | None) -> dict:
    validate_schema(ROLES, MARKS)
    return {
        'gate': GATE, 'row': ROW, 'decision': 'D-119', 'provisional': True, 'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER, **STEP1_COUNTERS, **copy.deepcopy(SPEC), 'verdict_rules': VERDICT_RULES,
        'step2_precondition': 'Step 1 passes independent strong-model D-034 review and merges to main',
        'step2_commands': _step2_commands(out, record_path), 'code_sha256': _code_hashes(),
        'upstream_sha256': verify_inputs(inputs),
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
    now = _freeze_body(inputs, out, record_path)
    for label, names in now['upstream_sha256'].items():
        for name, digest in names.items():
            if held.get('upstream_sha256', {}).get(label, {}).get(name) != digest:
                raise SystemExit(f'refused: {label}/{name} has changed since freeze.json')
    changed = sorted(k for k in {*held, *now} if k not in held or k not in now
                     or _canonical(held[k]) != _canonical(now[k]))
    if changed:
        raise SystemExit(f'refused: {changed} differ from freeze.json')
    digest = mtm._sha256_file(out / 'freeze.json')
    record_sha = None
    if record_path is not None:
        record = mtm._load_json(Path(record_path), 'preregistration record')
        if _canonical(record) != _canonical({'status': 'frozen', 'freeze_sha256': digest, **held}):
            raise SystemExit('refused: the preregistration record does not match freeze.json')
        record_sha = mtm._sha256_file(record_path)
    return {'ok': True, **STEP1_COUNTERS, 'files': present, 'freeze_sha256': digest, 'record_sha256': record_sha}


# --- isolation and the optional public top-up ---------------------------------------------------------------------

def assert_isolation(docs: set, test_docs: set, mv33_docs: set) -> None:
    if not docs or not test_docs or not mv33_docs:
        raise SystemExit('refused: an empty document set cannot prove isolation')
    if docs & test_docs:
        raise SystemExit(f'refused: {len(docs & test_docs)} document(s) overlap the locked test_half')
    if docs & mv33_docs:
        raise SystemExit(f'refused: {len(docs & mv33_docs)} document(s) overlap mv33')


def load_isolation(inputs: Inputs) -> dict:
    """Compare document ids only. No sentence text is opened here, and no test_half document anywhere."""
    mv33_path = Path(inputs.mv33_dir) / 'freeze.json'
    if not mv33_path.is_file() or mtm._sha256_file(mv33_path) != inputs.mv33_freeze_sha256:
        raise SystemExit('refused: mv33/freeze.json is missing or differs from its pinned sha256')
    mv33_docs = {s['key'][0] for s in mtm._load_json(mv33_path, 'mv33/freeze.json')['sections']}
    held = mtm._load_json(Path(inputs.mv40_dir) / 'freeze.json', 'mv40/freeze.json')
    test_docs = {s['section'][0] for s in held['test']['order']}
    if len(test_docs) != EXPECTED_TEST_HALF_DOCS:
        raise SystemExit(f'refused: expected {EXPECTED_TEST_HALF_DOCS} locked test_half documents, '
                         f'found {len(test_docs)}')
    docs = set()
    with (Path(inputs.mv84_dir) / 'table_compat.jsonl').open(encoding='utf-8') as fh:  # labels, no sentence text
        for raw in fh:
            if raw.strip():
                docs.add(json.loads(raw)['doc'])
    assert_isolation(docs, test_docs, mv33_docs)
    if len(docs) != inputs.expected_docs:
        raise SystemExit(f'refused: expected {inputs.expected_docs} discovery documents, found {len(docs)}')
    return {'docs': docs, 'blocked': docs | test_docs | mv33_docs, 'counts': {
        'discovery_docs': len(docs), 'test_half_docs_checked': len(test_docs), 'mv33_docs_checked': len(mv33_docs),
        'test_half_docs_overlap': len(docs & test_docs), 'mv33_docs_overlap': len(docs & mv33_docs)}}


def _start_step2(inputs: Inputs, out: Path, record_path: Path | None) -> dict:
    verify_freeze(inputs, out=out, record_path=record_path, allow_step2=True)
    return load_isolation(inputs)


def load_topup(folder: Path, blocked: set) -> dict:
    """OOD-05's public rows, only if its gate passed; anything unexpected is refused."""
    folder = Path(folder)
    results = mtm._load_json(folder / 'results.json', 'topup results.json')
    if results.get('topup_gate_verdict') != 'topup_gate_passed':
        raise SystemExit('refused: topup_gate_verdict is not topup_gate_passed')
    if not _int(results.get('i9_violations')) or results['i9_violations'] != 0:
        raise SystemExit('refused: topup i9_violations must be the integer 0')
    data = folder / 'topup_dataset.jsonl'
    if not data.is_file() or mtm._sha256_file(data) != results.get('topup_dataset_sha256'):
        raise SystemExit('refused: topup_dataset.jsonl is missing or differs from topup_dataset_sha256')
    sections, table, docs = [], [], set()
    with data.open(encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            where = f'topup line {i}'
            obj = json.loads(raw, object_pairs_hook=mtm._once(where))
            doc = mtm._req(obj, 'doc', mtm._is_str, where)
            if doc in blocked:
                raise SystemExit(f'refused: {where} names a private discovery, test_half or mv33 document')
            mtm._req(obj, 'source', lambda s: s in TOPUP_SOURCES, where)
            base = {k: mtm._req(obj, k, mtm._is_str, where) for k in ('doc', 'section', 'area')}
            paragraphs = mtm._req(obj, 'paragraphs', lambda x: isinstance(x, list) and bool(x), where)
            sections.append({**base, 'use': 'top-up', 'heading': obj.get('heading'), 'paragraphs': paragraphs})
            docs.add(doc)
            for label in mtm._req(obj, 'labels', lambda x: isinstance(x, list) and bool(x), where):
                role, marks = label.get('role'), label.get('marks') or {}
                if role is not None and role not in ROLE_CLASSES:
                    raise SystemExit(f'refused: {where} has an unknown role')
                if not set(marks) <= set(MARKS) or not all(v in mtm.MARK_CLASSES for v in marks.values()):
                    raise SystemExit(f'refused: {where} has a mark or answer outside the Option (i) schema')
                heads = [*(['role'] if role is not None else []), *marks]
                if not heads:
                    raise SystemExit(f'refused: {where} has a sentence without labels')
                table.append({
                    **base, 'sentence': mtm._req(label, 'sentence', mtm._is_int, where), 'use': 'top-up',
                    'counts': False, 'top_up': heads, 'fold': TOPUP_FOLD,
                    'role': {'A': role, 'B': role, 'soft': None if role is None else {role: 1.0}},
                    'marks': {m: {'A': marks.get(m), 'B': marks.get(m),
                                  'soft': None if m not in marks else float(marks[m] == 'yes')} for m in MARKS}})
    if not table:
        raise SystemExit('refused: the topup dataset is empty')
    return {'sections': sections, 'table': table, 'documents': len(docs), 'sentences': len(table),
            'dataset_sha256': results['topup_dataset_sha256'],
            'results_sha256': mtm._sha256_file(folder / 'results.json')}


# --- training -----------------------------------------------------------------------------------------------------

def production_config(old: dict, *, topup: bool) -> dict:
    """MV-84's recipe with the Option (i) heads, equal role and mark loss shares, and one seed."""
    cfg = copy.deepcopy(old)

    def carried(table):
        return {h: copy.deepcopy(table[LEGACY_ALIAS.get(h, h)]) for h in HEADS}
    cfg['heads'] = {'active': list(HEADS), 'skip_marks': [], 'mark_pos_weights': dict(MARK_POS_WEIGHTS),
                    'loss_weights': {'role': 1.0, **{m: 1.0 / len(MARKS) for m in MARKS}}}
    cfg['stall'] = {h: {**s, 'max_replacements': len(SEEDS) - 1} for h, s in carried(old['stall']).items()}
    cfg['evaluation']['bars'] = carried(old['evaluation']['bars'])
    cfg['evaluation']['margins'] = carried(old['evaluation']['margins'])
    cfg['training']['seeds'], cfg['training']['replacement_seeds'] = [SEEDS[0]], list(SEEDS[1:])
    cfg['top_up_in_train'] = topup
    return cfg


def _write_jsonl(path: Path, rows) -> None:
    with path.open('w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def _write_inputs(inputs: Inputs, folder: Path, topup: dict | None) -> dict:
    """Write the Option (i) training files derived from MV-84's table, plus any accepted top-up rows."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    mv84 = Path(inputs.mv84_dir)
    with (mv84 / 'table_compat.jsonl').open(encoding='utf-8') as fh:
        table = [json.loads(raw) for raw in fh if raw.strip()]
    for row in table:
        row['marks'] = {m: row['marks'][LEGACY_ALIAS.get(m, m)] for m in MARKS}
    with (mv84 / 'sections_compat.jsonl').open(encoding='utf-8') as fh:
        sections = [json.loads(raw) for raw in fh if raw.strip()]
    if topup is not None:
        table, sections = table + topup['table'], sections + topup['sections']
    files = {k: folder / n for k, n in (('table', 'table.jsonl'), ('sections', 'sections.jsonl'),
                                        ('report', 'report.json'), ('config', 'config.json'))}
    _write_jsonl(files['table'], table)
    _write_jsonl(files['sections'], sections)
    validate_schema(ROLES, MARKS)
    mtm._atomic_json(files['report'], {'roles': list(ROLE_CLASSES), 'marks': list(MARKS)})
    old = mtm._load_json(mv84 / 'config.json', 'mv84/config.json')
    mtm._atomic_json(files['config'], production_config(old, topup=topup is not None))
    return files


def _units_digest(units) -> str:
    return mtm._sha256_obj([[u['ids'], u['marks']] for u in units])


def _join(probs: dict) -> dict:
    return {h: np.concatenate(probs[h], axis=0) for h in HEADS}


def train(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD,
          topup_dir: Path | None = None, engine_factory=mtm.TorchEngine, device=None) -> dict:
    out = Path(out)
    isolation = _start_step2(inputs, out, record_path)
    checkpoint = out / 'checkpoint'
    if checkpoint.exists():
        raise SystemExit('refused: a checkpoint folder already exists')
    topup = None if topup_dir is None else load_topup(topup_dir, isolation['blocked'])
    plan = mtm.build_plan(_write_inputs(inputs, out / 'inputs', topup))
    mtm._atomic_json(out / 'inputs' / 'plan.json', plan.snapshot)
    cfg = plan.config
    base = {h: mtm.class_share_loss_of(plan.units, h, pos_weight=MARK_POS_WEIGHTS.get(h)) for h in HEADS}
    engine = engine_factory(plan, device=device)
    attempts, net = [], None
    for seed in SEEDS:
        began = time.time()
        net, info = engine.fit(plan.units, 'shared', list(HEADS), None, seed, cfg)
        stalled = [h for h in HEADS if mtm.is_stalled(info['losses'][h], info['finite'], base[h],
                                                      cfg['training']['epochs'], cfg['stall'][h])]
        attempts.append({'seed': seed, 'finite': bool(info['finite']), 'stalled_heads': stalled,
                         'updates': info['updates'], 'peak_vram_mb': info['peak_vram_mb'],
                         'seconds': round(time.time() - began, 1), 'losses': info['losses']})
        if info['finite'] and not stalled:
            break
        net = None
        mtm._release_memory(engine)
    if net is None:
        raise SystemExit(f'refused: every seed stalled or was non-finite: '
                         f'{[(a["seed"], a["finite"], a["stalled_heads"]) for a in attempts]}')
    agreement = mtm._train_agreement(plan, engine, net, plan.units, list(HEADS))
    # The reference comes from the model in memory, so it also covers saving, export and loading.
    units = [u for u in plan.units if u['doc'] in isolation['docs']]
    reference = _join(engine.probabilities(net, units))
    checkpoint.mkdir(mode=0o700)
    engine.save(net, checkpoint / 'model.safetensors')
    np.savez(checkpoint / 'parity_reference.npz', **reference)
    summary = {
        'row': ROW, 'freeze_sha256': mtm._sha256_file(out / 'freeze.json'), 'seed': attempts[-1]['seed'],
        'attempts': attempts, 'train_agreement': agreement, 'class_share_loss': base,
        'isolation': isolation['counts'], 'i9_violations': 0,
        'topup': None if topup is None else {k: v for k, v in topup.items() if k not in ('sections', 'table')},
        'counts': plan.snapshot['counts'], 'reference_units_sha256': _units_digest(units),
        'model_sha256': mtm._sha256_file(checkpoint / 'model.safetensors'),
        'reference_sha256': mtm._sha256_file(checkpoint / 'parity_reference.npz'),
        'precision': engine.precision, 'card': engine.card, 'lease': mts._gq_lease(), 'cloud_spend_usd': 0.0,
    }
    mtm._atomic_json(checkpoint / 'train_summary.json', summary)
    return summary


# --- calibration --------------------------------------------------------------------------------------------------

def _mv84_oof(inputs: Inputs) -> tuple:
    """MV-84's rebuilt plan and held-out probabilities, refused unless both match what MV-84 recorded."""
    mv84 = Path(inputs.mv84_dir)
    held = mtm._load_json(mv84 / 'plan.json', 'mv84/plan.json')
    plan = mtm.build_plan({'table': mv84 / 'table_compat.jsonl', 'sections': mv84 / 'sections_compat.jsonl',
                           'report': mv84 / 'report_compat.json', 'config': mv84 / 'config.json'})
    for key in ('token_ids_sha256', 'targets_sha256'):
        if plan.snapshot[key] != held[key]:
            raise SystemExit(f'refused: the rebuilt MV-84 plan differs in {key}')
    meta = mtm._load_json(mv84 / 'predictions.json', 'mv84/predictions.json')
    if meta.get('complete') is not True or meta.get('predictions_sha256') != mtm._sha256_file(mv84 / 'predictions.npz'):
        raise SystemExit('refused: the MV-84 predictions are incomplete or differ from their recorded sha256')
    with np.load(mv84 / 'predictions.npz', allow_pickle=False) as held_probs:
        probs = {h: held_probs[f'shared__{LEGACY_ALIAS.get(h, h)}'] for h in HEADS}
    return plan, probs


def _calibrate_head(head: str, probs: np.ndarray, truth: list, folds: np.ndarray, classes: list) -> tuple:
    if probs.ndim != 3 or probs.shape[1:] != (len(truth), len(classes)):
        raise SystemExit(f'refused: MV-84 predictions for {head} do not line up with its sentences')
    agreed = np.array([i for i, t in enumerate(truth) if t is not None])
    seeds = probs.shape[0]
    p = mv89._validate_seed_probs(probs[:, agreed], num_seeds=seeds, num_classes=len(classes)).reshape(-1, len(classes))
    y = np.tile([classes.index(truth[i]) for i in agreed], seeds)
    f = np.tile(folds[agreed], seeds)
    nested = mv89.fit_temperature_oof(p, y, f)
    scaled = nested['p_oof_scaled']
    raw_m, scaled_m = mv89.calibration_metrics(p, y), mv89.calibration_metrics(scaled, y)
    temperature, _ = mv89.fit_scalar_temperature(np.log(np.clip(p, mv89.LOG_CLIP_EPS, 1.0)), y)
    served = mv89.apply_temperature(p, temperature)
    report = {'source_head': LEGACY_ALIAS.get(head, head), 'n_predictions': len(y), 'n_seeds': seeds,
              'fold_temperatures': nested['fold_temperatures'], 'raw': raw_m, 'nested_scaled': scaled_m,
              'delta_nll': scaled_m['nll'] - raw_m['nll']}
    if head == 'role':
        wrong = (p.argmax(1) != y).astype(float)
        cutoffs = [mv89._fit_g04_10pct_tau(mv89.apply_temperature(p[f != k], t).max(1), wrong[f != k])
                   for k, t in enumerate(nested['fold_temperatures'])]
        accepted = mv89._apply_fold_cutoffs(scaled.max(1), f, cutoffs)
        report['nested_triage'] = {
            'coverage': float(accepted.mean()), 'error_all': float(wrong.mean()),
            'error_accepted': float(wrong[accepted].mean()) if accepted.any() else None}
        tau = mv89._fit_g04_10pct_tau(served.max(1), wrong)
        return temperature, (tau if math.isfinite(tau) else None), report
    yes = np.zeros(len(y), dtype=np.int8)
    for k, t in enumerate(nested['fold_temperatures']):
        tau_k = mv79.select_threshold(mv89.apply_temperature(p[f != k], t)[:, 1], y[f != k])
        yes[f == k] = scaled[f == k, 1] >= tau_k
    kappas = {'kappa_at_050': mv79.binary_kappa(p[:, 1] >= 0.5, y), 'nested_kappa_at_tau': mv79.binary_kappa(yes, y)}
    report.update({k: v if math.isfinite(v) else None for k, v in kappas.items()}, positives=int(y.sum()) // seeds)
    return temperature, mv79.select_threshold(served[:, 1], y), report


def calibrate(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD) -> dict:
    out = Path(out)
    _start_step2(inputs, out, record_path)
    plan, probs = _mv84_oof(inputs)
    folds = np.array([plan.fold_of_doc[d] for d in plan.doc_of_sent])
    temperatures, thresholds, reports = {}, {}, {}
    for head in HEADS:
        source = LEGACY_ALIAS.get(head, head)
        temperatures[head], thresholds[head], reports[head] = _calibrate_head(
            head, probs[head], plan.truth[source], folds, plan.head_classes[source])
    role_tau = thresholds.pop('role')
    calibration = {
        'schema': BUNDLE_SCHEMA, 'basis': SPEC['calibration'], 'label_provenance': SPEC['label_provenance'],
        'temperatures': temperatures, 'role_accept_tau': role_tau, 'mark_thresholds': thresholds, 'heads': reports,
    }
    check_calibration(calibration)
    mtm._atomic_json(out / 'calibration.json', calibration)
    return calibration


def check_calibration(cal: dict) -> None:
    temps, taus = cal.get('temperatures'), cal.get('mark_thresholds')
    if not isinstance(temps, dict) or tuple(temps) != HEADS or not all(_num(t) and t > 0 for t in temps.values()):
        raise SystemExit('refused: calibration needs one finite positive temperature per head')
    if not isinstance(taus, dict) or tuple(taus) != MARKS or not all(_num(t) and 0 < t < 1 for t in taus.values()):
        raise SystemExit('refused: calibration needs one threshold in (0, 1) per mark')
    tau = cal.get('role_accept_tau', math.nan)
    if tau is not None and not (_num(tau) and 0 < tau <= 1):
        raise SystemExit('refused: role_accept_tau must be in (0, 1] or null')


def apply_calibration(cal: dict, raw: dict) -> list:
    """Served decisions per sentence from the raw head probabilities."""
    p = {h: mv89.apply_temperature(raw[h], cal['temperatures'][h]) for h in HEADS}
    tau, rows = cal['role_accept_tau'], []
    for i, dist in enumerate(p['role']):
        best = int(dist.argmax())
        rows.append({
            'role': {'label': ROLE_CLASSES[best], 'confidence': float(dist[best]),
                     'decision': 'accept' if tau is not None and dist[best] >= tau else 'abstain'},
            'marks': {m: {'p': float(p[m][i, 1]), 'positive': bool(p[m][i, 1] >= cal['mark_thresholds'][m])}
                      for m in MARKS}})
    return rows


# --- serve bundle -------------------------------------------------------------------------------------------------

def _trained(out: Path) -> dict:
    folder = out / 'checkpoint'
    summary = mtm._load_json(folder / 'train_summary.json', 'train_summary.json')
    if summary['freeze_sha256'] != mtm._sha256_file(out / 'freeze.json'):
        raise SystemExit('refused: the checkpoint belongs to another freeze')
    for name, key in (('model.safetensors', 'model_sha256'), ('parity_reference.npz', 'reference_sha256')):
        if mtm._sha256_file(folder / name) != summary[key]:
            raise SystemExit(f'refused: checkpoint/{name} differs from its recorded sha256')
    return summary


def export_bundle(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD) -> dict:
    out = Path(out)
    _start_step2(inputs, out, record_path)
    summary = _trained(out)
    check_calibration(mtm._load_json(out / 'calibration.json', 'calibration.json'))
    bundle = out / 'bundle'
    if bundle.exists():
        raise SystemExit('refused: a bundle folder already exists')
    cfg = mtm._load_json(out / 'inputs' / 'config.json', 'config.json')
    encoder = {k: v for k, v in cfg['encoder'].items() if k not in ('model_dir', 'files_sha256')}
    sources = {'model.safetensors': out / 'checkpoint' / 'model.safetensors',
               'calibration.json': out / 'calibration.json'}
    if encoder['kind'] == 'hf':
        sources |= {n: Path(inputs.model_dir) / n for n in BUNDLE_MODEL_FILES}
    files = {}
    for name, source in sources.items():
        files[name] = mtm._sha256_file(source)
        mts._copy_atomic(source, bundle / name, files[name])
    manifest = {
        'schema': BUNDLE_SCHEMA, 'row': ROW, 'disclaimer': DISCLAIMER, 'roles': list(ROLES),
        'role_classes': list(ROLE_CLASSES), 'marks': list(MARKS), 'heads': list(HEADS), 'legacy_alias': LEGACY_ALIAS,
        'encoder': encoder, 'input': cfg['input'], 'dropout': cfg['training']['dropout'], 'files': files,
        'freeze_sha256': summary['freeze_sha256'], 'seed': summary['seed'], 'topup_used': summary['topup'] is not None,
        'code_sha256': _code_hashes(),
    }
    manifest['bundle_sha256'] = mtm._sha256_obj(manifest)
    mtm._atomic_json(bundle / 'bundle_manifest.json', manifest)
    return {'ok': True, 'bundle_sha256': manifest['bundle_sha256'], 'files': files}


def load_bundle(bundle: Path) -> tuple:
    """(manifest, calibration) after checking the bundle's own hashes, file set, schema and calibration."""
    bundle = Path(bundle)
    manifest = mtm._load_json(bundle / 'bundle_manifest.json', 'bundle_manifest.json')
    if manifest.get('schema') != BUNDLE_SCHEMA:
        raise SystemExit('refused: unsupported bundle schema')
    if mtm._sha256_obj({k: v for k, v in manifest.items() if k != 'bundle_sha256'}) != manifest.get('bundle_sha256'):
        raise SystemExit('refused: bundle_manifest.json does not match its bundle_sha256')
    validate_schema(manifest['roles'], manifest['marks'])
    wanted = {'model.safetensors', 'calibration.json'}
    if manifest['encoder']['kind'] == 'hf':
        wanted |= set(BUNDLE_MODEL_FILES)
    if set(manifest['files']) != wanted or {p.name for p in bundle.iterdir()} != wanted | {'bundle_manifest.json'}:
        raise SystemExit('refused: the bundle file set is not the expected one')
    for name, digest in manifest['files'].items():
        if (bundle / name).is_symlink() or mtm._sha256_file(bundle / name) != digest:
            raise SystemExit(f'refused: bundle file {name} differs from its recorded sha256')
    calibration = mtm._load_json(bundle / 'calibration.json', 'calibration.json')
    check_calibration(calibration)
    return manifest, calibration


class BundleEngine(mtm.TorchEngine):
    """Builds the encoder from the bundle's own config.json, so serving never needs the Hugging Face cache."""

    def __init__(self, shim, bundle: Path, device=None):
        super().__init__(shim, device=device)
        self.bundle = Path(bundle)

    def _make_encoder(self, seed):
        if self.plan.config['encoder']['kind'] != 'hf':
            return super()._make_encoder(seed)
        os.environ.update(HF_HUB_OFFLINE='1', USE_HUB_KERNELS='NO')
        import torch
        from transformers import AutoConfig, AutoModel
        config = AutoConfig.from_pretrained(self.bundle, local_files_only=True)
        return AutoModel.from_config(config, dtype=torch.float32,
                                     attn_implementation=self.plan.config['encoder']['attention'])

    def peak_vram_mb(self):
        import torch
        return torch.cuda.max_memory_allocated() / 2 ** 20 if str(self.device).startswith('cuda') else None


def _discovery_units(inputs: Inputs, manifest: dict, bundle: Path) -> list:
    """Discovery sections tokenized with the bundle's tokenizer, in training order: [[unit, ...] per section]."""
    mv84 = Path(inputs.mv84_dir)
    sections, order = mtm._read_sections(mv84 / 'sections_compat.jsonl')
    used = set()
    with (mv84 / 'table_compat.jsonl').open(encoding='utf-8') as fh:
        for raw in fh:
            row = json.loads(raw)
            if row['use'] == 'main' and row['counts'] is True:
                used.add((row['doc'], row['section']))
    tokenizer = None
    if manifest['encoder']['kind'] == 'hf':
        import tokenizers
        tokenizer = tokenizers.Tokenizer.from_file(str(Path(bundle) / 'tokenizer.json'))
    return [mts._tokenize_checked(sections[k], manifest['encoder'], manifest['input'], tokenizer)
            for k in order if k in used]


def _max_diff(a: dict, b: dict) -> float:
    if any(a[h].shape != b[h].shape for h in HEADS):
        raise SystemExit('refused: prediction shapes differ')
    return max(float(np.abs(a[h] - b[h]).max()) for h in HEADS)


def verify_bundle(inputs: Inputs = PRODUCTION, *, out: Path = OUT, record_path: Path | None = RECORD,
                  engine_factory=BundleEngine, device=None) -> dict:
    out = Path(out)
    isolation = _start_step2(inputs, out, record_path)
    summary = _trained(out)
    bundle = out / 'bundle'
    manifest, calibration = load_bundle(bundle)
    if manifest['files']['model.safetensors'] != summary['model_sha256']:
        raise SystemExit('refused: the bundle does not hold the trained checkpoint')
    per_section = _discovery_units(inputs, manifest, bundle)
    units = [u for section in per_section for u in section]
    if _units_digest(units) != summary['reference_units_sha256']:
        raise SystemExit('refused: the bundle tokenizes the discovery sections differently from training')
    with np.load(out / 'checkpoint' / 'parity_reference.npz', allow_pickle=False) as held:
        reference = {h: held[h] for h in HEADS}
    shim = SimpleNamespace(
        config={'encoder': manifest['encoder'], 'input': manifest['input'],
                'training': {'dropout': manifest['dropout']}},
        active_heads=list(HEADS),
        head_classes={h: list(ROLE_CLASSES) if h == 'role' else list(mtm.MARK_CLASSES) for h in HEADS})
    engine = engine_factory(shim, bundle, device=device)
    passes, times, peak = [], [], None
    for repeat in range(2):  # two loads from disk: the first is timed, the second checks determinism
        net = engine.load(bundle / 'model.safetensors')
        if repeat == 0:
            for section in per_section[:LATENCY_WARMUP_SECTIONS]:
                engine.probabilities(net, section)
        collected = {h: [] for h in HEADS}
        for section in per_section:
            began = time.perf_counter()
            probs = engine.probabilities(net, section)  # ends by copying to the CPU, which waits for the GPU
            if repeat == 0:
                times.append(1000 * (time.perf_counter() - began))
            for h in HEADS:
                collected[h].extend(probs[h])
        passes.append(_join(collected))
        peak = engine.peak_vram_mb() if repeat == 0 else peak
        del net
        mtm._release_memory(engine)
    final, reports = summary['attempts'][-1], calibration['heads']
    agreement = [summary['train_agreement'][h] for h in HEADS]
    decisions = [apply_calibration(calibration, p) for p in passes]
    metrics = {
        **isolation['counts'], 'i9_violations': summary['i9_violations'], 'train_finite': final['finite'],
        'stalled_heads': len(final['stalled_heads']),
        'min_train_agreement': None if None in agreement else min(agreement),
        'role_delta_nll': reports['role']['delta_nll'],
        'max_mark_delta_nll': max(reports[m]['delta_nll'] for m in MARKS),
        'parity_max_abs_diff': _max_diff(passes[0], reference), 'reload_max_abs_diff': _max_diff(*passes),
        'decisions_identical_on_reload': decisions[0] == decisions[1],
        'role_accept_share_on_training_text': float(np.mean([r['role']['decision'] == 'accept' for r in decisions[0]])),
        'latency_mean_ms': float(np.mean(times)), 'latency_p50_ms': float(np.percentile(times, 50)),
        'latency_p95_ms': float(np.percentile(times, 95)), 'latency_max_ms': float(np.max(times)),
        'sections_timed': len(times), 'sentences': len(passes[0]['role']), 'peak_vram_mb': peak, 'card': engine.card,
    }
    result = {'row': ROW, 'disclaimer': DISCLAIMER, 'freeze_sha256': summary['freeze_sha256'],
              'bundle_sha256': manifest['bundle_sha256'], 'precision': engine.precision, 'lease': mts._gq_lease(),
              'cloud_spend_usd': 0.0, 'metrics': metrics, 'verdicts': evaluate_verdicts(metrics)}
    mtm._atomic_json(out / 'results.json', result)
    return result


# --- verdicts -----------------------------------------------------------------------------------------------------

def evaluate_verdicts(m: dict) -> dict:
    def is_int(key, want):
        return _int(m.get(key)) and m[key] == want

    def holds(key, test):
        return _num(m.get(key)) and test(m[key])
    isolated = (all(is_int(k, 0) for k in ('test_half_docs_overlap', 'mv33_docs_overlap', 'i9_violations'))
                and is_int('discovery_docs', EXPECTED_DISCOVERY_DOCS)
                and is_int('test_half_docs_checked', EXPECTED_TEST_HALF_DOCS))
    trained = (m.get('train_finite') is True and is_int('stalled_heads', 0)
               and holds('min_train_agreement', lambda x: x >= MIN_TRAIN_AGREEMENT))
    if not (_num(m.get('role_delta_nll')) and _num(m.get('max_mark_delta_nll'))):
        calibration = 'calibration_invalid'
    elif m['role_delta_nll'] < 0 and m['max_mark_delta_nll'] <= 0:
        calibration = 'calibration_improves'
    else:
        calibration = 'calibration_neutral_or_mixed'
    served = (all(holds(k, lambda x: 0 <= x <= PARITY_ATOL) for k in ('parity_max_abs_diff', 'reload_max_abs_diff'))
              and holds('latency_p95_ms', lambda x: 0 < x <= LATENCY_BAR_MS) and holds('peak_vram_mb', lambda x: x > 0)
              and isinstance(m.get('card'), str) and 'RTX 3090' in m['card'])
    ready = isolated and trained and served and calibration != 'calibration_invalid'
    return {
        'isolation_verdict': 'isolated' if isolated else 'isolation_violated',
        'training_verdict': 'trained_ok' if trained else 'training_failed',
        'calibration_verdict': calibration,
        'serve_verdict': 'serve_ready' if served else 'serve_not_ready',
        'production_bundle_verdict': 'production_bundle_ready' if ready else 'production_bundle_not_ready',
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=f'python -m experiments.{GATE}')
    sub = parser.add_subparsers(dest='command', required=True)
    commands = {'freeze': freeze, 'verify-freeze': verify_freeze, 'train': train, 'calibrate': calibrate,
                'export-bundle': export_bundle, 'verify-bundle': verify_bundle}
    for name in commands:
        p = sub.add_parser(name)
        p.add_argument('--out', type=Path, default=OUT)
        p.add_argument('--record', dest='record_path', type=Path, default=RECORD)
        if name == 'train':
            p.add_argument('--topup-dir', type=Path, default=None)
        if name in ('train', 'verify-bundle'):
            p.add_argument('--device', default=None)
    args = vars(parser.parse_args(argv))
    result = commands[args.pop('command')](PRODUCTION, **args)
    if 'attempts' in result:  # the per-epoch losses stay in train_summary.json
        result = {**result, 'attempts': [{k: v for k, v in a.items() if k != 'losses'} for a in result['attempts']]}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
