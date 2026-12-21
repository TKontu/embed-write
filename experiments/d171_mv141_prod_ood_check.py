"""MV-141 (D-171): public OOD-01 collapse check of the MV-135 production serve bundle.

Caller: its own command line, unwired by design in product code::

    python -m experiments.d171_mv141_prod_ood_check freeze | verify-freeze [--allow-step2]   (Step 1, CPU, strictly blind)
    python -m experiments.d171_mv141_prod_ood_check score                                    (Step 2, RTX 3090, once)
    python -m experiments.d171_mv141_prod_ood_check evaluate                                 (Step 2, CPU, once)

Step 1 pins all code, upstream records, bundle manifest/files, public label table, and isolation
(0 overlap with locked ``test_half`` and 0 overlap with MV-135's 24 discovery training documents)
without loading model weights or running inference on real public text.

Step 2 (only after independent D-034 review and merge of Step 1) scores the frozen MV-135
production serve bundle once on OOD-01's 40 public documents (3,360 sentences, 2,283 agreed roles)
via the exact serve path (``d159_mv135_production.load_bundle`` + ``BundleEngine``) and applies
D-171's exhaustive verdict rules.

LLM-built and provisional: no person judged a sentence, not a gate pass, changes no flag, gate,
or default. ``test_half`` is completely untouched (document ids checked only).
Memory: ``score`` loads one checkpoint and streams one public unit at a time; ``evaluate`` holds
3,360 sentence predictions and labels in RAM.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from experiments import d112_confidence_triage_discovery as mv89
from experiments import d116_public_ood_eval as d116
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d119_mv126_topup_effect as t126
from experiments import d159_mv135_production as prod
from experiments import d159_mv135_retrain as mv135
from experiments import move_tagger_multi as mtm
from experiments import move_tagger_serve as mts

ROW = 'MV-141'
GATE = 'd171_mv141_prod_ood_check'
REPO = Path(__file__).resolve().parents[1]

DRAWS = 2000
SEED = 141001

EXPECTED_BUNDLE_SHA256 = '0ac18493de0589100b3ffea8b30e9424ccc74eea4a8e65e337c671c47910454c'
EXPECTED_ROLE_TAU = 0.7301686230853879
EXPECTED_ROLE_TEMP = 1.7187544612595582

ROLE_CLASSES = tuple(mv122.ROLE_CLASSES)
MARKS = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
    'states_own_conclusion',
)
HEADS = ('role', *MARKS)

EXPECTED_PUBLIC_DOCS = 40
EXPECTED_PUBLIC_SENTENCES = 3360
EXPECTED_PUBLIC_AGREED_ROLES = 2283
EXPECTED_TEST_HALF_DOCS = mv122.EXPECTED_TEST_HALF_DOCS
EXPECTED_DISCOVERY_DOCS = mv122.EXPECTED_DISCOVERY_DOCS

# D-171 exhaustive verdict thresholds
COLLAPSE_ROLE_KAPPA = 0.55
COLLAPSE_MARK_F1 = 0.25
COLLAPSE_ERROR_ACCEPTED = 0.20

CLEAR_ROLE_KAPPA = 0.65
CLEAR_OWN_CONCLUSION_F1 = 0.75
CLEAR_MARK_F1 = 0.25
CLEAR_ERROR_ACCEPTED = 0.13

COLLAPSED = 'collapsed_on_public'
NO_COLLAPSE = 'no_collapse_detected'
BORDERLINE = 'borderline_public_check'

LEADS_TO = {
    COLLAPSED: 'do not rebuild PR #1655 (MV-123) on this checkpoint; retrain with a new seed/recipe',
    NO_COLLAPSE: (
        'checkpoint is cleared for rebuilding MV-123 (PR #1655) step 1 freeze '
        '(still never running test_half without operator authorization)'
    ),
    BORDERLINE: 'report exact per-head figures before rebuilding PR #1655',
}

STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'predictions.npz', 'score_meta.json', 'results.json'})

UPSTREAM_RECORDS = (
    'mv135-production-results-r313.md',
    'mv135-retrain-results-r313.md',
    'mv138-role-cutoff-public-results-r313.md',
    'mv134-relabel-results-r313.md',
)

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-171): the reference is two local language models agreeing '
    '(MV-134 public OOD-01 table). No person judged a sentence, it is not a gate pass, it changes no '
    'flag, gate, or default, and test_half is completely untouched.'
)

LIMITS = [
    'LLM-built and provisional: both training labels and the public OOD-01 reference are two local '
    'language models agreeing; no person judged a sentence.',
    'Not a gate pass and changes no flag, gate, or default; unwired by design in product code.',
    'Public OOD-01 text only (30 arXiv papers and 10 Gutenberg books; 10 books give wide book-stratum intervals).',
    'Locked private test_half was never opened; only its 29 document ids were compared for zero overlap.',
    'Passing no_collapse_detected rules out gross OOD collapse on public text; it does not estimate '
    'quality on private test_half (which belongs to MV-123 under operator authorization).',
]

# Static reference figures from docs/discovery/mv135-retrain-results-r313.md and
# docs/discovery/mv138-role-cutoff-public-results-r313.md (stored, never refitted).
MV135_REFERENCE = {
    'source_records': [
        'docs/discovery/mv135-retrain-results-r313.md',
        'docs/discovery/mv138-role-cutoff-public-results-r313.md',
    ],
    'normal_fold_models_count': 13,
    'collapsed_fold_models_count': 2,
    'normal_fold_models_public': {
        'calibrated_error_accepted_range': [0.0703, 0.0854],
        'coverage_agreed_range': [0.4555, 0.5169],
        'error_without_cutoff_range': [0.2304, 0.2646],
        'role_kappa_range': [0.6869, 0.7277],
        'states_own_conclusion_kappa_range': [0.7966, 0.8334],
    },
    'collapsed_fold_models_public': {
        'fold0_seed84001': {
            'calibrated_error_accepted': 0.6402,
            'coverage_agreed': 0.2155,
            'error_without_cutoff': 0.7464,
            'role_kappa': 0.1217,
            'quantified_kappa': 0.3042,
        },
        'fold2_seed84003': {
            'calibrated_error_accepted': 0.3772,
            'coverage_agreed': 0.3228,
            'error_without_cutoff': 0.5642,
            'role_kappa': 0.3325,
            'comparative_or_contrastive_kappa': 0.2440,
            'cites_source_kappa': 0.2909,
            'causal_or_explanatory_kappa': 0.3867,
            'evaluative_kappa': 0.4583,
            'quantified_kappa': 0.4654,
            'states_own_conclusion_kappa': 0.6053,
        },
    },
    'all_15_models_pooled_public': {
        'calibrated_error_accepted_mean': 0.1339,
        'calibrated_error_accepted_ci95': [0.1192, 0.1493],
        'coverage_agreed_mean': 0.4626,
        'role_kappa_15model_ensemble': 0.7219,
        'states_own_conclusion_kappa_15model_ensemble': 0.8339,
        'states_own_conclusion_kappa_single_mean_at_threshold': 0.8002,
    },
}


class At(NamedTuple):
    """All input and output locations for MV-141. Only ``out`` is ever written."""
    out: Path
    bundle_dir: Path
    table_public: Path
    ood_dir: Path
    mv40_freeze: Path
    discovery_table: Path
    docs_dir: Path
    repo: Path
    expected_bundle_sha256: str | None = EXPECTED_BUNDLE_SHA256
    expected_test_half_docs: int = EXPECTED_TEST_HALF_DOCS
    expected_discovery_docs: int = EXPECTED_DISCOVERY_DOCS
    expected_public_docs: int = EXPECTED_PUBLIC_DOCS
    expected_public_sentences: int = EXPECTED_PUBLIC_SENTENCES


PRODUCTION = At(
    out=mv122.MOVES / 'mv141-r313',
    bundle_dir=mv122.MOVES / 'mv135p-r313' / 'bundle',
    table_public=mv122.MOVES / 'mv134-r313' / 'table-public.jsonl',
    ood_dir=d116.DEFAULT_OUT,
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    discovery_table=mv122.MOVES / 'mv135p-r313' / 'inputs' / 'table.jsonl',
    docs_dir=REPO / 'docs' / 'discovery',
    repo=REPO,
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(x: object) -> bool:
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x))


def _finite_or_none(x: float | None) -> float | None:
    if x is None or not _is_finite_num(x):
        return None
    return float(x)


def _ci_or_none(ci: dict, draws: int) -> list[float] | None:
    if ci.get('n_valid_draws') != draws:
        return None
    lo, hi = ci.get('lo'), ci.get('hi')
    if not (_is_finite_num(lo) and _is_finite_num(hi)):
        return None
    return [float(lo), float(hi)]


# --- Pure D-171 verdict function ----------------------------------------------------------------------------------

def evaluate_verdict(
    *,
    role_kappa: float | None,
    mark_f1s: dict[str, float | None],
    calibrated_error_accepted: float | None,
    n_accepted_agreed: int,
) -> dict:
    """Pure deterministic D-171 verdict function.

    1. ``collapsed_on_public`` if ``role_kappa < 0.55`` OR any of the 8 mark heads has ``f1 < 0.25``
       OR ``calibrated_error_accepted >= 0.20`` (or any required metric is non-finite / missing, or
       ``n_accepted_agreed <= 0``).
    2. ``no_collapse_detected`` if ``role_kappa >= 0.65`` AND ``states_own_conclusion`` F1 ``>= 0.75``
       AND all 8 mark heads have ``f1 >= 0.25`` AND ``calibrated_error_accepted <= 0.13``.
    3. ``borderline_public_check`` otherwise.
    """
    collapse_reasons: list[str] = []

    if not _is_finite_num(role_kappa):
        collapse_reasons.append('role_kappa is non-finite or missing')
    elif float(role_kappa) < COLLAPSE_ROLE_KAPPA:
        collapse_reasons.append(f'role_kappa {float(role_kappa):.6f} < {COLLAPSE_ROLE_KAPPA}')

    if not isinstance(mark_f1s, dict):
        collapse_reasons.append('mark_f1s is not a dict')
    else:
        for mark in MARKS:
            val = mark_f1s.get(mark)
            if not _is_finite_num(val):
                collapse_reasons.append(f'mark {mark} f1 is non-finite or missing')
            elif float(val) < COLLAPSE_MARK_F1:
                collapse_reasons.append(f'mark {mark} f1 {float(val):.6f} < {COLLAPSE_MARK_F1}')

    if isinstance(n_accepted_agreed, bool) or not isinstance(n_accepted_agreed, int) or n_accepted_agreed <= 0:
        collapse_reasons.append(f'n_accepted_agreed {n_accepted_agreed!r} <= 0')
    if not _is_finite_num(calibrated_error_accepted):
        collapse_reasons.append('calibrated_error_accepted is non-finite or missing')
    elif float(calibrated_error_accepted) >= COLLAPSE_ERROR_ACCEPTED:
        collapse_reasons.append(
            f'calibrated_error_accepted {float(calibrated_error_accepted):.6f} >= {COLLAPSE_ERROR_ACCEPTED}'
        )

    if collapse_reasons:
        return {'verdict': COLLAPSED, 'leads_to': LEADS_TO[COLLAPSED], 'reasons': collapse_reasons}

    rk = float(role_kappa)
    err = float(calibrated_error_accepted)
    own_f1 = float(mark_f1s['states_own_conclusion'])
    all_marks_ok = all(float(mark_f1s[m]) >= CLEAR_MARK_F1 for m in MARKS)

    borderline_reasons: list[str] = []
    if rk < CLEAR_ROLE_KAPPA:
        borderline_reasons.append(f'role_kappa {rk:.6f} < {CLEAR_ROLE_KAPPA}')
    if own_f1 < CLEAR_OWN_CONCLUSION_F1:
        borderline_reasons.append(f'states_own_conclusion f1 {own_f1:.6f} < {CLEAR_OWN_CONCLUSION_F1}')
    if err > CLEAR_ERROR_ACCEPTED:
        borderline_reasons.append(f'calibrated_error_accepted {err:.6f} > {CLEAR_ERROR_ACCEPTED}')

    if not borderline_reasons and all_marks_ok:
        return {
            'verdict': NO_COLLAPSE,
            'leads_to': LEADS_TO[NO_COLLAPSE],
            'reasons': [
                f'role_kappa {rk:.6f} >= {CLEAR_ROLE_KAPPA}',
                f'states_own_conclusion f1 {own_f1:.6f} >= {CLEAR_OWN_CONCLUSION_F1}',
                f'all {len(MARKS)} marks f1 >= {CLEAR_MARK_F1}',
                f'calibrated_error_accepted {err:.6f} <= {CLEAR_ERROR_ACCEPTED}',
            ],
        }

    return {'verdict': BORDERLINE, 'leads_to': LEADS_TO[BORDERLINE], 'reasons': borderline_reasons}


# --- Isolation, code & upstream hashing ---------------------------------------------------------------------------

def check_isolation(at: At) -> dict:
    """Check document-id isolation only (never reads sentence text or labels).

    Confirms 0 overlap between public OOD-01 docs and locked ``test_half`` docs, and 0 overlap
    between public OOD-01 docs and MV-135's 24 discovery training docs.
    """
    if not Path(at.mv40_freeze).is_file():
        raise _refuse('mv40 freeze.json is missing')
    if not Path(at.discovery_table).is_file():
        raise _refuse('MV-135 discovery table is missing')
    if not Path(at.table_public).is_file():
        raise _refuse('MV-134 table-public.jsonl is missing')

    mv40 = mtm._load_json(Path(at.mv40_freeze), 'mv40/freeze.json')
    test_docs = {s['section'][0] for s in mv40['test']['order']}
    if len(test_docs) != at.expected_test_half_docs:
        raise _refuse(
            f'expected {at.expected_test_half_docs} locked test_half docs, found {len(test_docs)}'
        )

    discovery_docs: set[str] = set()
    with Path(at.discovery_table).open(encoding='utf-8') as fh:
        for raw in fh:
            if raw.strip():
                discovery_docs.add(json.loads(raw)['doc'])
    if len(discovery_docs) != at.expected_discovery_docs:
        raise _refuse(
            f'expected {at.expected_discovery_docs} discovery docs, found {len(discovery_docs)}'
        )

    public_docs: set[str] = set()
    n_public_rows = 0
    with Path(at.table_public).open(encoding='utf-8') as fh:
        for raw in fh:
            if raw.strip():
                public_docs.add(json.loads(raw)['doc'])
                n_public_rows += 1
    if len(public_docs) != at.expected_public_docs:
        raise _refuse(f'expected {at.expected_public_docs} public docs, found {len(public_docs)}')
    if n_public_rows != at.expected_public_sentences:
        raise _refuse(
            f'expected {at.expected_public_sentences} public sentences, found {n_public_rows}'
        )

    th_overlap = len(public_docs & test_docs)
    if th_overlap > 0:
        raise _refuse(f'public docs overlap with locked test_half ({th_overlap} doc(s))')
    disc_overlap = len(public_docs & discovery_docs)
    if disc_overlap > 0:
        raise _refuse(f'public docs overlap with MV-135 discovery training docs ({disc_overlap} doc(s))')
    disc_th_overlap = len(discovery_docs & test_docs)
    if disc_th_overlap > 0:
        raise _refuse(f'discovery docs overlap with locked test_half ({disc_th_overlap} doc(s))')

    return {
        'public_docs': len(public_docs),
        'public_sentences': n_public_rows,
        'test_half_docs_checked': len(test_docs),
        'discovery_docs_checked': len(discovery_docs),
        'test_half_overlap': 0,
        'discovery_overlap': 0,
        'discovery_test_half_overlap': 0,
    }


def code_hashes(repo: Path = REPO) -> dict[str, str]:
    """SHA-256 of every tracked repository Python file loaded by importing this module."""
    files = t126.code_files(Path(repo), f'experiments/{GATE}.py')
    return {rel: mtm._sha256_file(Path(repo) / rel) for rel in files}


def _upstream_hashes(at: At) -> tuple[dict, prod.Bundle]:
    """Verify upstream records and private inputs exist, validate the bundle manifest/files by hash
    (without loading model weights), and return ``(hashes_dict, bundle)``."""
    records_sha: dict[str, str] = {}
    for name in UPSTREAM_RECORDS:
        p = Path(at.docs_dir) / name
        if not p.is_file():
            raise _refuse(f'upstream record missing: {name}')
        records_sha[name] = mtm._sha256_file(p)

    bundle = prod.load_bundle(Path(at.bundle_dir))
    if at.expected_bundle_sha256 is not None and bundle.manifest['bundle_sha256'] != at.expected_bundle_sha256:
        raise _refuse(
            f'bundle_sha256 mismatch: got {bundle.manifest["bundle_sha256"]}, '
            f'expected {at.expected_bundle_sha256}'
        )
    if tuple(bundle.manifest['heads']) != HEADS:
        raise _refuse(f'unexpected bundle heads: {bundle.manifest["heads"]}')

    private_paths = {
        'mv135p/bundle/bundle_manifest.json': Path(at.bundle_dir) / 'bundle_manifest.json',
        'mv135p/bundle/calibration.json': Path(at.bundle_dir) / 'calibration.json',
        'mv135p/bundle/model.safetensors': Path(at.bundle_dir) / 'model.safetensors',
        'mv135p/inputs/table.jsonl': Path(at.discovery_table),
        'mv134/table-public.jsonl': Path(at.table_public),
        'mv40/freeze.json': Path(at.mv40_freeze),
        'ood01/eval_plan.json': Path(at.ood_dir) / 'eval_plan.json',
        'ood01/sections.jsonl': Path(at.ood_dir) / 'sections.jsonl',
    }
    private_sha: dict[str, str] = {}
    for key, path in private_paths.items():
        if not path.is_file():
            raise _refuse(f'required private input missing: {key}')
        private_sha[key] = mtm._sha256_file(path)

    return {'upstream_records': records_sha, 'private_inputs': private_sha}, bundle


def step2_commands() -> dict[str, str]:
    """Exact Step 2 commands under gpuqueue leases (D-069, D-081)."""
    def cmd(stage: str, *, gpu: bool, cpus: int, est: str) -> str:
        gpu_flag = '-c gpu.3090:1 ' if gpu else ''
        hf_env = 'HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO ' if gpu else ''
        py = mv122.TRAIN_PYTHON if gpu else mv122.GATE_PYTHON
        return (
            f'/work/gpuqueue/bin/gq run {gpu_flag}-c cpu:{cpus} -e {est} '
            f'-n "embed-write MV-141 {stage}" -- env PYTHONPATH=. '
            f'OPENBLAS_NUM_THREADS={cpus} OMP_NUM_THREADS={cpus} MKL_NUM_THREADS={cpus} '
            f'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'{hf_env}{py} -m experiments.{GATE} {stage}'
        )

    return {
        'verify_freeze': cmd('verify-freeze', gpu=False, cpus=1, est='3m'),
        'score': cmd('score', gpu=True, cpus=2, est='15m'),
        'evaluate': cmd('evaluate', gpu=False, cpus=2, est='10m'),
    }


def _freeze_body(at: At) -> dict:
    """Build the deterministic freeze payload without loading model weights or scoring text."""
    isolation = check_isolation(at)
    upstream, bundle = _upstream_hashes(at)
    cal = bundle.calibration
    return json.loads(json.dumps({
        'row': ROW,
        'gate': GATE,
        'decision': 'D-171',
        'provisional': True,
        'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER,
        'limits': LIMITS,
        'blind_counters': {
            'step2_run': False,
            'model_weights_loaded': False,
            'public_inference_run': False,
            'gpu_used': False,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
        },
        'bundle_sha256': bundle.manifest['bundle_sha256'],
        'bundle_schema': bundle.manifest['schema'],
        'bundle_seed': bundle.manifest['seed'],
        'heads': list(HEADS),
        'marks': list(MARKS),
        'role_classes': list(ROLE_CLASSES),
        'frozen_calibration': {
            'role_accept_tau': cal['role_accept_tau'],
            'role_temperature': cal['temperatures']['role'],
            'temperatures': cal['temperatures'],
            'mark_thresholds': cal['mark_thresholds'],
        },
        'bootstrap': {'unit': 'whole_document', 'draws': DRAWS, 'seed': SEED, 'interval': [0.025, 0.975]},
        'verdict_rules': {
            'order': [COLLAPSED, NO_COLLAPSE, BORDERLINE],
            COLLAPSED: (
                f'role_kappa < {COLLAPSE_ROLE_KAPPA} OR any of the 8 mark heads f1 < {COLLAPSE_MARK_F1} '
                f'OR calibrated_error_accepted >= {COLLAPSE_ERROR_ACCEPTED} '
                '(or any required metric non-finite / missing, or 0 accepted roles)'
            ),
            NO_COLLAPSE: (
                f'role_kappa >= {CLEAR_ROLE_KAPPA} AND states_own_conclusion f1 >= {CLEAR_OWN_CONCLUSION_F1} '
                f'AND all 8 mark heads f1 >= {CLEAR_MARK_F1} '
                f'AND calibrated_error_accepted <= {CLEAR_ERROR_ACCEPTED}'
            ),
            BORDERLINE: 'otherwise',
            'leads_to': LEADS_TO,
        },
        'isolation': isolation,
        'mv135_reference': MV135_REFERENCE,
        'step2_commands': step2_commands(),
        'code_sha256': code_hashes(at.repo),
        'upstream_sha256': upstream,
    }, allow_nan=False))


def freeze(at: At = PRODUCTION) -> dict:
    """Write private ``freeze.json`` atomically. Idempotent on identical state; refuses drift."""
    out = Path(at.out)
    body = _freeze_body(at)
    freeze_path = out / 'freeze.json'
    if out.exists():
        existing = {p.name for p in out.iterdir()}
        unexpected = existing - {'freeze.json'}
        if unexpected:
            raise _refuse(f'unexpected file(s) already in {out}: {sorted(unexpected)}')
        if freeze_path.is_file():
            stored = mtm._load_json(freeze_path, 'freeze.json')
            if stored != body:
                raise _refuse('existing freeze.json differs from current state')
            return {
                'ok': True,
                'freeze_sha256': mtm._sha256_file(freeze_path),
                'bundle_sha256': body['bundle_sha256'],
                'files': ['freeze.json'],
                'isolation': body['isolation'],
            }
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(freeze_path, body)
    return {
        'ok': True,
        'freeze_sha256': mtm._sha256_file(freeze_path),
        'bundle_sha256': body['bundle_sha256'],
        'files': sorted(p.name for p in out.iterdir()),
        'isolation': body['isolation'],
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Recompute all hashes and isolation checks; fail closed on any drift or unexpected files."""
    out = Path(at.out)
    freeze_path = out / 'freeze.json'
    if not freeze_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else frozenset({'freeze.json'})
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(freeze_path, 'freeze.json')
    current = _freeze_body(at)
    if stored != current:
        diffs = [k for k in sorted(set(stored) | set(current)) if stored.get(k) != current.get(k)]
        raise _refuse(f'freeze.json drift detected in section(s): {diffs}')

    return {
        'ok': True,
        'freeze_sha256': mtm._sha256_file(freeze_path),
        'bundle_sha256': stored['bundle_sha256'],
        'files': files,
        'code_files': len(stored['code_sha256']),
        'upstream_files': (
            len(stored['upstream_sha256']['upstream_records'])
            + len(stored['upstream_sha256']['private_inputs'])
        ),
        'isolation': stored['isolation'],
    }


# --- Step 2: score (GPU, RTX 3090) --------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding='utf-8') as fh:
        for raw in fh:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def _bundle_tokenizer(manifest: dict, bundle_dir: Path):
    if manifest['encoder']['kind'] != 'hf':
        return None
    import tokenizers
    return tokenizers.Tokenizer.from_file(str(Path(bundle_dir) / 'tokenizer.json'))


def score(at: At = PRODUCTION, *, engine_factory=mv122.BundleEngine, device=None) -> dict:
    """Step 2 ONLY: score the frozen MV-135 serve bundle once on OOD-01's public sentences."""
    vf = verify_freeze(at, allow_step2=True)
    out = Path(at.out)
    npz_path = out / 'predictions.npz'
    meta_path = out / 'score_meta.json'
    if npz_path.exists() or meta_path.exists():
        raise _refuse('predictions.npz or score_meta.json already exists')

    isolation = check_isolation(at)
    bundle = prod.load_bundle(Path(at.bundle_dir))
    manifest = bundle.manifest
    if manifest['bundle_sha256'] != vf['bundle_sha256']:
        raise _refuse('bundle_sha256 differs from freeze')

    shim = SimpleNamespace(
        config={
            'encoder': manifest['encoder'],
            'input': manifest['input'],
            'training': {'dropout': manifest['dropout']},
        },
        active_heads=list(HEADS),
        head_classes={h: (list(ROLE_CLASSES) if h == 'role' else list(mtm.MARK_CLASSES)) for h in HEADS},
    )

    tokenizer = _bundle_tokenizer(manifest, Path(at.bundle_dir))
    units, index, keys = t126.public_units(Path(at.ood_dir), shim.config, tokenizer)

    table_rows = _read_jsonl(Path(at.table_public))
    table_keys = [(r['doc'], r['section'], int(r['sentence'])) for r in table_rows]
    if keys != table_keys:
        raise _refuse('public unit keys do not align with table-public.jsonl')

    engine = engine_factory(shim, Path(at.bundle_dir), device=device)
    net = engine.load(Path(at.bundle_dir) / 'model.safetensors')
    collected: dict[str, list[np.ndarray]] = {h: [] for h in HEADS}
    unit_times_ms: list[float] = []
    t0 = time.perf_counter()
    try:
        for unit in units:
            u0 = time.perf_counter()
            probs = engine.probabilities(net, [unit])
            unit_times_ms.append(1000.0 * (time.perf_counter() - u0))
            for h in HEADS:
                collected[h].extend(probs[h])
        total_s = time.perf_counter() - t0
        peak_vram = engine.peak_vram_mb()
    finally:
        del net
        mtm._release_memory(engine)

    arrays: dict[str, np.ndarray] = {}
    for h in HEADS:
        full = np.concatenate(collected[h], axis=0).astype(np.float32, copy=False)
        sliced = full[index]
        n_classes = len(ROLE_CLASSES) if h == 'role' else 2
        if sliced.shape != (len(table_keys), n_classes):
            raise _refuse(f'unexpected prediction shape for {h}: {sliced.shape}')
        if not np.isfinite(sliced).all():
            raise _refuse(f'non-finite predictions produced for head {h}')
        if (sliced < -1e-6).any() or not np.allclose(sliced.sum(axis=1), 1.0, atol=1e-3):
            raise _refuse(f'invalid probability simplex for head {h}')
        arrays[h] = sliced

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out, prefix='.predictions.', suffix='.npz', delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        np.savez_compressed(tmp_path, **arrays)
        os.replace(tmp_path, npz_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    meta = {
        'row': ROW,
        'gate': GATE,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'bundle_sha256': vf['bundle_sha256'],
        'predictions_sha256': mtm._sha256_file(npz_path),
        'public_keys_sha256': mtm._sha256_obj([list(k) for k in table_keys]),
        'n_sentences': len(table_keys),
        'n_documents': isolation['public_docs'],
        'heads': list(HEADS),
        'units_timed': len(unit_times_ms),
        'latency_total_s': round(total_s, 4),
        'latency_mean_ms': float(np.mean(unit_times_ms)),
        'latency_p50_ms': float(np.percentile(unit_times_ms, 50)),
        'latency_p95_ms': float(np.percentile(unit_times_ms, 95)),
        'latency_max_ms': float(np.max(unit_times_ms)),
        'peak_vram_mb': float(peak_vram) if peak_vram is not None else None,
        'precision': getattr(engine, 'precision', None),
        'card': getattr(engine, 'card', None),
        'device': str(getattr(engine, 'device', device)),
        'isolation': isolation,
        'lease': mts._gq_lease(),
        'cloud_spend_usd': 0.0,
    }
    mtm._atomic_json(meta_path, meta)
    return meta


# --- Step 2: evaluate (CPU) ---------------------------------------------------------------------------------------

def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float('nan')
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    denom = 2 * tp + fp + fn
    if denom == 0:
        return float('nan')
    return float(2 * tp / denom)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    if len(y_true) == 0:
        return float('nan')
    f1s = []
    for c in range(n_classes):
        support = int((y_true == c).sum())
        if support == 0:
            continue
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
    if not f1s:
        return float('nan')
    return float(np.mean(f1s))


def _calibrated_probs(probs: np.ndarray, temperature: float) -> np.ndarray:
    checked = mv89._validate_seed_probs(probs[np.newaxis, ...], num_seeds=1, num_classes=probs.shape[1])
    return mv89.apply_temperature(checked[0], temperature)


def _role_block(
    docs: np.ndarray,
    truth: np.ndarray,
    pred: np.ndarray,
    accepted: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict:
    agreed = truth >= 0
    ag_docs = docs[agreed].tolist()
    ag_true = truth[agreed]
    ag_pred = pred[agreed]
    ag_acc = accepted[agreed]
    n_classes = len(ROLE_CLASSES)

    def _kappa_fn(idx: np.ndarray) -> float:
        return d116._cohen_kappa(ag_true[idx], ag_pred[idx], n_classes)

    def _mf1_fn(idx: np.ndarray) -> float:
        return _macro_f1(ag_true[idx], ag_pred[idx], n_classes)

    def _err_acc_fn(idx: np.ndarray) -> float:
        sel = ag_acc[idx]
        n = int(sel.sum())
        if n == 0:
            return float('nan')
        return float((ag_pred[idx][sel] != ag_true[idx][sel]).mean())

    def _cov_ag_fn(idx: np.ndarray) -> float:
        return float(ag_acc[idx].mean()) if len(idx) else float('nan')

    def _cov_all_fn(idx: np.ndarray) -> float:
        return float(accepted[idx].mean()) if len(idx) else float('nan')

    full_ag = np.arange(len(ag_true))
    full_all = np.arange(len(accepted))

    kappa = _kappa_fn(full_ag)
    macro_f1 = _mf1_fn(full_ag)
    err_acc = _err_acc_fn(full_ag)
    cov_ag = _cov_ag_fn(full_ag)
    cov_all = _cov_all_fn(full_all)
    err_all = float((ag_pred != ag_true).mean()) if len(ag_true) else float('nan')

    kappa_ci = d116._cluster_bootstrap_ci(ag_docs, _kappa_fn, draws=draws, seed=seed)
    mf1_ci = d116._cluster_bootstrap_ci(ag_docs, _mf1_fn, draws=draws, seed=seed)
    err_ci = d116._cluster_bootstrap_ci(ag_docs, _err_acc_fn, draws=draws, seed=seed)
    cov_ag_ci = d116._cluster_bootstrap_ci(ag_docs, _cov_ag_fn, draws=draws, seed=seed)
    cov_all_ci = d116._cluster_bootstrap_ci(docs.tolist(), _cov_all_fn, draws=draws, seed=seed)

    return {
        'n_sentences': int(len(truth)),
        'n_documents': int(len(set(docs.tolist()))),
        'n_agreed_roles': int(agreed.sum()),
        'n_accepted_agreed': int(ag_acc.sum()),
        'n_accepted_all': int(accepted.sum()),
        'kappa': _finite_or_none(kappa),
        'kappa_ci95': _ci_or_none(kappa_ci, draws),
        'kappa_finite_draws': int(kappa_ci['n_valid_draws']),
        'macro_f1': _finite_or_none(macro_f1),
        'macro_f1_ci95': _ci_or_none(mf1_ci, draws),
        'macro_f1_finite_draws': int(mf1_ci['n_valid_draws']),
        'calibrated_error_accepted': _finite_or_none(err_acc),
        'calibrated_error_accepted_ci95': _ci_or_none(err_ci, draws),
        'calibrated_error_accepted_finite_draws': int(err_ci['n_valid_draws']),
        'coverage_agreed': _finite_or_none(cov_ag),
        'coverage_agreed_ci95': _ci_or_none(cov_ag_ci, draws),
        'coverage_all': _finite_or_none(cov_all),
        'coverage_all_ci95': _ci_or_none(cov_all_ci, draws),
        'error_without_cutoff': _finite_or_none(err_all),
    }


def _mark_block(
    docs: np.ndarray,
    truth: np.ndarray,
    pred_yes: np.ndarray,
    *,
    temperature: float,
    threshold: float,
    draws: int,
    seed: int,
    with_ci: bool = True,
) -> dict:
    agreed = truth >= 0
    ag_docs = docs[agreed].tolist()
    ag_true = truth[agreed]
    ag_pred = pred_yes[agreed].astype(np.int64)
    full = np.arange(len(ag_true))

    f1 = _binary_f1(ag_true, ag_pred)
    kappa = d116._cohen_kappa(ag_true, ag_pred, 2)

    out = {
        'n_agreed': int(agreed.sum()),
        'n_positive': int((ag_true == 1).sum()),
        'n_predicted_positive': int((ag_pred == 1).sum()),
        'temperature': float(temperature),
        'threshold': float(threshold),
        'f1': _finite_or_none(f1),
        'kappa': _finite_or_none(kappa),
    }
    if with_ci:
        f1_ci = d116._cluster_bootstrap_ci(
            ag_docs, lambda idx: _binary_f1(ag_true[idx], ag_pred[idx]), draws=draws, seed=seed
        )
        k_ci = d116._cluster_bootstrap_ci(
            ag_docs, lambda idx: d116._cohen_kappa(ag_true[idx], ag_pred[idx], 2), draws=draws, seed=seed
        )
        out['f1_ci95'] = _ci_or_none(f1_ci, draws)
        out['f1_finite_draws'] = int(f1_ci['n_valid_draws'])
        out['kappa_ci95'] = _ci_or_none(k_ci, draws)
        out['kappa_finite_draws'] = int(k_ci['n_valid_draws'])
    return out


def _per_role_breakdown(truth: np.ndarray, pred: np.ndarray, accepted: np.ndarray) -> dict:
    agreed = truth >= 0
    ag_true = truth[agreed]
    ag_pred = pred[agreed]
    ag_acc = accepted[agreed]
    out = {}
    for k, role in enumerate(ROLE_CLASSES):
        is_true = (ag_true == k).astype(np.int64)
        is_pred = (ag_pred == k).astype(np.int64)
        shown_as = ag_acc & (ag_pred == k)
        agreed_as = ag_true == k
        acc_agreed_as = ag_acc & agreed_as
        out[role] = {
            'n_agreed': int(agreed_as.sum()),
            'n_shown_as': int(shown_as.sum()),
            'n_accepted_agreed_as': int(acc_agreed_as.sum()),
            'f1': _finite_or_none(_binary_f1(is_true, is_pred)),
            'kappa_ovr': _finite_or_none(d116._cohen_kappa(is_true, is_pred, 2)),
            'error_when_shown_as': _finite_or_none(
                float((ag_pred[shown_as] != ag_true[shown_as]).mean()) if shown_as.any() else None
            ),
            'error_when_agreed_as': _finite_or_none(
                float((ag_pred[acc_agreed_as] != ag_true[acc_agreed_as]).mean()) if acc_agreed_as.any() else None
            ),
            'coverage_when_agreed_as': _finite_or_none(
                float(ag_acc[agreed_as].mean()) if agreed_as.any() else None
            ),
        }
    return out


def evaluate(at: At = PRODUCTION, *, draws: int = DRAWS, seed: int = SEED) -> dict:
    """Step 2 ONLY: evaluate raw public predictions against MV-134's public table and emit D-171 verdict."""
    vf = verify_freeze(at, allow_step2=True)
    out = Path(at.out)
    results_path = out / 'results.json'
    if results_path.exists():
        raise _refuse('results.json already exists')
    npz_path = out / 'predictions.npz'
    meta_path = out / 'score_meta.json'
    if not npz_path.is_file() or not meta_path.is_file():
        raise _refuse('predictions.npz or score_meta.json is missing; run score first')

    meta = mtm._load_json(meta_path, 'score_meta.json')
    if meta.get('freeze_sha256') != vf['freeze_sha256']:
        raise _refuse('score_meta.json freeze_sha256 differs from current freeze')
    if meta.get('bundle_sha256') != vf['bundle_sha256']:
        raise _refuse('score_meta.json bundle_sha256 differs from current freeze')
    if mtm._sha256_file(npz_path) != meta.get('predictions_sha256'):
        raise _refuse('predictions.npz sha256 differs from score_meta.json')

    isolation = check_isolation(at)
    bundle = prod.load_bundle(Path(at.bundle_dir))
    cal = bundle.calibration
    freeze_obj = mtm._load_json(out / 'freeze.json', 'freeze.json')
    if cal['role_accept_tau'] != freeze_obj['frozen_calibration']['role_accept_tau']:
        raise _refuse('bundle role_accept_tau differs from freeze')
    if cal['temperatures'] != freeze_obj['frozen_calibration']['temperatures']:
        raise _refuse('bundle temperatures differ from freeze')
    if cal['mark_thresholds'] != freeze_obj['frozen_calibration']['mark_thresholds']:
        raise _refuse('bundle mark_thresholds differ from freeze')

    rows = _read_jsonl(Path(at.table_public))
    table_keys = [[r['doc'], r['section'], int(r['sentence'])] for r in rows]
    if mtm._sha256_obj(table_keys) != meta.get('public_keys_sha256'):
        raise _refuse('table-public.jsonl keys differ from score_meta.json')

    docs = np.array([r['doc'] for r in rows])
    sources = np.array([r['source'] for r in rows])
    truth_role = mv135._codes(rows, 'role')
    truth_marks = {m: mv135._codes(rows, m) for m in MARKS}

    with np.load(npz_path, allow_pickle=False) as held:
        preds = {h: held[h] for h in HEADS if h in held.files}
    if set(preds) != set(HEADS):
        raise _refuse(f'predictions.npz missing head(s): {sorted(set(HEADS) - set(preds))}')

    role_temp = float(cal['temperatures']['role'])
    role_tau = float(cal['role_accept_tau'])
    role_cal = _calibrated_probs(preds['role'], role_temp)
    role_pred = role_cal.argmax(axis=1)
    role_accepted = role_cal.max(axis=1) >= role_tau

    role_metrics = _role_block(docs, truth_role, role_pred, role_accepted, draws=draws, seed=seed)

    mark_pred_yes: dict[str, np.ndarray] = {}
    mark_metrics: dict[str, dict] = {}
    for m in MARKS:
        m_temp = float(cal['temperatures'][m])
        m_thr = float(cal['mark_thresholds'][m])
        m_cal = _calibrated_probs(preds[m], m_temp)
        pred_yes = m_cal[:, 1] >= m_thr
        mark_pred_yes[m] = pred_yes
        mark_metrics[m] = _mark_block(
            docs, truth_marks[m], pred_yes,
            temperature=m_temp, threshold=m_thr, draws=draws, seed=seed, with_ci=True,
        )

    by_stratum = {}
    for stratum in ('arxiv', 'gutenberg'):
        mask = sources == stratum
        if not mask.any():
            continue
        by_stratum[stratum] = {
            'role': _role_block(
                docs[mask], truth_role[mask], role_pred[mask], role_accepted[mask],
                draws=draws, seed=seed,
            ),
            'marks': {
                m: _mark_block(
                    docs[mask], truth_marks[m][mask], mark_pred_yes[m][mask],
                    temperature=float(cal['temperatures'][m]),
                    threshold=float(cal['mark_thresholds'][m]),
                    draws=draws, seed=seed, with_ci=False,
                )
                for m in MARKS
            },
        }

    per_role = _per_role_breakdown(truth_role, role_pred, role_accepted)
    verdict = evaluate_verdict(
        role_kappa=role_metrics['kappa'],
        mark_f1s={m: mark_metrics[m]['f1'] for m in MARKS},
        calibrated_error_accepted=role_metrics['calibrated_error_accepted'],
        n_accepted_agreed=role_metrics['n_accepted_agreed'],
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': 'D-171',
        'provisional': True,
        'not_a_gate_pass': True,
        'disclaimer': DISCLAIMER,
        'limits': LIMITS,
        'freeze_sha256': vf['freeze_sha256'],
        'bundle_sha256': vf['bundle_sha256'],
        'predictions_sha256': meta['predictions_sha256'],
        'isolation': isolation,
        'bootstrap': {'unit': 'whole_document', 'draws': draws, 'seed': seed},
        'frozen_calibration': {
            'role_accept_tau': role_tau,
            'role_temperature': role_temp,
            'temperatures': cal['temperatures'],
            'mark_thresholds': cal['mark_thresholds'],
        },
        'verdict': verdict,
        'role': role_metrics,
        'states_own_conclusion': mark_metrics['states_own_conclusion'],
        'marks': mark_metrics,
        'by_stratum': by_stratum,
        'per_role': per_role,
        'mv135_reference': MV135_REFERENCE,
        'score_meta_summary': {
            'latency_total_s': meta['latency_total_s'],
            'latency_mean_ms': meta['latency_mean_ms'],
            'latency_p50_ms': meta['latency_p50_ms'],
            'latency_p95_ms': meta['latency_p95_ms'],
            'latency_max_ms': meta['latency_max_ms'],
            'peak_vram_mb': meta['peak_vram_mb'],
            'precision': meta['precision'],
            'card': meta['card'],
            'score_lease': meta['lease'],
        },
        'lease': mts._gq_lease(),
        'cloud_spend_usd': 0.0,
    }
    results = json.loads(json.dumps(results, allow_nan=False))
    mtm._atomic_json(results_path, results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('freeze')
    p_vf = sub.add_parser('verify-freeze')
    p_vf.add_argument('--allow-step2', action='store_true', help='accept Step 2 output files')
    sub.add_parser('score')
    sub.add_parser('evaluate')
    args = parser.parse_args(argv)

    dispatch = {
        'freeze': lambda: freeze(),
        'verify-freeze': lambda: verify_freeze(allow_step2=args.allow_step2),
        'score': lambda: score(),
        'evaluate': lambda: evaluate(),
    }
    got = dispatch[args.command]()
    print(json.dumps(got, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
