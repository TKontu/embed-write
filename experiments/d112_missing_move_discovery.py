"""MV-87: D-112 v3 Stage-1 Missing-Move & Section Move-Composition Discovery (G-05 missing-move test per D-039 & D-040 item 4).

Tests whether an explainable section move-composition model (``move_cooc``) predicts which substantive
role is missing from a section under planted single-role deletions (Task A) and predicts leave-role-out
section presence without set-size bias (Task B), compared against:
  1. ``length_base_rate``: length-conditioned base-rate null rival (``[log(1 + |S|)]``),
  2. ``move_cooc``: section move co-occurrence model (``[log(1 + |S|), present_j, share_j]`` for ``j != r``),
  3. ``bge_topic``: BGE-M3 topical section-centroid rival per D-040 item 4 (``[log(1 + |S|), u(mean(x_s^centred))]``),
  4. ``hybrid_oof``: unbiased nested inner-LOFO 1-parameter standardized logit blend of ``bge_topic`` and ``move_cooc``
     (plus zero-tuning diagnostic ``hybrid_fixed_050`` at ``w = 0.50``),
evaluated strictly out-of-fold across 6,037 zero-overlap sentences (``MV-75`` 24 docs + unseen
``MV-78``/``MV-82`` 9 docs) for teacher roles and zero-shot ``MV-76`` (``ModernBERT-large``) soft/hard
student roles (10 arms total).

Strictly LLM-built/provisional (D-110, D-112, D-034, D-039, D-040) — NOT a ``G-05`` pass, NOT MV-46's
final operator-edited scheme, carries zero expert/operator judgment, and decides nothing for MV-33,
MV-43, MV-44, or MV-46. Pure CPU, $0.00 USD cloud spend, 0 GPU fits, 0 LLM requests.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 20 pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/overlap/bijection integrity.
They NEVER inspect or summarize any real-data role labels, mark labels, prediction probabilities, or
vector values, and NEVER call ``numpy.load``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv87-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_missing_move_discovery freeze --out /work/embed-write/output/moves/mv87-r313
    python -m experiments.d112_missing_move_discovery verify-freeze --out /work/embed-write/output/moves/mv87-r313
    python -m experiments.d112_missing_move_discovery run --out /work/embed-write/output/moves/mv87-r313

Memory: memory-maps ``vectors-sentence.npy`` one document at a time (O(doc_sents * 1024) RAM) and
streams 6,037 sentences across 340 sections; exact Woodbury/Cholesky Newton-IRLS on N <= 160 sections.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import membership
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-87'
GATE = 'd112_missing_move_discovery'
DECISION = 'D-112'
VERSION = 'd112-missing-move-discovery-v1'

MV75_DIR = pd.MV75_DIR
MV76_DIR = pd.MV76_DIR
MV78_DIR = pd.MV78_DIR
MV82_DIR = pd.MV82_DIR
MV33_DIR = pd.MV33_DIR
UNITS_PATH = pr.UNITS_PATH
VECTORS_DIR = pr.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv87-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = pd.NUM_ROLES
SUBSTANTIVE_ROLES = 8
OTHER_ROLE_IDX = 8
NUM_MARKS = pd.NUM_MARKS
N_FOLDS = pd.N_FOLDS
BOOTSTRAP_DRAWS = pd.BOOTSTRAP_DRAWS
TIE_ATOL = pd.TIE_ATOL
NORM_ATOL = 1e-12
STD_ATOL = 1e-12
LOGISTIC_GTOL = 1e-12
LOGISTIC_MAX_ITER = 100
ARMIJO_C1 = 1e-4
ARMIJO_BETA = 0.5
LAMBDA_LEN = 1.0
LAMBDA_MOVE = 1.0
LAMBDA_TOPIC = 10.0
WOODBURY_DIM_THRESHOLD = 64
EXPECTED_V3_UNITS_ROWS = pr.EXPECTED_V3_UNITS_ROWS

HYBRID_W_GRID = tuple(round(0.05 * i, 2) for i in range(21))
HYBRID_FIXED_W = 0.50

MV75_BOOT_SEED = 87100
MV78_BOOT_SEED = 87200

SCORERS = (
    'length_base_rate',
    'move_cooc',
    'bge_topic',
    'hybrid_oof',
    'hybrid_fixed_050',
)
PAIRED_DIFF_SPECS = (
    ('move_minus_base', 'move_cooc', 'length_base_rate'),
    ('topic_minus_base', 'bge_topic', 'length_base_rate'),
    ('topic_minus_move', 'bge_topic', 'move_cooc'),
    ('hybrid_minus_topic', 'hybrid_oof', 'bge_topic'),
    ('hybrid_fixed_minus_topic', 'hybrid_fixed_050', 'bge_topic'),
    ('hybrid_minus_move', 'hybrid_oof', 'move_cooc'),
)

DEFAULT_EXPECTED_SHA256 = {
    'mv75': pd.MV75_SHA256,
    'mv76': pd.MV76_SHA256,
    'mv78': pd.MV78_SHA256,
    'mv82': pd.MV82_SHA256,
    'v3_units': pr.V3_UNITS_SHA256,
    'v3_vectors': pr.V3_VECTORS_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional Stage-1 D-112 v3 missing-move & section move-composition '
    'discovery (G-05 missing-move test per D-039 & D-040 item 4) on D-023-audited MV-75 '
    '(3,633 sents, PR #1514), MV-76 (ModernBERT-large, PR #1517), MV-78 (2,404 unseen sents, '
    'PR #1527), and MV-82 (zero-shot external validation, PR #1529) vs. length-conditioned '
    'base-rate rival and PL-01 document-mean-centred BGE-M3 section-centroid vectors '
    '(D-110, D-112, D-034, D-039, D-040). NOT a G-05 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-87 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'move_vs_base_verdict': {
        'target': 'Teacher move_cooc minus length_base_rate Task A missing_pair_acc (paired doc-cluster bootstrap)',
        'move_cooc_beats_base_rate': 'mv75_move_minus_base_ci_lo > 0.0 AND mv78_move_minus_base_delta > 0.0',
        'move_cooc_hurts_vs_base_rate': 'mv75_move_minus_base_ci_hi < 0.0',
        'move_cooc_marginal_or_mixed': 'otherwise',
    },
    'topic_vs_move_verdict': {
        'target': 'Teacher bge_topic minus move_cooc Task A missing_pair_acc (paired doc-cluster bootstrap)',
        'topic_beats_move': 'mv75_topic_minus_move_ci_lo > 0.0 AND mv78_topic_minus_move_delta > 0.0',
        'move_beats_topic': 'mv75_topic_minus_move_ci_hi < 0.0 AND mv78_topic_minus_move_delta < 0.0',
        'comparable_or_mixed': 'otherwise',
    },
    'hybrid_vs_topic_verdict': {
        'target': 'Teacher nested-OOF hybrid_oof minus bge_topic Task A missing_pair_acc (paired doc-cluster bootstrap)',
        'moves_add_beyond_topic': 'mv75_hybrid_minus_topic_ci_lo > 0.0 AND mv78_hybrid_minus_topic_delta > 0.0',
        'moves_hurt_topic': 'mv75_hybrid_minus_topic_ci_hi < 0.0',
        'moves_redundant_or_marginal_vs_topic': 'otherwise',
    },
    'student_missing_transfer_verdict': {
        'target': (
            'MV-76 zero-shot on unseen MV-78 (all_student_eligible primary, mv76_soft; '
            'move_cooc minus length_base_rate Task A missing_pair_acc; diagnostics also recorded '
            'for mv76_hard and teacher_eligible)'
        ),
        'student_transfers_missing_moves': 'mv78_student_move_minus_base_ci_lo > 0.0',
        'student_hurts_vs_base': 'mv78_student_move_minus_base_ci_hi < 0.0',
        'student_weak_or_mixed_externally': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
        Path(membership.__file__).name: mtm._sha256_file(membership.__file__),
    }


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _seeds_dict() -> dict[str, int]:
    return {
        'mv75_boot': MV75_BOOT_SEED,
        'mv78_boot': MV78_BOOT_SEED,
    }


def _step2_commands(out: Path, record_path: Path | None) -> dict[str, str]:
    rec_flag = ''
    if record_path is not None:
        rp = Path(record_path)
        try:
            rp_display = rp.resolve().relative_to(mtm.REPO)
        except ValueError:
            rp_display = rp
        rec_flag = f' --record {rp_display}'
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-87 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_missing_move_discovery verify-freeze --out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-87 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_missing_move_discovery run --out {out}{rec_flag}'
        ),
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/vector reads, ZERO np.load) ------------------------

def verify_inputs(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 20 pinned upstream files, zero overlap, 9/9 fold alignment, and exact 1-to-1 unit bijection."""
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv78_dir = Path(mv78_dir)
    mv82_dir = Path(mv82_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)

    exp = expected_sha256 or {}
    pd_expected = (
        {k: exp[k] for k in ('mv75', 'mv76', 'mv78', 'mv82') if k in exp}
        if expected_sha256 is not None
        else None
    )
    base_verified = pd.verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        mv33_dir=mv33_dir,
        expected_sha256=pd_expected,
    )

    role_classes = base_verified['role_classes']
    if len(role_classes) != NUM_ROLES or role_classes[OTHER_ROLE_IDX] != 'other':
        raise SystemExit(
            f'refused: expected {NUM_ROLES} role classes with index {OTHER_ROLE_IDX} == "other", got {role_classes!r}'
        )

    v3_units_sha = pd._verify_file_hashes(
        units_path.parent, (units_path.name,), exp.get('v3_units'), 'v3_units',
    )
    v3_vectors_sha = pd._verify_file_hashes(
        vectors_dir, tuple(pr.V3_VECTORS_SHA256), exp.get('v3_vectors'), 'v3_vectors',
    )
    upstream_sha256 = {
        **base_verified['upstream_sha256'],
        'v3_units': v3_units_sha,
        'v3_vectors': v3_vectors_sha,
    }

    # Verify vectors-sentence.json metadata (NEVER calls np.load)
    vec_meta = mtm._load_json(vectors_dir / 'vectors-sentence.json', 'v3_vectors/vectors-sentence.json')
    if vec_meta.get('units_sha256') != v3_units_sha[units_path.name]:
        raise SystemExit('refused: vectors-sentence.json units_sha256 mismatch with units-sentence.jsonl')
    if vec_meta.get('vectors_sha256') != v3_vectors_sha['vectors-sentence.npy']:
        raise SystemExit('refused: vectors-sentence.json vectors_sha256 mismatch with vectors-sentence.npy')
    done_rows = vec_meta.get('done')
    if not mtm._is_int(done_rows) or done_rows <= 0:
        raise SystemExit(f'refused: vectors-sentence.json invalid done count ({done_rows!r})')
    if expected_sha256 == DEFAULT_EXPECTED_SHA256 and done_rows != EXPECTED_V3_UNITS_ROWS:
        raise SystemExit(
            f'refused: vectors-sentence.json done={done_rows} != expected {EXPECTED_V3_UNITS_ROWS}'
        )

    # Structural 1-to-1 bijection check (zero labels, zero vector values)
    key_to_rows, _doc_to_rows, n_units_rows = pr._index_v3_units(units_path)
    if n_units_rows != done_rows:
        raise SystemExit(
            f'refused: units-sentence.jsonl row count ({n_units_rows}) != vectors-sentence.json done ({done_rows})'
        )
    _, mv75_matched = pr._match_sections_to_units(
        mv75_dir / 'sections_compat.jsonl', key_to_rows, 'mv75/sections_compat.jsonl',
    )
    _, mv82_matched = pr._match_sections_to_units(
        mv82_dir / 'sections_compat.jsonl', key_to_rows, 'mv82/sections_compat.jsonl',
    )

    structural_counts = {
        **base_verified['structural_counts'],
        'bijection': {
            'v3_units_rows': n_units_rows,
            'vectors_meta_done': int(done_rows),
            'mv75_context_sentences_matched': mv75_matched,
            'mv75_misses': 0,
            'mv75_duplicates': 0,
            'mv82_context_sentences_matched': mv82_matched,
            'mv82_misses': 0,
            'mv82_duplicates': 0,
            'bijection_exact_1_to_1': True,
        },
    }

    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': role_classes,
        'substantive_roles': role_classes[:SUBSTANTIVE_ROLES],
        'mark_names': base_verified['mark_names'],
        'structural_counts': structural_counts,
    }


def freeze(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-87 Step 1 freeze (pure CPU, ZERO label/vector reads, ZERO np.load, strictly 1 private file)."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'freeze.json').exists():
        raise SystemExit('refused: freeze.json already exists')

    verified = verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    code_sha = _code_hashes()
    seeds = _seeds_dict()
    step2_cmds = _step2_commands(out, record_path)

    solver_spec = {
        'algorithm': 'damped_newton_irls_with_armijo_backtracking',
        'gtol': LOGISTIC_GTOL,
        'max_iter': LOGISTIC_MAX_ITER,
        'armijo_c1': ARMIJO_C1,
        'armijo_beta': ARMIJO_BETA,
        'intercept_penalized': False,
        'lambda_len': LAMBDA_LEN,
        'lambda_move': LAMBDA_MOVE,
        'lambda_topic': LAMBDA_TOPIC,
        'woodbury_dim_threshold': WOODBURY_DIM_THRESHOLD,
        'constant_label_intercept': 20.0,
    }

    freeze_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'tie_atol': TIE_ATOL,
        'norm_atol': NORM_ATOL,
        'std_atol': STD_ATOL,
        'hybrid_w_grid': list(HYBRID_W_GRID),
        'hybrid_fixed_w': HYBRID_FIXED_W,
        'solver_spec': solver_spec,
        'seeds': seeds,
        'structural_counts': verified['structural_counts'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': code_sha,
        'verdict_rules': VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'step2_commands': step2_cmds,
    }
    frz_path = out / 'freeze.json'
    mtm._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)

    record_sha = None
    if record_path is not None:
        record_path = Path(record_path)
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_obj = {
            'gate': GATE,
            'row': ROW,
            'decision': DECISION,
            'version': VERSION,
            'provisional_rehearsal': True,
            'not_g05_pass': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-112, D-039, D-040). Strictly LLM-built '
                'provisional Stage-1 D-112 v3 missing-move & section move-composition discovery '
                '(G-05 missing-move test per D-039 & D-040 item 4) comparing section move co-occurrence '
                '(move_cooc) against length-conditioned base-rate (length_base_rate), PL-01 '
                'document-mean-centred BGE-M3 section-centroid rival (bge_topic), and unbiased '
                'nested-OOF 1-parameter logit hybrid (hybrid_oof; plus fixed w=0.50 hybrid_fixed_050) '
                'across 6,037 zero-overlap sentences (MV-75 + MV-78/MV-82) and MV-76 zero-shot student '
                'transfer. Strict Step-1 blindness: zero real-data label/prediction/vector-value reads, '
                'zero np.load calls, zero fits, zero LLM requests, $0.00 USD. NOT a G-05 pass, NOT '
                'MV-46 final scheme, decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'vectors_npy_loaded': False,
            'labels_inspected': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'substantive_roles': verified['substantive_roles'],
            'role_classes': verified['role_classes'],
            'mark_names': verified['mark_names'],
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'tie_atol': TIE_ATOL,
            'norm_atol': NORM_ATOL,
            'std_atol': STD_ATOL,
            'hybrid_w_grid': list(HYBRID_W_GRID),
            'hybrid_fixed_w': HYBRID_FIXED_W,
            'solver_spec': solver_spec,
            'seeds': seeds,
            'structural_counts': verified['structural_counts'],
            'verdict_rules': VERDICT_RULES,
            'step2_preconditions': STEP2_PRECONDITIONS,
            'upstream_sha256': verified['upstream_sha256'],
            'freeze_sha256': frz_sha,
            'code_sha256': code_sha,
            'step2_commands': step2_cmds,
        }
        mtm._atomic_json(record_path, record_obj)
        record_sha = mtm._sha256_file(record_path)

    return {
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': sorted(p.name for p in out.iterdir()),
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'code_sha256': code_sha,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-87 Step 1 freeze (ZERO label/vector reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv87/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    if (
        frz.get('predictions_npz_loaded') is not False
        or frz.get('vectors_npy_loaded') is not False
        or frz.get('labels_inspected') is not False
    ):
        raise SystemExit(
            'refused: Step 1 freeze.json must record predictions_npz_loaded=false, '
            'vectors_npy_loaded=false, and labels_inspected=false'
        )
    if frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json cloud_spend_usd must be 0.0')
    if frz.get('bootstrap_draws') != BOOTSTRAP_DRAWS:
        raise SystemExit('refused: Step 1 freeze.json bootstrap_draws mismatch')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv75', 'mv76', 'mv78', 'mv82', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        mv33_dir=mv33_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')
    if frz.get('role_classes') != verified['role_classes']:
        raise SystemExit('refused: role_classes in freeze.json does not match disk')
    if frz.get('substantive_roles') != verified['substantive_roles']:
        raise SystemExit('refused: substantive_roles in freeze.json does not match disk')
    if frz.get('mark_names') != verified['mark_names']:
        raise SystemExit('refused: mark_names in freeze.json does not match disk')
    if frz.get('structural_counts') != verified['structural_counts']:
        raise SystemExit('refused: structural_counts in freeze.json does not match disk')

    frz_sha = mtm._sha256_file(frz_path)
    record_sha = None
    if record_path is not None:
        rec = mtm._load_json(Path(record_path), 'preregistration record')
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration record freeze_sha256 mismatch')
        if rec.get('code_sha256') != cur_code:
            raise SystemExit('refused: preregistration record code_sha256 mismatch')
        if rec.get('upstream_sha256') != pinned_upstream:
            raise SystemExit('refused: preregistration record upstream_sha256 mismatch')
        if rec.get('role_classes') != verified['role_classes']:
            raise SystemExit('refused: preregistration record role_classes mismatch')
        if rec.get('mark_names') != verified['mark_names']:
            raise SystemExit('refused: preregistration record mark_names mismatch')
        if rec.get('structural_counts') != verified['structural_counts']:
            raise SystemExit('refused: preregistration record structural_counts mismatch')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) ------

def _sigmoid(eta: np.ndarray) -> np.ndarray:
    eta_arr = np.asarray(eta, dtype=np.float64)
    out = np.empty_like(eta_arr, dtype=np.float64)
    pos = eta_arr >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-eta_arr[pos]))
    exp_neg = np.exp(eta_arr[neg])
    out[neg] = exp_neg / (1.0 + exp_neg)
    return out


def _logistic_loss(X: np.ndarray, y: np.ndarray, b: float, w: np.ndarray, lam_vec: np.ndarray) -> float:
    eta = b + X @ w
    data_loss = float(np.sum(np.logaddexp(0.0, eta) - y * eta))
    reg_loss = 0.5 * float(np.sum(lam_vec * (w * w)))
    return data_loss + reg_loss


def fit_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    *,
    lam: float | np.ndarray = 1.0,
    gtol: float = LOGISTIC_GTOL,
    max_iter: int = LOGISTIC_MAX_ITER,
    solver: str = 'auto',
) -> dict:
    """Strictly convex L2-regularized binary logistic regression via damped Newton-IRLS (unpenalized intercept)."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
        raise SystemExit('refused: fit_logistic_l2 expects 2D X (N, D) and 1D y (N,)')
    n_samples, n_dims = X_arr.shape

    if np.ndim(lam) == 0:
        lam_vec = np.full(n_dims, float(lam), dtype=np.float64)
    else:
        lam_vec = np.asarray(lam, dtype=np.float64)
        if lam_vec.shape != (n_dims,):
            raise SystemExit(f'refused: lam_vec shape {lam_vec.shape} != ({n_dims},)')
    if np.any(lam_vec <= 0.0) or not np.all(np.isfinite(lam_vec)):
        raise SystemExit('refused: fit_logistic_l2 requires strictly positive finite L2 penalties')

    if n_samples == 0:
        return {'b': 0.0, 'w': np.zeros(n_dims, dtype=np.float64), 'converged': True, 'iters': 0, 'grad_norm': 0.0}

    y_sum = float(np.sum(y_arr))
    if y_sum <= 0.0:
        return {'b': -20.0, 'w': np.zeros(n_dims, dtype=np.float64), 'converged': True, 'iters': 0, 'grad_norm': 0.0}
    if y_sum >= float(n_samples):
        return {'b': 20.0, 'w': np.zeros(n_dims, dtype=np.float64), 'converged': True, 'iters': 0, 'grad_norm': 0.0}

    use_woodbury = (n_dims > WOODBURY_DIM_THRESHOLD) if solver == 'auto' else (solver == 'woodbury')
    if solver not in ('auto', 'primal', 'woodbury'):
        raise SystemExit(f'refused: unknown logistic solver {solver!r}')

    inv_lam = 1.0 / lam_vec
    b = 0.0
    w = np.zeros(n_dims, dtype=np.float64)
    grad_norm = float('inf')
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        eta = b + X_arr @ w
        p = _sigmoid(eta)
        r = p - y_arr
        g_b = float(np.sum(r))
        g_w = X_arr.T @ r + lam_vec * w
        grad_norm = float(max(abs(g_b), float(np.max(np.abs(g_w))) if n_dims > 0 else 0.0))
        if grad_norm <= gtol:
            converged = True
            iters = it - 1
            break

        v = np.maximum(p * (1.0 - p), 1e-16)
        v_sum = float(np.sum(v))

        if not use_woodbury:
            H = np.empty((n_dims + 1, n_dims + 1), dtype=np.float64)
            H[0, 0] = v_sum
            Xv = X_arr.T @ v
            H[0, 1:] = Xv
            H[1:, 0] = Xv
            H[1:, 1:] = (X_arr.T * v) @ X_arr + np.diag(lam_vec)
            rhs = np.empty(n_dims + 1, dtype=np.float64)
            rhs[0] = -g_b
            rhs[1:] = -g_w
            delta = np.linalg.solve(H, rhs)
            db = float(delta[0])
            dw = delta[1:]
        else:
            # Exact Schur complement on unpenalized intercept + Woodbury push-through on (D_lam + U^T U)
            x_bar = (X_arr.T @ v) / v_sum
            X_tilde = X_arr - x_bar[None, :]
            U = np.sqrt(v)[:, None] * X_tilde  # shape (N, D)
            r_w = -g_w + g_b * x_bar
            inv_r_w = inv_lam * r_w
            # M = I_N + U diag(1/lam) U^T  (N x N SPD with eigenvalues >= 1)
            U_scaled = U * inv_lam[None, :]
            M = U_scaled @ U.T
            M[np.diag_indices(n_samples)] += 1.0
            rhs_z = U @ inv_r_w
            z = np.linalg.solve(M, rhs_z)
            dw = inv_r_w - inv_lam * (U.T @ z)
            db = -(g_b + float(np.dot(v, X_arr @ dw))) / v_sum

        cur_loss = _logistic_loss(X_arr, y_arr, b, w, lam_vec)
        dir_deriv = g_b * db + float(np.dot(g_w, dw))
        step = 1.0
        while step >= 1e-16:
            cand_b = b + step * db
            cand_w = w + step * dw
            cand_loss = _logistic_loss(X_arr, y_arr, cand_b, cand_w, lam_vec)
            if cand_loss <= cur_loss + ARMIJO_C1 * step * dir_deriv + 1e-13 * max(1.0, abs(cur_loss)):
                break
            step *= ARMIJO_BETA
        b = b + step * db
        w = w + step * dw
        iters = it
    else:
        eta = b + X_arr @ w
        p = _sigmoid(eta)
        r = p - y_arr
        g_b = float(np.sum(r))
        g_w = X_arr.T @ r + lam_vec * w
        grad_norm = float(max(abs(g_b), float(np.max(np.abs(g_w))) if n_dims > 0 else 0.0))
        converged = grad_norm <= gtol

    return {
        'b': float(b),
        'w': w,
        'converged': bool(converged),
        'iters': int(iters),
        'grad_norm': float(grad_norm),
    }


def predict_logistic_l2(model: dict, X: np.ndarray) -> np.ndarray | float:
    """Compute linear logits b + X @ w for a fitted logistic_l2 model."""
    X_arr = np.asarray(X, dtype=np.float64)
    b = float(model['b'])
    w = np.asarray(model['w'], dtype=np.float64)
    if X_arr.ndim == 1:
        return float(b + float(np.dot(X_arr, w)))
    return b + X_arr @ w


def _move_cooc_features(p8_sub: np.ndarray, target_role: int) -> np.ndarray:
    """Unified continuous move co-occurrence features for S: [log(1+|S|), present_j (j!=r), share_j (j!=r)]."""
    n_s = int(p8_sub.shape[0])
    if n_s <= 0:
        raise SystemExit('refused: cannot extract move_cooc features from an empty sentence set')
    p_clip = np.clip(p8_sub, 0.0, 1.0)
    other_idx = [j for j in range(SUBSTANTIVE_ROLES) if j != target_role]
    p_oth = p_clip[:, other_idx]  # shape (n_s, 7)
    present = 1.0 - np.prod(1.0 - p_oth, axis=0)
    share = np.mean(p_oth, axis=0)
    feat = np.empty(1 + 2 * (SUBSTANTIVE_ROLES - 1), dtype=np.float64)
    feat[0] = math.log1p(float(n_s))
    feat[1:SUBSTANTIVE_ROLES] = present
    feat[SUBSTANTIVE_ROLES:] = share
    return feat


def _bge_topic_features(
    unit_rows_sub: np.ndarray,
    centred_vecs: dict[int, np.ndarray],
    vec_dim: int,
) -> np.ndarray:
    """Topical section-centroid features for S: [log(1+|S|), unit_norm(mean_{s in S} x_s^centred)]."""
    n_s = int(len(unit_rows_sub))
    if n_s <= 0:
        raise SystemExit('refused: cannot extract bge_topic features from an empty sentence set')
    v_sum = np.zeros(vec_dim, dtype=np.float64)
    for u_row in unit_rows_sub:
        v_sum += centred_vecs[int(u_row)]
    v_mean = v_sum / float(n_s)
    norm = float(np.linalg.norm(v_mean))
    feat = np.zeros(1 + vec_dim, dtype=np.float64)
    feat[0] = math.log1p(float(n_s))
    if norm > NORM_ATOL:
        feat[1:] = v_mean / norm
    return feat


def extract_section_records(
    records: list[dict],
    *,
    disc_role_override: dict[tuple[str, str, int], int] | None = None,
    allowed_keys: set[tuple[str, str, int]] | None = None,
) -> tuple[list[dict], set[tuple[str, str, int]]]:
    """Group eligible substantive-role sentences (roles 0..7) into deterministic section records.

    For ``teacher`` and ``all_student_eligible``, ``disc_role`` is ``rec['hard_role_idx']`` and sentences
    with ``disc_role not in 0..7`` (e.g. ``None`` or ``8='other'``) are excluded.
    For ``teacher_eligible`` student arms, pass ``allowed_keys=teacher_elig_keys`` and
    ``disc_role_override=teacher_disc_roles`` so ``M(sec)`` and ``S_{-r}`` are identically defined across
    ``teacher``, ``mv76_hard``, and ``mv76_soft`` while ``p8`` reads the student's ``role_vec[:8]``.
    """
    by_sec: dict[tuple[str, str], list[tuple[int, dict, int]]] = {}
    for rec in records:
        key = (rec['doc'], rec['section'], rec['sentence'])
        if allowed_keys is not None and key not in allowed_keys:
            continue
        if disc_role_override is not None:
            d_role = disc_role_override.get(key)
        else:
            d_role = rec['hard_role_idx']
        if d_role is None or not (0 <= int(d_role) < SUBSTANTIVE_ROLES):
            continue
        if rec['role_vec'] is None:
            continue
        by_sec.setdefault((rec['doc'], rec['section']), []).append((int(rec['sentence']), rec, int(d_role)))

    sections: list[dict] = []
    used_keys: set[tuple[str, str, int]] = set()
    for doc, sec in sorted(by_sec):
        items = sorted(by_sec[(doc, sec)], key=lambda x: x[0])
        fold = int(items[0][1]['fold'])
        disc_roles = np.array([d_role for _, _, d_role in items], dtype=np.int64)
        p8 = np.stack([np.asarray(rec['role_vec'][:SUBSTANTIVE_ROLES], dtype=np.float64) for _, rec, _ in items], axis=0)
        unit_rows = np.array([int(rec['unit_row']) for _, rec, _ in items], dtype=np.int64)
        present_roles = tuple(sorted({int(r) for r in disc_roles}))
        absent_roles = tuple(r for r in range(SUBSTANTIVE_ROLES) if r not in present_roles)
        for sent_i, _, _ in items:
            used_keys.add((doc, sec, sent_i))
        sections.append({
            'doc': doc,
            'section': sec,
            'fold': fold,
            'disc_roles': disc_roles,
            'p8': p8,
            'unit_rows': unit_rows,
            'present_roles': present_roles,
            'absent_roles': absent_roles,
            'n_sents': int(len(items)),
            'n_present_roles': int(len(present_roles)),
        })
    return sections, used_keys


def _standardize_fit(X: np.ndarray, *, cols: slice | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit column mean/std (ddof=0, fallback 1.0 if <= STD_ATOL) and return standardized X."""
    X_out = X.copy()
    sub = X_out if cols is None else X_out[:, cols]
    if sub.shape[0] == 0:
        mean = np.zeros(sub.shape[1], dtype=np.float64)
        std = np.ones(sub.shape[1], dtype=np.float64)
        return X_out, mean, std
    mean = np.mean(sub, axis=0)
    raw_std = np.std(sub, axis=0, ddof=0)
    std = np.where(raw_std > STD_ATOL, raw_std, 1.0)
    if cols is None:
        X_out = (X_out - mean) / std
    else:
        X_out[:, cols] = (sub - mean) / std
    return X_out, mean, std


def _standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray, *, cols: slice | None = None) -> np.ndarray:
    X_out = X.copy()
    if cols is None:
        return (X_out - mean) / std
    X_out[:, cols] = (X_out[:, cols] - mean) / std
    return X_out


def _build_role_examples(
    sections: list[dict],
    role_r: int,
    centred_vecs: dict[int, np.ndarray],
    vec_dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build size-bias-free leave-role-out (y, X_base, X_move, X_topic) for target role r."""
    ys: list[float] = []
    x_base_list: list[np.ndarray] = []
    x_move_list: list[np.ndarray] = []
    x_topic_list: list[np.ndarray] = []

    for sec in sections:
        if role_r in sec['present_roles']:
            if sec['n_present_roles'] < 2:
                continue
            keep = sec['disc_roles'] != role_r
            p8_sub = sec['p8'][keep]
            u_sub = sec['unit_rows'][keep]
            y_val = 1.0
        else:
            p8_sub = sec['p8']
            u_sub = sec['unit_rows']
            y_val = 0.0

        mf = _move_cooc_features(p8_sub, role_r)
        tf = _bge_topic_features(u_sub, centred_vecs, vec_dim)
        ys.append(y_val)
        x_base_list.append(mf[:1])
        x_move_list.append(mf)
        x_topic_list.append(tf)

    if not ys:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 1), dtype=np.float64),
            np.zeros((0, 1 + 2 * (SUBSTANTIVE_ROLES - 1)), dtype=np.float64),
            np.zeros((0, 1 + vec_dim), dtype=np.float64),
        )
    return (
        np.asarray(ys, dtype=np.float64),
        np.stack(x_base_list, axis=0),
        np.stack(x_move_list, axis=0),
        np.stack(x_topic_list, axis=0),
    )


def fit_fold_models(
    train_secs: list[dict],
    centred_vecs: dict[int, np.ndarray],
    *,
    vec_dim: int,
    fit_base: bool = True,
) -> dict[int, dict]:
    """Fit length_base_rate, move_cooc, and bge_topic binary logistic models for all 8 roles on train_secs."""
    lam_topic = np.empty(1 + vec_dim, dtype=np.float64)
    lam_topic[0] = LAMBDA_LEN
    lam_topic[1:] = LAMBDA_TOPIC

    models: dict[int, dict] = {}
    for r in range(SUBSTANTIVE_ROLES):
        y, X_base, X_move, X_topic = _build_role_examples(train_secs, r, centred_vecs, vec_dim)

        entry: dict = {}
        if fit_base:
            Xb_s, mb, sb = _standardize_fit(X_base)
            m_base = fit_logistic_l2(Xb_s, y, lam=LAMBDA_LEN)
            if not m_base['converged']:
                raise SystemExit(
                    f'refused: length_base_rate logistic solver failed to converge for role {r} '
                    f'(grad_norm={m_base["grad_norm"]}, iters={m_base["iters"]})'
                )
            entry['length_base_rate'] = {
                'model': m_base,
                'mean': mb,
                'std': sb,
            }

        Xm_s, mm_mean, mm_std = _standardize_fit(X_move)
        m_move = fit_logistic_l2(Xm_s, y, lam=LAMBDA_MOVE)
        if not m_move['converged']:
            raise SystemExit(
                f'refused: move_cooc logistic solver failed to converge for role {r} '
                f'(grad_norm={m_move["grad_norm"]}, iters={m_move["iters"]})'
            )
        entry['move_cooc'] = {
            'model': m_move,
            'mean': mm_mean,
            'std': mm_std,
        }

        Xt_s, mt_mean, mt_std = _standardize_fit(X_topic, cols=slice(0, 1))
        m_topic = fit_logistic_l2(Xt_s, y, lam=lam_topic)
        if not m_topic['converged']:
            raise SystemExit(
                f'refused: bge_topic logistic solver failed to converge for role {r} '
                f'(grad_norm={m_topic["grad_norm"]}, iters={m_topic["iters"]})'
            )
        entry['bge_topic'] = {
            'model': m_topic,
            'mean': mt_mean,
            'std': mt_std,
        }
        models[r] = entry
    return models


def _score_subset_role(
    models_r: dict,
    p8_sub: np.ndarray,
    u_sub: np.ndarray,
    role_r: int,
    centred_vecs: dict[int, np.ndarray],
    vec_dim: int,
    *,
    include_base: bool = True,
) -> dict[str, float]:
    mf = _move_cooc_features(p8_sub, role_r)
    tf = _bge_topic_features(u_sub, centred_vecs, vec_dim)

    out: dict[str, float] = {}
    if include_base:
        bm = models_r['length_base_rate']
        xb = (mf[:1] - bm['mean']) / bm['std']
        out['length_base_rate'] = float(predict_logistic_l2(bm['model'], xb))

    mm_m = models_r['move_cooc']
    xm = (mf - mm_m['mean']) / mm_m['std']
    out['move_cooc'] = float(predict_logistic_l2(mm_m['model'], xm))

    tm = models_r['bge_topic']
    xt = tf.copy()
    xt[:1] = (xt[:1] - tm['mean']) / tm['std']
    out['bge_topic'] = float(predict_logistic_l2(tm['model'], xt))
    return out


def fit_nested_hybrid_fold(
    train_secs: list[dict],
    outer_fold: int,
    centred_vecs: dict[int, np.ndarray],
    *,
    vec_dim: int,
    w_grid: tuple[float, ...] = HYBRID_W_GRID,
) -> tuple[dict[int, dict], dict]:
    """Fit inner 4-fold LOFO hybrid params (sigma_topic, sigma_move, w_star) and outer 4-fold models."""
    if any(s['fold'] == outer_fold for s in train_secs):
        raise SystemExit(f'refused: train_secs contains outer_fold {outer_fold}')
    inner_folds = [f for f in range(N_FOLDS) if f != outer_fold]
    dt_list: list[float] = []
    dm_list: list[float] = []

    for j in inner_folds:
        in_train = [s for s in train_secs if s['fold'] != j]
        in_val = [s for s in train_secs if s['fold'] == j]
        if not in_train or not in_val:
            continue
        in_models = fit_fold_models(in_train, centred_vecs, vec_dim=vec_dim, fit_base=False)
        for sec in in_val:
            if not (2 <= sec['n_present_roles'] <= SUBSTANTIVE_ROLES - 1):
                continue
            for r in sec['present_roles']:
                keep = sec['disc_roles'] != r
                p8_sub = sec['p8'][keep]
                u_sub = sec['unit_rows'][keep]
                sc_r = _score_subset_role(
                    in_models[r], p8_sub, u_sub, r, centred_vecs, vec_dim, include_base=False,
                )
                for a in sec['absent_roles']:
                    sc_a = _score_subset_role(
                        in_models[a], p8_sub, u_sub, a, centred_vecs, vec_dim, include_base=False,
                    )
                    dt_list.append(sc_r['bge_topic'] - sc_a['bge_topic'])
                    dm_list.append(sc_r['move_cooc'] - sc_a['move_cooc'])

    dt = np.asarray(dt_list, dtype=np.float64)
    dm = np.asarray(dm_list, dtype=np.float64)
    n_pairs = int(len(dt))
    if n_pairs == 0:
        hybrid_params = {
            'w_star': 0.0,
            'sigma_topic': 1.0,
            'sigma_move': 1.0,
            'inner_oof_pair_acc': 0.5,
            'n_inner_oof_pairs': 0,
        }
    else:
        raw_st = float(np.std(dt, ddof=0))
        raw_sm = float(np.std(dm, ddof=0))
        sigma_topic = raw_st if (math.isfinite(raw_st) and raw_st > STD_ATOL) else 1.0
        sigma_move = raw_sm if (math.isfinite(raw_sm) and raw_sm > STD_ATOL) else 1.0
        zt = dt / sigma_topic
        zm = dm / sigma_move

        best_w = float(w_grid[0])
        best_acc = -1.0
        for w in w_grid:
            wf = float(w)
            comb = (1.0 - wf) * zt + wf * zm
            wins = float(np.sum(comb > TIE_ATOL))
            ties = float(np.sum(np.abs(comb) <= TIE_ATOL))
            acc = (wins + 0.5 * ties) / float(n_pairs)
            if best_acc < 0.0 or acc > best_acc + TIE_ATOL:
                best_acc = acc
                best_w = wf
        hybrid_params = {
            'w_star': best_w,
            'sigma_topic': sigma_topic,
            'sigma_move': sigma_move,
            'inner_oof_pair_acc': best_acc,
            'n_inner_oof_pairs': n_pairs,
        }

    outer_models = fit_fold_models(train_secs, centred_vecs, vec_dim=vec_dim, fit_base=True)
    return outer_models, hybrid_params


def _fit_all_outer_folds(
    train_all_secs: list[dict],
    centred_vecs: dict[int, np.ndarray],
    *,
    vec_dim: int,
) -> tuple[dict[int, dict[int, dict]], dict[int, dict]]:
    """Fit all 5 outer folds strictly out-of-fold on MV-75 training folds != k."""
    fold_models: dict[int, dict[int, dict]] = {}
    fold_hybrid_params: dict[int, dict] = {}
    for k in range(N_FOLDS):
        train_k = [s for s in train_all_secs if s['fold'] != k]
        models_k, hyb_k = fit_nested_hybrid_fold(train_k, k, centred_vecs, vec_dim=vec_dim)
        fold_models[k] = models_k
        fold_hybrid_params[k] = hyb_k
    return fold_models, fold_hybrid_params


def _build_doc_auc_matrices(
    scores: np.ndarray,
    labels: np.ndarray,
    doc_idx: np.ndarray,
    n_docs: int,
    *,
    tie_atol: float = TIE_ATOL,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact (n_docs x n_docs) doc-pair win and total matrices for weighted Mann-Whitney AUC."""
    u_win = np.zeros((n_docs, n_docs), dtype=np.float64)
    u_tot = np.zeros((n_docs, n_docs), dtype=np.float64)
    pos_mask = labels == 1
    neg_mask = labels == 0
    if not np.any(pos_mask) or not np.any(neg_mask):
        return u_win, u_tot

    pos_s = scores[pos_mask]
    pos_d = doc_idx[pos_mask]
    neg_s = scores[neg_mask]
    neg_d = doc_idx[neg_mask]

    # diff shape: (n_pos, n_neg)
    diff = pos_s[:, None] - neg_s[None, :]
    win_mat = np.where(diff > tie_atol, 1.0, np.where(np.abs(diff) <= tie_atol, 0.5, 0.0))

    # Aggregate into (n_docs, n_docs) via exact bincount/add.at
    np.add.at(u_win, (pos_d[:, None], neg_d[None, :]), win_mat)
    np.add.at(u_tot, (pos_d[:, None], neg_d[None, :]), 1.0)
    return u_win, u_tot


def _bootstrap_task_b_metrics(
    sorted_docs: list[str],
    role_names: list[str],
    u_win_by_sc_role: dict[str, list[np.ndarray]],
    u_tot_by_sc_role: dict[str, list[np.ndarray]],
    n_pos_by_role: list[int],
    n_neg_by_role: list[int],
    *,
    draws: int,
    seed: int,
) -> dict:
    """Whole-document cluster bootstrap for per-role AUCs, presence_macro_auc, and 6 paired diffs."""
    n_docs = len(sorted_docs)
    ones = np.ones(n_docs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs)) if n_docs > 0 else np.zeros((0, 0), dtype=np.int64)
    w_mat = np.zeros((draws, n_docs), dtype=np.float64)
    for b_i, row in enumerate(idx_mat):
        w_mat[b_i] = np.bincount(row, minlength=n_docs).astype(np.float64)

    macro_point: dict[str, float | None] = {}
    macro_draws: dict[str, np.ndarray] = {}
    out: dict = {}

    for sc in SCORERS:
        per_role_out: dict[str, dict] = {}
        role_point_vals: list[float] = []
        role_draw_mat = np.full((SUBSTANTIVE_ROLES, draws), np.nan, dtype=np.float64)

        for r in range(SUBSTANTIVE_ROLES):
            uw = u_win_by_sc_role[sc][r]
            ut = u_tot_by_sc_role[sc][r]
            tot_pt = float(ones @ ut @ ones)
            if tot_pt > 0.0:
                fig_r: float | None = float((ones @ uw @ ones) / tot_pt)
                role_point_vals.append(fig_r)
            else:
                fig_r = None

            if n_docs > 0 and tot_pt > 0.0:
                num_b = np.sum((w_mat @ uw) * w_mat, axis=1)
                den_b = np.sum((w_mat @ ut) * w_mat, axis=1)
                valid_r = den_b > 0.0
                if np.any(valid_r):
                    vals_r = num_b[valid_r] / den_b[valid_r]
                    role_draw_mat[r, valid_r] = vals_r
                    lo_r, hi_r = np.quantile(vals_r, [0.025, 0.975], method='linear')
                    ci_lo_r: float | None = float(lo_r)
                    ci_hi_r: float | None = float(hi_r)
                    vd_r = int(np.sum(valid_r))
                else:
                    ci_lo_r, ci_hi_r, vd_r = None, None, 0
            else:
                ci_lo_r, ci_hi_r, vd_r = None, None, 0

            per_role_out[role_names[r]] = {
                'figure': fig_r,
                'ci_lo': ci_lo_r,
                'ci_hi': ci_hi_r,
                'n_pos': int(n_pos_by_role[r]),
                'n_neg': int(n_neg_by_role[r]),
                'n_docs': n_docs,
                'valid_draws': vd_r,
            }

        m_fig = float(np.mean(role_point_vals)) if role_point_vals else None
        macro_point[sc] = m_fig

        # Per draw: average across non-NaN roles (omit roles lacking pos or neg in that draw)
        valid_counts = np.sum(~np.isnan(role_draw_mat), axis=0)
        valid_macro = valid_counts > 0
        m_draw_arr = np.full(draws, np.nan, dtype=np.float64)
        if np.any(valid_macro):
            sums = np.nansum(role_draw_mat[:, valid_macro], axis=0)
            m_draw_arr[valid_macro] = sums / valid_counts[valid_macro]
            lo_m, hi_m = np.quantile(m_draw_arr[valid_macro], [0.025, 0.975], method='linear')
            m_lo: float | None = float(lo_m)
            m_hi: float | None = float(hi_m)
            m_vd = int(np.sum(valid_macro))
        else:
            m_lo, m_hi, m_vd = None, None, 0

        macro_draws[sc] = m_draw_arr
        out[sc] = {
            'presence_macro_auc': {
                'figure': m_fig,
                'ci_lo': m_lo,
                'ci_hi': m_hi,
                'n_roles': len(role_point_vals),
                'n_docs': n_docs,
                'valid_draws': m_vd,
            },
            'per_role_auc': per_role_out,
        }

    paired_diffs: dict[str, dict] = {}
    for diff_name, sc_a, sc_b in PAIRED_DIFF_SPECS:
        pt_a = macro_point[sc_a]
        pt_b = macro_point[sc_b]
        fig_d = (float(pt_a) - float(pt_b)) if (pt_a is not None and pt_b is not None) else None
        da = macro_draws[sc_a]
        db = macro_draws[sc_b]
        both_valid = (~np.isnan(da)) & (~np.isnan(db))
        if np.any(both_valid):
            diffs = da[both_valid] - db[both_valid]
            lo_d, hi_d = np.quantile(diffs, [0.025, 0.975], method='linear')
            ci_lo_d: float | None = float(lo_d)
            ci_hi_d: float | None = float(hi_d)
            vd_d = int(np.sum(both_valid))
        else:
            ci_lo_d, ci_hi_d, vd_d = None, None, 0
        paired_diffs[diff_name] = {
            'figure': fig_d,
            'ci_lo': ci_lo_d,
            'ci_hi': ci_hi_d,
            'n_docs': n_docs,
            'valid_draws': vd_d,
        }
    out['paired_diffs'] = paired_diffs
    return out


def evaluate_missing_move_split(
    sections: list[dict],
    all_docs: list[str],
    fold_models: dict[int, dict[int, dict]],
    fold_hybrid_params: dict[int, dict],
    centred_vecs: dict[int, np.ndarray],
    *,
    role_names: list[str],
    vec_dim: int,
    boot_seed: int,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Evaluate all 5 scorers on Task A (planted missing-role) and Task B (leave-role-out presence AUC)."""
    sorted_docs = sorted(all_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    n_docs = len(sorted_docs)

    def _combine_scores(base_scores: dict[str, float], fp: dict) -> dict[str, float]:
        zt = base_scores['bge_topic'] / fp['sigma_topic']
        zm = base_scores['move_cooc'] / fp['sigma_move']
        w_star = fp['w_star']
        return {
            **base_scores,
            'hybrid_oof': (1.0 - w_star) * zt + w_star * zm,
            'hybrid_fixed_050': (1.0 - HYBRID_FIXED_W) * zt + HYBRID_FIXED_W * zm,
        }

    # --- Task A: Planted Missing-Role Identification (2 <= |M(sec)| <= 7) ---
    pair_num = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    pair_den = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    top1_num = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    top1_den = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    chance_num = {d: 0.0 for d in sorted_docs}
    chance_den = {d: 0.0 for d in sorted_docs}

    n_task_a_secs = 0
    n_task_a_deletions = 0
    n_task_a_pairs = 0

    for sec in sections:
        if not (2 <= sec['n_present_roles'] <= SUBSTANTIVE_ROLES - 1):
            continue
        n_task_a_secs += 1
        doc = sec['doc']
        fold = sec['fold']
        fm = fold_models[fold]
        fp = fold_hybrid_params[fold]

        for r in sec['present_roles']:
            n_task_a_deletions += 1
            keep = sec['disc_roles'] != r
            p8_sub = sec['p8'][keep]
            u_sub = sec['unit_rows'][keep]

            sc_r = _combine_scores(
                _score_subset_role(fm[r], p8_sub, u_sub, r, centred_vecs, vec_dim, include_base=True),
                fp,
            )
            sc_abs: list[dict[str, float]] = []
            for a in sec['absent_roles']:
                sc_abs.append(_combine_scores(
                    _score_subset_role(fm[a], p8_sub, u_sub, a, centred_vecs, vec_dim, include_base=True),
                    fp,
                ))
            n_cands = 1 + len(sc_abs)
            n_task_a_pairs += len(sc_abs)
            chance_num[doc] += 1.0 / float(n_cands)
            chance_den[doc] += 1.0

            for sc in SCORERS:
                r_val = sc_r[sc]
                a_vals = [sa[sc] for sa in sc_abs]
                for a_val in a_vals:
                    diff = r_val - a_val
                    if diff > TIE_ATOL:
                        pair_num[sc][doc] += 1.0
                    elif abs(diff) <= TIE_ATOL:
                        pair_num[sc][doc] += 0.5
                    pair_den[sc][doc] += 1.0

                max_a = max(a_vals)
                if r_val >= max_a - TIE_ATOL:
                    n_ties = sum(1 for a_val in a_vals if abs(r_val - a_val) <= TIE_ATOL)
                    top1_num[sc][doc] += 1.0 / (1.0 + n_ties)
                top1_den[sc][doc] += 1.0

    chance_boot = pd._cluster_bootstrap_ratio(
        sorted_docs, chance_num, chance_den, draws=bootstrap_draws, seed=boot_seed,
    )
    task_a: dict = {
        'n_eligible_sections': n_task_a_secs,
        'n_deletions': n_task_a_deletions,
        'n_pairs': n_task_a_pairs,
        'chance_top1': chance_boot['figure'],
    }
    for sc in SCORERS:
        task_a[sc] = {
            'missing_pair_acc': pd._cluster_bootstrap_ratio(
                sorted_docs, pair_num[sc], pair_den[sc], draws=bootstrap_draws, seed=boot_seed,
            ),
            'missing_top1_acc': pd._cluster_bootstrap_ratio(
                sorted_docs, top1_num[sc], top1_den[sc], draws=bootstrap_draws, seed=boot_seed,
            ),
            'chance_top1': chance_boot['figure'],
        }
    task_a['paired_diffs'] = {
        diff_name: pd._cluster_bootstrap_ratio_diff(
            sorted_docs,
            pair_num[sc_a],
            pair_den[sc_a],
            pair_num[sc_b],
            pair_den[sc_b],
            draws=bootstrap_draws,
            seed=boot_seed,
        )
        for diff_name, sc_a, sc_b in PAIRED_DIFF_SPECS
    }

    # --- Task B: Leave-Role-Out Section Presence Prediction (|M(sec)| >= 1) ---
    tb_scores: dict[str, list[list[float]]] = {sc: [[] for _ in range(SUBSTANTIVE_ROLES)] for sc in SCORERS}
    tb_labels: list[list[int]] = [[] for _ in range(SUBSTANTIVE_ROLES)]
    tb_doc_idx: list[list[int]] = [[] for _ in range(SUBSTANTIVE_ROLES)]

    for sec in sections:
        fold = sec['fold']
        fm = fold_models[fold]
        fp = fold_hybrid_params[fold]
        d_idx = doc_to_idx[sec['doc']]

        for r in range(SUBSTANTIVE_ROLES):
            if r in sec['present_roles']:
                if sec['n_present_roles'] < 2:
                    continue
                keep = sec['disc_roles'] != r
                p8_sub = sec['p8'][keep]
                u_sub = sec['unit_rows'][keep]
                y_val = 1
            else:
                p8_sub = sec['p8']
                u_sub = sec['unit_rows']
                y_val = 0

            comb = _combine_scores(
                _score_subset_role(fm[r], p8_sub, u_sub, r, centred_vecs, vec_dim, include_base=True),
                fp,
            )
            tb_labels[r].append(y_val)
            tb_doc_idx[r].append(d_idx)
            for sc in SCORERS:
                tb_scores[sc][r].append(comb[sc])

    u_win_by_sc_role: dict[str, list[np.ndarray]] = {sc: [] for sc in SCORERS}
    u_tot_by_sc_role: dict[str, list[np.ndarray]] = {sc: [] for sc in SCORERS}
    n_pos_by_role: list[int] = []
    n_neg_by_role: list[int] = []

    for r in range(SUBSTANTIVE_ROLES):
        lab_arr = np.asarray(tb_labels[r], dtype=np.int64)
        doc_arr = np.asarray(tb_doc_idx[r], dtype=np.int64)
        n_pos_by_role.append(int(np.sum(lab_arr == 1)))
        n_neg_by_role.append(int(np.sum(lab_arr == 0)))
        for sc in SCORERS:
            sc_arr = np.asarray(tb_scores[sc][r], dtype=np.float64)
            uw, ut = _build_doc_auc_matrices(sc_arr, lab_arr, doc_arr, n_docs, tie_atol=TIE_ATOL)
            u_win_by_sc_role[sc].append(uw)
            u_tot_by_sc_role[sc].append(ut)

    task_b = _bootstrap_task_b_metrics(
        sorted_docs,
        role_names,
        u_win_by_sc_role,
        u_tot_by_sc_role,
        n_pos_by_role,
        n_neg_by_role,
        draws=bootstrap_draws,
        seed=boot_seed,
    )
    task_b['n_sections'] = len(sections)

    return {
        'counts': {
            'docs': n_docs,
            'sections_ge1_substantive': len(sections),
            'task_a_eligible_sections': n_task_a_secs,
            'task_a_deletions': n_task_a_deletions,
            'task_a_pairs': n_task_a_pairs,
            'substantive_sentences': int(sum(s['n_sents'] for s in sections)),
        },
        'oof_fold_params': {str(k): fold_hybrid_params[k] for k in range(N_FOLDS)},
        'task_a': task_a,
        'task_b': task_b,
    }


def evaluate_verdicts(
    *,
    mv75_move_minus_base_ci_lo: float | None,
    mv75_move_minus_base_ci_hi: float | None,
    mv78_move_minus_base_delta: float | None,
    mv75_topic_minus_move_ci_lo: float | None,
    mv75_topic_minus_move_ci_hi: float | None,
    mv78_topic_minus_move_delta: float | None,
    mv75_hybrid_minus_topic_ci_lo: float | None,
    mv75_hybrid_minus_topic_ci_hi: float | None,
    mv78_hybrid_minus_topic_delta: float | None,
    mv78_student_move_minus_base_ci_lo: float | None,
    mv78_student_move_minus_base_ci_hi: float | None,
) -> dict:
    """Apply exhaustive pre-registered MV-87 verdicts across all 4 axes."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    if _gt(mv75_move_minus_base_ci_lo, 0.0) and _gt(mv78_move_minus_base_delta, 0.0):
        move_vs_base = 'move_cooc_beats_base_rate'
    elif _lt(mv75_move_minus_base_ci_hi, 0.0):
        move_vs_base = 'move_cooc_hurts_vs_base_rate'
    else:
        move_vs_base = 'move_cooc_marginal_or_mixed'

    if _gt(mv75_topic_minus_move_ci_lo, 0.0) and _gt(mv78_topic_minus_move_delta, 0.0):
        topic_vs_move = 'topic_beats_move'
    elif _lt(mv75_topic_minus_move_ci_hi, 0.0) and _lt(mv78_topic_minus_move_delta, 0.0):
        topic_vs_move = 'move_beats_topic'
    else:
        topic_vs_move = 'comparable_or_mixed'

    if _gt(mv75_hybrid_minus_topic_ci_lo, 0.0) and _gt(mv78_hybrid_minus_topic_delta, 0.0):
        hybrid_vs_topic = 'moves_add_beyond_topic'
    elif _lt(mv75_hybrid_minus_topic_ci_hi, 0.0):
        hybrid_vs_topic = 'moves_hurt_topic'
    else:
        hybrid_vs_topic = 'moves_redundant_or_marginal_vs_topic'

    if _gt(mv78_student_move_minus_base_ci_lo, 0.0):
        student_transfer = 'student_transfers_missing_moves'
    elif _lt(mv78_student_move_minus_base_ci_hi, 0.0):
        student_transfer = 'student_hurts_vs_base'
    else:
        student_transfer = 'student_weak_or_mixed_externally'

    return {
        'move_vs_base_verdict': move_vs_base,
        'topic_vs_move_verdict': topic_vs_move,
        'hybrid_vs_topic_verdict': hybrid_vs_topic,
        'student_missing_transfer_verdict': student_transfer,
    }


def run(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Execute MV-87 Step 2 (ONLY after Step 1 passes D-034 review & merges to main)."""
    out = Path(out)
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv78_dir = Path(mv78_dir)
    mv82_dir = Path(mv82_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)

    vf = verify_freeze(
        out=out,
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    role_classes = vf['role_classes']
    substantive_roles = vf['substantive_roles']
    mark_names = vf['mark_names']
    n_units_rows = int(vf['structural_counts']['bijection']['v3_units_rows'])

    # 1. Build 1-to-1 unit row mapping and stream doc-mean-centred BGE-M3 vectors
    key_to_rows, doc_to_rows, _ = pr._index_v3_units(units_path)
    mv75_sent_to_unit, _ = pr._match_sections_to_units(
        mv75_dir / 'sections_compat.jsonl', key_to_rows, 'mv75/sections_compat.jsonl',
    )
    mv82_sent_to_unit, _ = pr._match_sections_to_units(
        mv82_dir / 'sections_compat.jsonl', key_to_rows, 'mv82/sections_compat.jsonl',
    )
    needed_rows_by_doc: dict[str, set[int]] = {}
    for (doc, _sec, _sent), u_row in (*mv75_sent_to_unit.items(), *mv82_sent_to_unit.items()):
        needed_rows_by_doc.setdefault(doc, set()).add(u_row)
    _raw_vecs, centred_vecs = pr.compute_doc_centred_vectors(
        vectors_dir / 'vectors-sentence.npy',
        doc_to_rows,
        {d: sorted(rows) for d, rows in needed_rows_by_doc.items()},
        expected_rows=n_units_rows,
    )
    vec_dim = int(next(iter(centred_vecs.values())).shape[0])

    # 2. Load teacher & student records using MV-85's exact loaders
    mv75_records_base, mv75_sec_starts, mv75_total_ctx = pd._load_teacher_records(
        mv75_dir / 'sections_compat.jsonl',
        mv75_dir / 'table_compat.jsonl',
        fold_key='fold',
        role_classes=role_classes,
        mark_names=mark_names,
        source_kind='mv75',
    )
    mv82_records_base, _, _ = pd._load_teacher_records(
        mv82_dir / 'sections_compat.jsonl',
        mv82_dir / 'table_compat.jsonl',
        fold_key='mv75_fold',
        role_classes=role_classes,
        mark_names=mark_names,
        source_kind='mv82',
    )
    mv75_records = pr._attach_unit_rows(mv75_records_base, mv75_sent_to_unit, 'mv75')
    mv82_records = pr._attach_unit_rows(mv82_records_base, mv82_sent_to_unit, 'mv82')

    mv75_docs = sorted({r['doc'] for r in mv75_records})
    mv78_docs = sorted({r['doc'] for r in mv82_records})

    # 3. Teacher arms (fit 5-fold outer + inner-LOFO hybrid strictly on MV-75 teacher sections)
    mv75_teacher_secs, mv75_teacher_keys = extract_section_records(mv75_records)
    mv78_teacher_secs, mv78_teacher_keys = extract_section_records(mv82_records)
    mv75_teacher_disc = {
        (r['doc'], r['section'], r['sentence']): int(r['hard_role_idx'])
        for r in mv75_records
        if r['hard_role_idx'] is not None and 0 <= int(r['hard_role_idx']) < SUBSTANTIVE_ROLES
    }
    mv78_teacher_disc = {
        (r['doc'], r['section'], r['sentence']): int(r['hard_role_idx'])
        for r in mv82_records
        if r['hard_role_idx'] is not None and 0 <= int(r['hard_role_idx']) < SUBSTANTIVE_ROLES
    }

    t_fold_models, t_fold_hyb = _fit_all_outer_folds(mv75_teacher_secs, centred_vecs, vec_dim=vec_dim)
    mv75_teacher = evaluate_missing_move_split(
        mv75_teacher_secs, mv75_docs, t_fold_models, t_fold_hyb, centred_vecs,
        role_names=substantive_roles, vec_dim=vec_dim,
        boot_seed=MV75_BOOT_SEED, bootstrap_draws=bootstrap_draws,
    )
    mv78_teacher = evaluate_missing_move_split(
        mv78_teacher_secs, mv78_docs, t_fold_models, t_fold_hyb, centred_vecs,
        role_names=substantive_roles, vec_dim=vec_dim,
        boot_seed=MV78_BOOT_SEED, bootstrap_draws=bootstrap_draws,
    )

    # 4. MV-76 student arms (use_slice=True for MV-76 shared probs on MV-75; exact MV-85/MV-86 convention)
    mv82_mean_role, mv82_mean_marks = pd._load_student_probs_from_npz(
        mv82_dir / 'mv76_predictions.npz',
        role_classes,
        mark_names,
        expected_rows=len(mv82_records),
        label='mv82/mv76_predictions.npz',
    )
    mv75_eval_indices = [mv75_sec_starts[(r['doc'], r['section'])] + r['sentence'] for r in mv75_records]
    mv75_mean_role, mv75_mean_marks = pd._load_student_probs_from_npz(
        mv76_dir / 'predictions.npz',
        role_classes,
        mark_names,
        expected_rows=len(mv75_records),
        eval_indices=mv75_eval_indices,
        label='mv76/predictions.npz',
    )

    mv75_hard_recs = pd._make_student_records(mv75_records, mv75_mean_role, mv75_mean_marks, soft=False)
    mv75_soft_recs = pd._make_student_records(mv75_records, mv75_mean_role, mv75_mean_marks, soft=True)
    mv82_hard_recs = pd._make_student_records(mv82_records, mv82_mean_role, mv82_mean_marks, soft=False)
    mv82_soft_recs = pd._make_student_records(mv82_records, mv82_mean_role, mv82_mean_marks, soft=True)

    mv78_student: dict = {}
    mv75_student_oof: dict = {}
    for scope_name, allowed_75, allowed_78, disc_75, disc_78 in (
        ('all_student_eligible', None, None, None, None),
        ('teacher_eligible', mv75_teacher_keys, mv78_teacher_keys, mv75_teacher_disc, mv78_teacher_disc),
    ):
        mv78_student[scope_name] = {}
        mv75_student_oof[scope_name] = {}
        for mode_name, recs_75, recs_78 in (
            ('mv76_hard', mv75_hard_recs, mv82_hard_recs),
            ('mv76_soft', mv75_soft_recs, mv82_soft_recs),
        ):
            secs_75, _ = extract_section_records(recs_75, disc_role_override=disc_75, allowed_keys=allowed_75)
            secs_78, _ = extract_section_records(recs_78, disc_role_override=disc_78, allowed_keys=allowed_78)
            st_models, st_hyb = _fit_all_outer_folds(secs_75, centred_vecs, vec_dim=vec_dim)
            mv75_student_oof[scope_name][mode_name] = evaluate_missing_move_split(
                secs_75, mv75_docs, st_models, st_hyb, centred_vecs,
                role_names=substantive_roles, vec_dim=vec_dim,
                boot_seed=MV75_BOOT_SEED, bootstrap_draws=bootstrap_draws,
            )
            mv78_student[scope_name][mode_name] = evaluate_missing_move_split(
                secs_78, mv78_docs, st_models, st_hyb, centred_vecs,
                role_names=substantive_roles, vec_dim=vec_dim,
                boot_seed=MV78_BOOT_SEED, bootstrap_draws=bootstrap_draws,
            )

    # 5. Exhaustive pre-registered verdicts + student diagnostics
    def _verdicts_for_student(st_arm: dict) -> dict:
        t75_d = mv75_teacher['task_a']['paired_diffs']
        t78_d = mv78_teacher['task_a']['paired_diffs']
        st_d = st_arm['task_a']['paired_diffs']['move_minus_base']
        return evaluate_verdicts(
            mv75_move_minus_base_ci_lo=t75_d['move_minus_base']['ci_lo'],
            mv75_move_minus_base_ci_hi=t75_d['move_minus_base']['ci_hi'],
            mv78_move_minus_base_delta=t78_d['move_minus_base']['figure'],
            mv75_topic_minus_move_ci_lo=t75_d['topic_minus_move']['ci_lo'],
            mv75_topic_minus_move_ci_hi=t75_d['topic_minus_move']['ci_hi'],
            mv78_topic_minus_move_delta=t78_d['topic_minus_move']['figure'],
            mv75_hybrid_minus_topic_ci_lo=t75_d['hybrid_minus_topic']['ci_lo'],
            mv75_hybrid_minus_topic_ci_hi=t75_d['hybrid_minus_topic']['ci_hi'],
            mv78_hybrid_minus_topic_delta=t78_d['hybrid_minus_topic']['figure'],
            mv78_student_move_minus_base_ci_lo=st_d['ci_lo'],
            mv78_student_move_minus_base_ci_hi=st_d['ci_hi'],
        )

    verdicts = _verdicts_for_student(mv78_student['all_student_eligible']['mv76_soft'])
    student_verdict_diagnostics = {
        'all_student_eligible_mv76_hard': _verdicts_for_student(
            mv78_student['all_student_eligible']['mv76_hard']
        )['student_missing_transfer_verdict'],
        'teacher_eligible_mv76_soft': _verdicts_for_student(
            mv78_student['teacher_eligible']['mv76_soft']
        )['student_missing_transfer_verdict'],
        'teacher_eligible_mv76_hard': _verdicts_for_student(
            mv78_student['teacher_eligible']['mv76_hard']
        )['student_missing_transfer_verdict'],
    }

    results_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'record_sha256': vf['record_sha256'],
        'code_sha256': _code_hashes(),
        'bootstrap_draws': bootstrap_draws,
        'hybrid_w_grid': list(HYBRID_W_GRID),
        'hybrid_fixed_w': HYBRID_FIXED_W,
        'seeds': _seeds_dict(),
        'substantive_roles': substantive_roles,
        'role_classes': role_classes,
        'mark_names': mark_names,
        'structural_counts': vf['structural_counts'],
        'mv75_total_context_sentences': mv75_total_ctx,
        'vec_dim': vec_dim,
        'mv75_teacher': mv75_teacher,
        'mv78_teacher': mv78_teacher,
        'mv78_student': mv78_student,
        'mv75_student_oof_diagnostic': mv75_student_oof,
        'verdicts': verdicts,
        'student_missing_transfer_verdict_diagnostics': student_verdict_diagnostics,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-87: D-112 v3 Stage-1 Missing-Move & Section Move-Composition Discovery (G-05 test).'
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--mv75', type=Path, default=MV75_DIR)
        sp.add_argument('--mv76', type=Path, default=MV76_DIR)
        sp.add_argument('--mv78', type=Path, default=MV78_DIR)
        sp.add_argument('--mv82', type=Path, default=MV82_DIR)
        sp.add_argument('--units', type=Path, default=UNITS_PATH)
        sp.add_argument('--vectors', type=Path, default=VECTORS_DIR)
        sp.add_argument('--mv33', type=Path, default=MV33_DIR)
        sp.add_argument('--record', type=Path, default=RECORD)
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(
            mv75_dir=args.mv75,
            mv76_dir=args.mv76,
            mv78_dir=args.mv78,
            mv82_dir=args.mv82,
            units_path=args.units,
            vectors_dir=args.vectors,
            mv33_dir=args.mv33,
            out=args.out,
            record_path=args.record,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv75_dir=args.mv75,
            mv76_dir=args.mv76,
            mv78_dir=args.mv78,
            mv82_dir=args.mv82,
            units_path=args.units,
            vectors_dir=args.vectors,
            mv33_dir=args.mv33,
            record_path=args.record,
        )
        summary = {k: v for k, v in res.items() if k != 'freeze'}
        print(json.dumps(summary, indent=2))
        return 0
    if args.cmd == 'run':
        res = run(
            out=args.out,
            mv75_dir=args.mv75,
            mv76_dir=args.mv76,
            mv78_dir=args.mv78,
            mv82_dir=args.mv82,
            units_path=args.units,
            vectors_dir=args.vectors,
            mv33_dir=args.mv33,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
        summary = {
            'row': res['row'],
            'gate': res['gate'],
            'results_sha256': res['results_sha256'],
            'verdicts': res['verdicts'],
            'student_missing_transfer_verdict_diagnostics': res['student_missing_transfer_verdict_diagnostics'],
        }
        print(json.dumps(summary, indent=2))
        return 0
    raise SystemExit(f'unknown command: {args.cmd}')


if __name__ == '__main__':
    raise SystemExit(main())
