"""MV-93: D-112 5x MV-84 & BGE-M3 G-05 Operational Rescue & Contextual Grounding Discovery.

Pure-CPU Track R discovery directly following audited MV-90 (PR #1555) and MV-91 (PR #1557) under
D-115 and Diagnosing Round 176 (D-012). Tests whether operational rescue mechanisms across Parts A,
B, and C lift fast-layer 5x MV-84 + stored BGE-M3 signals to docs/architecture.md §6's G-05 bars
(Precision >= 0.70 @ Recall >= 0.50 AND <= 1.0 false flag per unperturbed document) and actionable
D-091 unsupported-claim volume (<= 10.0 flags/doc with kappa >= 0.60, ci_lo >= 0.50) at $0.00 USD
cloud spend, 0 GPU fits, and 0 LLM requests.

Strictly LLM-built/provisional (D-110, D-112, D-115, D-034, D-039, D-040, D-091) — NOT a G-05 pass,
NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing
for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 12 pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/bijection integrity.
They NEVER inspect or summarize any real-data role labels, mark labels, prediction probabilities,
vector values, or mv90/mv91 results.json contents, and NEVER call ``numpy.load``. Step 1 writes
strictly 1 private file: ``/work/embed-write/output/moves/mv93-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_5x_g05_operational_rescue freeze --out /work/embed-write/output/moves/mv93-r313
    python -m experiments.d112_5x_g05_operational_rescue verify-freeze --out /work/embed-write/output/moves/mv93-r313
    python -m experiments.d112_5x_g05_operational_rescue run --out /work/embed-write/output/moves/mv93-r313

Memory: memory-maps ``vectors-sentence.npy`` one document at a time (O(doc_sents * 1024) RAM);
operates on 6,037 rows x 1,024 dims (< 40 MB RAM) with Woodbury primal-dual L2-logistic fits.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np

from experiments import d112_5x_g05_operational_discovery as g05
from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_missing_move_discovery as mm
from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import membership
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-93'
GATE = 'd112_5x_g05_operational_rescue'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-5x-g05-operational-rescue-v1'

MV84_DIR = g05.MV84_DIR
MV90_RESULTS_PATH = Path('/work/embed-write/output/moves/mv90-r313/results.json')
MV91_RESULTS_PATH = Path('/work/embed-write/output/moves/mv91-r313/results.json')
UNITS_PATH = g05.UNITS_PATH
VECTORS_DIR = g05.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv93-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = g05.NUM_ROLES
SUBSTANTIVE_ROLES = g05.SUBSTANTIVE_ROLES
OTHER_ROLE_IDX = g05.OTHER_ROLE_IDX
NUM_MARKS = g05.NUM_MARKS
N_FOLDS = g05.N_FOLDS
MIN_PARA_SENTS = g05.MIN_PARA_SENTS
MIN_ELIGIBLE_PARAS = g05.MIN_ELIGIBLE_PARAS

BOOTSTRAP_DRAWS = 2000
PART_A_PERTURB_SEED = g05.PART_A_PERTURB_SEED  # 91001 verbatim MV-91 Task A1
PART_A_INSERT_SEED = 93001
PART_A_SEED = 93100
PART_B_SEED = 93200
PART_C_SEED = 93300

TIE_ATOL = g05.TIE_ATOL
NORM_ATOL = g05.NORM_ATOL
STD_ATOL = g05.STD_ATOL
LOGISTIC_GTOL = g05.LOGISTIC_GTOL
LOGISTIC_MAX_ITER = g05.LOGISTIC_MAX_ITER
PARITY_ATOL = 1e-12

PARA_STD_FLOOR = 0.05
PLACEMENT_LOGISTIC_LAMBDA = 1.0
HIGH_CONF_MARK_MAX_PROB = 0.20

G05_MIN_PRECISION = g05.G05_MIN_PRECISION
G05_MIN_RECALL = g05.G05_MIN_RECALL
G05_MAX_FF_PER_DOC = g05.G05_MAX_FF_PER_DOC

PART_B_SUBSET_MIN_PRECISION = 0.85
PART_B_SUBSET_MIN_RECALL = 0.30
PART_B_SUBSET_MAX_FF_PER_DOC = 1.2

PART_C_MAX_FLAGS_PER_DOC = 10.0
PART_C_MIN_KAPPA = 0.60
PART_C_MIN_KAPPA_CI_LO = 0.50

UNSUPPORTED_ROLES = g05.UNSUPPORTED_ROLES
FINDING_ROLE = g05.FINDING_ROLE
METHOD_ROLE = 'describe_method_or_procedure'

PART_A_PRIMARY_ARMS = ('bge_centred_loo', 'bge_para_zscore', 'bge_top2_margin', 'placement_rescue_oof')
PART_A_RESCUE_ARMS = ('bge_para_zscore', 'bge_top2_margin', 'placement_rescue_oof')
PART_A_SECONDARY_ARMS = ('bge_local_adj',)

PART_B_BASE_ARMS = ('length_base_rate', 'mv84_move_cooc', 'bge_topic', 'hybrid_oof')
PART_B_POLICIES = (
    'per_role_calibrated_oof',
    'top1_per_section',
    'len_gated_ge5',
    'len_gated_ge8',
    'len_gated_ge5_top1',
)

PART_C_RULES = ('C0', 'C1', 'C2', 'C3', 'C4', 'C5', 'C5_high_conf')
PART_C_RESCUE_RULES = ('C1', 'C2', 'C3', 'C4', 'C5', 'C5_high_conf')

MV90_SHA256: dict[str, str] = {
    'results.json': '78e11937dfb0060e7e8903ff8edd998c75f808dd10fae651c1693df260292e03',
}
MV91_SHA256: dict[str, str] = {
    'results.json': 'cd19afd4859fbd49650d76fbd0f33dfb45f7b05b1bbda1b6e98cfc48cd6a3b02',
}
DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': g05.MV84_SHA256,
    'mv90': MV90_SHA256,
    'mv91': MV91_SHA256,
    'v3_units': pr.V3_UNITS_SHA256,
    'v3_vectors': pr.V3_VECTORS_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 5x MV-84 & BGE-M3 G-05 operational rescue & contextual '
    'grounding discovery (Diagnosing Round 176, D-012, D-115; D-110, D-112, D-034, D-039, D-040, D-091) '
    'on D-023-audited MV-84 (6,037 zero-overlap eval sentences / 24 docs / 327 unique sections / 5 verbatim '
    'folds) + stored BGE-M3 vectors + pinned MV-90/MV-91 results. NOT a G-05 pass and NOT MV-46 final '
    'operator-edited scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, '
    'MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-93 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'placement_rescue_verdict': {
        'target': 'Part A1 (1:1 perturbed-doc) position-invariant rescue arms {bge_para_zscore, bge_top2_margin, placement_rescue_oof}',
        'placement_rescued_to_g05_bar': (
            'at least one rescue arm achieves precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'placement_improved_but_still_below_g05_bar': (
            'no rescue arm clears G-05 bar, AND at least one rescue arm beats bge_centred_loo on BOTH '
            'delta_pr_auc (ci_lo > 0.0) AND delta_recall_at_1ff (ci_lo > 0.0)'
        ),
        'placement_unrescued_confirm_slow_layer': 'otherwise',
    },
    'missing_move_rescue_verdict': {
        'target': 'Part B hybrid_oof policies {per_role_calibrated_oof, top1_per_section, len_gated_ge5, len_gated_ge8, len_gated_ge5_top1}',
        'missing_move_rescued_to_g05_bar': (
            'at least one policy beats length_base_rate on pr_auc (ci_lo > 0.0; base hybrid_oof vs '
            'length_base_rate for per_role_calibrated_oof) AND achieves precision_at_r50 >= 0.70 '
            'AND recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'missing_move_high_precision_subset_viable': (
            'no policy clears G-05 bar, AND at least one policy beats length_base_rate on pr_auc '
            '(ci_lo > 0.0) AND achieves precision_at_1ff >= 0.85 AND recall_at_1ff >= 0.30 '
            'AND realized_ff_per_doc_at_1ff <= 1.2'
        ),
        'missing_move_below_bar_confirm_slow_layer': 'otherwise',
    },
    'unsupported_rescue_verdict': {
        'target': 'Part C contextual & confidence-gated rules {C1, C2, C3, C4, C5, C5_high_conf}',
        'unsupported_rescued_actionable_and_faithful': (
            'at least one rule achieves MV-84 flags_per_doc <= 10.0 AND primary kappa >= 0.60 '
            'AND kappa_ci_lo >= 0.50'
        ),
        'unsupported_volume_reduced_below_kappa_bar': (
            'at least one rule achieves MV-84 flags_per_doc <= 10.0 (but fails kappa >= 0.60 or kappa_ci_lo >= 0.50)'
        ),
        'unsupported_still_high_volume_needs_slow_layer': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(g05.__file__).name: mtm._sha256_file(g05.__file__),
        Path(mm.__file__).name: mtm._sha256_file(mm.__file__),
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(membership.__file__).name: mtm._sha256_file(membership.__file__),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_perturb': PART_A_PERTURB_SEED,
        'part_a_insert': PART_A_INSERT_SEED,
        'part_a_boot': PART_A_SEED,
        'part_b_boot': PART_B_SEED,
        'part_c_boot': PART_C_SEED,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-93 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_rescue verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-93 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_rescue run '
            f'--out {out}{rec_flag}'
        ),
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/pred/vector/results reads, ZERO np.load) -----------

def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 12 pinned upstream files (raw-byte hashes only for mv90/mv91 results.json) & structural integrity."""
    mv90_results_path = Path(mv90_results_path)
    mv91_results_path = Path(mv91_results_path)
    exp = expected_sha256 or {}

    base_exp = {
        k: exp[k] for k in ('mv84', 'v3_units', 'v3_vectors') if k in exp
    } if expected_sha256 is not None else None
    base_ver = g05.verify_inputs(
        mv84_dir=mv84_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=base_exp,
    )

    # Hash mv90/results.json and mv91/results.json as raw bytes ONLY — NEVER parse in Step 1!
    mv90_sha = pd._verify_file_hashes(
        mv90_results_path.parent, (mv90_results_path.name,), exp.get('mv90'), 'mv90',
    )
    mv91_sha = pd._verify_file_hashes(
        mv91_results_path.parent, (mv91_results_path.name,), exp.get('mv91'), 'mv91',
    )
    upstream_sha256 = {
        'mv84': base_ver['upstream_sha256']['mv84'],
        'mv90': {mv90_results_path.name: mv90_sha[mv90_results_path.name]},
        'mv91': {mv91_results_path.name: mv91_sha[mv91_results_path.name]},
        'v3_units': base_ver['upstream_sha256']['v3_units'],
        'v3_vectors': base_ver['upstream_sha256']['v3_vectors'],
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': base_ver['role_classes'],
        'substantive_roles': base_ver['substantive_roles'],
        'mark_names': base_ver['mark_names'],
        'structural_counts': base_ver['structural_counts'],
    }


def freeze(
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Step 1 D-034 freeze: write strictly freeze.json (+ optional preregistration record). ZERO np.load."""
    out = Path(out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(mtm.REPO) and not resolved_out.is_relative_to(mtm.REPO / 'output'):
        raise SystemExit('refused: output folder must lie outside tracked repository files (use output/...)')
    if (out / 'results.json').exists():
        raise SystemExit(f'refused: Step 2 results.json already exists at {out / "results.json"}')
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        expected_sha256=expected_sha256,
    )
    code_sha = _code_hashes()
    step2_cmds = _step2_commands(out, record_path)

    solver_spec = {
        'algorithm': 'damped_newton_irls_with_armijo_backtracking',
        'gtol': LOGISTIC_GTOL,
        'max_iter': LOGISTIC_MAX_ITER,
        'armijo_c1': g05.ARMIJO_C1,
        'armijo_beta': g05.ARMIJO_BETA,
        'intercept_penalized': False,
        'placement_rescue_lambda': PLACEMENT_LOGISTIC_LAMBDA,
        'lambda_len': g05.LAMBDA_LEN,
        'lambda_move': g05.LAMBDA_MOVE,
        'lambda_topic': g05.LAMBDA_TOPIC,
        'woodbury_dim_threshold': g05.WOODBURY_DIM_THRESHOLD,
        'para_std_floor': PARA_STD_FLOOR,
    }
    part_c_spec = {
        'rules': list(PART_C_RULES),
        'rescue_rules': list(PART_C_RESCUE_RULES),
        'unsupported_roles': sorted(UNSUPPORTED_ROLES),
        'finding_role': FINDING_ROLE,
        'method_grounding_role': METHOD_ROLE,
        'high_conf_mark_max_prob': HIGH_CONF_MARK_MAX_PROB,
        'mv90_role_cutoff_source': 'block2_calibration_and_triage.full_5x.role.selective_triage.g04_10pct_policy.fold_taus',
        'primary_agreement_masks': {
            'C0_C1_C2_C3_C4': 'teacher_role is not None and cites_source is not None and hedged is not None',
            'C5_C5_high_conf': 'fully_agreed_paras (every eval sentence in paragraph has agreed role, cites_source, quantified, hedged)',
        },
        'secondary_diagnostics': {
            'C3_C4': 'accepted_subset (p_role_max >= tau_k) + all_eval_vs_teacher',
            'C5_C5_high_conf': 'all_paras',
        },
    }

    freeze_obj = {
        'gate': GATE,
        'row': ROW,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'mv90_results_parsed': False,
        'mv91_results_parsed': False,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'part_a_primary_arms': list(PART_A_PRIMARY_ARMS),
        'part_a_secondary_arms': list(PART_A_SECONDARY_ARMS),
        'part_b_base_arms': list(PART_B_BASE_ARMS),
        'part_b_policies': list(PART_B_POLICIES),
        'part_c_spec': part_c_spec,
        'g05_bars': {
            'min_precision': G05_MIN_PRECISION,
            'min_recall': G05_MIN_RECALL,
            'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
        },
        'part_b_subset_bars': {
            'min_precision_at_1ff': PART_B_SUBSET_MIN_PRECISION,
            'min_recall_at_1ff': PART_B_SUBSET_MIN_RECALL,
            'max_realized_ff_per_doc_at_1ff': PART_B_SUBSET_MAX_FF_PER_DOC,
        },
        'part_c_bars': {
            'max_flags_per_doc': PART_C_MAX_FLAGS_PER_DOC,
            'min_kappa': PART_C_MIN_KAPPA,
            'min_kappa_ci_lo': PART_C_MIN_KAPPA_CI_LO,
        },
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'tie_atol': TIE_ATOL,
        'norm_atol': NORM_ATOL,
        'std_atol': STD_ATOL,
        'parity_atol': PARITY_ATOL,
        'solver_spec': solver_spec,
        'seeds': _seeds_dict(),
        'structural_counts': verified['structural_counts'],
        'verdict_rules': VERDICT_RULES,
        'step2_preconditions': STEP2_PRECONDITIONS,
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': code_sha,
        'step2_commands': step2_cmds,
    }

    frz_path = out / 'freeze.json'
    mtm._atomic_json(frz_path, freeze_obj)
    frz_sha = mtm._sha256_file(frz_path)

    record_sha = None
    if record_path is not None:
        record_path = Path(record_path)
        record_obj = {
            **freeze_obj,
            'status': (
                'Step 1 review-gated D-034 freeze (Diagnosing Round 176, D-012, D-115; D-110, D-112, D-039, '
                'D-040, D-091). Strictly LLM-built provisional 5x MV-84 & BGE-M3 G-05 operational rescue & '
                'contextual grounding discovery. Strict Step-1 blindness: zero real-data label/prediction/'
                'vector-value/results reads, zero np.load calls, zero GPU fits, zero LLM requests, $0.00 USD. '
                'NOT a G-05 pass, NOT MV-46 final scheme, decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'freeze_sha256': frz_sha,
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
        'mv90_results_parsed': False,
        'mv91_results_parsed': False,
        'cloud_spend_usd': 0.0,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-93 Step 1 freeze (ZERO label/pred/vector/results reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv93/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    if (
        frz.get('predictions_npz_loaded') is not False
        or frz.get('vectors_npy_loaded') is not False
        or frz.get('labels_inspected') is not False
        or frz.get('mv90_results_parsed') is not False
        or frz.get('mv91_results_parsed') is not False
    ):
        raise SystemExit(
            'refused: Step 1 freeze.json must record predictions_npz_loaded=false, '
            'vectors_npy_loaded=false, labels_inspected=false, mv90_results_parsed=false, '
            'and mv91_results_parsed=false'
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
    req_groups = {'mv84', 'mv90', 'mv91', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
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
        rec_body = {k: v for k, v in rec.items() if k not in ('status', 'freeze_sha256')}
        if rec_body != frz:
            raise SystemExit('refused: preregistration record body does not match freeze.json')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'vectors_npy_loaded': False,
        'labels_inspected': False,
        'mv90_results_parsed': False,
        'mv91_results_parsed': False,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Step 2 mathematical primitives (safe -inf handling & paired operational diffs) -------------------------------

def _prepare_tie_groups_safe(scores: np.ndarray, tie_atol: float = TIE_ATOL) -> tuple[np.ndarray, np.ndarray, int]:
    """Sort scores descending and assign tie-group indices 0..G-1 without -inf subtraction warnings."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0
    order = np.argsort(-s, kind='mergesort')
    s_sorted = s[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        a = s_sorted[1:]
        b = s_sorted[:-1]
        a_ninf = np.isneginf(a)
        b_ninf = np.isneginf(b)
        both_ninf = a_ninf & b_ninf
        either_ninf = a_ninf | b_ninf
        # Only subtract finite pairs to avoid RuntimeWarning on -inf - (-inf)
        safe_a = np.where(either_ninf, 0.0, a)
        safe_b = np.where(either_ninf, 0.0, b)
        change[1:] = np.where(both_ninf, False, np.where(either_ninf, True, np.abs(safe_a - safe_b) > tie_atol))
    group_id = np.cumsum(change) - 1
    n_groups = int(group_id[-1]) + 1
    return order, group_id, n_groups


def _select_tau_for_recall_safe(
    train_scores: np.ndarray,
    train_y: np.ndarray,
    *,
    target_recall: float = G05_MIN_RECALL,
) -> float:
    """Highest finite threshold achieving recall >= target_recall (never flags -inf suppressed items)."""
    s = np.asarray(train_scores, dtype=np.float64)
    yv = np.asarray(train_y, dtype=np.int8)
    pos_scores = s[yv == 1]
    if len(pos_scores) == 0:
        return float('inf')
    pos_desc = np.sort(pos_scores)[::-1]
    k_need = max(1, min(len(pos_desc), int(math.ceil(target_recall * len(pos_desc) - 1e-12))))
    tau = float(pos_desc[k_need - 1])
    if math.isinf(tau) and tau < 0.0:
        fin = s[np.isfinite(s)]
        return float(np.min(fin)) - 1.0 if len(fin) > 0 else float('inf')
    return tau


def _select_tau_for_ff_budget_safe(
    train_scores: np.ndarray,
    train_y: np.ndarray,
    train_n_docs: int,
    *,
    max_ff_per_doc: float = G05_MAX_FF_PER_DOC,
) -> float:
    """Lowest finite threshold achieving unperturbed FF/doc <= max_ff_per_doc (never flags -inf items)."""
    s = np.asarray(train_scores, dtype=np.float64)
    yv = np.asarray(train_y, dtype=np.int8)
    fin_s = s[np.isfinite(s)]
    if len(fin_s) == 0 or train_n_docs <= 0:
        return float(np.min(fin_s)) if len(fin_s) > 0 else float('inf')
    neg_scores = s[(yv == 0) & np.isfinite(s)]
    if len(neg_scores) == 0:
        return float(np.min(fin_s))
    max_fp = int(math.floor(max_ff_per_doc * float(train_n_docs) + 1e-12))
    if len(neg_scores) <= max_fp:
        return float(np.min(fin_s))

    neg_asc = np.sort(neg_scores)
    cands = np.unique(fin_s)
    cands = np.append(cands, float(cands[-1]) + 1.0)
    fp_counts = len(neg_asc) - np.searchsorted(neg_asc, cands, side='left')
    valid = np.flatnonzero(fp_counts <= max_fp)
    if len(valid) == 0:
        return float(cands[-1])
    return float(cands[int(valid[0])])


def _json_safe_tau(tau: float) -> float | None:
    return float(tau) if math.isfinite(tau) else None


def _compute_oof_flags(
    scores: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    max_ff_per_doc: float = G05_MAX_FF_PER_DOC,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | None], dict[str, float | None]]:
    """Compute strictly OOF flag_r50 and flag_1ff arrays and per-fold thresholds."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    sorted_docs = sorted(all_docs)
    tau_r50_by_fold: dict[str, float | None] = {}
    tau_1ff_by_fold: dict[str, float | None] = {}
    flag_r50 = np.zeros(len(s), dtype=np.int8)
    flag_1ff = np.zeros(len(s), dtype=np.int8)

    for k in range(n_folds):
        tr_mask = f_arr != k
        va_mask = f_arr == k
        tr_docs = [d for d in sorted_docs if fold_of_doc[d] != k]
        tau_r50 = _select_tau_for_recall_safe(s[tr_mask], yv[tr_mask], target_recall=G05_MIN_RECALL)
        tau_1ff = _select_tau_for_ff_budget_safe(
            s[tr_mask], yv[tr_mask], len(tr_docs), max_ff_per_doc=max_ff_per_doc,
        )
        tau_r50_by_fold[str(k)] = _json_safe_tau(tau_r50)
        tau_1ff_by_fold[str(k)] = _json_safe_tau(tau_1ff)
        if np.any(va_mask):
            va_s = s[va_mask]
            fin = np.isfinite(va_s)
            flag_r50[va_mask] = (fin & (va_s >= tau_r50)).astype(np.int8)
            flag_1ff[va_mask] = (fin & (va_s >= tau_1ff)).astype(np.int8)
    return flag_r50, flag_1ff, tau_r50_by_fold, tau_1ff_by_fold


def _summarize_operational_from_flags(
    scores: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    flag_r50: np.ndarray,
    flag_1ff: np.ndarray,
    *,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
    oof_thresholds: dict,
) -> dict:
    """Compute G-05 operational metrics and whole-document cluster bootstrap CIs from OOF scores & flags."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    p_doc = np.bincount(row_doc_idx, weights=(yv == 1).astype(np.float64), minlength=n_docs)
    n_doc = np.bincount(row_doc_idx, weights=(yv == 0).astype(np.float64), minlength=n_docs)
    tp_r50_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_r50 == 1)).astype(np.float64), minlength=n_docs)
    fp_r50_doc = np.bincount(row_doc_idx, weights=((yv == 0) & (flag_r50 == 1)).astype(np.float64), minlength=n_docs)
    tp_1ff_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_1ff == 1)).astype(np.float64), minlength=n_docs)
    fp_1ff_doc = np.bincount(row_doc_idx, weights=((yv == 0) & (flag_1ff == 1)).astype(np.float64), minlength=n_docs)

    def _ratio_point(num_vec: np.ndarray, den_vec: np.ndarray) -> float | None:
        den = float(den_vec.sum())
        return float(num_vec.sum() / den) if den > 0.0 else None

    ones_doc = np.ones(n_docs, dtype=np.float64)
    order, group_id, n_groups = _prepare_tie_groups_safe(s)
    y_sorted = yv[order].astype(np.float64)
    doc_idx_sorted = row_doc_idx[order]
    pr_fig, roc_fig = g05._weighted_pr_roc_auc_from_groups(
        y_sorted, group_id, n_groups, np.ones(len(s), dtype=np.float64),
    )

    figs = {
        'precision_at_r50': _ratio_point(tp_r50_doc, tp_r50_doc + fp_r50_doc),
        'recall_at_r50': _ratio_point(tp_r50_doc, p_doc),
        'unperturbed_ff_per_doc_at_r50': _ratio_point(fp_r50_doc, ones_doc),
        'recall_at_1ff': _ratio_point(tp_1ff_doc, p_doc),
        'precision_at_1ff': _ratio_point(tp_1ff_doc, tp_1ff_doc + fp_1ff_doc),
        'realized_ff_per_doc_at_1ff': _ratio_point(fp_1ff_doc, ones_doc),
        'pr_auc': pr_fig,
        'roc_auc': roc_fig,
    }

    rng = np.random.default_rng(bootstrap_seed)
    boot_vals: dict[str, list[float]] = {k: [] for k in figs}
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            p_tot = float(w_doc @ p_doc)
            tp50 = float(w_doc @ tp_r50_doc)
            fp50 = float(w_doc @ fp_r50_doc)
            tp1 = float(w_doc @ tp_1ff_doc)
            fp1 = float(w_doc @ fp_1ff_doc)
            if tp50 + fp50 > 0.0:
                boot_vals['precision_at_r50'].append(tp50 / (tp50 + fp50))
            if p_tot > 0.0:
                boot_vals['recall_at_r50'].append(tp50 / p_tot)
                boot_vals['recall_at_1ff'].append(tp1 / p_tot)
            boot_vals['unperturbed_ff_per_doc_at_r50'].append(fp50 / float(n_docs))
            if tp1 + fp1 > 0.0:
                boot_vals['precision_at_1ff'].append(tp1 / (tp1 + fp1))
            boot_vals['realized_ff_per_doc_at_1ff'].append(fp1 / float(n_docs))

            w_sorted = w_doc[doc_idx_sorted]
            pr_b, roc_b = g05._weighted_pr_roc_auc_from_groups(y_sorted, group_id, n_groups, w_sorted)
            if pr_b is not None:
                boot_vals['pr_auc'].append(pr_b)
            if roc_b is not None:
                boot_vals['roc_auc'].append(roc_b)

    out = {k: g05._summarize_boot_vals(figs[k], boot_vals[k], n_docs) for k in figs}
    out['max_recall_at_1ff_per_doc'] = dict(out['recall_at_1ff'])
    out['counts'] = {
        'n_positives': int(p_doc.sum()),
        'n_negatives': int(n_doc.sum()),
        'n_docs': n_docs,
        'tp_at_r50': int(tp_r50_doc.sum()),
        'fp_at_r50': int(fp_r50_doc.sum()),
        'tp_at_1ff': int(tp_1ff_doc.sum()),
        'fp_at_1ff': int(fp_1ff_doc.sum()),
    }
    out['oof_thresholds'] = oof_thresholds
    return out


def evaluate_oof_operational_metrics_safe(
    scores: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    folds: np.ndarray,
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_A_SEED,
) -> dict:
    """Strictly OOF threshold selection + G-05 operational metrics (safe for -inf suppressed scores)."""
    flag_r50, flag_1ff, tau_r50_by_fold, tau_1ff_by_fold = _compute_oof_flags(
        scores, y, folds, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=n_folds,
    )
    return _summarize_operational_from_flags(
        scores, y, docs, flag_r50, flag_1ff,
        all_docs=all_docs,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
        oof_thresholds={
            'tau_r50_by_fold': tau_r50_by_fold,
            'tau_1ff_by_fold': tau_1ff_by_fold,
        },
    )


def paired_pr_auc_diff_bootstrap_safe(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    *,
    all_docs: list[str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_B_SEED,
) -> dict:
    """Paired whole-document cluster bootstrap for PR-AUC(A) - PR-AUC(B) (safe for -inf scores)."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    ord_a, grp_a, ng_a = _prepare_tie_groups_safe(sa)
    ord_b, grp_b, ng_b = _prepare_tie_groups_safe(sb)
    ya_s, da_s = yv[ord_a], row_doc_idx[ord_a]
    yb_s, db_s = yv[ord_b], row_doc_idx[ord_b]
    ones = np.ones(len(sa), dtype=np.float64)
    pra, _ = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, ones)
    prb, _ = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, ones)
    fig = (pra - prb) if (pra is not None and prb is not None) else None

    rng = np.random.default_rng(bootstrap_seed)
    vals: list[float] = []
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            pa, _ = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, w_doc[da_s])
            pb, _ = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, w_doc[db_s])
            if pa is not None and pb is not None:
                vals.append(pa - pb)
    return g05._summarize_boot_vals(fig, vals, n_docs)


def paired_operational_diff_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    folds: np.ndarray,
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_A_SEED,
) -> dict:
    """Paired whole-document cluster bootstrap for delta_pr_auc and delta_recall_at_1ff (A - B)."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    _, flag_1ff_a, _, _ = _compute_oof_flags(
        sa, yv, folds, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=n_folds,
    )
    _, flag_1ff_b, _, _ = _compute_oof_flags(
        sb, yv, folds, all_docs=all_docs, fold_of_doc=fold_of_doc, n_folds=n_folds,
    )

    p_doc = np.bincount(row_doc_idx, weights=(yv == 1).astype(np.float64), minlength=n_docs)
    tpa_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_1ff_a == 1)).astype(np.float64), minlength=n_docs)
    tpb_doc = np.bincount(row_doc_idx, weights=((yv == 1) & (flag_1ff_b == 1)).astype(np.float64), minlength=n_docs)
    p_sum = float(p_doc.sum())
    r1_diff_fig = float((tpa_doc.sum() - tpb_doc.sum()) / p_sum) if p_sum > 0.0 else None

    ord_a, grp_a, ng_a = _prepare_tie_groups_safe(sa)
    ord_b, grp_b, ng_b = _prepare_tie_groups_safe(sb)
    yf = yv.astype(np.float64)
    ya_s, da_s = yf[ord_a], row_doc_idx[ord_a]
    yb_s, db_s = yf[ord_b], row_doc_idx[ord_b]
    ones = np.ones(len(sa), dtype=np.float64)
    pra, _ = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, ones)
    prb, _ = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, ones)
    pr_diff_fig = (pra - prb) if (pra is not None and prb is not None) else None

    rng = np.random.default_rng(bootstrap_seed)
    pr_vals: list[float] = []
    r1_vals: list[float] = []
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            pa, _ = g05._weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, w_doc[da_s])
            pb, _ = g05._weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, w_doc[db_s])
            if pa is not None and pb is not None:
                pr_vals.append(pa - pb)
            p_tot = float(w_doc @ p_doc)
            if p_tot > 0.0:
                r1_vals.append(float((w_doc @ tpa_doc - w_doc @ tpb_doc) / p_tot))

    return {
        'delta_pr_auc': g05._summarize_boot_vals(pr_diff_fig, pr_vals, n_docs),
        'delta_recall_at_1ff': g05._summarize_boot_vals(r1_diff_fig, r1_vals, n_docs),
    }


# --- Part A: G-05 Misplaced-Move Operational Rescue --------------------------------------------------------------

def _para_zscore_scores_for_section(
    paras: dict[int, list[dict]],
    u_bge: dict[tuple[int, int], float],
    p_bge: dict[tuple[int, int, int], float],
    *,
    std_floor: float = PARA_STD_FLOOR,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int], float]]:
    """Compute paragraph-dispersion-normalized bge_para_zscore with std_p independent of s on perturbed dest."""
    para_ids = sorted(paras)
    std_by_p: dict[int, float] = {}
    for p_id in para_ids:
        vecs = [r['bge_vec'] for r in paras[p_id]]
        s_sum = np.sum(vecs, axis=0)
        cnt = len(vecs)
        loo_sims = [
            pr.score_bge_loo(v, s_sum - v, cnt - 1, norm_atol=NORM_ATOL)
            for v in vecs
        ]
        sd = float(np.std(loo_sims, ddof=0))
        std_by_p[p_id] = max(sd if math.isfinite(sd) else 0.0, std_floor)

    u_z = {k: float(val / std_by_p[k[0]]) for k, val in u_bge.items()}
    p_z = {k: float(val / std_by_p[k[2]]) for k, val in p_bge.items()}
    return u_z, p_z


def _top2_and_local_adj_for_section(
    paras: dict[int, list[dict]],
) -> tuple[
    dict[tuple[int, int], float],
    dict[tuple[int, int, int], float],
    dict[tuple[int, int], float],
    dict[tuple[int, int, int], float],
    dict[int, np.ndarray],
]:
    """Compute position-invariant bge_top2_margin and per-sentence top2_by_p (for bge_local_adj)."""
    para_ids = sorted(paras)
    unit_by_p: dict[int, np.ndarray] = {}
    for p_id in para_ids:
        unit_by_p[p_id] = np.stack([g05._unit_vec(r['bge_vec'], norm_atol=NORM_ATOL) for r in paras[p_id]], axis=0)

    def _top2_mean(sims: np.ndarray) -> float:
        if len(sims) == 0:
            return 0.0
        if len(sims) == 1:
            return float(sims[0])
        # Largest 2 cosines without full sort
        top2 = np.partition(sims, len(sims) - 2)[-2:]
        return float(np.mean(top2))

    u_top2: dict[tuple[int, int], float] = {}
    p_top2: dict[tuple[int, int, int], float] = {}
    u_best_other_top2: dict[tuple[int, int], float] = {}
    p_best_other_top2: dict[tuple[int, int, int], float] = {}

    for p_home in para_ids:
        u_mat_home = unit_by_p[p_home]
        n_home = len(u_mat_home)
        for local_i in range(n_home):
            u_s = u_mat_home[local_i]
            top2_by_p: dict[int, float] = {}
            for p_id in para_ids:
                if p_id == p_home:
                    sims = u_mat_home @ u_s
                    # Exclude self
                    mask = np.ones(n_home, dtype=bool)
                    mask[local_i] = False
                    top2_by_p[p_id] = _top2_mean(sims[mask])
                else:
                    top2_by_p[p_id] = _top2_mean(unit_by_p[p_id] @ u_s)

            best_other_home = max(top2_by_p[p_id] for p_id in para_ids if p_id != p_home)
            u_best_other_top2[(p_home, local_i)] = float(best_other_home)
            u_top2[(p_home, local_i)] = float(best_other_home - top2_by_p[p_home])

            for p_dest in para_ids:
                if p_dest == p_home:
                    continue
                best_other_dest = max(top2_by_p[p_id] for p_id in para_ids if p_id != p_dest)
                p_best_other_top2[(p_home, local_i, p_dest)] = float(best_other_dest)
                p_top2[(p_home, local_i, p_dest)] = float(best_other_dest - top2_by_p[p_dest])

    return u_top2, p_top2, u_best_other_top2, p_best_other_top2, unit_by_p


def _mean_adj_sim_unperturbed(unit_mat: np.ndarray, pos: int) -> float:
    u_s = unit_mat[pos]
    sims: list[float] = []
    if pos > 0:
        sims.append(float(u_s @ unit_mat[pos - 1]))
    if pos + 1 < len(unit_mat):
        sims.append(float(u_s @ unit_mat[pos + 1]))
    return float(np.mean(sims)) if sims else 0.0


def _mean_adj_sim_inserted(u_s: np.ndarray, dest_unit_mat: np.ndarray, insert_pos: int) -> float:
    sims: list[float] = []
    if insert_pos > 0:
        sims.append(float(u_s @ dest_unit_mat[insert_pos - 1]))
    if insert_pos < len(dest_unit_mat):
        sims.append(float(u_s @ dest_unit_mat[insert_pos]))
    return float(np.mean(sims)) if sims else 0.0


def _fit_placement_rescue_oof(
    x_mat: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    lam: float = PLACEMENT_LOGISTIC_LAMBDA,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Strictly OOF 4-feature L2-logistic regression (exact Newton-IRLS, gtol=1e-12, standardized on fold != k)."""
    X = np.asarray(x_mat, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    oof_probs = np.zeros(len(X), dtype=np.float64)
    fold_info: dict[str, dict] = {}
    lam_vec = np.full(X.shape[1], float(lam), dtype=np.float64)

    for k in range(n_folds):
        tr = f_arr != k
        va = f_arr == k
        X_tr = X[tr]
        y_tr = yv[tr]
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        model = g05.fit_logistic_l2(
            X_tr_s, y_tr, lam=lam_vec, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
        )
        if not model['converged'] or float(model['grad_norm']) > LOGISTIC_GTOL:
            raise SystemExit(
                f'refused: placement_rescue_oof fit_logistic_l2 did not converge on fold {k} '
                f'(grad_norm={model["grad_norm"]})'
            )
        if np.any(va):
            X_va_s = (X[va] - mu[None, :]) / sd[None, :]
            oof_probs[va] = g05._sigmoid(g05.predict_logistic_l2(model, X_va_s))
        fold_info[str(k)] = {
            'converged': bool(model['converged']),
            'grad_norm': float(model['grad_norm']),
            'intercept': float(model['b']),
            'weights': [float(w) for w in model['w']],
            'mu': [float(m) for m in mu],
            'sigma': [float(s) for s in sd],
        }
    return oof_probs, fold_info


def evaluate_part_a_placement_rescue(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    perturb_seed: int = PART_A_PERTURB_SEED,
    insert_seed: int = PART_A_INSERT_SEED,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_A_SEED,
) -> dict:
    """Evaluate Part A operational placement rescue on verbatim MV-91 Task A1 (primary) & Task A2 (secondary)."""
    prepped: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key, paras in sorted(eligible_sections, key=lambda x: x[0]):
        new_paras: dict[int, list[dict]] = {}
        for p_id in sorted(paras):
            recs = []
            for r in paras[p_id]:
                rr = dict(r)
                rr['role_u8'] = g05._unit_vec(r['role_p8'], norm_atol=NORM_ATOL)
                recs.append(rr)
            new_paras[p_id] = recs
        prepped.append((sec_key, new_paras))

    rng = np.random.default_rng(perturb_seed)
    rng_ins_a1 = random.Random(insert_seed)
    rng_ins_a2 = random.Random(insert_seed)

    def _empty_buf() -> dict[str, list]:
        return {
            'bge': [], 'zscore': [], 'top2': [], 'role': [], 'local_adj': [],
            'y': [], 'docs': [], 'folds': [],
        }

    a1 = _empty_buf()
    a2 = _empty_buf()

    for (doc, _sec), paras in prepped:
        fold = fold_of_doc[doc]
        para_ids = sorted(paras)
        u_bge, p_bge = g05._placement_anomaly_scores_for_section(paras, 'bge_vec')
        u_role, p_role = g05._placement_anomaly_scores_for_section(paras, 'role_u8')
        u_z, p_z = _para_zscore_scores_for_section(paras, u_bge, p_bge, std_floor=PARA_STD_FLOOR)
        u_t2, p_t2, u_best_t2, p_best_t2, unit_by_p = _top2_and_local_adj_for_section(paras)

        all_sent_slots: list[tuple[int, int]] = []
        for p_home in para_ids:
            u_mat_home = unit_by_p[p_home]
            for local_i in range(len(paras[p_home])):
                all_sent_slots.append((p_home, local_i))
                u_adj = float(u_best_t2[(p_home, local_i)] - _mean_adj_sim_unperturbed(u_mat_home, local_i))

                for buf in (a1, a2):
                    buf['bge'].append(u_bge[(p_home, local_i)])
                    buf['zscore'].append(u_z[(p_home, local_i)])
                    buf['top2'].append(u_t2[(p_home, local_i)])
                    buf['role'].append(u_role[(p_home, local_i)])
                    buf['local_adj'].append(u_adj)
                    buf['y'].append(0)
                    buf['docs'].append(doc)
                    buf['folds'].append(fold)

                for p_dest in para_ids:
                    if p_dest == p_home:
                        continue
                    ins_pos2 = rng_ins_a2.randrange(len(paras[p_dest]) + 1)
                    p_adj2 = float(
                        p_best_t2[(p_home, local_i, p_dest)]
                        - _mean_adj_sim_inserted(u_mat_home[local_i], unit_by_p[p_dest], ins_pos2)
                    )
                    a2['bge'].append(p_bge[(p_home, local_i, p_dest)])
                    a2['zscore'].append(p_z[(p_home, local_i, p_dest)])
                    a2['top2'].append(p_t2[(p_home, local_i, p_dest)])
                    a2['role'].append(p_role[(p_home, local_i, p_dest)])
                    a2['local_adj'].append(p_adj2)
                    a2['y'].append(1)
                    a2['docs'].append(doc)
                    a2['folds'].append(fold)

        # Verbatim MV-91 Task A1 draw (PART_A_PERTURB_SEED = 91001)
        pick_idx = int(rng.integers(0, len(all_sent_slots)))
        p_home_pick, local_i_pick = all_sent_slots[pick_idx]
        other_dests = [p_id for p_id in para_ids if p_id != p_home_pick]
        p_dest_pick = other_dests[int(rng.integers(0, len(other_dests)))]
        ins_pos1 = rng_ins_a1.randrange(len(paras[p_dest_pick]) + 1)
        p_adj1 = float(
            p_best_t2[(p_home_pick, local_i_pick, p_dest_pick)]
            - _mean_adj_sim_inserted(unit_by_p[p_home_pick][local_i_pick], unit_by_p[p_dest_pick], ins_pos1)
        )

        a1['bge'].append(p_bge[(p_home_pick, local_i_pick, p_dest_pick)])
        a1['zscore'].append(p_z[(p_home_pick, local_i_pick, p_dest_pick)])
        a1['top2'].append(p_t2[(p_home_pick, local_i_pick, p_dest_pick)])
        a1['role'].append(p_role[(p_home_pick, local_i_pick, p_dest_pick)])
        a1['local_adj'].append(p_adj1)
        a1['y'].append(1)
        a1['docs'].append(doc)
        a1['folds'].append(fold)

    def _eval_task(buf: dict[str, list]) -> dict:
        s_bge = np.asarray(buf['bge'], dtype=np.float64)
        s_z = np.asarray(buf['zscore'], dtype=np.float64)
        s_t2 = np.asarray(buf['top2'], dtype=np.float64)
        s_role = np.asarray(buf['role'], dtype=np.float64)
        s_adj = np.asarray(buf['local_adj'], dtype=np.float64)
        y_arr = np.asarray(buf['y'], dtype=np.int8)
        f_arr = np.asarray(buf['folds'], dtype=np.int64)
        docs_l = buf['docs']

        x_mat = np.column_stack([s_bge, s_z, s_t2, s_role])
        s_oof, oof_folds = _fit_placement_rescue_oof(x_mat, y_arr, f_arr, n_folds=n_folds)

        arm_scores = {
            'bge_centred_loo': s_bge,
            'bge_para_zscore': s_z,
            'bge_top2_margin': s_t2,
            'placement_rescue_oof': s_oof,
        }
        arms = {
            name: evaluate_oof_operational_metrics_safe(
                sc, y_arr, docs_l, f_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            )
            for name, sc in arm_scores.items()
        }
        secondary_arms = {
            'bge_local_adj': evaluate_oof_operational_metrics_safe(
                s_adj, y_arr, docs_l, f_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
        }
        paired_diffs = {}
        for name, sc in (
            ('bge_para_zscore', s_z),
            ('bge_top2_margin', s_t2),
            ('placement_rescue_oof', s_oof),
            ('bge_local_adj', s_adj),
        ):
            paired_diffs[f'{name}_minus_bge_centred_loo'] = paired_operational_diff_bootstrap(
                sc, s_bge, y_arr, docs_l, f_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            )
        return {
            'arms': arms,
            'secondary_arms': secondary_arms,
            'placement_rescue_oof_folds': oof_folds,
            'paired_diffs_vs_bge': paired_diffs,
        }

    return {
        'eligible_sections': len(prepped),
        'perturb_seed': perturb_seed,
        'insert_seed': insert_seed,
        'task_a1_1to1': _eval_task(a1),
        'task_a2_full_enum': _eval_task(a2),
    }


# --- Part B: G-05 Missing-Move Per-Role Feasibility, Length Gating & Top-1-Per-Section Cap -----------------------

def _argmax_role_tiebreak(role_scores: dict[int, float]) -> int:
    """Deterministic argmax over role indices with tie-break by lowest role index."""
    best_r = -1
    best_s = float('-inf')
    for r in sorted(role_scores):
        sc = float(role_scores[r])
        if best_r == -1 or sc > best_s + TIE_ATOL:
            best_r = r
            best_s = sc
    return best_r


def _fit_part_b_role_model(
    train_secs: list[dict],
    target_role: int,
    arm: str,
) -> dict:
    """Fit fold-k L2-logistic model + standardization params for role r (algebraically identical to MV-91)."""
    X_tr_list: list[np.ndarray] = []
    y_tr_list: list[int] = []
    for sec in train_secs:
        m_set = sec['m_set']
        if target_role in m_set:
            if len(m_set) >= 2:
                sub = [r for r in sec['recs'] if r['hard_role_idx'] != target_role]
                if sub:
                    X_tr_list.append(g05._build_section_features(sub, target_role, arm, use_teacher=False))
                    y_tr_list.append(1)
        else:
            if len(m_set) >= 1 and sec['recs']:
                X_tr_list.append(g05._build_section_features(sec['recs'], target_role, arm, use_teacher=False))
                y_tr_list.append(0)

    if not X_tr_list:
        raise SystemExit(f'refused: Part B empty training set for arm={arm} role={target_role}')
    X_tr = np.stack(X_tr_list, axis=0)
    y_tr = np.asarray(y_tr_list, dtype=np.float64)

    if arm == 'bge_topic':
        mu0 = float(np.mean(X_tr[:, 0]))
        sd0 = float(np.std(X_tr[:, 0], ddof=0))
        sd0 = sd0 if (math.isfinite(sd0) and sd0 > STD_ATOL) else 1.0
        X_tr_s = X_tr.copy()
        X_tr_s[:, 0] = (X_tr[:, 0] - mu0) / sd0
        lam = np.full(X_tr.shape[1], g05.LAMBDA_TOPIC, dtype=np.float64)
        lam[0] = g05.LAMBDA_LEN
        std_info = {'mode': 'col0', 'mu0': mu0, 'sd0': sd0}
    else:
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0, ddof=0)
        sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
        X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
        lam = np.full(
            X_tr.shape[1], g05.LAMBDA_MOVE if arm != 'length_base_rate' else g05.LAMBDA_LEN, dtype=np.float64,
        )
        std_info = {'mode': 'all', 'mu': mu, 'sd': sd}

    model = g05.fit_logistic_l2(
        X_tr_s, y_tr, lam=lam, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto',
    )
    if not model['converged']:
        raise SystemExit(
            f'refused: Part B fit_logistic_l2 did not converge for arm={arm} role={target_role} '
            f'(grad_norm={model["grad_norm"]})'
        )
    return {'model': model, 'std': std_info, 'arm': arm, 'role': target_role}


def _predict_part_b_role_model(fitted: dict, sub_recs: list[dict]) -> float:
    """Predict scalar logit for one section subset using a fitted fold-k role model."""
    x = g05._build_section_features(sub_recs, fitted['role'], fitted['arm'], use_teacher=False)[None, :]
    st = fitted['std']
    if st['mode'] == 'col0':
        xs = x.copy()
        xs[:, 0] = (x[:, 0] - st['mu0']) / st['sd0']
    else:
        xs = (x - st['mu'][None, :]) / st['sd'][None, :]
    return float(g05.predict_logistic_l2(fitted['model'], xs)[0])


def _evaluate_per_role_calibrated_oof(
    scores: np.ndarray,
    base_scores: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    folds: np.ndarray,
    roles: np.ndarray,
    *,
    role_names: list[str],
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Per-fold, per-role OOF tau_r50_{k,r} and equalized <= 1/8 FF/doc tau_1ff_{k,r}, pooled across 8 roles."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    r_arr = np.asarray(roles, dtype=np.int64)
    sorted_docs = sorted(all_docs)

    flag_r50 = np.zeros(len(s), dtype=np.int8)
    flag_1ff = np.zeros(len(s), dtype=np.int8)
    tau_r50_by_fold_role: dict[str, dict[str, float | None]] = {}
    tau_1ff_by_fold_role: dict[str, dict[str, float | None]] = {}
    role_ff_budget = G05_MAX_FF_PER_DOC / float(SUBSTANTIVE_ROLES)

    for k in range(n_folds):
        tr_docs = [d for d in sorted_docs if fold_of_doc[d] != k]
        tau_r50_by_fold_role[str(k)] = {}
        tau_1ff_by_fold_role[str(k)] = {}
        for r in range(SUBSTANTIVE_ROLES):
            r_name = role_names[r]
            tr_mask = (f_arr != k) & (r_arr == r)
            va_mask = (f_arr == k) & (r_arr == r)
            t50 = _select_tau_for_recall_safe(s[tr_mask], yv[tr_mask], target_recall=G05_MIN_RECALL)
            t1 = _select_tau_for_ff_budget_safe(
                s[tr_mask], yv[tr_mask], len(tr_docs), max_ff_per_doc=role_ff_budget,
            )
            tau_r50_by_fold_role[str(k)][r_name] = _json_safe_tau(t50)
            tau_1ff_by_fold_role[str(k)][r_name] = _json_safe_tau(t1)
            if np.any(va_mask):
                va_s = s[va_mask]
                fin = np.isfinite(va_s)
                flag_r50[va_mask] = (fin & (va_s >= t50)).astype(np.int8)
                flag_1ff[va_mask] = (fin & (va_s >= t1)).astype(np.int8)

    out = _summarize_operational_from_flags(
        s, yv, docs, flag_r50, flag_1ff,
        all_docs=all_docs,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
        oof_thresholds={
            'role_ff_budget': role_ff_budget,
            'tau_r50_by_fold_role': tau_r50_by_fold_role,
            'tau_1ff_by_fold_role': tau_1ff_by_fold_role,
        },
    )
    out['delta_pr_auc_vs_base'] = paired_pr_auc_diff_bootstrap_safe(
        s, base_scores, yv, docs, all_docs=all_docs,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
    )
    return out


def evaluate_part_b_missing_move_rescue(
    sections_mv84: list[dict],
    *,
    role_names: list[str],
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_B_SEED,
) -> dict:
    """Evaluate Part B missing-move rescue: per-role breakdown, per-role OOF calibration, top-1 cap & length gating."""
    # 1. Fit fold-k models for length_base_rate, mv84_move_cooc, bge_topic and nested-OOF hybrid_oof params
    fitted_models: dict[tuple[str, int, int], dict] = {}
    hyb_folds: dict[str, dict] = {}

    for k in range(n_folds):
        tr_secs = [s for s in sections_mv84 if s['fold'] != k]
        for arm in ('length_base_rate', 'mv84_move_cooc', 'bge_topic'):
            for r in range(SUBSTANTIVE_ROLES):
                fitted_models[(arm, k, r)] = _fit_part_b_role_model(tr_secs, r, arm)

        # Verbatim MV-91 inner-LOFO hybrid_oof weight & standardization on outer training folds != k
        tr_folds_list = [f for f in range(n_folds) if f != k]
        in_move_l: list[float] = []
        in_bge_l: list[float] = []
        in_y_l: list[int] = []
        for f_in in tr_folds_list:
            in_tr = [s for s in tr_secs if s['fold'] != f_in]
            in_va = [s for s in tr_secs if s['fold'] == f_in and 2 <= len(s['m_set']) <= 7]
            for r in range(SUBSTANTIVE_ROLES):
                lm, ym, _ = g05._fit_and_predict_role_fold(in_tr, in_va, r, 'mv84_move_cooc', use_teacher=False)
                lb, yb, _ = g05._fit_and_predict_role_fold(in_tr, in_va, r, 'bge_topic', use_teacher=False)
                if len(lm) == 0:
                    continue
                if not np.array_equal(ym, yb):
                    raise SystemExit('refused: Part B inner-LOFO alignment mismatch')
                in_move_l.extend(lm.tolist())
                in_bge_l.extend(lb.tolist())
                in_y_l.extend(ym.tolist())

        in_move = np.asarray(in_move_l, dtype=np.float64)
        in_bge = np.asarray(in_bge_l, dtype=np.float64)
        in_y = np.asarray(in_y_l, dtype=np.int8)
        mu_m = float(np.mean(in_move)) if len(in_move) else 0.0
        sd_m = float(np.std(in_move, ddof=0)) if len(in_move) else 1.0
        sd_m = sd_m if (math.isfinite(sd_m) and sd_m > STD_ATOL) else 1.0
        mu_b = float(np.mean(in_bge)) if len(in_bge) else 0.0
        sd_b = float(np.std(in_bge, ddof=0)) if len(in_bge) else 1.0
        sd_b = sd_b if (math.isfinite(sd_b) and sd_b > STD_ATOL) else 1.0

        zm = (in_move - mu_m) / sd_m
        zb = (in_bge - mu_b) / sd_b
        best_w = float(g05.HYBRID_W_GRID[0])
        best_pr = -1.0
        for w in g05.HYBRID_W_GRID:
            wf = float(w)
            pv = g05.compute_pr_auc(wf * zm + (1.0 - wf) * zb, in_y)
            pnum = -1.0 if pv is None else float(pv)
            if pnum > best_pr + TIE_ATOL:
                best_pr = pnum
                best_w = wf

        hyb_folds[str(k)] = {
            'w_star': best_w,
            'inner_oof_pr_auc': None if best_pr < 0.0 else best_pr,
            'mu_move': mu_m,
            'sigma_move': sd_m,
            'mu_bge': mu_b,
            'sigma_bge': sd_b,
        }

    def _score_subset(arm: str, k: int, r: int, sub_recs: list[dict]) -> float:
        if arm in ('length_base_rate', 'mv84_move_cooc', 'bge_topic'):
            lg = _predict_part_b_role_model(fitted_models[(arm, k, r)], sub_recs)
            return float(g05._sigmoid(lg))
        if arm == 'hybrid_oof':
            lm = _predict_part_b_role_model(fitted_models[('mv84_move_cooc', k, r)], sub_recs)
            lb = _predict_part_b_role_model(fitted_models[('bge_topic', k, r)], sub_recs)
            hf = hyb_folds[str(k)]
            z = hf['w_star'] * ((lm - hf['mu_move']) / hf['sigma_move']) + (1.0 - hf['w_star']) * (
                (lb - hf['mu_bge']) / hf['sigma_bge']
            )
            return float(g05._sigmoid(z))
        raise SystemExit(f'refused: unknown arm {arm!r}')

    # 2. Collect instances in exact MV-91 order (outer fold k -> role r -> elig_va section)
    raw_scores: dict[str, list[float]] = {a: [] for a in PART_B_BASE_ARMS}
    top1_scores: dict[str, list[float]] = {a: [] for a in ('length_base_rate', 'mv84_move_cooc', 'hybrid_oof')}
    y_list: list[int] = []
    docs_list: list[str] = []
    folds_list: list[int] = []
    roles_list: list[int] = []
    orig_len_list: list[int] = []

    # Precompute per-section unperturbed top-1 winner for each arm so negatives are exact
    unpert_winner: dict[tuple[str, str, str], int] = {}
    for k in range(n_folds):
        elig_va = [s for s in sections_mv84 if s['fold'] == k and 2 <= len(s['m_set']) <= 7]
        for sec in elig_va:
            absent_orig = [j for j in range(SUBSTANTIVE_ROLES) if j not in sec['m_set']]
            for arm in ('length_base_rate', 'mv84_move_cooc', 'hybrid_oof'):
                sc_map = {j: _score_subset(arm, k, j, sec['recs']) for j in absent_orig}
                unpert_winner[(arm, sec['doc'], sec['section'])] = _argmax_role_tiebreak(sc_map)

        for r in range(SUBSTANTIVE_ROLES):
            for sec in elig_va:
                m_set = sec['m_set']
                if r in m_set:
                    sub = [rec for rec in sec['recs'] if rec['hard_role_idx'] != r]
                    if not sub:
                        continue
                    is_pos = 1
                    absent_pert = [j for j in range(SUBSTANTIVE_ROLES) if j == r or j not in m_set]
                else:
                    sub = sec['recs']
                    is_pos = 0
                    absent_pert = []

                y_list.append(is_pos)
                docs_list.append(sec['doc'])
                folds_list.append(k)
                roles_list.append(r)
                orig_len_list.append(len(sec['recs']))

                for arm in PART_B_BASE_ARMS:
                    sc_r = _score_subset(arm, k, r, sub)
                    raw_scores[arm].append(sc_r)
                    if arm in top1_scores:
                        if is_pos == 0:
                            win_r = unpert_winner[(arm, sec['doc'], sec['section'])]
                            top1_scores[arm].append(sc_r if r == win_r else float('-inf'))
                        else:
                            # Score ALL j not in M(S_{-r}) on S_{-r}; keep r iff r is argmax (lowest-idx tiebreak)
                            sc_pert = {
                                j: (sc_r if j == r else _score_subset(arm, k, j, sub))
                                for j in absent_pert
                            }
                            win_r = _argmax_role_tiebreak(sc_pert)
                            top1_scores[arm].append(sc_r if r == win_r else float('-inf'))

    y_arr = np.asarray(y_list, dtype=np.int8)
    folds_arr = np.asarray(folds_list, dtype=np.int64)
    roles_arr = np.asarray(roles_list, dtype=np.int64)
    orig_len_arr = np.asarray(orig_len_list, dtype=np.int64)
    raw_arr = {a: np.asarray(v, dtype=np.float64) for a, v in raw_scores.items()}
    top1_arr = {a: np.asarray(v, dtype=np.float64) for a, v in top1_scores.items()}

    # 3. Base raw_prob metrics (exact MV-91 parity targets)
    base_arms_out = {
        arm: evaluate_oof_operational_metrics_safe(
            raw_arr[arm], y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for arm in PART_B_BASE_ARMS
    }
    base_diffs = {
        f'{arm}_minus_base': paired_pr_auc_diff_bootstrap_safe(
            raw_arr[arm], raw_arr['length_base_rate'], y_arr, docs_list,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        for arm in ('mv84_move_cooc', 'bge_topic', 'hybrid_oof')
    }

    # 4. Per-role breakdown across all 8 substantive roles
    per_role_breakdown: dict[str, dict[str, dict]] = {}
    for arm in ('hybrid_oof', 'mv84_move_cooc', 'length_base_rate'):
        per_role_breakdown[arm] = {}
        for r in range(SUBSTANTIVE_ROLES):
            r_name = role_names[r]
            rmask = roles_arr == r
            r_docs = [d for d, keep in zip(docs_list, rmask) if keep]
            m_r = evaluate_oof_operational_metrics_safe(
                raw_arr[arm][rmask], y_arr[rmask], r_docs, folds_arr[rmask],
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            )
            if arm != 'length_base_rate':
                m_r['delta_pr_auc_vs_base'] = paired_pr_auc_diff_bootstrap_safe(
                    raw_arr[arm][rmask], raw_arr['length_base_rate'][rmask], y_arr[rmask], r_docs,
                    all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
                )
            per_role_breakdown[arm][r_name] = m_r

    # 5. Rescue policies on hybrid_oof (primary), mv84_move_cooc (secondary), and length_base_rate (baseline)
    ge5_mask = orig_len_arr >= 5
    ge8_mask = orig_len_arr >= 8
    ge5_docs = [d for d, keep in zip(docs_list, ge5_mask) if keep]
    ge8_docs = [d for d, keep in zip(docs_list, ge8_mask) if keep]

    policies: dict[str, dict[str, dict]] = {}
    for arm in ('hybrid_oof', 'mv84_move_cooc', 'length_base_rate'):
        arm_pols: dict[str, dict] = {}
        # 5a. per_role_calibrated_oof
        arm_pols['per_role_calibrated_oof'] = _evaluate_per_role_calibrated_oof(
            raw_arr[arm], raw_arr['length_base_rate'], y_arr, docs_list, folds_arr, roles_arr,
            role_names=role_names, all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        # 5b. top1_per_section
        t1_res = evaluate_oof_operational_metrics_safe(
            top1_arr[arm], y_arr, docs_list, folds_arr,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        t1_res['delta_pr_auc_vs_base'] = paired_pr_auc_diff_bootstrap_safe(
            top1_arr[arm], top1_arr['length_base_rate'], y_arr, docs_list,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        t1_res['delta_pr_auc_vs_uncapped_base'] = paired_pr_auc_diff_bootstrap_safe(
            top1_arr[arm], raw_arr['length_base_rate'], y_arr, docs_list,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        arm_pols['top1_per_section'] = t1_res

        # 5c. len_gated_ge5
        g5_res = evaluate_oof_operational_metrics_safe(
            raw_arr[arm][ge5_mask], y_arr[ge5_mask], ge5_docs, folds_arr[ge5_mask],
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        g5_res['delta_pr_auc_vs_base'] = paired_pr_auc_diff_bootstrap_safe(
            raw_arr[arm][ge5_mask], raw_arr['length_base_rate'][ge5_mask], y_arr[ge5_mask], ge5_docs,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        arm_pols['len_gated_ge5'] = g5_res

        # 5d. len_gated_ge8
        g8_res = evaluate_oof_operational_metrics_safe(
            raw_arr[arm][ge8_mask], y_arr[ge8_mask], ge8_docs, folds_arr[ge8_mask],
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        g8_res['delta_pr_auc_vs_base'] = paired_pr_auc_diff_bootstrap_safe(
            raw_arr[arm][ge8_mask], raw_arr['length_base_rate'][ge8_mask], y_arr[ge8_mask], ge8_docs,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        arm_pols['len_gated_ge8'] = g8_res

        # 5e. len_gated_ge5_top1
        g5t1_res = evaluate_oof_operational_metrics_safe(
            top1_arr[arm][ge5_mask], y_arr[ge5_mask], ge5_docs, folds_arr[ge5_mask],
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        g5t1_res['delta_pr_auc_vs_base'] = paired_pr_auc_diff_bootstrap_safe(
            top1_arr[arm][ge5_mask], top1_arr['length_base_rate'][ge5_mask], y_arr[ge5_mask], ge5_docs,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        g5t1_res['delta_pr_auc_vs_uncapped_base'] = paired_pr_auc_diff_bootstrap_safe(
            top1_arr[arm][ge5_mask], raw_arr['length_base_rate'][ge5_mask], y_arr[ge5_mask], ge5_docs,
            all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        )
        arm_pols['len_gated_ge5_top1'] = g5t1_res

        policies[arm] = arm_pols

    elig_secs = [s for s in sections_mv84 if 2 <= len(s['m_set']) <= 7]
    return {
        'eligible_sections_all': len(elig_secs),
        'eligible_sections_ge5': sum(1 for s in elig_secs if len(s['recs']) >= 5),
        'eligible_sections_ge8': sum(1 for s in elig_secs if len(s['recs']) >= 8),
        'hybrid_oof_folds': hyb_folds,
        'base_raw_prob': {
            'arms': base_arms_out,
            'paired_diffs_vs_base': base_diffs,
        },
        'per_role_breakdown': per_role_breakdown,
        'policies': policies,
    }


# --- Part C: D-091 unsupported_candidate Contextual & Confidence-Gated Volume-Reduction Ladder --------------------

def load_mv90_role_cutoffs(mv90_results_path: Path, *, n_folds: int = N_FOLDS) -> list[float]:
    """Load strictly OOF per-fold g04_10pct_policy role cutoffs tau_k from pinned mv90/results.json (fail-closed)."""
    obj = mtm._load_json(Path(mv90_results_path), 'mv90/results.json')
    cur: object = obj
    for key in ('block2_calibration_and_triage', 'full_5x', 'role', 'selective_triage', 'g04_10pct_policy', 'fold_taus'):
        if not isinstance(cur, dict) or key not in cur:
            raise SystemExit(f'refused: mv90/results.json missing required key path component {key!r}')
        cur = cur[key]
    if not isinstance(cur, list) or len(cur) != n_folds:
        raise SystemExit(f'refused: mv90 fold_taus must be list of length {n_folds}, got {cur!r}')
    taus: list[float] = []
    for k, val in enumerate(cur):
        if not g05._is_finite_num(val):
            raise SystemExit(f'refused: mv90 fold_taus[{k}] is missing or non-finite: {val!r}')
        fv = float(val)
        if fv < 0.0 or fv > 1.0:
            raise SystemExit(f'refused: mv90 fold_taus[{k}]={fv} out of [0, 1]')
        taus.append(fv)
    return taus


def _summarize_unit_rates(flags: np.ndarray, docs: list[str], all_docs: list[str], unit_name: str = 'units') -> dict:
    n = len(flags)
    total = int(np.sum(flags))
    per_doc_counts = {d: 0 for d in all_docs}
    for f, d in zip(flags, docs):
        if f:
            per_doc_counts[d] += 1
    vals = np.asarray([per_doc_counts[d] for d in sorted(all_docs)], dtype=np.float64)
    return {
        'total_flags': total,
        'n_units': n,
        'unit_type': unit_name,
        'per_unit_rate': float(total / n) if n > 0 else 0.0,
        'flags_per_doc': {
            'mean': float(np.mean(vals)) if len(vals) else 0.0,
            'median': float(np.median(vals)) if len(vals) else 0.0,
            'max': float(np.max(vals)) if len(vals) else 0.0,
            'n_docs': len(vals),
        },
    }


def _fire_full_para_grounded_sentence_rules(
    records: list[dict],
    *,
    role_getter,
    mark_getter,
    high_conf_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute C1/C3 (full_para_grounded) and C2/C4 (strict_finding_only) sentence-level binary firing arrays."""
    n = len(records)
    f_all_unsup = np.zeros(n, dtype=np.int8)
    f_finding = np.zeros(n, dtype=np.int8)

    by_para: dict[tuple[str, str, int], list[int]] = {}
    for idx, rec in enumerate(records):
        by_para.setdefault((rec['doc'], rec['section'], int(rec['para_idx'])), []).append(idx)

    for _p_key, idxs in by_para.items():
        # Paragraph is grounded if ANY eval sentence in it cites_source==1, quantified==1, or role==METHOD_ROLE
        para_grounded = any(
            (mark_getter(records[i], 'cites_source') == 1)
            or (mark_getter(records[i], 'quantified') == 1)
            or (role_getter(records[i]) == METHOD_ROLE)
            for i in idxs
        )
        if para_grounded:
            continue
        for idx in idxs:
            rec = records[idx]
            if mark_getter(rec, 'cites_source') != 0 or mark_getter(rec, 'hedged') != 0:
                continue
            if high_conf_mask is not None and not bool(high_conf_mask[idx]):
                continue
            role = role_getter(rec)
            if role in UNSUPPORTED_ROLES:
                f_all_unsup[idx] = 1
            if role == FINDING_ROLE:
                f_finding[idx] = 1
    return f_all_unsup, f_finding


def evaluate_part_c_contextual_grounding(
    records: list[dict],
    *,
    mv90_role_fold_taus: list[float],
    all_docs: list[str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_C_SEED,
) -> dict:
    """Evaluate Part C contextual & confidence-gated unsupported_candidate ladder (C0..C5_high_conf)."""
    if len(mv90_role_fold_taus) != N_FOLDS or not all(g05._is_finite_num(t) for t in mv90_role_fold_taus):
        raise SystemExit(f'refused: invalid mv90_role_fold_taus: {mv90_role_fold_taus!r}')

    docs = [r['doc'] for r in records]
    t_role_get = lambda r: r['teacher_role']
    t_mark_get = lambda r, m: r['teacher_marks'].get(m)
    m_role_get = lambda r: r['mv84_role']
    m_mark_get = lambda r, m: 1 if float(r['mv84_mark_probs'][m]) >= 0.50 else 0

    # High-confidence sentence mask for C3, C4, C5_high_conf
    accepted_role_mask = np.asarray(
        [float(r['p_role_max']) >= float(mv90_role_fold_taus[int(r['fold'])]) for r in records],
        dtype=bool,
    )
    high_conf_mask = np.asarray(
        [
            bool(accepted_role_mask[i])
            and float(r['mv84_mark_probs']['cites_source']) < HIGH_CONF_MARK_MAX_PROB
            and float(r['mv84_mark_probs']['hedged']) < HIGH_CONF_MARK_MAX_PROB
            for i, r in enumerate(records)
        ],
        dtype=bool,
    )

    # C0: verbatim MV-91 baseline
    t_c0, _ = g05._fire_derived_rules(records, role_getter=t_role_get, mark_getter=t_mark_get)
    m_c0, _ = g05._fire_derived_rules(records, role_getter=m_role_get, mark_getter=m_mark_get)

    # C1 & C2 (teacher & MV-84), C3 & C4 (MV-84 high-conf)
    t_c1, t_c2 = _fire_full_para_grounded_sentence_rules(records, role_getter=t_role_get, mark_getter=t_mark_get)
    m_c1, m_c2 = _fire_full_para_grounded_sentence_rules(records, role_getter=m_role_get, mark_getter=m_mark_get)
    m_c3, m_c4 = _fire_full_para_grounded_sentence_rules(
        records, role_getter=m_role_get, mark_getter=m_mark_get, high_conf_mask=high_conf_mask,
    )

    # Sentence-level agreed mask (C0..C4)
    sent_agreed_mask = np.asarray(
        [
            (r['teacher_role'] is not None)
            and (r['teacher_marks'].get('cites_source') is not None)
            and (r['teacher_marks'].get('hedged') is not None)
            for r in records
        ],
        dtype=bool,
    )
    sent_agreed_docs = [d for d, keep in zip(docs, sent_agreed_mask) if keep]
    acc_agreed_mask = sent_agreed_mask & accepted_role_mask
    acc_agreed_docs = [d for d, keep in zip(docs, acc_agreed_mask) if keep]

    def _eval_sent_rule(m_flags: np.ndarray, t_flags: np.ndarray, *, include_accepted: bool = False) -> dict:
        entry = {
            'n_total_units': len(records),
            'n_agreed_units': int(np.sum(sent_agreed_mask)),
            'teacher': _summarize_unit_rates(t_flags, docs, all_docs, unit_name='sentences'),
            'mv84': _summarize_unit_rates(m_flags, docs, all_docs, unit_name='sentences'),
            'primary_agreement': g05._evaluate_binary_agreement(
                m_flags[sent_agreed_mask], t_flags[sent_agreed_mask], sent_agreed_docs,
                all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
            'all_eval_vs_teacher': g05._evaluate_binary_agreement(
                m_flags, t_flags, docs,
                all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
        }
        if include_accepted:
            entry['accepted_subset'] = g05._evaluate_binary_agreement(
                m_flags[acc_agreed_mask], t_flags[acc_agreed_mask], acc_agreed_docs,
                all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            )
        return entry

    # Paragraph-level C5 and C5_high_conf
    by_para: dict[tuple[str, str, int], list[int]] = {}
    for idx, rec in enumerate(records):
        by_para.setdefault((rec['doc'], rec['section'], int(rec['para_idx'])), []).append(idx)

    para_keys = sorted(by_para)
    para_docs = [k[0] for k in para_keys]
    t_c5 = np.zeros(len(para_keys), dtype=np.int8)
    m_c5 = np.zeros(len(para_keys), dtype=np.int8)
    m_c5_hc = np.zeros(len(para_keys), dtype=np.int8)
    fully_agreed_paras = np.zeros(len(para_keys), dtype=bool)

    for p_i, p_key in enumerate(para_keys):
        idxs = by_para[p_key]
        # Paragraph is fully agreed iff EVERY eval sentence has agreed role, cites_source, quantified, hedged
        fully_agreed_paras[p_i] = all(
            (records[i]['teacher_role'] is not None)
            and (records[i]['teacher_marks'].get('cites_source') is not None)
            and (records[i]['teacher_marks'].get('quantified') is not None)
            and (records[i]['teacher_marks'].get('hedged') is not None)
            for i in idxs
        )
        # Paragraph fires iff >=1 triggering sentence fires under C1 / C3 (already enforces zero grounding in para!)
        t_c5[p_i] = 1 if any(t_c1[i] == 1 for i in idxs) else 0
        m_c5[p_i] = 1 if any(m_c1[i] == 1 for i in idxs) else 0
        m_c5_hc[p_i] = 1 if any(m_c3[i] == 1 for i in idxs) else 0

    n_fully_agreed_paras = int(np.sum(fully_agreed_paras))
    if n_fully_agreed_paras <= 0:
        raise SystemExit('refused: zero fully_agreed_paras found for Part C C5/C5_high_conf evaluation')
    agreed_para_docs = [d for d, keep in zip(para_docs, fully_agreed_paras) if keep]

    def _eval_para_rule(m_flags: np.ndarray, t_flags: np.ndarray) -> dict:
        return {
            'n_total_paras': len(para_keys),
            'n_fully_agreed_paras': n_fully_agreed_paras,
            'teacher': _summarize_unit_rates(t_flags, para_docs, all_docs, unit_name='paragraphs'),
            'mv84': _summarize_unit_rates(m_flags, para_docs, all_docs, unit_name='paragraphs'),
            'primary_agreement': g05._evaluate_binary_agreement(
                m_flags[fully_agreed_paras], t_flags[fully_agreed_paras], agreed_para_docs,
                all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
            'all_paras': g05._evaluate_binary_agreement(
                m_flags, t_flags, para_docs,
                all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
        }

    return {
        'mv90_role_fold_taus': [float(t) for t in mv90_role_fold_taus],
        'n_eval_sentences': len(records),
        'n_paragraphs': len(para_keys),
        'n_fully_agreed_paras': n_fully_agreed_paras,
        'rules': {
            'C0': _eval_sent_rule(m_c0, t_c0, include_accepted=False),
            'C1': _eval_sent_rule(m_c1, t_c1, include_accepted=False),
            'C2': _eval_sent_rule(m_c2, t_c2, include_accepted=False),
            'C3': _eval_sent_rule(m_c3, t_c1, include_accepted=True),
            'C4': _eval_sent_rule(m_c4, t_c2, include_accepted=True),
            'C5': _eval_para_rule(m_c5, t_c5),
            'C5_high_conf': _eval_para_rule(m_c5_hc, t_c5),
        },
    }


# --- Exhaustive Pre-Registered Verdicts (3 axes) ------------------------------------------------------------------

def evaluate_verdicts(part_a: dict, part_b: dict, part_c: dict) -> dict:
    """Evaluate all 3 exhaustive pre-registered MV-93 rescue verdicts."""
    # 1. Placement rescue verdict (primary on Task A1 position-invariant rescue arms)
    a1_arms = part_a['task_a1_1to1']['arms']
    a1_diffs = part_a['task_a1_1to1']['paired_diffs_vs_bge']

    a_rescued: list[str] = []
    a_improved: list[str] = []
    for arm in PART_A_RESCUE_ARMS:
        m = a1_arms[arm]
        p50 = m['precision_at_r50']['figure']
        r50 = m['recall_at_r50']['figure']
        ff50 = m['unperturbed_ff_per_doc_at_r50']['figure']
        if (
            g05._is_finite_num(p50) and g05._is_finite_num(r50) and g05._is_finite_num(ff50)
            and float(p50) >= G05_MIN_PRECISION
            and float(r50) >= G05_MIN_RECALL
            and float(ff50) <= G05_MAX_FF_PER_DOC
        ):
            a_rescued.append(arm)
        diff = a1_diffs[f'{arm}_minus_bge_centred_loo']
        d_pr_lo = diff['delta_pr_auc']['ci_lo']
        d_r1_lo = diff['delta_recall_at_1ff']['ci_lo']
        if (
            g05._is_finite_num(d_pr_lo) and float(d_pr_lo) > 0.0
            and g05._is_finite_num(d_r1_lo) and float(d_r1_lo) > 0.0
        ):
            a_improved.append(arm)

    if a_rescued:
        v_place = 'placement_rescued_to_g05_bar'
    elif a_improved:
        v_place = 'placement_improved_but_still_below_g05_bar'
    else:
        v_place = 'placement_unrescued_confirm_slow_layer'

    # 2. Missing-move rescue verdict (primary on hybrid_oof policies)
    b_pols = part_b['policies']['hybrid_oof']
    b_rescued: list[str] = []
    b_subset: list[str] = []
    for pname in PART_B_POLICIES:
        pol = b_pols[pname]
        d_pr_lo = pol['delta_pr_auc_vs_base']['ci_lo']
        beats_base = g05._is_finite_num(d_pr_lo) and float(d_pr_lo) > 0.0
        if not beats_base:
            continue
        p50 = pol['precision_at_r50']['figure']
        r50 = pol['recall_at_r50']['figure']
        ff50 = pol['unperturbed_ff_per_doc_at_r50']['figure']
        if (
            g05._is_finite_num(p50) and g05._is_finite_num(r50) and g05._is_finite_num(ff50)
            and float(p50) >= G05_MIN_PRECISION
            and float(r50) >= G05_MIN_RECALL
            and float(ff50) <= G05_MAX_FF_PER_DOC
        ):
            b_rescued.append(pname)
        p1 = pol['precision_at_1ff']['figure']
        r1 = pol['recall_at_1ff']['figure']
        ff1 = pol['realized_ff_per_doc_at_1ff']['figure']
        if (
            g05._is_finite_num(p1) and g05._is_finite_num(r1) and g05._is_finite_num(ff1)
            and float(p1) >= PART_B_SUBSET_MIN_PRECISION
            and float(r1) >= PART_B_SUBSET_MIN_RECALL
            and float(ff1) <= PART_B_SUBSET_MAX_FF_PER_DOC
        ):
            b_subset.append(pname)

    if b_rescued:
        v_miss = 'missing_move_rescued_to_g05_bar'
    elif b_subset:
        v_miss = 'missing_move_high_precision_subset_viable'
    else:
        v_miss = 'missing_move_below_bar_confirm_slow_layer'

    # 3. Unsupported rescue verdict (primary on C1..C5_high_conf)
    c_rules = part_c['rules']
    c_rescued: list[str] = []
    c_vol_reduced: list[str] = []
    for rname in PART_C_RESCUE_RULES:
        entry = c_rules[rname]
        fpd = entry['mv84']['flags_per_doc']['mean']
        kap = entry['primary_agreement']['kappa']['figure']
        kap_lo = entry['primary_agreement']['kappa']['ci_lo']
        if g05._is_finite_num(fpd) and float(fpd) <= PART_C_MAX_FLAGS_PER_DOC:
            c_vol_reduced.append(rname)
            if (
                g05._is_finite_num(kap) and float(kap) >= PART_C_MIN_KAPPA
                and g05._is_finite_num(kap_lo) and float(kap_lo) >= PART_C_MIN_KAPPA_CI_LO
            ):
                c_rescued.append(rname)

    if c_rescued:
        v_unsup = 'unsupported_rescued_actionable_and_faithful'
    elif c_vol_reduced:
        v_unsup = 'unsupported_volume_reduced_below_kappa_bar'
    else:
        v_unsup = 'unsupported_still_high_volume_needs_slow_layer'

    return {
        'placement_rescue_verdict': v_place,
        'placement_qualifying_arms': a_rescued if a_rescued else a_improved,
        'missing_move_rescue_verdict': v_miss,
        'missing_move_qualifying_policies': b_rescued if b_rescued else b_subset,
        'unsupported_rescue_verdict': v_unsup,
        'unsupported_qualifying_rules': c_rescued if c_rescued else c_vol_reduced,
    }


# --- Step 2: run & MV-91 <= 1e-12 parity verification (loads real data ONLY after verify_freeze!) -----------------

def _load_mv84_aligned_records_with_p_role_max(
    mv84_dir: Path,
    units_path: Path,
    vectors_dir: Path,
    role_classes: list[str],
    mark_names: list[str],
) -> tuple[list[dict], list[str], dict[str, int]]:
    """Load verbatim MV-91 aligned records plus 9-class OOF ensemble p_role_max."""
    records, all_docs, fold_of_doc = g05._load_mv84_aligned_records(
        mv84_dir, units_path, vectors_dir, role_classes, mark_names,
    )
    # Reconstruct exact eval-sentence global indices to attach 9-class p_role_max = clip(max(p_r9), 0, 1)
    table_eval_keys: set[tuple[str, str, int]] = set()
    used_secs: set[tuple[str, str]] = set()
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec, sent = row['doc'], row['section'], int(row['sentence'])
            used_secs.add((doc, sec))
            if row.get('use') == 'main' and row.get('counts') is True:
                table_eval_keys.add((doc, sec, sent))

    eval_global_indices: list[int] = []
    global_idx = 0
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = obj['doc'], obj['section']
            if (doc, sec) not in used_secs:
                continue
            local_sent = 0
            for para in obj['paragraphs']:
                for _text in para['frame']:
                    if (doc, sec, local_sent) in table_eval_keys:
                        eval_global_indices.append(global_idx)
                    local_sent += 1
                    global_idx += 1

    if len(eval_global_indices) != len(records):
        raise SystemExit('refused: eval_global_indices length mismatch with loaded records')

    with np.load(mv84_dir / 'predictions.npz') as npz:
        mean_role = np.asarray(npz['shared__role'], dtype=np.float64).mean(axis=0)
    p_role_max_all = np.clip(np.max(mean_role[eval_global_indices], axis=1), 0.0, 1.0)
    for rec, prm in zip(records, p_role_max_all):
        rec['p_role_max'] = float(prm)
    return records, all_docs, fold_of_doc


def _verify_mv91_parity(
    mv91_results_path: Path,
    part_a: dict,
    part_b: dict,
    part_c: dict,
    *,
    atol: float = PARITY_ATOL,
) -> float:
    """Assert <= 1e-12 parity against pinned mv91/results.json on Part A, Part B, and Part C C0."""
    ref = mtm._load_json(Path(mv91_results_path), 'mv91/results.json')
    max_diff = 0.0

    def _chk(label: str, a_val: float | None, b_val: float | None) -> None:
        nonlocal max_diff
        if a_val is None and b_val is None:
            return
        if not g05._is_finite_num(a_val) or not g05._is_finite_num(b_val):
            raise SystemExit(f'refused: MV-91 parity non-finite mismatch on {label}: {a_val!r} vs {b_val!r}')
        d = abs(float(a_val) - float(b_val))
        if d > max_diff:
            max_diff = d
        if d > atol:
            raise SystemExit(f'refused: MV-91 parity failed on {label}: {a_val} vs {b_val} (diff={d} > {atol})')

    metric_keys = (
        'pr_auc', 'roc_auc', 'precision_at_r50', 'recall_at_r50',
        'unperturbed_ff_per_doc_at_r50', 'recall_at_1ff', 'precision_at_1ff', 'realized_ff_per_doc_at_1ff',
    )

    # Part A bge_centred_loo parity (Task A1 & Task A2)
    for task_key in ('task_a1_1to1', 'task_a2_full_enum'):
        cur_m = part_a[task_key]['arms']['bge_centred_loo']
        ref_m = ref['part_a_placement'][task_key]['arms']['bge_centred_loo']
        for mk in metric_keys:
            _chk(f'part_a.{task_key}.bge_centred_loo.{mk}', cur_m[mk]['figure'], ref_m[mk]['figure'])

    # Part B raw_prob parity for length_base_rate, mv84_move_cooc, bge_topic, hybrid_oof
    for arm in PART_B_BASE_ARMS:
        cur_m = part_b['base_raw_prob']['arms'][arm]
        ref_m = ref['part_b_missing_move']['raw_prob']['arms'][arm]
        for mk in metric_keys:
            _chk(f'part_b.raw_prob.{arm}.{mk}', cur_m[mk]['figure'], ref_m[mk]['figure'])

    # Part C C0 parity against MV-91 unsupported
    cur_c0 = part_c['rules']['C0']
    ref_u = ref['part_c_derived_signals']['unsupported']
    for side_cur, side_ref in (('mv84', 'mv84_050'), ('teacher', 'teacher')):
        _chk(f'part_c.C0.{side_cur}.total_flags', cur_c0[side_cur]['total_flags'], ref_u[side_ref]['total_flags'])
        _chk(
            f'part_c.C0.{side_cur}.per_unit_rate',
            cur_c0[side_cur]['per_unit_rate'],
            ref_u[side_ref]['per_sentence_rate'],
        )
        for stat in ('mean', 'median', 'max'):
            _chk(
                f'part_c.C0.{side_cur}.flags_per_doc.{stat}',
                cur_c0[side_cur]['flags_per_doc'][stat],
                ref_u[side_ref]['flags_per_doc'][stat],
            )
    for mk in ('kappa', 'precision', 'recall'):
        _chk(
            f'part_c.C0.primary_agreement.{mk}',
            cur_c0['primary_agreement'][mk]['figure'],
            ref_u['mv84_050_vs_teacher'][mk]['figure'],
        )
    if cur_c0['primary_agreement']['confusion'] != ref_u['mv84_050_vs_teacher']['confusion']:
        raise SystemExit(
            f'refused: MV-91 parity failed on part_c.C0 confusion: '
            f'{cur_c0["primary_agreement"]["confusion"]} vs {ref_u["mv84_050_vs_teacher"]["confusion"]}'
        )
    return max_diff


def run(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    mv90_results_path: Path = MV90_RESULTS_PATH,
    mv91_results_path: Path = MV91_RESULTS_PATH,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 execution: verify freeze fail-closed, run Parts A/B/C, assert MV-91 parity, evaluate verdicts."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        mv90_results_path=mv90_results_path,
        mv91_results_path=mv91_results_path,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    role_classes = ver['role_classes']
    substantive_roles = ver['substantive_roles']
    mark_names = ver['mark_names']

    mv90_role_fold_taus = load_mv90_role_cutoffs(Path(mv90_results_path), n_folds=N_FOLDS)
    records, all_docs, fold_of_doc = _load_mv84_aligned_records_with_p_role_max(
        Path(mv84_dir), Path(units_path), Path(vectors_dir), role_classes, mark_names,
    )

    # Part A eligible multi-paragraph sections (>= 2 paras with >= 2 eval sents)
    by_sec_para: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for rec in records:
        by_sec_para.setdefault((rec['doc'], rec['section']), {}).setdefault(rec['para_idx'], []).append(rec)

    eligible_part_a: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key in sorted(by_sec_para):
        elig_paras = {p_id: recs for p_id, recs in by_sec_para[sec_key].items() if len(recs) >= MIN_PARA_SENTS}
        if len(elig_paras) >= MIN_ELIGIBLE_PARAS:
            eligible_part_a.append((sec_key, elig_paras))

    part_a = evaluate_part_a_placement_rescue(
        eligible_part_a,
        all_docs=all_docs,
        fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS,
        perturb_seed=PART_A_PERTURB_SEED,
        insert_seed=PART_A_INSERT_SEED,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=PART_A_SEED,
    )

    # Part B sections (MV-84 substantive roles)
    by_sec: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        by_sec.setdefault((rec['doc'], rec['section']), []).append(rec)

    sections_mv84: list[dict] = []
    for sec_key in sorted(by_sec):
        doc, sec = sec_key
        fold = fold_of_doc[doc]
        m_recs = [
            {**r, 'hard_role_idx': r['mv84_role_idx']}
            for r in by_sec[sec_key]
            if r['mv84_role_idx'] < SUBSTANTIVE_ROLES
        ]
        m_set = {r['hard_role_idx'] for r in m_recs}
        if m_set:
            sections_mv84.append({'doc': doc, 'section': sec, 'fold': fold, 'recs': m_recs, 'm_set': m_set})

    part_b = evaluate_part_b_missing_move_rescue(
        sections_mv84,
        role_names=substantive_roles,
        all_docs=all_docs,
        fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=PART_B_SEED,
    )

    part_c = evaluate_part_c_contextual_grounding(
        records,
        mv90_role_fold_taus=mv90_role_fold_taus,
        all_docs=all_docs,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=PART_C_SEED,
    )

    parity_max_diff = _verify_mv91_parity(
        Path(mv91_results_path), part_a, part_b, part_c, atol=PARITY_ATOL,
    )
    verdicts = evaluate_verdicts(part_a, part_b, part_c)

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'strategic_decision': STRATEGIC_DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': True,
        'cloud_spend_usd': 0.0,
        'freeze_sha256': ver['freeze_sha256'],
        'record_sha256': ver['record_sha256'],
        'mv91_parity_verified': True,
        'mv91_parity_max_abs_diff': parity_max_diff,
        'n_eval_sentences': len(records),
        'n_docs': len(all_docs),
        'bootstrap_draws': bootstrap_draws,
        'part_a_placement_rescue': part_a,
        'part_b_missing_move_rescue': part_b,
        'part_c_contextual_grounding': part_c,
        'verdicts': verdicts,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results)
    results['results_sha256'] = mtm._sha256_file(res_path)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-93: D-112 5x MV-84 & BGE-M3 G-05 Operational Rescue & Contextual Grounding Discovery',
    )
    sub = parser.add_subparsers(dest='cmd', required=True)

    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
        sp.add_argument('--mv90-results', type=Path, default=MV90_RESULTS_PATH)
        sp.add_argument('--mv91-results', type=Path, default=MV91_RESULTS_PATH)
        sp.add_argument('--units-path', type=Path, default=UNITS_PATH)
        sp.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--record', type=Path, default=RECORD)
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv91_results_path=args.mv91_results,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            out=args.out,
            record_path=args.record,
        )
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv91_results_path=args.mv91_results,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            record_path=args.record,
        )
        res = {k: v for k, v in res.items() if k != 'freeze'}
    else:
        res = run(
            out=args.out,
            mv84_dir=args.mv84_dir,
            mv90_results_path=args.mv90_results,
            mv91_results_path=args.mv91_results,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
        res = {
            'row': res['row'],
            'gate': res['gate'],
            'step2_run': res['step2_run'],
            'mv91_parity_verified': res['mv91_parity_verified'],
            'mv91_parity_max_abs_diff': res['mv91_parity_max_abs_diff'],
            'n_eval_sentences': res['n_eval_sentences'],
            'n_docs': res['n_docs'],
            'verdicts': res['verdicts'],
            'results_sha256': res['results_sha256'],
        }

    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
