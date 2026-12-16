"""MV-91: D-112 5x MV-84 & BGE-M3 G-05 Operational Precision/Recall, Unperturbed False-Flag Rate & D-091 Derived Writer-Signal Base-Rate Discovery.

Directly measures ``docs/architecture.md`` §6's operational ``G-05`` gate bars
(``Precision >= 0.70 @ Recall >= 0.50`` AND ``<= 1.0`` false flag per unperturbed document)
on D-023-audited ``5x`` ``MV-84`` (6,037 zero-overlap eval sentences / 24 docs / 327 unique
sections / 5 verbatim document folds) + stored BGE-M3 vectors (``output/epistemic-dims/v3-vectors/``)
at $0.00 USD cloud spend, 0 GPU fits, and 0 LLM requests (Strategic Round 167, D-115).

Strictly LLM-built/provisional (D-110, D-112, D-115, D-034, D-039, D-040) — NOT a ``G-05`` pass,
NOT MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides
nothing for MV-33, MV-43, MV-44, or MV-46.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 10 pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/bijection integrity.
They NEVER inspect or summarize any real-data role labels, mark labels, prediction probabilities,
or vector values, and NEVER call ``numpy.load``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv91-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_5x_g05_operational_discovery freeze --out /work/embed-write/output/moves/mv91-r313
    python -m experiments.d112_5x_g05_operational_discovery verify-freeze --out /work/embed-write/output/moves/mv91-r313
    python -m experiments.d112_5x_g05_operational_discovery run --out /work/embed-write/output/moves/mv91-r313

Memory: memory-maps ``vectors-sentence.npy`` one document at a time (O(doc_sents * 1024) RAM);
operates on 6,037 rows x 1,024 dims (< 40 MB RAM) with Woodbury primal-dual L2-logistic fits.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_missing_move_discovery as mm
from experiments import d112_placement_discovery as pd
from experiments import d112_placement_rival as pr
from experiments import membership
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-91'
GATE = 'd112_5x_g05_operational_discovery'
DECISION = 'D-112'
STRATEGIC_DECISION = 'D-115'
VERSION = 'd112-5x-g05-operational-discovery-v1'

MV84_DIR = Path('/work/embed-write/output/moves/mv84-r313')
UNITS_PATH = pr.UNITS_PATH
VECTORS_DIR = pr.VECTORS_DIR
OUT = Path('/work/embed-write/output/moves/mv91-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = 9
SUBSTANTIVE_ROLES = 8
OTHER_ROLE_IDX = 8
NUM_MARKS = 9
N_FOLDS = 5
MIN_PARA_SENTS = 2
MIN_ELIGIBLE_PARAS = 2
EXPECTED_V3_UNITS_ROWS = pr.EXPECTED_V3_UNITS_ROWS

BOOTSTRAP_DRAWS = 2000
PART_A_PERTURB_SEED = 91001
PART_A_SEED = 91100
PART_B_SEED = 91200
PART_C_SEED = 91300

TIE_ATOL = 1e-12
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

HYBRID_W_GRID = tuple(round(0.05 * i, 2) for i in range(21))
THRESHOLD_GRID = tuple(float(x) for x in d112cal.THRESHOLD_GRID)

G05_MIN_PRECISION = 0.70
G05_MIN_RECALL = 0.50
G05_MAX_FF_PER_DOC = 1.0
DERIVED_MAX_FF_PER_DOC = 10.0
DERIVED_MIN_KAPPA = 0.60

PASSING_MARKS: tuple[str, ...] = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)

# D-091 derived writer-signal role sets mapped to D-112 v3 vocabulary
# (interpret_or_conclude retained alongside D-112 v3 claim/explanatory roles for scheme compatibility).
UNSUPPORTED_ROLES: frozenset[str] = frozenset({
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'interpret_or_conclude',
})
OVERREACH_ROLES: frozenset[str] = frozenset({
    'explain_mechanism_or_cause',
    'propose_or_recommend',
    'interpret_or_conclude',
})
FINDING_ROLE = 'report_finding_or_observation'

PART_A_ARMS = ('bge_centred_loo', 'mv84_role_loo', 'hybrid_oof')
PART_B_ARMS = (
    'length_base_rate',
    'mv84_move_cooc',
    'mv84_move_plus_marks',
    'bge_topic',
    'hybrid_oof',
)

MV84_FILES: tuple[str, ...] = (
    'freeze.json',
    'plan.json',
    'predictions.npz',
    'predictions.json',
    'sections_compat.jsonl',
    'table_compat.jsonl',
    'slice_map.json',
)
MV84_SHA256: dict[str, str] = {
    'freeze.json': '28d9d59b19f6987b372cce2fe111abd7d99f946e8f7dce05a5bce3eef02ff67c',
    'plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
    'predictions.npz': '8e46967b07c0579a0cb784d96580d5031198f071f71908078f6e5619b3689fd8',
    'predictions.json': '4c32597c8e73f946a4712ad0cdf04e9057c67b3a8a9cd8a8fa6541f7360b8bb0',
    'sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'table_compat.jsonl': 'cec8c442453167a646d0d7bd126fb1e35170e6e57614b8dd22c11c455677e566',
    'slice_map.json': '534d4e87f8ecae44b907ad638a024e0c3be8b9b8fbdddf2aa6a8c437a5bd1ef3',
}
DEFAULT_EXPECTED_SHA256: dict[str, dict[str, str]] = {
    'mv84': MV84_SHA256,
    'v3_units': pr.V3_UNITS_SHA256,
    'v3_vectors': pr.V3_VECTORS_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 5x MV-84 & BGE-M3 G-05 operational precision/recall, '
    'unperturbed false-flag-rate & D-091 derived writer-signal base-rate discovery (Strategic Round 167, '
    'D-115; D-110, D-112, D-034, D-039, D-040, D-091) on D-023-audited MV-84 (6,037 zero-overlap eval '
    'sentences / 24 docs / 327 unique sections / 5 verbatim folds) + stored BGE-M3 vectors. '
    'NOT a G-05 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator judgment; '
    'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-91 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'placement_g05_operational_verdict': {
        'target': 'Part A1 (1:1 perturbed-doc) best arm among bge_centred_loo and hybrid_oof',
        'placement_meets_g05_operational_bar': (
            'precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'placement_meets_precision_but_exceeds_ff_budget': (
            'precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 AND unperturbed_ff_per_doc_at_r50 > 1.0'
        ),
        'placement_below_g05_operational_bar': 'otherwise',
    },
    'missing_move_g05_operational_verdict': {
        'target': (
            'Part B raw_prob best arm among mv84_move_cooc, mv84_move_plus_marks, hybrid_oof '
            'beating length_base_rate on pr_auc (ci_lo > 0.0)'
        ),
        'missing_move_meets_g05_operational_bar': (
            'beats_base_pr_auc (ci_lo > 0.0) AND precision_at_r50 >= 0.70 AND recall_at_r50 >= 0.50 '
            'AND unperturbed_ff_per_doc_at_r50 <= 1.0'
        ),
        'missing_move_signal_real_but_below_g05_bar': (
            'beats_base_pr_auc (ci_lo > 0.0) AND misses 0.70 / 0.50 / <= 1.0 FF bar'
        ),
        'missing_move_fails_g05_route_to_slow_layer': 'otherwise',
    },
    'derived_signals_feasibility_verdict': {
        'target': 'Part C MV-84 (0.50) vs agreed teacher on unsupported_candidate',
        'derived_signals_actionable_and_faithful': (
            'unsupported flags_per_doc <= 10.0 AND mv84_vs_teacher unsupported_kappa >= 0.60'
        ),
        'derived_signals_faithful_but_high_volume': (
            'mv84_vs_teacher unsupported_kappa >= 0.60 AND unsupported flags_per_doc > 10.0'
        ),
        'derived_signals_noisy_needs_refinement': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mm.__file__).name: mtm._sha256_file(mm.__file__),
        Path(pr.__file__).name: mtm._sha256_file(pr.__file__),
        Path(pd.__file__).name: mtm._sha256_file(pd.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(membership.__file__).name: mtm._sha256_file(membership.__file__),
    }


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _seeds_dict() -> dict[str, int]:
    return {
        'part_a_perturb': PART_A_PERTURB_SEED,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-91 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_discovery verify-freeze '
            f'--out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-91 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_5x_g05_operational_discovery run '
            f'--out {out}{rec_flag}'
        ),
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/pred/vector reads, ZERO np.load) -------------------

def _read_structural_table(
    table_path: Path,
    sec_para_lens: dict[tuple[str, str], list[int]],
    label: str,
) -> dict:
    """Read ONLY structural keys (doc, section, sentence, fold, use, counts) from table_compat.jsonl."""
    p = Path(table_path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')

    seen_keys: set[tuple[str, str, int]] = set()
    fold_of_doc: dict[str, int] = {}
    docs_by_fold: dict[int, set[str]] = {f: set() for f in range(N_FOLDS)}
    sents_by_fold: dict[int, int] = {f: 0 for f in range(N_FOLDS)}
    sec_para_eval_counts: dict[tuple[str, str], dict[int, int]] = {}
    eval_sentences = 0

    # Precompute sentence -> paragraph index map per section
    sec_sent_to_para: dict[tuple[str, str], list[int]] = {}
    for key, plens in sec_para_lens.items():
        mapping: list[int] = []
        for p_idx, plen in enumerate(plens):
            mapping.extend([p_idx] * plen)
        sec_sent_to_para[key] = mapping

    with p.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj.get('doc')
            sec = obj.get('section')
            sent = obj.get('sentence')
            fold = obj.get('fold')
            use = obj.get('use')
            counts = obj.get('counts')
            if not isinstance(doc, str) or not doc.strip():
                raise SystemExit(f'refused: {label} line {line_no} invalid doc')
            if not isinstance(sec, str) or not sec.strip():
                raise SystemExit(f'refused: {label} line {line_no} invalid section')
            if not mtm._is_int(sent) or sent < 0:
                raise SystemExit(f'refused: {label} line {line_no} invalid sentence index')
            if not mtm._is_int(fold) or fold < 0 or fold >= N_FOLDS:
                raise SystemExit(f'refused: {label} line {line_no} invalid fold {fold!r}')
            sec_key = (doc, sec)
            if sec_key not in sec_sent_to_para:
                raise SystemExit(f'refused: {label} line {line_no} references unknown section')
            if sent >= len(sec_sent_to_para[sec_key]):
                raise SystemExit(f'refused: {label} line {line_no} sentence index out of bounds')
            s_key = (doc, sec, int(sent))
            if s_key in seen_keys:
                raise SystemExit(f'refused: {label} line {line_no} duplicate sentence key')
            seen_keys.add(s_key)

            prev_f = fold_of_doc.get(doc)
            if prev_f is not None and prev_f != fold:
                raise SystemExit(f'refused: {label} line {line_no} inconsistent fold for document')
            fold_of_doc[doc] = int(fold)

            if use == 'main' and counts is True:
                eval_sentences += 1
                docs_by_fold[int(fold)].add(doc)
                sents_by_fold[int(fold)] += 1
                p_idx = sec_sent_to_para[sec_key][int(sent)]
                sec_counts = sec_para_eval_counts.setdefault(sec_key, {})
                sec_counts[p_idx] = sec_counts.get(p_idx, 0) + 1

    if eval_sentences == 0:
        raise SystemExit(f'refused: {label} has zero eval sentences')

    multi_para_secs = 0
    eligible_paras = 0
    eligible_sents = 0
    for _sec_key, p_counts in sec_para_eval_counts.items():
        elig = [cnt for cnt in p_counts.values() if cnt >= MIN_PARA_SENTS]
        if len(elig) >= MIN_ELIGIBLE_PARAS:
            multi_para_secs += 1
            eligible_paras += len(elig)
            eligible_sents += sum(elig)

    return {
        'docs': len(fold_of_doc),
        'sections': len(sec_para_eval_counts),
        'eval_sentences': eval_sentences,
        'total_context_sentences': sum(sum(v) for v in sec_para_lens.values()),
        'raw_multi_para_sections_ge2_paras_ge2_sents': multi_para_secs,
        'raw_eligible_paragraphs': eligible_paras,
        'raw_eligible_sentences': eligible_sents,
        'fold_counts': {
            str(f): {
                'documents': len(docs_by_fold[f]),
                'sentences': sents_by_fold[f],
            }
            for f in range(N_FOLDS)
        },
    }


def verify_inputs(
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 10 pinned upstream files, structural metadata, fold integrity, and 1-to-1 bijection."""
    mv84_dir = Path(mv84_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)
    exp = expected_sha256 or {}

    mv84_sha = pd._verify_file_hashes(mv84_dir, MV84_FILES, exp.get('mv84'), 'mv84')
    v3_units_sha = pd._verify_file_hashes(
        units_path.parent, (units_path.name,), exp.get('v3_units'), 'v3_units',
    )
    v3_vectors_sha = pd._verify_file_hashes(
        vectors_dir, tuple(pr.V3_VECTORS_SHA256), exp.get('v3_vectors'), 'v3_vectors',
    )
    upstream_sha256 = {
        'mv84': mv84_sha,
        'v3_units': v3_units_sha,
        'v3_vectors': v3_vectors_sha,
    }

    # Verify plan.json structural metadata (zero labels)
    plan_doc = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    role_classes = pd._extract_role_classes(plan_doc, 'mv84')
    if len(role_classes) != NUM_ROLES or role_classes[OTHER_ROLE_IDX] != 'other':
        raise SystemExit(
            f'refused: expected {NUM_ROLES} role classes with index {OTHER_ROLE_IDX} == "other", got {role_classes!r}'
        )
    mark_names = pd._extract_mark_names(plan_doc, 'mv84')
    for pm in PASSING_MARKS:
        if pm not in mark_names:
            raise SystemExit(f'refused: passing mark {pm!r} absent from mv84/plan.json marks')
    if 'boosted' not in mark_names:
        raise SystemExit('refused: boosted mark absent from mv84/plan.json marks')

    # Verify predictions.json plan_sha256 & selected_models presence (zero prediction values)
    pred_meta = mtm._load_json(mv84_dir / 'predictions.json', 'mv84/predictions.json')
    if pred_meta.get('plan_sha256') != mv84_sha['plan.json']:
        raise SystemExit('refused: mv84/predictions.json plan_sha256 mismatch with mv84/plan.json')
    if not isinstance(pred_meta.get('selected_models'), dict) or not pred_meta['selected_models']:
        raise SystemExit('refused: mv84/predictions.json missing non-empty selected_models')

    # Verify slice_map.json structural entry count
    slice_map = mtm._load_json(mv84_dir / 'slice_map.json', 'mv84/slice_map.json')
    slice_entries = slice_map.get('entries')
    if not isinstance(slice_entries, dict) or not slice_entries:
        raise SystemExit('refused: mv84/slice_map.json missing non-empty entries')

    # Verify sections_compat.jsonl + table_compat.jsonl structural counts (ZERO label reads)
    sec_para_lens, _sec_order = pd._read_structural_sections(
        mv84_dir / 'sections_compat.jsonl', 'mv84/sections_compat.jsonl',
    )
    mv84_counts = _read_structural_table(
        mv84_dir / 'table_compat.jsonl', sec_para_lens, 'mv84/table_compat.jsonl',
    )
    if len(slice_entries) != mv84_counts['eval_sentences']:
        raise SystemExit(
            f'refused: mv84/slice_map.json entries ({len(slice_entries)}) != '
            f'table_compat.jsonl eval_sentences ({mv84_counts["eval_sentences"]})'
        )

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
    _, mv84_matched = pr._match_sections_to_units(
        mv84_dir / 'sections_compat.jsonl', key_to_rows, 'mv84/sections_compat.jsonl',
    )

    structural_counts = {
        'mv84': mv84_counts,
        'bijection': {
            'v3_units_rows': n_units_rows,
            'vectors_meta_done': int(done_rows),
            'mv84_context_sentences_matched': mv84_matched,
            'mv84_misses': 0,
            'mv84_duplicates': 0,
            'bijection_exact_1_to_1': True,
        },
    }

    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': role_classes,
        'substantive_roles': role_classes[:SUBSTANTIVE_ROLES],
        'mark_names': mark_names,
        'structural_counts': structural_counts,
    }


def freeze(
    mv84_dir: Path = MV84_DIR,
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
        'armijo_c1': ARMIJO_C1,
        'armijo_beta': ARMIJO_BETA,
        'intercept_penalized': False,
        'lambda_len': LAMBDA_LEN,
        'lambda_move': LAMBDA_MOVE,
        'lambda_topic': LAMBDA_TOPIC,
        'woodbury_dim_threshold': WOODBURY_DIM_THRESHOLD,
        'constant_label_intercept': 20.0,
    }
    derived_rules_spec = {
        'unsupported_roles': sorted(UNSUPPORTED_ROLES),
        'overreach_roles': sorted(OVERREACH_ROLES),
        'finding_role': FINDING_ROLE,
        'unsupported_window_plus_minus': 2,
        'unsupported_window_distance_basis': 'true_in_para_idx_abs_diff_le_2',
        'primary_agreement_mask': {
            'unsupported': (
                'teacher_role is not None and teacher_marks[cites_source] is not None '
                'and teacher_marks[hedged] is not None'
            ),
            'overreach': 'teacher_role is not None and teacher_marks[boosted] is not None',
            'volume_reporting': 'all_eval_sentences',
            'secondary_diagnostic': 'all_eval_vs_teacher',
        },
        'vocabulary_note': (
            'D-112 v3 uses explain_mechanism_or_cause and propose_or_recommend in place of D-090 '
            'interpret_or_conclude; interpret_or_conclude is retained in both role sets for scheme compatibility.'
        ),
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
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'passing_marks': list(PASSING_MARKS),
        'part_a_arms': list(PART_A_ARMS),
        'part_b_arms': list(PART_B_ARMS),
        'g05_bars': {
            'min_precision': G05_MIN_PRECISION,
            'min_recall': G05_MIN_RECALL,
            'max_unperturbed_ff_per_doc': G05_MAX_FF_PER_DOC,
        },
        'derived_bars': {
            'max_unsupported_ff_per_doc': DERIVED_MAX_FF_PER_DOC,
            'min_unsupported_kappa': DERIVED_MIN_KAPPA,
        },
        'derived_rules_spec': derived_rules_spec,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'tie_atol': TIE_ATOL,
        'norm_atol': NORM_ATOL,
        'std_atol': STD_ATOL,
        'hybrid_w_grid': list(HYBRID_W_GRID),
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
                'Step 1 review-gated D-034 freeze (Strategic Round 167, D-115; D-110, D-112, D-039, D-040, D-091). '
                'Strictly LLM-built provisional 5x MV-84 & BGE-M3 G-05 operational precision/recall, unperturbed '
                'false-flag-rate & D-091 derived writer-signal base-rate discovery. Strict Step-1 blindness: zero '
                'real-data label/prediction/vector-value reads, zero np.load calls, zero GPU fits, zero LLM requests, '
                '$0.00 USD. NOT a G-05 pass, NOT MV-46 final scheme, decides nothing for MV-33, MV-43, MV-44, or MV-46.'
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
        'cloud_spend_usd': 0.0,
        'substantive_roles': verified['substantive_roles'],
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-91 Step 1 freeze (ZERO label/pred/vector reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv91/freeze.json')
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
    req_groups = {'mv84', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv84_dir=mv84_dir,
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

fit_logistic_l2 = mm.fit_logistic_l2
predict_logistic_l2 = mm.predict_logistic_l2
_sigmoid = mm._sigmoid


def _safe_logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return float(math.log(pc / (1.0 - pc)))


def _unit_vec(v: np.ndarray, norm_atol: float = NORM_ATOL) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n <= norm_atol:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / n


def _prepare_tie_groups(scores: np.ndarray, tie_atol: float = TIE_ATOL) -> tuple[np.ndarray, np.ndarray, int]:
    """Sort scores descending and assign each sorted element a tie-group index 0..G-1."""
    s = np.asarray(scores, dtype=np.float64)
    n = len(s)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), 0
    order = np.argsort(-s, kind='mergesort')
    s_sorted = s[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        change[1:] = np.abs(s_sorted[1:] - s_sorted[:-1]) > tie_atol
    group_id = np.cumsum(change) - 1
    n_groups = int(group_id[-1]) + 1
    return order, group_id, n_groups


def _weighted_pr_roc_auc_from_groups(
    y_sorted: np.ndarray,
    group_id: np.ndarray,
    n_groups: int,
    w_sorted: np.ndarray,
) -> tuple[float | None, float | None]:
    """Exact tie-group step-function PR-AUC and mid-rank Mann-Whitney ROC-AUC for weighted rows."""
    if n_groups == 0 or len(y_sorted) == 0:
        return None, None
    pos_w = w_sorted * y_sorted
    neg_w = w_sorted * (1.0 - y_sorted)
    p_grp = np.bincount(group_id, weights=pos_w, minlength=n_groups)
    n_grp = np.bincount(group_id, weights=neg_w, minlength=n_groups)

    tot_p = float(p_grp.sum())
    tot_n = float(n_grp.sum())
    if tot_p <= 0.0 or tot_n <= 0.0:
        return None, None

    cum_p = np.cumsum(p_grp)
    cum_n = np.cumsum(n_grp)
    tot_cum = cum_p + cum_n
    # Exact tie-group PR-AUC: sum_g (p_grp[g] / tot_p) * (cum_p[g] / tot_cum[g])
    nonzero = tot_cum > 0.0
    pr_auc = float(np.sum((p_grp[nonzero] / tot_p) * (cum_p[nonzero] / tot_cum[nonzero])))

    # Exact mid-rank ROC-AUC: P(score_pos > score_neg) + 0.5 * P(score_pos == score_neg)
    # Negatives strictly below group g = tot_n - cum_n[g]
    neg_below = tot_n - cum_n
    roc_auc = float(np.sum(p_grp * (neg_below + 0.5 * n_grp)) / (tot_p * tot_n))
    return pr_auc, roc_auc


def compute_pr_auc(scores: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float | None:
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    w = np.ones(len(s), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    order, group_id, n_groups = _prepare_tie_groups(s)
    pr_auc, _ = _weighted_pr_roc_auc_from_groups(yv[order], group_id, n_groups, w[order])
    return pr_auc


def compute_roc_auc(scores: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float | None:
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    w = np.ones(len(s), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    order, group_id, n_groups = _prepare_tie_groups(s)
    _, roc_auc = _weighted_pr_roc_auc_from_groups(yv[order], group_id, n_groups, w[order])
    return roc_auc


def select_tau_for_recall(
    train_scores: np.ndarray,
    train_y: np.ndarray,
    *,
    target_recall: float = G05_MIN_RECALL,
) -> float:
    """Highest threshold tau achieving recall(train_scores >= tau) >= target_recall on training positives."""
    pos_scores = np.asarray(train_scores, dtype=np.float64)[np.asarray(train_y, dtype=np.int8) == 1]
    if len(pos_scores) == 0:
        return float('inf')
    pos_desc = np.sort(pos_scores)[::-1]
    k_need = max(1, min(len(pos_desc), int(math.ceil(target_recall * len(pos_desc) - 1e-12))))
    return float(pos_desc[k_need - 1])


def select_tau_for_ff_budget(
    train_scores: np.ndarray,
    train_y: np.ndarray,
    train_n_docs: int,
    *,
    max_ff_per_doc: float = G05_MAX_FF_PER_DOC,
) -> float:
    """Lowest threshold tau achieving training unperturbed_false_flags_per_doc <= max_ff_per_doc."""
    s = np.asarray(train_scores, dtype=np.float64)
    yv = np.asarray(train_y, dtype=np.int8)
    neg_scores = s[yv == 0]
    if len(neg_scores) == 0 or train_n_docs <= 0:
        return float(np.min(s)) if len(s) > 0 else 0.0
    max_fp = int(math.floor(max_ff_per_doc * float(train_n_docs) + 1e-12))
    if len(neg_scores) <= max_fp:
        return float(np.min(s))

    neg_asc = np.sort(neg_scores)
    # Candidate thresholds: all unique training scores plus max(train_scores) + 1.0
    cands = np.unique(s)
    cands = np.append(cands, float(cands[-1]) + 1.0)
    # For each candidate tau, count of neg_scores >= tau is len(neg_asc) - searchsorted(neg_asc, tau, side='left')
    fp_counts = len(neg_asc) - np.searchsorted(neg_asc, cands, side='left')
    valid = np.flatnonzero(fp_counts <= max_fp)
    if len(valid) == 0:
        return float(cands[-1])
    return float(cands[int(valid[0])])


def _summarize_boot_vals(figure: float | None, vals: list[float], n_docs: int) -> dict:
    if figure is None or not math.isfinite(figure):
        return {'figure': None, 'ci_lo': None, 'ci_hi': None, 'n_docs': n_docs, 'valid_draws': len(vals)}
    if not vals:
        return {'figure': float(figure), 'ci_lo': None, 'ci_hi': None, 'n_docs': n_docs, 'valid_draws': 0}
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975], method='linear')
    return {
        'figure': float(figure),
        'ci_lo': float(lo),
        'ci_hi': float(hi),
        'n_docs': n_docs,
        'valid_draws': len(vals),
    }


def evaluate_oof_operational_metrics(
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
    """Strictly OOF threshold selection (tau_r50_k, tau_1ff_k) + G-05 operational metrics + doc-cluster CIs."""
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    tau_r50_by_fold: dict[str, float] = {}
    tau_1ff_by_fold: dict[str, float] = {}
    flag_r50 = np.zeros(len(s), dtype=np.int8)
    flag_1ff = np.zeros(len(s), dtype=np.int8)

    for k in range(n_folds):
        tr_mask = f_arr != k
        va_mask = f_arr == k
        tr_docs = [d for d in sorted_docs if fold_of_doc[d] != k]
        tau_r50 = select_tau_for_recall(s[tr_mask], yv[tr_mask], target_recall=G05_MIN_RECALL)
        tau_1ff = select_tau_for_ff_budget(s[tr_mask], yv[tr_mask], len(tr_docs), max_ff_per_doc=G05_MAX_FF_PER_DOC)
        tau_r50_by_fold[str(k)] = float(tau_r50)
        tau_1ff_by_fold[str(k)] = float(tau_1ff)
        if np.any(va_mask):
            flag_r50[va_mask] = (s[va_mask] >= tau_r50).astype(np.int8)
            flag_1ff[va_mask] = (s[va_mask] >= tau_1ff).astype(np.int8)

    # Per-doc counts for fast exact cluster bootstrap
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
    order, group_id, n_groups = _prepare_tie_groups(s)
    y_sorted = yv[order].astype(np.float64)
    doc_idx_sorted = row_doc_idx[order]
    pr_fig, roc_fig = _weighted_pr_roc_auc_from_groups(y_sorted, group_id, n_groups, np.ones(len(s), dtype=np.float64))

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
            pr_b, roc_b = _weighted_pr_roc_auc_from_groups(y_sorted, group_id, n_groups, w_sorted)
            if pr_b is not None:
                boot_vals['pr_auc'].append(pr_b)
            if roc_b is not None:
                boot_vals['roc_auc'].append(roc_b)

    out = {k: _summarize_boot_vals(figs[k], boot_vals[k], n_docs) for k in figs}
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
    out['oof_thresholds'] = {
        'tau_r50_by_fold': tau_r50_by_fold,
        'tau_1ff_by_fold': tau_1ff_by_fold,
    }
    return out


def paired_pr_auc_diff_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    docs: list[str],
    *,
    all_docs: list[str],
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_B_SEED,
) -> dict:
    """Paired whole-document cluster bootstrap for PR-AUC(A) - PR-AUC(B)."""
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    ord_a, grp_a, ng_a = _prepare_tie_groups(sa)
    ord_b, grp_b, ng_b = _prepare_tie_groups(sb)
    ya_s, da_s = yv[ord_a], row_doc_idx[ord_a]
    yb_s, db_s = yv[ord_b], row_doc_idx[ord_b]
    ones = np.ones(len(sa), dtype=np.float64)
    pra, _ = _weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, ones)
    prb, _ = _weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, ones)
    fig = (pra - prb) if (pra is not None and prb is not None) else None

    rng = np.random.default_rng(bootstrap_seed)
    vals: list[float] = []
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w_doc = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            pa, _ = _weighted_pr_roc_auc_from_groups(ya_s, grp_a, ng_a, w_doc[da_s])
            pb, _ = _weighted_pr_roc_auc_from_groups(yb_s, grp_b, ng_b, w_doc[db_s])
            if pa is not None and pb is not None:
                vals.append(pa - pb)
    return {'pr_auc': _summarize_boot_vals(fig, vals, n_docs)}


def _fit_nested_oof_hybrid(
    score_primary: np.ndarray,
    score_secondary: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    w_grid: tuple[float, ...] = HYBRID_W_GRID,
) -> tuple[np.ndarray, dict[str, dict]]:
    """Nested inner-LOFO 1-parameter standardized blend: w_k* * z_secondary + (1 - w_k*) * z_primary."""
    s1 = np.asarray(score_primary, dtype=np.float64)
    s2 = np.asarray(score_secondary, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int8)
    f_arr = np.asarray(folds, dtype=np.int64)
    oof_hybrid = np.zeros(len(s1), dtype=np.float64)
    fold_info: dict[str, dict] = {}

    def _std_params(arr: np.ndarray) -> tuple[float, float]:
        if len(arr) == 0:
            return 0.0, 1.0
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=0))
        return mu, (sd if (math.isfinite(sd) and sd > STD_ATOL) else 1.0)

    for k in range(n_folds):
        tr_folds = [f for f in range(n_folds) if f != k]
        tr_mask = f_arr != k
        va_mask = f_arr == k

        # Inner 4-fold LOFO standardization on training folds != k
        in_z1 = np.zeros(int(np.sum(tr_mask)), dtype=np.float64)
        in_z2 = np.zeros(int(np.sum(tr_mask)), dtype=np.float64)
        in_y = yv[tr_mask]
        tr_f = f_arr[tr_mask]
        tr_s1 = s1[tr_mask]
        tr_s2 = s2[tr_mask]
        for f_in in tr_folds:
            inner_tr = tr_f != f_in
            inner_va = tr_f == f_in
            if not np.any(inner_va):
                continue
            m1, sd1 = _std_params(tr_s1[inner_tr])
            m2, sd2 = _std_params(tr_s2[inner_tr])
            in_z1[inner_va] = (tr_s1[inner_va] - m1) / sd1
            in_z2[inner_va] = (tr_s2[inner_va] - m2) / sd2

        best_w = float(w_grid[0])
        best_pr = -1.0
        for w in w_grid:
            wf = float(w)
            comb = (1.0 - wf) * in_z1 + wf * in_z2
            pr_val = compute_pr_auc(comb, in_y)
            pr_num = -1.0 if pr_val is None else float(pr_val)
            if pr_num > best_pr + TIE_ATOL:
                best_pr = pr_num
                best_w = wf

        mu1, sd1 = _std_params(tr_s1)
        mu2, sd2 = _std_params(tr_s2)
        if np.any(va_mask):
            z1_va = (s1[va_mask] - mu1) / sd1
            z2_va = (s2[va_mask] - mu2) / sd2
            oof_hybrid[va_mask] = (1.0 - best_w) * z1_va + best_w * z2_va
        fold_info[str(k)] = {
            'w_star': best_w,
            'inner_oof_pr_auc': None if best_pr < 0.0 else best_pr,
            'mu_primary': mu1,
            'sigma_primary': sd1,
            'mu_secondary': mu2,
            'sigma_secondary': sd2,
        }
    return oof_hybrid, fold_info


# --- Part A: Operational Cross-Paragraph Placement Flagging (G-05 Misplaced Move) --------------------------------

def _placement_anomaly_scores_for_section(
    paras: dict[int, list[dict]],
    vec_key: str,
) -> tuple[dict[tuple[int, int], float], dict[tuple[int, int, int], float]]:
    """Compute unperturbed A(s, p_home) and all perturbed A(s, p_dest) with zero leakage."""
    para_ids = sorted(paras)
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = {}
    for p_id in para_ids:
        vecs = [r[vec_key] for r in paras[p_id]]
        sums[p_id] = np.sum(vecs, axis=0)
        counts[p_id] = len(vecs)

    unpert: dict[tuple[int, int], float] = {}
    pert: dict[tuple[int, int, int], float] = {}

    for p_home in para_ids:
        for local_i, rec in enumerate(paras[p_home]):
            v = rec[vec_key]
            # Remove s from p_home (zero leakage!)
            sum_home_loo = sums[p_home] - v
            cnt_home_loo = counts[p_home] - 1
            sim_by_p: dict[int, float] = {}
            for p_id in para_ids:
                if p_id == p_home:
                    sim_by_p[p_id] = pr.score_bge_loo(v, sum_home_loo, cnt_home_loo, norm_atol=NORM_ATOL)
                else:
                    sim_by_p[p_id] = pr.score_bge_loo(v, sums[p_id], counts[p_id], norm_atol=NORM_ATOL)

            other_home = [sim_by_p[p_id] for p_id in para_ids if p_id != p_home]
            unpert[(p_home, local_i)] = float(max(other_home) - sim_by_p[p_home])

            for p_dest in para_ids:
                if p_dest == p_home:
                    continue
                other_dest = [sim_by_p[p_id] for p_id in para_ids if p_id != p_dest]
                pert[(p_home, local_i, p_dest)] = float(max(other_dest) - sim_by_p[p_dest])

    return unpert, pert


def evaluate_part_a_placement(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    perturb_seed: int = PART_A_PERTURB_SEED,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_A_SEED,
) -> dict:
    """Evaluate Part A operational placement flagging: Task A1 (1:1 perturbed-doc) & Task A2 (full enum)."""
    # Normalize role_p8 once per sentence
    prepped: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key, paras in sorted(eligible_sections, key=lambda x: x[0]):
        new_paras: dict[int, list[dict]] = {}
        for p_id in sorted(paras):
            recs = []
            for r in paras[p_id]:
                rr = dict(r)
                rr['role_u8'] = _unit_vec(r['role_p8'], norm_atol=NORM_ATOL)
                recs.append(rr)
            new_paras[p_id] = recs
        prepped.append((sec_key, new_paras))

    rng = np.random.default_rng(perturb_seed)

    # Collect Task A1 (1:1 perturbed-doc: 1 seeded moved sentence per eligible section) and Task A2 (all destinations)
    a1_bge: list[float] = []
    a1_role: list[float] = []
    a1_y: list[int] = []
    a1_docs: list[str] = []
    a1_folds: list[int] = []

    a2_bge: list[float] = []
    a2_role: list[float] = []
    a2_y: list[int] = []
    a2_docs: list[str] = []
    a2_folds: list[int] = []

    for (doc, _sec), paras in prepped:
        fold = fold_of_doc[doc]
        para_ids = sorted(paras)
        u_bge, p_bge = _placement_anomaly_scores_for_section(paras, 'bge_vec')
        u_role, p_role = _placement_anomaly_scores_for_section(paras, 'role_u8')

        all_sent_slots: list[tuple[int, int]] = []
        for p_home in para_ids:
            for local_i in range(len(paras[p_home])):
                all_sent_slots.append((p_home, local_i))
                # Unperturbed negative control in both Task A1 and Task A2
                a1_bge.append(u_bge[(p_home, local_i)])
                a1_role.append(u_role[(p_home, local_i)])
                a1_y.append(0)
                a1_docs.append(doc)
                a1_folds.append(fold)

                a2_bge.append(u_bge[(p_home, local_i)])
                a2_role.append(u_role[(p_home, local_i)])
                a2_y.append(0)
                a2_docs.append(doc)
                a2_folds.append(fold)

                # All destinations for Task A2
                for p_dest in para_ids:
                    if p_dest == p_home:
                        continue
                    a2_bge.append(p_bge[(p_home, local_i, p_dest)])
                    a2_role.append(p_role[(p_home, local_i, p_dest)])
                    a2_y.append(1)
                    a2_docs.append(doc)
                    a2_folds.append(fold)

        # Task A1: 1 deterministic seeded sentence moved to 1 deterministic other paragraph per eligible section
        pick_idx = int(rng.integers(0, len(all_sent_slots)))
        p_home_pick, local_i_pick = all_sent_slots[pick_idx]
        other_dests = [p_id for p_id in para_ids if p_id != p_home_pick]
        p_dest_pick = other_dests[int(rng.integers(0, len(other_dests)))]
        a1_bge.append(p_bge[(p_home_pick, local_i_pick, p_dest_pick)])
        a1_role.append(p_role[(p_home_pick, local_i_pick, p_dest_pick)])
        a1_y.append(1)
        a1_docs.append(doc)
        a1_folds.append(fold)

    def _eval_task(bge_l: list[float], role_l: list[float], y_l: list[int], docs_l: list[str], folds_l: list[int]) -> dict:
        s_bge = np.asarray(bge_l, dtype=np.float64)
        s_role = np.asarray(role_l, dtype=np.float64)
        y_arr = np.asarray(y_l, dtype=np.int8)
        f_arr = np.asarray(folds_l, dtype=np.int64)
        s_hyb, hyb_folds = _fit_nested_oof_hybrid(s_bge, s_role, y_arr, f_arr, n_folds=n_folds)
        arms = {
            'bge_centred_loo': evaluate_oof_operational_metrics(
                s_bge, y_arr, docs_l, f_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
            'mv84_role_loo': evaluate_oof_operational_metrics(
                s_role, y_arr, docs_l, f_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
            'hybrid_oof': evaluate_oof_operational_metrics(
                s_hyb, y_arr, docs_l, f_arr, all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
        }
        return {
            'arms': arms,
            'hybrid_oof_folds': hyb_folds,
            'paired_diffs': {
                'hybrid_minus_bge': paired_pr_auc_diff_bootstrap(
                    s_hyb, s_bge, y_arr, docs_l, all_docs=all_docs,
                    bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
                ),
                'bge_minus_role': paired_pr_auc_diff_bootstrap(
                    s_bge, s_role, y_arr, docs_l, all_docs=all_docs,
                    bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
                ),
            },
        }

    return {
        'eligible_sections': len(prepped),
        'perturb_seed': perturb_seed,
        'task_a1_1to1': _eval_task(a1_bge, a1_role, a1_y, a1_docs, a1_folds),
        'task_a2_full_enum': _eval_task(a2_bge, a2_role, a2_y, a2_docs, a2_folds),
    }


# --- Part B: Operational Section Missing-Move Flagging (G-05 Missing Move) ---------------------------------------

def _build_section_features(
    sub_recs: list[dict],
    target_role: int,
    arm: str,
    *,
    use_teacher: bool = False,
) -> np.ndarray:
    """Build raw feature vector for section subset S under a given Part B arm."""
    n_s = len(sub_recs)
    log_len = math.log1p(float(n_s))
    if arm == 'length_base_rate':
        return np.array([log_len], dtype=np.float64)

    if arm in ('mv84_move_cooc', 'mv84_move_plus_marks', 'teacher_move_cooc'):
        if use_teacher:
            p8 = np.zeros((n_s, SUBSTANTIVE_ROLES), dtype=np.float64)
            for i, r in enumerate(sub_recs):
                p8[i, r['teacher_role_idx']] = 1.0
        else:
            p8 = np.stack([r['role_p8'] for r in sub_recs], axis=0)
        base_feat = mm._move_cooc_features(p8, target_role)  # 15 dims: [log(1+|S|), present_j, share_j]
        if arm == 'mv84_move_plus_marks':
            mark_mat = np.stack([r['passing_marks_probs'] for r in sub_recs], axis=0)  # (n_s, 7)
            mark_means = mark_mat.mean(axis=0)
            return np.concatenate([base_feat, mark_means])  # 22 dims
        return base_feat

    if arm == 'bge_topic':
        vecs = np.stack([r['bge_vec'] for r in sub_recs], axis=0)
        u_mean = _unit_vec(vecs.mean(axis=0), norm_atol=NORM_ATOL)
        return np.concatenate([[log_len], u_mean])  # 1025 dims

    raise SystemExit(f'refused: unknown Part B arm {arm!r}')


def _fit_and_predict_role_fold(
    train_secs: list[dict],
    val_secs: list[dict],
    target_role: int,
    arm: str,
    *,
    use_teacher: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit L2-logistic for role r on train_secs (leave-role-out) and predict logits on val_secs instances."""
    X_tr_list: list[np.ndarray] = []
    y_tr_list: list[int] = []
    for sec in train_secs:
        m_set = sec['m_set']
        if target_role in m_set:
            if len(m_set) >= 2:
                sub = [r for r in sec['recs'] if r['hard_role_idx'] != target_role]
                if sub:
                    X_tr_list.append(_build_section_features(sub, target_role, arm, use_teacher=use_teacher))
                    y_tr_list.append(1)
        else:
            if len(m_set) >= 1 and sec['recs']:
                X_tr_list.append(_build_section_features(sec['recs'], target_role, arm, use_teacher=use_teacher))
                y_tr_list.append(0)

    X_va_list: list[np.ndarray] = []
    y_va_list: list[int] = []
    for sec in val_secs:
        m_set = sec['m_set']
        if not (2 <= len(m_set) <= 7):
            continue
        if target_role in m_set:
            sub = [r for r in sec['recs'] if r['hard_role_idx'] != target_role]
            if sub:
                X_va_list.append(_build_section_features(sub, target_role, arm, use_teacher=use_teacher))
                y_va_list.append(1)
        else:
            X_va_list.append(_build_section_features(sec['recs'], target_role, arm, use_teacher=use_teacher))
            y_va_list.append(0)

    if not X_va_list:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int8), 0.5

    y_tr = np.asarray(y_tr_list, dtype=np.float64)
    base_rate = float(np.mean(y_tr)) if len(y_tr) > 0 else 0.5
    X_tr = np.stack(X_tr_list, axis=0) if X_tr_list else np.zeros((0, len(X_va_list[0])), dtype=np.float64)
    X_va = np.stack(X_va_list, axis=0)

    # Standardize features strictly on training fold (for bge_topic, keep unit-sphere dims raw!)
    if arm == 'bge_topic':
        if len(X_tr) > 0:
            mu0 = float(np.mean(X_tr[:, 0]))
            sd0 = float(np.std(X_tr[:, 0], ddof=0))
            sd0 = sd0 if (math.isfinite(sd0) and sd0 > STD_ATOL) else 1.0
            X_tr_s = X_tr.copy()
            X_va_s = X_va.copy()
            X_tr_s[:, 0] = (X_tr[:, 0] - mu0) / sd0
            X_va_s[:, 0] = (X_va[:, 0] - mu0) / sd0
        else:
            X_tr_s, X_va_s = X_tr, X_va
        lam = np.full(X_va.shape[1], LAMBDA_TOPIC, dtype=np.float64)
        lam[0] = LAMBDA_LEN
    else:
        if len(X_tr) > 0:
            mu = X_tr.mean(axis=0)
            sd = X_tr.std(axis=0, ddof=0)
            sd = np.where(np.isfinite(sd) & (sd > STD_ATOL), sd, 1.0)
            X_tr_s = (X_tr - mu[None, :]) / sd[None, :]
            X_va_s = (X_va - mu[None, :]) / sd[None, :]
        else:
            X_tr_s, X_va_s = X_tr, X_va
        lam = np.full(X_va.shape[1], LAMBDA_MOVE if arm != 'length_base_rate' else LAMBDA_LEN, dtype=np.float64)

    model = fit_logistic_l2(X_tr_s, y_tr, lam=lam, gtol=LOGISTIC_GTOL, max_iter=LOGISTIC_MAX_ITER, solver='auto')
    if not model['converged']:
        raise SystemExit(
            f'refused: Part B fit_logistic_l2 did not converge for arm={arm} role={target_role} '
            f'(grad_norm={model["grad_norm"]})'
        )
    logits = np.asarray(predict_logistic_l2(model, X_va_s), dtype=np.float64)
    return logits, np.asarray(y_va_list, dtype=np.int8), base_rate


def _collect_part_b_oof_logits(
    sections: list[dict],
    arm: str,
    *,
    n_folds: int = N_FOLDS,
    use_teacher: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Compute strictly OOF logits, log-odds lifts, labels, docs, and folds across all 8 roles."""
    logits_all: list[float] = []
    lifts_all: list[float] = []
    y_all: list[int] = []
    docs_all: list[str] = []
    folds_all: list[int] = []

    for k in range(n_folds):
        tr_secs = [s for s in sections if s['fold'] != k]
        va_secs = [s for s in sections if s['fold'] == k]
        elig_va = [s for s in va_secs if 2 <= len(s['m_set']) <= 7]
        for r in range(SUBSTANTIVE_ROLES):
            lg, yv, base_r = _fit_and_predict_role_fold(tr_secs, elig_va, r, arm, use_teacher=use_teacher)
            if len(lg) == 0:
                continue
            base_logit = _safe_logit(base_r)
            # Align docs in exact same order as _fit_and_predict_role_fold
            idx = 0
            for sec in elig_va:
                m_set = sec['m_set']
                if r in m_set:
                    sub = [rec for rec in sec['recs'] if rec['hard_role_idx'] != r]
                    if not sub:
                        continue
                logits_all.append(float(lg[idx]))
                lifts_all.append(float(lg[idx] - base_logit))
                y_all.append(int(yv[idx]))
                docs_all.append(sec['doc'])
                folds_all.append(k)
                idx += 1

    return (
        np.asarray(logits_all, dtype=np.float64),
        np.asarray(lifts_all, dtype=np.float64),
        np.asarray(y_all, dtype=np.int8),
        docs_all,
        np.asarray(folds_all, dtype=np.int64),
    )


def evaluate_part_b_missing_move(
    sections_mv84: list[dict],
    sections_teacher: list[dict],
    *,
    all_docs: list[str],
    fold_of_doc: dict[str, int],
    n_folds: int = N_FOLDS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_B_SEED,
) -> dict:
    """Evaluate Part B operational missing-move flagging across 5 MV-84 arms + teacher reference."""
    base_arms = ('length_base_rate', 'mv84_move_cooc', 'mv84_move_plus_marks', 'bge_topic')
    logits_by_arm: dict[str, np.ndarray] = {}
    lifts_by_arm: dict[str, np.ndarray] = {}
    y_ref: np.ndarray | None = None
    docs_ref: list[str] | None = None
    folds_ref: np.ndarray | None = None

    for arm in base_arms:
        lg, lf, yv, dv, fv = _collect_part_b_oof_logits(sections_mv84, arm, n_folds=n_folds, use_teacher=False)
        logits_by_arm[arm] = lg
        lifts_by_arm[arm] = lf
        if y_ref is None:
            y_ref, docs_ref, folds_ref = yv, dv, fv
        else:
            if not np.array_equal(y_ref, yv) or docs_ref != dv or not np.array_equal(folds_ref, fv):
                raise SystemExit(f'refused: Part B instance alignment mismatch for arm {arm}')

    assert y_ref is not None and docs_ref is not None and folds_ref is not None

    # Nested-OOF hybrid_oof blending mv84_move_cooc + bge_topic logits (strictly inner-LOFO per outer fold)
    hyb_logits = np.zeros(len(y_ref), dtype=np.float64)
    hyb_lifts = np.zeros(len(y_ref), dtype=np.float64)
    hyb_folds: dict[str, dict] = {}
    for k in range(n_folds):
        tr_secs = [s for s in sections_mv84 if s['fold'] != k]
        tr_folds_list = [f for f in range(n_folds) if f != k]
        # Inner 4-fold LOFO inside outer training folds != k
        in_move_l: list[float] = []
        in_bge_l: list[float] = []
        in_lift_m_l: list[float] = []
        in_lift_b_l: list[float] = []
        in_y_l: list[int] = []
        for f_in in tr_folds_list:
            in_tr = [s for s in tr_secs if s['fold'] != f_in]
            in_va = [s for s in tr_secs if s['fold'] == f_in and 2 <= len(s['m_set']) <= 7]
            for r in range(SUBSTANTIVE_ROLES):
                lm, ym, base_m = _fit_and_predict_role_fold(in_tr, in_va, r, 'mv84_move_cooc', use_teacher=False)
                lb, yb, base_b = _fit_and_predict_role_fold(in_tr, in_va, r, 'bge_topic', use_teacher=False)
                if len(lm) == 0:
                    continue
                if not np.array_equal(ym, yb):
                    raise SystemExit('refused: Part B inner-LOFO alignment mismatch')
                in_move_l.extend(lm.tolist())
                in_bge_l.extend(lb.tolist())
                in_lift_m_l.extend((lm - _safe_logit(base_m)).tolist())
                in_lift_b_l.extend((lb - _safe_logit(base_b)).tolist())
                in_y_l.extend(ym.tolist())

        in_move = np.asarray(in_move_l, dtype=np.float64)
        in_bge = np.asarray(in_bge_l, dtype=np.float64)
        in_lift_m = np.asarray(in_lift_m_l, dtype=np.float64)
        in_lift_b = np.asarray(in_lift_b_l, dtype=np.float64)
        in_y = np.asarray(in_y_l, dtype=np.int8)

        mu_m = float(np.mean(in_move)) if len(in_move) else 0.0
        sd_m = float(np.std(in_move, ddof=0)) if len(in_move) else 1.0
        sd_m = sd_m if (math.isfinite(sd_m) and sd_m > STD_ATOL) else 1.0
        mu_b = float(np.mean(in_bge)) if len(in_bge) else 0.0
        sd_b = float(np.std(in_bge, ddof=0)) if len(in_bge) else 1.0
        sd_b = sd_b if (math.isfinite(sd_b) and sd_b > STD_ATOL) else 1.0

        zm = (in_move - mu_m) / sd_m
        zb = (in_bge - mu_b) / sd_b
        best_w = float(HYBRID_W_GRID[0])
        best_pr = -1.0
        for w in HYBRID_W_GRID:
            wf = float(w)
            comb = wf * zm + (1.0 - wf) * zb
            pv = compute_pr_auc(comb, in_y)
            pnum = -1.0 if pv is None else float(pv)
            if pnum > best_pr + TIE_ATOL:
                best_pr = pnum
                best_w = wf

        mu_lm = float(np.mean(in_lift_m)) if len(in_lift_m) else 0.0
        sd_lm = float(np.std(in_lift_m, ddof=0)) if len(in_lift_m) else 1.0
        sd_lm = sd_lm if (math.isfinite(sd_lm) and sd_lm > STD_ATOL) else 1.0
        mu_lb = float(np.mean(in_lift_b)) if len(in_lift_b) else 0.0
        sd_lb = float(np.std(in_lift_b, ddof=0)) if len(in_lift_b) else 1.0
        sd_lb = sd_lb if (math.isfinite(sd_lb) and sd_lb > STD_ATOL) else 1.0

        zlm = (in_lift_m - mu_lm) / sd_lm
        zlb = (in_lift_b - mu_lb) / sd_lb
        best_w_lift = float(HYBRID_W_GRID[0])
        best_pr_lift = -1.0
        for w in HYBRID_W_GRID:
            wf = float(w)
            comb_lift = wf * zlm + (1.0 - wf) * zlb
            pv_lift = compute_pr_auc(comb_lift, in_y)
            pnum_lift = -1.0 if pv_lift is None else float(pv_lift)
            if pnum_lift > best_pr_lift + TIE_ATOL:
                best_pr_lift = pnum_lift
                best_w_lift = wf

        va_mask = folds_ref == k
        if np.any(va_mask):
            zm_va = (logits_by_arm['mv84_move_cooc'][va_mask] - mu_m) / sd_m
            zb_va = (logits_by_arm['bge_topic'][va_mask] - mu_b) / sd_b
            hyb_logits[va_mask] = best_w * zm_va + (1.0 - best_w) * zb_va
            # For log-odds lift view, standardize and blend strictly with lift-specific inner-LOFO stats and w_star_lift
            lm_va = (lifts_by_arm['mv84_move_cooc'][va_mask] - mu_lm) / sd_lm
            lb_va = (lifts_by_arm['bge_topic'][va_mask] - mu_lb) / sd_lb
            hyb_lifts[va_mask] = best_w_lift * lm_va + (1.0 - best_w_lift) * lb_va

        hyb_folds[str(k)] = {
            'w_star': best_w,
            'inner_oof_pr_auc': None if best_pr < 0.0 else best_pr,
            'mu_move': mu_m,
            'sigma_move': sd_m,
            'mu_bge': mu_b,
            'sigma_bge': sd_b,
            'w_star_lift': best_w_lift,
            'inner_oof_lift_pr_auc': None if best_pr_lift < 0.0 else best_pr_lift,
            'mu_lift_move': mu_lm,
            'sigma_lift_move': sd_lm,
            'mu_lift_bge': mu_lb,
            'sigma_lift_bge': sd_lb,
        }

    logits_by_arm['hybrid_oof'] = hyb_logits
    lifts_by_arm['hybrid_oof'] = hyb_lifts

    def _eval_view(score_map: dict[str, np.ndarray]) -> dict:
        arms_out: dict[str, dict] = {}
        for arm in PART_B_ARMS:
            arms_out[arm] = evaluate_oof_operational_metrics(
                score_map[arm], y_ref, docs_ref, folds_ref,
                all_docs=all_docs, fold_of_doc=fold_of_doc,
                n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            )
        diffs_vs_base: dict[str, dict] = {}
        for arm in ('mv84_move_cooc', 'mv84_move_plus_marks', 'bge_topic', 'hybrid_oof'):
            diffs_vs_base[f'{arm}_minus_base'] = paired_pr_auc_diff_bootstrap(
                score_map[arm], score_map['length_base_rate'], y_ref, docs_ref,
                all_docs=all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            )
        return {'arms': arms_out, 'paired_diffs_vs_base': diffs_vs_base}

    raw_prob_map = {arm: _sigmoid(logits_by_arm[arm]) for arm in PART_B_ARMS}
    raw_view = _eval_view(raw_prob_map)
    lift_view = _eval_view(lifts_by_arm)

    # Secondary teacher reference arm
    t_lg, t_lf, t_y, t_docs, t_folds = _collect_part_b_oof_logits(
        sections_teacher, 'teacher_move_cooc', n_folds=n_folds, use_teacher=True,
    )
    teacher_ref = {
        'eligible_sections': sum(1 for s in sections_teacher if 2 <= len(s['m_set']) <= 7),
        'raw_prob': evaluate_oof_operational_metrics(
            _sigmoid(t_lg), t_y, t_docs, t_folds,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        ),
        'log_odds_lift': evaluate_oof_operational_metrics(
            t_lf, t_y, t_docs, t_folds,
            all_docs=all_docs, fold_of_doc=fold_of_doc,
            n_folds=n_folds, bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
        ),
    }

    return {
        'eligible_sections_mv84': sum(1 for s in sections_mv84 if 2 <= len(s['m_set']) <= 7),
        'hybrid_oof_folds': hyb_folds,
        'raw_prob': raw_view,
        'log_odds_lift': lift_view,
        'teacher_reference': teacher_ref,
    }


# --- Part C: D-091 Derived Writer-Signal Operational Base Rates (unsupported & overreach) ------------------------

def _fire_derived_rules(
    records: list[dict],
    *,
    role_getter,
    mark_getter,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact binary firing vectors (unsupported, overreach) for a list of sentence records."""
    n = len(records)
    unsupported = np.zeros(n, dtype=np.int8)
    overreach = np.zeros(n, dtype=np.int8)

    # Group indices by paragraph (doc, section, para_idx) and by section (doc, section)
    by_para: dict[tuple[str, str, int], list[int]] = {}
    by_sec: dict[tuple[str, str], list[int]] = {}
    for idx, rec in enumerate(records):
        by_para.setdefault((rec['doc'], rec['section'], int(rec['para_idx'])), []).append(idx)
        by_sec.setdefault((rec['doc'], rec['section']), []).append(idx)

    # Sort each paragraph by in_para_idx and check true paragraph-index distance <= 2
    for p_key, idxs in by_para.items():
        idxs.sort(key=lambda i: int(records[i]['in_para_idx']))
        in_para_indices = [int(records[i]['in_para_idx']) for i in idxs]
        support_in_para = [
            in_para_indices[pos]
            for pos, i in enumerate(idxs)
            if (mark_getter(records[i], 'cites_source') == 1) or (mark_getter(records[i], 'quantified') == 1)
        ]
        for pos, idx in enumerate(idxs):
            rec = records[idx]
            role = role_getter(rec)
            if role not in UNSUPPORTED_ROLES:
                continue
            if mark_getter(rec, 'cites_source') != 0 or mark_getter(rec, 'hedged') != 0:
                continue
            cur_in_para_idx = in_para_indices[pos]
            if any(abs(sup_idx - cur_in_para_idx) <= 2 for sup_idx in support_in_para):
                continue
            unsupported[idx] = 1

    # Overreach: role in OVERREACH_ROLES AND boosted == 1 AND section has >= 1 hedged finding
    for _s_key, idxs in by_sec.items():
        has_hedged_finding = any(
            (role_getter(records[i]) == FINDING_ROLE) and (mark_getter(records[i], 'hedged') == 1)
            for i in idxs
        )
        if not has_hedged_finding:
            continue
        for idx in idxs:
            rec = records[idx]
            if role_getter(rec) in OVERREACH_ROLES and mark_getter(rec, 'boosted') == 1:
                overreach[idx] = 1

    return unsupported, overreach


def _summarize_signal_rates(flags: np.ndarray, docs: list[str], all_docs: list[str]) -> dict:
    n = len(flags)
    total = int(np.sum(flags))
    per_doc_counts = {d: 0 for d in all_docs}
    for f, d in zip(flags, docs):
        if f:
            per_doc_counts[d] += 1
    vals = np.asarray([per_doc_counts[d] for d in sorted(all_docs)], dtype=np.float64)
    return {
        'total_flags': total,
        'n_sentences': n,
        'per_sentence_rate': float(total / n) if n > 0 else 0.0,
        'flags_per_doc': {
            'mean': float(np.mean(vals)) if len(vals) else 0.0,
            'median': float(np.median(vals)) if len(vals) else 0.0,
            'max': float(np.max(vals)) if len(vals) else 0.0,
            'n_docs': len(vals),
        },
    }


def _evaluate_binary_agreement(
    pred: np.ndarray,
    truth: np.ndarray,
    docs: list[str],
    *,
    all_docs: list[str],
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    """Compute Cohen's kappa, precision, and recall with whole-document cluster bootstrap CIs."""
    p = np.asarray(pred, dtype=np.int8)
    t = np.asarray(truth, dtype=np.int8)
    sorted_docs = sorted(all_docs)
    n_docs = len(sorted_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}
    row_doc_idx = np.asarray([doc_to_idx[d] for d in docs], dtype=np.int64)

    tp_d = np.bincount(row_doc_idx, weights=((p == 1) & (t == 1)).astype(np.float64), minlength=n_docs)
    fp_d = np.bincount(row_doc_idx, weights=((p == 1) & (t == 0)).astype(np.float64), minlength=n_docs)
    fn_d = np.bincount(row_doc_idx, weights=((p == 0) & (t == 1)).astype(np.float64), minlength=n_docs)
    tn_d = np.bincount(row_doc_idx, weights=((p == 0) & (t == 0)).astype(np.float64), minlength=n_docs)

    def _metrics_from_counts(tp: float, fp: float, fn: float, tn: float) -> tuple[float | None, float | None, float | None]:
        tot = tp + fp + fn + tn
        if tot <= 0.0:
            return None, None, None
        prec = (tp / (tp + fp)) if (tp + fp) > 0.0 else None
        rec = (tp / (tp + fn)) if (tp + fn) > 0.0 else None
        po = (tp + tn) / tot
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (tot * tot)
        if abs(1.0 - pe) <= 1e-12:
            kap = 1.0 if abs(1.0 - po) <= 1e-12 else 0.0
        else:
            kap = (po - pe) / (1.0 - pe)
        return float(kap), (None if prec is None else float(prec)), (None if rec is None else float(rec))

    k_fig, p_fig, r_fig = _metrics_from_counts(float(tp_d.sum()), float(fp_d.sum()), float(fn_d.sum()), float(tn_d.sum()))
    rng = np.random.default_rng(bootstrap_seed)
    k_vals: list[float] = []
    p_vals: list[float] = []
    r_vals: list[float] = []
    if n_docs > 0 and bootstrap_draws > 0:
        idx_mat = rng.integers(0, n_docs, size=(bootstrap_draws, n_docs))
        for draw_idx in idx_mat:
            w = np.bincount(draw_idx, minlength=n_docs).astype(np.float64)
            kb, pb, rb = _metrics_from_counts(float(w @ tp_d), float(w @ fp_d), float(w @ fn_d), float(w @ tn_d))
            if kb is not None:
                k_vals.append(kb)
            if pb is not None:
                p_vals.append(pb)
            if rb is not None:
                r_vals.append(rb)

    return {
        'n_sentences': int(len(p)),
        'kappa': _summarize_boot_vals(k_fig, k_vals, n_docs),
        'precision': _summarize_boot_vals(p_fig, p_vals, n_docs),
        'recall': _summarize_boot_vals(r_fig, r_vals, n_docs),
        'confusion': {
            'tp': int(tp_d.sum()),
            'fp': int(fp_d.sum()),
            'fn': int(fn_d.sum()),
            'tn': int(tn_d.sum()),
        },
    }


def evaluate_part_c_derived_signals(
    records: list[dict],
    *,
    all_docs: list[str],
    n_folds: int = N_FOLDS,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = PART_C_SEED,
) -> dict:
    """Evaluate Part C D-091 derived writer-signal base rates and MV-84 vs teacher agreement."""
    docs = [r['doc'] for r in records]

    # Calibrate nested-CV OOF thresholds for boosted strictly on agreed teacher boosted labels
    b_idx = [i for i, r in enumerate(records) if r['teacher_marks'].get('boosted') is not None]
    boosted_oof_pred = np.zeros(len(records), dtype=np.int8)
    boosted_fold_thresholds: dict[str, float] = {}
    if b_idx:
        p_b = np.asarray([records[i]['mv84_mark_probs']['boosted'] for i in b_idx], dtype=np.float64)
        y_b = np.asarray([int(records[i]['teacher_marks']['boosted']) for i in b_idx], dtype=np.int8)
        f_b = np.asarray([int(records[i]['fold']) for i in b_idx], dtype=np.int64)
        fold_t, _ = d112cal.nested_cv_calibrate(p_b, y_b, f_b, n_folds=n_folds, grid=THRESHOLD_GRID)
        if isinstance(fold_t, dict):
            boosted_fold_thresholds = {str(k): float(v) for k, v in fold_t.items()}
        else:
            boosted_fold_thresholds = {str(k): float(v) for k, v in enumerate(fold_t)}
        for i, rec in enumerate(records):
            t_k = float(boosted_fold_thresholds.get(str(int(rec['fold'])), 0.50))
            boosted_oof_pred[i] = 1 if float(rec['mv84_mark_probs']['boosted']) >= t_k else 0
    else:
        for i, rec in enumerate(records):
            boosted_oof_pred[i] = 1 if float(rec['mv84_mark_probs']['boosted']) >= 0.50 else 0

    for i, rec in enumerate(records):
        rec['_boosted_oof_bin'] = int(boosted_oof_pred[i])

    t_unsup, t_over = _fire_derived_rules(
        records,
        role_getter=lambda r: r['teacher_role'],
        mark_getter=lambda r, m: r['teacher_marks'].get(m),
    )
    m050_unsup, m050_over = _fire_derived_rules(
        records,
        role_getter=lambda r: r['mv84_role'],
        mark_getter=lambda r, m: 1 if float(r['mv84_mark_probs'][m]) >= 0.50 else 0,
    )
    moof_unsup, moof_over = _fire_derived_rules(
        records,
        role_getter=lambda r: r['mv84_role'],
        mark_getter=lambda r, m: r['_boosted_oof_bin'] if m == 'boosted' else (1 if float(r['mv84_mark_probs'][m]) >= 0.50 else 0),
    )

    for rec in records:
        rec.pop('_boosted_oof_bin', None)

    # Primary agreement masks: strictly sentences where required teacher labels are agreed
    unsup_agreed_mask = np.asarray(
        [
            (r['teacher_role'] is not None)
            and (r['teacher_marks'].get('cites_source') is not None)
            and (r['teacher_marks'].get('hedged') is not None)
            for r in records
        ],
        dtype=bool,
    )
    over_agreed_mask = np.asarray(
        [
            (r['teacher_role'] is not None)
            and (r['teacher_marks'].get('boosted') is not None)
            for r in records
        ],
        dtype=bool,
    )
    unsup_docs_agreed = [d for d, keep in zip(docs, unsup_agreed_mask) if keep]
    over_docs_agreed = [d for d, keep in zip(docs, over_agreed_mask) if keep]

    return {
        'boosted_oof_thresholds': boosted_fold_thresholds,
        'unsupported': {
            'n_total_eval': len(records),
            'n_agreed_eval': int(np.sum(unsup_agreed_mask)),
            'teacher': _summarize_signal_rates(t_unsup, docs, all_docs),
            'mv84_050': _summarize_signal_rates(m050_unsup, docs, all_docs),
            'mv84_050_vs_teacher': _evaluate_binary_agreement(
                m050_unsup[unsup_agreed_mask], t_unsup[unsup_agreed_mask], unsup_docs_agreed, all_docs=all_docs,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
            'all_eval_vs_teacher': _evaluate_binary_agreement(
                m050_unsup, t_unsup, docs, all_docs=all_docs,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
            ),
        },
        'overreach': {
            'n_total_eval': len(records),
            'n_agreed_eval': int(np.sum(over_agreed_mask)),
            'teacher': _summarize_signal_rates(t_over, docs, all_docs),
            'mv84_050': _summarize_signal_rates(m050_over, docs, all_docs),
            'mv84_oof': _summarize_signal_rates(moof_over, docs, all_docs),
            'mv84_050_vs_teacher': _evaluate_binary_agreement(
                m050_over[over_agreed_mask], t_over[over_agreed_mask], over_docs_agreed, all_docs=all_docs,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed + 1,
            ),
            'mv84_oof_vs_teacher': _evaluate_binary_agreement(
                moof_over[over_agreed_mask], t_over[over_agreed_mask], over_docs_agreed, all_docs=all_docs,
                bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed + 2,
            ),
            'all_eval_vs_teacher': {
                'mv84_050': _evaluate_binary_agreement(
                    m050_over, t_over, docs, all_docs=all_docs,
                    bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed + 1,
                ),
                'mv84_oof': _evaluate_binary_agreement(
                    moof_over, t_over, docs, all_docs=all_docs,
                    bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed + 2,
                ),
            },
        },
    }


# --- Exhaustive Pre-Registered Verdicts ---------------------------------------------------------------------------

def evaluate_verdicts(part_a: dict, part_b: dict, part_c: dict) -> dict:
    """Evaluate all 3 exhaustive pre-registered MV-91 operational verdicts."""
    # 1. Placement G-05 operational verdict (primary on Part A1 best arm among bge_centred_loo and hybrid_oof)
    a1_arms = part_a['task_a1_1to1']['arms']
    a_cands = ('bge_centred_loo', 'hybrid_oof')
    best_a_name = None
    best_a_key = (-1, -1.0, -1e9, -1.0)
    for name in a_cands:
        m = a1_arms[name]
        p50 = m['precision_at_r50']['figure']
        r50 = m['recall_at_r50']['figure']
        ff50 = m['unperturbed_ff_per_doc_at_r50']['figure']
        pr_v = m['pr_auc']['figure']
        meets_pr = int(
            _is_finite_num(p50) and _is_finite_num(r50)
            and float(p50) >= G05_MIN_PRECISION and float(r50) >= G05_MIN_RECALL
        )
        meets_all = int(meets_pr and _is_finite_num(ff50) and float(ff50) <= G05_MAX_FF_PER_DOC)
        key = (
            meets_all * 2 + meets_pr,
            float(p50) if _is_finite_num(p50) else -1.0,
            -(float(ff50) if _is_finite_num(ff50) else 1e9),
            float(pr_v) if _is_finite_num(pr_v) else -1.0,
        )
        if key > best_a_key:
            best_a_key = key
            best_a_name = name

    best_a = a1_arms[best_a_name]
    ap50 = best_a['precision_at_r50']['figure']
    ar50 = best_a['recall_at_r50']['figure']
    aff50 = best_a['unperturbed_ff_per_doc_at_r50']['figure']
    if (
        _is_finite_num(ap50) and _is_finite_num(ar50) and _is_finite_num(aff50)
        and float(ap50) >= G05_MIN_PRECISION
        and float(ar50) >= G05_MIN_RECALL
        and float(aff50) <= G05_MAX_FF_PER_DOC
    ):
        v_place = 'placement_meets_g05_operational_bar'
    elif (
        _is_finite_num(ap50) and _is_finite_num(ar50) and _is_finite_num(aff50)
        and float(ap50) >= G05_MIN_PRECISION
        and float(ar50) >= G05_MIN_RECALL
        and float(aff50) > G05_MAX_FF_PER_DOC
    ):
        v_place = 'placement_meets_precision_but_exceeds_ff_budget'
    else:
        v_place = 'placement_below_g05_operational_bar'

    # 2. Missing-move G-05 operational verdict (primary on Part B raw_prob best arm beating length_base_rate)
    b_raw = part_b['raw_prob']
    b_arms = b_raw['arms']
    b_diffs = b_raw['paired_diffs_vs_base']
    b_cands = ('mv84_move_cooc', 'mv84_move_plus_marks', 'hybrid_oof')
    beating_base: list[str] = []
    for name in b_cands:
        ci_lo = b_diffs[f'{name}_minus_base']['pr_auc']['ci_lo']
        if _is_finite_num(ci_lo) and float(ci_lo) > 0.0:
            beating_base.append(name)

    best_b_name = None
    if beating_base:
        best_b_key = (-1, -1.0, -1e9, -1.0)
        for name in beating_base:
            m = b_arms[name]
            p50 = m['precision_at_r50']['figure']
            r50 = m['recall_at_r50']['figure']
            ff50 = m['unperturbed_ff_per_doc_at_r50']['figure']
            pr_v = m['pr_auc']['figure']
            meets_all = int(
                _is_finite_num(p50) and _is_finite_num(r50) and _is_finite_num(ff50)
                and float(p50) >= G05_MIN_PRECISION
                and float(r50) >= G05_MIN_RECALL
                and float(ff50) <= G05_MAX_FF_PER_DOC
            )
            key = (
                meets_all,
                float(p50) if _is_finite_num(p50) else -1.0,
                -(float(ff50) if _is_finite_num(ff50) else 1e9),
                float(pr_v) if _is_finite_num(pr_v) else -1.0,
            )
            if key > best_b_key:
                best_b_key = key
                best_b_name = name

        best_b = b_arms[best_b_name]
        bp50 = best_b['precision_at_r50']['figure']
        br50 = best_b['recall_at_r50']['figure']
        bff50 = best_b['unperturbed_ff_per_doc_at_r50']['figure']
        if (
            _is_finite_num(bp50) and _is_finite_num(br50) and _is_finite_num(bff50)
            and float(bp50) >= G05_MIN_PRECISION
            and float(br50) >= G05_MIN_RECALL
            and float(bff50) <= G05_MAX_FF_PER_DOC
        ):
            v_miss = 'missing_move_meets_g05_operational_bar'
        else:
            v_miss = 'missing_move_signal_real_but_below_g05_bar'
    else:
        v_miss = 'missing_move_fails_g05_route_to_slow_layer'

    # 3. Derived writer-signals feasibility verdict (Part C MV-84 vs teacher unsupported)
    u_ff = part_c['unsupported']['mv84_050']['flags_per_doc']['mean']
    u_kap = part_c['unsupported']['mv84_050_vs_teacher']['kappa']['figure']
    if _is_finite_num(u_kap) and float(u_kap) >= DERIVED_MIN_KAPPA:
        if _is_finite_num(u_ff) and float(u_ff) <= DERIVED_MAX_FF_PER_DOC:
            v_deriv = 'derived_signals_actionable_and_faithful'
        else:
            v_deriv = 'derived_signals_faithful_but_high_volume'
    else:
        v_deriv = 'derived_signals_noisy_needs_refinement'

    return {
        'placement_g05_operational_verdict': v_place,
        'placement_selected_arm': best_a_name,
        'missing_move_g05_operational_verdict': v_miss,
        'missing_move_selected_arm': best_b_name,
        'derived_signals_feasibility_verdict': v_deriv,
    }


# --- Step 2: run (loads real data ONLY after fail-closed verify_freeze!) -----------------------------------------

def _load_mv84_aligned_records(
    mv84_dir: Path,
    units_path: Path,
    vectors_dir: Path,
    role_classes: list[str],
    mark_names: list[str],
) -> tuple[list[dict], list[str], dict[str, int]]:
    """Load 1-to-1 aligned MV-84 eval sentence records with OOF probs, teacher labels, and centred BGE-M3 vectors."""
    key_to_rows, doc_to_rows, n_units_rows = pr._index_v3_units(units_path)
    sent_to_unit_row, _ = pr._match_sections_to_units(
        mv84_dir / 'sections_compat.jsonl', key_to_rows, 'mv84/sections_compat.jsonl',
    )

    # Read table_compat.jsonl rows keyed by (doc, sec, sent)
    table_by_key: dict[tuple[str, str, int], dict] = {}
    fold_of_doc: dict[str, int] = {}
    used_sec_keys_set: set[tuple[str, str]] = set()
    with (mv84_dir / 'table_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc, sec, sent = row['doc'], row['section'], int(row['sentence'])
            table_by_key[(doc, sec, sent)] = row
            fold_of_doc[doc] = int(row['fold'])
            used_sec_keys_set.add((doc, sec))

    # Build global sentence index matching mtm.Plan order
    sec_sent_meta: list[dict] = []
    global_idx = 0
    with (mv84_dir / 'sections_compat.jsonl').open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc, sec = obj['doc'], obj['section']
            if (doc, sec) not in used_sec_keys_set:
                continue
            local_sent = 0
            for p_idx, para in enumerate(obj['paragraphs']):
                for in_p_idx, _text in enumerate(para['frame']):
                    row = table_by_key.get((doc, sec, local_sent))
                    if row is not None and row.get('use') == 'main' and row.get('counts') is True:
                        u_row = sent_to_unit_row[(doc, sec, local_sent)]
                        sec_sent_meta.append({
                            'global_idx': global_idx,
                            'doc': doc,
                            'section': sec,
                            'para_idx': p_idx,
                            'in_para_idx': in_p_idx,
                            'sent_idx': local_sent,
                            'fold': int(row['fold']),
                            'unit_row': u_row,
                            'row': row,
                        })
                    local_sent += 1
                    global_idx += 1

    total_sents = global_idx
    needed_rows_by_doc: dict[str, list[int]] = {}
    for m in sec_sent_meta:
        needed_rows_by_doc.setdefault(m['doc'], []).append(m['unit_row'])

    _, centred_by_row = pr.compute_doc_centred_vectors(
        vectors_dir / 'vectors-sentence.npy',
        doc_to_rows,
        needed_rows_by_doc,
        expected_rows=n_units_rows,
    )

    plan_doc = mtm._load_json(mv84_dir / 'plan.json', 'mv84/plan.json')
    mark_yes_idx: dict[str, int] = {}
    heads_marks = (plan_doc.get('heads') or {}).get('marks') or {}
    for m_name in mark_names:
        m_classes = (heads_marks.get(m_name) or {}).get('classes') or ['no', 'yes']
        mark_yes_idx[m_name] = list(m_classes).index('yes')

    with np.load(mv84_dir / 'predictions.npz') as npz:
        if 'shared__role' not in npz:
            raise SystemExit('refused: mv84/predictions.npz missing shared__role')
        p_role_all = np.asarray(npz['shared__role'], dtype=np.float64)
        if p_role_all.ndim != 3 or p_role_all.shape[1] != total_sents or p_role_all.shape[2] != NUM_ROLES:
            raise SystemExit(
                f'refused: shared__role shape {p_role_all.shape} != (K, {total_sents}, {NUM_ROLES})'
            )
        if not np.all(np.isfinite(p_role_all)):
            raise SystemExit('refused: non-finite values in shared__role')
        mean_role = p_role_all.mean(axis=0)  # (total_sents, 9)

        mean_marks: dict[str, np.ndarray] = {}
        for m_name in mark_names:
            arr_key = f'shared__{m_name}'
            if arr_key not in npz:
                raise SystemExit(f'refused: mv84/predictions.npz missing {arr_key}')
            p_m = np.asarray(npz[arr_key], dtype=np.float64)
            if (
                p_m.ndim != 3
                or p_m.shape[0] != p_role_all.shape[0]
                or p_m.shape[1] != total_sents
                or p_m.shape[2] != 2
            ):
                raise SystemExit(
                    f'refused: {arr_key} shape {p_m.shape} != ({p_role_all.shape[0]}, {total_sents}, 2)'
                )
            if not np.all(np.isfinite(p_m)):
                raise SystemExit(f'refused: non-finite values in {arr_key}')
            mean_marks[m_name] = p_m.mean(axis=0)[:, mark_yes_idx[m_name]]

    role_to_idx = {r: i for i, r in enumerate(role_classes)}
    records: list[dict] = []
    n_agreed_roles = 0
    n_agreed_marks = 0
    for meta in sec_sent_meta:
        g = meta['global_idx']
        row = meta['row']
        p_r9 = mean_role[g]
        mv84_role_idx = int(np.argmax(p_r9))
        mv84_role_name = role_classes[mv84_role_idx]

        # Extract teacher agreed role & marks from {'A', 'B', 'soft'} schema
        role_cell = row.get('role')
        t_role = (
            role_cell['A']
            if (isinstance(role_cell, dict) and role_cell.get('A') is not None and role_cell.get('A') == role_cell.get('B'))
            else None
        )
        if t_role not in role_to_idx:
            t_role = None
        t_role_idx = role_to_idx[t_role] if t_role is not None else None
        if t_role is not None:
            n_agreed_roles += 1

        marks_cell = row.get('marks') or {}
        t_marks: dict[str, int | None] = {}
        for m_name in mark_names:
            mc = marks_cell.get(m_name)
            if isinstance(mc, dict):
                a_val = mc.get('A')
                b_val = mc.get('B')
                if a_val == 'yes' and b_val == 'yes':
                    t_marks[m_name] = 1
                    n_agreed_marks += 1
                elif a_val == 'no' and b_val == 'no':
                    t_marks[m_name] = 0
                    n_agreed_marks += 1
                else:
                    t_marks[m_name] = None
            else:
                t_marks[m_name] = None

        mv84_m_probs = {m_name: float(mean_marks[m_name][g]) for m_name in mark_names}
        passing_probs = np.asarray([mv84_m_probs[pm] for pm in PASSING_MARKS], dtype=np.float64)

        records.append({
            'doc': meta['doc'],
            'section': meta['section'],
            'para_idx': meta['para_idx'],
            'in_para_idx': meta['in_para_idx'],
            'sent_idx': meta['sent_idx'],
            'fold': meta['fold'],
            'bge_vec': centred_by_row[meta['unit_row']],
            'role_p8': p_r9[:SUBSTANTIVE_ROLES].copy(),
            'mv84_role_idx': mv84_role_idx,
            'mv84_role': mv84_role_name,
            'teacher_role_idx': t_role_idx,
            'teacher_role': t_role,
            'teacher_marks': t_marks,
            'mv84_mark_probs': mv84_m_probs,
            'passing_marks_probs': passing_probs,
        })

    if n_agreed_roles <= 0:
        raise SystemExit('refused: zero agreed teacher roles found in mv84/table_compat.jsonl')
    if n_agreed_marks <= 0:
        raise SystemExit('refused: zero agreed teacher marks found in mv84/table_compat.jsonl')

    all_docs = sorted(fold_of_doc)
    return records, all_docs, fold_of_doc


def run(
    out: Path = OUT,
    mv84_dir: Path = MV84_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2 execution: verify freeze fail-closed, run Parts A/B/C, evaluate verdicts, write results.json."""
    out = Path(out)
    ver = verify_freeze(
        out=out,
        mv84_dir=mv84_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    role_classes = ver['role_classes']
    mark_names = ver['mark_names']

    records, all_docs, fold_of_doc = _load_mv84_aligned_records(
        Path(mv84_dir), Path(units_path), Path(vectors_dir), role_classes, mark_names,
    )

    # Build Part A eligible multi-paragraph sections (>= 2 paras with >= 2 eval sents)
    by_sec_para: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for rec in records:
        by_sec_para.setdefault((rec['doc'], rec['section']), {}).setdefault(rec['para_idx'], []).append(rec)

    eligible_part_a: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    for sec_key in sorted(by_sec_para):
        elig_paras = {p_id: recs for p_id, recs in by_sec_para[sec_key].items() if len(recs) >= MIN_PARA_SENTS}
        if len(elig_paras) >= MIN_ELIGIBLE_PARAS:
            eligible_part_a.append((sec_key, elig_paras))

    part_a = evaluate_part_a_placement(
        eligible_part_a,
        all_docs=all_docs,
        fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS,
        perturb_seed=PART_A_PERTURB_SEED,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=PART_A_SEED,
    )

    # Build Part B sections (MV-84 substantive roles & teacher substantive roles)
    by_sec: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        by_sec.setdefault((rec['doc'], rec['section']), []).append(rec)

    sections_mv84: list[dict] = []
    sections_teacher: list[dict] = []
    for sec_key in sorted(by_sec):
        doc, sec = sec_key
        s_recs = by_sec[sec_key]
        fold = fold_of_doc[doc]
        m_recs = [
            {**r, 'hard_role_idx': r['mv84_role_idx']}
            for r in s_recs
            if r['mv84_role_idx'] < SUBSTANTIVE_ROLES
        ]
        m_set = {r['hard_role_idx'] for r in m_recs}
        if m_set:
            sections_mv84.append({'doc': doc, 'section': sec, 'fold': fold, 'recs': m_recs, 'm_set': m_set})

        t_recs = [
            {**r, 'hard_role_idx': r['teacher_role_idx']}
            for r in s_recs
            if r['teacher_role_idx'] is not None and r['teacher_role_idx'] < SUBSTANTIVE_ROLES
        ]
        t_set = {r['hard_role_idx'] for r in t_recs}
        if t_set:
            sections_teacher.append({'doc': doc, 'section': sec, 'fold': fold, 'recs': t_recs, 'm_set': t_set})

    part_b = evaluate_part_b_missing_move(
        sections_mv84,
        sections_teacher,
        all_docs=all_docs,
        fold_of_doc=fold_of_doc,
        n_folds=N_FOLDS,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=PART_B_SEED,
    )

    part_c = evaluate_part_c_derived_signals(
        records,
        all_docs=all_docs,
        n_folds=N_FOLDS,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=PART_C_SEED,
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
        'n_eval_sentences': len(records),
        'n_docs': len(all_docs),
        'bootstrap_draws': bootstrap_draws,
        'part_a_placement': part_a,
        'part_b_missing_move': part_b,
        'part_c_derived_signals': part_c,
        'verdicts': verdicts,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results)
    results['results_sha256'] = mtm._sha256_file(res_path)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='MV-91: D-112 5x MV-84 & BGE-M3 G-05 Operational Discovery')
    sub = parser.add_subparsers(dest='cmd', required=True)

    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--mv84-dir', type=Path, default=MV84_DIR)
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
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            out=args.out,
            record_path=args.record,
        )
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv84_dir=args.mv84_dir,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            record_path=args.record,
        )
        res = {k: v for k, v in res.items() if k != 'freeze'}
    else:
        res = run(
            out=args.out,
            mv84_dir=args.mv84_dir,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
        res = {
            'row': res['row'],
            'gate': res['gate'],
            'step2_run': res['step2_run'],
            'n_eval_sentences': res['n_eval_sentences'],
            'n_docs': res['n_docs'],
            'verdicts': res['verdicts'],
            'results_sha256': res['results_sha256'],
        }

    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
