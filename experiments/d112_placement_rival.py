"""MV-86: D-112 v3 Stage-1 Topical-Rival & Hybrid Placement Discovery (G-05 placement rival test per D-040 item 4).

Compares ``MV-85``'s move-role cohesion (``role_loo``, marks dropped per ``MV-85``'s
``marks_hurt_placement``) against topical similarity alone (``bge_centred_loo``, PL-01's winning
document-mean-centred BGE-M3 LOO paragraph centroid cosine; plus ``bge_raw_loo`` diagnostic) and a
strictly out-of-fold 1-parameter standardized hybrid (``hybrid_oof``; plus fixed ``w = 0.20``
diagnostic ``hybrid_fixed_020``) across the exact ``MV-85`` eligible multi-paragraph sections,
Task A home-paragraph ranking pairs, and size-matched Task B planted cross-paragraph intruders on
6,037 zero-overlap sentences (``MV-75`` 24 docs + unseen ``MV-78``/``MV-82`` 9 docs) for both
teacher roles and zero-shot ``MV-76`` (``ModernBERT-large``) soft/hard student roles.

Strictly LLM-built/provisional (D-110, D-112, D-034, D-039, D-040) — NOT a ``G-05`` pass, NOT
MV-46's final operator-edited scheme, carries zero expert/operator judgment, and decides nothing
for MV-33, MV-43, MV-44, or MV-46. Pure CPU, $0.00 USD cloud spend, 0 GPU fits, 0 LLM requests.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash all 22 pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/overlap/bijection
integrity. They NEVER inspect or summarize any real-data role labels, mark labels, prediction
probabilities, or vector values, and NEVER call ``numpy.load``. Step 1 writes strictly 1 private
file: ``/work/embed-write/output/moves/mv86-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_placement_rival freeze --out /work/embed-write/output/moves/mv86-r313
    python -m experiments.d112_placement_rival verify-freeze --out /work/embed-write/output/moves/mv86-r313
    python -m experiments.d112_placement_rival run --out /work/embed-write/output/moves/mv86-r313

Memory: memory-maps ``vectors-sentence.npy`` one document at a time (O(doc_sents * 1024) RAM) and
streams 6,037 sentences across 340 sections.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import membership
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-86'
GATE = 'd112_placement_rival'
DECISION = 'D-112'
VERSION = 'd112-placement-rival-v1'

MV75_DIR = pd.MV75_DIR
MV76_DIR = pd.MV76_DIR
MV78_DIR = pd.MV78_DIR
MV82_DIR = pd.MV82_DIR
MV85_DIR = Path('/work/embed-write/output/moves/mv85-r313')
MV33_DIR = pd.MV33_DIR
UNITS_PATH = Path('/work/embed-write/output/epistemic-corpus-v3/units/units-sentence.jsonl')
VECTORS_DIR = Path('/work/embed-write/output/epistemic-dims/v3-vectors')
OUT = Path('/work/embed-write/output/moves/mv86-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = pd.NUM_ROLES
NUM_MARKS = pd.NUM_MARKS
N_FOLDS = pd.N_FOLDS
LAPLACE_ALPHA = pd.LAPLACE_ALPHA
BOOTSTRAP_DRAWS = pd.BOOTSTRAP_DRAWS
TIE_ATOL = pd.TIE_ATOL
NORM_ATOL = 1e-12
STD_ATOL = 1e-12
ROLE_PARITY_ATOL = 1e-12
MIN_PARA_SENTS = pd.MIN_PARA_SENTS
MIN_ELIGIBLE_PARAS = pd.MIN_ELIGIBLE_PARAS
EXPECTED_V3_UNITS_ROWS = 40791

HYBRID_W_GRID = tuple(round(0.05 * i, 2) for i in range(21))
HYBRID_FIXED_W = 0.20

MV75_BOOT_SEED = 86100
MV78_BOOT_SEED = 86200
INTRUDER_TEACHER_SEED = pd.INTRUDER_TEACHER_SEED  # 85300 verbatim MV-85 draws
TASKB_TEACHER_BOOT_SEED = 86301
INTRUDER_STUDENT_SEED = pd.INTRUDER_STUDENT_SEED  # 85302 verbatim MV-85 draws
TASKB_STUDENT_BOOT_SEED = 86303

SCORERS = (
    'role_loo',
    'bge_centred_loo',
    'bge_raw_loo',
    'hybrid_oof',
    'hybrid_fixed_020',
)
PAIRED_DIFF_SPECS = (
    ('topic_minus_role', 'bge_centred_loo', 'role_loo'),
    ('hybrid_minus_topic', 'hybrid_oof', 'bge_centred_loo'),
    ('hybrid_fixed_minus_topic', 'hybrid_fixed_020', 'bge_centred_loo'),
    ('hybrid_minus_role', 'hybrid_oof', 'role_loo'),
    ('centred_minus_raw', 'bge_centred_loo', 'bge_raw_loo'),
)

MV85_SHA256 = {
    'freeze.json': 'd0bd3e5ab8c4f0e18b6432b008fc947e039e9575698d1d304bde9d5cfb945ef3',
    'results.json': 'ac78a7b66ea190b879c8555a1cb85bb288cfbdd1cae586d63835c3d2ce29726e',
}
V3_UNITS_SHA256 = {
    'units-sentence.jsonl': '67bd4ab68d2532bbf0ba43cee13457fc74c76cb06b9cd1a15234d91c7737cdef',
}
V3_VECTORS_SHA256 = {
    'vectors-sentence.npy': '5e94f8d64bc3fb467b8b12b57a4bb7155a084742fa8bc039b6d331ea6226794d',
    'vectors-sentence.json': '40ab7e3f577043a7b23ceff0f5717d9f399d8a0b796cda9a92caae4fb3695d14',
}
DEFAULT_EXPECTED_SHA256 = {
    'mv75': pd.MV75_SHA256,
    'mv76': pd.MV76_SHA256,
    'mv78': pd.MV78_SHA256,
    'mv82': pd.MV82_SHA256,
    'mv85': MV85_SHA256,
    'v3_units': V3_UNITS_SHA256,
    'v3_vectors': V3_VECTORS_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional Stage-1 D-112 v3 topical-rival & hybrid placement discovery '
    '(G-05 placement rival test per D-040 item 4) on D-023-audited MV-75 (3,633 sents, PR #1514), '
    'MV-76 (ModernBERT-large, PR #1517), MV-78 (2,404 unseen sents, PR #1527), MV-82 (zero-shot '
    'external validation, PR #1529), and MV-85 (paragraph move cohesion discovery, PR #1538) vs. '
    'PL-01 document-mean-centred BGE-M3 vectors (D-110, D-112, D-034, D-039, D-040). '
    'NOT a G-05 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-86 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'topic_vs_role_verdict': {
        'target': 'Teacher bge_centred_loo minus role_loo Task A home_pair_acc (paired doc-cluster bootstrap)',
        'topic_beats_role': 'mv75_topic_minus_role_ci_lo > 0.0 AND mv78_topic_minus_role_delta > 0.0',
        'role_beats_topic': 'mv75_topic_minus_role_ci_hi < 0.0 AND mv78_topic_minus_role_delta < 0.0',
        'comparable_or_mixed': 'otherwise',
    },
    'hybrid_vs_topic_verdict': {
        'target': 'Teacher OOF hybrid_oof minus bge_centred_loo Task A home_pair_acc (paired doc-cluster bootstrap)',
        'roles_add_beyond_topic': 'mv75_hybrid_minus_topic_ci_lo > 0.0 AND mv78_hybrid_minus_topic_delta > 0.0',
        'roles_hurt_topic': 'mv75_hybrid_minus_topic_ci_hi < 0.0 AND mv78_hybrid_minus_topic_delta < 0.0',
        'roles_redundant_or_marginal_vs_topic': 'otherwise',
    },
    'student_hybrid_transfer_verdict': {
        'target': (
            'MV-76 zero-shot on unseen MV-78 (all_student_eligible primary, mv76_soft; '
            'hybrid_oof minus bge_centred_loo Task A home_pair_acc; diagnostics also recorded for '
            'mv76_hard and teacher_eligible)'
        ),
        'student_hybrid_beats_topic_externally': 'mv78_student_hybrid_minus_topic_ci_lo > 0.0',
        'student_hybrid_hurts_topic_externally': 'mv78_student_hybrid_minus_topic_ci_hi < 0.0',
        'student_hybrid_neutral_or_mixed_externally': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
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
        'intruder_teacher': INTRUDER_TEACHER_SEED,
        'taskb_teacher_boot': TASKB_TEACHER_BOOT_SEED,
        'intruder_student': INTRUDER_STUDENT_SEED,
        'taskb_student_boot': TASKB_STUDENT_BOOT_SEED,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-86 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_placement_rival verify-freeze --out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-86 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_placement_rival run --out {out}{rec_flag}'
        ),
    }


def _index_v3_units(units_path: Path) -> tuple[dict[tuple[str, str], list[int]], dict[str, list[int]], int]:
    """Stream units-sentence.jsonl and index (doc_id, norm(text)) -> [row_idx] and doc_id -> [row_idx]."""
    p = Path(units_path)
    if not p.is_file():
        raise SystemExit(f'refused: units-sentence.jsonl is missing at {p}')
    key_to_rows: dict[tuple[str, str], list[int]] = {}
    doc_to_rows: dict[str, list[int]] = {}
    n_rows = 0
    with p.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc_id = obj.get('doc_id')
            text = obj.get('text')
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise SystemExit(f'refused: units-sentence.jsonl line {line_no} missing valid doc_id')
            if not isinstance(text, str):
                raise SystemExit(f'refused: units-sentence.jsonl line {line_no} missing text')
            key_to_rows.setdefault((doc_id, membership.norm(text)), []).append(n_rows)
            doc_to_rows.setdefault(doc_id, []).append(n_rows)
            n_rows += 1
    if n_rows == 0:
        raise SystemExit('refused: units-sentence.jsonl is empty')
    return key_to_rows, doc_to_rows, n_rows


def _match_sections_to_units(
    sections_path: Path,
    key_to_rows: dict[tuple[str, str], list[int]],
    label: str,
) -> tuple[dict[tuple[str, str, int], int], int]:
    """Verify exact 1-to-1 bijection from sections_compat.jsonl sentences to units-sentence.jsonl row indices."""
    p = Path(sections_path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')
    sent_to_unit_row: dict[tuple[str, str, int], int] = {}
    total = 0
    misses = 0
    duplicates = 0
    with p.open('r', encoding='utf-8') as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj['doc']
            sec = obj['section']
            sent_i = 0
            for para in obj['paragraphs']:
                for text in para['frame']:
                    total += 1
                    matches = key_to_rows.get((doc, membership.norm(text)), [])
                    if len(matches) == 0:
                        misses += 1
                    elif len(matches) > 1:
                        duplicates += 1
                    else:
                        sent_to_unit_row[(doc, sec, sent_i)] = matches[0]
                    sent_i += 1
    if misses > 0 or duplicates > 0:
        raise SystemExit(
            f'refused: {label} bijection to units-sentence.jsonl failed '
            f'(total={total}, misses={misses}, duplicates={duplicates})'
        )
    if total == 0:
        raise SystemExit(f'refused: {label} has zero context sentences')
    return sent_to_unit_row, total


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label/vector reads, ZERO np.load) ------------------------

def verify_inputs(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    mv85_dir: Path = MV85_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all 22 pinned upstream files, zero overlap, 9/9 fold alignment, and exact 1-to-1 unit bijection."""
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv78_dir = Path(mv78_dir)
    mv82_dir = Path(mv82_dir)
    mv85_dir = Path(mv85_dir)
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

    mv85_sha = pd._verify_file_hashes(mv85_dir, tuple(MV85_SHA256), exp.get('mv85'), 'mv85')
    v3_units_sha = pd._verify_file_hashes(
        units_path.parent, (units_path.name,), exp.get('v3_units'), 'v3_units',
    )
    v3_vectors_sha = pd._verify_file_hashes(
        vectors_dir, tuple(V3_VECTORS_SHA256), exp.get('v3_vectors'), 'v3_vectors',
    )
    upstream_sha256 = {
        **base_verified['upstream_sha256'],
        'mv85': mv85_sha,
        'v3_units': v3_units_sha,
        'v3_vectors': v3_vectors_sha,
    }

    # Verify mv85/freeze.json structural link (NEVER reads mv85/results.json contents in Step 1)
    frz85 = mtm._load_json(mv85_dir / 'freeze.json', 'mv85/freeze.json')
    if frz85.get('row') != pd.ROW or frz85.get('gate') != pd.GATE:
        raise SystemExit('refused: mv85/freeze.json row/gate mismatch')
    if frz85.get('upstream_sha256') != base_verified['upstream_sha256']:
        raise SystemExit('refused: mv85/freeze.json upstream_sha256 does not match mv75/mv76/mv78/mv82')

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
    key_to_rows, _doc_to_rows, n_units_rows = _index_v3_units(units_path)
    if n_units_rows != done_rows:
        raise SystemExit(
            f'refused: units-sentence.jsonl row count ({n_units_rows}) != vectors-sentence.json done ({done_rows})'
        )
    _, mv75_matched = _match_sections_to_units(
        mv75_dir / 'sections_compat.jsonl', key_to_rows, 'mv75/sections_compat.jsonl',
    )
    _, mv82_matched = _match_sections_to_units(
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
        'role_classes': base_verified['role_classes'],
        'mark_names': base_verified['mark_names'],
        'structural_counts': structural_counts,
    }


def freeze(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    mv85_dir: Path = MV85_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-86 Step 1 freeze (pure CPU, ZERO label/vector reads, ZERO np.load, strictly 1 private file)."""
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
        mv85_dir=mv85_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    code_sha = _code_hashes()
    seeds = _seeds_dict()
    step2_cmds = _step2_commands(out, record_path)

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
        'laplace_alpha': LAPLACE_ALPHA,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'tie_atol': TIE_ATOL,
        'norm_atol': NORM_ATOL,
        'std_atol': STD_ATOL,
        'role_parity_atol': ROLE_PARITY_ATOL,
        'hybrid_w_grid': list(HYBRID_W_GRID),
        'hybrid_fixed_w': HYBRID_FIXED_W,
        'seeds': seeds,
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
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
                'provisional Stage-1 D-112 v3 topical-rival & hybrid placement discovery (G-05 '
                'placement rival test per D-040 item 4) comparing MV-85 role_loo against '
                'PL-01 document-mean-centred BGE-M3 LOO centroid cosine (bge_centred_loo) and '
                'strictly OOF 1-parameter standardized hybrid (hybrid_oof) across 6,037 zero-overlap '
                'sentences (MV-75 + MV-78/MV-82) and MV-76 zero-shot student transfer. Strict Step-1 '
                'blindness: zero real-data label/prediction/vector-value reads, zero np.load calls, '
                'zero fits, zero LLM requests, $0.00 USD. NOT a G-05 pass, NOT MV-46 final scheme, '
                'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'vectors_npy_loaded': False,
            'labels_inspected': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'laplace_alpha': LAPLACE_ALPHA,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'tie_atol': TIE_ATOL,
            'norm_atol': NORM_ATOL,
            'std_atol': STD_ATOL,
            'role_parity_atol': ROLE_PARITY_ATOL,
            'hybrid_w_grid': list(HYBRID_W_GRID),
            'hybrid_fixed_w': HYBRID_FIXED_W,
            'seeds': seeds,
            'role_classes': verified['role_classes'],
            'mark_names': verified['mark_names'],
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
    mv85_dir: Path = MV85_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-86 Step 1 freeze (ZERO label/vector reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv86/freeze.json')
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

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    if 'freeze.json' not in present:
        raise SystemExit('refused: missing required Step 1 file freeze.json')

    cur_code = _code_hashes()
    if frz.get('code_sha256') != cur_code:
        raise SystemExit('refused: code has changed since freeze.json')

    pinned_upstream = frz.get('upstream_sha256')
    req_groups = {'mv75', 'mv76', 'mv78', 'mv82', 'mv85', 'v3_units', 'v3_vectors'}
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != req_groups:
        raise SystemExit('refused: freeze.json missing upstream_sha256 groups')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        mv85_dir=mv85_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        mv33_dir=mv33_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')
    if frz.get('role_classes') != verified['role_classes']:
        raise SystemExit('refused: role_classes in freeze.json does not match disk')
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
        'role_classes': verified['role_classes'],
        'mark_names': verified['mark_names'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) ------

def compute_doc_centred_vectors(
    vectors_npy_path: Path,
    doc_all_unit_rows: dict[str, list[int]],
    needed_rows_by_doc: dict[str, list[int]],
    *,
    expected_rows: int | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Memory-map vectors-sentence.npy one doc at a time; return raw and doc-mean-centred float64 vectors."""
    X = np.load(Path(vectors_npy_path), mmap_mode='r')
    if X.ndim != 2:
        raise SystemExit(f'refused: vectors-sentence.npy must be 2D, got shape {X.shape}')
    if expected_rows is not None and X.shape[0] != expected_rows:
        raise SystemExit(f'refused: vectors-sentence.npy rows {X.shape[0]} != expected {expected_rows}')

    raw_by_row: dict[int, np.ndarray] = {}
    centred_by_row: dict[int, np.ndarray] = {}
    for doc in sorted(needed_rows_by_doc):
        all_rows = doc_all_unit_rows.get(doc)
        if not all_rows:
            raise SystemExit('refused: missing document unit rows in units-sentence.jsonl')
        dX = np.asarray(X[all_rows], dtype=np.float64)
        if not np.all(np.isfinite(dX)):
            raise SystemExit('refused: non-finite values in vectors-sentence.npy')
        mu_d = dX.mean(axis=0)
        pos_map = {r_idx: pos for pos, r_idx in enumerate(all_rows)}
        for r_idx in needed_rows_by_doc[doc]:
            pos = pos_map.get(r_idx)
            if pos is None:
                raise SystemExit('refused: needed unit row absent from document row list')
            vec = dX[pos].copy()
            raw_by_row[r_idx] = vec
            centred_by_row[r_idx] = vec - mu_d
    return raw_by_row, centred_by_row


def score_bge_loo(
    v_s: np.ndarray,
    sum_p: np.ndarray,
    count_p: int,
    *,
    norm_atol: float = NORM_ATOL,
) -> float:
    """Unit-normalized cosine between v_s and paragraph centroid mean(P) with zero-norm guard."""
    if count_p <= 0:
        return 0.0
    centroid = sum_p / float(count_p)
    n_v = float(np.linalg.norm(v_s))
    n_c = float(np.linalg.norm(centroid))
    if n_v <= norm_atol or n_c <= norm_atol:
        return 0.0
    return float(np.dot(v_s, centroid) / (n_v * n_c))


def fit_hybrid_fold(
    train_topic_margins: np.ndarray,
    train_role_margins: np.ndarray,
    *,
    w_grid: tuple[float, ...] = HYBRID_W_GRID,
    std_atol: float = STD_ATOL,
    tie_atol: float = TIE_ATOL,
) -> dict:
    """Fit 1-parameter standardized hybrid weight w* strictly on training-fold Task A margins."""
    dt = np.asarray(train_topic_margins, dtype=np.float64)
    dr = np.asarray(train_role_margins, dtype=np.float64)
    if dt.shape != dr.shape or dt.ndim != 1:
        raise SystemExit('refused: train_topic_margins and train_role_margins must be 1D arrays of equal length')
    n_pairs = int(len(dt))
    if n_pairs == 0:
        return {
            'w_star': 0.0,
            'sigma_topic': 1.0,
            'sigma_role': 1.0,
            'train_pair_acc': 0.5,
            'n_train_pairs': 0,
        }

    raw_st = float(np.std(dt, ddof=0))
    raw_sr = float(np.std(dr, ddof=0))
    sigma_topic = raw_st if (math.isfinite(raw_st) and raw_st > std_atol) else 1.0
    sigma_role = raw_sr if (math.isfinite(raw_sr) and raw_sr > std_atol) else 1.0

    zt = dt / sigma_topic
    zr = dr / sigma_role

    best_w = float(w_grid[0])
    best_acc = -1.0
    for w in w_grid:
        wf = float(w)
        comb = (1.0 - wf) * zt + wf * zr
        wins = float(np.sum(comb > tie_atol))
        ties = float(np.sum(np.abs(comb) <= tie_atol))
        acc = (wins + 0.5 * ties) / float(n_pairs)
        if best_acc < 0.0 or acc > best_acc + tie_atol:
            best_acc = acc
            best_w = wf

    return {
        'w_star': best_w,
        'sigma_topic': sigma_topic,
        'sigma_role': sigma_role,
        'train_pair_acc': best_acc,
        'n_train_pairs': n_pairs,
    }


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float | None:
    tot = float(w.sum())
    if tot <= 0.0:
        return None
    mx = float((w @ x) / tot)
    my = float((w @ y) / tot)
    dx = x - mx
    dy = y - my
    vx = float(w @ (dx * dx))
    vy = float(w @ (dy * dy))
    if vx <= 0.0 or vy <= 0.0:
        return None
    return float((w @ (dx * dy)) / math.sqrt(vx * vy))


def _weighted_midranks(sorted_vals: np.ndarray, order: np.ndarray, pair_weights: np.ndarray) -> np.ndarray:
    """Exact average ranks for a weighted (replicated) sample using pre-sorted values in O(N)."""
    n = len(sorted_vals)
    ws = pair_weights[order]
    # Identify tie-group boundaries on sorted_vals
    ranks_sorted = np.empty(n, dtype=np.float64)
    if n == 0:
        return ranks_sorted
    # Fast vectorized group computation
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        change[1:] = sorted_vals[1:] != sorted_vals[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n

    csum = np.cumsum(ws)
    w_before = np.where(starts > 0, csum[starts - 1], 0.0)
    w_group = csum[ends - 1] - w_before
    group_mid = w_before + 0.5 * (w_group + 1.0)
    ranks_sorted = np.repeat(group_mid, ends - starts)

    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = ranks_sorted
    return ranks


def _cluster_bootstrap_pearson(
    doc_ids: list[str],
    pair_doc_idx: np.ndarray,
    delta_topic: np.ndarray,
    delta_role: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict:
    n_docs = len(doc_ids)
    n_pairs = len(delta_topic)
    if n_docs == 0 or n_pairs == 0:
        return {'figure': None, 'ci_lo': None, 'ci_hi': None, 'n': 0, 'n_docs': n_docs, 'valid_draws': 0}

    # Exact per-document sufficient statistics for O(n_docs) per draw
    n_d = np.bincount(pair_doc_idx, minlength=n_docs).astype(np.float64)
    sx_d = np.bincount(pair_doc_idx, weights=delta_topic, minlength=n_docs)
    sy_d = np.bincount(pair_doc_idx, weights=delta_role, minlength=n_docs)
    sxx_d = np.bincount(pair_doc_idx, weights=delta_topic * delta_topic, minlength=n_docs)
    syy_d = np.bincount(pair_doc_idx, weights=delta_role * delta_role, minlength=n_docs)
    sxy_d = np.bincount(pair_doc_idx, weights=delta_topic * delta_role, minlength=n_docs)

    def _r_from_weights(w: np.ndarray) -> float | None:
        tot = float(w @ n_d)
        if tot <= 1.0:
            return None
        sx = float(w @ sx_d)
        sy = float(w @ sy_d)
        sxx = float(w @ sxx_d)
        syy = float(w @ syy_d)
        sxy = float(w @ sxy_d)
        vx = sxx - (sx * sx) / tot
        vy = syy - (sy * sy) / tot
        if vx <= 0.0 or vy <= 0.0:
            return None
        return float((sxy - (sx * sy) / tot) / math.sqrt(vx * vy))

    ones = np.ones(n_docs, dtype=np.float64)
    figure = _r_from_weights(ones)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs))
    vals: list[float] = []
    for row in idx_mat:
        w = np.bincount(row, minlength=n_docs).astype(np.float64)
        rv = _r_from_weights(w)
        if rv is not None and math.isfinite(rv):
            vals.append(rv)
    if not vals:
        return {'figure': figure, 'ci_lo': None, 'ci_hi': None, 'n': n_pairs, 'n_docs': n_docs, 'valid_draws': 0}
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975], method='linear')
    return {
        'figure': figure,
        'ci_lo': float(lo),
        'ci_hi': float(hi),
        'n': n_pairs,
        'n_docs': n_docs,
        'valid_draws': len(vals),
    }


def _cluster_bootstrap_spearman(
    doc_ids: list[str],
    pair_doc_idx: np.ndarray,
    delta_topic: np.ndarray,
    delta_role: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> dict:
    n_docs = len(doc_ids)
    n_pairs = len(delta_topic)
    if n_docs == 0 or n_pairs == 0:
        return {'figure': None, 'ci_lo': None, 'ci_hi': None, 'n': 0, 'n_docs': n_docs, 'valid_draws': 0}

    order_t = np.argsort(delta_topic, kind='mergesort')
    sorted_t = delta_topic[order_t]
    order_r = np.argsort(delta_role, kind='mergesort')
    sorted_r = delta_role[order_r]

    w_ones = np.ones(n_pairs, dtype=np.float64)
    rt0 = _weighted_midranks(sorted_t, order_t, w_ones)
    rr0 = _weighted_midranks(sorted_r, order_r, w_ones)
    figure = _weighted_pearson(rt0, rr0, w_ones)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs))
    vals: list[float] = []
    for row in idx_mat:
        w_doc = np.bincount(row, minlength=n_docs).astype(np.float64)
        w_pair = w_doc[pair_doc_idx]
        if float(w_pair.sum()) <= 1.0:
            continue
        rt = _weighted_midranks(sorted_t, order_t, w_pair)
        rr = _weighted_midranks(sorted_r, order_r, w_pair)
        rv = _weighted_pearson(rt, rr, w_pair)
        if rv is not None and math.isfinite(rv):
            vals.append(rv)
    if not vals:
        return {'figure': figure, 'ci_lo': None, 'ci_hi': None, 'n': n_pairs, 'n_docs': n_docs, 'valid_draws': 0}
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975], method='linear')
    return {
        'figure': figure,
        'ci_lo': float(lo),
        'ci_hi': float(hi),
        'n': n_pairs,
        'n_docs': n_docs,
        'valid_draws': len(vals),
    }


def evaluate_complementarity(
    all_docs: list[str],
    pair_doc_idx: np.ndarray,
    delta_topic: np.ndarray,
    delta_role: np.ndarray,
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = MV75_BOOT_SEED,
    tie_atol: float = TIE_ATOL,
) -> dict:
    """Compute margin correlation (Pearson r, Spearman rho), rescue rates, and 2x2 contingency counts."""
    sorted_docs = sorted(all_docs)
    dt = np.asarray(delta_topic, dtype=np.float64)
    dr = np.asarray(delta_role, dtype=np.float64)
    pdi = np.asarray(pair_doc_idx, dtype=np.int64)

    t_win = dt > tie_atol
    t_loss = dt < -tie_atol
    t_tie = ~(t_win | t_loss)

    r_win = dr > tie_atol
    r_loss = dr < -tie_atol
    r_tie = ~(r_win | r_loss)

    contingency = {
        'both_right': int(np.sum(t_win & r_win)),
        'only_topic_right': int(np.sum(t_win & r_loss)),
        'only_role_right': int(np.sum(t_loss & r_win)),
        'both_wrong': int(np.sum(t_loss & r_loss)),
        'topic_tie': int(np.sum(t_tie)),
        'role_tie': int(np.sum(r_tie)),
        'either_tie': int(np.sum(t_tie | r_tie)),
        'total_pairs': int(len(dt)),
    }

    role_score_arr = np.where(r_win, 1.0, np.where(r_tie, 0.5, 0.0))
    topic_score_arr = np.where(t_win, 1.0, np.where(t_tie, 0.5, 0.0))

    r_on_t_num = {d: 0.0 for d in sorted_docs}
    r_on_t_den = {d: 0.0 for d in sorted_docs}
    t_on_r_num = {d: 0.0 for d in sorted_docs}
    t_on_r_den = {d: 0.0 for d in sorted_docs}

    if len(dt) > 0:
        n_docs = len(sorted_docs)
        t_err_mask = t_loss.astype(np.float64)
        r_err_mask = r_loss.astype(np.float64)
        r_on_t_n_arr = np.bincount(pdi, weights=t_err_mask * role_score_arr, minlength=n_docs)
        r_on_t_d_arr = np.bincount(pdi, weights=t_err_mask, minlength=n_docs)
        t_on_r_n_arr = np.bincount(pdi, weights=r_err_mask * topic_score_arr, minlength=n_docs)
        t_on_r_d_arr = np.bincount(pdi, weights=r_err_mask, minlength=n_docs)
        for i, d in enumerate(sorted_docs):
            r_on_t_num[d] = float(r_on_t_n_arr[i])
            r_on_t_den[d] = float(r_on_t_d_arr[i])
            t_on_r_num[d] = float(t_on_r_n_arr[i])
            t_on_r_den[d] = float(t_on_r_d_arr[i])

    return {
        'pearson_r': _cluster_bootstrap_pearson(
            sorted_docs, pdi, dt, dr, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'spearman_rho': _cluster_bootstrap_spearman(
            sorted_docs, pdi, dt, dr, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'role_on_topic_errors': pd._cluster_bootstrap_ratio(
            sorted_docs, r_on_t_num, r_on_t_den, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'topic_on_role_errors': pd._cluster_bootstrap_ratio(
            sorted_docs, t_on_r_num, t_on_r_den, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'contingency': contingency,
    }


def _collect_task_a_fold_margins(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    centred_vecs: dict[int, np.ndarray],
    *,
    k_roles: int = NUM_ROLES,
    alpha: float = LAPLACE_ALPHA,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Collect per-fold Task A (delta_topic, delta_role) margins for strictly OOF hybrid fitting."""
    by_fold_t: dict[int, list[float]] = {f: [] for f in range(N_FOLDS)}
    by_fold_r: dict[int, list[float]] = {f: [] for f in range(N_FOLDS)}

    for (_doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        role_stats: dict[int, tuple[np.ndarray, float]] = {}
        vec_stats: dict[int, tuple[np.ndarray, int]] = {}
        for p_id in para_ids:
            recs_p = paras[p_id]
            s_p = np.zeros(k_roles, dtype=np.float64)
            v_sum = None
            for r in recs_p:
                s_p += r['role_vec']
                vc = centred_vecs[r['unit_row']]
                v_sum = vc.copy() if v_sum is None else (v_sum + vc)
            role_stats[p_id] = (s_p, float(len(recs_p)))
            vec_stats[p_id] = (v_sum, len(recs_p))

        for p_home in para_ids:
            s_home, n_home = role_stats[p_home]
            vc_home, nv_home = vec_stats[p_home]
            other_ids = [p_id for p_id in para_ids if p_id != p_home]
            for r in paras[p_home]:
                fold = int(r['fold'])
                q_s = r['role_vec']
                vc_s = centred_vecs[r['unit_row']]
                home_r = pd.score_role(q_s, s_home - q_s, n_home - 1.0, alpha=alpha)
                home_t = score_bge_loo(vc_s, vc_home - vc_s, nv_home - 1)
                for p_oth in other_ids:
                    s_o, n_o = role_stats[p_oth]
                    vc_o, nv_o = vec_stats[p_oth]
                    oth_r = pd.score_role(q_s, s_o, n_o, alpha=alpha)
                    oth_t = score_bge_loo(vc_s, vc_o, nv_o)
                    by_fold_t[fold].append(home_t - oth_t)
                    by_fold_r[fold].append(home_r - oth_r)

    return {
        f: (np.asarray(by_fold_t[f], dtype=np.float64), np.asarray(by_fold_r[f], dtype=np.float64))
        for f in range(N_FOLDS)
    }


def _fit_all_oof_folds(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    centred_vecs: dict[int, np.ndarray],
    *,
    k_roles: int = NUM_ROLES,
    alpha: float = LAPLACE_ALPHA,
) -> dict[int, dict]:
    """Fit 5-fold strictly OOF hybrid parameters (fold != k) on MV-75 Task A pairs."""
    fold_margins = _collect_task_a_fold_margins(
        eligible_sections, centred_vecs, k_roles=k_roles, alpha=alpha,
    )
    params: dict[int, dict] = {}
    for k in range(N_FOLDS):
        train_t = np.concatenate([fold_margins[f][0] for f in range(N_FOLDS) if f != k])
        train_r = np.concatenate([fold_margins[f][1] for f in range(N_FOLDS) if f != k])
        params[k] = fit_hybrid_fold(train_t, train_r)
    return params


def evaluate_rival_split(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    fold_params: dict[int, dict],
    raw_vecs: dict[int, np.ndarray],
    centred_vecs: dict[int, np.ndarray],
    *,
    boot_seed: int,
    intruder_seed: int,
    intruder_boot_seed: int,
    k_roles: int = NUM_ROLES,
    alpha: float = LAPLACE_ALPHA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Evaluate all 5 scorers on Task A & Task B + paired bootstrap CIs + complementarity diagnostics."""
    sorted_docs = sorted(all_docs)
    doc_to_idx = {d: i for i, d in enumerate(sorted_docs)}

    # --- Task A: Home-paragraph ranking ---
    pair_num = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    pair_den = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    top1_num = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    top1_den = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    chance_a_num = {d: 0.0 for d in sorted_docs}
    chance_a_den = {d: 0.0 for d in sorted_docs}

    comp_doc_idx: list[int] = []
    comp_dt: list[float] = []
    comp_dr: list[float] = []

    n_elig_paras = 0
    n_elig_sents = 0

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        n_paras = len(para_ids)
        n_elig_paras += n_paras
        d_idx = doc_to_idx[doc]

        role_stats: dict[int, tuple[np.ndarray, float]] = {}
        raw_stats: dict[int, tuple[np.ndarray, int]] = {}
        cen_stats: dict[int, tuple[np.ndarray, int]] = {}
        for p_id in para_ids:
            recs_p = paras[p_id]
            n_elig_sents += len(recs_p)
            s_p = np.zeros(k_roles, dtype=np.float64)
            vr_sum = None
            vc_sum = None
            for r in recs_p:
                s_p += r['role_vec']
                vr = raw_vecs[r['unit_row']]
                vc = centred_vecs[r['unit_row']]
                vr_sum = vr.copy() if vr_sum is None else (vr_sum + vr)
                vc_sum = vc.copy() if vc_sum is None else (vc_sum + vc)
            role_stats[p_id] = (s_p, float(len(recs_p)))
            raw_stats[p_id] = (vr_sum, len(recs_p))
            cen_stats[p_id] = (vc_sum, len(recs_p))

        for p_home in para_ids:
            s_home, n_home = role_stats[p_home]
            vr_home, nvr_home = raw_stats[p_home]
            vc_home, nvc_home = cen_stats[p_home]
            other_ids = [p_id for p_id in para_ids if p_id != p_home]

            for r in paras[p_home]:
                fp = fold_params[int(r['fold'])]
                w_star = fp['w_star']
                st = fp['sigma_topic']
                sr = fp['sigma_role']

                q_s = r['role_vec']
                vr_s = raw_vecs[r['unit_row']]
                vc_s = centred_vecs[r['unit_row']]

                h_role = pd.score_role(q_s, s_home - q_s, n_home - 1.0, alpha=alpha)
                h_cen = score_bge_loo(vc_s, vc_home - vc_s, nvc_home - 1)
                h_raw = score_bge_loo(vr_s, vr_home - vr_s, nvr_home - 1)
                h_hyb = (1.0 - w_star) * (h_cen / st) + w_star * (h_role / sr)
                h_hyb20 = (1.0 - HYBRID_FIXED_W) * (h_cen / st) + HYBRID_FIXED_W * (h_role / sr)

                o_role: list[float] = []
                o_cen: list[float] = []
                o_raw: list[float] = []
                o_hyb: list[float] = []
                o_hyb20: list[float] = []
                for p_oth in other_ids:
                    s_o, n_o = role_stats[p_oth]
                    vr_o, nvr_o = raw_stats[p_oth]
                    vc_o, nvc_o = cen_stats[p_oth]
                    or_v = pd.score_role(q_s, s_o, n_o, alpha=alpha)
                    oc_v = score_bge_loo(vc_s, vc_o, nvc_o)
                    oraw_v = score_bge_loo(vr_s, vr_o, nvr_o)
                    o_role.append(or_v)
                    o_cen.append(oc_v)
                    o_raw.append(oraw_v)
                    o_hyb.append((1.0 - w_star) * (oc_v / st) + w_star * (or_v / sr))
                    o_hyb20.append((1.0 - HYBRID_FIXED_W) * (oc_v / st) + HYBRID_FIXED_W * (or_v / sr))
                    comp_doc_idx.append(d_idx)
                    comp_dt.append(h_cen - oc_v)
                    comp_dr.append(h_role - or_v)

                chance_a_num[doc] += 1.0 / n_paras
                chance_a_den[doc] += 1.0

                for sc, h_sc, o_scs in (
                    ('role_loo', h_role, o_role),
                    ('bge_centred_loo', h_cen, o_cen),
                    ('bge_raw_loo', h_raw, o_raw),
                    ('hybrid_oof', h_hyb, o_hyb),
                    ('hybrid_fixed_020', h_hyb20, o_hyb20),
                ):
                    for os_val in o_scs:
                        diff = h_sc - os_val
                        if diff > TIE_ATOL:
                            pair_num[sc][doc] += 1.0
                        elif abs(diff) <= TIE_ATOL:
                            pair_num[sc][doc] += 0.5
                        pair_den[sc][doc] += 1.0

                    max_other = max(o_scs)
                    if h_sc >= max_other - TIE_ATOL:
                        n_ties = sum(1 for os_val in o_scs if abs(h_sc - os_val) <= TIE_ATOL)
                        top1_num[sc][doc] += 1.0 / (1.0 + n_ties)
                    top1_den[sc][doc] += 1.0

    chance_a_boot = pd._cluster_bootstrap_ratio(
        sorted_docs, chance_a_num, chance_a_den, draws=bootstrap_draws, seed=boot_seed,
    )
    home_ranking: dict = {}
    for sc in SCORERS:
        home_ranking[sc] = {
            'home_pair_acc': pd._cluster_bootstrap_ratio(
                sorted_docs, pair_num[sc], pair_den[sc], draws=bootstrap_draws, seed=boot_seed,
            ),
            'home_top1_acc': pd._cluster_bootstrap_ratio(
                sorted_docs, top1_num[sc], top1_den[sc], draws=bootstrap_draws, seed=boot_seed,
            ),
            'chance_top1': chance_a_boot['figure'],
        }
    home_ranking['paired_diffs'] = {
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

    # --- Task B: Planted cross-paragraph intruder detection (verbatim MV-85 draws) ---
    rng = np.random.default_rng(intruder_seed)
    auc_num = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    auc_den = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    b_top1_num = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    b_top1_den = {sc: {d: 0.0 for d in sorted_docs} for sc in SCORERS}
    chance_b_num = {d: 0.0 for d in sorted_docs}
    chance_b_den = {d: 0.0 for d in sorted_docs}
    n_b_sections = 0

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        p_src = para_ids[int(rng.integers(0, len(para_ids)))]
        src_recs = paras[p_src]
        intruder = src_recs[int(rng.integers(0, len(src_recs)))]
        dest_cands = [p_id for p_id in para_ids if p_id != p_src]
        p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]

        perturbed = [*paras[p_dest], intruder]
        n_pert = len(perturbed)
        s_tot = np.zeros(k_roles, dtype=np.float64)
        vr_tot = None
        vc_tot = None
        for u in perturbed:
            s_tot += u['role_vec']
            vr = raw_vecs[u['unit_row']]
            vc = centred_vecs[u['unit_row']]
            vr_tot = vr.copy() if vr_tot is None else (vr_tot + vr)
            vc_tot = vc.copy() if vc_tot is None else (vc_tot + vc)

        fp = fold_params[int(perturbed[0]['fold'])]
        w_star = fp['w_star']
        st = fp['sigma_topic']
        sr = fp['sigma_role']

        sc_lists: dict[str, list[float]] = {sc: [] for sc in SCORERS}
        for u in perturbed:
            q_u = u['role_vec']
            vr_u = raw_vecs[u['unit_row']]
            vc_u = centred_vecs[u['unit_row']]
            v_role = pd.score_role(q_u, s_tot - q_u, float(n_pert - 1), alpha=alpha)
            v_cen = score_bge_loo(vc_u, vc_tot - vc_u, n_pert - 1)
            v_raw = score_bge_loo(vr_u, vr_tot - vr_u, n_pert - 1)
            v_hyb = (1.0 - w_star) * (v_cen / st) + w_star * (v_role / sr)
            v_hyb20 = (1.0 - HYBRID_FIXED_W) * (v_cen / st) + HYBRID_FIXED_W * (v_role / sr)
            sc_lists['role_loo'].append(v_role)
            sc_lists['bge_centred_loo'].append(v_cen)
            sc_lists['bge_raw_loo'].append(v_raw)
            sc_lists['hybrid_oof'].append(v_hyb)
            sc_lists['hybrid_fixed_020'].append(v_hyb20)

        n_b_sections += 1
        chance_b_num[doc] += 1.0 / n_pert
        chance_b_den[doc] += 1.0

        for sc in SCORERS:
            sc_vals = sc_lists[sc]
            intr_score = sc_vals[-1]
            native_scores = sc_vals[:-1]
            wins = 0.0
            for ns in native_scores:
                diff = ns - intr_score
                if diff > TIE_ATOL:
                    wins += 1.0
                elif abs(diff) <= TIE_ATOL:
                    wins += 0.5
            auc_num[sc][doc] += wins / len(native_scores)
            auc_den[sc][doc] += 1.0

            min_native = min(native_scores)
            if intr_score <= min_native + TIE_ATOL:
                n_ties = sum(1 for ns in native_scores if abs(ns - intr_score) <= TIE_ATOL)
                b_top1_num[sc][doc] += 1.0 / (1.0 + n_ties)
            b_top1_den[sc][doc] += 1.0

    chance_b_boot = pd._cluster_bootstrap_ratio(
        sorted_docs, chance_b_num, chance_b_den, draws=bootstrap_draws, seed=intruder_boot_seed,
    )
    planted_intruder: dict = {'n_sections': n_b_sections, 'chance_top1': chance_b_boot['figure']}
    for sc in SCORERS:
        planted_intruder[sc] = {
            'intruder_auc': pd._cluster_bootstrap_ratio(
                sorted_docs, auc_num[sc], auc_den[sc], draws=bootstrap_draws, seed=intruder_boot_seed,
            ),
            'intruder_top1': pd._cluster_bootstrap_ratio(
                sorted_docs, b_top1_num[sc], b_top1_den[sc], draws=bootstrap_draws, seed=intruder_boot_seed,
            ),
            'chance_top1': chance_b_boot['figure'],
        }
    planted_intruder['paired_diffs'] = {
        diff_name: pd._cluster_bootstrap_ratio_diff(
            sorted_docs,
            auc_num[sc_a],
            auc_den[sc_a],
            auc_num[sc_b],
            auc_den[sc_b],
            draws=bootstrap_draws,
            seed=intruder_boot_seed,
        )
        for diff_name, sc_a, sc_b in PAIRED_DIFF_SPECS
    }

    complementarity = evaluate_complementarity(
        sorted_docs,
        np.asarray(comp_doc_idx, dtype=np.int64),
        np.asarray(comp_dt, dtype=np.float64),
        np.asarray(comp_dr, dtype=np.float64),
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=boot_seed,
    )

    return {
        'counts': {
            'docs': len(sorted_docs),
            'eligible_sections': len(eligible_sections),
            'eligible_paragraphs': n_elig_paras,
            'eligible_sentences': n_elig_sents,
        },
        'oof_fold_params': {str(k): fold_params[k] for k in range(N_FOLDS)},
        'home_ranking': home_ranking,
        'planted_intruder': planted_intruder,
        'complementarity': complementarity,
    }


def evaluate_verdicts(
    *,
    mv75_topic_minus_role_ci_lo: float | None,
    mv75_topic_minus_role_ci_hi: float | None,
    mv78_topic_minus_role_delta: float | None,
    mv75_hybrid_minus_topic_ci_lo: float | None,
    mv75_hybrid_minus_topic_ci_hi: float | None,
    mv78_hybrid_minus_topic_delta: float | None,
    mv78_student_hybrid_minus_topic_ci_lo: float | None,
    mv78_student_hybrid_minus_topic_ci_hi: float | None,
) -> dict:
    """Apply exhaustive pre-registered MV-86 verdicts across all 3 axes."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _lt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) < bar

    if _gt(mv75_topic_minus_role_ci_lo, 0.0) and _gt(mv78_topic_minus_role_delta, 0.0):
        topic_vs_role = 'topic_beats_role'
    elif _lt(mv75_topic_minus_role_ci_hi, 0.0) and _lt(mv78_topic_minus_role_delta, 0.0):
        topic_vs_role = 'role_beats_topic'
    else:
        topic_vs_role = 'comparable_or_mixed'

    if _gt(mv75_hybrid_minus_topic_ci_lo, 0.0) and _gt(mv78_hybrid_minus_topic_delta, 0.0):
        hybrid_vs_topic = 'roles_add_beyond_topic'
    elif _lt(mv75_hybrid_minus_topic_ci_hi, 0.0) and _lt(mv78_hybrid_minus_topic_delta, 0.0):
        hybrid_vs_topic = 'roles_hurt_topic'
    else:
        hybrid_vs_topic = 'roles_redundant_or_marginal_vs_topic'

    if _gt(mv78_student_hybrid_minus_topic_ci_lo, 0.0):
        student_transfer = 'student_hybrid_beats_topic_externally'
    elif _lt(mv78_student_hybrid_minus_topic_ci_hi, 0.0):
        student_transfer = 'student_hybrid_hurts_topic_externally'
    else:
        student_transfer = 'student_hybrid_neutral_or_mixed_externally'

    return {
        'topic_vs_role_verdict': topic_vs_role,
        'hybrid_vs_topic_verdict': hybrid_vs_topic,
        'student_hybrid_transfer_verdict': student_transfer,
    }


def _attach_unit_rows(
    records: list[dict],
    sent_to_unit_row: dict[tuple[str, str, int], int],
    label: str,
) -> list[dict]:
    out: list[dict] = []
    for r in records:
        key = (r['doc'], r['section'], r['sentence'])
        if key not in sent_to_unit_row:
            raise SystemExit(f'refused: {label} sentence key missing from unit row bijection')
        out.append({**r, 'unit_row': sent_to_unit_row[key]})
    return out


def _verify_mv85_role_loo_parity(
    mv85_results_path: Path,
    *,
    mv75_teacher: dict,
    mv78_teacher: dict,
    mv78_student: dict,
    mv75_student_oof: dict,
    atol: float = ROLE_PARITY_ATOL,
) -> dict:
    """Fail-closed check that recomputed role_loo point metrics match MV-85 results.json <= atol."""
    ref = mtm._load_json(mv85_results_path, 'mv85/results.json')
    arms = [
        ('mv75_teacher', mv75_teacher, ref['mv75_teacher']),
        ('mv78_teacher', mv78_teacher, ref['mv78_teacher']),
    ]
    for split_name, cur_st, ref_st in (
        ('mv78_student', mv78_student, ref['mv78_student']),
        ('mv75_student_oof', mv75_student_oof, ref['mv75_student_oof_diagnostic']),
    ):
        for scope in ('all_student_eligible', 'teacher_eligible'):
            for mode in ('mv76_hard', 'mv76_soft'):
                arms.append((f'{split_name}.{scope}.{mode}', cur_st[scope][mode], ref_st[scope][mode]))

    max_diff = 0.0
    n_checked = 0
    for arm_name, cur_block, ref_block in arms:
        checks = (
            ('home_pair_acc', cur_block['home_ranking']['role_loo']['home_pair_acc']['figure'],
             ref_block['home_ranking']['role_loo']['home_pair_acc']['figure']),
            ('home_top1_acc', cur_block['home_ranking']['role_loo']['home_top1_acc']['figure'],
             ref_block['home_ranking']['role_loo']['home_top1_acc']['figure']),
            ('intruder_auc', cur_block['planted_intruder']['role_loo']['intruder_auc']['figure'],
             ref_block['planted_intruder']['role_loo']['intruder_auc']['figure']),
            ('intruder_top1', cur_block['planted_intruder']['role_loo']['intruder_top1']['figure'],
             ref_block['planted_intruder']['role_loo']['intruder_top1']['figure']),
        )
        for metric_name, cur_v, ref_v in checks:
            if not (_is_finite_num(cur_v) and _is_finite_num(ref_v)):
                raise SystemExit(
                    f'refused: non-finite role_loo parity value for {arm_name}.{metric_name}'
                )
            diff = abs(float(cur_v) - float(ref_v))
            if diff > atol:
                raise SystemExit(
                    f'refused: role_loo parity mismatch on {arm_name}.{metric_name} '
                    f'(got {cur_v}, mv85={ref_v}, diff={diff:.3e} > {atol:.1e})'
                )
            max_diff = max(max_diff, diff)
            n_checked += 1

    return {
        'passed': True,
        'n_checked': n_checked,
        'max_abs_diff': max_diff,
        'tolerance': atol,
    }


def run(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    mv85_dir: Path = MV85_DIR,
    units_path: Path = UNITS_PATH,
    vectors_dir: Path = VECTORS_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Execute MV-86 Step 2 (ONLY after Step 1 passes D-034 review & merges to main)."""
    out = Path(out)
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv78_dir = Path(mv78_dir)
    mv82_dir = Path(mv82_dir)
    mv85_dir = Path(mv85_dir)
    units_path = Path(units_path)
    vectors_dir = Path(vectors_dir)

    vf = verify_freeze(
        out=out,
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        mv85_dir=mv85_dir,
        units_path=units_path,
        vectors_dir=vectors_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    role_classes = vf['role_classes']
    mark_names = vf['mark_names']
    k_roles = len(role_classes)
    alpha = float(vf['freeze']['laplace_alpha'])
    n_units_rows = int(vf['structural_counts']['bijection']['v3_units_rows'])

    # 1. Build 1-to-1 unit row mapping and stream doc-mean-centred BGE-M3 vectors
    key_to_rows, doc_to_rows, _ = _index_v3_units(units_path)
    mv75_sent_to_unit, _ = _match_sections_to_units(
        mv75_dir / 'sections_compat.jsonl', key_to_rows, 'mv75/sections_compat.jsonl',
    )
    mv82_sent_to_unit, _ = _match_sections_to_units(
        mv82_dir / 'sections_compat.jsonl', key_to_rows, 'mv82/sections_compat.jsonl',
    )
    needed_rows_by_doc: dict[str, set[int]] = {}
    for (doc, _sec, _sent), u_row in (*mv75_sent_to_unit.items(), *mv82_sent_to_unit.items()):
        needed_rows_by_doc.setdefault(doc, set()).add(u_row)
    raw_vecs, centred_vecs = compute_doc_centred_vectors(
        vectors_dir / 'vectors-sentence.npy',
        doc_to_rows,
        {d: sorted(rows) for d, rows in needed_rows_by_doc.items()},
        expected_rows=n_units_rows,
    )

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
    mv75_records = _attach_unit_rows(mv75_records_base, mv75_sent_to_unit, 'mv75')
    mv82_records = _attach_unit_rows(mv82_records_base, mv82_sent_to_unit, 'mv82')

    mv75_docs = sorted({r['doc'] for r in mv75_records})
    mv78_docs = sorted({r['doc'] for r in mv82_records})

    # 3. Teacher arms (fit 5-fold OOF hybrid strictly on MV-75 teacher_eligible)
    mv75_teacher_elig, mv75_teacher_elig_keys = pd._build_eligible_sections(mv75_records, allowed_keys=None)
    mv78_teacher_elig, mv78_teacher_elig_keys = pd._build_eligible_sections(mv82_records, allowed_keys=None)
    teacher_fold_params = _fit_all_oof_folds(
        mv75_teacher_elig, centred_vecs, k_roles=k_roles, alpha=alpha,
    )
    mv75_teacher = evaluate_rival_split(
        mv75_teacher_elig, mv75_docs, teacher_fold_params, raw_vecs, centred_vecs,
        boot_seed=MV75_BOOT_SEED,
        intruder_seed=INTRUDER_TEACHER_SEED,
        intruder_boot_seed=TASKB_TEACHER_BOOT_SEED,
        k_roles=k_roles,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )
    mv78_teacher = evaluate_rival_split(
        mv78_teacher_elig, mv78_docs, teacher_fold_params, raw_vecs, centred_vecs,
        boot_seed=MV78_BOOT_SEED,
        intruder_seed=INTRUDER_TEACHER_SEED,
        intruder_boot_seed=TASKB_TEACHER_BOOT_SEED,
        k_roles=k_roles,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )

    # 4. MV-76 student arms (fit 5-fold OOF hybrid separately per scope & hard/soft on MV-75 OOF)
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
    for scope_name, allowed_75, allowed_78 in (
        ('all_student_eligible', None, None),
        ('teacher_eligible', mv75_teacher_elig_keys, mv78_teacher_elig_keys),
    ):
        mv78_student[scope_name] = {}
        mv75_student_oof[scope_name] = {}
        for mode_name, recs_75, recs_78 in (
            ('mv76_hard', mv75_hard_recs, mv82_hard_recs),
            ('mv76_soft', mv75_soft_recs, mv82_soft_recs),
        ):
            elig_75, _ = pd._build_eligible_sections(recs_75, allowed_keys=allowed_75)
            elig_78, _ = pd._build_eligible_sections(recs_78, allowed_keys=allowed_78)
            st_fold_params = _fit_all_oof_folds(
                elig_75, centred_vecs, k_roles=k_roles, alpha=alpha,
            )
            mv75_student_oof[scope_name][mode_name] = evaluate_rival_split(
                elig_75, mv75_docs, st_fold_params, raw_vecs, centred_vecs,
                boot_seed=MV75_BOOT_SEED,
                intruder_seed=INTRUDER_STUDENT_SEED,
                intruder_boot_seed=TASKB_STUDENT_BOOT_SEED,
                k_roles=k_roles,
                alpha=alpha,
                bootstrap_draws=bootstrap_draws,
            )
            mv78_student[scope_name][mode_name] = evaluate_rival_split(
                elig_78, mv78_docs, st_fold_params, raw_vecs, centred_vecs,
                boot_seed=MV78_BOOT_SEED,
                intruder_seed=INTRUDER_STUDENT_SEED,
                intruder_boot_seed=TASKB_STUDENT_BOOT_SEED,
                k_roles=k_roles,
                alpha=alpha,
                bootstrap_draws=bootstrap_draws,
            )

    # 5. Fail-closed role_loo parity check against MV-85 results.json (<= 1e-12)
    parity = _verify_mv85_role_loo_parity(
        mv85_dir / 'results.json',
        mv75_teacher=mv75_teacher,
        mv78_teacher=mv78_teacher,
        mv78_student=mv78_student,
        mv75_student_oof=mv75_student_oof,
        atol=ROLE_PARITY_ATOL,
    )

    # 6. Exhaustive pre-registered verdicts + student diagnostics
    def _verdicts_for_student(st_arm: dict) -> dict:
        return evaluate_verdicts(
            mv75_topic_minus_role_ci_lo=mv75_teacher['home_ranking']['paired_diffs']['topic_minus_role']['ci_lo'],
            mv75_topic_minus_role_ci_hi=mv75_teacher['home_ranking']['paired_diffs']['topic_minus_role']['ci_hi'],
            mv78_topic_minus_role_delta=mv78_teacher['home_ranking']['paired_diffs']['topic_minus_role']['figure'],
            mv75_hybrid_minus_topic_ci_lo=mv75_teacher['home_ranking']['paired_diffs']['hybrid_minus_topic']['ci_lo'],
            mv75_hybrid_minus_topic_ci_hi=mv75_teacher['home_ranking']['paired_diffs']['hybrid_minus_topic']['ci_hi'],
            mv78_hybrid_minus_topic_delta=mv78_teacher['home_ranking']['paired_diffs']['hybrid_minus_topic']['figure'],
            mv78_student_hybrid_minus_topic_ci_lo=(
                st_arm['home_ranking']['paired_diffs']['hybrid_minus_topic']['ci_lo']
            ),
            mv78_student_hybrid_minus_topic_ci_hi=(
                st_arm['home_ranking']['paired_diffs']['hybrid_minus_topic']['ci_hi']
            ),
        )

    verdicts = _verdicts_for_student(mv78_student['all_student_eligible']['mv76_soft'])
    student_verdict_diagnostics = {
        'all_student_eligible_mv76_hard': _verdicts_for_student(
            mv78_student['all_student_eligible']['mv76_hard']
        )['student_hybrid_transfer_verdict'],
        'teacher_eligible_mv76_soft': _verdicts_for_student(
            mv78_student['teacher_eligible']['mv76_soft']
        )['student_hybrid_transfer_verdict'],
        'teacher_eligible_mv76_hard': _verdicts_for_student(
            mv78_student['teacher_eligible']['mv76_hard']
        )['student_hybrid_transfer_verdict'],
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
        'laplace_alpha': alpha,
        'bootstrap_draws': bootstrap_draws,
        'hybrid_w_grid': list(HYBRID_W_GRID),
        'hybrid_fixed_w': HYBRID_FIXED_W,
        'seeds': _seeds_dict(),
        'role_classes': role_classes,
        'mark_names': mark_names,
        'structural_counts': vf['structural_counts'],
        'mv75_total_context_sentences': mv75_total_ctx,
        'mv85_role_loo_parity': parity,
        'mv75_teacher': mv75_teacher,
        'mv78_teacher': mv78_teacher,
        'mv78_student': mv78_student,
        'mv75_student_oof_diagnostic': mv75_student_oof,
        'verdicts': verdicts,
        'student_hybrid_transfer_verdict_diagnostics': student_verdict_diagnostics,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-86: D-112 v3 Stage-1 Topical-Rival & Hybrid Placement Discovery (G-05 rival test).'
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
        sp.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
        sp.add_argument('--mv78-dir', type=Path, default=MV78_DIR)
        sp.add_argument('--mv82-dir', type=Path, default=MV82_DIR)
        sp.add_argument('--mv85-dir', type=Path, default=MV85_DIR)
        sp.add_argument('--units-path', type=Path, default=UNITS_PATH)
        sp.add_argument('--vectors-dir', type=Path, default=VECTORS_DIR)
        sp.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
        sp.add_argument('--record', type=Path, default=RECORD)
        sp.add_argument('--no-record', action='store_true')
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    record_path = None if args.no_record else args.record
    if args.cmd == 'freeze':
        res = freeze(
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv85_dir=args.mv85_dir,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            mv33_dir=args.mv33_dir,
            out=args.out,
            record_path=record_path,
        )
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv85_dir=args.mv85_dir,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            mv33_dir=args.mv33_dir,
            record_path=record_path,
        )
        res = {k: v for k, v in res.items() if k != 'freeze'}
    else:
        res = run(
            out=args.out,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv85_dir=args.mv85_dir,
            units_path=args.units_path,
            vectors_dir=args.vectors_dir,
            mv33_dir=args.mv33_dir,
            record_path=record_path,
            bootstrap_draws=args.bootstrap_draws,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
