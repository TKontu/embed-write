"""MV-89: D-112 v3 G-04.4 / LY-03 Fast-Layer Role Confidence Calibration & Selective-Triage Discovery.

Tests on D-023-audited ``MV-75`` (``ModernBERT-base`` 149M, 3,633 sents / 24 docs), ``MV-76``
(``ModernBERT-large`` 395M, 3,633 sents / 24 docs), and strictly zero-shot unseen ``MV-82``/``MV-78``
(2,404 fresh zero-overlap sents / 9 docs, 9/9 verbatim ``mv75_fold`` alignment):
  1. Error-detection discrimination (G-04.4): whether low fast-layer ``shared__role`` confidence
     (``max_prob``, ``margin``, ``neg_entropy``, ``neg_seed_js``) reliably flags fast-vs-slow
     disagreements (``error_auroc``, ``error_pr_auc``).
  2. Leakage-free OOF temperature scaling: whether a single scalar temperature ``T_k > 0`` fit
     strictly on ``MV-75``/``MV-76`` training folds ``!= k`` improves 10-bin ``ECE``, multiclass
     ``NLL``, and multiclass ``Brier`` out-of-fold in 3x CV and zero-shot externally on ``MV-82``.
  3. Leakage-free OOF selective triage (LY-03 & G-04 <= 10% policy): whether deferring lowest-
     confidence sentences using cutoffs ``tau_k(cov)`` learned strictly on training folds ``!= k``
     (``cov in {0.50, 0.60, 0.70, 0.80, 0.90, 1.00}`` plus ``g04_10pct_policy``) lifts accepted-set
     accuracy and Cohen's kappa (``AURC``, ``E-AURC``, ``delta_kappa_selective``) in CV & externally.
  4. Paired ``MV-76`` minus ``MV-75`` calibration/triage comparisons and secondary
     ``llm_disagreement_auroc`` (whether fast-layer low confidence flags sentences where the two
     slow-layer LLM readers themselves disagreed).

Strictly LLM-built/provisional (D-110, D-112, D-034, D-039) — NOT a ``G-04`` pass, NOT MV-46's
final operator-edited scheme, carries zero expert/operator judgment, and decides nothing for
MV-33, MV-43, MV-44, or MV-46. Pure CPU, $0.00 USD cloud spend, 0 GPU fits, 0 LLM requests.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/overlap integrity.
They NEVER inspect or summarize any real-data role/mark labels or prediction probabilities, and
NEVER call ``numpy.load``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv89-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-04 passes::

    python -m experiments.d112_confidence_triage_discovery freeze --out /work/embed-write/output/moves/mv89-r313
    python -m experiments.d112_confidence_triage_discovery verify-freeze --out /work/embed-write/output/moves/mv89-r313
    python -m experiments.d112_confidence_triage_discovery run --out /work/embed-write/output/moves/mv89-r313

Memory: O(N) on 3,633 + 2,404 probability rows ((3, N, 9) float64 arrays, <2 MB RAM).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import move_tagger_multi as mtm
from experiments import preregistration

ROW = 'MV-89'
GATE = 'd112_confidence_triage_discovery'
DECISION = 'D-112'
VERSION = 'd112-confidence-triage-discovery-v1'

MV75_DIR = Path('/work/embed-write/output/moves/mv75-r313')
MV76_DIR = Path('/work/embed-write/output/moves/mv76-r313')
MV78_DIR = Path('/work/embed-write/output/moves/mv78-r313')
MV82_DIR = Path('/work/embed-write/output/moves/mv82-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
OUT = Path('/work/embed-write/output/moves/mv89-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = 9
NUM_SEEDS = 3
N_FOLDS = 5
ECE_BINS = 10
LOG_CLIP_EPS = 1e-12
TEMP_U_BOUNDS = (-3.0, 3.0)
TEMP_GRAD_TOL = 1e-12
TEMP_MAX_ITER = 100
PROB_SUM_ATOL = 1e-5
G04_TARGET_ERR = 0.10

SCORERS = ('max_prob', 'margin', 'neg_entropy', 'neg_seed_js')
ALT_SCORERS = ('margin', 'neg_entropy', 'neg_seed_js')
COVERAGE_GRID = (0.50, 0.60, 0.70, 0.80, 0.90, 1.00)

BOOTSTRAP_DRAWS = 2000
MV75_BOOT_SEED = 89100
MV82_BOOT_SEED = 89200

# All 17 pinned files from d112_placement_discovery.py PLUS the 3 MV-75 prediction artifacts
# loaded in Step 2 (mv75/predictions.json, mv75/predictions.npz, mv82/mv75_predictions.npz)
# so every .npz file read in Step 2 is hash-verified fail-closed (20 files total).
MV75_SHA256 = {
    'sections_compat.jsonl': '770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
    'plan.json': 'f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e',
    'predictions.json': '5fd381c77aa179e8ba0f422d1b13e47bcf3b8f9058412521ab5b41dfd25d346f',
    'predictions.npz': 'f04f4ce56100b52eea72f876616c4663075f654040006c1d3c04a2b658b8d034',
    'results.json': '9afefbeb4f1dee22d9eea4805d7b2553a56a9877aad5afd3a8966bf0e93a6edc',
}
MV76_SHA256 = {
    'plan.json': '7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137',
    'predictions.json': '1af56881d298503a837d00c1db35e3e8c69a7d441687a4e0657797d66ec45b46',
    'predictions.npz': '953889f4c55d26aa885d51e3705255dc43614243cffb85fb08ee630d82478414',
    'results.json': 'e9c11ef3a8d2e51ca051ba12cb900711e2a6e2dc4e65a650229671feeafaa767',
}
MV78_SHA256 = {
    'freeze.json': 'c0dddaac1ab7e470673ab0aed410b9da23a875807e1db9444665ffc51f7814d1',
    'run/table.jsonl': 'fb887d9ced644e2fe0aad8f9aea29b4e960bf9fdfbaf245d2a76b7e95f1c7db0',
    'run/report.json': '71c4953c78c7fb0b86e8dc2347856f29d3782737326311f3497924405df95f6b',
}
MV82_SHA256 = {
    'sections_compat.jsonl': '0713f83eae616676ec4898b8b8316515c8a7ff82df21eca08aad1d4e1b8e3f4a',
    'table_compat.jsonl': 'a41161dab2cbafca804bdf92a86e890392622aa3aa7f45abe0ec5dc1d04003db',
    'freeze.json': '85f9e694a76ae749c2cd09fe63581c640a09bd1bc93e10ad18b9d1b655f69502',
    'mv75_predictions.npz': '79724a71be9cb24fa427aacf2f5b3cc014eaaeb049d7c0cb82506a1dca9b80c0',
    'mv76_predictions.npz': 'fed53b05fb4c1233dd35c80a2017bdf0c6f1b3d45cd67da71179a89633df21f9',
    'score_meta.json': '349e8b0dbd52f17aac26a4490d3c82a35a73a674f80cf98e83d767875bb58b67',
    'eval_results.json': '1f2d10bb8afa87aa1d75ddc41d40c9a75007a0678396255cb10963b19962c25a',
}
DEFAULT_EXPECTED_SHA256 = {
    'mv75': MV75_SHA256,
    'mv76': MV76_SHA256,
    'mv78': MV78_SHA256,
    'mv82': MV82_SHA256,
}

DISCLAIMER = (
    'Strictly LLM-built/provisional D-112 v3 G-04.4/LY-03 fast-layer role confidence calibration '
    'and selective-triage discovery on D-023-audited MV-75 (ModernBERT-base 149M, 3,633 sents, '
    'PR #1514), MV-76 (ModernBERT-large 395M, 3,633 sents, PR #1517), MV-78 (2,404 unseen sents, '
    'PR #1527), and MV-82 (zero-shot external validation, PR #1529; D-110, D-111, D-112, D-034, '
    'D-039). NOT a G-04 pass and NOT MV-46 final operator-edited scheme; carries zero '
    'expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-89 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'error_detection_verdict': {
        'target': 'MV-76 shared__role max_prob predicting fast-vs-slow disagreement',
        'confidence_flags_disagreements_strongly': (
            'mv76_cv_error_auroc_ci_lo >= 0.75 AND mv76_ext_error_auroc >= 0.75'
        ),
        'confidence_flags_disagreements_moderately': (
            'not strongly AND mv76_cv_error_auroc_ci_lo > 0.60 AND mv76_ext_error_auroc > 0.60'
        ),
        'confidence_weak_or_uninformative': 'otherwise',
    },
    'temp_scaling_verdict': {
        'target': 'MV-76 shared__role OOF temperature scaling delta_nll = nll_scaled - nll_raw',
        'temp_scaling_improves_calibration': (
            'mv76_cv_delta_nll_ci_hi < 0.0 AND mv76_ext_delta_nll < 0.0'
        ),
        'temp_scaling_hurts_calibration': (
            'not improves AND mv76_cv_delta_nll_ci_lo > 0.0'
        ),
        'temp_scaling_neutral_or_mixed': 'otherwise',
    },
    'selective_triage_verdict': {
        'target': 'MV-76 shared__role max_prob OOF cutoff at target cov=0.70',
        'triage_lifts_accepted_quality_externally': (
            'mv76_cv_delta_kappa_70_ci_lo > 0.0 AND mv76_ext_delta_kappa_70 > 0.0 '
            'AND mv76_ext_err_70 < mv76_ext_err_all'
        ),
        'triage_hurts_or_fails_externally': (
            'not lifts AND (mv76_cv_delta_kappa_70_ci_hi < 0.0 OR mv76_ext_err_70 >= mv76_ext_err_all)'
        ),
        'triage_marginal_or_mixed': 'otherwise',
    },
    'scorer_comparison_verdict': {
        'target': 'MV-76 shared__role paired delta_auroc = scorer - max_prob across margin, neg_entropy, neg_seed_js',
        'alternative_beats_max_prob': (
            'any alternative has mv76_cv_delta_auroc_ci_lo > 0.0 AND mv76_ext_delta_auroc > 0.0'
        ),
        'max_prob_matches_or_beats_alternatives': 'otherwise',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(d112p3.__file__).name: mtm._sha256_file(d112p3.__file__),
    }


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _verify_file_hashes(
    base_dir: Path,
    rel_files: tuple[str, ...],
    expected: dict[str, str] | None,
    label: str,
) -> dict[str, str]:
    actual: dict[str, str] = {}
    for rel in rel_files:
        fpath = Path(base_dir) / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: {label}/{rel} is missing')
        digest = mtm._sha256_file(fpath)
        if expected is not None and rel in expected and digest != expected[rel]:
            raise SystemExit(
                f'refused: {label}/{rel} sha256 mismatch (got {digest}, expected {expected[rel]})'
            )
        actual[rel] = digest
    return actual


def _extract_role_classes(plan_doc: dict, label: str) -> list[str]:
    """Extract exact 9-class role vocabulary from plan.json."""
    roles = plan_doc.get('roles')
    heads_role = ((plan_doc.get('heads') or {}).get('role') or {}).get('classes')
    if roles is None and heads_role is None:
        raise SystemExit(f'refused: {label}/plan.json missing role classes')
    if roles is not None and heads_role is not None and list(roles) != list(heads_role):
        raise SystemExit(f'refused: {label}/plan.json roles and heads.role.classes disagree')
    classes = list(roles if roles is not None else heads_role)
    if (
        len(classes) != NUM_ROLES
        or not all(isinstance(c, str) and c.strip() for c in classes)
        or len(set(classes)) != NUM_ROLES
        or 'other' not in classes
    ):
        raise SystemExit(
            f'refused: {label}/plan.json role classes must have exact length {NUM_ROLES} '
            'with 8 named roles + other'
        )
    return classes


def _read_structural_sections(path: Path, label: str) -> tuple[dict[tuple[str, str], list[int]], list[tuple[str, str]]]:
    """Read ONLY structural paragraph frame lengths from sections_compat.jsonl (zero text stored)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')
    sec_para_lens: dict[tuple[str, str], list[int]] = {}
    sec_order: list[tuple[str, str]] = []
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=mtm._once(f'{label} line {i}'))
            doc = mtm._req(obj, 'doc', mtm._is_str, f'{label} line {i}')
            sec = mtm._req(obj, 'section', mtm._is_str, f'{label} line {i}')
            paras = mtm._req(obj, 'paragraphs', lambda x: isinstance(x, list) and bool(x), f'{label} line {i}')
            para_lens: list[int] = []
            for para in paras:
                frame = mtm._req(
                    para, 'frame',
                    lambda f: isinstance(f, list) and all(mtm._is_str(s) for s in f),
                    f'{label} line {i} paragraph',
                )
                para_lens.append(len(frame))
            key = (doc, sec)
            if key in sec_para_lens:
                raise SystemExit(f'refused: duplicate (doc, section) in {label}')
            sec_para_lens[key] = para_lens
            sec_order.append(key)
    if not sec_para_lens:
        raise SystemExit(f'refused: {label} is empty')
    return sec_para_lens, sec_order


def _read_structural_table(
    path: Path,
    label: str,
    fold_key: str,
    sec_para_lens: dict[tuple[str, str], list[int]],
) -> dict:
    """Read ONLY structural index/fold metadata from table_compat.jsonl (NEVER touches role/marks)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')

    seen_keys: set[tuple[str, str, int]] = set()
    rows_by_sec: dict[tuple[str, str], int] = {}
    fold_of_doc: dict[str, int] = {}
    fold_docs: dict[int, set[str]] = {f: set() for f in range(N_FOLDS)}
    fold_sents: dict[int, int] = {f: 0 for f in range(N_FOLDS)}
    n_rows = 0

    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            obj = json.loads(raw, object_pairs_hook=mtm._once(f'{label} line {i}'))
            doc = mtm._req(obj, 'doc', mtm._is_str, f'{label} line {i}')
            sec = mtm._req(obj, 'section', mtm._is_str, f'{label} line {i}')
            sent = mtm._req(obj, 'sentence', lambda x: mtm._is_int(x) and x >= 0, f'{label} line {i}')
            fold = mtm._req(obj, fold_key, lambda x: mtm._is_int(x) and 0 <= x < N_FOLDS, f'{label} line {i}')

            sec_key = (doc, sec)
            if sec_key not in sec_para_lens:
                raise SystemExit(f'refused: {label} line {i} references unknown section')
            if sent >= sum(sec_para_lens[sec_key]):
                raise SystemExit(f'refused: {label} line {i} sentence index out of range')

            row_key = (doc, sec, sent)
            if row_key in seen_keys:
                raise SystemExit(f'refused: {label} line {i} duplicate sentence key')
            seen_keys.add(row_key)

            if doc in fold_of_doc and fold_of_doc[doc] != fold:
                raise SystemExit(f'refused: {label} line {i} inconsistent fold for document')
            fold_of_doc[doc] = fold
            fold_docs[fold].add(doc)
            fold_sents[fold] += 1
            rows_by_sec[sec_key] = rows_by_sec.get(sec_key, 0) + 1
            n_rows += 1

    if n_rows == 0:
        raise SystemExit(f'refused: {label} is empty')

    counts = {
        'docs': len(fold_of_doc),
        'sections': len(rows_by_sec),
        'sentences': n_rows,
        'total_context_sentences': sum(sum(v) for v in sec_para_lens.values()),
        'fold_counts': {
            str(f): {'documents': len(fold_docs[f]), 'sentences': fold_sents[f]}
            for f in range(N_FOLDS)
        },
    }
    return {
        'seen_keys': seen_keys,
        'fold_of_doc': fold_of_doc,
        'counts': counts,
    }


# --- Step 1: verify_inputs, freeze & verify_freeze (ZERO label reads, ZERO np.load) ------------------------------

def verify_inputs(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify pinned upstream files, zero overlap, 9/9 fold alignment, role vocab, and structural counts ONLY."""
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv78_dir = Path(mv78_dir)
    mv82_dir = Path(mv82_dir)

    exp = expected_sha256 or {}
    upstream_sha256 = {
        'mv75': _verify_file_hashes(mv75_dir, tuple(MV75_SHA256), exp.get('mv75'), 'mv75'),
        'mv76': _verify_file_hashes(mv76_dir, tuple(MV76_SHA256), exp.get('mv76'), 'mv76'),
        'mv78': _verify_file_hashes(mv78_dir, tuple(MV78_SHA256), exp.get('mv78'), 'mv78'),
        'mv82': _verify_file_hashes(mv82_dir, tuple(MV82_SHA256), exp.get('mv82'), 'mv82'),
    }

    p75 = mtm._load_json(mv75_dir / 'plan.json', 'mv75/plan.json')
    p76 = mtm._load_json(mv76_dir / 'plan.json', 'mv76/plan.json')
    pred75 = mtm._load_json(mv75_dir / 'predictions.json', 'mv75/predictions.json')
    pred76 = mtm._load_json(mv76_dir / 'predictions.json', 'mv76/predictions.json')
    frz78 = mtm._load_json(mv78_dir / 'freeze.json', 'mv78/freeze.json')
    sm82 = mtm._load_json(mv82_dir / 'score_meta.json', 'mv82/score_meta.json')

    roles75 = _extract_role_classes(p75, 'mv75')
    roles76 = _extract_role_classes(p76, 'mv76')
    if roles75 != roles76:
        raise SystemExit('refused: mv75 and mv76 role classes differ')

    if p75.get('folds') != N_FOLDS or p76.get('folds') != N_FOLDS:
        raise SystemExit(f'refused: mv75/mv76 plan.json must have folds == {N_FOLDS}')
    if (p75.get('files_sha256') or {}).get('table') != upstream_sha256['mv75']['table_compat.jsonl']:
        raise SystemExit('refused: mv75/plan.json table sha256 mismatch')
    if (p75.get('files_sha256') or {}).get('sections') != upstream_sha256['mv75']['sections_compat.jsonl']:
        raise SystemExit('refused: mv75/plan.json sections sha256 mismatch')

    for lbl, pred_meta, p_sha, npz_sha in (
        ('mv75', pred75, upstream_sha256['mv75']['plan.json'], upstream_sha256['mv75']['predictions.npz']),
        ('mv76', pred76, upstream_sha256['mv76']['plan.json'], upstream_sha256['mv76']['predictions.npz']),
    ):
        if pred_meta.get('complete') is not True or pred_meta.get('short') or pred_meta.get('nonfinite'):
            raise SystemExit(f'refused: {lbl}/predictions.json is incomplete or has short/nonfinite entries')
        if pred_meta.get('plan_sha256') != p_sha:
            raise SystemExit(f'refused: {lbl}/predictions.json plan_sha256 mismatch')
        if pred_meta.get('predictions_sha256') != npz_sha:
            raise SystemExit(f'refused: {lbl}/predictions.json predictions_sha256 mismatch')

    if sm82.get('complete') is not True:
        raise SystemExit('refused: mv82/score_meta.json complete is not True')
    if sm82.get('freeze_sha256') != upstream_sha256['mv82']['freeze.json']:
        raise SystemExit('refused: mv82/score_meta.json freeze_sha256 mismatch')
    if sm82.get('mv75_predictions_sha256') != upstream_sha256['mv82']['mv75_predictions.npz']:
        raise SystemExit('refused: mv82/score_meta.json mv75_predictions_sha256 mismatch')
    if sm82.get('mv76_predictions_sha256') != upstream_sha256['mv82']['mv76_predictions.npz']:
        raise SystemExit('refused: mv82/score_meta.json mv76_predictions_sha256 mismatch')

    excl78 = (frz78.get('slice') or {}).get('exclusions') or {}
    for key in ('mv33_docs_overlap', 'test_half_docs_overlap', 'sentence_keys_overlap'):
        if key not in excl78 or excl78[key] != 0:
            raise SystemExit(
                f'refused: mv78/freeze.json slice.exclusions.{key} is missing or non-zero ({excl78.get(key)!r})'
            )

    sec75_lens, _ = _read_structural_sections(mv75_dir / 'sections_compat.jsonl', 'mv75/sections_compat.jsonl')
    sec82_lens, _ = _read_structural_sections(mv82_dir / 'sections_compat.jsonl', 'mv82/sections_compat.jsonl')
    tbl75 = _read_structural_table(mv75_dir / 'table_compat.jsonl', 'mv75/table_compat.jsonl', 'fold', sec75_lens)
    tbl82 = _read_structural_table(mv82_dir / 'table_compat.jsonl', 'mv82/table_compat.jsonl', 'mv75_fold', sec82_lens)

    if sm82.get('n_eval_sentences') != tbl82['counts']['sentences']:
        raise SystemExit('refused: mv82/score_meta.json n_eval_sentences does not match mv82/table_compat.jsonl')

    sent_overlap = len(tbl75['seen_keys'] & tbl82['seen_keys'])
    if sent_overlap != 0:
        raise SystemExit(f'refused: non-zero sentence-key overlap between mv75 and mv82 ({sent_overlap})')

    mv33_docs_checked = 0
    mv33_docs_overlap = 0
    if mv33_dir is not None and Path(mv33_dir).is_dir():
        mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
        mv33_docs_checked = len(mv33_docs)
        mv33_docs_overlap = len((set(tbl75['fold_of_doc']) | set(tbl82['fold_of_doc'])) & mv33_docs)
        if mv33_docs_overlap != 0:
            raise SystemExit(f'refused: MV-75/MV-82 overlaps {mv33_docs_overlap} MV-33 document(s)')

    mv78_folds_decl = frz78.get('mv75_folds')
    if not isinstance(mv78_folds_decl, dict) or set(mv78_folds_decl) != {str(f) for f in range(N_FOLDS)}:
        raise SystemExit('refused: mv78/freeze.json missing mv75_folds for folds 0..4')

    for doc, fold82 in tbl82['fold_of_doc'].items():
        if doc not in tbl75['fold_of_doc']:
            raise SystemExit('refused: mv82 document absent from mv75 fold map')
        if tbl75['fold_of_doc'][doc] != fold82:
            raise SystemExit('refused: mv82 mv75_fold mismatch with mv75 document fold assignment')

    for f in range(N_FOLDS):
        f_str = str(f)
        decl = mv78_folds_decl[f_str]
        obs = tbl82['counts']['fold_counts'][f_str]
        if not isinstance(decl, dict):
            raise SystemExit(f'refused: mv78/freeze.json mv75_folds[{f_str!r}] malformed')
        if decl.get('documents') != obs['documents']:
            raise SystemExit(
                f'refused: fold {f} document count mismatch (mv78={decl.get("documents")}, mv82={obs["documents"]})'
            )
        if decl.get('sentences') != obs['sentences']:
            raise SystemExit(
                f'refused: fold {f} sentence count mismatch (mv78={decl.get("sentences")}, mv82={obs["sentences"]})'
            )

    structural_counts = {
        'mv75': tbl75['counts'],
        'mv82': tbl82['counts'],
        'combined': {
            'unique_docs': len(set(tbl75['fold_of_doc']) | set(tbl82['fold_of_doc'])),
            'sections': tbl75['counts']['sections'] + tbl82['counts']['sections'],
            'sentences': tbl75['counts']['sentences'] + tbl82['counts']['sentences'],
            'sentence_key_overlap_mv75_mv82': sent_overlap,
            'mv33_docs_overlap': mv33_docs_overlap,
            'mv33_docs_checked': mv33_docs_checked,
            'mv82_docs_fold_aligned': len(tbl82['fold_of_doc']),
            'document_fold_leakage': 0,
            'fold_consistency_verified': True,
        },
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': roles76,
        'structural_counts': structural_counts,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-89 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_confidence_triage_discovery verify-freeze --out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-89 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_confidence_triage_discovery run --out {out}{rec_flag}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'mv75_boot': MV75_BOOT_SEED,
        'mv82_boot': MV82_BOOT_SEED,
    }


def freeze(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-89 Step 1 freeze (pure CPU, ZERO label reads, ZERO np.load, strictly 1 private file)."""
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
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'scorers': list(SCORERS),
        'coverage_grid': list(COVERAGE_GRID),
        'g04_target_err': G04_TARGET_ERR,
        'ece_bins': ECE_BINS,
        'log_clip_eps': LOG_CLIP_EPS,
        'temp_u_bounds': list(TEMP_U_BOUNDS),
        'temp_grad_tol': TEMP_GRAD_TOL,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': seeds,
        'role_classes': verified['role_classes'],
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
            'not_g04_pass': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-111, D-112, D-039). Strictly LLM-built '
                'provisional D-112 v3 G-04.4/LY-03 fast-layer role confidence calibration & '
                'selective-triage discovery on audited MV-75 (3,633 sents), MV-76 (3,633 sents), '
                'and unseen MV-82/MV-78 (2,404 sents, 9/9 verbatim mv75_fold alignment). Strict '
                'Step-1 blindness: zero real-data label/prediction reads, zero np.load calls, '
                'zero fits, zero LLM requests, $0.00 USD. NOT a G-04 pass, NOT MV-46 final scheme, '
                'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'labels_inspected': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'scorers': list(SCORERS),
            'coverage_grid': list(COVERAGE_GRID),
            'g04_target_err': G04_TARGET_ERR,
            'ece_bins': ECE_BINS,
            'log_clip_eps': LOG_CLIP_EPS,
            'temp_u_bounds': list(TEMP_U_BOUNDS),
            'temp_grad_tol': TEMP_GRAD_TOL,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'seeds': seeds,
            'role_classes': verified['role_classes'],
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
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
        'role_classes': verified['role_classes'],
        'structural_counts': verified['structural_counts'],
    }


def verify_freeze(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-89 Step 1 freeze (ZERO label reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv89/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('step2_run') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record step2_run=false')
    if frz.get('predictions_npz_loaded') is not False or frz.get('labels_inspected') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record predictions_npz_loaded=false and labels_inspected=false')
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
    if not isinstance(pinned_upstream, dict) or set(pinned_upstream) != {'mv75', 'mv76', 'mv78', 'mv82'}:
        raise SystemExit('refused: freeze.json missing upstream_sha256')

    check_expected = expected_sha256 if expected_sha256 is not None else pinned_upstream
    verified = verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        mv33_dir=mv33_dir,
        expected_sha256=check_expected,
    )
    if pinned_upstream != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')
    if frz.get('role_classes') != verified['role_classes']:
        raise SystemExit('refused: role_classes in freeze.json does not match disk')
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
        if rec.get('structural_counts') != verified['structural_counts']:
            raise SystemExit('refused: preregistration record structural_counts mismatch')
        record_sha = mtm._sha256_file(Path(record_path))

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'freeze_sha256': frz_sha,
        'record_sha256': record_sha,
        'files': present,
        'role_classes': verified['role_classes'],
        'structural_counts': verified['structural_counts'],
        'freeze': frz,
    }


# --- Step 2 mathematical primitives (pure stdlib + numpy; tested on synthetic data in Step 1) --------------------

def _validate_seed_probs(p_seeds: np.ndarray, *, num_seeds: int = NUM_SEEDS, num_classes: int = NUM_ROLES) -> np.ndarray:
    arr = np.asarray(p_seeds, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != num_seeds or arr.shape[2] != num_classes:
        raise ValueError(f'expected shape ({num_seeds}, N, {num_classes}), got {arr.shape}')
    if arr.shape[1] == 0:
        raise ValueError('probability array has 0 rows')
    if not np.all(np.isfinite(arr)):
        raise ValueError('probability array contains non-finite values')
    if float(np.min(arr)) < -PROB_SUM_ATOL or float(np.max(arr)) > 1.0 + PROB_SUM_ATOL:
        raise ValueError('probability values out of [0, 1]')
    row_sums = np.sum(arr, axis=-1)
    if not np.all(np.abs(row_sums - 1.0) <= PROB_SUM_ATOL):
        max_dev = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(f'probability row sums deviate from 1.0 by {max_dev:.3e} (> {PROB_SUM_ATOL})')
    return np.clip(arr, 0.0, 1.0)


def _entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy in nats along last axis with exact 0 * log(0) = 0 and zero RuntimeWarnings."""
    pos = p > 0.0
    safe_p = np.where(pos, p, 1.0)
    return np.sum(np.where(pos, -p * np.log(safe_p), 0.0), axis=-1)


def compute_confidence_scores(p_seeds: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the 4 zero-extra-training confidence scorers in [0, 1] from (K=3, N, 9) probabilities."""
    arr = _validate_seed_probs(p_seeds)
    k_classes = arr.shape[2]
    log_c = math.log(float(k_classes))
    p_bar = np.mean(arr, axis=0)
    p_bar = np.clip(p_bar, 0.0, 1.0)

    max_prob = np.clip(np.max(p_bar, axis=1), 0.0, 1.0)
    sorted_p = np.sort(p_bar, axis=1)
    margin = np.clip(sorted_p[:, -1] - sorted_p[:, -2], 0.0, 1.0)

    h_bar = _entropy(p_bar)
    neg_entropy = np.clip(1.0 - h_bar / log_c, 0.0, 1.0)

    h_seeds = _entropy(arr)
    mean_h_seeds = np.mean(h_seeds, axis=0)
    js = np.maximum(0.0, h_bar - mean_h_seeds)
    neg_seed_js = np.clip(1.0 - js / log_c, 0.0, 1.0)

    return {
        'max_prob': max_prob,
        'margin': margin,
        'neg_entropy': neg_entropy,
        'neg_seed_js': neg_seed_js,
    }


def _softmax_2d(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


def apply_temperature(p_bar: np.ndarray, temperature: float, *, eps: float = LOG_CLIP_EPS) -> np.ndarray:
    """Apply scalar temperature T > 0 to probability matrix via softmax(log(clip(p_bar, eps, 1)) / T)."""
    if not (_is_finite_num(temperature) and float(temperature) > 0.0):
        raise ValueError(f'temperature must be finite and > 0, got {temperature!r}')
    logits = np.log(np.clip(np.asarray(p_bar, dtype=np.float64), eps, 1.0))
    return _softmax_2d(logits / float(temperature))


def _temp_grad_and_hess(u: float, logits: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """First and second derivatives of mean NLL(u) with respect to u = log(T)."""
    inv_t = math.exp(-u)
    z = logits * inv_t
    q = _softmax_2d(z)
    z_true = z[np.arange(len(y_true)), y_true]
    ez = np.sum(q * z, axis=1)
    ez2 = np.sum(q * (z * z), axis=1)
    var_z = np.maximum(0.0, ez2 - ez * ez)
    grad = float(np.mean(z_true - ez))
    hess = float(np.mean(var_z)) - grad
    return grad, hess


def fit_scalar_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    *,
    u_bounds: tuple[float, float] = TEMP_U_BOUNDS,
    grad_tol: float = TEMP_GRAD_TOL,
    max_iter: int = TEMP_MAX_ITER,
) -> tuple[float, float]:
    """Fit scalar temperature T = exp(u) minimizing mean multiclass NLL on u in [u_lo, u_hi].

    Uses safeguarded 1D Newton-bisection on the unimodal objective L(u) (strictly convex in s = exp(-u)).
    Returns ``(T_opt, grad_at_opt)``.
    """
    logits_arr = np.asarray(logits, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    if logits_arr.ndim != 2 or len(logits_arr) == 0 or len(logits_arr) != len(y_arr):
        raise ValueError('logits and y_true must be non-empty and aligned')

    u_lo, u_hi = float(u_bounds[0]), float(u_bounds[1])
    g_lo, _ = _temp_grad_and_hess(u_lo, logits_arr, y_arr)
    if g_lo >= 0.0:
        return math.exp(u_lo), g_lo
    g_hi, _ = _temp_grad_and_hess(u_hi, logits_arr, y_arr)
    if g_hi <= 0.0:
        return math.exp(u_hi), g_hi

    lo, hi = u_lo, u_hi
    u = 0.0 if (lo < 0.0 < hi) else 0.5 * (lo + hi)
    g = 0.0
    for _ in range(max_iter):
        g, h = _temp_grad_and_hess(u, logits_arr, y_arr)
        if abs(g) <= grad_tol:
            return math.exp(u), g
        if g < 0.0:
            lo = u
        else:
            hi = u
        if hi - lo <= 1e-14:
            u = 0.5 * (lo + hi)
            g, _ = _temp_grad_and_hess(u, logits_arr, y_arr)
            return math.exp(u), g
        if h > 1e-15:
            u_new = u - g / h
            if not (lo < u_new < hi):
                u_new = 0.5 * (lo + hi)
        else:
            u_new = 0.5 * (lo + hi)
        u = u_new
    g, _ = _temp_grad_and_hess(u, logits_arr, y_arr)
    return math.exp(u), g


def fit_temperature_oof(
    p_bar: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    eps: float = LOG_CLIP_EPS,
    u_bounds: tuple[float, float] = TEMP_U_BOUNDS,
    grad_tol: float = TEMP_GRAD_TOL,
) -> dict:
    """Fit scalar temperature T_k strictly on fold != k and apply strictly out-of-fold to fold k."""
    probs = np.asarray(p_bar, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)
    f_arr = np.asarray(folds, dtype=np.int64)
    if not (len(probs) == len(y_arr) == len(f_arr)):
        raise ValueError('p_bar, y_true, and folds must have identical length')

    logits = np.log(np.clip(probs, eps, 1.0))
    p_oof = np.empty_like(probs, dtype=np.float64)
    fold_temps: list[float] = []
    fold_grads: list[float] = []
    for k in range(n_folds):
        tr = f_arr != k
        te = f_arr == k
        t_k, g_k = fit_scalar_temperature(logits[tr], y_arr[tr], u_bounds=u_bounds, grad_tol=grad_tol)
        fold_temps.append(float(t_k))
        fold_grads.append(float(abs(g_k)))
        if np.any(te):
            p_oof[te] = _softmax_2d(logits[te] / t_k)
    return {
        'fold_temperatures': fold_temps,
        'fold_grad_norms': fold_grads,
        'p_oof_scaled': p_oof,
    }


def apply_fold_temperatures(
    p_bar: np.ndarray,
    folds: np.ndarray,
    fold_temperatures: list[float],
    *,
    eps: float = LOG_CLIP_EPS,
) -> np.ndarray:
    """Apply pre-fit per-fold temperatures T_k strictly to rows with fold == k."""
    probs = np.asarray(p_bar, dtype=np.float64)
    f_arr = np.asarray(folds, dtype=np.int64)
    logits = np.log(np.clip(probs, eps, 1.0))
    out = np.empty_like(probs, dtype=np.float64)
    for k, t_k in enumerate(fold_temperatures):
        mask = f_arr == k
        if np.any(mask):
            out[mask] = _softmax_2d(logits[mask] / float(t_k))
    return out


def calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_bins: int = ECE_BINS,
    eps: float = LOG_CLIP_EPS,
) -> dict[str, float]:
    """Compute weighted 10-bin ECE, multiclass NLL (nats), and multiclass Brier score."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    if n == 0 or w_tot <= 0.0:
        return {'ece': float('nan'), 'nll': float('nan'), 'brier': float('nan')}

    y_hat = np.argmax(p, axis=1)
    conf = np.max(p, axis=1)
    correct = (y_hat == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b < n_bins - 1:
            mask = (conf >= lo) & (conf < hi)
        else:
            mask = (conf >= lo) & (conf <= hi)
        w_b = float(np.sum(w[mask]))
        if w_b > 0.0:
            acc_b = float(np.sum(w[mask] * correct[mask])) / w_b
            conf_b = float(np.sum(w[mask] * conf[mask])) / w_b
            ece += (w_b / w_tot) * abs(acc_b - conf_b)

    p_true = np.clip(p[np.arange(n), y], eps, 1.0)
    nll = float(np.sum(w * (-np.log(p_true)))) / w_tot

    row_sq = np.sum(p * p, axis=1) - 2.0 * p[np.arange(n), y] + 1.0
    brier = float(np.sum(w * row_sq)) / w_tot

    return {'ece': float(ece), 'nll': float(nll), 'brier': float(brier)}


def roc_auc_score(
    pred_scores: np.ndarray,
    y_true: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Exact tie-aware weighted Mann-Whitney ROC-AUC (returns nan if single class)."""
    s = np.asarray(pred_scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int8)
    w = np.ones(len(s), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    pos_w = w > 0.0
    if not np.all(pos_w):
        s = s[pos_w]
        y = y[pos_w]
        w = w[pos_w]
    w_pos = float(np.sum(w[y == 1]))
    w_neg = float(np.sum(w[y == 0]))
    if w_pos <= 0.0 or w_neg <= 0.0:
        return float('nan')

    order = np.argsort(s, kind='mergesort')
    s_ord = s[order]
    y_ord = y[order]
    w_ord = w[order]

    # Group boundaries for equal scores
    distinct_end = np.concatenate([s_ord[:-1] != s_ord[1:], [True]])
    end_idx = np.flatnonzero(distinct_end)
    pos_cum = np.cumsum(w_ord * (y_ord == 1))[end_idx]
    neg_cum = np.cumsum(w_ord * (y_ord == 0))[end_idx]

    pos_blk = np.diff(np.concatenate([[0.0], pos_cum]))
    neg_blk = np.diff(np.concatenate([[0.0], neg_cum]))
    neg_before = np.concatenate([[0.0], neg_cum[:-1]])

    concordant = float(np.sum(pos_blk * (neg_before + 0.5 * neg_blk)))
    return float(concordant / (w_pos * w_neg))


def average_precision_score(
    pred_scores: np.ndarray,
    y_true: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> float:
    """Exact tie-aware weighted step-function Average Precision (PR-AUC)."""
    s = np.asarray(pred_scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int8)
    w = np.ones(len(s), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    pos_w = w > 0.0
    if not np.all(pos_w):
        s = s[pos_w]
        y = y[pos_w]
        w = w[pos_w]
    w_pos = float(np.sum(w[y == 1]))
    if w_pos <= 0.0:
        return float('nan')

    order = np.argsort(-s, kind='mergesort')
    s_ord = s[order]
    y_ord = y[order]
    w_ord = w[order]

    distinct_end = np.concatenate([s_ord[:-1] != s_ord[1:], [True]])
    tp_cum = np.cumsum(w_ord * (y_ord == 1))[distinct_end]
    fp_cum = np.cumsum(w_ord * (y_ord == 0))[distinct_end]
    prec = tp_cum / (tp_cum + fp_cum)
    rec = tp_cum / w_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def error_detection_metrics(
    scores: np.ndarray,
    errors: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact tie-aware error_auroc and error_pr_auc using -score for error=1."""
    neg_scores = -np.asarray(scores, dtype=np.float64)
    err = np.asarray(errors, dtype=np.int8)
    return {
        'error_auroc': roc_auc_score(neg_scores, err, weights=weights),
        'error_pr_auc': average_precision_score(neg_scores, err, weights=weights),
    }


def multiclass_kappa(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    *,
    num_classes: int = NUM_ROLES,
    weights: np.ndarray | None = None,
) -> float:
    """Exact weighted multiclass Cohen's kappa."""
    p = np.asarray(y_pred, dtype=np.int64)
    t = np.asarray(y_true, dtype=np.int64)
    w = np.ones(len(p), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    if w_tot <= 0.0:
        return float('nan')
    po = float(np.sum(w[p == t])) / w_tot
    p_hist = np.bincount(p, weights=w, minlength=num_classes) / w_tot
    t_hist = np.bincount(t, weights=w, minlength=num_classes) / w_tot
    pe = float(np.dot(p_hist, t_hist))
    if pe >= 1.0 - 1e-15:
        return float('nan')
    return float((po - pe) / (1.0 - pe))


def _harmonic_table(max_n: int) -> np.ndarray:
    h = np.zeros(max_n + 1, dtype=np.float64)
    if max_n >= 1:
        h[1:] = np.cumsum(1.0 / np.arange(1, max_n + 1, dtype=np.float64))
    return h


def aurc_and_eaurc(
    scores: np.ndarray,
    errors: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    harmonic: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact discrete-N tie-aware AURC, AURC_oracle, and E-AURC = AURC - AURC_oracle.

    Ties are handled via exact expectation over all uniform random tie-break permutations
    within each tied-score block, using precomputed harmonic sums for O(N) weighted evaluation.
    """
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    w = np.ones(len(s), dtype=np.int64) if weights is None else np.asarray(weights, dtype=np.int64)
    pos_w = w > 0
    if not np.all(pos_w):
        s = s[pos_w]
        e = e[pos_w]
        w = w[pos_w]

    w_tot = int(np.sum(w))
    if w_tot <= 0:
        return {'aurc': float('nan'), 'aurc_oracle': float('nan'), 'e_aurc': float('nan')}

    h_tab = harmonic if (harmonic is not None and len(harmonic) > w_tot) else _harmonic_table(w_tot)

    order = np.argsort(-s, kind='mergesort')
    s_ord = s[order]
    w_ord = w[order]
    ew_ord = w_ord.astype(np.float64) * e[order]

    distinct_end = np.concatenate([s_ord[:-1] != s_ord[1:], [True]])
    end_idx = np.flatnonzero(distinct_end)
    w_cum = np.cumsum(w_ord)[end_idx]
    e_cum = np.cumsum(ew_ord)[end_idx]

    w_blk = np.diff(np.concatenate([[0], w_cum]))
    e_blk = np.diff(np.concatenate([[0.0], e_cum]))
    c_prev = np.concatenate([[0], w_cum[:-1]])
    e_prev = np.concatenate([[0.0], e_cum[:-1]])

    rates = e_blk / w_blk.astype(np.float64)
    dh = h_tab[w_cum] - h_tab[c_prev]
    aurc_sum = float(np.sum((e_prev - c_prev.astype(np.float64) * rates) * dh + e_blk))
    aurc = aurc_sum / float(w_tot)

    w_err = int(round(float(e_cum[-1])))
    w_corr = w_tot - w_err
    aurc_oracle = (float(w_err) - float(w_corr) * float(h_tab[w_tot] - h_tab[w_corr])) / float(w_tot)
    e_aurc = max(0.0, aurc - aurc_oracle) if (aurc - aurc_oracle) > -1e-14 else (aurc - aurc_oracle)
    return {
        'aurc': float(aurc),
        'aurc_oracle': float(aurc_oracle),
        'e_aurc': float(e_aurc),
    }


def _fit_g04_10pct_tau(train_scores: np.ndarray, train_errors: np.ndarray, *, target_err: float = G04_TARGET_ERR) -> float:
    """Smallest tau among unique training scores with err(accepted={score >= tau}) <= target_err; +inf if none."""
    s = np.asarray(train_scores, dtype=np.float64)
    e = np.asarray(train_errors, dtype=np.float64)
    if len(s) == 0:
        return float('inf')
    order = np.argsort(-s, kind='mergesort')
    s_ord = s[order]
    e_ord = e[order]
    distinct_end = np.concatenate([s_ord[:-1] != s_ord[1:], [True]])
    end_idx = np.flatnonzero(distinct_end)
    taus_desc = s_ord[end_idx]
    n_cum = (end_idx + 1).astype(np.float64)
    err_cum = np.cumsum(e_ord)[end_idx] / n_cum
    valid = np.flatnonzero(err_cum <= target_err + 1e-15)
    if len(valid) == 0:
        return float('inf')
    # Largest index in descending taus_desc = smallest tau = largest coverage
    return float(taus_desc[valid[-1]])


def _fit_oof_triage_cutoffs(
    cv_scores: np.ndarray,
    cv_errors: np.ndarray,
    cv_folds: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    coverage_grid: tuple[float, ...] = COVERAGE_GRID,
    target_err: float = G04_TARGET_ERR,
) -> dict[str, list[float]]:
    """Fit OOF cutoffs tau_k(cov) and g04_10pct tau_k strictly on cv_folds != k."""
    cutoffs: dict[str, list[float]] = {f'{cov:.2f}': [] for cov in coverage_grid}
    cutoffs['g04_10pct_policy'] = []
    for k in range(n_folds):
        tr = cv_folds != k
        tr_s = cv_scores[tr]
        tr_e = cv_errors[tr]
        for cov in coverage_grid:
            key = f'{cov:.2f}'
            if cov >= 1.0 - 1e-12:
                tau = float('-inf')
            else:
                tau = float(np.quantile(tr_s, 1.0 - cov, method='linear'))
            cutoffs[key].append(tau)
        cutoffs['g04_10pct_policy'].append(_fit_g04_10pct_tau(tr_s, tr_e, target_err=target_err))
    return cutoffs


def _apply_fold_cutoffs(scores: np.ndarray, folds: np.ndarray, fold_taus: list[float]) -> np.ndarray:
    """Return boolean mask of accepted sentences (score >= tau_k) per fold k."""
    accepted = np.zeros(len(scores), dtype=bool)
    for k, tau in enumerate(fold_taus):
        m = folds == k
        if np.any(m):
            accepted[m] = scores[m] >= tau
    return accepted


def _triage_point_metrics(
    accepted: np.ndarray,
    y_hat: np.ndarray,
    y_true: np.ndarray,
    errors: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    num_classes: int = NUM_ROLES,
) -> dict[str, float]:
    w = np.ones(len(y_true), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_tot = float(np.sum(w))
    if w_tot <= 0.0:
        return {
            'realized_coverage': float('nan'),
            'escalation_rate': float('nan'),
            'acc_accepted': float('nan'),
            'err_accepted': float('nan'),
            'kappa_accepted': float('nan'),
            'delta_kappa_selective': float('nan'),
        }
    w_acc = np.where(accepted, w, 0.0)
    w_acc_tot = float(np.sum(w_acc))
    cov = w_acc_tot / w_tot
    esc = 1.0 - cov
    if w_acc_tot <= 0.0:
        return {
            'realized_coverage': float(cov),
            'escalation_rate': float(esc),
            'acc_accepted': float('nan'),
            'err_accepted': float('nan'),
            'kappa_accepted': float('nan'),
            'delta_kappa_selective': float('nan'),
        }
    err_acc = float(np.sum(w_acc * errors)) / w_acc_tot
    acc_acc = 1.0 - err_acc
    k_acc = multiclass_kappa(y_hat, y_true, num_classes=num_classes, weights=w_acc)
    k_all = multiclass_kappa(y_hat, y_true, num_classes=num_classes, weights=w)
    dk = (k_acc - k_all) if (math.isfinite(k_acc) and math.isfinite(k_all)) else float('nan')
    return {
        'realized_coverage': float(cov),
        'escalation_rate': float(esc),
        'acc_accepted': float(acc_acc),
        'err_accepted': float(err_acc),
        'kappa_accepted': float(k_acc),
        'delta_kappa_selective': float(dk),
    }


def _make_doc_bootstrap_weights(docs: list[str], *, draws: int, seed: int) -> tuple[np.ndarray, int]:
    """Generate integer (draws, N) sample-weight matrix for whole-document cluster bootstrap."""
    unique_docs = sorted(set(docs))
    n_docs = len(unique_docs)
    doc_idx = {d: i for i, d in enumerate(unique_docs)}
    col = np.array([doc_idx[d] for d in docs], dtype=np.int64)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_docs, size=(draws, n_docs))
    doc_counts = np.zeros((draws, n_docs), dtype=np.int64)
    for i in range(draws):
        doc_counts[i] = np.bincount(drawn[i], minlength=n_docs)
    return doc_counts[:, col], n_docs


def _summarize_boot(point: float, samples: list[float], *, n_docs: int) -> dict:
    arr = np.asarray(samples, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n_valid = int(len(finite))
    if n_valid > 0:
        lo, hi = np.quantile(finite, [0.025, 0.975], method='linear')
        ci_lo: float | None = float(lo)
        ci_hi: float | None = float(hi)
    else:
        ci_lo = None
        ci_hi = None
    return {
        'figure': float(point) if math.isfinite(point) else None,
        'ci_lo': ci_lo,
        'ci_hi': ci_hi,
        'n_docs': int(n_docs),
        'n_valid_draws': n_valid,
    }


def evaluate_selective_triage(
    scores: np.ndarray,
    y_hat: np.ndarray,
    y_true: np.ndarray,
    folds: np.ndarray,
    cutoffs: dict[str, list[float]],
    boot_weights: np.ndarray,
    n_docs: int,
    *,
    coverage_grid: tuple[float, ...] = COVERAGE_GRID,
    harmonic: np.ndarray | None = None,
) -> tuple[dict, dict]:
    """Evaluate selective triage risk-coverage curve, AURC/E-AURC, and g04_10pct_policy with cluster bootstrap."""
    errors = (y_hat != y_true).astype(np.int8)
    draws = len(boot_weights)
    max_w = int(np.max(np.sum(boot_weights, axis=1))) if draws > 0 else len(y_true)
    h_tab = harmonic if (harmonic is not None and len(harmonic) > max_w) else _harmonic_table(max(max_w, len(y_true)))

    pt_aurc = aurc_and_eaurc(scores, errors, harmonic=h_tab)
    boot_aurc: list[float] = []
    boot_oracle: list[float] = []
    boot_eaurc: list[float] = []
    for d in range(draws):
        r = aurc_and_eaurc(scores, errors, weights=boot_weights[d], harmonic=h_tab)
        boot_aurc.append(r['aurc'])
        boot_oracle.append(r['aurc_oracle'])
        boot_eaurc.append(r['e_aurc'])

    metric_keys = (
        'realized_coverage', 'escalation_rate', 'acc_accepted',
        'err_accepted', 'kappa_accepted', 'delta_kappa_selective',
    )
    curve_out: dict[str, dict] = {}
    raw_boot_by_key: dict[str, dict[str, list[float]]] = {}
    raw_pt_by_key: dict[str, dict[str, float]] = {}

    for key in [*(f'{c:.2f}' for c in coverage_grid), 'g04_10pct_policy']:
        taus = cutoffs[key]
        acc_mask = _apply_fold_cutoffs(scores, folds, taus)
        pt = _triage_point_metrics(acc_mask, y_hat, y_true, errors)
        b_samples: dict[str, list[float]] = {mk: [] for mk in metric_keys}
        for d in range(draws):
            bm = _triage_point_metrics(acc_mask, y_hat, y_true, errors, weights=boot_weights[d])
            for mk in metric_keys:
                b_samples[mk].append(bm[mk])
        entry = {
            'fold_taus': [None if (math.isinf(t) and t < 0) else (None if math.isnan(t) else (float('inf') if math.isinf(t) else float(t))) for t in taus],
            'fold_taus_str': ['-inf' if (math.isinf(t) and t < 0) else ('+inf' if math.isinf(t) else f'{t:.6f}') for t in taus],
            'n_accepted': int(np.sum(acc_mask)),
            'n_total': int(len(acc_mask)),
        }
        # Keep JSON strictly valid (RFC 8259 forbids Infinity/NaN)
        entry['fold_taus'] = [None if not math.isfinite(t) else float(t) for t in taus]
        for mk in metric_keys:
            entry[mk] = _summarize_boot(pt[mk], b_samples[mk], n_docs=n_docs)
        if key == 'g04_10pct_policy':
            g04_out = entry
        else:
            curve_out[key] = entry
        raw_boot_by_key[key] = b_samples
        raw_pt_by_key[key] = pt

    result = {
        'aurc': _summarize_boot(pt_aurc['aurc'], boot_aurc, n_docs=n_docs),
        'aurc_oracle': _summarize_boot(pt_aurc['aurc_oracle'], boot_oracle, n_docs=n_docs),
        'e_aurc': _summarize_boot(pt_aurc['e_aurc'], boot_eaurc, n_docs=n_docs),
        'coverage_curve': curve_out,
        'g04_10pct_policy': g04_out,
    }
    raw_cache = {
        'pt_aurc': pt_aurc['aurc'],
        'boot_aurc': boot_aurc,
        'pt_by_key': raw_pt_by_key,
        'boot_by_key': raw_boot_by_key,
    }
    return result, raw_cache


def evaluate_verdicts(
    *,
    mv76_cv_error_auroc_ci_lo: float | None,
    mv76_ext_error_auroc: float | None,
    mv76_cv_delta_nll_ci_lo: float | None,
    mv76_cv_delta_nll_ci_hi: float | None,
    mv76_ext_delta_nll: float | None,
    mv76_cv_delta_kappa_70_ci_lo: float | None,
    mv76_cv_delta_kappa_70_ci_hi: float | None,
    mv76_ext_delta_kappa_70: float | None,
    mv76_ext_err_70: float | None,
    mv76_ext_err_all: float | None,
    mv76_alt_scorer_deltas: dict[str, tuple[float | None, float | None]],
) -> dict[str, str]:
    """Apply exhaustive pre-registered MV-89 verdicts across all 4 axes."""
    def _gt(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) > bar

    def _ge(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) >= bar

    def _lt(v: float | None, bar: float) -> bool:
        return _is_finite_num(v) and float(v) < bar

    # 1. error_detection_verdict
    if _ge(mv76_cv_error_auroc_ci_lo, 0.75) and _ge(mv76_ext_error_auroc, 0.75):
        err_verdict = 'confidence_flags_disagreements_strongly'
    elif _gt(mv76_cv_error_auroc_ci_lo, 0.60) and _gt(mv76_ext_error_auroc, 0.60):
        err_verdict = 'confidence_flags_disagreements_moderately'
    else:
        err_verdict = 'confidence_weak_or_uninformative'

    # 2. temp_scaling_verdict
    if _lt(mv76_cv_delta_nll_ci_hi, 0.0) and _lt(mv76_ext_delta_nll, 0.0):
        temp_verdict = 'temp_scaling_improves_calibration'
    elif _gt(mv76_cv_delta_nll_ci_lo, 0.0):
        temp_verdict = 'temp_scaling_hurts_calibration'
    else:
        temp_verdict = 'temp_scaling_neutral_or_mixed'

    # 3. selective_triage_verdict
    ext_err_improves = (
        _is_finite_num(mv76_ext_err_70)
        and _is_finite_num(mv76_ext_err_all)
        and float(mv76_ext_err_70) < float(mv76_ext_err_all)
    )
    ext_err_fails = (
        _is_finite_num(mv76_ext_err_70)
        and _is_finite_num(mv76_ext_err_all)
        and float(mv76_ext_err_70) >= float(mv76_ext_err_all)
    )
    if _gt(mv76_cv_delta_kappa_70_ci_lo, 0.0) and _gt(mv76_ext_delta_kappa_70, 0.0) and ext_err_improves:
        triage_verdict = 'triage_lifts_accepted_quality_externally'
    elif _lt(mv76_cv_delta_kappa_70_ci_hi, 0.0) or ext_err_fails:
        triage_verdict = 'triage_hurts_or_fails_externally'
    else:
        triage_verdict = 'triage_marginal_or_mixed'

    # 4. scorer_comparison_verdict
    alt_beats = False
    for sc in ALT_SCORERS:
        cv_lo, ext_delta = mv76_alt_scorer_deltas.get(sc, (None, None))
        if _gt(cv_lo, 0.0) and _gt(ext_delta, 0.0):
            alt_beats = True
            break
    scorer_verdict = 'alternative_beats_max_prob' if alt_beats else 'max_prob_matches_or_beats_alternatives'

    return {
        'error_detection_verdict': err_verdict,
        'temp_scaling_verdict': temp_verdict,
        'selective_triage_verdict': triage_verdict,
        'scorer_comparison_verdict': scorer_verdict,
    }


# --- Step 2 data loaders & runner (NEVER called in Step 1) --------------------------------------------------------

def _load_role_records(
    sections_path: Path,
    table_path: Path,
    *,
    fold_key: str,
    role_classes: list[str],
    source_kind: str,
) -> tuple[list[dict], dict[tuple[str, str], int]]:
    """Load sentence records with agreed teacher role index (or None on LLM disagreement)."""
    sec_para_lens, sec_order = _read_structural_sections(sections_path, f'{source_kind}/sections_compat.jsonl')
    sec_starts: dict[tuple[str, str], int] = {}
    cursor = 0
    for key in sec_order:
        sec_starts[key] = cursor
        cursor += sum(sec_para_lens[key])

    r2i = {r: i for i, r in enumerate(role_classes)}
    records: list[dict] = []
    with Path(table_path).open('r', encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj['doc']
            sec = obj['section']
            sent = int(obj['sentence'])
            fold = int(obj[fold_key])
            if source_kind == 'mv82':
                if 'agreed_role' in obj:
                    agreed_r = obj['agreed_role']
                else:
                    rc = obj.get('role') or {}
                    agreed_r = rc.get('A') if (rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
                y_true = r2i[agreed_r] if agreed_r in r2i else None
            else:
                is_eval = (obj.get('use', 'main') == 'main' and obj.get('counts', True) is True)
                rc = obj.get('role') or {}
                agreed_r = rc.get('A') if (is_eval and rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
                y_true = r2i[agreed_r] if agreed_r in r2i else None

            records.append({
                'doc': doc,
                'section': sec,
                'sentence': sent,
                'fold': fold,
                'y_true': y_true,
            })
    return records, sec_starts


def _load_role_seed_probs(
    npz_path: Path,
    *,
    expected_rows: int,
    eval_indices: list[int] | None = None,
    label: str,
) -> np.ndarray:
    """Load shared__role (K=3, N, 9) float64 probabilities and validate shape, finiteness, and row sums."""
    with np.load(npz_path) as npz:
        if 'shared__role' not in npz:
            raise SystemExit(f'refused: {label} missing shared__role array')
        role_arr = np.asarray(npz['shared__role'], dtype=np.float64)
    if role_arr.ndim != 3 or role_arr.shape[0] != NUM_SEEDS or role_arr.shape[2] != NUM_ROLES:
        raise SystemExit(f'refused: {label} shared__role unexpected shape {role_arr.shape}')
    use_slice = eval_indices is not None and role_arr.shape[1] != expected_rows
    if use_slice:
        if max(eval_indices, default=-1) >= role_arr.shape[1]:
            raise SystemExit(f'refused: {label} shared__role length {role_arr.shape[1]} too small for eval_indices')
        role_arr = role_arr[:, eval_indices, :]
    elif role_arr.shape[1] != expected_rows:
        raise SystemExit(f'refused: {label} shared__role length {role_arr.shape[1]} != expected {expected_rows}')
    try:
        return _validate_seed_probs(role_arr)
    except ValueError as exc:
        raise SystemExit(f'refused: {label} invalid probabilities: {exc}') from exc


def _evaluate_split_for_model(
    p_seeds_all: np.ndarray,
    records: list[dict],
    *,
    fold_temperatures: list[float],
    fold_grad_norms: list[float],
    cutoffs_by_scorer: dict[str, dict[str, list[float]]],
    boot_w_agreed: np.ndarray,
    n_docs_agreed: int,
    boot_w_all: np.ndarray,
    n_docs_all: int,
    harmonic: np.ndarray,
) -> tuple[dict, dict]:
    """Evaluate calibration, error detection, selective triage, and LLM disagreement on one split."""
    scores_all = compute_confidence_scores(p_seeds_all)
    p_bar_all = np.mean(p_seeds_all, axis=0)
    folds_all = np.array([r['fold'] for r in records], dtype=np.int64)
    agreed_mask = np.array([r['y_true'] is not None for r in records], dtype=bool)
    llm_disagree = (~agreed_mask).astype(np.int8)

    y_true = np.array([r['y_true'] for r in records if r['y_true'] is not None], dtype=np.int64)
    folds_ag = folds_all[agreed_mask]
    p_bar_ag = p_bar_all[agreed_mask]
    y_hat_ag = np.argmax(p_bar_ag, axis=1)
    errors_ag = (y_hat_ag != y_true).astype(np.int8)
    scores_ag = {sc: scores_all[sc][agreed_mask] for sc in SCORERS}

    # 1. Temperature scaling (OOF)
    p_scaled_ag = apply_fold_temperatures(p_bar_ag, folds_ag, fold_temperatures)
    pt_raw = calibration_metrics(p_bar_ag, y_true)
    pt_scl = calibration_metrics(p_scaled_ag, y_true)
    draws = len(boot_w_agreed)
    cal_keys = ('ece', 'nll', 'brier')
    b_raw: dict[str, list[float]] = {k: [] for k in cal_keys}
    b_scl: dict[str, list[float]] = {k: [] for k in cal_keys}
    b_del: dict[str, list[float]] = {k: [] for k in cal_keys}
    for d in range(draws):
        w = boot_w_agreed[d]
        mr = calibration_metrics(p_bar_ag, y_true, weights=w)
        ms = calibration_metrics(p_scaled_ag, y_true, weights=w)
        for k in cal_keys:
            b_raw[k].append(mr[k])
            b_scl[k].append(ms[k])
            b_del[k].append(ms[k] - mr[k])

    temp_out = {
        'fold_temperatures': [float(t) for t in fold_temperatures],
        'fold_grad_norms': [float(g) for g in fold_grad_norms],
        'raw': {k: _summarize_boot(pt_raw[k], b_raw[k], n_docs=n_docs_agreed) for k in cal_keys},
        'oof_temp_scaled': {k: _summarize_boot(pt_scl[k], b_scl[k], n_docs=n_docs_agreed) for k in cal_keys},
        'delta': {
            k: _summarize_boot(pt_scl[k] - pt_raw[k], b_del[k], n_docs=n_docs_agreed) for k in cal_keys
        },
    }

    # 2. Error detection across all 4 scorers + paired delta_auroc vs max_prob
    err_det_out: dict[str, dict] = {}
    auroc_pt: dict[str, float] = {}
    auroc_boot: dict[str, list[float]] = {}
    for sc in SCORERS:
        pt_ed = error_detection_metrics(scores_ag[sc], errors_ag)
        b_auc: list[float] = []
        b_pr: list[float] = []
        for d in range(draws):
            be = error_detection_metrics(scores_ag[sc], errors_ag, weights=boot_w_agreed[d])
            b_auc.append(be['error_auroc'])
            b_pr.append(be['error_pr_auc'])
        auroc_pt[sc] = pt_ed['error_auroc']
        auroc_boot[sc] = b_auc
        err_det_out[sc] = {
            'error_auroc': _summarize_boot(pt_ed['error_auroc'], b_auc, n_docs=n_docs_agreed),
            'error_pr_auc': _summarize_boot(pt_ed['error_pr_auc'], b_pr, n_docs=n_docs_agreed),
        }
    for sc in ALT_SCORERS:
        pt_d = auroc_pt[sc] - auroc_pt['max_prob']
        b_d = [a - b for a, b in zip(auroc_boot[sc], auroc_boot['max_prob'])]
        err_det_out[sc]['delta_auroc_vs_max_prob'] = _summarize_boot(pt_d, b_d, n_docs=n_docs_agreed)

    # 3. Selective triage across all 4 scorers
    triage_out: dict[str, dict] = {}
    triage_raw_mp: dict = {}
    for sc in SCORERS:
        st_res, st_raw = evaluate_selective_triage(
            scores_ag[sc],
            y_hat_ag,
            y_true,
            folds_ag,
            cutoffs_by_scorer[sc],
            boot_w_agreed,
            n_docs_agreed,
            harmonic=harmonic,
        )
        triage_out[sc] = st_res
        if sc == 'max_prob':
            triage_raw_mp = st_raw

    # 4. Secondary diagnostic: LLM disagreement triage on ALL eval sentences
    llm_dis_out: dict[str, dict] = {}
    draws_all = len(boot_w_all)
    for sc in SCORERS:
        pt_ld = error_detection_metrics(scores_all[sc], llm_disagree)
        b_auc_ld: list[float] = []
        b_pr_ld: list[float] = []
        for d in range(draws_all):
            be = error_detection_metrics(scores_all[sc], llm_disagree, weights=boot_w_all[d])
            b_auc_ld.append(be['error_auroc'])
            b_pr_ld.append(be['error_pr_auc'])
        llm_dis_out[sc] = {
            'llm_disagreement_auroc': _summarize_boot(pt_ld['error_auroc'], b_auc_ld, n_docs=n_docs_all),
            'llm_disagreement_pr_auc': _summarize_boot(pt_ld['error_pr_auc'], b_pr_ld, n_docs=n_docs_all),
        }

    split_out = {
        'counts': {
            'total_eval_sentences': int(len(records)),
            'agreed_role_sentences': int(np.sum(agreed_mask)),
            'llm_disagreement_sentences': int(np.sum(llm_disagree)),
            'fast_vs_slow_errors': int(np.sum(errors_ag)),
            'overall_error_rate': float(np.mean(errors_ag)),
            'overall_accuracy': float(1.0 - np.mean(errors_ag)),
            'overall_kappa': float(multiclass_kappa(y_hat_ag, y_true)),
        },
        'temperature_scaling': temp_out,
        'error_detection': err_det_out,
        'selective_triage': triage_out,
        'llm_disagreement_triage': llm_dis_out,
    }
    paired_cache = {
        'error_auroc': (auroc_pt['max_prob'], auroc_boot['max_prob']),
        'ece_scaled': (pt_scl['ece'], b_scl['ece']),
        'nll_scaled': (pt_scl['nll'], b_scl['nll']),
        'aurc': (triage_raw_mp['pt_aurc'], triage_raw_mp['boot_aurc']),
        'err_accepted@0.70': (triage_raw_mp['pt_by_key']['0.70']['err_accepted'], triage_raw_mp['boot_by_key']['0.70']['err_accepted']),
        'kappa_accepted@0.70': (triage_raw_mp['pt_by_key']['0.70']['kappa_accepted'], triage_raw_mp['boot_by_key']['0.70']['kappa_accepted']),
        'err_accepted@0.80': (triage_raw_mp['pt_by_key']['0.80']['err_accepted'], triage_raw_mp['boot_by_key']['0.80']['err_accepted']),
        'kappa_accepted@0.80': (triage_raw_mp['pt_by_key']['0.80']['kappa_accepted'], triage_raw_mp['boot_by_key']['0.80']['kappa_accepted']),
    }
    return split_out, paired_cache


def _paired_diff_summary(cache_a: dict, cache_b: dict, *, n_docs: int) -> dict:
    """Compute paired (cache_a - cache_b) summaries across all tracked backbone comparison metrics."""
    out: dict[str, dict] = {}
    for key in cache_a:
        pt_a, boot_a = cache_a[key]
        pt_b, boot_b = cache_b[key]
        pt_d = (pt_a - pt_b) if (math.isfinite(pt_a) and math.isfinite(pt_b)) else float('nan')
        boot_d = [
            (a - b) if (math.isfinite(a) and math.isfinite(b)) else float('nan')
            for a, b in zip(boot_a, boot_b)
        ]
        out[key] = _summarize_boot(pt_d, boot_d, n_docs=n_docs)
    return out


def run(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv82_dir: Path = MV82_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Execute MV-89 Step 2 (ONLY after Step 1 passes D-034 review & merges to main)."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv82_dir=mv82_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    role_classes = vf['role_classes']

    cv_records, cv_sec_starts = _load_role_records(
        Path(mv75_dir) / 'sections_compat.jsonl',
        Path(mv75_dir) / 'table_compat.jsonl',
        fold_key='fold',
        role_classes=role_classes,
        source_kind='mv75',
    )
    ext_records, ext_sec_starts = _load_role_records(
        Path(mv82_dir) / 'sections_compat.jsonl',
        Path(mv82_dir) / 'table_compat.jsonl',
        fold_key='mv75_fold',
        role_classes=role_classes,
        source_kind='mv82',
    )

    cv_eval_indices = [cv_sec_starts[(r['doc'], r['section'])] + r['sentence'] for r in cv_records]
    ext_eval_indices = [ext_sec_starts[(r['doc'], r['section'])] + r['sentence'] for r in ext_records]

    probs_cv = {
        'mv75': _load_role_seed_probs(
            Path(mv75_dir) / 'predictions.npz',
            expected_rows=len(cv_records),
            eval_indices=cv_eval_indices,
            label='mv75/predictions.npz',
        ),
        'mv76': _load_role_seed_probs(
            Path(mv76_dir) / 'predictions.npz',
            expected_rows=len(cv_records),
            eval_indices=cv_eval_indices,
            label='mv76/predictions.npz',
        ),
    }
    probs_ext = {
        'mv75': _load_role_seed_probs(
            Path(mv82_dir) / 'mv75_predictions.npz',
            expected_rows=len(ext_records),
            eval_indices=ext_eval_indices,
            label='mv82/mv75_predictions.npz',
        ),
        'mv76': _load_role_seed_probs(
            Path(mv82_dir) / 'mv76_predictions.npz',
            expected_rows=len(ext_records),
            eval_indices=ext_eval_indices,
            label='mv82/mv76_predictions.npz',
        ),
    }

    # Shared document-cluster bootstrap weight matrices (exact pairing across MV-75 and MV-76)
    cv_docs_all = [r['doc'] for r in cv_records]
    cv_docs_ag = [r['doc'] for r in cv_records if r['y_true'] is not None]
    ext_docs_all = [r['doc'] for r in ext_records]
    ext_docs_ag = [r['doc'] for r in ext_records if r['y_true'] is not None]

    cv_boot_all, cv_n_docs_all = _make_doc_bootstrap_weights(cv_docs_all, draws=bootstrap_draws, seed=MV75_BOOT_SEED)
    cv_boot_ag, cv_n_docs_ag = _make_doc_bootstrap_weights(cv_docs_ag, draws=bootstrap_draws, seed=MV75_BOOT_SEED)
    ext_boot_all, ext_n_docs_all = _make_doc_bootstrap_weights(ext_docs_all, draws=bootstrap_draws, seed=MV82_BOOT_SEED)
    ext_boot_ag, ext_n_docs_ag = _make_doc_bootstrap_weights(ext_docs_ag, draws=bootstrap_draws, seed=MV82_BOOT_SEED)

    max_w = max(
        int(np.max(np.sum(cv_boot_ag, axis=1))) if bootstrap_draws > 0 else len(cv_docs_ag),
        int(np.max(np.sum(ext_boot_ag, axis=1))) if bootstrap_draws > 0 else len(ext_docs_ag),
        len(cv_docs_ag),
        len(ext_docs_ag),
    )
    h_tab = _harmonic_table(max_w)

    cv_ag_mask = np.array([r['y_true'] is not None for r in cv_records], dtype=bool)
    cv_y_ag = np.array([r['y_true'] for r in cv_records if r['y_true'] is not None], dtype=np.int64)
    cv_folds_ag = np.array([r['fold'] for r in cv_records if r['y_true'] is not None], dtype=np.int64)

    models_out: dict[str, dict] = {}
    caches_cv: dict[str, dict] = {}
    caches_ext: dict[str, dict] = {}

    for m_key in ('mv75', 'mv76'):
        p_cv_seeds = probs_cv[m_key]
        p_ext_seeds = probs_ext[m_key]
        p_cv_bar_ag = np.mean(p_cv_seeds, axis=0)[cv_ag_mask]
        y_cv_hat_ag = np.argmax(p_cv_bar_ag, axis=1)
        err_cv_ag = (y_cv_hat_ag != cv_y_ag).astype(np.int8)

        # Fit OOF temperatures & OOF triage cutoffs strictly on CV training folds != k
        temp_fit = fit_temperature_oof(p_cv_bar_ag, cv_y_ag, cv_folds_ag, n_folds=N_FOLDS)
        cv_scores_all = compute_confidence_scores(p_cv_seeds)
        cutoffs_by_scorer = {
            sc: _fit_oof_triage_cutoffs(cv_scores_all[sc][cv_ag_mask], err_cv_ag, cv_folds_ag, n_folds=N_FOLDS)
            for sc in SCORERS
        }

        cv_res, cv_cache = _evaluate_split_for_model(
            p_cv_seeds,
            cv_records,
            fold_temperatures=temp_fit['fold_temperatures'],
            fold_grad_norms=temp_fit['fold_grad_norms'],
            cutoffs_by_scorer=cutoffs_by_scorer,
            boot_w_agreed=cv_boot_ag,
            n_docs_agreed=cv_n_docs_ag,
            boot_w_all=cv_boot_all,
            n_docs_all=cv_n_docs_all,
            harmonic=h_tab,
        )
        ext_res, ext_cache = _evaluate_split_for_model(
            p_ext_seeds,
            ext_records,
            fold_temperatures=temp_fit['fold_temperatures'],
            fold_grad_norms=temp_fit['fold_grad_norms'],
            cutoffs_by_scorer=cutoffs_by_scorer,
            boot_w_agreed=ext_boot_ag,
            n_docs_agreed=ext_n_docs_ag,
            boot_w_all=ext_boot_all,
            n_docs_all=ext_n_docs_all,
            harmonic=h_tab,
        )
        models_out[m_key] = {'cv': cv_res, 'external': ext_res}
        caches_cv[m_key] = cv_cache
        caches_ext[m_key] = ext_cache

    paired_out = {
        'cv': _paired_diff_summary(caches_cv['mv76'], caches_cv['mv75'], n_docs=cv_n_docs_ag),
        'external': _paired_diff_summary(caches_ext['mv76'], caches_ext['mv75'], n_docs=ext_n_docs_ag),
    }

    mv76_cv = models_out['mv76']['cv']
    mv76_ext = models_out['mv76']['external']
    alt_deltas = {
        sc: (
            mv76_cv['error_detection'][sc]['delta_auroc_vs_max_prob']['ci_lo'],
            mv76_ext['error_detection'][sc]['delta_auroc_vs_max_prob']['figure'],
        )
        for sc in ALT_SCORERS
    }
    verdicts = evaluate_verdicts(
        mv76_cv_error_auroc_ci_lo=mv76_cv['error_detection']['max_prob']['error_auroc']['ci_lo'],
        mv76_ext_error_auroc=mv76_ext['error_detection']['max_prob']['error_auroc']['figure'],
        mv76_cv_delta_nll_ci_lo=mv76_cv['temperature_scaling']['delta']['nll']['ci_lo'],
        mv76_cv_delta_nll_ci_hi=mv76_cv['temperature_scaling']['delta']['nll']['ci_hi'],
        mv76_ext_delta_nll=mv76_ext['temperature_scaling']['delta']['nll']['figure'],
        mv76_cv_delta_kappa_70_ci_lo=mv76_cv['selective_triage']['max_prob']['coverage_curve']['0.70']['delta_kappa_selective']['ci_lo'],
        mv76_cv_delta_kappa_70_ci_hi=mv76_cv['selective_triage']['max_prob']['coverage_curve']['0.70']['delta_kappa_selective']['ci_hi'],
        mv76_ext_delta_kappa_70=mv76_ext['selective_triage']['max_prob']['coverage_curve']['0.70']['delta_kappa_selective']['figure'],
        mv76_ext_err_70=mv76_ext['selective_triage']['max_prob']['coverage_curve']['0.70']['err_accepted']['figure'],
        mv76_ext_err_all=mv76_ext['counts']['overall_error_rate'],
        mv76_alt_scorer_deltas=alt_deltas,
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_g04_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'record_sha256': vf['record_sha256'],
        'code_sha256': _code_hashes(),
        'upstream_sha256': vf['freeze']['upstream_sha256'],
        'bootstrap_draws': int(bootstrap_draws),
        'seeds': _seeds_dict(),
        'models': models_out,
        'paired_mv76_minus_mv75': paired_out,
        'verdicts': verdicts,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results)
    results['results_sha256'] = mtm._sha256_file(res_path)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='MV-89: D-112 v3 G-04.4/LY-03 confidence calibration & selective-triage discovery')
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=OUT)
        sp.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
        sp.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
        sp.add_argument('--mv78-dir', type=Path, default=MV78_DIR)
        sp.add_argument('--mv82-dir', type=Path, default=MV82_DIR)
        sp.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
        sp.add_argument('--record', type=Path, default=RECORD)
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == 'freeze':
        res = freeze(
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv33_dir=args.mv33_dir,
            out=args.out,
            record_path=args.record,
        )
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(
            out=args.out,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv33_dir=args.mv33_dir,
            record_path=args.record,
        )
        res = {k: v for k, v in res.items() if k != 'freeze'}
    else:
        res = run(
            out=args.out,
            mv75_dir=args.mv75_dir,
            mv76_dir=args.mv76_dir,
            mv78_dir=args.mv78_dir,
            mv82_dir=args.mv82_dir,
            mv33_dir=args.mv33_dir,
            record_path=args.record,
            bootstrap_draws=args.bootstrap_draws,
        )
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
