"""MV-85: D-112 v3 Stage-1 Paragraph Move Cohesion & Planted Cross-Paragraph Misplacement Discovery (G-05 precursor).

Tests whether D-112 v3 sentence roles and 9 epistemic/rhetorical marks carry genuine paragraph-level
cohesion and planted cross-paragraph misplacement signal across 6,037 zero-overlap sentences
(``MV-75`` 3x bank + ``MV-78``/``MV-82`` unseen external validation), whether the 9 marks add
placement signal beyond role alone, AND whether ``MV-76`` (``ModernBERT-large``) transfers zero-shot
to placement on unseen ``MV-78`` sections with soft probabilities outperforming hard argmax labels.

Strictly LLM-built/provisional (D-110, D-112, D-034, D-039) — NOT a ``G-05`` pass, NOT MV-46's
final operator-edited scheme, carries zero expert/operator judgment, and decides nothing for
MV-33, MV-43, MV-44, or MV-46. Pure CPU, $0.00 USD cloud spend, 0 GPU fits, 0 LLM requests.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/overlap/paragraph-count
integrity. They NEVER inspect or summarize any real-data role labels, mark labels, role/mark
frequencies, paragraph label homogeneity, or prediction probabilities, and NEVER call ``numpy.load``
on ``predictions.npz`` or ``mv76_predictions.npz``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv85-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_placement_discovery freeze --out /work/embed-write/output/moves/mv85-r313
    python -m experiments.d112_placement_discovery verify-freeze --out /work/embed-write/output/moves/mv85-r313
    python -m experiments.d112_placement_discovery run --out /work/embed-write/output/moves/mv85-r313

Memory: O(N) streaming over 6,037 sentences across 340 sections (24 docs), <50 MB RAM.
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

ROW = 'MV-85'
GATE = 'd112_placement_discovery'
DECISION = 'D-112'
VERSION = 'd112-placement-discovery-v1'

MV75_DIR = Path('/work/embed-write/output/moves/mv75-r313')
MV76_DIR = Path('/work/embed-write/output/moves/mv76-r313')
MV78_DIR = Path('/work/embed-write/output/moves/mv78-r313')
MV82_DIR = Path('/work/embed-write/output/moves/mv82-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
OUT = Path('/work/embed-write/output/moves/mv85-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = 9
NUM_MARKS = 9
N_FOLDS = 5
LAPLACE_ALPHA = 1.0
MARK_BETA_ALPHA = 1.0
BOOTSTRAP_DRAWS = 2000
TIE_ATOL = 1e-12
MIN_PARA_SENTS = 2
MIN_ELIGIBLE_PARAS = 2

MV75_BOOT_SEED = 85100
MV78_BOOT_SEED = 85200
INTRUDER_TEACHER_SEED = 85300
INTRUDER_TEACHER_BOOT_SEED = 85301
INTRUDER_STUDENT_SEED = 85302
INTRUDER_STUDENT_BOOT_SEED = 85303

MV75_SHA256 = {
    'sections_compat.jsonl': '770c8809361dec0b38c2f75be9e865bdf015732dd706fb6576ca6a790c745935',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
    'plan.json': 'f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e',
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
    'Strictly LLM-built/provisional Stage-1 D-112 v3 paragraph move cohesion and planted '
    'cross-paragraph misplacement discovery (G-05 placement precursor) on D-023-audited MV-75 '
    '(3,633 sents, PR #1514), MV-76 (ModernBERT-large, PR #1517), MV-78 (2,404 unseen sents, '
    'PR #1527), and MV-82 (zero-shot external validation, PR #1529; D-110, D-112, D-034, D-039). '
    'NOT a G-05 pass and NOT MV-46 final operator-edited scheme; carries zero expert/operator '
    'judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-85 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'placement_signal_verdict': {
        'target': 'Teacher agreed roles (role_loo primary metrics)',
        'paragraph_move_cohesion_holds': (
            'mv75_home_pair_ci_lo > 0.55 AND mv78_home_pair_acc > 0.55 '
            'AND mv78_home_pair_ci_lo > 0.50 AND mv75_delta_same_para_ci_lo > 0.05 '
            'AND mv78_delta_same_para_ci_lo > 0.0'
        ),
        'weak_or_partial_cohesion': (
            'not paragraph_move_cohesion_holds AND '
            '(mv75_home_pair_ci_lo > 0.50 OR mv75_delta_same_para_ci_lo > 0.0)'
        ),
        'no_paragraph_placement_signal': 'otherwise',
    },
    'marks_placement_value_verdict': {
        'target': 'Teacher role_plus_marks_loo minus role_loo home_pair_acc (paired doc-cluster bootstrap)',
        'marks_improve_placement': (
            'mv75_marks_minus_role_ci_lo > 0.0 AND mv78_marks_minus_role_delta > 0.0'
        ),
        'marks_neutral_or_mixed': (
            'not marks_improve_placement AND '
            'mv75_marks_minus_role_ci_hi >= 0.0 AND mv78_marks_minus_role_ci_hi >= 0.0'
        ),
        'marks_hurt_placement': 'otherwise',
    },
    'student_placement_transfer_verdict': {
        'target': 'MV-76 zero-shot on unseen MV-78 (all_student_eligible primary; role_plus_marks_loo)',
        'student_soft_transfers_and_beats_hard': (
            'mv78_student_soft_home_pair_ci_lo > 0.55 AND mv78_soft_minus_hard_ci_lo > 0.0'
        ),
        'student_transfers_placement': (
            'not student_soft_transfers_and_beats_hard AND '
            '(mv78_student_soft_home_pair_ci_lo > 0.55 OR mv78_student_hard_home_pair_ci_lo > 0.55)'
        ),
        'student_weak_or_fails_placement': 'otherwise',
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
    """Extract exact 9-class role vocabulary from plan.json (supports roles and heads.role.classes)."""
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


def _extract_mark_names(plan_doc: dict, label: str) -> list[str]:
    """Extract exact 9 binary mark head names in canonical order from plan.json."""
    marks = plan_doc.get('marks')
    heads_marks = (plan_doc.get('heads') or {}).get('marks')
    if isinstance(heads_marks, dict):
        heads_marks = list(heads_marks.keys())
    if marks is None and heads_marks is None:
        raise SystemExit(f'refused: {label}/plan.json missing marks')
    if marks is not None and heads_marks is not None and list(marks) != list(heads_marks):
        raise SystemExit(f'refused: {label}/plan.json marks and heads.marks disagree')
    names = list(marks if marks is not None else heads_marks)
    if (
        len(names) != NUM_MARKS
        or not all(isinstance(m, str) and m.strip() for m in names)
        or len(set(names)) != NUM_MARKS
    ):
        raise SystemExit(
            f'refused: {label}/plan.json marks must have exact length {NUM_MARKS} with distinct names'
        )
    active = plan_doc.get('active_heads')
    if active is not None:
        expected_active = ['role', *names]
        if list(active) != expected_active:
            raise SystemExit(
                f'refused: {label}/plan.json active_heads does not match ["role", *marks]'
            )
    return names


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
    """Read ONLY structural index/fold/paragraph metadata from table_compat.jsonl (NEVER touches role/marks)."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {label} is missing')

    seen_keys: set[tuple[str, str, int]] = set()
    rows_by_sec: dict[tuple[str, str], list[int]] = {}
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
            total_s = sum(sec_para_lens[sec_key])
            if sent >= total_s:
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
            rows_by_sec.setdefault(sec_key, []).append(sent)
            n_rows += 1

    if n_rows == 0:
        raise SystemExit(f'refused: {label} is empty')

    raw_multi_para_secs = 0
    raw_elig_paras = 0
    raw_elig_sents = 0
    for sec_key, idxs in rows_by_sec.items():
        para_lens = sec_para_lens[sec_key]
        sent_to_para: list[int] = []
        for p_i, plen in enumerate(para_lens):
            sent_to_para.extend([p_i] * plen)
        para_counts: dict[int, int] = {}
        for s_idx in idxs:
            p_i = sent_to_para[s_idx]
            para_counts[p_i] = para_counts.get(p_i, 0) + 1
        elig_paras = [cnt for cnt in para_counts.values() if cnt >= MIN_PARA_SENTS]
        if len(elig_paras) >= MIN_ELIGIBLE_PARAS:
            raw_multi_para_secs += 1
            raw_elig_paras += len(elig_paras)
            raw_elig_sents += sum(elig_paras)

    total_ctx_sents = sum(sum(v) for v in sec_para_lens.values())
    counts = {
        'docs': len(fold_of_doc),
        'sections': len(rows_by_sec),
        'sentences': n_rows,
        'total_context_sentences': total_ctx_sents,
        'raw_multi_para_sections_ge2_paras_ge2_sents': raw_multi_para_secs,
        'raw_eligible_paragraphs': raw_elig_paras,
        'raw_eligible_sentences': raw_elig_sents,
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
    """Verify pinned upstream files, zero overlap, 9/9 fold alignment, vocabularies, and structural counts ONLY."""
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

    # Verify plan.json & metadata hash links (ZERO np.load, ZERO label reads)
    p75 = mtm._load_json(mv75_dir / 'plan.json', 'mv75/plan.json')
    p76 = mtm._load_json(mv76_dir / 'plan.json', 'mv76/plan.json')
    pred76 = mtm._load_json(mv76_dir / 'predictions.json', 'mv76/predictions.json')
    frz78 = mtm._load_json(mv78_dir / 'freeze.json', 'mv78/freeze.json')
    sm82 = mtm._load_json(mv82_dir / 'score_meta.json', 'mv82/score_meta.json')

    roles75 = _extract_role_classes(p75, 'mv75')
    roles76 = _extract_role_classes(p76, 'mv76')
    if roles75 != roles76:
        raise SystemExit('refused: mv75 and mv76 role classes differ')

    marks75 = _extract_mark_names(p75, 'mv75')
    marks76 = _extract_mark_names(p76, 'mv76')
    if marks75 != marks76:
        raise SystemExit('refused: mv75 and mv76 mark names differ')

    if p75.get('folds') != N_FOLDS or p76.get('folds') != N_FOLDS:
        raise SystemExit(f'refused: mv75/mv76 plan.json must have folds == {N_FOLDS}')
    if (p75.get('files_sha256') or {}).get('table') != upstream_sha256['mv75']['table_compat.jsonl']:
        raise SystemExit('refused: mv75/plan.json table sha256 mismatch')
    if (p75.get('files_sha256') or {}).get('sections') != upstream_sha256['mv75']['sections_compat.jsonl']:
        raise SystemExit('refused: mv75/plan.json sections sha256 mismatch')

    if pred76.get('complete') is not True or pred76.get('short') or pred76.get('nonfinite'):
        raise SystemExit('refused: mv76/predictions.json is incomplete or has short/nonfinite entries')
    if pred76.get('plan_sha256') != upstream_sha256['mv76']['plan.json']:
        raise SystemExit('refused: mv76/predictions.json plan_sha256 mismatch')
    if pred76.get('predictions_sha256') != upstream_sha256['mv76']['predictions.npz']:
        raise SystemExit('refused: mv76/predictions.json predictions_sha256 mismatch')

    if sm82.get('complete') is not True:
        raise SystemExit('refused: mv82/score_meta.json complete is not True')
    if sm82.get('freeze_sha256') != upstream_sha256['mv82']['freeze.json']:
        raise SystemExit('refused: mv82/score_meta.json freeze_sha256 mismatch')
    if sm82.get('mv76_predictions_sha256') != upstream_sha256['mv82']['mv76_predictions.npz']:
        raise SystemExit('refused: mv82/score_meta.json mv76_predictions_sha256 mismatch')

    # Verify MV-78 exclusion flags in freeze.json
    excl78 = (frz78.get('slice') or {}).get('exclusions') or {}
    for key in ('mv33_docs_overlap', 'test_half_docs_overlap', 'sentence_keys_overlap'):
        if key not in excl78 or excl78[key] != 0:
            raise SystemExit(
                f'refused: mv78/freeze.json slice.exclusions.{key} is missing or non-zero ({excl78.get(key)!r})'
            )

    # Structural section & table alignment ONLY (NEVER reads role/agreed_role/marks/agreed_marks)
    sec75_lens, _ = _read_structural_sections(mv75_dir / 'sections_compat.jsonl', 'mv75/sections_compat.jsonl')
    sec82_lens, _ = _read_structural_sections(mv82_dir / 'sections_compat.jsonl', 'mv82/sections_compat.jsonl')
    tbl75 = _read_structural_table(mv75_dir / 'table_compat.jsonl', 'mv75/table_compat.jsonl', 'fold', sec75_lens)
    tbl82 = _read_structural_table(mv82_dir / 'table_compat.jsonl', 'mv82/table_compat.jsonl', 'mv75_fold', sec82_lens)

    if sm82.get('n_eval_sentences') != tbl82['counts']['sentences']:
        raise SystemExit('refused: mv82/score_meta.json n_eval_sentences does not match mv82/table_compat.jsonl')

    # Verify 0 sentence-key overlap between mv75 and mv82
    sent_overlap = len(tbl75['seen_keys'] & tbl82['seen_keys'])
    if sent_overlap != 0:
        raise SystemExit(f'refused: non-zero sentence-key overlap between mv75 and mv82 ({sent_overlap})')

    # Verify 0 doc overlap with MV-33 on disk if present
    mv33_docs_checked = 0
    mv33_docs_overlap = 0
    if mv33_dir is not None and Path(mv33_dir).is_dir():
        mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
        mv33_docs_checked = len(mv33_docs)
        mv33_docs_overlap = len((set(tbl75['fold_of_doc']) | set(tbl82['fold_of_doc'])) & mv33_docs)
        if mv33_docs_overlap != 0:
            raise SystemExit(f'refused: MV-75/MV-82 overlaps {mv33_docs_overlap} MV-33 document(s)')

    # Verify 9/9 verbatim mv75_fold alignment across mv82/table_compat.jsonl, mv78/freeze.json, and mv75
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
            'raw_multi_para_sections_ge2_paras_ge2_sents': (
                tbl75['counts']['raw_multi_para_sections_ge2_paras_ge2_sents']
                + tbl82['counts']['raw_multi_para_sections_ge2_paras_ge2_sents']
            ),
            'raw_eligible_paragraphs': (
                tbl75['counts']['raw_eligible_paragraphs'] + tbl82['counts']['raw_eligible_paragraphs']
            ),
            'raw_eligible_sentences': (
                tbl75['counts']['raw_eligible_sentences'] + tbl82['counts']['raw_eligible_sentences']
            ),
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
        'mark_names': marks76,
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-85 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_placement_discovery verify-freeze --out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-85 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_placement_discovery run --out {out}{rec_flag}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'mv75_boot': MV75_BOOT_SEED,
        'mv78_boot': MV78_BOOT_SEED,
        'intruder_teacher': INTRUDER_TEACHER_SEED,
        'intruder_teacher_boot': INTRUDER_TEACHER_BOOT_SEED,
        'intruder_student': INTRUDER_STUDENT_SEED,
        'intruder_student_boot': INTRUDER_STUDENT_BOOT_SEED,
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
    """Execute MV-85 Step 1 freeze (pure CPU, ZERO label reads, ZERO np.load, strictly 1 private file)."""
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
        'not_g05_pass': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'laplace_alpha': LAPLACE_ALPHA,
        'mark_beta_alpha': MARK_BETA_ALPHA,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'tie_atol': TIE_ATOL,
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
                'Step 1 review-gated D-034 freeze (D-110, D-112, D-039). Strictly LLM-built provisional '
                'Stage-1 D-112 v3 paragraph move cohesion & planted cross-paragraph misplacement discovery '
                '(G-05 placement precursor) across 6,037 zero-overlap sentences (MV-75 3x bank + '
                'MV-78/MV-82 unseen external validation) and MV-76 zero-shot soft-vs-hard student transfer. '
                'Strict Step-1 blindness: zero real-data label/prediction reads, zero np.load calls, '
                'zero fits, zero LLM requests, $0.00 USD. NOT a G-05 pass, NOT MV-46 final scheme, '
                'decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'labels_inspected': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'laplace_alpha': LAPLACE_ALPHA,
            'mark_beta_alpha': MARK_BETA_ALPHA,
            'bootstrap_draws': BOOTSTRAP_DRAWS,
            'tie_atol': TIE_ATOL,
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
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-85 Step 1 freeze (ZERO label reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv85/freeze.json')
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

def score_role(
    q_s: np.ndarray,
    s_p: np.ndarray,
    n_p: float,
    *,
    alpha: float = LAPLACE_ALPHA,
) -> float:
    """Unified LOO role log-likelihood score for hard one-hot or soft probability vector q_s."""
    k = len(q_s)
    probs = (s_p + alpha) / (n_p + k * alpha)
    return float(np.dot(q_s, np.log(probs)))


def score_marks(
    m_s: np.ndarray,
    v_s: np.ndarray,
    m_p: np.ndarray,
    n_p: np.ndarray,
    *,
    beta_alpha: float = MARK_BETA_ALPHA,
) -> float:
    """Unified LOO 9-mark Beta-Bernoulli log-likelihood score (scaled by 1/M for 1:1 role:marks balance)."""
    valid = v_s > 0.5
    if not np.any(valid):
        return 0.0
    m_val = m_s[valid]
    mp_val = m_p[valid]
    np_val = n_p[valid]
    denom = np_val + 2.0 * beta_alpha
    p_pos = (mp_val + beta_alpha) / denom
    p_neg = (np_val - mp_val + beta_alpha) / denom
    terms = m_val * np.log(p_pos) + (1.0 - m_val) * np.log(p_neg)
    return float((1.0 / len(m_s)) * np.sum(terms))


def score_role_plus_marks(
    q_s: np.ndarray,
    m_s: np.ndarray,
    v_s: np.ndarray,
    s_p: np.ndarray,
    n_p: float,
    m_p: np.ndarray,
    n_m_p: np.ndarray,
    *,
    alpha: float = LAPLACE_ALPHA,
    beta_alpha: float = MARK_BETA_ALPHA,
) -> float:
    """Combined LOO role + 9-mark log-likelihood score."""
    return score_role(q_s, s_p, n_p, alpha=alpha) + score_marks(m_s, v_s, m_p, n_m_p, beta_alpha=beta_alpha)


def _cluster_bootstrap_ratio(
    doc_ids: list[str],
    num_by_doc: dict[str, float],
    den_by_doc: dict[str, float],
    *,
    draws: int,
    seed: int,
) -> dict:
    """Whole-document cluster bootstrap via exact per-doc numerator/denominator ratio aggregation."""
    sorted_docs = sorted(doc_ids)
    nums = np.array([num_by_doc.get(d, 0.0) for d in sorted_docs], dtype=np.float64)
    dens = np.array([den_by_doc.get(d, 0.0) for d in sorted_docs], dtype=np.float64)
    tot_den = float(dens.sum())
    if tot_den <= 0.0 or len(sorted_docs) == 0:
        return {'figure': None, 'ci_lo': None, 'ci_hi': None, 'n': 0, 'n_docs': len(sorted_docs), 'valid_draws': 0}

    figure = float(nums.sum() / tot_den)
    rng = np.random.default_rng(seed)
    n_docs = len(sorted_docs)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs))
    vals: list[float] = []
    for row in idx_mat:
        w = np.bincount(row, minlength=n_docs).astype(np.float64)
        d_sum = float(w @ dens)
        if d_sum > 0.0:
            vals.append(float((w @ nums) / d_sum))
    if not vals:
        return {
            'figure': figure,
            'ci_lo': None,
            'ci_hi': None,
            'n': int(round(tot_den)),
            'n_docs': n_docs,
            'valid_draws': 0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975], method='linear')
    return {
        'figure': figure,
        'ci_lo': float(lo),
        'ci_hi': float(hi),
        'n': int(round(tot_den)),
        'n_docs': n_docs,
        'valid_draws': len(vals),
    }


def _cluster_bootstrap_ratio_diff(
    doc_ids: list[str],
    num_a_by_doc: dict[str, float],
    den_a_by_doc: dict[str, float],
    num_b_by_doc: dict[str, float],
    den_b_by_doc: dict[str, float],
    *,
    draws: int,
    seed: int,
) -> dict:
    """Paired whole-document cluster bootstrap for ratio(A) - ratio(B)."""
    sorted_docs = sorted(doc_ids)
    na = np.array([num_a_by_doc.get(d, 0.0) for d in sorted_docs], dtype=np.float64)
    da = np.array([den_a_by_doc.get(d, 0.0) for d in sorted_docs], dtype=np.float64)
    nb = np.array([num_b_by_doc.get(d, 0.0) for d in sorted_docs], dtype=np.float64)
    db = np.array([den_b_by_doc.get(d, 0.0) for d in sorted_docs], dtype=np.float64)
    tot_da = float(da.sum())
    tot_db = float(db.sum())
    if tot_da <= 0.0 or tot_db <= 0.0 or len(sorted_docs) == 0:
        return {'figure': None, 'ci_lo': None, 'ci_hi': None, 'n': 0, 'n_docs': len(sorted_docs), 'valid_draws': 0}

    figure = float((na.sum() / tot_da) - (nb.sum() / tot_db))
    rng = np.random.default_rng(seed)
    n_docs = len(sorted_docs)
    idx_mat = rng.integers(0, n_docs, size=(draws, n_docs))
    vals: list[float] = []
    for row in idx_mat:
        w = np.bincount(row, minlength=n_docs).astype(np.float64)
        da_s = float(w @ da)
        db_s = float(w @ db)
        if da_s > 0.0 and db_s > 0.0:
            vals.append(float((w @ na) / da_s - (w @ nb) / db_s))
    if not vals:
        return {
            'figure': figure,
            'ci_lo': None,
            'ci_hi': None,
            'n': int(round(min(tot_da, tot_db))),
            'n_docs': n_docs,
            'valid_draws': 0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975], method='linear')
    return {
        'figure': figure,
        'ci_lo': float(lo),
        'ci_hi': float(hi),
        'n': int(round(min(tot_da, tot_db))),
        'n_docs': n_docs,
        'valid_draws': len(vals),
    }


def _build_eligible_sections(
    records: list[dict],
    *,
    allowed_keys: set[tuple[str, str, int]] | None = None,
) -> tuple[list[tuple[tuple[str, str], dict[int, list[dict]]]], set[tuple[str, str, int]]]:
    """Group valid-role sentences into eligible paragraphs (>=2 sents) and sections (>=2 eligible paras)."""
    by_sec: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for rec in records:
        if rec['role_vec'] is None:
            continue
        key = (rec['doc'], rec['section'], rec['sentence'])
        if allowed_keys is not None and key not in allowed_keys:
            continue
        sec_key = (rec['doc'], rec['section'])
        by_sec.setdefault(sec_key, {}).setdefault(rec['para_idx'], []).append(rec)

    eligible: list[tuple[tuple[str, str], dict[int, list[dict]]]] = []
    elig_sent_keys: set[tuple[str, str, int]] = set()
    for sec_key in sorted(by_sec):
        paras_raw = by_sec[sec_key]
        elig_paras: dict[int, list[dict]] = {}
        for p_idx in sorted(paras_raw):
            recs_p = sorted(paras_raw[p_idx], key=lambda r: r['sentence'])
            if len(recs_p) >= MIN_PARA_SENTS:
                elig_paras[p_idx] = recs_p
        if len(elig_paras) >= MIN_ELIGIBLE_PARAS:
            eligible.append((sec_key, elig_paras))
            for recs_p in elig_paras.values():
                for r in recs_p:
                    elig_sent_keys.add((r['doc'], r['section'], r['sentence']))
    return eligible, elig_sent_keys


def _para_stats(recs: list[dict], k_roles: int, n_marks: int) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    s_p = np.zeros(k_roles, dtype=np.float64)
    m_p = np.zeros(n_marks, dtype=np.float64)
    n_m_p = np.zeros(n_marks, dtype=np.float64)
    for r in recs:
        s_p += r['role_vec']
        v = r['mark_mask']
        m_p += r['mark_vec'] * v
        n_m_p += v
    return s_p, float(len(recs)), m_p, n_m_p


def evaluate_homogeneity(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    *,
    k_roles: int = NUM_ROLES,
    alpha: float = LAPLACE_ALPHA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = MV75_BOOT_SEED,
) -> dict:
    """Compute same-para vs cross-para role agreement lift and LOO para-vs-section Dirichlet LL gain."""
    same_num = {d: 0.0 for d in all_docs}
    same_den = {d: 0.0 for d in all_docs}
    cross_num = {d: 0.0 for d in all_docs}
    cross_den = {d: 0.0 for d in all_docs}
    ll_num = {d: 0.0 for d in all_docs}
    ll_den = {d: 0.0 for d in all_docs}

    for (doc, _sec), paras in eligible_sections:
        sec_recs = [r for recs_p in paras.values() for r in recs_p]
        n_sec = len(sec_recs)
        for i in range(n_sec):
            ri = sec_recs[i]['hard_role_idx']
            pi = sec_recs[i]['para_idx']
            for j in range(i + 1, n_sec):
                rj = sec_recs[j]['hard_role_idx']
                pj = sec_recs[j]['para_idx']
                match = 1.0 if (ri == rj) else 0.0
                if pi == pj:
                    same_num[doc] += match
                    same_den[doc] += 1.0
                else:
                    cross_num[doc] += match
                    cross_den[doc] += 1.0

        # LOO Dirichlet-Multinomial log-likelihood gain: log P_dir(r_s | p_home \ {s}) - log P_dir(r_s | sec \ {s})
        sec_counts = np.zeros(k_roles, dtype=np.float64)
        for r in sec_recs:
            sec_counts[r['hard_role_idx']] += 1.0
        for recs_p in paras.values():
            p_counts = np.zeros(k_roles, dtype=np.float64)
            for r in recs_p:
                p_counts[r['hard_role_idx']] += 1.0
            n_p = float(len(recs_p))
            for r in recs_p:
                ri = r['hard_role_idx']
                lp_para = math.log((p_counts[ri] - 1.0 + alpha) / (n_p - 1.0 + k_roles * alpha))
                lp_sec = math.log((sec_counts[ri] - 1.0 + alpha) / (float(n_sec) - 1.0 + k_roles * alpha))
                ll_num[doc] += (lp_para - lp_sec)
                ll_den[doc] += 1.0

    rate_same = _cluster_bootstrap_ratio(all_docs, same_num, same_den, draws=bootstrap_draws, seed=bootstrap_seed)
    rate_cross = _cluster_bootstrap_ratio(all_docs, cross_num, cross_den, draws=bootstrap_draws, seed=bootstrap_seed)
    delta_same = _cluster_bootstrap_ratio_diff(
        all_docs, same_num, same_den, cross_num, cross_den, draws=bootstrap_draws, seed=bootstrap_seed,
    )
    delta_ll = _cluster_bootstrap_ratio(all_docs, ll_num, ll_den, draws=bootstrap_draws, seed=bootstrap_seed)

    return {
        'rate_same': rate_same,
        'rate_cross': rate_cross,
        'delta_same_para': delta_same,
        'delta_para_ll': delta_ll,
    }


def evaluate_home_ranking(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    *,
    k_roles: int = NUM_ROLES,
    n_marks: int = NUM_MARKS,
    alpha: float = LAPLACE_ALPHA,
    beta_alpha: float = MARK_BETA_ALPHA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = MV75_BOOT_SEED,
) -> tuple[dict, dict]:
    """Task A: Deterministic home-paragraph ranking for role_loo and role_plus_marks_loo."""
    scorers = ('role_loo', 'role_plus_marks_loo')
    pair_num = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    pair_den = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    top1_num = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    top1_den = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    chance_num = {d: 0.0 for d in all_docs}
    chance_den = {d: 0.0 for d in all_docs}

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        n_paras = len(para_ids)
        stats = {p_id: _para_stats(paras[p_id], k_roles, n_marks) for p_id in para_ids}

        for p_home in para_ids:
            s_home, n_home, m_home, nm_home = stats[p_home]
            other_ids = [p_id for p_id in para_ids if p_id != p_home]

            for rec in paras[p_home]:
                q_s = rec['role_vec']
                m_s = rec['mark_vec']
                v_s = rec['mark_mask']

                s_home_loo = s_home - q_s
                n_home_loo = n_home - 1.0
                m_home_loo = m_home - m_s * v_s
                nm_home_loo = nm_home - v_s

                home_r = score_role(q_s, s_home_loo, n_home_loo, alpha=alpha)
                home_rm = home_r + score_marks(m_s, v_s, m_home_loo, nm_home_loo, beta_alpha=beta_alpha)

                other_r: list[float] = []
                other_rm: list[float] = []
                for p_oth in other_ids:
                    s_o, n_o, m_o, nm_o = stats[p_oth]
                    or_val = score_role(q_s, s_o, n_o, alpha=alpha)
                    other_r.append(or_val)
                    other_rm.append(or_val + score_marks(m_s, v_s, m_o, nm_o, beta_alpha=beta_alpha))

                chance_num[doc] += 1.0 / n_paras
                chance_den[doc] += 1.0

                for sc, h_sc, o_scs in (
                    ('role_loo', home_r, other_r),
                    ('role_plus_marks_loo', home_rm, other_rm),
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

    chance_boot = _cluster_bootstrap_ratio(all_docs, chance_num, chance_den, draws=bootstrap_draws, seed=bootstrap_seed)
    out: dict = {}
    for sc in scorers:
        out[sc] = {
            'home_pair_acc': _cluster_bootstrap_ratio(
                all_docs, pair_num[sc], pair_den[sc], draws=bootstrap_draws, seed=bootstrap_seed,
            ),
            'home_top1_acc': _cluster_bootstrap_ratio(
                all_docs, top1_num[sc], top1_den[sc], draws=bootstrap_draws, seed=bootstrap_seed,
            ),
            'chance_top1': chance_boot['figure'],
        }
    out['marks_minus_role'] = _cluster_bootstrap_ratio_diff(
        all_docs,
        pair_num['role_plus_marks_loo'],
        pair_den['role_plus_marks_loo'],
        pair_num['role_loo'],
        pair_den['role_loo'],
        draws=bootstrap_draws,
        seed=bootstrap_seed,
    )
    raw_pair_acc = {
        'pair_num': pair_num,
        'pair_den': pair_den,
    }
    return out, raw_pair_acc


def evaluate_planted_intruder(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    *,
    intruder_seed: int,
    boot_seed: int,
    k_roles: int = NUM_ROLES,
    n_marks: int = NUM_MARKS,
    alpha: float = LAPLACE_ALPHA,
    beta_alpha: float = MARK_BETA_ALPHA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Task B: Planted cross-paragraph intruder detection (G-05 out-of-place anomaly check)."""
    rng = np.random.default_rng(intruder_seed)
    scorers = ('role_loo', 'role_plus_marks_loo')
    auc_num = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    auc_den = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    top1_num = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    top1_den = {sc: {d: 0.0 for d in all_docs} for sc in scorers}
    chance_num = {d: 0.0 for d in all_docs}
    chance_den = {d: 0.0 for d in all_docs}
    n_sections = 0

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        p_src = para_ids[int(rng.integers(0, len(para_ids)))]
        src_recs = paras[p_src]
        intruder = src_recs[int(rng.integers(0, len(src_recs)))]
        dest_cands = [p_id for p_id in para_ids if p_id != p_src]
        p_dest = dest_cands[int(rng.integers(0, len(dest_cands)))]

        perturbed = [*paras[p_dest], intruder]
        s_tot, n_tot, m_tot, nm_tot = _para_stats(perturbed, k_roles, n_marks)
        n_pert = len(perturbed)

        scores_r: list[float] = []
        scores_rm: list[float] = []
        for u in perturbed:
            q_u = u['role_vec']
            m_u = u['mark_vec']
            v_u = u['mark_mask']
            sr = score_role(q_u, s_tot - q_u, n_tot - 1.0, alpha=alpha)
            srm = sr + score_marks(m_u, v_u, m_tot - m_u * v_u, nm_tot - v_u, beta_alpha=beta_alpha)
            scores_r.append(sr)
            scores_rm.append(srm)

        n_sections += 1
        chance_num[doc] += 1.0 / n_pert
        chance_den[doc] += 1.0

        for sc, sc_vals in (('role_loo', scores_r), ('role_plus_marks_loo', scores_rm)):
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
                top1_num[sc][doc] += 1.0 / (1.0 + n_ties)
            top1_den[sc][doc] += 1.0

    chance_boot = _cluster_bootstrap_ratio(all_docs, chance_num, chance_den, draws=bootstrap_draws, seed=boot_seed)
    out: dict = {'n_sections': n_sections, 'chance_top1': chance_boot['figure']}
    for sc in scorers:
        out[sc] = {
            'intruder_auc': _cluster_bootstrap_ratio(
                all_docs, auc_num[sc], auc_den[sc], draws=bootstrap_draws, seed=boot_seed,
            ),
            'intruder_top1': _cluster_bootstrap_ratio(
                all_docs, top1_num[sc], top1_den[sc], draws=bootstrap_draws, seed=boot_seed,
            ),
            'chance_top1': chance_boot['figure'],
        }
    return out


def _evaluate_arm(
    records: list[dict],
    *,
    allowed_keys: set[tuple[str, str, int]] | None,
    boot_seed: int,
    intruder_seed: int,
    intruder_boot_seed: int,
    k_roles: int,
    n_marks: int,
    alpha: float,
    beta_alpha: float,
    bootstrap_draws: int,
) -> tuple[dict, set[tuple[str, str, int]], dict]:
    all_docs = sorted({r['doc'] for r in records})
    eligible, elig_keys = _build_eligible_sections(records, allowed_keys=allowed_keys)
    n_elig_paras = sum(len(p) for _, p in eligible)
    n_elig_sents = len(elig_keys)

    homog = evaluate_homogeneity(
        eligible, all_docs, k_roles=k_roles, alpha=alpha,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=boot_seed,
    )
    ranking, raw_pair = evaluate_home_ranking(
        eligible, all_docs, k_roles=k_roles, n_marks=n_marks,
        alpha=alpha, beta_alpha=beta_alpha,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=boot_seed,
    )
    intruder = evaluate_planted_intruder(
        eligible, all_docs, intruder_seed=intruder_seed, boot_seed=intruder_boot_seed,
        k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
        bootstrap_draws=bootstrap_draws,
    )
    summary = {
        'counts': {
            'docs': len(all_docs),
            'eligible_sections': len(eligible),
            'eligible_paragraphs': n_elig_paras,
            'eligible_sentences': n_elig_sents,
        },
        'homogeneity': homog,
        'home_ranking': ranking,
        'planted_intruder': intruder,
    }
    return summary, elig_keys, raw_pair


def evaluate_verdicts(
    *,
    mv75_home_pair_ci_lo: float | None,
    mv78_home_pair_acc: float | None,
    mv78_home_pair_ci_lo: float | None,
    mv75_delta_same_para_ci_lo: float | None,
    mv78_delta_same_para_ci_lo: float | None,
    mv75_marks_minus_role_ci_lo: float | None,
    mv75_marks_minus_role_ci_hi: float | None,
    mv78_marks_minus_role_delta: float | None,
    mv78_marks_minus_role_ci_hi: float | None,
    mv78_student_soft_home_pair_ci_lo: float | None,
    mv78_student_hard_home_pair_ci_lo: float | None,
    mv78_soft_minus_hard_ci_lo: float | None,
) -> dict:
    """Apply exhaustive pre-registered MV-85 verdicts across all 3 axes."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    if (
        _gt(mv75_home_pair_ci_lo, 0.55)
        and _gt(mv78_home_pair_acc, 0.55)
        and _gt(mv78_home_pair_ci_lo, 0.50)
        and _gt(mv75_delta_same_para_ci_lo, 0.05)
        and _gt(mv78_delta_same_para_ci_lo, 0.0)
    ):
        placement_verdict = 'paragraph_move_cohesion_holds'
    elif _gt(mv75_home_pair_ci_lo, 0.50) or _gt(mv75_delta_same_para_ci_lo, 0.0):
        placement_verdict = 'weak_or_partial_cohesion'
    else:
        placement_verdict = 'no_paragraph_placement_signal'

    if _gt(mv75_marks_minus_role_ci_lo, 0.0) and _gt(mv78_marks_minus_role_delta, 0.0):
        marks_verdict = 'marks_improve_placement'
    elif _ge(mv75_marks_minus_role_ci_hi, 0.0) and _ge(mv78_marks_minus_role_ci_hi, 0.0):
        marks_verdict = 'marks_neutral_or_mixed'
    else:
        marks_verdict = 'marks_hurt_placement'

    if _gt(mv78_student_soft_home_pair_ci_lo, 0.55) and _gt(mv78_soft_minus_hard_ci_lo, 0.0):
        student_verdict = 'student_soft_transfers_and_beats_hard'
    elif _gt(mv78_student_soft_home_pair_ci_lo, 0.55) or _gt(mv78_student_hard_home_pair_ci_lo, 0.55):
        student_verdict = 'student_transfers_placement'
    else:
        student_verdict = 'student_weak_or_fails_placement'

    return {
        'placement_signal_verdict': placement_verdict,
        'marks_placement_value_verdict': marks_verdict,
        'student_placement_transfer_verdict': student_verdict,
    }


def _load_teacher_records(
    sections_path: Path,
    table_path: Path,
    *,
    fold_key: str,
    role_classes: list[str],
    mark_names: list[str],
    source_kind: str,
) -> tuple[list[dict], dict[tuple[str, str], int], int]:
    """Load sentence records with agreed teacher roles and marks (Step 2 only)."""
    sec_para_lens, sec_order = _read_structural_sections(sections_path, f'{source_kind}/sections_compat.jsonl')
    sec_sent_to_para: dict[tuple[str, str], list[int]] = {}
    sec_starts: dict[tuple[str, str], int] = {}
    cursor = 0
    for key in sec_order:
        para_lens = sec_para_lens[key]
        sent_to_para: list[int] = []
        for p_i, plen in enumerate(para_lens):
            sent_to_para.extend([p_i] * plen)
        sec_sent_to_para[key] = sent_to_para
        sec_starts[key] = cursor
        cursor += sum(para_lens)

    r2i = {r: i for i, r in enumerate(role_classes)}
    k_roles = len(role_classes)
    n_marks = len(mark_names)
    records: list[dict] = []

    with Path(table_path).open('r', encoding='utf-8') as fh:
        for row_idx, raw in enumerate(fh):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj['doc']
            sec = obj['section']
            sent = int(obj['sentence'])
            fold = int(obj[fold_key])
            para_idx = sec_sent_to_para[(doc, sec)][sent]

            if source_kind == 'mv82':
                if 'agreed_role' in obj:
                    agreed_r = obj['agreed_role']
                else:
                    rc = obj.get('role') or {}
                    agreed_r = rc.get('A') if (rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
                role_val = agreed_r if agreed_r in r2i else None

                am = obj.get('agreed_marks')
                marks_raw = obj.get('marks') or {}
                m_vec = np.zeros(n_marks, dtype=np.float64)
                v_vec = np.zeros(n_marks, dtype=np.float64)
                for mi_idx, m_name in enumerate(mark_names):
                    if isinstance(am, dict) and m_name in am:
                        mv = am[m_name]
                    else:
                        mc = marks_raw.get(m_name) or {}
                        mv = mc.get('A') if (mc.get('A') == mc.get('B') and mc.get('A') in ('yes', 'no')) else None
                    if mv == 'yes':
                        m_vec[mi_idx] = 1.0
                        v_vec[mi_idx] = 1.0
                    elif mv == 'no':
                        m_vec[mi_idx] = 0.0
                        v_vec[mi_idx] = 1.0
            else:
                is_eval = (obj.get('use', 'main') == 'main' and obj.get('counts', True) is True)
                rc = obj.get('role') or {}
                agreed_r = rc.get('A') if (is_eval and rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
                role_val = agreed_r if agreed_r in r2i else None

                marks_raw = obj.get('marks') or {}
                m_vec = np.zeros(n_marks, dtype=np.float64)
                v_vec = np.zeros(n_marks, dtype=np.float64)
                if is_eval:
                    for mi_idx, m_name in enumerate(mark_names):
                        mc = marks_raw.get(m_name) or {}
                        a_val, b_val = mc.get('A'), mc.get('B')
                        if a_val == b_val and a_val in ('yes', 'no'):
                            m_vec[mi_idx] = 1.0 if a_val == 'yes' else 0.0
                            v_vec[mi_idx] = 1.0

            if role_val is not None:
                r_idx = r2i[role_val]
                q_s = np.zeros(k_roles, dtype=np.float64)
                q_s[r_idx] = 1.0
            else:
                r_idx = None
                q_s = None

            records.append({
                'row_idx': row_idx,
                'doc': doc,
                'section': sec,
                'fold': fold,
                'sentence': sent,
                'para_idx': para_idx,
                'hard_role_idx': r_idx,
                'role_vec': q_s,
                'mark_vec': m_vec,
                'mark_mask': v_vec,
            })
    return records, sec_starts, cursor


def _load_student_probs_from_npz(
    npz_path: Path,
    role_classes: list[str],
    mark_names: list[str],
    *,
    expected_rows: int,
    eval_indices: list[int] | None = None,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load ensemble mean role probabilities (N, 9) and mark P(yes) probabilities (N, 9) from npz."""
    k_roles = len(role_classes)
    n_marks = len(mark_names)
    with np.load(npz_path) as npz:
        if 'shared__role' not in npz:
            raise SystemExit(f'refused: {label} missing shared__role array')
        role_arr = np.asarray(npz['shared__role'], dtype=np.float64)
        if role_arr.ndim != 3 or role_arr.shape[2] != k_roles:
            raise SystemExit(f'refused: {label} shared__role unexpected shape {role_arr.shape}')
        if not np.all(np.isfinite(role_arr)):
            raise SystemExit(f'refused: {label} shared__role contains non-finite values')

        use_slice = eval_indices is not None and role_arr.shape[1] != expected_rows
        if use_slice:
            if max(eval_indices, default=-1) >= role_arr.shape[1]:
                raise SystemExit(f'refused: {label} shared__role length {role_arr.shape[1]} too small for eval_indices')
            role_arr = role_arr[:, eval_indices, :]
        elif role_arr.shape[1] != expected_rows:
            raise SystemExit(f'refused: {label} shared__role length {role_arr.shape[1]} != expected {expected_rows}')
        mean_role = role_arr.mean(axis=0)

        mark_cols: list[np.ndarray] = []
        for m_name in mark_names:
            key = f'shared__{m_name}'
            if key not in npz:
                alt_key = f'shared__mark__{m_name}'
                if alt_key in npz:
                    key = alt_key
                else:
                    raise SystemExit(f'refused: {label} missing mark array {key}')
            m_arr = np.asarray(npz[key], dtype=np.float64)
            if not np.all(np.isfinite(m_arr)):
                raise SystemExit(f'refused: {label} {key} contains non-finite values')
            if use_slice:
                m_arr = m_arr[:, eval_indices]
            elif m_arr.shape[1] != expected_rows:
                raise SystemExit(f'refused: {label} {key} length {m_arr.shape[1]} != expected {expected_rows}')
            if m_arr.ndim == 3 and m_arr.shape[2] == 2:
                # mtm.MARK_CLASSES == ('no', 'yes') -> index 1 is P(yes)
                p_yes = m_arr.mean(axis=0)[:, 1]
            elif m_arr.ndim == 2:
                p_yes = m_arr.mean(axis=0)
            else:
                raise SystemExit(f'refused: {label} {key} unexpected shape {m_arr.shape}')
            mark_cols.append(p_yes)

    mean_marks = np.stack(mark_cols, axis=1)  # shape (N, 9)
    return mean_role, mean_marks


def _make_student_records(
    base_records: list[dict],
    mean_role: np.ndarray,
    mean_marks: np.ndarray,
    *,
    soft: bool,
) -> list[dict]:
    k_roles = mean_role.shape[1]
    n_marks = mean_marks.shape[1]
    all_valid = np.ones(n_marks, dtype=np.float64)
    out: list[dict] = []
    for idx, r in enumerate(base_records):
        r_probs = mean_role[idx]
        m_probs = mean_marks[idx]
        hard_idx = int(np.argmax(r_probs))
        if soft:
            q_s = r_probs
            m_s = m_probs
        else:
            q_s = np.zeros(k_roles, dtype=np.float64)
            q_s[hard_idx] = 1.0
            m_s = (m_probs >= 0.5).astype(np.float64)
        out.append({
            **r,
            'hard_role_idx': hard_idx,
            'role_vec': q_s,
            'mark_vec': m_s,
            'mark_mask': all_valid,
        })
    return out


def _evaluate_student_pair(
    base_records: list[dict],
    mean_role: np.ndarray,
    mean_marks: np.ndarray,
    *,
    teacher_elig_keys: set[tuple[str, str, int]],
    boot_seed: int,
    intruder_seed: int,
    intruder_boot_seed: int,
    k_roles: int,
    n_marks: int,
    alpha: float,
    beta_alpha: float,
    bootstrap_draws: int,
) -> dict:
    hard_recs = _make_student_records(base_records, mean_role, mean_marks, soft=False)
    soft_recs = _make_student_records(base_records, mean_role, mean_marks, soft=True)
    all_docs = sorted({r['doc'] for r in base_records})

    out: dict = {}
    for scope_name, allowed in (
        ('teacher_eligible', teacher_elig_keys),
        ('all_student_eligible', None),
    ):
        hard_sum, _, hard_raw = _evaluate_arm(
            hard_recs, allowed_keys=allowed, boot_seed=boot_seed,
            intruder_seed=intruder_seed, intruder_boot_seed=intruder_boot_seed,
            k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
            bootstrap_draws=bootstrap_draws,
        )
        soft_sum, _, soft_raw = _evaluate_arm(
            soft_recs, allowed_keys=allowed, boot_seed=boot_seed,
            intruder_seed=intruder_seed, intruder_boot_seed=intruder_boot_seed,
            k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
            bootstrap_draws=bootstrap_draws,
        )
        soft_minus_hard = {
            sc: _cluster_bootstrap_ratio_diff(
                all_docs,
                soft_raw['pair_num'][sc],
                soft_raw['pair_den'][sc],
                hard_raw['pair_num'][sc],
                hard_raw['pair_den'][sc],
                draws=bootstrap_draws,
                seed=boot_seed,
            )
            for sc in ('role_loo', 'role_plus_marks_loo')
        }
        out[scope_name] = {
            'mv76_hard': hard_sum,
            'mv76_soft': soft_sum,
            'soft_minus_hard': soft_minus_hard,
        }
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
    """Execute MV-85 Step 2 (ONLY after Step 1 passes D-034 review & merges to main)."""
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
    mark_names = vf['mark_names']
    k_roles = len(role_classes)
    n_marks = len(mark_names)
    alpha = float(vf['freeze']['laplace_alpha'])
    beta_alpha = float(vf['freeze'].get('mark_beta_alpha', MARK_BETA_ALPHA))

    mv75_records, mv75_sec_starts, mv75_total_ctx = _load_teacher_records(
        Path(mv75_dir) / 'sections_compat.jsonl',
        Path(mv75_dir) / 'table_compat.jsonl',
        fold_key='fold',
        role_classes=role_classes,
        mark_names=mark_names,
        source_kind='mv75',
    )
    mv82_records, _, _ = _load_teacher_records(
        Path(mv82_dir) / 'sections_compat.jsonl',
        Path(mv82_dir) / 'table_compat.jsonl',
        fold_key='mv75_fold',
        role_classes=role_classes,
        mark_names=mark_names,
        source_kind='mv82',
    )

    # 1. Teacher arms on MV-75 (3x bank) and MV-78/MV-82 (unseen external)
    mv75_teacher, mv75_teacher_elig_keys, _ = _evaluate_arm(
        mv75_records, allowed_keys=None, boot_seed=MV75_BOOT_SEED,
        intruder_seed=INTRUDER_TEACHER_SEED, intruder_boot_seed=INTRUDER_TEACHER_BOOT_SEED,
        k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
        bootstrap_draws=bootstrap_draws,
    )
    mv78_teacher, mv78_teacher_elig_keys, _ = _evaluate_arm(
        mv82_records, allowed_keys=None, boot_seed=MV78_BOOT_SEED,
        intruder_seed=INTRUDER_TEACHER_SEED, intruder_boot_seed=INTRUDER_TEACHER_BOOT_SEED,
        k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
        bootstrap_draws=bootstrap_draws,
    )

    # 2. MV-76 zero-shot student arms on unseen MV-78 (primary) and MV-75 OOF (secondary diagnostic)
    mv82_mean_role, mv82_mean_marks = _load_student_probs_from_npz(
        Path(mv82_dir) / 'mv76_predictions.npz',
        role_classes,
        mark_names,
        expected_rows=len(mv82_records),
        label='mv82/mv76_predictions.npz',
    )
    mv78_student = _evaluate_student_pair(
        mv82_records, mv82_mean_role, mv82_mean_marks,
        teacher_elig_keys=mv78_teacher_elig_keys,
        boot_seed=MV78_BOOT_SEED,
        intruder_seed=INTRUDER_STUDENT_SEED,
        intruder_boot_seed=INTRUDER_STUDENT_BOOT_SEED,
        k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
        bootstrap_draws=bootstrap_draws,
    )

    mv75_eval_indices = [mv75_sec_starts[(r['doc'], r['section'])] + r['sentence'] for r in mv75_records]
    mv75_mean_role, mv75_mean_marks = _load_student_probs_from_npz(
        Path(mv76_dir) / 'predictions.npz',
        role_classes,
        mark_names,
        expected_rows=len(mv75_records),
        eval_indices=mv75_eval_indices,
        label='mv76/predictions.npz',
    )
    mv75_student_oof = _evaluate_student_pair(
        mv75_records, mv75_mean_role, mv75_mean_marks,
        teacher_elig_keys=mv75_teacher_elig_keys,
        boot_seed=MV75_BOOT_SEED,
        intruder_seed=INTRUDER_STUDENT_SEED,
        intruder_boot_seed=INTRUDER_STUDENT_BOOT_SEED,
        k_roles=k_roles, n_marks=n_marks, alpha=alpha, beta_alpha=beta_alpha,
        bootstrap_draws=bootstrap_draws,
    )

    # 3. Exhaustive pre-registered verdicts
    st78_primary = mv78_student['all_student_eligible']
    verdicts = evaluate_verdicts(
        mv75_home_pair_ci_lo=mv75_teacher['home_ranking']['role_loo']['home_pair_acc']['ci_lo'],
        mv78_home_pair_acc=mv78_teacher['home_ranking']['role_loo']['home_pair_acc']['figure'],
        mv78_home_pair_ci_lo=mv78_teacher['home_ranking']['role_loo']['home_pair_acc']['ci_lo'],
        mv75_delta_same_para_ci_lo=mv75_teacher['homogeneity']['delta_same_para']['ci_lo'],
        mv78_delta_same_para_ci_lo=mv78_teacher['homogeneity']['delta_same_para']['ci_lo'],
        mv75_marks_minus_role_ci_lo=mv75_teacher['home_ranking']['marks_minus_role']['ci_lo'],
        mv75_marks_minus_role_ci_hi=mv75_teacher['home_ranking']['marks_minus_role']['ci_hi'],
        mv78_marks_minus_role_delta=mv78_teacher['home_ranking']['marks_minus_role']['figure'],
        mv78_marks_minus_role_ci_hi=mv78_teacher['home_ranking']['marks_minus_role']['ci_hi'],
        mv78_student_soft_home_pair_ci_lo=(
            st78_primary['mv76_soft']['home_ranking']['role_plus_marks_loo']['home_pair_acc']['ci_lo']
        ),
        mv78_student_hard_home_pair_ci_lo=(
            st78_primary['mv76_hard']['home_ranking']['role_plus_marks_loo']['home_pair_acc']['ci_lo']
        ),
        mv78_soft_minus_hard_ci_lo=st78_primary['soft_minus_hard']['role_plus_marks_loo']['ci_lo'],
    )

    st78_paired = mv78_student['teacher_eligible']
    student_paired_diagnostic = evaluate_verdicts(
        mv75_home_pair_ci_lo=mv75_teacher['home_ranking']['role_loo']['home_pair_acc']['ci_lo'],
        mv78_home_pair_acc=mv78_teacher['home_ranking']['role_loo']['home_pair_acc']['figure'],
        mv78_home_pair_ci_lo=mv78_teacher['home_ranking']['role_loo']['home_pair_acc']['ci_lo'],
        mv75_delta_same_para_ci_lo=mv75_teacher['homogeneity']['delta_same_para']['ci_lo'],
        mv78_delta_same_para_ci_lo=mv78_teacher['homogeneity']['delta_same_para']['ci_lo'],
        mv75_marks_minus_role_ci_lo=mv75_teacher['home_ranking']['marks_minus_role']['ci_lo'],
        mv75_marks_minus_role_ci_hi=mv75_teacher['home_ranking']['marks_minus_role']['ci_hi'],
        mv78_marks_minus_role_delta=mv78_teacher['home_ranking']['marks_minus_role']['figure'],
        mv78_marks_minus_role_ci_hi=mv78_teacher['home_ranking']['marks_minus_role']['ci_hi'],
        mv78_student_soft_home_pair_ci_lo=(
            st78_paired['mv76_soft']['home_ranking']['role_plus_marks_loo']['home_pair_acc']['ci_lo']
        ),
        mv78_student_hard_home_pair_ci_lo=(
            st78_paired['mv76_hard']['home_ranking']['role_plus_marks_loo']['home_pair_acc']['ci_lo']
        ),
        mv78_soft_minus_hard_ci_lo=st78_paired['soft_minus_hard']['role_plus_marks_loo']['ci_lo'],
    )['student_placement_transfer_verdict']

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
        'mark_beta_alpha': beta_alpha,
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'role_classes': role_classes,
        'mark_names': mark_names,
        'structural_counts': vf['structural_counts'],
        'mv75_total_context_sentences': mv75_total_ctx,
        'mv75_teacher': mv75_teacher,
        'mv78_teacher': mv78_teacher,
        'mv78_student': mv78_student,
        'mv75_student_oof_diagnostic': mv75_student_oof,
        'verdicts': verdicts,
        'student_placement_transfer_verdict_teacher_eligible_diagnostic': student_paired_diagnostic,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-85: D-112 v3 Stage-1 Paragraph Move Cohesion & Misplacement Discovery (G-05 precursor).'
    )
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
            mv33_dir=args.mv33_dir,
            record_path=record_path,
            bootstrap_draws=args.bootstrap_draws,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
