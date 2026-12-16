"""MV-83: D-112 v3 Stage-1 Move Structure & Sequence Discovery (G-05 precursor).

Tests whether D-112 v3 sentence roles carry genuine held-out sequential transition structure
beyond same-role run-length stickiness (``P(r_t | r_{t-1}, r_t != r_{t-1})``), genuine
within-section positional structure (``opening`` / ``middle`` / ``closing`` thirds), and
planted-swap order sensitivity across 6,037 zero-overlap sentences (``MV-75`` 3x bank +
``MV-78``/``MV-82`` unseen external validation), AND whether ``MV-76`` (``ModernBERT-large``)
preserves that exact structure zero-shot on unseen ``MV-78`` sections.

Strictly LLM-built/provisional (D-110, D-112, D-034, D-039) — NOT a ``G-05`` pass, NOT MV-46's
final operator-edited scheme, carries zero expert/operator judgment, and decides nothing for
MV-33, MV-43, MV-44, or MV-46. Pure CPU, $0.00 USD cloud spend, 0 GPU fits, 0 LLM requests.

Strict D-034 Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned
upstream artifacts as raw bytes and verify structural metadata/index/fold/overlap integrity.
They NEVER inspect or summarize any real-data role labels, role frequencies, transition counts,
positional counts, or prediction probabilities, and NEVER call ``numpy.load`` on
``predictions.npz`` or ``mv76_predictions.npz``. Step 1 writes strictly 1 private file:
``/work/embed-write/output/moves/mv83-r313/freeze.json``.

Caller: its own command line, unwired in product code by design until G-05 passes::

    python -m experiments.d112_structure_discovery freeze --out /work/embed-write/output/moves/mv83-r313
    python -m experiments.d112_structure_discovery verify-freeze --out /work/embed-write/output/moves/mv83-r313
    python -m experiments.d112_structure_discovery run --out /work/embed-write/output/moves/mv83-r313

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

ROW = 'MV-83'
GATE = 'd112_structure_discovery'
DECISION = 'D-112'
VERSION = 'd112-structure-discovery-v1'

MV75_DIR = Path('/work/embed-write/output/moves/mv75-r313')
MV76_DIR = Path('/work/embed-write/output/moves/mv76-r313')
MV78_DIR = Path('/work/embed-write/output/moves/mv78-r313')
MV82_DIR = Path('/work/embed-write/output/moves/mv82-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
OUT = Path('/work/embed-write/output/moves/mv83-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

STEP1_FILES = ('freeze.json',)

NUM_ROLES = 9
N_FOLDS = 5
LAPLACE_ALPHA = 1.0
BOOTSTRAP_DRAWS = 2000

CV_BOOTSTRAP_SEED = 83100
EXT_BOOTSTRAP_SEED = 83200
SWAP_SEED = 83300
SWAP_TEACHER_BOOT_SEED = 83301
SWAP_STUDENT_SEED = 83302
SWAP_STUDENT_BOOT_SEED = 83303

POS_THIRDS = ('opening', 'middle', 'closing')
THIRD_TO_IDX = {t: i for i, t in enumerate(POS_THIRDS)}
MIN_SECTION_SENTS_POS = 3
MIN_SECTION_VALID_SENTS_SWAP = 4
MIN_CELL_COUNT_PRIMARY = 10
MIN_CELL_COUNT_FALLBACK = 5
MIN_QUALIFYING_CELLS = 10
SWAP_TIE_ATOL = 1e-12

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
    'Strictly LLM-built/provisional Stage-1 D-112 v3 move structure and sequence discovery '
    '(G-05 precursor) on D-023-audited MV-75 (3,633 sents, PR #1514), MV-76 (ModernBERT-large, '
    'PR #1517), MV-78 (2,404 unseen sents, PR #1527), and MV-82 (zero-shot external validation, '
    'PR #1529; D-110, D-112, D-034, D-039). NOT a G-05 pass and NOT MV-46 final operator-edited '
    'scheme; carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-83 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 run.'
    ),
}
VERDICT_RULES = {
    'structure_verdict': {
        'order_beyond_stickiness_holds': (
            'cv_delta_nonself_ci_lo > 0.01 AND cv_delta_pos_ci_lo > 0.01 '
            'AND ext_delta_nonself > 0.0 AND ext_delta_pos > 0.0 '
            'AND (ext_delta_nonself_ci_lo > 0.0 OR ext_delta_pos_ci_lo > 0.0)'
        ),
        'stickiness_or_position_only': (
            'not order_beyond_stickiness_holds AND '
            '(cv_delta_bigram_ci_lo > 0.01 OR cv_delta_pos_ci_lo > 0.01)'
        ),
        'no_held_out_structure_detected': 'otherwise',
    },
    'student_structure_transfer': {
        'student_preserves_structure': (
            'transition_pearson_r >= 0.70 AND position_pearson_r >= 0.80 '
            'AND student_ext_delta_bigram_ci_lo > 0.0'
        ),
        'partial_student_transfer': (
            'not student_preserves_structure AND '
            '(transition_pearson_r >= 0.50 OR position_pearson_r >= 0.60) '
            'AND student_ext_delta_bigram > 0.0'
        ),
        'student_loses_structure': 'otherwise',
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
    """Extract the 9-class role vocabulary from plan.json (supports roles and heads.role.classes)."""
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

    raw_adj = 0
    raw_same_para = 0
    raw_cross_para = 0
    eligible_pos_ge3 = 0
    for sec_key, idxs in rows_by_sec.items():
        para_lens = sec_para_lens[sec_key]
        total_s = sum(para_lens)
        if total_s >= MIN_SECTION_SENTS_POS:
            eligible_pos_ge3 += 1
        sent_to_para: list[int] = []
        for p_i, plen in enumerate(para_lens):
            sent_to_para.extend([p_i] * plen)
        idxs_sorted = sorted(idxs)
        for a, b in zip(idxs_sorted, idxs_sorted[1:]):
            if b == a + 1:
                raw_adj += 1
                if sent_to_para[a] == sent_to_para[b]:
                    raw_same_para += 1
                else:
                    raw_cross_para += 1

    total_ctx_sents = sum(sum(v) for v in sec_para_lens.values())
    counts = {
        'docs': len(fold_of_doc),
        'sections': len(rows_by_sec),
        'sentences': n_rows,
        'total_context_sentences': total_ctx_sents,
        'raw_adj_pairs': raw_adj,
        'raw_same_para_pairs': raw_same_para,
        'raw_cross_para_pairs': raw_cross_para,
        'eligible_pos_sections_ge3': eligible_pos_ge3,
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
    """Verify pinned upstream files, zero overlap, 9/9 fold alignment, and structural counts ONLY."""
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

    # Structural section & table alignment ONLY (NEVER reads role/agreed_role/marks)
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
            'raw_adj_pairs': tbl75['counts']['raw_adj_pairs'] + tbl82['counts']['raw_adj_pairs'],
            'raw_same_para_pairs': tbl75['counts']['raw_same_para_pairs'] + tbl82['counts']['raw_same_para_pairs'],
            'raw_cross_para_pairs': tbl75['counts']['raw_cross_para_pairs'] + tbl82['counts']['raw_cross_para_pairs'],
            'eligible_pos_sections_ge3': (
                tbl75['counts']['eligible_pos_sections_ge3'] + tbl82['counts']['eligible_pos_sections_ge3']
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-83 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_structure_discovery verify-freeze --out {out}{rec_flag}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-83 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_structure_discovery run --out {out}{rec_flag}'
        ),
    }


def _seeds_dict() -> dict[str, int]:
    return {
        'cv_bootstrap': CV_BOOTSTRAP_SEED,
        'ext_bootstrap': EXT_BOOTSTRAP_SEED,
        'swap': SWAP_SEED,
        'swap_teacher_boot': SWAP_TEACHER_BOOT_SEED,
        'swap_student': SWAP_STUDENT_SEED,
        'swap_student_boot': SWAP_STUDENT_BOOT_SEED,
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
    """Execute MV-83 Step 1 freeze (pure CPU, ZERO label reads, ZERO np.load, strictly 1 private file)."""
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
            'not_g05_pass': True,
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-112, D-039). Strictly LLM-built provisional '
                'Stage-1 D-112 v3 move structure & sequence discovery (G-05 precursor) across 6,037 '
                'zero-overlap sentences (MV-75 3x bank + MV-78/MV-82 unseen external validation) and '
                'MV-76 zero-shot student structure transfer. Strict Step-1 blindness: zero real-data '
                'label/prediction reads, zero np.load calls, zero fits, zero LLM requests, $0.00 USD. '
                'NOT a G-05 pass, NOT MV-46 final scheme, decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'step2_run': False,
            'predictions_npz_loaded': False,
            'labels_inspected': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'laplace_alpha': LAPLACE_ALPHA,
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
    """Fail-closed verification of MV-83 Step 1 freeze (ZERO label reads, ZERO np.load)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv83/freeze.json')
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


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) ------

def assign_third(sentence_idx: int, total_frame_sentences: int) -> str | None:
    """Assign opening / middle / closing third for sections with >= 3 frame sentences."""
    if total_frame_sentences < MIN_SECTION_SENTS_POS:
        return None
    pos = sentence_idx / total_frame_sentences
    if pos < 1.0 / 3.0:
        return 'opening'
    if pos < 2.0 / 3.0:
        return 'middle'
    return 'closing'


def _load_records_with_roles(
    sections_path: Path,
    table_path: Path,
    *,
    fold_key: str,
    role_classes: list[str],
    source_kind: str,
) -> tuple[list[dict], dict[tuple[str, str], int], int]:
    """Load sentence records with agreed roles and structural paragraph/third metadata (Step 2 only)."""
    sec_para_lens, sec_order = _read_structural_sections(sections_path, f'{source_kind}/sections_compat.jsonl')
    sec_meta: dict[tuple[str, str], tuple[list[int], list[bool], int]] = {}
    sec_starts: dict[tuple[str, str], int] = {}
    cursor = 0
    for key in sec_order:
        para_lens = sec_para_lens[key]
        sent_to_para: list[int] = []
        sent_is_start: list[bool] = []
        for p_i, plen in enumerate(para_lens):
            for local_j in range(plen):
                sent_to_para.append(p_i)
                sent_is_start.append(local_j == 0)
        tot = sum(para_lens)
        sec_meta[key] = (sent_to_para, sent_is_start, tot)
        sec_starts[key] = cursor
        cursor += tot

    role_set = set(role_classes)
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
            sent_to_para, sent_is_start, tot = sec_meta[(doc, sec)]

            if source_kind == 'mv82':
                if 'agreed_role' in obj:
                    agreed = obj['agreed_role']
                else:
                    rc = obj.get('role') or {}
                    agreed = rc.get('A') if (rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
                role_val = agreed if agreed in role_set else None
            else:
                is_eval = (obj.get('use', 'main') == 'main' and obj.get('counts', True) is True)
                rc = obj.get('role') or {}
                agreed = rc.get('A') if (is_eval and rc.get('A') is not None and rc.get('A') == rc.get('B')) else None
                role_val = agreed if agreed in role_set else None

            records.append({
                'row_idx': row_idx,
                'doc': doc,
                'section': sec,
                'fold': fold,
                'sentence': sent,
                'para_idx': sent_to_para[sent],
                'is_para_start': sent_is_start[sent],
                'total_frame_sentences': tot,
                'third': assign_third(sent, tot),
                'role': role_val,
            })
    return records, sec_starts, cursor


def _group_sorted_sections(records: list[dict]) -> list[tuple[tuple[str, str], list[dict]]]:
    by_sec: dict[tuple[str, str], list[dict]] = {}
    for rec in records:
        by_sec.setdefault((rec['doc'], rec['section']), []).append(rec)
    out: list[tuple[tuple[str, str], list[dict]]] = []
    for key in sorted(by_sec):
        recs = sorted(by_sec[key], key=lambda r: r['sentence'])
        out.append((key, recs))
    return out


def fit_fold_model(
    train_records: list[dict],
    role_classes: list[str],
    *,
    alpha: float = LAPLACE_ALPHA,
) -> dict:
    """Fit exact deterministic Laplace-smoothed unigram, bigram, non-self bigram, and positional models."""
    k = len(role_classes)
    r2i = {r: i for i, r in enumerate(role_classes)}

    uni_c = np.zeros(k, dtype=np.float64)
    bi_c = np.zeros((k, k), dtype=np.float64)
    pos_c = np.zeros((len(POS_THIRDS), k), dtype=np.float64)
    pos_para_c = np.zeros((len(POS_THIRDS) * 2, k), dtype=np.float64)

    for _, recs in _group_sorted_sections(train_records):
        for r in recs:
            rv = r['role']
            if rv is None:
                continue
            ri = r2i[rv]
            uni_c[ri] += 1.0
            if r['third'] is not None:
                ti = THIRD_TO_IDX[r['third']]
                pos_c[ti, ri] += 1.0
                pos_para_c[ti * 2 + (1 if r['is_para_start'] else 0), ri] += 1.0
        for u, v in zip(recs, recs[1:]):
            if v['sentence'] == u['sentence'] + 1 and u['role'] is not None and v['role'] is not None:
                bi_c[r2i[u['role']], r2i[v['role']]] += 1.0

    # 1. Unigram
    p_uni = (uni_c + alpha) / (uni_c.sum() + k * alpha)
    log_p_uni = np.log(p_uni)

    # 2. Full Markov bigram
    row_sums = bi_c.sum(axis=1, keepdims=True)
    p_bi = (bi_c + alpha) / (row_sums + k * alpha)
    log_p_bi = np.log(p_bi)

    # 3. Non-self transition control (b != a)
    bi_ns_c = bi_c.copy()
    np.fill_diagonal(bi_ns_c, 0.0)
    ns_row_sums = bi_ns_c.sum(axis=1, keepdims=True)
    p_bi_ns = (bi_ns_c + alpha) / (ns_row_sums + (k - 1) * alpha)
    np.fill_diagonal(p_bi_ns, np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_p_bi_ns = np.log(p_bi_ns)

    # Exact conditional unigram null P_uni_ns(b | a) = P_uni(b) / (1 - P_uni(a)) for b != a
    p_uni_ns = p_uni[None, :] / (1.0 - p_uni[:, None])
    np.fill_diagonal(p_uni_ns, np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_p_uni_ns = np.log(p_uni_ns)

    # 4. Within-section positional model P(r | third) and P(r | third, is_para_start)
    p_pos = (pos_c + alpha) / (pos_c.sum(axis=1, keepdims=True) + k * alpha)
    log_p_pos = np.log(p_pos)

    p_pos_para = (pos_para_c + alpha) / (pos_para_c.sum(axis=1, keepdims=True) + k * alpha)
    log_p_pos_para = np.log(p_pos_para)

    return {
        'unigram_counts': uni_c,
        'bigram_counts': bi_c,
        'pos_counts': pos_c,
        'pos_para_counts': pos_para_c,
        'p_uni': p_uni,
        'log_p_uni': log_p_uni,
        'p_bi': p_bi,
        'log_p_bi': log_p_bi,
        'p_bi_ns': p_bi_ns,
        'log_p_bi_ns': log_p_bi_ns,
        'log_p_uni_ns': log_p_uni_ns,
        'p_pos': p_pos,
        'log_p_pos': log_p_pos,
        'p_pos_para': p_pos_para,
        'log_p_pos_para': log_p_pos_para,
    }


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


def evaluate_records(
    eval_records: list[dict],
    fold_models: dict[int, dict],
    role_classes: list[str],
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = CV_BOOTSTRAP_SEED,
) -> dict:
    """Evaluate held-out bigram, non-self, positional, and self-transition metrics with doc-cluster bootstrap."""
    r2i = {r: i for i, r in enumerate(role_classes)}
    all_docs = sorted({r['doc'] for r in eval_records})

    metric_names = (
        'delta_bigram',
        'delta_bigram_within_para',
        'delta_bigram_cross_para',
        'delta_nonself',
        'delta_nonself_within_para',
        'delta_nonself_cross_para',
        'delta_pos',
        'delta_pos_para',
        'self_transition_rate',
    )
    nums: dict[str, dict[str, float]] = {m: {d: 0.0 for d in all_docs} for m in metric_names}
    dens: dict[str, dict[str, float]] = {m: {d: 0.0 for d in all_docs} for m in metric_names}

    eval_role_counts = np.zeros(len(role_classes), dtype=np.float64)
    valid_sents = 0
    valid_pos_sents = 0
    valid_pairs = 0
    valid_self_pairs = 0
    valid_ns_pairs = 0
    valid_ns_same = 0
    valid_ns_cross = 0

    for _, recs in _group_sorted_sections(eval_records):
        for r in recs:
            rv = r['role']
            if rv is None:
                continue
            valid_sents += 1
            ri = r2i[rv]
            eval_role_counts[ri] += 1.0
            doc = r['doc']
            model = fold_models[r['fold']]
            if r['third'] is not None:
                valid_pos_sents += 1
                ti = THIRD_TO_IDX[r['third']]
                lift_pos = float(model['log_p_pos'][ti, ri] - model['log_p_uni'][ri])
                nums['delta_pos'][doc] += lift_pos
                dens['delta_pos'][doc] += 1.0

                pp_idx = ti * 2 + (1 if r['is_para_start'] else 0)
                lift_pp = float(model['log_p_pos_para'][pp_idx, ri] - model['log_p_uni'][ri])
                nums['delta_pos_para'][doc] += lift_pp
                dens['delta_pos_para'][doc] += 1.0

        for u, v in zip(recs, recs[1:]):
            if v['sentence'] != u['sentence'] + 1 or u['role'] is None or v['role'] is None:
                continue
            valid_pairs += 1
            doc = u['doc']
            model = fold_models[u['fold']]
            ai = r2i[u['role']]
            bi = r2i[v['role']]
            same_para = (u['para_idx'] == v['para_idx'])

            lift_bi = float(model['log_p_bi'][ai, bi] - model['log_p_uni'][bi])
            nums['delta_bigram'][doc] += lift_bi
            dens['delta_bigram'][doc] += 1.0
            bi_key = 'delta_bigram_within_para' if same_para else 'delta_bigram_cross_para'
            nums[bi_key][doc] += lift_bi
            dens[bi_key][doc] += 1.0

            dens['self_transition_rate'][doc] += 1.0
            if ai == bi:
                valid_self_pairs += 1
                nums['self_transition_rate'][doc] += 1.0
            else:
                valid_ns_pairs += 1
                lift_ns = float(model['log_p_bi_ns'][ai, bi] - model['log_p_uni_ns'][ai, bi])
                nums['delta_nonself'][doc] += lift_ns
                dens['delta_nonself'][doc] += 1.0
                if same_para:
                    valid_ns_same += 1
                    nums['delta_nonself_within_para'][doc] += lift_ns
                    dens['delta_nonself_within_para'][doc] += 1.0
                else:
                    valid_ns_cross += 1
                    nums['delta_nonself_cross_para'][doc] += lift_ns
                    dens['delta_nonself_cross_para'][doc] += 1.0

    # Use the exact same doc resampling sequence for all metrics in this split via identical seed
    boot = {
        m: _cluster_bootstrap_ratio(all_docs, nums[m], dens[m], draws=bootstrap_draws, seed=bootstrap_seed)
        for m in metric_names
    }
    emp_uni = eval_role_counts / eval_role_counts.sum() if eval_role_counts.sum() > 0 else np.zeros_like(eval_role_counts)
    unigram_expected_self = float(np.sum(emp_uni ** 2)) if eval_role_counts.sum() > 0 else None

    return {
        'counts': {
            'docs': len(all_docs),
            'valid_sentences': valid_sents,
            'valid_pos_sentences': valid_pos_sents,
            'valid_pairs': valid_pairs,
            'valid_self_pairs': valid_self_pairs,
            'valid_nonself_pairs': valid_ns_pairs,
            'valid_nonself_within_para': valid_ns_same,
            'valid_nonself_cross_para': valid_ns_cross,
        },
        'delta_bigram': boot['delta_bigram'],
        'delta_bigram_within_para': boot['delta_bigram_within_para'],
        'delta_bigram_cross_para': boot['delta_bigram_cross_para'],
        'delta_nonself': {
            'overall': boot['delta_nonself'],
            'within_paragraph': boot['delta_nonself_within_para'],
            'cross_paragraph': boot['delta_nonself_cross_para'],
        },
        'delta_pos': boot['delta_pos'],
        'delta_pos_para': boot['delta_pos_para'],
        'self_transition_rate': {
            **boot['self_transition_rate'],
            'unigram_expected': unigram_expected_self,
        },
    }


def _score_section_sequence(
    recs: list[dict],
    roles_override: list[str | None],
    model: dict,
    r2i: dict[str, int],
) -> tuple[float, float, float]:
    """Return (combined_ll, bigram_ll, pos_ll) for a section's sentence records."""
    bi_ll = 0.0
    pos_ll = 0.0
    for rec, rv in zip(recs, roles_override, strict=True):
        if rv is not None and rec['third'] is not None:
            pos_ll += float(model['log_p_pos'][THIRD_TO_IDX[rec['third']], r2i[rv]])
    for (u, ru), (v, rv) in zip(zip(recs, roles_override, strict=True), list(zip(recs, roles_override, strict=True))[1:]):
        if v['sentence'] == u['sentence'] + 1 and ru is not None and rv is not None:
            bi_ll += float(model['log_p_bi'][r2i[ru], r2i[rv]])
    return bi_ll + pos_ll, bi_ll, pos_ll


def _acc_from_diff(real_ll: float, swap_ll: float) -> float:
    diff = real_ll - swap_ll
    if diff > SWAP_TIE_ATOL:
        return 1.0
    if abs(diff) <= SWAP_TIE_ATOL:
        return 0.5
    return 0.0


def planted_swap_eval(
    eval_records: list[dict],
    fold_models: dict[int, dict],
    role_classes: list[str],
    *,
    swap_seed: int,
    boot_seed: int,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    fixed_pairs: dict[tuple[str, str], tuple[int, int]] | None = None,
) -> tuple[dict, dict[tuple[str, str], tuple[int, int]]]:
    """Planted-swap anomaly sanity check (G-05 precursor) on held-out MV-78 sections."""
    r2i = {r: i for i, r in enumerate(role_classes)}
    all_docs = sorted({r['doc'] for r in eval_records})
    rng = np.random.default_rng(swap_seed)

    selected_pairs: dict[tuple[str, str], tuple[int, int]] = {}
    nums = {k: {d: 0.0 for d in all_docs} for k in ('combined', 'bigram_only', 'position_only')}
    dens = {k: {d: 0.0 for d in all_docs} for k in ('combined', 'bigram_only', 'position_only')}
    n_sections = 0

    for sec_key, recs in _group_sorted_sections(eval_records):
        if fixed_pairs is not None:
            if sec_key not in fixed_pairs:
                continue
            sent_a, sent_b = fixed_pairs[sec_key]
            pos_map = {r['sentence']: idx for idx, r in enumerate(recs)}
            if sent_a not in pos_map or sent_b not in pos_map:
                continue
            idx_a, idx_b = pos_map[sent_a], pos_map[sent_b]
        else:
            valid_positions = [idx for idx, r in enumerate(recs) if r['role'] is not None]
            if len(valid_positions) < MIN_SECTION_VALID_SENTS_SWAP:
                continue
            distinct_roles = {recs[idx]['role'] for idx in valid_positions}
            if len(distinct_roles) < 2:
                continue
            cand_pairs = [
                (i, j)
                for p_a, i in enumerate(valid_positions)
                for j in valid_positions[p_a + 1:]
                if recs[i]['role'] != recs[j]['role']
            ]
            if not cand_pairs:
                continue
            idx_a, idx_b = cand_pairs[int(rng.integers(0, len(cand_pairs)))]
            selected_pairs[sec_key] = (recs[idx_a]['sentence'], recs[idx_b]['sentence'])

        real_roles = [r['role'] for r in recs]
        swapped_roles = list(real_roles)
        swapped_roles[idx_a], swapped_roles[idx_b] = swapped_roles[idx_b], swapped_roles[idx_a]

        model = fold_models[recs[0]['fold']]
        r_comb, r_bi, r_pos = _score_section_sequence(recs, real_roles, model, r2i)
        s_comb, s_bi, s_pos = _score_section_sequence(recs, swapped_roles, model, r2i)

        doc = recs[0]['doc']
        n_sections += 1
        for name, r_val, s_val in (
            ('combined', r_comb, s_comb),
            ('bigram_only', r_bi, s_bi),
            ('position_only', r_pos, s_pos),
        ):
            nums[name][doc] += _acc_from_diff(r_val, s_val)
            dens[name][doc] += 1.0

    summary = {
        'n_sections': n_sections,
        'combined': _cluster_bootstrap_ratio(all_docs, nums['combined'], dens['combined'], draws=bootstrap_draws, seed=boot_seed),
        'bigram_only': _cluster_bootstrap_ratio(all_docs, nums['bigram_only'], dens['bigram_only'], draws=bootstrap_draws, seed=boot_seed),
        'position_only': _cluster_bootstrap_ratio(all_docs, nums['position_only'], dens['position_only'], draws=bootstrap_draws, seed=boot_seed),
    }
    return summary, (fixed_pairs if fixed_pairs is not None else selected_pairs)


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    dx = x - x.mean()
    dy = y - y.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    val = float(np.sum(dx * dy) / denom)
    return val if math.isfinite(val) else None


def _average_ranks(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind='mergesort')
    sorted_vals = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman_rho(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2:
        return None
    return _pearson_r(_average_ranks(x), _average_ranks(y))


def _empirical_structure_matrices(
    records: list[dict],
    role_classes: list[str],
    *,
    alpha: float = LAPLACE_ALPHA,
) -> dict:
    """Compute Laplace-smoothed empirical transition log-lift matrix and 9x3 positional probability matrix."""
    fitted = fit_fold_model(records, role_classes, alpha=alpha)
    # log(P_bi_emp(b|a) / P_uni_emp(b))
    log_lift = fitted['log_p_bi'] - fitted['log_p_uni'][None, :]
    # 9 x 3 positional matrix P_emp(r | third)
    pos_9x3 = fitted['p_pos'].T  # shape (K, 3)
    return {
        'bigram_counts': fitted['bigram_counts'],
        'log_lift': log_lift,
        'pos_9x3': pos_9x3,
    }


def evaluate_verdicts(
    *,
    cv_delta_bigram_ci_lo: float | None,
    cv_delta_nonself_ci_lo: float | None,
    cv_delta_pos_ci_lo: float | None,
    ext_delta_nonself: float | None,
    ext_delta_nonself_ci_lo: float | None,
    ext_delta_pos: float | None,
    ext_delta_pos_ci_lo: float | None,
    transition_pearson_r: float | None,
    position_pearson_r: float | None,
    student_ext_delta_bigram: float | None,
    student_ext_delta_bigram_ci_lo: float | None,
) -> dict:
    """Apply exhaustive pre-registered MV-83 verdicts."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    if (
        _gt(cv_delta_nonself_ci_lo, 0.01)
        and _gt(cv_delta_pos_ci_lo, 0.01)
        and _gt(ext_delta_nonself, 0.0)
        and _gt(ext_delta_pos, 0.0)
        and (_gt(ext_delta_nonself_ci_lo, 0.0) or _gt(ext_delta_pos_ci_lo, 0.0))
    ):
        structure_verdict = 'order_beyond_stickiness_holds'
    elif _gt(cv_delta_bigram_ci_lo, 0.01) or _gt(cv_delta_pos_ci_lo, 0.01):
        structure_verdict = 'stickiness_or_position_only'
    else:
        structure_verdict = 'no_held_out_structure_detected'

    if (
        _ge(transition_pearson_r, 0.70)
        and _ge(position_pearson_r, 0.80)
        and _gt(student_ext_delta_bigram_ci_lo, 0.0)
    ):
        student_verdict = 'student_preserves_structure'
    elif (
        (_ge(transition_pearson_r, 0.50) or _ge(position_pearson_r, 0.60))
        and _gt(student_ext_delta_bigram, 0.0)
    ):
        student_verdict = 'partial_student_transfer'
    else:
        student_verdict = 'student_loses_structure'

    return {
        'structure_verdict': structure_verdict,
        'student_structure_transfer': student_verdict,
    }


def _derive_student_roles_from_npz(
    npz_path: Path,
    role_classes: list[str],
    *,
    expected_rows: int,
    eval_indices: list[int] | None = None,
    label: str,
) -> list[str]:
    """Derive argmax(mean(shared__role, axis=0), axis=-1) predicted role strings from npz."""
    with np.load(npz_path) as npz:
        if 'shared__role' not in npz:
            raise SystemExit(f'refused: {label} missing shared__role array')
        arr = np.asarray(npz['shared__role'], dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != len(role_classes):
        raise SystemExit(f'refused: {label} shared__role unexpected shape {arr.shape}')
    if not np.all(np.isfinite(arr)):
        raise SystemExit(f'refused: {label} shared__role contains non-finite values')

    if eval_indices is not None and arr.shape[1] != expected_rows:
        if max(eval_indices, default=-1) >= arr.shape[1]:
            raise SystemExit(f'refused: {label} shared__role length {arr.shape[1]} too small for eval_indices')
        arr = arr[:, eval_indices, :]
    elif arr.shape[1] != expected_rows:
        raise SystemExit(f'refused: {label} shared__role length {arr.shape[1]} != expected {expected_rows}')

    mean_probs = arr.mean(axis=0)
    pred_idx = np.argmax(mean_probs, axis=-1)
    return [role_classes[int(i)] for i in pred_idx]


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
    """Execute MV-83 Step 2 (ONLY after Step 1 passes D-034 review & merges to main)."""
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
    alpha = float(vf['freeze']['laplace_alpha'])

    mv75_records, mv75_sec_starts, mv75_total_ctx = _load_records_with_roles(
        Path(mv75_dir) / 'sections_compat.jsonl',
        Path(mv75_dir) / 'table_compat.jsonl',
        fold_key='fold',
        role_classes=role_classes,
        source_kind='mv75',
    )
    mv82_records, _, _ = _load_records_with_roles(
        Path(mv82_dir) / 'sections_compat.jsonl',
        Path(mv82_dir) / 'table_compat.jsonl',
        fold_key='mv75_fold',
        role_classes=role_classes,
        source_kind='mv82',
    )

    # Fit strict leakage-free MV-75 teacher fold models (fold != k)
    teacher_fold_models = {
        k: fit_fold_model([r for r in mv75_records if r['fold'] != k], role_classes, alpha=alpha)
        for k in range(N_FOLDS)
    }

    # 1. MV-75 internal 5-fold CV
    mv75_cv = evaluate_records(
        mv75_records,
        teacher_fold_models,
        role_classes,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=CV_BOOTSTRAP_SEED,
    )

    # 2. MV-78 external teacher evaluation (scored strictly by MV-75 fold != k models)
    mv78_ext = evaluate_records(
        mv82_records,
        teacher_fold_models,
        role_classes,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=EXT_BOOTSTRAP_SEED,
    )

    # 3. Derive MV-76 zero-shot predicted roles on MV-78 (2,404 sentences) and OOF on MV-75 (3,633 sentences)
    mv82_student_roles = _derive_student_roles_from_npz(
        Path(mv82_dir) / 'mv76_predictions.npz',
        role_classes,
        expected_rows=len(mv82_records),
        label='mv82/mv76_predictions.npz',
    )
    mv82_student_records = [
        {**r, 'role': pred_role}
        for r, pred_role in zip(mv82_records, mv82_student_roles, strict=True)
    ]

    mv75_eval_indices = [mv75_sec_starts[(r['doc'], r['section'])] + r['sentence'] for r in mv75_records]
    mv75_oof_student_roles = _derive_student_roles_from_npz(
        Path(mv76_dir) / 'predictions.npz',
        role_classes,
        expected_rows=len(mv75_records),
        eval_indices=mv75_eval_indices,
        label='mv76/predictions.npz',
    )
    mv75_student_records = [
        {**r, 'role': pred_role}
        for r, pred_role in zip(mv75_records, mv75_oof_student_roles, strict=True)
    ]
    student_oof_fold_models = {
        k: fit_fold_model([r for r in mv75_student_records if r['fold'] != k], role_classes, alpha=alpha)
        for k in range(N_FOLDS)
    }

    # 4. Planted-swap anomaly sanity check (G-05 precursor) on MV-78
    swap_teacher, teacher_pairs = planted_swap_eval(
        mv82_records,
        teacher_fold_models,
        role_classes,
        swap_seed=SWAP_SEED,
        boot_seed=SWAP_TEACHER_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
    )
    swap_student_on_teacher_pairs, _ = planted_swap_eval(
        mv82_student_records,
        teacher_fold_models,
        role_classes,
        swap_seed=SWAP_SEED,
        boot_seed=SWAP_TEACHER_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
        fixed_pairs=teacher_pairs,
    )
    swap_student_own_pairs, _ = planted_swap_eval(
        mv82_student_records,
        teacher_fold_models,
        role_classes,
        swap_seed=SWAP_STUDENT_SEED,
        boot_seed=SWAP_STUDENT_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
    )

    # 5. Zero-shot student structure transfer (MV-76 on MV-78)
    emp_teacher = _empirical_structure_matrices(mv82_records, role_classes, alpha=alpha)
    emp_student = _empirical_structure_matrices(mv82_student_records, role_classes, alpha=alpha)

    tc = emp_teacher['bigram_counts']
    min_cell_used = MIN_CELL_COUNT_PRIMARY
    mask = tc >= MIN_CELL_COUNT_PRIMARY
    if int(mask.sum()) < MIN_QUALIFYING_CELLS:
        min_cell_used = MIN_CELL_COUNT_FALLBACK
        mask = tc >= MIN_CELL_COUNT_FALLBACK

    t_vals = emp_teacher['log_lift'][mask]
    s_vals = emp_student['log_lift'][mask]
    trans_pearson = _pearson_r(t_vals, s_vals)
    trans_spearman = _spearman_rho(t_vals, s_vals)

    pos_t_flat = emp_teacher['pos_9x3'].ravel()
    pos_s_flat = emp_student['pos_9x3'].ravel()
    pos_pearson = _pearson_r(pos_t_flat, pos_s_flat)
    pos_spearman = _spearman_rho(pos_t_flat, pos_s_flat)

    student_ext_by_teacher = evaluate_records(
        mv82_student_records,
        teacher_fold_models,
        role_classes,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=EXT_BOOTSTRAP_SEED,
    )
    student_ext_by_oof_student = evaluate_records(
        mv82_student_records,
        student_oof_fold_models,
        role_classes,
        bootstrap_draws=bootstrap_draws,
        bootstrap_seed=EXT_BOOTSTRAP_SEED,
    )

    verdicts = evaluate_verdicts(
        cv_delta_bigram_ci_lo=mv75_cv['delta_bigram']['ci_lo'],
        cv_delta_nonself_ci_lo=mv75_cv['delta_nonself']['overall']['ci_lo'],
        cv_delta_pos_ci_lo=mv75_cv['delta_pos']['ci_lo'],
        ext_delta_nonself=mv78_ext['delta_nonself']['overall']['figure'],
        ext_delta_nonself_ci_lo=mv78_ext['delta_nonself']['overall']['ci_lo'],
        ext_delta_pos=mv78_ext['delta_pos']['figure'],
        ext_delta_pos_ci_lo=mv78_ext['delta_pos']['ci_lo'],
        transition_pearson_r=trans_pearson,
        position_pearson_r=pos_pearson,
        student_ext_delta_bigram=student_ext_by_teacher['delta_bigram']['figure'],
        student_ext_delta_bigram_ci_lo=student_ext_by_teacher['delta_bigram']['ci_lo'],
    )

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
        'seeds': _seeds_dict(),
        'role_classes': role_classes,
        'structural_counts': vf['structural_counts'],
        'mv75_total_context_sentences': mv75_total_ctx,
        'mv75_cv': mv75_cv,
        'mv78_external': mv78_ext,
        'planted_swap': {
            'teacher': swap_teacher,
            'student_on_teacher_pairs': swap_student_on_teacher_pairs,
            'student_on_own_pairs': swap_student_own_pairs,
        },
        'student_transfer': {
            'transition_correlation': {
                'pearson_r': trans_pearson,
                'spearman_rho': trans_spearman,
                'min_teacher_cell_count_used': min_cell_used,
                'n_qualifying_cells': int(mask.sum()),
            },
            'position_correlation': {
                'pearson_r': pos_pearson,
                'spearman_rho': pos_spearman,
                'n_cells': int(pos_t_flat.size),
            },
            'mv78_scored_by_mv75_teacher': student_ext_by_teacher,
            'mv78_scored_by_mv76_oof_student_diagnostic': student_ext_by_oof_student,
        },
        'verdicts': verdicts,
    }
    res_path = out / 'results.json'
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='MV-83: D-112 v3 Stage-1 Move Structure & Sequence Discovery (G-05 precursor).')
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
