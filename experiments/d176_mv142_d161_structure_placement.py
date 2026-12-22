"""MV-142 (D-176): Stage-1 move structure, sequence, and paragraph-placement verification on the
frozen D-161 scheme and MV-141-cleared MV-135 production serve bundle.

Reuses the exact structure/sequence primitives from ``experiments/d112_structure_discovery.py``
(``MV-83``) and role-only paragraph cohesion / planted cross-paragraph misplacement primitives
from ``experiments/d112_placement_discovery.py`` (``MV-85``) without modifying any prior module.

Strictly LLM-built and provisional (D-034, D-023, D-039, D-050, D-102, D-161, D-171, D-176):
no person judged a sentence, NOT a ``G-05`` pass, changes no flag/gate/default, pure CPU only,
``$0.00`` USD, zero GPU/LLM/network calls, and locked ``test_half`` is completely untouched.

Strict Step 1 blindness invariant: ``freeze`` and ``verify-freeze`` ONLY hash pinned upstream
files as raw bytes and verify structural metadata/index/fold/overlap integrity. They NEVER read
or aggregate real role labels or model probability arrays and NEVER call ``numpy.load``. Step 1
writes strictly 1 private file: ``/work/embed-write/output/moves/mv142-r313/freeze.json``.

Caller: its own command line, unwired in product code by design::

    python -m experiments.d176_mv142_d161_structure_placement freeze
    python -m experiments.d176_mv142_d161_structure_placement verify-freeze [--allow-step2]
    python -m experiments.d176_mv142_d161_structure_placement run

Memory: O(N) over 6,037 discovery + 3,360 public sentences, <100 MB RAM.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments import d112_placement_discovery as pd
from experiments import d112_structure_discovery as sd
from experiments import d119_mv122_production_checkpoint as mv122
from experiments import d159_relabel as rl
from experiments import move_tagger_multi as mtm

ROW = 'MV-142'
GATE = 'd176_mv142_d161_structure_placement'
DECISION = 'D-176'
VERSION = 'd176-mv142-d161-structure-placement-v1'
REPO = Path(__file__).resolve().parents[1]

ROLE_CLASSES = tuple(mv122.ROLE_CLASSES)
NUM_ROLES = len(ROLE_CLASSES)
N_FOLDS = 5
LAPLACE_ALPHA = 1.0
BOOTSTRAP_DRAWS = 2000
TIE_ATOL = 1e-12
MIN_PARA_SENTS = 2
MIN_ELIGIBLE_PARAS = 2

# Deterministic seeds (Part A: 142100-142499, Part B: 142500-142899)
DISCOVERY_BOOT_SEED = 142100
PUBLIC_BOOT_SEED = 142200
DISCOVERY_SWAP_SEED = 142300
DISCOVERY_SWAP_BOOT_SEED = 142301
DISCOVERY_SWAP_STUDENT_SEED = 142302
DISCOVERY_SWAP_STUDENT_BOOT_SEED = 142303
PUBLIC_SWAP_SEED = 142400
PUBLIC_SWAP_BOOT_SEED = 142401
PUBLIC_SWAP_STUDENT_SEED = 142402
PUBLIC_SWAP_STUDENT_BOOT_SEED = 142403

DISCOVERY_PLACE_BOOT_SEED = 142500
PUBLIC_PLACE_BOOT_SEED = 142600
DISCOVERY_INTRUDER_TEACHER_SEED = 142700
DISCOVERY_INTRUDER_TEACHER_BOOT_SEED = 142701
DISCOVERY_INTRUDER_STUDENT_SEED = 142702
DISCOVERY_INTRUDER_STUDENT_BOOT_SEED = 142703
PUBLIC_INTRUDER_TEACHER_SEED = 142800
PUBLIC_INTRUDER_TEACHER_BOOT_SEED = 142801
PUBLIC_INTRUDER_STUDENT_SEED = 142802
PUBLIC_INTRUDER_STUDENT_BOOT_SEED = 142803

STEP1_FILES = frozenset({'freeze.json'})
STEP2_ALLOWED_FILES = frozenset({'freeze.json', 'results.json'})

DEFAULT_EXPECTED_SHA256: dict[str, str] = {
    'mv134/table-discovery.jsonl': '1c7eb69cb35ba4326d9809c795f2402a856661ad3163880ecc25afb64b1f3c9e',
    'mv134/table-public.jsonl': '665f29fd790b0f57d6f99db3c4a081fbbd0542ee23e7a547e8e09c9344bde2c7',
    'mv135/results.json': 'ac5f641aa4f62125ae321b6e36e63356562472ce6309305fcf5d9dac301bd79a',
    'mv135/score/score.json': '6c78147f957e930fdfd9691425c10b1c7f4416abc8d44fe56096d16015b1bc5a',
    'mv135/score/predictions.npz': 'fded353a9d355e5ab582e131ca7b97938ac939bca914692ac3acd7a5c9c016b1',
    'mv141/predictions.npz': '50283f3a8488f3ae6922bcff2e5fb96b37287760323f3e761de36f6ac1ac9320',
    'mv141/results.json': '2ee9083c5bd2c2bc3497e015574e00b85ce44e8d11f8bd43b2df0c9c479016ad',
    'mv141/score_meta.json': '8b2d34be3c531f61e0c7124240df272ed77f52e7eec5d1ffb081d1df14d79de7',
    'mv84/sections_compat.jsonl': '276967a7f874e85bd39d0a7f0468895d5727b4ec741246067f443fda5e6ad8f1',
    'mv84/plan.json': 'b50c85d0c1b207072b69b0e0f165de5b975ec9f5a7c2ad03dad25b0a9195a20a',
    'ood01/sections.jsonl': '9a52c5401b1eac98b7ee60f12cb4e8ac2a3fabd88de15803ef4035a707f4b8dc',
    'mv40/freeze.json': 'dcb842787fd07815689e31095e7984c8f64a74a64ef4621620661181f7bc2588',
    'mv33/freeze.json': 'a6baae5f0973c22e0b95c72c83221c1b58390742d4a271b08ed08107cea32e7b',
}

DISCLAIMER = (
    'LLM-built and provisional (D-034, D-023, D-039, D-161, D-171, D-176): both discovery and '
    'public OOD-01 reference roles are two local language models agreeing (MV-134), and student '
    'predictions come from MV-135 OOF and MV-141 production serve bundle. No person judged a '
    'sentence, NOT a G-05 pass, unwired by design, changes no flag/gate/default, pure CPU ($0.00 '
    'USD), and locked private test_half is completely untouched.'
)

VERDICT_RULES = {
    'structure_verdict': {
        'order_beyond_stickiness_holds': (
            'discovery_cv teacher delta_nonself ci_lo > 0.0 AND discovery_cv teacher delta_pos ci_lo > 0.0 '
            'AND public_ood teacher delta_nonself ci_lo > 0.0 AND public_ood teacher delta_pos ci_lo > 0.0'
        ),
        'stickiness_or_position_only': (
            'not order_beyond_stickiness_holds AND ('
            'discovery_cv delta_bigram ci_lo > 0.0 OR discovery_cv delta_pos ci_lo > 0.0 OR '
            'public_ood delta_bigram ci_lo > 0.0 OR public_ood delta_pos ci_lo > 0.0)'
        ),
        'no_held_out_structure_detected': 'otherwise',
    },
    'placement_verdict': {
        'placement_holds_and_transfers': (
            'teacher AND student_soft home_pair_acc ci_lo > 0.55 AND intruder_auc ci_lo > 0.55 '
            'on BOTH discovery_cv AND public_ood'
        ),
        'teacher_only_or_partial': (
            'not placement_holds_and_transfers AND ('
            '(teacher home_pair_acc ci_lo > 0.55 AND teacher intruder_auc ci_lo > 0.55 on at least one split) OR '
            '(student_soft home_pair_acc ci_lo > 0.55 AND student_soft intruder_auc ci_lo > 0.55 on at least one split))'
        ),
        'placement_not_shown': 'otherwise',
    },
    'student_structure_transfer': {
        'student_preserves_structure': (
            'teacher-vs-student transition log-lift pearson_r >= 0.85 AND positional pearson_r >= 0.90 '
            'on BOTH discovery_cv AND public_ood'
        ),
        'partial_student_transfer': (
            'not student_preserves_structure AND ('
            'any of discovery_cv/public_ood transition pearson_r >= 0.70 OR positional pearson_r >= 0.70)'
        ),
        'student_loses_structure': 'otherwise',
    },
}


class At(NamedTuple):
    """All pinned input and output paths for MV-142. Only ``out`` is ever written."""
    out: Path
    mv134_dir: Path
    mv135_dir: Path
    mv141_dir: Path
    mv84_dir: Path
    ood_dir: Path
    mv40_freeze: Path
    mv33_freeze: Path
    expected_sha256: dict[str, str] | None = DEFAULT_EXPECTED_SHA256


PRODUCTION = At(
    out=mv122.MOVES / 'mv142-r313',
    mv134_dir=mv122.MOVES / 'mv134-r313',
    mv135_dir=mv122.MOVES / 'mv135-r313',
    mv141_dir=mv122.MOVES / 'mv141-r313',
    mv84_dir=mv122.MOVES / 'mv84-r313',
    ood_dir=Path('/work/embed-write/output/public-ood-eval'),
    mv40_freeze=mv122.MOVES / 'mv40-r313' / 'freeze.json',
    mv33_freeze=mv122.MOVES / 'mv33-r313' / 'freeze.json',
)


def _refuse(msg: str) -> SystemExit:
    return SystemExit(f'refused: {msg}')


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _code_hashes() -> dict[str, str]:
    modules = (
        Path(__file__),
        Path(sd.__file__),
        Path(pd.__file__),
        Path(mtm.__file__),
        Path(mv122.__file__),
        Path(rl.__file__),
    )
    out: dict[str, str] = {}
    for p in modules:
        try:
            rel = str(p.resolve().relative_to(REPO))
        except ValueError:
            rel = p.name
        out[rel] = mtm._sha256_file(p)
    return dict(sorted(out.items()))


def _seeds_dict() -> dict[str, int]:
    return {
        'discovery_boot': DISCOVERY_BOOT_SEED,
        'public_boot': PUBLIC_BOOT_SEED,
        'discovery_swap': DISCOVERY_SWAP_SEED,
        'discovery_swap_boot': DISCOVERY_SWAP_BOOT_SEED,
        'discovery_swap_student': DISCOVERY_SWAP_STUDENT_SEED,
        'discovery_swap_student_boot': DISCOVERY_SWAP_STUDENT_BOOT_SEED,
        'public_swap': PUBLIC_SWAP_SEED,
        'public_swap_boot': PUBLIC_SWAP_BOOT_SEED,
        'public_swap_student': PUBLIC_SWAP_STUDENT_SEED,
        'public_swap_student_boot': PUBLIC_SWAP_STUDENT_BOOT_SEED,
        'discovery_place_boot': DISCOVERY_PLACE_BOOT_SEED,
        'public_place_boot': PUBLIC_PLACE_BOOT_SEED,
        'discovery_intruder_teacher': DISCOVERY_INTRUDER_TEACHER_SEED,
        'discovery_intruder_teacher_boot': DISCOVERY_INTRUDER_TEACHER_BOOT_SEED,
        'discovery_intruder_student': DISCOVERY_INTRUDER_STUDENT_SEED,
        'discovery_intruder_student_boot': DISCOVERY_INTRUDER_STUDENT_BOOT_SEED,
        'public_intruder_teacher': PUBLIC_INTRUDER_TEACHER_SEED,
        'public_intruder_teacher_boot': PUBLIC_INTRUDER_TEACHER_BOOT_SEED,
        'public_intruder_student': PUBLIC_INTRUDER_STUDENT_SEED,
        'public_intruder_student_boot': PUBLIC_INTRUDER_STUDENT_BOOT_SEED,
    }


def _pinned_paths(at: At) -> dict[str, Path]:
    return {
        'mv134/table-discovery.jsonl': Path(at.mv134_dir) / 'table-discovery.jsonl',
        'mv134/table-public.jsonl': Path(at.mv134_dir) / 'table-public.jsonl',
        'mv135/results.json': Path(at.mv135_dir) / 'results.json',
        'mv135/score/score.json': Path(at.mv135_dir) / 'score' / 'score.json',
        'mv135/score/predictions.npz': Path(at.mv135_dir) / 'score' / 'predictions.npz',
        'mv141/predictions.npz': Path(at.mv141_dir) / 'predictions.npz',
        'mv141/results.json': Path(at.mv141_dir) / 'results.json',
        'mv141/score_meta.json': Path(at.mv141_dir) / 'score_meta.json',
        'mv84/sections_compat.jsonl': Path(at.mv84_dir) / 'sections_compat.jsonl',
        'mv84/plan.json': Path(at.mv84_dir) / 'plan.json',
        'ood01/sections.jsonl': Path(at.ood_dir) / 'sections.jsonl',
        'mv40/freeze.json': Path(at.mv40_freeze),
        'mv33/freeze.json': Path(at.mv33_freeze),
    }


def _read_structural_table_meta(
    path: Path,
    label: str,
    sec_para_lens: dict[tuple[str, str], list[int]],
    *,
    require_fold: bool,
) -> dict:
    """Read ONLY structural doc/section/sentence/fold metadata (NEVER touches role or marks)."""
    p = Path(path)
    if not p.is_file():
        raise _refuse(f'{label} is missing')

    seen_keys: set[tuple[str, str, int]] = set()
    ordered_keys: list[list[object]] = []
    rows_by_sec: dict[tuple[str, str], list[int]] = {}
    docs_set: set[str] = set()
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

            sec_key = (doc, sec)
            if sec_key not in sec_para_lens:
                raise _refuse(f'{label} line {i} references unknown section')
            total_s = sum(sec_para_lens[sec_key])
            if sent >= total_s:
                raise _refuse(f'{label} line {i} sentence index {sent} >= {total_s}')

            row_key = (doc, sec, sent)
            if row_key in seen_keys:
                raise _refuse(f'{label} line {i} duplicate sentence key')
            seen_keys.add(row_key)
            ordered_keys.append([doc, sec, sent])
            docs_set.add(doc)

            if require_fold:
                fold = mtm._req(obj, 'fold', lambda x: mtm._is_int(x) and 0 <= x < N_FOLDS, f'{label} line {i}')
                if doc in fold_of_doc and fold_of_doc[doc] != fold:
                    raise _refuse(f'{label} line {i} inconsistent fold for document')
                fold_of_doc[doc] = fold
                fold_docs[fold].add(doc)
                fold_sents[fold] += 1

            rows_by_sec.setdefault(sec_key, []).append(sent)
            n_rows += 1

    if n_rows == 0:
        raise _refuse(f'{label} is empty')

    raw_adj = 0
    raw_same_para = 0
    raw_cross_para = 0
    eligible_pos_ge3 = 0
    raw_multi_para_secs = 0
    raw_elig_paras = 0

    for sec_key, idxs in rows_by_sec.items():
        para_lens = sec_para_lens[sec_key]
        total_s = sum(para_lens)
        if total_s >= sd.MIN_SECTION_SENTS_POS:
            eligible_pos_ge3 += 1
        sent_to_para: list[int] = []
        for p_i, plen in enumerate(para_lens):
            sent_to_para.extend([p_i] * plen)
        para_counts: dict[int, int] = {}
        for idx in idxs:
            p_i = sent_to_para[idx]
            para_counts[p_i] = para_counts.get(p_i, 0) + 1
        ep = sum(1 for c in para_counts.values() if c >= MIN_PARA_SENTS)
        if ep >= MIN_ELIGIBLE_PARAS:
            raw_multi_para_secs += 1
            raw_elig_paras += ep

        idxs_sorted = sorted(idxs)
        for a, b in zip(idxs_sorted, idxs_sorted[1:]):
            if b == a + 1:
                raw_adj += 1
                if sent_to_para[a] == sent_to_para[b]:
                    raw_same_para += 1
                else:
                    raw_cross_para += 1

    counts: dict = {
        'docs': len(docs_set),
        'sections': len(rows_by_sec),
        'sentences': n_rows,
        'raw_adj_pairs': raw_adj,
        'raw_same_para_pairs': raw_same_para,
        'raw_cross_para_pairs': raw_cross_para,
        'eligible_pos_sections_ge3': eligible_pos_ge3,
        'raw_multi_para_sections': raw_multi_para_secs,
        'raw_multi_para_eligible_paragraphs': raw_elig_paras,
    }
    if require_fold:
        counts['fold_counts'] = {
            str(f): {'documents': len(fold_docs[f]), 'sentences': fold_sents[f]}
            for f in range(N_FOLDS)
        }
    return {
        'docs': docs_set,
        'active_sections': set(rows_by_sec),
        'keys_sha256': mtm._sha256_obj(ordered_keys),
        'counts': counts,
    }


# --- Step 1: verify_inputs, freeze, verify_freeze (ZERO label reads, ZERO np.load) ------------------------------

def verify_inputs(at: At = PRODUCTION) -> dict:
    """Verify all pinned SHA-256 digests, metadata links, isolation, and structural counts ONLY."""
    paths = _pinned_paths(at)
    exp = at.expected_sha256 or {}
    upstream_sha256: dict[str, str] = {}
    for key, fpath in paths.items():
        if not fpath.is_file():
            raise _refuse(f'pinned input {key} is missing: {fpath}')
        digest = mtm._sha256_file(fpath)
        if key in exp and digest != exp[key]:
            raise _refuse(f'pinned input {key} sha256 mismatch (got {digest}, expected {exp[key]})')
        upstream_sha256[key] = digest

    # Verify plan.json structural schema & role classes
    plan_doc = mtm._load_json(paths['mv84/plan.json'], 'mv84/plan.json')
    plan_roles = tuple(sd._extract_role_classes(plan_doc, 'mv84'))
    if plan_roles != ROLE_CLASSES:
        raise _refuse(f'mv84/plan.json role classes {plan_roles} != expected {ROLE_CLASSES}')
    if plan_doc.get('folds') != N_FOLDS:
        raise _refuse(f'mv84/plan.json folds must be {N_FOLDS}')

    # Verify structural sections & tables (NEVER reads role/marks)
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(
        paths['mv84/sections_compat.jsonl'], 'mv84/sections_compat.jsonl',
    )
    pub_sec_lens, _ = sd._read_structural_sections(paths['ood01/sections.jsonl'], 'ood01/sections.jsonl')
    disc_meta = _read_structural_table_meta(
        paths['mv134/table-discovery.jsonl'], 'mv134/table-discovery.jsonl', disc_sec_lens, require_fold=True,
    )
    pub_meta = _read_structural_table_meta(
        paths['mv134/table-public.jsonl'], 'mv134/table-public.jsonl', pub_sec_lens, require_fold=False,
    )
    plan_total_sents = sum(sum(disc_sec_lens[k]) for k in disc_sec_order if k in disc_meta['active_sections'])

    # Verify MV-135 score.json & MV-141 score_meta.json hash/size links (ZERO np.load)
    sc135 = mtm._load_json(paths['mv135/score/score.json'], 'mv135/score/score.json')
    if sc135.get('predictions_sha256') != upstream_sha256['mv135/score/predictions.npz']:
        raise _refuse('mv135/score/score.json predictions_sha256 mismatch')
    sc135_lbl_sha = ((sc135.get('labels') or {}).get('sha256') or {})
    if sc135_lbl_sha.get('table-discovery.jsonl') != upstream_sha256['mv134/table-discovery.jsonl']:
        raise _refuse('mv135/score/score.json table-discovery.jsonl sha256 mismatch')
    if sc135_lbl_sha.get('table-public.jsonl') != upstream_sha256['mv134/table-public.jsonl']:
        raise _refuse('mv135/score/score.json table-public.jsonl sha256 mismatch')
    if sc135.get('private_sentences') != plan_total_sents:
        raise _refuse(
            f'mv135/score/score.json private_sentences ({sc135.get("private_sentences")}) '
            f'!= mv84/plan.json total ({plan_total_sents})'
        )
    if sc135.get('public_sentences') != pub_meta['counts']['sentences']:
        raise _refuse('mv135/score/score.json public_sentences mismatch')
    if sc135.get('public_keys_sha256') != pub_meta['keys_sha256']:
        raise _refuse('mv135/score/score.json public_keys_sha256 mismatch')

    sm141 = mtm._load_json(paths['mv141/score_meta.json'], 'mv141/score_meta.json')
    if sm141.get('predictions_sha256') != upstream_sha256['mv141/predictions.npz']:
        raise _refuse('mv141/score_meta.json predictions_sha256 mismatch')
    if sm141.get('public_keys_sha256') != pub_meta['keys_sha256']:
        raise _refuse('mv141/score_meta.json public_keys_sha256 mismatch')
    if sm141.get('n_sentences') != pub_meta['counts']['sentences']:
        raise _refuse('mv141/score_meta.json n_sentences mismatch')
    if sm141.get('n_documents') != pub_meta['counts']['docs']:
        raise _refuse('mv141/score_meta.json n_documents mismatch')

    # Strict isolation: 0 overlap with test_half (29), mv33 (7), and discovery vs public
    mv40_doc = mtm._load_json(paths['mv40/freeze.json'], 'mv40/freeze.json')
    test_order = (mv40_doc.get('test') or {}).get('order') or []
    test_half_docs = {s['section'][0] for s in test_order}
    if not test_half_docs:
        raise _refuse('mv40/freeze.json missing test.order')

    mv33_doc = mtm._load_json(paths['mv33/freeze.json'], 'mv33/freeze.json')
    mv33_docs = {s['key'][0] for s in (mv33_doc.get('sections') or [])}
    if not mv33_docs:
        raise _refuse('mv33/freeze.json missing sections')

    disc_docs = disc_meta['docs']
    pub_docs = pub_meta['docs']
    all_eval_docs = disc_docs | pub_docs

    disc_pub_ov = len(disc_docs & pub_docs)
    th_ov = len(all_eval_docs & test_half_docs)
    mv33_ov = len(all_eval_docs & mv33_docs)

    if disc_pub_ov != 0:
        raise _refuse(f'discovery and public OOD-01 share {disc_pub_ov} document(s)')
    if th_ov != 0:
        raise _refuse(f'evaluated documents overlap locked test_half by {th_ov} document(s)')
    if mv33_ov != 0:
        raise _refuse(f'evaluated documents overlap MV-33 by {mv33_ov} document(s)')

    isolation = {
        'discovery_docs': len(disc_docs),
        'public_docs': len(pub_docs),
        'test_half_docs_checked': len(test_half_docs),
        'mv33_docs_checked': len(mv33_docs),
        'discovery_public_overlap': disc_pub_ov,
        'test_half_overlap': th_ov,
        'mv33_overlap': mv33_ov,
    }
    structural_counts = {
        'discovery': {
            **disc_meta['counts'],
            'plan_context_sentences': plan_total_sents,
        },
        'public_ood': pub_meta['counts'],
    }
    return {
        'upstream_sha256': upstream_sha256,
        'role_classes': list(ROLE_CLASSES),
        'isolation': isolation,
        'structural_counts': structural_counts,
    }


def _step2_commands(out: Path) -> dict[str, str]:
    return {
        'verify_freeze': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 5m -n "embed-write MV-142 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} verify-freeze --out {out}'
        ),
        'run': (
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 10m -n "embed-write MV-142 Step 2 run" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 '
            'PYTHONDONTWRITEBYTECODE=1 LLAMASWAP_URL=http://127.0.0.1:9 LLAMASWAP_API_KEY=none '
            f'/work/embed-write/.venv/bin/python -m experiments.{GATE} run --out {out}'
        ),
    }


def _freeze_body(at: At) -> dict:
    verified = verify_inputs(at)
    return {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional': True,
        'not_g05_pass': True,
        'disclaimer': DISCLAIMER,
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
        'laplace_alpha': LAPLACE_ALPHA,
        'bootstrap_draws': BOOTSTRAP_DRAWS,
        'seeds': _seeds_dict(),
        'role_classes': verified['role_classes'],
        'isolation': verified['isolation'],
        'structural_counts': verified['structural_counts'],
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': _code_hashes(),
        'verdict_rules': VERDICT_RULES,
        'step2_commands': _step2_commands(Path(at.out)),
    }


def freeze(at: At = PRODUCTION) -> dict:
    """Execute MV-142 Step 1 blind freeze (pure CPU, ZERO label reads, ZERO np.load, 1 file only)."""
    out = Path(at.out)
    resolved_out = out.resolve()
    if resolved_out.is_relative_to(REPO) and not resolved_out.is_relative_to(REPO / 'output'):
        raise _refuse('output folder must lie outside tracked repository files (use output/...)')
    frz_path = out / 'freeze.json'
    if frz_path.exists():
        raise _refuse('freeze.json already exists')

    body = _freeze_body(at)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    mtm._atomic_json(frz_path, body)
    files = sorted(p.name for p in out.iterdir())
    if set(files) != STEP1_FILES:
        raise _refuse(f'unexpected files in {out}: {files}')
    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'code_sha256': body['code_sha256'],
        'isolation': body['isolation'],
        'structural_counts': body['structural_counts'],
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
        'cloud_spend_usd': 0.0,
    }


def verify_freeze(at: At = PRODUCTION, *, allow_step2: bool = False) -> dict:
    """Fail-closed verification of MV-142 Step 1 freeze (ZERO label reads, ZERO np.load)."""
    out = Path(at.out)
    frz_path = out / 'freeze.json'
    if not frz_path.is_file():
        raise _refuse('freeze.json is missing')
    files = sorted(p.name for p in out.iterdir())
    allowed = STEP2_ALLOWED_FILES if allow_step2 else STEP1_FILES
    unexpected = sorted(set(files) - allowed)
    if unexpected:
        raise _refuse(f'unexpected file(s) in {out}: {unexpected}')

    stored = mtm._load_json(frz_path, 'mv142/freeze.json')
    if stored.get('row') != ROW or stored.get('gate') != GATE:
        raise _refuse('freeze.json row/gate mismatch')
    if stored.get('step2_run') is not False:
        raise _refuse('freeze.json must record step2_run=false')
    if stored.get('predictions_npz_loaded') is not False or stored.get('labels_inspected') is not False:
        raise _refuse('freeze.json must record predictions_npz_loaded=false and labels_inspected=false')

    current = _freeze_body(at)
    if stored != current:
        diffs = [k for k in sorted(set(stored) | set(current)) if stored.get(k) != current.get(k)]
        raise _refuse(f'freeze.json drift detected in section(s): {diffs}')

    return {
        'ok': True,
        'row': ROW,
        'gate': GATE,
        'out': str(out),
        'files': files,
        'freeze_sha256': mtm._sha256_file(frz_path),
        'isolation': stored['isolation'],
        'structural_counts': stored['structural_counts'],
        'step2_run': False,
        'predictions_npz_loaded': False,
        'labels_inspected': False,
    }


# --- Step 2 mathematical primitives (tested on synthetic data in Step 1; NEVER run on real data in Step 1) ------

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _js_sim(p: np.ndarray, q: np.ndarray) -> float:
    """Normalized Jensen-Shannon similarity: 1 - JSD(p, q) / ln(2) in [0, 1]."""
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    if p_sum <= 0.0 or q_sum <= 0.0:
        return 0.0
    pn = np.clip(p / p_sum, 0.0, 1.0)
    qn = np.clip(q / q_sum, 0.0, 1.0)
    m = 0.5 * (pn + qn)
    jsd = 0.0
    for arr in (pn, qn):
        nz = arr > 0.0
        jsd += 0.5 * float(np.sum(arr[nz] * np.log(arr[nz] / m[nz])))
    sim = 1.0 - jsd / math.log(2.0)
    return float(max(0.0, min(1.0, sim)))


def evaluate_role_cohesion(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    *,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DISCOVERY_PLACE_BOOT_SEED,
) -> dict:
    """Within-section paragraph role cohesion: LOO same-para vs other-para cosine & JS similarity."""
    cos_same_n = {d: 0.0 for d in all_docs}
    cos_same_d = {d: 0.0 for d in all_docs}
    cos_oth_n = {d: 0.0 for d in all_docs}
    cos_oth_d = {d: 0.0 for d in all_docs}
    js_same_n = {d: 0.0 for d in all_docs}
    js_same_d = {d: 0.0 for d in all_docs}
    js_oth_n = {d: 0.0 for d in all_docs}
    js_oth_d = {d: 0.0 for d in all_docs}

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        para_sums = {
            p_id: np.sum([r['role_vec'] for r in paras[p_id]], axis=0)
            for p_id in para_ids
        }
        para_lens = {p_id: float(len(paras[p_id])) for p_id in para_ids}

        for p_home in para_ids:
            other_ids = [p_id for p_id in para_ids if p_id != p_home]
            for rec in paras[p_home]:
                q_s = rec['role_vec']
                home_loo_mean = (para_sums[p_home] - q_s) / (para_lens[p_home] - 1.0)
                cos_same_n[doc] += _cosine_sim(q_s, home_loo_mean)
                cos_same_d[doc] += 1.0
                js_same_n[doc] += _js_sim(q_s, home_loo_mean)
                js_same_d[doc] += 1.0

                for p_oth in other_ids:
                    oth_mean = para_sums[p_oth] / para_lens[p_oth]
                    cos_oth_n[doc] += _cosine_sim(q_s, oth_mean)
                    cos_oth_d[doc] += 1.0
                    js_oth_n[doc] += _js_sim(q_s, oth_mean)
                    js_oth_d[doc] += 1.0

    return {
        'cosine_same': pd._cluster_bootstrap_ratio(
            all_docs, cos_same_n, cos_same_d, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'cosine_other': pd._cluster_bootstrap_ratio(
            all_docs, cos_oth_n, cos_oth_d, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'delta_cohesion_cosine': pd._cluster_bootstrap_ratio_diff(
            all_docs, cos_same_n, cos_same_d, cos_oth_n, cos_oth_d, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'js_same': pd._cluster_bootstrap_ratio(
            all_docs, js_same_n, js_same_d, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'js_other': pd._cluster_bootstrap_ratio(
            all_docs, js_oth_n, js_oth_d, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'delta_cohesion_js': pd._cluster_bootstrap_ratio_diff(
            all_docs, js_same_n, js_same_d, js_oth_n, js_oth_d, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
    }


def _evaluate_role_only_home_ranking(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    *,
    alpha: float = LAPLACE_ALPHA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DISCOVERY_PLACE_BOOT_SEED,
) -> tuple[dict, dict]:
    """Role-only LOO home-paragraph ranking (MV-85 role_loo protocol)."""
    pair_num = {d: 0.0 for d in all_docs}
    pair_den = {d: 0.0 for d in all_docs}
    top1_num = {d: 0.0 for d in all_docs}
    top1_den = {d: 0.0 for d in all_docs}
    chance_num = {d: 0.0 for d in all_docs}
    chance_den = {d: 0.0 for d in all_docs}

    for (doc, _sec), paras in eligible_sections:
        para_ids = sorted(paras)
        n_paras = len(para_ids)
        para_sums = {p_id: np.sum([r['role_vec'] for r in paras[p_id]], axis=0) for p_id in para_ids}
        para_lens = {p_id: float(len(paras[p_id])) for p_id in para_ids}

        for p_home in para_ids:
            other_ids = [p_id for p_id in para_ids if p_id != p_home]
            for rec in paras[p_home]:
                q_s = rec['role_vec']
                h_sc = pd.score_role(q_s, para_sums[p_home] - q_s, para_lens[p_home] - 1.0, alpha=alpha)
                o_scs = [pd.score_role(q_s, para_sums[p_o], para_lens[p_o], alpha=alpha) for p_o in other_ids]

                chance_num[doc] += 1.0 / n_paras
                chance_den[doc] += 1.0

                for os_val in o_scs:
                    diff = h_sc - os_val
                    if diff > TIE_ATOL:
                        pair_num[doc] += 1.0
                    elif abs(diff) <= TIE_ATOL:
                        pair_num[doc] += 0.5
                    pair_den[doc] += 1.0

                max_other = max(o_scs)
                if h_sc >= max_other - TIE_ATOL:
                    n_ties = sum(1 for os_val in o_scs if abs(h_sc - os_val) <= TIE_ATOL)
                    top1_num[doc] += 1.0 / (1.0 + n_ties)
                top1_den[doc] += 1.0

    chance_boot = pd._cluster_bootstrap_ratio(
        all_docs, chance_num, chance_den, draws=bootstrap_draws, seed=bootstrap_seed,
    )
    out = {
        'home_pair_acc': pd._cluster_bootstrap_ratio(
            all_docs, pair_num, pair_den, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'home_top1_acc': pd._cluster_bootstrap_ratio(
            all_docs, top1_num, top1_den, draws=bootstrap_draws, seed=bootstrap_seed,
        ),
        'chance_top1': chance_boot['figure'],
    }
    return out, {'pair_num': pair_num, 'pair_den': pair_den}


def _evaluate_role_only_intruder(
    eligible_sections: list[tuple[tuple[str, str], dict[int, list[dict]]]],
    all_docs: list[str],
    *,
    intruder_seed: int,
    boot_seed: int,
    alpha: float = LAPLACE_ALPHA,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Role-only planted cross-paragraph intruder detection (MV-85 role_loo protocol)."""
    rng = np.random.default_rng(intruder_seed)
    auc_num = {d: 0.0 for d in all_docs}
    auc_den = {d: 0.0 for d in all_docs}
    top1_num = {d: 0.0 for d in all_docs}
    top1_den = {d: 0.0 for d in all_docs}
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
        s_tot = np.sum([u['role_vec'] for u in perturbed], axis=0)
        n_tot = float(len(perturbed))
        scores = [pd.score_role(u['role_vec'], s_tot - u['role_vec'], n_tot - 1.0, alpha=alpha) for u in perturbed]

        n_sections += 1
        chance_num[doc] += 1.0 / len(perturbed)
        chance_den[doc] += 1.0

        intr_score = scores[-1]
        native_scores = scores[:-1]
        wins = 0.0
        for ns in native_scores:
            diff = ns - intr_score
            if diff > TIE_ATOL:
                wins += 1.0
            elif abs(diff) <= TIE_ATOL:
                wins += 0.5
        auc_num[doc] += wins / len(native_scores)
        auc_den[doc] += 1.0

        min_native = min(native_scores)
        if intr_score <= min_native + TIE_ATOL:
            n_ties = sum(1 for ns in native_scores if abs(ns - intr_score) <= TIE_ATOL)
            top1_num[doc] += 1.0 / (1.0 + n_ties)
        top1_den[doc] += 1.0

    chance_boot = pd._cluster_bootstrap_ratio(
        all_docs, chance_num, chance_den, draws=bootstrap_draws, seed=boot_seed,
    )
    return {
        'n_sections': n_sections,
        'intruder_auc': pd._cluster_bootstrap_ratio(
            all_docs, auc_num, auc_den, draws=bootstrap_draws, seed=boot_seed,
        ),
        'intruder_top1': pd._cluster_bootstrap_ratio(
            all_docs, top1_num, top1_den, draws=bootstrap_draws, seed=boot_seed,
        ),
        'chance_top1': chance_boot['figure'],
    }


def _evaluate_placement_arm(
    records: list[dict],
    *,
    allowed_keys: set[tuple[str, str, int]] | None,
    boot_seed: int,
    intruder_seed: int,
    intruder_boot_seed: int,
    alpha: float,
    bootstrap_draws: int,
) -> tuple[dict, set[tuple[str, str, int]], dict]:
    all_docs = sorted({r['doc'] for r in records})
    eligible, elig_keys = pd._build_eligible_sections(records, allowed_keys=allowed_keys)
    n_elig_paras = sum(len(p) for _, p in eligible)

    cohesion = evaluate_role_cohesion(
        eligible, all_docs, bootstrap_draws=bootstrap_draws, bootstrap_seed=boot_seed,
    )
    homog = pd.evaluate_homogeneity(
        eligible, all_docs, k_roles=NUM_ROLES, alpha=alpha,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=boot_seed,
    )
    ranking, raw_pair = _evaluate_role_only_home_ranking(
        eligible, all_docs, alpha=alpha, bootstrap_draws=bootstrap_draws, bootstrap_seed=boot_seed,
    )
    intruder = _evaluate_role_only_intruder(
        eligible, all_docs, intruder_seed=intruder_seed, boot_seed=intruder_boot_seed,
        alpha=alpha, bootstrap_draws=bootstrap_draws,
    )
    summary = {
        'counts': {
            'docs': len(all_docs),
            'eligible_sections': len(eligible),
            'eligible_paragraphs': n_elig_paras,
            'eligible_sentences': len(elig_keys),
        },
        'cohesion': {
            **cohesion,
            'delta_same_para': homog['delta_same_para'],
            'delta_para_ll': homog['delta_para_ll'],
            'rate_same': homog['rate_same'],
            'rate_cross': homog['rate_cross'],
        },
        'home_ranking': ranking,
        'planted_intruder': intruder,
    }
    return summary, elig_keys, raw_pair


def evaluate_verdicts(
    *,
    disc_delta_bigram_ci_lo: float | None,
    disc_delta_nonself_ci_lo: float | None,
    disc_delta_pos_ci_lo: float | None,
    pub_delta_bigram_ci_lo: float | None,
    pub_delta_nonself_ci_lo: float | None,
    pub_delta_pos_ci_lo: float | None,
    disc_teacher_home_pair_ci_lo: float | None,
    disc_teacher_intruder_ci_lo: float | None,
    disc_student_home_pair_ci_lo: float | None,
    disc_student_intruder_ci_lo: float | None,
    pub_teacher_home_pair_ci_lo: float | None,
    pub_teacher_intruder_ci_lo: float | None,
    pub_student_home_pair_ci_lo: float | None,
    pub_student_intruder_ci_lo: float | None,
    disc_trans_r: float | None,
    disc_pos_r: float | None,
    pub_trans_r: float | None,
    pub_pos_r: float | None,
) -> dict:
    """Apply exhaustive pre-registered D-176 verdicts in strict order."""
    def _gt(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) > bar

    def _ge(val: float | None, bar: float) -> bool:
        return _is_finite_num(val) and float(val) >= bar

    # 1. structure_verdict
    if (
        _gt(disc_delta_nonself_ci_lo, 0.0)
        and _gt(disc_delta_pos_ci_lo, 0.0)
        and _gt(pub_delta_nonself_ci_lo, 0.0)
        and _gt(pub_delta_pos_ci_lo, 0.0)
    ):
        structure_verdict = 'order_beyond_stickiness_holds'
    elif (
        _gt(disc_delta_bigram_ci_lo, 0.0)
        or _gt(disc_delta_pos_ci_lo, 0.0)
        or _gt(pub_delta_bigram_ci_lo, 0.0)
        or _gt(pub_delta_pos_ci_lo, 0.0)
    ):
        structure_verdict = 'stickiness_or_position_only'
    else:
        structure_verdict = 'no_held_out_structure_detected'

    # 2. placement_verdict
    disc_t_ok = _gt(disc_teacher_home_pair_ci_lo, 0.55) and _gt(disc_teacher_intruder_ci_lo, 0.55)
    pub_t_ok = _gt(pub_teacher_home_pair_ci_lo, 0.55) and _gt(pub_teacher_intruder_ci_lo, 0.55)
    disc_s_ok = _gt(disc_student_home_pair_ci_lo, 0.55) and _gt(disc_student_intruder_ci_lo, 0.55)
    pub_s_ok = _gt(pub_student_home_pair_ci_lo, 0.55) and _gt(pub_student_intruder_ci_lo, 0.55)

    if disc_t_ok and pub_t_ok and disc_s_ok and pub_s_ok:
        placement_verdict = 'placement_holds_and_transfers'
    elif disc_t_ok or pub_t_ok or disc_s_ok or pub_s_ok:
        placement_verdict = 'teacher_only_or_partial'
    else:
        placement_verdict = 'placement_not_shown'

    # 3. student_structure_transfer
    if (
        _ge(disc_trans_r, 0.85)
        and _ge(disc_pos_r, 0.90)
        and _ge(pub_trans_r, 0.85)
        and _ge(pub_pos_r, 0.90)
    ):
        student_structure_transfer = 'student_preserves_structure'
    elif (
        _ge(disc_trans_r, 0.70)
        or _ge(disc_pos_r, 0.70)
        or _ge(pub_trans_r, 0.70)
        or _ge(pub_pos_r, 0.70)
    ):
        student_structure_transfer = 'partial_student_transfer'
    else:
        student_structure_transfer = 'student_loses_structure'

    return {
        'structure_verdict': structure_verdict,
        'placement_verdict': placement_verdict,
        'student_structure_transfer': student_structure_transfer,
    }


# --- Step 2 loaders and runner (NEVER called in Step 1) ----------------------------------------------------------

def _load_split_records(
    sections_path: Path,
    table_path: Path,
    *,
    has_folds: bool,
    label: str,
) -> list[dict]:
    """Load sentence records with agreed D-161 teacher roles and structural paragraph/third metadata."""
    sec_para_lens, sec_order = sd._read_structural_sections(sections_path, f'{label}/sections')
    sec_meta: dict[tuple[str, str], tuple[list[int], list[bool], int]] = {}
    for key in sec_order:
        para_lens = sec_para_lens[key]
        sent_to_para: list[int] = []
        sent_is_start: list[bool] = []
        for p_i, plen in enumerate(para_lens):
            for local_j in range(plen):
                sent_to_para.append(p_i)
                sent_is_start.append(local_j == 0)
        sec_meta[key] = (sent_to_para, sent_is_start, sum(para_lens))

    r2i = {r: i for i, r in enumerate(ROLE_CLASSES)}
    records: list[dict] = []
    with Path(table_path).open('r', encoding='utf-8') as fh:
        for row_idx, raw in enumerate(fh):
            if not raw.strip():
                continue
            obj = json.loads(raw)
            doc = obj['doc']
            sec = obj['section']
            sent = int(obj['sentence'])
            fold = int(obj['fold']) if has_folds else 0
            sent_to_para, sent_is_start, tot = sec_meta[(doc, sec)]

            rc = obj.get('role') or {}
            a_val, b_val = rc.get('A'), rc.get('B')
            agreed = a_val if (a_val is not None and a_val == b_val and a_val in r2i) else None
            if agreed is not None:
                vec = np.zeros(NUM_ROLES, dtype=np.float64)
                ri = r2i[agreed]
                vec[ri] = 1.0
            else:
                vec = None
                ri = None

            records.append({
                'row_idx': row_idx,
                'doc': doc,
                'section': sec,
                'fold': fold,
                'sentence': sent,
                'para_idx': sent_to_para[sent],
                'is_para_start': sent_is_start[sent],
                'total_frame_sentences': tot,
                'third': sd.assign_third(sent, tot),
                'role': agreed,
                'role_vec': vec,
                'hard_role_idx': ri,
            })
    return records


def _student_records_from_probs(base_records: list[dict], probs: np.ndarray) -> tuple[list[dict], list[dict]]:
    """Build (soft_records, hard_records) from (N, NUM_ROLES) student probabilities."""
    if probs.ndim != 2 or probs.shape != (len(base_records), NUM_ROLES):
        raise _refuse(f'student probabilities shape {probs.shape} != ({len(base_records)}, {NUM_ROLES})')
    if not np.all(np.isfinite(probs)):
        raise _refuse('student probabilities contain non-finite values')

    soft_recs: list[dict] = []
    hard_recs: list[dict] = []
    for rec, p_row in zip(base_records, probs, strict=True):
        p_vec = np.asarray(p_row, dtype=np.float64)
        pred_idx = int(np.argmax(p_vec))
        pred_role = ROLE_CLASSES[pred_idx]
        one_hot = np.zeros(NUM_ROLES, dtype=np.float64)
        one_hot[pred_idx] = 1.0
        soft_recs.append({
            **rec,
            'role': pred_role,
            'role_vec': p_vec,
            'hard_role_idx': pred_idx,
        })
        hard_recs.append({
            **rec,
            'role': pred_role,
            'role_vec': one_hot,
            'hard_role_idx': pred_idx,
        })
    return soft_recs, hard_recs


def _structure_transfer_summary(
    teacher_records: list[dict],
    student_records: list[dict],
    teacher_models: dict[int, dict],
    student_models: dict[int, dict],
    *,
    alpha: float,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    emp_t = sd._empirical_structure_matrices(teacher_records, list(ROLE_CLASSES), alpha=alpha)
    emp_s = sd._empirical_structure_matrices(student_records, list(ROLE_CLASSES), alpha=alpha)

    tc = emp_t['bigram_counts']
    min_cell_used = sd.MIN_CELL_COUNT_PRIMARY
    mask = tc >= sd.MIN_CELL_COUNT_PRIMARY
    if int(mask.sum()) < sd.MIN_QUALIFYING_CELLS:
        min_cell_used = sd.MIN_CELL_COUNT_FALLBACK
        mask = tc >= sd.MIN_CELL_COUNT_FALLBACK

    t_vals = emp_t['log_lift'][mask]
    s_vals = emp_s['log_lift'][mask]
    trans_r = sd._pearson_r(t_vals, s_vals)
    trans_rho = sd._spearman_rho(t_vals, s_vals)

    pos_t = emp_t['pos_9x3'].ravel()
    pos_s = emp_s['pos_9x3'].ravel()
    pos_r = sd._pearson_r(pos_t, pos_s)
    pos_rho = sd._spearman_rho(pos_t, pos_s)

    student_by_teacher = sd.evaluate_records(
        student_records, teacher_models, list(ROLE_CLASSES),
        bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
    )
    student_by_student = sd.evaluate_records(
        student_records, student_models, list(ROLE_CLASSES),
        bootstrap_draws=bootstrap_draws, bootstrap_seed=bootstrap_seed,
    )
    return {
        'transition_correlation': {
            'pearson_r': trans_r,
            'spearman_rho': trans_rho,
            'min_teacher_cell_count_used': min_cell_used,
            'n_qualifying_cells': int(mask.sum()),
        },
        'position_correlation': {
            'pearson_r': pos_r,
            'spearman_rho': pos_rho,
            'n_cells': int(pos_t.size),
        },
        'student_scored_by_teacher': student_by_teacher,
        'student_scored_by_student_diagnostic': student_by_student,
    }


def _evaluate_part_b_split(
    teacher_records: list[dict],
    student_soft_records: list[dict],
    student_hard_records: list[dict],
    *,
    boot_seed: int,
    intruder_teacher_seed: int,
    intruder_teacher_boot_seed: int,
    intruder_student_seed: int,
    intruder_student_boot_seed: int,
    alpha: float,
    bootstrap_draws: int,
) -> dict:
    teacher_res, teacher_elig_keys, _ = _evaluate_placement_arm(
        teacher_records,
        allowed_keys=None,
        boot_seed=boot_seed,
        intruder_seed=intruder_teacher_seed,
        intruder_boot_seed=intruder_teacher_boot_seed,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )
    soft_res, _, raw_soft = _evaluate_placement_arm(
        student_soft_records,
        allowed_keys=teacher_elig_keys,
        boot_seed=boot_seed,
        intruder_seed=intruder_student_seed,
        intruder_boot_seed=intruder_student_boot_seed,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )
    hard_res, _, raw_hard = _evaluate_placement_arm(
        student_hard_records,
        allowed_keys=teacher_elig_keys,
        boot_seed=boot_seed,
        intruder_seed=intruder_student_seed,
        intruder_boot_seed=intruder_student_boot_seed,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )
    soft_all_res, _, _ = _evaluate_placement_arm(
        student_soft_records,
        allowed_keys=None,
        boot_seed=boot_seed,
        intruder_seed=intruder_student_seed,
        intruder_boot_seed=intruder_student_boot_seed,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )
    all_docs = sorted({r['doc'] for r in teacher_records})
    soft_minus_hard = pd._cluster_bootstrap_ratio_diff(
        all_docs,
        raw_soft['pair_num'], raw_soft['pair_den'],
        raw_hard['pair_num'], raw_hard['pair_den'],
        draws=bootstrap_draws, seed=boot_seed,
    )
    return {
        'teacher': teacher_res,
        'student_soft': soft_res,
        'student_hard': hard_res,
        'soft_minus_hard_home_pair_acc': soft_minus_hard,
        'student_soft_all_sentences_diagnostic': soft_all_res,
    }


def run(at: At = PRODUCTION, *, bootstrap_draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Execute MV-142 Step 2 (pure CPU; ONLY after Step 1 D-034 audit & merge)."""
    out = Path(at.out)
    res_path = out / 'results.json'
    if res_path.exists():
        raise _refuse('results.json already exists')

    vf = verify_freeze(at, allow_step2=True)
    paths = _pinned_paths(at)
    alpha = LAPLACE_ALPHA
    role_list = list(ROLE_CLASSES)

    # Load teacher records
    disc_records = _load_split_records(
        paths['mv84/sections_compat.jsonl'], paths['mv134/table-discovery.jsonl'],
        has_folds=True, label='discovery',
    )
    pub_records = _load_split_records(
        paths['ood01/sections.jsonl'], paths['mv134/table-public.jsonl'],
        has_folds=False, label='public_ood',
    )

    # Load MV-135 OOF discovery student probabilities indexed via active sections in sections_compat.jsonl order
    # (exact mtm.build_plan order: used_sec_keys = [k for k in sec_order if k in active_sec_keys]).
    disc_sec_lens, disc_sec_order = sd._read_structural_sections(
        paths['mv84/sections_compat.jsonl'], 'mv84/sections_compat.jsonl',
    )
    active_disc_secs = {(r['doc'], r['section']) for r in disc_records}
    place: dict[tuple[str, str, int], int] = {}
    cursor = 0
    for sec_key in disc_sec_order:
        if sec_key not in active_disc_secs:
            continue
        n_s = sum(disc_sec_lens[sec_key])
        for i in range(n_s):
            place[(sec_key[0], sec_key[1], i)] = cursor + i
        cursor += n_s
    disc_indices = np.array([place[(r['doc'], r['section'], r['sentence'])] for r in disc_records], dtype=np.int64)
    with np.load(paths['mv135/score/predictions.npz'], allow_pickle=False) as npz135:
        if 'private__role' not in npz135:
            raise _refuse('mv135/score/predictions.npz missing private__role')
        priv_arr = np.asarray(npz135['private__role'], dtype=np.float64)
    if priv_arr.ndim != 3 or priv_arr.shape[1] != cursor or priv_arr.shape[2] != NUM_ROLES:
        raise _refuse(f'unexpected mv135 private__role shape {priv_arr.shape} (expected (*, {cursor}, {NUM_ROLES}))')
    disc_student_probs = priv_arr[:, disc_indices, :].mean(axis=0)

    # Load MV-141 cleared production bundle public OOD-01 student probabilities
    with np.load(paths['mv141/predictions.npz'], allow_pickle=False) as npz141:
        if 'role' not in npz141:
            raise _refuse('mv141/predictions.npz missing role')
        pub_student_probs = np.asarray(npz141['role'], dtype=np.float64)

    disc_soft_recs, disc_hard_recs = _student_records_from_probs(disc_records, disc_student_probs)
    pub_soft_recs, pub_hard_recs = _student_records_from_probs(pub_records, pub_student_probs)

    # --- Part A: Move Structure & Sequence -----------------------------------------------------------------------
    disc_teacher_models = {
        k: sd.fit_fold_model([r for r in disc_records if r['fold'] != k], role_list, alpha=alpha)
        for k in range(N_FOLDS)
    }
    disc_student_models = {
        k: sd.fit_fold_model([r for r in disc_hard_recs if r['fold'] != k], role_list, alpha=alpha)
        for k in range(N_FOLDS)
    }
    all_disc_teacher_model = sd.fit_fold_model(disc_records, role_list, alpha=alpha)
    all_disc_student_model = sd.fit_fold_model(disc_hard_recs, role_list, alpha=alpha)
    pub_teacher_models = {0: all_disc_teacher_model}
    pub_student_models = {0: all_disc_student_model}

    disc_part_a_teacher = sd.evaluate_records(
        disc_records, disc_teacher_models, role_list,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
    )
    pub_part_a_teacher = sd.evaluate_records(
        pub_records, pub_teacher_models, role_list,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
    )

    disc_swap_t, disc_t_pairs = sd.planted_swap_eval(
        disc_records, disc_teacher_models, role_list,
        swap_seed=DISCOVERY_SWAP_SEED, boot_seed=DISCOVERY_SWAP_BOOT_SEED, bootstrap_draws=bootstrap_draws,
    )
    disc_swap_s_on_t, _ = sd.planted_swap_eval(
        disc_hard_recs, disc_teacher_models, role_list,
        swap_seed=DISCOVERY_SWAP_SEED, boot_seed=DISCOVERY_SWAP_BOOT_SEED,
        bootstrap_draws=bootstrap_draws, fixed_pairs=disc_t_pairs,
    )
    disc_swap_s_own, _ = sd.planted_swap_eval(
        disc_hard_recs, disc_teacher_models, role_list,
        swap_seed=DISCOVERY_SWAP_STUDENT_SEED, boot_seed=DISCOVERY_SWAP_STUDENT_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
    )

    pub_swap_t, pub_t_pairs = sd.planted_swap_eval(
        pub_records, pub_teacher_models, role_list,
        swap_seed=PUBLIC_SWAP_SEED, boot_seed=PUBLIC_SWAP_BOOT_SEED, bootstrap_draws=bootstrap_draws,
    )
    pub_swap_s_on_t, _ = sd.planted_swap_eval(
        pub_hard_recs, pub_teacher_models, role_list,
        swap_seed=PUBLIC_SWAP_SEED, boot_seed=PUBLIC_SWAP_BOOT_SEED,
        bootstrap_draws=bootstrap_draws, fixed_pairs=pub_t_pairs,
    )
    pub_swap_s_own, _ = sd.planted_swap_eval(
        pub_hard_recs, pub_teacher_models, role_list,
        swap_seed=PUBLIC_SWAP_STUDENT_SEED, boot_seed=PUBLIC_SWAP_STUDENT_BOOT_SEED,
        bootstrap_draws=bootstrap_draws,
    )

    disc_transfer = _structure_transfer_summary(
        disc_records, disc_hard_recs, disc_teacher_models, disc_student_models,
        alpha=alpha, bootstrap_draws=bootstrap_draws, bootstrap_seed=DISCOVERY_BOOT_SEED,
    )
    pub_transfer = _structure_transfer_summary(
        pub_records, pub_hard_recs, pub_teacher_models, pub_student_models,
        alpha=alpha, bootstrap_draws=bootstrap_draws, bootstrap_seed=PUBLIC_BOOT_SEED,
    )

    # --- Part B: Paragraph Move Cohesion & Planted Cross-Paragraph Misplacement ----------------------------------
    disc_part_b = _evaluate_part_b_split(
        disc_records, disc_soft_recs, disc_hard_recs,
        boot_seed=DISCOVERY_PLACE_BOOT_SEED,
        intruder_teacher_seed=DISCOVERY_INTRUDER_TEACHER_SEED,
        intruder_teacher_boot_seed=DISCOVERY_INTRUDER_TEACHER_BOOT_SEED,
        intruder_student_seed=DISCOVERY_INTRUDER_STUDENT_SEED,
        intruder_student_boot_seed=DISCOVERY_INTRUDER_STUDENT_BOOT_SEED,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )
    pub_part_b = _evaluate_part_b_split(
        pub_records, pub_soft_recs, pub_hard_recs,
        boot_seed=PUBLIC_PLACE_BOOT_SEED,
        intruder_teacher_seed=PUBLIC_INTRUDER_TEACHER_SEED,
        intruder_teacher_boot_seed=PUBLIC_INTRUDER_TEACHER_BOOT_SEED,
        intruder_student_seed=PUBLIC_INTRUDER_STUDENT_SEED,
        intruder_student_boot_seed=PUBLIC_INTRUDER_STUDENT_BOOT_SEED,
        alpha=alpha,
        bootstrap_draws=bootstrap_draws,
    )

    # --- Exhaustive frozen D-176 verdicts ------------------------------------------------------------------------
    verdicts = evaluate_verdicts(
        disc_delta_bigram_ci_lo=disc_part_a_teacher['delta_bigram']['ci_lo'],
        disc_delta_nonself_ci_lo=disc_part_a_teacher['delta_nonself']['overall']['ci_lo'],
        disc_delta_pos_ci_lo=disc_part_a_teacher['delta_pos']['ci_lo'],
        pub_delta_bigram_ci_lo=pub_part_a_teacher['delta_bigram']['ci_lo'],
        pub_delta_nonself_ci_lo=pub_part_a_teacher['delta_nonself']['overall']['ci_lo'],
        pub_delta_pos_ci_lo=pub_part_a_teacher['delta_pos']['ci_lo'],
        disc_teacher_home_pair_ci_lo=disc_part_b['teacher']['home_ranking']['home_pair_acc']['ci_lo'],
        disc_teacher_intruder_ci_lo=disc_part_b['teacher']['planted_intruder']['intruder_auc']['ci_lo'],
        disc_student_home_pair_ci_lo=disc_part_b['student_soft']['home_ranking']['home_pair_acc']['ci_lo'],
        disc_student_intruder_ci_lo=disc_part_b['student_soft']['planted_intruder']['intruder_auc']['ci_lo'],
        pub_teacher_home_pair_ci_lo=pub_part_b['teacher']['home_ranking']['home_pair_acc']['ci_lo'],
        pub_teacher_intruder_ci_lo=pub_part_b['teacher']['planted_intruder']['intruder_auc']['ci_lo'],
        pub_student_home_pair_ci_lo=pub_part_b['student_soft']['home_ranking']['home_pair_acc']['ci_lo'],
        pub_student_intruder_ci_lo=pub_part_b['student_soft']['planted_intruder']['intruder_auc']['ci_lo'],
        disc_trans_r=disc_transfer['transition_correlation']['pearson_r'],
        disc_pos_r=disc_transfer['position_correlation']['pearson_r'],
        pub_trans_r=pub_transfer['transition_correlation']['pearson_r'],
        pub_pos_r=pub_transfer['position_correlation']['pearson_r'],
    )

    results_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional': True,
        'not_g05_pass': True,
        'disclaimer': DISCLAIMER,
        'freeze_sha256': vf['freeze_sha256'],
        'code_sha256': _code_hashes(),
        'laplace_alpha': alpha,
        'bootstrap_draws': bootstrap_draws,
        'seeds': _seeds_dict(),
        'role_classes': role_list,
        'isolation': vf['isolation'],
        'structural_counts': vf['structural_counts'],
        'cloud_spend_usd': 0.0,
        'part_a_structure': {
            'discovery_cv': {
                'teacher': disc_part_a_teacher,
                'planted_swap': {
                    'teacher': disc_swap_t,
                    'student_on_teacher_pairs': disc_swap_s_on_t,
                    'student_on_own_pairs': disc_swap_s_own,
                },
                'student_transfer': disc_transfer,
            },
            'public_ood': {
                'teacher': pub_part_a_teacher,
                'planted_swap': {
                    'teacher': pub_swap_t,
                    'student_on_teacher_pairs': pub_swap_s_on_t,
                    'student_on_own_pairs': pub_swap_s_own,
                },
                'student_transfer': pub_transfer,
            },
        },
        'part_b_placement': {
            'discovery_cv': disc_part_b,
            'public_ood': pub_part_b,
        },
        'verdicts': verdicts,
    }
    # Fail closed on any NaN/Inf before writing
    results_obj = json.loads(json.dumps(results_obj, allow_nan=False))
    mtm._atomic_json(res_path, results_obj)
    results_obj['results_sha256'] = mtm._sha256_file(res_path)
    return results_obj


# --- CLI ----------------------------------------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='MV-142 (D-176): Stage-1 D-161 move structure, sequence & paragraph-placement verification.',
    )
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('freeze', 'verify-freeze', 'run'):
        sp = sub.add_parser(name)
        sp.add_argument('--out', type=Path, default=PRODUCTION.out)
        if name == 'verify-freeze':
            sp.add_argument('--allow-step2', action='store_true')
        if name == 'run':
            sp.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    at = PRODUCTION._replace(out=args.out)
    if args.cmd == 'freeze':
        res = freeze(at)
    elif args.cmd == 'verify-freeze':
        res = verify_freeze(at, allow_step2=args.allow_step2)
    else:
        res = run(at, bootstrap_draws=args.bootstrap_draws)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
