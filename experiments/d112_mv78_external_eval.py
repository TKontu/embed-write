"""MV-82: D-112 zero-shot external validation of audited MV-75, MV-76 & MV-79 on audited MV-78.

Measures true out-of-batch zero-shot generalization of our existing 3x-trained encoders
(MV-75 ``ModernBERT-base`` 149M, PR #1514, and MV-76 ``ModernBERT-large`` 395M, PR #1517,
both ``shared`` and ``only:role`` arms) and out-of-batch transfer of MV-79's nested-CV
calibrated per-mark thresholds ``t_{h,k}`` (PR #1522) on MV-78's completely unseen 2,404
fresh zero-overlap sentences (9 docs, 4 areas, 180 unique sections, 190 stretches; PR #1527).

Strict zero-leakage fold assignment: every MV-78 document in fold ``k in {0..4}`` is scored
ONLY by the 3 selected ``shared`` and 3 selected ``only:role`` checkpoints in ``fold-{k}/``
of ``mv75-r313`` and ``mv76-r313`` (trained strictly on 3x folds ``!= k``) and thresholded
with MV-79's fold-specific ``t_{h,k}`` (calibrated strictly on 3x folds ``!= k``).

Strictly LLM-built/provisional (D-110, D-112, D-034) — NOT MV-46's final operator-edited
scheme, carries zero expert/operator judgment, and decides nothing for MV-33, MV-43, MV-44,
or MV-46.

Strict D-034 Step 1 boundary: ``freeze`` and ``verify-freeze`` NEVER load any ``.safetensors``
checkpoint, NEVER run GPU inference, and write strictly 3 private files in
``/work/embed-write/output/moves/mv82-r313/`` (``sections_compat.jsonl``,
``table_compat.jsonl``, ``freeze.json``).

Caller: its own command line, unwired in product code by design until MV-46 / G-01 / G-04 pass::

    python -m experiments.d112_mv78_external_eval freeze --out /work/embed-write/output/moves/mv82-r313
    python -m experiments.d112_mv78_external_eval verify-freeze --out /work/embed-write/output/moves/mv82-r313
    python -m experiments.d112_mv78_external_eval score --out /work/embed-write/output/moves/mv82-r313
    python -m experiments.d112_mv78_external_eval evaluate --out /work/embed-write/output/moves/mv82-r313

Memory: streams 2,404 eval sentences across 180 unique sections (9 docs) and one checkpoint at
a time during Step 2 ``score``; Step 1 ``freeze``/``verify-freeze`` runs in pure CPU (<50 MB RAM).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np

from experiments import d112_mark_threshold_calibration as d112cal
from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import move_tagger_multi as mtm
from experiments import moves_inventory as mi
from experiments import preregistration

ROW = 'MV-82'
GATE = 'd112_mv78_external_eval'
DECISION = 'D-112'
VERSION = 'd112-mv78-external-eval-v1'

MV75_DIR = Path('/work/embed-write/output/moves/mv75-r313')
MV76_DIR = Path('/work/embed-write/output/moves/mv76-r313')
MV78_DIR = Path('/work/embed-write/output/moves/mv78-r313')
MV79_DIR = Path('/work/embed-write/output/moves/mv79-r313')
MV33_DIR = Path('/work/embed-write/output/moves/mv33-r313')
OUT = Path('/work/embed-write/output/moves/mv82-r313')
RECORD = preregistration.DEFAULT_ROOT / f'{GATE}.json'

D112_V3_MARKS = d112cal.D112_V3_MARKS
PASSING_MARKS = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)
ACTIVE_HEADS = ('role', *D112_V3_MARKS)
RUN_NAMES = ('mv75', 'mv76')
RUN_BACKBONES = {
    'mv75': 'ModernBERT-base',
    'mv76': 'ModernBERT-large',
}
STEP1_FILES = ('freeze.json', 'sections_compat.jsonl', 'table_compat.jsonl')

BOOTSTRAP_DRAWS = 2000
MV75_BOOTSTRAP_SEED = 82100
MV76_BOOTSTRAP_SEED = 82200
SCALING_BOOTSTRAP_SEED = 82300
THRESHOLD_BOOTSTRAP_SEED = 82400

PASS_BAR = 0.60
PARTIAL_ROLE_BAR = 0.55
MAX_EXTERNAL_ROLE_DROP = 0.05
NON_REGRESSION_MARGIN = 0.02

MV78_SHA256 = {
    'sections.jsonl': 'b6d524a87590e8d0af34f81390559cc83cd1f24b546ef07ce5bab4fedcaa8954',
    'freeze.json': 'c0dddaac1ab7e470673ab0aed410b9da23a875807e1db9444665ffc51f7814d1',
    'run/table.jsonl': 'fb887d9ced644e2fe0aad8f9aea29b4e960bf9fdfbaf245d2a76b7e95f1c7db0',
    'run/report.json': '71c4953c78c7fb0b86e8dc2347856f29d3782737326311f3497924405df95f6b',
}
MV75_SHA256 = {
    'config.json': 'c4ed05411aa6fa01d923182192d49e5a69f23123471bd09b5b7201bf26f14f0a',
    'plan.json': 'f8c6f57fe775ba88eef11a66144e85d78c39c1ac0f8e09775bcd1e4c58966d4e',
    'predictions.json': '5fd381c77aa179e8ba0f422d1b13e47bcf3b8f9058412521ab5b41dfd25d346f',
    'results.json': '9afefbeb4f1dee22d9eea4805d7b2553a56a9877aad5afd3a8966bf0e93a6edc',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
}
MV76_SHA256 = {
    'config.json': '51bee0d4fe97fa1f476c911380e8c0406b2171e1d16f1c425dadc1edf7847c9f',
    'plan.json': '7ac7db1a79c4856e681458c1e331647a56370ff0418eea3257d3323bececc137',
    'predictions.json': '1af56881d298503a837d00c1db35e3e8c69a7d441687a4e0657797d66ec45b46',
    'results.json': 'e9c11ef3a8d2e51ca051ba12cb900711e2a6e2dc4e65a650229671feeafaa767',
    'table_compat.jsonl': '3ea64166eb5baaf0eca2586783c816aec981d0fb2be75706b51de94de2f75512',
}
MV79_SHA256 = {
    'freeze.json': 'dd33115a95be16fc0c5b22cc1a396db7a74ed16216c400fdefa9af035576798d',
    'calibration_results.json': '3a99e7486f9ec0ee6d4a798190972072aa1d4eb270345799edd73d804899d8fc',
}
DEFAULT_EXPECTED_SHA256 = {
    'mv78': MV78_SHA256,
    'mv75': MV75_SHA256,
    'mv76': MV76_SHA256,
    'mv79': MV79_SHA256,
}

_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')

DISCLAIMER = (
    'Strictly LLM-built/provisional zero-shot external validation of D-023-audited MV-75 '
    '(ModernBERT-base, PR #1514), MV-76 (ModernBERT-large, PR #1517), and MV-79 nested-CV '
    'calibrated mark thresholds (PR #1522) on D-023-audited MV-78 (2,404 fresh zero-overlap '
    'sentences, PR #1527; D-110, D-112, D-034). NOT MV-46 final operator-edited scheme; '
    'carries zero expert/operator judgment; decides nothing for MV-33, MV-43, MV-44, or MV-46.'
)
NINE_DOC_GRANULARITY_NOTE = (
    'Whole-document cluster bootstrap resamples 9 documents (vs. 24 documents in internal 3x CV), '
    'yielding coarser bootstrap confidence-interval granularity; fold 2 has 86 sentences across 2 docs '
    'and fold 3 has 646 sentences in 1 doc.'
)
STEP2_PRECONDITIONS = {
    'requires_step1_d034_review_and_merge': (
        'MV-82 Step 1 must pass independent strong-model D-034 review and merge to main before Step 2 score/evaluate.'
    ),
}
VERDICT_RULES = {
    'passing_marks': list(PASSING_MARKS),
    'external_generalization': {
        'target': 'MV-76 shared at 0.50 threshold',
        'holds_externally': (
            'mv76_shared_role >= 0.60 AND (mv76_shared_role - mv76_internal_role) >= -0.05 '
            'AND sum(mv76_mark_050[m] >= 0.60 for m in PASSING_MARKS) >= 5'
        ),
        'partial_external_generalization': (
            'not holds_externally AND (mv76_shared_role >= 0.55 OR '
            'sum(mv76_mark_050[m] >= 0.60 for m in PASSING_MARKS) >= 4)'
        ),
        'degrades_externally': 'otherwise',
    },
    'external_backbone_scaling': {
        'target': 'MV-76 minus MV-75 on shared__role (9-doc paired bootstrap 95% CI)',
        'large_beats_base_externally': 'delta_role_ci_lo > 0.0',
        'large_neutral_externally': 'delta_role_ci_lo <= 0.0 <= delta_role_ci_hi',
        'base_beats_large_externally': 'delta_role_ci_hi < 0.0',
    },
    'mv79_threshold_transfer': {
        'target': 'Separately for mv75 and mv76 across PASSING_MARKS (paired 9-doc bootstrap 95% CI vs 0.50)',
        'thresholds_transfer_safely_with_gain': (
            'all(delta_ci_hi[m] >= -0.02 for m in PASSING_MARKS) AND '
            'any(delta_ci_lo[m] > 0.0 for m in PASSING_MARKS)'
        ),
        'thresholds_transfer_safely_neutral': (
            'all(delta_ci_hi[m] >= -0.02 for m in PASSING_MARKS) AND '
            'not any(delta_ci_lo[m] > 0.0 for m in PASSING_MARKS)'
        ),
        'thresholds_regressed_keep_050': 'otherwise (any delta_ci_hi[m] < -0.02 on PASSING_MARKS)',
    },
}


# --- Helpers ------------------------------------------------------------------------------------------------------

def _code_hashes() -> dict[str, str]:
    return {
        Path(__file__).name: mtm._sha256_file(__file__),
        Path(mtm.__file__).name: mtm._sha256_file(mtm.__file__),
        Path(d112cal.__file__).name: mtm._sha256_file(d112cal.__file__),
        Path(mi.__file__).name: mtm._sha256_file(mi.__file__),
    }


def _atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    part = path.with_name(path.name + '.part')
    text = ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows)
    with part.open('w', encoding='utf-8') as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(part, path)


def _read_jsonl(path: Path, name: str) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'refused: {name} is missing')
    rows: list[dict] = []
    with p.open('r', encoding='utf-8') as fh:
        for i, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            rows.append(json.loads(raw, object_pairs_hook=mtm._once(f'{name} line {i}')))
    if not rows:
        raise SystemExit(f'refused: {name} is empty')
    return rows


def _is_valid_sha256(val: object) -> bool:
    return isinstance(val, str) and bool(_SHA256_RE.fullmatch(val))


def _verify_file_hashes(base_dir: Path, rel_files: list[str] | tuple[str, ...], expected: dict[str, str] | None, label: str) -> dict[str, str]:
    actual: dict[str, str] = {}
    for rel in rel_files:
        fpath = Path(base_dir) / rel
        if not fpath.is_file():
            raise SystemExit(f'refused: {label}/{rel} is missing')
        digest = mtm._sha256_file(fpath)
        if expected is not None and rel in expected and digest != expected[rel]:
            raise SystemExit(f'refused: {label}/{rel} sha256 mismatch (got {digest}, expected {expected[rel]})')
        actual[rel] = digest
    return actual


# --- Archived plan loader (post-PR-#1525 fail-closed) -------------------------------------------------------------

def _load_archived_plan(run_dir: Path, label: str) -> tuple[mtm.Plan, str]:
    """Load and verify an archived move_tagger_multi plan without requiring current move_tagger_multi code_sha256.

    Fail-closed checks:
      (a) every files_sha256 entry in plan.json matches disk;
      (b) rebuilds mtm.build_plan(held['files']);
      (c) exact snapshot equality between rebuilt.snapshot and held on every key except code_sha256;
      (d) held['code_sha256'] is a non-empty dict[str, str] of 64-hex SHA-256 strings;
      (e) returns (rebuilt, sha256(plan.json)).
    """
    run_dir = Path(run_dir)
    plan_path = run_dir / 'plan.json'
    held = mtm._load_json(plan_path, f'{label}/plan.json')
    if not isinstance(held, dict):
        raise SystemExit(f'refused: {label}/plan.json is malformed')

    files = held.get('files')
    files_sha = held.get('files_sha256')
    if not isinstance(files, dict) or not isinstance(files_sha, dict) or not files:
        raise SystemExit(f'refused: {label}/plan.json missing files or files_sha256')
    if set(files) != set(files_sha):
        raise SystemExit(f'refused: {label}/plan.json files and files_sha256 keys differ')
    for name, fpath in files.items():
        if not isinstance(fpath, str) or not Path(fpath).is_file():
            raise SystemExit(f'refused: {label} plan input file {name} is missing')
        if not _is_valid_sha256(files_sha[name]):
            raise SystemExit(f'refused: {label}/plan.json has malformed files_sha256 for {name}')
        if mtm._sha256_file(fpath) != files_sha[name]:
            raise SystemExit(f'refused: {label} input file {name} has changed since plan')

    code_sha = held.get('code_sha256')
    if not isinstance(code_sha, dict) or not code_sha:
        raise SystemExit(f'refused: {label}/plan.json code_sha256 must be a non-empty dict')
    for k, v in code_sha.items():
        if not isinstance(k, str) or not k.strip() or not _is_valid_sha256(v):
            raise SystemExit(f'refused: {label}/plan.json has malformed code_sha256 entry for {k!r}')

    rebuilt = mtm.build_plan(files)
    rebuilt_snap = json.loads(json.dumps(rebuilt.snapshot))
    if set(rebuilt_snap) != set(held):
        raise SystemExit(f'refused: {label} rebuilt plan keys differ from plan.json')
    for key in rebuilt_snap:
        if key == 'code_sha256':
            continue
        if rebuilt_snap[key] != held[key]:
            raise SystemExit(f'refused: {label} rebuilt plan differs from plan.json on key {key!r}')

    return rebuilt, mtm._sha256_file(plan_path)


# --- Checkpoint resolution (raw-byte hashing only; zero tensor loads) ---------------------------------------------

def _resolve_selected_checkpoints(
    run_dir: Path,
    label: str,
    plan_obj: mtm.Plan,
    plan_sha: str,
    pred_meta: dict,
) -> tuple[dict, int]:
    """Resolve and SHA-256-verify all selected checkpoints from predictions.json without loading weights."""
    run_dir = Path(run_dir)
    if not isinstance(pred_meta, dict):
        raise SystemExit(f'refused: {label}/predictions.json is malformed')
    if pred_meta.get('plan_sha256') != plan_sha:
        raise SystemExit(f'refused: {label}/predictions.json plan_sha256 does not match plan.json')
    if pred_meta.get('complete') is not True:
        raise SystemExit(f'refused: {label}/predictions.json is not complete')
    if pred_meta.get('short') or pred_meta.get('nonfinite'):
        raise SystemExit(f'refused: {label}/predictions.json has non-empty short or nonfinite entries')

    sel_models = pred_meta.get('selected_models')
    if not isinstance(sel_models, dict):
        raise SystemExit(f'refused: {label}/predictions.json missing selected_models')

    k_need = len(plan_obj.config['training']['seeds'])
    selected_by_arm: dict[str, dict[str, list[dict]]] = {}
    unique_ckpts: set[tuple[int, str]] = set()

    for arm in plan_obj.arms:
        a_heads = mtm.arm_heads(arm, plan_obj.active_heads)
        selected_by_arm[arm] = {}
        for f in range(plan_obj.folds):
            f_str = str(f)
            fold_dir = run_dir / f'fold-{f}'
            if not fold_dir.is_dir():
                raise SystemExit(f'refused: {label}/fold-{f} directory is missing')

            # Collect unique ordered stems across all heads of this arm in fold f
            ordered_recs: list[dict] = []
            seen_stems: dict[str, dict] = {}
            head_stems: dict[str, list[str]] = {}
            for h in a_heads:
                key = f'{arm}__{h}'
                if key not in sel_models or f_str not in sel_models[key]:
                    raise SystemExit(f'refused: {label}/predictions.json missing selected_models[{key!r}][{f_str!r}]')
                recs = sel_models[key][f_str]
                if not isinstance(recs, list) or len(recs) != k_need:
                    raise SystemExit(f'refused: {label} {key} fold {f} expected {k_need} seeds, got {len(recs) if isinstance(recs, list) else type(recs).__name__}')
                head_stems[h] = []
                for rec in recs:
                    stem = rec.get('stem')
                    seed = rec.get('seed')
                    wsha_ref = rec.get('weights_sha256')
                    if not isinstance(stem, str) or not isinstance(seed, int) or not _is_valid_sha256(wsha_ref):
                        raise SystemExit(f'refused: {label} malformed selected_models entry in {key} fold {f}')
                    head_stems[h].append(stem)
                    if stem in seen_stems:
                        if seen_stems[stem]['weights_sha256'] != wsha_ref or seen_stems[stem]['seed'] != seed:
                            raise SystemExit(f'refused: {label} inconsistent selected_models entry for {stem} fold {f}')
                        continue
                    weights_path = fold_dir / f'{stem}.safetensors'
                    meta_path = fold_dir / f'{stem}.json'
                    if not weights_path.is_file() or not meta_path.is_file():
                        raise SystemExit(f'refused: {label}/fold-{f}/{stem} checkpoint or meta file is missing')
                    meta = mtm._load_json(meta_path, f'{label}/fold-{f}/{stem}.json')
                    if meta.get('plan_sha256') != plan_sha:
                        raise SystemExit(f'refused: {label}/fold-{f}/{stem}.json plan_sha256 mismatch')
                    if meta.get('finite') is not True:
                        raise SystemExit(f'refused: {label}/fold-{f}/{stem}.json is not finite')
                    actual_wsha = mtm._sha256_file(weights_path)
                    if actual_wsha != wsha_ref or actual_wsha != meta.get('weights_sha256'):
                        raise SystemExit(f'refused: {label}/fold-{f}/{stem}.safetensors sha256 mismatch')
                    entry = {
                        'seed': seed,
                        'stem': stem,
                        'safetensors_relpath': f'fold-{f}/{stem}.safetensors',
                        'meta_relpath': f'fold-{f}/{stem}.json',
                        'weights_sha256': actual_wsha,
                        'meta_sha256': mtm._sha256_file(meta_path),
                    }
                    seen_stems[stem] = entry
                    ordered_recs.append(entry)
                    unique_ckpts.add((f, stem))

            # Verify every head in this arm maps to exactly k_need verified stems
            for h, stems in head_stems.items():
                if len(stems) != k_need:
                    raise SystemExit(f'refused: {label} {arm}__{h} fold {f} missing seeds')

            selected_by_arm[arm][f_str] = ordered_recs

    return selected_by_arm, len(unique_ckpts)


# --- Input verification & compat table/section builders -----------------------------------------------------------

def _deduplicate_mv78_sections(raw_sections: list[dict]) -> list[dict]:
    """Deduplicate mv78 sections.jsonl deterministically on (doc, section) into move_tagger_multi schema."""
    by_key: dict[tuple[str, str], tuple[str, dict]] = {}
    out: list[dict] = []
    for i, obj in enumerate(raw_sections, 1):
        doc = mtm._req(obj, 'doc', mtm._is_str, f'mv78 sections line {i}')
        sec = mtm._req(obj, 'section', mtm._is_str, f'mv78 sections line {i}')
        area = mtm._req(obj, 'area', mtm._is_str, f'mv78 sections line {i}')
        paras = mtm._req(obj, 'paragraphs', lambda x: isinstance(x, list) and bool(x), f'mv78 sections line {i}')
        for para in paras:
            mtm._req(para, 'text', mtm._is_str, f'mv78 sections line {i} paragraph')
            mtm._req(
                para, 'frame',
                lambda f: isinstance(f, list) and all(mtm._is_str(s) for s in f),
                f'mv78 sections line {i} paragraph',
            )
        heading = obj.get('heading')
        key = (doc, sec)
        canon = mtm._sha256_obj([area, heading, paras])
        if key in by_key:
            if by_key[key][0] != canon:
                raise SystemExit('refused: duplicate (doc, section) in mv78 sections.jsonl differs in content')
            continue
        compat = {
            'area': area,
            'doc': doc,
            'heading': heading,
            'paragraphs': paras,
            'section': sec,
            'use': 'main',
        }
        by_key[key] = (canon, compat)
        out.append(compat)
    return out


def _build_table_compat(
    mv78_table_rows: list[dict],
    sections_compat: list[dict],
    fold_of_doc: dict[str, int],
    roles: list[str],
    marks: list[str],
    role_other_is_miss: bool,
) -> list[dict]:
    """Build 1-to-1 eval table_compat rows aligned with mv78 run/table.jsonl."""
    sec_sent_counts = {
        (s['doc'], s['section']): sum(len(p['frame']) for p in s['paragraphs'])
        for s in sections_compat
    }
    role_set = set(roles)
    seen_keys: set[tuple[str, str, int]] = set()
    out: list[dict] = []

    for i, obj in enumerate(mv78_table_rows, 1):
        doc = mtm._req(obj, 'doc', mtm._is_str, f'mv78 table line {i}')
        sec = mtm._req(obj, 'section', mtm._is_str, f'mv78 table line {i}')
        sent = mtm._req(obj, 'sentence', lambda x: mtm._is_int(x) and x >= 0, f'mv78 table line {i}')
        area = mtm._req(obj, 'area', mtm._is_str, f'mv78 table line {i}')
        role_obj = mtm._req(obj, 'role', lambda x: isinstance(x, dict), f'mv78 table line {i}')
        marks_obj = mtm._req(obj, 'marks', lambda x: isinstance(x, dict), f'mv78 table line {i}')

        sec_key = (doc, sec)
        if sec_key not in sec_sent_counts:
            raise SystemExit(f'refused: mv78 table line {i} references unknown section')
        if sent >= sec_sent_counts[sec_key]:
            raise SystemExit(f'refused: mv78 table line {i} sentence index out of range')
        row_key = (doc, sec, sent)
        if row_key in seen_keys:
            raise SystemExit(f'refused: mv78 table line {i} duplicate sentence key')
        seen_keys.add(row_key)
        if doc not in fold_of_doc:
            raise SystemExit(f'refused: mv78 document at line {i} absent from MV-75/MV-76 fold map')

        for rk in ('A', 'B'):
            if rk not in role_obj or (role_obj[rk] is not None and role_obj[rk] not in role_set):
                raise SystemExit(f'refused: mv78 table line {i} malformed role.{rk}')
        agreed_role = (
            role_obj['A']
            if (
                role_obj['A'] == role_obj['B']
                and role_obj['A'] is not None
                and (not role_other_is_miss or role_obj['A'] != 'other')
            )
            else None
        )

        agreed_marks: dict[str, str | None] = {}
        clean_marks: dict[str, dict] = {}
        for m in marks:
            if m not in marks_obj or not isinstance(marks_obj[m], dict):
                raise SystemExit(f'refused: mv78 table line {i} missing mark {m}')
            mc = marks_obj[m]
            if 'A' not in mc or 'B' not in mc:
                raise SystemExit(f'refused: mv78 table line {i} malformed mark {m}')
            if mc['A'] not in mtm.MARK_ANSWERS or mc['B'] not in mtm.MARK_ANSWERS:
                raise SystemExit(f'refused: mv78 table line {i} invalid mark answer for {m}')
            agreed_marks[m] = mc['A'] if (mc['A'] == mc['B'] and mc['A'] in ('yes', 'no')) else None
            clean_marks[m] = {'A': mc['A'], 'B': mc['B']}

        out.append({
            'doc': doc,
            'section': sec,
            'index': sent,
            'sentence': sent,
            'area': area,
            'mv75_fold': int(fold_of_doc[doc]),
            'agreed_role': agreed_role,
            'agreed_marks': agreed_marks,
            'role': {'A': role_obj['A'], 'B': role_obj['B']},
            'marks': clean_marks,
        })
    return out


def _extract_mv79_thresholds(cal_results: dict, n_folds: int) -> dict[str, dict[str, list[float]]]:
    runs = cal_results.get('runs')
    if not isinstance(runs, dict):
        raise SystemExit('refused: mv79 calibration_results.json missing runs')
    out: dict[str, dict[str, list[float]]] = {}
    for run_name in RUN_NAMES:
        r_obj = runs.get(run_name)
        if not isinstance(r_obj, dict) or not isinstance(r_obj.get('marks'), dict):
            raise SystemExit(f'refused: mv79 calibration_results.json missing runs.{run_name}.marks')
        out[run_name] = {}
        for m in D112_V3_MARKS:
            m_obj = r_obj['marks'].get(m)
            if not isinstance(m_obj, dict) or not isinstance(m_obj.get('fold_thresholds'), dict):
                raise SystemExit(f'refused: mv79 missing fold_thresholds for {run_name}.{m}')
            vals = m_obj['fold_thresholds'].get('values')
            if not isinstance(vals, list) or len(vals) != n_folds or not all(mtm._is_num(v) and 0.0 < float(v) < 1.0 for v in vals):
                raise SystemExit(f'refused: mv79 malformed fold_thresholds.values for {run_name}.{m}')
            out[run_name][m] = [float(v) for v in vals]
    return out


def _extract_internal_3x_reference(results_obj: dict, label: str) -> dict:
    heads = results_obj.get('heads')
    if not isinstance(heads, dict):
        raise SystemExit(f'refused: {label}/results.json missing heads')
    ref = {'shared': {}, 'only:role': {}, 'interference': {}}
    for h in ACTIVE_HEADS:
        h_obj = heads.get(h)
        if not isinstance(h_obj, dict) or not isinstance(h_obj.get('arms'), dict):
            raise SystemExit(f'refused: {label}/results.json missing heads.{h}.arms')
        s_fig = h_obj['arms'].get('shared', {}).get('figure')
        if not mtm._is_num(s_fig):
            raise SystemExit(f'refused: {label}/results.json missing finite shared figure for {h}')
        ref['shared'][h] = float(s_fig)
        if h == 'role':
            o_fig = h_obj['arms'].get('only:role', {}).get('figure')
            if not mtm._is_num(o_fig):
                raise SystemExit(f'refused: {label}/results.json missing finite only:role figure for role')
            ref['only:role']['role'] = float(o_fig)
            d_fig = h_obj.get('interference', {}).get('D', {}).get('figure')
            ref['interference']['role'] = float(d_fig) if mtm._is_num(d_fig) else None
    return ref


def _extract_mv78_llm_ceiling(report78: dict) -> dict:
    overall = report78.get('overall_role_kappa')
    if not isinstance(overall, dict) or not mtm._is_num(overall.get('kappa')):
        raise SystemExit('refused: mv78 report.json missing overall_role_kappa.kappa')
    mean_mark = report78.get('mean_mark_kappa')
    if not mtm._is_num(mean_mark):
        raise SystemExit('refused: mv78 report.json missing mean_mark_kappa')
    marks_list = report78.get('marks')
    if not isinstance(marks_list, list):
        raise SystemExit('refused: mv78 report.json missing marks list')
    marks_map: dict[str, float] = {}
    for entry in marks_list:
        if isinstance(entry, dict) and isinstance(entry.get('name'), str) and mtm._is_num(entry.get('kappa')):
            marks_map[entry['name']] = float(entry['kappa'])
    for m in D112_V3_MARKS:
        if m not in marks_map:
            raise SystemExit(f'refused: mv78 report.json missing mark ceiling for {m}')
    return {
        'role': float(overall['kappa']),
        'role_ci_95': overall.get('kappa_ci_95'),
        'mean_mark_kappa': float(mean_mark),
        'marks': marks_map,
    }


def verify_inputs(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv79_dir: Path = MV79_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Verify all upstream MV-75/MV-76/MV-78/MV-79/MV-33 inputs, archived plans, 60 checkpoints, zero overlap & folds."""
    mv75_dir = Path(mv75_dir)
    mv76_dir = Path(mv76_dir)
    mv78_dir = Path(mv78_dir)
    mv79_dir = Path(mv79_dir)

    exp = expected_sha256 or {}
    upstream_sha256 = {
        'mv78': _verify_file_hashes(mv78_dir, tuple(MV78_SHA256), exp.get('mv78'), 'mv78'),
        'mv75': _verify_file_hashes(mv75_dir, tuple(MV75_SHA256), exp.get('mv75'), 'mv75'),
        'mv76': _verify_file_hashes(mv76_dir, tuple(MV76_SHA256), exp.get('mv76'), 'mv76'),
        'mv79': _verify_file_hashes(mv79_dir, tuple(MV79_SHA256), exp.get('mv79'), 'mv79'),
    }

    mv75_plan, mv75_plan_sha = _load_archived_plan(mv75_dir, 'mv75')
    mv76_plan, mv76_plan_sha = _load_archived_plan(mv76_dir, 'mv76')

    if mv75_plan.roles != mv76_plan.roles or mv75_plan.marks != mv76_plan.marks:
        raise SystemExit('refused: mv75 and mv76 roles/marks differ')
    if tuple(mv75_plan.active_heads) != ACTIVE_HEADS or tuple(mv76_plan.active_heads) != ACTIVE_HEADS:
        raise SystemExit('refused: mv75/mv76 active_heads do not match canonical D-112 v3 heads')
    if mv75_plan.arms != ['shared', 'only:role'] or mv76_plan.arms != ['shared', 'only:role']:
        raise SystemExit('refused: mv75/mv76 arms must be ["shared", "only:role"]')
    if mv75_plan.folds != 5 or mv76_plan.folds != 5:
        raise SystemExit('refused: mv75/mv76 must have 5 folds')
    if mv75_plan.fold_of_doc != mv76_plan.fold_of_doc:
        raise SystemExit('refused: mv75 and mv76 fold_of_doc mappings differ')
    if mv75_plan.config['evaluation']['role_other_is_miss'] != mv76_plan.config['evaluation']['role_other_is_miss']:
        raise SystemExit('refused: mv75 and mv76 role_other_is_miss settings differ')
    if mv75_plan.config['input']['include_heading_and_para_marks'] or mv76_plan.config['input']['include_heading_and_para_marks']:
        raise SystemExit('refused: mv75/mv76 include_heading_and_para_marks must be False')

    pred75 = mtm._load_json(mv75_dir / 'predictions.json', 'mv75/predictions.json')
    pred76 = mtm._load_json(mv76_dir / 'predictions.json', 'mv76/predictions.json')
    ckpts75, n_ckpts75 = _resolve_selected_checkpoints(mv75_dir, 'mv75', mv75_plan, mv75_plan_sha, pred75)
    ckpts76, n_ckpts76 = _resolve_selected_checkpoints(mv76_dir, 'mv76', mv76_plan, mv76_plan_sha, pred76)
    if n_ckpts75 != 30 or n_ckpts76 != 30:
        raise SystemExit(f'refused: expected 30 selected checkpoints per run, got mv75={n_ckpts75}, mv76={n_ckpts76}')

    frz78 = mtm._load_json(mv78_dir / 'freeze.json', 'mv78/freeze.json')
    rep78 = mtm._load_json(mv78_dir / 'run' / 'report.json', 'mv78/run/report.json')
    raw_secs78 = _read_jsonl(mv78_dir / 'sections.jsonl', 'mv78/sections.jsonl')
    raw_tbl78 = _read_jsonl(mv78_dir / 'run' / 'table.jsonl', 'mv78/run/table.jsonl')
    res75 = mtm._load_json(mv75_dir / 'results.json', 'mv75/results.json')
    res76 = mtm._load_json(mv76_dir / 'results.json', 'mv76/results.json')
    cal79 = mtm._load_json(mv79_dir / 'calibration_results.json', 'mv79/calibration_results.json')

    # Verify MV-78 exclusion flags in freeze.json
    excl78 = (frz78.get('slice') or {}).get('exclusions') or {}
    for key in ('mv33_docs_overlap', 'test_half_docs_overlap', 'sentence_keys_overlap'):
        if key not in excl78 or excl78[key] != 0:
            raise SystemExit(f'refused: mv78 freeze.json slice.exclusions.{key} is missing or non-zero ({excl78.get(key)!r})')

    # Deduplicate sections and build table_compat
    sections_compat = _deduplicate_mv78_sections(raw_secs78)
    role_other_is_miss = bool(mv75_plan.config['evaluation']['role_other_is_miss'])
    table_compat = _build_table_compat(
        raw_tbl78, sections_compat, mv75_plan.fold_of_doc,
        mv75_plan.roles, mv75_plan.marks, role_other_is_miss,
    )

    # Zero sentence-key overlap with MV-75 and MV-76
    keys78 = {(r['doc'], r['section'], r['sentence']) for r in table_compat}
    keys75 = {(r['doc'], r['section'], r['sentence']) for r in mv75_plan.rows}
    keys76 = {(r['doc'], r['section'], r['sentence']) for r in mv76_plan.rows}
    overlap75 = len(keys78 & keys75)
    overlap76 = len(keys78 & keys76)
    if overlap75 != 0 or overlap76 != 0:
        raise SystemExit(f'refused: non-zero sentence-key overlap with 3x training data (mv75={overlap75}, mv76={overlap76})')

    # Zero MV-33 doc overlap (on disk if mv33_dir present)
    docs78 = {r['doc'] for r in table_compat}
    mv33_docs_checked = 0
    mv33_docs_overlap = 0
    if mv33_dir is not None and Path(mv33_dir).is_dir():
        mv33_docs = d112p3._collect_mv33_docs(mv33_dir)
        mv33_docs_checked = len(mv33_docs)
        mv33_docs_overlap = len(docs78 & mv33_docs)
        if mv33_docs_overlap != 0:
            raise SystemExit(f'refused: MV-78 overlaps {mv33_docs_overlap} MV-33 document(s)')

    # 100% verbatim document-fold consistency across mv78/freeze.json, mv75/plan.json, mv76/plan.json
    mv78_folds_decl = frz78.get('mv75_folds')
    if not isinstance(mv78_folds_decl, dict) or set(mv78_folds_decl) != {str(f) for f in range(5)}:
        raise SystemExit('refused: mv78 freeze.json missing mv75_folds for folds 0..4')

    obs_docs_by_fold = {f: set() for f in range(5)}
    obs_sents_by_fold = {f: 0 for f in range(5)}
    for r in table_compat:
        f = r['mv75_fold']
        if mv75_plan.fold_of_doc.get(r['doc']) != f or mv76_plan.fold_of_doc.get(r['doc']) != f:
            raise SystemExit('refused: document fold mismatch between mv75 and mv76')
        obs_docs_by_fold[f].add(r['doc'])
        obs_sents_by_fold[f] += 1

    fold_counts: dict[str, dict[str, int]] = {}
    for f in range(5):
        f_str = str(f)
        decl = mv78_folds_decl[f_str]
        if not isinstance(decl, dict):
            raise SystemExit(f'refused: mv78 freeze.json mv75_folds[{f_str!r}] malformed')
        if decl.get('documents') != len(obs_docs_by_fold[f]):
            raise SystemExit(
                f'refused: fold {f} document count mismatch (mv78 freeze={decl.get("documents")}, observed={len(obs_docs_by_fold[f])})'
            )
        if decl.get('sentences') != obs_sents_by_fold[f]:
            raise SystemExit(
                f'refused: fold {f} sentence count mismatch (mv78 freeze={decl.get("sentences")}, observed={obs_sents_by_fold[f]})'
            )
        # Verify zero training-fold leakage: no MV-78 doc in fold f appears in any train unit of fold f (u['fold'] != f)
        for u in mv75_plan.units:
            if u['fold'] != f and u['doc'] in obs_docs_by_fold[f]:
                raise SystemExit(f'refused: document fold leakage detected in mv75 fold {f}')
        fold_counts[f_str] = {
            'documents': len(obs_docs_by_fold[f]),
            'sentences': obs_sents_by_fold[f],
        }

    mv79_thresholds = _extract_mv79_thresholds(cal79, n_folds=5)
    internal_3x_reference = {
        'mv75': _extract_internal_3x_reference(res75, 'mv75'),
        'mv76': _extract_internal_3x_reference(res76, 'mv76'),
    }
    mv78_llm_ceiling = _extract_mv78_llm_ceiling(rep78)

    agreed_by_head = {
        'role': sum(r['agreed_role'] is not None for r in table_compat),
        **{m: sum(r['agreed_marks'][m] is not None for r in table_compat) for m in D112_V3_MARKS},
    }
    total_context_sents = sum(sum(len(p['frame']) for p in s['paragraphs']) for s in sections_compat)

    return {
        'upstream_sha256': upstream_sha256,
        'mv75_plan': mv75_plan,
        'mv76_plan': mv76_plan,
        'mv75_plan_sha256': mv75_plan_sha,
        'mv76_plan_sha256': mv76_plan_sha,
        'selected_checkpoints': {'mv75': ckpts75, 'mv76': ckpts76},
        'checkpoints_pinned': n_ckpts75 + n_ckpts76,
        'sections_compat': sections_compat,
        'table_compat': table_compat,
        'mv79_thresholds': mv79_thresholds,
        'internal_3x_reference': internal_3x_reference,
        'mv78_llm_ceiling': mv78_llm_ceiling,
        'sentence_key_overlap_mv75': overlap75,
        'sentence_key_overlap_mv76': overlap76,
        'mv33_docs_overlap': mv33_docs_overlap,
        'mv33_docs_checked': mv33_docs_checked,
        'population': {
            'documents': len(docs78),
            'areas': len({r['area'] for r in table_compat}),
            'sections': len(sections_compat),
            'stretches': len(raw_secs78),
            'eval_sentences': len(table_compat),
            'total_context_sentences': total_context_sents,
            'folds': 5,
            'fold_counts': fold_counts,
            'agreed_by_head': agreed_by_head,
            'sentence_key_overlap_mv75': overlap75,
            'sentence_key_overlap_mv76': overlap76,
            'mv33_docs_overlap': mv33_docs_overlap,
            'mv33_docs_checked': mv33_docs_checked,
            'document_fold_leakage': 0,
            'fold_consistency_verified': True,
        },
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
            '/work/gpuqueue/bin/gq run -c cpu:2 -e 2m -n "embed-write MV-82 verify-freeze" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv78_external_eval verify-freeze --out {out}{rec_flag}'
        ),
        'score': (
            '/work/gpuqueue/bin/gq run -c gpu.3090:1 -e 10m -n "embed-write MV-82 score" -- '
            'env PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv78_external_eval score --out {out}{rec_flag}'
        ),
        'evaluate': (
            '/work/gpuqueue/bin/gq run -c cpu:4 -e 5m -n "embed-write MV-82 evaluate" -- '
            'env PYTHONPATH=. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 '
            f'/work/embed-write/.venv/bin/python -m experiments.d112_mv78_external_eval evaluate --out {out}{rec_flag}'
        ),
    }


# --- Step 1: freeze & verify_freeze (zero checkpoint loads, zero GPU inference) -----------------------------------

def freeze(
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv79_dir: Path = MV79_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    out: Path = OUT,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
) -> dict:
    """Execute MV-82 Step 1 freeze (pure CPU, 0 checkpoint loads, 0 GPU inference, strictly 3 private files)."""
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
        mv79_dir=mv79_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    sec_path = out / 'sections_compat.jsonl'
    tbl_path = out / 'table_compat.jsonl'
    _atomic_jsonl(sec_path, verified['sections_compat'])
    _atomic_jsonl(tbl_path, verified['table_compat'])

    output_sha256 = {
        'sections_compat.jsonl': mtm._sha256_file(sec_path),
        'table_compat.jsonl': mtm._sha256_file(tbl_path),
    }
    code_sha = _code_hashes()
    bootstrap_cfg = {
        'unit': 'document',
        'draws': BOOTSTRAP_DRAWS,
        'rng': 'numpy.random.default_rng(seed)',
        'percentile_method': 'linear',
        'seeds': {
            'mv75_external': MV75_BOOTSTRAP_SEED,
            'mv76_external': MV76_BOOTSTRAP_SEED,
            'mv76_vs_mv75_external': SCALING_BOOTSTRAP_SEED,
            'mv79_threshold_transfer': THRESHOLD_BOOTSTRAP_SEED,
        },
        'granularity_note': NINE_DOC_GRANULARITY_NOTE,
    }
    step2_cmds = _step2_commands(out, record_path)

    freeze_obj = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'gpu_inference_run': False,
        'checkpoints_loaded': False,
        'fits_run': 0,
        'requests_sent': 0,
        'cloud_spend_usd': 0.0,
        'upstream_sha256': verified['upstream_sha256'],
        'code_sha256': code_sha,
        'output_sha256': output_sha256,
        'checkpoints_pinned': verified['checkpoints_pinned'],
        'selected_checkpoints': verified['selected_checkpoints'],
        'mv79_thresholds': verified['mv79_thresholds'],
        'internal_3x_reference': verified['internal_3x_reference'],
        'mv78_llm_ceiling': verified['mv78_llm_ceiling'],
        'population': verified['population'],
        'bootstrap': bootstrap_cfg,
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
            'not_mv46_final_scheme': True,
            'status': (
                'Step 1 review-gated D-034 freeze (D-110, D-112). Strictly LLM-built provisional '
                'zero-shot external validation of D-023-audited MV-75 (ModernBERT-base, PR #1514), '
                'MV-76 (ModernBERT-large, PR #1517), and MV-79 nested-CV calibrated mark thresholds '
                '(PR #1522) on D-023-audited MV-78 (2,404 fresh zero-overlap sentences, PR #1527). '
                'Zero GPU inference, zero checkpoint loads, zero fits, zero LLM requests, $0.00 USD. '
                'NOT MV-46 final scheme and decides nothing for MV-33, MV-43, MV-44, or MV-46.'
            ),
            'disclaimer': DISCLAIMER,
            'gpu_inference_run': False,
            'checkpoints_loaded': False,
            'fits_run': 0,
            'requests_sent': 0,
            'cloud_spend_usd': 0.0,
            'step2_preconditions': STEP2_PRECONDITIONS,
            'population': verified['population'],
            'checkpoints_pinned': verified['checkpoints_pinned'],
            'selected_checkpoints': verified['selected_checkpoints'],
            'mv79_thresholds': verified['mv79_thresholds'],
            'internal_3x_reference': verified['internal_3x_reference'],
            'mv78_llm_ceiling': verified['mv78_llm_ceiling'],
            'bootstrap': bootstrap_cfg,
            'verdict_rules': VERDICT_RULES,
            'upstream_sha256': verified['upstream_sha256'],
            'output_sha256': output_sha256,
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
        'output_sha256': output_sha256,
        'record_sha256': record_sha,
        'code_sha256': code_sha,
        'checkpoints_pinned': verified['checkpoints_pinned'],
        'gpu_inference_run': False,
        'checkpoints_loaded': False,
        'cloud_spend_usd': 0.0,
        'population': verified['population'],
    }


def verify_freeze(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv79_dir: Path = MV79_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    allow_step2_outputs: bool = False,
) -> dict:
    """Fail-closed verification of MV-82 Step 1 freeze (zero checkpoint loads, zero GPU inference)."""
    out = Path(out)
    frz_path = out / 'freeze.json'
    frz = mtm._load_json(frz_path, 'mv82/freeze.json')
    if frz.get('row') != ROW or frz.get('gate') != GATE:
        raise SystemExit('refused: freeze.json row/gate mismatch')
    if frz.get('gpu_inference_run') is not False or frz.get('checkpoints_loaded') is not False:
        raise SystemExit('refused: Step 1 freeze.json must record gpu_inference_run=false and checkpoints_loaded=false')
    if frz.get('cloud_spend_usd') != 0.0:
        raise SystemExit('refused: Step 1 freeze.json cloud_spend_usd must be 0.0')

    present = sorted(p.name for p in out.iterdir())
    if not allow_step2_outputs and present != sorted(STEP1_FILES):
        raise SystemExit(f'refused: Step 1 out dir must contain strictly {list(STEP1_FILES)}, found {present}')
    for req_file in STEP1_FILES:
        if req_file not in present:
            raise SystemExit(f'refused: missing required Step 1 file {req_file}')

    for fname in ('sections_compat.jsonl', 'table_compat.jsonl'):
        actual_sha = mtm._sha256_file(out / fname)
        if actual_sha != (frz.get('output_sha256') or {}).get(fname):
            raise SystemExit(f'refused: {fname} sha256 does not match freeze.json')

    if frz.get('code_sha256') != _code_hashes():
        raise SystemExit('refused: code has changed since freeze.json')

    verified = verify_inputs(
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv79_dir=mv79_dir,
        mv33_dir=mv33_dir,
        expected_sha256=expected_sha256,
    )
    if frz.get('upstream_sha256') != verified['upstream_sha256']:
        raise SystemExit('refused: upstream_sha256 in freeze.json does not match disk')
    if frz.get('selected_checkpoints') != verified['selected_checkpoints']:
        raise SystemExit('refused: selected_checkpoints in freeze.json does not match disk')
    if frz.get('mv79_thresholds') != verified['mv79_thresholds']:
        raise SystemExit('refused: mv79_thresholds in freeze.json does not match mv79 calibration_results.json')
    if frz.get('population') != verified['population']:
        raise SystemExit('refused: population in freeze.json does not match inputs')

    frz_sha = mtm._sha256_file(frz_path)
    if record_path is not None:
        rec = mtm._load_json(Path(record_path), 'preregistration record')
        if rec.get('freeze_sha256') != frz_sha:
            raise SystemExit('refused: preregistration record freeze_sha256 mismatch')
        if rec.get('code_sha256') != frz.get('code_sha256'):
            raise SystemExit('refused: preregistration record code_sha256 mismatch')
        if rec.get('output_sha256') != frz.get('output_sha256'):
            raise SystemExit('refused: preregistration record output_sha256 mismatch')

    return {
        'ok': True,
        'row': ROW,
        'freeze_sha256': frz_sha,
        'output_sha256': frz['output_sha256'],
        'checkpoints_pinned': verified['checkpoints_pinned'],
        'files': present,
        'verified': verified,
        'freeze': frz,
    }


# --- Step 2: score (fold-k-only checkpoint inference on MV-78) ----------------------------------------------------

def _tokenize_external_sections(
    sections_compat: list[dict],
    table_compat: list[dict],
    fold_of_doc: dict[str, int],
    plan_obj: mtm.Plan,
) -> tuple[list[dict], list[int], int]:
    """Tokenize MV-78 sections_compat identically to move_tagger_multi.tokenize_section."""
    enc_cfg = plan_obj.config['encoder']
    inp_cfg = plan_obj.config['input']
    hf_tokenizer = None
    if enc_cfg['kind'] == 'hf':
        import tokenizers
        hf_tokenizer = tokenizers.Tokenizer.from_file(str(Path(enc_cfg['model_dir']) / 'tokenizer.json'))

    units: list[dict] = []
    sec_starts: dict[tuple[str, str], int] = {}
    total_sents = 0
    for sec_idx, sec in enumerate(sections_compat):
        doc = sec['doc']
        fold = int(fold_of_doc[doc])
        n_s = sum(len(p['frame']) for p in sec['paragraphs'])
        start = total_sents
        sec_starts[(doc, sec['section'])] = start
        total_sents += n_s
        made = mtm.tokenize_section(sec, enc_cfg, inp_cfg, hf_tokenizer)
        for u in made:
            la, lb = u['local_span']
            units.append({
                'section_index': sec_idx,
                'doc': doc,
                'section': sec['section'],
                'fold': fold,
                'ids': u['ids'],
                'marks': u['marks'],
                'span': (start + la, start + lb),
                'local_span': (la, lb),
            })

    eval_indices = [sec_starts[(r['doc'], r['section'])] + int(r['index']) for r in table_compat]
    return units, eval_indices, total_sents


def score(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv79_dir: Path = MV79_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    engine_factory=None,
    device: str | None = None,
) -> dict:
    """Step 2: score MV-78 fold-k sections strictly with fold-k MV-75 and MV-76 checkpoints."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv79_dir=mv79_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz = vf['freeze']
    verified = vf['verified']
    sections_compat = _read_jsonl(out / 'sections_compat.jsonl', 'mv82/sections_compat.jsonl')
    table_compat = _read_jsonl(out / 'table_compat.jsonl', 'mv82/table_compat.jsonl')

    began = time.time()
    pred_shas: dict[str, str] = {}
    precision_map: dict[str, str | None] = {}
    card_map: dict[str, str | None] = {}
    peak_vram_mb = 0.0
    n_total_sents_out = 0

    run_dirs = {'mv75': Path(mv75_dir), 'mv76': Path(mv76_dir)}
    run_plans = {'mv75': verified['mv75_plan'], 'mv76': verified['mv76_plan']}

    for run_name in RUN_NAMES:
        plan_obj = run_plans[run_name]
        run_dir = run_dirs[run_name]
        units, eval_indices, total_sents = _tokenize_external_sections(
            sections_compat, table_compat, plan_obj.fold_of_doc, plan_obj,
        )
        n_total_sents_out = total_sents
        k_need = len(plan_obj.config['training']['seeds'])

        eng = (
            engine_factory(run_name, plan_obj, device)
            if engine_factory is not None
            else mtm.TorchEngine(plan_obj, device=device)
        )
        precision_map[run_name] = getattr(eng, 'precision', None)
        card_map[run_name] = getattr(eng, 'card', None)

        if str(getattr(eng, 'device', '')).startswith('cuda'):
            import torch
            torch.cuda.reset_peak_memory_stats(eng.device)

        arrays: dict[str, np.ndarray] = {}
        for arm in plan_obj.arms:
            for h in mtm.arm_heads(arm, plan_obj.active_heads):
                arrays[f'{arm}__{h}'] = np.full(
                    (k_need, total_sents, len(plan_obj.head_classes[h])),
                    np.nan,
                    dtype=np.float64,
                )

        # Stream ONE checkpoint at a time; strictly route fold-k units to fold-k checkpoints
        for arm in plan_obj.arms:
            a_heads = mtm.arm_heads(arm, plan_obj.active_heads)
            for f in range(plan_obj.folds):
                fold_units = [u for u in units if u['fold'] == f]
                ckpts = frz['selected_checkpoints'][run_name][arm][str(f)]
                if len(ckpts) != k_need:
                    raise SystemExit(f'refused: {run_name} {arm} fold {f} expected {k_need} checkpoints, got {len(ckpts)}')
                for place_idx, ckpt in enumerate(ckpts):
                    wpath = run_dir / ckpt['safetensors_relpath']
                    model = eng.load(wpath)
                    probs_map = eng.probabilities(model, fold_units)
                    for h in a_heads:
                        arr = arrays[f'{arm}__{h}']
                        for u, p in zip(fold_units, probs_map[h], strict=True):
                            a, b = u['span']
                            arr[place_idx, a:b] = p
                    del model
                    mtm._release_memory(eng)

        eval_arrays: dict[str, np.ndarray] = {}
        eval_idx_arr = np.asarray(eval_indices, dtype=np.int64)
        for key, arr in arrays.items():
            if not np.all(np.isfinite(arr)):
                raise SystemExit(f'refused: non-finite predicted probabilities for {run_name}/{key}')
            eval_arrays[key] = arr[:, eval_idx_arr, :]

        if str(getattr(eng, 'device', '')).startswith('cuda'):
            import torch
            peak_vram_mb = max(peak_vram_mb, float(torch.cuda.max_memory_allocated(eng.device) / (1024 * 1024)))

        npz_path = out / f'{run_name}_predictions.npz'
        with tempfile.NamedTemporaryFile(dir=out, suffix='.npz', delete=False) as tmp:
            np.savez(tmp, **eval_arrays)
        os.replace(tmp.name, npz_path)
        pred_shas[run_name] = mtm._sha256_file(npz_path)

    meta = {
        'row': ROW,
        'gate': GATE,
        'complete': True,
        'freeze_sha256': vf['freeze_sha256'],
        'mv75_predictions_sha256': pred_shas['mv75'],
        'mv76_predictions_sha256': pred_shas['mv76'],
        'n_eval_sentences': len(table_compat),
        'n_total_section_sentences': n_total_sents_out,
        'seconds': round(time.time() - began, 3),
        'peak_vram_mb': round(peak_vram_mb, 2),
        'precision': precision_map,
        'card': card_map,
        'lease': os.environ.get('GQ_LEASE'),
        'code_sha256': _code_hashes(),
    }
    mtm._atomic_json(out / 'score_meta.json', meta)
    return meta


# --- Step 2: pre-registered exhaustive verdicts & evaluate --------------------------------------------------------

def _is_finite_num(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def evaluate_verdicts(
    *,
    mv76_shared_role: float | None,
    mv76_internal_role: float,
    mv76_mark_050: dict[str, float | None],
    scaling_role_ci: tuple[float | None, float | None],
    mv75_transfer_ci: dict[str, tuple[float | None, float | None]],
    mv76_transfer_ci: dict[str, tuple[float | None, float | None]],
) -> dict:
    """Compute pre-registered exhaustive MV-82 verdicts."""
    marks_ge_060 = sum(
        1 for m in PASSING_MARKS
        if _is_finite_num(mv76_mark_050.get(m)) and float(mv76_mark_050[m]) >= PASS_BAR
    )
    role_ok = _is_finite_num(mv76_shared_role)
    role_val = float(mv76_shared_role) if role_ok else float('nan')

    if (
        role_ok
        and role_val >= PASS_BAR
        and (role_val - float(mv76_internal_role)) >= -MAX_EXTERNAL_ROLE_DROP
        and marks_ge_060 >= 5
    ):
        ext_gen = 'holds_externally'
    elif (role_ok and role_val >= PARTIAL_ROLE_BAR) or marks_ge_060 >= 4:
        ext_gen = 'partial_external_generalization'
    else:
        ext_gen = 'degrades_externally'

    s_lo, s_hi = scaling_role_ci
    if _is_finite_num(s_lo) and float(s_lo) > 0.0:
        ext_scaling = 'large_beats_base_externally'
    elif _is_finite_num(s_hi) and float(s_hi) < 0.0:
        ext_scaling = 'base_beats_large_externally'
    else:
        ext_scaling = 'large_neutral_externally'

    def _transfer_verdict(ci_map: dict[str, tuple[float | None, float | None]]) -> str:
        all_safe = all(
            _is_finite_num(ci_map[m][1]) and float(ci_map[m][1]) >= -NON_REGRESSION_MARGIN
            for m in PASSING_MARKS
        )
        if not all_safe:
            return 'thresholds_regressed_keep_050'
        any_gain = any(
            _is_finite_num(ci_map[m][0]) and float(ci_map[m][0]) > 0.0
            for m in PASSING_MARKS
        )
        return 'thresholds_transfer_safely_with_gain' if any_gain else 'thresholds_transfer_safely_neutral'

    return {
        'external_generalization': ext_gen,
        'external_backbone_scaling': ext_scaling,
        'mv79_threshold_transfer': {
            'mv75': _transfer_verdict(mv75_transfer_ci),
            'mv76': _transfer_verdict(mv76_transfer_ci),
        },
        'diagnostics': {
            'mv76_passing_marks_ge_060': marks_ge_060,
            'mv76_role_delta_vs_internal_3x': (
                float(role_val - float(mv76_internal_role)) if role_ok else None
            ),
        },
    }


def _eval_single_run(
    run_name: str,
    npz_data: dict[str, np.ndarray],
    table_compat: list[dict],
    head_classes: dict[str, list[str]],
    internal_ref: dict,
    llm_ceiling: dict,
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    heads_out: dict[str, dict] = {}
    for h_idx, h in enumerate(ACTIVE_HEADS):
        classes = head_classes[h]
        if h == 'role':
            eval_idx = [i for i, r in enumerate(table_compat) if r['agreed_role'] is not None]
            truth_h = [table_compat[i]['agreed_role'] for i in eval_idx]
        else:
            eval_idx = [i for i, r in enumerate(table_compat) if r['agreed_marks'][h] is not None]
            truth_h = [table_compat[i]['agreed_marks'][h] for i in eval_idx]
        docs_h = [table_compat[i]['doc'] for i in eval_idx]

        arm_names = ['shared', 'only:role'] if h == 'role' else ['shared']
        arm_probs = {a: npz_data[f'{a}__{h}'][:, eval_idx, :] for a in arm_names}
        k_need = arm_probs['shared'].shape[0]
        full_preds = {a: mtm._predicted_classes(arm_probs[a].mean(axis=0), classes) for a in arm_names}

        has_both = (h == 'role')
        lopo_preds = {}
        if has_both and k_need >= 2:
            for left in range(k_need):
                places = [j for j in range(k_need) if j != left]
                lopo_preds[f'D_without_{left + 1}'] = (
                    mtm._predicted_classes(arm_probs['only:role'][places].mean(axis=0), classes),
                    mtm._predicted_classes(arm_probs['shared'][places].mean(axis=0), classes),
                )

        def _metric_fn(weights: np.ndarray) -> dict[str, float]:
            res = {a: mi.kappa(full_preds[a], truth_h, weights) for a in arm_names}
            if has_both:
                res['D'] = res['shared'] - res['only:role']
                for name, (pred_alone, pred_shared) in lopo_preds.items():
                    res[name] = mi.kappa(pred_shared, truth_h, weights) - mi.kappa(pred_alone, truth_h, weights)
            return res

        boot = mtm._bootstrap_ci(docs_h, bootstrap_draws, bootstrap_seed + h_idx, _metric_fn)
        ceiling_k = llm_ceiling['role'] if h == 'role' else llm_ceiling['marks'][h]
        arm_summary = {}
        for a in arm_names:
            fig = boot[a]
            int_k = internal_ref[a][h]
            val = fig['figure']
            arm_summary[a] = fig | {
                'internal_3x_kappa': int_k,
                'delta_vs_internal_3x': (float(val - int_k) if val is not None else None),
                'mv78_llm_ceiling_kappa': ceiling_k,
                'delta_vs_mv78_llm_ceiling': (float(val - ceiling_k) if val is not None else None),
            }
        interference = {}
        if has_both:
            interference['D'] = boot['D']
            for name in lopo_preds:
                interference[name] = boot[name]
        heads_out[h] = {'arms': arm_summary, 'interference': interference}

    return {'run_name': run_name, 'backbone': RUN_BACKBONES[run_name], 'heads': heads_out}


def _eval_paired_scaling(
    npz75: dict[str, np.ndarray],
    npz76: dict[str, np.ndarray],
    table_compat: list[dict],
    head_classes: dict[str, list[str]],
    *,
    bootstrap_draws: int,
    bootstrap_seed: int,
) -> dict:
    keys = [*(f'shared__{h}' for h in ACTIVE_HEADS), 'only:role__role']
    out: dict[str, dict] = {}
    for idx, key in enumerate(keys):
        _, h = key.split('__', 1)
        classes = head_classes[h]
        if h == 'role':
            eval_idx = [i for i, r in enumerate(table_compat) if r['agreed_role'] is not None]
            truth_h = [table_compat[i]['agreed_role'] for i in eval_idx]
        else:
            eval_idx = [i for i, r in enumerate(table_compat) if r['agreed_marks'][h] is not None]
            truth_h = [table_compat[i]['agreed_marks'][h] for i in eval_idx]
        docs_h = [table_compat[i]['doc'] for i in eval_idx]

        pred75 = mtm._predicted_classes(npz75[key][:, eval_idx, :].mean(axis=0), classes)
        pred76 = mtm._predicted_classes(npz76[key][:, eval_idx, :].mean(axis=0), classes)

        def _metric_fn(weights: np.ndarray) -> dict[str, float]:
            k75 = mi.kappa(pred75, truth_h, weights)
            k76 = mi.kappa(pred76, truth_h, weights)
            return {'mv75': k75, 'mv76': k76, 'delta': k76 - k75}

        out[key] = mtm._bootstrap_ci(docs_h, bootstrap_draws, bootstrap_seed + idx, _metric_fn)
    return out


def _eval_threshold_transfer(
    run_name: str,
    npz_data: dict[str, np.ndarray],
    table_compat: list[dict],
    thresholds_by_mark: dict[str, list[float]],
    *,
    bootstrap_draws: int,
    bootstrap_seed_base: int,
) -> dict:
    marks_out: dict[str, dict] = {}
    for m_idx, m in enumerate(D112_V3_MARKS):
        eval_idx = [i for i, r in enumerate(table_compat) if r['agreed_marks'][m] is not None]
        docs_m = [table_compat[i]['doc'] for i in eval_idx]
        folds_m = np.array([table_compat[i]['mv75_fold'] for i in eval_idx], dtype=np.int64)
        y_true = np.array([1 if table_compat[i]['agreed_marks'][m] == 'yes' else 0 for i in eval_idx], dtype=np.int8)

        mean_probs = npz_data[f'shared__{m}'][:, eval_idx, :].mean(axis=0)
        p_yes = mean_probs[:, 1].astype(np.float64)
        pred_050 = np.array(
            [1 if c == 'yes' else 0 for c in mtm._predicted_classes(mean_probs, list(mtm.MARK_CLASSES))],
            dtype=np.int8,
        )
        fold_t = [float(t) for t in thresholds_by_mark[m]]
        t_per_row = np.array([fold_t[int(f)] for f in folds_m], dtype=np.float64)
        pred_mv79 = (p_yes >= t_per_row).astype(np.int8)

        def _metric_fn(weights: np.ndarray) -> dict[str, float]:
            k0 = d112cal.binary_kappa(pred_050, y_true, weights)
            km = d112cal.binary_kappa(pred_mv79, y_true, weights)
            return {'kappa_050': k0, 'kappa_mv79': km, 'delta_mv79_vs_050': km - k0}

        boot = mtm._bootstrap_ci(docs_m, bootstrap_draws, bootstrap_seed_base + m_idx, _metric_fn)
        marks_out[m] = {
            'fold_thresholds': fold_t,
            'kappa_050': boot['kappa_050'],
            'kappa_mv79': boot['kappa_mv79'],
            'delta_mv79_vs_050': boot['delta_mv79_vs_050'],
            'classification_050': d112cal.classification_metrics(pred_050, y_true),
            'classification_mv79': d112cal.classification_metrics(pred_mv79, y_true),
            'threshold_free': {
                'pr_auc': d112cal.average_precision_score(p_yes, y_true),
                'roc_auc': d112cal.roc_auc_score(p_yes, y_true),
                'brier': d112cal.brier_score(p_yes, y_true),
                'ece_10': d112cal.expected_calibration_error(p_yes, y_true, n_bins=10),
            },
        }
    return {'run_name': run_name, 'backbone': RUN_BACKBONES[run_name], 'marks': marks_out}


def evaluate(
    out: Path = OUT,
    mv75_dir: Path = MV75_DIR,
    mv76_dir: Path = MV76_DIR,
    mv78_dir: Path = MV78_DIR,
    mv79_dir: Path = MV79_DIR,
    *,
    mv33_dir: Path | None = MV33_DIR,
    record_path: Path | None = RECORD,
    expected_sha256: dict[str, dict[str, str]] | None = DEFAULT_EXPECTED_SHA256,
    bootstrap_draws: int = BOOTSTRAP_DRAWS,
) -> dict:
    """Step 2: evaluate MV-75, MV-76, paired scaling, and MV-79 threshold transfer on MV-78."""
    out = Path(out)
    vf = verify_freeze(
        out=out,
        mv75_dir=mv75_dir,
        mv76_dir=mv76_dir,
        mv78_dir=mv78_dir,
        mv79_dir=mv79_dir,
        mv33_dir=mv33_dir,
        record_path=record_path,
        expected_sha256=expected_sha256,
        allow_step2_outputs=True,
    )
    frz = vf['freeze']
    verified = vf['verified']
    score_meta = mtm._load_json(out / 'score_meta.json', 'mv82/score_meta.json')
    if score_meta.get('complete') is not True:
        raise SystemExit('refused: score_meta.json is not complete')
    if score_meta.get('freeze_sha256') != vf['freeze_sha256']:
        raise SystemExit('refused: score_meta.json freeze_sha256 mismatch')

    npz_maps: dict[str, dict[str, np.ndarray]] = {}
    for run_name in RUN_NAMES:
        npz_path = out / f'{run_name}_predictions.npz'
        if not npz_path.is_file() or mtm._sha256_file(npz_path) != score_meta.get(f'{run_name}_predictions_sha256'):
            raise SystemExit(f'refused: {run_name}_predictions.npz is missing or modified')
        with np.load(npz_path) as data:
            npz_maps[run_name] = {k: data[k].copy() for k in data.files}

    table_compat = _read_jsonl(out / 'table_compat.jsonl', 'mv82/table_compat.jsonl')
    head_classes = verified['mv75_plan'].head_classes

    mv75_ext = _eval_single_run(
        'mv75', npz_maps['mv75'], table_compat, head_classes,
        frz['internal_3x_reference']['mv75'], frz['mv78_llm_ceiling'],
        bootstrap_draws=bootstrap_draws, bootstrap_seed=MV75_BOOTSTRAP_SEED,
    )
    mv76_ext = _eval_single_run(
        'mv76', npz_maps['mv76'], table_compat, head_classes,
        frz['internal_3x_reference']['mv76'], frz['mv78_llm_ceiling'],
        bootstrap_draws=bootstrap_draws, bootstrap_seed=MV76_BOOTSTRAP_SEED,
    )
    scaling = _eval_paired_scaling(
        npz_maps['mv75'], npz_maps['mv76'], table_compat, head_classes,
        bootstrap_draws=bootstrap_draws, bootstrap_seed=SCALING_BOOTSTRAP_SEED,
    )
    transfer = {
        'mv75': _eval_threshold_transfer(
            'mv75', npz_maps['mv75'], table_compat, frz['mv79_thresholds']['mv75'],
            bootstrap_draws=bootstrap_draws, bootstrap_seed_base=THRESHOLD_BOOTSTRAP_SEED,
        ),
        'mv76': _eval_threshold_transfer(
            'mv76', npz_maps['mv76'], table_compat, frz['mv79_thresholds']['mv76'],
            bootstrap_draws=bootstrap_draws, bootstrap_seed_base=THRESHOLD_BOOTSTRAP_SEED + 100,
        ),
    }

    verdicts = evaluate_verdicts(
        mv76_shared_role=mv76_ext['heads']['role']['arms']['shared']['figure'],
        mv76_internal_role=frz['internal_3x_reference']['mv76']['shared']['role'],
        mv76_mark_050={m: mv76_ext['heads'][m]['arms']['shared']['figure'] for m in PASSING_MARKS},
        scaling_role_ci=tuple(scaling['shared__role']['delta']['interval']),
        mv75_transfer_ci={m: tuple(transfer['mv75']['marks'][m]['delta_mv79_vs_050']['interval']) for m in PASSING_MARKS},
        mv76_transfer_ci={m: tuple(transfer['mv76']['marks'][m]['delta_mv79_vs_050']['interval']) for m in PASSING_MARKS},
    )

    results = {
        'row': ROW,
        'gate': GATE,
        'decision': DECISION,
        'version': VERSION,
        'provisional_rehearsal': True,
        'not_mv46_final_scheme': True,
        'disclaimer': DISCLAIMER,
        'complete': True,
        'freeze_sha256': vf['freeze_sha256'],
        'score_meta_sha256': mtm._sha256_file(out / 'score_meta.json'),
        'code_sha256': _code_hashes(),
        'bootstrap_draws': bootstrap_draws,
        'bootstrap_granularity_note': NINE_DOC_GRANULARITY_NOTE,
        'mv75_external': mv75_ext,
        'mv76_external': mv76_ext,
        'mv76_vs_mv75_external': scaling,
        'mv79_threshold_transfer': transfer,
        'verdicts': verdicts,
    }
    mtm._atomic_json(out / 'eval_results.json', results)
    return results


# --- CLI ----------------------------------------------------------------------------------------------------------

def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--mv75-dir', type=Path, default=MV75_DIR)
    p.add_argument('--mv76-dir', type=Path, default=MV76_DIR)
    p.add_argument('--mv78-dir', type=Path, default=MV78_DIR)
    p.add_argument('--mv79-dir', type=Path, default=MV79_DIR)
    p.add_argument('--mv33-dir', type=Path, default=MV33_DIR)
    p.add_argument('--record', type=Path, default=RECORD)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='MV-82: D-112 zero-shot external validation of MV-75, MV-76 & MV-79 on MV-78.'
    )
    sub = parser.add_subparsers(dest='stage', required=True)

    p_freeze = sub.add_parser('freeze')
    _add_common_args(p_freeze)

    p_vf = sub.add_parser('verify-freeze')
    _add_common_args(p_vf)

    p_score = sub.add_parser('score')
    _add_common_args(p_score)
    p_score.add_argument('--device', type=str, default=None)

    p_eval = sub.add_parser('evaluate')
    _add_common_args(p_eval)
    p_eval.add_argument('--bootstrap-draws', type=int, default=BOOTSTRAP_DRAWS)

    args = parser.parse_args(argv)
    common = dict(
        out=args.out,
        mv75_dir=args.mv75_dir,
        mv76_dir=args.mv76_dir,
        mv78_dir=args.mv78_dir,
        mv79_dir=args.mv79_dir,
        mv33_dir=args.mv33_dir,
        record_path=args.record,
    )
    if args.stage == 'freeze':
        res = freeze(**common)
    elif args.stage == 'verify-freeze':
        vf = verify_freeze(**common)
        res = {k: v for k, v in vf.items() if k not in ('verified', 'freeze')}
    elif args.stage == 'score':
        res = score(**common, device=args.device)
    else:
        res = evaluate(**common, bootstrap_draws=args.bootstrap_draws)

    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
