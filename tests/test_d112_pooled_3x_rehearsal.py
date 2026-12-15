"""Tests-first unit suite for MV-75 Step 1 (experiments/d112_pooled_3x_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-64 + MV-67 + MV-73 + MV-33 + ModernBERT fixtures carrying distinct private
sentinel strings to verify:
- fail-closed SHA-256 verification on all 5 MV-64, 6 MV-67, 5 MV-73, 1 MV-74 table_compat,
  and 5 ModernBERT files,
- shape-aware _collect_mv33_docs parsing (freeze.json sections[i]['key'][0] list shape) and
  fail-closed MV-33 overlap refusal,
- strict zero pairwise sentence-key (doc, section, sentence) overlap refusal across all 3 pairs
  (64∩67, 64∩73, 67∩73),
- shared-section paragraph/heading/area mismatch refusal across all 3 pairs,
- deterministic masking of dropped v2 role ``refute_or_reject`` in MV-64 while preserving all 9 marks
  and verifying 0 None roles in MV-73 rolled-up,
- verbatim 24/24 MV-74 & 14/14 MV-67 & 13/13 MV-73 fold preservation with zero document leakage,
- balanced 1/9 mark loss weights and fresh MV-75 seeds (75001..75005; subset bootstrap seeds
  75100/75200/75300 explicitly documented in preregistration JSON),
- deterministic byte-identical ``freeze()`` producing all 7 private files + preregistration JSON
  with 0 fits, 0 requests, $0.00 USD, and zero private token leaks,
- synthetic ``compare`` paired document-level bootstrap delta math (including predictions.json
  metadata/SHA-256 cross-check refusal on mismatch/incomplete, standalone mv73_subset, and optional
  --mv74-dir 2x->3x comparisons).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import d112_pooled_3x_rehearsal as d112p3
from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112w3
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_3x_fixture(
    root: Path,
    *,
    inject_sent_overlap_64_67: bool = False,
    inject_sent_overlap_64_73: bool = False,
    inject_sent_overlap_67_73: bool = False,
    inject_shared_para_mismatch_73: bool = False,
    inject_shared_heading_mismatch_64: bool = False,
    inject_mv33_overlap_doc: bool = False,
    inject_mv73_none_role: bool = False,
) -> dict:
    """Create synthetic MV-64 (10 docs), MV-67 (5 subset docs), MV-73 (4 subset docs), MV-33, and model."""
    mv64 = root / 'mv64'
    mv67 = root / 'mv67'
    mv73 = root / 'mv73'
    mv33 = root / 'mv33'
    (mv64 / 'run').mkdir(parents=True, exist_ok=True)
    (mv67 / 'run').mkdir(parents=True, exist_ok=True)
    (mv73 / 'run').mkdir(parents=True, exist_ok=True)
    mv33.mkdir(parents=True, exist_ok=True)

    v3_roles = list(d112v3.D112_V3_ROLES)
    v2_roles = [*v3_roles, 'refute_or_reject']
    mark_names = list(d112v3.D112_V3_MARKS)

    # 10 docs total:
    # - idx 0..3: in MV-64, MV-67, and MV-73 (4 docs)
    # - idx 4: in MV-64 and MV-67 only (1 doc -> 5 MV-67 docs total)
    # - idx 5..9: in MV-64 only (5 docs -> 10 MV-64 docs total)
    areas = ['biology', 'computing', 'engineering', 'physics', 'social-science']
    doc_specs = [
        (f'{areas[i % 5]}/privdoc-mv67-{i:02d}/paper.md', areas[i % 5], True, i < 4)
        for i in range(5)
    ] + [
        (f'{areas[i % 5]}/privdoc-mv64only-{i:02d}/paper.md', areas[i % 5], False, False)
        for i in range(5)
    ]
    doc_ids = [d for d, _, _, _ in doc_specs]
    doc_slugs = [Path(d).parts[1] for d in doc_ids]
    secret_corpus_token = 'XYZZY_PRIVATE_CORPUS_SENTINEL_751'

    mv67_sections_lines = []
    mv64_sections_lines = []
    mv73_sections_lines = []
    mv67_table_lines = []
    mv64_table_lines = []
    mv73_table_lines = []
    section_ids = []

    all_v3_roles = [*v3_roles, 'other']
    refute_count = 0

    for idx, (doc, area, in_mv67, in_mv73) in enumerate(doc_specs):
        # Shared section across all 3 slices for idx 0..1: 15 sents split 0..4 (67), 5..9 (64), 10..14 (73)
        if in_mv67 and idx < 2:
            sec_name = f'{doc}#sharedsec{idx:02d}'
            section_ids.append(sec_name)
            sents = [
                f'Shared {secret_corpus_token} sentence {i} in {doc}.'
                for i in range(15)
            ]
            para_obj = [{'text': ' '.join(sents), 'frame': sents}]
            heading = f'Private Shared Heading Sentinel 75-{idx}'
            mv67_sections_lines.append(json.dumps({
                'area': area, 'doc': doc, 'heading': heading,
                'paragraphs': para_obj, 'section': sec_name, 'stretch': [0, 5], 'use': 'main',
            }))
            mv64_heading = f'Mismatched Heading 75-{idx}' if (inject_shared_heading_mismatch_64 and idx == 0) else heading
            mv64_sections_lines.append(json.dumps({
                'area': area, 'doc': doc, 'heading': mv64_heading,
                'paragraphs': para_obj, 'section': sec_name, 'stretch': [5, 10], 'use': 'main',
            }))
            mv73_para = para_obj
            if inject_shared_para_mismatch_73 and idx == 0:
                altered = [f'Altered {s}' for s in sents]
                mv73_para = [{'text': ' '.join(altered), 'frame': altered}]
            mv73_sections_lines.append(json.dumps({
                'area': area, 'doc': doc, 'heading': heading,
                'paragraphs': mv73_para, 'section': sec_name, 'stretch': [10, 15], 'use': 'main',
            }))

            # MV-67: sentences 0..4
            for i in range(5):
                r_choice = all_v3_roles[(i + idx) % len(all_v3_roles)]
                m_cells = {
                    m: {'A': 'yes' if (i + m_i) % 2 == 0 else 'no',
                        'B': 'yes' if (i + m_i) % 2 == 0 else 'no',
                        'soft': 1.0 if (i + m_i) % 2 == 0 else 0.0}
                    for m_i, m in enumerate(mark_names)
                }
                mv67_table_lines.append(json.dumps({
                    'doc': doc, 'section': sec_name, 'sentence': i, 'area': area,
                    'role': {'A': r_choice, 'B': r_choice, 'soft': {r_choice: 1.0}},
                    'marks': m_cells,
                }))

            # MV-64: sentences 5..9 (or 4..9 if inject_sent_overlap_64_67)
            start_64 = 4 if (inject_sent_overlap_64_67 and idx == 0) else 5
            for i in range(start_64, 10):
                if idx == 0 and i == 5:
                    role_cell = {'A': 'refute_or_reject', 'B': 'refute_or_reject', 'soft': {'refute_or_reject': 1.0}}
                    refute_count += 1
                elif idx == 0 and i == 6:
                    r_a = v3_roles[0]
                    role_cell = {'A': r_a, 'B': 'refute_or_reject', 'soft': {r_a: 0.5, 'refute_or_reject': 0.5}}
                    refute_count += 1
                else:
                    r_choice = all_v3_roles[(i + idx) % len(all_v3_roles)]
                    role_cell = {'A': r_choice, 'B': r_choice, 'soft': {r_choice: 1.0}}
                m_cells = {
                    m: {'A': 'yes' if (i + m_i) % 3 == 0 else 'no',
                        'B': 'yes' if (i + m_i) % 3 == 0 else 'no',
                        'soft': 1.0 if (i + m_i) % 3 == 0 else 0.0}
                    for m_i, m in enumerate(mark_names)
                }
                mv64_table_lines.append(json.dumps({
                    'doc': doc, 'section': sec_name, 'sentence': i, 'area': area,
                    'role': role_cell, 'marks': m_cells,
                }))

            # MV-73: sentences 10..14 (or overlap 9 if 64_73, or 0 if 67_73)
            sent_indices_73 = list(range(10, 15))
            if inject_sent_overlap_64_73 and idx == 0:
                sent_indices_73 = [9, *sent_indices_73]
            if inject_sent_overlap_67_73 and idx == 0:
                sent_indices_73 = [0, *sent_indices_73]
            for i in sent_indices_73:
                if inject_mv73_none_role and idx == 0 and i == 10:
                    role_cell = {'A': None, 'B': None, 'soft': None}
                else:
                    r_choice = all_v3_roles[(i + idx + 1) % len(all_v3_roles)]
                    role_cell = {'A': r_choice, 'B': r_choice, 'soft': {r_choice: 1.0}}
                m_cells = {
                    m: {'A': 'yes' if (i + m_i + 1) % 2 == 0 else 'no',
                        'B': 'yes' if (i + m_i + 1) % 2 == 0 else 'no',
                        'soft': 1.0 if (i + m_i + 1) % 2 == 0 else 0.0}
                    for m_i, m in enumerate(mark_names)
                }
                mv73_table_lines.append(json.dumps({
                    'doc': doc, 'section': sec_name, 'sentence': i, 'area': area,
                    'role': role_cell, 'marks': m_cells,
                }))
        elif in_mv67:
            # Separate sections for MV-67, MV-64, and (if in_mv73) MV-73
            targets = [
                (f'{doc}#sec67_{idx:02d}', mv67_sections_lines, mv67_table_lines, 0),
                (f'{doc}#sec64_{idx:02d}', mv64_sections_lines, mv64_table_lines, 3),
            ]
            if in_mv73:
                targets.append((f'{doc}#sec73_{idx:02d}', mv73_sections_lines, mv73_table_lines, 5))
            for sec_name, target_sec, target_tbl, offset in targets:
                section_ids.append(sec_name)
                sents = [f'Doc {secret_corpus_token} sentence {i} in {sec_name}.' for i in range(6)]
                target_sec.append(json.dumps({
                    'area': area, 'doc': doc,
                    'heading': f'Private Heading Sentinel 75-{idx}-{offset}',
                    'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                    'section': sec_name, 'stretch': [0, len(sents)], 'use': 'main',
                }))
                for i in range(len(sents)):
                    r_choice = all_v3_roles[(i + idx + offset) % len(all_v3_roles)]
                    m_cells = {
                        m: {'A': 'yes' if (i + m_i + offset) % 2 == 0 else 'no',
                            'B': 'yes' if (i + m_i + offset) % 2 == 0 else 'no',
                            'soft': 1.0 if (i + m_i + offset) % 2 == 0 else 0.0}
                        for m_i, m in enumerate(mark_names)
                    }
                    target_tbl.append(json.dumps({
                        'doc': doc, 'section': sec_name, 'sentence': i, 'area': area,
                        'role': {'A': r_choice, 'B': r_choice, 'soft': {r_choice: 1.0}},
                        'marks': m_cells,
                    }))
        else:
            # MV-64-only doc
            sec64 = f'{doc}#sec64only_{idx:02d}'
            section_ids.append(sec64)
            sents = [f'Extra {secret_corpus_token} sentence {i} in {doc}.' for i in range(6)]
            mv64_sections_lines.append(json.dumps({
                'area': area, 'doc': doc,
                'heading': f'Private Extra Heading Sentinel 75-{idx}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                'section': sec64, 'stretch': [0, len(sents)], 'use': 'main',
            }))
            for i in range(len(sents)):
                if idx == 5 and i == 0:
                    role_cell = {'A': 'refute_or_reject', 'B': v3_roles[1], 'soft': {'refute_or_reject': 0.5, v3_roles[1]: 0.5}}
                    refute_count += 1
                else:
                    r_choice = all_v3_roles[(i + idx) % len(all_v3_roles)]
                    role_cell = {'A': r_choice, 'B': r_choice, 'soft': {r_choice: 1.0}}
                m_cells = {
                    m: {'A': 'yes' if (i + m_i) % 2 == 0 else 'no',
                        'B': 'yes' if (i + m_i) % 2 == 0 else 'no',
                        'soft': 1.0 if (i + m_i) % 2 == 0 else 0.0}
                    for m_i, m in enumerate(mark_names)
                }
                mv64_table_lines.append(json.dumps({
                    'doc': doc, 'section': sec64, 'sentence': i, 'area': area,
                    'role': role_cell, 'marks': m_cells,
                }))

    # Write MV-64 files
    (mv64 / 'sections.jsonl').write_text('\n'.join(mv64_sections_lines) + '\n', encoding='utf-8')
    (mv64 / 'run' / 'table.jsonl').write_text('\n'.join(mv64_table_lines) + '\n', encoding='utf-8')
    mv64_table_sha = _sha256_file(mv64 / 'run' / 'table.jsonl')
    (mv64 / 'scheme.json').write_text(json.dumps({
        'meta': {'row': 'MV-64', 'decision': 'D-112', 'version': 'v2'},
        'roles': [{'name': r} for r in v2_roles],
        'marks': [{'name': m} for m in mark_names],
    }, indent=2) + '\n', encoding='utf-8')
    (mv64 / 'run' / 'report.json').write_text(json.dumps({
        'row': 'MV-64-step2', 'decision': 'D-112', 'version': 'v2',
        'table_sha256': mv64_table_sha,
        'population': {'sentences': len(mv64_table_lines), 'documents': 10, 'areas': 5, 'sections': len(mv64_sections_lines)},
        'overall_role_kappa': {'kappa': 0.5547, 'n_both': len(mv64_table_lines)},
        'outside': {'mean_share': 0.05, 'holds_target': True},
        'roles': [{'number': i + 1, 'name': r, 'both_yes': 5, 'kappa': 0.62, 'holds_kappa': True} for i, r in enumerate(v2_roles)],
        'roles_passing_kappa': len(v2_roles),
        'marks': [{'number': i + 1, 'name': m, 'both_yes': 6, 'kappa': 0.65, 'holds_kappa': True} for i, m in enumerate(mark_names)],
        'marks_passing_kappa': len(mark_names),
    }, indent=2) + '\n', encoding='utf-8')
    (mv64 / 'freeze.json').write_text(json.dumps({
        'row': 'MV-64-step1', 'decision': 'D-112', 'version': 'v2',
        'sha256': {
            'scheme.json': _sha256_file(mv64 / 'scheme.json'),
            'sections.jsonl': _sha256_file(mv64 / 'sections.jsonl'),
        },
        'population': {'main': {'sections': len(mv64_sections_lines), 'sentences': len(mv64_table_lines), 'documents': 10, 'areas': 5}},
        'gates': {'folds': {'number': 5, 'seed': 64004}},
        'slice': {'exclusions': {'mv33_docs_overlap': 0, 'test_half_docs_overlap': 0}},
    }, indent=2) + '\n', encoding='utf-8')

    # Write MV-67 files
    (mv67 / 'sections.jsonl').write_text('\n'.join(mv67_sections_lines) + '\n', encoding='utf-8')
    (mv67 / 'run' / 'table.jsonl').write_text('\n'.join(mv67_table_lines) + '\n', encoding='utf-8')
    mv67_table_sha = _sha256_file(mv67 / 'run' / 'table.jsonl')
    (mv67 / 'scheme.json').write_text(json.dumps({
        'meta': {'row': 'MV-67', 'decision': 'D-112', 'version': 'v3'},
        'roles': [{'name': r} for r in v3_roles],
        'marks': [{'name': m} for m in mark_names],
    }, indent=2) + '\n', encoding='utf-8')
    (mv67 / 'config.json').write_text(json.dumps({
        'gates': {'folds': {'number': 5, 'seed': 67004}},
    }, indent=2) + '\n', encoding='utf-8')
    (mv67 / 'run' / 'report.json').write_text(json.dumps({
        'row': 'MV-67-step2', 'decision': 'D-112', 'version': 'v3',
        'table_sha256': mv67_table_sha,
        'population': {'sentences': len(mv67_table_lines), 'documents': 5, 'areas': 5, 'sections': len(mv67_sections_lines)},
        'overall_role_kappa': {'kappa': 0.6126, 'n_both': len(mv67_table_lines)},
        'outside': {'mean_share': 0.0381, 'holds_target': True},
        'roles': [{'number': i + 1, 'name': r, 'both_yes': 5, 'kappa': 0.65, 'holds_kappa': True} for i, r in enumerate(v3_roles)],
        'roles_passing_kappa': len(v3_roles),
        'marks': [{'number': i + 1, 'name': m, 'both_yes': 6, 'kappa': 0.68, 'holds_kappa': True} for i, m in enumerate(mark_names)],
        'marks_passing_kappa': len(mark_names),
    }, indent=2) + '\n', encoding='utf-8')
    (mv67 / 'freeze.json').write_text(json.dumps({
        'row': 'MV-67-step1', 'decision': 'D-112', 'version': 'v3',
        'sha256': {
            'scheme.json': _sha256_file(mv67 / 'scheme.json'),
            'config.json': _sha256_file(mv67 / 'config.json'),
            'sections.jsonl': _sha256_file(mv67 / 'sections.jsonl'),
        },
        'population': {'main': {'sections': len(mv67_sections_lines), 'sentences': len(mv67_table_lines), 'documents': 5, 'areas': 5}},
        'gates': {'folds': {'number': 5, 'seed': 67004}},
        'slice': {'exclusions': {'mv33_docs_overlap': 0, 'test_half_docs_overlap': 0}},
    }, indent=2) + '\n', encoding='utf-8')

    # Write MV-73 files
    (mv73 / 'sections.jsonl').write_text('\n'.join(mv73_sections_lines) + '\n', encoding='utf-8')
    (mv73 / 'run' / 'table_rolled_up.jsonl').write_text('\n'.join(mv73_table_lines) + '\n', encoding='utf-8')
    mv73_rolled_sha = _sha256_file(mv73 / 'run' / 'table_rolled_up.jsonl')
    (mv73 / 'freeze.json').write_text(json.dumps({
        'row': 'MV-73-step1', 'decision': 'D-112', 'version': 'v4-hybrid',
        'sha256': {
            'sections.jsonl': _sha256_file(mv73 / 'sections.jsonl'),
        },
        'population': {'main': {'sections': len(mv73_sections_lines), 'sentences': len(mv73_table_lines), 'documents': 4, 'areas': 4}},
        'slice': {'exclusions': {'mv33_docs_overlap': 0, 'test_half_docs_overlap': 0}},
    }, indent=2) + '\n', encoding='utf-8')
    mv73_freeze_sha = _sha256_file(mv73 / 'freeze.json')
    (mv73 / 'run' / 'report.json').write_text(json.dumps({
        'row': 'MV-73-step2', 'decision': 'D-112', 'version': 'v4-hybrid',
        'freeze_sha256': mv73_freeze_sha,
        'population': {'sentences': len(mv73_table_lines), 'documents': 4, 'areas': 4, 'sections': len(mv73_sections_lines)},
    }, indent=2) + '\n', encoding='utf-8')
    (mv73 / 'run' / 'comparison.json').write_text(json.dumps({
        'row': 'MV-73-step2', 'decision': 'D-112', 'version': 'v4-hybrid',
        'freeze_sha256': mv73_freeze_sha,
        'mv73_rolled_up_table_sha256': mv73_rolled_sha,
        'rolled_up': {
            'roles': [{'name': r} for r in v3_roles],
            'marks': [{'name': m} for m in mark_names],
        },
    }, indent=2) + '\n', encoding='utf-8')

    # Write MV-33 freeze.json matching real schema: sections[i]['key'] = [doc_id, section_heading]
    mv33_sections = [
        {'key': ['biology/privdoc-mv33-00/paper.md', 'Introduction'], 'sentences': 20, 'words': 300, 'drawn': True},
        {'key': ['physics/privdoc-mv33-01/paper.md', 'Methods'], 'sentences': 22, 'words': 310, 'drawn': True},
    ]
    if inject_mv33_overlap_doc:
        mv33_sections.append({'key': [doc_ids[0], 'Overlap Section'], 'sentences': 10, 'words': 150, 'drawn': True})
    (mv33 / 'freeze.json').write_text(json.dumps({
        'row': 'MV-33',
        'sections': mv33_sections,
    }, indent=2) + '\n', encoding='utf-8')

    # Synthetic model dir
    model_dir = root / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_hashes = {}
    for fname in (
        'config.json', 'model.safetensors', 'special_tokens_map.json',
        'tokenizer.json', 'tokenizer_config.json',
    ):
        fpath = model_dir / fname
        fpath.write_text(f'dummy-{fname}', encoding='utf-8')
        model_hashes[fname] = _sha256_file(fpath)

    mv64_hashes = {
        rel: _sha256_file(mv64 / rel)
        for rel in ('freeze.json', 'scheme.json', 'sections.jsonl', 'run/table.jsonl', 'run/report.json')
    }
    mv67_hashes = {
        rel: _sha256_file(mv67 / rel)
        for rel in ('freeze.json', 'scheme.json', 'config.json', 'sections.jsonl', 'run/report.json', 'run/table.jsonl')
    }
    mv73_hashes = {
        rel: _sha256_file(mv73 / rel)
        for rel in ('freeze.json', 'sections.jsonl', 'run/report.json', 'run/table_rolled_up.jsonl', 'run/comparison.json')
    }
    tiny_encoder = {
        'kind': 'tiny', 'vocab_size': 64, 'hidden_size': 16,
        'num_layers': 1, 'num_heads': 2, 'precision': 'fp32',
    }
    return {
        'mv64_dir': mv64,
        'mv67_dir': mv67,
        'mv73_dir': mv73,
        'mv33_dir': mv33,
        'model_dir': model_dir,
        'mv64_hashes': mv64_hashes,
        'mv67_hashes': mv67_hashes,
        'mv73_hashes': mv73_hashes,
        'model_hashes': model_hashes,
        'v3_roles': v3_roles,
        'mark_names': mark_names,
        'doc_ids': doc_ids,
        'doc_slugs': doc_slugs,
        'section_ids': section_ids,
        'secret_corpus_token': secret_corpus_token,
        'refute_count': refute_count,
        'tiny_encoder': tiny_encoder,
    }


def _make_synthetic_probs(plan_obj: mtm.Plan, accuracy: float, seed: int) -> dict[str, np.ndarray]:
    """Build deterministic (K=3, n_sents, n_classes) probability arrays with controlled accuracy."""
    rng = np.random.default_rng(seed)
    k_need = len(plan_obj.config['training']['seeds'])
    n_sents = len(plan_obj.doc_of_sent)
    arrays: dict[str, np.ndarray] = {}
    for arm in plan_obj.arms:
        for h in mtm.arm_heads(arm, plan_obj.active_heads):
            classes = plan_obj.head_classes[h]
            n_cls = len(classes)
            arr = np.full((k_need, n_sents, n_cls), 1.0 / n_cls, dtype=np.float64)
            for g in range(n_sents):
                truth = plan_obj.truth[h][g]
                if truth is None:
                    continue
                t_idx = classes.index(truth)
                hit = rng.random() < accuracy
                pred_idx = t_idx if hit else (t_idx + 1) % n_cls
                probs = np.full(n_cls, 0.05 / max(1, n_cls - 1), dtype=np.float64)
                probs[pred_idx] = 0.95
                arr[:, g, :] = probs
            arrays[f'{arm}__{h}'] = arr
    return arrays


def _write_predictions_pair(run_dir: Path, plan_obj: mtm.Plan, plan_sha: str, accuracy: float, seed: int) -> None:
    """Write predictions.npz and matching predictions.json metadata."""
    npz_path = run_dir / 'predictions.npz'
    np.savez(npz_path, **_make_synthetic_probs(plan_obj, accuracy=accuracy, seed=seed))
    meta = {
        'plan_sha256': plan_sha,
        'predictions_sha256': _sha256_file(npz_path),
        'complete': True,
        'short': [],
        'nonfinite': [],
        'selected_models': {},
        'seconds': 1.0,
        'precision': 'fp32',
        'card': 'synthetic',
        'lease': 'synthetic',
    }
    (run_dir / 'predictions.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


class D112Pooled3xRehearsalTests(unittest.TestCase):
    def test_verify_inputs_pins_all_files_shape_aware_mv33_and_pairwise_overlaps(self):
        self.assertEqual(len(d112p3.MV64_SHA256), 5)
        self.assertEqual(len(d112p3.MV67_SHA256), 6)
        self.assertEqual(len(d112p3.MV73_SHA256), 5)
        self.assertEqual(len(d112p3.MODERNBERT_SHA256), 5)
        self.assertEqual(len(d112p3.MV74_TABLE_COMPAT_SHA256), 64)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            verified = d112p3.verify_inputs(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
            )
            self.assertEqual(verified['roles'], [*fx['v3_roles'], 'other'])
            self.assertEqual(verified['marks'], fx['mark_names'])
            self.assertEqual(verified['sentence_key_overlap'], 0)
            self.assertEqual(verified['mv33_docs_overlap'], 0)
            self.assertEqual(verified['mv33_docs_checked'], 2)
            self.assertEqual(verified['mv73_none_roles'], 0)

            # Refusal on MV-73 sha256 mismatch
            bad73 = dict(fx['mv73_hashes'])
            bad73['run/table_rolled_up.jsonl'] = '3' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112p3.verify_inputs(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=bad73,
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256 mismatch', str(ctx.exception).lower())

            # Refusal on empty/unrecognized MV-33 directory (fail-closed shape check)
            empty_mv33 = root / 'empty_mv33'
            empty_mv33.mkdir()
            with self.assertRaises(SystemExit) as ctx:
                d112p3._collect_mv33_docs(empty_mv33)
            self.assertIn('mv-33', str(ctx.exception).lower())

        # Refusal on shape-aware MV-33 doc overlap via freeze.json sections[i]['key'][0]
        with tempfile.TemporaryDirectory() as td:
            fx_ov33 = _make_synthetic_3x_fixture(Path(td), inject_mv33_overlap_doc=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p3.verify_inputs(
                    mv64_dir=fx_ov33['mv64_dir'],
                    mv67_dir=fx_ov33['mv67_dir'],
                    mv73_dir=fx_ov33['mv73_dir'],
                    model_dir=fx_ov33['model_dir'],
                    mv33_dir=fx_ov33['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx_ov33['mv64_hashes'],
                    expected_mv67_sha256=fx_ov33['mv67_hashes'],
                    expected_mv73_sha256=fx_ov33['mv73_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx_ov33['model_hashes'],
                )
            self.assertIn('mv-33', str(ctx.exception).lower())

        # Refusal on all 3 pairwise sentence-key overlaps (64∩67, 64∩73, 67∩73)
        for flag in ('inject_sent_overlap_64_67', 'inject_sent_overlap_64_73', 'inject_sent_overlap_67_73'):
            with tempfile.TemporaryDirectory() as td:
                fx_ov = _make_synthetic_3x_fixture(Path(td), **{flag: True})
                with self.assertRaises(SystemExit) as ctx:
                    d112p3.verify_inputs(
                        mv64_dir=fx_ov['mv64_dir'],
                        mv67_dir=fx_ov['mv67_dir'],
                        mv73_dir=fx_ov['mv73_dir'],
                        model_dir=fx_ov['model_dir'],
                        mv33_dir=fx_ov['mv33_dir'],
                        mv74_table_compat_path=None,
                        expected_mv64_sha256=fx_ov['mv64_hashes'],
                        expected_mv67_sha256=fx_ov['mv67_hashes'],
                        expected_mv73_sha256=fx_ov['mv73_hashes'],
                        expected_mv74_table_compat_sha256=None,
                        expected_model_sha256=fx_ov['model_hashes'],
                    )
                self.assertIn('overlap', str(ctx.exception).lower(), f'failed to refuse {flag}')

        # Refusal on None role in MV-73 rolled-up table
        with tempfile.TemporaryDirectory() as td:
            fx_none = _make_synthetic_3x_fixture(Path(td), inject_mv73_none_role=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p3.verify_inputs(
                    mv64_dir=fx_none['mv64_dir'],
                    mv67_dir=fx_none['mv67_dir'],
                    mv73_dir=fx_none['mv73_dir'],
                    model_dir=fx_none['model_dir'],
                    mv33_dir=fx_none['mv33_dir'],
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx_none['mv64_hashes'],
                    expected_mv67_sha256=fx_none['mv67_hashes'],
                    expected_mv73_sha256=fx_none['mv73_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx_none['model_hashes'],
                )
            self.assertIn('none', str(ctx.exception).lower())

    def test_build_pooled_3x_compat_refuses_shared_section_mismatch(self):
        for flag in ('inject_shared_para_mismatch_73', 'inject_shared_heading_mismatch_64'):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                fx = _make_synthetic_3x_fixture(root, **{flag: True})
                with self.assertRaises(SystemExit) as ctx:
                    d112p3.build_pooled_3x_compat(
                        mv67_sections_path=fx['mv67_dir'] / 'sections.jsonl',
                        mv64_sections_path=fx['mv64_dir'] / 'sections.jsonl',
                        mv73_sections_path=fx['mv73_dir'] / 'sections.jsonl',
                        mv67_table_path=fx['mv67_dir'] / 'run' / 'table.jsonl',
                        mv64_table_path=fx['mv64_dir'] / 'run' / 'table.jsonl',
                        mv73_table_path=fx['mv73_dir'] / 'run' / 'table_rolled_up.jsonl',
                        out_dir=root / 'out',
                        mv67_folds_number=5,
                        mv67_folds_seed=67004,
                    )
                self.assertIn('mismatch', str(ctx.exception).lower(), f'failed to refuse {flag}')

    def test_build_pooled_3x_compat_masks_refute_and_preserves_mv74_and_mv67_folds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            # Build MV-69 and MV-74 reference table_compat files to verify verbatim fold parity
            mv69_tbl = root / 'mv69_table_compat.jsonl'
            mv69_info = d112m.build_table_compat(
                fx['mv67_dir'] / 'run' / 'table.jsonl',
                mv69_tbl,
                folds_number=5,
                folds_seed=67004,
            )
            mv74_out = root / 'mv74_ref'
            mv74_info = d112p.build_pooled_compat(
                mv67_sections_path=fx['mv67_dir'] / 'sections.jsonl',
                mv64_sections_path=fx['mv64_dir'] / 'sections.jsonl',
                mv67_table_path=fx['mv67_dir'] / 'run' / 'table.jsonl',
                mv64_table_path=fx['mv64_dir'] / 'run' / 'table.jsonl',
                out_dir=mv74_out,
                mv67_folds_number=5,
                mv67_folds_seed=67004,
                mv69_table_compat_path=mv69_tbl,
            )

            info = d112p3.build_pooled_3x_compat(
                mv67_sections_path=fx['mv67_dir'] / 'sections.jsonl',
                mv64_sections_path=fx['mv64_dir'] / 'sections.jsonl',
                mv73_sections_path=fx['mv73_dir'] / 'sections.jsonl',
                mv67_table_path=fx['mv67_dir'] / 'run' / 'table.jsonl',
                mv64_table_path=fx['mv64_dir'] / 'run' / 'table.jsonl',
                mv73_table_path=fx['mv73_dir'] / 'run' / 'table_rolled_up.jsonl',
                out_dir=root / 'out',
                mv67_folds_number=5,
                mv67_folds_seed=67004,
                mv69_table_compat_path=mv69_tbl,
                mv74_table_compat_path=mv74_info['table_compat_path'],
            )

            self.assertEqual(info['masked_refute_or_reject_rows'], fx['refute_count'])
            self.assertEqual(info['shared_sections_64_67'], 2)
            self.assertEqual(info['shared_sections_64_73'], 2)
            self.assertEqual(info['shared_sections_67_73'], 2)
            self.assertEqual(info['mv74_docs_folds_preserved'], 10)
            self.assertEqual(info['mv67_docs_folds_preserved'], 5)
            self.assertEqual(info['mv73_docs_folds_preserved'], 4)
            self.assertEqual(info['fold_of_doc'], mv74_info['fold_of_doc'])
            for doc, f69 in mv69_info['fold_of_doc'].items():
                self.assertEqual(info['fold_of_doc'][doc], f69)

            # Check table_compat.jsonl has masked refute_or_reject roles with all 9 marks intact
            rows = [
                json.loads(line)
                for line in (root / 'out' / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rows), info['mv67_rows'] + info['mv64_rows'] + info['mv73_rows'])
            masked_rows = [r for r in rows if r['role'] == {'A': None, 'B': None, 'soft': None}]
            self.assertEqual(len(masked_rows), fx['refute_count'])
            for r in masked_rows:
                self.assertEqual(set(r['marks'].keys()), set(fx['mark_names']))
                for m in fx['mark_names']:
                    self.assertIn(r['marks'][m]['A'], ('yes', 'no'))
                    self.assertIsNotNone(r['marks'][m]['soft'])
            for r in rows:
                self.assertNotEqual(r['role']['A'], 'refute_or_reject')
                self.assertNotEqual(r['role']['B'], 'refute_or_reject')

            # slice_map records all three slices
            smap = json.loads((root / 'out' / 'slice_map.json').read_text(encoding='utf-8'))
            self.assertEqual(smap['counts']['mv67'], info['mv67_rows'])
            self.assertEqual(smap['counts']['mv64'], info['mv64_rows'])
            self.assertEqual(smap['counts']['mv73'], info['mv73_rows'])
            self.assertEqual(smap['counts']['total'], len(rows))

    def test_build_config_balanced_loss_and_fresh_mv75_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_3x_fixture(Path(td))
            cfg_mv75 = d112p3.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            cfg_mv74 = d112p.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg_mv75, fx['mark_names'])

            self.assertEqual(d112p3.ROW, 'MV-75')
            self.assertEqual(d112p3.GATE, 'd112_pooled_3x_rehearsal')
            self.assertEqual(d112p3.OUT, Path('/work/embed-write/output/moves/mv75-r313'))

            lw = validated['heads']['loss_weights']
            self.assertEqual(lw['role'], 1.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 9.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 2.0, places=12)

            self.assertEqual(validated['training']['seeds'], [75001, 75002, 75003])
            self.assertEqual(validated['training']['replacement_seeds'], [75004, 75005])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 75100)
            self.assertEqual(
                d112p3.SUBSET_BOOTSTRAP_SEEDS,
                {'mv67_subset': 75100, 'mv64_subset': 75200, 'mv73_subset': 75300},
            )

            prior_seeds = (
                set(d112m.BASE_SEEDS) | set(d112m.REPLACEMENT_SEEDS) | {d112m.BOOTSTRAP_SEED}
                | set(d112b.BASE_SEEDS) | set(d112b.REPLACEMENT_SEEDS) | {d112b.BOOTSTRAP_SEED}
                | set(d112v3.BASE_SEEDS) | set(d112v3.REPLACEMENT_SEEDS) | {d112v3.BOOTSTRAP_SEED}
                | set(d112w3.BASE_SEEDS) | set(d112w3.REPLACEMENT_SEEDS) | {d112w3.BOOTSTRAP_SEED}
                | set(d112p.BASE_SEEDS) | set(d112p.REPLACEMENT_SEEDS) | {d112p.BOOTSTRAP_SEED}
            )
            mv75_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | set(d112p3.SUBSET_BOOTSTRAP_SEEDS.values())
            )
            self.assertTrue(prior_seeds.isdisjoint(mv75_seeds))

            # Recipe parity with MV-74 / MV-69
            normalized = json.loads(json.dumps(cfg_mv75))
            normalized['training']['seeds'] = list(cfg_mv74['training']['seeds'])
            normalized['training']['replacement_seeds'] = list(cfg_mv74['training']['replacement_seeds'])
            normalized['evaluation']['bootstrap_seed'] = cfg_mv74['evaluation']['bootstrap_seed']
            self.assertEqual(normalized, cfg_mv74)

    def test_freeze_end_to_end_deterministic_zero_fits_explicit_seeds_and_privacy_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_a = root / 'out_a'
            out_b = root / 'out_b'
            rec_a = root / 'prereg_a.json'
            rec_b = root / 'prereg_b.json'

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res_a = d112p3.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    mv73_dir=fx['mv73_dir'],
                    out=out_a,
                    record_path=rec_a,
                    model_dir=fx['model_dir'],
                    mv33_dir=fx['mv33_dir'],
                    mv69_table_compat_path=None,
                    mv74_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_mv73_sha256=fx['mv73_hashes'],
                    expected_mv74_table_compat_sha256=None,
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            res_b = d112p3.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                out=out_b,
                record_path=rec_b,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            expected_files = (
                'sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl',
                'slice_map.json', 'config.json', 'plan.json', 'freeze.json',
            )
            for name in expected_files:
                self.assertTrue((out_a / name).is_file(), f'missing {name}')
                self.assertTrue((out_b / name).is_file(), f'missing {name}')
            self.assertTrue(rec_a.is_file())

            # Byte-identical deterministic outputs
            for name in ('sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl', 'slice_map.json', 'config.json'):
                self.assertEqual((out_a / name).read_bytes(), (out_b / name).read_bytes(), f'{name} not deterministic')
            self.assertEqual(res_a['plan_token_ids_sha256'], res_b['plan_token_ids_sha256'])
            self.assertEqual(res_a['plan_targets_sha256'], res_b['plan_targets_sha256'])

            # Zero fits, zero requests, $0.00 USD
            self.assertEqual(res_a['row'], 'MV-75')
            self.assertEqual(res_a['fits_run'], 0)
            self.assertEqual(res_a['requests_sent'], 0)
            self.assertEqual(res_a['cloud_spend_usd'], 0.0)
            self.assertTrue(res_a['provisional_rehearsal'])
            self.assertTrue(res_a['not_mv46_final_scheme'])

            prereg_text = rec_a.read_text(encoding='utf-8')
            freeze_text = (out_a / 'freeze.json').read_text(encoding='utf-8')
            prereg_obj = json.loads(prereg_text)
            self.assertEqual(prereg_obj['pooling']['mv33_docs_checked'], 2)
            self.assertEqual(prereg_obj['pooling']['mv33_docs_overlap'], 0)
            self.assertEqual(prereg_obj['pooling']['sentence_key_overlap'], 0)

            # Nit #3 closed: explicit 75100/75200/75300 subset bootstrap seeds in preregistration JSON
            rules = prereg_obj['step2_comparison_rules']
            self.assertEqual(
                rules['subset_bootstrap_seeds'],
                {'mv67_subset': 75100, 'mv64_subset': 75200, 'mv73_subset': 75300},
            )
            by_name = {c['name']: c for c in rules['comparisons']}
            self.assertEqual(by_name['mv67_subset_vs_mv69']['bootstrap_seed'], 75100)
            self.assertEqual(by_name['mv64_subset_vs_mv68']['bootstrap_seed'], 75200)
            self.assertEqual(by_name['mv73_subset']['bootstrap_seed'], 75300)
            self.assertEqual(by_name['mv67_subset_vs_mv74']['bootstrap_seed'], 75100)
            self.assertEqual(by_name['mv64_subset_vs_mv74']['bootstrap_seed'], 75200)

            # Privacy guard
            combined = '\n'.join([freeze_text, prereg_text, json.dumps(res_a, ensure_ascii=False), buf.getvalue()])
            for forbidden in [
                *fx['doc_ids'], *fx['doc_slugs'], *fx['section_ids'],
                fx['secret_corpus_token'],
                'Private Shared Heading Sentinel 75',
                'Private Extra Heading Sentinel 75',
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

    def test_compare_subsets_predictions_json_crosscheck_mv73_standalone_and_optional_mv74(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_3x_fixture(root)
            out_mv75 = root / 'mv75'
            out_mv74 = root / 'mv74'
            out_mv69 = root / 'mv69'
            out_mv68 = root / 'mv68'

            d112p3.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                mv73_dir=fx['mv73_dir'],
                out=out_mv75,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=fx['mv33_dir'],
                mv69_table_compat_path=None,
                mv74_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_mv73_sha256=fx['mv73_hashes'],
                expected_mv74_table_compat_sha256=None,
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112p.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                out=out_mv74,
                record_path=None,
                model_dir=fx['model_dir'],
                mv33_dir=None,
                mv69_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112v3.freeze(
                mv67_dir=fx['mv67_dir'],
                out=out_mv69,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            d112b.freeze(
                mv64_dir=fx['mv64_dir'],
                out=out_mv68,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            plan75, sha75 = mtm._planned(out_mv75)
            plan74, sha74 = mtm._planned(out_mv74)
            plan69, sha69 = mtm._planned(out_mv69)
            plan68, sha68 = mtm._planned(out_mv68)

            _write_predictions_pair(out_mv75, plan75, sha75, accuracy=0.92, seed=11)
            _write_predictions_pair(out_mv74, plan74, sha74, accuracy=0.70, seed=12)
            _write_predictions_pair(out_mv69, plan69, sha69, accuracy=0.40, seed=13)
            _write_predictions_pair(out_mv68, plan68, sha68, accuracy=1.00, seed=14)

            cmp_out = root / 'subset_compare.json'
            res = d112p3.compare_subsets(
                pooled_dir=out_mv75,
                mv69_dir=out_mv69,
                mv68_dir=out_mv68,
                mv74_dir=out_mv74,
                bootstrap_draws=200,
                out_path=cmp_out,
            )

            serialized = json.dumps(res, allow_nan=False)
            for forbidden in [*fx['doc_ids'], *fx['doc_slugs'], *fx['section_ids'], fx['secret_corpus_token']]:
                self.assertNotIn(forbidden, serialized)
            self.assertTrue(cmp_out.is_file())

            # MV-67 vs MV-69 (seed 75100, positive delta)
            s67 = res['comparisons']['mv67_subset_vs_mv69']
            self.assertTrue(s67['folds_identical'])
            self.assertEqual(s67['bootstrap_seed'], 75100)
            self.assertGreater(s67['metrics']['shared__role']['delta']['figure'], 0.0)

            # MV-64 vs MV-68 (seed 75200, negative delta)
            s64 = res['comparisons']['mv64_subset_vs_mv68']
            self.assertEqual(s64['bootstrap_seed'], 75200)
            self.assertLess(s64['metrics']['shared__role']['delta']['figure'], 0.0)

            # MV-73 standalone held-out (seed 75300, finite positive kappa)
            s73 = res['comparisons']['mv73_subset']
            self.assertEqual(s73['bootstrap_seed'], 75300)
            self.assertEqual(s73['documents'], 4)
            self.assertGreater(s73['metrics']['shared__role']['figure'], 0.5)
            for m in fx['mark_names']:
                self.assertTrue(math.isfinite(s73['metrics'][f'shared__{m}']['figure']))

            # Optional MV-74 comparisons (2x -> 3x, identical folds, positive delta)
            s67_74 = res['comparisons']['mv67_subset_vs_mv74']
            s64_74 = res['comparisons']['mv64_subset_vs_mv74']
            self.assertTrue(s67_74['folds_identical'])
            self.assertTrue(s64_74['folds_identical'])
            self.assertEqual(s67_74['bootstrap_seed'], 75100)
            self.assertEqual(s64_74['bootstrap_seed'], 75200)
            self.assertGreater(s67_74['metrics']['shared__role']['delta']['figure'], 0.0)
            self.assertGreater(s64_74['metrics']['shared__role']['delta']['figure'], 0.0)

            # Nit #2 closed: predictions.json cross-check refuses missing or tampered metadata
            bad_meta_path = out_mv75 / 'predictions.json'
            orig_meta = bad_meta_path.read_text(encoding='utf-8')
            tampered = json.loads(orig_meta)
            tampered['predictions_sha256'] = 'f' * 64
            bad_meta_path.write_text(json.dumps(tampered), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                d112p3.compare_subsets(
                    pooled_dir=out_mv75,
                    mv69_dir=out_mv69,
                    mv68_dir=out_mv68,
                    mv74_dir=None,
                    bootstrap_draws=50,
                )
            self.assertIn('predictions.json', str(ctx.exception).lower())

            # Also refuses incomplete predictions.json
            tampered2 = json.loads(orig_meta)
            tampered2['complete'] = False
            bad_meta_path.write_text(json.dumps(tampered2), encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                d112p3.compare_subsets(
                    pooled_dir=out_mv75,
                    mv69_dir=out_mv69,
                    mv68_dir=out_mv68,
                    mv74_dir=None,
                    bootstrap_draws=50,
                )
            self.assertIn('complete', str(ctx.exception).lower())

    def test_cli_freeze_and_compare_forward_arguments(self):
        fake_freeze = {'row': 'MV-75', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112p3, 'freeze', return_value=fake_freeze) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112p3.main(['freeze', '--out', '/tmp/mv75-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv64_dir=d112p3.MV64_DIR,
            mv67_dir=d112p3.MV67_DIR,
            mv73_dir=d112p3.MV73_DIR,
            out=Path('/tmp/mv75-cli-smoke'),
            record_path=d112p3.RECORD,
            model_dir=d112p3.MODERNBERT_DIR,
            mv33_dir=d112p3.MV33_DIR,
            mv69_table_compat_path=d112p3.MV69_DIR / 'table_compat.jsonl',
            mv74_table_compat_path=d112p3.MV74_DIR / 'table_compat.jsonl',
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_freeze)

        fake_cmp = {'row': 'MV-75', 'comparisons': {}}
        buf2 = io.StringIO()
        with mock.patch.object(d112p3, 'compare_subsets', return_value=fake_cmp) as m_cmp:
            with contextlib.redirect_stdout(buf2):
                rc2 = d112p3.main([
                    'compare',
                    '--out', '/tmp/mv75-cli-smoke',
                    '--mv74-dir', '/tmp/mv74-cli-smoke',
                    '--write', '/tmp/mv75-cmp.json',
                ])
        self.assertEqual(rc2, 0)
        m_cmp.assert_called_once_with(
            pooled_dir=Path('/tmp/mv75-cli-smoke'),
            mv69_dir=d112p3.MV69_DIR,
            mv68_dir=d112p3.MV68_DIR,
            mv74_dir=Path('/tmp/mv74-cli-smoke'),
            bootstrap_draws=2000,
            out_path=Path('/tmp/mv75-cmp.json'),
        )
        self.assertEqual(json.loads(buf2.getvalue()), fake_cmp)


if __name__ == '__main__':
    unittest.main()
