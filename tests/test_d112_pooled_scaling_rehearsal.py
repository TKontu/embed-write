"""Tests-first unit suite for MV-74 Step 1 (experiments/d112_pooled_scaling_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-64 + MV-67 + ModernBERT fixtures carrying distinct private sentinel strings to verify:
- fail-closed SHA-256 verification on all 5 MV-64, 6 MV-67, and 5 ModernBERT files,
- zero MV-33 overlap refusal and zero sentence-key (doc, section, sentence) overlap refusal,
- shared-section paragraph/heading/area mismatch refusal on overlapping (doc, section) entries,
- deterministic masking of dropped v2 role ``refute_or_reject`` while preserving all 9 marks,
- verbatim MV-67 fold preservation + area-stratified MV-64-only fold assignment with zero document leakage,
- balanced 1/9 mark loss weights and fresh MV-74 seeds (74001..74005, bootstrap_seed = 74100),
- deterministic byte-identical ``freeze()`` producing all 7 private files + preregistration JSON with 0 fits,
- synthetic ``compare`` paired document-level bootstrap delta math (0 NaNs, exact sign/CI checks, fold alignment).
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

from experiments import d112_pooled_scaling_rehearsal as d112p
from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112w3
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_pooled_fixture(
    root: Path,
    *,
    inject_sent_overlap: bool = False,
    inject_shared_para_mismatch: bool = False,
    inject_shared_heading_mismatch: bool = False,
    inject_mv33_overlap_flag: bool = False,
) -> dict:
    """Create synthetic MV-64 (10 docs, 9 roles + other) & MV-67 (5 subset docs, 8 roles + other) fixtures."""
    mv64 = root / 'mv64'
    mv67 = root / 'mv67'
    (mv64 / 'run').mkdir(parents=True, exist_ok=True)
    (mv67 / 'run').mkdir(parents=True, exist_ok=True)

    v3_roles = list(d112v3.D112_V3_ROLES)
    v2_roles = [*v3_roles, 'refute_or_reject']
    mark_names = list(d112v3.D112_V3_MARKS)

    # 10 docs total: first 5 shared with MV-67, last 5 MV-64-only (spanning 5 areas, 2 docs/area)
    areas = ['biology', 'computing', 'engineering', 'physics', 'social-science']
    doc_specs = [
        (f'{areas[i % 5]}/privdoc-mv67-{i:02d}/paper.md', areas[i % 5], True)
        for i in range(5)
    ] + [
        (f'{areas[i % 5]}/privdoc-mv64only-{i:02d}/paper.md', areas[i % 5], False)
        for i in range(5)
    ]
    doc_ids = [d for d, _, _ in doc_specs]
    doc_slugs = [Path(d).parts[1] for d in doc_ids]
    secret_corpus_token = 'XYZZY_PRIVATE_CORPUS_SENTINEL_741'

    mv67_sections_lines = []
    mv64_sections_lines = []
    mv67_table_lines = []
    mv64_table_lines = []
    section_ids = []

    all_v3_roles = [*v3_roles, 'other']
    refute_count = 0

    for idx, (doc, area, in_mv67) in enumerate(doc_specs):
        # Shared section for first 2 MV-67 docs: same paragraphs, disjoint stretches (0..4 vs 5..9)
        if in_mv67 and idx < 2:
            sec_name = f'{doc}#sharedsec{idx:02d}'
            section_ids.append(sec_name)
            sents = [
                f'Shared {secret_corpus_token} sentence {i} in {doc}.'
                for i in range(10)
            ]
            para_obj = [{'text': ' '.join(sents), 'frame': sents}]
            heading = f'Private Shared Heading Sentinel 74-{idx}'
            mv67_sections_lines.append(json.dumps({
                'area': area,
                'doc': doc,
                'heading': heading,
                'paragraphs': para_obj,
                'section': sec_name,
                'stretch': [0, 5],
                'use': 'main',
            }))
            mv64_para = para_obj
            if inject_shared_para_mismatch and idx == 0:
                altered_sents = [f'Altered {s}' for s in sents]
                mv64_para = [{'text': ' '.join(altered_sents), 'frame': altered_sents}]
            mv64_heading = f'Mismatched Heading 74-{idx}' if (inject_shared_heading_mismatch and idx == 0) else heading
            mv64_sections_lines.append(json.dumps({
                'area': area,
                'doc': doc,
                'heading': mv64_heading,
                'paragraphs': mv64_para,
                'section': sec_name,
                'stretch': [5, 10],
                'use': 'main',
            }))
            # MV-67 labels sentences 0..4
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
            # MV-64 labels sentences 5..9 (or 4..9 if inject_sent_overlap)
            start_64 = 4 if (inject_sent_overlap and idx == 0) else 5
            for i in range(start_64, 10):
                if idx == 0 and i == 5:
                    # Both readers answer refute_or_reject
                    role_cell = {'A': 'refute_or_reject', 'B': 'refute_or_reject', 'soft': {'refute_or_reject': 1.0}}
                    refute_count += 1
                elif idx == 0 and i == 6:
                    # Only reader B answers refute_or_reject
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
                    'role': role_cell,
                    'marks': m_cells,
                }))
        elif in_mv67:
            # Separate MV-67 section and MV-64 section for remaining MV-67 docs
            sec67 = f'{doc}#sec67_{idx:02d}'
            sec64 = f'{doc}#sec64_{idx:02d}'
            section_ids.extend([sec67, sec64])
            for sec_name, target_sec, target_tbl, offset in (
                (sec67, mv67_sections_lines, mv67_table_lines, 0),
                (sec64, mv64_sections_lines, mv64_table_lines, 3),
            ):
                sents = [f'Doc {secret_corpus_token} sentence {i} in {sec_name}.' for i in range(6)]
                target_sec.append(json.dumps({
                    'area': area,
                    'doc': doc,
                    'heading': f'Private Heading Sentinel 74-{idx}-{offset}',
                    'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                    'section': sec_name,
                    'stretch': [0, len(sents)],
                    'use': 'main',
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
                'area': area,
                'doc': doc,
                'heading': f'Private Extra Heading Sentinel 74-{idx}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                'section': sec64,
                'stretch': [0, len(sents)],
                'use': 'main',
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
                    'role': role_cell,
                    'marks': m_cells,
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
        'row': 'MV-64-step2',
        'decision': 'D-112',
        'version': 'v2',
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
        'row': 'MV-64-step1',
        'decision': 'D-112',
        'version': 'v2',
        'sha256': {
            'scheme.json': _sha256_file(mv64 / 'scheme.json'),
            'sections.jsonl': _sha256_file(mv64 / 'sections.jsonl'),
        },
        'population': {'main': {'sections': len(mv64_sections_lines), 'sentences': len(mv64_table_lines), 'documents': 10, 'areas': 5}},
        'gates': {'folds': {'number': 5, 'seed': 64004}},
        'slice': {'exclusions': {'mv33_docs_overlap': 1 if inject_mv33_overlap_flag else 0, 'test_half_docs_overlap': 0}},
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
        'row': 'MV-67-step2',
        'decision': 'D-112',
        'version': 'v3',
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
        'row': 'MV-67-step1',
        'decision': 'D-112',
        'version': 'v3',
        'sha256': {
            'scheme.json': _sha256_file(mv67 / 'scheme.json'),
            'config.json': _sha256_file(mv67 / 'config.json'),
            'sections.jsonl': _sha256_file(mv67 / 'sections.jsonl'),
        },
        'population': {'main': {'sections': len(mv67_sections_lines), 'sentences': len(mv67_table_lines), 'documents': 5, 'areas': 5}},
        'gates': {'folds': {'number': 5, 'seed': 67004}},
        'slice': {'exclusions': {'mv33_docs_overlap': 0, 'test_half_docs_overlap': 0}},
    }, indent=2) + '\n', encoding='utf-8')

    # Synthetic model dir
    model_dir = root / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_hashes = {}
    for fname in (
        'config.json',
        'model.safetensors',
        'special_tokens_map.json',
        'tokenizer.json',
        'tokenizer_config.json',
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
    tiny_encoder = {
        'kind': 'tiny',
        'vocab_size': 64,
        'hidden_size': 16,
        'num_layers': 1,
        'num_heads': 2,
        'precision': 'fp32',
    }
    return {
        'mv64_dir': mv64,
        'mv67_dir': mv67,
        'model_dir': model_dir,
        'mv64_hashes': mv64_hashes,
        'mv67_hashes': mv67_hashes,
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


class D112PooledScalingRehearsalTests(unittest.TestCase):
    def test_verify_inputs_pins_all_files_and_refuses_mismatch_or_overlap(self):
        self.assertEqual(len(d112p.MV64_SHA256), 5)
        self.assertEqual(len(d112p.MV67_SHA256), 6)
        self.assertEqual(len(d112p.MODERNBERT_SHA256), 5)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pooled_fixture(root)
            verified = d112p.verify_inputs(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                model_dir=fx['model_dir'],
                mv33_dir=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
            )
            self.assertEqual(verified['roles'], [*fx['v3_roles'], 'other'])
            self.assertEqual(verified['marks'], fx['mark_names'])
            self.assertEqual(verified['sentence_key_overlap'], 0)
            self.assertEqual(verified['mv33_docs_overlap'], 0)

            # Refusal on MV-64 sha256 mismatch
            bad64 = dict(fx['mv64_hashes'])
            bad64['run/table.jsonl'] = '0' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112p.verify_inputs(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    model_dir=fx['model_dir'],
                    mv33_dir=None,
                    expected_mv64_sha256=bad64,
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256 mismatch', str(ctx.exception).lower())

            # Refusal on MV-67 sha256 mismatch
            bad67 = dict(fx['mv67_hashes'])
            bad67['sections.jsonl'] = '1' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112p.verify_inputs(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    model_dir=fx['model_dir'],
                    mv33_dir=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=bad67,
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256 mismatch', str(ctx.exception).lower())

            # Refusal on ModernBERT sha256 mismatch
            bad_model = dict(fx['model_hashes'])
            bad_model['model.safetensors'] = '2' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112p.verify_inputs(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    model_dir=fx['model_dir'],
                    mv33_dir=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=bad_model,
                )
            self.assertIn('model sha256 mismatch', str(ctx.exception).lower())

        # Refusal on sentence-key overlap between MV-64 and MV-67
        with tempfile.TemporaryDirectory() as td:
            fx_ov = _make_synthetic_pooled_fixture(Path(td), inject_sent_overlap=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p.verify_inputs(
                    mv64_dir=fx_ov['mv64_dir'],
                    mv67_dir=fx_ov['mv67_dir'],
                    model_dir=fx_ov['model_dir'],
                    mv33_dir=None,
                    expected_mv64_sha256=fx_ov['mv64_hashes'],
                    expected_mv67_sha256=fx_ov['mv67_hashes'],
                    expected_model_sha256=fx_ov['model_hashes'],
                )
            self.assertIn('overlap', str(ctx.exception).lower())

        # Refusal on MV-33 overlap flag in provenance
        with tempfile.TemporaryDirectory() as td:
            fx_mv33 = _make_synthetic_pooled_fixture(Path(td), inject_mv33_overlap_flag=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p.verify_inputs(
                    mv64_dir=fx_mv33['mv64_dir'],
                    mv67_dir=fx_mv33['mv67_dir'],
                    model_dir=fx_mv33['model_dir'],
                    mv33_dir=None,
                    expected_mv64_sha256=fx_mv33['mv64_hashes'],
                    expected_mv67_sha256=fx_mv33['mv67_hashes'],
                    expected_model_sha256=fx_mv33['model_hashes'],
                )
            self.assertIn('mv-33', str(ctx.exception).lower())

    def test_build_pooled_compat_refuses_shared_section_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pooled_fixture(root, inject_shared_para_mismatch=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p.build_pooled_compat(
                    mv67_sections_path=fx['mv67_dir'] / 'sections.jsonl',
                    mv64_sections_path=fx['mv64_dir'] / 'sections.jsonl',
                    mv67_table_path=fx['mv67_dir'] / 'run' / 'table.jsonl',
                    mv64_table_path=fx['mv64_dir'] / 'run' / 'table.jsonl',
                    out_dir=root / 'out',
                    mv67_folds_number=5,
                    mv67_folds_seed=67004,
                )
            self.assertIn('mismatch', str(ctx.exception).lower())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pooled_fixture(root, inject_shared_heading_mismatch=True)
            with self.assertRaises(SystemExit) as ctx:
                d112p.build_pooled_compat(
                    mv67_sections_path=fx['mv67_dir'] / 'sections.jsonl',
                    mv64_sections_path=fx['mv64_dir'] / 'sections.jsonl',
                    mv67_table_path=fx['mv67_dir'] / 'run' / 'table.jsonl',
                    mv64_table_path=fx['mv64_dir'] / 'run' / 'table.jsonl',
                    out_dir=root / 'out',
                    mv67_folds_number=5,
                    mv67_folds_seed=67004,
                )
            self.assertIn('mismatch', str(ctx.exception).lower())

    def test_build_pooled_compat_masks_refute_preserves_marks_and_mv67_folds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pooled_fixture(root)
            # Build MV-69 reference table_compat to verify verbatim fold preservation
            mv69_tbl = root / 'mv69_table_compat.jsonl'
            mv69_info = d112m.build_table_compat(
                fx['mv67_dir'] / 'run' / 'table.jsonl',
                mv69_tbl,
                folds_number=5,
                folds_seed=67004,
            )

            info = d112p.build_pooled_compat(
                mv67_sections_path=fx['mv67_dir'] / 'sections.jsonl',
                mv64_sections_path=fx['mv64_dir'] / 'sections.jsonl',
                mv67_table_path=fx['mv67_dir'] / 'run' / 'table.jsonl',
                mv64_table_path=fx['mv64_dir'] / 'run' / 'table.jsonl',
                out_dir=root / 'out',
                mv67_folds_number=5,
                mv67_folds_seed=67004,
                mv69_table_compat_path=mv69_tbl,
            )

            self.assertEqual(info['masked_refute_or_reject_rows'], fx['refute_count'])
            self.assertEqual(info['shared_sections'], 2)
            self.assertEqual(info['shared_sections_exact_match'], 2)
            self.assertEqual(info['mv67_docs_folds_preserved'], 5)

            # Check MV-67 fold preservation and zero document leakage
            fold_of_doc = info['fold_of_doc']
            self.assertEqual(len(fold_of_doc), 10)
            for doc, mv69_fold in mv69_info['fold_of_doc'].items():
                self.assertEqual(fold_of_doc[doc], mv69_fold)

            # Every fold 0..4 holds docs from both MV-67 and MV-64-only
            mv67_docs = set(mv69_info['fold_of_doc'])
            mv64_only_docs = set(fold_of_doc) - mv67_docs
            for f in range(5):
                docs_in_f = {d for d, ff in fold_of_doc.items() if ff == f}
                self.assertTrue(docs_in_f & mv67_docs, f'fold {f} missing MV-67 doc')
                self.assertTrue(docs_in_f & mv64_only_docs, f'fold {f} missing MV-64-only doc')

            # Check masked rows in table_compat.jsonl have role={A:None,B:None,soft:None} and all 9 marks intact
            rows = [
                json.loads(line)
                for line in (root / 'out' / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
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
                if r['role']['soft'] is not None:
                    self.assertNotIn('refute_or_reject', r['role']['soft'])

    def test_build_config_balanced_loss_and_fresh_seeds_matching_mv69_recipe(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_pooled_fixture(Path(td))
            cfg_mv74 = d112p.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            cfg_mv69 = d112v3.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg_mv74, fx['mark_names'])

            self.assertEqual(d112p.ROW, 'MV-74')
            self.assertEqual(d112p.GATE, 'd112_pooled_scaling_rehearsal')
            self.assertEqual(d112p.OUT, Path('/work/embed-write/output/moves/mv74-r313'))

            lw = validated['heads']['loss_weights']
            self.assertEqual(lw, d112p.BALANCED_LOSS_WEIGHTS)
            self.assertEqual(lw['role'], 1.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 9.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 2.0, places=12)

            self.assertEqual(validated['training']['seeds'], [74001, 74002, 74003])
            self.assertEqual(validated['training']['replacement_seeds'], [74004, 74005])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 74100)

            prior_seeds = (
                set(d112m.BASE_SEEDS) | set(d112m.REPLACEMENT_SEEDS) | {d112m.BOOTSTRAP_SEED}
                | set(d112b.BASE_SEEDS) | set(d112b.REPLACEMENT_SEEDS) | {d112b.BOOTSTRAP_SEED}
                | set(d112v3.BASE_SEEDS) | set(d112v3.REPLACEMENT_SEEDS) | {d112v3.BOOTSTRAP_SEED}
                | set(d112w3.BASE_SEEDS) | set(d112w3.REPLACEMENT_SEEDS) | {d112w3.BOOTSTRAP_SEED}
            )
            mv74_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | {validated['evaluation']['bootstrap_seed']}
            )
            self.assertTrue(prior_seeds.isdisjoint(mv74_seeds))

            # Programmatic recipe parity with MV-69: neutralizing only seeds makes config identical
            normalized = json.loads(json.dumps(cfg_mv74))
            normalized['training']['seeds'] = list(cfg_mv69['training']['seeds'])
            normalized['training']['replacement_seeds'] = list(cfg_mv69['training']['replacement_seeds'])
            normalized['evaluation']['bootstrap_seed'] = cfg_mv69['evaluation']['bootstrap_seed']
            self.assertEqual(normalized, cfg_mv69)

    def test_freeze_end_to_end_deterministic_zero_fits_and_privacy_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pooled_fixture(root)
            out_a = root / 'out_a'
            out_b = root / 'out_b'
            rec_a = root / 'prereg_a.json'
            rec_b = root / 'prereg_b.json'

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res_a = d112p.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    out=out_a,
                    record_path=rec_a,
                    model_dir=fx['model_dir'],
                    mv33_dir=None,
                    mv69_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            res_b = d112p.freeze(
                mv64_dir=fx['mv64_dir'],
                mv67_dir=fx['mv67_dir'],
                out=out_b,
                record_path=rec_b,
                model_dir=fx['model_dir'],
                mv33_dir=None,
                mv69_table_compat_path=None,
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )

            expected_files = (
                'sections_compat.jsonl',
                'report_compat.json',
                'table_compat.jsonl',
                'slice_map.json',
                'config.json',
                'plan.json',
                'freeze.json',
            )
            for name in expected_files:
                self.assertTrue((out_a / name).is_file(), f'missing {name}')
                self.assertTrue((out_b / name).is_file(), f'missing {name}')
            self.assertTrue(rec_a.is_file())

            # Byte-identical deterministic outputs across runs
            for name in ('sections_compat.jsonl', 'report_compat.json', 'table_compat.jsonl', 'slice_map.json', 'config.json'):
                self.assertEqual((out_a / name).read_bytes(), (out_b / name).read_bytes(), f'{name} not deterministic')
            self.assertEqual(res_a['plan_token_ids_sha256'], res_b['plan_token_ids_sha256'])
            self.assertEqual(res_a['plan_targets_sha256'], res_b['plan_targets_sha256'])

            # Zero fits, zero requests, $0.00 USD
            self.assertEqual(res_a['row'], 'MV-74')
            self.assertEqual(res_a['fits_run'], 0)
            self.assertEqual(res_a['requests_sent'], 0)
            self.assertEqual(res_a['cloud_spend_usd'], 0.0)
            self.assertTrue(res_a['provisional_rehearsal'])
            self.assertTrue(res_a['not_mv46_final_scheme'])

            freeze_text = (out_a / 'freeze.json').read_text(encoding='utf-8')
            prereg_text = rec_a.read_text(encoding='utf-8')
            freeze_obj = json.loads(freeze_text)
            prereg_obj = json.loads(prereg_text)
            self.assertEqual(freeze_obj['pooling']['masked_refute_or_reject_rows'], fx['refute_count'])
            self.assertEqual(prereg_obj['pooling']['masked_refute_or_reject_rows'], fx['refute_count'])
            self.assertEqual(freeze_obj['pooling']['sentence_key_overlap'], 0)
            self.assertEqual(freeze_obj['pooling']['shared_sections_exact_match'], 2)
            self.assertIn('per_head_source_comparison', freeze_obj)
            self.assertIn('per_head_source_comparison', prereg_obj)
            self.assertIn('step2_comparison_rules', prereg_obj)

            # Privacy guard: zero private tokens in freeze.json, preregistration JSON, or stdout summary
            combined = '\n'.join([freeze_text, prereg_text, json.dumps(res_a, ensure_ascii=False), buf.getvalue()])
            for forbidden in [
                *fx['doc_ids'],
                *fx['doc_slugs'],
                *fx['section_ids'],
                fx['secret_corpus_token'],
                'Private Shared Heading Sentinel 74',
                'Private Extra Heading Sentinel 74',
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

            # Second freeze to same directory refuses
            with self.assertRaises(SystemExit) as ctx:
                d112p.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    out=out_a,
                    record_path=rec_a,
                    model_dir=fx['model_dir'],
                    mv33_dir=None,
                    mv69_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('exists', str(ctx.exception).lower())

            # Tracked repo output path refuses
            bad_out = mtm.REPO / 'docs' / 'should_never_be_created_mv74'
            with self.assertRaises(SystemExit) as ctx:
                d112p.freeze(
                    mv64_dir=fx['mv64_dir'],
                    mv67_dir=fx['mv67_dir'],
                    out=bad_out,
                    record_path=root / 'prereg_bad.json',
                    model_dir=fx['model_dir'],
                    mv33_dir=None,
                    mv69_table_compat_path=None,
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('outside tracked', str(ctx.exception).lower())
            self.assertFalse(bad_out.exists())

    def test_compare_subsets_paired_bootstrap_delta_math_and_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pooled_fixture(root)
            out_mv74 = root / 'mv74'
            out_mv69 = root / 'mv69'
            out_mv68 = root / 'mv68'

            # Freeze MV-74, MV-69, MV-68 on synthetic tiny encoder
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

            plan74, _ = mtm._planned(out_mv74)
            plan69, _ = mtm._planned(out_mv69)
            plan68, _ = mtm._planned(out_mv68)

            # MV-74 accuracy 0.90 vs MV-69 accuracy 0.40 (expect positive delta on mv67)
            # MV-74 accuracy 0.90 vs MV-68 accuracy 1.00 (expect negative delta on mv64)
            np.savez(out_mv74 / 'predictions.npz', **_make_synthetic_probs(plan74, accuracy=0.90, seed=1))
            np.savez(out_mv69 / 'predictions.npz', **_make_synthetic_probs(plan69, accuracy=0.40, seed=2))
            np.savez(out_mv68 / 'predictions.npz', **_make_synthetic_probs(plan68, accuracy=1.00, seed=3))

            cmp_out = root / 'subset_compare.json'
            res = d112p.compare_subsets(
                pooled_dir=out_mv74,
                mv69_dir=out_mv69,
                mv68_dir=out_mv68,
                bootstrap_draws=200,
                bootstrap_seed=74100,
                out_path=cmp_out,
            )

            # Strict zero NaNs (allow_nan=False) and zero private token leakage
            serialized = json.dumps(res, allow_nan=False)
            for forbidden in [*fx['doc_ids'], *fx['doc_slugs'], *fx['section_ids'], fx['secret_corpus_token']]:
                self.assertNotIn(forbidden, serialized)
            self.assertTrue(cmp_out.is_file())

            # Check MV-67 subset (MV-74 minus MV-69)
            s67 = res['comparisons']['mv67_subset_vs_mv69']
            self.assertTrue(s67['folds_identical'])
            self.assertEqual(s67['documents'], 5)
            self.assertGreater(s67['metrics']['shared__role']['delta']['figure'], 0.0)
            self.assertGreater(s67['metrics']['only:role__role']['delta']['figure'], 0.0)
            for m in fx['mark_names']:
                key = f'shared__{m}'
                self.assertIn(key, s67['metrics'])
                entry = s67['metrics'][key]
                self.assertTrue(math.isfinite(entry['delta']['figure']))
                self.assertGreater(entry['delta']['figure'], 0.0)

            # Check MV-64 subset (MV-74 minus MV-68)
            s64 = res['comparisons']['mv64_subset_vs_mv68']
            self.assertEqual(s64['documents'], 10)
            self.assertLess(s64['metrics']['shared__role']['delta']['figure'], 0.0)
            self.assertLess(s64['metrics']['only:role__role']['delta']['figure'], 0.0)
            for m in fx['mark_names']:
                key = f'shared__{m}'
                self.assertIn(key, s64['metrics'])
                entry = s64['metrics'][key]
                self.assertTrue(math.isfinite(entry['delta']['figure']))
                self.assertLess(entry['delta']['figure'], 0.0)

            # Verify fail-closed refusal if MV-67 fold alignment is broken
            bad_slice = json.loads((out_mv74 / 'slice_map.json').read_text(encoding='utf-8'))
            # Corrupt one MV-69 table_compat fold and rebuild plan to trigger fold mismatch
            rows69 = [
                json.loads(line)
                for line in (out_mv69 / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            d0 = rows69[0]['doc']
            d1 = next(r['doc'] for r in rows69 if r['doc'] != d0)
            f0, f1 = plan69.fold_of_doc[d0], plan69.fold_of_doc[d1]
            for r in rows69:
                if r['doc'] == d0:
                    r['fold'] = f1
                elif r['doc'] == d1:
                    r['fold'] = f0
            (out_mv69 / 'table_compat.jsonl').write_text(
                '\n'.join(json.dumps(r) for r in rows69) + '\n', encoding='utf-8',
            )
            (out_mv69 / 'plan.json').unlink()
            mtm.plan(
                {
                    'table': out_mv69 / 'table_compat.jsonl',
                    'sections': fx['mv67_dir'] / 'sections.jsonl',
                    'report': out_mv69 / 'report_compat.json',
                    'config': out_mv69 / 'config.json',
                },
                out_mv69,
            )
            with self.assertRaises(SystemExit) as ctx:
                d112p.compare_subsets(
                    pooled_dir=out_mv74,
                    mv69_dir=out_mv69,
                    mv68_dir=out_mv68,
                    bootstrap_draws=50,
                    bootstrap_seed=74100,
                )
            self.assertIn('fold', str(ctx.exception).lower())
            self.assertIsNotNone(bad_slice)

    def test_cli_freeze_and_compare_forward_arguments(self):
        fake_freeze = {'row': 'MV-74', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112p, 'freeze', return_value=fake_freeze) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112p.main(['freeze', '--out', '/tmp/mv74-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv64_dir=d112p.MV64_DIR,
            mv67_dir=d112p.MV67_DIR,
            out=Path('/tmp/mv74-cli-smoke'),
            record_path=d112p.RECORD,
            model_dir=d112p.MODERNBERT_DIR,
            mv33_dir=d112p.MV33_DIR,
            mv69_table_compat_path=d112p.MV69_DIR / 'table_compat.jsonl',
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_freeze)

        fake_cmp = {'row': 'MV-74', 'comparisons': {}}
        buf2 = io.StringIO()
        with mock.patch.object(d112p, 'compare_subsets', return_value=fake_cmp) as m_cmp:
            with contextlib.redirect_stdout(buf2):
                rc2 = d112p.main(['compare', '--out', '/tmp/mv74-cli-smoke', '--write', '/tmp/mv74-cmp.json'])
        self.assertEqual(rc2, 0)
        m_cmp.assert_called_once_with(
            pooled_dir=Path('/tmp/mv74-cli-smoke'),
            mv69_dir=d112p.MV69_DIR,
            mv68_dir=d112p.MV68_DIR,
            bootstrap_draws=2000,
            bootstrap_seed=d112p.BOOTSTRAP_SEED,
            out_path=Path('/tmp/mv74-cmp.json'),
        )
        self.assertEqual(json.loads(buf2.getvalue()), fake_cmp)


if __name__ == '__main__':
    unittest.main()
