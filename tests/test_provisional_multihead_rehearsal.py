"""Tests-first unit suite for MV-62 Step 1 (experiments/provisional_multihead_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic fixtures carrying distinct private sentinel strings to verify strict
opaque-slot-only output and privacy isolation.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from experiments import move_tagger_multi as mtm
from experiments import provisional_multihead_rehearsal as pmr


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_fixture(root: Path) -> dict:
    """Create a synthetic MV-61 directory + synthetic HF model dir with sentinel private strings."""
    mv61 = root / 'mv61'
    run_dir = mv61 / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)

    # Deliberately distinctive sentinel private strings that must NEVER leak into
    # freeze.json, preregistration JSON, or stdout.
    raw_roles = ['SECRET_ROLE_A', 'SECRET_ROLE_B', 'other']
    raw_marks = ['SECRET_MARK_X', 'SECRET_MARK_Y']
    role_slots = [3, 7]
    mark_slots = [1, 4]
    doc_ids = ['PRIVDOC_001', 'PRIVDOC_002', 'PRIVDOC_003', 'PRIVDOC_004']
    secret_corpus_token = 'XYZZY_PRIVATE_CORPUS_PHRASE_991'

    sections_lines = []
    table_lines = []
    for fold_idx, doc in enumerate(doc_ids):
        fold = fold_idx % 2  # 2 contiguous folds
        sec_name = f'Sec-{fold_idx}'
        sents = [
            f'Alpha {secret_corpus_token} sentence {i} in {doc}.'
            for i in range(4)
        ]
        sections_lines.append(json.dumps({
            'doc': doc,
            'section': sec_name,
            'area': f'area_{fold + 1}',
            'use': 'main',
            'heading': f'Heading {fold_idx}',
            'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            'stretch': [0, len(sents)],
        }))
        for i in range(len(sents)):
            r_choice = raw_roles[i % len(raw_roles)]
            r_soft = {r: (1.0 if r == r_choice else 0.0) for r in raw_roles}
            m_cells = {}
            for m_i, m in enumerate(raw_marks):
                ans = 'yes' if (i + m_i) % 2 == 0 else 'no'
                m_cells[m] = {'A': ans, 'B': ans, 'soft': 1.0 if ans == 'yes' else 0.0}
            table_lines.append(json.dumps({
                'doc': doc,
                'section': sec_name,
                'sentence': i,
                'area': f'area_{fold + 1}',
                'use': 'main',
                'counts': True,
                'top_up': [],
                'fold': fold,
                'role': {'A': r_choice, 'B': r_choice, 'soft': r_soft},
                'marks': m_cells,
            }))

    sections_path = mv61 / 'sections.jsonl'
    table_path = run_dir / 'table.jsonl'
    sections_path.write_text('\n'.join(sections_lines) + '\n', encoding='utf-8')
    table_path.write_text('\n'.join(table_lines) + '\n', encoding='utf-8')

    # report.json with Gate 3 holds=false and Gate 7 holds=false (matching MV-61 rehearsal)
    report = {
        'roles': raw_roles,
        'marks': raw_marks,
        'sentences': {'main': len(table_lines), 'top_up': 0},
        'gates': {
            '3 kappa': {
                'holds': False,
                'least': 0.60,
                'categories': [
                    {'kind': 'role', 'number': 1, 'name': raw_roles[0], 'kappa': 0.75, 'holds': True},
                    {'kind': 'role', 'number': 2, 'name': raw_roles[1], 'kappa': 0.54, 'holds': False},
                    {'kind': 'mark', 'number': 1, 'name': raw_marks[0], 'kappa': 0.72, 'holds': True},
                    {'kind': 'mark', 'number': 2, 'name': raw_marks[1], 'kappa': 0.57, 'holds': False},
                ],
            },
            '7 examples': {
                'holds': False,
                'least': 50,
                'categories': [
                    {'kind': 'role', 'number': 1, 'name': raw_roles[0], 'examples': 60, 'holds': True},
                    {'kind': 'role', 'number': 2, 'name': raw_roles[1], 'examples': 16, 'holds': False},
                    {'kind': 'mark', 'number': 1, 'name': raw_marks[0], 'examples': 80, 'holds': True},
                    {'kind': 'mark', 'number': 2, 'name': raw_marks[1], 'examples': 90, 'holds': True},
                ],
            },
            '8 folds': {'holds': True, 'number': 2, 'documents': [2, 2], 'main_sentences': [8, 8]},
        },
    }
    report_path = run_dir / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    mv61_freeze = {
        'row': 'MV-61',
        'scheme': {'role_slots': role_slots, 'mark_slots': mark_slots},
        'artifacts_sha256': {'sections.jsonl': _sha256_file(sections_path)},
    }
    mv61_freeze_path = mv61 / 'freeze.json'
    mv61_freeze_path.write_text(json.dumps(mv61_freeze, indent=2) + '\n', encoding='utf-8')

    model_dir = root / 'model'
    model_dir.mkdir(parents=True, exist_ok=True)
    model_hashes = {}
    for fname in ('config.json', 'model.safetensors', 'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json'):
        fpath = model_dir / fname
        fpath.write_text(f'dummy-{fname}', encoding='utf-8')
        model_hashes[fname] = _sha256_file(fpath)

    mv61_hashes = {
        'run/table.jsonl': _sha256_file(table_path),
        'run/report.json': _sha256_file(report_path),
        'sections.jsonl': _sha256_file(sections_path),
        'freeze.json': _sha256_file(mv61_freeze_path),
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
        'mv61_dir': mv61,
        'model_dir': model_dir,
        'mv61_hashes': mv61_hashes,
        'model_hashes': model_hashes,
        'raw_roles': raw_roles,
        'raw_marks': raw_marks,
        'doc_ids': doc_ids,
        'secret_corpus_token': secret_corpus_token,
        'tiny_encoder': tiny_encoder,
    }


class ProvisionalMultiheadRehearsalTests(unittest.TestCase):
    def test_verify_mv61_inputs_accepts_pinned_and_refuses_tampered_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_fixture(Path(td))
            verified = pmr.verify_mv61_inputs(
                fx['mv61_dir'],
                fx['model_dir'],
                expected_mv61_sha256=fx['mv61_hashes'],
                expected_model_sha256=fx['model_hashes'],
            )
            self.assertEqual(verified['mv61_sha256'], fx['mv61_hashes'])
            self.assertEqual(verified['model_sha256'], fx['model_hashes'])

            # Tamper with table.jsonl -> must fail closed
            table_path = fx['mv61_dir'] / 'run' / 'table.jsonl'
            table_path.write_text(table_path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                pmr.verify_mv61_inputs(
                    fx['mv61_dir'],
                    fx['model_dir'],
                    expected_mv61_sha256=fx['mv61_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256', str(ctx.exception).lower())

            # Restore table.jsonl and tamper with a model file -> must fail closed
            fx2 = _make_synthetic_fixture(Path(td) / 'sub2')
            (fx2['model_dir'] / 'model.safetensors').write_text('corrupted', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx2:
                pmr.verify_mv61_inputs(
                    fx2['mv61_dir'],
                    fx2['model_dir'],
                    expected_mv61_sha256=fx2['mv61_hashes'],
                    expected_model_sha256=fx2['model_hashes'],
                )
            self.assertIn('sha256', str(ctx2.exception).lower())

    def test_build_config_schema_and_zero_hidden_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_fixture(Path(td))
            cfg = pmr.build_config(
                fx['raw_marks'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            # Must pass move_tagger_multi's strict validator with zero hidden defaults
            validated = mtm.check_config(cfg, fx['raw_marks'])
            self.assertEqual(validated['encoder']['kind'], 'hf')
            self.assertEqual(validated['encoder']['attention'], 'sdpa')
            self.assertEqual(validated['encoder']['precision'], 'bf16')
            self.assertEqual(validated['arms'], ['shared', 'only:role'])
            self.assertEqual(validated['heads']['active'], ['role', *fx['raw_marks']])
            self.assertEqual(validated['heads']['skip_marks'], [])
            self.assertFalse(validated['top_up_in_train'])
            self.assertEqual(validated['training']['learning_rate'], 1e-4)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['seeds'], [62001, 62002, 62003])
            self.assertEqual(validated['training']['replacement_seeds'], [62004, 62005])
            for h in validated['heads']['active']:
                self.assertEqual(validated['stall'][h], {'epoch_share': 0.125, 'threshold': 0.95, 'max_replacements': 2})

    def test_freeze_end_to_end_opaque_slots_and_zero_privacy_leak(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_fixture(root)
            out_dir = root / 'out_mv62'
            rec_path = root / 'prereg.json'

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = pmr.freeze(
                    mv61_dir=fx['mv61_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    model_dir=fx['model_dir'],
                    expected_mv61_sha256=fx['mv61_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )

            self.assertTrue((out_dir / 'config.json').is_file())
            self.assertTrue((out_dir / 'plan.json').is_file())
            self.assertTrue((out_dir / 'freeze.json').is_file())
            self.assertTrue(rec_path.is_file())

            # Zero fits, zero requests, zero cloud spend
            self.assertEqual(res['fits_run'], 0)
            self.assertEqual(res['requests_sent'], 0)
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            self.assertTrue(res['provisional_rehearsal'])
            self.assertTrue(res['not_mv46_final_scheme'])

            freeze_text = (out_dir / 'freeze.json').read_text(encoding='utf-8')
            prereg_text = rec_path.read_text(encoding='utf-8')
            summary_text = json.dumps(res, ensure_ascii=False)
            combined = '\n'.join([freeze_text, prereg_text, summary_text, buf.getvalue()])

            # Strictly opaque slots present
            freeze_obj = json.loads(freeze_text)
            self.assertEqual(freeze_obj['opaque_roles'], ['role-3', 'role-7', 'other'])
            self.assertEqual(freeze_obj['opaque_marks'], ['mark-1', 'mark-4'])
            self.assertEqual(freeze_obj['active_heads_opaque'], ['role', 'mark-1', 'mark-4'])
            self.assertEqual(freeze_obj['planned_fits']['search'], 0)
            self.assertEqual(freeze_obj['planned_fits']['base_final'], 12)  # 2 arms * 2 folds * 3 seeds
            self.assertEqual(freeze_obj['planned_fits']['max_with_replacements'], 20)  # 2 * 2 * 5

            # Zero candidate names, zero private corpus text, zero doc IDs
            for forbidden in [
                *fx['raw_roles'][:-1],  # exclude 'other'
                *fx['raw_marks'],
                *fx['doc_ids'],
                fx['secret_corpus_token'],
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

            # Second freeze to same folder must refuse
            with self.assertRaises(SystemExit) as ctx:
                pmr.freeze(
                    mv61_dir=fx['mv61_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    model_dir=fx['model_dir'],
                    expected_mv61_sha256=fx['mv61_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('exists', str(ctx.exception).lower())

    def test_freeze_refuses_tracked_repo_output_path(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_fixture(Path(td))
            bad_out = mtm.REPO / 'docs' / 'should_never_be_created_mv62'
            with self.assertRaises(SystemExit) as ctx:
                pmr.freeze(
                    mv61_dir=fx['mv61_dir'],
                    out=bad_out,
                    record_path=Path(td) / 'prereg.json',
                    model_dir=fx['model_dir'],
                    expected_mv61_sha256=fx['mv61_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('outside tracked', str(ctx.exception).lower())
            self.assertFalse(bad_out.exists())


if __name__ == '__main__':
    unittest.main()
