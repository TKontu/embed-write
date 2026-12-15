"""Tests-first unit suite for MV-72 Step 1 (experiments/d112_v3_midweight_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic 8-role + 9-mark MV-67 fixtures carrying distinct private sentinel strings to verify:
- strict sha256 verification and refusal on all 6 MV-67 inputs and all 5 ModernBERT files,
- 8-role + other (9 role classes) & 9-mark report_compat.json and table_compat.jsonl adapters,
- geometric-midpoint intermediate loss_weights (role = 1.0, each of 9 active marks = 1/3,
  mark sum = 3.0, total = 4.0, role share = 0.25, marks total share = 0.75),
- fresh MV-72 seeds (72001..72005, bootstrap_seed = 72100) disjoint from MV-66, MV-68, MV-69,
  and MV-70, with exact controlled-delta parity against MV-69 (only loss_weights and seeds)
  and exact recipe parity against MV-70 (only seeds),
- unmodified experiments.move_tagger_multi.plan execution on synthetic data,
- zero-fit / zero-request freeze producing all 5 private files + preregistration JSON,
- strict privacy guard (zero corpus text, doc IDs, doc slugs, section IDs, or headings).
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

from experiments import d112_v2_balanced_loss_rehearsal as d112b
from experiments import d112_v2_midweight_rehearsal as d112w
from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import d112_v3_midweight_rehearsal as d112v3w
from experiments import d112_v3_multihead_rehearsal as d112v3
from experiments import move_tagger_multi as mtm


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_mv67_fixture(root: Path) -> dict:
    """Create a synthetic 8-role + 9-mark MV-67 directory + synthetic HF model dir with private sentinels."""
    mv67 = root / 'mv67'
    run_dir = mv67 / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)

    role_names = [
        'propose_or_recommend',
        'state_limitation_or_caveat',
        'compare_or_contrast',
        'define_or_classify',
        'describe_method_or_procedure',
        'report_finding_or_observation',
        'explain_mechanism_or_cause',
        'provide_background_or_context',
    ]
    mark_names = [
        'hedged',
        'boosted',
        'cites_source',
        'quantified',
        'evaluative',
        'comparative_or_contrastive',
        'scope_or_limitation',
        'causal_or_explanatory',
        'signposting_or_metadiscourse',
    ]
    doc_ids = [
        'biology/privdoc-alpha-072/paper.md',
        'computing/privdoc-beta-072/paper.md',
        'engineering/privdoc-gamma-072/paper.md',
        'physics/privdoc-delta-072/paper.md',
        'social-science/privdoc-epsilon-072/paper.md',
    ]
    doc_slugs = [
        'privdoc-alpha-072',
        'privdoc-beta-072',
        'privdoc-gamma-072',
        'privdoc-delta-072',
        'privdoc-epsilon-072',
    ]
    areas = ['biology', 'computing', 'engineering', 'physics', 'social-science']
    secret_corpus_token = 'XYZZY_PRIVATE_CORPUS_SENTINEL_721'

    sections_lines = []
    table_lines = []
    section_ids = []
    all_roles = [*role_names, 'other']

    for idx, (doc, area) in enumerate(zip(doc_ids, areas, strict=True)):
        sec_name = f'{doc}#sec{idx:04d}'
        section_ids.append(sec_name)
        sents = [
            f'Alpha {secret_corpus_token} sentence {i} in {doc}.'
            for i in range(9)
        ]
        sections_lines.append(json.dumps({
            'area': area,
            'doc': doc,
            'heading': f'Private Heading Sentinel 72-{idx}',
            'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            'section': sec_name,
            'stretch': [0, len(sents)],
            'use': 'main',
        }))
        for i in range(len(sents)):
            r_choice = all_roles[(i + idx) % len(all_roles)]
            r_soft = {r_choice: 1.0}
            m_cells = {}
            for m_i, m in enumerate(mark_names):
                ans = 'yes' if (i + m_i) % 2 == 0 else 'no'
                m_cells[m] = {'A': ans, 'B': ans, 'soft': 1.0 if ans == 'yes' else 0.0}
            table_lines.append(json.dumps({
                'doc': doc,
                'section': sec_name,
                'sentence': i,
                'area': area,
                'role': {'A': r_choice, 'B': r_choice, 'soft': r_soft},
                'marks': m_cells,
            }))

    sections_path = mv67 / 'sections.jsonl'
    table_path = run_dir / 'table.jsonl'
    sections_path.write_text('\n'.join(sections_lines) + '\n', encoding='utf-8')
    table_path.write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    table_sha = _sha256_file(table_path)

    scheme = {
        'meta': {'row': 'MV-67', 'decision': 'D-112', 'version': 'v3'},
        'other': 'non-prose fragments',
        'examples_line': False,
        'roles': [{'name': r} for r in role_names],
        'marks': [{'name': m} for m in mark_names],
    }
    scheme_path = mv67 / 'scheme.json'
    scheme_path.write_text(json.dumps(scheme, indent=2) + '\n', encoding='utf-8')

    config = {
        'readers': [
            {'provider': 'local', 'model': 'c0.gemma-26b'},
            {'provider': 'local', 'model': 'c2.qwen3.8-27b-hq'},
        ],
        'gates': {
            'folds': {'number': 5, 'seed': 67004},
        },
    }
    config_path = mv67 / 'config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')

    report = {
        'row': 'MV-67-step2',
        'decision': 'D-112',
        'version': 'v3',
        'table_sha256': table_sha,
        'population': {
            'sentences': len(table_lines),
            'documents': len(doc_ids),
            'areas': len(areas),
            'sections': len(sections_lines),
        },
        'overall_role_kappa': {'kappa': 0.6126, 'n_both': len(table_lines)},
        'outside': {'mean_share': 0.0381, 'holds_target': True},
        'roles': [
            {'number': i + 1, 'name': r, 'both_yes': 5, 'kappa': 0.65, 'holds_kappa': True}
            for i, r in enumerate(role_names)
        ],
        'roles_passing_kappa': len(role_names),
        'marks': [
            {'number': i + 1, 'name': m, 'both_yes': 6, 'kappa': 0.68, 'holds_kappa': True}
            for i, m in enumerate(mark_names)
        ],
        'marks_passing_kappa': len(mark_names),
    }
    report_path = run_dir / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    mv67_freeze = {
        'row': 'MV-67-step1',
        'decision': 'D-112',
        'version': 'v3',
        'sha256': {
            'scheme.json': _sha256_file(scheme_path),
            'config.json': _sha256_file(config_path),
            'sections.jsonl': _sha256_file(sections_path),
        },
        'population': {
            'main': {
                'sections': len(sections_lines),
                'stretches': len(sections_lines),
                'sentences': len(table_lines),
                'documents': len(doc_ids),
                'areas': len(areas),
            },
        },
        'gates': {
            'folds': {'number': 5, 'seed': 67004},
        },
    }
    mv67_freeze_path = mv67 / 'freeze.json'
    mv67_freeze_path.write_text(json.dumps(mv67_freeze, indent=2) + '\n', encoding='utf-8')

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

    mv67_hashes = {
        'freeze.json': _sha256_file(mv67_freeze_path),
        'scheme.json': _sha256_file(scheme_path),
        'config.json': _sha256_file(config_path),
        'sections.jsonl': _sha256_file(sections_path),
        'run/report.json': _sha256_file(report_path),
        'run/table.jsonl': table_sha,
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
        'mv67_dir': mv67,
        'model_dir': model_dir,
        'mv67_hashes': mv67_hashes,
        'model_hashes': model_hashes,
        'role_names': role_names,
        'mark_names': mark_names,
        'doc_ids': doc_ids,
        'doc_slugs': doc_slugs,
        'section_ids': section_ids,
        'secret_corpus_token': secret_corpus_token,
        'tiny_encoder': tiny_encoder,
    }


class D112V3MidweightRehearsalTests(unittest.TestCase):
    def test_verify_mv67_inputs_pins_all_6_files_and_refuses_mismatch(self):
        self.assertEqual(
            set(d112v3w.MV67_SHA256.keys()),
            {'freeze.json', 'scheme.json', 'config.json', 'sections.jsonl', 'run/report.json', 'run/table.jsonl'},
        )
        self.assertEqual(d112v3w.MV67_SHA256, d112v3.MV67_SHA256)
        self.assertEqual(len(d112v3w.MODERNBERT_SHA256), 5)

        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv67_fixture(Path(td))
            verified = d112v3w.verify_mv67_inputs(
                mv67_dir=fx['mv67_dir'],
                model_dir=fx['model_dir'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
            )
            self.assertEqual(verified['roles'], [*fx['role_names'], 'other'])
            self.assertEqual(len(verified['roles']), 9)
            self.assertEqual(verified['marks'], fx['mark_names'])
            self.assertEqual(len(verified['marks']), 9)
            self.assertEqual(verified['folds_number'], 5)
            self.assertEqual(verified['folds_seed'], 67004)
            self.assertEqual(verified['report_compat']['roles'], [*fx['role_names'], 'other'])
            self.assertEqual(verified['report_compat']['marks'], fx['mark_names'])

            # Refusal on MV-67 config.json sha256 mismatch
            bad_mv67 = dict(fx['mv67_hashes'])
            bad_mv67['config.json'] = '0' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112v3w.verify_mv67_inputs(
                    mv67_dir=fx['mv67_dir'],
                    model_dir=fx['model_dir'],
                    expected_mv67_sha256=bad_mv67,
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256 mismatch', str(ctx.exception).lower())

            # Refusal on MV-67 run/table.jsonl sha256 mismatch
            bad_table = dict(fx['mv67_hashes'])
            bad_table['run/table.jsonl'] = 'f' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112v3w.verify_mv67_inputs(
                    mv67_dir=fx['mv67_dir'],
                    model_dir=fx['model_dir'],
                    expected_mv67_sha256=bad_table,
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256 mismatch', str(ctx.exception).lower())

            # Refusal on ModernBERT sha256 mismatch
            bad_model = dict(fx['model_hashes'])
            bad_model['model.safetensors'] = 'a' * 64
            with self.assertRaises(SystemExit) as ctx:
                d112v3w.verify_mv67_inputs(
                    mv67_dir=fx['mv67_dir'],
                    model_dir=fx['model_dir'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=bad_model,
                )
            self.assertIn('model sha256 mismatch', str(ctx.exception).lower())

    def test_build_config_midweight_loss_and_fresh_seeds_matching_mv69_and_mv70(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv67_fixture(Path(td))
            cfg_mv72 = d112v3w.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            cfg_mv69 = d112v3.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            cfg_mv70 = d112w.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg_mv72, fx['mark_names'])

            self.assertEqual(d112v3w.ROW, 'MV-72')
            self.assertEqual(d112v3w.GATE, 'd112_v3_midweight_rehearsal')
            self.assertEqual(d112v3w.OUT, Path('/work/embed-write/output/moves/mv72-r313'))

            # Geometric-midpoint loss weights: role = 1.0, each of 9 marks = 1/3, total = 4.0 (25%/75%)
            lw = validated['heads']['loss_weights']
            self.assertEqual(lw, d112v3w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertEqual(lw['role'], 1.0)
            for m in fx['mark_names']:
                self.assertAlmostEqual(lw[m], 1.0 / 3.0, places=12)
            self.assertAlmostEqual(sum(lw[m] for m in fx['mark_names']), 3.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 4.0, places=12)
            self.assertAlmostEqual(lw['role'] / sum(lw.values()), 0.25, places=12)
            self.assertAlmostEqual(sum(lw[m] for m in fx['mark_names']) / sum(lw.values()), 0.75, places=12)

            # Fresh MV-72 seeds disjoint from MV-66, MV-68, MV-69, and MV-70
            self.assertEqual(validated['training']['seeds'], [72001, 72002, 72003])
            self.assertEqual(validated['training']['replacement_seeds'], [72004, 72005])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 72100)
            prior_seeds = (
                set(d112m.BASE_SEEDS)
                | set(d112m.REPLACEMENT_SEEDS)
                | {d112m.BOOTSTRAP_SEED}
                | set(d112b.BASE_SEEDS)
                | set(d112b.REPLACEMENT_SEEDS)
                | {d112b.BOOTSTRAP_SEED}
                | set(d112v3.BASE_SEEDS)
                | set(d112v3.REPLACEMENT_SEEDS)
                | {d112v3.BOOTSTRAP_SEED}
                | set(d112w.BASE_SEEDS)
                | set(d112w.REPLACEMENT_SEEDS)
                | {d112w.BOOTSTRAP_SEED}
            )
            mv72_seeds = (
                set(validated['training']['seeds'])
                | set(validated['training']['replacement_seeds'])
                | {validated['evaluation']['bootstrap_seed']}
            )
            self.assertTrue(prior_seeds.isdisjoint(mv72_seeds))

            # Controlled constants match MV-69 and MV-70 identically
            self.assertEqual(validated['arms'], ['shared', 'only:role'])
            self.assertEqual(validated['heads']['active'], ['role', *fx['mark_names']])
            self.assertEqual(validated['heads']['skip_marks'], [])
            self.assertEqual(validated['training']['learning_rate'], 1e-4)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            for h in validated['heads']['active']:
                sc = validated['stall'][h]
                self.assertEqual(sc, {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2})
                judge_ep = max(
                    1,
                    min(validated['training']['epochs'], math.ceil(validated['training']['epochs'] * sc['epoch_share'])),
                )
                self.assertEqual(judge_ep, 12)

            # Programmatic recipe parity with MV-70: neutralizing only seeds makes config identical
            norm_mv70 = json.loads(json.dumps(cfg_mv72))
            norm_mv70['training']['seeds'] = list(cfg_mv70['training']['seeds'])
            norm_mv70['training']['replacement_seeds'] = list(cfg_mv70['training']['replacement_seeds'])
            norm_mv70['evaluation']['bootstrap_seed'] = cfg_mv70['evaluation']['bootstrap_seed']
            self.assertEqual(norm_mv70, cfg_mv70)

            # Programmatic controlled-delta check vs MV-69: neutralizing only loss_weights & seeds matches MV-69
            norm_mv69 = json.loads(json.dumps(cfg_mv72))
            norm_mv69['heads']['loss_weights'] = dict(cfg_mv69['heads']['loss_weights'])
            norm_mv69['training']['seeds'] = list(cfg_mv69['training']['seeds'])
            norm_mv69['training']['replacement_seeds'] = list(cfg_mv69['training']['replacement_seeds'])
            norm_mv69['evaluation']['bootstrap_seed'] = cfg_mv69['evaluation']['bootstrap_seed']
            self.assertEqual(norm_mv69, cfg_mv69)

    def test_freeze_end_to_end_unmodified_plan_zero_fits_and_privacy_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_mv67_fixture(root)
            out_mv72 = root / 'out_mv72'
            out_mv69 = root / 'out_mv69'
            rec_path = root / 'prereg_mv72.json'

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = d112v3w.freeze(
                    mv67_dir=fx['mv67_dir'],
                    out=out_mv72,
                    record_path=rec_path,
                    model_dir=fx['model_dir'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )

            # Also run MV-69 freeze on the same fixture to verify byte-identical compat adapters
            d112v3.freeze(
                mv67_dir=fx['mv67_dir'],
                out=out_mv69,
                record_path=None,
                model_dir=fx['model_dir'],
                expected_mv67_sha256=fx['mv67_hashes'],
                expected_model_sha256=fx['model_hashes'],
                encoder_cfg=fx['tiny_encoder'],
            )
            self.assertEqual(
                (out_mv72 / 'report_compat.json').read_bytes(),
                (out_mv69 / 'report_compat.json').read_bytes(),
            )
            self.assertEqual(
                (out_mv72 / 'table_compat.jsonl').read_bytes(),
                (out_mv69 / 'table_compat.jsonl').read_bytes(),
            )

            for name in ('report_compat.json', 'table_compat.jsonl', 'config.json', 'plan.json', 'freeze.json'):
                self.assertTrue((out_mv72 / name).is_file(), f'missing {name}')
            self.assertTrue(rec_path.is_file())

            # Zero fits, zero requests, zero cloud spend
            self.assertEqual(res['row'], 'MV-72')
            self.assertEqual(res['fits_run'], 0)
            self.assertEqual(res['requests_sent'], 0)
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            self.assertTrue(res['provisional_rehearsal'])
            self.assertTrue(res['not_mv46_final_scheme'])
            self.assertEqual(res['stall_judge_epoch'], 12)

            freeze_text = (out_mv72 / 'freeze.json').read_text(encoding='utf-8')
            prereg_text = rec_path.read_text(encoding='utf-8')
            config_text = (out_mv72 / 'config.json').read_text(encoding='utf-8')
            report_compat_obj = json.loads((out_mv72 / 'report_compat.json').read_text(encoding='utf-8'))
            summary_text = json.dumps(res, ensure_ascii=False)
            combined = '\n'.join([freeze_text, prereg_text, summary_text, buf.getvalue()])

            freeze_obj = json.loads(freeze_text)
            prereg_obj = json.loads(prereg_text)
            config_obj = json.loads(config_text)

            # 8 named roles + other = 9 role classes, 9 marks, 10 active heads, 5 folds
            self.assertEqual(report_compat_obj['roles'], [*fx['role_names'], 'other'])
            self.assertEqual(len(report_compat_obj['roles']), 9)
            self.assertEqual(report_compat_obj['marks'], fx['mark_names'])
            self.assertEqual(freeze_obj['row'], 'MV-72')
            self.assertEqual(freeze_obj['gate'], 'd112_v3_midweight_rehearsal')
            self.assertEqual(freeze_obj['version'], 'v3')
            self.assertEqual(prereg_obj['row'], 'MV-72')
            self.assertEqual(prereg_obj['gate'], 'd112_v3_midweight_rehearsal')
            self.assertEqual(prereg_obj['version'], 'v3')
            self.assertEqual(freeze_obj['roles'], [*fx['role_names'], 'other'])
            self.assertEqual(freeze_obj['marks'], fx['mark_names'])
            self.assertEqual(freeze_obj['active_heads'], ['role', *fx['mark_names']])
            self.assertEqual(freeze_obj['skip_marks'], [])
            self.assertEqual(config_obj['heads']['loss_weights'], d112v3w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertEqual(freeze_obj['training_settings']['loss_weights'], d112v3w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertEqual(prereg_obj['training_settings']['loss_weights'], d112v3w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertAlmostEqual(freeze_obj['training_settings']['loss_weights_role_share'], 0.25, places=12)
            self.assertAlmostEqual(freeze_obj['training_settings']['loss_weights_marks_total_share'], 0.75, places=12)
            self.assertAlmostEqual(freeze_obj['training_settings']['loss_weights_total_sum'], 4.0, places=12)
            self.assertEqual(freeze_obj['planned_fits']['search'], 0)
            self.assertEqual(freeze_obj['planned_fits']['folds'], 5)
            self.assertEqual(freeze_obj['planned_fits']['folds_seed'], 67004)
            self.assertEqual(freeze_obj['planned_fits']['base_final'], 30)
            self.assertEqual(freeze_obj['planned_fits']['max_with_replacements'], 50)
            for old_dir in ('mv66-r313', 'mv68-r313', 'mv69-r313', 'mv70-r313'):
                self.assertNotIn(old_dir, freeze_obj['mv67_rehearsal_status']['adapter_note'])
            for cmd in freeze_obj['step2_commands'].values():
                self.assertIn('MV-72', cmd)
                self.assertIn(str(out_mv72), cmd)

            # Verify table_compat.jsonl has 5 document-level folds and 10-key MV-58 schema
            table_rows = [
                json.loads(line)
                for line in (out_mv72 / 'table_compat.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()
            ]
            self.assertEqual(len(table_rows), 45)
            self.assertEqual({r['fold'] for r in table_rows}, {0, 1, 2, 3, 4})
            for r in table_rows:
                self.assertEqual(r['use'], 'main')
                self.assertTrue(r['counts'])
                self.assertEqual(r['top_up'], [])

            # Privacy guard: zero doc IDs, doc slugs, section IDs, corpus text, or headings
            for forbidden in [
                *fx['doc_ids'],
                *fx['doc_slugs'],
                *fx['section_ids'],
                fx['secret_corpus_token'],
                'Private Heading Sentinel 72',
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

            # Second freeze to same folder must refuse
            with self.assertRaises(SystemExit) as ctx:
                d112v3w.freeze(
                    mv67_dir=fx['mv67_dir'],
                    out=out_mv72,
                    record_path=rec_path,
                    model_dir=fx['model_dir'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('exists', str(ctx.exception).lower())

    def test_freeze_refuses_tracked_repo_output_path(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv67_fixture(Path(td))
            bad_out = mtm.REPO / 'docs' / 'should_never_be_created_mv72'
            with self.assertRaises(SystemExit) as ctx:
                d112v3w.freeze(
                    mv67_dir=fx['mv67_dir'],
                    out=bad_out,
                    record_path=Path(td) / 'prereg_mv72.json',
                    model_dir=fx['model_dir'],
                    expected_mv67_sha256=fx['mv67_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('outside tracked', str(ctx.exception).lower())
            self.assertFalse(bad_out.exists())

    def test_privacy_guard_refuses_forbidden_tokens(self):
        with self.assertRaises(SystemExit) as ctx:
            d112m._assert_no_private_leak(
                {'nested': ['ok', 'biology/privdoc-alpha-072/paper.md']},
                {'biology/privdoc-alpha-072/paper.md'},
                'test-payload',
            )
        self.assertIn('privacy guard', str(ctx.exception).lower())

    def test_cli_freeze_forwards_arguments_and_prints_json(self):
        fake_summary = {'row': 'MV-72', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112v3w, 'freeze', return_value=fake_summary) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112v3w.main(['freeze', '--out', '/tmp/mv72-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv67_dir=d112v3w.MV67_DIR,
            out=Path('/tmp/mv72-cli-smoke'),
            record_path=d112v3w.RECORD,
            model_dir=d112v3w.MODERNBERT_DIR,
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_summary)


if __name__ == '__main__':
    unittest.main()
