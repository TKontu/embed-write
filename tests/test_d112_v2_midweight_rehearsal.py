"""Tests-first unit suite for MV-70 Step 1 (experiments/d112_v2_midweight_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic 9-mark MV-64 fixtures carrying distinct private sentinel strings to verify:
- geometric-midpoint intermediate loss_weights (role = 1.0, each of 9 active marks = 1/3,
  mark sum = 3.0, total = 4.0, role share = 0.25, marks total share = 0.75),
- single controlled delta vs MV-66 and MV-68 (only loss_weights and fresh MV-70 seeds differ),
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
from experiments import move_tagger_multi as mtm


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_mv64_fixture(root: Path) -> dict:
    """Create a synthetic 9-mark MV-64 directory + synthetic HF model dir with private sentinels."""
    mv64 = root / 'mv64'
    run_dir = mv64 / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)

    role_names = ['propose_or_recommend', 'report_finding_or_observation']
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
        'biology/privdoc-alpha-070/paper.md',
        'computing/privdoc-beta-070/paper.md',
        'engineering/privdoc-gamma-070/paper.md',
        'physics/privdoc-delta-070/paper.md',
    ]
    doc_slugs = ['privdoc-alpha-070', 'privdoc-beta-070', 'privdoc-gamma-070', 'privdoc-delta-070']
    areas = ['biology', 'computing', 'engineering', 'physics']
    secret_corpus_token = 'XYZZY_PRIVATE_CORPUS_SENTINEL_701'

    sections_lines = []
    table_lines = []
    section_ids = []
    all_roles = [*role_names, 'other']

    for idx, (doc, area) in enumerate(zip(doc_ids, areas, strict=True)):
        sec_name = f'{doc}#sec{idx:04d}'
        section_ids.append(sec_name)
        sents = [
            f'Alpha {secret_corpus_token} sentence {i} in {doc}.'
            for i in range(4)
        ]
        sections_lines.append(json.dumps({
            'area': area,
            'doc': doc,
            'heading': f'Private Heading Sentinel 70-{idx}',
            'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            'section': sec_name,
            'stretch': [0, len(sents)],
            'use': 'main',
        }))
        for i in range(len(sents)):
            r_choice = all_roles[i % len(all_roles)]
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

    sections_path = mv64 / 'sections.jsonl'
    table_path = run_dir / 'table.jsonl'
    sections_path.write_text('\n'.join(sections_lines) + '\n', encoding='utf-8')
    table_path.write_text('\n'.join(table_lines) + '\n', encoding='utf-8')
    table_sha = _sha256_file(table_path)

    scheme = {
        'meta': {'row': 'MV-64', 'decision': 'D-112', 'version': 'v2'},
        'other': 'non-prose fragments',
        'examples_line': False,
        'roles': [{'name': r} for r in role_names],
        'marks': [{'name': m} for m in mark_names],
    }
    scheme_path = mv64 / 'scheme.json'
    scheme_path.write_text(json.dumps(scheme, indent=2) + '\n', encoding='utf-8')

    report = {
        'row': 'MV-64-step2',
        'decision': 'D-112',
        'version': 'v2',
        'table_sha256': table_sha,
        'population': {
            'sentences': len(table_lines),
            'documents': len(doc_ids),
            'areas': len(areas),
            'sections': len(sections_lines),
        },
        'overall_role_kappa': {'kappa': 0.65, 'n_both': len(table_lines)},
        'outside': {'mean_share': 0.05, 'holds_target': True},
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

    mv64_freeze = {
        'row': 'MV-64-step1',
        'decision': 'D-112',
        'version': 'v2',
        'sha256': {
            'scheme.json': _sha256_file(scheme_path),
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
            'folds': {'number': 2, 'seed': 64004},
        },
    }
    mv64_freeze_path = mv64 / 'freeze.json'
    mv64_freeze_path.write_text(json.dumps(mv64_freeze, indent=2) + '\n', encoding='utf-8')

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
        'freeze.json': _sha256_file(mv64_freeze_path),
        'scheme.json': _sha256_file(scheme_path),
        'sections.jsonl': _sha256_file(sections_path),
        'run/table.jsonl': table_sha,
        'run/report.json': _sha256_file(report_path),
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
        'model_dir': model_dir,
        'mv64_hashes': mv64_hashes,
        'model_hashes': model_hashes,
        'role_names': role_names,
        'mark_names': mark_names,
        'doc_ids': doc_ids,
        'doc_slugs': doc_slugs,
        'section_ids': section_ids,
        'secret_corpus_token': secret_corpus_token,
        'tiny_encoder': tiny_encoder,
    }


class D112V2MidweightRehearsalTests(unittest.TestCase):
    def test_midweight_loss_weights_constant_and_builder(self):
        lw = d112w.MIDWEIGHT_LOSS_WEIGHTS
        self.assertEqual(len(lw), 10)
        self.assertEqual(lw['role'], 1.0)
        mark_keys = [k for k in lw if k != 'role']
        self.assertEqual(len(mark_keys), 9)
        for m in mark_keys:
            self.assertAlmostEqual(lw[m], 1.0 / 3.0, places=12)
        mark_sum = sum(lw[m] for m in mark_keys)
        total_sum = sum(lw.values())
        self.assertAlmostEqual(mark_sum, 3.0, places=12)
        self.assertAlmostEqual(total_sum, 4.0, places=12)
        self.assertAlmostEqual(lw['role'] / total_sum, 0.25, places=12)
        self.assertAlmostEqual(mark_sum / total_sum, 0.75, places=12)

        built = d112w.build_midweight_loss_weights(mark_keys)
        self.assertEqual(built, lw)

        with self.assertRaises(SystemExit):
            d112w.build_midweight_loss_weights([])

    def test_build_config_single_controlled_delta_vs_mv66_and_mv68(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv64_fixture(Path(td))
            cfg_mv70 = d112w.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            cfg_mv66 = d112m.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            cfg_mv68 = d112b.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg_mv70, fx['mark_names'])

            self.assertEqual(d112w.ROW, 'MV-70')
            self.assertEqual(d112w.GATE, 'd112_v2_midweight_rehearsal')
            self.assertEqual(d112w.OUT, Path('/work/embed-write/output/moves/mv70-r313'))

            # Geometric-midpoint loss weights: role = 1.0, each of 9 marks = 1/3, total = 4.0 (25%/75%)
            lw = validated['heads']['loss_weights']
            self.assertEqual(lw, d112w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertAlmostEqual(sum(lw[m] for m in fx['mark_names']), 3.0, places=12)
            self.assertAlmostEqual(sum(lw.values()), 4.0, places=12)
            self.assertAlmostEqual(lw['role'] / sum(lw.values()), 0.25, places=12)
            self.assertAlmostEqual(sum(lw[m] for m in fx['mark_names']) / sum(lw.values()), 0.75, places=12)

            # Fresh MV-70 seeds disjoint from both MV-66 and MV-68
            self.assertEqual(validated['training']['seeds'], [70001, 70002, 70003])
            self.assertEqual(validated['training']['replacement_seeds'], [70004, 70005])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 70100)
            mv66_seeds = set(cfg_mv66['training']['seeds']) | set(cfg_mv66['training']['replacement_seeds']) | {
                cfg_mv66['evaluation']['bootstrap_seed'],
            }
            mv68_seeds = set(cfg_mv68['training']['seeds']) | set(cfg_mv68['training']['replacement_seeds']) | {
                cfg_mv68['evaluation']['bootstrap_seed'],
            }
            mv70_seeds = set(validated['training']['seeds']) | set(validated['training']['replacement_seeds']) | {
                validated['evaluation']['bootstrap_seed'],
            }
            self.assertTrue(mv70_seeds.isdisjoint(mv66_seeds))
            self.assertTrue(mv70_seeds.isdisjoint(mv68_seeds))

            # Controlled constants match MV-66 and MV-68 identically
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

            # Programmatic single-controlled-delta check vs both MV-66 and MV-68
            for ref in (cfg_mv66, cfg_mv68):
                normalized = json.loads(json.dumps(cfg_mv70))
                normalized['heads']['loss_weights'] = dict(ref['heads']['loss_weights'])
                normalized['training']['seeds'] = list(ref['training']['seeds'])
                normalized['training']['replacement_seeds'] = list(ref['training']['replacement_seeds'])
                normalized['evaluation']['bootstrap_seed'] = ref['evaluation']['bootstrap_seed']
                self.assertEqual(normalized, ref)

    def test_freeze_end_to_end_unmodified_plan_zero_fits_and_privacy_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_mv64_fixture(root)
            out_dir = root / 'out_mv70'
            rec_path = root / 'prereg_mv70.json'

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = d112w.freeze(
                    mv64_dir=fx['mv64_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    model_dir=fx['model_dir'],
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )

            for name in ('report_compat.json', 'table_compat.jsonl', 'config.json', 'plan.json', 'freeze.json'):
                self.assertTrue((out_dir / name).is_file(), f'missing {name}')
            self.assertTrue(rec_path.is_file())

            # Zero fits, zero requests, zero cloud spend
            self.assertEqual(res['row'], 'MV-70')
            self.assertEqual(res['fits_run'], 0)
            self.assertEqual(res['requests_sent'], 0)
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            self.assertTrue(res['provisional_rehearsal'])
            self.assertTrue(res['not_mv46_final_scheme'])
            self.assertEqual(res['stall_judge_epoch'], 12)

            freeze_text = (out_dir / 'freeze.json').read_text(encoding='utf-8')
            prereg_text = rec_path.read_text(encoding='utf-8')
            config_text = (out_dir / 'config.json').read_text(encoding='utf-8')
            summary_text = json.dumps(res, ensure_ascii=False)
            combined = '\n'.join([freeze_text, prereg_text, summary_text, buf.getvalue()])

            freeze_obj = json.loads(freeze_text)
            prereg_obj = json.loads(prereg_text)
            config_obj = json.loads(config_text)

            self.assertEqual(freeze_obj['row'], 'MV-70')
            self.assertEqual(freeze_obj['gate'], 'd112_v2_midweight_rehearsal')
            self.assertEqual(prereg_obj['row'], 'MV-70')
            self.assertEqual(prereg_obj['gate'], 'd112_v2_midweight_rehearsal')
            self.assertEqual(freeze_obj['active_heads'], ['role', *fx['mark_names']])
            self.assertEqual(freeze_obj['skip_marks'], [])
            self.assertEqual(config_obj['heads']['loss_weights'], d112w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertEqual(freeze_obj['training_settings']['loss_weights'], d112w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertEqual(prereg_obj['training_settings']['loss_weights'], d112w.MIDWEIGHT_LOSS_WEIGHTS)
            self.assertAlmostEqual(freeze_obj['training_settings']['loss_weights_role_share'], 0.25, places=12)
            self.assertAlmostEqual(freeze_obj['training_settings']['loss_weights_marks_total_share'], 0.75, places=12)
            self.assertAlmostEqual(freeze_obj['training_settings']['loss_weights_total_sum'], 4.0, places=12)
            self.assertEqual(freeze_obj['planned_fits']['search'], 0)
            self.assertEqual(freeze_obj['planned_fits']['base_final'], 12)
            self.assertEqual(freeze_obj['planned_fits']['max_with_replacements'], 20)
            self.assertNotIn('mv66-r313', freeze_obj['mv64_rehearsal_status']['adapter_note'])
            self.assertNotIn('mv68-r313', freeze_obj['mv64_rehearsal_status']['adapter_note'])
            for cmd in freeze_obj['step2_commands'].values():
                self.assertIn('MV-70', cmd)
                self.assertIn(str(out_dir), cmd)

            # Privacy guard: zero doc IDs, doc slugs, section IDs, corpus text, or headings
            for forbidden in [
                *fx['doc_ids'],
                *fx['doc_slugs'],
                *fx['section_ids'],
                fx['secret_corpus_token'],
                'Private Heading Sentinel 70',
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

            # Second freeze to same folder must refuse
            with self.assertRaises(SystemExit) as ctx:
                d112w.freeze(
                    mv64_dir=fx['mv64_dir'],
                    out=out_dir,
                    record_path=rec_path,
                    model_dir=fx['model_dir'],
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('exists', str(ctx.exception).lower())

    def test_freeze_refuses_tracked_repo_output_path(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv64_fixture(Path(td))
            bad_out = mtm.REPO / 'docs' / 'should_never_be_created_mv70'
            with self.assertRaises(SystemExit) as ctx:
                d112w.freeze(
                    mv64_dir=fx['mv64_dir'],
                    out=bad_out,
                    record_path=Path(td) / 'prereg_mv70.json',
                    model_dir=fx['model_dir'],
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('outside tracked', str(ctx.exception).lower())
            self.assertFalse(bad_out.exists())

    def test_privacy_guard_refuses_forbidden_tokens(self):
        with self.assertRaises(SystemExit) as ctx:
            d112m._assert_no_private_leak(
                {'nested': ['ok', 'biology/privdoc-alpha-070/paper.md']},
                {'biology/privdoc-alpha-070/paper.md'},
                'test-payload',
            )
        self.assertIn('privacy guard', str(ctx.exception).lower())

    def test_cli_freeze_forwards_arguments_and_prints_json(self):
        fake_summary = {'row': 'MV-70', 'fits_run': 0, 'requests_sent': 0}
        buf = io.StringIO()
        with mock.patch.object(d112w, 'freeze', return_value=fake_summary) as m_freeze:
            with contextlib.redirect_stdout(buf):
                rc = d112w.main(['freeze', '--out', '/tmp/mv70-cli-smoke'])
        self.assertEqual(rc, 0)
        m_freeze.assert_called_once_with(
            mv64_dir=d112w.MV64_DIR,
            out=Path('/tmp/mv70-cli-smoke'),
            record_path=d112w.RECORD,
            model_dir=d112w.MODERNBERT_DIR,
        )
        self.assertEqual(json.loads(buf.getvalue()), fake_summary)


if __name__ == '__main__':
    unittest.main()
