"""Tests-first unit suite for MV-66 Step 1 (experiments/d112_v2_multihead_rehearsal.py).

Runs completely offline in the gate .venv with zero skips, zero GPU/torch dependency,
and synthetic MV-64 fixtures carrying distinct private sentinel strings to verify:
- fail-closed sha256 pinning for all 5 MV-64 private inputs and all 5 ModernBERT-base weights,
- deterministic report_compat.json and table_compat.jsonl adapters accepted by move_tagger_multi,
- stall.epoch_share = 0.5 -> judge_ep = 12 of 24 and MV-66 seeds/hyperparameters,
- strict privacy guard (zero document IDs, zero section IDs, zero corpus text in freeze/prereg/stdout),
- end-to-end synthetic freeze with move_tagger_multi.plan (0 fits, 0 model requests).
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

from experiments import d112_v2_multihead_rehearsal as d112m
from experiments import move_tagger_multi as mtm


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_mv64_fixture(root: Path) -> dict:
    """Create a synthetic MV-64 directory + synthetic HF model dir with sentinel private strings."""
    mv64 = root / 'mv64'
    run_dir = mv64 / 'run'
    run_dir.mkdir(parents=True, exist_ok=True)

    role_names = ['propose_or_recommend', 'report_finding_or_observation']
    mark_names = ['hedged', 'boosted', 'quantified']
    doc_ids = [
        'biology/privdoc-alpha-001/paper.md',
        'computing/privdoc-beta-002/paper.md',
        'engineering/privdoc-gamma-003/paper.md',
        'physics/privdoc-delta-004/paper.md',
    ]
    doc_slugs = ['privdoc-alpha-001', 'privdoc-beta-002', 'privdoc-gamma-003', 'privdoc-delta-004']
    areas = ['biology', 'computing', 'engineering', 'physics']
    secret_corpus_token = 'XYZZY_PRIVATE_CORPUS_SENTINEL_661'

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
            'heading': f'Private Heading Sentinel {idx}',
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
            # Exact 6-key MV-64 run/table.jsonl schema (no use/counts/top_up/fold)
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


class D112V2MultiheadRehearsalTests(unittest.TestCase):
    def test_verify_mv64_inputs_accepts_pinned_and_refuses_tampered_sha256(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv64_fixture(Path(td))
            verified = d112m.verify_mv64_inputs(
                fx['mv64_dir'],
                fx['model_dir'],
                expected_mv64_sha256=fx['mv64_hashes'],
                expected_model_sha256=fx['model_hashes'],
            )
            self.assertEqual(verified['mv64_sha256'], fx['mv64_hashes'])
            self.assertEqual(verified['model_sha256'], fx['model_hashes'])
            self.assertEqual(verified['roles'], [*fx['role_names'], 'other'])
            self.assertEqual(verified['marks'], fx['mark_names'])

            # Tamper with run/table.jsonl -> must fail closed
            table_path = fx['mv64_dir'] / 'run' / 'table.jsonl'
            table_path.write_text(table_path.read_text(encoding='utf-8') + '\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx:
                d112m.verify_mv64_inputs(
                    fx['mv64_dir'],
                    fx['model_dir'],
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                )
            self.assertIn('sha256', str(ctx.exception).lower())

            # Tamper with scheme.json -> must fail closed
            fx2 = _make_synthetic_mv64_fixture(Path(td) / 'sub2')
            (fx2['mv64_dir'] / 'scheme.json').write_text('{}\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx2:
                d112m.verify_mv64_inputs(
                    fx2['mv64_dir'],
                    fx2['model_dir'],
                    expected_mv64_sha256=fx2['mv64_hashes'],
                    expected_model_sha256=fx2['model_hashes'],
                )
            self.assertIn('sha256', str(ctx2.exception).lower())

            # Tamper with a ModernBERT-base weight file -> must fail closed
            fx3 = _make_synthetic_mv64_fixture(Path(td) / 'sub3')
            (fx3['model_dir'] / 'model.safetensors').write_text('corrupted', encoding='utf-8')
            with self.assertRaises(SystemExit) as ctx3:
                d112m.verify_mv64_inputs(
                    fx3['mv64_dir'],
                    fx3['model_dir'],
                    expected_mv64_sha256=fx3['mv64_hashes'],
                    expected_model_sha256=fx3['model_hashes'],
                )
            self.assertIn('sha256', str(ctx3.exception).lower())

    def test_build_report_compat_adapts_mv64_schema_for_move_tagger_multi(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv64_fixture(Path(td))
            report = json.loads((fx['mv64_dir'] / 'run' / 'report.json').read_text(encoding='utf-8'))
            table_sha = fx['mv64_hashes']['run/table.jsonl']

            compat = d112m.build_report_compat(report, table_sha)
            roles, marks = mtm.check_report(compat)
            self.assertEqual(roles, [*fx['role_names'], 'other'])
            self.assertEqual(marks, fx['mark_names'])
            self.assertEqual(compat['table_sha256'], table_sha)

            # Mismatched table_sha256 must fail closed
            with self.assertRaises(SystemExit):
                d112m.build_report_compat(report, '0' * 64)

            # Malformed roles (not list[dict]) must fail closed
            bad_report = dict(report, roles=['bad'])
            with self.assertRaises(SystemExit):
                d112m.build_report_compat(bad_report, table_sha)

    def test_build_table_compat_adds_deterministic_folds_and_passes_mtm_read_table(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_mv64_fixture(root)
            out_a = root / 'table_compat_a.jsonl'
            out_b = root / 'table_compat_b.jsonl'

            info_a = d112m.build_table_compat(
                fx['mv64_dir'] / 'run' / 'table.jsonl',
                out_a,
                folds_number=2,
                folds_seed=64004,
            )
            info_b = d112m.build_table_compat(
                fx['mv64_dir'] / 'run' / 'table.jsonl',
                out_b,
                folds_number=2,
                folds_seed=64004,
            )
            self.assertEqual(info_a['table_compat_sha256'], info_b['table_compat_sha256'])
            self.assertEqual(info_a['folds'], 2)
            self.assertEqual(len(info_a['fold_of_doc']), len(fx['doc_ids']))

            secs_by_key, _ = mtm._read_sections(fx['mv64_dir'] / 'sections.jsonl')
            rows, fold_of_doc, n_folds = mtm._read_table(
                out_a,
                secs_by_key,
                [*fx['role_names'], 'other'],
                fx['mark_names'],
            )
            self.assertEqual(len(rows), 16)
            self.assertEqual(n_folds, 2)
            self.assertEqual(fold_of_doc, info_a['fold_of_doc'])

    def test_build_config_pins_stall_epoch_share_0_5_judge_ep_12_and_seeds(self):
        with tempfile.TemporaryDirectory() as td:
            fx = _make_synthetic_mv64_fixture(Path(td))
            cfg = d112m.build_config(
                fx['mark_names'],
                model_dir=fx['model_dir'],
                model_files_sha256=fx['model_hashes'],
            )
            validated = mtm.check_config(cfg, fx['mark_names'])
            self.assertEqual(d112m.ROW, 'MV-66')
            self.assertEqual(d112m.GATE, 'd112_v2_multihead_rehearsal')
            self.assertEqual(d112m.OUT, Path('/work/embed-write/output/moves/mv66-r313'))

            self.assertEqual(validated['encoder']['kind'], 'hf')
            self.assertEqual(validated['encoder']['attention'], 'sdpa')
            self.assertEqual(validated['encoder']['precision'], 'bf16')
            self.assertEqual(validated['input']['max_tokens'], 2048)
            self.assertFalse(validated['input']['include_heading_and_para_marks'])
            self.assertEqual(validated['arms'], ['shared', 'only:role'])
            self.assertEqual(validated['heads']['active'], ['role', *fx['mark_names']])
            self.assertEqual(validated['heads']['skip_marks'], [])
            self.assertFalse(validated['top_up_in_train'])
            self.assertEqual(validated['training']['learning_rate'], 1e-4)
            self.assertEqual(validated['training']['epochs'], 24)
            self.assertEqual(validated['training']['warmup_share'], 0.1)
            self.assertEqual(validated['training']['seeds'], [66001, 66002, 66003])
            self.assertEqual(validated['training']['replacement_seeds'], [66004, 66005])
            self.assertEqual(validated['evaluation']['bootstrap_seed'], 66100)

            for h in validated['heads']['active']:
                sc = validated['stall'][h]
                self.assertEqual(sc, {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2})
                judge_ep = max(
                    1,
                    min(validated['training']['epochs'], math.ceil(validated['training']['epochs'] * sc['epoch_share'])),
                )
                self.assertEqual(judge_ep, 12)

            # Behavioral check against move_tagger_multi.is_stalled
            base_loss = 1.0
            late_converging = [1.05, 1.02, 0.98, 0.85, 0.72, 0.60, 0.52, 0.48, 0.45, 0.42, 0.41, 0.40] + [0.15] * 12
            truly_stalled = [1.05] * 11 + [0.96] + [0.95] * 12
            self.assertFalse(mtm.is_stalled(late_converging, True, base_loss, 24, validated['stall']['role']))
            self.assertTrue(mtm.is_stalled(truly_stalled, True, base_loss, 24, validated['stall']['role']))

    def test_privacy_guard_refuses_forbidden_tokens(self):
        with self.assertRaises(SystemExit) as ctx:
            d112m._assert_no_private_leak(
                {'nested': ['ok', 'biology/privdoc-alpha-001/paper.md']},
                {'biology/privdoc-alpha-001/paper.md'},
                'test-payload',
            )
        self.assertIn('privacy guard', str(ctx.exception).lower())

    def test_freeze_end_to_end_writes_compat_artifacts_and_zero_privacy_leak(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_mv64_fixture(root)
            out_dir = root / 'out_mv66'
            rec_path = root / 'prereg_mv66.json'

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                res = d112m.freeze(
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
            self.assertEqual(res['row'], 'MV-66')
            self.assertEqual(res['fits_run'], 0)
            self.assertEqual(res['requests_sent'], 0)
            self.assertEqual(res['cloud_spend_usd'], 0.0)
            self.assertTrue(res['provisional_rehearsal'])
            self.assertTrue(res['not_mv46_final_scheme'])
            self.assertEqual(res['stall_judge_epoch'], 12)

            freeze_text = (out_dir / 'freeze.json').read_text(encoding='utf-8')
            prereg_text = rec_path.read_text(encoding='utf-8')
            summary_text = json.dumps(res, ensure_ascii=False)
            combined = '\n'.join([freeze_text, prereg_text, summary_text, buf.getvalue()])

            freeze_obj = json.loads(freeze_text)
            prereg_obj = json.loads(prereg_text)
            self.assertEqual(freeze_obj['row'], 'MV-66')
            self.assertEqual(freeze_obj['gate'], 'd112_v2_multihead_rehearsal')
            self.assertEqual(prereg_obj['row'], 'MV-66')
            self.assertEqual(prereg_obj['gate'], 'd112_v2_multihead_rehearsal')
            self.assertEqual(freeze_obj['roles'], [*fx['role_names'], 'other'])
            self.assertEqual(freeze_obj['marks'], fx['mark_names'])
            self.assertEqual(freeze_obj['active_heads'], ['role', *fx['mark_names']])
            self.assertEqual(freeze_obj['skip_marks'], [])
            self.assertEqual(freeze_obj['planned_fits']['search'], 0)
            self.assertEqual(freeze_obj['planned_fits']['base_final'], 12)  # 2 arms * 2 folds * 3 seeds
            self.assertEqual(freeze_obj['planned_fits']['max_with_replacements'], 20)  # 2 * 2 * 5
            self.assertEqual(freeze_obj['training_settings']['stall_judge_epoch'], 12)
            for h in freeze_obj['active_heads']:
                self.assertEqual(
                    freeze_obj['training_settings']['stall'][h],
                    {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 2},
                )
            self.assertIn('step2_preconditions', freeze_obj)
            self.assertIn('step2_preconditions', prereg_obj)

            # Zero doc IDs, zero doc slugs, zero section IDs, zero corpus text
            for forbidden in [
                *fx['doc_ids'],
                *fx['doc_slugs'],
                *fx['section_ids'],
                fx['secret_corpus_token'],
                'Private Heading Sentinel',
            ]:
                self.assertNotIn(forbidden, combined, f'forbidden private token leaked: {forbidden}')

            # Second freeze to same folder must refuse
            with self.assertRaises(SystemExit) as ctx:
                d112m.freeze(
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
            bad_out = mtm.REPO / 'docs' / 'should_never_be_created_mv66'
            with self.assertRaises(SystemExit) as ctx:
                d112m.freeze(
                    mv64_dir=fx['mv64_dir'],
                    out=bad_out,
                    record_path=Path(td) / 'prereg_mv66.json',
                    model_dir=fx['model_dir'],
                    expected_mv64_sha256=fx['mv64_hashes'],
                    expected_model_sha256=fx['model_hashes'],
                    encoder_cfg=fx['tiny_encoder'],
                )
            self.assertIn('outside tracked', str(ctx.exception).lower())
            self.assertFalse(bad_out.exists())


if __name__ == '__main__':
    unittest.main()
