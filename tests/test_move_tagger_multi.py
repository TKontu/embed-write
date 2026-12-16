"""MV-58: tests for experiments/move_tagger_multi.py on invented data (no corpus text, no stored labels)."""
import hashlib
import http.server
import importlib.util
import json
import os
from pathlib import Path
import re
import socketserver
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from experiments import closed_labelling as cl
from experiments import move_tagger_multi as mtm
from experiments.moves_inventory import kappa

HAS_TORCH = importlib.util.find_spec('torch') is not None


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def _write_jsonl(path, rows):
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')


def invented_dataset(root, *, docs=6, folds=2, sents_per_sec=4, include_top_up=True,
                     include_dropped_row=True, include_nulls=True):
    """Create invented sections.jsonl, table.jsonl, report.json matching MV-57's exact schema."""
    roles = ['alpha', 'beta', 'other']
    marks = ['flag_a', 'flag_b', 'rule_skip']
    vocab = [
        ['kettle warm glaze lid', 'steam rises gently here', 'pour water over leaf', 'cup rests on tray'],
        ['timber bench stands firm', 'grain shows pale rings', 'plane shaves thin curl', 'joint locks tight now'],
        ['lantern glows pale gold', 'wick burns steady bright', 'glass shields cool draft', 'path winds up hill'],
    ]
    sections, table = [], []
    for d in range(docs):
        doc = f'doc{d:02d}'
        fold = d % folds
        area = f'area{d % 2}'
        frame = [vocab[d % len(vocab)][i % 4] + f' w{d}_{i}' for i in range(sents_per_sec)]
        sections.append({
            'doc': doc, 'section': 's0', 'area': area, 'use': 'main',
            'heading': f'Heading {d}',
            'paragraphs': [{'text': ' '.join(frame[:2]), 'frame': frame[:2]},
                           {'text': ' '.join(frame[2:]), 'frame': frame[2:]}],
        })
        for i in range(sents_per_sec):
            r_name = roles[(d + i) % 2]
            if include_nulls and d == 0 and i == 3:
                role_cell = {'A': None, 'B': r_name, 'soft': None}
            elif d == 1 and i == 3:
                role_cell = {'A': 'other', 'B': 'other', 'soft': {'other': 1.0}}
            else:
                role_cell = {'A': r_name, 'B': r_name, 'soft': {r_name: 1.0}}
            m_a = 'yes' if (d + i) % 2 == 0 else 'no'
            m_b = 'yes' if i % 2 == 0 else 'no'
            m_a_cell = {'A': m_a, 'B': m_a, 'soft': 1.0 if m_a == 'yes' else 0.0}
            if include_nulls and d == 0 and i == 2:
                m_b_cell = {'A': 'yes', 'B': 'unsure', 'soft': None}
            else:
                m_b_cell = {'A': m_b, 'B': m_b, 'soft': 1.0 if m_b == 'yes' else 0.0}
            m_skip_cell = {'A': 'no', 'B': 'no', 'soft': 0.0}
            table.append({
                'doc': doc, 'section': 's0', 'sentence': i, 'area': area,
                'use': 'main', 'counts': True, 'top_up': [], 'fold': fold,
                'role': role_cell,
                'marks': {'flag_a': m_a_cell, 'flag_b': m_b_cell, 'rule_skip': m_skip_cell},
            })

    if include_top_up:
        doc = 'doc00'
        frame = ['extra topup kettle alpha', 'extra topup timber beta']
        sections.append({
            'doc': doc, 'section': 's_top', 'area': 'area0', 'use': 'top-up',
            'heading': 'Topup section',
            'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
        })
        table.append({
            'doc': doc, 'section': 's_top', 'sentence': 0, 'area': 'area0',
            'use': 'top-up', 'counts': False, 'top_up': ['alpha', 'flag_a'], 'fold': 0,
            'role': {'A': 'alpha', 'B': 'alpha', 'soft': {'alpha': 1.0}},
            'marks': {
                'flag_a': {'A': 'yes', 'B': 'yes', 'soft': 1.0},
                'flag_b': {'A': 'yes', 'B': 'yes', 'soft': 1.0},
                'rule_skip': {'A': 'no', 'B': 'no', 'soft': 0.0},
            },
        })
        if include_dropped_row:
            table.append({
                'doc': doc, 'section': 's_top', 'sentence': 1, 'area': 'area0',
                'use': 'top-up', 'counts': False, 'top_up': [], 'fold': 0,
                'role': {'A': 'beta', 'B': 'beta', 'soft': {'beta': 1.0}},
                'marks': {
                    'flag_a': {'A': 'no', 'B': 'no', 'soft': 0.0},
                    'flag_b': {'A': 'no', 'B': 'no', 'soft': 0.0},
                    'rule_skip': {'A': 'no', 'B': 'no', 'soft': 0.0},
                },
            })

    report = {'roles': roles, 'marks': marks}
    paths = {
        'table': root / 'table.jsonl',
        'sections': root / 'sections.jsonl',
        'report': root / 'report.json',
        'config': root / 'config.json',
    }
    _write_jsonl(paths['sections'], sections)
    _write_jsonl(paths['table'], table)
    _write_json(paths['report'], report)
    return paths


def invented_config(*, active=None, skip_marks=None, arms=None, top_up_in_train=True,
                    seeds=None, replacement_seeds=None, epochs=3, stall_threshold=0.95,
                    max_replacements=1, role_other_is_miss=True, min_train_floor=0.5,
                    bootstrap_draws=40, include_heading_and_para_marks=False):
    active = active if active is not None else ['role', 'flag_a', 'flag_b']
    skip_marks = skip_marks if skip_marks is not None else ['rule_skip']
    arms = arms if arms is not None else ['shared', *(f'only:{h}' for h in active)]
    seeds = seeds if seeds is not None else [101, 102]
    replacement_seeds = replacement_seeds if replacement_seeds is not None else [103]
    return {
        'encoder': {
            'kind': 'tiny',
            'vocab_size': 64,
            'hidden_size': 16,
            'num_layers': 1,
            'num_heads': 2,
            'precision': 'fp32',
        },
        'input': {
            'max_tokens': 128,
            'include_heading_and_para_marks': include_heading_and_para_marks,
        },
        'heads': {
            'active': active,
            'skip_marks': skip_marks,
            'loss_weights': {h: 1.0 for h in active},
        },
        'top_up_in_train': top_up_in_train,
        'arms': arms,
        'training': {
            'learning_rate': 1e-2,
            'epochs': epochs,
            'warmup_share': 0.2,
            'sections_per_update': 2,
            'weight_decay': 0.0,
            'betas': [0.9, 0.999],
            'epsilon': 1e-8,
            'clip_grad_norm': 1.0,
            'dropout': 0.0,
            'seeds': seeds,
            'replacement_seeds': replacement_seeds,
        },
        'stall': {
            h: {
                'epoch_share': 0.5,
                'threshold': stall_threshold,
                'max_replacements': max_replacements,
            }
            for h in active
        },
        'evaluation': {
            'role_other_is_miss': role_other_is_miss,
            'bars': {h: 0.4 for h in active},
            'margins': {h: 0.05 for h in active},
            'min_train_floor': min_train_floor,
            'bootstrap_draws': bootstrap_draws,
            'bootstrap_seed': 58001,
        },
    }


class FakeEngine:
    """Deterministic numpy stand-in for PyTorch Engine so all core logic runs in .venv with zero skips."""

    def __init__(self, plan, *, stall_seeds=None, nonfinite_seeds=None,
                 arm_accuracy=None, train_agreement_override=None):
        self.plan = plan
        self.stall_seeds = set(stall_seeds or ())        # (arm, fold, seed, head)
        self.nonfinite_seeds = set(nonfinite_seeds or ())  # (arm, fold, seed)
        self.arm_accuracy = arm_accuracy or {}           # (arm, head) -> prob of matching truth
        self.train_agreement_override = train_agreement_override or {}
        self.trained = []
        self.precision = '32-bit'
        self.card = None

    def fit(self, units, arm, active_heads, fold, seed, config):
        self.trained.append((arm, fold, seed))
        epochs = config['training']['epochs']
        if (arm, fold, seed) in self.nonfinite_seeds:
            return {'arm': arm, 'fold': fold, 'seed': seed, 'finite': False}, {
                'finite': False,
                'losses': {h: [0.5] for h in active_heads},
                'updates': 1,
                'peak_vram_mb': 0.0,
            }
        losses = {}
        for h in active_heads:
            base = self.plan.class_share_loss[fold][h]
            if (arm, fold, seed, h) in self.stall_seeds:
                losses[h] = [base * 1.02 for _ in range(epochs)]
            else:
                losses[h] = [base * (0.5 / (e + 1)) for e in range(epochs)]
        return {'arm': arm, 'fold': fold, 'seed': seed, 'finite': True}, {
            'finite': True,
            'losses': losses,
            'updates': epochs * max(1, len(units)),
            'peak_vram_mb': 0.0,
        }

    def save(self, model, path):
        Path(path).write_bytes(json.dumps(model, sort_keys=True).encode('utf-8'))

    def load(self, path):
        return json.loads(Path(path).read_bytes())

    def probabilities(self, model, units):
        arm, seed = model['arm'], model['seed']
        is_finite = model.get('finite', True)
        out = {}
        for h, classes in self.plan.head_classes.items():
            n_cls = len(classes)
            acc = self.arm_accuracy.get((arm, h), 0.9)
            unit_probs = []
            for u in units:
                rng = np.random.default_rng(seed * 1000 + u['section'] * 31 + len(h))
                n_s = u['span'][1] - u['span'][0]
                if not is_finite:
                    unit_probs.append(np.full((n_s, n_cls), np.nan, dtype=np.float64))
                    continue
                arr = np.full((n_s, n_cls), 0.05 / max(1, n_cls - 1), dtype=np.float64)
                for local_i, global_i in enumerate(range(*u['span'])):
                    t = self.plan.truth[h][global_i]
                    if t is None:
                        target_row = u['targets']['shared'][h][local_i]
                        idx = int(np.argmax(target_row)) if target_row.sum() > 0 else 0
                    else:
                        idx = classes.index(t)
                    if rng.random() > acc:
                        idx = (idx + 1) % n_cls
                    arr[local_i] = 0.05 / max(1, n_cls - 1)
                    arr[local_i, idx] = 0.95
                unit_probs.append(arr)
            out[h] = unit_probs
        return out


class PlanAndValidationTests(unittest.TestCase):
    def test_plan_pins_hashes_and_refuses_modified_inputs_or_code(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root)
            _write_json(paths['config'], invented_config())
            out = root / 'run'
            summary = mtm.plan(paths, out)
            self.assertIn('plan_sha256', summary)
            self.assertTrue((out / 'plan.json').is_file())
            with self.assertRaisesRegex(SystemExit, 'plan.json exists'):
                mtm.plan(paths, out)

            # Mutating config must cause later stages to refuse.
            cfg = json.loads(paths['config'].read_text(encoding='utf-8'))
            cfg['training']['epochs'] += 1
            _write_json(paths['config'], cfg)
            with self.assertRaisesRegex(SystemExit, 'changed'):
                mtm._planned(out)

            # Restore config; mutating table must refuse.
            cfg['training']['epochs'] -= 1
            _write_json(paths['config'], cfg)
            self.assertIsNotNone(mtm._planned(out))
            orig_table = paths['table'].read_text(encoding='utf-8')
            paths['table'].write_text(orig_table + '\n', encoding='utf-8')
            with self.assertRaisesRegex(SystemExit, 'changed'):
                mtm._planned(out)
            paths['table'].write_text(orig_table, encoding='utf-8')

            # Mutating sections must refuse.
            orig_sec = paths['sections'].read_text(encoding='utf-8')
            paths['sections'].write_text(orig_sec + '\n', encoding='utf-8')
            with self.assertRaisesRegex(SystemExit, 'changed'):
                mtm._planned(out)
            paths['sections'].write_text(orig_sec, encoding='utf-8')

            # Code hash mismatch must refuse.
            plan_data = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
            plan_data['code_sha256']['move_tagger_multi.py'] = '0' * 64
            _write_json(out / 'plan.json', plan_data)
            with self.assertRaisesRegex(SystemExit, 'code has changed'):
                mtm._planned(out)

    def test_document_in_two_folds_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root)
            _write_json(paths['config'], invented_config())
            rows = [json.loads(line) for line in paths['table'].read_text(encoding='utf-8').splitlines()]
            rows[1]['fold'] = 1  # doc00 now in both fold 0 and fold 1
            _write_jsonl(paths['table'], rows)
            with self.assertRaisesRegex(SystemExit, 'two folds'):
                mtm.plan(paths, root / 'run')

    def test_skip_marks_exclusion_and_overlap_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root)
            bad = invented_config(active=['role', 'flag_a', 'rule_skip'], skip_marks=['rule_skip'])
            _write_json(paths['config'], bad)
            with self.assertRaisesRegex(SystemExit, 'skip_marks'):
                mtm.plan(paths, root / 'run_bad')

            missing = invented_config(active=['role', 'flag_a'], skip_marks=['rule_skip'])
            _write_json(paths['config'], missing)
            with self.assertRaisesRegex(SystemExit, 'marks'):
                mtm.plan(paths, root / 'run_missing')

            good = invented_config(active=['role', 'flag_a', 'flag_b'], skip_marks=['rule_skip'])
            _write_json(paths['config'], good)
            summary = mtm.plan(paths, root / 'run_good')
            self.assertEqual(summary['active_heads'], ['role', 'flag_a', 'flag_b'])
            self.assertEqual(summary['skip_marks'], ['rule_skip'])

    def test_mark_pos_weights_validation_refuses_invalid_configs(self):
        report_marks = ['flag_a', 'flag_b', 'rule_skip']
        # Valid: omitted, None, {}, or positive finite numbers for active binary marks
        for valid_mpw in (None, {}, {'flag_a': 2.5}, {'flag_a': 1, 'flag_b': 0.5}):
            cfg = invented_config(active=['role', 'flag_a', 'flag_b'], skip_marks=['rule_skip'])
            if valid_mpw is not None:
                cfg['heads']['mark_pos_weights'] = valid_mpw
            else:
                cfg['heads']['mark_pos_weights'] = None
            mtm.check_config(cfg, report_marks)

        bad_cases = [
            ('non_dict_list', ['flag_a']),
            ('non_dict_float', 2.0),
            ('non_dict_str', 'flag_a'),
            ('non_dict_bool', True),
            ('role_key', {'role': 2.0}),
            ('skipped_mark_key', {'rule_skip': 2.0}),
            ('unknown_head_key', {'does_not_exist': 2.0}),
            ('bool_true_val', {'flag_a': True}),
            ('bool_false_val', {'flag_a': False}),
            ('zero_int_val', {'flag_a': 0}),
            ('zero_float_val', {'flag_a': 0.0}),
            ('negative_val', {'flag_a': -1.5}),
            ('nan_val', {'flag_a': float('nan')}),
            ('inf_val', {'flag_a': float('inf')}),
            ('neginf_val', {'flag_a': float('-inf')}),
            ('str_val', {'flag_a': '2.0'}),
            ('none_val', {'flag_a': None}),
        ]
        for label, bad_mpw in bad_cases:
            with self.subTest(case=label):
                cfg = invented_config(active=['role', 'flag_a', 'flag_b'], skip_marks=['rule_skip'])
                cfg['heads']['mark_pos_weights'] = bad_mpw
                with self.assertRaisesRegex(SystemExit, 'mark_pos_weights'):
                    mtm.check_config(cfg, report_marks)

    def test_class_share_loss_weighted_and_backward_compat(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
            # Make flag_a imbalanced (only 1 yes per 4 sentences) so weighting changes class_share_loss
            rows = [json.loads(line) for line in paths['table'].read_text(encoding='utf-8').splitlines()]
            for r in rows:
                if r['use'] == 'main':
                    is_yes = (r['sentence'] == 0)
                    r['marks']['flag_a'] = {
                        'A': 'yes' if is_yes else 'no',
                        'B': 'yes' if is_yes else 'no',
                        'soft': 1.0 if is_yes else 0.0,
                    }
            _write_jsonl(paths['table'], rows)

            # 1) Omitted vs None vs {} produce identical class_share_loss and plan snapshots (excluding config hash)
            cfg_base = invented_config()
            _write_json(paths['config'], cfg_base)
            plan_base = mtm.build_plan(paths)

            cfg_none = invented_config()
            cfg_none['heads']['mark_pos_weights'] = None
            _write_json(paths['config'], cfg_none)
            plan_none = mtm.build_plan(paths)

            cfg_empty = invented_config()
            cfg_empty['heads']['mark_pos_weights'] = {}
            _write_json(paths['config'], cfg_empty)
            plan_empty = mtm.build_plan(paths)

            self.assertEqual(plan_base.class_share_loss, plan_none.class_share_loss)
            self.assertEqual(plan_base.class_share_loss, plan_empty.class_share_loss)

            # 2) pos_weight=1.0 equals unweighted class_share_loss_of exactly
            fold0_train = [u for u in plan_base.units if u['fold'] != 0]
            csl_none = mtm.class_share_loss_of(fold0_train, 'flag_a', pos_weight=None)
            csl_one = mtm.class_share_loss_of(fold0_train, 'flag_a', pos_weight=1.0)
            self.assertEqual(csl_none, csl_one)

            # 3) pos_weight=3.0 matches closed-form weighted class-share loss and is stored in plan.json
            w = 3.0
            csl_w = mtm.class_share_loss_of(fold0_train, 'flag_a', pos_weight=w)
            pooled = np.concatenate([u['targets']['shared']['flag_a'] for u in fold0_train], axis=0).sum(axis=0)
            class_w = np.array([1.0, w], dtype=np.float64)
            w_pooled = pooled * class_w
            share = w_pooled / float(w_pooled.sum())
            log_share = np.log(share)
            expected_units = []
            for u in fold0_train:
                t = u['targets']['shared']['flag_a']
                has = t.sum(axis=1) > 0
                tw = t[has] * class_w
                expected_units.append(float(-(tw @ log_share).sum() / float(tw.sum())))
            self.assertAlmostEqual(csl_w, float(np.mean(expected_units)), places=12)
            self.assertNotAlmostEqual(csl_w, csl_none, places=4)

            cfg_w = invented_config()
            cfg_w['heads']['mark_pos_weights'] = {'flag_a': w}
            _write_json(paths['config'], cfg_w)
            out = root / 'run_weighted'
            mtm.plan(paths, out)
            plan_json = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
            self.assertAlmostEqual(plan_json['class_share_loss'][0]['flag_a'], round(csl_w, 6), places=6)
            # Unweighted heads remain identical
            self.assertEqual(plan_json['class_share_loss'][0]['role'], round(plan_base.class_share_loss[0]['role'], 6))
            self.assertEqual(plan_json['class_share_loss'][0]['flag_b'], round(plan_base.class_share_loss[0]['flag_b'], 6))


class MaskingTests(unittest.TestCase):
    def test_counts_false_top_up_and_null_masking(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, include_top_up=True, include_dropped_row=True, include_nulls=True)
            _write_json(paths['config'], invented_config(top_up_in_train=True))
            work = mtm.build_plan(paths)

            # Locate top-up section unit (last section)
            top_unit = work.units[-1]
            # Sentence 0 has use='top-up', counts=False, top_up=['alpha', 'flag_a']
            # -> active ONLY for 'role' and 'flag_a', NOT 'flag_b', and NEVER in eval truth
            self.assertAlmostEqual(float(top_unit['targets']['shared']['role'][0].sum()), 1.0)
            self.assertAlmostEqual(float(top_unit['targets']['shared']['flag_a'][0].sum()), 1.0)
            self.assertAlmostEqual(float(top_unit['targets']['shared']['flag_b'][0].sum()), 0.0)
            # Single-head-alone arm 'only:role' has role target, zero for marks
            self.assertAlmostEqual(float(top_unit['targets']['only:role']['role'][0].sum()), 1.0)
            self.assertAlmostEqual(float(top_unit['targets']['only:role']['flag_a'][0].sum()), 0.0)

            # Sentence 1 has counts=False and top_up=[] -> excluded from BOTH training and eval
            for h in work.active_heads:
                self.assertAlmostEqual(float(top_unit['targets']['shared'][h][1].sum()), 0.0)
                self.assertIsNone(work.truth[h][top_unit['span'][0] + 0])
                self.assertIsNone(work.truth[h][top_unit['span'][0] + 1])

            # Null targets in doc00 s0: sentence 3 has role.soft=None, sentence 2 has flag_b.soft=None
            first_unit = work.units[0]
            self.assertAlmostEqual(float(first_unit['targets']['shared']['role'][3].sum()), 0.0)
            self.assertIsNone(work.truth['role'][first_unit['span'][0] + 3])
            self.assertAlmostEqual(float(first_unit['targets']['shared']['flag_b'][2].sum()), 0.0)
            self.assertIsNone(work.truth['flag_b'][first_unit['span'][0] + 2])

            # With top_up_in_train=False, top-up-only section s_top is omitted from plan.units
            _write_json(paths['config'], invented_config(top_up_in_train=False))
            work_no_top = mtm.build_plan(paths)
            sec_names = {(s['doc'], s['section']) for s in work_no_top.sections}
            self.assertNotIn(('doc00', 's_top'), sec_names)
            self.assertEqual(len(work_no_top.units), 6)

    def test_dropped_only_section_omitted_from_plan_units(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=4, folds=2, include_top_up=False)
            # Append a section whose rows are ALL dropped (counts=False, top_up=[])
            secs = [json.loads(line) for line in paths['sections'].read_text(encoding='utf-8').splitlines()]
            secs.append({
                'doc': 'doc00', 'section': 's_drop', 'area': 'area0', 'use': 'main',
                'heading': 'Dropped only',
                'paragraphs': [{'text': 'Dropped one. Dropped two.', 'frame': ['Dropped one.', 'Dropped two.']}],
            })
            _write_jsonl(paths['sections'], secs)
            rows = [json.loads(line) for line in paths['table'].read_text(encoding='utf-8').splitlines()]
            for i in range(2):
                rows.append({
                    'doc': 'doc00', 'section': 's_drop', 'sentence': i, 'area': 'area0',
                    'use': 'main', 'counts': False, 'top_up': [], 'fold': 0,
                    'role': {'A': 'alpha', 'B': 'alpha', 'soft': {'alpha': 1.0}},
                    'marks': {
                        'flag_a': {'A': 'yes', 'B': 'yes', 'soft': 1.0},
                        'flag_b': {'A': 'no', 'B': 'no', 'soft': 0.0},
                        'rule_skip': {'A': 'no', 'B': 'no', 'soft': 0.0},
                    },
                })
            _write_jsonl(paths['table'], rows)
            _write_json(paths['config'], invented_config(top_up_in_train=True))
            work = mtm.build_plan(paths)
            sec_names = {(s['doc'], s['section']) for s in work.sections}
            self.assertNotIn(('doc00', 's_drop'), sec_names)
            self.assertEqual(len(work.sections), 4)

    def test_plainer_input_vs_heading_and_para_marks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=4, folds=2)
            _write_json(paths['config'], invented_config(include_heading_and_para_marks=False))
            plain = mtm.build_plan(paths)
            _write_json(paths['config'], invented_config(include_heading_and_para_marks=True))
            marked = mtm.build_plan(paths)
            # Marked input includes heading & paragraph boundary tokens so ids are strictly longer
            self.assertGreater(len(marked.units[0]['ids']), len(plain.units[0]['ids']))
            self.assertEqual(len(marked.units[0]['marks']), len(plain.units[0]['marks']))


class LifecycleAndReadTests(unittest.TestCase):
    def test_fit_stall_replacement_resume_predict_refusal_and_read(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
            cfg = invented_config(
                seeds=[101, 102], replacement_seeds=[103],
                epochs=4, stall_threshold=0.95, max_replacements=1,
                bootstrap_draws=50,
            )
            _write_json(paths['config'], cfg)
            out = root / 'run'
            mtm.plan(paths, out)

            # Predict before fit must refuse
            with self.assertRaisesRegex(SystemExit, 'absent|missing'):
                mtm.predict(out)

            plan_obj = mtm.build_plan(paths)
            # Plant a stall on ('shared', fold=0, seed=101, head='flag_a') only -> triggers seed 103
            engine = FakeEngine(
                plan_obj,
                stall_seeds={('shared', 0, 101, 'flag_a')},
                arm_accuracy={
                    ('shared', 'role'): 0.92,
                    ('only:role', 'role'): 0.92,
                    ('shared', 'flag_a'): 0.65,
                    ('only:flag_a', 'flag_a'): 0.95,
                    ('shared', 'flag_b'): 0.90,
                    ('only:flag_b', 'flag_b'): 0.90,
                },
            )
            # Fit fold 0 only first
            mtm.fit(out, folds=[0], engine=engine)
            self.assertIn(('shared', 0, 103), engine.trained)
            self.assertNotIn(('only:role', 0, 103), engine.trained)

            # Predict still refuses while fold 1 is missing
            with self.assertRaisesRegex(SystemExit, 'absent|missing'):
                mtm.predict(out, engine=engine)

            # Resumable fit over all folds must NOT retrain fold 0 models
            before_count = len(engine.trained)
            mtm.fit(out, folds=None, engine=engine)
            retrained_fold0 = [x for x in engine.trained[before_count:] if x[1] == 0]
            self.assertEqual(retrained_fold0, [])

            pred_summary = mtm.predict(out, engine=engine)
            self.assertTrue(pred_summary['complete'])
            self.assertEqual(pred_summary['short'], [])

            res = mtm.read(out)
            self.assertTrue((out / 'results.json').is_file())
            # Stalled count for ('shared', 'flag_a') must be 1, others 0
            self.assertEqual(res['stalled']['shared']['flag_a'], 1)
            self.assertEqual(res['stalled']['shared']['role'], 0)
            # Per-head metrics, CIs, D = shared - alone, and leave-one-place-out D_without_1..2
            for h in ('role', 'flag_a', 'flag_b'):
                head_res = res['heads'][h]
                self.assertIn('shared', head_res['arms'])
                self.assertIn(f'only:{h}', head_res['arms'])
                self.assertIn('D', head_res['interference'])
                self.assertIn('D_without_1', head_res['interference'])
                self.assertIn('D_without_2', head_res['interference'])
                self.assertEqual(len(head_res['interference']['D']['interval']), 2)
            # flag_a had lower shared accuracy than alone -> negative D
            self.assertLess(res['heads']['flag_a']['interference']['D']['figure'], 0.0)
            self.assertTrue(res['train_floor']['ok'])

    def test_min_train_floor_checks_alone_arms_and_zero_labelled_section_works(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
            # Make doc00's entire s0 have null role targets -> zero-labelled section for role
            rows = [json.loads(line) for line in paths['table'].read_text(encoding='utf-8').splitlines()]
            for r in rows:
                if r['doc'] == 'doc00' and r['section'] == 's0':
                    r['role'] = {'A': None, 'B': None, 'soft': None}
            _write_jsonl(paths['table'], rows)
            cfg = invented_config(
                seeds=[101, 102], replacement_seeds=[], max_replacements=0,
                min_train_floor=0.85, bootstrap_draws=30,
            )
            _write_json(paths['config'], cfg)
            out = root / 'run'
            mtm.plan(paths, out)
            plan_obj = mtm.build_plan(paths)
            # Shared arm low accuracy should NOT trigger train_floor failure; only:flag_a low accuracy MUST
            engine = FakeEngine(
                plan_obj,
                arm_accuracy={
                    ('shared', 'role'): 0.50,
                    ('only:role', 'role'): 0.95,
                    ('shared', 'flag_a'): 0.50,
                    ('only:flag_a', 'flag_a'): 0.40,
                    ('shared', 'flag_b'): 0.50,
                    ('only:flag_b', 'flag_b'): 0.95,
                },
            )
            mtm.fit(out, engine=engine)
            mtm.predict(out, engine=engine)
            res = mtm.read(out)
            self.assertFalse(res['train_floor']['ok'])
            failed_arms = {f['arm'] for f in res['train_floor']['failures']}
            self.assertEqual(failed_arms, {'only:flag_a'})

    def test_plan_refuses_output_inside_tracked_repo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=4, folds=2)
            _write_json(paths['config'], invented_config())
            bad_out = mtm.REPO / 'docs' / 'should_never_exist_mv58'
            with self.assertRaisesRegex(SystemExit, 'outside tracked'):
                mtm.plan(paths, bad_out)

    def test_short_fold_refused_no_nan_npz_or_bogus_kappa(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
            cfg = invented_config(
                seeds=[101, 102], replacement_seeds=[103],
                epochs=4, stall_threshold=0.95, max_replacements=1,
            )
            _write_json(paths['config'], cfg)
            out = root / 'run'
            mtm.plan(paths, out)
            plan_obj = mtm.build_plan(paths)
            # Stall ALL 3 seeds for ('shared', fold=0, 'flag_a') -> short fold
            engine = FakeEngine(
                plan_obj,
                stall_seeds={
                    ('shared', 0, 101, 'flag_a'),
                    ('shared', 0, 102, 'flag_a'),
                    ('shared', 0, 103, 'flag_a'),
                },
            )
            mtm.fit(out, engine=engine)
            pred = mtm.predict(out, engine=engine)
            self.assertFalse(pred['complete'])
            self.assertTrue(pred['short'])
            self.assertIsNone(pred['predictions_sha256'])
            self.assertFalse((out / 'predictions.npz').exists())

            res = mtm.read(out)
            self.assertFalse(res['complete'])
            self.assertIsNone(res['heads'])
            self.assertIsNone(res['predictions_sha256'])
            self.assertTrue(res['short'])
            self.assertEqual(res['stalled']['shared']['flag_a'], 3)

    def test_nonfinite_model_reported_and_refused_across_all_arms(self):
        for bad_arm in ('shared', 'only:flag_a'):
            with self.subTest(bad_arm=bad_arm), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
                cfg = invented_config(
                    seeds=[101, 102], replacement_seeds=[103],
                    epochs=4, stall_threshold=0.95, max_replacements=1,
                )
                _write_json(paths['config'], cfg)
                out = root / 'run'
                mtm.plan(paths, out)
                plan_obj = mtm.build_plan(paths)
                engine = FakeEngine(plan_obj, nonfinite_seeds={(bad_arm, 0, 101)})
                mtm.fit(out, engine=engine)
                pred = mtm.predict(out, engine=engine)
                self.assertFalse(pred['complete'])
                self.assertFalse((out / 'predictions.npz').exists())
                self.assertTrue(any(x['arm'] == bad_arm and x['fold'] == 0 and x['seed'] == 101
                                    for x in pred['nonfinite']))
                res = mtm.read(out)
                self.assertFalse(res['complete'])
                self.assertIsNone(res['heads'])
                self.assertTrue(any(x['arm'] == bad_arm and x['fold'] == 0 and x['seed'] == 101
                                    for x in res['nonfinite']))

    def test_already_satisfied_head_stall_count_not_inflated(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
            cfg = invented_config(
                seeds=[101, 102], replacement_seeds=[103],
                epochs=4, stall_threshold=0.95, max_replacements=1,
            )
            _write_json(paths['config'], cfg)
            out = root / 'run'
            mtm.plan(paths, out)
            plan_obj = mtm.build_plan(paths)
            # flag_a stalls on 101 (triggering 103); role already succeeded on 101 & 102,
            # so role stalling on 103 MUST NOT inflate role's stalled count.
            engine = FakeEngine(
                plan_obj,
                stall_seeds={('shared', 0, 101, 'flag_a'), ('shared', 0, 103, 'role')},
            )
            mtm.fit(out, engine=engine)
            pred = mtm.predict(out, engine=engine)
            self.assertTrue(pred['complete'])
            res = mtm.read(out)
            self.assertTrue(res['complete'])
            self.assertEqual(res['stalled']['shared']['flag_a'], 1)
            self.assertEqual(res['stalled']['shared']['role'], 0)

    def test_stale_or_nonfinite_predictions_refused_by_read(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=6, folds=2, sents_per_sec=4)
            cfg = invented_config(seeds=[101, 102], replacement_seeds=[], max_replacements=0)
            _write_json(paths['config'], cfg)
            out = root / 'run'
            mtm.plan(paths, out)
            engine = FakeEngine(mtm.build_plan(paths))
            mtm.fit(out, engine=engine)
            mtm.predict(out, engine=engine)
            self.assertTrue(mtm.read(out)['complete'])

            # 1) Simulate a re-fitted model with changed weights_sha256 -> stale predictions.npz refused
            stem = mtm._model_stem('shared', 101)
            meta_p = out / 'fold-0' / f'{stem}.json'
            orig_meta = json.loads(meta_p.read_text(encoding='utf-8'))
            mut_meta = dict(orig_meta, weights_sha256='f' * 64)
            _write_json(meta_p, mut_meta)
            with self.assertRaisesRegex(SystemExit, 'selected_models'):
                mtm.read(out)
            _write_json(meta_p, orig_meta)

            # 2) predictions.json with complete=False when folds are non-short -> refused
            pred_p = out / 'predictions.json'
            orig_pred = json.loads(pred_p.read_text(encoding='utf-8'))
            _write_json(pred_p, dict(orig_pred, complete=False))
            with self.assertRaisesRegex(SystemExit, 'not complete'):
                mtm.read(out)
            _write_json(pred_p, orig_pred)

            # 3) predictions.npz containing NaN even with matching sha256 -> refused
            npz_p = out / 'predictions.npz'
            with np.load(npz_p) as npz:
                arrays = {k: npz[k].copy() for k in npz.files}
            arrays['shared__role'][0, 0, 0] = np.nan
            np.savez(npz_p, **arrays)
            _write_json(pred_p, dict(orig_pred, predictions_sha256=mtm._sha256_file(npz_p)))
            with self.assertRaisesRegex(SystemExit, 'non-finite'):
                mtm.read(out)

    def test_model_stem_sanitization_and_zero_class_share_loss_guard(self):
        s_colon = mtm._model_stem('only:a:b', 1)
        s_under = mtm._model_stem('only:a_b', 1)
        s_slash = mtm._model_stem('only:a/b', 1)
        self.assertNotEqual(s_colon, s_under)
        self.assertNotIn(':', s_colon)
        self.assertNotIn('/', s_slash)
        self.assertFalse(mtm.is_stalled(
            [0.0], True, 0.0, 2, {'epoch_share': 0.5, 'threshold': 0.95, 'max_replacements': 1},
        ))


class ClosedLabellingIntegrationTests(unittest.TestCase):
    def test_mv57_closed_labelling_output_feeds_move_tagger_multi_end_to_end(self):
        """Run MV-57 closed_labelling on invented data via loopback and feed its outputs straight to MV-58."""
        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get('Content-Length', 0))
                body = json.loads(self.rfile.read(length))
                prompt = body['messages'][-1]['content']
                said = re.findall(r'SENTENCE: (.*)', prompt)
                is_mark = 'Question:' in prompt
                lines = []
                for i, _ in enumerate(said, 1):
                    if is_mark:
                        ans = 'yes' if i % 2 == 1 else 'no'
                    else:
                        ans = 'claim' if i % 2 == 1 else 'evidence'
                    lines.append(f'{i}: {ans}')
                resp = {
                    'model': body.get('model', 'fake'),
                    'choices': [{'finish_reason': 'stop', 'message': {'content': '\n'.join(lines)}}],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 10},
                }
                raw = json.dumps(resp).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scheme = {
                'other': 'Anything outside the named roles.',
                'examples_line': True,
                'roles': [
                    {
                        'name': 'claim', 'definition': 'States a claim.', 'test': 'Is it a claim?',
                        'examples': [
                            {'text': 'Example claim one.', 'doc': 'ex0', 'section': 'ex_s0'},
                            {'text': 'Example claim two.', 'doc': 'ex1', 'section': 'ex_s0'},
                        ],
                    },
                    {
                        'name': 'evidence', 'definition': 'Gives evidence.', 'test': 'Is it evidence?',
                        'examples': [
                            {'text': 'Example evidence one.', 'doc': 'ex0', 'section': 'ex_s1'},
                            {'text': 'Example evidence two.', 'doc': 'ex1', 'section': 'ex_s1'},
                        ],
                    },
                ],
                'marks': [
                    {
                        'name': 'hedged', 'definition': 'Contains hedging.', 'test': 'Is it hedged?',
                        'no': 'Direct statement.', 'yes_line': True,
                        'examples': [
                            {'text': 'It may hold.', 'doc': 'ex0', 'section': 'ex_s2'},
                            {'text': 'It could hold.', 'doc': 'ex1', 'section': 'ex_s2'},
                        ],
                    },
                ],
            }
            sections = []
            for d in range(4):
                frame = [f'Sentence zero of doc {d}.', f'Sentence one of doc {d}.',
                         f'Sentence two of doc {d}.', f'Sentence three of doc {d}.']
                sections.append({
                    'doc': f'd{d}', 'section': 's0', 'area': f'a{d % 2}', 'use': 'main',
                    'heading': f'Sec {d}',
                    'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
                })
            server = socketserver.TCPServer(('127.0.0.1', 0), _Handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                cl_cfg = {
                    'readers': [
                        {
                            'provider': 'loopback', 'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': 'reader-a', 'timeout': 10, 'max_tokens': 128,
                            'roles_a_request': 4, 'marks_a_request': 4, 'tokens_per_byte': 0.5,
                            'price': None, 'cap_usd': None,
                        },
                        {
                            'provider': 'loopback', 'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': 'reader-b', 'timeout': 10, 'max_tokens': 128,
                            'roles_a_request': 4, 'marks_a_request': 4, 'tokens_per_byte': 0.5,
                            'price': None, 'cap_usd': None,
                        },
                    ],
                    'gates': {
                        'kappa': {'least': 0.5},
                        'soft': {'most_without': 0.2},
                        'relabel': {'share': 0.25, 'least': 0.5, 'seed': 1},
                        'examples': {'least': 2, 'documents': 2, 'areas': 2, 'seed': 2},
                        'folds': {'number': 2, 'seed': 3},
                        'audit': {'number': 2, 'seed': 4},
                    },
                }
                scheme_p, cl_cfg_p, sec_p = root / 'scheme.json', root / 'cl_config.json', root / 'sections.jsonl'
                _write_json(scheme_p, scheme)
                _write_json(cl_cfg_p, cl_cfg)
                _write_jsonl(sec_p, sections)
                cl_out = root / 'mv57_out'
                cl.plan({'scheme': scheme_p, 'config': cl_cfg_p, 'sections': sec_p}, cl_out)
                cl.label(cl_out, 'A')
                cl.label(cl_out, 'B')
                cl.report(cl_out)
            finally:
                server.shutdown()
                server.server_close()

            # Feed MV-57's exact table.jsonl + sections.jsonl + report.json into MV-58!
            mtm_cfg_p = root / 'mtm_config.json'
            _write_json(mtm_cfg_p, invented_config(
                active=['role', 'hedged'], skip_marks=[], seeds=[201, 202], replacement_seeds=[],
                max_replacements=0, bootstrap_draws=30,
            ))
            mtm_files = {
                'table': cl_out / 'table.jsonl',
                'sections': sec_p,
                'report': cl_out / 'report.json',
                'config': mtm_cfg_p,
            }
            mtm_out = root / 'mv58_out'
            mtm.plan(mtm_files, mtm_out)
            engine = FakeEngine(mtm.build_plan(mtm_files))
            mtm.fit(mtm_out, engine=engine)
            mtm.predict(mtm_out, engine=engine)
            res = mtm.read(mtm_out)
            self.assertIn('role', res['heads'])
            self.assertIn('hedged', res['heads'])
            self.assertEqual(res['heads']['role']['arms']['shared']['sentences'], 16)


@unittest.skipUnless(HAS_TORCH, 'PyTorch is installed in /work/embed-write-train/venv/bin/python')
class TorchTinyEncoderTests(unittest.TestCase):
    def test_only_arm_uses_unit_loss_weight_parity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = invented_dataset(root, docs=4, folds=2, sents_per_sec=4)
            results = []
            for role_w in (1.0, 10.0):
                cfg = invented_config(
                    active=['role', 'flag_a', 'flag_b'], skip_marks=['rule_skip'],
                    arms=['only:role'], seeds=[401], replacement_seeds=[],
                    epochs=2, max_replacements=0,
                )
                cfg['heads']['loss_weights'] = {'role': role_w, 'flag_a': 1.0, 'flag_b': 1.0}
                cfg['training']['clip_grad_norm'] = 0.05
                _write_json(paths['config'], cfg)
                out = root / f'run_w_{int(role_w)}'
                mtm.plan(paths, out)
                mtm.fit(out, folds=[0], arms=['only:role'], device='cpu')
                stem = mtm._model_stem('only:role', 401)
                meta = json.loads((out / 'fold-0' / f'{stem}.json').read_text(encoding='utf-8'))
                results.append(meta)
            self.assertEqual(results[0]['weights_sha256'], results[1]['weights_sha256'])
            self.assertEqual(results[0]['losses'], results[1]['losses'])

    def test_tiny_encoder_end_to_end_and_interference_reporting(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Linearly separable 'role' and 'clean_mark' alongside random 'noisy_mark' under unit weights:
            # verifies real PyTorch TinyEncoder end-to-end plan/fit/predict/read, high kappa on separable
            # heads vs low kappa on noise, finite D and leave-one-place-out checks, and safetensors storage.
            roles = ['alpha', 'beta', 'other']
            marks = ['clean_mark', 'noisy_mark']
            rng = np.random.default_rng(77)
            sections, table = [], []
            for d in range(8):
                doc, fold = f'doc{d:02d}', d % 2
                frame = []
                for i in range(4):
                    is_alpha = (i % 2 == 0)
                    tok = 'kettle kettle warm' if is_alpha else 'timber timber cold'
                    frame.append(f'{tok} s{i}')
                sections.append({
                    'doc': doc, 'section': 's0', 'area': f'a{d % 2}', 'use': 'main',
                    'heading': f'H{d}',
                    'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
                })
                for i in range(4):
                    r = 'alpha' if i % 2 == 0 else 'beta'
                    m_clean = 'yes' if i % 2 == 0 else 'no'
                    m_noisy = 'yes' if rng.random() < 0.5 else 'no'
                    table.append({
                        'doc': doc, 'section': 's0', 'sentence': i, 'area': f'a{d % 2}',
                        'use': 'main', 'counts': True, 'top_up': [], 'fold': fold,
                        'role': {'A': r, 'B': r, 'soft': {r: 1.0}},
                        'marks': {
                            'clean_mark': {'A': m_clean, 'B': m_clean, 'soft': 1.0 if m_clean == 'yes' else 0.0},
                            'noisy_mark': {'A': m_noisy, 'B': m_noisy, 'soft': 1.0 if m_noisy == 'yes' else 0.0},
                        },
                    })
            paths = {
                'table': root / 'table.jsonl',
                'sections': root / 'sections.jsonl',
                'report': root / 'report.json',
                'config': root / 'config.json',
            }
            _write_jsonl(paths['sections'], sections)
            _write_jsonl(paths['table'], table)
            _write_json(paths['report'], {'roles': roles, 'marks': marks})
            cfg = invented_config(
                active=['role', 'clean_mark', 'noisy_mark'],
                skip_marks=[],
                arms=['shared', 'only:role', 'only:clean_mark', 'only:noisy_mark'],
                seeds=[301, 302],
                replacement_seeds=[303],
                epochs=8,
                stall_threshold=0.99,
                max_replacements=1,
                min_train_floor=0.4,
                bootstrap_draws=30,
            )
            cfg['heads']['loss_weights'] = {'role': 1.0, 'clean_mark': 1.0, 'noisy_mark': 1.0}
            _write_json(paths['config'], cfg)

            out = root / 'torch_run'
            mtm.plan(paths, out)
            mtm.fit(out, device='cpu')
            pred = mtm.predict(out, device='cpu')
            self.assertTrue(pred['complete'])
            self.assertEqual(pred['short'], [])
            self.assertEqual(pred['nonfinite'], [])
            res = mtm.read(out)
            self.assertTrue(res['complete'])
            # Separable heads trained alone achieve high held-out kappa; noise stays lower; D and LOPO are finite
            self.assertGreater(res['heads']['role']['arms']['only:role']['figure'], 0.8)
            self.assertGreater(res['heads']['clean_mark']['arms']['only:clean_mark']['figure'], 0.8)
            self.assertGreater(
                res['heads']['role']['arms']['only:role']['figure'],
                res['heads']['noisy_mark']['arms']['only:noisy_mark']['figure'],
            )
            self.assertIsNotNone(res['heads']['role']['interference']['D']['figure'])
            self.assertIn('D_without_1', res['heads']['role']['interference'])
            # Verify safetensors weights exist on disk
            st_files = list(out.glob('fold-*/*.safetensors'))
            self.assertGreaterEqual(len(st_files), 16)

    def test_weighted_loss_exactness_gradients_and_stall_baseline_parity(self):
        import torch

        logits = torch.tensor(
            [[1.2, -0.4], [-0.3, 0.9], [0.5, 0.5], [2.0, -1.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        # Mix of hard, soft, and masked (all-zero) binary targets; col 0 = 'no', col 1 = 'yes'
        target = torch.tensor(
            [[1.0, 0.0], [0.25, 0.75], [0.0, 0.0], [0.0, 1.0]],
            dtype=torch.float64,
        )

        # 1) pos_weight=None and pos_weight=1.0 match to <= 1e-12
        loss_none = mtm.TorchEngine._loss_of(logits, target)
        loss_one = mtm.TorchEngine._loss_of(logits, target, pos_weight=1.0)
        self.assertLessEqual(abs(float(loss_none.item()) - float(loss_one.item())), 1e-12)

        # 2) Exact match against closed-form formula on soft + hard targets with masked row
        w = 4.0
        loss_w = mtm.TorchEngine._loss_of(logits, target, pos_weight=w)
        log_p = torch.log_softmax(logits.detach(), dim=1).numpy()
        t_np = target.numpy()
        has = t_np.sum(axis=1) > 0
        wt = t_np[has] * np.array([1.0, w], dtype=np.float64)
        expected = float(-(wt * log_p[has]).sum() / wt.sum())
        self.assertLessEqual(abs(float(loss_w.item()) - expected), 1e-12)

        # 3) Finite non-zero gradients
        loss_w.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertGreater(float(logits.grad.abs().sum().item()), 0.0)

        # 4) Missed positive ('yes') incurs strictly higher loss than missed negative ('no') when w > 1.0
        # Pair of sentences: one 'no', one 'yes'; symmetric confident wrong prediction on one vs the other
        t_pair = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
        logits_miss_pos = torch.tensor([[2.0, -2.0], [2.0, -2.0]], dtype=torch.float64)  # right on 'no', wrong on 'yes'
        logits_miss_neg = torch.tensor([[-2.0, 2.0], [-2.0, 2.0]], dtype=torch.float64)  # wrong on 'no', right on 'yes'
        l_miss_pos = float(mtm.TorchEngine._loss_of(logits_miss_pos, t_pair, pos_weight=3.0).item())
        l_miss_neg = float(mtm.TorchEngine._loss_of(logits_miss_neg, t_pair, pos_weight=3.0).item())
        self.assertGreater(l_miss_pos, l_miss_neg)

        # 5) Non-binary head shape with pos_weight != 1.0 raises ValueError
        logits_3 = torch.zeros((2, 3), dtype=torch.float64)
        target_3 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            mtm.TorchEngine._loss_of(logits_3, target_3, pos_weight=2.0)

        # 6) class_share_loss_of(units, head, pos_weight=w) matches exact mean of _loss_of under optimal constant logits
        units = [
            {'targets': {'shared': {'rare': np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 0.0]], dtype=np.float64)}}},
            {'targets': {'shared': {'rare': np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64)}}},
        ]
        csl = mtm.class_share_loss_of(units, 'rare', pos_weight=w)
        pooled = np.concatenate([u['targets']['shared']['rare'] for u in units], axis=0).sum(axis=0)
        w_pooled = pooled * np.array([1.0, w], dtype=np.float64)
        const_logit = np.log(w_pooled / w_pooled.sum())
        torch_unit_losses = []
        for u in units:
            t_u = torch.tensor(u['targets']['shared']['rare'], dtype=torch.float64)
            z_u = torch.tensor(np.broadcast_to(const_logit, t_u.shape).copy(), dtype=torch.float64)
            torch_unit_losses.append(float(mtm.TorchEngine._loss_of(z_u, t_u, pos_weight=w).item()))
        self.assertLessEqual(abs(csl - float(np.mean(torch_unit_losses))), 1e-12)

    def test_tiny_encoder_fit_predict_with_mark_pos_weights_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            roles = ['alpha', 'beta', 'other']
            marks = ['rare_mark', 'common_mark']
            sections, table = [], []
            for d in range(6):
                doc, fold = f'doc{d:02d}', d % 2
                frame = [
                    f'rare signal kettle w{d}_0',
                    f'timber bench plain w{d}_1',
                    f'lantern glass plain w{d}_2',
                    f'water leaf plain w{d}_3',
                ]
                sections.append({
                    'doc': doc, 'section': 's0', 'area': f'a{d % 2}', 'use': 'main',
                    'heading': f'H{d}',
                    'paragraphs': [{'text': ' '.join(frame), 'frame': frame}],
                })
                for i in range(4):
                    r = 'alpha' if i % 2 == 0 else 'beta'
                    m_rare = 'yes' if (i == 0 and d < 4) else 'no'
                    m_common = 'yes' if i % 2 == 0 else 'no'
                    table.append({
                        'doc': doc, 'section': 's0', 'sentence': i, 'area': f'a{d % 2}',
                        'use': 'main', 'counts': True, 'top_up': [], 'fold': fold,
                        'role': {'A': r, 'B': r, 'soft': {r: 1.0}},
                        'marks': {
                            'rare_mark': {'A': m_rare, 'B': m_rare, 'soft': 1.0 if m_rare == 'yes' else 0.0},
                            'common_mark': {'A': m_common, 'B': m_common, 'soft': 1.0 if m_common == 'yes' else 0.0},
                        },
                    })
            paths = {
                'table': root / 'table.jsonl',
                'sections': root / 'sections.jsonl',
                'report': root / 'report.json',
                'config': root / 'config.json',
            }
            _write_jsonl(paths['sections'], sections)
            _write_jsonl(paths['table'], table)
            _write_json(paths['report'], {'roles': roles, 'marks': marks})
            cfg = invented_config(
                active=['role', 'rare_mark', 'common_mark'],
                skip_marks=[],
                arms=['shared', 'only:rare_mark'],
                seeds=[501],
                replacement_seeds=[],
                epochs=4,
                stall_threshold=1.0,
                max_replacements=0,
                min_train_floor=0.0,
                bootstrap_draws=20,
            )
            _write_json(paths['config'], cfg)
            out_base = root / 'torch_base_run'
            mtm.plan(paths, out_base)
            mtm.fit(out_base, folds=[0], device='cpu')

            cfg['heads']['mark_pos_weights'] = {'rare_mark': 4.0}
            _write_json(paths['config'], cfg)

            out = root / 'torch_mpw_run'
            mtm.plan(paths, out)
            mtm.fit(out, device='cpu')
            pred = mtm.predict(out, device='cpu')
            self.assertTrue(pred['complete'])
            self.assertEqual(pred['short'], [])
            self.assertEqual(pred['nonfinite'], [])
            res = mtm.read(out)
            self.assertTrue(res['complete'])
            for arm in ('shared', 'only:rare_mark'):
                stem = mtm._model_stem(arm, 501)
                meta = json.loads((out / 'fold-0' / f'{stem}.json').read_text(encoding='utf-8'))
                base_meta = json.loads((out_base / 'fold-0' / f'{stem}.json').read_text(encoding='utf-8'))
                self.assertTrue(meta['finite'])
                self.assertTrue(all(np.isfinite(meta['losses']['rare_mark'])))
                self.assertNotEqual(meta['weights_sha256'], base_meta['weights_sha256'])
                self.assertNotEqual(meta['losses']['rare_mark'], base_meta['losses']['rare_mark'])


if __name__ == '__main__':
    unittest.main()
