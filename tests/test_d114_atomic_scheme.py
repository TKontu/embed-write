"""Offline unit tests for experiments.d114_atomic_scheme (MV-71 Step 1, D-114)."""
from __future__ import annotations

import copy
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from unittest import mock

from experiments import closed_labelling as cl
from experiments import d112_v3_scheme as v3
from experiments import d114_atomic_scheme as exp


EXPECTED_ATOMIC_ROLES = [
    'recommend',
    'propose',
    'state_limitation',
    'state_caveat',
    'compare',
    'define',
    'classify',
    'describe_method',
    'report_finding',
    'explain_cause',
    'orient_document',
    'provide_background',
]

EXPECTED_ATOMIC_MARKS = [
    'hedged',
    'epistemic_certainty',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative',
    'scope_bounded',
    'flags_limitation',
    'causal',
    'signposting',
]

EXPECTED_V3_ROLES = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
]

EXPECTED_V3_MARKS = [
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


def _make_synthetic_mv67_fixture(root: Path, *, n_docs: int = 14, sents_per_doc: int = 4):
    """Create synthetic mv67-r313 and mv33-r313 fixtures with zero private corpus text."""
    moves = root / 'moves'
    mv67_dir = moves / 'mv67-r313'
    mv67_run = mv67_dir / 'run'
    mv33_dir = moves / 'mv33-r313'
    mv67_run.mkdir(parents=True)
    mv33_dir.mkdir(parents=True)

    mv33 = {
        'sections': [
            {'key': ['PRIVATE_MV33_DOC_01', 'sec_0'], 'sentences': 10},
            {'key': ['PRIVATE_MV33_DOC_02', 'sec_0'], 'sentences': 10},
        ]
    }
    (mv33_dir / 'freeze.json').write_text(json.dumps(mv33), encoding='utf-8')

    section_lines = []
    mv67_table_lines = []
    for d_idx in range(n_docs):
        doc_id = f'PRIVDOC_{d_idx:02d}'
        sec_id = f'sec_{d_idx:02d}'
        area = f'area-{d_idx % 5 + 1}'
        sents = [
            (
                f'Privatefixture alpha beta gamma delta epsilon zeta {d_idx} '
                f'item {s_idx} uniqueclause.'
            )
            for s_idx in range(sents_per_doc)
        ]
        row = {
            'doc': doc_id,
            'section': sec_id,
            'area': area,
            'use': 'main',
            'heading': f'Private Heading {d_idx}',
            'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            'stretch': [0, sents_per_doc],
        }
        section_lines.append(json.dumps(row))

        for s_idx in range(sents_per_doc):
            # Baseline MV-67 v3 table: A=c0.gemma-26b, B=c2.qwen3.8-27b-hq
            # Inject disagreements on define_or_classify & provide_background_or_context
            if s_idx == 0:
                r_a, r_b = 'propose_or_recommend', 'propose_or_recommend'
            elif s_idx == 1:
                r_a, r_b = 'provide_background_or_context', 'define_or_classify'
            elif s_idx == 2:
                r_a, r_b = 'report_finding_or_observation', 'report_finding_or_observation'
            else:
                r_a, r_b = 'provide_background_or_context', 'report_finding_or_observation'

            marks_obj = {}
            for m_name in EXPECTED_V3_MARKS:
                if m_name == 'scope_or_limitation':
                    ma, mb = ('yes', 'no') if (d_idx + s_idx) % 2 == 0 else ('no', 'no')
                elif m_name == 'boosted':
                    ma, mb = ('yes', 'no') if s_idx == 2 else ('no', 'no')
                elif m_name == 'quantified':
                    ma, mb = ('yes', 'yes') if s_idx in (0, 2) else ('no', 'no')
                else:
                    ma, mb = ('yes', 'yes') if s_idx == 0 else ('no', 'no')
                marks_obj[m_name] = {'A': ma, 'B': mb, 'soft': cl.soft_mark(ma, mb)}

            mv67_table_lines.append(
                json.dumps(
                    {
                        'doc': doc_id,
                        'section': sec_id,
                        'sentence': s_idx,
                        'area': area,
                        'role': {'A': r_a, 'B': r_b, 'soft': cl.soft_role(r_a, r_b)},
                        'marks': marks_obj,
                    }
                )
            )

    v3_scheme = v3.build_v3_scheme()
    scheme_bytes = (json.dumps(v3_scheme, indent=2) + '\n').encode('utf-8')
    sections_bytes = ('\n'.join(section_lines) + '\n').encode('utf-8')
    table_bytes = ('\n'.join(mv67_table_lines) + '\n').encode('utf-8')

    (mv67_dir / 'scheme.json').write_bytes(scheme_bytes)
    (mv67_dir / 'sections.jsonl').write_bytes(sections_bytes)
    (mv67_run / 'table.jsonl').write_bytes(table_bytes)

    sections_sha = hashlib.sha256(sections_bytes).hexdigest()
    scheme_sha = hashlib.sha256(scheme_bytes).hexdigest()
    table_sha = hashlib.sha256(table_bytes).hexdigest()

    mv67_freeze = {
        'row': 'MV-67-step1',
        'sha256': {
            'scheme.json': scheme_sha,
            'sections.jsonl': sections_sha,
        },
        'readers': {
            'A': {'model': 'c0.gemma-26b', 'card': 'c0', 'provider': 'local'},
            'B': {'model': 'c2.qwen3.8-27b-hq', 'card': 'c2', 'provider': 'local'},
        },
        'population': {
            'main': {
                'sections': n_docs,
                'stretches': n_docs,
                'sentences': n_docs * sents_per_doc,
                'documents': n_docs,
                'areas': 5,
            },
            'top-up': {'sections': 0, 'stretches': 0, 'sentences': 0, 'documents': 0, 'areas': 0},
        },
    }
    (mv67_dir / 'freeze.json').write_text(json.dumps(mv67_freeze, indent=2) + '\n', encoding='utf-8')

    mv67_report = {
        'row': 'MV-67-step2',
        'table_sha256': table_sha,
        'overall_role_kappa': {'kappa': 0.6126, 'kappa_ci_95': [0.5416, 0.6803], 'n_both': n_docs * sents_per_doc},
        'outside': {'mean_share': 0.0381, 'mean_ci_95': [0.0183, 0.0687]},
        'roles_passing_kappa': 6,
        'marks_passing_kappa': 7,
    }
    (mv67_run / 'report.json').write_text(json.dumps(mv67_report, indent=2) + '\n', encoding='utf-8')
    return moves, sections_sha, table_sha


class TestD114AtomicScheme(unittest.TestCase):
    def test_atomic_taxonomy_zero_or_mandatory_splits_and_explicit_boosted_replacement(self):
        scheme = exp.build_atomic_scheme()
        checked = cl.check_scheme(scheme)
        self.assertIs(checked, scheme)

        role_names = [r['name'] for r in scheme['roles']]
        mark_names = [m['name'] for m in scheme['marks']]
        self.assertEqual(role_names, EXPECTED_ATOMIC_ROLES)
        self.assertEqual(mark_names, EXPECTED_ATOMIC_MARKS)

        # Strict D-114 invariant: ZERO `_or_` anywhere in any atomic role or mark identifier
        or_token_re = re.compile(r'(^|_)or(_|$)')
        for name in role_names + mark_names:
            self.assertNotIn('_or_', name, f'compound _or_ forbidden in atomic id {name!r}')
            self.assertIsNone(or_token_re.search(name), f'or token forbidden in atomic id {name!r}')

        # Mandatory D-114 splits
        for split_role in (
            'define',
            'classify',
            'propose',
            'recommend',
            'state_limitation',
            'state_caveat',
            'orient_document',
            'provide_background',
        ):
            self.assertIn(split_role, role_names)

        for split_mark in ('scope_bounded', 'flags_limitation'):
            self.assertIn(split_mark, mark_names)

        # Vague/directionless `boosted` replaced by explicit `epistemic_certainty`
        self.assertNotIn('boosted', mark_names)
        self.assertIn('epistemic_certainty', mark_names)

        valid_role_targets = set(role_names) | {'other'}
        valid_mark_targets = set(mark_names)

        for kind, valid_targets in (('roles', valid_role_targets), ('marks', valid_mark_targets)):
            for cat in scheme[kind]:
                self.assertTrue(cat['definition'].strip(), f"{kind}:{cat['name']} missing definition")
                self.assertTrue(cat['test'].strip(), f"{kind}:{cat['name']} missing test")
                self.assertEqual(len(cat['examples']), 3, f"{kind}:{cat['name']} needs 3 synthetic examples")
                self.assertIn(len(cat.get('near_misses', [])), (2, 3))
                self.assertGreaterEqual(len(cat.get('contrastive_boundaries', [])), 1)
                self.assertIn('singular_example', cat)
                self.assertEqual(cat['singular_example']['doc'], 'synthetic-d114-v1')
                self.assertEqual(cat['singular_example']['text'], cat['examples'][0]['text'])
                for ex in cat['examples']:
                    self.assertEqual(ex['doc'], 'synthetic-d114-v1')
                for cb in cat['contrastive_boundaries']:
                    self.assertIn(
                        cb['against'],
                        valid_targets,
                        f"{kind}:{cat['name']} references non-atomic neighbor {cb['against']!r}",
                    )
                    self.assertNotEqual(cb['against'], cat['name'])

        # Mutual contrastive boundaries for every split pair and epistemic_certainty vs evaluative/hedged
        roles_by_name = {r['name']: r for r in scheme['roles']}
        for left, right in (
            ('propose', 'recommend'),
            ('define', 'classify'),
            ('state_limitation', 'state_caveat'),
            ('orient_document', 'provide_background'),
        ):
            self.assertIn(right, {b['against'] for b in roles_by_name[left]['contrastive_boundaries']})
            self.assertIn(left, {b['against'] for b in roles_by_name[right]['contrastive_boundaries']})

        marks_by_name = {m['name']: m for m in scheme['marks']}
        ec_against = {b['against'] for b in marks_by_name['epistemic_certainty']['contrastive_boundaries']}
        self.assertIn('evaluative', ec_against)
        self.assertIn('hedged', ec_against)
        self.assertIn('must', marks_by_name['epistemic_certainty']['no'].lower())
        self.assertTrue(marks_by_name['epistemic_certainty'].get('threshold_calibration', '').strip())

        self.assertIn(
            'flags_limitation',
            {b['against'] for b in marks_by_name['scope_bounded']['contrastive_boundaries']},
        )
        self.assertIn(
            'scope_bounded',
            {b['against'] for b in marks_by_name['flags_limitation']['contrastive_boundaries']},
        )

        # Semantic audit covers all 8 MV-67 v3 roles and 9 MV-67 v3 marks with explicit rationale
        audit = exp.build_semantic_audit()
        self.assertEqual([row['mv67_name'] for row in audit['roles']], EXPECTED_V3_ROLES)
        self.assertEqual([row['mv67_name'] for row in audit['marks']], EXPECTED_V3_MARKS)
        for section in ('roles', 'marks'):
            for entry in audit[section]:
                self.assertIn(
                    entry['decision'],
                    ('split', 'single_synonym', 'replace_vague', 'preserve_atomic'),
                )
                self.assertTrue(entry['rationale'].strip())
                self.assertTrue(entry['atomic_targets'])

    def test_rollup_map_determinism_and_surjection_onto_mv67_v3(self):
        v3_scheme = v3.build_v3_scheme()
        v3_roles = {r['name'] for r in v3_scheme['roles']}
        v3_marks = {m['name'] for m in v3_scheme['marks']}

        rollup = exp.build_rollup_map()
        role_map = rollup['role_to_parent']
        mark_map = rollup['mark_to_parent']
        parent_to_roles = rollup['parent_to_roles']
        parent_to_marks = rollup['parent_to_marks']

        # Every atomic role + 'other' maps to exactly one MV-67 v3 role + 'other'
        self.assertEqual(set(role_map.keys()), set(EXPECTED_ATOMIC_ROLES) | {'other'})
        self.assertEqual(role_map['other'], 'other')
        # Surjection onto all 8 MV-67 v3 roles + 'other'
        self.assertEqual(set(role_map.values()), v3_roles | {'other'})

        # Disjoint partition of atomic roles across the 8 MV-67 v3 parents
        seen_children: list[str] = []
        self.assertEqual(set(parent_to_roles.keys()), v3_roles)
        for parent, children in parent_to_roles.items():
            self.assertGreaterEqual(len(children), 1)
            for ch in children:
                self.assertEqual(role_map[ch], parent)
                seen_children.append(ch)
        self.assertEqual(sorted(seen_children), sorted(EXPECTED_ATOMIC_ROLES))

        # Mandatory role rollup targets
        self.assertEqual(exp.rollup_role('define'), 'define_or_classify')
        self.assertEqual(exp.rollup_role('classify'), 'define_or_classify')
        self.assertEqual(exp.rollup_role('propose'), 'propose_or_recommend')
        self.assertEqual(exp.rollup_role('recommend'), 'propose_or_recommend')
        self.assertEqual(exp.rollup_role('state_limitation'), 'state_limitation_or_caveat')
        self.assertEqual(exp.rollup_role('state_caveat'), 'state_limitation_or_caveat')
        self.assertEqual(exp.rollup_role('orient_document'), 'provide_background_or_context')
        self.assertEqual(exp.rollup_role('provide_background'), 'provide_background_or_context')
        self.assertEqual(exp.rollup_role('other'), 'other')
        self.assertIsNone(exp.rollup_role(None))
        with self.assertRaises(ValueError):
            exp.rollup_role('nonexistent_role')

        # Surjection of 10 atomic marks onto all 9 MV-67 v3 marks
        self.assertEqual(set(mark_map.keys()), set(EXPECTED_ATOMIC_MARKS))
        self.assertEqual(set(mark_map.values()), v3_marks)
        self.assertEqual(set(parent_to_marks.keys()), v3_marks)
        self.assertEqual(parent_to_marks['boosted'], ['epistemic_certainty'])
        self.assertEqual(
            sorted(parent_to_marks['scope_or_limitation']),
            ['flags_limitation', 'scope_bounded'],
        )

        # Kleene OR + strict F1 None preservation for multi-child mark rollup
        base_marks = {m: 'no' for m in EXPECTED_ATOMIC_MARKS}
        self.assertEqual(exp.rollup_marks_for_reader(base_marks)['scope_or_limitation'], 'no')
        self.assertEqual(
            exp.rollup_marks_for_reader(base_marks | {'scope_bounded': 'yes'})['scope_or_limitation'],
            'yes',
        )
        self.assertEqual(
            exp.rollup_marks_for_reader(base_marks | {'flags_limitation': 'yes', 'scope_bounded': None})[
                'scope_or_limitation'
            ],
            'yes',
        )
        self.assertIsNone(
            exp.rollup_marks_for_reader(base_marks | {'flags_limitation': 'no', 'scope_bounded': None})[
                'scope_or_limitation'
            ]
        )
        self.assertEqual(
            exp.rollup_marks_for_reader(base_marks | {'flags_limitation': 'unsure', 'scope_bounded': 'no'})[
                'scope_or_limitation'
            ],
            'unsure',
        )
        self.assertEqual(
            exp.rollup_marks_for_reader(base_marks | {'epistemic_certainty': 'yes'})['boosted'],
            'yes',
        )

    def test_paired_rolled_up_kappa_bootstrap_delta_and_verdict_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, _, _ = _make_synthetic_mv67_fixture(root, n_docs=14, sents_per_doc=4)
            mv67_table = moves / 'mv67-r313' / 'run' / 'table.jsonl'
            mv67_rows = [json.loads(l) for l in mv67_table.read_text(encoding='utf-8').splitlines() if l.strip()]

            # Build synthetic MV-71 atomic predictions across the exact same 14 docs / 56 sentences:
            # On s_idx == 0, A says 'propose' and B says 'recommend' -> atomic disagreement, rolled-up agreement!
            # On s_idx == 1, A & B both say 'define'; on s_idx == 2, 'report_finding'; on s_idx == 3, 'provide_background'.
            mv71_atomic_rows = []
            for row in mv67_rows:
                s_idx = row['sentence']
                if s_idx == 0:
                    ra, rb = 'propose', 'recommend'
                elif s_idx == 1:
                    ra, rb = 'define', 'define'
                elif s_idx == 2:
                    ra, rb = 'report_finding', 'report_finding'
                else:
                    ra, rb = 'provide_background', 'provide_background'

                marks_row = {}
                for m_name in EXPECTED_ATOMIC_MARKS:
                    if m_name in ('scope_bounded', 'flags_limitation'):
                        ma = mb = 'yes' if (s_idx == 1 and m_name == 'scope_bounded') else 'no'
                    elif m_name == 'epistemic_certainty':
                        ma = mb = 'yes' if s_idx == 2 else 'no'
                    elif m_name == 'quantified':
                        ma = mb = 'yes' if s_idx in (0, 2) else 'no'
                    else:
                        ma = mb = 'yes' if s_idx == 0 else 'no'
                    marks_row[m_name] = {'A': ma, 'B': mb, 'soft': cl.soft_mark(ma, mb)}

                mv71_atomic_rows.append(
                    {
                        'doc': row['doc'],
                        'section': row['section'],
                        'sentence': s_idx,
                        'area': row['area'],
                        'role': {'A': ra, 'B': rb, 'soft': cl.soft_role(ra, rb)},
                        'marks': marks_row,
                    }
                )

            comp = exp.compute_paired_comparison(
                mv71_atomic_rows,
                mv67_rows,
                resamples=200,
                seed=67001,
                ci_level=0.95,
                mv71_models={'A': 'c0.qwen3.8-27b-hq', 'B': 'c2.gemma-26b'},
                mv67_models={'A': 'c0.gemma-26b', 'B': 'c2.qwen3.8-27b-hq'},
            )

            # Rolled-up role agreement is 100% (kappa = 1.0), strictly higher than atomic role kappa
            # (where s_idx==0 disagreed between 'propose' and 'recommend') AND strictly higher than MV-67 baseline!
            self.assertAlmostEqual(comp['rolled_up']['overall_role_kappa']['kappa'], 1.0, places=4)
            self.assertLess(comp['atomic']['overall_role_kappa']['kappa'], 1.0)
            self.assertGreater(comp['deltas']['overall_role_kappa']['delta'], 0.2)
            ci_delta = comp['deltas']['overall_role_kappa']['delta_ci_95']
            self.assertIsNotNone(ci_delta)
            self.assertGreater(ci_delta[0], 0.0)
            self.assertEqual(len(comp['deltas']['roles']), 8)
            self.assertEqual(len(comp['deltas']['marks']), 9)
            self.assertIn('within_model_shift', comp)
            self.assertIn('qwen3.8-27b-hq', comp['within_model_shift'])
            self.assertIn('gemma-26b', comp['within_model_shift'])

        # Test exhaustive pre-registered verdict rules across synthetic metric summaries
        relabel_ok = {'A': {'holds': True, 'micro_share': 0.99}, 'B': {'holds': True, 'micro_share': 0.99}}
        baseline = {
            'overall_role_kappa': 0.6126,
            'outside_mean_share': 0.0381,
            'roles_passing_kappa': 6,
            'marks_passing_kappa': 7,
            'mean_mark_kappa': 0.6645,
        }

        v_support = exp.evaluate_verdict(
            total_sentences=1212,
            n_both_roles=1206,
            relabel_summary=relabel_ok,
            outside_A=0.030,
            outside_B=0.038,
            outside_mean=0.034,
            atomic_overall_role_kappa=0.6350,
            atomic_roles_kappas={r: 0.64 for r in EXPECTED_ATOMIC_ROLES},
            atomic_marks_kappas={m: 0.68 for m in EXPECTED_ATOMIC_MARKS},
            rolled_up_overall_role_kappa=0.6420,
            rolled_up_roles_passing=7,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.7100,
            mv67_baseline=baseline,
        )
        self.assertEqual(v_support['verdict'], 'supports atomic hypothesis')

        v_reject = exp.evaluate_verdict(
            total_sentences=1212,
            n_both_roles=1206,
            relabel_summary=relabel_ok,
            outside_A=0.040,
            outside_B=0.050,
            outside_mean=0.045,
            atomic_overall_role_kappa=0.5100,
            atomic_roles_kappas={r: 0.50 for r in EXPECTED_ATOMIC_ROLES},
            atomic_marks_kappas={m: 0.60 for m in EXPECTED_ATOMIC_MARKS},
            rolled_up_overall_role_kappa=0.5900,
            rolled_up_roles_passing=5,
            rolled_up_marks_passing=6,
            rolled_up_mean_mark_kappa=0.6300,
            mv67_baseline=baseline,
        )
        self.assertEqual(v_reject['verdict'], 'does not support atomic hypothesis')

        v_mixed = exp.evaluate_verdict(
            total_sentences=1212,
            n_both_roles=1206,
            relabel_summary=relabel_ok,
            outside_A=0.032,
            outside_B=0.040,
            outside_mean=0.036,
            atomic_overall_role_kappa=0.5850,
            atomic_roles_kappas={r: 0.61 for r in EXPECTED_ATOMIC_ROLES},
            atomic_marks_kappas={m: 0.66 for m in EXPECTED_ATOMIC_MARKS},
            rolled_up_overall_role_kappa=0.6350,
            rolled_up_roles_passing=7,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.7000,
            mv67_baseline=baseline,
        )
        self.assertEqual(v_mixed['verdict'], 'mixed / trade-off')

        v_invalid = exp.evaluate_verdict(
            total_sentences=1212,
            n_both_roles=900,  # < 95% coverage -> Gate 4 failure
            relabel_summary=relabel_ok,
            outside_A=0.03,
            outside_B=0.03,
            outside_mean=0.03,
            atomic_overall_role_kappa=0.70,
            atomic_roles_kappas={r: 0.70 for r in EXPECTED_ATOMIC_ROLES},
            atomic_marks_kappas={m: 0.70 for m in EXPECTED_ATOMIC_MARKS},
            rolled_up_overall_role_kappa=0.72,
            rolled_up_roles_passing=8,
            rolled_up_marks_passing=9,
            rolled_up_mean_mark_kappa=0.75,
            mv67_baseline=baseline,
        )
        self.assertEqual(v_invalid['verdict'], 'invalid_run')

    def test_prompt_builders_and_parsers(self):
        scheme = exp.build_atomic_scheme()
        sample_view = {
            'heading': 'Methods',
            'paragraphs': [{'text': 'A synthetic sentence.', 'frame': ['A synthetic sentence.']}],
        }

        rp = exp.build_role_prompt(sample_view, (0, 1), scheme)
        self.assertIn('propose vs recommend', rp)
        self.assertIn('define vs classify', rp)
        self.assertIn('state_limitation vs state_caveat', rp)
        self.assertIn('orient_document vs provide_background', rp)
        self.assertNotIn('propose_or_recommend', rp)
        self.assertNotIn('define_or_classify', rp)
        self.assertNotIn('provide_background_or_context', rp)

        marks_by_name = {m['name']: m for m in scheme['marks']}
        mp_cert = exp.build_mark_prompt(sample_view, (0, 1), marks_by_name['epistemic_certainty'])
        self.assertIn('Positive-Threshold Calibration', mp_cert)
        self.assertIn('vs evaluative', mp_cert)
        self.assertIn('vs hedged', mp_cert)
        self.assertNotIn('boosted', mp_cert)

        mp_scope = exp.build_mark_prompt(sample_view, (0, 1), marks_by_name['scope_bounded'])
        self.assertIn('vs flags_limitation', mp_scope)

        parsed = exp.parse_roles(
            '1. recommend\n2. propose\n3. define\n4. classify\n5. OTHER\n6. define_or_classify\n',
            6,
            EXPECTED_ATOMIC_ROLES,
        )
        self.assertEqual(parsed, [1, 2, 6, 7, 0, None])
        self.assertEqual(exp.parse_marks('1. yes\n2. no\n3. unsure\n4. invalid\n', 4), ['yes', 'no', 'unsure', None])

    def test_dual_local_config_and_endpoint_guards(self):
        cfg = exp.build_config()
        checked = exp.check_dual_local_config(cfg)
        self.assertIs(checked, cfg)
        self.assertEqual([r['model'] for r in cfg['readers']], ['c0.qwen3.8-27b-hq', 'c2.gemma-26b'])

        bad_provider = copy.deepcopy(cfg)
        bad_provider['readers'][0]['provider'] = 'anthropic'
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(bad_provider)
        self.assertIn('local provider', str(cm.exception))

        bad_url = copy.deepcopy(cfg)
        bad_url['readers'][1]['base_url'] = 'https://api.openai.com/v1'
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(bad_url)
        self.assertIn('base_url', str(cm.exception))

        for bad_alias in ('gpt-4o', 'c1.gemma-26b', 'qwen4-35b-a3b-split'):
            bad_m = copy.deepcopy(cfg)
            bad_m['readers'][0]['model'] = bad_alias
            with self.assertRaises(SystemExit) as cm:
                exp.check_dual_local_config(bad_m)
            self.assertIn('c0. or c2.', str(cm.exception))

        same_card = copy.deepcopy(cfg)
        same_card['readers'][1]['model'] = 'c0.gemma-26b'
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(same_card)
        self.assertIn('independent cards c0 and c2', str(cm.exception))

        with self.assertRaises(SystemExit) as cm:
            exp._check_local_endpoint('https://api.openai.com/v1')
        self.assertIn('non-local', str(cm.exception))

    def test_freeze_determinism_privacy_guard_and_zero_run_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, expected_sections_sha, _ = _make_synthetic_mv67_fixture(root, n_docs=14, sents_per_doc=4)
            out_dir = moves / 'mv71-r313'
            prereg_path = root / 'd114_atomic_scheme.json'

            buf = io.StringIO()
            with redirect_stdout(buf):
                res1 = exp.freeze(
                    moves_dir=moves,
                    out_dir=out_dir,
                    prereg_path=prereg_path,
                    expected_mv67_sections_sha256=expected_sections_sha,
                    expected_mv67_scheme_sha256=None,
                    expected_mv67_freeze_sha256=None,
                    expected_mv67_report_sha256=None,
                    expected_mv67_table_sha256=None,
                )
            stdout_text = buf.getvalue()

            self.assertEqual(res1['model_requests_sent'], 0)
            self.assertEqual(res1['fits_run'], 0)
            self.assertEqual(res1['cloud_spend_usd'], 0.0)

            # Strictly freeze artifacts only: zero run/ directory, zero labels-*.jsonl, zero requests-*.jsonl
            created_names = {p.name for p in out_dir.iterdir()}
            self.assertEqual(
                created_names,
                {'scheme.json', 'rollup_map.json', 'sections.jsonl', 'freeze.json'},
            )
            self.assertFalse((out_dir / 'run').exists())
            self.assertEqual(list(out_dir.rglob('labels-*.jsonl')), [])
            self.assertEqual(list(out_dir.rglob('requests-*.jsonl')), [])
            self.assertEqual(res1['sha256']['sections.jsonl'], expected_sections_sha)

            # Privacy scan: 0 leaks across preregistration, freeze.json, scheme.json, rollup_map.json, stdout
            leaks = exp.scan_6gram_leaks(
                sections_jsonl=out_dir / 'sections.jsonl',
                target_paths=[
                    prereg_path,
                    out_dir / 'freeze.json',
                    out_dir / 'scheme.json',
                    out_dir / 'rollup_map.json',
                ],
            )
            self.assertEqual(leaks['total_hits'], 0)
            for blob in (
                prereg_path.read_text(encoding='utf-8'),
                (out_dir / 'freeze.json').read_text(encoding='utf-8'),
                stdout_text,
            ):
                self.assertNotIn('PRIVDOC_00', blob)
                self.assertNotIn('Privatefixture alpha beta', blob)

            # Positive test of 6-gram leak detector
            leaky_file = root / 'leaky.md'
            leaky_file.write_text('Text with Privatefixture alpha beta gamma delta epsilon inside.', encoding='utf-8')
            leak_check = exp.scan_6gram_leaks(
                sections_jsonl=out_dir / 'sections.jsonl',
                target_paths=[leaky_file],
            )
            self.assertGreater(leak_check['total_hits'], 0)

            # Determinism across repeated freeze runs
            out_dir2 = moves / 'mv71-r313-repeat'
            prereg_path2 = root / 'd114_atomic_scheme_repeat.json'
            res2 = exp.freeze(
                moves_dir=moves,
                out_dir=out_dir2,
                prereg_path=prereg_path2,
                expected_mv67_sections_sha256=expected_sections_sha,
                expected_mv67_scheme_sha256=None,
                expected_mv67_freeze_sha256=None,
                expected_mv67_report_sha256=None,
                expected_mv67_table_sha256=None,
            )
            self.assertEqual(res1['sha256'], res2['sha256'])

            # Refusal if sections.jsonl SHA-256 mismatches pinned MV-67 SHA-256
            with self.assertRaises(SystemExit) as cm:
                exp.freeze(
                    moves_dir=moves,
                    out_dir=moves / 'mv71-bad',
                    prereg_path=root / 'bad.json',
                    expected_mv67_sections_sha256='0' * 64,
                )
            self.assertIn('sections.jsonl', str(cm.exception))

    def test_step2_label_read_compare_offline_loopback_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, sections_sha, table_sha = _make_synthetic_mv67_fixture(root, n_docs=14, sents_per_doc=2)
            out_dir = moves / 'mv71-r313'
            prereg_path = root / 'd114_atomic_scheme.json'

            exp.freeze(
                moves_dir=moves,
                out_dir=out_dir,
                prereg_path=prereg_path,
                expected_mv67_sections_sha256=sections_sha,
                expected_mv67_scheme_sha256=None,
                expected_mv67_freeze_sha256=None,
                expected_mv67_report_sha256=None,
                expected_mv67_table_sha256=table_sha,
            )

            class _MockHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):  # noqa: A002
                    return

                def do_GET(self):  # noqa: N802
                    payload = json.dumps(
                        {
                            'data': [
                                {'id': 'c0.qwen3.8-27b-hq', 'max_model_len': 32768},
                                {'id': 'c2.gemma-26b', 'max_model_len': 65536},
                            ]
                        }
                    ).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(payload)

                def do_POST(self):  # noqa: N802
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(length))
                    prompt = body['messages'][0]['content']
                    model = body['model']
                    if 'Inventory (role name: operational definition):' in prompt:
                        # 2 sentences per chunk; make A='propose', B='recommend' on line 1, 'define' on line 2
                        r1 = 'propose' if 'qwen' in model else 'recommend'
                        reply = f'1. {r1}\n2. define\n'
                    else:
                        reply = '1. yes\n2. no\n'
                    resp = {
                        'model': model,
                        'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
                        'usage': {'prompt_tokens': 250, 'completion_tokens': 12},
                    }
                    raw = json.dumps(resp).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(raw)

            server = HTTPServer(('127.0.0.1', 0), _MockHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            env_file = root / '.env'
            env_file.write_text('LOCAL_LLM_API_KEY=dummy-loopback-key\n', encoding='utf-8')

            try:
                with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease-test-71'}, clear=False):
                    res_a = exp.label_reader(
                        'A',
                        out_dir,
                        prereg_path=prereg_path,
                        base_url=f'http://127.0.0.1:{port}',
                        env_file=env_file,
                        backoff_base=0.0,
                    )
                    res_b = exp.label_reader(
                        'B',
                        out_dir,
                        prereg_path=prereg_path,
                        base_url=f'http://127.0.0.1:{port}',
                        env_file=env_file,
                        backoff_base=0.0,
                    )
                self.assertEqual(res_a['errors'], 0)
                self.assertEqual(res_a['partial'], 0)
                self.assertEqual(res_a['lease_id'], 'lease-test-71')
                self.assertEqual(res_b['errors'], 0)

                atomic_rep = exp.read_atomic_report(out_dir, prereg_path=prereg_path)
                self.assertEqual(atomic_rep['population']['sentences'], 28)
                self.assertTrue((out_dir / 'run' / 'table.jsonl').is_file())
                self.assertTrue((out_dir / 'run' / 'report.json').is_file())

                comp_rep = exp.compare_with_mv67(
                    out_dir,
                    mv67_dir=moves / 'mv67-r313',
                    prereg_path=prereg_path,
                )
                self.assertAlmostEqual(comp_rep['rolled_up']['overall_role_kappa']['kappa'], 1.0, places=4)
                self.assertIn(
                    comp_rep['verdict']['verdict'],
                    (
                        'supports atomic hypothesis',
                        'mixed / trade-off',
                        'does not support atomic hypothesis',
                    ),
                )
                self.assertTrue((out_dir / 'run' / 'comparison.json').is_file())
                self.assertTrue((out_dir / 'run' / 'table_rolled_up.jsonl').is_file())
            finally:
                server.shutdown()
                server.server_close()

    def test_f1_partial_parse_never_promoted_to_ok_and_gq_lease_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, sections_sha, table_sha = _make_synthetic_mv67_fixture(root, n_docs=2, sents_per_doc=2)
            out_dir = moves / 'mv71-r313'
            prereg_path = root / 'd114_atomic_scheme.json'

            exp.freeze(
                moves_dir=moves,
                out_dir=out_dir,
                prereg_path=prereg_path,
                expected_mv67_sections_sha256=sections_sha,
                expected_mv67_scheme_sha256=None,
                expected_mv67_freeze_sha256=None,
                expected_mv67_report_sha256=None,
                expected_mv67_table_sha256=table_sha,
            )

            class _PartialHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):  # noqa: A002
                    return

                def do_GET(self):  # noqa: N802
                    raw = json.dumps({'data': [{'id': 'c0.qwen3.8-27b-hq', 'max_model_len': 32768}]}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(raw)

                def do_POST(self):  # noqa: N802
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(length))
                    prompt = body['messages'][0]['content']
                    # Return only line 1 of 2 on role prompts to trigger F1 partial parse
                    reply = '1. recommend\n' if 'Inventory (role name:' in prompt else '1. yes\n2. no\n'
                    raw = json.dumps(
                        {
                            'model': body['model'],
                            'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
                            'usage': {'prompt_tokens': 100, 'completion_tokens': 5},
                        }
                    ).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(raw)

            server = HTTPServer(('127.0.0.1', 0), _PartialHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            env_file = root / '.env'
            env_file.write_text('LOCAL_LLM_API_KEY=dummy\n', encoding='utf-8')

            try:
                clean_env = {k: v for k, v in os.environ.items() if k not in ('GQ_LEASE_ID', 'GQ_LEASE')}
                clean_env['GQ_LEASE'] = 'fallback-lease-99'
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    res = exp.label_reader(
                        'A',
                        out_dir,
                        prereg_path=prereg_path,
                        base_url=f'http://127.0.0.1:{port}',
                        env_file=env_file,
                        backoff_base=0.0,
                    )
                self.assertEqual(res['lease_id'], 'fallback-lease-99')
                self.assertGreater(res['partial'], 0)
                self.assertGreater(res['unanswered_new'], 0)
                latest, _ = exp._load_journal(out_dir / 'run' / 'requests-A.jsonl')
                role_jobs = [v for k, v in latest.items() if ':roles:' in k]
                self.assertTrue(all(v['status'] == 'partial' for v in role_jobs))
                self.assertTrue(all(v['attempts'] == exp.MAX_PARSE_ATTEMPTS for v in role_jobs))
            finally:
                server.shutdown()
                server.server_close()


if __name__ == '__main__':
    unittest.main()
