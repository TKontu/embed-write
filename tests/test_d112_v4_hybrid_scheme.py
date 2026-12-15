"""Offline unit tests for experiments.d112_v4_hybrid_scheme (MV-73 Step 1, D-112 v4 hybrid)."""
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
from experiments import d114_atomic_scheme as d114
from experiments import d112_v4_hybrid_scheme as exp


EXPECTED_HYBRID_ROLES = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'orient_document',
    'provide_background',
]

EXPECTED_HYBRID_MARKS = [
    'hedged',
    'epistemic_certainty',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'scope_bounded',
    'flags_limitation',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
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

VERBATIM_V3_ROLES = (
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
)

ADOPTED_MV71_ROLES = (
    'compare',
    'orient_document',
    'provide_background',
)

VERBATIM_V3_MARKS = (
    'hedged',
    'cites_source',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)

ADOPTED_MV71_MARKS = (
    'epistemic_certainty',
    'quantified',
    'scope_bounded',
    'flags_limitation',
)


def _write_json(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2) + '\n').encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = ('\n'.join(json.dumps(r) for r in rows) + '\n').encode('utf-8')
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_synthetic_moves_fixture(
    root: Path,
    *,
    n_elig_docs: int = 13,
    stretches_per_doc: int = 3,
    sents_per_stretch: int = 4,
):
    """Build synthetic upstream moves directory with all excluded slices + MV-67/MV-71."""
    moves = root / 'moves'
    moves.mkdir(parents=True, exist_ok=True)

    # Excluded doc-level fixtures
    _write_json(
        moves / 'mv33-r313' / 'freeze.json',
        {'sections': [{'key': ['PRIV_MV33_DOC', 'sec_0'], 'sentences': 10}]},
    )
    _write_json(
        moves / 'mv42-r313' / 'freeze.json',
        {'documents': ['PRIV_MV42_DOC']},
    )
    _write_json(
        moves / 'mv43-r313' / 'freeze.json',
        {'sections': [{'document': 'PRIV_MV43_DOC', 'section': 'sec_0'}]},
    )
    _write_json(
        moves / 'mv51-r313' / 'freeze.json',
        {'sections': [{'section': ['PRIV_DOC_00', 'sec_mv51_excl']}]},
    )
    _write_json(
        moves / 'mv37-r313' / 'freeze.json',
        {'sections': [{'section': ['PRIV_DOC_01', 'sec_mv37_excl']}]},
    )

    views: dict[tuple[str, str], dict] = {}
    area_of: dict[str, str] = {}
    mv40_disc_order: list[dict] = []
    mv56_order: list[dict] = []

    # Add excluded doc/section entries into mv40/mv56 orders to prove exclusion works
    mv40_disc_order.append({'section': ['PRIV_MV33_DOC', 'sec_0'], 'start': 0, 'end': 4})
    mv40_disc_order.append({'section': ['PRIV_TEST_DOC', 'sec_0'], 'start': 0, 'end': 4})
    mv40_disc_order.append({'section': ['PRIV_MV42_DOC', 'sec_0'], 'start': 0, 'end': 4})
    mv40_disc_order.append({'section': ['PRIV_MV43_DOC', 'sec_0'], 'start': 0, 'end': 4})
    mv40_disc_order.append({'section': ['PRIV_DOC_00', 'sec_mv51_excl'], 'start': 0, 'end': 4})
    mv40_disc_order.append({'section': ['PRIV_DOC_01', 'sec_mv37_excl'], 'start': 0, 'end': 4})

    mv61_rows: list[dict] = []
    mv63_rows: list[dict] = []
    mv64_rows: list[dict] = []
    mv67_rows: list[dict] = []

    for d_idx in range(n_elig_docs):
        doc_id = f'PRIV_DOC_{d_idx:02d}'
        area = f'area-{(d_idx % 5) + 1}'
        area_of[doc_id] = area

        # Create 1 MV-67 excluded stretch per doc + eligible stretches
        mv67_sec = f'sec_{d_idx:02d}_mv67'
        mv67_sents = [
            f'PriorMV67 alpha beta gamma delta epsilon zeta {d_idx} sent {j} token.'
            for j in range(sents_per_stretch)
        ]
        views[(doc_id, mv67_sec)] = {
            'heading': f'Prior MV67 Heading {d_idx}',
            'paragraphs': [{'text': ' '.join(mv67_sents), 'frame': mv67_sents}],
        }
        mv40_disc_order.append({'section': [doc_id, mv67_sec], 'start': 0, 'end': sents_per_stretch})
        mv56_order.append({'section': [doc_id, mv67_sec], 'start': 0, 'end': sents_per_stretch})
        mv67_rows.append(
            {
                'doc': doc_id,
                'section': mv67_sec,
                'area': area,
                'use': 'main',
                'heading': f'Prior MV67 Heading {d_idx}',
                'paragraphs': [{'text': ' '.join(mv67_sents), 'frame': mv67_sents}],
                'stretch': [0, sents_per_stretch],
            }
        )

        # Also add one MV-61, MV-63, MV-64 stretch on doc 0 to verify exclusion
        if d_idx == 0:
            for tag, bucket in (('mv61', mv61_rows), ('mv63', mv63_rows), ('mv64', mv64_rows)):
                sec_id = f'sec_00_{tag}'
                sents = [f'Excl{tag} one two three four five six {j}.' for j in range(sents_per_stretch)]
                views[(doc_id, sec_id)] = {
                    'heading': f'Excl {tag}',
                    'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                }
                mv40_disc_order.append({'section': [doc_id, sec_id], 'start': 0, 'end': sents_per_stretch})
                bucket.append(
                    {
                        'doc': doc_id,
                        'section': sec_id,
                        'area': area,
                        'use': 'main',
                        'heading': f'Excl {tag}',
                        'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
                        'stretch': [0, sents_per_stretch],
                    }
                )

        # Eligible fresh stretches: first 1 in Tier 1 (mv56 remainder) for first 4 docs, rest in Tier 2
        for st_idx in range(stretches_per_doc):
            sec_id = f'sec_{d_idx:02d}_{st_idx:02d}'
            sents = [
                f'FreshSynth alpha beta gamma delta epsilon doc{d_idx} st{st_idx} s{j} clause.'
                for j in range(sents_per_stretch)
            ]
            views[(doc_id, sec_id)] = {
                'heading': f'Fresh Heading {d_idx}-{st_idx}',
                'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
            }
            entry = {'section': [doc_id, sec_id], 'start': 0, 'end': sents_per_stretch}
            if d_idx < 4 and st_idx == 0:
                mv56_order.append(entry)
            else:
                mv40_disc_order.append(entry)

    mv40_obj = {
        'discovery': {'order': mv40_disc_order, 'drawn': len(mv40_disc_order)},
        'test': {'order': [{'section': ['PRIV_TEST_DOC', 'sec_0'], 'start': 0, 'end': 4}]},
    }
    mv56_obj = {
        'discovery': {'order': mv56_order, 'drawn': 0},
    }
    _write_json(moves / 'mv40-r313' / 'freeze.json', mv40_obj)
    _write_json(moves / 'mv56-r313' / 'freeze.json', mv56_obj)

    _write_jsonl(moves / 'mv61-r313' / 'sections.jsonl', mv61_rows)
    _write_jsonl(moves / 'mv63-r313' / 'sections.jsonl', mv63_rows)
    _write_jsonl(moves / 'mv64-r313' / 'sections.jsonl', mv64_rows)

    # MV-67 and MV-71 upstream artifacts
    v3_scheme = v3.build_v3_scheme()
    mv67_scheme_sha = _write_json(moves / 'mv67-r313' / 'scheme.json', v3_scheme)
    mv67_sections_sha = _write_jsonl(moves / 'mv67-r313' / 'sections.jsonl', mv67_rows)
    mv67_report_sha = _write_json(
        moves / 'mv67-r313' / 'run' / 'report.json',
        {
            'row': 'MV-67-step2',
            'overall_role_kappa': {'kappa': 0.6126, 'kappa_ci_95': [0.5416, 0.6803]},
            'outside': {'mean_share': 0.0381, 'mean_ci_95': [0.0183, 0.0687]},
            'roles_passing_kappa': 6,
            'marks_passing_kappa': 7,
            'mean_mark_kappa': 0.6645,
        },
    )
    mv67_freeze_sha = _write_json(
        moves / 'mv67-r313' / 'freeze.json',
        {'row': 'MV-67-step1', 'sha256': {'scheme.json': mv67_scheme_sha, 'sections.jsonl': mv67_sections_sha}},
    )

    mv71_scheme_sha = _write_json(moves / 'mv71-r313' / 'scheme.json', d114.build_atomic_scheme())
    mv71_rollup_sha = _write_json(moves / 'mv71-r313' / 'rollup_map.json', d114.build_rollup_map())
    mv71_sections_sha = _write_jsonl(moves / 'mv71-r313' / 'sections.jsonl', mv67_rows)
    mv71_freeze_sha = _write_json(
        moves / 'mv71-r313' / 'freeze.json',
        {
            'row': 'MV-71-step1',
            'sha256': {
                'scheme.json': mv71_scheme_sha,
                'rollup_map.json': mv71_rollup_sha,
                'sections.jsonl': mv71_sections_sha,
            },
        },
    )

    return {
        'moves': moves,
        'views': views,
        'area_of': area_of,
        'mv67_stretches': {((r['doc'], r['section']), r['stretch'][0], r['stretch'][1]) for r in mv67_rows},
        'hashes': {
            'mv67_sections': mv67_sections_sha,
            'mv67_scheme': mv67_scheme_sha,
            'mv67_freeze': mv67_freeze_sha,
            'mv67_report': mv67_report_sha,
            'mv71_scheme': mv71_scheme_sha,
            'mv71_rollup': mv71_rollup_sha,
            'mv71_sections': mv71_sections_sha,
            'mv71_freeze': mv71_freeze_sha,
        },
    }


class TestD112V4HybridScheme(unittest.TestCase):
    def test_hybrid_scheme_structure_9_roles_10_marks_and_proven_preservation(self):
        scheme = exp.build_hybrid_scheme()
        checked = cl.check_scheme(scheme)
        self.assertIs(checked, scheme)

        role_names = [r['name'] for r in scheme['roles']]
        mark_names = [m['name'] for m in scheme['marks']]
        self.assertEqual(len(role_names), 9)
        self.assertEqual(len(mark_names), 10)
        self.assertEqual(role_names, EXPECTED_HYBRID_ROLES)
        self.assertEqual(mark_names, EXPECTED_HYBRID_MARKS)

        v3_scheme = v3.build_v3_scheme()
        d114_scheme = d114.build_atomic_scheme()
        v3_roles = {r['name']: r for r in v3_scheme['roles']}
        d114_roles = {r['name']: r for r in d114_scheme['roles']}
        v3_marks = {m['name']: m for m in v3_scheme['marks']}
        d114_marks = {m['name']: m for m in d114_scheme['marks']}

        hyb_roles = {r['name']: r for r in scheme['roles']}
        hyb_marks = {m['name']: m for m in scheme['marks']}

        # 6 proven MV-67 compact roles kept verbatim (core definition, positive examples, near-miss texts)
        for name in VERBATIM_V3_ROLES:
            self.assertEqual(hyb_roles[name]['definition'], v3_roles[name]['definition'])
            self.assertEqual(hyb_roles[name]['examples'], v3_roles[name]['examples'])
            self.assertEqual(
                [nm['text'] for nm in hyb_roles[name]['near_misses']],
                [nm['text'] for nm in v3_roles[name]['near_misses']],
            )

        # 3 MV-71 surgical role wins adopted (compare, orient_document, provide_background)
        for name in ADOPTED_MV71_ROLES:
            self.assertEqual(hyb_roles[name]['definition'], d114_roles[name]['definition'])
            self.assertEqual(hyb_roles[name]['examples'], d114_roles[name]['examples'])

        # 6 proven MV-67 marks kept verbatim (core definition, test, positive examples, near-miss texts)
        for name in VERBATIM_V3_MARKS:
            self.assertEqual(hyb_marks[name]['definition'], v3_marks[name]['definition'])
            self.assertEqual(hyb_marks[name]['test'], v3_marks[name]['test'])
            self.assertEqual(hyb_marks[name]['examples'], v3_marks[name]['examples'])
            self.assertEqual(
                [nm['text'] for nm in hyb_marks[name]['near_misses']],
                [nm['text'] for nm in v3_marks[name]['near_misses']],
            )

        # 4 MV-71 surgical mark wins adopted (epistemic_certainty, quantified, scope_bounded, flags_limitation)
        for name in ADOPTED_MV71_MARKS:
            self.assertEqual(hyb_marks[name]['definition'], d114_marks[name]['definition'])
            self.assertEqual(hyb_marks[name]['test'], d114_marks[name]['test'])
            self.assertEqual(hyb_marks[name]['no'], d114_marks[name]['no'])
            self.assertEqual(hyb_marks[name]['examples'], d114_marks[name]['examples'])

        # Contrastive boundaries reference ONLY valid v4 targets and never self
        valid_role_targets = set(role_names) | {'other'}
        valid_mark_targets = set(mark_names)
        for r in scheme['roles']:
            for cb in r.get('contrastive_boundaries', []):
                self.assertIn(cb['against'], valid_role_targets, f"invalid role target {cb['against']!r}")
                self.assertNotEqual(cb['against'], r['name'])
        for m in scheme['marks']:
            for cb in m.get('contrastive_boundaries', []):
                self.assertIn(cb['against'], valid_mark_targets, f"invalid mark target {cb['against']!r}")
                self.assertNotEqual(cb['against'], m['name'])

        # Prompt builders include MV-67 priority rules and valid role/mark names
        dummy_view = {
            'heading': 'Test Heading',
            'paragraphs': [{'text': 'Sentence one. Sentence two.', 'frame': ['Sentence one.', 'Sentence two.']}],
        }
        r_prompt = exp.build_role_prompt(dummy_view, (0, 2), scheme)
        self.assertIn('Own-Work', r_prompt)
        self.assertIn('Limitation-Priority', r_prompt)
        self.assertIn('Background-Exclusion', r_prompt)
        self.assertIn('orient_document', r_prompt)
        self.assertIn('provide_background', r_prompt)
        m_prompt = exp.build_mark_prompt(dummy_view, (0, 2), hyb_marks['epistemic_certainty'])
        self.assertIn('Positive-Threshold Calibration', m_prompt)

    def test_deterministic_rollup_onto_mv67_v3_and_kleene_or_marks(self):
        v3_scheme = v3.build_v3_scheme()
        v3_roles = {r['name'] for r in v3_scheme['roles']}
        v3_marks = {m['name'] for m in v3_scheme['marks']}

        rollup = exp.build_rollup_map()
        role_map = rollup['role_to_parent']
        mark_map = rollup['mark_to_parent']
        parent_to_roles = rollup['parent_to_roles']
        parent_to_marks = rollup['parent_to_marks']

        self.assertEqual(set(role_map.keys()), set(EXPECTED_HYBRID_ROLES) | {'other'})
        self.assertEqual(set(role_map.values()), v3_roles | {'other'})
        self.assertEqual(set(parent_to_roles.keys()), v3_roles)
        self.assertEqual(parent_to_roles['provide_background_or_context'], ['orient_document', 'provide_background'])
        self.assertEqual(parent_to_roles['compare_or_contrast'], ['compare'])
        for kept in VERBATIM_V3_ROLES:
            self.assertEqual(parent_to_roles[kept], [kept])
            self.assertEqual(exp.rollup_role(kept), kept)

        self.assertEqual(exp.rollup_role('compare'), 'compare_or_contrast')
        self.assertEqual(exp.rollup_role('orient_document'), 'provide_background_or_context')
        self.assertEqual(exp.rollup_role('provide_background'), 'provide_background_or_context')
        self.assertEqual(exp.rollup_role('other'), 'other')
        self.assertIsNone(exp.rollup_role(None))
        with self.assertRaises(ValueError):
            exp.rollup_role('unknown_hybrid_role')

        # Surjection of 10 hybrid marks onto 9 MV-67 v3 marks
        self.assertEqual(set(mark_map.keys()), set(EXPECTED_HYBRID_MARKS))
        self.assertEqual(set(mark_map.values()), v3_marks)
        self.assertEqual(set(parent_to_marks.keys()), v3_marks)
        self.assertEqual(parent_to_marks['boosted'], ['epistemic_certainty'])
        self.assertEqual(sorted(parent_to_marks['scope_or_limitation']), ['flags_limitation', 'scope_bounded'])

        # Kleene 3-valued OR preserving F1 None
        self.assertEqual(exp.rollup_mark_values(['yes', 'no']), 'yes')
        self.assertEqual(exp.rollup_mark_values(['yes', None]), 'yes')
        self.assertEqual(exp.rollup_mark_values(['yes', 'unsure']), 'yes')
        self.assertEqual(exp.rollup_mark_values(['no', 'no']), 'no')
        self.assertEqual(exp.rollup_mark_values(['no', None]), None)
        self.assertEqual(exp.rollup_mark_values(['unsure', None]), None)
        self.assertEqual(exp.rollup_mark_values(['no', 'unsure']), 'unsure')
        self.assertEqual(exp.rollup_mark_values(['unsure', 'unsure']), 'unsure')

        # Full reader mark rollup
        sample = {m: 'no' for m in EXPECTED_HYBRID_MARKS}
        sample['epistemic_certainty'] = 'yes'
        sample['scope_bounded'] = 'no'
        sample['flags_limitation'] = 'yes'
        rolled = exp.rollup_marks_for_reader(sample)
        self.assertEqual(set(rolled.keys()), v3_marks)
        self.assertEqual(rolled['boosted'], 'yes')
        self.assertEqual(rolled['scope_or_limitation'], 'yes')

        sample['flags_limitation'] = None
        rolled2 = exp.rollup_marks_for_reader(sample)
        self.assertIsNone(rolled2['scope_or_limitation'])

    def test_zero_overlap_selection_and_freeze_determinism_and_privacy_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_synthetic_moves_fixture(root, n_elig_docs=13, stretches_per_doc=3, sents_per_stretch=4)
            out_dir = fx['moves'] / 'mv73-r313'
            prereg_path = root / 'd112_v4_hybrid_scheme.json'

            buf = io.StringIO()
            with redirect_stdout(buf):
                res1 = exp.freeze(
                    moves_dir=fx['moves'],
                    out_dir=out_dir,
                    prereg_path=prereg_path,
                    target_sentences=100,
                    min_documents=13,
                    views_override=fx['views'],
                    areas_override=fx['area_of'],
                    verify_pinned_upstream=False,
                )

            self.assertEqual(res1['model_requests_sent'], 0)
            self.assertEqual(res1['fits_run'], 0)
            self.assertEqual(res1['cloud_spend_usd'], 0.0)
            self.assertEqual(res1['population']['main']['documents'], 13)
            self.assertEqual(res1['population']['main']['areas'], 5)
            self.assertGreaterEqual(res1['population']['main']['sentences'], 100)

            # Strict zero overlap against all prior slices INCLUDING MV-67 & MV-71
            ex = res1['exclusions']
            self.assertEqual(ex['mv33_docs_overlap'], 0)
            self.assertEqual(ex['test_half_docs_overlap'], 0)
            self.assertEqual(ex['mv42_docs_overlap'], 0)
            self.assertEqual(ex['mv43_docs_overlap'], 0)
            self.assertEqual(ex['mv51_sections_overlap'], 0)
            self.assertEqual(ex['mv37_sections_overlap'], 0)
            self.assertEqual(ex['mv61_stretches_overlap'], 0)
            self.assertEqual(ex['mv63_stretches_overlap'], 0)
            self.assertEqual(ex['mv64_stretches_overlap'], 0)
            self.assertEqual(ex['mv67_stretches_excluded'], 13)
            self.assertEqual(ex['mv67_stretches_overlap'], 0)
            self.assertEqual(ex['mv71_stretches_overlap'], 0)

            # Verify no MV-67 stretch entered sections.jsonl
            selected_stretches = v3._load_sections_jsonl_stretches(out_dir / 'sections.jsonl')
            self.assertEqual(selected_stretches & fx['mv67_stretches'], set())

            # Strictly 4 freeze artifacts only, zero run/ or journals
            self.assertEqual(
                {p.name for p in out_dir.iterdir()},
                {'scheme.json', 'rollup_map.json', 'sections.jsonl', 'freeze.json'},
            )
            self.assertFalse((out_dir / 'run').exists())

            # 6-gram privacy scan against both mv73 and mv67 sections.jsonl
            for sec_path in (out_dir / 'sections.jsonl', fx['moves'] / 'mv67-r313' / 'sections.jsonl'):
                leaks = exp.scan_6gram_leaks(
                    sections_jsonl=sec_path,
                    target_paths=[prereg_path, out_dir / 'freeze.json', out_dir / 'scheme.json', out_dir / 'rollup_map.json'],
                )
                self.assertEqual(leaks['total_hits'], 0)

            # Positive leak test
            leaky = root / 'leaky.md'
            leaky.write_text('Leak FreshSynth alpha beta gamma delta epsilon doc0 here.', encoding='utf-8')
            self.assertGreater(
                exp.scan_6gram_leaks(out_dir / 'sections.jsonl', [leaky])['total_hits'],
                0,
            )

            # Determinism across repeated freeze
            res2 = exp.freeze(
                moves_dir=fx['moves'],
                out_dir=fx['moves'] / 'mv73-r313-repeat',
                prereg_path=root / 'd112_v4_repeat.json',
                target_sentences=100,
                min_documents=13,
                views_override=fx['views'],
                areas_override=fx['area_of'],
                verify_pinned_upstream=False,
            )
            self.assertEqual(res1['sha256'], res2['sha256'])

    def test_preregistered_verdict_rules_all_branches(self):
        relabel_ok = {
            'A': {'micro_share': 0.96, 'all_tasks_hold': True, 'holds': True},
            'B': {'micro_share': 0.94, 'all_tasks_hold': True, 'holds': True},
        }
        relabel_bad_task = {
            'A': {'micro_share': 0.96, 'all_tasks_hold': False, 'holds': True},
            'B': {'micro_share': 0.94, 'all_tasks_hold': True, 'holds': True},
        }
        good_hyb_roles = {r: 0.68 for r in EXPECTED_HYBRID_ROLES}
        good_hyb_marks = {m: 0.72 for m in EXPECTED_HYBRID_MARKS}

        # 1. invalid_run: answered share < 0.95
        v_inv1 = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1100,
            relabel_summary=relabel_ok,
            outside_A=0.03,
            outside_B=0.04,
            outside_mean=0.035,
            hybrid_overall_role_kappa=0.66,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.67,
            rolled_up_roles_passing=8,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.72,
        )
        self.assertEqual(v_inv1['verdict'], 'invalid_run')

        # 2. invalid_run: relabel all_tasks_hold False
        v_inv2 = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1200,
            relabel_summary=relabel_bad_task,
            outside_A=0.03,
            outside_B=0.04,
            outside_mean=0.035,
            hybrid_overall_role_kappa=0.66,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.67,
            rolled_up_roles_passing=8,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.72,
        )
        self.assertEqual(v_inv2['verdict'], 'invalid_run')

        # 3. supports hybrid v4
        v_sup = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.04,
            outside_B=0.045,
            outside_mean=0.0425,
            hybrid_overall_role_kappa=0.64,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.65,
            rolled_up_roles_passing=7,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.70,
        )
        self.assertEqual(v_sup['verdict'], 'supports hybrid v4')
        self.assertTrue(all(v_sup['checks'][k] for k in (
            'V1_coverage_preserved',
            'V2_rolled_up_roles_improved',
            'V3_hybrid_roles_reliable',
            'V4_marks_improved',
        )))

        # 4. does not advance over v3 (F1 role degradation)
        v_f1 = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.04,
            outside_B=0.04,
            outside_mean=0.04,
            hybrid_overall_role_kappa=0.59,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.595,
            rolled_up_roles_passing=6,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.70,
        )
        self.assertEqual(v_f1['verdict'], 'does not advance over v3')
        self.assertTrue(v_f1['checks']['F1_rolled_up_role_degradation'])

        # 5. does not advance over v3 (F2 hybrid collapse)
        bad_hyb_roles = {r: (0.65 if i < 5 else 0.45) for i, r in enumerate(EXPECTED_HYBRID_ROLES)}
        v_f2 = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.04,
            outside_B=0.04,
            outside_mean=0.04,
            hybrid_overall_role_kappa=0.56,
            hybrid_roles_kappas=bad_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.62,
            rolled_up_roles_passing=7,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.70,
        )
        self.assertEqual(v_f2['verdict'], 'does not advance over v3')
        self.assertTrue(v_f2['checks']['F2_hybrid_role_collapse'])

        # 6. does not advance over v3 (F3 coverage breakdown)
        v_f3 = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.10,
            outside_B=0.09,
            outside_mean=0.095,
            hybrid_overall_role_kappa=0.65,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.66,
            rolled_up_roles_passing=7,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.70,
        )
        self.assertEqual(v_f3['verdict'], 'does not advance over v3')
        self.assertTrue(v_f3['checks']['F3_coverage_breakdown'])

        # 7. mixed / partial advance (roles advance cleanly, marks stay flat at 7/9)
        flat_marks = {m: (0.70 if i < 7 else 0.52) for i, m in enumerate(EXPECTED_HYBRID_MARKS)}
        v_mix = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.04,
            outside_B=0.04,
            outside_mean=0.04,
            hybrid_overall_role_kappa=0.63,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=flat_marks,
            rolled_up_overall_role_kappa=0.64,
            rolled_up_roles_passing=7,
            rolled_up_marks_passing=7,
            rolled_up_mean_mark_kappa=0.67,
        )
        self.assertEqual(v_mix['verdict'], 'mixed / partial advance')

    def test_f2_guards_missing_gq_lease_and_prereg_digest_mismatch_refusal(self):
        # F2 direct guard tests: non-local provider, invalid model alias, non-local endpoint
        cfg = exp.build_config()
        bad_prov = copy.deepcopy(cfg)
        bad_prov['readers'][0]['provider'] = 'openai'
        with self.assertRaises(SystemExit) as cm1:
            exp.check_dual_local_config(bad_prov)
        self.assertIn('local provider', str(cm1.exception))

        bad_alias = copy.deepcopy(cfg)
        bad_alias['readers'][1]['model'] = 'split.gemma-26b'
        with self.assertRaises(SystemExit) as cm2:
            exp.check_dual_local_config(bad_alias)
        self.assertIn('non-split', str(cm2.exception))

        with self.assertRaises(SystemExit) as cm3:
            exp._check_local_endpoint('https://api.openai.com/v1')
        self.assertIn('refused', str(cm3.exception).lower())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_synthetic_moves_fixture(root, n_elig_docs=13, stretches_per_doc=2, sents_per_stretch=2)
            out_dir = fx['moves'] / 'mv73-r313'
            prereg_path = root / 'd112_v4_hybrid_scheme.json'
            exp.freeze(
                moves_dir=fx['moves'],
                out_dir=out_dir,
                prereg_path=prereg_path,
                target_sentences=50,
                min_documents=13,
                views_override=fx['views'],
                areas_override=fx['area_of'],
                verify_pinned_upstream=False,
            )

            # Refusal without gq lease
            clean_env = {k: v for k, v in os.environ.items() if k not in ('GQ_LEASE_ID', 'GQ_LEASE')}
            with mock.patch.dict(os.environ, clean_env, clear=True):
                with self.assertRaises(SystemExit) as cm_lease:
                    exp.label_reader('A', out_dir, prereg_path=prereg_path)
            self.assertIn('gq lease', str(cm_lease.exception).lower())

            # Refusal on prereg digest mismatch
            (out_dir / 'scheme.json').write_text('{"tampered": true}\n', encoding='utf-8')
            with self.assertRaises(SystemExit) as cm_hash:
                exp.verify_freeze(out_dir, prereg_path=prereg_path)
            self.assertIn('mismatch', str(cm_hash.exception).lower())

    def test_step2_loopback_f1_partial_parse_read_and_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_synthetic_moves_fixture(root, n_elig_docs=13, stretches_per_doc=1, sents_per_stretch=2)
            out_dir = fx['moves'] / 'mv73-r313'
            prereg_path = root / 'd112_v4_hybrid_scheme.json'
            exp.freeze(
                moves_dir=fx['moves'],
                out_dir=out_dir,
                prereg_path=prereg_path,
                target_sentences=26,
                min_documents=13,
                views_override=fx['views'],
                areas_override=fx['area_of'],
                verify_pinned_upstream=False,
            )

            mode = {'partial_role': False}

            class _Handler(BaseHTTPRequestHandler):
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
                        if mode['partial_role']:
                            reply = '1. compare\n'
                        else:
                            r1 = 'orient_document' if 'qwen' in model else 'provide_background'
                            reply = f'1. {r1}\n2. compare\n'
                    else:
                        reply = '1. yes\n2. no\n'
                    raw = json.dumps(
                        {
                            'model': model,
                            'choices': [{'message': {'content': reply}, 'finish_reason': 'stop'}],
                            'usage': {'prompt_tokens': 200, 'completion_tokens': 10},
                        }
                    ).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(raw)

            server = HTTPServer(('127.0.0.1', 0), _Handler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            env_file = root / '.env'
            env_file.write_text('LOCAL_LLM_API_KEY=dummy-loopback\n', encoding='utf-8')

            try:
                # 1. Clean dual-reader label + read + compare
                with mock.patch.dict(os.environ, {'GQ_LEASE_ID': 'lease-mv73-test'}, clear=False):
                    res_a = exp.label_reader(
                        'A', out_dir, prereg_path=prereg_path,
                        base_url=f'http://127.0.0.1:{port}', env_file=env_file, backoff_base=0.0,
                    )
                    res_b = exp.label_reader(
                        'B', out_dir, prereg_path=prereg_path,
                        base_url=f'http://127.0.0.1:{port}', env_file=env_file, backoff_base=0.0,
                    )
                self.assertEqual(res_a['errors'], 0)
                self.assertEqual(res_a['partial'], 0)
                self.assertEqual(res_a['lease_id'], 'lease-mv73-test')
                self.assertEqual(res_b['errors'], 0)

                rep = exp.read_hybrid_report(out_dir, prereg_path=prereg_path)
                self.assertEqual(rep['population']['sentences'], 26)
                self.assertEqual(rep['population']['documents'], 13)
                self.assertTrue((out_dir / 'run' / 'table.jsonl').is_file())
                self.assertTrue((out_dir / 'run' / 'report.json').is_file())

                comp = exp.compare_with_mv67(
                    out_dir, mv67_dir=fx['moves'] / 'mv67-r313', prereg_path=prereg_path,
                )
                # orient_document (A) vs provide_background (B) rolls up to identical parent -> kappa 1.0!
                self.assertAlmostEqual(comp['rolled_up']['overall_role_kappa']['kappa'], 1.0, places=4)
                self.assertEqual(comp['comparison_mode'], 'unpaired_fresh_population_vs_mv67_reference')
                self.assertTrue((out_dir / 'run' / 'table_rolled_up.jsonl').is_file())
                self.assertTrue((out_dir / 'run' / 'comparison.json').is_file())

                # 2. F1 partial parse strictly stays status='partial' + GQ_LEASE fallback
                mode['partial_role'] = True
                (out_dir / 'run' / 'requests-A.jsonl').unlink()
                clean_env = {k: v for k, v in os.environ.items() if k not in ('GQ_LEASE_ID', 'GQ_LEASE')}
                clean_env['GQ_LEASE'] = 'fallback-lease-73'
                with mock.patch.dict(os.environ, clean_env, clear=True):
                    res_p = exp.label_reader(
                        'A', out_dir, prereg_path=prereg_path,
                        base_url=f'http://127.0.0.1:{port}', env_file=env_file, backoff_base=0.0,
                    )
                self.assertEqual(res_p['lease_id'], 'fallback-lease-73')
                self.assertGreater(res_p['partial'], 0)
                latest, _ = exp._load_journal(out_dir / 'run' / 'requests-A.jsonl')
                role_jobs = [v for k, v in latest.items() if ':roles:' in k]
                self.assertTrue(all(v['status'] == 'partial' for v in role_jobs))
                self.assertTrue(all(v['attempts'] == exp.MAX_PARSE_ATTEMPTS for v in role_jobs))
            finally:
                server.shutdown()
                server.server_close()

    def test_rendered_role_prompt_has_no_stale_role_names_or_invalid_index_ranges(self):
        scheme = exp.build_hybrid_scheme()
        dummy_view = {
            'heading': 'Test Heading',
            'paragraphs': [{'text': 'Sentence one. Sentence two.', 'frame': ['Sentence one.', 'Sentence two.']}],
        }
        r_prompt = exp.build_role_prompt(dummy_view, (0, 2), scheme)

        # Multi-word stale MV-67/MV-71 role names must never appear anywhere in rendered role prompt
        stale_multiword_roles = (
            'provide_background_or_context',
            'compare_or_contrast',
            'report_finding',
            'explain_cause',
            'state_limitation',
            'state_caveat',
            'describe_method',
        )
        for stale in stale_multiword_roles:
            matches = re.findall(rf'\b{re.escape(stale)}\b', r_prompt)
            self.assertEqual(matches, [], f'stale role name {stale!r} found in rendered role prompt')

        # Single-word stale MV-71 role names must never appear in role-identifier positions
        stale_single_role_id_re = re.compile(
            r'(?:->|vs|choose|use|Then|NOT|belongs? to|into|in)\s+(?:define|classify|propose|recommend)\b'
            r'|^-\s+(?:define|classify|propose|recommend):',
            re.MULTILINE,
        )
        self.assertEqual(stale_single_role_id_re.findall(r_prompt), [])

        # Invalid role-index ranges for a 9-role scheme must never appear
        self.assertNotIn('roles 1-8', scheme['other'])
        self.assertIn('roles 1-9', scheme['other'])
        self.assertNotIn('roles 1-10', r_prompt)
        self.assertNotIn('roles 1-11', r_prompt)
        self.assertNotIn('BEFORE roles 7 or 8', r_prompt)
        self.assertIn('BEFORE roles 7, 8, or 9', r_prompt)

        hyb_roles = {r['name']: r for r in scheme['roles']}
        self.assertIn('ask ONLY after roles 1-7', hyb_roles['orient_document']['test'])
        self.assertIn('ask ONLY after roles 1-8', hyb_roles['provide_background']['test'])

        # Misrouted describe_method_or_procedure near-miss must route to orient_document
        method_nms = hyb_roles['describe_method_or_procedure']['near_misses']
        sec3_nms = [nm for nm in method_nms if 'Section 3 outlines' in nm['text']]
        self.assertEqual(len(sec3_nms), 1)
        self.assertIn('-> orient_document', sec3_nms[0]['why_not'])

    def test_rendered_mark_prompts_have_no_stale_mark_names(self):
        scheme = exp.build_hybrid_scheme()
        dummy_view = {
            'heading': 'Test Heading',
            'paragraphs': [{'text': 'Sentence one. Sentence two.', 'frame': ['Sentence one.', 'Sentence two.']}],
        }
        stale_mark_identifier_re = re.compile(
            r'(?:(?:->|vs|\()\s*(?:comparative|causal|signposting)\b'
            r'|\b(?:comparative|causal|signposting)\s*=)'
        )
        for m in scheme['marks']:
            m_prompt = exp.build_mark_prompt(dummy_view, (0, 2), m)
            for stale in ('scope_or_limitation', 'boosted'):
                matches = re.findall(rf'\b{re.escape(stale)}\b', m_prompt)
                self.assertEqual(
                    matches,
                    [],
                    f"stale mark name {stale!r} found in rendered mark prompt for {m['name']!r}",
                )
            self.assertEqual(
                stale_mark_identifier_re.findall(m_prompt),
                [],
                f"stale bare mark identifier found in rendered mark prompt for {m['name']!r}",
            )

    def test_evaluate_verdict_float_boundary_at_06026_vs_06025(self):
        relabel_ok = {
            'A': {'micro_share': 0.96, 'all_tasks_hold': True, 'holds': True},
            'B': {'micro_share': 0.94, 'all_tasks_hold': True, 'holds': True},
        }
        good_hyb_roles = {r: 0.68 for r in EXPECTED_HYBRID_ROLES}
        good_hyb_marks = {m: 0.72 for m in EXPECTED_HYBRID_MARKS}

        # Exact 0.6026 (delta = -0.0100 vs 0.6126) must NOT trigger F1 despite IEEE-754 drift
        v_exact = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.04,
            outside_B=0.04,
            outside_mean=0.04,
            hybrid_overall_role_kappa=0.61,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.6026,
            rolled_up_roles_passing=6,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.70,
        )
        self.assertFalse(v_exact['checks']['F1_rolled_up_role_degradation'])
        self.assertEqual(v_exact['verdict'], 'mixed / partial advance')

        # 0.6025 (delta = -0.0101 < -0.0100) MUST trigger F1
        v_below = exp.evaluate_verdict(
            total_sentences=1201,
            n_both_roles=1195,
            relabel_summary=relabel_ok,
            outside_A=0.04,
            outside_B=0.04,
            outside_mean=0.04,
            hybrid_overall_role_kappa=0.61,
            hybrid_roles_kappas=good_hyb_roles,
            hybrid_marks_kappas=good_hyb_marks,
            rolled_up_overall_role_kappa=0.6025,
            rolled_up_roles_passing=6,
            rolled_up_marks_passing=8,
            rolled_up_mean_mark_kappa=0.70,
        )
        self.assertTrue(v_below['checks']['F1_rolled_up_role_degradation'])
        self.assertEqual(v_below['verdict'], 'does not advance over v3')

    def test_verify_freeze_refuses_missing_or_empty_sha256_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fx = _make_synthetic_moves_fixture(root, n_elig_docs=13, stretches_per_doc=2, sents_per_stretch=2)
            out_dir = fx['moves'] / 'mv73-r313'
            prereg_path = root / 'd112_v4_hybrid_scheme.json'
            exp.freeze(
                moves_dir=fx['moves'],
                out_dir=out_dir,
                prereg_path=prereg_path,
                target_sentences=50,
                min_documents=13,
                views_override=fx['views'],
                areas_override=fx['area_of'],
                verify_pinned_upstream=False,
            )
            orig_prereg = json.loads(prereg_path.read_bytes())

            # 1. Missing freeze sha256 key must refuse
            missing_art = copy.deepcopy(orig_prereg)
            del missing_art['sha256']['scheme.json']
            _write_json(prereg_path, missing_art)
            with self.assertRaises(SystemExit) as cm1:
                exp.verify_freeze(out_dir, prereg_path=prereg_path)
            self.assertIn('scheme.json', str(cm1.exception))

            # 2. Empty freeze sha256 value must refuse
            empty_art = copy.deepcopy(orig_prereg)
            empty_art['sha256']['scheme.json'] = ''
            _write_json(prereg_path, empty_art)
            with self.assertRaises(SystemExit) as cm2:
                exp.verify_freeze(out_dir, prereg_path=prereg_path)
            self.assertIn('scheme.json', str(cm2.exception))

            # 3. Missing code_sha256 key must refuse
            missing_code = copy.deepcopy(orig_prereg)
            del missing_code['code_sha256']['d112_v4_hybrid_scheme.py']
            _write_json(prereg_path, missing_code)
            with self.assertRaises(SystemExit) as cm3:
                exp.verify_freeze(out_dir, prereg_path=prereg_path)
            self.assertIn('d112_v4_hybrid_scheme.py', str(cm3.exception))

            # 4. Empty code_sha256 value must refuse
            empty_code = copy.deepcopy(orig_prereg)
            empty_code['code_sha256']['d112_v4_hybrid_scheme.py'] = ''
            _write_json(prereg_path, empty_code)
            with self.assertRaises(SystemExit) as cm4:
                exp.verify_freeze(out_dir, prereg_path=prereg_path)
            self.assertIn('d112_v4_hybrid_scheme.py', str(cm4.exception))


if __name__ == '__main__':
    unittest.main()
