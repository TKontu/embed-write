"""Offline unit tests for experiments.d112_v3_scheme (MV-67 Step 1, D-112 v3)."""
from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from experiments import closed_labelling as cl
from experiments import d112_v2_scheme as v2
from experiments import d112_v3_scheme as exp


EXPECTED_ROLES = [
    'propose_or_recommend',
    'state_limitation_or_caveat',
    'compare_or_contrast',
    'define_or_classify',
    'describe_method_or_procedure',
    'report_finding_or_observation',
    'explain_mechanism_or_cause',
    'provide_background_or_context',
]

EXPECTED_MARKS = [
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

VERBATIM_V2_MARKS = (
    'hedged',
    'cites_source',
    'quantified',
    'evaluative',
    'comparative_or_contrastive',
    'causal_or_explanatory',
    'signposting_or_metadiscourse',
)

V3_CALIBRATED_MARKS = (
    'boosted',
    'scope_or_limitation',
)


def _make_fake_freezes_and_views(tmpdir: Path, *, num_docs: int = 24):
    """Build synthetic upstream freezes (MV-40/56/33/42/43/51/37/61/63/64) + views + areas."""
    moves = tmpdir / 'moves'
    for name in (
        'mv40-r313',
        'mv56-r313',
        'mv33-r313',
        'mv42-r313',
        'mv43-r313',
        'mv51-r313',
        'mv37-r313',
        'mv61-r313',
        'mv63-r313',
        'mv64-r313',
    ):
        (moves / name).mkdir(parents=True)

    def _stretch(doc: str, sec: str, start: int, end: int) -> dict:
        return {'section': [doc, sec], 'start': start, 'end': end}

    mv40_drawn = []
    mv56_drawn = []
    mv56_remainder = []
    mv64_stretches = []

    # Open-only stretches in MV-40 drawn (first 12 docs) and MV-56 drawn (next 12 docs),
    # plus 1 MV-64 stretch per doc to verify strict exclusion of MV-64 stretches.
    for i in range(num_docs):
        doc = f'D{i:02d}'
        mv64_open = _stretch(doc, f'mv64_open_{i}', 0, 14)
        mv64_stretches.append(mv64_open)
        if i < num_docs // 2:
            mv40_drawn.append(mv64_open)
        else:
            mv56_drawn.append(mv64_open)
        for k in range(3):
            item = _stretch(doc, f'open_{i}_{k}', 0, 12)
            if i < num_docs // 2:
                mv40_drawn.append(item)
            else:
                mv56_drawn.append(item)

    # Inject forbidden items into open-only pools
    mv40_drawn.append(_stretch('DMV33', 'sec_mv33_open', 0, 15))
    mv40_drawn.append(_stretch('DTEST', 'sec_test_open', 0, 15))
    mv40_drawn.append(_stretch('DMV42', 'sec_mv42_open', 0, 15))
    mv40_drawn.append(_stretch('DMV43', 'sec_mv43_open', 0, 15))
    mv56_drawn.append(_stretch('D05', 'sec_mv51_excl', 0, 15))
    mv56_drawn.append(_stretch('D06', 'sec_mv37_excl', 0, 15))

    # Unread post-MV-56 stretches for D00..D03 (plus MV-61 / MV-63 / MV-64 stretches to exclude)
    mv61_stretches = []
    mv63_stretches = []
    for i in range(4):
        doc = f'D{i:02d}'
        mv61_item = _stretch(doc, f'mv61_{i}', 0, 15)
        mv63_item = _stretch(doc, f'mv63_{i}', 0, 15)
        mv64_rem_item = _stretch(doc, f'mv64_rem_{i}', 0, 15)
        mv61_stretches.append(mv61_item)
        mv63_stretches.append(mv63_item)
        mv64_stretches.append(mv64_rem_item)
        mv56_remainder.append(mv61_item)
        mv56_remainder.append(mv63_item)
        mv56_remainder.append(mv64_rem_item)
        for k in range(4):
            mv56_remainder.append(_stretch(doc, f'unread_{i}_{k}', 0, 14))

    # Inject forbidden doc/section stretches into unread remainder too
    mv56_remainder.append(_stretch('DMV33', 'sec_mv33_rem', 0, 15))
    mv56_remainder.append(_stretch('DTEST', 'sec_test_rem', 0, 15))
    mv56_remainder.append(_stretch('DMV42', 'sec_mv42_rem', 0, 15))
    mv56_remainder.append(_stretch('DMV43', 'sec_mv43_rem', 0, 15))
    mv56_remainder.append(_stretch('D00', 'sec_mv51_excl', 0, 15))
    mv56_remainder.append(_stretch('D01', 'sec_mv37_excl', 0, 15))

    mv40 = {
        'discovery': {'drawn': len(mv40_drawn), 'order': mv40_drawn + mv56_drawn + mv56_remainder},
        'test': {'drawn': 1, 'order': [_stretch('DTEST', 't0', 0, 15)]},
    }
    mv56 = {
        'discovery': {'drawn': len(mv56_drawn), 'order': mv56_drawn + mv56_remainder},
    }
    mv33 = {'sections': [{'key': ['DMV33', 'sec_mv33_open'], 'sentences': 15}]}
    mv42 = {
        'population': {'set 1': {'documents': 1}, 'set 2': {'documents': 1}},
        'sections': [{'document': 'DMV42', 'section': 'sec_mv42_open'}],
    }
    mv43 = {'sections': [{'document': 'DMV43', 'heading': 'H'}]}
    mv51 = {
        'sections': [
            {'section': ['D05', 'sec_mv51_excl'], 'sentences': 15},
            {'section': ['D00', 'sec_mv51_excl'], 'sentences': 15},
        ]
    }
    mv37 = {
        'sections': [
            {'section': ['D06', 'sec_mv37_excl'], 'sentences': 15},
            {'section': ['D01', 'sec_mv37_excl'], 'sentences': 15},
        ]
    }

    (moves / 'mv40-r313' / 'freeze.json').write_text(json.dumps(mv40), encoding='utf-8')
    (moves / 'mv56-r313' / 'freeze.json').write_text(json.dumps(mv56), encoding='utf-8')
    (moves / 'mv33-r313' / 'freeze.json').write_text(json.dumps(mv33), encoding='utf-8')
    (moves / 'mv42-r313' / 'freeze.json').write_text(json.dumps(mv42), encoding='utf-8')
    (moves / 'mv43-r313' / 'freeze.json').write_text(json.dumps(mv43), encoding='utf-8')
    (moves / 'mv51-r313' / 'freeze.json').write_text(json.dumps(mv51), encoding='utf-8')
    (moves / 'mv37-r313' / 'freeze.json').write_text(json.dumps(mv37), encoding='utf-8')

    def _write_sections_jsonl(path: Path, items: list[dict]) -> None:
        lines = []
        for item in items:
            doc, sec = item['section']
            lines.append(
                json.dumps(
                    {
                        'doc': doc,
                        'section': sec,
                        'area': 'area-1',
                        'use': 'main',
                        'heading': f'Heading {sec}',
                        'paragraphs': [{'text': 'S.', 'frame': ['S.'] * item['end']}],
                        'stretch': [item['start'], item['end']],
                    }
                )
            )
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    _write_sections_jsonl(moves / 'mv61-r313' / 'sections.jsonl', mv61_stretches)
    _write_sections_jsonl(moves / 'mv63-r313' / 'sections.jsonl', mv63_stretches)
    _write_sections_jsonl(moves / 'mv64-r313' / 'sections.jsonl', mv64_stretches)

    views = {}
    areas = {}
    all_items = mv40_drawn + mv56_drawn + mv56_remainder + mv40['test']['order']
    for item in all_items:
        doc, sec = item['section']
        key = (doc, sec)
        n = item['end']
        sents = [f'Synthetic sentence {k} in section {sec} of {doc}.' for k in range(n)]
        views[key] = {
            'heading': f'Heading {sec}',
            'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
        }
        if doc.startswith('D') and doc[1:].isdigit():
            areas[doc] = f'area-{int(doc[1:]) % 6 + 1}'
        else:
            areas[doc] = 'area-9'

    return moves, views, areas


class TestD112V3Scheme(unittest.TestCase):
    def test_v3_scheme_completeness_8_roles_9_marks_and_synthetic_only(self):
        scheme = exp.build_v3_scheme()
        checked = cl.check_scheme(scheme)
        self.assertIs(checked, scheme)

        role_names = [r['name'] for r in scheme['roles']]
        mark_names = [m['name'] for m in scheme['marks']]
        self.assertEqual(role_names, EXPECTED_ROLES)
        self.assertNotIn('refute_or_reject', role_names)
        self.assertNotIn('state_assumption_or_premise', role_names)
        self.assertEqual(mark_names, EXPECTED_MARKS)

        for kind in ('roles', 'marks'):
            for cat in scheme[kind]:
                self.assertTrue(cat['definition'].strip(), f"{kind}:{cat['name']} missing definition")
                self.assertTrue(cat['test'].strip(), f"{kind}:{cat['name']} missing test")
                self.assertEqual(len(cat['examples']), 3, f"{kind}:{cat['name']} must have 3 positive examples")
                nm_count = len(cat.get('near_misses', []))
                self.assertIn(nm_count, (2, 3), f"{kind}:{cat['name']} must have 2-3 near-misses")
                self.assertGreaterEqual(len(cat.get('contrastive_boundaries', [])), 1)
                for ex in cat['examples']:
                    self.assertEqual(ex['doc'], 'synthetic-d112-v3')
                # No stale references to dropped roles as valid targets
                for cb in cat['contrastive_boundaries']:
                    self.assertNotIn(cb['against'], ('refute_or_reject', 'state_assumption_or_premise'))
                for nm in cat['near_misses']:
                    self.assertNotIn('-> refute_or_reject', nm['why_not'])
                    self.assertNotIn('-> state_assumption_or_premise', nm['why_not'])

        # Key role contrastive boundaries targeting MV-64's top confusion pairs
        roles_by_name = {r['name']: r for r in scheme['roles']}
        self.assertIn('explain_mechanism_or_cause', {
            b['against'] for b in roles_by_name['state_limitation_or_caveat']['contrastive_boundaries']
        })
        self.assertIn('provide_background_or_context', {
            b['against'] for b in roles_by_name['state_limitation_or_caveat']['contrastive_boundaries']
        })
        self.assertIn('explain_mechanism_or_cause', {
            b['against'] for b in roles_by_name['define_or_classify']['contrastive_boundaries']
        })
        self.assertIn('provide_background_or_context', {
            b['against'] for b in roles_by_name['report_finding_or_observation']['contrastive_boundaries']
        })
        self.assertIn('provide_background_or_context', {
            b['against'] for b in roles_by_name['describe_method_or_procedure']['contrastive_boundaries']
        })
        self.assertIn('explain_mechanism_or_cause', {
            b['against'] for b in roles_by_name['provide_background_or_context']['contrastive_boundaries']
        })

        # 7 passing marks preserved verbatim from MV-64; 2 sub-0.60 marks newly calibrated
        v2_marks = {m['name']: m for m in v2.build_v2_scheme()['marks']}
        v3_marks = {m['name']: m for m in scheme['marks']}
        for mname in VERBATIM_V2_MARKS:
            for field in ('definition', 'test', 'no', 'yes_line', 'contrastive_boundaries', 'near_misses'):
                self.assertEqual(v3_marks[mname][field], v2_marks[mname][field], f'{mname}.{field} diverged from v2')
            self.assertEqual(
                v3_marks[mname].get('threshold_calibration'),
                v2_marks[mname].get('threshold_calibration'),
                f'{mname}.threshold_calibration diverged from v2',
            )
            self.assertEqual(
                [e['text'] for e in v3_marks[mname]['examples']],
                [e['text'] for e in v2_marks[mname]['examples']],
                f'{mname}.examples texts diverged from v2',
            )

        for mname in V3_CALIBRATED_MARKS:
            self.assertTrue(v3_marks[mname].get('threshold_calibration', '').strip())
            self.assertEqual(len(v3_marks[mname]['near_misses']), 3)

    def test_prompt_builders_include_v3_calibration_rules(self):
        scheme = exp.build_v3_scheme()
        sample_view = {
            'heading': 'Results',
            'paragraphs': [{'text': 'A synthetic sentence.', 'frame': ['A synthetic sentence.']}],
        }

        rp = exp.build_role_prompt(sample_view, (0, 1), scheme)
        self.assertIn('Own-Work vs Prior/General-Knowledge', rp)
        self.assertIn('Limitation-Priority Rule', rp)
        self.assertIn('Background-Exclusion & Causal-Link Rule', rp)
        self.assertNotIn('refute_or_reject', rp)
        self.assertNotIn('state_assumption_or_premise', rp)
        self.assertIn('Contrastive boundary rules', rp)
        self.assertIn('Near-miss examples', rp)

        marks_by_name = {m['name']: m for m in scheme['marks']}
        for mname in ('hedged', 'boosted', 'comparative_or_contrastive', 'scope_or_limitation'):
            mp = exp.build_mark_prompt(sample_view, (0, 1), marks_by_name[mname])
            self.assertIn('Positive-Threshold Calibration', mp)
            self.assertIn('Contrastive boundary rules', mp)
            self.assertIn('Examples of yes', mp)
            self.assertIn('Near-miss examples of no', mp)

        mp_quant = exp.build_mark_prompt(sample_view, (0, 1), marks_by_name['quantified'])
        self.assertIn('Contrastive boundary rules', mp_quant)
        self.assertIn('Examples of yes', mp_quant)
        self.assertIn('Near-miss examples of no', mp_quant)

    def test_parse_roles_and_parse_marks_edge_cases(self):
        reply_roles = '1. propose_or_recommend\n2. OTHER\n3. report_finding_or_observation\n4. unknown_label\n'
        parsed_r = exp.parse_roles(reply_roles, 5, EXPECTED_ROLES)
        self.assertEqual(parsed_r, [1, 0, 6, None, None])

        # Dropped roles must parse as None (unrecognized)
        self.assertEqual(exp.parse_roles('1. refute_or_reject\n', 1, EXPECTED_ROLES), [None])
        self.assertEqual(exp.parse_roles('1. state_assumption_or_premise\n', 1, EXPECTED_ROLES), [None])
        self.assertEqual(exp.parse_roles('', 3, EXPECTED_ROLES), [None, None, None])

        reply_marks = '1. yes\n2. NO\n3. unsure\n4. maybe\n'
        self.assertEqual(exp.parse_marks(reply_marks, 5), ['yes', 'no', 'unsure', None, None])
        self.assertEqual(exp.parse_marks('', 2), [None, None])

    def test_check_dual_local_config_guards_direct_refusals(self):
        """Directly test non-local provider, non-local URL, and invalid alias guards (F2)."""
        valid = exp.build_config()
        checked = exp.check_dual_local_config(valid)
        self.assertIs(checked, valid)

        # 1. Non-local provider
        bad_provider = copy.deepcopy(valid)
        bad_provider['readers'][0]['provider'] = 'openai'
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(bad_provider)
        self.assertIn('local provider', str(cm.exception))

        # 2. Non-local base_url
        bad_url = copy.deepcopy(valid)
        bad_url['readers'][1]['base_url'] = 'https://api.openai.com/v1'
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(bad_url)
        self.assertIn('base_url', str(cm.exception))

        # 3. Non-null price / cap_usd
        bad_price = copy.deepcopy(valid)
        bad_price['readers'][0]['price'] = [1.0, 2.0]
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(bad_price)
        self.assertIn('base_url', str(cm.exception))

        # 4. Invalid aliases: cloud model, wrong card prefix, split alias
        for bad_alias in ('gpt-4o', 'deepseek-chat', 'c1.gemma-26b', 'c0.gemma-26b-split'):
            bad_model = copy.deepcopy(valid)
            bad_model['readers'][0]['model'] = bad_alias
            with self.assertRaises(SystemExit) as cm:
                exp.check_dual_local_config(bad_model)
            self.assertIn('c0. or c2.', str(cm.exception))

        # 5. Same card on both readers
        same_card = copy.deepcopy(valid)
        same_card['readers'][1]['model'] = 'c0.qwen3.8-27b-hq'
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(same_card)
        self.assertIn('independent cards c0 and c2', str(cm.exception))

        # 6. Same model on both readers
        same_model = copy.deepcopy(valid)
        same_model['readers'][1]['model'] = same_model['readers'][0]['model']
        with self.assertRaises(SystemExit) as cm:
            exp.check_dual_local_config(same_model)
        self.assertIn('same model', str(cm.exception))

    def test_multidoc_selection_disjointness_including_mv64_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, _, _ = _make_fake_freezes_and_views(root, num_docs=24)

            self.assertEqual(exp.MIN_DOCUMENTS, 14)
            selected, meta = exp.select_multidoc_discovery_stretches(
                moves,
                target_sentences=500,
                min_documents=exp.MIN_DOCUMENTS,
            )
            selected_repeat, meta_repeat = exp.select_multidoc_discovery_stretches(
                moves,
                target_sentences=500,
                min_documents=exp.MIN_DOCUMENTS,
            )
            self.assertEqual(selected, selected_repeat)
            self.assertEqual(meta, meta_repeat)

            drawn_docs = {sec[0] for sec, _, _ in selected}
            drawn_secs = {sec for sec, _, _ in selected}

            # Strict 0-overlap assertions across all 9 excluded sources (including MV-64)
            self.assertNotIn('DMV33', drawn_docs)
            self.assertNotIn('DTEST', drawn_docs)
            self.assertNotIn('DMV42', drawn_docs)
            self.assertNotIn('DMV43', drawn_docs)
            self.assertNotIn(('D05', 'sec_mv51_excl'), drawn_secs)
            self.assertNotIn(('D00', 'sec_mv51_excl'), drawn_secs)
            self.assertNotIn(('D06', 'sec_mv37_excl'), drawn_secs)
            self.assertNotIn(('D01', 'sec_mv37_excl'), drawn_secs)
            self.assertTrue(all(not sec[1].startswith('mv61_') for sec, _, _ in selected))
            self.assertTrue(all(not sec[1].startswith('mv63_') for sec, _, _ in selected))
            self.assertTrue(all(not sec[1].startswith('mv64_') for sec, _, _ in selected))

            # Multi-doc stratification >= 14 docs (MIN_DOCUMENTS) and sentence target reached
            self.assertGreaterEqual(len(drawn_docs), exp.MIN_DOCUMENTS)
            self.assertGreaterEqual(meta['selected']['sentences'], 500)
            self.assertEqual(meta['selected']['documents'], len(drawn_docs))

            # Unread post-MV-56 stretches prioritized before open-only stretches for D00..D03
            for i in range(4):
                doc = f'D{i:02d}'
                doc_secs = [sec[1] for sec, _, _ in selected if sec[0] == doc]
                self.assertTrue(doc_secs, f'expected {doc} to be selected')
                self.assertTrue(doc_secs[0].startswith('unread_'), f'expected unread first for {doc}, got {doc_secs}')

            # Transparent unread vs open-only accounting sums to total
            u_cnt = meta['source_breakdown']['unread_post_mv56']['stretches']
            o_cnt = meta['source_breakdown']['mv40_mv56_open_only']['stretches']
            self.assertGreater(u_cnt, 0)
            self.assertGreater(o_cnt, 0)
            self.assertEqual(u_cnt + o_cnt, meta['selected']['stretches'])

            # All 9 exclusion overlaps are explicitly 0
            excl = meta['exclusions']
            for key in (
                'mv33_docs_overlap',
                'test_half_docs_overlap',
                'mv42_docs_overlap',
                'mv43_docs_overlap',
                'mv51_sections_overlap',
                'mv37_sections_overlap',
                'mv61_stretches_overlap',
                'mv63_stretches_overlap',
                'mv64_stretches_overlap',
            ):
                self.assertEqual(excl[key], 0, f'expected 0 for {key}')
            self.assertEqual(excl['mv64_stretches_excluded'], 28)

    def test_freeze_zero_requests_privacy_stdout_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, views, areas = _make_fake_freezes_and_views(root, num_docs=24)
            out_dir = moves / 'mv67-r313'
            prereg_path = root / 'd112_v3_expanded_scheme.json'

            buf = io.StringIO()
            with redirect_stdout(buf):
                summary = exp.freeze(
                    moves_dir=moves,
                    out_dir=out_dir,
                    prereg_path=prereg_path,
                    target_sentences=500,
                    min_documents=exp.MIN_DOCUMENTS,
                    views_override=views,
                    areas_override=areas,
                )
            stdout_text = buf.getvalue()

            # Private files exist, zero journal files, zero model requests
            for fname in ('scheme.json', 'config.json', 'sections.jsonl', 'freeze.json'):
                self.assertTrue((out_dir / fname).is_file(), f'missing {fname}')
            self.assertTrue((out_dir / 'run' / 'plan.json').is_file())
            self.assertEqual(list((out_dir / 'run').glob('requests-*.jsonl')), [])
            self.assertEqual(summary['model_requests_sent'], 0)
            self.assertEqual(summary['cloud_spend_usd'], 0.0)

            # Config checks: local c0 + c2, bootstrap 2000 resamples seed 67001, pass bars
            cfg = json.loads((out_dir / 'config.json').read_text(encoding='utf-8'))
            self.assertEqual([r['model'] for r in cfg['readers']], ['c0.gemma-26b', 'c2.qwen3.8-27b-hq'])
            self.assertEqual(cfg['gates']['bootstrap']['seed'], 67001)
            self.assertEqual(cfg['gates']['bootstrap']['resamples'], 2000)
            self.assertEqual(cfg['gates']['bootstrap']['unit'], 'whole_document')
            self.assertEqual(cfg['gates']['bootstrap']['ci'], 0.95)
            self.assertEqual(cfg['gates']['kappa']['least'], 0.60)
            self.assertEqual(cfg['gates']['outside']['most'], 0.25)
            self.assertEqual(cfg['gates']['relabel']['share'], 0.10)
            self.assertEqual(cfg['gates']['relabel']['least'], 0.85)

            # Privacy: zero doc IDs or corpus text in preregistration, summary JSON, or stdout
            prereg_text = prereg_path.read_text(encoding='utf-8')
            summary_text = json.dumps(summary)
            for blob in (prereg_text, summary_text, stdout_text):
                for doc_id in ('D00', 'D01', 'D12', 'D23', 'DMV33', 'DTEST', 'DMV42', 'DMV43'):
                    self.assertNotIn(f'"{doc_id}"', blob)
                self.assertNotIn('Synthetic sentence 0 in section', blob)

            # Step 2 contract explicitly documents F1, F2, and GQ_LEASE_ID/GQ_LEASE recording
            prereg_obj = json.loads(prereg_text)
            self.assertIn('step2_contract', prereg_obj)
            self.assertIn('partial', prereg_obj['step2_contract']['f1_partial_parse_handling'].lower())
            self.assertIn('guard', prereg_obj['step2_contract']['f2_guard_unit_tests'].lower())
            self.assertIn('GQ_LEASE_ID', prereg_obj['step2_contract']['gq_lease_recording'])
            self.assertIn('GQ_LEASE', prereg_obj['step2_contract']['gq_lease_recording'])

            # Determinism across repeated runs
            out_dir2 = moves / 'mv67-r313-repeat'
            prereg_path2 = root / 'd112_v3_expanded_scheme_2.json'
            summary2 = exp.freeze(
                moves_dir=moves,
                out_dir=out_dir2,
                prereg_path=prereg_path2,
                target_sentences=500,
                min_documents=exp.MIN_DOCUMENTS,
                views_override=views,
                areas_override=areas,
            )
            self.assertEqual(summary['sha256'], summary2['sha256'])


if __name__ == '__main__':
    unittest.main()
