"""Offline unit tests for experiments.d112_expanded_scheme (MV-63 Part A)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments import closed_labelling as cl
from experiments import d112_expanded_scheme as exp


def _make_fake_freezes_and_views(tmpdir: Path):
    """Build synthetic MV-40/MV-56/MV-33/MV-42/MV-43/MV-51/MV-37 freezes + views + areas."""
    moves = tmpdir / 'moves'
    for name in ('mv40-r313', 'mv56-r313', 'mv33-r313', 'mv42-r313', 'mv43-r313', 'mv51-r313', 'mv37-r313'):
        (moves / name).mkdir(parents=True)

    # 8 discovery docs (D0..D7), 1 MV-33 doc (DMV33), 1 test-half doc (DTEST), 1 MV-43 doc (DMV43)
    # Build 40 stretches in mv56 remainder across D0..D7, plus excluded docs/sections
    def _stretch(doc, sec, start, end):
        return {'section': [doc, sec], 'start': start, 'end': end}

    mv40_disc_drawn = [_stretch('D0', 's0', 0, 10)]
    mv56_drawn = [_stretch('D0', 's1', 0, 10)]

    remainder = []
    # Front half (indices 0..19): D0..D3 (simulating MV-61 front slice)
    for i in range(20):
        d = f'D{i % 4}'
        remainder.append(_stretch(d, f'front_{i}', 0, 15))
    # Insert forbidden items inside tail half to test strict exclusion
    remainder.append(_stretch('DMV33', 'sec_mv33', 0, 15))
    remainder.append(_stretch('DTEST', 'sec_test', 0, 15))
    remainder.append(_stretch('DMV43', 'sec_mv43', 0, 15))
    remainder.append(_stretch('D4', 'sec_mv51', 0, 15))
    remainder.append(_stretch('D5', 'sec_mv37', 0, 15))
    # Valid tail half (indices 25..44): D4..D7, 20 stretches * 15 sents = 300 sents
    for i in range(20):
        d = f'D{4 + (i % 4)}'
        remainder.append(_stretch(d, f'tail_{i}', 0, 15))

    mv40 = {
        'discovery': {'drawn': 1, 'order': mv40_disc_drawn + mv56_drawn + remainder},
        'test': {'drawn': 1, 'order': [_stretch('DTEST', 't0', 0, 15)]},
    }
    mv56 = {
        'discovery': {'drawn': 1, 'order': mv56_drawn + remainder},
    }
    mv33 = {'sections': [{'key': ['DMV33', 'sec_mv33'], 'sentences': 15}]}
    mv42 = {'population': {'set 1': {'documents': 1}, 'set 2': {'documents': 1}}}
    mv43 = {'sections': [{'document': 'DMV43', 'heading': 'H'}]}
    mv51 = {'sections': [{'section': ['D4', 'sec_mv51'], 'sentences': 15}]}
    mv37 = {'sections': [{'section': ['D5', 'sec_mv37'], 'sentences': 15}]}

    (moves / 'mv40-r313' / 'freeze.json').write_text(json.dumps(mv40), encoding='utf-8')
    (moves / 'mv56-r313' / 'freeze.json').write_text(json.dumps(mv56), encoding='utf-8')
    (moves / 'mv33-r313' / 'freeze.json').write_text(json.dumps(mv33), encoding='utf-8')
    (moves / 'mv42-r313' / 'freeze.json').write_text(json.dumps(mv42), encoding='utf-8')
    (moves / 'mv43-r313' / 'freeze.json').write_text(json.dumps(mv43), encoding='utf-8')
    (moves / 'mv51-r313' / 'freeze.json').write_text(json.dumps(mv51), encoding='utf-8')
    (moves / 'mv37-r313' / 'freeze.json').write_text(json.dumps(mv37), encoding='utf-8')

    views = {}
    areas = {}
    all_items = mv40_disc_drawn + mv56_drawn + remainder + mv40['test']['order']
    for item in all_items:
        doc, sec = item['section']
        key = (doc, sec)
        n = item['end']
        sents = [f'Synthetic sentence {k} in section {sec} of {doc}.' for k in range(n)]
        views[key] = {
            'heading': f'Heading {sec}',
            'paragraphs': [{'text': ' '.join(sents), 'frame': sents}],
        }
        areas[doc] = f'area-{int(doc[1]) % 3 + 1}' if doc.startswith('D') and doc[1:].isdigit() else 'area-9'

    return moves, views, areas


class TestD112ExpandedScheme(unittest.TestCase):
    def test_scheme_completeness_and_closed_labelling_compatibility(self):
        scheme = exp.build_scheme()
        # Must pass closed_labelling.check_scheme untouched
        checked = cl.check_scheme(scheme)
        self.assertIs(checked, scheme)

        # Target counts: 9-12 roles, 8-10 marks
        self.assertGreaterEqual(len(scheme['roles']), 9)
        self.assertLessEqual(len(scheme['roles']), 12)
        self.assertGreaterEqual(len(scheme['marks']), 8)
        self.assertLessEqual(len(scheme['marks']), 10)

        # Every role and mark has operational definition, binary test, contrastive_boundaries,
        # 2-3 positive examples, and >=2 near_misses
        for kind in ('roles', 'marks'):
            for cat in scheme[kind]:
                self.assertTrue(cat['definition'].strip(), f"{kind}:{cat['name']} missing definition")
                self.assertTrue(cat['test'].strip(), f"{kind}:{cat['name']} missing test")
                self.assertIn(len(cat['examples']), (2, 3), f"{kind}:{cat['name']} needs 2-3 positive examples")
                self.assertGreaterEqual(len(cat.get('near_misses', [])), 2, f"{kind}:{cat['name']} needs >=2 near_misses")
                self.assertGreaterEqual(len(cat.get('contrastive_boundaries', [])), 1, f"{kind}:{cat['name']} needs contrastive boundaries")
                for ex in cat['examples']:
                    self.assertEqual(ex['doc'], 'synthetic-d112')

        # Repaired boosted and evaluative marks must both be present with explicit mutual boundary
        mark_names = {m['name']: m for m in scheme['marks']}
        self.assertIn('boosted', mark_names)
        self.assertIn('evaluative', mark_names)
        boosted_against = {b['against'] for b in mark_names['boosted']['contrastive_boundaries']}
        self.assertIn('evaluative', boosted_against)

        # Strengthened prompt builders include definitions, contrastive boundaries, examples, and near misses
        sample_view = {'heading': 'Results', 'paragraphs': [{'text': 'A test sentence.', 'frame': ['A test sentence.']}]}
        rp = exp.build_role_prompt(sample_view, (0, 1), scheme)
        self.assertIn('Contrastive boundary rules', rp)
        self.assertIn('Near-miss', rp)
        self.assertIn('Do NOT default to other', rp)

        mp = exp.build_mark_prompt(sample_view, (0, 1), mark_names['boosted'])
        self.assertIn('Contrastive boundary', mp)
        self.assertIn('Near-miss', mp)
        self.assertIn('Examples of yes', mp)

    def test_disjoint_reverse_tail_selection_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, views, areas = _make_fake_freezes_and_views(root)

            selected, meta = exp.select_disjoint_tail_stretches(moves, target_sentences=120)
            drawn_docs = {sec[0] for sec, _, _ in selected}
            drawn_secs = {sec for sec, _, _ in selected}

            # Zero overlap with excluded docs & sections
            self.assertNotIn('DMV33', drawn_docs)
            self.assertNotIn('DTEST', drawn_docs)
            self.assertNotIn('DMV43', drawn_docs)
            self.assertNotIn(('D4', 'sec_mv51'), drawn_secs)
            self.assertNotIn(('D5', 'sec_mv37'), drawn_secs)

            # Drawn strictly from tail half (no front_* sections!)
            self.assertTrue(all(sec[1].startswith('tail_') for sec, _, _ in selected))
            self.assertGreaterEqual(meta['selected']['sentences'], 120)
            self.assertGreaterEqual(meta['selected']['documents'], 2)
            self.assertEqual(meta['exclusions']['mv33_docs_overlap'], 0)
            self.assertEqual(meta['exclusions']['test_half_docs_overlap'], 0)
            self.assertEqual(meta['exclusions']['mv43_docs_overlap'], 0)

    def test_deterministic_freeze_plan_zero_requests_and_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            moves, views, areas = _make_fake_freezes_and_views(root)
            out_dir = moves / 'mv63-r313'
            prereg_path = root / 'd112_expanded_scheme.json'

            summary = exp.freeze(
                moves_dir=moves,
                out_dir=out_dir,
                prereg_path=prereg_path,
                target_sentences=120,
                views_override=views,
                areas_override=areas,
            )

            # Expected private files exist, NO journal files exist (0 model requests!)
            for fname in ('scheme.json', 'config.json', 'sections.jsonl', 'freeze.json'):
                self.assertTrue((out_dir / fname).is_file(), f'missing {fname}')
            self.assertTrue((out_dir / 'run' / 'plan.json').is_file())
            self.assertEqual(list((out_dir / 'run').glob('requests-*.jsonl')), [])
            self.assertEqual(summary['model_requests_sent'], 0)

            # Config names c0.gemma-26b and c2.qwen3.8-27b-hq with local provider and null cloud fields
            cfg = json.loads((out_dir / 'config.json').read_text(encoding='utf-8'))
            self.assertEqual([r['model'] for r in cfg['readers']], ['c0.gemma-26b', 'c2.qwen3.8-27b-hq'])
            for r in cfg['readers']:
                self.assertEqual(r['provider'], 'local')
                self.assertIsNone(r['base_url'])
                self.assertIsNone(r['price'])
                self.assertIsNone(r['cap_usd'])

            # Tracked preregistration JSON contains ZERO private doc IDs or corpus text
            prereg_text = prereg_path.read_text(encoding='utf-8')
            for doc_id in ('D0', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'D7', 'DMV33', 'DTEST', 'DMV43'):
                self.assertNotIn(f'"{doc_id}"', prereg_text)
            self.assertNotIn('Synthetic sentence 0 in section', prereg_text)

            # Deterministic repeat in a fresh dir gives identical plan/scheme/config/sections hashes
            out_dir2 = moves / 'mv63-r313-repeat'
            prereg_path2 = root / 'd112_expanded_scheme_2.json'
            summary2 = exp.freeze(
                moves_dir=moves,
                out_dir=out_dir2,
                prereg_path=prereg_path2,
                target_sentences=120,
                views_override=views,
                areas_override=areas,
            )
            self.assertEqual(summary['sha256'], summary2['sha256'])


if __name__ == '__main__':
    unittest.main()
