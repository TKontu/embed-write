"""EP-01, EP-09 and EP-15 end to end on a stub embedder and a synthetic corpus (LLM-built); offline.

``python -m tests.test_epistemic_dims write-example`` writes the tracked version 2 example from the
same synthetic run."""
import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_examples as ex
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_results as er
from experiments import epistemic_stats as es
from experiments.annotation_sample import document_sentences
from service.normalize import l2_normalize
from service.vectors import LevelVector


class StubEmbedder:
    """Coordinate j is the version 3 marker score of dimension j plus hashed noise, with a planted overlap.

    inferred_observed has no coordinate of its own: it leans on that of general_particular."""

    model_id, model_version, dims = 'stub', '1', 12

    def embed(self, texts, level):
        out = []
        for t in texts:
            rng = random.Random(t)
            v = [rng.gauss(0, 0.2) for _ in range(self.dims)]
            m = em.score(t, 3)
            v[0] += 2 * m['attribution_frame']['high']
            v[1] += 2 * m['stance_other_own']['score']
            v[2] += m['general_particular']['score'] + 0.5 * m['inferred_observed']['score']
            v[3] += m['prescriptive_descriptive']['score']
            v[4] += 2 * m['hedged_asserted']['score']
            v[-1] += 1
            out.append(LevelVector(level, l2_normalize(v)))
        return out


PARTS = ('Perhaps the lamp near the gate is old', 'We believe that the old door is dry',
         'Crews should check the long fence', 'The wall contains six grey stones',
         'The note by Marlow stated that the roof is safe', 'Critics claim that the beam is weak',
         'The crew observed a crack in the beam', 'It follows that the pump is off', 'A gate often rusts in the long run',
         'The gate at the mill was closed', 'Our lamp hangs over the gate', 'The road runs past the wall',
         'This narrow path leads to the river')


def corpus(root, docs=9, sentences=40):
    frame = []
    for d in range(docs):
        rng, doc = random.Random(d), f'area{d % 3}/doc{d}.md'
        body = [f'{rng.choice(PARTS)} {d}-{i}; {rng.choice(PARTS).lower()}.' for i in range(sentences)]
        body[1] = 'The same notice hangs beside every door in the hall.'  # a duplicate across documents
        body[2] = f'4711 8{d} 90 12 77 ... 33'  # conversion debris
        text = '# One\n\n' + ' '.join(body[:20]) + '\n\n# Two\n\n' + ' '.join(body[20:]) + '\n'
        path = root / 'converted' / doc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        rows = document_sentences(doc, text, {})
        for i, r in enumerate(rows):
            if i == 5:
                continue  # a sentence the frame dropped
            frame.append({'sentence_id': r['sentence_id'], 'doc_id': doc, 'area': f'area{d % 3}',
                          'text': r['text'], 'pos': i / len(rows), 'context': {
                              'previous': rows[i - 1]['text'] if i else '',
                              'next': rows[i + 1]['text'] if i + 1 < len(rows) else ''}})
    path = root / 'frame.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in frame) + '\n')
    return path, len(frame)


def synthetic_run(root, draws=60, nulls=20, deletions=25):
    """(paths, sentence count, metrics, results) of a full stub run under ``root``."""
    root = Path(root)
    paths = out, reuse, before, raw, _, model = [root / n for n in ('new', 'old', 'r313', 'raw', 'frame.jsonl', 'model')]
    for path in (raw, model, before):
        path.mkdir()
    (model / 'model.onnx').write_text('stub')
    (raw / 'stub.jsonl').write_text('{}\n')
    paths[4], n = corpus(root)
    stub = StubEmbedder()
    with contextlib.redirect_stdout(io.StringIO()):
        ec.build_units(paths[4], root / 'converted', reuse, 0.5)
        ec.embed_units(reuse, stub, ('sentence',))
        dims.store_pairs(before, [r for d in em.DIMENSIONS for r in ep.load_pairs(d, 'r313')], stub)
        (before / 'metrics.json').write_text(json.dumps(
            {'shapes': {}, 'units': {'sentence': {}}, 'matrices': {'sentence': {}}}))
        (before / 'freeze.json').write_text(json.dumps({
            'reused': {n: ec.sha256(reuse / n) for n in ('units-sentence.jsonl', 'vectors-sentence.npy')},
            'pair_vectors': {n: ec.sha256(before / n) for n in ('pair-vectors.npy', 'pair-vectors.json')},
            'model_sha256': dims.model_files(model)}))
        dims.embed_pairs(out, reuse, stub)
        dims.freeze(*paths)
        metrics, results = dims.run(*paths, stub, draws=draws, nulls=nulls, deletions=deletions)
    return paths, n, metrics, results


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.paths, cls.n, cls.metrics, cls.results = synthetic_run(cls.tmp.name)
        cls.out, cls.reuse, cls.before, cls.raw, cls.frame, cls.model = cls.paths
        cls.new = cls.metrics['sets']['ep15']

    def test_run_and_tracked_example_pass_the_same_checker(self):
        written = json.loads((self.out / 'results.json').read_text())
        self.assertEqual(written, self.results)
        example = json.loads(er.EXAMPLE.read_text())
        er.check(written)
        er.check(example)
        self.assertEqual(set(written), set(example))
        self.assertEqual([d['id'] for d in example['dimensions']], list(em.AXES))

    def test_checker_refuses_broken_files(self):
        def broken(change):
            r = copy.deepcopy(self.results)
            change(r)
            return r
        for name, change in {
                'version': lambda r: r.update(version=1),
                'null without reason': lambda r: r['position'].pop('not_defined'),
                'unknown shape': lambda r: r['dimensions'][0].update(shape='good'),
                'dimension left out': lambda r: r['dimensions'].pop(),
                'unit not in basis': lambda r: r['basis']['units'].update(clause=3),
                'missing field': lambda r: r['dimensions'][0]['units']['sentence'].pop('margin'),
                'matrix size': lambda r: r['cross_agreement']['spearman'].pop(),
                'pole_measured on disagree': lambda r: r['dimensions'][0]['example_groups']['disagree']
                    .update(pole_measured=True),
                'group count': lambda r: r['dimensions'][0]['examples'].pop()}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                er.check(broken(change))

    def test_duplicates_are_removed_from_the_figures_and_counted(self):
        self.assertEqual(self.metrics['deduplication']['removed'], 8)  # nine documents hold the same sentence
        self.assertEqual(self.results['basis']['units'], {'sentence': self.n - 8})
        self.assertEqual(self.new['dimensions']['hedged_asserted']['n'], self.n - 8)

    def test_planted_dimension_passes_the_distinct_rule(self):
        got = self.new['dimensions']['hedged_asserted']
        self.assertEqual(self.new['shapes']['hedged_asserted']['shape'], 'one_sided_high')
        self.assertIsNone(got['poles']['free_vs_low']['auc'])  # no markers for the asserted pole
        for m in ('margin', 'row_margin'):
            self.assertGreater(got[m]['ci'][0], 0)
        self.assertGreater(got['poles']['high_vs_free']['within_document_ci'][0], 0.5)

    def test_planted_overlap_is_caught_by_more_than_one_condition(self):
        got = self.new['shapes']['inferred_observed']
        self.assertEqual(got['shape'], 'not_distinct')
        self.assertIn('score', got['failed'])
        self.assertIn('leakage', got['failed'])
        self.assertIn('general_particular', got['reason'])
        shown = {d['id']: d for d in self.results['dimensions']}['inferred_observed']
        self.assertEqual((shown['shape'], self.results['provisional_splits']), ('not_distinct', []))

    def test_three_sets_and_the_left_out_variants_are_reported(self):
        self.assertEqual(list(self.metrics['sets']), list(dims.COMPARED))
        self.assertEqual(list(self.metrics['sets']['r313']['dimensions']), list(em.DIMENSIONS))
        twins = self.metrics['sets']['r313_new_markers']['dimensions']
        self.assertNotEqual(twins[ep.FRAME]['margin']['other'], ep.STANCE)  # one direction, not compared
        self.assertEqual(len(self.metrics['left_out']), 6)
        for got in self.metrics['left_out'].values():
            self.assertEqual(list(got), list(em.AXES))

    def test_deleting_markers_closes_the_gap_and_random_words_do_not(self):
        got = self.metrics['deletion']['ep15']
        self.assertEqual(set(got['hedged_asserted']), {'high'})
        self.assertEqual(set(got['attribution_frame']), {'high'})
        for d in ('hedged_asserted', 'attribution_frame'):
            self.assertGreater(got[d]['high']['closed_by_deletion'], .6)
            self.assertLess(got[d]['high']['closed_by_random_words'], .4)

    def test_example_groups_are_capped_and_marker_free_where_they_say_so(self):
        for d in self.results['dimensions']:
            self.assertEqual(set(d['example_groups']), set(ex.KINDS))
            for e in d['examples']:
                self.assertFalse(ex.is_debris(e['text']))
                if e['kind'].startswith('free'):
                    self.assertEqual((e['marker_hits'], e['marker_score']), ([], 0.0))
            for kind in ex.KINDS:
                areas = [e['area'] for e in d['examples'] if e['kind'] == kind]
                self.assertLessEqual(max(map(areas.count, areas), default=0), 2)

    def test_stored_vectors_are_checked_against_the_model(self):
        self.assertGreater(self.metrics['pairs']['stored_vectors_lowest_cosine'], 0.9999)

    def test_run_refuses_after_a_change(self):
        for path, refused in ((self.model / 'model.onnx', 'model_sha256'), (self.raw / 'stub.jsonl', 'raw_pairs'),
                              (self.out / 'pair-vectors.json', 'pair_vectors'), (self.frame, 'frame_sha256')):
            saved = path.read_bytes()
            try:
                path.write_bytes(saved + b' ')
                with self.assertRaisesRegex(SystemExit, refused):
                    dims.check_freeze(*self.paths)
            finally:
                path.write_bytes(saved)
        for path in (self.reuse / 'units-sentence.jsonl', self.before / 'pair-vectors.npy'):
            saved = path.read_bytes()
            try:
                path.write_bytes(saved + b'\n')
                with self.assertRaisesRegex(SystemExit, 'run r313'):
                    dims.reused_files(self.reuse, self.before)
            finally:
                path.write_bytes(saved)
        dims.check_freeze(*self.paths)

    def test_freeze_names_its_files_and_ignores_other_modules(self):
        names = set(json.loads((self.out / 'freeze.json').read_text())['files'])
        for n in ('epistemic_dims.py', 'epistemic_markers.py', 'epistemic_pairs.py', 'epistemic_units.py',
                  'data/epistemic_lexicons.json', 'data/epistemic_contrast/ep15/stance_other_own.jsonl',
                  'data/epistemic_contrast/r313/hedged_asserted.jsonl'):
            self.assertIn(f'experiments/{n}', names)
        self.assertFalse({n for n in names if 'structure' in n or 'frame.py' in n})
        with mock.patch.object(dims, 'FILES', (Path(self.frame),)), mock.patch.object(dims, 'HERE', self.frame.parent / 'x'):
            self.assertEqual(list(dims.frozen_files()), ['frame.jsonl'])

    def test_marker_sample_is_seeded_and_bounded(self):
        hits, free = dims.marker_sample(self.reuse, 5, 4)
        self.assertEqual((hits, free), dims.marker_sample(self.reuse, 5, 4))
        self.assertEqual(len(hits['epistemic_adverbs']['sample']), 4)
        self.assertGreater(hits['epistemic_adverbs']['total'], 4)
        for e in free['hedged_asserted']['sample']:
            self.assertEqual(em.score(e['text'], 3)['hedged_asserted']['hits'], [])
        only, none = dims.marker_sample(self.reuse, 5, 4, ['past_events'])
        self.assertEqual((list(only), none), (['past_events'], {}))


class RuleTests(unittest.TestCase):
    def test_example_rule_caps_and_marker_free_deciles(self):
        rng = np.random.default_rng(0)
        doc, area = np.repeat(np.arange(12), 50), np.repeat(np.arange(4), 150)
        m, d = np.round(rng.normal(size=600)), rng.normal(size=600)
        free, usable = m == 0, rng.random(600) > .1
        got = ex.pick(m, d, free, usable, doc, area, 7)
        self.assertEqual(set(got), set(ex.KINDS))
        for kind, g in got.items():
            rows = g['rows']
            self.assertEqual((len(rows), len(set(doc[rows]))), (5, 5), kind)
            self.assertLessEqual(np.bincount(area[rows]).max(), 2)
            self.assertTrue(usable[rows].all())
        self.assertTrue(free[got['free_high']['rows']].all() and free[got['free_low']['rows']].all())
        self.assertGreaterEqual(d[got['free_high']['rows']].min(), np.quantile(d, .89))
        self.assertLessEqual(d[got['free_low']['rows']].max(), np.quantile(d, .11))
        self.assertEqual(got, ex.pick(m, d, free, usable, doc, area, 7))
        none = ex.pick(m, d, free & False, usable, doc, area, 7)
        self.assertEqual(none['free_high'], {'rows': [], 'candidates': 0})

    def test_debris_rule(self):
        for text in ('Too few words here.', '12 33 (4) 88 ... 7 a few words are left here now 99 1 2 3',
                     'T h e w a l l is old and wide', 'The wall \ufffd is old and wide today.'):
            self.assertTrue(ex.is_debris(text), text)
        self.assertFalse(ex.is_debris('The wall near the gate is 12 m long.'))

    def test_coherence_mixed_and_gap(self):
        parts = np.array([2., -2., 0., 0.])
        has, mixed, gap, multi = dims.coherence(
            np.array([0., 0., 5.]), [('a',), ('b',), ('b', 'c')], parts, [('a',), ('a',), ('b',), ('b',)])
        self.assertEqual(has.tolist(), [True, True, False])
        self.assertEqual(mixed[:2].tolist(), [True, False])
        self.assertEqual((gap[0], multi[0]), (0.0, True))

    def test_favoured_needs_separated_intervals(self):
        flat = np.linspace(-.01, .01, 50)
        def boot(*means):
            return {t: m + flat * (i + 1) for i, (t, m) in enumerate(zip(dims.TYPES, means))}
        self.assertEqual(dims.compare_units({'pole_auc': boot(.1, .5, .2, .2)})['favoured'], 'sentence')
        self.assertIsNone(dims.compare_units({'pole_auc': boot(.3, .3, .3, .3)})['favoured'])

    def report(self, **change):
        def pole(low):
            return {'ci': (low, .9), 'within_document_ci': (low, .9)}
        v = {'high': .6, 'low': .6, 'col': .1, 'row': .1, 'score': .4, 'leak': .3, 'writers': .7, 'single': .2,
             'median': .6} | change
        return {'poles': {'high_vs_free': pole(v['high']), 'free_vs_low': pole(v['low'])},
                'margin': {'value': .2, 'ci': (v['col'], .3)}, 'row_margin': {'value': .2, 'ci': (v['row'], .3)},
                'score_correlation': {'largest_other': .3, 'other': 'x', 'ci': (.1, v['score'])},
                'pair_leakage': {'largest': v['leak'], 'other': 'x'},
                'stability': {'between_writers': {'min': v['writers']},
                              'single_generations': {'min': v['single'], 'median': v['median']}}}

    def test_shape_rule_needs_every_condition(self):
        shape = lambda skip=(), **k: dims.shape_of(self.report(**k), skip)
        self.assertEqual(shape()['shape'], 'two_sided')
        self.assertEqual(shape(low=.49)['shape'], 'one_sided_high')
        self.assertEqual(shape(high=.3)['shape'], 'one_sided_low')
        self.assertEqual(shape(high=.4, low=float('nan'))['shape'], 'not_distinct')
        for k, bad in {'column': {'col': -.01}, 'row': {'row': -.01}, 'score': {'score': .51}, 'leakage': {'leak': .5},
                       'writers': {'writers': .49}, 'generations': {'single': -.1}}.items():
            got = shape(**bad)
            self.assertEqual((got['shape'], got['failed']), ('not_distinct', [k]))
            self.assertEqual(shape((k,), **bad)['shape'], 'two_sided')
        self.assertEqual(shape(median=.4)['failed'], ['generations'])
        self.assertEqual(shape(col=float('nan'))['failed'], ['column'])

    def test_a_pole_must_hold_inside_documents(self):
        r = self.report()
        r['poles']['free_vs_low']['within_document_ci'] = (.45, .6)
        self.assertEqual(dims.shape_of(r)['shape'], 'one_sided_high')

    def test_margins_tell_an_overlapping_marker_list_from_an_overlapping_direction(self):
        rng = np.random.default_rng(3)
        a, b, c = rng.normal(size=(3, 3000))
        noise = lambda s=.5: rng.normal(size=3000) * s
        axes = {'a': {'m': a + noise()}, 'b': {'m': b + noise()}, 'c': {'m': c + noise()}}
        full = {'a': a + noise(), 'b': a + .2 * b + noise(), 'c': c + noise()}  # direction b mostly measures a
        diffs = {'a': np.tile([1., 0, 0], (9, 1)), 'b': np.tile([1., .2, 0], (9, 1)), 'c': np.tile([0, 0, 1.], (9, 1))}
        doc = np.repeat(np.arange(30), 100)
        got, matrices = dims.cross_report(axes, full, diffs, doc, es.document_draws(30, 80, 1))
        self.assertEqual(got['b']['margin']['other'], 'a')
        self.assertLess(got['b']['margin']['value'], 0)
        self.assertLess(got['a']['row_margin']['ci'][0], .1)
        self.assertGreater(got['a']['margin']['ci'][0], .5)
        self.assertGreater(got['b']['pair_leakage']['largest'], .5)
        self.assertGreater(got['b']['score_correlation']['ci'][1], .5)
        for m in ('margin', 'row_margin'):
            self.assertGreater(got['c'][m]['ci'][0], .5)
        self.assertLess(got['c']['pair_leakage']['largest'], .1)
        self.assertEqual(np.shape(matrices['marker_by_marker']), (3, 3))

    def test_cross_bootstrap_equals_the_pairwise_one(self):
        rng = np.random.default_rng(2)
        doc, draws = np.repeat(np.arange(8), 40), es.document_draws(8, 25, 4)
        x, y = np.round(rng.normal(size=320)), rng.normal(size=320)
        y += x
        got = es.bootstrap_cross(np.column_stack([x, y]), doc, draws)
        np.testing.assert_allclose(got[:, 0, 1], es.bootstrap_spearman(x, y, doc, draws))

    def test_deletion_cuts_the_markers_and_the_control_spares_them(self):
        text = 'Perhaps the old lamp by the gate seems dim.'
        a, b = dims.deleted_and_control(text, 'hedged_asserted', True, np.random.default_rng(0))
        self.assertEqual(a, 'the old lamp by the gate dim.')
        self.assertEqual(len(b.split()), 7)
        self.assertTrue(b.startswith('Perhaps') and 'seems' in b)


if __name__ == '__main__':
    if sys.argv[1:] == ['write-example']:
        with tempfile.TemporaryDirectory() as tmp:
            made = synthetic_run(tmp)[-1]
        made['run'] = 'synthetic-example'
        er.EXAMPLE.write_text(json.dumps(made, indent=1) + '\n', encoding='utf-8')
    else:
        unittest.main()
