"""EP-01 and EP-09 end to end on a stub embedder and a synthetic corpus (LLM-built); offline.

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

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_examples as ex
from experiments import epistemic_markers as em
from experiments import epistemic_pairs as ep
from experiments import epistemic_results as er
from experiments.annotation_sample import document_sentences
from service.normalize import l2_normalize
from service.vectors import LevelVector


class StubEmbedder:
    """Coordinate j is the marker score of dimension j plus hashed noise, with two planted faults.

    attributed_own knows its high pole only, and inferred_observed has no coordinate of its own: it
    leans on that of general_particular."""

    model_id, model_version, dims = 'stub', '1', 12

    def embed(self, texts, level):
        out = []
        for t in texts:
            rng = random.Random(t)
            v = [rng.gauss(0, 0.2) for _ in range(self.dims)]
            m = em.score(t)
            v[0] += 2 * m['attributed_own']['high']
            v[2] += m['general_particular']['score'] + 0.5 * m['inferred_observed']['score']
            v[3] += m['prescriptive_descriptive']['score']
            v[4] += m['hedged_asserted']['score']
            v[-1] += 1
            out.append(LevelVector(level, l2_normalize(v)))
        return out


PARTS = ('Perhaps the lamp near the gate is old', 'We know that the old door is dry',
         'Crews should check the long fence', 'The wall contains six grey stones',
         'Marlow claims that the roof is safe', 'The crew observed a crack in the beam',
         'Gates often rust in the long run', 'Therefore the pump has stopped',
         'The gate at Marlow was closed', 'Our lamp hangs over the gate', 'The road runs past the wall',
         'A narrow path leads to the river')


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


def synthetic_run(root, draws=100, nulls=20):
    """(out, reuse, raw, frame, sentence count, metrics, results) of a full stub run under ``root``."""
    root = Path(root)
    out, reuse, raw, model = root / 'new', root / 'old', root / 'raw', root / 'model'
    for path in (raw, model):
        path.mkdir()
    (model / 'model.onnx').write_text('stub')
    for dim in em.DIMENSIONS:
        (raw / f'{dim}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in ep.load_pairs(dim, 'r313')))
    frame, n = corpus(root)
    with contextlib.redirect_stdout(io.StringIO()):
        meta = ec.build_units(frame, root / 'converted', reuse, 0.5)
        ec.embed_units(reuse, StubEmbedder())
        (reuse / 'freeze.json').write_text(json.dumps({'units': meta}))
        dims.embed_pairs(out, reuse, raw, StubEmbedder())
        dims.freeze(out, reuse, raw, frame, model)
        metrics, results = dims.run(out, reuse, raw, frame, draws=draws, nulls=nulls)
    return out, reuse, raw, frame, n, metrics, results


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        (cls.out, cls.reuse, cls.raw, cls.frame, cls.n, cls.metrics,
         cls.results) = synthetic_run(cls.tmp.name)

    def test_run_and_tracked_example_pass_the_same_checker(self):
        written = json.loads((self.out / 'results.json').read_text())
        self.assertEqual(written, self.results)
        example = json.loads(er.EXAMPLE.read_text())
        er.check(written)
        er.check(example)
        self.assertEqual(set(written), set(example))

    def test_checker_refuses_broken_files(self):
        def broken(change):
            r = copy.deepcopy(self.results)
            change(r)
            return r
        for name, change in {
                'version': lambda r: r.update(version=1),
                'null without reason': lambda r: r['position'].update(r2=None),
                'unknown shape': lambda r: r['dimensions'][0].update(shape='good'),
                'missing field': lambda r: r['dimensions'][0]['units']['clause'].pop('margin'),
                'matrix size': lambda r: r['cross_agreement']['spearman'].pop(),
                'pole_measured on disagree': lambda r: r['dimensions'][0]['example_groups']['disagree']
                    .update(pole_measured=True),
                'group count': lambda r: r['dimensions'][0]['examples'].pop()}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                er.check(broken(change))

    def test_duplicates_are_removed_from_the_figures_and_counted(self):
        got = self.metrics['deduplication']['sentence']
        self.assertEqual(got['removed'], 8)  # nine documents hold the same sentence
        self.assertEqual(self.results['basis']['units']['sentence'], self.n - 8)
        self.assertEqual(self.metrics['units']['sentence']['hedged_asserted']['n'], self.n - 8)
        nums = dims.load_numbers(self.reuse, 'sentence')
        texts = [u['text'] for u in ec.read_jsonl(self.reuse / 'units-sentence.jsonl')]
        same = [i for i, t in enumerate(texts) if t.startswith('The same notice')]
        self.assertEqual([bool(nums['keep'][i]) for i in same], [True] + [False] * 8)

    def test_planted_dimension_is_two_sided_and_its_margin_positive(self):
        got = self.metrics['units']['sentence']['hedged_asserted']
        self.assertEqual(self.metrics['shapes']['hedged_asserted']['shape'], 'two_sided')
        self.assertGreater(got['margin']['value'], 0)
        for pole in er.POLES:
            self.assertGreater(got['poles'][pole]['ci'][0], 0.5)
        null = got['agreement']['null_signed']
        self.assertTrue(null['low'] < null['mean'] < got['agreement']['spearman'])
        self.assertEqual(null['draws'], 20)

    def test_planted_faults_are_reported_and_not_hidden(self):
        by_id = {d['id']: d for d in self.results['dimensions']}
        one = by_id['attributed_own']
        self.assertEqual(one['shape'], 'one_sided_high')
        low = self.metrics['units']['sentence']['attributed_own']['poles']['free_vs_low']['ci']
        self.assertLess(low[0], 0.5)
        groups = one['example_groups']
        self.assertEqual([groups[k]['pole_measured'] for k in ('both_high', 'both_low', 'free_low')],
                         [True, False, False])
        self.assertGreater(groups['both_low']['shown'], 0)
        mixed = by_id['inferred_observed']
        self.assertEqual(mixed['shape'], 'not_distinct')
        self.assertLess(mixed['units']['sentence']['margin']['value'], 0)
        self.assertEqual([s['id'] for s in self.results['provisional_splits']], list(er.SPLITS))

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

    def test_splits_have_no_low_pole(self):
        for s in er.SPLITS:
            got = self.metrics['units']['sentence'][s]
            self.assertEqual(got['marked_low'], 0)
            self.assertIsNone(got['poles']['free_vs_low']['auc'])
            self.assertIn(self.metrics['shapes'][s]['shape'], ('one_sided_high', 'not_distinct'))

    def test_stored_vectors_are_checked_against_the_model(self):
        low = self.metrics['pairs']['stored_vectors_lowest_cosine']
        self.assertGreater(min(low.values()), 0.9999)

    def test_run_refuses_after_a_change(self):
        path = self.out / 'freeze.json'
        saved = path.read_text()
        changed = json.loads(saved)
        changed['files']['experiments/data/epistemic_lexicons.json'] = '0' * 64
        try:
            path.write_text(json.dumps(changed))
            with self.assertRaises(SystemExit):
                dims.run(self.out, self.reuse, self.raw, self.frame)
        finally:
            path.write_text(saved)

    def test_changed_unit_file_of_the_reused_run_is_refused(self):
        path = self.reuse / 'units-clause.jsonl'
        saved = path.read_bytes()
        try:
            path.write_bytes(saved + b'{}\n')
            with self.assertRaises(SystemExit):
                dims.reused_files(self.reuse)
        finally:
            path.write_bytes(saved)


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

    def test_shape_rule(self):
        def report(high=.6, low=.6, margin=.1, writers=.7):
            return {'poles': {'high_vs_free': {'ci': (high, .9)}, 'free_vs_low': {'ci': (low, .9)}},
                    'margin': {'value': .2, 'ci': (margin, .3)},
                    'stability': {'between_writers': {'min': writers}}}
        self.assertEqual(dims.shape_of(report())[0], 'two_sided')
        self.assertEqual(dims.shape_of(report(low=.49))[0], 'one_sided_high')
        self.assertEqual(dims.shape_of(report(high=.3))[0], 'one_sided_low')
        for bad in ({'high': .4, 'low': .4}, {'margin': -.01}, {'writers': .49}, {'low': float('nan'), 'high': .5}):
            self.assertEqual(dims.shape_of(report(**bad))[0], 'not_distinct', bad)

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


if __name__ == '__main__':
    if sys.argv[1:] == ['write-example']:
        with tempfile.TemporaryDirectory() as tmp:
            made = synthetic_run(tmp)[-1]
        made['run'] = 'synthetic-example'
        er.EXAMPLE.write_text(json.dumps(made, indent=1) + '\n', encoding='utf-8')
    else:
        unittest.main()
