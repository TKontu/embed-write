"""EP-01 end to end on a stub embedder and a synthetic corpus (LLM-built); offline."""
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np

from experiments import epistemic_corpus as ec
from experiments import epistemic_dims as dims
from experiments import epistemic_markers as em
from experiments.annotation_sample import document_sentences
from service.normalize import l2_normalize
from service.vectors import LevelVector


class StubEmbedder:
    """Coordinate j is the marker score of dimension j plus hashed noise: D should agree with M."""

    model_id, model_version, dims = 'stub', '1', 12

    def embed(self, texts, level):
        out = []
        for t in texts:
            rng = random.Random(t)
            v = [rng.gauss(0, 0.15) for _ in range(self.dims)]
            for j, got in enumerate(em.score(t).values()):
                v[j] += got['score']
            v[-1] += 1
            out.append(LevelVector(level, l2_normalize(v)))
        return out


PARTS = ('Perhaps the lamp near the gate is old', 'We clearly painted the old door',
         'Crews should check the long fence', 'The wall contains six grey stones',
         'Marlow claims that the roof is safe', 'The crew observed a crack in the beam',
         'All gates rust in the long run', 'Therefore the pump had stopped')


def corpus(root, docs=8, sentences=40):
    frame = []
    for d in range(docs):
        rng, doc = random.Random(d), f'area{d % 2}/doc{d}.md'
        body = [f'{rng.choice(PARTS)} {d}-{i}; {rng.choice(PARTS).lower()}.' for i in range(sentences)]
        text = '# One\n\n' + ' '.join(body[:20]) + '\n\n# Two\n\n' + ' '.join(body[20:]) + '\n'
        path = root / 'converted' / doc
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        rows = document_sentences(doc, text, {})
        for i, r in enumerate(rows):
            if i == 5:
                continue  # a sentence the frame dropped
            frame.append({'sentence_id': r['sentence_id'], 'doc_id': doc, 'area': f'area{d % 2}',
                          'text': r['text'], 'pos': i / len(rows), 'context': {
                              'previous': rows[i - 1]['text'] if i else '',
                              'next': rows[i + 1]['text'] if i + 1 < len(rows) else ''}})
    path = root / 'frame.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in frame) + '\n')
    return path, len(frame)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.out, model = root / 'out', root / 'model'
        model.mkdir()
        (model / 'model.onnx').write_text('stub')
        cls.frame, cls.n = corpus(root)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.meta = ec.build_units(cls.frame, root / 'converted', cls.out, 0.5)
            ec.embed_units(cls.out, StubEmbedder())
            cls.freeze = dims.freeze(cls.out, cls.frame, model)
            cls.metrics, cls.results = dims.run(cls.out, cls.frame, StubEmbedder(), draws=100)

    def test_results_shape(self):
        r = json.loads((self.out / 'results.json').read_text())
        self.assertEqual(r, self.results)
        self.assertEqual(set(r), {'version', 'run', 'basis', 'dimensions', 'unit_comparison',
                                  'dimension_overlap', 'position', 'caveats'})
        self.assertEqual([d['id'] for d in r['dimensions']], list(em.DIMENSIONS))
        self.assertEqual(r['basis']['units']['sentence'], self.n)
        self.assertEqual(len(r['dimension_overlap']['cosine']), 5)
        for d in r['dimensions']:
            self.assertEqual(set(d), {'id', 'name', 'pole_high', 'pole_low', 'definition', 'markers',
                                      'units', 'heldout_pairs', 'examples'})
            self.assertEqual(set(d['units']), set(dims.TYPES))
            for u in d['units'].values():
                self.assertEqual(set(u), {'n', 'agreement', 'stability', 'marker_coverage'})
                self.assertEqual(set(u['agreement']), {'spearman', 'ci', 'null', 'docs_positive_share'})
                self.assertEqual(set(u['stability']), {'split_half_min', 'between_writers_min'})
            kinds = [e['kind'] for e in d['examples']]
            self.assertEqual({k: kinds.count(k) for k in kinds},
                             {'both_high': 5, 'both_low': 5, 'disagree': 5})
            for e in d['examples']:
                self.assertEqual(set(e), {'kind', 'unit', 'text', 'context_before', 'context_after',
                                          'marker_score', 'direction_score', 'marker_hits', 'area'})

    def test_planted_agreement_is_found_for_a_marked_dimension(self):
        got = self.metrics['units']['sentence']['hedged_asserted']['result']['agreement']
        self.assertGreater(got['spearman'], got['null'])
        self.assertLessEqual(got['ci'][0], got['spearman'])
        self.assertGreaterEqual(got['ci'][1], got['spearman'])

    def test_clause_sample_is_seeded_and_coherence_uses_covered_units_only(self):
        self.assertLess(self.meta['clause_sample']['sentences'], self.n)
        extra = self.metrics['units']['window3']['hedged_asserted']['extra']['coherence_clauses']
        self.assertLess(extra['units_covered'], self.meta['units']['window3'])
        self.assertIsNone(self.metrics['figures']['clause']['coherence'])

    def test_vectors_are_stored_in_unit_order(self):
        for kind in dims.TYPES:
            store = np.load(self.out / f'vectors-{kind}.npy', mmap_mode='r')
            texts = [u['text'] for u in ec.read_jsonl(self.out / f'units-{kind}.jsonl')]
            self.assertEqual(len(store), len(texts))
            np.testing.assert_allclose(store[7], ec.vectors(StubEmbedder(), [texts[7]])[0], atol=1e-6)

    def test_run_refuses_after_a_change(self):
        path = self.out / 'freeze.json'
        saved = path.read_text()
        changed = json.loads(saved)
        changed['files']['experiments/data/epistemic_lexicons.json'] = '0' * 64
        try:
            path.write_text(json.dumps(changed))
            with self.assertRaises(SystemExit):
                dims.run(self.out, self.frame, StubEmbedder())
        finally:
            path.write_text(saved)


class RuleTests(unittest.TestCase):
    def test_examples_one_per_document_per_group(self):
        rng = np.random.default_rng(0)
        doc = np.repeat(np.arange(10), 20)
        m, d = rng.normal(size=200), rng.normal(size=200)
        for rows in dims.pick_examples(m, d, doc).values():
            self.assertEqual((len(rows), len(set(doc[rows]))), (5, 5))
        top = dims.pick_examples(m, m, doc)
        self.assertEqual(top['both_high'][0], int(np.argmax(m)))
        self.assertEqual(top['both_low'][0], int(np.argmin(m)))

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
        self.assertEqual(dims.compare_units({'agreement': boot(.1, .5, .2, .2)})['favoured'], 'sentence')
        self.assertIsNone(dims.compare_units({'agreement': boot(.3, .3, .3, .3)})['favoured'])


if __name__ == '__main__':
    unittest.main()
