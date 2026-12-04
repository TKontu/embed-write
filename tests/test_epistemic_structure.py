"""EP-04 structure check on synthetic stub vectors (LLM-built); offline."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_structure as st
from experiments.epistemic_markers import DIMENSIONS
from service.normalize import l2_normalize
from service.vectors import LevelVector

FAST = dict(st.PARAMS, draws=4, fit=1200, silhouette=500, gap_refs=4, stability_seeds=5, stability_fit=800,
            held_out=500, hopkins_reference=1000, hopkins_probes=200, hopkins_repeats=4, dip_refs=100,
            k_max=4, restarts=2)
DOCS, PER, WIDTH = 12, 150, 24
DOC = np.repeat(np.arange(DOCS), PER)


def two_clusters(rng, n, gap=4.0):
    side = rng.integers(0, 2, n)
    return np.where(side == 1, gap / 2, -gap / 2) + rng.normal(size=n), side


def planted(seed=0):
    """Vectors = document offset (also along axis 0) + a two-pole signal on axis 0 + noise."""
    rng = np.random.default_rng(seed)
    offset = np.zeros((DOCS, WIDTH))
    offset[:, 10:] = rng.normal(0, 3, (DOCS, WIDTH - 10))
    # balanced over documents and independent of the other offsets, so axis 0 is not in their span
    offset[:, 1] = rng.normal(0, 3, DOCS)
    signal, side = two_clusters(rng, len(DOC))
    v = offset[DOC] + rng.normal(size=(len(DOC), WIDTH))
    v[:, 0] = signal
    return v.astype(np.float32), side


class Statistics(unittest.TestCase):
    def test_dip_known_values(self):
        self.assertAlmostEqual(st.dip(np.arange(50.0)), 1 / 100)
        self.assertAlmostEqual(st.dip(np.repeat([0.0, 1.0], 20)), 0.25)
        self.assertEqual(st.dip(np.ones(9)), 1 / 18)

    def test_dip_is_affine_and_mirror_invariant(self):
        x = two_clusters(np.random.default_rng(1), 400)[0]
        self.assertAlmostEqual(st.dip(x), st.dip(7 - 3 * x), places=12)

    def test_dip_separates_two_modes_from_one_skewed_mode(self):
        rng = np.random.default_rng(2)
        null = st.dip_null(2000, 100, seed=0)
        self.assertLess(st.dip_p(st.dip(two_clusters(rng, 2000)[0]), null), 0.02)
        self.assertGreater(st.dip_p(st.dip(rng.gamma(2, size=2000)), null), 0.5)

    def test_rand_index_and_mutual_information(self):
        a = np.repeat([0, 1, 2], 100)
        self.assertAlmostEqual(st.adjusted_rand(a, (a + 1) % 3), 1)
        self.assertAlmostEqual(st.nmi(a, (a + 1) % 3), 1)
        b = np.random.default_rng(0).permutation(a)
        self.assertLess(abs(st.adjusted_rand(a, b)), 0.05)
        self.assertLess(st.nmi(a, b), 0.05)
        # textbook 2 x 2 table [[2, 1], [0, 3]]: (4 - 2.8) / (6.5 - 2.8)
        self.assertAlmostEqual(st.adjusted_rand([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1]), 1.2 / 3.7)

    def test_silhouette_matches_the_definition(self):
        x = np.array([[0.0], [1.0], [10.0], [12.0]])
        want = np.mean([1 - 1 / 11, 1 - 1 / 10, 1 - 2 / 9.5, 1 - 2 / 11.5])
        self.assertAlmostEqual(st.silhouette(st.distances(x, x), np.array([0, 0, 1, 1])), want)

    def test_kmeans_is_seeded_and_finds_planted_centres(self):
        rng = np.random.default_rng(3)
        x = np.concatenate([rng.normal(c, 0.1, (50, 2)) for c in (0, 5, 9)])
        a, inertia = st.kmeans(x, 3, seed=1, restarts=3)
        np.testing.assert_array_equal(a, st.kmeans(x, 3, seed=1, restarts=3)[0])
        np.testing.assert_allclose(np.sort(a[:, 0]), [0, 5, 9], atol=0.1)
        self.assertLess(inertia, 5)


class TopicRemoval(unittest.TestCase):
    def setUp(self):
        self.v, self.side = planted()
        self.d = np.eye(WIDTH)[[0, 1]]  # axis 0: signal; axis 1: pure document offset
        seq = np.arange(len(DOC))
        self.units = {'doc': DOC, 'first': seq, 'last': seq}
        self.spaces, self.info = st.score_spaces(self.v, self.units, self.d, window=5)

    @staticmethod
    def doc_share(x):
        means = np.array([x[DOC == d].mean() for d in range(DOCS)])
        return means.var() / x.var()

    def test_each_variant_removes_the_document_offset_and_keeps_the_direction(self):
        self.assertGreater(self.doc_share(self.spaces['raw'][:, 1]), 0.7)
        for name in ('document', 'subspace', 'local'):
            x = self.spaces[name]
            self.assertLess(self.doc_share(x[:, 1]), 0.03, name)
            split = x[self.side == 1, 0].mean() - x[self.side == 0, 0].mean()
            self.assertGreater(split, 3.5, name)

    def test_scores_equal_explicit_residual_vectors(self):
        v = self.v.astype(float)
        means = np.stack([v[DOC == d].mean(axis=0) for d in range(DOCS)])
        np.testing.assert_allclose(self.spaces['document'], (v - means[DOC]) @ self.d.T, atol=1e-5)
        q = np.linalg.qr(means.T)[0]
        np.testing.assert_allclose(self.spaces['subspace'], (v - v @ q @ q.T) @ self.d.T, atol=1e-5)
        i = PER + 2  # third unit of the second document: two neighbours before, five after
        near = np.r_[PER:i, i + 1:i + 6]
        np.testing.assert_allclose(self.spaces['local'][i], (v[i] - v[near].mean(axis=0)) @ self.d.T,
                                   atol=1e-5)

    def test_projected_directions_make_centring_and_projection_the_same(self):
        self.assertLess(self.info['projected_identity_max_difference'], 1e-6)

    def test_blocks_do_not_change_the_result(self):
        again, info = st.score_spaces(self.v, self.units, self.d, window=5, block=97)
        for k in self.spaces:
            np.testing.assert_allclose(again[k], self.spaces[k], atol=1e-9)
        self.assertLessEqual(info['peak_vectors'], 97 + 2 * 5 + DOCS)

    def test_variance_removed_and_cosines_are_reported(self):
        got = self.info['variance_removed']['document']
        self.assertLess(got[0], 0.05)
        self.assertGreater(got[1], 0.7)
        cos = self.info['cosine_with_subspace']
        self.assertLess(cos['subspace'][0], cos['subspace'][1])

    def test_overlapping_units_are_not_their_own_neighbours(self):
        units = {'doc': np.zeros(6, int), 'first': np.arange(6), 'last': np.arange(6) + 1}
        near = dict(st.neighbours(units, 2))
        self.assertFalse(near[1].any() or near[-1].any())
        self.assertEqual(near[2].tolist(), [True] * 4 + [False] * 2)
        self.assertEqual(near[-2].tolist(), [False] * 2 + [True] * 4)


class Structure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        n = len(DOC)
        cls.single = st.standardise(rng.multivariate_normal(np.zeros(3), np.eye(3) + 0.3, n))
        cls.double = rng.normal(size=(n, 3))
        cls.double[:, 0] = two_clusters(rng, n, 6)[0]
        cls.double = st.standardise(cls.double)
        cls.one, cls.two = (st.compare(x, DOC, FAST) for x in (cls.single, cls.double))

    def test_planted_clusters_are_detected_and_one_gaussian_is_not(self):
        for name in ('silhouette', 'gap_gain', 'stability'):
            self.assertTrue(self.two['above']['gaussian'][name], name)
        self.assertEqual(self.two['real']['best_k'], 2)
        self.assertGreater(self.two['real']['stability'][0], 0.9)
        self.assertLessEqual(min(self.two['real']['dip_p']), 0.01)
        self.assertGreater(min(self.one['real']['dip_p']), 0.1)
        self.assertLess(self.one['real']['silhouette_max'],
                        self.one['baselines']['gaussian']['silhouette']['max'] + 0.02)

    def test_hopkins_sees_far_clusters_on_one_direction_only(self):
        # against a min-max box it needs wide gaps; in five dimensions one Gaussian is near 1 already
        rng = np.random.default_rng(6)
        far = st.compare(st.standardise(two_clusters(rng, len(DOC), 12)[0][:, None]), DOC, FAST)
        for name in st.STATS:
            self.assertTrue(far['above']['gaussian'][name], name)
        self.assertGreater(st.hopkins(rng.normal(size=(len(DOC), 5)), rng, FAST), 0.95)

    def test_reading_rule_on_synthetic_cases(self):
        wide, narrow = {'corpus_wide': True}, {'corpus_wide': False}
        self.assertEqual(st.reading(self.two, wide), 'structure remains')
        self.assertEqual(st.reading(self.two, narrow), 'inconclusive')
        self.assertNotEqual(st.reading(self.one, wide), 'structure remains')
        self.assertEqual(st.overall(['structure remains'] * 3), 'structure remains')
        self.assertEqual(st.overall(['structure remains', 'inconclusive', 'structure remains']),
                         'inconclusive')

    def test_one_skewed_mode_is_not_read_as_structure(self):
        rng = np.random.default_rng(8)
        x = st.standardise(np.c_[rng.gamma(2, size=len(DOC)), rng.normal(size=(len(DOC), 2))])
        self.assertNotEqual(st.reading(st.compare(x, DOC, FAST), {'corpus_wide': True}),
                            'structure remains')

    def test_matched_baseline_keeps_marginals_and_covariance(self):
        got = st.matched_marginals(self.double, np.random.default_rng(0))
        np.testing.assert_allclose(np.sort(got, axis=0), np.sort(self.double, axis=0))
        np.testing.assert_allclose(np.cov(got.T), np.cov(self.double.T), atol=0.08)

    def test_stability_fits_on_disjoint_documents_and_scores_held_out_units(self):
        for seed in range(5):
            a, b, held = st.stability_split(DOC, seed, FAST)
            self.assertFalse(set(DOC[a]) & set(DOC[b]))
            self.assertFalse(set(held) & (set(a) | set(b)))
            self.assertEqual(len(held), FAST['held_out'])
            self.assertLessEqual(abs(len(set(DOC[a])) - len(set(DOC[b]))), 1)

    def test_a_document_cluster_is_not_corpus_wide(self):
        area = np.array(['x', 'y', 'z'])[DOC % 3]
        x = np.random.default_rng(0).normal(size=(len(DOC), 2))
        x[DOC == 3] += 30
        centres = np.array([[0.0, 0.0], [30.0, 30.0]])
        got = st.topic_check(x, centres, DOC, area)
        self.assertEqual(got['clusters'][1]['largest_document_share'], 1)
        self.assertFalse(got['corpus_wide'])
        mixed = st.topic_check(self.double, np.array([[-1.0, 0, 0], [1.0, 0, 0]]), DOC, area)
        self.assertTrue(mixed['corpus_wide'])
        self.assertLess(mixed['nmi_document'], 0.05)


# SHA-256 of parameters, rule and rule text as stored in the R313 freeze.json
FROZEN_RULE = 'b25071b2d299b5c3d9ad6717947689b04b17916b589d168f4fbeea5113c5357a'
# correlation of the document-centred scores in the tracked R313 record (dimensions in DIMENSIONS order)
CORPUS_LIKE = np.array([[1.00, 0.01, 0.18, 0.15, 0.35], [0.01, 1.00, 0.60, 0.24, 0.32],
                        [0.18, 0.60, 1.00, 0.20, 0.19], [0.15, 0.24, 0.20, 1.00, 0.38],
                        [0.35, 0.32, 0.19, 0.38, 1.00]])


class Power(unittest.TestCase):
    """The frozen rule on mixtures planted in five correlated dimensions, as in the corpus.

    ``Structure`` above plants 6 standard deviations on one of three uncorrelated dimensions; that
    shows the code works, not what the rule sees in the corpus."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        cls.n = 6000
        cls.doc = np.repeat(np.arange(DOCS), cls.n // DOCS)
        cls.area = np.array(['x', 'y', 'z'])[cls.doc % 3]
        cls.x = st.standardise(rng.multivariate_normal(np.zeros(5), CORPUS_LIKE, cls.n))
        cls.null = st.dip_null(cls.n, FAST['dip_refs'], FAST['seed'])

    def cell(self, case, separation, seed=0, base='gaussian'):
        return st.power_cell(self.x, self.doc, self.area, self.null, FAST,
                             (base, case, separation, seed))

    def test_the_rule_and_parameters_are_the_frozen_ones(self):
        text = json.dumps([st.PARAMS, st.RULE, st.RULE_TEXT], sort_keys=True)
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), FROZEN_RULE)
        before = json.dumps(FAST, sort_keys=True)
        self.cell('one: prescriptive, 50/50', 2)
        self.assertEqual(json.dumps(FAST, sort_keys=True), before)
        self.assertEqual(json.dumps([st.PARAMS, st.RULE, st.RULE_TEXT], sort_keys=True), text)

    def test_shortcut_gives_the_figures_and_reading_of_the_full_path(self):
        small = dict(FAST, stability_seeds=2, gap_refs=2)
        side = np.arange(self.n) % 2
        far = st.standardise(self.x + 4 * side[:, None])
        skewed = st.standardise(np.exp(self.x))
        for x in (self.x, far, skewed):
            full = st.compare(x, self.doc, small, None, self.null)
            lean = st.compare(x, self.doc, small, None, self.null, st.lean_mapper)
            for key in ('silhouette', 'gap_gain', 'stability'):
                self.assertEqual(lean['headline'][key], full['headline'][key])
                self.assertEqual(lean['baselines']['gaussian'][key], full['baselines']['gaussian'][key])
                self.assertEqual(lean['above']['gaussian'][key], full['above']['gaussian'][key])
            self.assertEqual(lean['real']['dip_p'], full['real']['dip_p'])
            for wide in (True, False):
                self.assertEqual(st.reading(lean, {'corpus_wide': wide}),
                                 st.reading(full, {'corpus_wide': wide}))

    def test_matched_draws_are_computed_when_they_decide(self):
        # no second mode, yet above every Gaussian draw: only then does the rule ask for them
        seen = []
        real = st.lean_figures

        def stub(x, doc, P, how='real', draw=0, null=None, k=None):
            seen.append(how)
            high = {'real': 0.9, 'gaussian': 0.2, 'matched': 0.1}[how]
            return {'hopkins': float('nan'), 'silhouette_max': high, 'best_k': 2, 'centres': [],
                    'gap': [0.0, high], 'stability': [high], 'dip': [0.0], 'dip_p': [1.0]}
        st.lean_figures = stub
        self.addCleanup(setattr, st, 'lean_figures', real)
        got = st.compare(self.x, self.doc, FAST, None, self.null, st.lean_mapper)
        self.assertEqual(seen.count('matched'), FAST['draws'])
        self.assertEqual(st.reading(got, {'corpus_wide': True}), 'structure remains')

    def test_planting_moves_the_group_by_the_separation(self):
        y, group = st.plant(self.x, 'two: against the axis, 10/90', 3, seed=1)
        self.assertEqual(group.sum(), self.n // 10)
        move = np.zeros(5)
        move[DIMENSIONS.index('prescriptive_descriptive')] = 3
        move[DIMENSIONS.index('general_particular')] = -3
        np.testing.assert_allclose((y - self.x)[group], np.tile(move, (group.sum(), 1)), atol=1e-12)
        np.testing.assert_array_equal(y[~group], self.x[~group])
        np.testing.assert_array_equal(group, st.plant(self.x, 'one: general, 10/90', 1, seed=1)[1])
        self.assertTrue((group != st.plant(self.x, 'one: general, 10/90', 1, seed=2)[1]).any())

    def test_far_joint_mixture_is_seen_and_one_gaussian_is_not(self):
        self.assertEqual(self.cell('five: main axis, 50/50', 4)['reading'], 'structure remains')
        self.assertEqual(self.cell(st.NOTHING, 0)['reading'], 'no structure beyond covariance')

    def test_a_split_on_one_of_five_correlated_dimensions_is_missed_or_inconclusive(self):
        # pins what the frozen rule gives: missed while one mode, then inconclusive by the dip only
        for separation, want in ((2, 'no structure beyond covariance'), (4, 'inconclusive'),
                                 (6, 'inconclusive')):
            got = self.cell('one: prescriptive, 50/50', separation)
            self.assertEqual(got['reading'], want, separation)
            self.assertFalse(got['above']['silhouette'] and got['above']['stability'])
        self.assertEqual(self.cell('one: prescriptive, 10/90', 3)['reading'],
                         'no structure beyond covariance')

    def test_cells_are_reproducible_and_seeds_differ(self):
        a, b = (self.cell('one: general, 10/90', 2, seed=1) for _ in range(2))
        self.assertEqual(a, b)
        self.assertNotEqual(a['headline'], self.cell('one: general, 10/90', 2, seed=2)['headline'])

    def test_table_shows_the_share_of_seeds_per_reading(self):
        rows = [{'base': 'real', 'case': 'c', 'separation': 1, 'seed': s, 'reading': st.READINGS[r]}
                for s, r in enumerate((1, 1, 2))]
        got = st.power_shares(rows)
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0]['share']['no structure beyond covariance'], 2 / 3)
        self.assertEqual(got[0]['share']['structure remains'], 0)
        self.assertIn('| c | real | none 2, inc. 1 |', st.power_table(got))


class Describe(unittest.TestCase):
    def test_autocorrelation_stays_inside_documents(self):
        doc = np.repeat([0, 1], 500)
        x = np.random.default_rng(0).normal(size=1001)
        x = (x[1:] + x[:-1])[:, None]  # moving average: 0.5 at lag 1, 0 beyond
        x = x + 50 * doc[:, None]      # a document offset must not leak across the border
        x[:500] -= x[:500].mean()
        x[500:] -= x[500:].mean()
        self.assertAlmostEqual(st.autocorrelation(x, doc, 1)[0], 0.5, delta=0.07)
        self.assertAlmostEqual(st.autocorrelation(x, doc, 5)[0], 0, delta=0.1)

    def test_length_share_and_main_axis(self):
        rng = np.random.default_rng(1)
        words = np.exp(rng.normal(3, 0.5, 4000))
        x = rng.normal(size=(4000, 5))
        x[:, 0] += st.standardise(np.log(words)[:, None])[:, 0]
        got = st.length_figures(x, words)
        self.assertAlmostEqual(got['share_of_variance'][0], 0.5, delta=0.04)
        self.assertLess(max(got['share_of_variance'][1:]), 0.01)
        self.assertLess(got['top_eigenvalue_without_length'], 1.1)

    def test_one_dimension_reading_takes_its_dip_from_the_joint_run(self):
        head = {'silhouette': 0.6, 'gap_gain': 0.2, 'stability': 0.9}
        base = {'gaussian': {s: {'max': 0.5} for s in head}}
        above = {'gaussian': dict.fromkeys(head, True)}
        single = {'headline': head, 'baselines': base, 'above': above, 'real': {}}
        # its matched baseline is the data itself, so without two modes it cannot count as structure
        self.assertEqual(st.single_reading(single, 1.0, {'corpus_wide': True}), 'inconclusive')
        self.assertEqual(st.single_reading(single, 0.005, {'corpus_wide': True}), 'structure remains')


class StubEmbedder:
    """Pair texts are 'topic dimension pole'; the pole moves the dimension's axis."""

    model_id, model_version, dims = 'stub', '1', WIDTH

    def embed(self, texts, level):
        out = []
        for t in texts:
            topic, dim, pole = t.split()
            v = np.random.default_rng(int(topic)).normal(0, 0.1, WIDTH)
            v[DIMENSIONS.index(dim)] += 1 if pole == 'high' else -1
            out.append(LevelVector(level, l2_normalize(v.tolist())))
        return out


class EndToEnd(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = {'vectors': root / 'v.npy', 'units': root / 'u.jsonl', 'pairs_dir': root / 'pairs',
                     'out': root / 'out', 'model_dir': root / 'model'}
        for k in ('pairs_dir', 'out', 'model_dir'):
            self.args[k].mkdir()
        (self.args['model_dir'] / 'model.onnx').write_text('stub')
        v = planted()[0]
        np.save(self.args['vectors'], v)
        with self.args['units'].open('w') as fh:
            for i, d in enumerate(DOC):
                fh.write(json.dumps({'doc': int(d), 'area': f'area{d % 3}', 'members': [f's{i}'],
                                     'text': 'SECRET ' * (1 + i % 7), 'doc_id': 'SECRET'}) + '\n')
        for dim in DIMENSIONS:
            (self.args['pairs_dir'] / f'{dim}.jsonl').write_text(''.join(json.dumps(
                {'pole_high': f'{i} {dim} high', 'pole_low': f'{i} {dim} low'}) + '\n' for i in range(30)))
        self.params = dict(FAST, draws=2, stability_seeds=3, k_max=3)

    def test_freeze_then_run_then_refuse_after_a_change(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit):
                st.run(self.args, StubEmbedder(), self.params, workers=1)
            st.freeze(self.args, self.params)
            got = st.run(self.args, StubEmbedder(), self.params, workers=1)
        text = (self.args['out'] / 'metrics.json').read_text()
        self.assertNotIn('SECRET', text)
        self.assertEqual(set(got['spaces']), set(st.SPACES))
        self.assertLessEqual(min(got['spaces']['document']['joint']['real']['dip_p']), 0.01)
        self.assertEqual(set(got['spaces']['local']['joint']['baselines']),
                         {'gaussian', 'matched', 'shuffled', 'random'})
        self.assertEqual(set(got['spaces']['local']['per_dimension']), set(DIMENSIONS))
        self.assertIn(got['reading']['overall'], st.READINGS)
        with self.assertRaises(SystemExit):
            st.run(self.args, StubEmbedder(), dict(self.params, window=3), workers=1)
        for target in (self.args['pairs_dir'] / f'{DIMENSIONS[0]}.jsonl', self.args['units']):
            old = target.read_text()
            target.write_text(old + '\n')
            with self.assertRaises(SystemExit):
                st.run(self.args, StubEmbedder(), self.params, workers=1)
            target.write_text(old)
        v = np.load(self.args['vectors'])
        v[0, 0] += 1
        np.save(self.args['vectors'], v)
        with self.assertRaises(SystemExit):
            st.run(self.args, StubEmbedder(), self.params, workers=1)

    def test_power_and_describe_read_the_frozen_run_and_never_write_into_it(self):
        with contextlib.redirect_stdout(io.StringIO()):
            st.freeze(self.args, self.params)
            st.run(self.args, StubEmbedder(), self.params, workers=1)
            frozen = self.args['out']
            before = {p.name: p.read_bytes() for p in frozen.iterdir()}
            args = dict(self.args, frozen=frozen, out=frozen.parent / 'power')
            got = st.power(args, StubEmbedder(), self.params, seeds=2, workers=1,
                           cases=('five: main axis, 50/50',), separations=(6,))
            figures = st.describe(args, StubEmbedder(), self.params)
        # two bases with two seeds each, and the control: two Gaussian draws, one real cell
        self.assertEqual(len(got['cells']), 2 * 2 + 2 + 1)
        self.assertEqual({p.name for p in args['out'].iterdir()}, {'power.json', 'describe.json'})
        for p in args['out'].iterdir():
            self.assertNotIn('SECRET', p.read_text())
        self.assertLess(figures['largest_difference_from_frozen_run'], 1e-4)
        self.assertEqual(set(figures['single_dimension_reading']['document']), set(DIMENSIONS))
        self.assertEqual({p.name: p.read_bytes() for p in frozen.iterdir()}, before)
        for bad in (dict(args, out=frozen), dict(args, out=frozen / 'below')):
            with self.assertRaises(SystemExit):
                st.power(bad, StubEmbedder(), self.params, seeds=1, workers=1)
        self.args['units'].write_text(self.args['units'].read_text() + '\n')
        for command in (st.power, st.describe):
            with self.assertRaises(SystemExit):
                command(args, StubEmbedder(), self.params)


if __name__ == '__main__':
    unittest.main()
