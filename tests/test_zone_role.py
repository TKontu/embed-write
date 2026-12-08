"""ZP-03 (experiments/zone_role.py): synthetic tests, fixed seeds, invented data, no corpus text, no network."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import zone_role as zr
from experiments import zone_sequences as zs

Z = zs.ZONES


def _sec(doc, kind, zones, sk=None, pos=None, half=0):
    pos = list(range(len(zones))) if pos is None else pos
    return {'doc_key': doc, 'area': kind, 'section': sk or f'{doc}#s', 'half': half, 'pos': pos,
            'pars': [10 + p for p in pos], 'agreed': {'zones': list(zones)}}


def _ordered(kind, docs, per_doc, length, offset=0):
    """A planted order: each section walks the zones in a fixed cycle from a doc-dependent start."""
    out = []
    for d in range(docs):
        for j in range(per_doc):
            start = (d + j) % 3
            out.append(_sec(f'{kind}{d + offset}', kind, [Z[(start + i) % 6] for i in range(length)],
                            sk=f'{kind}{d}#{j}'))
    return out


def _random(kind, docs, per_doc, length, seed):
    rng = np.random.default_rng(seed)
    return [_sec(f'{kind}{d}', kind, [Z[int(i)] for i in rng.integers(0, 7, length)], sk=f'{kind}{d}#{j}')
            for d in range(docs) for j in range(per_doc)]


class LevelTest(unittest.TestCase):
    def test_level_follows_kinds_read_unrounded(self):
        self.assertEqual(zr.deciding_level(1), 95.0)
        self.assertAlmostEqual(zr.deciding_level(3), 100 * (1 - 0.05 / 3), places=12)
        self.assertNotEqual(zr.deciding_level(3), 98.33)

    def test_power_and_reading_use_the_same_level(self):
        secs = _ordered('a', 5, 2, 4) + _ordered('b', 5, 2, 4)
        seen = []
        real = zs.figures

        def spy(*a, **k):
            seen.append(tuple(k.get('levels', ())))
            return real(*a, **k)
        with mock.patch.object(zs, 'figures', side_effect=spy):
            lv = zr.deciding_level(2)
            zr.kind_power(zr.kind_sections(secs, 'a'), 'a', lv, sims=2, draws=50, perms=5)
            zr.kind_figures(zr.kind_sections(secs, 'a'), lv)
        self.assertTrue(seen)
        for levels in seen:
            self.assertIn(lv, levels)


class SequenceTest(unittest.TestCase):
    def test_sections_in_text_order_and_short_ones_counted(self):
        drawn = [(('d1', 's1'), [3, 1, 5]), (('d1', 's2'), [7, 8]), (('d2', 's3'), [2, 4])]
        secs = {('d1', 's1'): {'paragraphs': [1, 2, 3, 4, 5]}, ('d1', 's2'): {'paragraphs': [7, 8]},
                ('d2', 's3'): {'paragraphs': [2, 3, 4]}}
        agreed = [((('d1', 's1'), 5), 'method'), ((('d1', 's1'), 1), 'frame'), ((('d1', 's2'), 7), 'other'),
                  ((('d2', 's3'), 2), 'frame'), ((('d2', 's3'), 4), 'verdict')]
        out, dropped = zr.build_sections(drawn, secs, agreed, {'d1': 'x', 'd2': 'y'}, {'d1': 0, 'd2': 1})
        self.assertEqual(dropped, 1)
        self.assertEqual([s['agreed']['zones'] for s in out], [['frame', 'method'], ['frame', 'verdict']])
        self.assertEqual(out[0]['pos'], [0, 4])
        self.assertEqual(out[1]['half'], 1)

    def test_skipped_paragraphs_do_not_join_text_neighbours(self):
        s = _sec('d', 'k', ['frame', 'method', 'findings', 'verdict', 'other'], pos=[0, 1, 3, 4, 6])
        pieces = zr.cut_pieces([s])
        self.assertEqual([p['agreed']['zones'] for p in pieces], [['frame', 'method'], ['findings', 'verdict']])
        self.assertEqual(zr.text_neighbour_pairs(s), (2, 4))

    def test_merge_runs(self):
        s = _sec('d', 'k', ['frame', 'frame', 'method', 'method', 'frame'])
        self.assertEqual(zr.merge_runs([s])[0]['agreed']['zones'], ['frame', 'method', 'frame'])

    def test_counts_and_floors(self):
        secs = _ordered('a', 5, 2, 3) + _ordered('b', 4, 2, 3) + _ordered('c', 7, 1, 3)
        c = zr.kind_counts(secs)
        self.assertEqual(c['a']['documents'], 5)
        self.assertEqual(c['a']['sections'], 10)
        self.assertEqual(c['a']['paragraphs'], 30)
        self.assertEqual(zr.kinds_read(c), ['a', 'c'])


class OrderReadingTest(unittest.TestCase):
    def test_planted_order_found_in_its_kind_not_in_another(self):
        secs = _ordered('a', 8, 3, 6) + _random('b', 8, 3, 6, seed=3)
        lv = zr.deciding_level(2)
        out = {}
        for k in ('a', 'b'):
            ks = zr.kind_sections(secs, k)
            pw = zr.kind_power(ks, k, lv, sims=20, draws=200, perms=20)
            out[k] = zr.kind_reading(k, zr.kind_figures(ks, lv)['figures'], pw, lv)
        self.assertEqual(out['a']['label'], 'zone order is regular within a')
        self.assertNotIn('regular', out['b']['label'])

    def test_independent_zones_killed(self):
        ks = _random('r', 10, 3, 6, seed=11)
        lv = zr.deciding_level(1)
        fig = zr.kind_figures(ks, lv)['figures']
        self.assertTrue(zr.kind_reading('r', fig, 0.9, lv)['kill'])

    def test_small_kind_reads_cannot_tell(self):
        rng = np.random.default_rng(5)
        ks = []
        for d in range(5):
            for j in range(2 if d < 2 else 1):
                z = ['frame' if rng.random() < 0.6 else Z[int(rng.integers(1, 7))]]
                z.append('method' if rng.random() < 0.4 else Z[int(rng.integers(0, 7))])
                ks.append(_sec(f't{d}', 't', z, sk=f't{d}#{j}'))
        lv = zr.deciding_level(1)
        pw = zr.kind_power(ks, 't', lv, sims=20, draws=200, perms=20)
        r = zr.kind_reading('t', zr.kind_figures(ks, lv)['figures'], pw, lv)
        self.assertLess(pw, 0.8)
        self.assertEqual(r['label'], 'cannot tell at this size within t')

    def test_reading_branches_at_boundaries(self):
        lv = 95.0
        key = zs.ci_key(lv)
        f = lambda a, b: {'gain_a': {key: a}, 'gain_b': {key: b}}  # noqa: E731
        self.assertEqual(zr.kind_reading('K', f([0.0, 1.0], [0.1, 1.0]), 0.8, lv)['label'],
                         'no zone order shown within K')  # low end exactly 0 is a kill; power exactly 0.8
        self.assertEqual(zr.kind_reading('K', f([0.0, 1.0], [0.1, 1.0]), 0.7999, lv)['label'],
                         'cannot tell at this size within K')
        self.assertEqual(zr.kind_reading('K', f([1e-12, 1.0], [0.1, 1.0]), 0.1, lv)['label'],
                         'zone order is regular within K')
        self.assertTrue(zr.kind_reading('K', f([-1.0, 0.0], [0.1, 1.0]), 0.9, lv)['kill'])  # high end 0
        amb = zr.kind_reading('K', f([-2.0, -1.0], [0.1, 1.0]), 0.9, lv)
        self.assertFalse(amb['kill'])
        self.assertTrue(amb['label'].startswith('ambiguous'))

    def test_part_o_reading(self):
        self.assertEqual(zr.part_o_reading({}), 'cannot tell at this size: no kind is large enough')
        r = {'a': {'label': 'zone order is regular within a'}, 'b': {'label': 'cannot tell at this size within b'}}
        self.assertEqual(zr.part_o_reading(r), 'order shown in 1 of 2 kinds read')

    def test_no_document_on_both_sides_of_a_fit(self):
        secs = _ordered('a', 5, 2, 4) + _ordered('b', 5, 2, 4, offset=100)
        ks = zr.kind_sections(secs, 'a')
        calls = []
        real_t = zs.fit_transition

        def spy(seqs):
            calls.append([tuple(s) for s in seqs])
            return real_t(seqs)
        with mock.patch.object(zs, 'fit_transition', side_effect=spy):
            zr.kind_figures(ks, 95.0)
        docs = sorted({s['doc_key'] for s in ks})
        self.assertEqual(len(calls), len(docs))
        for held, call in zip(docs, calls):
            want = sorted(tuple(s['agreed']['zones']) for s in ks if s['doc_key'] != held)
            self.assertEqual(sorted(call), want)

    def test_same_seed_same_figures(self):
        ks = _random('r', 6, 2, 5, seed=2)
        a = zr.kind_figures(ks, 97.5)
        b = zr.kind_figures(ks, 97.5)
        self.assertEqual(json.dumps(a['figures'], sort_keys=True), json.dumps(b['figures'], sort_keys=True))
        self.assertEqual(zr.kind_power(ks, 'r', 97.5, sims=3, draws=50, perms=5),
                         zr.kind_power(ks, 'r', 97.5, sims=3, draws=50, perms=5))


class JoinTest(unittest.TestCase):
    def test_labels_join_by_document_and_paragraph_number(self):
        agreed = [((('d1', 'd1#v2key'), 4), 'method'), ((('d1', 'd1#v2key'), 5), 'frame')]
        lab = zr.label_map(agreed)
        keys = [[('d1#v1other', 3), ('d1#v1other', 4), ('d1#v1other', 5)]]
        plab = zr.population_labels(['d1'], keys, lab)
        self.assertEqual(plab, {(0, 1): Z.index('method'), (0, 2): Z.index('frame')})

    def test_paragraph_number_check(self):
        zr.check_paragraph_numbers({'a': 1, 'b': 2}, {'a': 1, 'b': 2, 'c': 9})
        with self.assertRaises(SystemExit):
            zr.check_paragraph_numbers({'a': 1, 'b': 2}, {'a': 1, 'b': 3})
        with self.assertRaises(SystemExit):
            zr.check_paragraph_numbers({'a': 1, 'b': 2}, {'a': 1})

    def test_label_count_stop(self):
        with self.assertRaises(SystemExit):
            zr.check_label_count(1621)
        zr.check_label_count(zr.EXPECT_LABELS)


class ScoreTest(unittest.TestCase):
    def test_z_and_keep(self):
        plab = {(0, 1): 0, (0, 2): 0, (0, 3): 2, (1, 1): 4}
        nat = [(0, 1, 0), (0, 1, 1), (0, 2, 0), (0, 4, 0), (1, 1, 0)]
        plants = [(0, 1, 3, 0), (0, 2, 1, 1), (0, 1, 5, 0), (0, 4, 1, 0), (1, 1, 3, 0)]
        k = zr.keep_and_z(nat, plants, plab)
        self.assertEqual(k['nat_keep'].tolist(), [True, True, True, False, True])
        self.assertEqual(k['plant_keep'].tolist(), [True, True, False, False, False])
        self.assertEqual(k['z_nat'][k['nat_keep']].tolist(), [0.0] * 4)
        self.assertEqual(k['z_plant'][k['plant_keep']].tolist(), [1.0, 0.0])
        self.assertTrue(np.isnan(k['z_plant'][~k['plant_keep']]).all())
        self.assertEqual(k['left_out'], {'plants': 3, 'natives': 1})

    def test_floor(self):
        self.assertTrue(zr.below_floor(499, 30))
        self.assertTrue(zr.below_floor(800, 19))
        self.assertFalse(zr.below_floor(500, 20))
        r = zr.p_reading(0.2, 0.1, floor=True)
        self.assertEqual(r['reading'], 'cannot tell at this size')

    def test_kill_boundaries(self):
        none = 'at the ceiling, matched plants cross zones often enough that a perfect reader of zones would add to W (room only)'
        self.assertEqual(zr.p_reading(0.01, 1e-12)['reading'], none)
        self.assertEqual(zr.p_reading(0.0099999, 0.001)['killed'], ['b'])
        self.assertIn('weakly', zr.p_reading(0.0099999, 0.001)['reading'])
        self.assertEqual(zr.p_reading(0.05, 0.0)['reading'], 'even at the ceiling, role adds nothing to W on matched plants')
        self.assertEqual(zr.p_reading(0.005, -0.01)['killed'], ['a', 'b'])
        self.assertEqual(zr.p_reading(0.05, 0.0)['label'], zr.P_LABEL)

    def _data(self, seed, crossers_high):
        rng = np.random.default_rng(seed)
        docs = 30
        dn = np.repeat(np.arange(docs), 40)
        wn = rng.normal(0, 1, len(dn))
        dp = np.repeat(np.arange(docs), 30)
        z = (rng.random(len(dp)) < 0.4).astype(float)
        if crossers_high:
            wp = np.where(z == 1, 20 + rng.random(len(dp)), rng.normal(0.5, 1, len(dp)))
        else:
            wp = rng.normal(0.3, 1, len(dp))  # W blind to the crossings
        return wp, z, dp, wn, np.zeros(len(dn)), dn, docs

    def test_crossings_W_already_separates_read_a(self):
        wp, z, dp, wn, zn, dn, docs = self._data(1, True)
        fig = zr.ceiling(wp, z, dp, wn, zn, dn, [f'd{i}' for i in range(docs)])
        self.assertEqual(zr.p_reading(fig['diff']['point'], fig['diff']['ci95'][0])['killed'][:1], ['a'])

    def test_crossings_W_misses_add(self):
        wp, z, dp, wn, zn, dn, docs = self._data(2, False)
        fig = zr.ceiling(wp, z, dp, wn, zn, dn, [f'd{i}' for i in range(docs)])
        r = zr.p_reading(fig['diff']['point'], fig['diff']['ci95'][0])
        self.assertEqual(r['killed'], [])
        a = zr.ceiling(wp, z, dp, wn, zn, dn, [f'd{i}' for i in range(docs)])
        self.assertEqual(a['diff'], fig['diff'])  # same seed, same figures

    def test_permuted_labels(self):
        lab = {('d1', 3): 0, ('d1', 1): 1, ('d1', 2): 2, ('d2', 5): 3, ('d3', 1): 4}
        a = zr.permuted_labels(['d2', 'd1', 'dx'], lab, seed=7)
        b = zr.permuted_labels(['d2', 'd1', 'dx'], lab, seed=7)
        self.assertEqual(a, b)
        self.assertEqual(sorted(a), [('d1', 1), ('d1', 2), ('d1', 3), ('d2', 5)])
        self.assertEqual(sorted(a[('d1', p)] for p in (1, 2, 3)), [0, 1, 2])
        rng = np.random.default_rng(7)
        rng.permutation(1)  # d2 first, then d1 by paragraph number
        perm = rng.permutation(3)
        self.assertEqual([a[('d1', p)] for p in (1, 2, 3)], [[1, 2, 0][i] for i in perm])


class ProbeTest(unittest.TestCase):
    def test_probe_never_fits_on_the_sentences_half(self):
        rng = np.random.default_rng(0)
        B = rng.normal(size=(40, 3))
        y = np.arange(40) % 3
        half = np.array([0] * 20 + [1] * 20)
        seen = []

        def fit(X, yy, classes):
            seen.append(len(X))
            return np.zeros((X.shape[1], classes)), np.zeros(classes)
        models = zr.probe_models(B, y, half, 7, fit=fit)
        self.assertEqual(seen, [20, 20])
        self.assertEqual(models[0]['trained_on_half'], 1)
        self.assertEqual(models[1]['trained_on_half'], 0)
        mean0 = B[half == 1].mean(0)
        np.testing.assert_allclose(models[0]['mu'], mean0)
        p = zr.probe_score(models[0], np.zeros(3), 2)
        self.assertAlmostEqual(p, 1 - 1 / 7)

    def test_probe_learns(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 3, 200)
        B = np.eye(3)[y] * 3 + rng.normal(0, 0.3, (200, 3))
        half = np.arange(200) % 2
        m = zr.probe_models(B, y, half, 7)
        self.assertLess(zr.probe_score(m[0], B[0], int(y[0])), 0.5)


class RederiveTest(unittest.TestCase):
    def test_stop_fires_on_a_changed_figure(self):
        good = {'W': 0.73634, 'plants': 6007, 'skipped': 1, 'hits': 1979}
        zr.check_rederived(good)
        for k, v in (('W', 0.7364), ('plants', 6006), ('hits', 1978), ('skipped', 0)):
            with self.assertRaises(SystemExit):
                zr.check_rederived({**good, k: v})

    def test_plant_count_check(self):
        zr.check_plant_count(6007, 1)
        with self.assertRaises(SystemExit):
            zr.check_plant_count(6008, 1)


def _fake_data():
    secs = _ordered('a', 6, 2, 4) + _random('b', 5, 2, 3, seed=4)
    for s in secs:
        s['half'] = int(s['doc_key'][-1]) % 2
    rng = np.random.default_rng(9)
    docs = 25
    nat = [(k, q, i) for k in range(docs) for q in (1, 2, 3) for i in range(4)]
    plants = [(k, q, h, 0) for k in range(docs) for q, h in ((1, 3), (2, 0), (3, 1))]
    plab = {(k, q): int(rng.integers(0, 7)) for k in range(docs) for q in range(4)}
    del plab[(0, 1)]
    wn = rng.normal(0, 1, len(nat))
    wp = rng.normal(1, 1, len(plants))
    P = {'doc_ids': [f'doc{k:02d}' for k in range(docs)], 'nat_keys': nat, 'plant_keys': plants,
         'plab': plab, 'skipped': 1, 'plants_total': 6007,
         'labels_by_doc_par': {(f'doc{k:02d}', q): z for (k, q), z in plab.items()}}
    S = {'W_p': wp, 'W_n': wn, 'dp': np.array([p[0] for p in plants]), 'dn': np.array([n[0] for n in nat]),
         'elig_p': np.ones(len(plants), bool), 'elig_n': np.ones(len(nat), bool),
         'rederived': {'W': 0.7363, 'plants': 6007, 'skipped': 1, 'hits': 1979},
         'probe_p': rng.random(len(plants)), 'probe_n': rng.random(len(nat)),
         'par_no': {(k, q): q for k in range(docs) for q in range(4)},
         'other': {'far': {'keys': plants, 'W_p': wp + 1, 'dp': np.array([p[0] for p in plants]), 'W_n': wn},
                   'near': {'keys': plants, 'W_p': wp - 1, 'dp': np.array([p[0] for p in plants]), 'W_n': wn}}}
    return {'sections': secs, 'dropped_sections': 3, 'labels': zr.EXPECT_LABELS, 'P': P,
            'scores': lambda: S}


class CommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / 'zp03'
        self.data = _fake_data()
        self.kw = {'sims': 3, 'sim_draws': 40, 'sim_perms': 4}

    def tearDown(self):
        self.tmp.cleanup()

    def test_order_and_refusals(self):
        with self.assertRaises(SystemExit):
            zr.power_cmd(self.out, **self.kw)
        with self.assertRaises(SystemExit):
            zr.read_cmd(self.out, data=self.data, draws=50)
        c = zr.count_cmd(self.out, data=self.data)
        self.assertNotIn('gain_a', json.dumps(c))
        self.assertNotIn('auc', json.dumps(c).lower())
        with self.assertRaises(SystemExit):
            zr.count_cmd(self.out, data=self.data)
        with self.assertRaises(SystemExit):
            zr.read_cmd(self.out, data=self.data, draws=50)
        p = zr.power_cmd(self.out, **self.kw)
        self.assertNotIn('gain_a', json.dumps(p))
        with self.assertRaises(SystemExit):
            zr.power_cmd(self.out, **self.kw)
        r = zr.read_cmd(self.out, data=self.data, draws=50)
        self.assertIn('order', r['readings'])
        self.assertIn('placement', r['readings'])
        self.assertTrue((self.out / 'results.json.sha256').exists())
        with self.assertRaises(SystemExit):
            zr.read_cmd(self.out, data=self.data, draws=50)
        arr = np.load(self.out / 'part_p_items.npz')
        self.assertIn('W', arr.files)
        self.assertIn('Z', arr.files)

    def test_read_stops_on_changed_sequences(self):
        zr.count_cmd(self.out, data=self.data)
        zr.power_cmd(self.out, **self.kw)
        self.data['sections'][0]['agreed']['zones'][0] = 'other' if \
            self.data['sections'][0]['agreed']['zones'][0] != 'other' else 'frame'
        with self.assertRaises(SystemExit):
            zr.read_cmd(self.out, data=self.data, draws=50)
        self.assertFalse((self.out / 'results.json').exists())


if __name__ == '__main__':
    unittest.main()
