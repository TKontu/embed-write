"""EP-25 structure check with known sensitivity, on synthetic data (LLM-built); offline."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments import epistemic_structure as st
from experiments import epistemic_structure2 as s2

SIZES = np.array([400] * 6 + [150] * 20 + [40] * 15)
DOC, POS = s2.layout(SIZES)
P = dict(s2.PARAMS, subsample=2500, directions=300, rotations=199, bank_draws=200, check_draws=40, run_seeds=3, thin=2)


def corpus(seed=0):
    """Five correlated, autocorrelated columns (scores and log length), two of them skewed."""
    rng = np.random.default_rng(seed)
    n = len(DOC)
    load = rng.normal(size=(5, 5)) * 0.3 + np.eye(5)
    slow = rng.normal(size=(n, 5))
    for t in range(1, n):  # one AR(1) part, restarted in no document: the model's own kind of memory
        slow[t] = 0.7 * slow[t - 1] + np.sqrt(1 - 0.49) * slow[t]
    v = (rng.normal(size=(n, 5)) + 0.8 * slow) @ load.T
    v[:, 0], v[:, 4] = np.exp(v[:, 0] / 4), np.exp(v[:, 4] / 5)
    return v + rng.normal(0, 2, (len(SIZES), 5))[DOC]


def skewness(x):
    return (st.standardise(x) ** 3).mean(axis=0)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.props = s2.fit_properties(corpus(), DOC, P)
        cls.bank = s2.make_bank(cls.props, P)
        cls.rule = s2.calibrate(cls.bank)

    def scores(self, seed):
        return s2.surrogate(self.props, np.random.default_rng([9, seed]))[:, :s2.M]

    def read(self, x, seed, mask=None):
        return s2.assess(x, DOC, seed, self.bank, self.rule, P, mask)


class Surrogates(Base):
    def test_keep_covariance_marginals_and_autocorrelation(self):
        real = st.standardise(s2.centre(corpus(), DOC))
        want = s2.measure(real, DOC)
        fakes = [s2.surrogate(self.props, np.random.default_rng([8, s])) for s in range(8)]
        got = np.mean([s2.measure(f, DOC) for f in fakes], axis=0)
        self.assertLess(np.abs(got[0] - want[0]).max(), s2.BOUNDS['correlation'])
        self.assertLess(np.abs(got[1:] - want[1:]).max(), s2.BOUNDS['autocorrelation'])
        q = (0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98)
        mine = np.mean([np.quantile(f, q, axis=0) for f in fakes], axis=0)
        self.assertLess(np.abs(mine - np.quantile(real, q, axis=0)).max(), s2.BOUNDS['quantile'])
        self.assertGreater(skewness(fakes[0])[0], 0.3)

    def test_are_centred_in_documents_and_no_copy_of_the_scores(self):
        x = s2.surrogate(self.props, np.random.default_rng(1))
        self.assertLess(np.abs(s2.centre(x, DOC) - x).max(), 1e-9)
        real = st.standardise(s2.centre(corpus(), DOC))
        self.assertLess(np.abs((x * real).mean(axis=0)).max(), 0.1)
        self.assertFalse(np.isin(np.round(x[:, 0], 9), np.round(real[:, 0], 9)).any())


class Planting(Base):
    def test_distance_is_in_sd_before_planting_and_share_is_kept(self):
        x, move = self.scores(1), np.array([1.0, 0, 0, 0])
        rng = np.random.default_rng(0)
        y, group = s2.plant(x, DOC, move, 0.1, 3.0, 'random', rng)
        self.assertEqual(group.sum(), round(0.1 * len(x)))
        gap = y[group].mean(axis=0) - y[~group].mean(axis=0)
        # standardised again: the SD of the moved column grows to sqrt(1 + 0.09 * 9)
        self.assertAlmostEqual(gap[0], 3 / np.sqrt(1 + 0.09 * 9), delta=0.15)
        self.assertLess(np.abs(gap[1:]).max(), 0.15)

    def test_clumped_groups_sit_in_fewer_documents_and_in_passages(self):
        x, move = self.scores(1), np.ones(4)
        groups = {k: s2.plant(x, DOC, move, 0.1, 1.0, k, np.random.default_rng(3))[1] for k in ('random', 'clumped')}
        docs = {k: len(np.unique(DOC[g])) for k, g in groups.items()}
        follow = {k: (g[:-1] & g[1:]).sum() / g.sum() for k, g in groups.items()}
        self.assertLess(docs['clumped'], docs['random'] / 2)
        self.assertGreater(follow['clumped'], 0.7)
        self.assertLess(follow['random'], 0.3)
        self.assertEqual(groups['clumped'].sum(), groups['random'].sum())

    def test_own_spread_shrinks_the_group_only(self):
        x = self.scores(1)
        y, group = s2.plant(x, DOC, np.array([1.0, 0, 0, 0]), 0.3, 2.0, 'spread', np.random.default_rng(3))
        self.assertLess(y[group, 1].std(), 0.75 * y[~group, 1].std())

    def test_marks_have_the_stated_recall_and_share_of_wrong_members(self):
        group = np.zeros(10000, bool)
        group[:1000] = True
        mask = s2.marks(group, np.random.default_rng(0), recall=0.5, wrong=0.2)
        self.assertEqual((mask & group).sum(), 500)
        self.assertEqual((mask & ~group).sum(), 125)

    def test_joint_distance_is_the_mahalanobis_distance(self):
        r = np.eye(4)
        r[0, 1] = r[1, 0] = 0.6
        self.assertAlmostEqual(s2.joint_distance(r, np.array([1.0, 0, 0, 0])), 1 / np.sqrt(1 - 0.36))
        self.assertAlmostEqual(s2.joint_distance(r, np.array([0, 0, 1.0, 1.0])), np.sqrt(2))


class Rule(Base):
    def test_false_alarm_rate_on_fresh_surrogates_is_within_its_bound(self):
        got = [self.read(self.scores(100 + s), s)['whole'] for s in range(60)]
        rate = np.mean([g != s2.NOTHING for g in got])
        # 60 draws and a small bank: the bound plus three standard errors
        self.assertLess(rate, s2.RULE['whole_alarm'] + 3 * np.sqrt(0.05 * 0.95 / 60))
        self.assertLessEqual(self.rule['bank_alarm'], s2.RULE['whole_alarm'])

    def test_a_large_group_is_seen_and_its_place_is_named(self):
        for s in range(4):
            x, _ = s2.plant(self.scores(s), DOC, np.ones(4), 0.5, 4.0, 'random', np.random.default_rng(s))
            self.assertEqual(self.read(x, s)['whole'], s2.GROUPS)

    def test_skewed_marginals_without_groups_are_not_called_structure(self):
        props = dict(self.props, marginals=[[-0.5, 0.95, 0.5 / 1, 0.0]] + self.props['marginals'][1:])
        z = np.linspace(-1, 3, 9)
        props['marginals'][0] = np.polynomial.polynomial.polyfit(z, np.exp(z / 2), 3).tolist()
        for s in range(6):
            x = s2.surrogate(props, np.random.default_rng([7, s]))[:, :4]
            self.assertGreater(skewness(x)[0], 0.7)
            self.assertNotEqual(self.read(x, s)['whole'], s2.GROUPS)

    def test_skewed_common_factor_is_never_called_groups(self):
        """Not one Gaussian copula: the shape figures may fire (a limit named in the record), the valley must not."""
        for s in range(6):
            x = s2.cloud('common skewed factor', self.props, np.random.default_rng([6, s]))
            self.assertNotEqual(self.read(x, s)['whole'], s2.GROUPS)

    def test_the_four_readings(self):
        a, b = np.eye(4)[0], np.eye(4)[1]
        shape, valley = 'scan', 'valley'
        def whole(fired, axes):
            p = {n: 0.5 for n in s2.RULE['figures']} | {n: 1e-4 for n in fired}
            return s2.reading(p, {n: a for n in p} | axes, 0.01)['whole']
        self.assertEqual(whole([], {}), s2.NOTHING)
        self.assertEqual(whole([shape], {}), s2.ONE)
        self.assertEqual(whole([shape, valley], {}), s2.GROUPS)
        self.assertEqual(whole([shape, valley], {valley: b}), s2.DISAGREE)
        self.assertEqual(whole([shape, 'shape:0'], {}), s2.DISAGREE)  # two shape figures, no valley

    def test_rank_is_one_sided_and_never_zero(self):
        self.assertEqual(s2.rank(5.0, np.arange(4.0)), 1 / 5)
        self.assertEqual(s2.rank(2.0, np.arange(4.0)), 3 / 5)

    def test_seed_changes_subsample_splits_and_baseline_draws(self):
        a, b, again = (s2.choices(DOC, s, P) for s in (1, 2, 1))
        for name in ('subsample', 'half'):
            self.assertFalse(np.array_equal(a[name], b[name]))
            np.testing.assert_array_equal(a[name], again[name])
        x = self.scores(0)
        self.assertNotEqual(s2.figures(x, DOC, 1, P)[0]['kmeans'], s2.figures(x, DOC, 2, P)[0]['kmeans'])
        one, two, same = (s2.bank_draw(self.props, P, s) for s in (1, 2, 1))
        self.assertNotEqual(one, two)
        self.assertEqual(one, same)
        self.assertNotEqual(s2.bank_draw(self.props, dict(P, seed=P['seed'] + 1), 1), one)

    def test_places_where_power_does_not_grow_are_flagged(self):
        self.assertEqual(s2.falls([0.4, 1, 2], [0.0, 0.5, 1.0], [20, 20, 20]), [])
        self.assertEqual(s2.falls([0.4, 1, 2], [0.0, 1.0, 0.4], [20, 20, 20]), [2])

    def test_every_drop_below_an_earlier_maximum_is_counted(self):
        self.assertEqual(s2.drops([0.0, 0.5, 0.45, 1.0, 0.8, 0.95]), {'all': 3, 'at_least_0.1': 1})
        self.assertEqual(s2.drops([0.0, 0.5, 1.0]), {'all': 0, 'at_least_0.1': 0})

    def test_the_master_seed_is_new(self):
        self.assertNotEqual(s2.PARAMS['seed'], 3132)  # used by document-run1 and document
        self.assertEqual(s2.PARAMS['seeds'], 20)
        self.assertNotIn('first_seeds', s2.PARAMS)


class Anchor(Base):
    def test_marks_at_random_stand_apart_no_more_often_than_stated(self):
        hits = 0
        for s in range(40):
            rng = np.random.default_rng([5, s])
            _, group = s2.plant(self.scores(s), DOC, np.ones(4), 0.1, 0.0, 'clumped', rng)
            got = self.read(self.scores(s), s, s2.marks(group, rng))
            hits += got['anchor']['reading'] != s2.NOT_APART
        self.assertLessEqual(hits, 7)  # bound 0.04 over four dimensions; 7 of 40 has probability under 0.001

    def test_a_small_shift_is_seen_with_the_anchor_only(self):
        apart = 0
        for s in range(5):
            rng = np.random.default_rng([4, s])
            y, group = s2.plant(self.scores(s), DOC, np.array([0, 0, 1.0, 0]), 0.1, 0.8, 'random', rng)
            got = self.read(y, s, s2.marks(group, rng))
            apart += s2.DIMS[2] in got['anchor']['apart']
            self.assertNotEqual(got['whole'], s2.GROUPS)
        self.assertGreaterEqual(apart, 4)

    def test_graded_marks_in_one_cloud_stand_apart_too(self):
        """The anchor sees a shift, not a group: a limit that the record names."""
        valley = 0
        for s in range(12):  # one draw alone is too coarse at alpha 0.01 against a bank of 200
            x = self.scores(s)
            mask = np.random.default_rng([1, s]).uniform(size=len(x)) < 1 / (1 + np.exp(2.5 - x[:, 1]))
            got = self.read(x, s, mask)['anchor']
            self.assertIn(s2.DIMS[1], got['apart'])
            valley += got['reading'] == s2.APART_VALLEY
        self.assertLessEqual(valley, 1)


class Spaces(unittest.TestCase):
    def test_length_is_removed_inside_documents(self):
        v = corpus()
        out = s2.without_length(v[:, :4], v[:, 4], DOC)
        centred = s2.centre(v, DOC)
        self.assertGreater(abs(np.corrcoef(centred[:, 0], centred[:, 4])[0, 1]), 0.05)
        self.assertLess(np.abs([np.corrcoef(c, centred[:, 4])[0, 1] for c in out.T]).max(), 1e-9)

    def test_section_means_remove_topic_and_autocorrelation(self):
        rng = np.random.default_rng(0)
        section = np.repeat(np.arange(len(DOC) // 20 + 1), 20)[:len(DOC)]
        section = np.unique(np.column_stack([DOC, section]), axis=0, return_inverse=True)[1].ravel()
        x = rng.normal(size=(len(DOC), 4)) + rng.normal(size=(section.max() + 1, 4))[section]
        out, before, after = s2.without_sections(x, DOC, section, least=5)
        self.assertGreater(min(before['1']), 0.3)
        self.assertLess(max(after['1']), 0.05)
        size = np.bincount(section)
        big = size[section] >= 5
        self.assertLess(np.abs(np.bincount(section[big], out[big, 0])).max(), 1e-9)
        # a section below ``least`` would be centred on itself: it uses its document
        small = ~big
        if small.any():
            np.testing.assert_allclose(out[small], s2.centre(x, DOC)[small])

    def test_sections_are_runs_of_one_heading(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = Path(tmp) / 'frame.jsonl'
            rows = [('a', 'x'), ('a', 'x'), ('a', 'y'), ('a', 'x'), ('b', 'x')]
            frame.write_text(''.join(json.dumps({'sentence_id': str(i), 'doc_id': d, 'context': {'heading': h}}) + '\n'
                                     for i, (d, h) in enumerate(rows)))
            self.assertEqual(s2.sections(frame, [str(i) for i in range(5)]).tolist(), [0, 0, 1, 2, 3])
            with self.assertRaises(SystemExit):
                s2.sections(frame, ['0', '9', '2', '3', '4'])


class Files(unittest.TestCase):
    """The command line from vectors to ``run`` on a synthetic corpus."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = d = Path(cls.tmp.name)
        rng = np.random.default_rng(0)
        v = corpus()
        store = np.column_stack([v[:, :4], rng.normal(size=(len(DOC), 12))]).astype(np.float32)
        np.save(d / 'vectors.npy', store)
        np.save(d / 'directions.npy', np.eye(16)[:4])
        np.save(d / 'mask.npy', rng.uniform(size=(4, len(DOC))) < 0.1)
        words = np.round(400 * np.exp(st.standardise(v[:, 4]) / 3)).astype(int)  # smooth log length
        with (d / 'units.jsonl').open('w') as fh, (d / 'frame.jsonl').open('w') as fr:
            for i, k in enumerate(DOC):
                fh.write(json.dumps({'doc': int(k), 'members': [str(i)], 'text': f's{i} ' + 'w ' * int(words[i] - 1)}) + '\n')
                fr.write(json.dumps({'sentence_id': str(i), 'doc_id': str(k), 'context': {'heading': str(POS[i] // 30)}}) + '\n')
        cls.params = dict(P, bank_draws=60, check_draws=4, seeds=3, run_seeds=2, fit_draws=20)  # fit within bounds
        cls.grid = {'cases': ['four: main axis'], 'shares': [0.5], 'distances': [1.0, 4.0], 'layouts': ['random']}
        cls.args = {k: d / f for k, f in (('units', 'units.jsonl'), ('vectors', 'vectors.npy'), ('frame', 'frame.jsonl'),
                                          ('directions', 'directions.npy'), ('mask', 'mask.npy'))}
        cls.args |= {'out': d / 'out', 'space': 'document'}
        with contextlib.redirect_stdout(io.StringIO()):
            s2.properties(cls.args, cls.params)
            s2.bank_command(cls.args, cls.params, workers=1)
            s2.power(cls.args, cls.params, cls.grid, workers=2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def frozen(self):
        (self.dir / 'out/metrics.json').unlink(missing_ok=True)
        s2.freeze(self.args, self.params)

    def run_(self, **change):
        with contextlib.redirect_stdout(io.StringIO()):
            return s2.run(self.args | change, self.params)

    def test_power_table_counts_seeds_and_grows(self):
        table = json.loads((self.dir / 'out/power.json').read_text())
        near, far = (next(r for r in table['cells'] if r['distance'] == d) for d in (1.0, 4.0))
        self.assertEqual({r['seeds'] for r in table['cells']}, {3})
        self.assertIn('drops', table)
        self.assertEqual(set(table['drops']), {'seen', 'groups', 'apart'})
        self.assertEqual(far['whole'][s2.GROUPS], 1.0)
        self.assertLess(near['whole'][s2.GROUPS], 1.0)
        self.assertGreater(far['joint_distance'], far['distance'])

    def test_power_is_resumable_and_refuses_other_settings(self):
        path = self.dir / 'out/power.json'
        old = json.loads(path.read_text())
        with contextlib.redirect_stdout(io.StringIO()):
            s2.power(self.args, self.params, self.grid, workers=1)
        self.assertEqual(json.loads(path.read_text())['cells'], old['cells'])
        with self.assertRaisesRegex(SystemExit, 'refused'):
            s2.power(self.args, dict(self.params, thin=3), self.grid, workers=1)

    def test_run_without_a_freeze_is_refused(self):
        (self.dir / 'out/freeze.json').unlink(missing_ok=True)
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.run_()

    def test_run_reads_synthetic_files(self):
        self.frozen()
        got = self.run_()
        self.assertEqual(got['units'], len(DOC))
        self.assertIn(got['reading']['whole'], s2.READINGS)
        self.assertEqual(len(got['seeds']), 2)
        self.assertEqual(len(got['anchor']), 4)
        self.assertLessEqual(got['peak_vectors'], s2.PARAMS['block'])

    def test_run_refuses_a_changed_rule_parameter_table_bank_or_input(self):
        self.frozen()
        with self.assertRaisesRegex(SystemExit, 'params'):
            s2.run(self.args, dict(self.params, thin=3))
        old = s2.RULE['whole_alarm']
        try:
            s2.RULE['whole_alarm'] = 0.2
            with self.assertRaisesRegex(SystemExit, 'rule'):
                self.run_()
        finally:
            s2.RULE['whole_alarm'] = old
        for name in ('power.json', 'bank.jsonl', 'properties.json'):
            with self.subTest(name), self.changed(self.dir / 'out' / name):
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.run_()
        for name in ('units', 'vectors', 'directions', 'mask', 'frame'):
            with self.subTest(name), self.changed(self.args[name]):
                with self.assertRaisesRegex(SystemExit, name):
                    self.run_()
        self.run_()

    def test_freeze_refuses_parts_that_do_not_belong_together(self):
        with self.changed(self.dir / 'out/bank.jsonl'):
            with self.assertRaisesRegex(SystemExit, 'refused'):
                self.frozen()
        with self.changed(self.args['directions']):
            with self.assertRaisesRegex(SystemExit, 'refused'):
                self.frozen()

    def test_calibration_carries_the_code_hash_and_power_checks_it(self):
        calib = json.loads((self.dir / 'out/calibration.json').read_text())
        self.assertEqual(calib['code'], s2.code_hashes())
        path = self.dir / 'out/calibration.json'
        old = path.read_bytes()
        try:
            path.write_text(json.dumps(dict(calib, code={'x': 'y'})))
            with self.assertRaisesRegex(SystemExit, 'code'):
                s2.power(self.args, self.params, self.grid, workers=1)
        finally:
            path.write_bytes(old)

    def test_null_mask_anchor_rate_on_fresh_surrogates(self):
        calib = json.loads((self.dir / 'out/calibration.json').read_text())
        for kind in ('random', 'clumped'):
            rate = calib['check']['null_mask_anchor'][kind]
            self.assertGreaterEqual(rate, 0.0)
            self.assertLessEqual(rate, 1.0)

    def test_freeze_refuses_a_surrogate_fit_outside_its_bounds(self):
        path = self.dir / 'out/properties.json'
        old = path.read_bytes()
        try:
            path.write_text(json.dumps(dict(json.loads(old), within_bounds=False)))
            with self.assertRaisesRegex(SystemExit, 'bounds'):
                self.frozen()
        finally:
            path.write_bytes(old)

    def test_a_second_freeze_after_run_is_refused(self):
        self.frozen()
        self.run_()
        with self.assertRaisesRegex(SystemExit, 'after run'):
            s2.freeze(self.args, self.params)
        (self.dir / 'out/metrics.json').unlink()

    def test_properties_hold_no_score_and_no_text(self):
        text = (self.dir / 'out/properties.json').read_text()
        self.assertLess(len(text), 20000)
        self.assertNotIn('"w w', text)

    @contextlib.contextmanager
    def changed(self, path):
        old = path.read_bytes()
        path.write_bytes(old + b'\n')
        try:
            yield
        finally:
            path.write_bytes(old)


if __name__ == '__main__':
    unittest.main()
