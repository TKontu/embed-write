"""MV-31 on invented sections, vectors and labels."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from experiments import move_probe as probe
from experiments.moves_inventory import kappa

NAMES = ('describe', 'report', 'conclude')
SOURCES = ('MV-20', 'MV-27', 'MV-28')


def invented(label, documents=20, each=30, dims=12, planted=0., seed=7):
    """Rows as ``population`` and ``label_rows`` leave them, and their vectors. ``label(position, rng)`` names the
    move; ``planted`` is how far a move pushes the vector from noise."""
    rng = np.random.default_rng(seed)
    centres = {m: rng.normal(size=dims) for m in NAMES}
    rows, vectors = [], []
    for d in range(documents):
        texts = [' '.join(['word'] * int(rng.integers(5, 30))) for _ in range(each)]
        paragraphs = [dict(text='', frame=texts[a:a + 5]) for a in range(0, each, 5)]
        for r in probe.section_rows(SOURCES[d % 3], (f'doc{d:02}', 's'), [f'{d}-{i}' for i in range(each)], paragraphs):
            move = label(r['at'], rng)
            rows.append(r | dict(M=move, D=move))
            vectors.append(planted * centres[move] + rng.normal(size=dims))
    return rows, np.array(vectors)


def at_random(_, rng):
    return NAMES[rng.integers(3)]


def by_place(at, _):
    return NAMES[0] if at == 0 else NAMES[1] if at % 5 == 0 else NAMES[2]


def measure(rows, vectors, draws=200):
    with mock.patch.object(probe, 'DRAWS', draws), mock.patch.object(probe, 'FEWEST_LABELLED', 100), \
            mock.patch.object(probe, 'FEWEST_SENTENCES', 15):
        return probe.evaluate(rows, vectors)


class PlaceTests(unittest.TestCase):
    def test_place_columns_by_hand_also_when_only_some_paragraphs_were_asked(self):
        paragraphs = [dict(text='', frame=['a b', 'c']), dict(text='no frame sentence', frame=[]),
                      dict(text='', frame=['d e f']), dict(text='', frame=['g', 'h  i\nj k'])]
        rows = probe.section_rows('MV-27', ('d', 's'), list('12345'), paragraphs)
        want = [[0, 0, 1, 0, 1, 0, np.log(2), np.log(5)], [.25, 0, 0, 1, 0, 0, 0, np.log(5)],
                [.5, .5, 1, 1, 0, 0, np.log(3), np.log(5)], [.75, 1, 1, 0, 0, 0, 0, np.log(5)],
                [1, 1, 0, 1, 0, 1, np.log(4), np.log(5)]]
        np.testing.assert_allclose([r['place'] for r in rows], want)
        asked = probe.section_rows('MV-28', ('d', 's'), list('12345'), paragraphs, [dict(start=3, sentences=2)])
        self.assertEqual([(r['sid'], r['at']) for r in asked], [('4', 3), ('5', 4)])
        np.testing.assert_allclose([r['place'] for r in asked], want[3:])
        one = probe.section_rows('MV-27', ('d', 's'), ['1'], [dict(text='', frame=['a'])])
        self.assertEqual(one[0]['place'], [0, 0, 1, 1, 1, 1, 0, 0])

    def test_standardising_uses_the_training_rows_and_takes_a_deviation_of_zero_as_one(self):
        train = np.array([[1., .1], [3., .1], [5., .1]])
        a, b = probe.standardised(train, np.array([[3., 1.1]]))
        np.testing.assert_allclose(a, [[-np.sqrt(1.5), 0], [0, 0], [np.sqrt(1.5), 0]], atol=1e-12)
        np.testing.assert_allclose(b, [[0, 1.]], atol=1e-12)


class LabelTests(unittest.TestCase):
    def test_a_label_needs_both_readers_one_of_the_eight_moves_and_a_class_over_the_floor(self):
        rows = []
        def add(n, documents, m, d):
            rows.extend(dict(doc=f'd{i % documents}', M=m, D=d) for i in range(n))
        add(1940, 12, 'describe', 'describe')
        add(60, 10, 'report', 'report')
        add(59, 12, 'orient', 'orient')
        add(90, 9, 'support', 'support')
        add(70, 12, 'other', 'other')
        add(70, 12, 'explain', 'qualify')
        add(70, 12, 'explain', None)
        labels, kept, counts = probe.choose(rows)
        self.assertEqual(kept, ['describe', 'report'])  # in the inventory's order
        self.assertEqual(Counter(labels), {'describe': 1940, 'report': 60, None: 359})
        self.assertEqual(counts['labelled'], 2000)
        self.assertEqual(counts['agreed'], 2149)
        self.assertEqual(counts['moves']['orient'], dict(sentences=59, documents=12, kept=False))
        self.assertEqual(counts['moves']['support'], dict(sentences=90, documents=9, kept=False))
        self.assertEqual(counts['moves']['explain'], dict(sentences=0, documents=0, kept=False))
        self.assertEqual(counts['fell_out'], 149)
        self.assertEqual(counts['not_agreed'], dict(unanswered=70, differ=70, other=70))
        with self.assertRaisesRegex(SystemExit, '1999'):
            probe.choose(rows[1:])

    def test_mv20_labels_are_replayed_in_chunk_order(self):
        freeze = dict(main=[['a', 's'], ['b', 's']], chunks=dict(minimax=2, deepseek=3), jobs=dict(M=3, D=2))
        sizes = {('a', 's'): 3, ('b', 's'): 1}
        outcomes = {('M', 0): ['report', 'orient'], ('M', 1): ['other'], ('M', 2): ['support'],
                    ('D', 0): ['report', None, 'explain'], ('D', 1): ['qualify']}
        replay = probe.mv20_as_mv27(freeze, sizes)
        stored = {r: probe.names.stored(replay, outcomes, 'MV-27', r) for r in 'MD'}
        rows = [dict(source='MV-20', section=k, at=i) for k, n in sizes.items() for i in range(n)]
        probe.label_rows(rows, {'MV-20': stored})
        self.assertEqual([r['M'] for r in rows], ['report', 'orient', 'other', 'support'])
        self.assertEqual([r['D'] for r in rows], ['report', None, 'explain', 'qualify'])
        with self.assertRaisesRegex(SystemExit, 'labels'):
            probe.label_rows(rows[:-1], {'MV-20': stored})


class FoldTests(unittest.TestCase):
    def test_documents_go_largest_first_into_the_emptiest_fold(self):
        sizes = dict(a=5, b=9, c=5, d=4, e=3, f=3, g=2, h=0)
        docs = [d for d, n in sizes.items() for _ in range(max(n, 1))]
        labels = [m for d, n in sizes.items() for m in (['report'] * n or [None])]
        # b 9, a 5, c 5, d 4, e 3 one fold each; f joins e (3), g joins d (4), h the fewest, lowest fold
        self.assertEqual(probe.folds(docs, labels), dict(b=0, a=1, c=2, d=3, e=4, f=4, g=3, h=1))

    def test_no_document_is_in_training_and_test(self):
        rows, vectors = invented(at_random, planted=1.)
        labels = [r['M'] for r in rows]
        fold = probe.folds([r['doc'] for r in rows], labels)
        self.assertEqual(len(fold), 20)
        seen = []
        real = probe.fit.minimise
        def spy(X, y, classes):
            seen.append(len(X))
            return real(X, y, classes)
        with mock.patch.object(probe.fit, 'minimise', spy):
            before, fits = probe.held_out(vectors, labels, rows, fold, list(NAMES))
        self.assertEqual(seen, [480] * 5)
        self.assertEqual([(f['train'], f['test']) for f in fits], [(480, 120)] * 5)
        # Other labels for one whole fold leave its own predictions as they were, and move the others'.
        own = np.array([fold[r['doc']] == 2 for r in rows])
        changed = [NAMES[0] if mine else m for mine, m in zip(own, labels)]
        after, _ = probe.held_out(vectors, changed, rows, fold, list(NAMES))
        np.testing.assert_array_equal(np.array(before)[own], np.array(after)[own])
        self.assertTrue((np.array(before)[~own] != np.array(after)[~own]).any())


class FigureTests(unittest.TestCase):
    def test_planted_vectors_are_recovered(self):
        got = measure(*invented(at_random, planted=1.5))
        self.assertGreater(got['figures']['B']['kappa'], .8)
        self.assertLess(got['figures']['A']['kappa'], .2)
        self.assertEqual(got['reading']['number'], 2)
        self.assertEqual(len(got['fits']), 15)
        self.assertTrue(all(f['converged'] and f['gradient_max'] <= 1e-5 for f in got['fits']))

    def test_noise_is_not_recovered(self):
        got = measure(*invented(at_random))
        self.assertLess(abs(got['figures']['B']['kappa']), .15)
        self.assertEqual(got['reading']['number'], 3)

    def test_a_label_that_follows_place_only_gives_no_gain_of_c_over_a(self):
        got = measure(*invented(by_place))
        self.assertGreater(got['figures']['A']['kappa'], .95)
        self.assertLessEqual(got['figures']['C-A']['kappa'], 0)
        self.assertLessEqual(got['figures']['C-A']['interval'][0], 0)
        self.assertNotIn(got['reading']['number'], (2, 4))

    def test_interval_is_the_rows_bootstrap_with_one_matrix_and_undefined_draws_left_out(self):
        docs = ['z', 'a', 'a', 'm', 'z', 'm']
        truth = ['report', 'orient', 'orient', 'report', 'report', 'orient']
        guesses = dict(A=['report', 'orient', 'report', 'report', 'report', 'report'], B=truth,
                       C=['report', 'orient', 'orient', 'report', 'report', 'report'])
        got = probe.figures(guesses, truth, docs)
        place = np.array(['amz'.index(d) for d in docs])
        samples = {arm: [] for arm in 'ABC'}
        for draw in np.random.default_rng(20261220).integers(0, 3, size=(2000, 3)):
            w = np.bincount(draw, minlength=3)[place]
            for arm in samples:
                samples[arm].append(kappa(guesses[arm], truth, w))
        samples = {arm: np.array(v) for arm, v in samples.items()}
        samples['C-A'] = samples['C'] - samples['A']
        for name, values in samples.items():
            valid = values[~np.isnan(values)]
            self.assertEqual(got[name]['left_out'], 2000 - len(valid))
            np.testing.assert_allclose(got[name]['interval'], np.percentile(valid, [2.5, 97.5]), atol=1e-12)
        self.assertGreater(got['B']['left_out'], 0)
        self.assertAlmostEqual(got['C-A']['kappa'], kappa(guesses['C'], truth) - kappa(guesses['A'], truth))

    def test_beside_figures(self):
        rows, vectors = invented(at_random, planted=1.5)
        for i in range(0, 60, 3):  # D differs from M on 20 sentences, which carry no agreed label
            rows[i]['D'] = NAMES[(NAMES.index(rows[i]['M']) + 1) % 3]
        rows[1]['D'], rows[2]['D'] = None, 'other'
        got = measure(rows, vectors)
        beside = got['beside_deciding_nothing']
        self.assertEqual(got['counts']['labelled'], 578)
        both = beside['both_readers']
        self.assertEqual(both['sentences'], 598)
        self.assertAlmostEqual(both['M with D'], kappa(*zip(*[(r['M'], r['D']) for r in rows
                                                              if r['D'] in NAMES])))
        self.assertGreater(both['C with M'], both['C with D'])
        for arm in 'BC':
            table = beside['per_move'][arm]
            for m in NAMES:
                line, column = table['confusion'][m], [table['confusion'][x][m] for x in NAMES]
                self.assertAlmostEqual(table['recall'][m], line[m] / sum(line.values()))
                self.assertAlmostEqual(table['precision'][m], line[m] / sum(column))
            self.assertEqual(sum(sum(line.values()) for line in table['confusion'].values()), 578)
        # documents 0 and 1 hold the 22 sentences without an agreed label: 12 of MV-20's, 10 of MV-27's
        self.assertEqual({s: x['sentences'] for s, x in beside['by_source'].items()},
                         {'MV-20': 198, 'MV-27': 200, 'MV-28': 180})
        self.assertEqual(sum(x['sentences'] for x in beside['by_source'].values()), 578)
        self.assertEqual({r: x['sentences'] for r, x in beside['one_reader'].items()}, dict(M=600, D=598))
        self.assertTrue(all(len(x['fits']) == 15 for x in beside['one_reader'].values()))
        most = Counter(r['M'] for r in rows if r['M'] == r['D']).most_common(1)[0][1]
        self.assertAlmostEqual(beside['most_frequent_move']['share'], most / 578)


class ReadingTests(unittest.TestCase):
    def read(self, b=(.45, .41, .49), c=(.5, .45, .55), gain=(.05, -.01, .1), converged=True):
        of = lambda x: dict(kappa=x[0], interval=list(x[1:]))
        fits = [dict(converged=True)] * 14 + [dict(converged=converged)]
        return probe.decide(fits, {'B': of(b), 'C': of(c), 'C-A': of(gain)})

    def test_every_reading_in_order_with_its_bars(self):
        strong, gained = (.5, .45, .55), (.1, .001, .2)
        low = (.3, .25, .399)
        nothing = (None, None, None)
        for number, case in [
                (1, dict(b=strong, gain=gained, converged=False)),
                (2, dict(b=strong, gain=gained)),
                (2, dict(b=strong, gain=gained, c=low)),
                (3, dict(b=low, c=low, gain=(.2, .1, .3))),
                (4, dict(b=(.499, .45, .55), gain=gained)),
                (4, dict(b=strong, gain=(.099, .001, .2))),
                (4, dict(b=low, c=(.3, .25, .4), gain=gained)),
                (5, dict(b=strong, gain=(.1, 0., .2))),
                (5, dict(b=low, c=(.3, .25, .4))),
                (5, dict()),
                (5, dict(b=nothing, c=nothing, gain=nothing))]:
            with self.subTest(case=case):
                got = self.read(**case)
                self.assertEqual(got['number'], number)
                self.assertEqual(got['qualifier'], 'against labels two language models agree on, documents held out, '
                                                   'no expert or operator judgment')
        self.assertEqual(self.read(converged=False)['text'], 'not decided: a fit did not converge')


class RefusalTests(unittest.TestCase):
    def test_another_digest_count_or_a_shared_section_refuses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'requests.jsonl'
            path.write_text('{}')
            with mock.patch.dict(probe.SOURCES, {'MV-20': path.parent}), \
                    mock.patch.dict(probe.HASHES, {'MV-20': {path.name: '0' * 64}}):
                with self.assertRaisesRegex(SystemExit, 'digest'):
                    probe.load_freezes()
        self.assertEqual({s: set(h) for s, h in probe.HASHES.items()},
                         {s: {'freeze.json', 'requests.jsonl', 'results.json'} for s in SOURCES})
        counts = [dict(source=s, doc=f'd{i % 48}') for s, n in (('MV-20', 926), ('MV-27', 1531), ('MV-28', 1696))
                  for i in range(n)]
        self.assertEqual(probe.check_population(counts)['documents'], 48)
        with self.assertRaisesRegex(SystemExit, 'counts'):
            probe.check_population(counts[1:])
        with self.assertRaisesRegex(SystemExit, 'counts'):
            probe.check_population([r | dict(doc='d0') if r['doc'] == 'd1' else r for r in counts])
        line = dict(sections=[dict(section=['a', 's'], sentences=1)])
        with self.assertRaisesRegex(SystemExit, 'two of the draws'):
            probe.drawn({'MV-20': dict(main=[['a', 's']]), 'MV-27': line, 'MV-28': dict(sections=[])})

    def test_a_sentence_without_a_vector_refuses(self):
        rows = [dict(sid='1'), dict(sid='2')]
        with self.assertRaisesRegex(SystemExit, 'vector'):
            probe.matrix(rows, {'1': np.ones(3)})
        with self.assertRaisesRegex(SystemExit, 'finite'):
            probe.matrix(rows, {'1': np.ones(3), '2': np.array([1, np.nan, 1])})
        self.assertEqual(probe.matrix(rows, {'2': np.zeros(3), '1': np.ones(3)}).tolist(), [[1] * 3, [0] * 3])

    def test_read_refuses_an_existing_output_folder(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(probe, 'OUT', Path(tmp)):
            with self.assertRaisesRegex(SystemExit, 'exists'):
                probe.read()


if __name__ == '__main__':
    unittest.main()
