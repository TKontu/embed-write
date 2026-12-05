"""EP-16 outside anchor on synthetic data and a stub embedder (LLM-built); offline."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_anchor as ea
from service.normalize import l2_normalize
from service.vectors import LevelVector


class StubEmbedder:
    """Coordinate 0 counts 'ought', coordinate 1 'perhaps'; a digit or bracket would show on 2."""

    model_id, model_version, dims = 'stub', '1', 8

    def embed(self, texts, level):
        out = []
        for t in texts:
            rng = random.Random(t)
            v = [rng.gauss(0, 0.1) for _ in range(self.dims)]
            v[0] += t.count('ought')
            v[1] += t.count('perhaps')
            v[2] += 5 * any(c.isdigit() or c in '()[]' for c in t)
            v[-1] += 1
            out.append(LevelVector(level, l2_normalize(v)))
        return out


MARKED = {
    'footnote_punct': ('The gate was closed before dawn.12', 'The gate was closed before dawn.'),
    'footnote_word': ('The envelopes155 and the lamps were kept dry.', 'The envelopes and the lamps were kept dry.'),
    'citation_number': ('Grey walls dry slowly in the shade [3, 5–7].', 'Grey walls dry slowly in the shade.'),
    'citation_year': ('Grey walls dry slowly (Marlow et al., 1999; Reed and Dunn, 2004b).', 'Grey walls dry slowly.'),
    'pointer_paren': ('The wall is dry (see Figure 3.2-5) and old.', 'The wall is dry and old.'),
    'pointer_phrase': ('As shown in Table 4, the wall is dry and old.', 'The wall is dry and old.'),
}


class Marks(unittest.TestCase):
    def test_every_family_is_recognised_and_removed(self):
        self.assertEqual(set(MARKED), set(ea.FAMILIES))
        for family, (text, clean) in MARKED.items():
            with self.subTest(family):
                self.assertEqual(ea.label(text), ('supported', clean, (family,)))

    def test_more_forms(self):
        for text, family, clean in (
                ('The crew left the site early.”92', 'footnote_punct', 'The crew left the site early.”'),
                ('Before the incident,485 a lamp was lit there.', 'footnote_punct', 'Before the incident, a lamp was lit there.'),
                ('The critic took the sponsor seat.³', 'footnote_punct', 'The critic took the sponsor seat.'),
                ('The critic took the sponsor seat. 14', 'footnote_punct', 'The critic took the sponsor seat.'),
                ('The critic took a seat $^ { 1 2 }$ near the door.', 'footnote_word', 'The critic took a seat near the door.'),
                ('It was lit again in 1999.169 The lamp was old.', 'footnote_punct', 'It was lit again in 1999. The lamp was old.'),
                ('They did not do so.280After that it was lit.', 'footnote_punct', 'They did not do so. After that it was lit.'),
                ('The wall is dry, as stated in section 98.7.6 of this report.', 'pointer_phrase', 'The wall is dry.'),
                ('The lamp was lit (Appendix G.3).', 'pointer_paren', 'The lamp was lit.'),
                ('The lamp was lit (see § 1.17.2.3).', 'pointer_paren', 'The lamp was lit.'),
                ('The lamp was lit, as discussed in section 9.87.6.5.', 'pointer_phrase', 'The lamp was lit.')):
            with self.subTest(text):
                self.assertEqual(ea.label(text), ('supported', clean, (family,)))

    def test_text_without_a_mark_passes_through_the_same_masking(self):
        self.assertEqual(ea.label('The  wall is dry .'), ('plain', 'The wall is dry.', ()))
        for text in ('The lamp cost 12.50 in June 1999.', 'Phase one ran (April 2001 to April 2003) as planned.',
                     'The team walked past No.7 on the left side.', 'A lamp (the old one) was lit at 10.'):
            self.assertEqual(ea.label(text)[0], 'plain', text)

    def test_a_mark_that_is_part_of_the_sentence_excludes_it(self):
        for text in ('Table 3 shows that the wall is dry.', 'Marlow (1999) says that the wall is dry.',
                     'The work of Marlow [9] says that the wall is dry.', 'The wall is as described in [9].',
                     'Marlow et al. say that the wall is dry.', 'For more on the wall, see section 1.18.',
                     '12Marlow says that the wall is dry.', 'The wall shown in figure 6.3 is dry (see Table 4).'):
            self.assertEqual(ea.label(text)[0], 'excluded', text)

    def test_a_dropped_family_excludes_its_sentences(self):
        text = MARKED['citation_number'][0]
        self.assertEqual(ea.label(text, dropped=('citation_number',))[0], 'excluded')


def series(kind, docs=12, n=120, seed=0):
    rng, x, doc = np.random.default_rng(seed), [], []
    for d in range(docs):
        e = rng.normal(size=n)
        if kind == 'trend':
            v = e + 1.2 * np.linspace(0, 1, n)
        else:  # neighbours alike, no trend
            v = np.empty(n)
            v[0] = e[0]
            for i in range(1, n):
                v[i] = 0.97 * v[i - 1] + 0.243 * e[i]
        x.append(v)
        doc += [d] * n
    return np.concatenate(x), np.tile(np.linspace(0, 1, n), docs), np.array(doc)


class Position(unittest.TestCase):
    def test_planted_trend_is_found(self):
        x, pos, doc = series('trend')
        got = ea.position_figures(x, pos, doc, np.arange(12))
        self.assertGreater(got['mean'], 0.2)
        self.assertGreater(got['ci'][0], 0)
        self.assertLess(got['p_shift'], 0.01)
        self.assertEqual(got['documents_positive'], 12)
        self.assertEqual(ea.position_reading('later', got, got), 'as expected')
        self.assertEqual(ea.position_reading('earlier', got, got), 'opposite to the expectation')

    def test_neighbouring_similarity_alone_is_not_a_trend(self):
        """The shift null calls about 5 % of such series; a plain shuffle calls most of them."""
        shift = plain = 0
        for seed in range(40):
            x, pos, doc = series('neighbours', docs=6, seed=seed)
            got = ea.position_figures(x, pos, doc, np.arange(6), draws=300)
            shift += got['p_shift'] < 0.05
            plain += abs(got['mean']) > 1.96 / np.sqrt(6 * 119)
        self.assertLessEqual(shift, 6)
        self.assertGreaterEqual(plain, 20)

    def test_length_is_removed_inside_documents(self):
        rng = np.random.default_rng(1)
        pos, doc = np.tile(np.linspace(0, 1, 200), 6), np.repeat(np.arange(6), 200)
        words = np.exp(2 + pos + 0.3 * rng.normal(size=1200))
        x = np.log(words) + 0.05 * rng.normal(size=1200)
        raw = ea.position_figures(x, pos, doc, np.arange(6))
        left = ea.position_figures(ea.without_length(x, words, doc), pos, doc, np.arange(6))
        self.assertGreater(raw['mean'], 0.5)
        self.assertLess(abs(left['mean']), 0.15)


class Matching(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.n = {'doc': np.repeat(np.arange(8), 100), 'pos': np.tile(np.linspace(0, 1, 100), 8),
                  'words': rng.integers(8, 40, 800), 'keep': np.ones(800, bool),
                  'label': np.where(rng.random(800) < 0.2, ea.SUPPORTED, ea.PLAIN)}
        self.n['label'][700:] = ea.PLAIN

    def test_pairs_stay_inside_the_document_and_the_calipers(self):
        pairs, unmatched = ea.match(self.n)
        a, b = pairs.T
        n = self.n
        self.assertGreater(len(pairs), 50)
        self.assertTrue((n['doc'][a] == n['doc'][b]).all())
        self.assertTrue((n['label'][a] == ea.SUPPORTED).all() and (n['label'][b] == ea.PLAIN).all())
        self.assertLessEqual(np.abs(np.log(n['words'][a] / n['words'][b])).max(), ea.LENGTH_CALIPER + 1e-9)
        self.assertLessEqual(np.abs(n['pos'][a] - n['pos'][b]).max(), ea.POSITION_CALIPER + 1e-9)
        self.assertEqual(len(set(b)), len(b))
        self.assertEqual(len(pairs) + unmatched, (n['label'] == ea.SUPPORTED).sum())

    def test_natural_sample_takes_only_documents_whose_author_uses_marks(self):
        rows = ea.natural_sample(self.n)
        self.assertNotIn(7, self.n['doc'][rows])
        self.assertTrue(set(self.n['doc'][rows]) <= set(range(7)))

    def test_too_few_pairs_give_a_wide_interval(self):
        self.assertGreater(ea.coin_width(np.repeat(np.arange(5), 10)), ea.WIDTH)
        self.assertLess(ea.coin_width(np.repeat(np.arange(50), 60)), ea.WIDTH)


class Prediction(unittest.TestCase):
    def data(self, useful):
        rng = np.random.default_rng(5)
        doc = np.repeat(np.arange(30), 80)
        z = rng.normal(size=(2400, 2))
        base = np.column_stack([rng.normal(size=2400), doc % 3 == 0])
        y = rng.random(2400) < 1 / (1 + np.exp(1.5 - 0.4 * base[:, 0] - (1.0 * z[:, 0] if useful else 0)))
        randoms = [rng.normal(size=(2400, 2)) for _ in range(5)]
        return ea.helps(y, doc, base, z, randoms, rng.normal(size=(2400, 2)), rng.normal(size=(2400, 3)))

    def test_a_useful_dimension_shows_a_gain_and_a_random_one_does_not(self):
        good, bad = self.data(True), self.data(False)
        for other in ea.RIVALS:
            self.assertGreater(good['gain'][other]['ci'][0], 0.02, other)
        self.assertTrue(good['helps'])
        self.assertLess(abs(bad['gain']['baseline']['value']), 0.02)
        self.assertFalse(bad['helps'])

    def test_no_document_is_in_training_and_test(self):
        doc = np.repeat(np.arange(23), 7)
        seen = []
        for train, test in ea.folds(doc):
            self.assertFalse(set(doc[train]) & set(doc[test]))
            self.assertEqual(train.sum() + test.sum(), len(doc))
            seen += list(np.flatnonzero(test))
        self.assertEqual(sorted(seen), list(range(len(doc))))

    def test_auc_equals_the_count_of_pairs(self):
        rng = np.random.default_rng(6)
        x, y, doc = rng.integers(0, 9, 90), rng.random(90) < 0.4, np.repeat(np.arange(3), 30)
        wins = lambda a, b: ((a[:, None] > b).sum() + (a[:, None] == b).sum() / 2)
        got = ea.auc_draws(x, y, doc, np.array([[0, 1, 2], [1, 1, 2]]))
        self.assertAlmostEqual(got['auc'], wins(x[y], x[~y]) / (y.sum() * (~y).sum()))
        inside = [(x[(doc == d) & y], x[(doc == d) & ~y]) for d in range(3)]
        self.assertAlmostEqual(got['within'], sum(wins(a, b) for a, b in inside) / sum(len(a) * len(b) for a, b in inside))
        twice = np.concatenate([np.flatnonzero(doc == d) for d in (1, 1, 2)])
        a, b = x[twice][y[twice]], x[twice][~y[twice]]
        self.assertAlmostEqual(got['auc_draws'][1], wins(a, b) / (len(a) * len(b)))


class Cues(unittest.TestCase):
    """Surface cues of the masked text as a rival (EP-23)."""

    def test_cues_are_counts_per_word_of_the_masked_text(self):
        names = list(ea.CUES)
        got = dict(zip(names, ea.cue_scores(['Old lamps, 12 of them, were lit in 1999.'])[0]))
        self.assertAlmostEqual(got['numbers'], 2 / 9)
        self.assertAlmostEqual(got['years'], 1 / 9)
        self.assertAlmostEqual(got['commas'], 2 / 9)
        self.assertAlmostEqual(got['letters'], 23 / 9)
        self.assertEqual(got['no end mark'], 0)
        self.assertAlmostEqual(dict(zip(names, ea.cue_scores(['No end mark'])[0]))['no end mark'], 1 / 3)
        self.assertEqual(ea.cue_scores([]).shape, (0, len(names)))

    def test_no_cue_is_a_word_of_the_marker_lexicon(self):
        for word in ('may', 'must', 'according', 'generally', 'suggests', 'observed'):
            same = 'x' * len(word)
            np.testing.assert_array_equal(ea.cue_scores([f'It {word} fall.']), ea.cue_scores([f'It {same} fall.']))

    def test_the_cue_model_sees_no_held_out_document(self):
        rng = np.random.default_rng(2)
        X, doc = rng.normal(size=(900, 3)), np.repeat(np.arange(30), 30)
        y = rng.random(900) < 0.4
        train, test = next(ea.folds(doc))
        before, odd = ea.out_of_fold(X, y, doc), doc == doc[test][0]
        changed, rest = np.where(odd[:, None], 90 * X + 7, X), test & ~odd
        after = ea.out_of_fold(changed, np.where(odd, ~y, y), doc)
        np.testing.assert_allclose(after[rest], before[rest])
        self.assertFalse(np.allclose(after[train & ~odd], before[train & ~odd]))


class ReadingRule(unittest.TestCase):
    """helps, no gain, not decided (EP-23)."""

    @staticmethod
    def gain(low, high, within=None, cues=(0.01, 0.05)):
        def g(lo, hi, w=None):
            return {'value': (lo + hi) / 2, 'ci': (lo, hi), 'within': 0, 'within_ci': w or (lo, hi)}
        return {'baseline': g(low, high, within), 'random': g(low, high), 'markers': g(low, high), 'cues': g(*cues)}

    def test_the_three_readings(self):
        self.assertEqual(ea.reading(self.gain(0.01, 0.05)), 'helps')
        self.assertEqual(ea.reading(self.gain(0.01, 0.05, cues=(-0.01, 0.05))), 'not decided')
        self.assertEqual(ea.reading(self.gain(-0.02, 0.05)), 'not decided')
        self.assertEqual(ea.reading(self.gain(-0.004, 0.005)), 'no gain')
        self.assertEqual(ea.reading(self.gain(0.002, 0.019)), 'no gain')
        self.assertEqual(ea.reading(self.gain(0.002, ea.NO_GAIN)), 'not decided')
        self.assertEqual(ea.reading(self.gain(-0.004, 0.005, within=(-0.01, 0.03))), 'not decided')

    def test_the_rule_and_the_cues_stand_in_the_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = world(Path(tmp))
            state = ea._state(paths | {'verdicts': paths['frame']})
            self.assertEqual(state['cues'], ea.CUES)
            self.assertEqual(state['settings']['NO_GAIN'], 0.02)
            self.assertIn('not decided', state['definitions']['three_readings'])
            with mock.patch.dict(ea.CUES, {'question marks': r'[?]'}):
                self.assertNotEqual(ea._state(paths | {'verdicts': paths['frame']})['cues'], state['cues'])


def world(root, docs=20, n=80, other='rests'):
    """Frame, units, vectors, pairs and a model folder; marked sentences say 'ought' more often, not ``other``."""
    model = root / 'model'
    model.mkdir()
    (model / 'model.onnx').write_text('stub')
    rows, units, texts = [], [], []
    for d in range(docs):
        rng = random.Random(d)
        for i in range(n):
            marked = rng.random() < 0.3
            body = ' '.join(rng.choice('lamp gate wall roof door path stone beam'.split()) for _ in range(rng.randint(9, 14)))
            body += ' ought' if rng.random() < (0.8 if marked else 0.2) else f' {other}'
            body += ' perhaps' if rng.random() < i / n else ' here'
            mark = rng.choice([' [4].', ' (Reed, 1999).', ' (see Table 2).', '.12', ', as shown in Table 2.']) if marked else '.'
            doc_id, text = f'area{d % 3}/d{d}.md', f'The {body}{mark}'
            sid = f'{doc_id}:{i}'
            rows.append({'sentence_id': sid, 'doc_id': doc_id, 'area': f'area{d % 3}', 'text': text, 'pos': i / n})
            units.append({'type': 'sentence', 'doc_id': doc_id, 'area': f'area{d % 3}', 'members': [sid],
                          'pos': i / n, 'text': text, 'doc': d})
            texts.append(text)
    paths = {'frame': root / 'frame.jsonl', 'units': root / 'units-sentence.jsonl', 'vectors': root / 'v.npy',
             'pair_vectors': root / 'p.npy', 'pair_index': root / 'p.json', 'pairs': root / 'pairs',
             'model_dir': model}
    for key, data in (('frame', rows), ('units', units)):
        paths[key].write_text(''.join(json.dumps(r) + '\n' for r in data))
    stub = StubEmbedder()
    np.save(paths['vectors'], ea.ec.vectors(stub, texts))
    sha = ea.ec.sha256
    (root / 'v.json').write_text(json.dumps({
        'units_sha256': sha(paths['units']), 'done': len(units), 'vectors_sha256': sha(paths['vectors']),
        'model_sha256': {'model.onnx': sha(model / 'model.onnx')}}))
    paths['pairs'].mkdir()
    pair_texts = []
    for dim, word in (('prescriptive_descriptive', 'ought'), ('hedged_asserted', 'perhaps'), ('extra', 'lamp')):
        pairs = [{'pole_high': f'A {w} {word} {word}', 'pole_low': f'A {w} one'} for w in 'abcdefgh']
        (paths['pairs'] / f'{dim}.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in pairs))
        pair_texts += [p[k] for p in pairs for k in p]
    keys = {hashlib.sha256(t.encode()).hexdigest(): t for t in pair_texts}
    np.save(paths['pair_vectors'], ea.ec.vectors(stub, list(keys.values())))
    paths['pair_index'].write_text(json.dumps({'model': 'stub', 'keys': list(keys)}))
    return paths


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        root = Path(cls.tmp.name)
        cls.paths, cls.out, stub = world(root), root / 'out', StubEmbedder()
        ea.read_sample(cls.paths, cls.out)
        sample = [json.loads(x) for x in (cls.out / 'read-sample.jsonl').read_text().splitlines()]
        cls.verdicts = root / 'verdicts.jsonl'
        cls.verdicts.write_text(''.join(json.dumps(
            {'key': r['key'], 'ok': r['family'] != 'citation_number'}) + '\n' for r in sample))
        cls.frozen = ea.freeze(cls.paths | {'verdicts': cls.verdicts}, cls.out, stub, 2)
        cls.result = ea.run(cls.out, stub)

    def test_the_read_drops_a_family_under_the_floor(self):
        self.assertEqual(self.frozen['read']['dropped'], ['citation_number'])

    def test_both_anchors_and_the_prediction_find_what_was_planted(self):
        pos, sup = self.result['position'], self.result['support']
        self.assertGreater(pos['hedged_asserted']['all']['raw']['mean'], 0.1)
        self.assertEqual(pos['extra']['status'], ea.OTHER_NOTE)
        self.assertFalse(sup['stopped'])
        self.assertGreater(sup['dimensions']['prescriptive_descriptive']['all']['auc'], 0.6)
        self.assertLess(abs(sup['dimensions']['hedged_asserted']['all']['auc'] - 0.5), 0.08)
        self.assertTrue(self.result['prediction']['helps'])
        self.assertTrue((self.out / 'tables.md').read_text())

    def test_the_embedded_texts_hold_no_mark(self):
        rows = ea.load(self.paths, ('citation_number',))
        texts = ea.masked_texts(self.paths, rows, ea.sample_rows(rows))
        self.assertGreater(len(texts), 300)
        self.assertFalse([t for t in texts.values() if any(c.isdigit() or c in '()[]' for c in t)])

    def test_a_finished_embedding_is_not_repeated(self):
        class Refusing(StubEmbedder):
            def embed(self, texts, level):
                raise AssertionError('embedded again')
        again = ea.run(self.out, Refusing())
        self.assertEqual(again['support'], self.result['support'])

    def test_a_changed_input_is_refused(self):
        for name in ('frame', 'units', 'vectors', 'pair_vectors', 'pair_index', 'verdicts'):
            path = self.verdicts if name == 'verdicts' else self.paths[name]
            self.refused(path)
        self.refused(self.paths['pairs'] / 'extra.jsonl')
        self.refused(self.paths['model_dir'] / 'model.onnx')

    def refused(self, path):
        before = path.read_bytes()
        path.write_bytes(before + b' ')
        try:
            with self.assertRaisesRegex(SystemExit, 'refused'):
                ea.run(self.out, StubEmbedder())
        finally:
            path.write_bytes(before)

    def test_another_cue_list_is_refused(self):
        with mock.patch.dict(ea.CUES, {'question marks': r'[?]'}), self.assertRaisesRegex(SystemExit, 'refused: cues'):
            ea.run(self.out, StubEmbedder())

    def test_vectors_that_do_not_belong_to_the_units_are_refused(self):
        mark = Path(self.paths['vectors']).with_suffix('.json')
        before = mark.read_text()
        mark.write_text(json.dumps(json.loads(before) | {'done': 3}))
        try:
            with self.assertRaisesRegex(SystemExit, 'refused'):
                ea.freeze(self.paths | {'verdicts': self.verdicts}, self.out / 'other', StubEmbedder(), 2)
        finally:
            mark.write_text(before)


class Lexicon(unittest.TestCase):
    """The marker baseline names its lexicon version (EP-20)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.paths = world(cls.root, other='contains')  # a descriptive marker in version 2, none in version 4
        pairs = cls.paths['pairs']
        shutil.copy(pairs / 'extra.jsonl', pairs / 'attribution_frame.jsonl')
        ea.read_sample(cls.paths, cls.root / 'read')
        cls.paths['verdicts'] = cls.root / 'verdicts.jsonl'
        cls.paths['verdicts'].write_text(''.join(
            json.dumps({'key': json.loads(x)['key'], 'ok': True}) + '\n'
            for x in (cls.root / 'read' / 'read-sample.jsonl').read_text().splitlines()))

    def made(self, name, *version, **more):
        out = self.root / name
        return out, ea.freeze(self.paths, out, StubEmbedder(), *version, **more)

    def test_scores_follow_the_version(self):
        text, name = ['The box contains a lamp.'], ['prescriptive_descriptive']
        self.assertLess(ea.marker_scores(text, name, 2)[0, 0], 0)
        self.assertEqual(ea.marker_scores(text, name, 4)[0, 0], 0)
        self.assertGreater(ea.marker_scores(['According to Reed, it rained.'], ['attribution_frame'], 4)[0, 0], 0)

    def test_another_version_gives_another_marker_baseline_and_nothing_else(self):
        got = {}
        for version in (2, 4):
            out, frozen = self.made(f'v{version}', version, headline=['prescriptive_descriptive'])
            self.assertEqual(frozen['lexicon']['version'], version)
            got[version] = ea.run(out, StubEmbedder())
            self.assertEqual(got[version]['lexicon'], frozen['lexicon'])
            self.assertIn(f'Lexicon version {version}', (out / 'tables.md').read_text())
        old, new = (got[v]['prediction']['models'] for v in (2, 4))
        self.assertGreater(old['markers']['auc'], new['markers']['auc'] + 0.05)
        for model in ('baseline', 'headline', 'random'):
            self.assertEqual(old[model], new[model])

    def test_leaving_the_version_out_fails(self):
        with self.assertRaises(TypeError):
            self.made('none')
        with self.assertRaises(TypeError):
            ea.marker_scores(['A lamp.'], ['hedged_asserted'])
        args = ['freeze', '--out', str(self.root / 'none')]
        for k, v in self.paths.items():
            args += ['--' + k.replace('_', '-'), str(v)]
        err = io.StringIO()
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):
            ea.main(args)
        self.assertIn('--lexicon', err.getvalue())

    def test_an_unknown_version_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'refused.*lexicon version 99'):
            self.made('unknown', 99)

    def test_a_headline_dimension_of_the_new_names_keeps_its_marker_baseline(self):
        out, frozen = self.made('frame', 4, headline=['prescriptive_descriptive', 'attribution_frame'])
        self.assertEqual(frozen['lexicon']['without_marker_score'], ['extra'])
        self.assertEqual(ea.run(out, StubEmbedder())['prediction']['markers_of'],
                         ['prescriptive_descriptive', 'attribution_frame'])
        self.assertIn('No marker score in this version: extra', (out / 'tables.md').read_text())

    def test_a_headline_dimension_without_a_marker_score_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, 'refused.*attribution_frame.*version 2'):
            self.made('missing', 2, headline=['attribution_frame'])

    def test_a_freeze_without_a_version_or_with_another_one_is_refused(self):
        out, frozen = self.made('changed', 2)
        path = out / 'freeze.json'
        path.write_text(json.dumps({k: v for k, v in frozen.items() if k != 'lexicon'}))
        with self.assertRaisesRegex(SystemExit, 'names no lexicon version.*version 2.*new freeze'):
            ea.run(out, StubEmbedder())
        path.write_text(json.dumps(frozen | {'lexicon': frozen['lexicon'] | {'version': 4}}))
        with self.assertRaisesRegex(SystemExit, 'refused.*lexicon'):
            ea.run(out, StubEmbedder())


if __name__ == '__main__':
    unittest.main()
