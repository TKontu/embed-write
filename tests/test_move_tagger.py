"""MV-36 on invented sections, labels and a stand-in for the training library, which the gate's Python does not have."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import tokenizers

from experiments import move_probe as probe
from experiments import move_tagger as t
from experiments import moves_zones as mz
from experiments.moves_inventory import kappa

NAMES = ('describe', 'report', 'conclude')
WORDS = ('kettle', 'lid', 'warm', 'glaze', 'is', 'the')
NAN = float('nan')


def small_tokenizer():
    """A word-level tokenizer with ModernBERT's start and separator tokens."""
    vocab = {'[CLS]': 0, '[SEP]': 1, '[UNK]': 2, **{w: i for i, w in enumerate(WORDS, 3)}}
    made = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, '[UNK]'))
    made.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    made.add_special_tokens(['[CLS]', '[SEP]'])
    made.post_processor = tokenizers.processors.TemplateProcessing(
        single='[CLS] $A [SEP]', special_tokens=[('[CLS]', 0), ('[SEP]', 1)])
    return made


def material(documents=12, each=10, differ=7, seed=3):
    """What ``_load`` gives, invented: two sections per document, one of three sources by document; in MV-28's
    sections the last paragraph was not asked. The readers differ on every ``differ``-th sentence."""
    rng = np.random.default_rng(seed)
    rows, texts, L = [], {}, {}
    for d in range(documents):
        for s in range(2):
            key, source = (f'doc{d:02}', f's{s}'), ('MV-20', 'MV-27', 'MV-28')[d % 3]
            frame = [' '.join(rng.choice(WORDS, int(rng.integers(2, 6)))) for _ in range(each)]
            paragraphs = [dict(text='', frame=frame[:4]), dict(text='kettle', frame=[]), dict(text='', frame=frame[4:])]
            asked = [dict(start=0, sentences=4)] if source == 'MV-28' else None
            texts[key] = [p['frame'] for p in paragraphs if p['frame']]
            for r in probe.section_rows(source, key, [f'{d}-{s}-{i}' for i in range(each)], paragraphs, asked):
                m = int(rng.integers(3))
                rows.append(r | dict(M=NAMES[m], D=NAMES[(m + (len(rows) % differ == 0)) % 3]))
                if source == 'MV-20':
                    L[key, r['at']] = NAMES[(m + (r['at'] == 5)) % 3]
    L[('doc00', 's0'), 1] = None
    return rows, texts, L


def plan_of(**kw):
    rows, texts, L = material(**kw)
    return t.assemble(rows, texts, L, small_tokenizer())


class InputTests(unittest.TestCase):
    def test_a_separator_after_every_sentence_and_nothing_else_between(self):
        got = t.inputs(small_tokenizer(), [['the kettle', 'warm'], ['lid is warm']])
        self.assertEqual(got, [dict(ids=[0, 8, 3, 1, 5, 1, 4, 7, 5, 1], marks=[3, 5, 9], span=(0, 3))])

    def test_a_separator_written_in_the_text_is_text(self):
        got, = t.inputs(small_tokenizer(), [['kettle [SEP] lid', '']])
        self.assertEqual(got['ids'].count(1), 2)
        self.assertEqual([got['ids'][m] for m in got['marks']], [1, 1])
        self.assertEqual(len(got['marks']), 2)

    def test_the_start_and_separator_are_the_tokenizers_own(self):
        self.assertEqual(t.special_tokens(small_tokenizer()), (0, 1))
        plain = tokenizers.Tokenizer(tokenizers.models.WordLevel({'[UNK]': 0}, '[UNK]'))
        with self.assertRaisesRegex(SystemExit, 'start'):
            t.special_tokens(plain)

    def test_a_section_over_the_limit_is_cut_at_paragraph_ends_into_the_fewest_most_equal_parts(self):
        self.assertEqual(t.LIMIT, 8000)
        self.assertEqual(t.parts([(9, 7999)]), [(0, 1)])
        self.assertEqual(t.parts([(3, 4000), (2, 3999)]), [(0, 2)])
        self.assertEqual(t.parts([(3, 4000), (2, 4000)]), [(0, 1), (1, 2)])
        # two parts are enough; of the three places to cut the second gives 5 and 5 sentences
        self.assertEqual(t.parts([(1, 10), (4, 40), (2, 20), (3, 30)], limit=71), [(0, 2), (2, 4)])
        # filling the first part would give 8 and 2
        self.assertEqual(t.parts([(2, 2)] * 5, limit=9), [(0, 2), (2, 5)])
        self.assertEqual(t.parts([(1, 5)] * 7, limit=16), [(0, 2), (2, 4), (4, 7)])
        with self.assertRaisesRegex(SystemExit, 'paragraph'):
            t.parts([(1, 10), (4, 8000)])

    def test_the_parts_of_a_cut_section_cover_it_without_overlap(self):
        text = [['kettle lid'] * 3, ['warm'] * 2, ['glaze'] * 4]
        got = t.inputs(small_tokenizer(), text, limit=14)
        self.assertEqual([u['span'] for u in got], [(0, 5), (5, 9)])
        self.assertTrue(all(u['ids'][0] == 0 and len(u['ids']) <= 14 for u in got))
        whole, = t.inputs(small_tokenizer(), text)
        self.assertEqual(sum((u['ids'][1:] for u in got), []), whole['ids'][1:])


class TargetTests(unittest.TestCase):
    def test_nine_classes_and_the_mean_of_the_two_one_hot_labels(self):
        self.assertEqual(t.CLASSES, (*probe.MOVES, 'other'))
        soft, hard = t.targets(['report', 'report', 'other', None, 'orient', 'other'],
                               ['report', 'describe', 'orient', 'report', None, 'other'])
        at = t.CLASSES.index
        self.assertEqual(soft.shape, (6, 9))
        self.assertEqual(soft[0, at('report')], 1)
        self.assertEqual((soft[1, at('report')], soft[1, at('describe')]), (.5, .5))
        self.assertEqual((soft[2, at('other')], soft[2, at('orient')]), (.5, .5))
        self.assertEqual(soft[5, at('other')], 1)
        # without both answers there is no target at all, so no loss
        self.assertEqual(soft.sum(1).tolist(), [1, 1, 1, 0, 0, 1])
        # the arm on agreed sentences: one of the eight moves from both
        self.assertEqual(hard.sum(1).tolist(), [1, 0, 0, 0, 0, 0])
        self.assertEqual(hard[0, at('report')], 1)


class FoldTests(unittest.TestCase):
    def test_the_folds_are_mv31s(self):
        rows, texts, L = material()
        plan = t.assemble(rows, texts, L, small_tokenizer())
        agreed = [r['M'] if r['M'] == r['D'] else None for r in rows]
        self.assertEqual(plan.fold, probe.folds([r['doc'] for r in rows], agreed))
        self.assertEqual(plan.labels, agreed)

    def test_the_set_aside_fold_is_the_next_one_and_no_document_is_on_two_sides(self):
        plan = plan_of()
        self.assertEqual([t.set_aside(k) for k in range(5)], [1, 2, 3, 4, 0])
        docs = lambda units: {plan.sections[u['section']]['doc'] for u in units}
        for k in range(5):
            inner, aside, training, test = (docs(x) for x in t.split(plan, k))
            self.assertEqual(aside, {d for d, f in plan.fold.items() if f == t.set_aside(k)})
            self.assertEqual(test, {d for d, f in plan.fold.items() if f == k})
            self.assertFalse(inner & aside or inner & test or aside & test or training & test)
            self.assertEqual(training, inner | aside)
            self.assertEqual(training | test, set(plan.fold))

    def test_every_frame_sentence_is_in_one_unit_also_those_without_a_label(self):
        plan = plan_of()
        covered = [n for u in plan.units for n in range(*u['span'])]
        self.assertEqual(covered, list(range(240)))
        self.assertEqual(len(plan.rows), 8 * 2 * 10 + 4 * 2 * 4)
        self.assertEqual(sum(u['soft'].sum() for u in plan.units), len(plan.rows))
        for r in plan.rows:
            section = plan.sections[r['section_number']]
            self.assertEqual((section['key'], section['start'] + r['at']), (r['section'], r['n']))


class ScheduleTests(unittest.TestCase):
    def test_settings_are_the_rows(self):
        s = t.SETTINGS
        self.assertEqual((s['rates'], s['epochs'], s['search_seed'], s['final_seeds']),
                         ([2e-5, 5e-5, 1e-4], 12, 36000, [36001, 36002, 36003]))
        self.assertEqual((s['weight_decay'], s['sections_per_update'], s['warm_up'], s['clip'], s['dropout']),
                         (.01, 2, .1, 1., .1))
        self.assertEqual((s['draws'], s['interval_seed'], s['interval_seed_mv20']), (2000, 36100, 36101))

    def test_updates_warm_up_and_decay(self):
        self.assertEqual([t.updates(n) for n in (1, 2, 3, 160)], [12, 12, 24, 960])
        got = [t.factor(i, 40) for i in range(40)]
        np.testing.assert_allclose(got[:5], [.25, .5, .75, 1, 1])
        np.testing.assert_allclose(np.diff(got[4:]), -1 / 36)
        self.assertAlmostEqual(got[-1], 1 / 36)
        self.assertEqual(t.factor(40, 40), 0)

    def test_the_pair_with_the_highest_set_aside_kappa_and_its_ties(self):
        low, mid, high = t.SETTINGS['rates']
        self.assertEqual(t.pick({low: [.1, .2], mid: [.5, .3], high: [.2, .4]}), (mid, 1))
        self.assertEqual(t.pick({high: [.5, .5], mid: [.1, .5], low: [.2, .4]}), (mid, 2))  # the lower rate first
        self.assertEqual(t.pick({low: [.1, .5, .5], mid: [.5, .5, .5]}), (low, 2))  # then fewer epochs
        self.assertEqual(t.pick({low: [NAN, -.3], mid: [NAN, NAN], high: [None, -.4]}), (low, 2))
        self.assertEqual(t.pick({low: [NAN, NAN], mid: [NAN, NAN]}), (low, 1))


class FigureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.docs = [f'd{i}' for i in rng.integers(0, 6, 120)]
        self.truth = [NAMES[i] for i in rng.integers(0, 3, 120)]
        wrong = lambda share: [('other' if rng.random() < .3 else NAMES[rng.integers(3)]) if rng.random() < share
                               else x for x in self.truth]
        self.T, self.C, self.L = wrong(.2), wrong(.6), wrong(.3)
        self.L[4] = None
        self.mv20 = [i % 2 == 0 for i in range(120)]

    def by_hand(self, docs, seed, *pairs):
        ids = sorted(set(docs))
        column = np.array([ids.index(d) for d in docs])
        draws = np.random.default_rng(seed).integers(0, len(ids), size=(2000, len(ids)))
        weights = [np.bincount(d, minlength=len(ids))[column] for d in draws]
        return np.array([[kappa(a, b, w) for a, b in pairs] for w in weights])

    def test_a_p_and_q_with_their_two_matrices(self):
        got = t.figures(self.T, self.C, self.L, self.truth, self.docs, self.mv20)
        samples = self.by_hand(self.docs, 36100, (self.T, self.truth), (self.C, self.truth))
        self.assertEqual(got['a']['figure'], kappa(self.T, self.truth))
        np.testing.assert_allclose(got['a']['interval'], np.percentile(samples[:, 0], [2.5, 97.5]), atol=1e-12)
        self.assertAlmostEqual(got['P']['figure'], kappa(self.T, self.truth) - kappa(self.C, self.truth), 12)
        np.testing.assert_allclose(got['P']['interval'],
                                   np.percentile(samples[:, 0] - samples[:, 1], [2.5, 97.5]), atol=1e-12)
        at = [i for i in range(0, 120, 2) if i != 4]  # L gave no answer on the fifth
        of = lambda x: [x[i] for i in at]
        own = self.by_hand(of(self.docs), 36101, (of(self.T), of(self.truth)), (of(self.L), of(self.truth)))
        self.assertEqual(got['Q']['sentences'], 59)
        np.testing.assert_allclose(got['Q']['interval'], np.percentile(own[:, 0] - own[:, 1], [2.5, 97.5]), atol=1e-12)
        self.assertEqual({k: got[k]['left_out'] for k in 'aPQ'}, dict(a=0, P=0, Q=0))

    def test_other_from_the_tagger_is_a_miss_and_an_undefined_resample_is_counted(self):
        some = ['other' if i < 10 else x for i, x in enumerate(self.truth)]
        got = t.figures(some, self.C, self.L, self.truth, self.docs, self.mv20)
        self.assertEqual(got['a']['figure'], kappa(some, self.truth))
        self.assertLess(got['a']['figure'], 1)
        docs, truth = ['a', 'a', 'b'], ['report', 'orient', 'report']
        got = t.figures(truth, truth, truth, truth, docs, [True] * 3)
        self.assertGreater(got['a']['left_out'], 400)
        self.assertEqual(got['a']['interval'], [1, 1])

    def test_probabilities_are_averaged_before_the_class_is_taken(self):
        one, two = np.zeros((2, 9)), np.zeros((2, 9))
        one[:, 0], one[:, 1], two[:, 1], two[:, 2] = .5, .4, .4, .45
        self.assertEqual(t.classes((one + two) / 2), [t.CLASSES[1]] * 2)
        one[1, 3] = NAN
        self.assertEqual(t.classes(one), [t.CLASSES[0], None])


class ReadingTests(unittest.TestCase):
    def read(self, a=(.5, .6), p=(.05, .2), q=(-.2, .1), **model):
        of = lambda x: dict(figure=None if x[0] is None else sum(x) / 2, interval=list(x), left_out=0)
        models = [dict(finite=True, agreement=.9)] * 14 + [dict(finite=True, agreement=.9) | model]
        return t.decide(models, dict(a=of(a), P=of(p), Q=of(q)))

    def test_every_reading_in_order_with_its_bars(self):
        above, below = (lambda x: math.nextafter(x, 9)), (lambda x: math.nextafter(x, -9))
        good = dict(a=(.55, .7), q=(above(-.1), .1))
        for number, case in [
                (1, good | dict(finite=False)), (1, good | dict(agreement=below(.6))),
                (1, good | dict(agreement=None)), (2, good | dict(agreement=.6)), (2, good),
                (2, good | dict(p=(0, below(.1)))),  # (2) is asked before (3)
                (3, dict(p=(0, below(.1)))), (3, dict(a=(below(.55), .7), q=good['q'], p=(0, .05))),
                (4, dict(p=(above(.1), .3))), (4, dict(a=good['a'], q=(-.1, .1), p=(above(.1), .3))),
                (5, dict(p=(.1, .3))), (5, dict(p=(0, .1))), (5, dict()),
                (5, dict(a=(None, None), p=(None, None), q=(None, None)))]:
            with self.subTest(case=case):
                got = self.read(**case)
                self.assertEqual(got['number'], number)
                self.assertEqual(got['text'], t.READINGS[number][0])
                self.assertEqual(got['qualifier'], 'against labels of two language models, which also trained it; '
                                                   'documents held out; no expert or operator judgment')

    def test_reading_four_says_where_q_stands(self):
        got = self.read(p=(.2, .3), q=(-.2, -.01))
        self.assertEqual((got['Q_interval'], got['Q_upper_end_under_0']), ([-.2, -.01], True))
        self.assertFalse(self.read(p=(.2, .3), q=(-.2, 0.))['Q_upper_end_under_0'])
        self.assertNotIn('Q_interval', self.read())

    def test_the_readings_in_the_rows_words(self):
        row = (Path(t.__file__).parents[1]/'docs/todo-09-corpus.md').read_text()
        for number, (text, leads_to) in t.READINGS.items():
            self.assertIn(text, row)


class BesideTests(unittest.TestCase):
    def test_per_move_counts_other_as_a_miss(self):
        truth = ['report'] * 4 + ['orient'] * 2
        got = t.per_move(['report', 'report', 'other', 'orient', 'orient', 'report'], truth)
        self.assertEqual(got['confusion']['report'], {'report': 2, 'other': 1, 'orient': 1})
        self.assertEqual((got['recall']['report'], got['precision']['report']), (.5, 2 / 3))
        self.assertEqual((got['recall']['orient'], got['precision']['orient']), (.5, .5))
        f1 = {m: 0. for m in probe.MOVES} | dict(report=2 * .5 * (2 / 3) / (.5 + 2 / 3), orient=.5)
        self.assertAlmostEqual(got['macro_f1'], sum(f1.values()) / 8)

    def test_eight_bands_of_equal_count(self):
        top = np.linspace(.2, 1, 20)
        hits = [float(i >= 10) for i in range(20)]
        got = t.bands(top, hits, [1.] * 20)
        self.assertEqual([b['sentences'] for b in got], [3, 3, 3, 3, 2, 2, 2, 2])
        self.assertEqual((got[0]['lowest'], got[-1]['highest']), (.2, 1.))
        self.assertEqual([b['matches_M'] for b in got], [0, 0, 0, 2 / 3, 1, 1, 1, 1])
        self.assertEqual({b['matches_D'] for b in got}, {1.})

    def test_times_are_the_median_and_the_95th_percentile(self):
        got = t.spread([1., 2., 3., 4.], [100, 200, 300, 1000])
        self.assertEqual(got['seconds_per_section'], dict(median=2.5, p95=np.percentile([1, 2, 3, 4], 95)))
        self.assertEqual(got['seconds_per_1000_words']['median'], 10.)


class Stand:
    """In place of the training library: remembers which sections it was asked about and how many final models stood."""
    precision, card = '32-bit', 'invented card'

    def __init__(self, out, plan, noise=.1, broken=None):
        self.out, self.plan, self.noise, self.broken, self.log = out, plan, noise, broken, []

    def _note(self, what, units, **more):
        stored = len(list(self.out.glob('final-*.json')))
        self.log.append(dict(what=what, folds={self.plan.sections[u['section']]['fold'] for u in units},
                             stored=stored, **more))

    def train(self, units, kind, rate, seed, stop, after=None):
        self._note('train', units, kind=kind, rate=rate, seed=seed, stop=stop)
        finite = seed != self.broken
        for epoch in range(1, stop + 1 if finite else 1):
            if after:
                after(dict(rate=rate, epoch=epoch, seed=seed))
        return dict(rate=rate, epoch=stop, seed=seed), dict(finite=finite, losses=[1.] * stop, updates=1)

    def probabilities(self, model, units):
        self._note('probabilities', units, model=model)
        rng = np.random.default_rng([model['seed'], model['epoch'], int(model['rate'] * 1e6)])
        worse = self.noise + .05 * abs(model['epoch'] - 4) + 2000 * abs(model['rate'] - 5e-5)
        out = []
        for u in units:
            p = u['soft'] + 1e-3
            miss = rng.random(len(p)) < worse
            p[miss] = rng.random((int(miss.sum()), 9))
            p = p / p.sum(1, keepdims=True)
            out.append(np.full_like(p, np.nan) if model['seed'] == self.broken else p)
        return out

    def save(self, model, path):
        path.write_text(json.dumps(model))

    def load(self, path):
        return json.loads(path.read_text())

    def clock(self, paths, texts, tokenizer, device):
        self.log.append(dict(what='clock', models=len(paths), device=device))
        return [.01 * len(paths)] * len(texts)

    def memory(self):
        return 1


class StageTests(unittest.TestCase):
    """The real freeze, orchestration and reading code on files; loading, the weights and training are invented."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.model = self.root/'mv36', self.root/'model'
        self.model.mkdir()
        small_tokenizer().save(str(self.model/'tokenizer.json'))
        for name in ('config.json', 'model.safetensors', 'tokenizer_config.json', 'special_tokens_map.json'):
            (self.model/name).write_text('{}')
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        rows, texts, L = material(documents=15)
        self.vectors = np.random.default_rng(1).normal(size=(len(rows), 4))
        patch(t, '_load', side_effect=lambda: ([dict(r) for r in rows], texts, L, {'invented': 'x'}))
        patch(t, '_vectors', side_effect=lambda plan: self.vectors)
        patch(t, 'MODEL_DIR', self.model)
        patch(t, 'PYTHON', Path(sys.executable))
        patch(t, 'FILES', {p.name: mz.ec.sha256(p) for p in sorted(self.model.iterdir())})
        patch(t, 'EXPECTED', t.counts_of(t.assemble(rows, texts, L, small_tokenizer())))
        patch(t, 'DRAWS', 50)
        self.merged = patch(t.ms, 'on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.stand = None
        patch(t, '_engine', side_effect=self.engine)

    def engine(self):
        self.stand = self.stand or Stand(self.out, t.assemble(*t._load()[:3], small_tokenizer()))
        return self.stand

    def confirm(self, **other):
        (self.root/'move_tagger.json').write_text(json.dumps(dict(
            gate='move_tagger', threshold='test', metric='test', confirmed_by='fixture',
            confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | other))

    def prepare(self, smoke=True):
        frozen = t.freeze(self.out)
        self.confirm()
        if smoke:
            t._publish(self.out/'smoke.json', dict(finite=True, freeze_sha256=mz.ec.sha256(self.out/'freeze.json')))
        return frozen

    def stage(self, name):
        return t.run(name, self.out, self.root)

    def expect_c(self):
        plan = t.assemble(*t._load()[:3], small_tokenizer())
        value = round(kappa(*zip(*[(g, x) for g, x in zip(t.arm_c(plan, self.vectors), plan.labels) if x])), 4)
        self.enterContext(mock.patch.object(t, 'ARM_C', value))

    # --- freeze

    def test_freeze_holds_the_plan_the_settings_and_no_text(self):
        got = self.prepare()
        self.assertEqual((got['row'], got['counts'], got['settings']), ('MV-36', t.EXPECTED, t.SETTINGS))
        self.assertEqual(got['model']['files_sha256'], t.FILES)
        self.assertIn('tokenizers', got['environment']['packages'])
        self.assertEqual((len(got['sections']), got['sections_cut']), (30, 0))
        self.assertEqual(set(got['tokens_per_section']), {'minimum', 'quartiles', 'maximum'})
        self.assertEqual(got['module_sha256'], mz.ec.sha256(t.__file__))
        text = (self.out/'freeze.json').read_text()
        self.assertFalse([w for w in ('kettle', 'glaze') if w in text])
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.out)
        public = json.dumps(t.public(got))
        self.assertNotIn('doc0', public)
        self.assertNotIn('"s0"', public)
        self.assertIn('tokens_per_section', public)

    def test_freeze_stops_on_another_count_or_another_file_of_the_model(self):
        for other in (dict(sentences=1), dict(agreed=1), dict(both_a_move=1), dict(frame_sentences=1)):
            with self.subTest(other), mock.patch.object(t, 'EXPECTED', t.EXPECTED | other), \
                    self.assertRaisesRegex(SystemExit, 'counts'):
                t.freeze(self.out)
        (self.model/'model.safetensors').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'model.safetensors'):
            t.freeze(self.out)
        self.assertFalse(self.out.exists())

    # --- refusals

    def test_every_later_stage_refuses_without_a_reviewed_freeze(self):
        self.prepare()
        for stage in ('smoke', 'fit', 'read'):
            for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.return_value = True
            with mock.patch.object(t, 'SETTINGS', t.SETTINGS | dict(epochs=11)), \
                    self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.assertIsNone(self.stand)

    def test_fit_needs_the_smoke_and_a_lease(self):
        self.prepare(smoke=False)
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('fit')
        with mock.patch.dict(os.environ, GQ_LEASE=' '):
            for stage in ('smoke', 'fit'):
                with self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(stage)
        self.assertIsNone(self.stand)

    def test_smoke_is_one_update_on_invented_sections_as_long_as_the_longest(self):
        self.prepare(smoke=False)
        seen = []
        plan = t.assemble(*t._load()[:3], small_tokenizer())
        self.stand = Stand(self.out, plan)
        self.stand.train = lambda units, *a, **k: (seen.append((units, a, k)), (None, dict(finite=True)))[1]
        self.stage('smoke')
        (units, _, how), = seen
        longest = json.loads((self.out/'freeze.json').read_bytes())['tokens_per_section']['maximum']
        self.assertEqual(how['stop'], 1)
        self.assertEqual(len(units), 2)
        self.assertTrue(all(len(u['ids']) >= longest for u in units))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('smoke')

    # --- fit

    def test_no_test_fold_is_touched_before_the_fifteen_final_models_stand(self):
        self.prepare()
        self.stage('fit')
        trained = [e for e in self.stand.log if e['what'] == 'train']
        searches = [e for e in trained if e['seed'] == 36000]
        self.assertEqual([(e['rate'], e['stop'], e['kind']) for e in searches],
                         [(r, 12, 'soft') for _ in range(5) for r in t.SETTINGS['rates']])
        self.assertEqual([e['folds'] for e in searches[::3]],
                         [{2, 3, 4}, {0, 3, 4}, {0, 1, 4}, {0, 1, 2}, {1, 2, 3}])
        finals = [e for e in trained if e['seed'] != 36000 and e['kind'] == 'soft']
        self.assertEqual([(e['folds'], e['seed']) for e in finals],
                         [(set(range(5)) - {k}, s) for k in range(5) for s in (36001, 36002, 36003)])
        self.assertEqual({(e['rate'], e['stop']) for e in finals}, {(5e-5, 4)})  # what the stand-in is best at
        hard = [e for e in trained if e['kind'] == 'hard']
        self.assertEqual([(e['folds'], e['seed']) for e in hard], [(set(range(5)) - {k}, 36001) for k in range(5)])
        reads = [e for e in self.stand.log if e['what'] == 'probabilities' and e['model']['seed'] == 36000]
        self.assertEqual([e['folds'] for e in reads],  # the set-aside fold, never the test fold
                         [{(k + 1) % 5} for k in range(5) for _ in range(3 * 12)])
        for e in self.stand.log:
            if e['what'] == 'probabilities' and e['model']['seed'] == 36000:
                self.assertEqual(e['stored'], 0)
            elif e['what'] == 'probabilities' and len(e['folds']) == 1:
                self.assertEqual(e['stored'], 15)  # a test fold
        self.assertEqual([(e['device'], e['models']) for e in self.stand.log if e['what'] == 'clock'],
                         [('cuda', 1), ('cuda', 3), ('cpu', 1), ('cpu', 3)])

    def test_a_stopped_fit_goes_on_and_refits_nothing_that_is_stored(self):
        self.prepare()
        self.stage('fit')
        (self.out/'final-3-36002.json').unlink()
        for name in ('predictions.json', 'predictions.npz', 'times.json'):
            (self.out/name).unlink()
        self.stand.log.clear()
        self.stage('fit')
        self.assertEqual([(e['folds'], e['seed']) for e in self.stand.log if e['what'] == 'train'],
                         [({0, 1, 2, 4}, 36002)])
        (self.out/'final-0-36001.json').write_text(json.dumps(dict(freeze_sha256='x')))
        with self.assertRaisesRegex(SystemExit, 'another freeze'):
            self.stage('fit')

    # --- read

    def test_read_refuses_without_all_fifteen_final_models(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'final model'):
            self.stage('read')
        self.stage('fit')
        for name in ('final-4-36003.json', 'final-2-36001.safetensors'):
            kept = (self.out/name).read_bytes()
            (self.out/name).unlink()
            with self.subTest(name), self.assertRaisesRegex(SystemExit, 'final model'):
                self.stage('read')
            (self.out/name).write_bytes(kept)
        (self.out/'final-2-36001.safetensors').write_text('other')
        with self.assertRaisesRegex(SystemExit, 'final model'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_the_one_read(self):
        self.prepare()
        self.stage('fit')
        with mock.patch.object(t, 'ARM_C', 2.), self.assertRaisesRegex(SystemExit, 'arm C'):
            self.stage('read')
        self.assertFalse((self.out/'results.json').exists())
        self.expect_c()
        self.stage('read')
        got = json.loads((self.out/'results.json').read_bytes())
        self.assertEqual(got['reading']['number'], 2)
        self.assertEqual(len(got['final_models']), 15)
        beside = got['beside_deciding_nothing']
        self.assertEqual(set(beside['each_seed']), {'36001', '36002', '36003'})
        self.assertEqual(sum(s['sentences'] for s in beside['by_source'].values()), t.EXPECTED['agreed'])
        self.assertEqual(sum(b['sentences'] for b in beside['by_highest_probability']), t.EXPECTED['both_a_move'])
        self.assertEqual(len(beside['chosen']), 5)
        self.assertEqual(set(beside['seconds']), {'cuda', 'cpu'})
        plan = t.assemble(*t._load()[:3], small_tokenizer())
        self.assertAlmostEqual(beside['both_readers']['M with D'],
                               kappa([r['M'] for r in plan.rows], [r['D'] for r in plan.rows]))
        for key in ('agreed_only_arm', 'per_move', 'report_and_describe_as_one', 'both_readers_mv20'):
            self.assertIn(key, beside)
        self.assertNotIn('doc0', json.dumps(got))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_a_model_whose_loss_is_not_a_number_reads_one(self):
        self.prepare()
        self.stand = Stand(self.out, t.assemble(*t._load()[:3], small_tokenizer()), broken=36002)
        self.stage('fit')
        self.expect_c()
        self.stage('read')
        got = json.loads((self.out/'results.json').read_bytes())
        self.assertEqual(got['reading']['number'], 1)


class RecordTests(unittest.TestCase):
    def test_the_record_stands_for_this_module_and_repeats_no_private_key(self):
        record = json.loads((Path(t.__file__).parent/'preregistration/move_tagger.json').read_bytes())
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        self.assertEqual((record['settings'], record['counts']), (t.SETTINGS, t.EXPECTED))
        self.assertEqual(record['model']['files_sha256'], t.FILES)
        self.assertNotIn('.md#', json.dumps(record))
        self.assertNotIn('sections', record)

    def test_expected_counts_are_mv31s(self):
        self.assertEqual({k: t.EXPECTED[k] for k in ('sentences', 'documents', 'sections', 'both_a_move', 'agreed')},
                         dict(sentences=4153, documents=48, sections=204, both_a_move=4105, agreed=3063))
        self.assertEqual([f['agreed'] for f in t.EXPECTED['folds']], [609, 606, 615, 616, 617])

    def test_another_digest_of_mv31_refuses(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(t.probe, 'OUT', Path(tmp)):
            (Path(tmp)/'results.json').write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'digest'):
                t.check_mv31({})


if __name__ == '__main__':
    unittest.main()
