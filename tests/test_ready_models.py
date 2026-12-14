"""MV-48 on invented sentences, labels and a stand-in for the model, which the gate's Python cannot run."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import epistemic_probe_vs_direction as pv
from experiments import moves_zones as mz
from experiments import ready_models as r

NAN = float('nan')
WORDS = ('kettle', 'lid', 'warm', 'glaze', 'is', 'the', 'may', 'if')
VOCAB = ('[PAD]', '[UNK]', '[CLS]', '[SEP]', *WORDS, '##s', '.', '[', ']')


def fig(value, low=None, high=None):
    return dict(figure=value, interval=[low, high])


def figures(with_M, with_D, readers=.7, upper=.9):
    """Figures with the given kappas; ``upper``: the upper ends of the model's two intervals."""
    tops = upper if isinstance(upper, tuple) else (upper, upper)
    return {'T with M': fig(with_M, 0., tops[0]), 'T with D': fig(with_D, 0., tops[1]), 'M with D': fig(readers, 0., 1.)}


class ReadingTests(unittest.TestCase):
    def number(self, *a, **k):
        return r.decide(figures(*a, **k))['number']

    def test_every_reading_in_the_rows_order(self):
        self.assertEqual(self.number(.65, .66), 1)
        self.assertEqual(self.number(.60, .60, readers=.65), 1)      # both bars are "at least"
        self.assertEqual(self.number(.59, .70, readers=.5), 3)       # one reader is not enough
        self.assertEqual(self.number(.65, .80, readers=.71), 3)      # more than 0.05 under the readers
        self.assertEqual(self.number(.3, .3, upper=.59), 2)
        self.assertEqual(self.number(.3, .5, upper=(.59, .9)), 2)    # either reader is enough
        self.assertEqual(self.number(.3, .5, upper=(.9, .59)), 2)
        self.assertEqual(self.number(.3, .3, upper=.60), 3)          # "under", not "at"
        self.assertEqual(self.number(.65, .66, upper=.59), 1)        # the first that is true

    def test_bars_are_read_on_unrounded_figures(self):
        self.assertEqual(self.number(.5999999, .7, readers=.5), 3)
        self.assertEqual(self.number(.65, .65, readers=.7000001), 3)

    def test_a_kappa_that_is_not_a_number_meets_no_bar_and_is_named(self):
        for bad in ((None, .9, .6), (.9, None, .6), (.9, .9, None), (NAN, .9, .6)):
            with self.subTest(bad):
                got = r.decide(figures(*bad[:2], readers=bad[2], upper=.1))
                self.assertEqual(got['number'], 3)
                self.assertTrue(got['not_a_number'])
        self.assertEqual(r.decide(figures(.3, .3))['not_a_number'], [])

    def test_every_reading_carries_the_rows_qualifier(self):
        self.assertIn('against labels of two language models under the old scheme; no expert or operator judgment',
                      r.decide(figures(.1, .1))['qualifier'])


class CrosswalkTests(unittest.TestCase):
    def test_the_one_crosswalk_names_every_published_class(self):
        self.assertEqual(tuple(r.CROSSWALK), r.CLASSES)
        self.assertLessEqual({x['label'] for x in r.CROSSWALK.values()}, {*r.LABELS, None})
        self.assertTrue(all(x['why'] for x in r.CROSSWALK.values()))

    def test_one_word_of_a_mapped_class_is_enough_and_the_others_are_not(self):
        mapped = [c for c in r.CLASSES if r.CROSSWALK[c]['label'] == 'hedged']
        other = [c for c in r.CLASSES if c not in mapped]
        self.assertTrue(mapped)
        self.assertEqual(r.answer(['C', mapped[0], 'C'], 'hedged'), 'yes')
        self.assertEqual(r.answer(other, 'hedged'), 'no')
        self.assertIsNone(r.answer(None, 'hedged'))

    def test_a_label_without_a_class_has_no_reading_and_says_so(self):
        nobody = {c: dict(label=None, why='invented') for c in r.CLASSES}
        items, classes = material()
        with mock.patch.object(r, 'CROSSWALK', nobody):
            got = r.evaluate(items, classes)
        self.assertEqual(got['hedged'], dict(reading=r.NO_CLASS))


def material(n=60, documents=12):
    """Invented items with both readers' answers, and the classes a model gives their words."""
    rng = np.random.default_rng(5)
    items, classes = [], []
    for i in range(n):
        yes = bool(rng.random() < .5)
        turn = lambda p: ('no' if yes else 'yes') if rng.random() < p else ('yes' if yes else 'no')
        M, D = turn(.1), turn(.1)
        items.append(dict(item=f'i{i:04}', doc=int(rng.integers(documents)), hit=i % 2 == 0,
                          weight=2. if i % 2 == 0 else 30., M='unsure' if i == 3 else M, D=None if i == 5 else D))
        classes.append(['C', 'E' if turn(.1) == 'yes' else 'C'])
    return items, classes


class FigureTests(unittest.TestCase):
    def test_kappas_are_on_the_sentences_both_readers_answered_yes_or_no(self):
        items, classes = material()
        got = r.evaluate(items, classes)['hedged']
        kept = [i for i in range(len(items)) if i not in (3, 5)]
        M, D = ([items[i][k] for i in kept] for k in 'MD')
        T = [r.answer(classes[i], 'hedged') for i in kept]
        for name, a, b in (('T with M', T, M), ('T with D', T, D), ('M with D', M, D)):
            self.assertEqual(got['figures'][name]['figure'], r.mi.kappa(a, b))
            self.assertEqual(got['figures'][name]['sentences'], 58)
            self.assertEqual(got['figures'][name]['documents'], len({items[i]['doc'] for i in kept}))

    def test_the_interval_resamples_whole_documents_with_the_frozen_seed(self):
        items, classes = material()
        got = r.evaluate(items, classes)['hedged']['figures']['T with M']
        kept = [x | dict(T=r.answer(c, 'hedged')) for i, (x, c) in enumerate(zip(items, classes)) if i not in (3, 5)]
        docs = sorted({x['doc'] for x in kept})
        seen = []
        for draw in np.random.default_rng(r.SETTINGS['interval_seed']).integers(0, len(docs), (2000, len(docs))):
            rows = [x for d in draw for x in kept if x['doc'] == docs[d]]
            seen.append(r.mi.kappa([x['T'] for x in rows], [x['M'] for x in rows]))
        np.testing.assert_allclose(got['interval'], np.percentile(seen, [2.5, 97.5], method='linear'), atol=1e-12)

    def test_a_sentence_the_model_gives_no_class_is_a_miss(self):
        items, classes = material()
        before = r.evaluate(items, classes)['hedged']
        classes[0] = None
        after = r.evaluate(items, classes)['hedged']
        self.assertEqual(after['figures']['T with M']['sentences'], 58)
        self.assertNotEqual(before['figures']['T with M']['figure'], after['figures']['T with M']['figure'])

    def test_weighted_to_the_corpus_stands_beside_and_decides_nothing(self):
        items, classes = material()
        got = r.evaluate(items, classes)['hedged']
        kept = [i for i in range(len(items)) if i not in (3, 5)]
        self.assertAlmostEqual(
            got['beside_deciding_nothing']['weighted_to_the_corpus']['M with D']['figure'],
            r.mi.kappa(*([items[i][k] for i in kept] for k in 'MD'), np.array([items[i]['weight'] for i in kept])))
        self.assertEqual(got['reading'], r.decide(got['figures']))
        table = got['beside_deciding_nothing']['counts_model_then_reader']['M']
        self.assertEqual(sum(table.values()), 58)


class InputTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.folder/'vocab.txt').write_text('\n'.join(VOCAB) + '\n')
        self.tokenizer = r.load_tokenizer(self.folder)

    def test_words_are_split_at_white_space_and_their_first_piece_is_marked(self):
        got = r.encode(self.tokenizer, 'the kettles  may.')
        self.assertEqual([VOCAB[i] for i in got['ids']],
                         ['[CLS]', 'the', 'kettle', '##s', 'may', '.', '[SEP]'])
        self.assertEqual(got['marks'], [1, 2, 4])
        self.assertEqual((got['words'], got['cut']), (3, 0))

    def test_case_is_kept_and_a_special_token_in_the_text_is_text(self):
        got = r.encode(self.tokenizer, 'The [SEP] lid')
        self.assertEqual(got['ids'][1], VOCAB.index('[UNK]'))
        self.assertEqual(got['ids'].count(VOCAB.index('[SEP]')), 1)

    def test_pieces_over_the_publishers_length_are_cut_and_the_lost_words_counted(self):
        got = r.encode(self.tokenizer, ' '.join(['kettles'] * 70))
        self.assertEqual(len(got['ids']), 128)
        self.assertEqual((len(got['marks']), got['words'], got['cut']), (63, 70, 7))

    def test_a_sentence_without_a_word_stops_the_run(self):
        with self.assertRaisesRegex(SystemExit, 'no word'):
            r.encode(self.tokenizer, '  ')

    def test_batches_hold_at_most_64(self):
        self.assertEqual([len(b) for b in r.batches(list(range(150)))], [64, 64, 22])


class StageTests(unittest.TestCase):
    """The real loading, freeze, orchestration and reading on files; the labels and the model are invented."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.model, self.source = (self.root/x for x in ('mv48', 'model', 'labels'))
        self.model.mkdir()
        self.source.mkdir()
        (self.model/'vocab.txt').write_text('\n'.join(VOCAB) + '\n')
        (self.model/'pytorch_model.bin').write_text('{}')
        self.write_source()
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(r, 'SOURCE', self.source)
        patch(r, 'SOURCE_SHA256', {p.name: mz.ec.sha256(p) for p in sorted(self.source.iterdir())})
        patch(r, 'MODEL_DIR', self.model)
        patch(r, 'FILES', {p.name: mz.ec.sha256(p) for p in sorted(self.model.iterdir())})
        patch(r, 'EXPECTED', dict(sentences=80, documents=10, with_a_listed_word=40, without=40))
        patch(r.tagger, 'PYTHON', Path(sys.executable))
        self.merged = patch(r.ms, 'on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.asked = []
        patch(r, '_engine', side_effect=lambda: self.engine)

    def write_source(self):
        rng = np.random.default_rng(2)
        items = [dict(item=f'i{i:04}', dimension=pv.HEDGED if i % 4 else pv.FRAME, pos=i, row=i, doc=i % 10,
                      hit=i % 2 == 0, weight=2. if i % 2 == 0 else 30.,
                      sentence=' '.join(rng.choice(WORDS, 5))) for i in range(107)]
        hedged = [x for x in items if x['dimension'] == pv.HEDGED]
        for i, x in enumerate(hedged):
            x['hit'] = i % 2 == 0
        (self.source/'sample.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in items))
        lines = []
        for b, batch in enumerate(pv.make_batches(items)):
            for provider in pv.MODELS:
                lines.append(dict(event='sent', batch=b, provider=provider))
                labels = [str(rng.choice(['yes', 'no', 'unsure'], p=[.45, .45, .1])) for _ in batch]
                lines.append(dict(event='reply', batch=b, provider=provider, items=[x['item'] for x in batch],
                                  labels=labels))
        (self.source/'labels.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in lines))
        (self.source/'freeze.json').write_text(json.dumps(dict(
            models=list(pv.MODELS), prompts_sha256=pv.PROMPTS_SHA256, dimensions=list(pv.DIMENSIONS),
            sample_sha256=mz.ec.sha256(self.source/'sample.jsonl'))))

    def engine(self, units):
        self.asked.append(len(units))
        return [['E' if i % 3 == 0 else 'C' for i, _ in enumerate(u['marks'])] for u in units]

    def confirm(self, **other):
        (self.root/'ready_models.json').write_text(json.dumps(dict(
            gate='ready_models', threshold='test', metric='test', confirmed_by='fixture',
            confirmed_at='2026-12-14T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(r.__file__)) | other))

    def prepare(self):
        frozen = r.freeze(self.out)
        self.confirm()
        return frozen

    def stage(self, name):
        return r.run(name, self.out, self.root)

    def test_freeze_holds_models_crosswalk_and_label_source_and_no_text_or_count_per_class(self):
        got = self.prepare()
        self.assertEqual((got['row'], got['settings']), ('MV-48', r.SETTINGS))
        self.assertEqual(got['crosswalk'], r.CROSSWALK)
        self.assertEqual(got['model']['files_sha256'], r.FILES)
        self.assertEqual(got['labels']['readers'], dict(M='minimax', D='deepseek'))
        self.assertTrue(got['left_out'])
        self.assertEqual(got['counts']['sentences'], 80)
        self.assertLess(got['counts']['both_answered_yes_or_no'], 80)
        text = (self.out/'freeze.json').read_text()
        self.assertFalse([w for w in WORDS[:4] if w in text])
        self.assertNotIn('"yes"', json.dumps(got['counts']))
        self.assertNotIn('i0001', json.dumps(r.public(got)))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            r.freeze(self.out)

    def test_freeze_refuses_another_digest_count_or_reader(self):
        for where, name in ((self.source, 'labels.jsonl'), (self.source, 'sample.jsonl'), (self.model, 'vocab.txt'),
                            (self.model, 'pytorch_model.bin')):
            kept = (where/name).read_bytes()
            (where/name).write_bytes(kept + b'\n')
            with self.subTest(name), self.assertRaisesRegex(SystemExit, name):
                r.freeze(self.out)
            (where/name).write_bytes(kept)
        with mock.patch.object(r, 'EXPECTED', r.EXPECTED | dict(sentences=81)), \
                self.assertRaisesRegex(SystemExit, 'counts'):
            r.freeze(self.out)
        frozen = json.loads((self.source/'freeze.json').read_bytes())
        (self.source/'freeze.json').write_text(json.dumps(frozen | dict(models=['minimax'])))
        with mock.patch.object(r, 'SOURCE_SHA256', r.SOURCE_SHA256 | {
                'freeze.json': mz.ec.sha256(self.source/'freeze.json')}), self.assertRaisesRegex(SystemExit, 'readers'):
            r.freeze(self.out)
        self.assertFalse(self.out.exists())

    def test_every_later_stage_refuses_until_the_record_is_on_main(self):
        self.prepare()
        for stage in ('predict', 'read'):
            for wrong in (dict(freeze_sha256='x'), dict(module_sha256='x'), dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.return_value = True
            with mock.patch.object(r, 'SETTINGS', r.SETTINGS | dict(interval_seed=1)), \
                    self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
            with mock.patch.dict(os.environ, GQ_LEASE=' '), self.assertRaisesRegex(SystemExit, 'lease'):
                self.stage(stage)
        self.assertEqual(self.asked, [])

    def test_predict_prints_counts_and_no_figure(self):
        self.prepare()
        with mock.patch.object(r, 'OUT', self.out), mock.patch.object(r.preregistration, 'DEFAULT_ROOT', self.root), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            r.main(['predict'])
        got = json.loads(printed.getvalue())
        self.assertEqual(set(got), {'sentences', 'words_read', 'without_a_class', 'predictions_sha256'})
        self.assertEqual((got['sentences'], got['without_a_class']), (80, 0))
        self.assertEqual(sum(self.asked), 80)
        self.assertLessEqual(max(self.asked), 64)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('predict')

    def test_the_one_read(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'predictions'):
            self.stage('read')
        self.stage('predict')
        got = self.stage('read')
        stored = json.loads((self.out/'results.json').read_bytes())
        self.assertIn(stored['labels']['hedged']['reading']['number'], (1, 2, 3))
        self.assertEqual(got['labels']['hedged']['reading'], stored['labels']['hedged']['reading'])
        self.assertEqual(stored['lease'], 'lease-1')
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_read_refuses_predictions_of_another_freeze_or_length(self):
        self.prepare()
        self.stage('predict')
        path = self.out/'predictions.json'
        line = json.loads(path.read_bytes())
        for wrong in (dict(freeze_sha256='x'), dict(classes=line['classes'][:-1])):
            path.write_text(json.dumps(line | wrong))
            with self.subTest(list(wrong)), self.assertRaisesRegex(SystemExit, 'predictions'):
                self.stage('read')
        self.assertFalse((self.out/'results.json').exists())


if __name__ == '__main__':
    unittest.main()
