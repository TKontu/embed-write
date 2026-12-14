"""MV-55 on invented sections, with a stand-in for the training library and for every time."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_tagger as t
from experiments import move_tagger_speed as s
from experiments import moves_zones as mz
from tests.test_move_tagger import WORDS, small_tokenizer

ROOT = Path(s.__file__).parents[1]
SIZES = [3 + i * 7 % 60 for i in range(60)]  # sentences per invented section


def invented():
    rng = np.random.default_rng(5)
    return [[[' '.join(rng.choice(WORDS, 4)) for _ in range(n)]] for n in SIZES]


class DrawTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.tokens = [int(x) for x in rng.integers(20, 1800, 204)]
        self.tokens[17] = 1855
        self.sentences = [x // 20 for x in self.tokens]

    def test_the_bins_go_by_length_in_tokens_and_the_longest_is_one_of_its_own(self):
        bins, _ = s.draw(self.tokens, self.sentences)
        self.assertEqual([len(x) for x in bins.values()], [6, 6, 6, 6, 1])
        self.assertEqual(bins['longest section'], [17])
        ends = [(min(x), max(x)) for x in ([self.tokens[i] for i in some] for some in bins.values())]
        for (_, high), (low, _) in zip(ends, ends[1:]):
            self.assertLessEqual(high, low)
        quarters = np.array_split(sorted(x for x in self.tokens if x != 1855), 4)
        for (low, high), quarter in zip(ends, quarters):
            self.assertTrue(quarter[0] <= low and high <= quarter[-1])

    def test_a_report_is_the_first_drawn_sections_that_reach_625_sentences(self):
        _, report = s.draw(self.tokens, self.sentences)
        total = [self.sentences[i] for i in report]
        self.assertTrue(sum(total[:-1]) < 625 <= sum(total))
        self.assertEqual(len(set(report)), len(report))
        self.assertEqual(s.draw(self.tokens, self.sentences), s.draw(self.tokens, self.sentences))


class ClockTests(unittest.TestCase):
    def test_the_first_round_is_thrown_away_and_every_round_holds_every_section(self):
        log = []

        def call(name):
            def once():
                log.append(name)
                return 100. if log.count(name) == 1 else float(name)
            return once
        got = s.repeated({i: call(i) for i in range(7)}, 5)
        self.assertEqual(got, {i: [float(i)] * 5 for i in range(7)})
        rounds = [log[i:i + 7] for i in range(0, 42, 7)]
        self.assertTrue(all(sorted(x) == list(range(7)) for x in rounds))
        self.assertGreater(len(set(map(tuple, rounds))), 1)

    def test_the_figures_are_the_median_and_the_95th_percentile_of_a_bin(self):
        arm = dict(sections={'0': [1., 2.], '1': [3., 4.], '2': [9.]}, all_numbers=True,
                   report={'one at a time': [5.], 'batches': [6.]})
        got = s.figures(arm, dict(a=[0, 1], b=[2]))
        self.assertEqual(got['sections']['a'], dict(median=2.5, p95=float(np.percentile([1, 2, 3, 4], 95)), times=4))
        self.assertEqual((got['sections']['b']['p95'], got['report']['batches']['median']), (9, 6))


class ReadingTests(unittest.TestCase):
    def own(self, **other):
        times = {'cpu-1': (9, 99), 'cpu-4': (9, 99), 'cpu-8': (9, 99), 'gpu.a2000': (9, 99), 'gpu.3090': (9, 99)}
        out = {}
        for name, (section, report) in (times | {k.replace('_', '.').replace('cpu.', 'cpu-'): v
                                                 for k, v in other.items()}).items():
            one = lambda x: dict(median=x / 2, p95=x, times=10)
            out[name] = dict(sections=dict(a=one(section / 3), b=one(section)), all_numbers=True,
                             report={'one at a time': one(report), 'batches': one(report * 2)})
        return out

    def number(self, own):
        return s.decide(own)['number']

    def test_every_reading_in_its_order(self):
        good = (.3, 10.)  # at the reference is in time
        self.assertEqual(self.number(self.own(cpu_8=good, gpu_a2000=good)), 2)
        self.assertEqual(self.number(self.own(gpu_a2000=good, gpu_3090=good)), 3)
        self.assertEqual(self.number(self.own(gpu_3090=good)), 4)
        self.assertEqual(self.number(self.own()), 5)
        self.assertEqual(self.number(self.own(cpu_4=good)), 5)  # 1 and 4 threads stand beside
        broken = self.own(cpu_8=good)
        broken['gpu.3090']['all_numbers'] = False
        self.assertEqual(self.number(broken), 1)

    def test_one_slow_bin_or_a_slow_report_misses(self):
        self.assertEqual(self.number(self.own(gpu_a2000=(.301, 1), gpu_3090=(.1, 1))), 4)
        self.assertEqual(self.number(self.own(gpu_a2000=(.1, 10.1), gpu_3090=(.1, 1))), 4)


class Engine:
    device, card, fault = 'cpu', 'invented card', False

    def __init__(self):
        self.log = []

    def load(self, path):
        self.log.append(('load', Path(path).name))
        return 'net'

    def probabilities(self, net, units, precision=None):
        self.log.append(('single', len(units)))
        return [np.full((len(u['marks']), 9), np.nan if self.fault else 1 / 9) for u in units]

    def memory(self):
        return None


class StageTests(unittest.TestCase):
    """On files, from the freeze to the read; MV-36's freeze, the weights and the engine are invented."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model, before, self.out = self.root/'model', self.root/'mv36', self.root/'mv55'
        model.mkdir()
        before.mkdir()
        small_tokenizer().save(str(model/'tokenizer.json'))
        (before/s.WEIGHTS).write_text('weights')
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        self.texts, keys = invented(), [[f'doc{i // 4}', f's{i}'] for i in range(len(SIZES))]
        units = [t.inputs(small_tokenizer(), x)[0] for x in self.texts]
        (before/'freeze.json').write_text(json.dumps(dict(
            sections=[dict(section=k) for k in keys], model=dict(name='invented'),
            token_ids_sha256=t._digest([[i, u['ids'], u['marks']] for i, u in enumerate(units)]))))
        self.load = patch(s, '_texts', side_effect=lambda asked: self.texts)
        patch(s, 'OUT', self.out)
        patch(s, 'MV36', before)
        patch(s, 'MV36_FREEZE', mz.ec.sha256(before/'freeze.json'))
        patch(t, 'MODEL_DIR', model)
        patch(t, 'FILES', {'tokenizer.json': mz.ec.sha256(model/'tokenizer.json')})
        patch(t, 'PYTHON', Path(sys.executable))
        self.merged = patch(s.ms, 'on_main', return_value=True)
        self.enterContext(mock.patch.dict(os.environ, {'GQ_LEASE': 'lease-1'} | dict.fromkeys(s.CAPS, '4')))
        self.engine = Engine()
        patch(s, '_engine', side_effect=lambda machine: self.engine)
        patch(s, '_fresh', side_effect=s.measure)
        patch(s, '_around', return_value=dict(at=0., load_average=[1., 2., 3.], gq_status='a granted b\n c queued d'))
        patch(s, 'batched', side_effect=lambda net, units, *a: self.engine.probabilities(net, units))

    def confirm(self, **other):
        (self.root/f'{s.GATE}.json').write_text(json.dumps(dict(
            gate=s.GATE, threshold='test', metric='test', confirmed_by='fixture', confirmed_at='2026-12-14T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(s.__file__)) | other))

    def stage(self, *asked):
        return s.run(*asked, record_root=self.root)

    def test_no_label_prediction_or_training_line_is_asked_for(self):
        refuse = mock.Mock(side_effect=AssertionError('a label was asked for'))
        with mock.patch.multiple(t, _load=refuse, _build=refuse, _stored=refuse), \
                mock.patch.multiple(t.probe, stored_labels=refuse, label_rows=refuse, load_freezes=refuse):
            s.freeze()
        stored = json.loads((self.out/'freeze.json').read_bytes())
        self.assertEqual(stored['mv36_sha256'].keys(), {'freeze.json', 'final-0-36001.safetensors'})

    def test_the_plan_rebuilds_equal_and_the_record_must_be_on_main(self):
        s.freeze()
        self.assertEqual(json.loads(json.dumps(s._build()[0])), json.loads((self.out/'freeze.json').read_bytes()))
        for stage in (('time', 'gpu.3090'), ('read',)):
            with self.assertRaisesRegex(SystemExit, 'refused'):
                self.stage(*stage)  # no record
        self.confirm()
        self.merged.return_value = False
        for stage in (('time', 'gpu.3090'), ('read',)):
            with self.assertRaisesRegex(SystemExit, 'not merged to main'):
                self.stage(*stage)
        self.assertEqual(self.engine.log, [])
        self.merged.return_value = True
        self.confirm(module_sha256='x')
        with self.assertRaisesRegex(SystemExit, 'module differs'):
            self.stage('read')
        with self.assertRaisesRegex(SystemExit, 'freeze.json exists'):
            s.freeze()

    def test_other_text_than_mv36s_refuses(self):
        self.texts[3] = [['the kettle']]
        with self.assertRaisesRegex(SystemExit, "not MV-36's"):
            s.freeze()

    def test_a_lease_and_the_machines_thread_caps_are_asked_for(self):
        s.freeze()
        self.confirm()
        with self.assertRaisesRegex(SystemExit, 'OMP_NUM_THREADS'):
            self.stage('time', 'cpu-1')
        with mock.patch.dict(os.environ, GQ_LEASE=' '), self.assertRaisesRegex(SystemExit, 'lease'):
            self.stage('time', 'gpu.3090')

    def time_all(self):
        s.freeze()
        self.confirm()
        for name, machine in s.MACHINES.items():
            with mock.patch.dict(os.environ, dict.fromkeys(s.CAPS, str(machine['threads']))):
                self.stage('time', name)

    def test_from_the_freeze_to_the_read(self):
        with mock.patch.dict(s.MACHINES, {k: m | dict(precisions=m['precisions'][:2], section_repeats=3,
                                                      report_repeats=2) for k, m in s.MACHINES.items()}):
            s.freeze()
            self.confirm()
            with self.assertRaisesRegex(SystemExit, 'no times of gpu.3090'):
                self.stage('read')
            (self.out/'freeze.json').unlink()
            self.time_all()
            got = self.stage('read')
            with self.assertRaisesRegex(SystemExit, 'results.json exists'):
                self.stage('read')
        self.assertEqual(got['reading']['number'], 2)  # the stand-in answers at once
        self.assertEqual(got['figures']['gpu.3090'].keys(), {s.AUTOCAST, s.FULL})
        self.assertEqual({k: x['times'] for k, x in got['figures']['cpu-1'][s.FULL]['sections'].items()},
                         {k: 18 for k in s.QUARTERS} | {'longest section': 3})
        self.assertEqual(got['cold_starts']['cpu-8']['total']['times'], 5)
        self.assertEqual(got['around']['cpu-4']['before'], dict(load_average=[1, 2, 3], leases_granted=1))
        self.assertNotIn('granted b', json.dumps(got))

    def test_an_answer_that_is_no_number_is_seen(self):
        self.engine.fault = True
        texts = dict(enumerate(self.texts[:3]))
        with mock.patch.dict(s.MACHINES, {'cpu-1': s._cpu(1) | dict(section_repeats=1, report_repeats=1)}):
            self.assertFalse(s.measure('cpu-1', s.FULL, texts, [0, 1, 2], 2, [0, 1, 2])['all_numbers'])


class RecordTests(unittest.TestCase):
    def test_the_record_is_the_modules_and_repeats_the_rows_words(self):
        record = json.loads((ROOT/'experiments/preregistration/move_tagger_speed.json').read_bytes())
        rows = (ROOT/'docs/todo-09-corpus.md').read_text().split('\n- [')
        row, = [x for x in rows if x[:20].startswith(' ] **MV-55**') or x[:20].startswith('x] **MV-55**')]
        self.assertEqual(record['module_sha256'], mz.ec.sha256(s.__file__))
        for field in ('population', 'arms', 'metric', 'threshold', 'bars', 'consequences', 'limits'):
            self.assertIn(record[field], row)
        for text, _ in s.READINGS.values():
            self.assertIn(f'"{text}"', row)
        self.assertEqual(record['settings'], json.loads(json.dumps(s.SETTINGS)))


if __name__ == '__main__':
    unittest.main()
