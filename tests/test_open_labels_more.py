"""MV-56 on invented text and loopback readers: part 1 on the files of MV-40's tests, part 2 on those of MV-41's second
attempt, run to its seal by its own module. No request leaves this machine."""
import contextlib
import io
import json
import math
from pathlib import Path
import re
import unittest
from unittest import mock

import numpy as np

from experiments import moves_zones as mz
from experiments import open_codebook_keyed as keyed
from experiments import open_labels as ol
from experiments import open_labels_more as t
from experiments import preregistration
from tests import test_open_codebook_keyed as second
from tests import test_open_labels as first

REPO = Path(t.__file__).parents[1]
L, D = first.L, first.D


def without_tests(case, name):
    return type(name, (case,), {n: None for n in dir(case) if n.startswith('test')})


class PartOneTests(without_tests(first.StageTests, 'Labels')):
    """MV-40 frozen on eight invented documents; one section beyond its stop is in MV-37's draw."""
    def setUp(self):
        super().setUp()
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        self.mv40 = self.root/'moves/mv40-r313'
        self.parent = ol.freeze(self.root, self.mv40)
        self.order = [(tuple(x['section']), x['start'], x['end']) for x in self.parent['discovery']['order']]
        self.drawn = self.parent['discovery']['drawn']
        read = {k for k, _, _ in self.order[:self.drawn]}
        self.taken = next(k for k, _, _ in self.order[self.drawn:] if k not in read)
        self.since = {}
        for name, its in (('mv37-r313', [self.taken]), ('mv51-r313', [('d0', 's9')])):
            (self.root/'moves'/name).mkdir(parents=True)
            (self.root/'moves'/name/'freeze.json').write_text(json.dumps(dict(
                sections=[dict(section=list(k)) for k in its])))
        patch(t, 'FREEZES', {name: mz.ec.sha256(self.root/'moves'/name/'freeze.json') for name in t.FREEZES})
        self.results = self.root/'mv40-results.json'
        self.results.write_text(json.dumps(dict(number=3, reading='r', annotators={
            x: dict(all=dict(sentences=80, answered_a=80), areas=[]) for x in 'LD'})))
        patch(t, 'MV40_RESULTS', self.results)
        patch(t, 'MV40_RESULTS_SHA256', mz.ec.sha256(self.results))
        patch(t.own, 'TARGETS', dict(discovery=60))
        patch(t.own, 'CODEBOOK', self.codebook)
        patch(t.own, 'CAP_FACTOR', 100)
        patch(t.own, '_cloud_settings', return_value='fixture')
        patch(t.own._trial, 'PROVIDERS', dict(deepseek=('127.0.0.1', self.cloud.base, D, 'DEEPSEEK_API_KEY')))
        patch(t, 'MOST_USD', 10 ** 6)
        seen = {}
        with mock.patch.object(t.ms, '_same', side_effect=lambda what, got, want: seen.update({what: got})):
            t._build(self.root)
        patch(t.own, 'POPULATION', seen['population'])
        patch(t.own, 'JOBS', seen['first request'])
        patch(t, 'BEYOND', seen['beyond the stop'])
        self.out, self.record = self.root/'moves/mv56', self.root/f'{t.GATE}.json'

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate=t.GATE, aliases=dict(L=L), opt_in='MV-56 under D-092 and D-107', confirmed_by='fixture',
            threshold='test', metric='test', confirmed_at='2026-12-14T00:00:00Z',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage, arm=None):
        return t.run(stage, arm, self.root, self.out, self.root)

    def entries(self, prompt):
        """The answers say the sentence's numbers in letters, so that they differ in the normal form too."""
        spelt = str.maketrans('0123456789', 'bcdfghjklm')
        return [x | {k: x[k].translate(spelt) for k in ('doing', 'notable')} for x in super().entries(prompt)]

    def drawn_now(self, frozen):
        its = frozen['discovery']
        return [(tuple(x['section']), x['start'], x['end']) for x in its['order'][:its['drawn']]]

    def test_the_sample_is_mv40s_order_from_its_stop_less_what_another_row_drew(self):
        frozen = self.prepare()
        got = self.drawn_now(frozen)
        want = [x for x in self.order[self.drawn:] if x[0] != self.taken]
        self.assertEqual(got, want[:len(got)])
        size = lambda its: sum(end - start for _, start, end in its)
        self.assertGreaterEqual(size(got), 60)
        self.assertLess(size(got[:-1]), 60)
        self.assertFalse(set(got) & set(self.order[:self.drawn]))
        self.assertNotIn(self.taken, {k for k, _, _ in got})
        self.assertNotIn('test', frozen)
        beyond = frozen['beyond_mv40']
        self.assertEqual(beyond['drawn_since_by_another_row']['mv51-r313'], dict(stretches=0, sentences=0, sections=0))
        self.assertGreater(beyond['drawn_since_by_another_row']['mv37-r313']['sentences'], 0)
        self.assertEqual(beyond['left_after_this_row']['sentences'], size(want) - size(got))
        read = {k for k, _, _ in self.order[:self.drawn]}
        self.assertEqual(beyond['from_sections_mv40_read']['stretches'], sum(k in read for k, _, _ in got))
        self.assertEqual(beyond['from_documents_mv40_read']['stretches'],
                         sum(k[0] in {d for d, _ in read} for k, _, _ in got))

    def test_no_document_of_the_test_half_is_in_the_plan_and_a_shared_one_is_refused(self):
        frozen = self.prepare()
        test = {x['section'][0] for x in self.parent['test']['order']}
        self.assertFalse(test & {x['section'][0] for x in frozen['discovery']['order']})
        real = ol.orders
        with mock.patch.object(ol, 'orders', side_effect=lambda *a: (
                lambda got: got | dict(test=[*got['test'], got['discovery'][0]]))(real(*a))), \
                self.assertRaisesRegex(SystemExit, 'both halves'):
            t._build(self.root)

    def test_a_plan_on_another_freeze_order_or_count_is_refused(self):
        with mock.patch.object(t, 'FREEZES', t.FREEZES | {'mv37-r313': 'x'}), \
                self.assertRaisesRegex(SystemExit, 'mv37-r313'):
            t._build(self.root)
        real = ol.orders
        with mock.patch.object(ol, 'orders', side_effect=lambda *a: (
                lambda got: got | dict(discovery=got['discovery'][::-1]))(real(*a))), \
                self.assertRaisesRegex(SystemExit, "MV-40's"):
            t._build(self.root)
        with mock.patch.object(t, 'BEYOND', {}), self.assertRaisesRegex(SystemExit, 'counts'):
            t._build(self.root)

    def test_the_prompt_readers_and_request_shape_are_mv40s(self):
        frozen = self.prepare()
        self.assertEqual(t.own.PROMPT.encode(), ol.PROMPT.encode())
        for field in ('prompt_sha256', 'attempts', 'cap', 'bars', 'price'):
            self.assertEqual(frozen[field], json.loads(json.dumps(self.parent[field])), field)
        self.assertEqual(frozen['local'], dict(L=self.parent['local']['L']))
        self.assertEqual(set(frozen['first_requests']), {'L', 'D'})
        its = self.drawn_now(frozen)
        jobs = [(k, c) for k, a, b in its for c in ol.requests(a, b)]
        self.assertEqual(frozen['prompts_sha256']['annotate'], ol.mt._digest(
            ol.mt.Job(None, None, ol.prompt(self.views[k], c)) for k, c in jobs))
        self.assertEqual(frozen['reused_sha256']['open_labels.py'], mz.ec.sha256(ol.__file__))
        for word in ('Kettle', 'Glazes', 'Pottery', 'Baking'):
            self.assertNotIn(word, (self.out/'freeze.json').read_text())
        self.assertFalse(self.server.srv.requests + self.cloud.srv.requests)

    def test_a_rebuilt_plan_equals_the_freeze(self):
        self.prepare()
        self.assertEqual(t._build(self.root).snapshot, json.loads((self.out/'freeze.json').read_bytes()))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)

    def test_every_stage_after_freeze_refuses_until_the_record_stands_on_main(self):
        self.prepare()
        for stage in (('smoke', 'L'), ('smoke', 'D'), ('annotate', 'L'), ('annotate', 'D'), ('read',), ('place',)):
            self.merged.side_effect = lambda path: path != self.record
            with self.subTest(stage), self.assertRaisesRegex(SystemExit, 'record is not merged'):
                self.stage(*stage)
            self.merged.side_effect = None
            for wrong in (dict(module_sha256='x'), dict(freeze_sha256='x'), dict(aliases={})):
                self.confirm(**wrong)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(*stage)
            self.confirm()
        self.assertFalse(self.server.srv.requests + self.cloud.srv.requests)

    def test_both_readers_pass_and_read_gives_mv40s_figures_beside_and_no_phrase(self):
        self.prepare()
        self.card = [('a2.mineru', 'ready')]  # on another card, so it holds nothing back (D-103)
        for arm in 'LD':
            self.assertTrue(self.stage('smoke', arm)['is_in'])
            self.assertTrue(self.stage('annotate', arm)['complete'])
        with self.assertRaisesRegex(SystemExit, 'refused'):
            self.stage('smoke', 'E')
        got = self.stage('read')
        self.assertEqual((got['row'], got['number'], got['reading']), ('MV-56', 3, ol.READINGS[2]))
        self.assertEqual(got['beside_mv40']['annotators'], {x: dict(sentences=80, answered_a=80) for x in 'LD'})
        self.assertIn(t.own.QUALIFIER, got['qualifier'])
        self.assertIn('part 2', got['leads_to'])
        self.assertNotIn('Kettle', json.dumps(got))
        held = t.sample(t._build(self.root), got['freeze_sha256'], self.out)
        n = got['annotators']['L']['all']['sentences']
        self.assertEqual((len(held['sentences']), held['b_from']), (n, ['L', 'D']))
        self.assertEqual(len(held['answers']['a']), 2 * n)
        self.assertEqual(held['sentences'][0]['section'], list(self.drawn_now(json.loads(
            (self.out/'freeze.json').read_bytes()))[0][0]))

    def test_a_reader_that_is_not_in_is_not_replaced_and_there_is_no_reading(self):
        self.prepare()
        self.script = ['{}'] * 3
        self.assertFalse(self.stage('smoke', 'D')['is_in'])
        self.stage('smoke', 'L')
        self.stage('annotate', 'L')
        got = self.stage('read')
        self.assertEqual((got['number'], got['leads_to']), (None, 'the planner decides'))
        self.assertTrue(all(', E: not asked' in x for x in t.own.outcomes()))

    def test_d_stops_before_the_request_that_could_pass_its_cap(self):
        self.prepare()
        worst = [len(p.encode()) for p in (t._build(self.root).prompt(0),)][0] + ol.OVERHEAD
        one = ol.usd(worst, ol.MAX_TOKENS)
        self.stage('smoke', 'D')
        sent = len(self.cloud.chats)
        real = t.own._Labels.__init__
        with mock.patch.object(t.own._Labels, '__init__', lambda work, out, digest, arm, reader=None, cap_usd=None:
                               real(work, out, digest, arm, reader, one * .5)):
            got = self.stage('annotate', 'D')
        self.assertFalse(got['complete'])
        self.assertEqual(len(self.cloud.chats), sent)

    def test_the_line_stays_under_18_usd(self):
        self.prepare()
        line = json.loads((self.out/'freeze.json').read_bytes())['line_usd']
        self.assertAlmostEqual(line['sum'], sum(t.LINE_USD.values()) + line['this_row'])
        with mock.patch.object(t, 'MOST_USD', line['sum'] - .01), self.assertRaisesRegex(SystemExit, 'D-094'):
            t._build(self.root)


class StabilityTests(unittest.TestCase):
    def test_the_readings_in_their_order(self):
        nan = math.nan
        for unplaced, figures, want in (
                (.11, (.2, .1, .3), 1), (None, (0, 0, 0), 1), (0, (nan, 0, 0), 1), (0, (.1, nan, .2), 1),
                (.10, (.05, .001, .1), 2), (0, (.2, .1, .3), 2), (0, (.049, .001, .0499), 3), (0, (-.1, -.2, .04), 3),
                (0, (.05, 0, .1), 4), (0, (.04, .01, .05), 4), (0, (0, -.1, .1), 4)):
            with self.subTest(unplaced=unplaced, figures=figures):
                self.assertEqual(t.stability_reading(unplaced, *figures), want)
        self.assertEqual(len(t.READINGS_2), 4)
        self.assertEqual(len(t.LEADS_TO_2), 4)

    def test_the_difference_is_over_the_new_samples_documents_drawn_whole(self):
        new, old = dict(b=[4, 10], a=[1, 10]), dict(a=[1, 10], b=[2, 20], c=[9, 9])
        got = t.difference(new, old)
        self.assertAlmostEqual(got['new'], 5 / 20)
        self.assertAlmostEqual(got['mv41_same_documents'], 3 / 30)
        self.assertAlmostEqual(got['difference'], 5 / 20 - 3 / 30)
        at = np.random.default_rng(56001).integers(0, 2, size=(2000, 2))
        n, o = np.array([[1, 10], [4, 10]])[at].sum(1), np.array([[1, 10], [2, 20]])[at].sum(1)
        want = np.percentile(n[:, 0] / n[:, 1] - o[:, 0] / o[:, 1], [2.5, 97.5])
        np.testing.assert_allclose(got['interval'], want)
        self.assertEqual(got['resamples_left_out'], 0)
        self.assertGreater(t.difference(dict(a=[1, 10], b=[0, 0]), old)['resamples_left_out'], 0)


class PartTwoTests(without_tests(second.StageTests, 'Codebook')):
    """MV-41's second attempt to its seal on invented phrases; then new answers by the same two readers."""
    def setUp(self):
        super().setUp()
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        self.freeze()
        self.chain('smoke G1', 'merge G1', 'place', 'seal')
        self.before = len(self.server.chats)
        self.mv41, self.mine = self.out, self.root/'moves/mv56'
        self.mine.mkdir()
        self.files = {p.name: mz.ec.sha256(p) for p in self.mv41.iterdir()}
        (self.mine/'results.json').write_text(json.dumps(dict(number=3, freeze_sha256='mine')))
        patch(keyed, 'OUT', self.mv41)
        digest = mz.ec.sha256(self.mv41/'freeze.json')
        plan = ol.Plan(dict(mv41=dict(freeze_sha256=digest)), [], None, [])
        patch(t.own, '_confirmed', return_value=(plan, 'mine'))
        self.strange = 0
        patch(t, 'sample', side_effect=lambda *a: self.fresh())

    def fresh(self, n=60):
        """Answers as MV-41's, their words new; the first ``strange`` sentences get an a that no entry holds."""
        roles, marks = second.first.ROLES, second.first.MARKS
        answers = {arm: ([f'{"Yonder" if i < self.strange else roles[i % 5]} new {arm} {w(i)}' for i in range(n)],
                         [f'{marks[i % 3]} new {arm} {w(i)}' for i in range(n)]) for arm in 'LD'}
        return t._held([[f'd{i // 10:02d}', 's7'] for i in range(n)], answers, self.readers, ['L', 'D'])

    def run_place(self):
        return t.run('place', None, self.root, self.mine, self.records)

    def test_new_answers_are_placed_by_g1_with_mv41s_own_prompt_and_nothing_sealed_changes(self):
        got = self.run_place()
        self.assertEqual({h: x['reading'] for h, x in got['halves'].items()}, dict.fromkeys('ab', t.READINGS_2[2]))
        self.assertEqual({c['body']['model'] for c in self.server.chats[self.before:]}, {second.G1})
        for text in self.prompts():
            self.assertTrue(any(text.startswith(keyed.PROMPTS[x].split('{"answers"')[0])
                                for x in ('place_a', 'place_b')))
        self.assertEqual({p.name: mz.ec.sha256(p) for p in self.mv41.iterdir()}, self.files)
        seal = json.loads((self.mv41/'seal.json').read_bytes())
        self.assertEqual(got['halves']['a']['mv41_whole'], seal['figures']['a']['fits_none_share'])
        self.assertNotRegex(json.dumps(got), 'new L|Kind |Yonder')
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.run_place()

    def test_answers_no_entry_holds_are_seen_and_listed_in_the_private_file_alone(self):
        self.strange = 30
        got = self.run_place()
        a = got['halves']['a']
        self.assertEqual((a['number'], a['over_mv41s_bar']), (2, True))
        self.assertAlmostEqual(a['new'], .5)
        self.assertEqual(got['halves']['b']['number'], 3)
        held = json.loads((self.mine/t.STABILITY).read_bytes())
        self.assertEqual(len(held['fits_none']), 60)
        self.assertNotIn('fits_none', got)

    def test_part_two_refuses_without_the_seal_or_its_hashes_on_main_or_part_ones_reading(self):
        keyed.book.recorded_on_main.return_value = False
        with self.assertRaisesRegex(SystemExit, 'hashes do not stand'):
            self.run_place()
        keyed.book.recorded_on_main.return_value = True
        (self.mine/'results.json').write_text(json.dumps(dict(number=None, freeze_sha256='mine')))
        with self.assertRaisesRegex(SystemExit, 'part 1'):
            self.run_place()
        (self.mine/'results.json').write_text(json.dumps(dict(number=3, freeze_sha256='mine')))
        (self.mv41/'seal.json').rename(self.root/'seal.json')
        with self.assertRaisesRegex(SystemExit, 'seal comes first'):
            self.run_place()
        self.assertEqual(len(self.server.chats), self.before)

    def test_other_readers_than_mv41s_are_not_compared(self):
        real = self.fresh
        with mock.patch.object(self, 'fresh', lambda: real() | dict(b_from=['L'])), \
                self.assertRaisesRegex(SystemExit, 'readers'):
            self.run_place()
        self.assertEqual(len(self.server.chats), self.before)

    def test_a_killed_place_sends_no_answered_request_again(self):
        real, n = keyed._Local.ask, []

        def killed(reader, *args):
            n.append(1)
            if len(n) == 3:
                raise KeyboardInterrupt
            return real(reader, *args)
        with mock.patch.object(keyed._Local, 'ask', killed), self.assertRaises(KeyboardInterrupt):
            self.run_place()
        self.run_place()
        texts = self.prompts()
        self.assertEqual(len(texts), len(set(texts)))


def w(i):
    """A number in letters, since the normal form drops figures."""
    return 'abcdefghij'[i // 10] + 'abcdefghij'[i % 10]


class ModuleTests(unittest.TestCase):
    def test_the_modules_it_runs_are_left_as_they_are(self):
        self.assertEqual((ol.GATE, ol.TARGETS, set(ol.READERS), ol.OUT.name),
                         ('open_labels', dict(discovery=3000, test=900), {'L', 'D', 'E'}, 'mv40-r313'))
        self.assertIsNone(ol.CLIENTS['L'].card_of('a2.x'))
        self.assertEqual(t.own.CLIENTS['L'].card_of('a2.x'), 'a2')
        for module in (ol, keyed, keyed.oc):
            record = json.loads((preregistration.DEFAULT_ROOT/f'{module.GATE}.json').read_bytes())
            self.assertEqual(record['module_sha256'], mz.ec.sha256(module.__file__))

    def test_the_command_line_prints_what_run_gives_and_2_where_it_stopped(self):
        with mock.patch.object(t, 'run', return_value=dict(complete=False)) as run, \
                contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(t.main(['annotate', 'D', '--env-file', 'x']), 2)
        self.assertEqual(run.call_args, mock.call('annotate', 'D', env_file=Path('x')))
        self.assertEqual(json.loads(shown.getvalue()), dict(complete=False))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            t.main(['smoke', 'E'])


class RecordTests(unittest.TestCase):
    def test_the_record_holds_the_module_the_prompt_the_counts_and_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual((record['row'], record['module_sha256']), ('MV-56', mz.ec.sha256(t.__file__)))
        self.assertEqual((record['prompt'], record['aliases'], record['readers']), (ol.PROMPT, t.ALIASES, t.READERS))
        self.assertEqual(record['counts'], json.loads(json.dumps(t.own.POPULATION | dict(beyond_mv40=t.BEYOND))))
        self.assertEqual(record['readings_2'], list(t.READINGS_2))
        text = (REPO/'docs/todo-09-corpus.md').read_text()
        row = text[re.search(r'^- \[[ x]\] \*\*MV-56\*\*', text, re.M).start():re.search(
            r'^- \[[ x]\] \*\*MV-45\*\*', text, re.M).start()]
        self.assertEqual(row.count('\n- ['), 0)
        for words in (*t.READINGS_2, record['population'], record['threshold'], record['limits']):
            self.assertIn(words, row)
        self.assertRegex((REPO/'docs/discovery/open-labels-more-r313.md').read_text(), record['freeze_sha256'])


if __name__ == '__main__':
    unittest.main()
