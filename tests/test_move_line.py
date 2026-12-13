"""MV-27 on invented sections, planted labels and fake readers; no request leaves the process."""
import contextlib
from collections import Counter
import copy
import io
import json
import math
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_line as t
from experiments import move_segments as ms
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp

NAN = float('nan')
REDRAWN = ('report', 'describe', 'conclude')
INVENTORY = dict(
    built_by='x', moves=[dict(name=m, definition=f'Old {m}.', **{'not': f'Not old {m}.'}) for m in mw.MOVES],
    other='Anything else.',
    procedure=[f'Old question {i}? Then {m}.' for i, m in enumerate(
        ('apparatus', 'orient', 'qualify', 'support', 'conclude', 'explain', 'report', 'describe'), 1)]
    + ['Otherwise: other.'])
# The row's strings, typed here a second time from the row and not taken from the module.
ROW = dict(
    report=('States something that happened, was done, or was observed or measured at a particular time or in a '
            'particular case: an event, an action, a measurement or a result.',
            'What holds in general or as a standing state, even when it carries a number (describe), or a claim that '
            "carries the writer's own assessment (conclude)."),
    describe=('Says what something is, how it is made up, how it is done, or what holds in general or as a standing '
              'state: definitions, set-ups, procedures, settings, standing facts and figures.',
              'Saying why or how something comes about (explain), or one particular event, action, measurement or '
              'result (report).'),
    conclude=("States the writer's own assessment, which a reader could dispute: a judgment, evaluation, "
              'interpretation, emphasis, summary or recommendation of what should be done.',
              'A reason given for it (explain), evidence for it (support), or an event, result or standing fact given '
              'without an assessment, however striking (report or describe).'))
ROW_STEPS = {
    5: "Does it state the writer's own assessment, which a reader could dispute: a judgment, an interpretation, a "
       'summary or a recommendation? Then conclude.',
    7: 'Does it state something that happened, was done, or was observed or measured at a particular time or in a '
       'particular case, and not what holds in general or as a standing state? Then report.',
    8: 'Does it say what something is, how it is made up or done, or what holds in general or as a standing state, '
       'with or without figures? Then describe.'}


class DrawTests(unittest.TestCase):
    def test_the_population_is_mv26s_less_its_draw(self):
        left = {'a': [('a', 1), ('a', 2)], 'b': [('b', 1)], 'c': [('c', 1), ('c', 2)]}
        self.assertEqual(t.population(left, [['a', 2], ['b', 1]]), {'a': [('a', 1)], 'c': [('c', 1), ('c', 2)]})
        with self.assertRaisesRegex(SystemExit, 'MV-26'):  # a draw from another population
            t.population(left, [['z', 1]])

    def test_five_sections_a_document_in_the_order_of_one_generator(self):
        left = {'z': [('z', i) for i in range(7)], 'a': [('a', i) for i in range(9)], 'm': [('m', 0), ('m', 1)]}
        rng, want = np.random.default_rng(27001), []
        for doc, n in (('a', 9), ('m', 2), ('z', 7)):
            want += [(doc, int(i)) for i in rng.permutation(n)[:5]]
        self.assertEqual(t.draw(left), want)
        self.assertEqual(len(want), 12)


class InventoryTests(unittest.TestCase):
    def test_arm_n_holds_the_rows_strings_and_differs_in_nothing_else(self):
        before = copy.deepcopy(INVENTORY)
        new = t.redrawn(INVENTORY)
        self.assertEqual(INVENTORY, before)  # arm O stays as it is
        for m in new['moves']:
            if m['name'] in REDRAWN:
                self.assertEqual((m['definition'], m['not']), ROW[m['name']])
        for step, text in ROW_STEPS.items():
            self.assertEqual(new['procedure'][step - 1], text)
        restored = copy.deepcopy(new)
        for old, m in zip(before['moves'], restored['moves'], strict=True):
            if m['name'] in REDRAWN:
                m.update(definition=old['definition'], **{'not': old['not']})
        for step in ROW_STEPS:
            restored['procedure'][step - 1] = before['procedure'][step - 1]
        self.assertEqual(restored, before)

    def test_the_rendered_inventories_differ_in_six_lines(self):
        old, new = (mi.render_inventory(x).split('\n') for x in (INVENTORY, t.redrawn(INVENTORY)))
        self.assertEqual(len(old), len(new))
        changed = [n for o, n in zip(old, new) if o != n]
        self.assertEqual(changed, [f'- {m}: {ROW[m][0]} Not: {ROW[m][1]}' for m in mw.MOVES if m in REDRAWN]
                         + [f'{i}. {text}' for i, text in ROW_STEPS.items()])

    def test_an_inventory_whose_steps_stand_elsewhere_is_refused(self):
        moved = copy.deepcopy(INVENTORY)
        moved['procedure'][4], moved['procedure'][5] = moved['procedure'][5], moved['procedure'][4]
        without = dict(INVENTORY, moves=[m for m in INVENTORY['moves'] if m['name'] != 'report'])
        for wrong in (moved, without):
            with self.assertRaisesRegex(SystemExit, 'inventory'):
                t.redrawn(wrong)


def sections_of(*docs):
    return [dict(section=[d, f'k{i}'], sentences=6) for i, d in enumerate(docs)]


def planted(sections, label):
    """``labels[arm][reader]`` per section; ``label(arm, reader, section number, sentence number)``."""
    return {arm: {r: [[label(arm, r, i, k) for k in range(s['sentences'])] for i, s in enumerate(sections)]
                  for r in 'MD'} for arm in 'ON'}


class FigureTests(unittest.TestCase):
    def rows(self, seed=4, n=60, docs='cab', none=.1):
        rng = np.random.default_rng(seed)
        pick = lambda: None if rng.random() < none else ('report', 'describe', 'support')[rng.integers(3)]
        return [dict(doc=docs[i % len(docs)], **{a: (pick(), pick()) for a in 'ON'}) for i in range(n)]

    def test_a_row_holds_both_readers_labels_of_a_sentence_in_both_arms(self):
        sections = sections_of('b', 'a')
        rows = t.rows_of(sections, planted(sections, lambda arm, r, i, k: f'{arm}{r}{i}{k}'))
        self.assertEqual([r['doc'] for r in rows], ['b'] * 6 + ['a'] * 6)
        self.assertEqual(rows[7], dict(doc='a', O=('OM11', 'OD11'), N=('NM11', 'ND11')))

    def test_the_figure_is_n_minus_o_with_its_document_bootstrap(self):
        rows = self.rows()
        got = t.figure(rows)
        kept = [r for r in rows if None not in (*r['O'], *r['N'])]
        self.assertLess(len(kept), len(rows))
        kappa = lambda rs, arm: mi.kappa(*zip(*(r[arm] for r in rs)))
        self.assertEqual((got['sentences'], got['documents']), (len(kept), 3))
        self.assertEqual(got['kappa'], {a: kappa(kept, a) for a in 'NO'})
        self.assertEqual(got['difference'], kappa(kept, 'N') - kappa(kept, 'O'))
        samples = []
        for one in np.random.default_rng(27003).integers(0, 3, size=(2000, 3)):
            rs = [r for d in one for r in kept if r['doc'] == 'abc'[d]]  # repeated, not weighted
            samples.append(kappa(rs, 'N') - kappa(rs, 'O'))
        np.testing.assert_allclose(got['interval'], np.quantile(samples, [.025, .975]))
        self.assertEqual(got['left_out'], 0)

    def test_a_document_without_an_answered_sentence_is_not_resampled(self):
        rows = self.rows(none=0)
        self.assertEqual(t.figure(rows + [dict(doc='d', O=('report',) * 2, N=(None, 'report'))]), t.figure(rows))

    def test_resamples_and_figures_that_are_not_a_number(self):
        one = lambda doc, label: dict(doc=doc, O=(label,) * 2, N=(label,) * 2)
        rows = [one('a', 'report'), one('a', 'explain'), one('b', 'report')]  # b alone has one label: no kappa
        only_b = int((np.random.default_rng(27003).integers(0, 2, size=(2000, 2)) == 1).all(axis=1).sum())
        got = t.figure(rows)
        self.assertGreater(only_b, 0)
        self.assertEqual((got['difference'], got['interval'], got['left_out']), (0, [0, 0], only_b))
        for rows in ([], rows[:1], [dict(doc='a', O=(None, None), N=('report', 'report'))]):
            got = t.figure(rows)
            self.assertEqual((got['difference'], got['interval'], got['left_out']), (None, [None, None], 2000))
            self.assertEqual(got['kappa'], dict(N=None, O=None))


def shares(**changed):
    """Every redrawn move at 0.2 in both arms, less what ``changed`` names, as ``NM_report=.1``."""
    out = {arm: {r: {m: .2 for m in REDRAWN} for r in 'MD'} for arm in 'ON'}
    for name, share in changed.items():
        out[name[0]][name[1]][name[3:]] = share
    return out


class ReadingTests(unittest.TestCase):
    def decide(self, difference=.1, interval=(.01, .2), of=None, **unanswered):
        out = {arm: dict(M=0., D=0.) for arm in 'ON'}
        for name, share in unanswered.items():
            out[name[0]][name[1]] = share
        return t.decide(out, dict(difference=difference, interval=list(interval)), of or shares())

    def test_every_bar_and_reading_in_order(self):
        over = math.nextafter(.1, 1)
        cases = [(dict(OM=over), 1), (dict(OD=over), 1), (dict(NM=over), 1), (dict(ND=over), 1),
                 (dict(NM=over, interval=(-.1, 0.)), 1), (dict(OM=.1, OD=.1, NM=.1, ND=.1), 2),
                 (dict(difference=.03), 2), (dict(difference=math.nextafter(.03, 0)), 4),
                 (dict(interval=(0., .2)), 4), (dict(interval=(5e-324, .2)), 2),
                 (dict(difference=.035, interval=(.01, .049)), 2),  # (2) comes before (3)
                 (dict(difference=.02, interval=(.01, .049)), 3), (dict(difference=-.2, interval=(-.4, -.1)), 3),
                 (dict(difference=0., interval=(-.1, .05)), 4),
                 (dict(difference=0., interval=(-.1, math.nextafter(.05, 0))), 3)]
        for kwargs, number in cases:
            with self.subTest(**kwargs):
                self.assertEqual(self.decide(**kwargs), number)

    def test_a_redrawn_move_that_loses_more_than_half_its_share_fails_reading_2(self):
        for arm_reader in ('NM', 'ND'):
            for move in REDRAWN:
                with self.subTest(arm_reader, move=move):
                    name = f'{arm_reader}_{move}'
                    self.assertEqual(self.decide(of=shares(**{name: .1})), 2)  # exactly half
                    less = shares(**{name: math.nextafter(.1, 0)})
                    self.assertEqual(self.decide(of=less), 4)
                    self.assertEqual(self.decide(.035, (.01, .049), of=less), 3)
        self.assertEqual(self.decide(of=shares(NM_report=.9)), 2)  # a move may grow
        self.assertEqual(self.decide(of=shares(OM_report=0., NM_report=0.)), 2)

    def test_not_a_number_meets_no_bar(self):
        for empty in (None, NAN):
            self.assertEqual(self.decide(empty, (empty, empty)), 4)
            self.assertEqual(self.decide(.2, (empty, empty)), 4)
            self.assertEqual(self.decide(empty, (.1, .2)), 4)
            self.assertEqual(self.decide(of=shares(NM_report=empty)), 4)
            self.assertEqual(self.decide(of=shares(OD_conclude=empty)), 4)

    def test_what_each_reading_leads_to(self):
        self.assertEqual(len(t.LEADS_TO), 4)
        self.assertEqual((t.LEADS_TO[0], t.LEADS_TO[3]), ('the planner decides',) * 2)
        self.assertIn('D-023 audit', t.LEADS_TO[1])
        self.assertIn('the wording stays', t.LEADS_TO[2])

    def test_readings_from_planted_labels(self):
        sections = sections_of(*'abcdefghij')
        moves = ('report', 'describe', 'conclude')
        true = lambda arm, r, i, k: moves[(i + k) % 3]

        def differs(bad):
            return lambda arm, r, i, k: moves[(i + k + (arm == bad and r == 'D' and k % 3 == 0)) % 3]

        def emptied(arm, r, i, k):
            """The readers agree in N because neither uses conclude there."""
            return ('report', 'describe')[(i + k) % 2] if arm == 'N' else differs('O')(arm, r, i, k)
        cases = [(lambda arm, r, i, k: None if (arm, r, k) == ('O', 'D', 0) else true(arm, r, i, k), 1),
                 (differs('O'), 2), (true, 3), (differs('N'), 3), (emptied, 4)]
        for label, number in cases:
            with self.subTest(number=number):
                got = t.summarize(sections, planted(sections, label))
                self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))
                self.assertEqual(got['leads_to'], t.LEADS_TO[number - 1])
                json.dumps(got, allow_nan=False)
        self.assertGreater(got['figure']['interval'][0], 0)
        self.assertFalse(got['share_floor']['M']['conclude']['held'])
        self.assertTrue(got['share_floor']['M']['report']['held'])


class BesideTests(unittest.TestCase):
    def setUp(self):
        self.sections = sections_of('b', 'a')

    def summary(self, change):
        """Both readers say report and describe in turn, except where ``change`` names (arm, reader, section, k)."""
        return t.summarize(self.sections, planted(self.sections, lambda *at: change.get(
            at, ('report', 'describe')[at[3] % 2])))

    def test_shares_are_over_what_that_reader_answered_in_that_arm(self):
        got = self.summary({('N', 'M', 0, 0): None, ('N', 'M', 0, 2): 'conclude'})
        self.assertEqual(got['unanswered_share'], dict(O=dict(M=0, D=0), N=dict(M=1 / 12, D=0)))
        self.assertEqual(got['shares']['N']['M']['report'], 4 / 11)
        self.assertEqual(got['shares']['N']['M']['conclude'], 1 / 11)
        self.assertEqual(got['shares']['N']['D']['report'], 6 / 12)  # not over the sentences M answered too
        self.assertEqual(set(got['shares']['O']['D']), {*mw.MOVES, 'other'})
        self.assertEqual(got['share_floor']['M']['report'], dict(O=6 / 12, N=4 / 11, held=True))

    def test_splits_merged_kappa_and_per_move_rest_on_the_main_figures_sentences(self):
        got = self.summary({('N', 'M', 0, 0): None, ('O', 'M', 0, 0): 'describe', ('O', 'M', 0, 2): 'describe',
                            ('O', 'D', 1, 1): 'report', ('O', 'D', 1, 2): 'conclude', ('N', 'D', 1, 2): 'support'})
        beside = got['beside']
        self.assertEqual(beside['splits']['O'], {'describe, report': dict(sentences=2, share=2 / 11),
                                                 'conclude, report': dict(sentences=1, share=1 / 11)})
        self.assertEqual(beside['splits']['N'], {'describe, report': dict(sentences=0, share=0),
                                                 'conclude, report': dict(sentences=0, share=0)})
        self.assertEqual({a: beside['kappa'][a] for a in 'NO'}, got['figure']['kappa'])
        self.assertAlmostEqual(beside['kappa']['O, report and describe as one move'], 0)
        self.assertEqual(beside['per_move']['report']['O'] | dict(kappa=None), dict(M=4, D=5, both=3, kappa=None))

    def test_changed_sentences_per_reader(self):
        got = self.summary({('N', 'M', 0, 0): 'describe', ('N', 'M', 0, 2): 'describe', ('N', 'M', 0, 1): 'conclude',
                            ('N', 'M', 0, 3): None})['beside']['changed']
        self.assertEqual(got['M'], dict(sentences=11, changed=3, leave=dict(describe=1, report=2),
                                        enter=dict(conclude=1, describe=2),
                                        moves={'describe to conclude': 1, 'report to describe': 2}))
        self.assertEqual(got['D'], dict(sentences=12, changed=0, leave={}, enter={}, moves={}))

    def test_the_main_figure_without_each_document_in_turn(self):
        change = {('O', 'M', 0, 0): 'describe', ('O', 'M', 1, 0): 'conclude', ('O', 'M', 1, 2): 'conclude'}
        got = self.summary(change)
        rows = t.rows_of(self.sections, planted(self.sections, lambda *at: change.get(
            at, ('report', 'describe')[at[3] % 2])))
        want = [t.figure([r for r in rows if r['doc'] != doc])['difference'] for doc in 'ab']
        self.assertEqual(got['beside']['without_document'],
                         [dict(document=i, sentences=6, difference=x) for i, x in enumerate(want, 1)])
        self.assertNotEqual(*want)


class FakeReader:
    """Answers every numbered sentence; ``script`` holds replies or errors that come first."""
    def __init__(self, provider, log):
        self.provider, self.log, self.script, self.last_failure_meta = provider, log, [], None

    def __call__(self, prompt, temperature=None):
        self.log.append((self.provider, prompt))
        assert temperature == 0
        self.last_failure_meta = None
        if self.script:
            got = self.script.pop(0)
            if isinstance(got, BaseException):
                self.last_failure_meta = dict(kind='timeout')
                raise got
            return got
        n = len(re.findall(r'^\d+\. SENTENCE: ', prompt, re.M))
        return '\n'.join(f'{i}. {mw.MOVES[(i + len(prompt)) % 8]}' for i in range(1, n + 1))


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files; MV-16's record checks and the views are invented.

    Documents a (7 sections, one of them MV-20's), b (4, two of them SQ-06's, one MV-26's) and c (3), of 12 sentences
    each: a gives five, b one and c three drawn sections, 9 sections and 108 sentences."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv27', self.root/'move_line.json'
        self.sections, self.views = {}, {}
        for doc, n in (('c', 3), ('b', 4), ('a', 7), ('practice', 4)):
            for k in range(n):
                key = (doc, f's{k}')
                text = [f'Kettle {doc} {k} thing {i}.' for i in range(12)]
                self.sections[key] = dict(sentences=[f'{doc}{k}-{i}' for i in range(12)], paragraphs=[0, 1, 2])
                self.views[key] = dict(heading='Glazes', paragraphs=[
                    dict(text=' '.join(f) + ' Unframed.', frame=f) for f in (text[:5], text[5:9], text[9:])])
        paths = {k: self.root/k for k in ('frame.jsonl', 'inventory', 'mv10_freeze')}
        for p in paths.values():
            p.write_text('{}')
        paths['inventory'].write_text(json.dumps(INVENTORY))
        paths['mv10_freeze'].write_text(json.dumps(dict(development=[], main=[], reread=[])))
        self.inventory = paths['inventory']
        prior = dict(development=[['practice', 's1'], ['practice', 's0']], main=[['practice', 's2']],
                     reread=[['practice', 's3']], record_sha256='fixture')
        for name, value in (('zones2-r313', prior),
                            ('sq06-r313', dict(draw=[dict(section=['b', 's1'], neighbour=['b', 's0'])])),
                            ('mv26-r313', dict(drawn=[['b', 's2']]))):
            (self.root/'moves'/name).mkdir(parents=True)
            (self.root/'moves'/name/'freeze.json').write_text(json.dumps(value))
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(mz, '_stage_setup', return_value=(rec, prior, self.sections, paths))
        patch(mt, '_draw', return_value=(dict(sections=14, documents=3, sentences=168), [('a', 's3')]))
        patch(mz, 'section_views', side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        sha = lambda name: mz.ec.sha256(self.root/'moves'/name/'freeze.json')
        patch(t, 'SQ06_SHA256', sha('sq06-r313'))
        patch(t, 'MV26_SHA256', sha('mv26-r313'))
        patch(t, 'MV26_POPULATION', dict(sections=11, documents=3))
        patch(t, 'POPULATION', dict(sections=10, documents=3, drawn=9, sentences=108))
        patch(t, 'JOBS', dict(M=54, D=36))
        self.merged = patch(t.base, 'on_main', return_value=True)
        self.sent, self.readers = [], {}

        def cloud_model(provider, **settings):
            self.readers.setdefault(provider, FakeReader(provider, self.sent)).settings = settings
            return self.readers[provider]
        self.factory = patch(t.engine.tp, 'cloud_model', side_effect=cloud_model)

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_line', opt_in='MV-27 under D-019', confirmed_by='fixture', threshold='test', metric='test',
            confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage):
        return t.run(stage, self.root, self.out, self.root, sleep=lambda _: None)

    def journal(self):
        return [json.loads(x) for x in (self.out/'requests.jsonl').read_text().splitlines()]

    def test_freeze_holds_the_draw_the_orders_and_the_hashes_and_no_text(self):
        frozen = self.prepare()
        self.assertEqual((frozen['row'], frozen['population']), ('MV-27', t.POPULATION))
        self.assertEqual(frozen['first_requests'], 90)
        self.assertEqual(frozen['jobs'], dict(smoke_M=1, smoke_D=1, M=54, D=36))
        self.assertEqual(frozen['seeds'], dict(draw=27001, order=27002, interval=27003))
        self.assertEqual((frozen['caps'], frozen['smoke_caps'], frozen['attempts'], frozen['draws']),
                         (dict(cloud=1400), dict(cloud=4), 3, 2000))
        self.assertEqual(frozen['bars'], dict(unanswered=.10, gain=.03, share_floor=.5, ruled_out=.05))
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        for name in ('move_segments.py', 'moves_targets.py', 'moves_zones.py', 'moves_inventory.py',
                     'trial_provider.py'):
            self.assertIn(name, frozen['reused_sha256'])
        self.assertEqual(frozen['inputs_sha256']['mv26_freeze'], t.MV26_SHA256)
        self.assertEqual(set(frozen['prompts_sha256']), set(frozen['jobs']))
        self.assertEqual(set(frozen['cloud']), {'minimax', 'deepseek'})
        left = {'a': [('a', f's{i}') for i in (0, 1, 2, 4, 5, 6)], 'b': [('b', 's3')],
                'c': [('c', f's{i}') for i in range(3)]}
        self.assertEqual([tuple(s['section']) for s in frozen['sections']], t.draw(left))
        text = (self.out/'freeze.json').read_text()
        for word in ('Kettle', 'Glazes', 'thing'):
            self.assertNotIn(word, text)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.factory.assert_not_called()

    def test_freeze_stops_on_other_counts_other_files_or_too_many_requests(self):
        for name, value, why in (('POPULATION', dict(t.POPULATION, sentences=109), 'population'),
                                 ('MV26_POPULATION', dict(sections=12, documents=3), 'MV-26'),
                                 ('JOBS', dict(M=54, D=35), 'request'), ('STOP_REQUESTS', 89, 'pass 89'),
                                 ('SQ06_SHA256', 'x', 'SQ-06'), ('MV26_SHA256', 'x', 'MV-26')):
            with self.subTest(name), mock.patch.object(t, name, value), self.assertRaisesRegex(SystemExit, why):
                t.freeze(self.root, self.out)
        self.assertEqual(t.STOP_REQUESTS, 1100)
        self.assertFalse(self.out.exists())

    def test_a_section_whose_view_lost_a_sentence_stops_the_freeze(self):
        self.views['a', 's0']['paragraphs'][0]['frame'].pop()
        with self.assertRaisesRegex(SystemExit, 'number of sentences'):
            t.freeze(self.root, self.out)

    def test_jobs_queue_each_section_in_its_own_order_of_arms_the_same_for_both_readers(self):
        self.prepare()
        plan = t._build(self.root)
        rng, want = np.random.default_rng(27002), []
        for s in plan.snapshot['sections']:
            order = [('O', 'N')[i] for i in rng.permutation(2)]
            self.assertEqual(s['order'], order)
            want += [(tuple(s['section']), arm) for arm in order]
        self.assertEqual(len({tuple(s['order']) for s in plan.snapshot['sections']}), 2)
        rendered = dict(O=mi.render_inventory(INVENTORY), N=mi.render_inventory(t.redrawn(INVENTORY)))
        for reader, width in (('M', 5), ('D', 10)):
            self.assertEqual(list(dict.fromkeys((j.section, j.arm) for j in plan.jobs[reader])), want)
            for key, arm in want:
                jobs = [j for j in plan.jobs[reader] if (j.section, j.arm) == (key, arm)]
                self.assertEqual([j.chunk for j in jobs], mz.chunks(12, width))
                for j in jobs:  # MV-20's prompt, whole
                    self.assertEqual(j.prompt, mt._prompt(self.views[key], j.chunk, rendered[arm], reader))

    def test_request_stages_and_read_refuse_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in ('smoke', 'cloud', 'read'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_line'):
                self.stage(stage)
            for wrong in (dict(opt_in='x'), dict(freeze_sha256='x'), dict(module_sha256='x')):
                self.confirm(**wrong)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.assert_called_with(self.record)
            self.merged.return_value = True
            changed = {7: 'Is it new? Then report.'}
            with mock.patch.dict(t.STEPS, changed), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.factory.assert_not_called()
        self.assertFalse((self.out/'requests.jsonl').exists())

    def test_smoke_is_the_first_chunk_of_n_per_reader_and_the_pass_waits_for_it(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('cloud')
        self.assertFalse(self.sent)
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual([p for p, _ in self.sent], ['minimax', 'deepseek'])
        for (_, prompt), n in zip(self.sent, (5, 10), strict=True):
            self.assertIn('1. SENTENCE: Kettle practice 1 thing 0.\n2. SENTENCE', prompt)
            self.assertEqual(len(re.findall('SENTENCE: ', prompt)), n)
            self.assertIn(ROW['report'][0], prompt)

    def test_one_pass_sends_every_job_once_minimax_first_and_reads_once(self):
        self.prepare()
        for stage in ('smoke', 'smoke', 'cloud', 'cloud'):
            self.assertTrue(self.stage(stage)['complete'])
        self.assertEqual([p for p, _ in self.sent], ['minimax', 'deepseek'] + ['minimax'] * 54 + ['deepseek'] * 36)
        for provider, reader in self.readers.items():
            self.assertEqual(reader.settings, mz.SETTINGS_2[provider])
        got = self.stage('read')
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        self.assertEqual((got['row'], got['freeze_sha256']), ('MV-27', mz.ec.sha256(self.out/'freeze.json')))
        self.assertEqual(got['counts']['M'], dict(requests=54, attempts=54, failed_jobs=0, length_cuts=0))
        self.assertEqual((got['figure']['sentences'], got['figure']['documents']), (108, 3))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_every_label_lands_on_its_arm_reader_section_and_sentence(self):
        self.prepare()
        self.stage('smoke')
        new = ROW['report'][0]

        def label(provider, arm, doc, k, i):
            return mw.MOVES[(3 * (provider == 'minimax') + 5 * (arm == 'N') + ord(doc) + int(k) + int(i)) % 8]

        def answer(reader, prompt, temperature=None):
            arm = 'N' if new in prompt else 'O'
            asked = re.findall(r'^(\d+)\. SENTENCE: Kettle (\w+) (\d+) thing (\d+)\.$', prompt, re.M)
            return '\n'.join(f'{n}: {label(reader.provider, arm, doc, k, i)}' for n, doc, k, i in asked)
        with mock.patch.object(FakeReader, '__call__', answer), \
                mock.patch.object(t.base, 'summarize', side_effect=t.base.summarize) as read:
            self.stage('cloud')
            self.stage('read')
        sections, labels = read.call_args.args
        for arm in 'ON':
            for r, provider in (('M', 'minimax'), ('D', 'deepseek')):
                self.assertEqual(labels[arm][r], [[label(provider, arm, s['section'][0], s['section'][1][1:], i)
                                                   for i in range(12)] for s in sections])

    def test_a_job_without_a_readable_answer_in_three_attempts_leaves_its_sentences_unanswered(self):
        self.prepare()
        self.stage('smoke')
        self.readers['minimax'].script = ['no', '1. report', '9. report']
        self.assertTrue(self.stage('cloud')['complete'])
        first = [e for e in self.journal() if (e['arm'], e['job']) == ('M', 0)]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(set(first[-1]['labels']), {None})
        got = self.stage('read')
        arm = t._build(self.root).jobs['M'][0].arm
        self.assertEqual(got['unanswered_share'][arm]['M'], 5 / 108)
        self.assertEqual(got['figure']['sentences'], 103)

    def test_reply_shapes(self):
        self.prepare()
        self.stage('smoke')
        lines = lambda numbers, form='{}. report': '\n'.join(form.format(i) for i in numbers)
        good = [lines(range(1, 6)), lines(range(1, 6), '[{}] Report'), lines(range(1, 6), '{}: **report**'),
                'The moves:\n\n' + lines(range(1, 6), '{}) report') + '\n\nDone.']
        bad = [lines(range(1, 7)), lines(range(6)), lines(range(1, 5)), lines([1, 2, 3, 4, 5, 5]),
               lines(range(1, 6), '{}. assert'), '']
        for reply in good:
            self.assertEqual(t.engine.mz.parse_labels(reply, 5, mw.MOVES), ['report'] * 5)
        for reply in bad:
            self.assertIn(None, t.engine.mz.parse_labels(reply, 5, mw.MOVES))
        self.readers['minimax'].script = [bad[0], bad[1], good[3]]  # numbered on past the sentences, then a line 0
        self.assertTrue(self.stage('cloud')['complete'])
        first = [e for e in self.journal() if (e['arm'], e['job']) == ('M', 0)]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(first[-1]['labels'], ['report'] * 5)

    def test_resumption_sends_no_finished_job_again(self):
        self.prepare()
        self.stage('smoke')
        self.readers['minimax'].script = ['\n'.join(f'{i}. report' for i in range(1, 6))] + [
            tp.TrialProviderError('lost')] * 3
        stop = self.stage('cloud')
        self.assertFalse(stop['complete'])
        self.assertIn('waiting', stop['stop'])
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        done = {(e['arm'], e['job']) for e in self.journal() if e['event'] == 'outcome'}
        at = len(self.journal())
        self.assertTrue(self.stage('cloud')['complete'])
        later = [(e['arm'], e['job']) for e in self.journal()[at:] if e['event'] == 'sent']
        self.assertEqual(len(later), len(set(later)))
        self.assertFalse(done & set(later))
        self.assertEqual(len(done | set(later)), 92)

    def test_a_reached_cap_smoke_included_decides_no_reading(self):
        with mock.patch.dict(t.CAPS, cloud=10):
            self.prepare()
            self.stage('smoke')
            for _ in range(2):
                got = self.stage('cloud')
                self.assertEqual((got['complete'], len(self.sent)), (False, 10))
                self.assertIn('cloud cap; planner decision', got['stop'])
            with self.assertRaisesRegex(SystemExit, 'no outcome'):
                self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_smoke_ceiling_is_four_requests(self):
        self.prepare()
        self.factory.side_effect = None
        self.factory.return_value = mock.Mock(side_effect=KeyboardInterrupt, last_failure_meta=None)
        for _ in range(4):
            with self.assertRaises(KeyboardInterrupt):
                self.stage('smoke')
        self.assertIn('smoke ceiling of 4', self.stage('smoke')['stop'])
        self.assertEqual(self.factory.return_value.call_count, 4)

    def test_a_missing_credential_refuses_before_anything_is_sent(self):
        self.prepare()
        self.factory.side_effect = tp.TrialProviderError('missing credential: set X')
        with self.assertRaisesRegex(SystemExit, 'refused: missing credential'):
            self.stage('smoke')
        self.assertFalse((self.out/'requests.jsonl').read_text())


class ModuleTests(unittest.TestCase):
    def test_mv26_and_mv20_keep_their_own_settings(self):
        self.assertEqual((ms.GATE, ms.SEEDS['interval'], ms.CAPS, ms.ARMS),
                         ('move_segments', 26004, dict(cloud=1200), ('S', 'W', 'R')))
        self.assertEqual((ms.engine.GATE, ms.engine.CAPS, ms.engine.SMOKE_CAPS),
                         ('move_segments', dict(cloud=1200), dict(cloud=6)))
        self.assertEqual((mt.GATE, mt.CAPS['cloud']), ('moves_targets', 600))
        self.assertEqual((t.engine.GATE, t.engine.CAPS, t.engine.SMOKE_CAPS),
                         ('move_line', dict(cloud=1400), dict(cloud=4)))

    def test_command_line(self):
        with mock.patch.object(t, 'run', return_value=dict(complete=False, stop='cloud cap')) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(t.main(['cloud']), 2)
            run.assert_called_once_with('cloud')
        sections = sections_of('a', 'b')
        result = t.summarize(sections, planted(sections, lambda arm, r, i, k: ('report', 'describe')[k % 2]))
        with mock.patch.object(t, 'run', return_value=result), contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(t.main(['read']), 0)
        shown = json.loads(shown.getvalue())
        self.assertEqual(shown['figure'], result['figure'])  # reading (3) is never given without its figure
        self.assertIn('audit', shown['order'])
        for stage in ([], ['label']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(stage)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_and_the_rule(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'PR #', 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertIn('D-019', record['opt_in'])
        for reading in t.READINGS:
            self.assertIn(reading, record['threshold'])
        self.assertEqual((record['caps'], record['seeds'], record['draws']), (t.CAPS, t.SEEDS, t.DRAWS))
        self.assertEqual(record['prompt']['template'], mz.PROMPT_MOVE)

    def test_both_inventories_stand_in_full_in_the_record(self):
        shown = preregistration.require_confirmed(t.GATE)['prompt']['inventories']
        old, new = (shown[arm].split('\n') for arm in 'ON')
        changed = [n for o, n in zip(old, new, strict=True) if o != n]
        self.assertEqual(changed, [f'- {m}: {ROW[m][0]} Not: {ROW[m][1]}' for m in mw.MOVES if m in REDRAWN]
                         + [f'{i}. {text}' for i, text in ROW_STEPS.items()])


if __name__ == '__main__':
    unittest.main()
