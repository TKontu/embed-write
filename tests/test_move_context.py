"""MV-35 on invented sections, planted labels and a loopback reader; no request leaves this machine."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_context as t
from experiments import move_local as tl
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp
from tests.test_zone_reader_local import FakeServer, models, running, running_many

NAN = float('nan')
GLIMMER = 'c0.muse-glimmer'
MOVES = ('report', 'describe', 'conclude')
READERS = 'SPIMD'
INVENTORY = dict(moves=[dict(name=m, definition=f'Old {m}.', **{'not': f'Not {m}.'}) for m in mw.MOVES],
                 other='Anything else.', procedure=['Is it so? Then report.'])
PLACES = ('alone', 'first', 'inner', 'last')


def steady(r, i, k):
    return MOVES[(i + k) % 3]


def off(readers, every, documents=None):
    """Those readers give another move to every ``every``-th sentence, in all documents or the named ones."""
    return lambda r, i, k: MOVES[(i + k + (r in readers and k % every == 0
                                           and (documents is None or i in documents))) % 3]


def rows_of(sizes, label):
    """Invented rows: ``sizes`` holds (document, sentences), one section each; ``label(reader, i, k)`` the labels."""
    return [dict(section=(doc, f's{i}'), doc=doc, pos=k, place=PLACES[k % 4], **{r: label(r, i, k) for r in READERS})
            for i, (doc, n) in enumerate(sizes) for k in range(n)]


class FigureTests(unittest.TestCase):
    sizes = [('z', 7), ('a', 12), ('m', 9), ('a', 4)]

    def noisy(self, r, i, k):
        moved = (r == 'S' and k % 4 == 0) + (r == 'P' and k % 5 == 1) + (r == 'I' and i * k % 3 == 1) \
            + (r == 'M' and k % 6 == 2) + (r == 'D' and k % 7 == 3)
        return MOVES[(i + k + moved) % 3]

    def test_one_matrix_of_whole_documents_for_both_losses_on_sentences_all_five_answered(self):
        rows = rows_of(self.sizes, self.noisy)
        for at, r in zip((0, 8, 15, 20, 25), READERS):
            rows[at][r] = None
        got = t.figures(rows)
        use = [r for r in rows if all(r[x] for x in READERS)]
        self.assertEqual(len(use), len(rows) - 5)

        def loss(drawn, x):
            k = lambda a, b: mi.kappa([r[a] for r in drawn], [r[b] for r in drawn])
            return (k(x, 'M') + k(x, 'D')) / 2 - (k('S', 'M') + k('S', 'D')) / 2
        samples = dict(P=[], I=[])
        for one in np.random.default_rng(35002).integers(0, 3, size=(2000, 3)):
            # A document drawn twice stands in the resample twice, with every one of its sentences.
            drawn = [r for j in one for r in use if r['doc'] == 'amz'[j]]
            for x, values in samples.items():
                values.append(loss(drawn, x))
        self.assertEqual((got['sentences'], got['documents']), (len(use), 3))
        for x, values in samples.items():
            np.testing.assert_allclose(got[f'D({x})']['interval'], np.quantile(values, [.025, .975]), atol=1e-12)
            self.assertAlmostEqual(got[f'D({x})']['figure'], loss(use, x), 12)
            self.assertEqual(got[f'D({x})']['left_out'], 0)
            self.assertNotEqual(got[f'D({x})']['figure'], 0)
        self.assertAlmostEqual(got['kappa(P, M)']['figure'], mi.kappa([r['P'] for r in use], [r['M'] for r in use]))

    def test_a_resample_that_is_not_a_number_is_left_out_and_counted(self):
        rows = rows_of([('a', 6), ('b', 4)], lambda r, i, k: 'report' if i else steady(r, i, k))
        only_b = int((np.random.default_rng(35002).integers(0, 2, size=(2000, 2)) == 1).all(axis=1).sum())
        got = t.figures(rows)
        self.assertGreater(only_b, 0)
        self.assertEqual([got[f'D({x})']['left_out'] for x in 'PI'], [only_b] * 2)
        self.assertEqual(t.figures([])['D(P)'], dict(figure=None, interval=[None, None], left_out=2000))


def figs(p=(-.02, .02), i=(-.02, .02), points=(0., 0.)):
    return {'D(P)': dict(figure=points[0], interval=list(p)), 'D(I)': dict(figure=points[1], interval=list(i))}


class ReadingTests(unittest.TestCase):
    def test_every_bar_and_reading_in_order(self):
        above, below = (lambda x: math.nextafter(x, 9)), (lambda x: math.nextafter(x, -9))
        low, wide = (-.2, below(-.05)), (-.05, .02)
        both, much = dict(P=.1, I=.1), above(.1)
        cases = [(dict(P=much, I=much), figs(), 1), (dict(P=much, I=much), figs(p=low, i=low), 1),
                 (both, figs(), 2), (dict(P=much, I=.1), figs(), 2), (both, figs(i=(above(-.05), .1), p=low), 2),
                 (both, figs(i=wide), 3), (dict(P=.1, I=much), figs(), 3), (both, figs(i=low), 3),
                 (both, figs(p=low, i=wide), 4), (both, figs(p=low, i=low), 4),
                 (dict(P=.1, I=much), figs(p=low), 4),
                 (both, figs(p=wide, i=wide), 5), (both, figs(p=(-.2, -.05), i=wide), 5),
                 (dict(P=much, I=.1), figs(i=wide), 5)]
        for unanswered, figures, number in cases:
            with self.subTest(unanswered=unanswered, figures=figures):
                self.assertEqual(t.decide(unanswered, figures), number)

    def test_not_a_number_meets_no_bar(self):
        none = dict(P=0, I=0)
        for x in (None, NAN):
            self.assertEqual(t.decide(none, figs((x, x), (x, x), (x, x))), 5)
            self.assertEqual(t.decide(none, figs(i=(x, x))), 3)
            self.assertEqual(t.decide(none, figs(points=(0., x))), 3)
            self.assertEqual(t.decide(none, figs(p=(-.4, -.3), i=(-.4, -.3), points=(x, 0.))), 5)

    def test_readings_from_planted_labels_in_the_rows_words(self):
        sizes = [(d, 12) for d in 'abcdefghij']
        cases = [(lambda r, i, k: None if r in 'PI' and k < 2 else steady(r, i, k), 1), (steady, 2),
                 (off('SPI', 3), 2),  # the loss is against the section, not against the cloud readers
                 (off('I', 3), 3), (lambda r, i, k: None if r == 'I' and k < 2 else steady(r, i, k), 3),
                 (off('PI', 3), 4), (off('PI', 2, documents=(4,)), 5)]
        for label, number in cases:
            got = t.summarize(rows_of(sizes, label), {}, {})
            with self.subTest(number=number):
                self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))
                self.assertEqual(got['leads_to'], t.LEADS_TO[number - 1])
                self.assertEqual(got['qualifier'], 'against two cloud language models that saw the whole section, 40 '
                                                   'sections of 40 documents, no expert or operator judgment')
                json.dumps(got, allow_nan=False)
        self.assertEqual(t.READINGS, (
            'the local reader does not answer steadily with less context', 'the sentence alone is enough',
            'the paragraph is enough; the sentence alone is not shown to be', 'the reader needs the section',
            'cannot tell at this size'))

    def test_an_arms_unanswered_share_is_over_every_sentence(self):
        gone = {('P', 0, 0), ('I', 0, 1), ('I', 1, 2), ('S', 0, 3), ('S', 0, 4), ('S', 0, 5)}
        rows = rows_of([('a', 10), ('b', 10)], lambda r, i, k: None if (r, i, k) in gone else steady(r, i, k))
        got = t.summarize(rows, {}, {})
        self.assertEqual(got['unanswered_share'], dict(S=3 / 20, P=1 / 20, I=2 / 20))
        self.assertEqual(got['figures']['sentences'], 14)


class BesideTests(unittest.TestCase):
    sizes = [('b', 8), ('a', 8), ('c', 8)]

    def test_changed_sentences_and_kappa_with_the_section_beside_the_readers_own_noise(self):
        rows = rows_of(self.sizes, off('P', 4))
        rows[0]['M'] = None  # the cloud readers have no part in this
        rows[1]['P'] = rows[2]['S'] = None
        noise = dict(changed=.055, sentences=434)
        got = t.summarize(rows, {}, noise)['beside']['against the section']
        use = [r for r in rows if r['P'] and r['S']]
        self.assertEqual(got['P']['sentences'], 22)
        self.assertEqual(got['P']['changed']['figure'], sum(r['P'] != r['S'] for r in use) / 22)
        self.assertAlmostEqual(got['P']['kappa(P, S)']['figure'], mi.kappa([r['P'] for r in use],
                                                                           [r['S'] for r in use]))
        self.assertEqual(got['I']['changed']['figure'], 0)
        self.assertEqual(got["the reader's own changed moves between MV-32's two passes"], noise)

    def test_losses_by_place_in_the_paragraph_and_per_move(self):
        rows = rows_of(self.sizes, off('P', 4))  # every sentence of place 'alone' changes in P, no other does
        got = t.summarize(rows, {}, {})['beside']
        self.assertEqual(list(got['by place']), list(PLACES))
        self.assertLess(got['by place']['alone']['D(P)']['figure'], 0)
        for place in PLACES[1:]:
            self.assertEqual(got['by place'][place]['D(P)']['figure'], 0)
            self.assertEqual(got['by place'][place]['sentences'], 6)
        self.assertEqual(set(got['per move']), {*mw.MOVES, mi.OTHER})
        one = got['per move']['report']
        self.assertEqual(one['kappa(P, M)'], mi.move_kappa([r['P'] for r in rows], [r['M'] for r in rows], 'report'))
        self.assertAlmostEqual(one['D(P)'], (one['kappa(P, M)'] + one['kappa(P, D)']) / 2 - 1)
        self.assertEqual(one['share P'], sum(r['P'] == 'report' for r in rows) / 24)
        self.assertIsNone(got['per move']['qualify']['D(P)'])

    def test_seconds_by_the_journals_stamps_first_requests_of_a_section_apart(self):
        jobs = [mt.Job('a', (0, 5), ''), mt.Job('a', (5, 8), ''), mt.Job('b', (0, 2), '')]
        at = lambda s: f'2026-12-12T08:00:{s:02d}+0000'
        line = lambda event, job, s, attempt=1, arm='P', **f: dict(event=event, arm=arm, job=job, attempt=attempt,
                                                                   at=at(s), **f)
        log = [line('sent', 0, 0), line('attempt', 0, 3, seconds=2.5), line('sent', 0, 3, 2),
               line('outcome', 0, 4, 2, seconds=1.5), line('sent', 2, 4, arm='I'), line('outcome', 2, 40, arm='I'),
               line('sent', 1, 4), line('sent', 1, 20), line('outcome', 1, 21, seconds=.5),
               line('sent', 2, 21), line('outcome', 2, 22, seconds=1.)]
        got = t.timing(log, 'P', jobs)
        self.assertEqual((got['all']['replies'], got['first']['replies'], got['later']['replies']), (4, 2, 2))
        self.assertEqual((got['all']['per_request'], got['first']['per_request'], got['later']['per_request']),
                         (1.5, 2., 1.))
        self.assertEqual((got['all']['per_sentence'], got['all']['sentences']), (.6, 10))
        self.assertEqual(got['all']['clock_per_request'], 5.5 / 4)
        without = t.timing([{k: v for k, v in e.items() if k != 'seconds'} for e in log], 'P', jobs)
        self.assertIsNone(without['all']['clock_per_request'])  # MV-20's journal holds stamps only
        self.assertIsNone(t.timing([], 'P', jobs)['all']['per_request'])


class PromptTests(unittest.TestCase):
    view = dict(heading='Glazes  and\nkilns', paragraphs=[
        dict(text='Alpha one.  Alpha two. Alpha unframed.', frame=['Alpha one.', 'Alpha two.']),
        dict(text='Beta context.', frame=[]),
        dict(text='Gamma one. Gamma runs', frame=['Gamma one.', 'Gamma runs on.']),
        dict(text='on. Delta one.', frame=['Delta one.'])])

    def test_arm_p_is_mv20s_prompt_with_the_context_cut_to_the_heading_and_one_paragraph(self):
        whole = mt._prompt(self.view, (2, 4), 'INV', 'L')
        got = t.paragraph_prompt(self.view, 2, (0, 2), 'INV')
        head, tail = whole.split('Heading: ')[0], whole[whole.index('\n\nSentences to label:'):]
        self.assertEqual(got, head + 'Heading: Glazes and kilns\n\nGamma one. Gamma runs' + tail)
        for text in ('Alpha', 'Beta', 'Delta'):
            self.assertIn(text, whole)
            self.assertNotIn(text, got)

    def test_a_sentence_over_a_paragraph_break_stays_whole_among_the_items_and_is_counted(self):
        got = t.paragraph_prompt(self.view, 2, (1, 2), 'INV')
        self.assertTrue(got.endswith('Gamma one. Gamma runs\n\nSentences to label:\n1. SENTENCE: Gamma runs on.\n'))
        self.assertEqual(t.over_a_break(self.view), 1)

    def test_arm_i_is_the_same_prompt_with_nothing_above_the_list_but_the_instructions(self):
        whole = mt._prompt(self.view, (2, 3), 'INV', 'L')
        got = t.sentence_prompt('Gamma  one.', 'INV')
        self.assertEqual(got, whole.split('Heading: ')[0] + 'Sentences to label:\n1. SENTENCE: Gamma one.\n')
        for text in ('Glazes', 'Alpha', 'Beta', 'Delta', 'runs', 'Heading: '):
            self.assertNotIn(text, got)


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files, against a loopback endpoint. MV-20's plan, journal and
    digests, MV-32's results and MV-16's record checks are invented: four sections of 12 sentences in paragraphs of
    7, 1 and 4, so 16 requests for arm P and 48 for arm I."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv35', self.root/'move_context.json'
        self.mv20, self.mv32 = self.root/'moves/mv20-r313', self.root/'moves/mv32-r313'
        self.mv20.mkdir(parents=True)
        self.mv32.mkdir()
        self.keys = [('b', 's1'), ('a', 's0'), ('d', 's0'), ('c', 's2')]
        self.smoke_key = ('practice', 's0')
        self.views = {}
        for doc, k in [*self.keys, self.smoke_key]:
            s = [f'Kettle {doc} {k[1:]} thing {i}.' for i in range(12)]
            paragraphs = [dict(text=' '.join(f) + f' Unframed{j}.', frame=f)
                          for j, f in enumerate((s[:7], s[7:8], s[8:]))]
            paragraphs.insert(1, dict(text='Plain Context9.', frame=[]))
            self.views[doc, k] = dict(heading='Glazes', paragraphs=paragraphs)
        inventory = self.root/'inventory'
        inventory.write_text(json.dumps(INVENTORY))
        self.rendered = mi.render_inventory(INVENTORY)
        jobs = {r: [mt.Job(key, c, mt._prompt(self.views[key], c, self.rendered, r)) for key in self.keys
                    for c in mz.chunks(12, width)] for r, width in (('L', 5), ('M', 5), ('D', 10), ('C', 5))}
        rows = [dict(section=key, doc=f'hash-{9 - i}', sid=f'{key}-{k}', pos=k, repeated=False, mv09=False)
                for i, key in enumerate(self.keys) for k in range(12)]
        self.plan = mt.Plan(dict(row='MV-20', reused_sha256={'invented.py': 'x'}, inputs_sha256={'invented': 'x'},
                                 main=list(map(list, self.keys)), sentences=48), jobs, rows, list(mw.MOVES), {})
        self.store()
        self.store_mv32(2)
        patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        patch(t, 'MV20_SHA256', {name: mz.ec.sha256(self.mv20/name) for name in t.MV20_SHA256})
        patch(t, 'MV32_SHA256', {'results.json': mz.ec.sha256(self.mv32/'results.json')})
        patch(t, 'POPULATION', dict(sections=4, documents=4, sentences=48, paragraphs=12, of_one_sentence=4))
        patch(t, 'JOBS', dict(P=16, I=48))
        patch(mt, '_build', side_effect=lambda root: mt.Plan(
            self.plan.snapshot, self.plan.jobs, [dict(r) for r in self.plan.rows], self.plan.names, {}))
        patch(mz, '_stage_setup', side_effect=lambda *a: (
            {}, dict(development=[list(self.smoke_key)]), {}, dict(inventory=inventory)))
        patch(mz, 'section_views', side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        self.merged = patch(t.tl.ml.ms, 'on_main', return_value=True)
        self.cloud = patch(tp, 'cloud_model', side_effect=AssertionError('a cloud transport was asked for'))
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='lease-1'))
        self.server = self.enterContext(FakeServer())
        patch(mt, 'BASE', self.server.base)
        self.server.route('GET', '/v1/models', models(mt.ALIAS, GLIMMER))
        self.server.route('GET', '/running', running(mt.ALIAS))
        self.script = []
        self.server.route('POST', '/v1/chat/completions', self.answer)

    def store(self, kappa=None):
        """MV-20's three files, with the kappas its labels give."""
        (self.mv20/'freeze.json').write_text(json.dumps(self.plan.snapshot))
        digest, labels = mz.ec.sha256(self.mv20/'freeze.json'), {}
        with (self.mv20/'requests.jsonl').open('w') as fh:
            for r, jobs in self.plan.jobs.items():
                for i, job in enumerate(jobs):
                    got = [self.label(r, job.section, k) for k in range(*job.chunk)]
                    labels.setdefault(r, []).extend(got)
                    for event, at in (('sent', 10), ('outcome', 12)):
                        line = dict(event=event, arm=r, job=i, attempt=1, freeze_sha256=digest,
                                    at=f'2026-12-12T08:00:{at}+0000')
                        fh.write(json.dumps(line | (dict(labels=got) if event == 'outcome' else {})) + '\n')
        pairs = {p: dict(all=dict(kappa=kappa or mi.kappa(labels[p[0]], labels[p[1]]))) for p in ('LM', 'LD', 'MD')}
        (self.mv20/'results.json').write_text(json.dumps(dict(pairs=pairs)))

    def store_mv32(self, number):
        got = dict(all=dict(sentences=434, same_move=dict(figure=.945, interval=[.91, .98], left_out=0)))
        (self.mv32/'results.json').write_text(json.dumps(dict(number=number, beside=dict(reread=got))))

    @staticmethod
    def label(r, key, k):
        """One move per sentence; the local reader (L, and the fake endpoint) differs from M at 3, D from M at 7."""
        return MOVES[(ord(key[0][0]) + int(key[1][1:]) + k + (r == 'D' and k == 7) + (r == 'L' and k == 3)) % 3]

    def asked(self, req):
        return re.findall(r'^(\d+)\. SENTENCE: Kettle (\w+) (\d+) thing (\d+)\.$',
                          req['body']['messages'][0]['content'], re.M)

    def answer(self, srv, req):
        if self.script:
            got = self.script.pop(0)
            if isinstance(got, int):
                return got, {}, {}
        else:
            got = '\n'.join(f'{n}: {self.label("L", (doc, "s" + s), int(k))}' for n, doc, s, k in self.asked(req))
        return 200, {'choices': [{'message': {'content': got}, 'finish_reason': 'stop'}]}, {}

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_context', alias=mt.ALIAS, opt_in='MV-35 under D-085', confirmed_by='fixture', threshold='test',
            metric='test', confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage):
        return t.run(stage, self.root, self.out, self.root)

    def journal(self, *arms):
        path = self.out/'requests.jsonl'
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if not arms or r['arm'] in arms]

    def sent(self):
        return [(e['arm'], e['job']) for e in self.journal() if e['event'] == 'sent']

    # --- freeze

    def test_freeze_holds_the_plan_and_no_text_and_sends_nothing(self):
        frozen = self.prepare()
        self.assertEqual((frozen['row'], frozen['population']), ('MV-35', t.POPULATION))
        self.assertEqual((frozen['jobs'], frozen['first_requests']), (dict(smoke_P=1, smoke_I=1, P=16, I=48), 64))
        self.assertEqual((frozen['cap'], frozen['smoke_cap'], frozen['attempts'], frozen['draws'], frozen['seeds']),
                         (1900, 2, 3, 2000, dict(order=35001, interval=35002)))
        self.assertEqual(frozen['bars'], dict(unanswered=.10, loss=-.05))
        self.assertEqual((frozen['mv20_sha256'], frozen['mv32_sha256']), (t.MV20_SHA256, t.MV32_SHA256))
        self.assertEqual(frozen['local'], dict(base=self.server.base, alias='c0.qwen4-35b-a3b-iq4', timeout=900,
                                               max_tokens=16384, temperature=0, presence_penalty=0))
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        self.assertLessEqual({'move_local.py', 'moves_targets.py', 'move_segments.py'}, set(frozen['reused_sha256']))
        rng = np.random.default_rng(35001)
        self.assertEqual([s['order'] for s in frozen['sections']], [['PI'[i] for i in rng.permutation(2)]
                                                                   for _ in self.keys])
        self.assertEqual([tuple(s['section']) for s in frozen['sections']], self.keys)
        for word in ('Kettle', 'Glazes', 'thing', 'Unframed'):
            self.assertNotIn(word, (self.out/'freeze.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.assertFalse(self.server.srv.requests)
        self.cloud.assert_not_called()

    def test_freeze_stops_on_another_count(self):
        for name, value in (('POPULATION', t.POPULATION | dict(sentences=49)),
                            ('POPULATION', t.POPULATION | dict(paragraphs=13)),
                            ('POPULATION', t.POPULATION | dict(of_one_sentence=3)),
                            ('JOBS', dict(P=17, I=48)), ('JOBS', dict(P=16, I=47))):
            with self.subTest(name, **value), mock.patch.object(t, name, value), \
                    self.assertRaisesRegex(SystemExit, 'counts'):
                t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_freeze_stops_on_another_digest_or_another_plan_or_labels_that_do_not_replay(self):
        for path in (*(self.mv20/n for n in ('freeze.json', 'requests.jsonl', 'results.json')),
                     self.mv32/'results.json'):
            before = path.read_bytes()
            path.write_bytes(before + b'\n')
            with self.subTest(path.name), self.assertRaisesRegex(SystemExit, f'MV-(20|32) {path.name}'):
                t.freeze(self.root, self.out)
            path.write_bytes(before)
        with mock.patch.object(self.plan, 'snapshot', self.plan.snapshot | dict(row='changed')), \
                self.assertRaisesRegex(SystemExit, 'MV-20 freeze'):
            t.freeze(self.root, self.out)
        self.store(kappa=.5)
        with mock.patch.object(t, 'MV20_SHA256', {n: mz.ec.sha256(self.mv20/n) for n in t.MV20_SHA256}), \
                self.assertRaisesRegex(SystemExit, 'replayed'):
            t.freeze(self.root, self.out)

    def test_freeze_stops_if_mv32_took_the_reader_away(self):
        for number in (1, 3):
            self.store_mv32(number)
            with mock.patch.object(t, 'MV32_SHA256', {'results.json': mz.ec.sha256(self.mv32/'results.json')}), \
                    self.assertRaisesRegex(SystemExit, 'MV-32'):
                t.freeze(self.root, self.out)

    # --- refusals

    def test_every_stage_refuses_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in ('smoke', 'local', 'read'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_context'):
                self.stage(stage)
            for wrong in (dict(opt_in='x'), dict(alias='c0.other'), dict(freeze_sha256='x'), dict(module_sha256='x'),
                          dict(confirmed_by='')):
                self.confirm(**wrong)
                with self.subTest(stage, **wrong), self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            self.merged.return_value = False
            with self.assertRaisesRegex(SystemExit, 'not merged'):
                self.stage(stage)
            self.merged.assert_called_with(self.record)
            self.merged.return_value = True
            with mock.patch.object(t, 'DRAWS', 10), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.assertFalse(self.server.srv.requests)
        self.assertFalse((self.out/'requests.jsonl').exists())

    def test_requests_need_a_lease(self):
        self.prepare()
        with mock.patch.dict(os.environ, GQ_LEASE=' '):
            for stage in ('smoke', 'local'):
                with self.assertRaisesRegex(SystemExit, 'lease'):
                    self.stage(stage)
        self.assertFalse(self.server.srv.requests)

    def test_the_card_rule_is_mv32s(self):
        self.prepare()
        for held in ([('c0.gemma-26b', 'ready')], [(GLIMMER, 'starting')], [('both-cards', 'ready')]):
            self.server.route('GET', '/running', running_many(*held))
            with self.subTest(held=held), self.assertRaisesRegex(SystemExit, '^waiting'):
                self.stage('smoke')
        self.assertFalse(self.server.chats)
        self.assertFalse(self.sent())
        self.server.route('GET', '/running', running_many((GLIMMER, 'ready'), ('c2.qwen3.8-27b-hq', 'ready')))
        with mock.patch.object(tl, '_card', side_effect=tl._card) as card:
            self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual(card.call_count, 2)

    # --- sending

    def test_smoke_is_one_request_of_each_arm_and_the_arms_wait_for_it(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('local')
        self.assertFalse(self.server.chats)
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual(self.sent(), [('smoke_P', 0), ('smoke_I', 0)])
        self.assertEqual([[(doc, k) for _, doc, _, k in self.asked(r)] for r in self.server.chats],
                         [[('practice', str(k)) for k in range(5)], [('practice', '0')]])
        self.assertEqual({e['start'] for e in self.journal()}, {0})

    def test_a_smoke_without_a_full_answer_or_without_a_reply_is_not_sent_again(self):
        ok = '\n'.join(f'{i}. report' for i in range(1, 6))
        for name, script in (('a', ['1. report']), ('b', [500]), ('c', [ok, 'no']), ('d', [ok, 500])):
            with self.subTest(script=script):
                self.out = self.root/f'moves/mv35-{name}'
                self.prepare()
                self.script = list(script)
                with self.assertRaises(SystemExit):
                    self.stage('smoke')
                with self.assertRaisesRegex(SystemExit, 'reviewed'):
                    self.stage('smoke')
                with self.assertRaisesRegex(SystemExit, 'smoke'):
                    self.stage('local')
                self.assertEqual(self.sent(), [('smoke_P', 0), ('smoke_I', 0)][:len(script)])

    def test_sections_in_drawn_order_each_arm_whole_in_the_drawn_order_and_never_arm_s(self):
        self.enterContext(mock.patch.dict(t.SEEDS, order=1))  # a seed that draws both orders for these four sections
        frozen = self.prepare()
        self.stage('smoke')
        self.assertTrue(self.stage('local')['complete'])
        got = [[(doc, int(k)) for _, doc, _, k in self.asked(r)] for r in self.server.chats[2:]]
        want = []
        for s in frozen['sections']:
            doc = s['section'][0]
            for arm in s['order']:
                cuts = [(0, 5), (5, 7), (7, 8), (8, 12)] if arm == 'P' else [(k, k + 1) for k in range(12)]
                want += [[(doc, k) for k in range(*c)] for c in cuts]
        self.assertEqual(got, want)
        self.assertEqual({tuple(s['order']) for s in frozen['sections']}, {('P', 'I'), ('I', 'P')})
        self.assertEqual({a for a, _ in self.sent()}, {'smoke_P', 'smoke_I', 'P', 'I'})
        self.assertEqual({(e['lease_id'], e['start']) for e in self.journal('P', 'I')}, {('lease-1', 1)})
        before = len(self.server.chats)
        self.assertTrue(self.stage('local')['complete'])
        self.assertEqual(len(self.server.chats), before)

    def test_no_prompt_holds_text_the_arm_may_not_see(self):
        self.prepare()
        self.stage('smoke')
        self.stage('local')
        for r in self.server.chats:
            prompt, asked = r['body']['messages'][0]['content'], self.asked(r)
            seen = set(re.findall(r'Kettle (\w+) (\d+) thing (\d+)\.', prompt))
            marks = set(re.findall(r'Unframed\d|Context\d|Glazes', prompt))
            if 'Glazes' in prompt:  # arm P: the sentences of one paragraph, its own unframed text and the heading
                at = {next(j for j, p in enumerate((range(7), range(7, 8), range(8, 12))) if int(k) in p)
                      for _, _, k in seen}
                self.assertEqual(len(at), 1)
                self.assertEqual(marks, {'Glazes', f'Unframed{at.pop()}'})
            else:
                self.assertEqual((len(asked), seen, marks), (1, {asked[0][1:]}, set()))

    def test_a_stopped_start_resumes_in_mid_section_and_sends_no_finished_job_again(self):
        frozen = self.prepare()
        self.stage('smoke')
        arm = frozen['sections'][0]['order'][0]
        ok = '\n'.join(f'{i}. report' for i in range(1, 6 if arm == 'P' else 2))
        self.script = [ok, 'no', 500]
        with self.assertRaisesRegex(SystemExit, '^waiting'):
            self.stage('local')
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        self.assertEqual([(e['event'], e['job'], e['attempt']) for e in self.journal(arm)],
                         [('sent', 0, 1), ('outcome', 0, 1), ('sent', 1, 1), ('attempt', 1, 1), ('sent', 1, 2)])
        with mock.patch.dict(os.environ, GQ_LEASE='lease-2'):
            self.assertTrue(self.stage('local')['complete'])
        later = [e for e in self.journal() if e['start'] == 2]
        self.assertEqual({e['lease_id'] for e in later}, {'lease-2'})
        self.assertEqual((later[0]['job'], later[0]['attempt']), (1, 2))
        self.assertNotIn((arm, 0), [(e['arm'], e['job']) for e in later])
        self.assertEqual(sum(e['event'] == 'outcome' for e in self.journal('P', 'I')), 64)
        self.assertEqual(self.stage('read')['starts'], 2)

    def test_three_replies_without_a_full_answer_leave_the_sentences_unanswered(self):
        frozen = self.prepare()
        self.stage('smoke')
        arm = frozen['sections'][0]['order'][0]
        n = 5 if arm == 'P' else 1
        lines = lambda numbers: '\n'.join(f'{i}. report' for i in numbers)
        self.script = [lines(range(1, n + 2)), lines(range(n + 1)), 'no']  # a line too many, a line 0, none
        self.assertTrue(self.stage('local')['complete'])
        first = [e for e in self.journal(arm) if e['job'] == 0]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(first[-1]['labels'], [None] * n)
        got = self.stage('read')
        self.assertEqual(got['unanswered_share'], dict(S=0, P=0, I=0) | {arm: n / 48})
        self.assertEqual(got['figures']['sentences'], 48 - n)
        jobs = t.JOBS[arm]
        self.assertEqual(got['counts'][arm], dict(requests=jobs + 2, replies=jobs + 2, failed_jobs=1, length_cuts=0))

    def test_a_reached_cap_smoke_included_decides_no_reading(self):
        with mock.patch.object(t, 'CAP', 10):
            self.prepare()
            self.stage('smoke')
            for _ in range(2):
                got = self.stage('local')
                self.assertEqual((got['complete'], len(self.server.chats)), (False, 10))
                self.assertIn('cap; planner decision', got['stop'])
            with self.assertRaisesRegex(SystemExit, 'no outcome'):
                self.stage('read')
        self.assertFalse((self.out/'results.json').exists())

    def test_no_cloud_transport_is_made_or_can_be(self):
        self.prepare()
        with mock.patch.object(mt.LOCAL, 'Client', wraps=mt.LOCAL.Client) as client:
            for stage in ('smoke', 'local', 'read'):
                self.stage(stage)
        self.cloud.assert_not_called()
        self.assertEqual({c.args[0] for c in client.call_args_list}, {self.server.base})
        source = Path(t.__file__).read_text()
        for name in ('trial_provider', 'cloud_model', 'urllib', 'mt.run', 'tl.run', 'ml.run', 'mt._send', 'tl._send',
                     'engine._send', 'unload'):
            self.assertFalse(name in source.split('"""', 2)[2], name)
        for base in ('https://api.minimax.io/v1', 'https://api.deepseek.com'):
            with self.assertRaisesRegex(SystemExit, 'refused'):
                mt.LOCAL.Client(base)

    # --- reading

    def test_every_label_lands_on_its_sentence_and_one_read(self):
        self.prepare()
        self.stage('smoke')
        self.stage('local')
        with mock.patch.object(t, 'summarize', side_effect=t.summarize) as read:
            got = self.stage('read')
        rows = read.call_args.args[0]
        self.assertEqual([(r['section'], r['pos']) for r in rows], [(k, i) for k in self.keys for i in range(12)])
        for r in rows:
            self.assertEqual(r['doc'], r['section'][0])  # the raw id, not MV-20's hashed one
            for arm in 'SPI':
                self.assertEqual(r[arm], self.label('L', r['section'], r['pos']))
            for reader in 'MD':
                self.assertEqual(r[reader], self.label(reader, r['section'], r['pos']))
        self.assertEqual([r['place'] for r in rows[:12]], ['first', *['inner'] * 5, 'last', 'alone', 'first', 'inner',
                                                           'inner', 'last'])
        self.assertEqual((got['row'], got['number'], got['freeze_sha256']),
                         ('MV-35', 2, mz.ec.sha256(self.out/'freeze.json')))
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        self.assertEqual(got['lease_ids'], ['lease-1'])
        seconds = got['beside']['seconds']
        self.assertEqual((seconds['S']['all']['replies'], seconds['S']['first']['replies']), (12, 4))
        self.assertEqual((seconds['S']['all']['per_request'], seconds['S']['all']['per_sentence']), (2, .5))
        self.assertEqual((seconds['I']['all']['replies'], seconds['I']['first']['replies']), (48, 4))
        noise = got['beside']['against the section']["the reader's own changed moves between MV-32's two passes"]
        self.assertAlmostEqual(noise['changed'], .055)
        self.assertNotIn('Kettle', (self.out/'results.json').read_text())
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')


class ModuleTests(unittest.TestCase):
    def test_the_rows_constants(self):
        self.assertEqual(t.POPULATION, dict(sections=40, documents=40, sentences=926, paragraphs=322,
                                            of_one_sentence=112))
        self.assertEqual((t.JOBS, t.CAP, t.SMOKE_CAP, t.SEEDS, t.DRAWS),
                         (dict(P=360, I=926), 1900, 2, dict(order=35001, interval=35002), 2000))
        self.assertEqual(sum(t.JOBS.values()), 1286)
        notes = Path(t.__file__).parents[1]/'docs/discovery'
        for digests, name in ((t.MV20_SHA256, 'moves-targets-r313.md'), (t.MV32_SHA256, 'move-local-r313.md')):
            for file, digest in digests.items():
                self.assertRegex((notes/name).read_text(), rf'(?m)^{re.escape(file)}[= ]+{digest}$')

    def test_command_line(self):
        with mock.patch.object(t, 'run', return_value=dict(complete=False, stop='cap')) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(t.main(['local']), 2)
            self.assertEqual(run.call_args.args[0], 'local')
        for stage in ([], ['cloud']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(stage)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_and_the_rule_in_the_rows_words(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'strong-model review', "planner's merge", 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertEqual((record['alias'], record['lease_claim']), (mt.ALIAS, f'llm={mt.ALIAS}'))
        self.assertIn('D-085', record['opt_in'])
        for reading in (*t.READINGS, t.QUALIFIER):
            self.assertIn(reading, record['threshold'])
        for leads in t.LEADS_TO:
            self.assertIn(leads, record['consequences'])
        row = (Path(t.__file__).parents[1]/'docs/todo-09-corpus.md').read_text()
        for field in ('population', 'arms', 'metric', 'threshold', 'bars_rule', 'consequences', 'beside', 'limits',
                      'caps_and_card', 'order', 'known_before_freeze'):
            self.assertIn(record[field], row)
        self.assertIn('the local reader holds on sections it had not read', record['known_since'])
        self.assertEqual((record['cap'], record['seeds'], record['draws'], record['counts']),
                         (t.CAP, t.SEEDS, t.DRAWS, t.POPULATION))


if __name__ == '__main__':
    unittest.main()
