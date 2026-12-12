"""SQ-06 on invented documents, planted labels, a fake cloud reader and a loopback local reader."""
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_ends
from experiments import move_order
from experiments import moves_frame
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from tests.test_zone_reader_local import FakeServer, models, running

INVENTORY = dict(moves=[dict(name=m, definition='x', **{'not': 'y'}) for m in move_order.MOVES[:-1]],
                 other='Other', procedure=['Which?'])


def para(text, *frame):
    return dict(text=text, frame=list(frame))


def plain(*sizes):
    """Paragraphs of n frame sentences each, every one beginning with its first."""
    out = []
    for p, n in enumerate(sizes):
        frame = [f'P{p} s{i}.' for i in range(n)]
        out.append(para(' '.join(frame) or 'Unframed.', *frame))
    return out


class LeadTests(unittest.TestCase):
    def test_shortest_run_of_5_to_12_that_begins_with_a_frame_sentence_and_leaves_the_first_paragraph(self):
        from experiments import move_openings as t
        cases = [((3, 4, 4), (2, 8)), ((3, 4, 5), (1, 5)), ((9, 12), (1, 12)), ((9, 13), None), ((9, 4), None),
                 ((5,), None), ((3, 9, 4), None), ((3, 8, 4), (2, 12)), ((3, 5, 0), (2, 5))]
        for sizes, want in cases:
            with self.subTest(sizes=sizes):
                got = t.lead_of(plain(*sizes))
                self.assertEqual(got and (got['paragraphs'], got['sentences']), want)

    def test_a_run_that_fails_only_to_begin_so_is_lengthened_until_it_passes_12(self):
        from experiments import move_openings as t
        rough = plain(3, 3, 6)
        rough[2]['text'] = 'Not in the frame. ' + rough[2]['text']
        self.assertEqual(t.lead_of(rough), dict(paragraphs=2, sentences=9))
        rough = plain(3, 7, 6)
        rough[2]['text'] = 'Not in the frame. ' + rough[2]['text']
        self.assertIsNone(t.lead_of(rough))

    def test_begins_compares_through_norm(self):
        from experiments import move_openings as t
        self.assertTrue(t.begins(para('A  circle\n\\& more. Rest.', 'A circle & more.')))
        self.assertFalse(t.begins(para('Then a circle.', 'a circle.')))
        self.assertFalse(t.begins(para('A circle.')))


class DrawTests(unittest.TestCase):
    def test_one_generator_sorted_documents_three_each_and_no_neighbours_of_one_another(self):
        from experiments import move_openings as t
        # d1 has two sections that are each other's neighbour on one side: only one can be taken.
        found = {('d1', 'b'): dict(neighbour=('d1', 'a')), ('d1', 'a'): dict(neighbour=('d1', 'x')),
                 ('d0', 'a'): dict(neighbour=('d0', 'x'))}
        found |= {('d2', f'{i}'): dict(neighbour=('d2', f'n{i}')) for i in range(7)}
        rng = np.random.default_rng(20261218)
        rng.permutation(1)
        pair = [('a', 'b')[i] for i in rng.permutation(2)]
        seven = [str(i) for i in rng.permutation(7)]
        want = [('d0', 'a'), ('d1', pair[0]), *(('d2', k) for k in seven[:3])]
        for order in (list(found), list(found)[::-1]):
            self.assertEqual(t.draw({k: found[k] for k in order}), want)

    def test_either_direction_of_neighbourhood_blocks(self):
        from experiments import move_openings as t
        chain = {('d', str(i)): dict(neighbour=('d', str(i - 1))) for i in range(1, 9)}
        got = [int(k[1]) for k in t.draw(chain)]
        self.assertEqual(len(got), 3)
        self.assertTrue(all(abs(a - b) > 1 for a in got for b in got if a != b))


class DisplayTests(unittest.TestCase):
    def test_hidden_differs_from_seen_only_in_heading_and_lead(self):
        from experiments import move_openings as t
        neighbour = dict(heading='Kettle history', paragraphs=plain(3, 4, 4))
        own = dict(heading='Teapot glazes', paragraphs=[
            para('A glaze runs. Aside.', 'A glaze runs.'), para('Unframed note.'),
            para('It cools. It cracks.', 'It cools.', 'It cracks.')])
        hidden = t.hidden_view(neighbour, own, dict(paragraphs=2, sentences=8))
        prompt = mt._prompt(hidden, (0, 11), 'INV', 'L')
        seen = mt._prompt(own, (0, 3), 'INV', 'L')
        for heading in ('Kettle', 'Teapot'):
            self.assertNotIn(heading, prompt)
        self.assertIn('Heading: Teapot glazes\n\nA glaze runs.', seen)
        # The lead and the section are one run of paragraphs with the usual break and nothing else between them.
        self.assertIn('Heading: (none)\n\nP1 s0. P1 s1. P1 s2. P1 s3.\n\nP2 s0. P2 s1. P2 s2. P2 s3.\n\n'
                      'A glaze runs. Aside.\n\nUnframed note.\n\nIt cools. It cracks.\n\nSentences to label:\n', prompt)
        self.assertIn('\n8. SENTENCE: P2 s3.\n9. SENTENCE: A glaze runs.\n10. SENTENCE: It cools.\n', prompt)
        undone = prompt.replace('Heading: (none)', 'Heading: Teapot glazes')
        for p in neighbour['paragraphs'][1:]:
            undone = undone.replace(p['text'] + '\n\n', '')
        undone = re.sub(r'\n[1-8]\. SENTENCE: P[^\n]*', '', undone)
        undone = re.sub(r'\n(\d+)\. SENTENCE', lambda m: f'\n{int(m[1]) - 8}. SENTENCE', undone)
        self.assertEqual(undone, seen)


class ScoreTests(unittest.TestCase):
    def test_scores_equal_the_formula_on_all_40_stored_sections_per_reader(self):
        from experiments import move_openings as t
        one = [['orient', 'describe', None, 'report']] * 25 + [[None, 'report', 'report']] * 15
        two = [['describe', 'other']] * 40
        with mock.patch.object(move_order, 'stored', return_value=dict(labels=dict(L=one, D=two, M=two))):
            got = t.fixed_scores()
        self.assertEqual(set(got), {'L', 'D'})
        self.assertEqual(list(got['L']), list(move_order.MOVES))
        for m, count, shares in [('orient', 25, 25 / 3), ('describe', 0, 25 / 3), ('report', 15, 25 / 3 + 15),
                                 ('other', 0, 0)]:
            self.assertAlmostEqual(got['L'][m], math.log2(((count + .5) / 44.5) / ((shares + .5) / 44.5)))
        self.assertAlmostEqual(got['D']['describe'], math.log2(40.5 / 20.5))

    def test_a_reader_without_all_40_sections_is_refused(self):
        from experiments import move_openings as t
        short = [['orient']] * 39 + [[None]]
        with mock.patch.object(move_order, 'stored', return_value=dict(labels=dict(L=short, D=short))):
            with self.assertRaisesRegex(SystemExit, '40'):
                t.fixed_scores()


class FigureTests(unittest.TestCase):
    def test_gain_and_document_resamples_of_whole_sections(self):
        from experiments import move_openings as t
        scores = dict(a=2., b=-1.)
        self.assertAlmostEqual(t.gain(['a', 'b', None, 'b'], scores), 2)
        self.assertIsNone(t.gain([None, 'a', 'b'], scores))
        gains, docs = [1., 0., .5, -.25], ['z', 'a', 'z', 'm']
        got = t.figure(gains, docs)
        idx = np.random.default_rng(20261218).integers(0, 3, size=(2000, 3))
        own = [[0.], [-.25], [1., .5]]  # a, m, z
        means = [np.mean(sum((own[i] for i in row), [])) for row in idx]
        np.testing.assert_allclose(got['interval'], np.percentile(means, [2.5, 97.5]))
        self.assertEqual((got['E'], got['sections'], got['documents']), (np.mean(gains), 4, 3))

    def test_no_section_left_is_neither_shown_nor_ruled_out(self):
        from experiments import move_openings as t
        got = t.figure([], [])
        self.assertEqual((got['E'], got['shown'], got['ruled_out']), (None, False, False))

    def test_unanswered_opening_in_either_display_leaves_the_section_out_for_that_reader_only(self):
        from experiments import move_openings as t
        scores = {r: dict(a=1., b=0.) for r in 'LD'}
        rows = [dict(doc=f'd{i}', lead=1, mv09=i == 0) for i in range(4)]
        good = dict(seen=[['a', 'b', 'b'] for _ in rows], hidden=[['b', 'a', 'b', 'b'] for _ in rows])
        bad = dict(seen=[list(s) for s in good['seen']], hidden=[list(s) for s in good['hidden']])
        bad['seen'][1][0] = None
        bad['hidden'][2][1] = None
        got = t.summarize(rows, dict(L=bad, D=good), scores)
        self.assertEqual(got['left_out'], dict(L=2, D=0))
        for display in ('seen', 'hidden'):
            self.assertEqual(got['figures']['L'][display]['sections'], 2)
            self.assertEqual(got['figures']['D'][display]['sections'], 4)
            self.assertEqual(got['beside']['without_mv09']['D'][display]['sections'], 3)
        self.assertAlmostEqual(got['figures']['D']['hidden']['E'], 2 / 3)  # the lead is in no mean


class ReadingTests(unittest.TestCase):
    def rule(self, unanswered=0., seen=(1, 1), kappa=(1., 1.), hidden=('shown', 'shown')):
        from experiments import move_openings as t
        both = lambda l, d: dict(L=l, D=d)
        state = lambda s: dict(shown=s == 'shown', ruled_out=s == 'ruled_out')
        figures = {r: dict(seen=state('shown' if s else ''), hidden=state(h)) for r, s, h in zip('LD', seen, hidden)}
        return t.decide(both(dict(seen=0., hidden=unanswered), dict(seen=0., hidden=0.)), figures, both(*kappa))

    def test_exact_bars_and_order(self):
        over, under = math.nextafter(.1, 1), math.nextafter(.55, 0)
        out = ('ruled_out', 'ruled_out')
        cases = [(dict(unanswered=over, seen=(0, 0), kappa=(0., 0.)), 1), (dict(unanswered=.1), 4),
                 (dict(seen=(1, 0), kappa=(0., 0.)), 2), (dict(kappa=(1., under)), 3),
                 (dict(kappa=(float('nan'), 1.)), 3), (dict(kappa=(None, 1.), hidden=out), 3),
                 (dict(kappa=(.55, .55)), 4), (dict(hidden=out), 5), (dict(hidden=('shown', 'ruled_out')), 6),
                 (dict(hidden=('ruled_out', '')), 6)]
        for kwargs, number in cases:
            with self.subTest(**kwargs):
                self.assertEqual(self.rule(**kwargs), number)


def invented_document(doc, sections=5, drop=()):
    """Sections of three paragraphs of four sentences, as Markdown, frame rows and membership rows."""
    words = ('Amber', 'Birch', 'Cedar', 'Delta', 'Ember')
    text = '\n\n'.join(f'# Kettle {doc} {words[s]}\n\n' + '\n\n'.join(
        ' '.join(f'{words[s]} {doc} thing {p} {i} rests here quietly.' for i in range(4)) for p in range(3))
        for s in range(sections)) + '\n'
    frame = [dict(sentence_id=r['sentence_id'], doc_id=doc, text=r['text'])
             for r in moves_frame.document_sentences(doc, text, {}) if r['text'] not in drop]
    rows, _ = moves_frame.membership(doc, text, frame)
    return text, frame, [dict(r, source_section_index=r['cleaned_section_index']) for r in rows]


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files; only MV-16's record checks and MV-20's labels are faked."""

    def setUp(self):
        from experiments import move_openings as t
        self.t = t
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/sq06', self.root/'move_openings.json'
        self.server = self.enterContext(FakeServer())
        self.enterContext(mock.patch.dict(os.environ, GQ_LEASE='invented'))
        self.enterContext(mock.patch.object(t.engine, 'BASE', self.server.base))
        self.server.route('GET', '/v1/models', models(t.ALIAS))
        self.server.route('GET', '/running', running(t.ALIAS))
        self.labels = '\n'.join(f'{i}. other' for i in range(1, 11))
        self.server.route('POST', '/v1/chat/completions', lambda *_: (200, {'choices': [
            {'message': {'content': self.labels}, 'finish_reason': 'stop'}]}, {}))
        self.cloud = mock.Mock(return_value=self.labels)
        self.cloud.last_failure_meta = None
        self.factory = self.enterContext(mock.patch.object(t.engine.tp, 'cloud_model', return_value=self.cloud))

        # d1's second section opens outside the frame: it falls at (c) and gives d1's third section its lead.
        (self.root/'converted').mkdir()
        frame, member = [], []
        for doc in ('d0', 'd1', 'd2', 'practice'):
            drop = ('Birch d1 thing 0 0 rests here quietly.',) if doc == 'd1' else ()
            text, f, m = invented_document(doc, 2 if doc == 'practice' else 5, drop)
            (self.root/'converted'/doc).write_text(text)
            frame, member = frame + f, member + m
        self.sections = mz.sections_of(member, {self.first_sentence(member, 'd2', 3)})
        self.key = lambda doc, s: next(k for k, v in self.sections.items() if k[0] == doc and v['index'] == s + 1)
        paths = {k: self.root/k for k in ('frame.jsonl', 'inventory', 'mv09_freeze', 'mv10_freeze')}
        paths['frame.jsonl'].write_text(''.join(json.dumps(r) + '\n' for r in frame))
        paths['inventory'].write_text(json.dumps(INVENTORY))
        paths['mv09_freeze'].write_text('{}')
        empty = dict(development=[], main=[], reread=[])
        paths['mv10_freeze'].write_text(json.dumps(empty))
        prior = dict(empty, development=[list(self.key('practice', 0)), list(self.key('practice', 1))],
                     main=[list(self.key('d2', 0))], record_sha256='fixture')
        (self.root/'moves/zones2-r313').mkdir(parents=True)
        (self.root/'moves/zones2-r313/freeze.json').write_text(json.dumps(prior))
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        rec['inputs']['converted_sources'] = dict(path=str(self.root/'converted'), manifest_sha256='fixture')
        self.enterContext(mock.patch.object(mz, '_stage_setup', return_value=(rec, prior, self.sections, paths)))
        self.enterContext(mock.patch.object(
            mt, '_draw', return_value=(dict(sections=14, documents=3, sentences=167), [self.key('d0', 4)])))
        planted = [['orient', *['describe', 'report'] * 5]] * 40
        self.stored = self.enterContext(mock.patch.object(
            move_order, 'stored', return_value=dict(labels=dict(L=planted, D=planted, M=planted))))
        # Of 14: d0's last is MV-20's (a), d1's second falls at (c), the first of d0 and d1 at (d), d2's second at (f).
        self.enterContext(mock.patch.object(t, 'EXPECTED', dict(
            falling=dict(a=1, b=0, c=1, d=2, e=0, f=1), sections=9, documents=3)))
        # Three sections in a row are left in each document: two can be drawn, or the middle one alone (once, here).
        self.enterContext(mock.patch.object(t, 'DRAWN', dict(sections=5, one=1, two=2, three=0)))
        self.review = self.root/'review-server'
        self.review.mkdir()
        (self.review/'pages.json').write_text(json.dumps({t.PAGE: 'invented'}))
        (self.root/'moves/mv22-r313').mkdir()
        self.sha = 'a' * 64
        options = {o: o for o in t.review_moves.OPTIONS}
        (self.root/f'moves/mv22-r313/key-{t.PAGE}-{self.sha[:12]}.json').write_text(json.dumps(dict(
            page=t.PAGE, page_sha256=self.sha, choices={f'q{i}': options for i in (1, 2, 3)})))

    @staticmethod
    def first_sentence(member, doc, section):
        return next(r['sentence_id'] for r in member if r['doc_id'] == doc and r['source_section_index'] == section + 1)

    def prepare(self):
        frozen = self.t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_openings', alias=self.t.ALIAS, opt_in='D-082, extending D-078', confirmed_by='fixture',
            confirmed_at='2026-12-12T00:00:00Z', threshold='test', metric='test',
            freeze_sha256=mz.ec.sha256(self.out/'freeze.json'), module_sha256=mz.ec.sha256(self.t.__file__)) | overrides))

    def stage(self, stage, **kwargs):
        return self.t.run(stage, self.root, self.out, self.root, **kwargs)

    def answer(self, *choices):
        (self.review/'answers.json').write_text(json.dumps({self.t.PAGE: dict(
            schema='doc-review-answers/1', doc_id=f'{self.t.PAGE}:{self.sha}',
            answers={f'q{i}': dict(choice=c, note='private') for i, c in enumerate(choices, 1)})}))

    def test_freeze_counts_draw_and_holds_no_corpus_text(self):
        frozen = self.prepare()
        self.assertEqual(frozen['counts'], dict(eligible=14, **self.t.EXPECTED))
        self.assertEqual(frozen['drawn'], self.t.DRAWN)
        self.assertEqual([r['lead_sentences'] for r in frozen['draw']], [8] * 5)
        self.assertEqual(frozen['sentences'], dict(seen=60, hidden=100))
        # 12 and 20 sentences a section: chunks of 5 for L, of 10 for D; one smoke chunk per reader and display.
        self.assertEqual(frozen['jobs'], dict(smoke_L_seen=1, smoke_L_hidden=1, smoke_D_seen=1, smoke_D_hidden=1,
                                              D_seen=10, D_hidden=10, L_seen=15, L_hidden=20))
        # The first development section stands first in its document and has no lead, so the next one serves.
        self.assertEqual(frozen['smoke']['section'], list(self.key('practice', 1)))
        self.assertEqual((frozen['caps'], frozen['smoke_caps']),
                         (dict(cloud=600, local=1000), dict(cloud=6, local=6)))
        self.assertEqual(frozen['seeds'], dict(draw=20261218, interval=20261218))
        self.assertEqual(set(frozen['cloud']), {'deepseek'})
        text = (self.out/'freeze.json').read_text()
        for word in ('rests', 'Kettle', 'Amber'):
            self.assertNotIn(word, text)
        self.assertEqual(os.listdir(self.out), ['freeze.json'])
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.t.freeze(self.root, self.out)

    def test_each_condition_in_order_on_the_invented_documents(self):
        with mock.patch.object(self.t, 'population', wraps=self.t.population) as population:
            self.t.freeze(self.root, self.out)
        got = self.t.population(*population.call_args.args)
        self.assertEqual({k: v for k, v in got['fell'].items()}, {
            self.key('d0', 4): 'a', self.key('d1', 1): 'c', self.key('d0', 0): 'd', self.key('d1', 0): 'd',
            self.key('d2', 1): 'f'})
        self.assertEqual(got['found'][self.key('d0', 2)],
                         dict(neighbour=self.key('d0', 1), paragraphs=2, sentences=8))

    def test_conditions_b_and_e_and_the_earlier_one_is_counted(self):
        paragraph = lambda index, p: dict(p, index=index)
        long, short = plain(4, 4, 4), plain(4, 4)
        keys = {i: ('d', str(i)) for i in range(1, 4)}
        place = lambda paras, at, main=(), spent=(): self.t.place(keys[at], at, paras, keys, set(main), set(spent))
        paras = [paragraph(1, p) for p in long] + [paragraph(2, p) for p in long] + [paragraph(3, p) for p in short]
        self.assertEqual(place(paras, 2), dict(neighbour=keys[1], paragraphs=2, sentences=8))
        self.assertEqual(place(paras, 2, main=[keys[2]]), 'a')
        self.assertEqual(place(paras, 2, main=[keys[1]]), 'f')
        self.assertEqual(place(paras, 2, spent=[keys[1]]), 'f')
        self.assertEqual(place(paras, 1), 'd')
        apart = paras[:3] + paras[3:5] + [paras[6]] + [paras[5]]
        self.assertEqual(place(apart, 2), 'b')
        self.assertEqual(place(apart, 3), 'e')  # the section before it does not stand together
        self.assertEqual(place(paras[3:5] + paras[:3] , 1, spent=[keys[2]]), 'e')  # no lead comes before spent
        self.assertEqual(self.t.place(keys[2], 2, paras, {2: keys[2]}, set(), set()), 'e')  # neighbour without a frame
        rough = [dict(p) for p in paras]
        rough[3]['text'] = 'Aside. ' + rough[3]['text']
        self.assertEqual(place(rough, 2), 'c')

    def test_freeze_stops_on_other_counts(self):
        for name, value in (('EXPECTED', dict(self.t.EXPECTED, sections=8)), ('DRAWN', dict(self.t.DRAWN, sections=4))):
            with mock.patch.object(self.t, name, value), self.assertRaisesRegex(SystemExit, 'counts'):
                self.t.freeze(self.root, self.out)
        mt._draw.return_value = (dict(sections=15, documents=3, sentences=167), [self.key('d0', 4)])
        with self.assertRaisesRegex(SystemExit, 'counts'):
            self.t.freeze(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_opening_is_never_first_in_the_hidden_list_and_no_heading_stands_in_it(self):
        self.prepare()
        plan = self.t._build(self.root)
        by_section = {tuple(r['section']): r for r in plan.snapshot['draw']}
        for reader in 'LD':
            hidden = ''.join(j.prompt for j in plan.jobs[f'{reader}_hidden'])
            self.assertNotIn('Kettle', hidden)
            self.assertIn('Kettle', ''.join(j.prompt for j in plan.jobs[f'{reader}_seen']))
        for key, row in by_section.items():
            first = [j for j in plan.jobs['D_hidden'] if j.section == key][0]
            items = re.findall(r'SENTENCE: (\w+) (\w+) thing (\d) (\d)', first.prompt)
            at = row['lead_sentences']
            self.assertGreaterEqual(at, 5)
            self.assertEqual(items[at][2:], ('0', '0'))  # the section's own first sentence
            self.assertNotEqual(items[0][2:], ('0', '0'))
            self.assertNotEqual(items[0][0], items[at][0])

    def test_senders_refuse_without_record_freeze_module_hash_or_lease(self):
        self.prepare()
        for stage in ('smoke', 'cloud', 'local'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_openings'):
                self.stage(stage)
            for wrong in (dict(alias='x'), dict(opt_in='D-078 alone'), dict(opt_in='x'), dict(freeze_sha256='x'),
                          dict(module_sha256='x')):
                self.confirm(**wrong)
                with self.assertRaisesRegex(SystemExit, 'refused'):
                    self.stage(stage)
            self.confirm()
            with mock.patch.object(mt, '_prompt', return_value='changed'), self.assertRaisesRegex(SystemExit, 'freeze'):
                self.stage(stage)
            frozen = (self.out/'freeze.json').rename(self.out/'aside')
            with self.assertRaisesRegex(SystemExit, 'freeze'):
                self.stage(stage)
            frozen.rename(self.out/'freeze.json')
        for stage in ('smoke', 'local'):
            with mock.patch.dict(os.environ, GQ_LEASE=''), self.assertRaisesRegex(SystemExit, 'lease'):
                self.stage(stage)
        self.factory.assert_not_called()
        self.assertFalse(self.server.srv.requests)

    def test_start_condition_is_read_when_the_first_request_is_about_to_go(self):
        no = 'No, mostly not'
        self.prepare()
        self.answer(no, 'Partly', no)
        with self.assertRaisesRegex(SystemExit, 'MV-22') as refused:
            self.stage('smoke')
        self.assertNotIn('private', str(refused.exception))
        self.sha = 'b' * 64  # answers to another build cannot be read, so they do not count as none
        self.answer('Partly')
        with self.assertRaisesRegex(SystemExit, 'MV-22'):
            self.stage('smoke')
        (self.review/'answers.json').unlink()
        (self.review/'pages.json').rename(self.review/'aside')
        with self.assertRaisesRegex(SystemExit, 'MV-22'):
            self.stage('smoke')
        (self.review/'aside').rename(self.review/'pages.json')
        self.factory.assert_not_called()
        self.assertFalse(self.server.srv.requests)
        self.assertEqual(self.t.start_condition(self.root), 0)  # no answer yet
        self.sha = 'a' * 64
        self.answer(no, None, 'Cannot tell')
        self.assertEqual(self.t.start_condition(self.root), 1)
        self.assertTrue(self.stage('smoke')['complete'])
        self.answer(no, no)  # after the first request the condition has been met once
        self.assertTrue(self.stage('cloud')['complete'])

    def test_passes_send_each_job_once_to_the_two_readers_with_mv20_settings(self):
        self.prepare()
        for stage in ('cloud', 'local'):
            with self.assertRaisesRegex(SystemExit, 'smoke'):
                self.stage(stage)
        for stage in ('smoke', 'cloud', 'local'):
            self.assertTrue(self.stage(stage)['complete'])
            self.assertTrue(self.stage(stage)['complete'])
        self.assertEqual(self.factory.call_args_list[0], mock.call('deepseek', **mz.SETTINGS_2['deepseek']))
        self.assertEqual({c.args[0] for c in self.factory.call_args_list}, {'deepseek'})
        self.assertEqual((self.cloud.call_count, len(self.server.chats)), (22, 37))
        body = self.server.chats[0]['body']
        self.assertEqual((body['model'], body['max_tokens'], body['temperature']), (self.t.ALIAS, 16384, 0))
        result = self.stage('read')
        self.assertEqual(result['counts']['L_hidden'], dict(requests=20, attempts=20, failed_jobs=0, length_cuts=0))
        self.assertEqual(result['lease_ids'], ['invented'])
        with self.assertRaisesRegex(SystemExit, 'results'):
            self.stage('read')

    def test_caps_hold_the_smoke_included_and_a_reached_cap_ends_nothing(self):
        self.enterContext(mock.patch.dict(self.t.CAPS, cloud=5, local=4))
        self.prepare()
        self.stage('smoke')
        for stage, sent in (('cloud', lambda: self.cloud.call_count), ('local', lambda: len(self.server.chats))):
            cap = self.t.CAPS[stage]
            for _ in range(2):
                got = self.stage(stage)
                self.assertFalse(got['complete'])
                self.assertIn(f'{stage} cap; planner decision', got['stop'])
                self.assertEqual(sent(), cap)
        with self.assertRaisesRegex(SystemExit, 'outcome'):
            self.stage('read')

    def test_smoke_ceiling_is_six_requests_for_each_kind_of_reader(self):
        self.prepare()
        self.cloud.side_effect = KeyboardInterrupt
        for _ in range(6):
            with self.assertRaises(KeyboardInterrupt):
                self.stage('smoke')
        stop = self.stage('smoke')
        self.assertIn('smoke ceiling of 6', stop['stop'])
        self.assertEqual(self.cloud.call_count, 6)

    # --- from stored labels to each reading -----------------------------------------------------------------------

    def journal(self, label):
        """One outcome per job; ``label(reader, display, section number, position in the section)``, lead < 0."""
        plan = self.t._build(self.root)
        digest = mz.ec.sha256(self.out/'freeze.json')
        rows = {tuple(r['section']): (i, r) for i, r in enumerate(plan.snapshot['draw'])}
        with (self.out/'requests.jsonl').open('w') as log:
            for arm, jobs in plan.jobs.items():
                for j, job in enumerate(jobs):
                    if arm.startswith('smoke_'):
                        labels = ['other'] * (job.chunk[1] - job.chunk[0])
                    else:
                        reader, display = arm.split('_')
                        i, row = rows[job.section]
                        lead = row['lead_sentences'] if display == 'hidden' else 0
                        labels = [label(reader, display, i, pos - lead) for pos in range(*job.chunk)]
                    log.write(json.dumps(dict(event='outcome', arm=arm, job=j, labels=labels, cut=False,
                                              freeze_sha256=digest, lease_id=None)) + '\n')

    def test_every_reading_from_labels_in_the_rows_order(self):
        t = self.t
        self.prepare()
        scores = json.loads((self.out/'freeze.json').read_text())['scores']
        inner = lambda pos: ('describe', 'report')[pos % 2]
        opens = lambda reader, display, i, pos: 'orient' if pos == 0 else inner(pos)

        def unsteady(reader, display, i, pos):  # also meets (2) and (3)
            return None if (reader, display) == ('L', 'hidden') and pos % 5 == 0 else inner(pos)

        def absent(reader, display, i, pos):  # (2): D shows no opening in seen; its displays differ as in (3)
            if reader == 'D':
                return inner(pos + (display == 'hidden'))
            return opens(reader, display, i, pos)

        def moved(reader, display, i, pos):  # (3): the opening stays, D's other labels do not
            return opens(reader, display, i, pos if reader == 'L' or display == 'seen' or pos == 0 else pos + 1)

        def seen_only(reader, display, i, pos):
            return opens(reader, display, i, pos) if display == 'seen' else inner(pos)

        def partly(reader, display, i, pos):
            return opens(reader, display, i, pos) if display == 'seen' or i == 0 else inner(pos)

        for number, label in enumerate((unsteady, absent, moved, opens, seen_only, partly), 1):
            with self.subTest(number=number):
                self.journal(label)
                got = self.stage('read')
                self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))
                self.assertEqual(got['qualifier'], t.QUALIFIER)
                self.assertEqual(got['consequence'], t.CONSEQUENCES[number - 1])
                self.assertEqual(got['scores'], scores)  # the stored labels', whatever the new ones are
                (self.out/'results.json').unlink()

    def test_beside_figures(self):
        self.prepare()
        self.journal(lambda reader, display, i, pos:
                     'orient' if pos in (0, -8) else ('describe', 'report')[pos % 2])
        got = self.stage('read')
        beside = got['beside']
        for reader in 'LD':
            self.assertEqual(beside['difference'][reader]['E'], 0)
            self.assertEqual(beside['difference'][reader]['interval'], [0, 0])
            self.assertTrue(beside['false_opening'][reader]['shown'])
            self.assertEqual(beside['opening_moves'][reader]['hidden']['orient'], 5)
            # A lead of 8 never puts the opening first in a chunk of 5 or 10.
            self.assertEqual(beside['hidden_by_chunk_start'][reader]['first']['sections'], 0)
            self.assertEqual(beside['hidden_by_chunk_start'][reader]['later']['sections'], 5)
        self.assertEqual(beside['between_readers'], dict(seen=1., hidden=1.))
        touched = sum(r['mv09'] for r in json.loads((self.out/'freeze.json').read_text())['draw'])
        self.assertEqual(beside['without_mv09']['L']['seen']['sections'], 5 - touched)


class RecordTests(unittest.TestCase):
    def test_record_names_this_module_and_the_decision(self):
        from experiments import move_openings as t
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        self.assertIn('D-082', record['opt_in'])
        self.assertEqual(record['alias'], t.ALIAS)
        for reading in t.READINGS:
            self.assertIn(reading, record['threshold'])
        self.assertEqual(move_ends.bars(.2, 1e-9, .5)['shown'], True)  # the bars the record quotes


if __name__ == '__main__':
    unittest.main()
