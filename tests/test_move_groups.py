"""MV-28 on invented sections, planted labels and fake readers; no request leaves the process."""
import contextlib
import io
import json
import math
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from experiments import move_groups as t
from experiments import move_segments as ms
from experiments import move_windows as mw
from experiments import moves_inventory as mi
from experiments import moves_targets as mt
from experiments import moves_zones as mz
from experiments import preregistration
from experiments import trial_provider as tp

NAN = float('nan')
INVENTORY = dict(built_by='x', moves=[dict(name=m, definition=f'A {m}.', **{'not': f'Not {m}.'}) for m in mw.MOVES],
                 other='Anything else.', procedure=['Is it new? Then report.', 'Otherwise: other.'])
# The row's strings, typed here a second time from the row and not taken from the module.
DIVIDE = ('Divide the numbered sentences, which follow one another in one paragraph, into groups of neighbouring '
          'sentences, so that each group makes exactly one move from the inventory below: the role the group plays for '
          'the reader at that point of the text. A group may be a single sentence. Start a new group only where the '
          'move changes. Follow the decision procedure when more than one move seems to fit.')
REPLY = ('Reply with one line per group, in order, in the form "<first number>-<last number>: <move name>", or '
         '"<number>: <move name>" for a single sentence, using only the move names above, and nothing else. Every '
         'numbered sentence belongs to exactly one group.')


class TemplateTests(unittest.TestCase):
    def test_g_differs_from_s_in_the_rows_two_paragraphs_and_in_nothing_else(self):
        self.assertEqual(t.TEMPLATES['S'], mz.PROMPT_MOVE)
        old, new = (t.TEMPLATES[arm].split('\n\n') for arm in 'SG')
        changed = [(o, n) for o, n in zip(old, new, strict=True) if o != n]
        self.assertEqual([n for _, n in changed], [DIVIDE, REPLY])
        self.assertTrue(changed[0][0].startswith('Assign each numbered sentence'))
        self.assertTrue(changed[1][0].startswith('Reply with one line per sentence'))

    def test_the_prompt_is_mv20s_display_with_the_paragraphs_sentences_numbered_from_1(self):
        quoted = mz.PROMPT_MOVE.split('\n\n')[1]  # a text that repeats the instruction keeps its own words
        view = dict(heading='H', paragraphs=[dict(text='One. Two.', frame=['One.', 'Two.']),
                                             dict(text=f'{quoted} Four. Five.', frame=[quoted, 'Four.'])])
        single, grouped = (t.prompt(view, (2, 4), 'INV', arm) for arm in 'SG')
        items = (f'Heading: H\n\nOne. Two.\n\n{quoted} Four. Five.\n\nSentences to label:\n1. SENTENCE: {quoted}\n'
                 '2. SENTENCE: Four.\n')
        self.assertEqual(single, mt._prompt(view, (2, 4), 'INV', 'M'))
        for arm, got in (('S', single), ('G', grouped)):
            self.assertEqual(got, t.TEMPLATES[arm].replace('{inventory}', 'INV').replace('{items}', items))


class ReplyTests(unittest.TestCase):
    def parse(self, reply, n=5):
        return t.parse_groups(reply, n, mw.MOVES)

    def test_a_complete_answer_gives_each_sentence_its_groups_move_and_number(self):
        want = [['report', 1], ['report', 1], ['report', 1], ['explain', 2], ['other', 3]]
        good = ['1-3: report\n4: explain\n5: other', '1–3: report\n4-4: explain\n5: Other.',
                '1 - 3. report\n4. explain\n5. other', '1 – 3) Report\n 4) **explain**\n5 : other',
                '[1-3]: report\n[4]: explain\n[5]. other', '[1]-[3]: report\n[4] : explain\n[ 5 ]) other',
                'The groups:\n\n1-3: report\n- a note\n4: explain\n\n5: other\nDone.',
                '```\r\n1-3: report\r\n4: explain\r\n5: other\r\n```',
                '1-3: report\n2 - a note in another shape\n4: explain\n5: other']
        for reply in good:
            with self.subTest(reply):
                self.assertEqual(self.parse(reply), want)
        self.assertEqual(self.parse('1-2: report\n3-5: report'), [['report', 1]] * 2 + [['report', 2]] * 3)
        self.assertEqual(self.parse('1-14: describe', 14), [['describe', 1]] * 14)

    def test_anything_else_is_no_answer(self):
        bad = {
            'empty': '', 'a gap': '1-2: report\n4-5: explain', 'short at the end': '1-4: report',
            'short at the start': '2-5: report', 'an overlap': '1-3: report\n3-5: explain',
            'a group twice': '1-5: report\n1-5: report', 'out of order': '4-5: explain\n1-3: report',
            'a backward group': '3-1: report\n4-5: report', 'past the last sentence': '1-6: report',
            'a group past the last': '1-5: report\n6: report', 'a line 0': '0: report\n1-5: report',
            'a group from 0': '0-5: report',
            'a line outside in a shape S reads': '1-5: report\n6 - report',
            'a bracketed line outside': '1-5: report\n[9] report',
            'an unknown name': '1-3: report\n4-5: assert', 'two names': '1-5: report or explain',
            'an echoed step of the procedure': '1-5: report\n2. Does it say why? Then explain.',
            'no name': '1-5:', 'a dash for the mark': '1 - report\n2-5: explain',
            'a range without a mark': '1-5 report', 'words for the range': '1 to 5: report',
            'a list of numbers': '1, 2, 3, 4, 5: report', 'an em dash': '1—5: report',
            'a half bracket': '[1-5: report', 'a name on the next line': '1-5:\nreport'}
        for why, reply in bad.items():
            with self.subTest(why):
                self.assertEqual(self.parse(reply), [None] * 5)

    def test_only_replies_to_g_are_read_as_groups_and_s_is_read_as_in_mv26(self):
        read = t.engine.mz.parse_labels
        self.assertEqual(read(t.GroupReply('1-2: report'), 2, mw.MOVES), [['report', 1]] * 2)
        self.assertIn(None, read('1-2: report', 2, mw.MOVES))
        self.assertEqual(read('1 - report\n[2] explain', 2, mw.MOVES), ['report', 'explain'])
        self.assertIn(None, read('1: report\n2: report\n3: report', 2, mw.MOVES))


def section(doc, *sizes, before=None):
    paragraphs, at = [], 0
    for n in sizes:
        paragraphs.append(dict(start=at, sentences=n))
        at += n
    return dict(section=[doc, 'k'], paragraphs=paragraphs, before=before or [None] * len(sizes))


def planted(rows, answer):
    """``answer(arm, reader, section number, paragraph number, n)`` gives a string of one letter per sentence, with
    ``|`` where a group ends although the move stays, or None for a paragraph without an answer."""
    names = dict(r='report', d='describe', e='explain', o='other')
    out = {arm: {r: [] for r in 'MD'} for arm in 'SG'}
    for arm in 'SG':
        for r in 'MD':
            for i, s in enumerate(rows):
                labels = []
                for j, p in enumerate(s['paragraphs']):
                    got = answer(arm, r, i, j, p['sentences'])
                    if got is None:
                        labels += [None] * p['sentences']
                        continue
                    group, last, part = 0, None, []
                    for x in got:
                        if x != last:
                            group += 1
                        if x != '|':
                            part.append([names[x], group] if arm == 'G' else names[x])
                        last = x
                    assert len(part) == p['sentences']
                    labels += part
                out[arm][r].append(labels)
    return out


class FigureTests(unittest.TestCase):
    def test_a_gap_is_cut_when_the_moves_differ_whatever_the_groups(self):
        rows = [section('b', 4), section('a', 3)]
        said = {('S', 'M', 0): 'rrdd', ('S', 'D', 0): 'rddd', ('G', 'M', 0): 'rr|rd', ('G', 'D', 0): 'r|rrd'}
        parts = t.paragraphs_of(rows, planted(rows, lambda a, r, i, j, n: said.get((a, r, i), 'rrr')))
        gaps = t.gaps_of(parts)
        self.assertEqual(gaps[:3], [dict(doc='b', S=(False, True), G=(False, False)),
                                    dict(doc='b', S=(True, False), G=(False, False)),
                                    dict(doc='b', S=(False, False), G=(True, True))])
        self.assertEqual([g['doc'] for g in gaps], ['b'] * 3 + ['a'] * 2)  # none between two paragraphs
        ends = t.gaps_of(parts, ends=True)
        self.assertEqual([g['G'] for g in ends[:3]], [(False, True), (True, False), (True, True)])
        self.assertEqual([g['S'] for g in ends], [g['S'] for g in gaps])

    def gaps(self, seed=5, n=90, docs='cab', none=.1):
        rng = np.random.default_rng(seed)
        pick = lambda: None if rng.random() < none else bool(rng.integers(2))
        return [dict(doc=docs[i % len(docs)], **{a: (pick(), pick()) for a in 'SG'}) for i in range(n)]

    def test_the_figure_is_g_minus_s_with_its_document_bootstrap(self):
        rows = self.gaps()
        got = t.figure(rows)
        kept = [r for r in rows if None not in (*r['S'], *r['G'])]
        self.assertLess(len(kept), len(rows))
        kappa = lambda rs, arm: mi.kappa(*zip(*(r[arm] for r in rs)))
        self.assertEqual((got['gaps'], got['documents']), (len(kept), 3))
        self.assertEqual(got['kappa'], {a: kappa(kept, a) for a in 'GS'})
        self.assertEqual(got['difference'], kappa(kept, 'G') - kappa(kept, 'S'))
        samples = []
        for one in np.random.default_rng(28003).integers(0, 3, size=(2000, 3)):
            rs = [r for d in one for r in kept if r['doc'] == 'abc'[d]]  # repeated, not weighted
            samples.append(kappa(rs, 'G') - kappa(rs, 'S'))
        np.testing.assert_allclose(got['interval'], np.quantile(samples, [.025, .975]))
        self.assertEqual(got['left_out'], 0)
        self.assertEqual(t.figure(rows + [dict(doc='d', S=(True, True), G=(None, True))]), got)

    def test_resamples_and_figures_that_are_not_a_number(self):
        one = lambda doc, cut: dict(doc=doc, S=(cut,) * 2, G=(cut,) * 2)
        rows = [one('a', True), one('a', False), one('b', True)]  # b alone has one label: no kappa
        only_b = int((np.random.default_rng(28003).integers(0, 2, size=(2000, 2)) == 1).all(axis=1).sum())
        got = t.figure(rows)
        self.assertGreater(only_b, 0)
        self.assertEqual((got['difference'], got['interval'], got['left_out']), (0, [0, 0], only_b))
        for rows in ([], rows[:1]):
            got = t.figure(rows)
            self.assertEqual((got['difference'], got['interval'], got['left_out']), (None, [None, None], 2000))


def floor(**changed):
    out = {r: dict(S=.5, G=.5) for r in 'MD'}
    for name, share in changed.items():
        out[name[0]][name[1]] = share
    return {arm: {r: out[r][arm] for r in 'MD'} for arm in 'SG'}


class ReadingTests(unittest.TestCase):
    def decide(self, difference=.1, interval=(.01, .2), shares=None, **unanswered):
        out = {arm: dict(M=0., D=0.) for arm in 'SG'}
        for name, share in unanswered.items():
            out[name[0]][name[1]] = share
        return t.decide(out, dict(difference=difference, interval=list(interval)), shares or floor())

    def test_every_bar_and_reading_in_order(self):
        over = math.nextafter(.1, 1)
        cases = [(dict(SM=over), 1), (dict(SD=over), 1), (dict(GM=over), 1), (dict(GD=over), 1),
                 (dict(GM=over, interval=(-.1, 0.)), 1), (dict(SM=.1, SD=.1, GM=.1, GD=.1), 2),
                 (dict(difference=.05), 2), (dict(difference=math.nextafter(.05, 0)), 4),
                 (dict(interval=(0., .2)), 4), (dict(interval=(5e-324, .2)), 2),
                 (dict(difference=.06, interval=(.01, .09)), 2),  # (2) comes before (3)
                 (dict(difference=.04, interval=(.01, .09)), 3), (dict(difference=-.2, interval=(-.4, -.1)), 3),
                 (dict(difference=0., interval=(-.1, .1)), 4),
                 (dict(difference=0., interval=(-.1, math.nextafter(.1, 0))), 3)]
        for kwargs, number in cases:
            with self.subTest(**kwargs):
                self.assertEqual(self.decide(**kwargs), number)

    def test_a_reader_that_cuts_less_than_half_as_often_in_g_fails_reading_2(self):
        for r in 'MD':
            self.assertEqual(self.decide(shares=floor(**{f'{r}G': .25})), 2)  # exactly half
            less = floor(**{f'{r}G': math.nextafter(.25, 0)})
            self.assertEqual(self.decide(shares=less), 4)
            self.assertEqual(self.decide(.06, (.01, .09), shares=less), 3)
        self.assertEqual(self.decide(shares=floor(MG=.9)), 2)

    def test_not_a_number_meets_no_bar(self):
        for empty in (None, NAN):
            self.assertEqual(self.decide(empty, (empty, empty)), 4)
            self.assertEqual(self.decide(.2, (empty, empty)), 4)
            self.assertEqual(self.decide(empty, (.1, .2)), 4)
            self.assertEqual(self.decide(shares=floor(MG=empty)), 4)
            self.assertEqual(self.decide(shares=floor(DS=empty)), 4)

    def test_what_each_reading_leads_to(self):
        page = t.leads_to(2, dict(G=.5, S=.5))
        self.assertIn("operator's page", page)
        self.assertIn('D-023 audit', page)
        planner = 'the planner decides'
        for number, g in ((2, .4), (2, None), (2, NAN), (1, .9), (4, .9)):
            self.assertEqual(t.leads_to(number, dict(G=g, S=.5)), planner)
        self.assertIn('no further way to cut is tried', t.leads_to(3, dict(G=.9, S=.5)))

    def test_readings_from_planted_labels(self):
        rows = [section(d, 6, 2) for d in 'abcdefghij']
        true = {6: 'rrddee', 2: 'rd'}

        def off(bad):
            return lambda arm, r, i, j, n: 'rdddee' if (arm, r, n) == (bad, 'D', 6) else true[n]

        def hardly(arm, r, i, j, n):
            """The readers agree in G because they cut once in six."""
            return ({6: 'rrrrrr', 2: 'rd'}[n] if arm == 'G' else
                    {6: 'rdrdrd', 2: 'rd'}[n] if r == 'M' else {6: 'rdrddd', 2: 'rd'}[n])
        cases = [(lambda arm, r, i, j, n: None if (arm, r, n) == ('S', 'D', 2) else true[n], 1),
                 (off('S'), 2), (lambda arm, r, i, j, n: true[n], 3), (off('G'), 3), (hardly, 4)]
        for answer, number in cases:
            with self.subTest(number=number):
                got = t.summarize(rows, planted(rows, answer))
                self.assertEqual((got['number'], got['reading']), (number, t.READINGS[number - 1]))
                self.assertIn('D-023 audit', got['order'])
                json.dumps(got, allow_nan=False)
        self.assertGreater(got['figure']['interval'][0], 0)
        self.assertEqual(got['cut_share_floor']['M'], dict(S=1, G=1 / 6, held=False))


class BesideTests(unittest.TestCase):
    def summary(self, rows, said, default='rd' * 7):
        return t.summarize(rows, planted(rows, lambda a, r, i, j, n: said.get((a, r, i, j), default[:n])))

    def test_unanswered_shares_per_arm_and_reader_and_by_paragraph_length(self):
        rows = [section('a', 3, 4), section('b', 8)]
        got = self.summary(rows, {('S', 'M', 0, 0): None, ('G', 'D', 1, 0): None})
        self.assertEqual(got['unanswered_share'], dict(S=dict(M=3 / 15, D=0), G=dict(M=0, D=8 / 15)))
        by = got['beside']['unanswered_by_length']
        self.assertEqual(by['2 to 3'], dict(S=dict(M=1, D=0), G=dict(M=0, D=0)))
        self.assertEqual(by['4 to 6'], dict(S=dict(M=0, D=0), G=dict(M=0, D=0)))
        self.assertEqual(by['7 or more'], dict(S=dict(M=0, D=0), G=dict(M=0, D=1)))
        self.assertEqual((got['figure']['gaps'], got['figure']['documents']), (3, 1))

    def test_cut_shares_and_raw_agreement_rest_on_the_main_figures_gaps(self):
        rows = [section('a', 5, 2)]
        got = self.summary(rows, {('S', 'M', 0, 0): 'rrrdd', ('S', 'D', 0, 0): 'rrddd', ('G', 'M', 0, 0): 'rr|rrd',
                                  ('G', 'D', 0, 1): None})
        cuts = got['beside']['cuts']
        self.assertEqual(cuts['S'], dict(gaps=4, share=dict(M=.25, D=.25), agreement=.5))
        self.assertEqual(cuts['G'], dict(gaps=4, share=dict(M=.25, D=1), agreement=.25))
        self.assertEqual(got['cut_share_floor'], dict(M=dict(S=.25, G=.25, held=True), D=dict(S=.25, G=1, held=True)))

    def test_moves_group_ends_and_length_have_the_main_figures_method(self):
        rows = [section('b', 3, 5, 8), section('a', 2, 6, 7)]
        said = {('S', 'D', 0, 1): 'rrddd', ('S', 'D', 1, 1): 'rdrdee', ('G', 'D', 0, 2): 'rdrdrddd',
                ('G', 'M', 1, 2): 'rr|rdeee', ('G', 'D', 1, 2): 'rrrd|dee', ('G', 'M', 0, 0): None}
        got, beside = self.summary(rows, said), self.summary(rows, said)['beside']
        parts = t.paragraphs_of(rows, planted(rows, lambda a, r, i, j, n: said.get((a, r, i, j), ('rd' * 7)[:n])))
        self.assertEqual(got['figure'], t.figure(t.gaps_of(parts)))
        self.assertEqual(beside['group_ends'], t.figure(t.gaps_of(parts, ends=True)))
        self.assertNotEqual(beside['group_ends']['kappa']['G'], got['figure']['kappa']['G'])
        self.assertEqual(beside['group_ends']['kappa']['S'], got['figure']['kappa']['S'])
        for name, low, high in (('2 to 3', 2, 3), ('4 to 6', 4, 6), ('7 or more', 7, 99)):
            self.assertEqual(beside['by_length'][name],
                             t.figure(t.gaps_of([p for p in parts if low <= p['sentences'] <= high])))
        self.assertEqual(sum(x['gaps'] for x in beside['by_length'].values()), got['figure']['gaps'])
        moves = beside['moves']
        self.assertEqual((moves['sentences'], moves['documents']), (28, 2))
        kept = [p for p in parts if p['sentences'] != 3]
        flat = lambda arm, r: [x for p in kept for x in p[arm][r]]
        self.assertEqual(moves['kappa'], {a: mi.kappa(flat(a, 'M'), flat(a, 'D')) for a in 'GS'})
        self.assertEqual(moves['difference'], moves['kappa']['G'] - moves['kappa']['S'])
        self.assertEqual(len(moves['interval']), 2)

    def test_one_sentence_runs_between_two_runs_of_one_other_move(self):
        rows = [section('a', 5, 3, 3)]
        got = self.summary(rows, {('S', 'M', 0, 0): 'rrdrr', ('S', 'D', 0, 0): 'rrdde', ('G', 'M', 0, 0): 'rrorr',
                                  ('G', 'D', 0, 0): 'rdrdr', ('S', 'M', 0, 1): 'rde', ('S', 'D', 0, 2): None})
        self.assertEqual(got['beside']['one_sentence_runs'], dict(S=dict(M=1, D=1), G=dict(M=1, D=4)))

    def test_s_here_against_s_in_mv26_on_the_gaps_in_both(self):
        before = [dict(M=['report', 'report', 'explain', 'report'], D=['report'] * 4), None]
        rows = [section('a', 4, 3, before=before),
                section('b', 2, before=[dict(M=['report', None], D=['report', 'explain'])])]
        got = self.summary(rows, {('S', 'M', 0, 0): 'rrde', ('S', 'D', 1, 0): 'rd', ('G', 'M', 0, 0): None})
        again = got['beside']['against_mv26']
        self.assertEqual(again['M'], dict(gaps=3, documents=1, kappa=1.0))  # G and the other reader play no part
        self.assertEqual((again['D']['gaps'], again['D']['documents']), (4, 2))
        self.assertAlmostEqual(again['D']['kappa'], mi.kappa([True] * 4, [False, False, False, True]))

    def test_the_main_figure_without_each_document_in_turn(self):
        rows = [section('b', 5), section('a', 5), section('c', 4)]
        said = {('S', 'M', 0, 0): 'rrddd', ('S', 'M', 1, 0): 'rrrdd', ('G', 'D', 1, 0): 'rrdrd',
                ('S', 'D', 0, 0): 'rrdrd', ('G', 'D', 0, 0): 'rdddd', ('G', 'M', 2, 0): 'rrrd'}
        got = self.summary(rows, said)
        gaps = t.gaps_of(t.paragraphs_of(rows, planted(
            rows, lambda a, r, i, j, n: said.get((a, r, i, j), ('rd' * 7)[:n]))))
        want = [t.figure([g for g in gaps if g['doc'] != doc]) for doc in 'abc']
        self.assertEqual(got['beside']['without_document'], [
            dict(document=i, gaps=x['gaps'], difference=x['difference']) for i, x in enumerate(want, 1)])


class FakeReader:
    """Answers in the form the prompt asks for; ``script`` holds replies or errors that come first."""
    def __init__(self, provider, log):
        self.provider, self.log, self.script, self.last_failure_meta = provider, log, [], None

    def __call__(self, prompt, temperature=None):
        self.log.append((self.provider, prompt))
        assert temperature == 0
        self.last_failure_meta = None
        if self.script:
            got = self.script.pop(0)
            if isinstance(got, BaseException):
                self.last_failure_meta = dict(kind=str(got))
                raise got
            return got
        n = len(re.findall(r'^\d+\. SENTENCE: ', prompt, re.M))
        return f'1-{n}: report' if DIVIDE in prompt else '\n'.join(f'{i}: report' for i in range(1, n + 1))


class StageTests(unittest.TestCase):
    """The real freeze, sending and reading code on files; MV-16's record checks and the views are invented.

    MV-26 drew four sections; b's has no paragraph of two frame sentences. Asked: paragraphs of 5, 3, 2, 12, 4 and 3
    sentences in three sections of two documents."""

    SIZES = {('a', 's0'): (5, 1, 0, 3), ('b', 's0'): (1, 1), ('a', 's1'): (2, 12), ('c', 's0'): (1, 4, 3),
             ('practice', 's0'): (1, 7, 2), ('practice', 's1'): (2,)}
    DRAWN = [('c', 's0'), ('b', 's0'), ('a', 's1'), ('a', 's0')]

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out, self.record = self.root/'moves/mv28', self.root/'move_groups.json'
        self.sections, self.views = {}, {}
        for key, sizes in self.SIZES.items():
            text = [f'Kettle {key[0]} {key[1]} thing {i}.' for i in range(sum(sizes))]
            self.sections[key] = dict(sentences=[f'{key}-{i}' for i in range(len(text))])
            at, paragraphs = 0, []
            for n in sizes:
                paragraphs.append(dict(text=' '.join(text[at:at + n]) + ' Unframed.', frame=text[at:at + n]))
                at += n
            self.views[key] = dict(heading='Glazes', paragraphs=paragraphs)
        paths = {k: self.root/k for k in ('frame.jsonl', 'inventory')}
        paths['frame.jsonl'].write_text('{}')
        paths['inventory'].write_text(json.dumps(INVENTORY))
        prior = dict(development=[['practice', 's0'], ['practice', 's1']], record_sha256='fixture')
        for name in ('zones2-r313', 'mv26-r313'):
            (self.root/'moves'/name).mkdir(parents=True)
        (self.root/'moves/zones2-r313/freeze.json').write_text(json.dumps(prior))
        self.write_mv26()
        rec = {'inputs': {k: dict(path=str(p), sha256=mz.ec.sha256(p)) for k, p in paths.items()}}
        self.patch = lambda *a, **k: self.enterContext(mock.patch.object(*a, **k))
        self.patch(mz, '_stage_setup', return_value=(rec, prior, self.sections, paths))
        self.patch(mz, 'section_views',
                   side_effect=lambda root, record, sections, keys: {k: self.views[k] for k in keys})
        self.patch(t, 'MV26_SHA256', {n: mz.ec.sha256(self.root/'moves/mv26-r313'/n) for n in t.MV26_SHA256})
        self.patch(t, 'MV26_ASKED', dict(drawn=4, sentences=9, gaps=7))
        self.patch(t, 'POPULATION', dict(paragraphs=6, sentences=29, gaps=23, sections=3, documents=2, longest=12))
        self.patch(t, 'FIRST_REQUESTS', 24)
        self.merged = self.patch(t.base, 'on_main', return_value=True)
        self.sent, self.readers = [], {}

        def cloud_model(provider, **settings):
            self.readers.setdefault(provider, FakeReader(provider, self.sent)).settings = settings
            return self.readers[provider]
        self.factory = self.patch(tp, 'cloud_model', side_effect=cloud_model)

    def write_mv26(self):
        """Asked there: c's paragraph of 4 (sentences 1 to 4) and a s0's of 5, in chunks of 2 (M) and 3 (D) items."""
        freeze = dict(
            drawn=self.DRAWN, chunks=dict(M=2, D=3),
            sections=[dict(section=['c', 's0'], order=['R', 'S', 'W'],
                           paragraphs=[dict(start=1, window=[1, 3], random=[3, 1])]),
                      dict(section=['a', 's0'], order=['S', 'W', 'R'],
                           paragraphs=[dict(start=0, window=[2, 1, 2], random=[1, 2, 2])])])
        names, self.mv26, log = mw.MOVES, {}, [dict(event='outcome', arm='smoke_M', job=0, labels=['support'])]
        jobs = dict(smoke_M=1, smoke_D=1)
        for r, width in freeze['chunks'].items():
            job = 0
            for s in freeze['sections']:
                for arm in s['order']:
                    n = sum(s['paragraphs'][0]['window']) if arm == 'S' else len(
                        s['paragraphs'][0]['window' if arm == 'W' else 'random'])
                    labels = [names[(ord(r) + i * i + n) % 8] if arm == 'S' else 'other' for i in range(n)]
                    if (r, arm, n) == ('D', 'S', 5):
                        labels[3:] = [None, None]  # a job of MV-26 without an outcome
                    if arm == 'S':
                        self.mv26.setdefault((s['section'][0], s['paragraphs'][0]['start']), {})[r] = labels
                    for at in range(0, n, width):
                        log += [dict(event='sent', arm=r, job=job),
                                dict(event='outcome', arm=r, job=job, labels=labels[at:at + width])]
                        job += 1
            jobs[r] = job
        folder = self.root/'moves/mv26-r313'
        (folder/'freeze.json').write_text(json.dumps(dict(freeze, jobs=jobs)))
        digest = mz.ec.sha256(folder/'freeze.json')
        (folder/'requests.jsonl').write_text(''.join(json.dumps(dict(e, freeze_sha256=digest)) + '\n' for e in log))

    def prepare(self):
        frozen = t.freeze(self.root, self.out)
        self.confirm()
        return frozen

    def confirm(self, **overrides):
        self.record.write_text(json.dumps(dict(
            gate='move_groups', opt_in='MV-28 under D-019', confirmed_by='fixture', threshold='test', metric='test',
            confirmed_at='2026-12-13T00:00:00Z', freeze_sha256=mz.ec.sha256(self.out/'freeze.json'),
            module_sha256=mz.ec.sha256(t.__file__)) | overrides))

    def stage(self, stage):
        return t.run(stage, self.root, self.out, self.root, sleep=lambda _: None)

    def journal(self):
        return [json.loads(x) for x in (self.out/'requests.jsonl').read_text().splitlines()]

    def first_job(self, reader, arm):
        return next(i for i, j in enumerate(t._build(self.root).jobs[reader]) if j.arm == arm)

    def test_freeze_holds_the_population_the_orders_and_the_hashes_and_no_text(self):
        frozen = self.prepare()
        self.assertEqual((frozen['row'], frozen['population']), ('MV-28', t.POPULATION))
        self.assertEqual((frozen['first_requests'], frozen['jobs']), (24, dict(smoke_M=1, smoke_D=1, M=12, D=12)))
        self.assertEqual(frozen['seeds'], dict(order=28002, interval=28003))
        self.assertEqual((frozen['caps'], frozen['smoke_caps'], frozen['attempts'], frozen['draws']),
                         (dict(cloud=2200), dict(cloud=4), 3, 2000))
        self.assertEqual(frozen['bars'], dict(unanswered=.10, gain=.05, cut_share_floor=.5, ruled_out=.10))
        self.assertEqual(frozen['module_sha256'], mz.ec.sha256(t.__file__))
        for name in ('move_segments.py', 'move_windows.py', 'moves_targets.py', 'moves_zones.py',
                     'moves_inventory.py', 'trial_provider.py'):
            self.assertIn(name, frozen['reused_sha256'])
        self.assertEqual(set(frozen['prompts_sha256']), set(frozen['jobs']))
        self.assertEqual(set(frozen['templates_sha256']), {'S', 'G'})
        self.assertEqual({n: frozen['inputs_sha256'][f'mv26_{n}'] for n in t.MV26_SHA256}, t.MV26_SHA256)
        self.assertEqual([(*s['section'], [(p['start'], p['sentences']) for p in s['paragraphs']])
                          for s in frozen['sections']],
                         [('c', 's0', [(1, 4), (5, 3)]), ('a', 's1', [(0, 2), (2, 12)]),
                          ('a', 's0', [(0, 5), (6, 3)])])  # MV-26's order of drawing
        text = (self.out/'freeze.json').read_text()
        for word in ('Kettle', 'Glazes', 'thing'):
            self.assertNotIn(word, text)
        with self.assertRaisesRegex(SystemExit, 'exists'):
            t.freeze(self.root, self.out)
        self.factory.assert_not_called()

    def test_freeze_stops_on_other_counts_other_files_or_too_many_requests(self):
        sha = t.MV26_SHA256
        for name, value, why in (('POPULATION', dict(t.POPULATION, gaps=24), 'population'),
                                 ('MV26_ASKED', dict(t.MV26_ASKED, gaps=8), 'MV-26'),
                                 ('FIRST_REQUESTS', 23, 'request'), ('STOP_REQUESTS', 23, 'pass 23'),
                                 ('MV26_SHA256', dict(sha, **{'freeze.json': 'x'}), 'MV-26'),
                                 ('MV26_SHA256', dict(sha, **{'requests.jsonl': 'x'}), 'MV-26')):
            with self.subTest(name), mock.patch.object(t, name, value), self.assertRaisesRegex(SystemExit, why):
                t.freeze(self.root, self.out)
        self.assertEqual(t.STOP_REQUESTS, 1800)
        self.assertFalse(self.out.exists())

    def test_a_section_whose_view_lost_a_sentence_stops_the_freeze(self):
        self.views['a', 's0']['paragraphs'][1]['frame'].pop()
        with self.assertRaisesRegex(SystemExit, 'number of sentences'):
            t.freeze(self.root, self.out)

    def test_one_request_holds_one_paragraph_in_the_rows_order_the_same_for_both_readers(self):
        self.prepare()
        plan, rendered = t._build(self.root), mi.render_inventory(INVENTORY)
        rng, want = np.random.default_rng(28002), []
        for key, paragraphs in ((('c', 's0'), [(1, 5), (5, 8)]), (('a', 's1'), [(0, 2), (2, 14)]),
                                (('a', 's0'), [(0, 5), (6, 9)])):  # b's section draws nothing
            for arm in [('S', 'G')[i] for i in rng.permutation(2)]:
                want += [(key, arm, chunk) for chunk in paragraphs]
        for reader in 'MD':
            jobs = plan.jobs[reader]
            self.assertEqual([(j.section, j.arm) for j in jobs], [w[:2] for w in want])
            self.assertEqual([j.prompt for j in jobs],
                             [t.prompt(self.views[key], chunk, rendered, arm) for key, arm, chunk in want])
        for (key, _, (low, high)), job in zip(want, plan.jobs['M'], strict=True):
            asked = re.findall(r'^(\d+)\. SENTENCE: Kettle \w+ \w+ thing (\d+)\.$', job.prompt, re.M)
            self.assertEqual(asked, [(str(i), str(k)) for i, k in enumerate(range(low, high), 1)])
            self.assertEqual(job.chunk[1] - job.chunk[0], high - low)

    def test_mv26s_single_labels_stand_beside_their_paragraphs(self):
        rows = t._build(self.root).rows
        got = {(s['section'][0], p['start']): b for s in rows for p, b in zip(s['paragraphs'], s['before']) if b}
        self.assertEqual(got, self.mv26)
        self.assertNotIn('before', json.dumps(self.prepare()))

    def test_request_stages_and_read_refuse_without_the_record_on_main_the_freeze_or_this_module(self):
        self.prepare()
        for stage in ('smoke', 'cloud', 'read'):
            self.record.unlink()
            with self.assertRaisesRegex(SystemExit, 'move_groups'):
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
            with mock.patch.dict(t.SEEDS, order=1), self.assertRaisesRegex(SystemExit, 'rebuilt'):
                self.stage(stage)
        self.factory.assert_not_called()
        self.assertFalse((self.out/'requests.jsonl').exists())

    def test_smoke_is_g_on_the_first_paragraph_of_two_or_more_per_reader_and_the_pass_waits_for_it(self):
        self.prepare()
        with self.assertRaisesRegex(SystemExit, 'smoke'):
            self.stage('cloud')
        self.assertFalse(self.sent)
        self.assertTrue(self.stage('smoke')['complete'])
        self.assertEqual([p for p, _ in self.sent], ['minimax', 'deepseek'])
        for _, prompt in self.sent:
            self.assertIn(DIVIDE, prompt)
            self.assertEqual(re.findall(r'^\d+\. SENTENCE: Kettle practice s0 thing (\d+)', prompt, re.M),
                             [str(i) for i in range(1, 8)])

    def test_one_pass_sends_every_job_once_minimax_first_and_reads_once(self):
        self.prepare()
        for stage in ('smoke', 'smoke', 'cloud', 'cloud'):
            self.assertTrue(self.stage(stage)['complete'])
        self.assertEqual([p for p, _ in self.sent], ['minimax', 'deepseek'] + ['minimax'] * 12 + ['deepseek'] * 12)
        for provider, reader in self.readers.items():
            self.assertEqual(reader.settings, mz.SETTINGS_2[provider])
        got = self.stage('read')
        self.assertEqual(got, json.loads((self.out/'results.json').read_text()))
        self.assertEqual((got['row'], got['freeze_sha256']), ('MV-28', mz.ec.sha256(self.out/'freeze.json')))
        self.assertEqual(got['counts']['M'], dict(requests=12, attempts=12, failed_jobs=0, length_cuts=0))
        self.assertEqual((got['figure']['gaps'], got['figure']['documents'], got['number']), (23, 2, 4))
        with self.assertRaisesRegex(SystemExit, 'exists'):
            self.stage('read')

    def test_every_label_lands_on_its_arm_reader_section_and_sentence(self):
        self.prepare()
        self.stage('smoke')

        def label(provider, arm, doc, k, i):
            return mw.MOVES[(3 * (provider == 'minimax') + 5 * (arm == 'G') + ord(doc) + int(k) + int(i) // 2) % 8]

        def answer(reader, prompt, temperature=None):
            arm = 'G' if DIVIDE in prompt else 'S'
            asked = re.findall(r'^(\d+)\. SENTENCE: Kettle (\w+) s(\d+) thing (\d+)\.$', prompt, re.M)
            return '\n'.join(f'{n}: {label(reader.provider, arm, doc, k, i)}' for n, doc, k, i in asked)
        with mock.patch.object(FakeReader, '__call__', answer), \
                mock.patch.object(t.base, 'summarize', side_effect=t.base.summarize) as read:
            self.stage('cloud')
            self.stage('read')
        rows, labels = read.call_args.args
        for arm in 'SG':
            for r, provider in (('M', 'minimax'), ('D', 'deepseek')):
                for s, got in zip(rows, labels[arm][r], strict=True):
                    at = [i for p in s['paragraphs'] for i in range(p['start'], p['start'] + p['sentences'])]
                    self.assertEqual([x[0] if arm == 'G' else x for x in got],
                                     [label(provider, arm, s['section'][0], s['section'][1][1:], i) for i in at])

    def test_a_job_without_a_readable_answer_in_three_attempts_leaves_its_paragraph_unanswered(self):
        self.prepare()
        self.stage('smoke')
        arm = t._build(self.root).jobs['M'][0].arm
        self.readers['minimax'].script = ['no', tp.TrialProviderError('length'), '1: report\n9: report']
        self.assertTrue(self.stage('cloud')['complete'])
        first = [e for e in self.journal() if (e['arm'], e['job']) == ('M', 0)]
        self.assertEqual([e['event'] for e in first], ['sent', 'attempt', 'sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual((first[3]['cut'], first[-1]['labels']), (True, [None] * 4))
        got = self.stage('read')
        self.assertEqual(got['unanswered_share'][arm]['M'], 4 / 29)
        self.assertEqual((got['figure']['gaps'], got['number']), (20, 1))

    def test_an_incomplete_group_answer_is_asked_again_and_the_groups_are_kept(self):
        self.prepare()
        self.stage('smoke')
        job = self.first_job('M', 'G')
        ahead = ['\n'.join(f'{i}: report' for i in range(1, n + 1)) for n in (4, 3)] if job else []
        self.readers['minimax'].script = ahead + ['1-3: report', '1-2: report\n3-4: report']
        self.assertTrue(self.stage('cloud')['complete'])
        log = [e for e in self.journal() if (e['arm'], e['job']) == ('M', job)]
        self.assertEqual([e['event'] for e in log], ['sent', 'attempt', 'sent', 'outcome'])
        self.assertEqual(log[-1]['labels'], [['report', 1], ['report', 1], ['report', 2], ['report', 2]])

    def test_resumption_sends_no_finished_job_again(self):
        self.prepare()
        self.stage('smoke')
        self.stage_reply = '1: report\n2: report\n3: report\n4: report'
        self.readers['minimax'].script = [self.stage_reply] + [tp.TrialProviderError('timeout')] * 3
        stop = self.stage('cloud')
        self.assertFalse(stop['complete'])
        self.assertIn('waiting', stop['stop'])
        self.assertIn('timeout', stop['stop'])
        with self.assertRaisesRegex(SystemExit, 'no outcome'):
            self.stage('read')
        done = {(e['arm'], e['job']) for e in self.journal() if e['event'] == 'outcome'}
        at = len(self.journal())
        self.assertTrue(self.stage('cloud')['complete'])
        later = [(e['arm'], e['job']) for e in self.journal()[at:] if e['event'] == 'sent']
        self.assertEqual(len(later), len(set(later)))
        self.assertFalse(done & set(later))
        self.assertEqual(len(done | set(later)), 26)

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
        for engine in (ms.engine, mt):
            self.assertIs(engine.tp, tp)
        self.assertIsNot(type(ms.engine.mz), type(t.engine.mz))
        self.assertEqual((t.engine.GATE, t.engine.CAPS, t.engine.SMOKE_CAPS),
                         ('move_groups', dict(cloud=2200), dict(cloud=4)))

    def test_command_line(self):
        with mock.patch.object(t, 'run', return_value=dict(complete=False, stop='cloud cap')) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(t.main(['cloud']), 2)
            run.assert_called_once_with('cloud')
        rows = [section('a', 4), section('b', 3)]
        result = t.summarize(rows, planted(rows, lambda a, r, i, j, n: 'rdrd'[:n]))
        with mock.patch.object(t, 'run', return_value=result), contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(t.main(['read']), 0)
        shown = json.loads(shown.getvalue())
        for name in ('figure', 'cut_share_floor'):  # reading (3) is never given without them
            self.assertEqual(shown[name], result[name])
        self.assertIn('audit', shown['order'])
        for stage in ([], ['label']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                t.main(stage)


class RecordTests(unittest.TestCase):
    def test_the_record_names_this_module_the_review_the_rule_and_both_prompts(self):
        record = preregistration.require_confirmed(t.GATE)
        self.assertEqual(record['module_sha256'], mz.ec.sha256(t.__file__))
        for text in ('D-034', 'PR #', 'No person confirmed it'):
            self.assertIn(text, record['confirmed_by'])
        self.assertIn('D-019', record['opt_in'])
        for reading in t.READINGS:
            self.assertIn(reading, record['threshold'])
        self.assertEqual((record['caps'], record['seeds'], record['draws']), (t.CAPS, t.SEEDS, t.DRAWS))
        self.assertEqual(record['prompt']['templates'], t.TEMPLATES)


if __name__ == '__main__':
    unittest.main()
