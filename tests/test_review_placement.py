"""OP-01 zones and placement page: synthetic data only, fixed seeds; no corpus, no network."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import numpy as np

from service import review_placement as rp
from service.review_calibration import Refusal


def seq(doc, sec, n):
    return {'doc_key': doc, 'section_key': sec, 'minimax': {'zones': ['frame'] * n},
            'deepseek': {'zones': ['frame'] * n}, 'paragraph_sizes': [3] * n}


def synthetic_report(seed=0, paragraphs=8, size=4, dim=6):
    """Two sections of population paragraphs with vectors near their paragraph's own direction, a few strays."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(paragraphs, dim))
    vecs = []
    for h in range(paragraphs):
        v = centres[h] + 0.4 * rng.normal(size=(size, dim))
        vecs.append(v)
    for h in range(0, paragraphs, 2):  # one stray sentence per even paragraph: it belongs to the next one
        vecs[h][0] = centres[h + 1] + 0.1 * rng.normal(size=dim)
    sections = [0] * (paragraphs // 2) + [1] * (paragraphs - paragraphs // 2)
    paras = []
    for h in range(paragraphs):
        sents = [f'Sentence {h}.{i} says a thing about the matter at hand.' for i in range(size)]
        text = ' '.join(sents)
        spans, at = [], 0
        for s in sents:
            k = text.index(s, at)
            spans.append([k, k + len(s)])
            at = k + len(s)
        paras.append({'text': text, 'sentences': sents, 'spans': spans})
    zones = [{'heading': 'One', 'blocks': [
        zb('First paragraph.', 'frame', 'frame'),
        {'kind': 'gap', 'text': 'A gap paragraph.'},
        zb('Second paragraph.', 'findings', 'method')]},
        {'heading': 'Two', 'blocks': [zb('Third paragraph.', 'verdict', 'verdict')]}]
    return {'zones': zones, 'paragraphs': paras, 'vectors': vecs, 'sections': sections, 'left_out_sentences': 0}


def zb(text, a, b, eligible=True, words=None):
    return {'kind': 'zoned', 'text': text, 'a': a, 'b': b, 'eligible': eligible,
            'words': len(text.split()) if words is None else words}


def prose(n=45, start='The', end='.'):
    """A synthetic paragraph of n words."""
    return ' '.join([start] + ['word'] * (n - 2) + ['last' + end])


CLEAN = {'commit': 'c' * 40, 'dirty': False}


class RuleTest(unittest.TestCase):
    def test_report_rule_two_sections_most_zoned_tie_smallest_key(self):
        lines = [seq('b', 's1', 4), seq('b', 's2', 5),      # 9
                 seq('a', 's3', 6), seq('a', 's4', 3),      # 9, smaller key wins the tie
                 seq('c', 's5', 9), seq('c', 's6', 9), seq('c', 's7', 9),  # three sections: never
                 seq('d', 's8', 20)]                        # one section: never
        got = rp.choose_report(lines)
        self.assertEqual([g['doc_key'] for g in got], ['a', 'b'])
        self.assertEqual(got[0], {'doc_key': 'a', 'sections': 2, 'zoned': 9})

    def test_leave_one_out_home_centroid(self):
        X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        Y = np.array([[5.0, 5.0], [6.0, 4.0], [4.0, 6.0]])
        scored = rp.score_report([X, Y], [0, 0])
        first = next(s for s in scored if s['h'] == 0 and s['i'] == 0)
        loo = X[1:].mean(axis=0)
        want = float(X[0] @ loo / (np.linalg.norm(X[0]) * np.linalg.norm(loo)))
        self.assertAlmostEqual(first['home'], want)
        ym = Y.mean(axis=0)
        self.assertAlmostEqual(first['others'][1], float(X[0] @ ym / (np.linalg.norm(X[0]) * np.linalg.norm(ym))))

    def test_candidates_are_same_section_only(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        for s in scored:
            self.assertTrue(all(r['sections'][j] == r['sections'][s['h']] and j != s['h'] for j in s['others']))

    def test_suggestion_is_exactly_best_not_home_ranked_by_strength(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        sug = rp.find_suggestions(scored)
        want = {(s['h'], s['i']) for s in scored if s['others'] and max(s['others'].values()) > s['home']}
        self.assertEqual({(s['h'], s['i']) for s in sug}, want)
        self.assertTrue(want)
        strengths = [s['strength'] for s in sug]
        self.assertEqual(strengths, sorted(strengths, reverse=True))
        for s in sug:
            self.assertEqual(s['x'], max(s['others'], key=s['others'].get))
            self.assertAlmostEqual(s['strength'], s['others'][s['x']] - s['home'])
            self.assertGreater(s['strength'], 0)

    def test_controls_are_home_best_never_suggestions_x_second_best(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        sug = {(s['h'], s['i']) for s in rp.find_suggestions(scored)}
        ctrl = rp.pick_controls(scored, 5, rp.SEED)
        self.assertEqual(len(ctrl), 5)
        self.assertEqual(ctrl, rp.pick_controls(scored, 5, rp.SEED))
        for c in ctrl:
            self.assertNotIn((c['h'], c['i']), sug)
            self.assertGreater(c['home'], max(c['others'].values()))
            self.assertEqual(c['x'], max(c['others'], key=c['others'].get))

    def test_short_supply_gives_what_there_is(self):
        r = synthetic_report()
        scored = rp.score_report(r['vectors'], r['sections'])
        self.assertLessEqual(len(rp.pick_controls(scored, 10 ** 6, rp.SEED)), len(scored))

    def test_display_keeps_dollar_amounts_and_plains_tex(self):
        self.assertEqual(rp.show('paid $50 million in   fines'), 'paid $50 million in fines')
        self.assertEqual(rp.show('into $\\mathrm { X Y }$ programs'), 'into XY programs')

    def test_zone_question_one_choice_when_agreed_two_when_differing(self):
        same = [c['value'] for c in rp.zone_choices('frame', 'frame')]
        diff = [c['value'] for c in rp.zone_choices('findings', 'method')]
        self.assertEqual(same, ['AB', 'neither', 'unsure'])
        self.assertEqual(diff, ['A', 'B', 'neither', 'unsure'])


class PageBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.out, self.root = base / 'out', base / 'root'
        self.report = synthetic_report()
        patch = mock.patch.object(rp, 'code_commit', return_value=CLEAN)
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def frozen(self):
        rp.write_freeze(self.out, {'row': 'OP-01', 'seed': rp.SEED})


class PageTest(PageBase):

    def test_page_carries_no_key(self):
        self.frozen()
        got = rp.build(self.out, self.root, report=self.report)
        html = (self.root / 'pages' / f'{rp.PAGE}.html').read_text()
        key = json.loads(next(self.out.glob(f'key-{rp.PAGE}-*.json')).read_text())
        kinds = [v['kind'] for v in key['items'].values()]
        self.assertIn('control', kinds)
        self.assertIn('suggestion', kinds)
        for word in ('control', 'suggestion', 'strength', '"kind"'):
            self.assertNotIn(word, html.lower().replace('controls', ''))
        data = rp.page_data(rp.PAGE, self.report, rp.arrange(*rp.choose_items(self.report)))
        fields = {tuple(sorted(i)) for i in data['placement']}
        self.assertEqual(len(fields), 1)  # every item has the same fields
        ids = [i['id'] for i in data['placement']]
        self.assertEqual(ids, [f'p{k + 1:02d}' for k in range(len(ids))])
        # order does not group the kinds: over seeds, the controls' positions vary (D-047: 7 items, so one seed
        # may put both controls first by chance)
        sugg, ctrl, _ = rp.choose_items(self.report)
        spots = {tuple(k for k, (kind, _e) in enumerate(rp.arrange(sugg, ctrl, seed)) if kind == 'control')
                 for seed in range(10)}
        self.assertGreater(len(spots), 3)
        self.assertEqual(got['items'], len(ids))

    def test_arrange_is_seeded(self):
        a = rp.arrange(*rp.choose_items(self.report))
        b = rp.arrange(*rp.choose_items(self.report))
        self.assertEqual([(k, e['h'], e['i']) for k, e in a], [(k, e['h'], e['i']) for k, e in b])

    def test_build_refuses_without_freeze(self):
        with self.assertRaises(Refusal):
            rp.build(self.out, self.root, report=self.report)

    def test_build_refuses_existing_page(self):
        self.frozen()
        rp.build(self.out, self.root, report=self.report)
        with self.assertRaises(Refusal):
            rp.build(self.out, self.root, report=self.report)

    def test_build_refuses_root_in_git(self):
        self.frozen()
        repo = Path(self.tmp.name) / 'repo'
        repo.mkdir()
        subprocess.run(['git', 'init', '-q', str(repo)], check=True)
        with self.assertRaises(Refusal):
            rp.build(self.out, repo / 'root', report=self.report)

    def test_freeze_is_once(self):
        self.frozen()
        with self.assertRaises(Refusal):
            self.frozen()

    def test_summary_counts_marks_by_kind(self):
        self.frozen()
        rp.build(self.out, self.root, report=self.report)
        key = json.loads(next(self.out.glob(f'key-{rp.PAGE}-*.json')).read_text())
        zkey = key['zones']
        marks = {}
        for i, v in key['items'].items():
            marks[i] = 'yes' if v['kind'] == 'suggestion' else 'no'
        agreed = [i for i, v in zkey.items() if v['agreed']]
        differing = [i for i, v in zkey.items() if not v['agreed']]
        marks[agreed[0]] = 'AB'
        marks[differing[0]] = 'B'
        answers = self.root / 'answers.json'
        answers.write_text(json.dumps({rp.PAGE: {'page_sha256': key['page_sha256'], 'marks': marks,
                                                 'notes': {'useful': 'more context'}}}))
        got = rp.summary(self.out, answers)
        n_sug = sum(v['kind'] == 'suggestion' for v in key['items'].values())
        self.assertEqual(got['placement']['suggestion']['yes'], n_sug)
        self.assertEqual(got['placement']['control']['no'], len(key['items']) - n_sug)
        self.assertEqual(got['zones']['agreed']['AB'], 1)
        self.assertEqual(got['zones']['agreed']['unanswered'], len(agreed) - 1)
        self.assertEqual(got['zones']['differing']['B'], 1)
        self.assertTrue(got['free_text_written'])
        with self.assertRaises(Refusal):
            answers.write_text(json.dumps({rp.PAGE: {'page_sha256': 'other', 'marks': marks}}))
            rp.summary(self.out, answers)



class EligibleParagraphTest(unittest.TestCase):
    """D-047 rule 1: each condition alone fails an otherwise eligible paragraph."""

    def ok(self, text, prev=None):
        paras = ([prev] if prev is not None else []) + [text]
        return rp.eligible_flags([(0, 's', 1, t) for t in paras])[-1]

    def test_plain_prose_passes(self):
        self.assertTrue(self.ok(prose()))
        self.assertTrue(self.ok('“' + prose()))
        self.assertTrue(self.ok(prose(end='."12')))
        self.assertTrue(self.ok(prose(end='?)')))

    def test_forty_words(self):
        self.assertTrue(self.ok(prose(40)))
        self.assertFalse(self.ok(prose(39)))

    def test_first_character(self):
        self.assertFalse(self.ok(prose(start='the')))
        self.assertFalse(self.ok(prose(start='(The')))

    def test_sentence_end(self):
        self.assertFalse(self.ok(prose(end=',')))
        self.assertFalse(self.ok(prose(end='')))
        self.assertTrue(self.ok(prose(end='!')))

    def test_no_url_no_accessed(self):
        for bad in ('http://x.org', 'https://x.org', 'www.x.org', '(accessed'):
            self.assertFalse(self.ok(prose().replace('word', bad, 1)), bad)

    def test_digit_share(self):
        words = prose(40).split()
        six = words[:1] + ['19%d' % k for k in range(6)] + words[7:]   # 6 of 40 = 15 %: passes
        seven = words[:1] + ['19%d' % k for k in range(7)] + words[8:]  # 7 of 40: fails
        self.assertTrue(self.ok(' '.join(six)))
        self.assertFalse(self.ok(' '.join(seven)))

    def test_list_marker(self):
        for start in ('1.', '12)', 'A.', 'b)'):
            self.assertFalse(self.ok(start + ' ' + prose()), start)

    def test_guard_previous_paragraph(self):
        self.assertFalse(self.ok(prose(), prev=prose(end=',')))
        self.assertTrue(self.ok(prose(), prev='Short heading-like line.'))
        flags = rp.eligible_flags([(0, 's', 1, prose()), (0, 's', 1, '12 A footnote without end'),
                                   (0, 's', 1, '3Another footnote'), (0, 's', 1, prose())])
        self.assertEqual(flags, [True, False, False, True])  # footnotes are skipped by the guard
        flags = rp.eligible_flags([(0, 's', 1, prose(end=',')), (0, 's', 2, prose())])
        self.assertEqual(flags, [False, True])  # first paragraph of a section passes the guard


class EligibleSentenceTest(unittest.TestCase):
    def test_rule_two(self):
        good = 'The report gives its reasons in the second part.'
        self.assertTrue(rp.eligible_sentence(good, [0, len(good)]))
        self.assertFalse(rp.eligible_sentence(good, None))
        self.assertFalse(rp.eligible_sentence('the report gives its reasons in the second part.', [0, 1]))
        self.assertFalse(rp.eligible_sentence('The report gives its reasons in the second part', [0, 1]))
        self.assertFalse(rp.eligible_sentence('The report gives its reasons here.', [0, 1]))
        self.assertFalse(rp.eligible_sentence('The report gives its reasons at https://x.org now.', [0, 1]))
        self.assertTrue(rp.eligible_sentence('“The report gives its reasons in the second part.”', [0, 1]))


class D047RuleTest(unittest.TestCase):
    def test_report_rule_on_eligible_tie_smallest_key(self):
        cands = [{'doc_key': 'b', 'sections': 2, 'zoned': 30, 'eligible': 6},
                 {'doc_key': 'c', 'sections': 2, 'zoned': 10, 'eligible': 9},
                 {'doc_key': 'a', 'sections': 2, 'zoned': 12, 'eligible': 9}]
        self.assertEqual([c['doc_key'] for c in rp.rank_eligible(cands)], ['a', 'c', 'b'])

    def zones(self):
        blocks = []
        for k in range(12):
            blocks.append(zb(prose(), 'frame', 'frame', eligible=k % 3 != 1))  # 1, 4, 7, 10 ineligible
            blocks.append({'kind': 'gap', 'text': 'grey'})
        long = zb(prose(151), 'frame', 'frame', words=151)
        return [{'heading': 'One', 'blocks': blocks[:8] + [long] + blocks[8:]},
                {'heading': 'Two', 'blocks': [zb(prose(), 'frame', 'method')]}]

    def test_zones_first_eight_eligible_short_with_gap_lines(self):
        shown = rp.select_zoned(self.zones())
        zoned = [b for s in shown for b in s['blocks'] if b['kind'] == 'zoned']
        self.assertEqual(len(zoned), 8)
        self.assertTrue(all(b['eligible'] and b['words'] <= 150 for b in zoned))
        first = shown[0]['blocks']
        self.assertEqual(first[0]['kind'], 'zoned')
        self.assertEqual(first[1], {'kind': 'gap', 'text': '3 paragraphs not shown', 'n': 3})
        # between the 3rd shown (k=3) and 4th (k=5): gap, k=4, gap, the long one? no: long sits after k=3's gap
        self.assertEqual(first[5]['text'], '4 paragraphs not shown')
        self.assertTrue(all(b['kind'] == 'gap' for s in shown for b in s['blocks'][1::2]))

    def test_zones_fewer_when_report_has_fewer(self):
        z = [{'heading': 'One', 'blocks': [zb(prose(), 'a', 'a'), zb(prose(), 'a', 'b', eligible=False)]}]
        shown = rp.select_zoned(z)
        self.assertEqual(sum(b['kind'] == 'zoned' for s in shown for b in s['blocks']), 1)

    def test_neither_reads_neither_of_these(self):
        self.assertIn({'value': 'neither', 'label': 'neither of these'}, rp.zone_choices('a', 'b'))

    def test_population_keeps_eligible_paragraphs_only(self):
        flags = [True, False, True]
        groups = {('s', 0): [0, 1, 2], ('s', 1): [3, 4, 5], ('s', 2): [6, 7, 8]}
        kept, left = rp.population(groups, flags)
        self.assertEqual(kept, [('s', 0), ('s', 2)])
        self.assertEqual(left, 3)

    def test_placement_five_and_two_bounded_disjoint(self):
        r = synthetic_report(paragraphs=10, size=5)
        r['paragraphs'][3]['text'] = prose(151)  # too long: never home or X
        r['paragraphs'][5]['spans'][1] = None     # sentence not found: never shown
        sugg, ctrl, _ = rp.choose_items(r)
        self.assertLessEqual(len(sugg), 5)
        self.assertEqual(len(ctrl), 2)
        self.assertTrue(sugg)
        both = sugg + ctrl
        self.assertFalse({(s['h'], s['i']) for s in sugg} & {(c['h'], c['i']) for c in ctrl})
        for e in both:
            self.assertNotIn(3, (e['h'], e['x']))
            self.assertNotEqual((e['h'], e['i']), (5, 1))
        scored = rp.score_report(r['vectors'], r['sections'])
        allowed = [s for s in rp.find_suggestions(scored) if rp.showable(r, s)]
        self.assertEqual([(s['h'], s['i']) for s in sugg], [(s['h'], s['i']) for s in allowed[:5]])


class D047PageTest(PageBase):
    def big_report(self):
        r = synthetic_report()
        r['zones'] = [{'heading': 'One', 'blocks': [zb(prose(150), 'a', 'a') for _ in range(9)]}]
        return r

    def test_budget_and_counts_on_page(self):
        self.frozen()
        got = rp.build(self.out, self.root, report=synthetic_report())
        self.assertEqual(got['marks'], got['zoned'] + got['items'])
        self.assertLessEqual(got['displayed_words'], 2600)
        self.assertIn('displayed_words_with_repeats', got)
        self.assertGreater(got['displayed_words_with_repeats'], got['displayed_words'])
        html = (self.root / 'pages' / f'{rp.PAGE}.html').read_text()
        self.assertIn('10 to 12 minutes', html)
        self.assertIn('fixed rule from counts', html)

    def test_build_refuses_over_word_budget(self):
        self.assertEqual(rp.WORD_BUDGET, 2600)
        self.frozen()
        with mock.patch.object(rp, 'WORD_BUDGET', 1000), self.assertRaises(Refusal) as cm:
            rp.build(self.out, self.root, report=self.big_report())
        self.assertIn('words', str(cm.exception))
        self.assertFalse((self.root / 'pages' / f'{rp.PAGE}.html').exists())

    def test_definitions_once(self):
        data = rp.page_data(rp.PAGE, self.big_report(), [])
        self.assertTrue(data['definitions'])
        for s in data['sections']:
            for b in s['blocks']:
                self.assertNotIn('definition', b)

    def test_key_per_build_and_summary_picks_matching(self):
        self.frozen()
        rp.build(self.out, self.root, report=self.report)
        root2 = Path(self.tmp.name) / 'root2'
        rp.build(self.out, root2, report=self.big_report())
        keys = sorted(self.out.glob(f'key-{rp.PAGE}-*.json'))
        self.assertEqual(len(keys), 2)
        for k in keys:
            sha = json.loads(k.read_text())['page_sha256']
            self.assertTrue(k.name.endswith(sha[:12] + '.json'))
            answers = Path(self.tmp.name) / 'answers.json'
            answers.write_text(json.dumps({rp.PAGE: {'page_sha256': sha, 'marks': {}}}))
            self.assertIn('placement', rp.summary(self.out, answers))
        answers.write_text(json.dumps({rp.PAGE: {'page_sha256': 'f' * 64, 'marks': {}}}))
        with self.assertRaises(Refusal):
            rp.summary(self.out, answers)

    def test_key_written_before_register(self):
        self.frozen()
        with mock.patch.object(rp, '_register', side_effect=ValueError), self.assertRaises(Refusal):
            rp.build(self.out, self.root, report=self.report)
        self.assertEqual(len(list(self.out.glob(f'key-{rp.PAGE}-*.json'))), 1)

    def test_build_refuses_dirty_checkout_and_records_commit(self):
        self.frozen()
        with mock.patch.object(rp, 'code_commit', return_value={'commit': 'c' * 40, 'dirty': True}):
            with self.assertRaises(Refusal):
                rp.build(self.out, self.root, report=self.report)
        rp.build(self.out, self.root, report=self.report)
        key = json.loads(next(self.out.glob(f'key-{rp.PAGE}-*.json')).read_text())
        self.assertEqual(key['code'], CLEAN)

    def test_code_commit_reads_git(self):
        got = rp.code_commit()
        self.assertEqual(len(got['commit']), 40)
        self.assertIn(got['dirty'], (True, False))

    def test_missing_converted_folder_is_refusal(self):
        missing = Path(self.tmp.name) / 'no-such-folder'
        self.frozen()
        with mock.patch.object(rp, 'CONVERTED', missing), mock.patch.object(rp, '_check_inputs', return_value={}):
            with self.assertRaises(Refusal) as cm:
                rp.freeze(Path(self.tmp.name) / 'out-x')
            self.assertIn(str(missing), str(cm.exception))
            with self.assertRaises(Refusal) as cm:
                rp.build(self.out, self.root)
            self.assertIn(str(missing), str(cm.exception))


class DisplayTest(unittest.TestCase):
    def test_lone_dollar_never_opens(self):
        for t in ('paid $50 for a_b later', 'paid $5 and x^2 {here}', 'costs $5, a_b, and $6 more'):
            self.assertEqual(rp.show(t), t)

    def test_closed_tex_span_and_prime(self):
        self.assertEqual(rp.show('let $x_{1}$ be'), 'let x1 be')
        self.assertEqual(rp.show("so $f^{\\prime}$ holds"), "so f' holds")
        self.assertEqual(rp.show("so $f'$ holds"), "so f' holds")


if __name__ == '__main__':
    unittest.main()


class D047Rule6ExactTest(unittest.TestCase):
    """Repair A108-2: a text shown twice is counted once (the item's sentence counts in its home paragraph)."""

    @staticmethod
    def data(sentence, home, other='Other paragraph words here.', pad=0):
        return {'intro': [' '.join(['w'] * pad)], 'definitions': [], 'sections': [],
                'placement': [{'sentence': sentence, 'home': {'text': home, 'span': None}, 'other': {'text': other}}]}

    def test_sentence_found_in_home_counted_once(self):
        s = 'This sentence has exactly seven words.'
        d = self.data(s, 'Start here. ' + s + ' End.')
        self.assertEqual(rp.displayed_words(d), 0 + 2 + 6 + 1 + 4)
        self.assertEqual(rp.displayed_words(d, repeats=True), 0 + 6 + 2 + 6 + 1 + 4)

    def test_sentence_not_in_home_still_counted(self):
        d = self.data('A sentence absent from home.', 'Home text only.')
        self.assertEqual(rp.displayed_words(d), 5 + 3 + 4)

    def test_refusal_uses_budget_count_and_2601_refused(self):
        s = 'One two three four five six seven eight nine ten.'
        home = s + ' Tail.'
        for pad, refused in ((2600 - 11 - 4, False), (2601 - 11 - 4, True)):
            d = self.data(s, home, pad=pad)
            self.assertEqual(rp.displayed_words(d), pad + 11 + 4)
            if refused:
                with self.assertRaises(Refusal) as cm:
                    rp.check_budget(d)
                self.assertIn('2601', str(cm.exception))
            else:
                got = rp.check_budget(d)
                self.assertEqual(got, (2600, 2610))
