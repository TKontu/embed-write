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
    return with_source({'zones': zones, 'paragraphs': paras, 'vectors': vecs, 'sections': sections,
                        'left_out_sentences': 0})


def with_source(r):
    """The whole synthetic report in reading order: the zones' sections, then the population paragraphs. Sets the
    source paragraph index of every zones block and population paragraph, as the loader does."""
    blocks, n = [], 0
    for sec in r['zones']:
        blocks.append({'heading': 2, 'text': sec['heading']})
        for b in sec['blocks']:
            b['index'] = n
            blocks.append({'index': n, 'look': 'text', 'text': b['text']})
            n += 1
    blocks.append({'heading': 2, 'text': 'An empty section'})
    blocks.append({'heading': 2, 'text': 'The rest'})
    for q in r['paragraphs']:
        q['index'] = n
        blocks.append({'index': n, 'look': 'text', 'text': q['text']})
        n += 1
    r['source'] = blocks
    return r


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
            self.assertNotIn(word, html.lower().replace(rp.TOP[2].lower(), '').replace('such suggestions', ''))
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
        self.assertEqual(first[1], {'kind': 'gap', 'text': '3 paragraphs not shown', 'n': 3, 'kinds': ['filter', 'nolabel']})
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
        return with_source(r)

    def test_budget_and_counts_on_page(self):
        self.frozen()
        got = rp.build(self.out, self.root, report=synthetic_report())
        self.assertEqual(got['marks'], got['zoned'] + got['items'])
        self.assertLessEqual(got['displayed_words'], 2800)
        self.assertIn('displayed_words_with_repeats', got)
        self.assertGreater(got['displayed_words_with_repeats'], got['displayed_words'])
        html = (self.root / 'pages' / f'{rp.PAGE}.html').read_text()
        self.assertIn('about 15 minutes', html)  # repair A108-3 item B1
        self.assertIn('fixed rule from counts', html)

    def test_build_refuses_over_word_budget(self):
        self.assertEqual(rp.WORD_BUDGET, 2800)  # repair A108-4: rule 6 amended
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

    def test_refusal_uses_budget_count_and_2801_refused(self):
        s = 'One two three four five six seven eight nine ten.'
        home = s + ' Tail.'
        for pad, refused in ((2800 - 11 - 4, False), (2801 - 11 - 4, True)):
            d = self.data(s, home, pad=pad)
            self.assertEqual(rp.displayed_words(d), pad + 11 + 4)
            if refused:
                with self.assertRaises(Refusal) as cm:
                    rp.check_budget(d)
                self.assertIn('2801', str(cm.exception))
            else:
                got = rp.check_budget(d)
                self.assertEqual(got, (2800, 2810))


class Repair3DisplayTest(unittest.TestCase):
    """Repair A108-3, rules A1 to A6: inside a closed math span no symbol is deleted."""

    def test_a1_greek_letters(self):
        self.assertEqual(rp.show('let $\\alpha$ be'), 'let α be')
        self.assertEqual(rp.show('so $\\beta _ { 1 }$ and $\\Delta x$ and $\\varepsilon$'), 'so β1 and Δx and ε')
        self.assertEqual(rp.show('$\\Omega$ $\\omega$ $\\varphi$ $\\Sigma$'), 'Ω ω φ Σ')

    def test_a2_operators(self):
        self.assertEqual(rp.show('$a \\times b$'), 'a × b')
        self.assertEqual(rp.show('$p \\leq 0.05$ and $n \\to \\infty$'), 'p ≤ 0.05 and n → ∞')
        # the converted Markdown escapes TeX's own escapes once (experiments.epistemic_frame.unescape)
        self.assertEqual(rp.show('$5 \\\\% \\times 2$'), '5 % × 2')

    def test_a3_formatting_dropped_argument_kept_and_joined(self):
        self.assertEqual(rp.show('the $\\mathrm { G D P }$ rose'), 'the GDP rose')
        self.assertEqual(rp.show('$\\left( x \\right)$'), '( x )')
        self.assertEqual(rp.show('$a \\\\, b$'), 'ab')

    def test_a4_fractions(self):
        self.assertEqual(rp.show('$\\frac{a}{b}$'), 'a/b')
        self.assertEqual(rp.show('$\\frac{a+b}{c \\cdot d}$'), '(a+b)/(c · d)')
        self.assertEqual(rp.show('$\\frac{1}{2}$ of it'), '1/2 of it')

    def test_a5_unknown_command_shown_by_name(self):
        self.assertEqual(rp.show('$\\foo x$'), 'foo x')
        self.assertEqual(rp.show('$\\log y$'), 'log y')

    def test_a6_exponents(self):
        self.assertEqual(rp.show('$x^{2}$'), 'x^2')
        self.assertEqual(rp.show('$x ^ 2$'), 'x^2')
        self.assertEqual(rp.show('$x^{a+b}$'), 'x^(a+b)')
        self.assertEqual(rp.show('end.$^{3}$ Next'), 'end.^3 Next')
        self.assertEqual(rp.show('$H _ { 0 }$'), 'H0')
        self.assertEqual(rp.show("$f^{\\prime}$"), "f'")

    def test_a7_dollar_amounts_still_untouched(self):
        for t in ('paid $50 for a_b later', 'costs $5, a_b, and $6 more'):
            self.assertEqual(rp.show(t), t)


class Repair3BoundTest(unittest.TestCase):
    """The review's gap: the 150-word bound is inclusive, for a zoned and for a placement paragraph."""

    def test_zoned_150_shown_151_not(self):
        z = [{'heading': 'One', 'blocks': [zb(prose(150), 'a', 'a'), zb(prose(151), 'a', 'a')]}]
        shown = [b['words'] for s in rp.select_zoned(z) for b in s['blocks'] if b['kind'] == 'zoned']
        self.assertEqual(shown, [150])

    def test_placement_150_shown_151_not(self):
        r = synthetic_report()
        e = {'h': 0, 'i': 1, 'x': 1}
        r['paragraphs'][1]['text'] = prose(150)
        self.assertTrue(rp.showable(r, e))
        r['paragraphs'][1]['text'] = prose(151)
        self.assertFalse(rp.showable(r, e))
        r['paragraphs'][1]['text'] = prose(150)
        home = r['paragraphs'][0]
        s = home['sentences'][1]
        home['text'] = prose(150 - len(s.split())) + ' ' + s
        home['spans'][1] = [home['text'].index(s), len(home['text'])]
        self.assertEqual(rp.words(home['text']), 150)
        self.assertTrue(rp.showable(r, e))
        home['text'] = 'Extra ' + home['text']
        self.assertFalse(rp.showable(r, e))


class Repair3PageTest(PageBase):
    """Repair A108-3, B1 to B6."""

    def setUp(self):
        super().setUp()
        first = Path(self.tmp.name) / 'first-freeze.json'
        first.write_text(json.dumps({'report': {'doc_key': 'first'}}))
        patch = mock.patch.object(rp, 'FIRST_FREEZE', first)
        patch.start()
        self.addCleanup(patch.stop)

    def frozen3(self, key='synthetic'):
        rp.write_freeze(self.out, {'row': 'OP-01', 'seed': rp.SEED, 'report': {'doc_key': key},
                                   'candidates': [{'eligible': 3}, {'eligible': 2}, {'eligible': 1}]})

    def page(self):
        return (self.root / 'pages' / f'{rp.PAGE}.html').read_text()

    def test_b1_fifteen_minutes(self):
        self.frozen3()
        rp.build(self.out, self.root, report=self.report)
        self.assertIn('It takes about 15 minutes.', self.page())
        self.assertNotIn('10 to 12', self.page())

    def test_b2_rule_paragraph_counts(self):
        r = self.report
        r['population_sentences'] = 40
        r['left_out_sentences'] = 8
        r['zones'][0]['blocks'].append(zb(prose(), 'a', 'a', eligible=False))
        lines = rp.intro_lines(r, rp.page_sections(r)[0], {'candidates': [{}, {}, {}]}, [])
        want = ('The report was chosen by a fixed rule from counts, before anyone read it. The rule and its thresholds '
                'were set after an earlier page, built on another report, had been read and had failed its check. The '
                "rule picks the candidate with the most whole paragraphs: 3 of this report's 4 zoned paragraphs pass "
                'the filter and none of the other 2 candidates has more, so this report is cleaner than a typical one. '
                'A mechanical filter for footnotes, lists and broken fragments left 1 of its 4 zoned paragraphs out '
                'of the zone questions and 8 of 40 sentences out of the placement questions.')
        self.assertEqual(lines[0], want)

    def test_b2_refuses_the_first_builds_report(self):
        self.frozen3(key='first')
        with self.assertRaises(Refusal) as cm:
            rp.build(self.out, self.root, report=self.report)
        self.assertNotIn('first', str(cm.exception).replace('first build', ''))
        self.assertFalse((self.root / 'pages' / f'{rp.PAGE}.html').exists())

    def test_b3_gap_paragraph_and_trailing_line(self):
        z = [{'heading': 'One', 'blocks': [zb(prose(), 'a', 'a'), {'kind': 'gap', 'text': 'grey'},
                                           zb(prose(), 'a', 'b', eligible=False), zb(prose(), 'a', 'a'),
                                           zb(prose(151), 'a', 'a'), {'kind': 'gap', 'text': 'grey'}]}]
        blocks = rp.select_zoned(z)[0]['blocks']
        self.assertEqual([b['kind'] for b in blocks], ['zoned', 'gap', 'zoned', 'gap'])
        self.assertEqual(blocks[-1]['n'], 2)
        self.assertEqual(blocks[-1]['text'], '2 paragraphs not shown')
        r = self.report
        r['zones'] = z
        with_source(r)
        sections, _ = rp.page_sections(r)
        lines = rp.intro_lines(r, sections, {'candidates': [{}]}, [])
        at = next(k for k, x in enumerate(lines) if x.startswith('Zones: '))
        self.assertTrue(lines[at + 1].startswith('The whole report is shown in reading order, as converted, rough '
                                                 'fragments included. Only the highlighted places need an answer, and '
                                                 '"about 15 minutes" is for those, not for reading the whole report.'))
        for kind in ('filter', 'zone label', '150 words'):
            self.assertIn(kind, lines[at + 1])
        only_filter = [{'heading': 'One', 'blocks': [zb(prose(), 'a', 'a'), zb(prose(), 'a', 'b', eligible=False),
                                                     zb(prose(), 'a', 'a')]}]
        r['zones'] = only_filter
        with_source(r)
        lines = rp.intro_lines(r, rp.page_sections(r)[0], {'candidates': [{}]}, [])
        text = lines[at + 1]
        self.assertIn('filter', text)
        self.assertNotIn('zone label', text)
        self.assertNotIn('150 words', text)

    def test_b4_interval_levels_and_chance_percent(self):
        r = self.report
        lines = ' '.join(rp.intro_lines(r, rp.page_sections(r)[0], {'candidates': [{}]}, []))
        self.assertIn('Kz 0.515, 95 % interval [0.403, 0.621]', lines)
        self.assertIn('55.9 % of the time (95 % interval [52.8, 58.2]), against a mean chance of 21.3 %', lines)
        self.assertNotIn('0.213', lines)

    def test_b5_suggestion_counts(self):
        r = self.report
        lines = rp.intro_lines(r, rp.page_sections(r)[0], {'candidates': [{}]}, [],
                               counts={'shown': 5, 'found': 41, 'scored': 300})
        self.assertTrue(lines[-1].endswith(
            "So many items will be wrong. For most items the machine scored the other paragraph above the sentence's "
            'own paragraph: they are the 5 strongest, with a whole sentence and both paragraphs of 150 words or fewer, '
            'of 41 such suggestions among 300 scored sentences of this report. '
            'Some items are checks the machine did not pick out; nothing marks which.'))

    def test_b6_repeated_home_paragraph(self):
        r = self.report
        sec = rp.page_sections(r)[0]
        part2 = lambda homes: next(x for x in rp.intro_lines(r, sec, {'candidates': [{}]}, homes)
                                   if x.startswith('Placement: '))
        self.assertTrue(part2([0, 1, 2]).endswith('would fit better there.'))
        self.assertTrue(part2([0, 3, 0, 1, 0]).endswith(
            ' One paragraph holds 3 of these sentences.'))
        self.assertIn('Two paragraphs each hold more than one of these sentences (2 and 3)',
                      part2([0, 4, 0, 4, 4]))

    def test_b_build_prints_counts(self):
        self.frozen3()
        got = rp.build(self.out, self.root, report=self.report)
        self.assertIn('It takes about 15 minutes.', self.page())
        self.assertIn('displayed_words', got)
        self.assertIn('scored_with_rivals', got)


class FoldTest(Repair3PageTest):
    """R313/A111: three lines on top; the former intro paragraphs 2 to 8 folded at the bottom."""

    def data(self, r, freeze=None):
        arranged = rp.arrange(*rp.choose_items(r))
        return rp.page_data(rp.PAGE, r, arranged, freeze or {'candidates': [{}, {}]}), arranged

    def test_three_lines_exact(self):
        r = self.report
        data, arranged = self.data(r)
        zoned = sum(1 for s in data['sections'] for b in s['blocks'] if b.get('id'))
        items = len(data['placement'])
        short = ''
        if zoned < rp.ZONES_SHOWN:
            short += f' The rule asks for {rp.ZONES_SHOWN} paragraphs; this report has only {zoned} that pass the filter.'
        if items < rp.SUGGESTIONS + rp.CONTROLS:
            short += f' The rule asks for {rp.SUGGESTIONS + rp.CONTROLS} items; this report gives only {items}.'
        self.assertEqual(data['intro'], [
            f'This is one real report, converted, so rough in places. Only the {zoned} highlighted paragraphs and {items} '
            f'highlighted sentences need an answer, in the bubbles beside them.{short}',
            'It takes about 15 minutes. That is for these only, not for the whole report: "Next unanswered" jumps to them. '
            'Answers save as you go.',
            'The zones are from two LLM readers, the placement items are machine suggestions, and many will be wrong.'])

    def test_made_is_the_fold(self):
        r = self.report
        data, arranged = self.data(r)
        sections, _ = rp.page_sections(r)
        scored = rp.score_report(r['vectors'], r['sections']) if r['vectors'] else []
        counts = {'shown': sum(k == 'suggestion' for k, _e in arranged), 'found': len(rp.find_suggestions(scored)),
                  'scored': sum(bool(s['others']) for s in scored)}
        fold = rp.intro_lines(r, sections, {'candidates': [{}, {}]}, [e['h'] for _k, e in arranged], counts)
        self.assertEqual(len(fold), 7)
        self.assertEqual(data['made'], fold)
        self.assertEqual(data['view']['made'], fold)
        self.assertTrue(fold[0].startswith('The report was chosen by a fixed rule'))
        self.assertTrue(fold[-1].endswith('nothing marks which.'))
        for old in ('part 1', 'part 2', 'grey line', 'paragraph x'):
            self.assertNotIn(old, ' '.join(data['intro'] + fold).lower())

    def test_fold_last_closed_with_summary(self):
        html = (rp.ASSETS / 'paper_margin.html').read_text(encoding='utf-8')
        self.assertNotIn('<details open', html)
        self.assertGreater(html.index('id="made"'), html.index('id="free"'))
        self.assertEqual(self.data(self.report)[0]['view']['made_summary'], 'How this page was made')
        self.assertNotIn('.open=', (rp.ASSETS / 'paper_margin.js').read_text(encoding='utf-8').replace(' ', ''))

    def test_build_from_present_shape_freeze(self):
        rp.write_freeze(self.out, {'row': 'OP-01', 'seed': rp.SEED, 'report': {'doc_key': 'synthetic'},
                                   'candidates': [{'eligible': 3}, {'eligible': 2}],
                                   'wording': {'intro': list(rp.INTRO), 'reader_note': rp.READER_NOTE}})
        got = rp.build(self.out, self.root, report=self.report)
        self.assertLessEqual(got['displayed_words'], rp.WORD_BUDGET)
        self.assertIn('displayed_words_with_repeats', got)
        page = self.page()
        self.assertIn('How this page was made', page)
        self.assertIn('"made": [', page)


class PaperMarginTest(PageBase):
    """D-079: the whole paper once and in order; items anchored by source paragraph index and character span."""

    def data(self, r=None, arranged=None):
        r = r or self.report
        return rp.page_data(rp.PAGE, r, rp.arrange(*rp.choose_items(r)) if arranged is None else arranged)

    def text_at(self, view):
        return {b['index']: b['text'] for b in view['paper'] if 'index' in b}

    def test_whole_text_once_and_in_order(self):
        view = self.data()['view']
        self.assertEqual([b['text'] for b in view['paper']], [b['text'] for b in self.report['source']])
        self.assertEqual([b['index'] for b in view['paper'] if 'index' in b],
                         list(range(sum('index' in b for b in self.report['source']))))
        self.assertIn({'heading': 2, 'text': 'An empty section'}, view['paper'])
        for i in view['items']:  # no second copy of a text in an item
            self.assertFalse({'text', 'sentence', 'home'} & set(i))

    def test_anchors_of_both_kinds(self):
        data = self.data()
        view, at = data['view'], self.text_at(data['view'])
        items = {i['id']: i for i in view['items']}
        self.assertEqual(len(items), len(data['placement']) + 3)
        for s in data['sections']:
            for b in s['blocks']:
                if b['id']:
                    i = items[b['id']]
                    self.assertEqual((i['style'], i['span'], i['other']), ('passage', None, None))
                    self.assertEqual(at[i['paragraph']], b['text'])
        for p in data['placement']:
            i = items[p['id']]
            self.assertEqual(i['style'], 'sentence')
            self.assertEqual(at[i['paragraph']][slice(*i['span'])], p['sentence'])
            self.assertEqual(at[i['other']], p['other']['text'])
        self.assertEqual(items['z01']['notes'], ['Both readers: frame'])
        self.assertEqual(items['z02']['notes'], ['Readers differ: reader A findings, reader B method'])

    def test_repeated_text_is_anchored_by_index(self):
        r = self.report  # the same words twice in the paper: the index decides, not a search
        r['source'][1]['text'] = r['paragraphs'][1]['text']
        r['zones'][0]['blocks'][0]['text'] = r['paragraphs'][1]['text']
        items = {i['id']: i for i in self.data(r, [('control', {'h': 1, 'i': 0, 'x': 2})])['view']['items']}
        self.assertEqual(items['z01']['paragraph'], 0)
        self.assertEqual(items['p01']['paragraph'], r['paragraphs'][1]['index'])
        self.assertNotEqual(items['p01']['paragraph'], 0)

    def test_sentence_in_zoned_paragraph_and_two_in_one(self):
        r = self.report
        home = r['paragraphs'][0]
        z = r['zones'][0]['blocks'][0]
        z['index'], z['text'] = home['index'], home['text']
        view = self.data(r, [('suggestion', {'h': 0, 'i': 2, 'x': 1}), ('control', {'h': 0, 'i': 0, 'x': 1})])['view']
        here = [i for i in view['items'] if i['paragraph'] == home['index']]
        self.assertEqual([i['id'] for i in here], ['z01', 'p01', 'p02'])
        self.assertEqual([i['span'] for i in here], [None, home['spans'][2], home['spans'][0]])

    def test_wrong_anchor_is_refused(self):
        for damage in (lambda r: r['paragraphs'][0].update(index=99),
                       lambda r: r['paragraphs'][0].update(index=0),
                       lambda r: r['paragraphs'][1].update(index=r['paragraphs'][0]['index']),
                       lambda r: r['paragraphs'][0]['spans'].__setitem__(1, [0, 5]),
                       lambda r: r['paragraphs'][0]['spans'].__setitem__(1, None),
                       lambda r: r['zones'][0]['blocks'][0].update(index=1),
                       lambda r: r['source'].append(dict(r['source'][1]))):
            r = synthetic_report()
            damage(r)
            with self.assertRaises(Refusal):
                self.data(r, [('control', {'h': 0, 'i': 1, 'x': 1})])

    def test_items_tell_nothing_of_the_kind(self):
        r = self.report
        e = {'h': 0, 'i': 1, 'x': 1, 'strength': 0.12345}
        self.assertEqual(self.data(r, [('control', e)])['view']['items'],
                         self.data(r, [('suggestion', e)])['view']['items'])
        view = self.data()['view']
        place = [i for i in view['items'] if i['style'] == 'sentence']
        self.assertEqual(len({tuple(sorted(i)) for i in place}), 1)
        self.assertEqual({json.dumps([i['question'], i['choices'], i['notes'], i['fold']]) for i in place},
                         {json.dumps([rp.PLACE_QUESTION, rp.PLACE_CHOICES, [], None])})

    def test_sha_covers_the_paper(self):
        a = self.data()['page_sha256']
        self.report['source'][2]['text'] += ' more'
        self.assertNotEqual(a, self.data()['page_sha256'])

    def test_budget_does_not_count_the_context(self):
        a = rp.displayed_words(self.data())
        self.report['source'].append({'index': 99, 'look': 'text', 'text': prose(5000)})
        self.assertEqual(rp.displayed_words(self.data()), a)

    def test_hostile_text_is_escaped(self):
        bad = '</script><script>alert(1)</script> & <img src=x> /*SCRIPT*/ /*DATA*/ \U0001d465'
        self.report['source'].append({'index': 99, 'look': 'text', 'text': bad})
        html = rp.render_page(self.data())
        self.assertNotIn('alert(1)</script>', html)
        self.assertNotIn('<img', html)
        self.assertEqual(html.count('</script>'), 1)
        blob = html.split('const initial=', 1)[1].split(';\n', 1)[0]
        self.assertEqual(json.loads(blob)['paper'][-1]['text'], bad)
        js = (rp.ASSETS / 'paper_margin.js').read_text(encoding='utf-8')
        for word in ('innerHTML', 'outerHTML', 'insertAdjacentHTML', 'document.write', 'eval(', 'http:', 'https:'):
            self.assertNotIn(word, js.replace('http://www.w3.org/2000/svg', ''))

    def test_page_has_only_the_view(self):
        self.frozen()
        rp.build(self.out, self.root, report=self.report)
        html = (self.root / 'pages' / f'{rp.PAGE}.html').read_text()
        blob = json.loads(html.split('const initial=', 1)[1].split(';\n', 1)[0])
        self.assertEqual(set(blob), {'page', 'page_sha256', 'title', 'intro', 'paper', 'items', 'folds', 'labels',
                                     'free_question', 'made_summary', 'made'})
        self.assertLessEqual(len(blob['intro']), 3)
        self.assertFalse((rp.ASSETS / 'placement.js').exists() or (rp.ASSETS / 'placement.html').exists())


class SourceBlocksTest(unittest.TestCase):
    """The report as the page shows it, from its Markdown."""

    def blocks(self, md):
        return rp.source_blocks(md, list(rp._sections(md, {})))

    def test_headings_paragraphs_and_an_empty_section(self):
        got = self.blocks('# Title\n\nOne\ntwo.\n\n## Empty\n\n## Next\n\nThree.\n\n## Last\n')
        self.assertEqual(got, [{'heading': 1, 'text': 'Title'}, {'index': 0, 'look': 'text', 'text': 'One two.'},
                               {'heading': 2, 'text': 'Empty'}, {'heading': 2, 'text': 'Next'},
                               {'index': 1, 'look': 'text', 'text': 'Three.'}, {'heading': 2, 'text': 'Last'}])

    def test_debris_is_shown_quietly(self):
        got = self.blocks('Figure: Figure 1: A thing.\n\n\\[image\\]\n\n| a | b |\n| 1 | 2 |\n\n3A footnote here.\n')
        self.assertEqual([(b['look'], b['text']) for b in got],
                         [('caption', 'Figure: Figure 1: A thing.'),
                          ('image', '[image] (not shown: the converted text has no image)'),
                          ('table', '| a | b |\n| 1 | 2 |'), ('note', '3A footnote here.')])

    def test_display_math_is_readable_and_keeps_its_symbols(self):
        one = lambda t: self.blocks(t)[0]
        self.assertEqual(one('$$\nq _ { k } = \\beta + 3 q _ { 0 }\n$$'),
                         {'index': 0, 'look': 'equation', 'text': 'qk = β + 3q0'})
        self.assertEqual(one('$$\na \\gets \\textnormal { b }\n$$')['text'], 'a ← b')
        self.assertEqual(one('$$\n\\begin{array} { l } { { \\mathrm { i f ~ ( a \\_ b ~ < ~ 0 ) } } } \\\\ { x = 1 } '
                             '\\end{array}\n$$')['text'], 'if (a_b < 0)\nx = 1')

    def test_a_line_that_would_be_lost_is_refused(self):
        with self.assertRaises(Refusal):
            self.blocks('One.\n\n```\ncode\n```\n\nTwo.\n')


if __name__ == '__main__':
    unittest.main()
